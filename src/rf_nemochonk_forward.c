/*
 * The NemoChonk forward pass (rf_nemochonk_forward.h): the wide residual's reads and writes,
 * GDP and MQA mixers, the latent MoE and the dense FFNs, a token at a time.
 */
#include "rf_nemochonk_forward.h"

#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_nemochonk.h"
#include "rf_nemochonk_ops.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    HIDDEN = RF_NEMOCHONK_HIDDEN,
    WIDE = RF_NEMOCHONK_STREAMS * RF_NEMOCHONK_HIDDEN, /* the 3 streams, side by side */
    USED = RF_NEMOCHONK_EXPERTS_USED,
    UP_ROWS = USED * RF_NEMOCHONK_EXPERT_FF, /* the experts' up outputs */
    ROUNDED_MAX = UP_ROWS,                   /* the largest rounded input */
    SSM_ALPHA = RF_NEMOCHONK_SSM_HEADS,
    SSM_GATES = SSM_ALPHA + RF_NEMOCHONK_SSM_STEPS * RF_NEMOCHONK_SSM_HEADS,
    CONV_STATE = 3 * RF_NEMOCHONK_SSM_CHANNELS,
    DELTA_STATE = RF_NEMOCHONK_SSM_HEADS * RF_NEMOCHONK_SSM_DIM * RF_NEMOCHONK_SSM_VALUE,
    ATTENTION = RF_NEMOCHONK_HEADS * RF_NEMOCHONK_HEAD_DIM,
};

static_assert(RF_NEMOCHONK_SSM_DIM + 0 == RF_NEMOCHONK_DELTA_DIM + 0 &&
              RF_NEMOCHONK_SSM_VALUE + 0 == RF_NEMOCHONK_DELTA_VALUE + 0 &&
              RF_NEMOCHONK_SSM_STEPS + 0 == RF_NEMOCHONK_DELTA_STEPS + 0);
static_assert(RF_NEMOCHONK_HEAD_DIM + 0 <= RF_NEMOCHONK_ATTENTION_DIM_MAX + 0 &&
              RF_NEMOCHONK_SSM_VALUE + 0 <= RF_NEMOCHONK_GATE_DIM_MAX + 0);
static_assert(UP_ROWS + 0 >= RF_NEMOCHONK_DENSE_FF + 0); /* scratch.ff holds either */
static_assert(ATTENTION + 2 * RF_NEMOCHONK_HEAD_DIM <= RF_NEMOCHONK_SSM_CHANNELS + 0);
static_assert(RF_NEMOCHONK_EXPERTS + 0 <= RF_NEMOCHONK_ROUTE_EXPERTS_MAX + 0 &&
              USED + 0 <= RF_NEMOCHONK_ROUTE_USED_MAX + 0);

/* A block's state: GDP's convolution history and delta state, or attention's caches. */
struct layer_state {
    float *conv;     /* CONV_STATE */
    float *delta;    /* DELTA_STATE */
    uint16_t *k, *v; /* f16, max_context x HEAD_DIM */
};

/* Device scratch, one token's. */
struct scratch {
    float *streams; /* WIDE */
    float *x;       /* a sublayer's input (normed) */
    float *shortcut;
    float *sum;   /* a read before its norm */
    float *out;   /* a sublayer's output */
    float *extra; /* the shared expert's output */
    float *qkv;   /* GDP's projections, SSM_CHANNELS; attention's q, k and v */
    float *mixed; /* GDP's convolution output */
    float *gates; /* GDP's alpha and beta */
    float *inner; /* GDP's output, SSM_INNER; attention's, ATTENTION */
    float *gate;  /* GDP's gate */
    float *scores;
    float *router, *probs, *weights; /* EXPERTS, EXPERTS, USED */
    int32_t *ids;                    /* USED */
    float *latent, *routed;          /* LATENT */
    float *ff;                       /* UP_ROWS: the experts' up, or a dense FFN's */
    float *rounded;                  /* ROUNDED_MAX */
    float *logits;                   /* VOCAB */
    int32_t *argmax;
};

struct rf_nemochonk_forward {
    const struct rf_nemochonk_model *m;
    struct rf_nemochonk_forward_options o;
    hipStream_t stream;
    bool ok; /* false after a HIP error: every later call fails */
    uint32_t position;
    void *device; /* one allocation for everything below */
    size_t device_size;
    struct layer_state layers[RF_NEMOCHONK_LAYERS];
    struct scratch s;
    float *host_embd; /* HIDDEN */
    float *host_wide; /* WIDE */
};

#define LAUNCH(f, expr) rf_hip_latch(&(f)->ok, (f)->ok ? (expr) : hipSuccess, #expr)

/* count: the values traced. */
static void trace(struct rf_nemochonk_forward *f, const char *name, int layer, void *data,
                  size_t count)
{
    if (f->o.trace == nullptr || !f->ok) {
        return;
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->o.trace(f->o.trace_ctx, name, layer, data, count);
    }
}

/* The input of a product with weights of `type`, k values, rounded as llama.cpp rounds it if
 * asked. */
static const float *product_input(struct rf_nemochonk_forward *f, enum rf_qtype type, uint32_t k,
                                  const float *x)
{
    if (!f->o.llama_rounding || type == RF_F32) {
        return x;
    }
    if (k > ROUNDED_MAX) {
        f->ok = false;
        return x;
    }
    /* MXFP4's products take Q8_0 inputs, as Q8_0's do */
    LAUNCH(f, rf_round_input(RF_Q8_0, x, k, f->s.rounded, f->stream));
    return f->s.rounded;
}

/* y = W x of an input already rounded (product_input). */
static void product_rounded(struct rf_nemochonk_forward *f, const struct rf_weight *w,
                            const float *in, float *y)
{
    switch (w->type) {
    case RF_F32:
        LAUNCH(f, rf_matvec_f32((const float *)(const void *)w->data, w->rows, w->k, in, y,
                                f->stream));
        break;
    case RF_Q8_0:
        LAUNCH(f,
               rf_matvec_q8_0_tokens(w->data, w->rows, w->k, in, w->k, y, w->rows, 1, f->stream));
        break;
    default:
        f->ok = false;
    }
}

static void product(struct rf_nemochonk_forward *f, const struct rf_weight *w, const float *x,
                    float *y)
{
    product_rounded(f, w, product_input(f, w->type, w->k, x), y);
}

/* A read of the streams: their weighted sum, RMS-normed, times norm (HIDDEN). */
static void read_streams(struct rf_nemochonk_forward *f, const float *weights, const float *norm,
                         float *y)
{
    LAUNCH(f, rf_nemochonk_hc_read(f->s.streams, weights, HIDDEN, f->s.sum, f->stream));
    LAUNCH(f, rf_rms_norm(f->s.sum, norm, 1, HIDDEN, f->m->rms_eps, y, f->stream));
}

static void write_streams(struct rf_nemochonk_forward *f, const struct rf_nemochonk_hc *hc,
                          const float *update)
{
    LAUNCH(f, rf_nemochonk_hc_write(f->s.streams, hc->mix, hc->write, update, HIDDEN, f->stream));
}

/* GDP: x (HIDDEN) into f->s.out. */
static void gdp(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                struct layer_state *st)
{
    struct scratch *s = &f->s;
    const float *in = product_input(f, RF_Q8_0, HIDDEN, s->x);
    product_rounded(f, &y->q, in, s->qkv);
    product_rounded(f, &y->k, in, s->qkv + RF_NEMOCHONK_SSM_Q);
    product_rounded(f, &y->v, in, s->qkv + RF_NEMOCHONK_SSM_Q + RF_NEMOCHONK_SSM_K);
    product_rounded(f, &y->alpha, in, s->gates);
    product_rounded(f, &y->beta, in, s->gates + SSM_ALPHA);
    product_rounded(f, &y->gate, in, s->gate);
    LAUNCH(f, rf_nemochonk_conv(s->qkv, y->ssm_conv, st->conv, RF_NEMOCHONK_SSM_CHANNELS, s->mixed,
                                f->stream));
    LAUNCH(f, rf_nemochonk_delta(s->mixed, s->gates, s->gates + SSM_ALPHA, y->ssm_dt, y->ssm_a,
                                 RF_NEMOCHONK_SSM_HEADS, st->delta, s->inner, f->stream));
    LAUNCH(f, rf_nemochonk_gate_norm(s->inner, s->gate, y->ssm_norm, RF_NEMOCHONK_SSM_HEADS,
                                     RF_NEMOCHONK_SSM_VALUE, f->m->rms_eps, f->stream));
    product(f, &y->o, s->inner, s->out);
}

/* MQA attention over the positions so far: x into f->s.out. */
static void attention(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                      struct layer_state *st, int layer)
{
    struct scratch *s = &f->s;
    const uint32_t dim = RF_NEMOCHONK_HEAD_DIM;
    const size_t at = (size_t)f->position * dim;
    float *k = s->qkv + ATTENTION;
    float *v = k + dim;
    const float *in = product_input(f, RF_Q8_0, HIDDEN, s->x);
    product_rounded(f, &y->q, in, s->qkv);
    product_rounded(f, &y->k, in, k);
    product_rounded(f, &y->v, in, v);
    LAUNCH(f, rf_to_f16(k, dim, 1, dim, st->k + at, dim, f->stream));
    LAUNCH(f, rf_to_f16(v, dim, 1, dim, st->v + at, dim, f->stream));
    LAUNCH(f, rf_nemochonk_attention(s->qkv, st->k, st->v, f->position + 1, RF_NEMOCHONK_HEADS, dim,
                                     1.0f / sqrtf((float)dim), s->scores, s->inner, f->stream));
    trace(f, "kqv_out", layer, s->inner, ATTENTION);
    product(f, &y->o, s->inner, s->out);
}

/* The latent MoE: experts on shortcut, the shared expert on x, their sum into f->s.out. */
static void moe(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y, int layer)
{
    struct scratch *s = &f->s;
    const struct rf_nemochonk_model *m = f->m;
    product(f, &y->router, s->shortcut, s->router);
    LAUNCH(f, rf_nemochonk_route(s->router, y->router_bias, RF_NEMOCHONK_EXPERTS, USED,
                                 m->bias_on_logits, s->probs, s->ids, f->stream));
    trace(f, "ffn_moe_probs", layer, s->probs, RF_NEMOCHONK_EXPERTS);
    trace(f, "ffn_moe_topk", layer, s->ids, USED);
    LAUNCH(f, rf_nemochonk_route_weights(s->probs, s->ids, USED, m->expert_scale, s->weights,
                                         f->stream));
    trace(f, "ffn_moe_weights_scaled", layer, s->weights, USED);

    product(f, &y->latent_down, s->shortcut, s->latent);
    const uint32_t latent = RF_NEMOCHONK_LATENT;
    const uint32_t ff = RF_NEMOCHONK_EXPERT_FF;
    const float *in = product_input(f, RF_MXFP4, latent, s->latent);
    LAUNCH(f,
           rf_moe_matvec_mxfp4(y->up_exps.data, (size_t)ff * rf_qtype_row_bytes(RF_MXFP4, latent),
                               ff, latent, s->ids, USED, in, 0, s->ff, f->stream));
    trace(f, "ffn_moe_up", layer, s->ff, UP_ROWS);
    LAUNCH(f, rf_nemochonk_relu2(s->ff, UP_ROWS, RF_NEMOCHONK_RELU_CLAMP, f->stream));
    trace(f, "ffn_moe_relu_sqr", layer, s->ff, UP_ROWS);
    in = product_input(f, RF_MXFP4, UP_ROWS, s->ff);
    LAUNCH(f, rf_moe_matvec_sum_mxfp4(y->down_exps.data,
                                      (size_t)latent * rf_qtype_row_bytes(RF_MXFP4, ff), latent, ff,
                                      s->ids, s->weights, USED, in, s->routed, f->stream));
    trace(f, "ffn_moe_out", layer, s->routed, latent);
    LAUNCH(f, rf_rms_norm(s->routed, y->routed_norm, 1, latent, m->rms_eps, s->routed, f->stream));

    product(f, &y->up, s->x, s->ff);
    LAUNCH(f, rf_nemochonk_relu2(s->ff, ff, RF_NEMOCHONK_RELU_CLAMP, f->stream));
    product(f, &y->down, s->ff, s->extra);
    product(f, &y->latent_up, s->routed, s->out);
    LAUNCH(f, rf_add(s->extra, s->out, HIDDEN, s->out, f->stream));
}

static void dense_ffn(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y)
{
    struct scratch *s = &f->s;
    product(f, &y->up, s->x, s->ff);
    LAUNCH(f, rf_nemochonk_relu2(s->ff, RF_NEMOCHONK_DENSE_FF, RF_NEMOCHONK_RELU_CLAMP, f->stream));
    product(f, &y->down, s->ff, s->out);
}

static void block(struct rf_nemochonk_forward *f, int layer)
{
    const struct rf_nemochonk_layer *y = &f->m->layers[layer];
    struct layer_state *st = &f->layers[layer];
    struct scratch *s = &f->s;
    read_streams(f, y->hc_attn.read, y->attn_norm, s->x);
    trace(f, "attn_norm", layer, s->x, HIDDEN);
    if (y->ffn == RF_NEMOCHONK_FFN_MOE) { /* from the streams before the mixer's write */
        read_streams(f, y->hc_moe_read, y->pre_exp_norm, s->shortcut);
    }
    if (y->attention) {
        attention(f, y, st, layer);
    } else {
        gdp(f, y, st);
    }
    write_streams(f, &y->hc_attn, s->out);
    if (y->ffn != RF_NEMOCHONK_FFN_NONE) {
        read_streams(f, y->hc_ffn.read, y->ffn_norm, s->x);
        if (y->ffn == RF_NEMOCHONK_FFN_MOE) {
            moe(f, y, layer);
        } else {
            dense_ffn(f, y);
        }
        write_streams(f, &y->hc_ffn, s->out);
    }
    trace(f, "l_out", layer, s->streams, WIDE);
}

bool rf_nemochonk_forward_token(struct rf_nemochonk_forward *f, int32_t token, float *logits,
                                int32_t *argmax)
{
    if (!f->ok || token < 0 || token >= RF_NEMOCHONK_VOCAB || f->position >= f->o.max_context) {
        return false;
    }
    if (!rf_dequantize_row(RF_Q8_0, f->m->token_embd, (size_t)token, HIDDEN, f->host_embd)) {
        return false;
    }
    for (size_t i = 0; i < HIDDEN; i++) {
        for (size_t s = 0; s < RF_NEMOCHONK_STREAMS; s++) {
            f->host_wide[i * RF_NEMOCHONK_STREAMS + s] = f->host_embd[i];
        }
    }
    LAUNCH(f, hipMemcpyAsync(f->s.streams, f->host_wide, WIDE * sizeof(float),
                             hipMemcpyHostToDevice, f->stream));
    for (int layer = 0; layer < RF_NEMOCHONK_LAYERS; layer++) {
        block(f, layer);
    }
    struct scratch *s = &f->s;
    read_streams(f, f->m->hc_head_read, f->m->output_norm, s->x);
    trace(f, "result_norm", -1, s->x, HIDDEN);
    if (logits != nullptr || argmax != nullptr) {
        product(f, &f->m->output, s->x, s->logits);
        trace(f, "result_output", -1, s->logits, RF_NEMOCHONK_VOCAB);
    }
    if (logits != nullptr) {
        LAUNCH(f, hipMemcpyAsync(logits, s->logits, RF_NEMOCHONK_VOCAB * sizeof(float),
                                 hipMemcpyDeviceToHost, f->stream));
    }
    if (argmax != nullptr) {
        LAUNCH(f, rf_argmax_rows(s->logits, 1, RF_NEMOCHONK_VOCAB, RF_NEMOCHONK_VOCAB, s->argmax,
                                 f->stream));
        LAUNCH(f,
               hipMemcpyAsync(argmax, s->argmax, sizeof *argmax, hipMemcpyDeviceToHost, f->stream));
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->position++;
    }
    return f->ok;
}

/* ------------------------------------------------------------------- setup */

/* Hands out device memory from one allocation: a first pass with base null only counts. */
struct carve {
    uint8_t *base;
    size_t used;
};

static void *take(struct carve *c, size_t count, size_t size)
{
    const size_t at = (c->used + 255) & ~(size_t)255;
    c->used = at + count * size;
    return c->base != nullptr ? c->base + at : nullptr;
}

static void lay_out(struct rf_nemochonk_forward *f, struct carve *c)
{
    const size_t context = f->o.max_context;
    struct scratch *s = &f->s;
    for (int i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
        struct layer_state *st = &f->layers[i];
        if (f->m->layers[i].attention) {
            st->k = take(c, context * RF_NEMOCHONK_HEAD_DIM, sizeof(uint16_t));
            st->v = take(c, context * RF_NEMOCHONK_HEAD_DIM, sizeof(uint16_t));
        } else {
            st->conv = take(c, CONV_STATE, sizeof(float));
            st->delta = take(c, DELTA_STATE, sizeof(float));
        }
    }
    s->streams = take(c, WIDE, sizeof(float));
    s->x = take(c, HIDDEN, sizeof(float));
    s->shortcut = take(c, HIDDEN, sizeof(float));
    s->sum = take(c, HIDDEN, sizeof(float));
    s->out = take(c, HIDDEN, sizeof(float));
    s->extra = take(c, HIDDEN, sizeof(float));
    s->qkv = take(c, RF_NEMOCHONK_SSM_CHANNELS, sizeof(float));
    s->mixed = take(c, RF_NEMOCHONK_SSM_CHANNELS, sizeof(float));
    s->gates = take(c, SSM_GATES, sizeof(float));
    s->inner = take(c, ATTENTION, sizeof(float));
    s->gate = take(c, RF_NEMOCHONK_SSM_INNER, sizeof(float));
    s->scores = take(c, (size_t)RF_NEMOCHONK_HEADS * context, sizeof(float));
    s->router = take(c, RF_NEMOCHONK_EXPERTS, sizeof(float));
    s->probs = take(c, RF_NEMOCHONK_EXPERTS, sizeof(float));
    s->weights = take(c, USED, sizeof(float));
    s->ids = take(c, USED, sizeof(int32_t));
    s->latent = take(c, RF_NEMOCHONK_LATENT, sizeof(float));
    s->routed = take(c, RF_NEMOCHONK_LATENT, sizeof(float));
    s->ff = take(c, UP_ROWS, sizeof(float));
    s->rounded = take(c, ROUNDED_MAX, sizeof(float));
    s->logits = take(c, RF_NEMOCHONK_VOCAB, sizeof(float));
    s->argmax = take(c, 1, sizeof(int32_t));
}

bool rf_nemochonk_forward_create(const struct rf_nemochonk_model *model,
                                 const struct rf_nemochonk_forward_options *options,
                                 struct rf_nemochonk_forward **out)
{
    if (options->max_context == 0) {
        return false;
    }
    struct rf_nemochonk_forward *f = calloc(1, sizeof *f);
    if (f == nullptr) {
        return false;
    }
    f->m = model;
    f->o = *options;
    f->ok = true;
    f->host_embd = malloc(HIDDEN * sizeof(float));
    f->host_wide = malloc(WIDE * sizeof(float));
    struct carve c = {0};
    lay_out(f, &c);
    f->device_size = c.used;
    if (f->host_embd == nullptr || f->host_wide == nullptr ||
        !RF_HIP_CHECK(hipStreamCreateWithFlags(&f->stream, hipStreamNonBlocking)) ||
        !RF_HIP_CHECK(hipMalloc(&f->device, f->device_size)) ||
        !RF_HIP_CHECK(hipMemsetAsync(f->device, 0, f->device_size, f->stream)) ||
        !RF_HIP_CHECK(hipStreamSynchronize(f->stream))) {
        rf_nemochonk_forward_free(f);
        return false;
    }
    c = (struct carve){.base = f->device};
    lay_out(f, &c);
    *out = f;
    return true;
}

void rf_nemochonk_forward_free(struct rf_nemochonk_forward *f)
{
    if (f == nullptr) {
        return;
    }
    if (f->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(f->device));
    }
    if (f->stream != nullptr) {
        (void)RF_HIP_CHECK(hipStreamDestroy(f->stream));
    }
    free(f->host_embd);
    free(f->host_wide);
    free(f);
}
