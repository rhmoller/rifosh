/*
 * The NemoChonk forward pass (rf_nemochonk_forward.h): the wide residual's reads and writes,
 * GDP and MQA mixers, the latent MoE and the dense FFNs, for a pass of one token or more.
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

/* Device scratch: each buffer holds its values for `tokens` tokens, a token's after the last's
 * (the sizes below are a token's). */
struct scratch {
    uint32_t tokens;
    float *streams; /* WIDE */
    float *x;       /* a sublayer's input (normed) */
    float *shortcut;
    float *out;    /* a sublayer's output */
    float *extra;  /* the shared expert's output */
    float *qkv;    /* GDP's projections, SSM_CHANNELS; attention's q (ATTENTION), then k and v */
    float *mixed;  /* GDP's convolution output */
    float *gates;  /* GDP's alpha and beta */
    float *inner;  /* GDP's output, SSM_INNER; attention's, ATTENTION */
    float *gate;   /* GDP's gate */
    float *scores; /* rf_nemochonk_attention's, for RF_BATCH_MAX tokens */
    float *router, *probs, *weights; /* EXPERTS, EXPERTS, USED */
    int32_t *ids;                    /* USED */
    float *latent, *routed;          /* LATENT */
    float *picked; /* USED x LATENT: a prefill chunk's down products, a pick's each */
    struct rf_moe_sorted *sorted; /* a prefill's picks by expert (one, not a token's) */
    float *ff;                    /* UP_ROWS: the experts' up, or a dense FFN's */
    float *rounded;               /* ROUNDED_MAX */
    uint16_t *x16;                /* a GEMM's input as f16, ROUNDED_MAX */
    float *logits;                /* VOCAB, for RF_BATCH_MAX tokens */
    int32_t *argmax;              /* RF_BATCH_MAX */
};

/* The recurrent states at a position (rf_nemochonk_forward_save), UINT32_MAX for none. */
struct snapshot {
    uint32_t position;
    void *state; /* state_bytes */
};

struct rf_nemochonk_forward {
    const struct rf_nemochonk_model *m;
    struct rf_nemochonk_forward_options o;
    hipStream_t stream;
    bool ok; /* false after a HIP error: every later call fails until a reset */
    uint32_t position;
    uint32_t n;   /* the pass's tokens */
    void *device; /* one allocation for everything below */
    size_t device_size;
    struct layer_state layers[RF_NEMOCHONK_LAYERS];
    /* GDP's states, every block's conv and delta, in one span: what a reset zeroes and a
     * snapshot keeps (the caches are by position and need neither) */
    void *state;
    size_t state_bytes;
    struct snapshot snaps[RF_NEMOCHONK_SNAPSHOTS];
    struct scratch s;
    float *host_embd; /* HIDDEN */
    float *host_wide; /* WIDE x scratch tokens */
};

#define LAUNCH(f, expr) rf_hip_latch(&(f)->ok, (f)->ok ? (expr) : hipSuccess, #expr)

/* A tensor of `count` values a token, for `tokens` tokens. */
static void trace(struct rf_nemochonk_forward *f, const char *name, int layer, void *data,
                  size_t count, uint32_t tokens)
{
    if (f->o.trace == nullptr || !f->ok) {
        return;
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->o.trace(f->o.trace_ctx, name, layer, data, count * tokens, tokens);
    }
}

/* The input of a product with weights of `type`, k values for each of the pass's tokens,
 * rounded as llama.cpp rounds it if asked. */
static const float *product_input(struct rf_nemochonk_forward *f, enum rf_qtype type, uint32_t k,
                                  const float *x, uint32_t tokens)
{
    if (!f->o.llama_rounding || type == RF_F32) {
        return x;
    }
    if (k > ROUNDED_MAX || tokens > f->s.tokens) {
        f->ok = false;
        return x;
    }
    /* MXFP4's products take Q8_0 inputs, as Q8_0's do; k is a multiple of 32, so the tokens'
     * blocks are each a token's */
    LAUNCH(f, rf_round_input(RF_Q8_0, x, k * tokens, f->s.rounded, f->stream));
    return f->s.rounded;
}

/* Whether a product goes on the matrix instructions: a prefill pass (more than RF_BATCH_MAX
 * tokens) of Q8_0 weights, not rounding as llama.cpp does (the GEMM takes f16 inputs). F32
 * weights (the router) then take a tiled F32 product: other bits too, the sums in another
 * order. */
static bool gemm_product(const struct rf_nemochonk_forward *f, const struct rf_weight *w)
{
    return f->n > RF_BATCH_MAX && w->type == RF_Q8_0 && w->k % 256 == 0 && w->k <= ROUNDED_MAX &&
           !f->o.llama_rounding;
}

/* y = W x of inputs already rounded (product_input) for the pass's tokens, w->k apart, each
 * token's output y_stride floats after the last's. */
static void product_rounded(struct rf_nemochonk_forward *f, const struct rf_weight *w,
                            const float *in, float *y, size_t y_stride)
{
    if (gemm_product(f, w)) {
        LAUNCH(f, rf_to_f16(in, w->k, f->n, w->k, f->s.x16, w->k, f->stream));
        const struct rf_q4_k_segment segment = {
            .weights = w->data, .x16 = f->s.x16, .y = y, .rows = w->rows, .y_stride = y_stride};
        LAUNCH(f, rf_gemm_q8_0(&segment, w->k, f->n, f->stream));
        return;
    }
    if (f->n > RF_BATCH_MAX && w->type == RF_F32 && y_stride == w->rows && !f->o.llama_rounding) {
        LAUNCH(f, rf_gemm_f32((const float *)(const void *)w->data, w->rows, nullptr, w->k, in,
                              f->n, y, nullptr, f->stream));
        return;
    }
    for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
        const uint32_t tile = f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
        const float *x = in + (size_t)t0 * w->k;
        float *out = y + t0 * y_stride;
        switch (w->type) {
        case RF_F32:
            for (uint32_t t = 0; t < tile; t++) {
                LAUNCH(f, rf_matvec_f32((const float *)(const void *)w->data, w->rows, w->k,
                                        x + (size_t)t * w->k, out + t * y_stride, f->stream));
            }
            break;
        case RF_Q8_0:
            LAUNCH(f, rf_matvec_q8_0_tokens(w->data, w->rows, w->k, x, w->k, out, y_stride, tile,
                                            f->stream));
            break;
        default:
            f->ok = false;
        }
    }
}

/* One of several products of the same input (products). */
struct output {
    const struct rf_weight *w;
    float *y;
    size_t y_stride;
};

/* Products of one input already rounded (product_input), as product_rounded each: Q8_0
 * matrices of one k that are not for the GEMM in one launch a tile of RF_BATCH_MAX tokens,
 * each row with the bits it gets alone. */
static void products(struct rf_nemochonk_forward *f, const float *in, const struct output *outs,
                     uint32_t count)
{
    bool together = count <= RF_MATVEC_SEGMENTS_MAX;
    for (uint32_t i = 0; i < count && together; i++) {
        together = outs[i].w->type == RF_Q8_0 && outs[i].w->k == outs[0].w->k &&
                   !gemm_product(f, outs[i].w);
    }
    if (!together) {
        for (uint32_t i = 0; i < count; i++) {
            product_rounded(f, outs[i].w, in, outs[i].y, outs[i].y_stride);
        }
        return;
    }
    const uint32_t k = outs[0].w->k;
    struct rf_matvec_segment segments[RF_MATVEC_SEGMENTS_MAX];
    for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
        const uint32_t tile = f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
        for (uint32_t i = 0; i < count; i++) {
            segments[i] = (struct rf_matvec_segment){.weights = outs[i].w->data,
                                                     .rows = outs[i].w->rows,
                                                     .y = outs[i].y + t0 * outs[i].y_stride,
                                                     .y_stride = outs[i].y_stride};
        }
        LAUNCH(f, rf_matvec_q8_0_segments(segments, count, k, in + (size_t)t0 * k, k, tile,
                                          f->stream));
    }
}

/* y = W x for the pass's tokens, w->k and w->rows apart. */
static void product(struct rf_nemochonk_forward *f, const struct rf_weight *w, const float *x,
                    float *y)
{
    product_rounded(f, w, product_input(f, w->type, w->k, x, f->n), y, w->rows);
}

/* Reads of `tokens` tokens' streams: their weighted sums, RMS-normed, times norms (HIDDEN). */
static void read_streams(struct rf_nemochonk_forward *f, const float *streams, uint32_t tokens,
                         const struct rf_nemochonk_read *reads, uint32_t count)
{
    LAUNCH(f, rf_nemochonk_hc_read_norm(streams, HIDDEN, tokens, f->m->rms_eps, reads, count,
                                        f->stream));
}

static void write_streams(struct rf_nemochonk_forward *f, const struct rf_nemochonk_hc *hc,
                          const float *update)
{
    LAUNCH(f, rf_nemochonk_hc_write(f->s.streams, hc->mix, hc->write, update, HIDDEN * f->n,
                                    f->stream));
}

/* GDP: x (HIDDEN) into f->s.out. */
static void gdp(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                struct layer_state *st)
{
    struct scratch *s = &f->s;
    const uint32_t channels = RF_NEMOCHONK_SSM_CHANNELS;
    const float *in = product_input(f, RF_Q8_0, HIDDEN, s->x, f->n);
    const struct output outs[] = {
        {&y->q, s->qkv, channels},
        {&y->k, s->qkv + RF_NEMOCHONK_SSM_Q, channels},
        {&y->v, s->qkv + RF_NEMOCHONK_SSM_Q + RF_NEMOCHONK_SSM_K, channels},
        {&y->alpha, s->gates, SSM_GATES},
        {&y->beta, s->gates + SSM_ALPHA, SSM_GATES},
        {&y->gate, s->gate, RF_NEMOCHONK_SSM_INNER},
    };
    products(f, in, outs, sizeof outs / sizeof outs[0]);
    LAUNCH(f,
           rf_nemochonk_conv(s->qkv, y->ssm_conv, st->conv, channels, f->n, s->mixed, f->stream));
    LAUNCH(f, rf_nemochonk_delta(s->mixed, s->gates, s->gates + SSM_ALPHA, SSM_GATES, y->ssm_dt,
                                 y->ssm_a, RF_NEMOCHONK_SSM_HEADS, f->n, st->delta, s->inner,
                                 f->stream));
    LAUNCH(f, rf_nemochonk_gate_norm(s->inner, s->gate, y->ssm_norm, RF_NEMOCHONK_SSM_HEADS,
                                     RF_NEMOCHONK_SSM_VALUE, f->n, f->m->rms_eps, f->stream));
    product(f, &y->o, s->inner, s->out);
}

/* Whether a pass's attention goes on the matrix instructions: as gemm_product. */
static bool flash_attention(const struct rf_nemochonk_forward *f)
{
    return f->n > RF_BATCH_MAX && !f->o.llama_rounding;
}

/* MQA attention over the positions so far: x into f->s.out. q for the pass's tokens, then
 * each token's k and v side by side. */
static void attention(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                      struct layer_state *st, int layer)
{
    struct scratch *s = &f->s;
    const uint32_t dim = RF_NEMOCHONK_HEAD_DIM;
    const size_t at = (size_t)f->position * dim;
    float *k = s->qkv + (size_t)f->n * ATTENTION;
    float *v = k + dim;
    const float *in = product_input(f, RF_Q8_0, HIDDEN, s->x, f->n);
    const struct output outs[] = {
        {&y->q, s->qkv, ATTENTION},
        {&y->k, k, (size_t)2 * dim},
        {&y->v, v, (size_t)2 * dim},
    };
    products(f, in, outs, sizeof outs / sizeof outs[0]);
    LAUNCH(f, rf_to_f16(k, (size_t)2 * dim, f->n, dim, st->k + at, dim, f->stream));
    LAUNCH(f, rf_to_f16(v, (size_t)2 * dim, f->n, dim, st->v + at, dim, f->stream));
    const float scale = 1.0f / sqrtf((float)dim);
    if (flash_attention(f)) {
        LAUNCH(f, rf_nemochonk_attention_prefill(s->qkv, st->k, st->v, f->position + 1,
                                                 RF_NEMOCHONK_HEADS, dim, f->n, scale, s->inner,
                                                 f->stream));
    } else {
        for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
            const uint32_t n = f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
            LAUNCH(f,
                   rf_nemochonk_attention(s->qkv + (size_t)t0 * ATTENTION, st->k, st->v,
                                          f->position + 1 + t0, RF_NEMOCHONK_HEADS, dim, n, scale,
                                          s->scores, s->inner + (size_t)t0 * ATTENTION, f->stream));
        }
    }
    trace(f, "kqv_out", layer, s->inner, ATTENTION, f->n);
    product(f, &y->o, s->inner, s->out);
}

/* Whether a pass's experts go on the matrix instructions: as gemm_product. */
static bool gemm_experts(const struct rf_nemochonk_forward *f)
{
    return f->n > RF_BATCH_MAX && !f->o.llama_rounding;
}

/* Sorts the picks of the chunk of n tokens from t0 by expert, into s->sorted. */
static void sort_chunk(struct rf_nemochonk_forward *f, uint32_t t0, uint32_t n)
{
    LAUNCH(f, rf_moe_sort(f->s.ids + (size_t)t0 * USED, n * USED, RF_NEMOCHONK_EXPERTS, f->s.sorted,
                          f->stream));
}

/* The experts of a prefill pass, in chunks of as many tokens as the sort takes picks: the
 * picks sorted by expert, up and down a tile of picks at a time (all the chunks' up, then
 * relu^2, then their down), then each token's weighted sum. */
static void experts_gemm(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                         int layer)
{
    struct scratch *s = &f->s;
    const uint32_t latent = RF_NEMOCHONK_LATENT;
    const uint32_t ff = RF_NEMOCHONK_EXPERT_FF;
    const uint32_t most = RF_MOE_SORT_MAX_PICKS / USED;
    const size_t up_stride = (size_t)ff * rf_qtype_row_bytes(RF_MXFP4, latent);
    const size_t down_stride = (size_t)latent * rf_qtype_row_bytes(RF_MXFP4, ff);
    for (uint32_t t0 = 0; t0 < f->n; t0 += most) {
        const uint32_t n = f->n - t0 < most ? f->n - t0 : most;
        sort_chunk(f, t0, n);
        LAUNCH(f, rf_to_f16(s->latent + (size_t)t0 * latent, latent, n, latent, s->x16, latent,
                            f->stream));
        LAUNCH(f, rf_moe_gemm_mxfp4(y->up_exps.data, up_stride, ff, latent, s->sorted, n * USED,
                                    USED, s->x16, s->ff + (size_t)t0 * UP_ROWS, f->stream));
    }
    trace(f, "ffn_moe_up", layer, s->ff, UP_ROWS, f->n);
    LAUNCH(f, rf_nemochonk_relu2(s->ff, UP_ROWS * f->n, RF_NEMOCHONK_RELU_CLAMP, f->stream));
    trace(f, "ffn_moe_relu_sqr", layer, s->ff, UP_ROWS, f->n);
    for (uint32_t t0 = 0; t0 < f->n; t0 += most) {
        const uint32_t n = f->n - t0 < most ? f->n - t0 : most;
        if (f->n > most) {
            sort_chunk(f, t0, n);
        }
        LAUNCH(f, rf_to_f16(s->ff + (size_t)t0 * UP_ROWS, ff, n * USED, ff, s->x16, ff, f->stream));
        LAUNCH(f, rf_moe_gemm_mxfp4(y->down_exps.data, down_stride, latent, ff, s->sorted, n * USED,
                                    1, s->x16, s->picked, f->stream));
        LAUNCH(f, rf_moe_weighted_sum(s->picked, s->weights + (size_t)t0 * USED, USED, latent, n,
                                      s->routed + (size_t)t0 * latent, f->stream));
    }
    trace(f, "ffn_moe_out", layer, s->routed, latent, f->n);
}

/* The routed experts of the pass's tokens, a token at a time: up of s->latent into s->ff,
 * relu^2, and down with the router's weighted sum into s->routed. */
static void experts(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y, int layer)
{
    if (gemm_experts(f)) {
        experts_gemm(f, y, layer);
        return;
    }
    struct scratch *s = &f->s;
    const uint32_t latent = RF_NEMOCHONK_LATENT;
    const uint32_t ff = RF_NEMOCHONK_EXPERT_FF;
    const size_t up_stride = (size_t)ff * rf_qtype_row_bytes(RF_MXFP4, latent);
    const size_t down_stride = (size_t)latent * rf_qtype_row_bytes(RF_MXFP4, ff);
    const float *in = product_input(f, RF_MXFP4, latent, s->latent, f->n);
    for (uint32_t t = 0; t < f->n; t++) {
        LAUNCH(f, rf_moe_matvec_mxfp4(y->up_exps.data, up_stride, ff, latent,
                                      s->ids + (size_t)t * USED, USED, in + (size_t)t * latent, 0,
                                      s->ff + (size_t)t * UP_ROWS, f->stream));
    }
    trace(f, "ffn_moe_up", layer, s->ff, UP_ROWS, f->n);
    LAUNCH(f, rf_nemochonk_relu2(s->ff, UP_ROWS * f->n, RF_NEMOCHONK_RELU_CLAMP, f->stream));
    trace(f, "ffn_moe_relu_sqr", layer, s->ff, UP_ROWS, f->n);
    in = product_input(f, RF_MXFP4, UP_ROWS, s->ff, f->n);
    for (uint32_t t = 0; t < f->n; t++) {
        LAUNCH(f, rf_moe_matvec_sum_mxfp4(y->down_exps.data, down_stride, latent, ff,
                                          s->ids + (size_t)t * USED, s->weights + (size_t)t * USED,
                                          USED, in + (size_t)t * UP_ROWS,
                                          s->routed + (size_t)t * latent, f->stream));
    }
    trace(f, "ffn_moe_out", layer, s->routed, latent, f->n);
}

/* The latent MoE: experts on shortcut, the shared expert on x, their sum into f->s.out. */
static void moe(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y, int layer)
{
    struct scratch *s = &f->s;
    const struct rf_nemochonk_model *m = f->m;
    const uint32_t n = f->n;
    product(f, &y->router, s->shortcut, s->router);
    LAUNCH(f, rf_nemochonk_route(s->router, y->router_bias, RF_NEMOCHONK_EXPERTS, USED,
                                 m->bias_on_logits, n, s->probs, s->ids, f->stream));
    trace(f, "ffn_moe_probs", layer, s->probs, RF_NEMOCHONK_EXPERTS, n);
    trace(f, "ffn_moe_topk", layer, s->ids, USED, n);
    LAUNCH(f, rf_nemochonk_route_weights(s->probs, RF_NEMOCHONK_EXPERTS, s->ids, USED, n,
                                         m->expert_scale, s->weights, f->stream));
    trace(f, "ffn_moe_weights_scaled", layer, s->weights, USED, n);

    product(f, &y->latent_down, s->shortcut, s->latent);
    experts(f, y, layer);
    LAUNCH(f, rf_rms_norm(s->routed, y->routed_norm, n, RF_NEMOCHONK_LATENT, m->rms_eps, s->routed,
                          f->stream));

    product(f, &y->up, s->x, s->ff);
    LAUNCH(f, rf_nemochonk_relu2(s->ff, RF_NEMOCHONK_EXPERT_FF * n, RF_NEMOCHONK_RELU_CLAMP,
                                 f->stream));
    product(f, &y->down, s->ff, s->extra);
    product(f, &y->latent_up, s->routed, s->out);
    LAUNCH(f, rf_add(s->extra, s->out, HIDDEN * n, s->out, f->stream));
}

static void dense_ffn(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y)
{
    struct scratch *s = &f->s;
    product(f, &y->up, s->x, s->ff);
    LAUNCH(f, rf_nemochonk_relu2(s->ff, RF_NEMOCHONK_DENSE_FF * f->n, RF_NEMOCHONK_RELU_CLAMP,
                                 f->stream));
    product(f, &y->down, s->ff, s->out);
}

static void block(struct rf_nemochonk_forward *f, int layer)
{
    const struct rf_nemochonk_layer *y = &f->m->layers[layer];
    struct layer_state *st = &f->layers[layer];
    struct scratch *s = &f->s;
    /* the MoE's router and latent read the streams before the mixer's write */
    const struct rf_nemochonk_read reads[] = {
        {.weights = y->hc_attn.read, .norm = y->attn_norm, .y = s->x},
        {.weights = y->hc_moe_read, .norm = y->pre_exp_norm, .y = s->shortcut},
    };
    read_streams(f, s->streams, f->n, reads, y->ffn == RF_NEMOCHONK_FFN_MOE ? 2 : 1);
    trace(f, "attn_norm", layer, s->x, HIDDEN, f->n);
    if (y->attention) {
        attention(f, y, st, layer);
    } else {
        gdp(f, y, st);
    }
    write_streams(f, &y->hc_attn, s->out);
    if (y->ffn != RF_NEMOCHONK_FFN_NONE) {
        const struct rf_nemochonk_read read = {
            .weights = y->hc_ffn.read, .norm = y->ffn_norm, .y = s->x};
        read_streams(f, s->streams, f->n, &read, 1);
        if (y->ffn == RF_NEMOCHONK_FFN_MOE) {
            moe(f, y, layer);
        } else {
            dense_ffn(f, y);
        }
        write_streams(f, &y->hc_ffn, s->out);
    }
    trace(f, "l_out", layer, s->streams, WIDE, f->n);
}

/* The tokens' embeddings into the streams, each copied to all three. */
static bool embed(struct rf_nemochonk_forward *f, const int32_t *tokens)
{
    for (uint32_t t = 0; t < f->n; t++) {
        if (!rf_dequantize_row(RF_Q8_0, f->m->token_embd, (size_t)tokens[t], HIDDEN,
                               f->host_embd)) {
            return false;
        }
        float *wide = f->host_wide + (size_t)t * WIDE;
        for (size_t i = 0; i < HIDDEN; i++) {
            for (size_t s = 0; s < RF_NEMOCHONK_STREAMS; s++) {
                wide[i * RF_NEMOCHONK_STREAMS + s] = f->host_embd[i];
            }
        }
    }
    LAUNCH(f, hipMemcpyAsync(f->s.streams, f->host_wide, (size_t)f->n * WIDE * sizeof(float),
                             hipMemcpyHostToDevice, f->stream));
    return true;
}

/* The final read and the output for the last `rows` tokens of the pass. */
static void output(struct rf_nemochonk_forward *f, uint32_t rows, float *logits, int32_t *argmax)
{
    struct scratch *s = &f->s;
    const struct rf_nemochonk_read read = {
        .weights = f->m->hc_head_read, .norm = f->m->output_norm, .y = s->x};
    read_streams(f, s->streams + (size_t)(f->n - rows) * WIDE, rows, &read, 1);
    trace(f, "result_norm", -1, s->x, HIDDEN, rows);
    if (logits == nullptr && argmax == nullptr) {
        return;
    }
    const uint32_t n = f->n;
    f->n = rows;
    product(f, &f->m->output, s->x, s->logits);
    f->n = n;
    trace(f, "result_output", -1, s->logits, RF_NEMOCHONK_VOCAB, rows);
    if (logits != nullptr) {
        LAUNCH(f,
               hipMemcpyAsync(logits, s->logits, (size_t)rows * RF_NEMOCHONK_VOCAB * sizeof(float),
                              hipMemcpyDeviceToHost, f->stream));
    }
    if (argmax != nullptr) {
        LAUNCH(f, rf_argmax_rows(s->logits, rows, RF_NEMOCHONK_VOCAB, RF_NEMOCHONK_VOCAB, s->argmax,
                                 f->stream));
        LAUNCH(f, hipMemcpyAsync(argmax, s->argmax, rows * sizeof *argmax, hipMemcpyDeviceToHost,
                                 f->stream));
    }
}

/* n tokens at the next positions; the output for all of them (all) or the last. */
static bool run(struct rf_nemochonk_forward *f, const int32_t *tokens, uint32_t n, bool all,
                float *logits, int32_t *argmax)
{
    if (!f->ok || n == 0 || n > f->s.tokens || (all && n > RF_BATCH_MAX) ||
        n > f->o.max_context - f->position) {
        return false;
    }
    for (uint32_t t = 0; t < n; t++) {
        if (tokens[t] < 0 || tokens[t] >= RF_NEMOCHONK_VOCAB) {
            return false;
        }
    }
    f->n = n;
    if (!embed(f, tokens)) {
        return false;
    }
    for (int layer = 0; layer < RF_NEMOCHONK_LAYERS; layer++) {
        block(f, layer);
    }
    output(f, all ? n : 1, logits, argmax);
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->position += n;
    }
    return f->ok;
}

bool rf_nemochonk_forward_token(struct rf_nemochonk_forward *f, int32_t token, float *logits,
                                int32_t *argmax)
{
    return run(f, &token, 1, true, logits, argmax);
}

bool rf_nemochonk_forward_batch(struct rf_nemochonk_forward *f, const int32_t *tokens, uint32_t n,
                                float *logits, int32_t *argmax)
{
    return run(f, tokens, n, true, logits, argmax);
}

bool rf_nemochonk_forward_prefill(struct rf_nemochonk_forward *f, const int32_t *tokens, uint32_t n,
                                  float *logits, int32_t *argmax)
{
    return run(f, tokens, n, false, logits, argmax);
}

bool rf_nemochonk_forward_prompt(struct rf_nemochonk_forward *f, const int32_t *tokens, size_t n,
                                 float *logits, int32_t *argmax)
{
    if (n == 0) {
        return false;
    }
    for (size_t at = 0; at < n;) {
        const size_t left = n - at;
        const uint32_t take = left < f->s.tokens ? (uint32_t)left : f->s.tokens;
        const bool last = take == left;
        if (!run(f, tokens + at, take, false, last ? logits : nullptr, last ? argmax : nullptr)) {
            return false;
        }
        at += take;
    }
    return true;
}

/* ------------------------------------------------------------------- state */

uint32_t rf_nemochonk_forward_position(const struct rf_nemochonk_forward *f)
{
    return f->position;
}

bool rf_nemochonk_forward_reset(struct rf_nemochonk_forward *f)
{
    /* after a failed call too: nothing of what it left is kept */
    f->ok = RF_HIP_CHECK(hipMemsetAsync(f->state, 0, f->state_bytes, f->stream)) &&
            RF_HIP_CHECK(hipStreamSynchronize(f->stream));
    f->position = 0;
    for (int k = 0; k < RF_NEMOCHONK_SNAPSHOTS; k++) {
        f->snaps[k].position = UINT32_MAX;
    }
    return f->ok;
}

/* The states to snapshot sn (to_snapshot) or back from it. */
static void copy_snapshot(struct rf_nemochonk_forward *f, const struct snapshot *sn,
                          bool to_snapshot)
{
    void *to = to_snapshot ? sn->state : f->state;
    const void *from = to_snapshot ? f->state : sn->state;
    LAUNCH(f, hipMemcpyAsync(to, from, f->state_bytes, hipMemcpyDeviceToDevice, f->stream));
    LAUNCH(f, hipStreamSynchronize(f->stream));
}

bool rf_nemochonk_forward_save(struct rf_nemochonk_forward *f, uint32_t snapshot)
{
    if (!f->ok || snapshot >= RF_NEMOCHONK_SNAPSHOTS) {
        return false;
    }
    struct snapshot *sn = &f->snaps[snapshot];
    copy_snapshot(f, sn, true);
    sn->position = f->ok ? f->position : UINT32_MAX;
    return f->ok;
}

bool rf_nemochonk_forward_restore(struct rf_nemochonk_forward *f, uint32_t snapshot)
{
    if (!f->ok || snapshot >= RF_NEMOCHONK_SNAPSHOTS) {
        return false;
    }
    const struct snapshot *sn = &f->snaps[snapshot];
    if (sn->position == UINT32_MAX || sn->position > f->position) {
        return false;
    }
    copy_snapshot(f, sn, false);
    f->position = sn->position;
    for (int k = 0; k < RF_NEMOCHONK_SNAPSHOTS; k++) { /* those after it are of what went */
        if (f->snaps[k].position != UINT32_MAX && f->snaps[k].position > f->position) {
            f->snaps[k].position = UINT32_MAX;
        }
    }
    return f->ok;
}

uint32_t rf_nemochonk_forward_saved(const struct rf_nemochonk_forward *f, uint32_t snapshot)
{
    return snapshot < RF_NEMOCHONK_SNAPSHOTS ? f->snaps[snapshot].position : UINT32_MAX;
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
    const size_t tokens = s->tokens;
    const size_t state_at = (c->used + 255) & ~(size_t)255; /* take's alignment */
    for (int i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
        struct layer_state *st = &f->layers[i];
        if (!f->m->layers[i].attention) {
            st->conv = take(c, CONV_STATE, sizeof(float));
            st->delta = take(c, DELTA_STATE, sizeof(float));
        }
    }
    f->state = c->base != nullptr ? c->base + state_at : nullptr;
    f->state_bytes = c->used - state_at;
    for (int k = 0; k < RF_NEMOCHONK_SNAPSHOTS; k++) {
        f->snaps[k].state = take(c, f->state_bytes, 1);
    }
    for (int i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
        struct layer_state *st = &f->layers[i];
        if (f->m->layers[i].attention) {
            st->k = take(c, context * RF_NEMOCHONK_HEAD_DIM, sizeof(uint16_t));
            st->v = take(c, context * RF_NEMOCHONK_HEAD_DIM, sizeof(uint16_t));
        }
    }
    s->streams = take(c, tokens * WIDE, sizeof(float));
    s->x = take(c, tokens * HIDDEN, sizeof(float));
    s->shortcut = take(c, tokens * HIDDEN, sizeof(float));
    s->out = take(c, tokens * HIDDEN, sizeof(float));
    s->extra = take(c, tokens * HIDDEN, sizeof(float));
    s->qkv = take(c, tokens * RF_NEMOCHONK_SSM_CHANNELS, sizeof(float));
    s->mixed = take(c, tokens * RF_NEMOCHONK_SSM_CHANNELS, sizeof(float));
    s->gates = take(c, tokens * SSM_GATES, sizeof(float));
    s->inner = take(c, tokens * ATTENTION, sizeof(float));
    s->gate = take(c, tokens * RF_NEMOCHONK_SSM_INNER, sizeof(float));
    s->scores = take(
        c, rf_nemochonk_attention_scratch(RF_NEMOCHONK_HEADS, RF_NEMOCHONK_HEAD_DIM, RF_BATCH_MAX),
        sizeof(float));
    s->router = take(c, tokens * RF_NEMOCHONK_EXPERTS, sizeof(float));
    s->probs = take(c, tokens * RF_NEMOCHONK_EXPERTS, sizeof(float));
    s->weights = take(c, tokens * USED, sizeof(float));
    s->ids = take(c, tokens * USED, sizeof(int32_t));
    s->latent = take(c, tokens * RF_NEMOCHONK_LATENT, sizeof(float));
    s->routed = take(c, tokens * RF_NEMOCHONK_LATENT, sizeof(float));
    const size_t chunk = RF_MOE_SORT_MAX_PICKS / USED; /* experts_gemm's */
    s->picked =
        take(c, (tokens < chunk ? tokens : chunk) * USED * RF_NEMOCHONK_LATENT, sizeof(float));
    s->sorted = take(c, 1, sizeof(struct rf_moe_sorted));
    s->ff = take(c, tokens * UP_ROWS, sizeof(float));
    s->rounded = take(c, tokens * ROUNDED_MAX, sizeof(float));
    s->x16 = take(c, tokens * ROUNDED_MAX, sizeof(uint16_t));
    s->logits = take(c, (size_t)RF_BATCH_MAX * RF_NEMOCHONK_VOCAB, sizeof(float));
    s->argmax = take(c, RF_BATCH_MAX, sizeof(int32_t));
}

bool rf_nemochonk_forward_create(const struct rf_nemochonk_model *model,
                                 const struct rf_nemochonk_forward_options *options,
                                 struct rf_nemochonk_forward **out)
{
    if (options->max_context == 0 || options->max_tokens == 0) {
        return false;
    }
    struct rf_nemochonk_forward *f = calloc(1, sizeof *f);
    if (f == nullptr) {
        return false;
    }
    f->m = model;
    f->o = *options;
    f->ok = true;
    f->s.tokens = options->max_tokens > RF_BATCH_MAX ? options->max_tokens : RF_BATCH_MAX;
    f->host_embd = malloc(HIDDEN * sizeof(float));
    f->host_wide = malloc((size_t)f->s.tokens * WIDE * sizeof(float));
    struct carve c = {0};
    lay_out(f, &c);
    f->device_size = c.used;
    if (f->host_embd == nullptr || f->host_wide == nullptr ||
        !RF_HIP_CHECK(hipStreamCreate(&f->stream)) ||
        !RF_HIP_CHECK(hipMalloc(&f->device, f->device_size)) ||
        !RF_HIP_CHECK(hipMemsetAsync(f->device, 0, f->device_size, f->stream)) ||
        !RF_HIP_CHECK(hipStreamSynchronize(f->stream))) {
        rf_nemochonk_forward_free(f);
        return false;
    }
    c = (struct carve){.base = f->device};
    lay_out(f, &c);
    for (int k = 0; k < RF_NEMOCHONK_SNAPSHOTS; k++) {
        f->snaps[k].position = UINT32_MAX;
    }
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
