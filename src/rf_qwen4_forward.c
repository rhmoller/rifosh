#include "rf_qwen4_forward.h"

#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_model.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_qwen4.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static_assert(RF_QWEN4_PLE_CONV + 0 == RF_QWEN4_PLE_TAPS + 0 &&
              RF_QWEN4_PLE_HISTORY + 0 == RF_QWEN4_PLE_HIST + 0);
static_assert(RF_QWEN4_EXPERTS_USED + 0 <= RF_QWEN4_ROUTE_MAX_USED + 0);

enum {
    HIDDEN = RF_QWEN4_HIDDEN,
    HC = RF_QWEN4_HC,
    WIDTH = RF_QWEN4_HC_WIDTH,
    RANK = RF_QWEN4_HC_RANK,
    USED = RF_QWEN4_EXPERTS_USED,
    FF = RF_QWEN4_EXPERT_FF,
    KV_WIDTH = RF_QWEN4_KV_HEADS * RF_QWEN4_HEAD_DIM,
    Q_WIDTH = RF_QWEN4_HEADS * RF_QWEN4_HEAD_DIM,
    SSM_STATE = RF_QWEN4_SSM_V_HEADS * RF_QWEN4_SSM_DIM * RF_QWEN4_SSM_DIM,
    CONV_STATE = RF_QWEN4_SSM_QKV * (RF_QWEN4_SSM_CONV - 1),
    ROUNDED_MAX = WIDTH, /* the widest product input: the mixer's down (8192), 8 x 512 */
};

/* Device scratch for one token. */
struct scratch {
    float *rounded;
    float *xn, *down, *lo, *inject_attn, *inject_ffn, *gate, *mixed, *block;
    /* DeltaNet */
    float *qkvz, *conv, *qk, *ba, *beta, *g, *delta, *normed, *gated;
    /* attention */
    float *q_full, *q, *k, *v, *scores, *attn;
    /* MoE */
    float *logits, *probs, *weights, *e_gate, *e_up, *e_act, *e_down, *moe;
    float *s_gate, *s_up, *s_act, *s_down, *s_router;
    int32_t *ids;
    /* PLE */
    float *ple_emb, *ple_key, *ple_value, *key_n, *query_n, *ple_gate, *ple_gated, *ple_normed,
        *ple_conv;
    /* output */
    float *out_logits;
    int32_t *argmax;
};

struct rf_qwen4_forward {
    const struct rf_qwen4_model *m;
    struct rf_qwen4_forward_options o;
    hipStream_t stream;
    bool stream_made;
    bool ok;
    uint32_t pos;
    int32_t *tokens; /* host: the sequence so far, for the PLE's n-grams */

    void *state_block; /* everything below, in one allocation */
    size_t state_bytes;
    float *res;                           /* WIDTH: the 4 residual streams */
    float *conv_history[RF_QWEN4_LAYERS]; /* DeltaNet: 8192 x 3 */
    float *ssm_state[RF_QWEN4_LAYERS];    /* DeltaNet: 32 x 128 x 128 */
    uint16_t *k_cache[RF_QWEN4_LAYERS];   /* attention: max_context x 512, f16 */
    uint16_t *v_cache[RF_QWEN4_LAYERS];
    float *ple_history; /* WIDTH x 9 */

    void *scratch_block;
    struct scratch s;
    float host_row[HIDDEN]; /* staging for the gathers */
};

static void launch(struct rf_qwen4_forward *f, hipError_t err, const char *what)
{
    if (f->ok && err != hipSuccess) {
        (void)fprintf(stderr, "rifosh: %s failed: %s\n", what, hipGetErrorString(err));
        f->ok = false;
    }
}

#define LAUNCH(f, expr) launch((f), (f)->ok ? (expr) : hipSuccess, #expr)

static void trace(struct rf_qwen4_forward *f, const char *name, int layer, int nth, void *data,
                  size_t count)
{
    if (f->o.trace == nullptr || !f->ok) {
        return;
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->o.trace(f->o.trace_ctx, name, layer, nth, data, count);
    }
}

/* The input of a product with w, rounded as llama.cpp rounds it if asked: `inputs` inputs of
 * w->k, one after another. */
static const float *product_input(struct rf_qwen4_forward *f, enum rf_qtype type, uint32_t k,
                                  const float *x, uint32_t inputs)
{
    if (!f->o.llama_rounding || type == RF_F32) {
        return x;
    }
    const uint32_t n = k * inputs;
    if (n > ROUNDED_MAX) {
        f->ok = false;
        return x;
    }
    if (type == RF_BF16) {
        LAUNCH(f, rf_qwen4_round_bf16(x, n, f->s.rounded, f->stream));
    } else {
        LAUNCH(f, rf_round_input(type, x, n, f->s.rounded, f->stream));
    }
    return f->s.rounded;
}

/* y = W x for a dense weight. */
static void product(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x, float *y)
{
    const float *in = product_input(f, w->type, w->k, x, 1);
    switch (w->type) {
    case RF_F32:
        LAUNCH(f, rf_matvec_f32((const float *)(const void *)w->data, w->rows, w->k, in, y,
                                f->stream));
        break;
    case RF_BF16:
        LAUNCH(f, rf_qwen4_matvec_bf16((const uint16_t *)(const void *)w->data, w->rows, w->k, in,
                                       y, f->stream));
        break;
    case RF_Q4_K: {
        const struct rf_q4_k_segment segment = {
            .weights = w->data, .x = in, .y = y, .rows = w->rows};
        LAUNCH(f, rf_matvec_q4_k_segments(&segment, 1, w->k, f->stream));
        break;
    }
    case RF_Q6_K:
        LAUNCH(f, rf_matvec_q6_k(w->data, w->rows, w->k, in, y, f->stream));
        break;
    default:
        f->ok = false;
    }
}

/* y[s] = W[ids[s]] x_s for the selected experts: x_stride 0 shares one input, w->k gives each
 * its own. */
static void experts(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x,
                    size_t x_stride, float *y)
{
    const float *in = product_input(f, w->type, w->k, x, x_stride == 0 ? 1 : USED);
    const size_t stride = (size_t)w->rows * rf_qtype_row_bytes(w->type, w->k);
    if (w->type == RF_Q4_K) {
        LAUNCH(f, rf_moe_matvec_q4_k(w->data, stride, w->rows, w->k, f->s.ids, USED, in, x_stride,
                                     y, f->stream));
    } else {
        LAUNCH(f, rf_qwen4_moe_matvec_q6_k(w->data, stride, w->rows, w->k, f->s.ids, USED, in,
                                           x_stride, y, f->stream));
    }
}

/* Grouped RMS norm: each of the HC streams of x (HIDDEN apart) by its own part of weight. */
static void grouped_norm(struct rf_qwen4_forward *f, const float *x, const float *weight, float *y)
{
    LAUNCH(f, rf_qwen4_norm(x, HIDDEN, weight, HIDDEN, HC, HIDDEN, f->m->rms_eps, 1.0f, y, HIDDEN,
                            f->stream));
}

/* A hyper-connection mixer of the residual: into s.mixed, and inject (if not null). */
static void hc_mix(struct rf_qwen4_forward *f, const struct rf_qwen4_hc *hc, int layer, int nth,
                   float *inject)
{
    struct scratch *s = &f->s;
    grouped_norm(f, f->res, hc->norm, s->xn);
    trace(f, "hc_norm", layer, nth, s->xn, WIDTH);
    product(f, &hc->down, s->xn, s->down);
    const uint32_t n_inject = inject != nullptr ? HC : 0;
    LAUNCH(f, rf_qwen4_hc_low(s->down, RANK, n_inject, HC, s->lo, inject, f->stream));
    if (inject != nullptr) {
        trace(f, "hc_inject", layer, nth, inject, HC);
    }
    product(f, &hc->up, s->lo, s->gate);
    trace(f, "hc_gate", layer, nth, s->gate, WIDTH);
    LAUNCH(f, rf_qwen4_hc_pre(s->xn, s->gate, HIDDEN, HC, s->mixed, f->stream));
    if (layer >= 0) { /* the final mixer's is "result_norm" */
        trace(f, "hc_mixed", layer, nth, s->mixed, HIDDEN);
    }
}

static void deltanet(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = RF_QWEN4_SSM_DIM;
    const uint32_t qk_heads = 2 * RF_QWEN4_SSM_K_HEADS;
    product(f, &y->qkv_gate, s->mixed, s->qkvz);
    trace(f, "linear_attn_qkvz", il, 0, s->qkvz, RF_QWEN4_SSM_QKV + RF_QWEN4_SSM_INNER);
    LAUNCH(f, rf_qwen4_ssm_conv(s->qkvz, y->ssm_conv, f->conv_history[il], RF_QWEN4_SSM_QKV,
                                s->conv, f->stream));
    trace(f, "conv_output_silu", il, 0, s->conv, RF_QWEN4_SSM_QKV);
    /* q and k: L2 norms per head (rms_norm with eps / 128, times 1 / sqrt(128)) */
    LAUNCH(f, rf_qwen4_norm(s->conv, dim, nullptr, 0, qk_heads, dim, f->m->rms_eps / (float)dim,
                            1.0f / sqrtf((float)dim), s->qk, dim, f->stream));
    const size_t half = (size_t)RF_QWEN4_SSM_K_HEADS * dim;
    trace(f, "q_conv_predelta", il, 0, s->qk, half);
    trace(f, "k_conv_predelta", il, 0, s->qk + half, half);
    product(f, &y->beta_alpha, s->mixed, s->ba);
    trace(f, "beta_alpha", il, 0, s->ba, (size_t)2 * RF_QWEN4_SSM_V_HEADS);
    LAUNCH(f, rf_qwen4_ssm_gates(s->ba, y->ssm_dt, y->ssm_a, RF_QWEN4_SSM_V_HEADS, s->beta, s->g,
                                 f->stream));
    trace(f, "beta_sigmoid", il, 0, s->beta, RF_QWEN4_SSM_V_HEADS);
    trace(f, "gate", il, 0, s->g, RF_QWEN4_SSM_V_HEADS);
    LAUNCH(f, rf_qwen4_delta(s->qk, s->qk + half, s->conv + 2 * half, s->g, s->beta,
                             RF_QWEN4_SSM_K_HEADS, RF_QWEN4_SSM_V_HEADS, f->ssm_state[il], s->delta,
                             f->stream));
    trace(f, "attn_output", il, 0, s->delta, RF_QWEN4_SSM_INNER);
    LAUNCH(f, rf_qwen4_norm(s->delta, dim, y->ssm_norm, 0, RF_QWEN4_SSM_V_HEADS, dim, f->m->rms_eps,
                            1.0f, s->normed, dim, f->stream));
    LAUNCH(f, rf_qwen4_mul_sigmoid(s->normed, s->qkvz + RF_QWEN4_SSM_QKV, dim, RF_QWEN4_SSM_V_HEADS,
                                   dim, s->gated, f->stream));
    trace(f, "final_output", il, 0, s->gated, RF_QWEN4_SSM_INNER);
    product(f, &y->ssm_out, s->gated, s->block);
    trace(f, "linear_attn_out", il, 0, s->block, HIDDEN);
}

static void attention(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = RF_QWEN4_HEAD_DIM;
    product(f, &y->q, s->mixed, s->q_full);
    trace(f, "Qcur_full", il, 0, s->q_full, (size_t)2 * Q_WIDTH);
    LAUNCH(f, rf_qwen4_norm(s->q_full, (size_t)2 * dim, y->q_norm, 0, RF_QWEN4_HEADS, dim,
                            f->m->rms_eps, 1.0f, s->q, dim, f->stream));
    trace(f, "Qcur_normed", il, 0, s->q, Q_WIDTH);
    product(f, &y->k, s->mixed, s->k);
    trace(f, "Kcur", il, 0, s->k, KV_WIDTH);
    product(f, &y->v, s->mixed, s->v);
    trace(f, "Vcur", il, 0, s->v, KV_WIDTH);
    LAUNCH(f, rf_qwen4_norm(s->k, dim, y->k_norm, 0, RF_QWEN4_KV_HEADS, dim, f->m->rms_eps, 1.0f,
                            s->k, dim, f->stream));
    trace(f, "Kcur_normed", il, 0, s->k, KV_WIDTH);
    LAUNCH(f, rf_qwen4_rope(s->q, RF_QWEN4_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->pos, f->m->rope_base,
                            f->stream));
    trace(f, "Qcur", il, 0, s->q, Q_WIDTH);
    LAUNCH(f, rf_qwen4_rope(s->k, RF_QWEN4_KV_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->pos,
                            f->m->rope_base, f->stream));
    trace(f, "Kcur", il, 1, s->k, KV_WIDTH);
    LAUNCH(f, rf_store_kv(s->k, s->v, KV_WIDTH, f->k_cache[il], f->v_cache[il], f->pos, f->stream));
    LAUNCH(f, rf_qwen4_attention(s->q, f->k_cache[il], f->v_cache[il], RF_QWEN4_HEADS,
                                 RF_QWEN4_KV_HEADS, dim, f->pos + 1, 1.0f / sqrtf((float)dim),
                                 s->scores, s->attn, f->stream));
    trace(f, "attn_pregate", il, 0, s->attn, Q_WIDTH);
    LAUNCH(f, rf_qwen4_mul_sigmoid(s->attn, s->q_full + dim, (size_t)2 * dim, RF_QWEN4_HEADS, dim,
                                   s->attn, f->stream));
    trace(f, "attn_gated", il, 0, s->attn, Q_WIDTH);
    product(f, &y->o, s->attn, s->block);
    trace(f, "attn_output", il, 0, s->block, HIDDEN);
}

static void moe(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    product(f, &y->router, s->mixed, s->logits);
    trace(f, "ffn_moe_logits", il, 0, s->logits, RF_QWEN4_EXPERTS);
    LAUNCH(f, rf_qwen4_route(s->logits, RF_QWEN4_EXPERTS, USED, s->probs, s->ids, s->weights,
                             f->stream));
    trace(f, "ffn_moe_probs", il, 0, s->probs, RF_QWEN4_EXPERTS);
    trace(f, "ffn_moe_topk", il, 0, s->ids, USED);
    trace(f, "ffn_moe_weights_norm", il, 0, s->weights, USED);
    experts(f, &y->gate_exps, s->mixed, 0, s->e_gate);
    trace(f, "ffn_moe_gate", il, 0, s->e_gate, (size_t)USED * FF);
    experts(f, &y->up_exps, s->mixed, 0, s->e_up);
    trace(f, "ffn_moe_up", il, 0, s->e_up, (size_t)USED * FF);
    LAUNCH(f, rf_qwen4_swiglu(s->e_gate, s->e_up, USED * FF, s->e_act, f->stream));
    trace(f, "ffn_moe_swiglu", il, 0, s->e_act, (size_t)USED * FF);
    experts(f, &y->down_exps, s->e_act, FF, s->e_down);
    trace(f, "ffn_moe_down", il, 0, s->e_down, (size_t)USED * HIDDEN);
    LAUNCH(f, rf_moe_weighted_sum(s->e_down, s->weights, USED, HIDDEN, 1, s->moe, f->stream));
    trace(f, "ffn_moe_out", il, 0, s->moe, HIDDEN);

    product(f, &y->shared_gate, s->mixed, s->s_gate);
    trace(f, "ffn_gate", il, 0, s->s_gate, RF_QWEN4_SHARED_FF);
    product(f, &y->shared_up, s->mixed, s->s_up);
    trace(f, "ffn_up", il, 0, s->s_up, RF_QWEN4_SHARED_FF);
    LAUNCH(f, rf_qwen4_swiglu(s->s_gate, s->s_up, RF_QWEN4_SHARED_FF, s->s_act, f->stream));
    trace(f, "ffn_swiglu", il, 0, s->s_act, RF_QWEN4_SHARED_FF);
    product(f, &y->shared_down, s->s_act, s->s_down);
    trace(f, "ffn_shexp", il, 0, s->s_down, HIDDEN);
    LAUNCH(f, rf_matvec_f32(y->shared_router, 1, HIDDEN, s->mixed, s->s_router, f->stream));
    trace(f, "shared_expert_gate", il, 0, s->s_router, 1);
    LAUNCH(f, rf_qwen4_ffn_out(s->moe, s->s_down, s->s_router, HIDDEN, s->block, f->stream));
    trace(f, "ffn_out", il, 0, s->block, HIDDEN);
}

/* Gathers rows of a host table (row_bytes each, `type`) into the device buffer, n floats a
 * row, through the staging row. */
static void gather(struct rf_qwen4_forward *f, const uint8_t *table, enum rf_qtype type,
                   size_t row_bytes, const uint32_t *rows, uint32_t count, uint32_t n, float *dst)
{
    float *host = f->host_row;
    for (uint32_t r = 0; r < count; r++) {
        if (!rf_dequantize(type, table + (size_t)rows[r] * row_bytes,
                           n / rf_qtype_block_weights(type), host + (size_t)r * n)) {
            f->ok = false;
        }
    }
    /* synchronous: the staging row is reused by the next gather */
    LAUNCH(f, hipMemcpy(dst, host, (size_t)count * n * sizeof(float), hipMemcpyHostToDevice));
}

static void ple(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_model *m = f->m;
    const struct rf_qwen4_layer *y = &m->layers[il];
    struct scratch *s = &f->s;
    uint32_t rows[RF_QWEN4_PLE_HEADS];
    rf_qwen4_ple_rows(m, f->tokens, f->pos, rows);
    static_assert(RF_QWEN4_PLE_HEADS * RF_QWEN4_PLE_DIM == HIDDEN);
    gather(f, m->ple_table, RF_Q5_0, rf_qtype_row_bytes(RF_Q5_0, RF_QWEN4_PLE_DIM), rows,
           RF_QWEN4_PLE_HEADS, RF_QWEN4_PLE_DIM, s->ple_emb);
    trace(f, "ple_embd", -1, 0, s->ple_emb, HIDDEN);
    product(f, &y->ple_key, s->ple_emb, s->ple_key);
    product(f, &y->ple_value, s->ple_emb, s->ple_value);
    grouped_norm(f, s->ple_key, y->ple_norm_key, s->key_n);
    grouped_norm(f, f->res, y->ple_norm_query, s->query_n);
    LAUNCH(f, rf_qwen4_ple_gate(s->key_n, s->query_n, s->ple_value, HIDDEN, HC, s->ple_gate,
                                s->ple_gated, f->stream));
    trace(f, "ple_gate", il, 0, s->ple_gate, HC);
    trace(f, "ple_gated_value", il, 0, s->ple_gated, WIDTH);
    grouped_norm(f, s->ple_gated, y->ple_norm_conv, s->ple_normed);
    LAUNCH(f, rf_qwen4_ple_conv(s->ple_normed, y->ple_conv, f->ple_history, s->ple_gated, WIDTH,
                                f->o.llama_rounding, s->ple_conv, f->res, f->stream));
    trace(f, "ple_conv_out", il, 0, s->ple_conv, WIDTH);
}

static void output(struct rf_qwen4_forward *f, float *logits, int32_t *argmax)
{
    struct scratch *s = &f->s;
    hc_mix(f, &f->m->hc_head, -1, 0, nullptr);
    trace(f, "result_norm", -1, 0, s->mixed, HIDDEN);
    if (logits == nullptr && argmax == nullptr) {
        return;
    }
    product(f, &f->m->output, s->mixed, s->out_logits);
    trace(f, "result_output", -1, 0, s->out_logits, RF_QWEN4_VOCAB);
    if (argmax != nullptr) {
        LAUNCH(f, rf_argmax_rows(s->out_logits, 1, RF_QWEN4_VOCAB, RF_QWEN4_VOCAB, s->argmax,
                                 f->stream));
        LAUNCH(f,
               hipMemcpyAsync(argmax, s->argmax, sizeof *argmax, hipMemcpyDeviceToHost, f->stream));
    }
    if (logits != nullptr) {
        LAUNCH(f, hipMemcpyAsync(logits, s->out_logits, RF_QWEN4_VOCAB * sizeof *logits,
                                 hipMemcpyDeviceToHost, f->stream));
    }
}

bool rf_qwen4_forward_token(struct rf_qwen4_forward *f, int32_t token, float *logits,
                            int32_t *argmax)
{
    if (!f->ok || token < 0 || token >= RF_QWEN4_VOCAB || f->pos >= f->o.max_context) {
        return false;
    }
    const struct rf_qwen4_model *m = f->m;
    struct scratch *s = &f->s;
    f->tokens[f->pos] = token;

    const uint32_t row = (uint32_t)token;
    gather(f, m->token_embd, RF_Q4_K, rf_qtype_row_bytes(RF_Q4_K, HIDDEN), &row, 1, HIDDEN,
           s->block);
    trace(f, "model.input_embed", -1, 0, s->block, HIDDEN);
    for (uint32_t h = 0; h < HC; h++) {
        LAUNCH(f, hipMemcpyAsync(f->res + (size_t)h * HIDDEN, s->block, HIDDEN * sizeof(float),
                                 hipMemcpyDeviceToDevice, f->stream));
    }
    trace(f, "hc_init", -1, 0, f->res, WIDTH);

    for (int il = 0; il < RF_QWEN4_LAYERS && f->ok; il++) {
        if (il == RF_QWEN4_PLE_LAYER) {
            ple(f, il);
        }
        hc_mix(f, &m->layers[il].hc_attn, il, 0, s->inject_attn);
        if (m->layers[il].attention) {
            attention(f, il);
        } else {
            deltanet(f, il);
        }
        LAUNCH(f, rf_qwen4_hc_post(s->block, s->inject_attn, HIDDEN, HC, f->res, f->stream));
        trace(f, "hc_combine", il, 0, f->res, WIDTH);
        hc_mix(f, &m->layers[il].hc_ffn, il, 1, s->inject_ffn);
        moe(f, il);
        LAUNCH(f, rf_qwen4_hc_post(s->block, s->inject_ffn, HIDDEN, HC, f->res, f->stream));
        trace(f, "l_last", il, 0, f->res, WIDTH);
    }
    output(f, logits, argmax);
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->pos++;
    }
    return f->ok;
}

/* ------------------------------------------------------------------- setup */

/* Hands out 256-byte aligned pieces of a block, or counts them (base null). */
struct carver {
    uint8_t *base;
    size_t used;
};

static void *carve(struct carver *c, size_t bytes)
{
    void *p = c->base != nullptr ? c->base + c->used : nullptr;
    c->used += (bytes + 255) & ~(size_t)255;
    return p;
}

#define FLOATS(c, n) ((float *)carve((c), (size_t)(n) * sizeof(float)))

static void carve_state(struct rf_qwen4_forward *f, struct carver *c)
{
    const size_t kv = (size_t)f->o.max_context * KV_WIDTH;
    f->res = FLOATS(c, WIDTH);
    for (int il = 0; il < RF_QWEN4_LAYERS; il++) {
        if (f->m->layers[il].attention) {
            f->k_cache[il] = carve(c, kv * sizeof(uint16_t));
            f->v_cache[il] = carve(c, kv * sizeof(uint16_t));
        } else {
            f->conv_history[il] = FLOATS(c, CONV_STATE);
            f->ssm_state[il] = FLOATS(c, SSM_STATE);
        }
    }
    f->ple_history = FLOATS(c, (size_t)WIDTH * RF_QWEN4_PLE_HISTORY);
}

static void carve_scratch(struct rf_qwen4_forward *f, struct carver *c)
{
    struct scratch *s = &f->s;
    s->rounded = FLOATS(c, ROUNDED_MAX);
    s->xn = FLOATS(c, WIDTH);
    s->down = FLOATS(c, RANK + HC);
    s->lo = FLOATS(c, RANK);
    s->inject_attn = FLOATS(c, HC);
    s->inject_ffn = FLOATS(c, HC);
    s->gate = FLOATS(c, WIDTH);
    s->mixed = FLOATS(c, HIDDEN);
    s->block = FLOATS(c, HIDDEN);
    s->qkvz = FLOATS(c, RF_QWEN4_SSM_QKV + RF_QWEN4_SSM_INNER);
    s->conv = FLOATS(c, RF_QWEN4_SSM_QKV);
    s->qk = FLOATS(c, 2 * RF_QWEN4_SSM_K_HEADS * RF_QWEN4_SSM_DIM);
    s->ba = FLOATS(c, 2 * RF_QWEN4_SSM_V_HEADS);
    s->beta = FLOATS(c, RF_QWEN4_SSM_V_HEADS);
    s->g = FLOATS(c, RF_QWEN4_SSM_V_HEADS);
    s->delta = FLOATS(c, RF_QWEN4_SSM_INNER);
    s->normed = FLOATS(c, RF_QWEN4_SSM_INNER);
    s->gated = FLOATS(c, RF_QWEN4_SSM_INNER);
    s->q_full = FLOATS(c, 2 * Q_WIDTH);
    s->q = FLOATS(c, Q_WIDTH);
    s->k = FLOATS(c, KV_WIDTH);
    s->v = FLOATS(c, KV_WIDTH);
    s->scores = FLOATS(c, (size_t)RF_QWEN4_HEADS * f->o.max_context);
    s->attn = FLOATS(c, Q_WIDTH);
    s->logits = FLOATS(c, RF_QWEN4_EXPERTS);
    s->probs = FLOATS(c, RF_QWEN4_EXPERTS);
    s->weights = FLOATS(c, USED);
    s->ids = (int32_t *)carve(c, USED * sizeof(int32_t));
    s->e_gate = FLOATS(c, USED * FF);
    s->e_up = FLOATS(c, USED * FF);
    s->e_act = FLOATS(c, USED * FF);
    s->e_down = FLOATS(c, USED * HIDDEN);
    s->moe = FLOATS(c, HIDDEN);
    s->s_gate = FLOATS(c, RF_QWEN4_SHARED_FF);
    s->s_up = FLOATS(c, RF_QWEN4_SHARED_FF);
    s->s_act = FLOATS(c, RF_QWEN4_SHARED_FF);
    s->s_down = FLOATS(c, HIDDEN);
    s->s_router = FLOATS(c, 1);
    s->ple_emb = FLOATS(c, HIDDEN);
    s->ple_key = FLOATS(c, WIDTH);
    s->ple_value = FLOATS(c, HIDDEN);
    s->key_n = FLOATS(c, WIDTH);
    s->query_n = FLOATS(c, WIDTH);
    s->ple_gate = FLOATS(c, HC);
    s->ple_gated = FLOATS(c, WIDTH);
    s->ple_normed = FLOATS(c, WIDTH);
    s->ple_conv = FLOATS(c, WIDTH);
    s->out_logits = FLOATS(c, RF_QWEN4_VOCAB);
    s->argmax = (int32_t *)carve(c, sizeof(int32_t));
}

bool rf_qwen4_forward_reset(struct rf_qwen4_forward *f)
{
    f->ok = f->ok && RF_HIP_CHECK(hipMemsetAsync(f->state_block, 0, f->state_bytes, f->stream)) &&
            RF_HIP_CHECK(hipStreamSynchronize(f->stream));
    f->pos = 0;
    return f->ok;
}

uint32_t rf_qwen4_forward_position(const struct rf_qwen4_forward *f)
{
    return f->pos;
}

bool rf_qwen4_forward_create(const struct rf_qwen4_model *model,
                             const struct rf_qwen4_forward_options *options,
                             struct rf_qwen4_forward **out)
{
    if (options->max_context == 0) {
        return false;
    }
    struct rf_qwen4_forward *f = calloc(1, sizeof *f);
    if (f == nullptr) {
        return false;
    }
    f->m = model;
    f->o = *options;
    f->ok = true;
    f->tokens = calloc(options->max_context, sizeof *f->tokens);
    struct carver state = {0};
    carve_state(f, &state);
    struct carver scratch = {0};
    carve_scratch(f, &scratch);
    f->state_bytes = state.used;
    bool ok = f->tokens != nullptr && RF_HIP_CHECK(hipStreamCreate(&f->stream));
    f->stream_made = ok;
    ok = ok && RF_HIP_CHECK(hipMalloc(&f->state_block, state.used)) &&
         RF_HIP_CHECK(hipMalloc(&f->scratch_block, scratch.used));
    if (!ok) {
        rf_qwen4_forward_free(f);
        return false;
    }
    state = (struct carver){.base = f->state_block};
    carve_state(f, &state);
    scratch = (struct carver){.base = f->scratch_block};
    carve_scratch(f, &scratch);
    if (!rf_qwen4_forward_reset(f)) {
        rf_qwen4_forward_free(f);
        return false;
    }
    *out = f;
    return true;
}

void rf_qwen4_forward_free(struct rf_qwen4_forward *f)
{
    if (f == nullptr) {
        return;
    }
    if (f->state_block != nullptr) {
        (void)RF_HIP_CHECK(hipFree(f->state_block));
    }
    if (f->scratch_block != nullptr) {
        (void)RF_HIP_CHECK(hipFree(f->scratch_block));
    }
    if (f->stream_made) {
        (void)RF_HIP_CHECK(hipStreamDestroy(f->stream));
    }
    free(f->tokens);
    free(f);
}
