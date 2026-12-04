#include "rf_forward.h"

#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_model.h"
#include "rf_ops.h"
#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
    ARENA_FLOATS = 8 << 20, /* per token; a token uses about 3 M */
    MAX_BLOCKS = RF_MIX_MAX_STATES - 1,
    /* Channel offsets of the four convolutions in a visit's history (llama.cpp's order). */
    CONV_K = 0,
    CONV_V = RF_KV_WIDTH,
    CONV_ATTN = 2 * RF_KV_WIDTH,
    CONV_FFN = 2 * RF_KV_WIDTH + RF_HIDDEN,
};

/* The finished residual streams a depth mix reads, oldest first. */
struct blocks {
    const float *b[MAX_BLOCKS];
    uint32_t n;
};

struct rf_forward {
    const struct rf_model *m;
    struct rf_forward_options o;
    hipStream_t stream;
    uint32_t pos;
    bool ok; /* false after the first failure of the current token */

    uint16_t *kv;   /* per visit slot: K then V, max_context rows of RF_KV_WIDTH f16 each */
    float *history; /* per visit slot: RF_CONV_CHANNELS x 3 */
    float *arena;   /* per-token scratch, ARENA_FLOATS */
    size_t arena_used;
    int32_t *zero_id; /* a device 0: dense Q4_K runs as one "expert" of the MoE kernel */
    int32_t *ids;     /* the current visit's experts */
    float *expert_weights;
    float *logits;     /* RF_VOCAB_PADDED */
    uint32_t *counter; /* rf_router_f32's, 0 between launches */
    float embd[RF_HIDDEN];
};

static void launch(struct rf_forward *f, hipError_t err, const char *what)
{
    if (f->ok && err != hipSuccess) {
        (void)fprintf(stderr, "rifosh: %s failed: %s\n", what, hipGetErrorString(err));
        f->ok = false;
    }
}

#define LAUNCH(f, expr) launch((f), (f)->ok ? (expr) : hipSuccess, #expr)

static float *scratch(struct rf_forward *f, size_t n)
{
    const size_t aligned = (n + 63) & ~(size_t)63; /* 256-byte aligned pieces */
    if (f->arena_used + aligned > ARENA_FLOATS) {
        if (f->ok) {
            (void)fprintf(stderr, "rifosh: per-token scratch exhausted\n");
        }
        f->ok = false;
        return f->arena;
    }
    float *p = f->arena + f->arena_used;
    f->arena_used += aligned;
    return p;
}

static void trace(struct rf_forward *f, const char *name, int slot, void *data, size_t count)
{
    if (f->o.trace == nullptr || !f->ok) {
        return;
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->o.trace(f->o.trace_ctx, name, slot, data, count);
    }
}

/* y = W x, the input rounded as llama.cpp rounds it if asked. */
static void matvec(struct rf_forward *f, const struct rf_weight *w, const float *x, float *y)
{
    const float *in = x;
    if (f->o.llama_rounding && w->type != RF_F32) {
        float *rounded = scratch(f, w->k);
        LAUNCH(f, rf_round_input(w->type, x, w->k, rounded, f->stream));
        in = rounded;
    }
    switch (w->type) {
    case RF_Q4_K:
        LAUNCH(f,
               rf_moe_matvec_q4_k(w->data, 0, w->rows, w->k, f->zero_id, 1, in, 0, y, f->stream));
        break;
    case RF_Q6_K:
        LAUNCH(f, rf_matvec_q6_k(w->data, w->rows, w->k, in, y, f->stream));
        break;
    case RF_F32:
        LAUNCH(f, rf_matvec_f32((const float *)(const void *)w->data, w->rows, w->k, in, y,
                                f->stream));
        break;
    default:
        launch(f, hipErrorInvalidValue, "matvec of an unexpected type");
        break;
    }
}

static float *rms_norm(struct rf_forward *f, const float *x, const float *weight)
{
    float *y = scratch(f, RF_HIDDEN);
    LAUNCH(f, rf_rms_norm(x, weight, 1, RF_HIDDEN, f->m->rms_eps, y, f->stream));
    return y;
}

/*
 * Depth mix over the blocks and cur, in llama.cpp's order: blocks newest first, then cur.
 * With weights, column j then goes through rms_norm with weights[j] (the model's eps).
 */
static float *mix_then(struct rf_forward *f, const struct blocks *blocks, const float *cur,
                       const float *query, uint32_t columns, const float *const *weights,
                       uint32_t n_weights)
{
    struct rf_mix_states states = {0};
    for (uint32_t i = blocks->n; i-- > 0;) {
        states.state[states.count++] = blocks->b[i];
    }
    states.state[states.count++] = cur;
    float *out = scratch(f, (size_t)columns * RF_HIDDEN);
    /* graph::mix: rms_norm with a fixed 1e-6, softmax scale 1/sqrt(n_embd) */
    const float scale = 1.0f / sqrtf((float)RF_HIDDEN);
    if (weights == nullptr) {
        LAUNCH(f, rf_mix(states, query, columns, RF_HIDDEN, 1e-6f, scale, out, f->stream));
        return out;
    }
    struct rf_norm_after norm = {.eps = f->m->rms_eps};
    for (uint32_t j = 0; j < columns && j < n_weights && j < RF_MIX_MAX_COLUMNS; j++) {
        norm.weight[j] = weights[j];
    }
    LAUNCH(f, rf_mix_norm(states, query, columns, RF_HIDDEN, 1e-6f, scale, &norm, out, f->stream));
    return out;
}

static float *mix(struct rf_forward *f, const struct blocks *blocks, const float *cur,
                  const float *query, uint32_t columns)
{
    return mix_then(f, blocks, cur, query, columns, nullptr, 0);
}

/* Loop controller c of a core layer (graph::control). */
static const float *control(struct rf_forward *f, const struct rf_layer *layer, int c,
                            const float *cur, const float *message)
{
    float *out = scratch(f, RF_HIDDEN);
    const struct rf_loop_controller_args args = {
        .cur = cur,
        .message = message,
        .down = (const float *)(const void *)layer->ctrl_down[c].data,
        .gain = (const float *)(const void *)layer->ctrl_gain[c].data,
        .forget = (const float *)(const void *)layer->ctrl_forget[c].data,
        .n = RF_HIDDEN,
        .rank = RF_LOOP_RANK,
        .eps = 1e-6f,
        .low = scratch(f, RF_LOOP_RANK),
        .out = out,
    };
    LAUNCH(f, rf_loop_controller(&args, f->stream));
    return out;
}

static float *history(const struct rf_forward *f, int slot, uint32_t channel)
{
    return f->history + ((size_t)slot * RF_CONV_CHANNELS + channel) * 3;
}

static uint16_t *cache(const struct rf_forward *f, int slot, bool value)
{
    const size_t rows = f->o.max_context;
    return f->kv + ((size_t)slot * 2 + (value ? 1 : 0)) * rows * RF_KV_WIDTH;
}

/* The three normalized attention inputs (Q, K, V) of a visit, steps 1 of LEARNINGS.md 2.4. */
static void attention_inputs(struct rf_forward *f, const struct rf_layer *layer, const float *cur,
                             const struct blocks *blocks, const float *messages,
                             const float *normed[3])
{
    const float *inputs[3] = {cur, cur, cur};
    if (layer->attn_res_query != nullptr && messages == nullptr) {
        /* The mix and the norms after it in one launch. */
        const float *weights[3] = {layer->q_norm, layer->k_norm, layer->v_norm};
        if (!layer->global) {
            weights[0] = layer->attn_norm;
        }
        const float *normed_mix =
            mix_then(f, blocks, cur, layer->attn_res_query, layer->attn_res_columns, weights, 3);
        for (size_t j = 0; j < 3; j++) {
            normed[j] = normed_mix + (layer->global ? j : 0) * RF_HIDDEN;
        }
        return;
    }
    if (layer->attn_res_query != nullptr) {
        const float *mixed = mix(f, blocks, cur, layer->attn_res_query, layer->attn_res_columns);
        for (size_t j = 0; j < 3; j++) {
            inputs[j] = mixed + (layer->global ? j : 0) * RF_HIDDEN;
        }
    }
    if (messages != nullptr) {
        for (int j = 0; j < 3; j++) {
            inputs[j] = control(f, layer, j, inputs[j], messages + (size_t)j * RF_HIDDEN);
        }
    }
    if (layer->global) {
        normed[0] = rms_norm(f, inputs[0], layer->q_norm);
        normed[1] = rms_norm(f, inputs[1], layer->k_norm);
        normed[2] = rms_norm(f, inputs[2], layer->v_norm);
    } else if (messages != nullptr) {
        for (size_t j = 0; j < 3; j++) {
            normed[j] = rms_norm(f, inputs[j], layer->attn_norm);
        }
    } else {
        normed[0] = rms_norm(f, inputs[0], layer->attn_norm);
        normed[1] = normed[0];
        normed[2] = normed[0];
    }
}

/* Dense projections that may share inputs, as many in one launch as can be. */
struct projections {
    struct rf_q4_k_segment q4_k[RF_Q4_K_MAX_SEGMENTS];
    uint32_t count;
    const float *rounded_from[RF_Q4_K_MAX_SEGMENTS]; /* llama rounding: each input once */
    const float *rounded[RF_Q4_K_MAX_SEGMENTS];
    uint32_t n_rounded;
};

/* Queues y = W x: Q4_K joins the batch (x rounded as llama.cpp does if asked), anything
 * else runs now. */
static void project(struct rf_forward *f, struct projections *p, const struct rf_weight *w,
                    const float *x, float *y)
{
    if (w->type != RF_Q4_K || w->k != RF_HIDDEN || p->count == RF_Q4_K_MAX_SEGMENTS) {
        matvec(f, w, x, y);
        return;
    }
    const float *in = x;
    if (f->o.llama_rounding) {
        uint32_t r = 0;
        while (r < p->n_rounded && p->rounded_from[r] != x) {
            r++;
        }
        if (r == p->n_rounded) {
            float *rounded = scratch(f, RF_HIDDEN);
            LAUNCH(f, rf_round_input(RF_Q4_K, x, RF_HIDDEN, rounded, f->stream));
            p->rounded_from[r] = x;
            p->rounded[r] = rounded;
            p->n_rounded++;
        }
        in = p->rounded[r];
    }
    p->q4_k[p->count++] =
        (struct rf_q4_k_segment){.weights = w->data, .x = in, .y = y, .rows = w->rows};
}

static void project_run(struct rf_forward *f, struct projections *p)
{
    LAUNCH(f, rf_matvec_q4_k_segments(p->q4_k, p->count, RF_HIDDEN, f->stream));
    p->count = 0;
}

/* Attention of a visit, from its normalized inputs to attn_out. */
static float *attention(struct rf_forward *f, const struct rf_layer *layer, int slot,
                        const float *const normed[3], float tau)
{
    const struct rf_model *m = f->m;
    float *q = scratch(f, RF_Q_WIDTH);
    float *k = scratch(f, RF_KV_WIDTH);
    float *v = scratch(f, RF_KV_WIDTH);
    float *rel = scratch(f, (size_t)RF_REL * RF_HEADS);
    float *sink = scratch(f, RF_HEADS);
    float *gate = scratch(f, RF_Q_WIDTH);
    float *k_taps = nullptr;
    float *v_taps = nullptr;
    struct projections p = {0};
    project(f, &p, &layer->q, normed[0], q);
    project(f, &p, &layer->rel, normed[0], rel);
    project(f, &p, &layer->sink, normed[0], sink);
    project(f, &p, &layer->gate, normed[0], gate);
    project(f, &p, &layer->k, normed[1], k);
    project(f, &p, &layer->v, normed[2], v);
    if (layer->global) {
        k_taps = scratch(f, (size_t)RF_CONV * RF_HEADS_KV);
        v_taps = scratch(f, (size_t)RF_CONV * RF_HEADS_KV);
        project(f, &p, &layer->k_conv_proj, normed[1], k_taps);
        project(f, &p, &layer->v_conv_proj, normed[2], v_taps);
    }
    project_run(f, &p);

    const size_t row = (size_t)f->pos * RF_KV_WIDTH;
    const bool tracing = f->o.trace != nullptr;
    const struct rf_attention_prep_args prep = {
        .q = q,
        .q_scale = layer->q_clip,
        .k = k,
        .k_conv = layer->k_conv,
        .k_taps = k_taps,
        .k_history = history(f, slot, CONV_K),
        .v = v,
        .v_conv = layer->v_conv,
        .v_taps = v_taps,
        .v_history = history(f, slot, CONV_V),
        .rel = rel,
        .rel_scale = layer->rel_clip,
        /* A trace may replace K and V: then they are stored after it, below. */
        .k_cache = tracing ? nullptr : cache(f, slot, false) + row,
        .v_cache = tracing ? nullptr : cache(f, slot, true) + row,
        .heads = RF_HEADS,
        .heads_kv = RF_HEADS_KV,
        .n_rel = RF_REL,
        .qk_threshold = m->qk_clip,
        .rel_threshold = m->rel_clip,
        .tau = layer->global ? tau : 1.0f,
        /* (x + conv) / sqrt(5), or / sqrt(9) = 3 with the dynamic taps */
        .conv_scale = 1.0f / sqrtf(layer->global ? 9.0f : 5.0f),
        .v_eps = m->rms_eps,
    };
    LAUNCH(f, rf_attention_prep(&prep, f->stream));
    trace(f, "Qcur", slot, q, RF_Q_WIDTH);
    trace(f, "Kcur", slot, k, RF_KV_WIDTH);
    trace(f, "Vcur", slot, v, RF_KV_WIDTH);
    trace(f, "Rcur", slot, rel, (size_t)RF_REL * RF_HEADS);
    if (tracing) {
        LAUNCH(f, rf_store_kv(k, v, RF_KV_WIDTH, cache(f, slot, false), cache(f, slot, true),
                              f->pos, f->stream));
    }

    float *kqv = scratch(f, RF_Q_WIDTH);
    const struct rf_attention_args args = {
        .q = q,
        .k_cache = cache(f, slot, false),
        .v_cache = cache(f, slot, true),
        .n_keys = f->pos + 1,
        .n_head = RF_HEADS,
        .n_head_kv = RF_HEADS_KV,
        .window = layer->global ? 0 : RF_WINDOW,
        .rel_bias = layer->rel_bias,
        .rel = rel,
        .n_rel = RF_REL,
        .extent = RF_REL_EXTENT,
        .sink = sink,
        .scale = 1.0f / sqrtf((float)RF_HEAD_SIZE),
        .out = kqv,
        /* gated in place: each element is read just before it is written. A trace may
         * replace kqv_out, so then the gate comes after it. */
        .gate = tracing ? nullptr : gate,
        .gated = gate,
    };
    LAUNCH(f, rf_attention(&args, f->stream));
    trace(f, "kqv_out", slot, kqv, RF_Q_WIDTH);
    if (tracing) {
        LAUNCH(f, rf_mul_sigmoid(kqv, gate, RF_Q_WIDTH, gate, f->stream));
    }
    /* The output projection; its convolution is the caller's, fused with the add after it. */
    float *out = scratch(f, RF_HIDDEN);
    matvec(f, &layer->out, gate, out);
    return out;
}

/* The mixture of experts of a visit, from the normalized input to ffn_moe_out. */
static float *experts(struct rf_forward *f, const struct rf_layer *layer, int slot, const float *x)
{
    const struct rf_model *m = f->m;
    float *logits = scratch(f, RF_EXPERTS);
    float *probs = scratch(f, RF_EXPERTS);
    float *norm = scratch(f, RF_EXPERTS_USED);
    if (f->o.trace == nullptr && layer->router.type == RF_F32) {
        const struct rf_router_f32_args args = {
            .weights = (const float *)(const void *)layer->router.data,
            .x = x,
            .k = RF_HIDDEN,
            .bias = layer->router_bias,
            .n_expert = RF_EXPERTS,
            .n_used = RF_EXPERTS_USED,
            .scale = m->expert_weights_scale,
            .logits = logits,
            .probs = nullptr,
            .ids = f->ids,
            .norm = norm,
            .scaled = f->expert_weights,
            .counter = f->counter,
        };
        LAUNCH(f, rf_router_f32(&args, f->stream));
    } else {
        /* Traced: each step on its own, so that a trace can replace what the next one reads. */
        matvec(f, &layer->router, x, logits);
        trace(f, "ffn_moe_logits", slot, logits, RF_EXPERTS);
        LAUNCH(f, rf_router(logits, layer->router_bias, RF_EXPERTS, RF_EXPERTS_USED, probs, f->ids,
                            norm, f->stream));
        trace(f, "ffn_moe_probs", slot, probs, RF_EXPERTS);
        trace(f, "ffn_moe_topk", slot, f->ids, RF_EXPERTS_USED);
        trace(f, "ffn_moe_weights_norm", slot, norm, RF_EXPERTS_USED);
        /* ggml_scale by expert_weights_scale */
        LAUNCH(f, rf_scale(norm, RF_EXPERTS_USED, m->expert_weights_scale, f->expert_weights,
                           f->stream));
    }

    const float *in = x;
    if (f->o.llama_rounding) {
        float *rounded = scratch(f, RF_HIDDEN);
        LAUNCH(f, rf_round_input(RF_Q4_K, x, RF_HIDDEN, rounded, f->stream));
        in = rounded;
    }
    const size_t situ_count = (size_t)RF_EXPERTS_USED * RF_EXPERT_FF;
    float *s = scratch(f, situ_count);
    LAUNCH(f, rf_moe_matvec_situ_q4_k(layer->gate_up.data, layer->gate_up_stride, 2 * RF_EXPERT_FF,
                                      RF_HIDDEN, f->ids, RF_EXPERTS_USED, in, 0, m->situ_beta,
                                      m->situ_linear_beta, s, f->stream));
    const float *s_in = s;
    if (f->o.llama_rounding) {
        float *rounded = scratch(f, situ_count);
        LAUNCH(f, rf_round_input(layer->down.type, s, (uint32_t)situ_count, rounded, f->stream));
        s_in = rounded;
    }
    float *out = scratch(f, RF_HIDDEN);
    const bool q8 = layer->down.type == RF_Q8_0;
    LAUNCH(f, (q8 ? rf_moe_matvec_sum_q8_0 : rf_moe_matvec_sum_q5_0)(
                  layer->down.data, layer->down_stride, RF_HIDDEN, RF_EXPERT_FF, f->ids,
                  f->expert_weights, RF_EXPERTS_USED, s_in, out, f->stream));
    trace(f, "ffn_moe_out", slot, out, RF_HIDDEN);
    return out;
}

/*
 * One layer visit (graph::build_layer): `slot` names its caches, ip its physical layer.
 * messages (4 x RF_HIDDEN) is null on the first pass and outside the core.
 */
static const float *visit(struct rf_forward *f, int slot, int ip, const float *cur,
                          struct blocks *blocks, const float *messages, float tau)
{
    const struct rf_layer *layer = &f->m->layers[ip];
    const float *normed[3] = {nullptr, nullptr, nullptr};
    attention_inputs(f, layer, cur, blocks, messages, normed);
    float *attn = attention(f, layer, slot, normed, tau);
    const float inv_sqrt5 = 1.0f / sqrtf(5.0f);

    /* The first layer of each block starts a new stream; its input joins the blocks. */
    float *ffn_inp = attn;
    if (ip % RF_BLOCK == 0) {
        if (blocks->n == MAX_BLOCKS) {
            launch(f, hipErrorInvalidValue, "too many residual blocks");
            return cur;
        }
        blocks->b[blocks->n++] = cur;
        LAUNCH(f,
               rf_short_conv(attn, layer->attn_post_conv, nullptr, 0, history(f, slot, CONV_ATTN),
                             RF_HIDDEN, inv_sqrt5, attn, f->stream));
    } else {
        /* (On the first layer of a block attn_out is ffn_inp, the name llama.cpp keeps.) */
        float *sum = scratch(f, RF_HIDDEN);
        LAUNCH(f, rf_short_conv_add(attn, layer->attn_post_conv, history(f, slot, CONV_ATTN),
                                    RF_HIDDEN, inv_sqrt5, attn, cur, sum, f->stream));
        trace(f, "attn_out", slot, attn, RF_HIDDEN);
        if (f->o.trace != nullptr) { /* the trace may have replaced attn_out */
            LAUNCH(f, rf_add(cur, attn, RF_HIDDEN, sum, f->stream));
        }
        ffn_inp = sum;
    }
    trace(f, "ffn_inp", slot, ffn_inp, RF_HIDDEN);

    const float *x = nullptr;
    if (messages == nullptr) {
        x = mix_then(f, blocks, ffn_inp, layer->ffn_res_query, 1, &layer->ffn_norm, 1);
    } else {
        const float *h = mix(f, blocks, ffn_inp, layer->ffn_res_query, 1);
        h = control(f, layer, 3, h, messages + (size_t)3 * RF_HIDDEN);
        x = rms_norm(f, h, layer->ffn_norm);
    }
    float *ffn = experts(f, layer, slot, x);
    float *out = scratch(f, RF_HIDDEN);
    LAUNCH(f, rf_short_conv_add(ffn, layer->ffn_post_conv, history(f, slot, CONV_FFN), RF_HIDDEN,
                                inv_sqrt5, ffn, ffn_inp, out, f->stream));
    trace(f, "ffn_out", slot, ffn, RF_HIDDEN);
    if (f->o.trace != nullptr) { /* the trace may have replaced ffn_out */
        LAUNCH(f, rf_add(ffn_inp, ffn, RF_HIDDEN, out, f->stream));
    }
    trace(f, "l_out", slot, out, RF_HIDDEN);
    return out;
}

/* Log-scaled position of the global layers: 1 + alpha * log(max(1, (pos + 1) / floor)). */
static float tau_at(const struct rf_model *m, uint32_t pos)
{
    const float t = ((float)pos + 1.0f) * (1.0f / m->log_scale_floor);
    return logf(fmaxf(t, 1.0f)) * m->log_scale_alpha + 1.0f;
}

/* The embedding row of a token, normalized (build_inputs). */
static const float *embed(struct rf_forward *f, int32_t token)
{
    const size_t row_bytes = rf_qtype_row_bytes(RF_Q4_K, RF_HIDDEN);
    float *x = scratch(f, RF_HIDDEN);
    if (!f->ok || !rf_dequantize(RF_Q4_K, f->m->token_embd + (size_t)token * row_bytes,
                                 RF_HIDDEN / RF_Q4_K_BLOCK_WEIGHTS, f->embd)) {
        f->ok = false;
        return x;
    }
    LAUNCH(f, hipMemcpyAsync(x, f->embd, sizeof f->embd, hipMemcpyHostToDevice, f->stream));
    /* f->embd is pageable host memory: the copy is done once the call returns. */
    LAUNCH(f, rf_rms_norm(x, f->m->token_embd_norm, 1, RF_HIDDEN, f->m->rms_eps, x, f->stream));
    return x;
}

/* Slot of core layer ip on loop pass `pass` (LEARNINGS.md 2.2). */
static int core_slot(int pass, int ip)
{
    return pass == 0
               ? ip
               : RF_LAYERS + (pass - 1) * (RF_CORE_END - RF_CORE_FIRST) + (ip - RF_CORE_FIRST);
}

/* The layer visits of one token, from the embedding to the final stream and its blocks. */
static const float *layers(struct rf_forward *f, const float *x, struct blocks *blocks, float tau)
{
    const float *cur = x;
    for (int il = 0; il < RF_CORE_FIRST; il++) {
        cur = visit(f, il, il, cur, blocks, nullptr, tau);
    }
    const float *prelude = cur;
    const struct blocks prelude_blocks = *blocks;
    for (int pass = 0; pass < RF_PASSES; pass++) {
        /* The bank: the previous pass's blocks after its first core block, and its output. */
        struct blocks bank = {0};
        const float *bank_out = nullptr;
        if (pass > 0) {
            for (uint32_t i = prelude_blocks.n + 1; i < blocks->n; i++) {
                bank.b[bank.n++] = blocks->b[i];
            }
            bank_out = cur;
            cur = prelude;
            *blocks = prelude_blocks;
        }
        for (int ip = RF_CORE_FIRST; ip < RF_CORE_END; ip++) {
            const float *messages = nullptr;
            if (pass > 0) {
                messages = mix(f, &bank, bank_out, f->m->layers[ip].msg_query, RF_LOOP_CONTROLS);
            }
            cur = visit(f, core_slot(pass, ip), ip, cur, blocks, messages, tau);
        }
    }
    for (int il = RF_CORE_END; il < RF_LAYERS; il++) {
        cur = visit(f, il, il, cur, blocks, nullptr, tau);
    }
    return cur;
}

bool rf_forward_token(struct rf_forward *f, int32_t token, float *logits)
{
    if (f->pos >= f->o.max_context || token < 0 || token >= RF_VOCAB_PADDED) {
        return false;
    }
    f->ok = true;
    f->arena_used = 0;
    const struct rf_model *m = f->m;
    struct blocks blocks = {0};
    const float *cur = layers(f, embed(f, token), &blocks, tau_at(m, f->pos));

    float *h = mix_then(f, &blocks, cur, m->output_res_query, 1, &m->output_norm, 1);
    trace(f, "result_norm", -1, h, RF_HIDDEN);
    if (logits != nullptr) {
        matvec(f, &m->output, h, f->logits);
        LAUNCH(f, rf_softcap(f->logits, RF_VOCAB_PADDED, m->logit_softcap, f->stream));
        trace(f, "result_output", -1, f->logits, RF_VOCAB);
        LAUNCH(f, hipMemcpyAsync(logits, f->logits, (size_t)RF_VOCAB * sizeof *logits,
                                 hipMemcpyDeviceToHost, f->stream));
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->pos++;
    }
    return f->ok;
}

uint32_t rf_forward_position(const struct rf_forward *f)
{
    return f->pos;
}

static size_t kv_bytes(uint32_t max_context)
{
    return (size_t)RF_VISITS * 2 * max_context * RF_KV_WIDTH * sizeof(uint16_t);
}

static size_t history_bytes(void)
{
    return (size_t)RF_VISITS * RF_CONV_CHANNELS * 3 * sizeof(float);
}

bool rf_forward_reset(struct rf_forward *f)
{
    f->pos = 0;
    return RF_HIP_CHECK(hipMemset(f->kv, 0, kv_bytes(f->o.max_context))) &&
           RF_HIP_CHECK(hipMemset(f->history, 0, history_bytes()));
}

bool rf_forward_create(const struct rf_model *model, const struct rf_forward_options *options,
                       struct rf_forward **out)
{
    if (options->max_context == 0 || options->max_context > RF_ATTENTION_MAX_KEYS) {
        return false;
    }
    struct rf_forward *f = calloc(1, sizeof *f);
    if (f == nullptr) {
        return false;
    }
    f->m = model;
    f->o = *options;
    void *kv = nullptr;
    void *hist = nullptr;
    void *arena = nullptr;
    void *zero = nullptr;
    void *ids = nullptr;
    void *weights = nullptr;
    void *logits = nullptr;
    void *counter = nullptr;
    bool ok = RF_HIP_CHECK(hipStreamCreate(&f->stream)) &&
              RF_HIP_CHECK(hipMalloc(&kv, kv_bytes(options->max_context))) &&
              RF_HIP_CHECK(hipMalloc(&hist, history_bytes())) &&
              RF_HIP_CHECK(hipMalloc(&arena, (size_t)ARENA_FLOATS * sizeof(float))) &&
              RF_HIP_CHECK(hipMalloc(&zero, sizeof(int32_t))) &&
              RF_HIP_CHECK(hipMalloc(&ids, RF_EXPERTS_USED * sizeof(int32_t))) &&
              RF_HIP_CHECK(hipMalloc(&weights, RF_EXPERTS_USED * sizeof(float))) &&
              RF_HIP_CHECK(hipMalloc(&logits, (size_t)RF_VOCAB_PADDED * sizeof(float))) &&
              RF_HIP_CHECK(hipMalloc(&counter, sizeof(uint32_t)));
    f->kv = kv;
    f->history = hist;
    f->arena = arena;
    f->zero_id = zero;
    f->ids = ids;
    f->expert_weights = weights;
    f->logits = logits;
    f->counter = counter;
    ok = ok && RF_HIP_CHECK(hipMemset(f->zero_id, 0, sizeof(int32_t))) &&
         RF_HIP_CHECK(hipMemset(f->counter, 0, sizeof(uint32_t))) && rf_forward_reset(f);
    if (!ok) {
        rf_forward_free(f);
        return false;
    }
    *out = f;
    return true;
}

void rf_forward_free(struct rf_forward *f)
{
    if (f == nullptr) {
        return;
    }
    void *buffers[] = {f->kv,  f->history,        f->arena,  f->zero_id,
                       f->ids, f->expert_weights, f->logits, f->counter};
    for (size_t i = 0; i < sizeof buffers / sizeof buffers[0]; i++) {
        if (buffers[i] != nullptr) {
            (void)RF_HIP_CHECK(hipFree(buffers[i]));
        }
    }
    if (f->stream != nullptr) {
        (void)RF_HIP_CHECK(hipStreamDestroy(f->stream));
    }
    free(f);
}
