#include "rf_inkling_forward.h"

#include "rf_carver.h"
#include "rf_exl3.h"
#include "rf_exl3_ops.h"
#include "rf_linear.h"

#include "rf_gpu.h"
#include "rf_inkling_model.h"
#include "rf_inkling_ops.h"
#include "rf_inkling_tier.h"
#include "rf_kernels.h"
#include "rf_kvcache.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_screen.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
    /* per token of a batch: the 48 visit outputs (~113 K), then one visit's temporaries */
    ARENA_FLOATS = 1 << 19,
    MAX_BLOCKS = RF_INKLING_MIX_MAX_STATES - 1,
    ROUTER_COUNTERS = RF_INKLING_PREFILL_MAX / RF_BATCH_MAX,
    /* the controllers': one set each for the Q, K and V controllers that share a launch */
    COUNTERS = ROUTER_COUNTERS + RF_INKLING_MOE_DECODE_COUNTERS +
        RF_INKLING_CONTROLLERS_MAX * RF_INKLING_CONTROL_COUNTERS,
    /* Channel offsets of the four convolutions in a visit's history (llama.cpp's order). */
    CONV_K = 0,
    CONV_V = RF_INKLING_KV_WIDTH,
    CONV_ATTN = 2 * RF_INKLING_KV_WIDTH,
    CONV_FFN = 2 * RF_INKLING_KV_WIDTH + RF_INKLING_HIDDEN,
};

/* The finished residual streams a depth mix reads, oldest first (each n tokens x
 * RF_INKLING_HIDDEN). */
struct blocks {
    const float *b[MAX_BLOCKS];
    uint32_t n;
};

/* Per-token vectors of a batch: token t's at p + t * stride. */
struct view {
    const float *p;
    size_t stride;
    const uint16_t *p16; /* prefill: null, or the same values as f16, RF_INKLING_HIDDEN apart */
};

static struct view dense(const float *p)
{
    return (struct view){.p = p, .stride = RF_INKLING_HIDDEN};
}

/* A sequence's own state (rf_inkling_forward_use); the current one's buffers and position are
 * also in rf_inkling_forward's kv, history, tier and pos, which the passes use. */
struct sequence {
    void *fixed_block; /* history, backup, optional batch_features/tier, snapshots */
    uint16_t *kv;      /* rings (RING_ROWS) + growable non-ring layers (kv_cap rows) */
    uint32_t kv_cap;
    float *history;
    float *backup; /* RF_INKLING_VISITS x RF_INKLING_CONV_CHANNELS x RF_INKLING_CONV_BACKUP */
    float *
        batch_features; /* RF_BATCH_MAX x RF_INKLING_FEATURES x RF_INKLING_HIDDEN (when features) */
    uint32_t *tier;     /* keys, then values; null without the tier */
    float *saved_history[RF_INKLING_SNAPSHOTS];
    uint16_t *saved_window[RF_INKLING_SNAPSHOTS]; /* the rings' last RF_INKLING_WINDOW rows */
    uint32_t pos;
    uint32_t last_batch;
    bool batch_features_valid;
    uint32_t saved[RF_INKLING_SNAPSHOTS]; /* UINT32_MAX: none */
    bool failed;                          /* refused until a reset (rf_inkling_forward_reset) */
};

struct rf_inkling_forward {
    const struct rf_inkling_model *m;
    struct rf_inkling_forward_options o;
    hipStream_t stream;
    void *block; /* every buffer but the arena, one allocation (rf_carver) */
    uint32_t pos;
    uint32_t n;          /* tokens in the current batch */
    uint32_t last_batch; /* tokens of the last batch, for rf_inkling_forward_rewind */
    bool ok;             /* false after the first failure of the current batch */
    /* A single token's convolution-and-add not yet launched (conv_add): the mix after it
     * computes it (rf_inkling_mix_states.conv), or the next launch of anything else runs it first.
     */
    struct rf_inkling_conv_args conv;
    bool conv_pending;

    /* per visit slot: K then V, kv_rows[slot] rows of RF_INKLING_KV_WIDTH f16 each, from row
     * kv_first[slot]: max_context rows for a global layer, a ring of RING_ROWS for a window */
    uint16_t *kv;
    size_t kv_first[RF_INKLING_VISITS];
    uint32_t kv_rows[RF_INKLING_VISITS];
    uint32_t kv_ring[RF_INKLING_VISITS]; /* 0: key j in row j */
    size_t kv_total;                     /* rows, K and V */
    struct sequence *seqs;
    uint32_t n_seqs;
    uint32_t current;
    size_t seq_bytes; /* fixed_block bytes per sequence */
    size_t tier_key_words;
    float *attn_scratch; /* rf_inkling_attention's */
    size_t attn_scratch_floats;
    uint32_t *attn_counters;
    float *history; /* per visit slot: RF_INKLING_CONV_CHANNELS x 3 */
    float *backup;  /* per visit slot: RF_INKLING_CONV_CHANNELS x RF_INKLING_CONV_BACKUP
                       (rf_inkling_conv_rollback) */
    float *arena;   /* per-batch scratch, ARENA_FLOATS * arena_tokens */
    size_t arena_used;
    uint32_t arena_tokens; /* RF_BATCH_MAX, grown to RF_INKLING_PREFILL_MAX by the first prefill */
    int32_t
        *ids; /* the current visit's experts, RF_INKLING_PREFILL_MAX x RF_INKLING_EXPERTS_USED */
    float *expert_weights;
    float *logits; /* RF_BATCH_MAX x RF_INKLING_VOCAB_PADDED */
    void *screen_scratch;
    float screen_margin;                    /* finite <= 0 to screen host logits; NaN to disable */
    struct rf_sparse_logits *sparse_logits; /* optional host sparse survivors [RF_BATCH_MAX] */
    int32_t *argmax;                        /* RF_BATCH_MAX */
    uint32_t *counter; /* rf_inkling_router_f32's, RF_INKLING_PREFILL_MAX / RF_BATCH_MAX, 0 between
                          launches */
    uint32_t *moe_counters; /* rf_inkling_moe_decode's, after the router's in the same allocation */
    uint32_t moe_launch;    /* the last rf_inkling_moe_decode launch's number */
    uint32_t *control_counters;   /* rf_inkling_loop_controller's, after rf_inkling_moe_decode's */
    struct rf_moe_groups *groups; /* the current visit's experts, grouped (batches) */
    struct rf_moe_sorted *sorted; /* the same sorted, for a prefill batch */
    float *features; /* null, or RF_INKLING_PREFILL_MAX x RF_INKLING_FEATURES x RF_INKLING_HIDDEN */
    /* two-tier keys and values (o.tier_top > 0): per global slot, max_context x RF_INKLING_HEADS_KV
     * rows from tier_first[slot] on */
    struct rf_inkling_tier tier; /* keys, then values, in one allocation (keys null: no tier) */
    size_t tier_first[RF_INKLING_VISITS];
    uint32_t tier_top;   /* keys taken by the tier now; 0: exact attention */
    uint32_t ring_slots; /* the slots with a ring: the first, K and V of each, RING_ROWS apart */
    float *tier_scores;  /* RF_BATCH_MAX x RF_INKLING_HEADS x tier_stride */
    size_t tier_stride;
    uint32_t *tier_threshold; /* RF_BATCH_MAX x RF_INKLING_HEADS */
    bool tier_tail_on;        /* add the left-out keys from the tier (rf_inkling_tier_tail) */
    float
        *tier_tail; /* RF_BATCH_MAX x RF_INKLING_HEADS x RF_INKLING_TIER_TAIL, then the partials */
    float (*embd)[RF_INKLING_HIDDEN]; /* host, RF_INKLING_PREFILL_MAX rows */
    /* a prefill batch's tau per token (global layers) and 1s (window layers), on the device */
    const float *tau_global;
    const float *tau_window;
};

/* Tokens in the tile of the batch from token t0: kernels with a token count take at most
 * RF_BATCH_MAX, so a prefill batch goes through them a tile at a time, in order. */
static uint32_t tile(const struct rf_inkling_forward *f, uint32_t t0)
{
    return f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
}

static void launch(struct rf_inkling_forward *f, hipError_t err, const char *what)
{
    rf_hip_latch(&f->ok, err, what);
}

/* A pending convolution (conv_add), launched. */
static void flush_conv(struct rf_inkling_forward *f)
{
    if (f->conv_pending) {
        f->conv_pending = false;
        launch(f, f->ok ? rf_inkling_short_conv(&f->conv, f->stream) : hipSuccess,
               "rf_inkling_short_conv");
    }
}

/* Every launch runs a pending convolution first, so that whatever it reads is written. */
#define LAUNCH(f, expr) launch((f), (flush_conv(f), (f)->ok ? (expr) : hipSuccess), #expr)

static float *scratch(struct rf_inkling_forward *f, size_t n)
{
    const size_t aligned = (n + 63) & ~(size_t)63; /* 256-byte aligned pieces */
    if (f->arena_used + aligned > (size_t)ARENA_FLOATS * f->arena_tokens) {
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

/* count is per token: the callback gets the whole batch. */
static void trace(struct rf_inkling_forward *f, const char *name, int slot, void *data,
                  size_t count)
{
    if (f->o.trace == nullptr || !f->ok) {
        return;
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->o.trace(f->o.trace_ctx, name, slot, data, count * f->n);
    }
}

/* Whether the current sequence is refused: a call failed in it since its reset. */
static bool refused(const struct rf_inkling_forward *f)
{
    return f->seqs[f->current].failed;
}

/* The end of a call about the current sequence: if it failed on the device, the sequence is
 * refused from now on. */
static bool settle(struct rf_inkling_forward *f, bool ok)
{
    if (!ok) {
        f->seqs[f->current].failed = true;
    }
    return ok;
}

/* Rounds a batch's inputs as llama.cpp does, in one launch: the span from the first token's
 * first value to the last token's last (any values between are rounded too, unused). */
static struct view round_view(struct rf_inkling_forward *f, enum rf_qtype type, struct view x,
                              uint32_t k)
{
    const size_t span = (size_t)(f->n - 1) * x.stride + k;
    float *rounded = scratch(f, span);
    LAUNCH(f, rf_round_input(type, x.p, (uint32_t)span, rounded, f->stream));
    return (struct view){.p = rounded, .stride = x.stride};
}

/* A prefill batch's inputs (k values a token) as f16, k apart, for the GEMMs: their products
 * take them as f16 anyway, and half the bytes a block ahead fit in registers. */
static const uint16_t *to_f16(struct rf_inkling_forward *f, struct view x, uint32_t k)
{
    uint16_t *y = (uint16_t *)(void *)scratch(f, ((size_t)f->n * k + 1) / 2);
    LAUNCH(f, rf_to_f16(x.p, x.stride, f->n, k, y, k, f->stream));
    return y;
}

/* Whether a prefill batch's y = W x runs on the matrix instructions, from f16 inputs. */
static bool gemm_type(const struct rf_inkling_forward *f, const struct rf_weight *w)
{
    return f->n > RF_BATCH_MAX && (w->type == RF_Q4_K || w->type == RF_Q6_K);
}

/* Whether the kernels that normalize a prefill batch's GEMM inputs also write them as f16 (as
 * to_f16 would, without its pass): untraced (a trace may replace the f32 values) and without
 * llama.cpp's rounding (the GEMMs then take the rounded inputs). */
static bool f16_inputs(const struct rf_inkling_forward *f)
{
    return f->n > RF_BATCH_MAX && f->o.trace == nullptr && !f->o.llama_rounding;
}

/* y = W x for a prefill batch (gemm_type), x as f16 (k apart), y rows apart. */
static void gemm(struct rf_inkling_forward *f, const struct rf_weight *w, const uint16_t *x16,
                 float *y)
{
    LAUNCH(f, rf_linear_f16(w, x16, f->n, y, f->stream));
}

/* y = W x for an EXL3 dense weight on f->n tokens (y rows apart). */
static void exl3_linear_run(struct rf_inkling_forward *f, const struct rf_exl3_weight *w,
                            struct view x, float *y)
{
    uint16_t *xh = (uint16_t *)(void *)scratch(f, ((size_t)f->n * w->k + 1U) / 2U);
    const bool use_f16 = x.p16 != nullptr;
    LAUNCH(f, rf_exl3_had128_in(use_f16 ? nullptr : x.p, use_f16 ? x.p16 : nullptr,
                                use_f16 ? w->k : x.stride, w->suh, w->k, f->n, xh, f->stream));
    const bool inv = (f->o.features || f->o.batch_invariant) && f->n <= RF_BATCH_MAX;
    LAUNCH(f, rf_exl3_linear(w, xh, f->n, y, w->rows, nullptr, 0, inv, f->stream));
}

/* y = W x for each token of the batch (y rows apart), the input rounded as llama.cpp rounds
 * it if asked. */
static void matvec(struct rf_inkling_forward *f, const struct rf_weight *w, struct view x, float *y)
{
    struct view in = x;
    if (f->o.llama_rounding && w->type != RF_F32) {
        in = round_view(f, w->type, x, w->k);
    }
    if (gemm_type(f, w)) {
        gemm(f, w, to_f16(f, in, w->k), y);
        return;
    }
    switch (w->type) {
    case RF_Q4_K:
    case RF_Q6_K:
        LAUNCH(f, rf_linear(w, in.p, in.stride, f->n, y, f->stream));
        break;
    case RF_F32:
        for (uint32_t t = 0; t < f->n; t++) {
            LAUNCH(f, rf_matvec_f32((const float *)(const void *)w->data, w->rows, w->k,
                                    in.p + t * in.stride, y + (size_t)t * w->rows, f->stream));
        }
        break;
    default:
        launch(f, hipErrorInvalidValue, "matvec of an unexpected type");
        break;
    }
}

static float *rms_norm(struct rf_inkling_forward *f, struct view x, const float *weight)
{
    float *y = scratch(f, (size_t)f->n * RF_INKLING_HIDDEN);
    if (x.stride != RF_INKLING_HIDDEN) {
        launch(f, hipErrorInvalidValue, "rms_norm of a strided batch");
        return y;
    }
    LAUNCH(f, rf_rms_norm(x.p, weight, f->n, RF_INKLING_HIDDEN, f->m->rms_eps, y, f->stream));
    return y;
}

/*
 * Depth mix over the blocks and cur, in llama.cpp's order: blocks newest first, then cur.
 * With weights, column j then goes through rms_norm with weights[j] (the model's eps). Token
 * t's columns follow token t - 1's: column j of the batch is out + j * RF_INKLING_HIDDEN, stride
 * columns * RF_INKLING_HIDDEN.
 */
static float *mix_then(struct rf_inkling_forward *f, const struct blocks *blocks, const float *cur,
                       const float *query, uint32_t columns, const float *const *weights,
                       uint32_t n_weights, uint16_t *out16)
{
    float *out = scratch(f, (size_t)f->n * columns * RF_INKLING_HIDDEN);
    /* graph::mix: rms_norm with a fixed 1e-6, softmax scale 1/sqrt(n_embd) */
    const float scale = 1.0f / sqrtf((float)RF_INKLING_HIDDEN);
    struct rf_inkling_norm_after norm = {.eps = f->m->rms_eps, .out16 = out16};
    for (uint32_t j = 0;
         weights != nullptr && j < columns && j < n_weights && j < RF_INKLING_MIX_MAX_COLUMNS;
         j++) {
        norm.weight[j] = weights[j];
    }
    struct rf_inkling_mix_states states = {.tokens = f->n, .stride = RF_INKLING_HIDDEN};
    for (uint32_t i = blocks->n; i-- > 0;) {
        states.state[states.count++] = blocks->b[i];
    }
    states.state[states.count++] = cur;
    /* the convolution that made cur, in this launch (one token, one column) */
    if (f->conv_pending && f->n == 1 && columns == 1 &&
        cur == (f->conv.sum != nullptr ? f->conv.sum : f->conv.y)) {
        states.conv = f->conv;
        f->conv_pending = false;
    }
    LAUNCH(f, weights == nullptr ? rf_inkling_mix(states, query, columns, RF_INKLING_HIDDEN, 1e-6f,
                                                  scale, out, f->stream)
                                 : rf_inkling_mix_norm(states, query, columns, RF_INKLING_HIDDEN,
                                                       1e-6f, scale, &norm, out, f->stream));
    return out;
}

/* Column j of a mix's output, as a batch. */
static struct view column(const float *mixed, uint32_t columns, uint32_t j)
{
    const struct view v = {.p = mixed + (size_t)j * RF_INKLING_HIDDEN,
                           .stride = (size_t)columns * RF_INKLING_HIDDEN};
    return v;
}

/* Scratch for a prefill batch's `columns` normalized inputs as f16 (f16_inputs), or null. */
static uint16_t *inputs16(struct rf_inkling_forward *f, uint32_t columns)
{
    return f16_inputs(f)
               ? (uint16_t *)(void *)scratch(f, (size_t)f->n * columns * RF_INKLING_HIDDEN / 2)
               : nullptr;
}

static float *mix(struct rf_inkling_forward *f, const struct blocks *blocks, const float *cur,
                  const float *query, uint32_t columns)
{
    return mix_then(f, blocks, cur, query, columns, nullptr, 0, nullptr);
}

/* The arguments of loop controller c of a core layer (graph::control), then rms_norm with
 * norm_weight into fresh scratch (args.normed), on counter set `set`. `shared`: it shares its
 * launch with others. */
static struct rf_inkling_loop_controller_args
control_args(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer, int c,
             struct view cur, struct view message, const float *norm_weight, uint16_t *normed16,
             uint32_t set, bool shared)
{
    float *out = scratch(f, (size_t)f->n * RF_INKLING_HIDDEN);
    float *normed = scratch(f, (size_t)f->n * RF_INKLING_HIDDEN);
    /* As BF16 if the model has them so (the same bits from half the bytes) where that is faster:
     * three in one launch wait for memory (25.2 against 27.8 us for q, k, v and then ffn), one
     * alone for its arithmetic, which BF16 adds to (18.3 against 16.6 us). A prefill pass's tiled
     * products read F32. */
    const uint16_t *narrow = shared && c < RF_INKLING_CTRL_NARROW && f->n <= RF_BATCH_MAX
                                 ? layer->ctrl_bf16[c]
                                 : nullptr;
    const struct rf_inkling_loop_controller_args args = {
        .cur = cur.p,
        .message = message.p,
        .down = narrow != nullptr ? (const void *)narrow : layer->ctrl_down[c].data,
        .gain = narrow != nullptr ? (const void *)(narrow + RF_INKLING_CTRL_GAIN_AT)
                                  : layer->ctrl_gain[c].data,
        .forget = narrow != nullptr ? (const void *)(narrow + RF_INKLING_CTRL_FORGET_AT)
                                    : layer->ctrl_forget[c].data,
        .bf16 = narrow != nullptr,
        .n = RF_INKLING_HIDDEN,
        .rank = RF_INKLING_LOOP_RANK,
        .eps = 1e-6f,
        .low = scratch(f, (size_t)f->n * RF_INKLING_LOOP_RANK),
        .out = out,
        .tokens = f->n,
        .cur_stride = cur.stride,
        .message_stride = message.stride,
        .counters = f->control_counters + (size_t)set * RF_INKLING_CONTROL_COUNTERS,
        .norm_weight = norm_weight,
        .norm_eps = f->m->rms_eps,
        .normed = normed,
        .normed16 = normed16,
        .tiled = f->n > RF_BATCH_MAX, /* prefill, not bit for bit anyway */
    };
    return args;
}

/* Loop controller c, then rms_norm with norm_weight: in one launch for a batch (the
 * controller's counters). */
static float *control_norm(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer,
                           int c, struct view cur, struct view message, const float *norm_weight,
                           uint16_t *normed16)
{
    const struct rf_inkling_loop_controller_args args =
        control_args(f, layer, c, cur, message, norm_weight, normed16, 0, false);
    LAUNCH(f, rf_inkling_loop_controller(&args, f->stream));
    return args.normed;
}

static float *history(const struct rf_inkling_forward *f, int slot, uint32_t channel)
{
    return f->history + ((size_t)slot * RF_INKLING_CONV_CHANNELS + channel) * 3;
}

/* Where a convolution keeps what rf_inkling_forward_rewind needs; null for a single token, which
 * is never rewound (the backups cost ~0.2 ms a token). */
static float *backup_for(const struct rf_inkling_forward *f, int slot, uint32_t channel,
                         uint32_t n_tok)
{
    if (n_tok < 2 || n_tok > RF_BATCH_MAX) { /* nor for a prefill batch, never rewound */
        return nullptr;
    }
    return f->backup + ((size_t)slot * RF_INKLING_CONV_CHANNELS + channel) * RF_INKLING_CONV_BACKUP;
}

static float *backup(const struct rf_inkling_forward *f, int slot, uint32_t channel)
{
    return backup_for(f, slot, channel, f->n);
}

static uint16_t *cache(const struct rf_inkling_forward *f, int slot, bool value)
{
    return f->kv + (f->kv_first[slot] + (value ? f->kv_rows[slot] : 0)) * RF_INKLING_KV_WIDTH;
}

/* The row of position pos in slot's caches. */
static size_t cache_row(const struct rf_inkling_forward *f, int slot, uint32_t pos)
{
    return f->kv_ring[slot] > 0 ? pos % f->kv_ring[slot] : pos;
}

/* attention_inputs without messages: the mix and the norms after it in one launch. */
static void mixed_inputs(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer,
                         const float *cur, const struct blocks *blocks, struct view normed[3])
{
    const uint32_t columns = layer->attn_res_columns;
    const float *weights[3] = {layer->q_norm, layer->k_norm, layer->v_norm};
    if (!layer->global) {
        weights[0] = layer->attn_norm;
    }
    uint16_t *normed16 = inputs16(f, columns);
    const float *normed_mix =
        mix_then(f, blocks, cur, layer->attn_res_query, columns, weights, 3, normed16);
    for (uint32_t j = 0; j < 3; j++) {
        const uint32_t c = layer->global ? j : 0;
        normed[j] = column(normed_mix, columns, c);
        if (normed16 != nullptr) {
            normed[j].p16 = normed16 + (size_t)c * f->n * RF_INKLING_HIDDEN;
        }
    }
}

/* The three normalized attention inputs (Q, K, V) of a visit, steps 1 of LEARNINGS.md 2.4.
 * messages: column j of the loop messages is message j. */
static void attention_inputs(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer,
                             const float *cur, const struct blocks *blocks, const float *messages,
                             struct view normed[3])
{
    struct view inputs[3] = {dense(cur), dense(cur), dense(cur)};
    const uint32_t columns = layer->attn_res_columns;
    if (layer->attn_res_query != nullptr && messages == nullptr) {
        mixed_inputs(f, layer, cur, blocks, normed);
        return;
    }
    if (layer->attn_res_query != nullptr) {
        const float *mixed = mix(f, blocks, cur, layer->attn_res_query, columns);
        for (uint32_t j = 0; j < 3; j++) {
            inputs[j] = column(mixed, columns, layer->global ? j : 0);
        }
    }
    if (messages != nullptr) {
        /* each controller with the norm after it, the three in one launch */
        const float *global_norms[3] = {layer->q_norm, layer->k_norm, layer->v_norm};
        struct rf_inkling_loop_controller_args args[3];
        for (uint32_t j = 0; j < 3; j++) {
            const float *weight = layer->global ? global_norms[j] : layer->attn_norm;
            uint16_t *normed16 = inputs16(f, 1);
            args[j] = control_args(f, layer, (int)j, inputs[j],
                                   column(messages, RF_INKLING_LOOP_CONTROLS, j), weight, normed16,
                                   j, true);
            normed[j] = dense(args[j].normed);
            normed[j].p16 = normed16;
        }
        LAUNCH(f, rf_inkling_loop_controllers(args, 3, f->stream));
        return;
    }
    if (layer->global) {
        normed[0] = dense(rms_norm(f, inputs[0], layer->q_norm));
        normed[1] = dense(rms_norm(f, inputs[1], layer->k_norm));
        normed[2] = dense(rms_norm(f, inputs[2], layer->v_norm));
    } else {
        normed[0] = dense(rms_norm(f, inputs[0], layer->attn_norm));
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
    const float *f16_from[RF_Q4_K_MAX_SEGMENTS]; /* prefill: each input once as f16 */
    const uint16_t *f16[RF_Q4_K_MAX_SEGMENTS];
    uint32_t n_f16;
};

/* A prefill input (RF_INKLING_HIDDEN wide) as f16, converted at its first use in p. */
static const uint16_t *project_f16(struct rf_inkling_forward *f, struct projections *p,
                                   struct view x)
{
    if (x.p16 != nullptr) {
        return x.p16; /* written with the values (f16_inputs) */
    }
    uint32_t i = 0;
    while (i < p->n_f16 && p->f16_from[i] != x.p) {
        i++;
    }
    if (i == p->n_f16) {
        p->f16_from[i] = x.p;
        p->f16[i] = to_f16(f, x, RF_INKLING_HIDDEN);
        p->n_f16++;
    }
    return p->f16[i];
}

/* Queues y = W x for the batch: Q4_K joins the launch (x rounded as llama.cpp does if asked),
 * anything else runs now. */
static void project(struct rf_inkling_forward *f, struct projections *p, const struct rf_weight *w,
                    struct view x, float *y)
{
    if (w->type == RF_Q6_K && w->k == RF_INKLING_HIDDEN && gemm_type(f, w) &&
        !f->o.llama_rounding) {
        gemm(f, w, project_f16(f, p, x), y); /* the input converted once for all */
        return;
    }
    if (w->type != RF_Q4_K || w->k != RF_INKLING_HIDDEN || p->count == RF_Q4_K_MAX_SEGMENTS) {
        matvec(f, w, x, y);
        return;
    }
    struct view in = x;
    if (f->o.llama_rounding) {
        uint32_t r = 0;
        while (r < p->n_rounded && p->rounded_from[r] != x.p) {
            r++;
        }
        if (r == p->n_rounded) {
            p->rounded_from[r] = x.p;
            p->rounded[r] = round_view(f, RF_Q4_K, x, RF_INKLING_HIDDEN).p;
            p->n_rounded++;
        }
        in.p = p->rounded[r];
    }
    if (f->n > RF_BATCH_MAX) {
        p->q4_k[p->count++] = (struct rf_q4_k_segment){
            .weights = w->data, .x16 = project_f16(f, p, in), .y = y, .rows = w->rows};
        return;
    }
    p->q4_k[p->count++] = (struct rf_q4_k_segment){
        .weights = w->data, .x = in.p, .y = y, .rows = w->rows, .x_stride = in.stride};
}

static void project_run(struct rf_inkling_forward *f, struct projections *p)
{
    if (f->n > RF_BATCH_MAX) { /* prefill: matrix products */
        LAUNCH(f, rf_gemm_q4_k_segments(p->q4_k, p->count, RF_INKLING_HIDDEN, f->n, f->stream));
        p->count = 0;
        p->n_f16 = 0;
        return;
    }
    for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
        struct rf_q4_k_segment seg[RF_Q4_K_MAX_SEGMENTS];
        for (uint32_t i = 0; i < p->count; i++) {
            seg[i] = p->q4_k[i];
            seg[i].x += t0 * (seg[i].x_stride != 0 ? seg[i].x_stride : RF_INKLING_HIDDEN);
            seg[i].y += t0 * (seg[i].y_stride != 0 ? seg[i].y_stride : seg[i].rows);
        }
        LAUNCH(f, rf_matvec_q4_k_segments_tokens(seg, p->count, RF_INKLING_HIDDEN, tile(f, t0),
                                                 f->stream));
    }
    p->count = 0;
}

/* A visit's per-token attention tensors, the whole batch's. */
struct attention_io {
    float *q;
    float *k;
    float *v;
    float *rel;
    float *sink;
    float *gate;
    float *k_taps;
    float *v_taps;
    float *kqv;
};

/* rf_inkling_attention's arguments for tokens t0 .. t0 + n - 1 of the batch. */
static struct rf_inkling_attention_args attention_args(const struct rf_inkling_forward *f,
                                                       const struct rf_inkling_layer *layer,
                                                       int slot, uint32_t t0, uint32_t n,
                                                       struct attention_io io, bool tiered)
{
    float *gate = io.gate + (size_t)t0 * RF_INKLING_Q_WIDTH;
    return (struct rf_inkling_attention_args){
        .q = io.q + (size_t)t0 * RF_INKLING_Q_WIDTH,
        .k_cache = cache(f, slot, false),
        .v_cache = cache(f, slot, true),
        .n_keys = f->pos + t0 + 1,
        .n_head = RF_INKLING_HEADS,
        .n_head_kv = RF_INKLING_HEADS_KV,
        .window = layer->global ? 0 : RF_INKLING_WINDOW,
        .rel_bias = layer->rel_bias,
        .rel = io.rel + (size_t)t0 * RF_INKLING_REL * RF_INKLING_HEADS,
        .n_rel = RF_INKLING_REL,
        .extent = RF_INKLING_REL_EXTENT,
        .sink = io.sink + (size_t)t0 * RF_INKLING_HEADS,
        .scale = 1.0f / sqrtf((float)RF_INKLING_HEAD_SIZE),
        .out = io.kqv + (size_t)t0 * RF_INKLING_Q_WIDTH,
        /* gated in place: each element is read just before it is written. A trace may
         * replace kqv_out, so then the gate comes after it. */
        .gate = f->o.trace != nullptr ? nullptr : gate,
        .gated = gate,
        .n_queries = n,
        .ring = f->kv_ring[slot],
        .scratch = f->attn_scratch,
        .scratch_floats = f->attn_scratch_floats,
        .counters = f->attn_counters,
        .scores = tiered ? f->tier_scores : nullptr,
        .scores_stride = f->tier_stride,
        .threshold = f->tier_threshold,
        .recent = RF_INKLING_REL_EXTENT,
        .tail = tiered && f->tier_tail_on ? f->tier_tail : nullptr,
    };
}

enum {
    TIER_TAIL_FLOATS = RF_BATCH_MAX * RF_INKLING_HEADS * RF_INKLING_TIER_TAIL
};

/* The tier of a global slot (keys null if f keeps none). */
static struct rf_inkling_tier slot_tier(const struct rf_inkling_forward *f, int slot)
{
    if (f->tier.keys == nullptr) {
        return f->tier;
    }
    /* the global slots before this one */
    const size_t before = f->tier_first[slot] / ((size_t)RF_INKLING_HEADS_KV * f->o.max_context);
    return (struct rf_inkling_tier){
        .keys = f->tier.keys + RF_INKLING_TIER_KEY_WORDS * f->tier_first[slot],
        .values = f->tier.values +
                  before * rf_inkling_tier_value_words(RF_INKLING_HEADS_KV, f->o.max_context)};
}

/* What the keys the select left out would add, from the tier alone (rf_inkling_tier_tail). */
static void tail(struct rf_inkling_forward *f, struct rf_inkling_tier tier, uint32_t pos,
                 uint32_t n, const float *sink)
{
    const struct rf_inkling_tier_tail_args args = {.scores = f->tier_scores,
                                                   .stride = f->tier_stride,
                                                   .threshold = f->tier_threshold,
                                                   .tier = tier,
                                                   .rows = f->o.max_context,
                                                   .sink = sink,
                                                   .n_keys = pos + 1,
                                                   .n_head = RF_INKLING_HEADS,
                                                   .n_head_kv = RF_INKLING_HEADS_KV,
                                                   .n_queries = n,
                                                   .recent = RF_INKLING_REL_EXTENT,
                                                   .partials = f->tier_tail + TIER_TAIL_FLOATS,
                                                   .tail = f->tier_tail};
    LAUNCH(f, rf_inkling_tier_tail(&args, f->stream));
}

/* rf_inkling_attention_prep's arguments for visit `slot` but those of its tokens (q, k, v, rel, the
 * taps, the cache rows and position, tokens, tau and the in-place or out-of-place inputs). */
static struct rf_inkling_attention_prep_args
prep_args(const struct rf_inkling_forward *f, const struct rf_inkling_layer *layer, int slot)
{
    return (struct rf_inkling_attention_prep_args){
        .q_scale = layer->q_clip,
        .k_conv = layer->k_conv,
        .k_history = history(f, slot, CONV_K),
        .v_conv = layer->v_conv,
        .v_history = history(f, slot, CONV_V),
        .rel_scale = layer->rel_clip,
        .ring = f->kv_ring[slot],
        .heads = RF_INKLING_HEADS,
        .heads_kv = RF_INKLING_HEADS_KV,
        .n_rel = RF_INKLING_REL,
        .qk_threshold = f->m->qk_clip,
        .rel_threshold = f->m->rel_clip,
        /* (x + conv) / sqrt(5), or / sqrt(9) = 3 with the dynamic taps */
        .conv_scale = 1.0f / sqrtf(layer->global ? 9.0f : 5.0f),
        .v_eps = f->m->rms_eps,
    };
}

/* Scores every old key of the tile's n queries (from position pos) by the tier and keeps the
 * top ones per query (rf_inkling_tier_scan, rf_inkling_tier_select), and the tail of the rest if
 * on. */
static void select_old_keys(struct rf_inkling_forward *f, struct rf_inkling_tier tier,
                            const float *q, uint32_t pos, uint32_t n, const float *sink)
{
    const struct rf_inkling_tier_scan_args scan = {.q = q,
                                                   .tier = tier,
                                                   .rows = f->o.max_context,
                                                   .n_keys = pos + 1,
                                                   .n_head = RF_INKLING_HEADS,
                                                   .n_head_kv = RF_INKLING_HEADS_KV,
                                                   .n_queries = n,
                                                   .scale =
                                                       1.0f / sqrtf((float)RF_INKLING_HEAD_SIZE),
                                                   .scores = f->tier_scores,
                                                   .stride = f->tier_stride};
    const struct rf_inkling_tier_select_args select = {.scores = f->tier_scores,
                                                       .stride = f->tier_stride,
                                                       .n_keys = pos + 1,
                                                       .n_head = RF_INKLING_HEADS,
                                                       .n_queries = n,
                                                       .recent = RF_INKLING_REL_EXTENT,
                                                       .top = f->tier_top,
                                                       .threshold = f->tier_threshold};
    LAUNCH(f, rf_inkling_tier_scan(&scan, f->stream));
    LAUNCH(f, rf_inkling_tier_select(&select, f->stream));
    if (f->tier_tail_on) {
        tail(f, tier, pos, n, sink);
    }
}

/* The tile from token t0: its keys and values into the caches (and the tier), then, if
 * `queries`, its queries over every key up to each. */
static void attend(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer, int slot,
                   uint32_t t0, const float *tau, struct attention_io io, bool queries)
{
    const uint32_t n = tile(f, t0);
    const uint32_t pos = f->pos + t0;
    float *q = io.q + (size_t)t0 * RF_INKLING_Q_WIDTH;
    float *k = io.k + (size_t)t0 * RF_INKLING_KV_WIDTH;
    float *v = io.v + (size_t)t0 * RF_INKLING_KV_WIDTH;
    float *rel = io.rel + (size_t)t0 * RF_INKLING_REL * RF_INKLING_HEADS;
    const size_t taps = (size_t)t0 * RF_INKLING_CONV * RF_INKLING_HEADS_KV;
    const bool tracing = f->o.trace != nullptr;
    struct rf_inkling_attention_prep_args prep = prep_args(f, layer, slot);
    prep.q = q;
    prep.k = k;
    prep.k_taps = io.k_taps != nullptr ? io.k_taps + taps : nullptr;
    prep.v = v;
    prep.v_taps = io.v_taps != nullptr ? io.v_taps + taps : nullptr;
    prep.rel = rel;
    /* A trace may replace K and V: then they are stored after it, below. */
    prep.k_cache = tracing ? nullptr : cache(f, slot, false);
    prep.v_cache = tracing ? nullptr : cache(f, slot, true);
    prep.cache_pos = pos;
    prep.tokens = n;
    prep.k_backup = backup(f, slot, CONV_K);
    prep.v_backup = backup(f, slot, CONV_V);
    for (uint32_t t = 0; t < n; t++) {
        prep.tau[t] = layer->global ? tau[t0 + t] : 1.0f;
    }
    LAUNCH(f, rf_inkling_attention_prep(&prep, f->stream));
    trace(f, "Qcur", slot, q, RF_INKLING_Q_WIDTH);
    trace(f, "Kcur", slot, k, RF_INKLING_KV_WIDTH);
    trace(f, "Vcur", slot, v, RF_INKLING_KV_WIDTH);
    trace(f, "Rcur", slot, rel, (size_t)RF_INKLING_REL * RF_INKLING_HEADS);
    for (uint32_t t = 0; tracing && t < n; t++) {
        const size_t row = cache_row(f, slot, pos + t) * RF_INKLING_KV_WIDTH;
        LAUNCH(f, rf_inkling_store_kv(k + (size_t)t * RF_INKLING_KV_WIDTH,
                                      v + (size_t)t * RF_INKLING_KV_WIDTH, RF_INKLING_KV_WIDTH,
                                      cache(f, slot, false) + row, cache(f, slot, true) + row, 0,
                                      f->stream));
    }

    /* the tier follows the f16 rows; global attention may read by it */
    const bool has_tier = layer->global && f->tier.keys != nullptr;
    const struct rf_inkling_tier tier = slot_tier(f, slot);
    if (has_tier) {
        LAUNCH(f, rf_inkling_tier_store(cache(f, slot, false), cache(f, slot, true),
                                        RF_INKLING_HEADS_KV, f->o.max_context, pos, n, tier,
                                        f->stream));
    }
    if (!queries) {
        return;
    }
    /* worth it once some query has more than tier_top keys past the newest RF_INKLING_REL_EXTENT */
    const bool tiered =
        has_tier && f->tier_top > 0 && pos + n > (size_t)RF_INKLING_REL_EXTENT + f->tier_top;
    if (tiered) {
        select_old_keys(f, tier, q, pos, n, io.sink + (size_t)t0 * RF_INKLING_HEADS);
    }

    const struct rf_inkling_attention_args args = attention_args(f, layer, slot, t0, n, io, tiered);
    LAUNCH(f, rf_inkling_attention(&args, f->stream));
}

/* The keys and values of a whole prefill batch into the caches (and the tier), its queries
 * prepared: rf_inkling_attention_prep out of place, its tokens in parallel. */
static void prep_whole(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer, int slot,
                       struct attention_io io)
{
    const uint32_t n = f->n;
    struct rf_inkling_attention_prep_args prep = prep_args(f, layer, slot);
    prep.q = io.q;
    prep.k = scratch(f, (size_t)n * RF_INKLING_KV_WIDTH);
    prep.k_taps = io.k_taps;
    prep.v = scratch(f, (size_t)n * RF_INKLING_KV_WIDTH);
    prep.v_taps = io.v_taps;
    prep.rel = io.rel;
    prep.k_cache = cache(f, slot, false);
    prep.v_cache = cache(f, slot, true);
    prep.cache_pos = f->pos;
    prep.tokens = n;
    prep.k_in = io.k;
    prep.v_in = io.v;
    prep.tau_tokens = layer->global ? f->tau_global : f->tau_window;
    LAUNCH(f, rf_inkling_attention_prep(&prep, f->stream));
    if (layer->global && f->tier.keys != nullptr) {
        LAUNCH(f, rf_inkling_tier_store(cache(f, slot, false), cache(f, slot, true),
                                        RF_INKLING_HEADS_KV, f->o.max_context, f->pos, n,
                                        slot_tier(f, slot), f->stream));
    }
}

static void attention_proj_exl3(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer,
                                const struct view normed[3], float *q, float *rel, float *gate,
                                float *k, float *v)
{
    const struct rf_exl3_weight *ws[5] = {&layer->exl3_q, &layer->exl3_rel, &layer->exl3_gate,
                                          &layer->exl3_k, &layer->exl3_v};
    const struct view xs[5] = {normed[0], normed[0], normed[0], normed[1], normed[2]};
    float *ys[5] = {q, rel, gate, k, v};
    bool same_rate = true;
    for (int s = 1; s < 5; s++) {
        same_rate = same_rate && ws[s]->bits == ws[0]->bits && ws[s]->half_bit == ws[0]->half_bit &&
                    ws[s]->cb == ws[0]->cb;
    }
    if (!same_rate) {
        for (int s = 0; s < 5; s++) {
            exl3_linear_run(f, ws[s], xs[s], ys[s]);
        }
        return;
    }
    const size_t xh_step = (size_t)f->n * RF_INKLING_HIDDEN;
    uint16_t *xh_all = (uint16_t *)(void *)scratch(f, (5U * xh_step + 1U) / 2U);
    struct rf_exl3_had_seg hsegs[5];
    struct rf_exl3_linear_seg lsegs[5];
    for (int s = 0; s < 5; s++) {
        uint16_t *xh = xh_all + (size_t)s * xh_step;
        const bool use_f16 = xs[s].p16 != nullptr;
        hsegs[s] = (struct rf_exl3_had_seg){
            .x_f32 = use_f16 ? nullptr : xs[s].p,
            .x_f16 = use_f16 ? xs[s].p16 : nullptr,
            .x_stride = use_f16 ? RF_INKLING_HIDDEN : xs[s].stride,
            .suh = ws[s]->suh,
            .xh = xh,
        };
        lsegs[s] =
            (struct rf_exl3_linear_seg){.w = ws[s], .xh = xh, .y = ys[s], .y_stride = ws[s]->rows};
    }
    const bool inv = (f->o.features || f->o.batch_invariant) && f->n <= RF_BATCH_MAX;
    LAUNCH(f, rf_exl3_had128_in_multi(hsegs, 5, RF_INKLING_HIDDEN, f->n, f->stream));
    LAUNCH(f, rf_exl3_linear_segments(lsegs, 5, f->n, inv, nullptr, f->stream));
}

/* Attention of a visit, from its normalized inputs to attn_out. */
static float *attention(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer,
                        int slot, const struct view normed[3], const float *tau)
{
    const size_t n = f->n;
    float *q = scratch(f, n * RF_INKLING_Q_WIDTH);
    float *k = scratch(f, n * RF_INKLING_KV_WIDTH);
    float *v = scratch(f, n * RF_INKLING_KV_WIDTH);
    float *rel = scratch(f, n * RF_INKLING_REL * RF_INKLING_HEADS);
    float *sink = scratch(f, n * RF_INKLING_HEADS);
    float *gate = scratch(f, n * RF_INKLING_Q_WIDTH);
    float *k_taps = nullptr;
    float *v_taps = nullptr;
    if (f->m->is_exl3) {
        attention_proj_exl3(f, layer, normed, q, rel, gate, k, v);
        matvec(f, &layer->sink, normed[0], sink);
        if (layer->global) {
            k_taps = scratch(f, n * RF_INKLING_CONV * RF_INKLING_HEADS_KV);
            v_taps = scratch(f, n * RF_INKLING_CONV * RF_INKLING_HEADS_KV);
            matvec(f, &layer->k_conv_proj, normed[1], k_taps);
            matvec(f, &layer->v_conv_proj, normed[2], v_taps);
        }
    } else {
        struct projections p = {0};
        project(f, &p, &layer->q, normed[0], q);
        project(f, &p, &layer->rel, normed[0], rel);
        project(f, &p, &layer->sink, normed[0], sink);
        project(f, &p, &layer->gate, normed[0], gate);
        project(f, &p, &layer->k, normed[1], k);
        project(f, &p, &layer->v, normed[2], v);
        if (layer->global) {
            k_taps = scratch(f, n * RF_INKLING_CONV * RF_INKLING_HEADS_KV);
            v_taps = scratch(f, n * RF_INKLING_CONV * RF_INKLING_HEADS_KV);
            project(f, &p, &layer->k_conv_proj, normed[1], k_taps);
            project(f, &p, &layer->v_conv_proj, normed[2], v_taps);
        }
        project_run(f, &p);
    }

    float *kqv = scratch(f, n * RF_INKLING_Q_WIDTH);
    const struct attention_io io = {.q = q,
                                    .k = k,
                                    .v = v,
                                    .rel = rel,
                                    .sink = sink,
                                    .gate = gate,
                                    .k_taps = k_taps,
                                    .v_taps = v_taps,
                                    .kqv = kqv};
    /* A prefill batch's keys all go in first, then its queries in one call, on the matrix
     * instructions. Exact even with the tier (its rows stored all the same): tile by tile
     * through the tier, a 37K-token prompt filled at 575 tok/s instead of 1390. */
    const bool whole = f->n > RF_BATCH_MAX;
    for (uint32_t t0 = 0; !whole && t0 < f->n; t0 += RF_BATCH_MAX) {
        attend(f, layer, slot, t0, tau, io, true);
    }
    /* Untraced, the prefill kernel writes the gated output alone, as f16 for the output
     * projection's matrix instructions. */
    uint16_t *gated16 = nullptr;
    if (whole) {
        prep_whole(f, layer, slot, io);
        struct rf_inkling_attention_args args = attention_args(f, layer, slot, 0, f->n, io, false);
        if (f->o.trace == nullptr && !f->o.llama_rounding &&
            (f->m->is_exl3 || gemm_type(f, &layer->out))) {
            gated16 = (uint16_t *)(void *)scratch(f, n * RF_INKLING_Q_WIDTH / 2);
            args.out = nullptr;
            args.gated = nullptr;
            args.gated16 = gated16;
        }
        LAUNCH(f, rf_inkling_attention_prefill(&args, f->stream));
    }
    trace(f, "kqv_out", slot, kqv, RF_INKLING_Q_WIDTH);
    if (f->o.trace != nullptr) {
        LAUNCH(f, rf_mul_sigmoid(kqv, gate, (uint32_t)(n * RF_INKLING_Q_WIDTH), gate, f->stream));
    }
    /* The output projection; its convolution is the caller's, fused with the add after it. */
    float *out = scratch(f, n * RF_INKLING_HIDDEN);
    if (f->m->is_exl3) {
        const struct view gv = {.p = gate, .stride = RF_INKLING_Q_WIDTH, .p16 = gated16};
        exl3_linear_run(f, &layer->exl3_out, gv, out);
    } else if (gated16 != nullptr) {
        gemm(f, &layer->out, gated16, out);
    } else {
        matvec(f, &layer->out, (struct view){.p = gate, .stride = RF_INKLING_Q_WIDTH}, out);
    }
    return out;
}

/* rf_inkling_router_f32 over n tokens of x: logits and norm per token, the picks in f->ids and
 * their weights in f->expert_weights; groups not null: the picks grouped by expert too. */
static struct rf_inkling_router_f32_args router_args(const struct rf_inkling_forward *f,
                                                     const struct rf_inkling_layer *layer,
                                                     const float *x, uint32_t n, float *logits,
                                                     float *norm, struct rf_moe_groups *groups)
{
    return (struct rf_inkling_router_f32_args){
        .weights = (const float *)(const void *)layer->router.data,
        .x = x,
        .k = RF_INKLING_HIDDEN,
        .bias = layer->router_bias,
        .n_expert = RF_INKLING_EXPERTS,
        .n_used = RF_INKLING_EXPERTS_USED,
        .scale = f->m->expert_weights_scale,
        .logits = logits,
        .probs = nullptr,
        .ids = f->ids,
        .norm = norm,
        .scaled = f->expert_weights,
        .counter = f->counter,
        .tokens = n,
        .groups = groups,
    };
}

static void experts_tile_exl3(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer,
                              const float *x, uint32_t n, float *logits, float *norm, float *out,
                              const float **deferred)
{
    const struct rf_inkling_model *m = f->m;
    const size_t situ_count = (size_t)n * RF_INKLING_EXPERTS_USED * RF_INKLING_EXPERT_FF;
    const uint32_t picks = n * RF_INKLING_EXPERTS_USED;
    const bool use_groups = n > 1 || f->o.features || f->o.batch_invariant;
    const struct rf_inkling_router_f32_args rargs =
        router_args(f, layer, x, n, logits, norm, use_groups ? f->groups : nullptr);
    LAUNCH(f, rf_inkling_router_f32(&rargs, f->stream));

    uint16_t *xh_g = (uint16_t *)(void *)scratch(f, ((size_t)picks * RF_INKLING_HIDDEN + 1U) / 2U);
    uint16_t *xh_u = (uint16_t *)(void *)scratch(f, ((size_t)picks * RF_INKLING_HIDDEN + 1U) / 2U);
    float *gate = scratch(f, situ_count);
    float *up = scratch(f, situ_count);
    uint16_t *xh_d =
        (uint16_t *)(void *)scratch(f, ((size_t)picks * RF_INKLING_EXPERT_FF + 1U) / 2U);
    float *picked = scratch(f, (size_t)picks * RF_INKLING_HIDDEN);

    LAUNCH(f, rf_exl3_moe_had128_in_dual(x, nullptr, RF_INKLING_HIDDEN, layer->exl3_moe_gate.suh,
                                         layer->exl3_moe_up.suh, f->ids, RF_INKLING_HIDDEN, picks,
                                         RF_INKLING_EXPERTS_USED, xh_g, xh_u, f->stream));
    const struct rf_moe_groups *grp = use_groups ? f->groups : nullptr;
    bool had_done = true;
    LAUNCH(f, rf_exl3_moe_matvec_dual(&layer->exl3_moe_gate, &layer->exl3_moe_up, xh_g, xh_u,
                                      f->ids, grp, picks, gate, up, &had_done, f->stream));
    LAUNCH(f, rf_exl3_moe_swiglu_had128_in(
                  gate, up, had_done ? nullptr : layer->exl3_moe_gate.svh,
                  had_done ? nullptr : layer->exl3_moe_up.svh, m->situ_beta, m->situ_linear_beta,
                  layer->exl3_moe_down.suh, f->ids, RF_INKLING_EXPERT_FF, picks, xh_d, f->stream));
    LAUNCH(f,
           rf_exl3_moe_matvec(&layer->exl3_moe_down, xh_d, f->ids, grp, picks, picked, f->stream));
    if (deferred != nullptr) {
        *deferred = picked;
        return;
    }
    LAUNCH(f, rf_moe_weighted_sum(picked, f->expert_weights, RF_INKLING_EXPERTS_USED,
                                  RF_INKLING_HIDDEN, n, out, f->stream));
}

/* One tile's experts (n tokens; x and out are the tile's) into out; or, given *deferred and
 * when the grouped kernels ran, their outputs left in *deferred for the convolution to sum
 * (rf_inkling_conv_args.picked) and out unwritten. */
static void experts_tile(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer,
                         int slot, const float *x, uint32_t n, float *out, const float **deferred)
{
    const struct rf_inkling_model *m = f->m;
    float *logits = scratch(f, (size_t)n * RF_INKLING_EXPERTS);
    float *probs = scratch(f, (size_t)n * RF_INKLING_EXPERTS);
    float *norm = scratch(f, (size_t)n * RF_INKLING_EXPERTS_USED);
    const size_t situ_count = (size_t)n * RF_INKLING_EXPERTS_USED * RF_INKLING_EXPERT_FF;
    const uint32_t picks = n * RF_INKLING_EXPERTS_USED;
    if (m->is_exl3) {
        experts_tile_exl3(f, layer, x, n, logits, norm, out, deferred);
        return;
    }
    const bool grouped = n > 1; /* one token: the tuned one-token kernels */
    const bool q8 = layer->down.type == RF_Q8_0;
    if (n == 1 && f->o.trace == nullptr && layer->router.type == RF_F32 && !f->o.llama_rounding &&
        (q8 || layer->down.type == RF_Q5_0)) {
        /* all in one launch, the same bits as the calls below (in batches that ran slower) */
        const struct rf_inkling_moe_decode_args args = {
            .router = router_args(f, layer, x, n, logits, norm, nullptr),
            .gate_up = layer->gate_up.data,
            .gate_up_stride = layer->gate_up_stride,
            .situ_beta = m->situ_beta,
            .situ_linear_beta = m->situ_linear_beta,
            .down = layer->down.data,
            .down_stride = layer->down_stride,
            .down_type = layer->down.type,
            .ff = RF_INKLING_EXPERT_FF,
            .s = scratch(f, situ_count),
            .out = out,
            .counters = f->moe_counters,
            .launch = f->moe_launch == UINT32_MAX ? 1 : f->moe_launch + 1,
        };
        f->moe_launch = args.launch;
        LAUNCH(f, rf_inkling_moe_decode(&args, f->stream));
        return;
    }
    if (f->o.trace == nullptr && layer->router.type == RF_F32) {
        const struct rf_inkling_router_f32_args args =
            router_args(f, layer, x, n, logits, norm, n > 1 ? f->groups : nullptr);
        LAUNCH(f, rf_inkling_router_f32(&args, f->stream));
    } else {
        /* Traced: each step on its own, so that a trace can replace what the next one reads
         * (a traced batch is one tile). */
        matvec(f, &layer->router, dense(x), logits);
        trace(f, "ffn_moe_logits", slot, logits, RF_INKLING_EXPERTS);
        LAUNCH(f, rf_inkling_router(logits, layer->router_bias, RF_INKLING_EXPERTS,
                                    RF_INKLING_EXPERTS_USED, n, probs, f->ids, norm, f->stream));
        trace(f, "ffn_moe_probs", slot, probs, RF_INKLING_EXPERTS);
        trace(f, "ffn_moe_topk", slot, f->ids, RF_INKLING_EXPERTS_USED);
        trace(f, "ffn_moe_weights_norm", slot, norm, RF_INKLING_EXPERTS_USED);
        /* ggml_scale by expert_weights_scale */
        LAUNCH(f, rf_scale(norm, n * RF_INKLING_EXPERTS_USED, m->expert_weights_scale,
                           f->expert_weights, f->stream));
        if (n > 1) {
            LAUNCH(f, rf_moe_group(f->ids, n * RF_INKLING_EXPERTS_USED, f->groups, f->stream));
        }
    }

    struct view in = dense(x);
    if (f->o.llama_rounding) {
        in = round_view(f, RF_Q4_K, in, RF_INKLING_HIDDEN);
    }
    float *s = scratch(f, situ_count);
    if (grouped) { /* the router grouped the picks */
        LAUNCH(f, rf_moe_matvec_situ_q4_k_grouped(
                      layer->gate_up.data, layer->gate_up_stride, 2 * RF_INKLING_EXPERT_FF,
                      RF_INKLING_HIDDEN, f->groups, picks, RF_INKLING_EXPERTS_USED, in.p, in.stride,
                      m->situ_beta, m->situ_linear_beta, s, f->stream));
    } else {
        LAUNCH(f, rf_moe_matvec_situ_q4_k(layer->gate_up.data, layer->gate_up_stride,
                                          2 * RF_INKLING_EXPERT_FF, RF_INKLING_HIDDEN, f->ids,
                                          RF_INKLING_EXPERTS_USED, in.p, 0, m->situ_beta,
                                          m->situ_linear_beta, s, f->stream));
    }
    const float *s_in = s;
    if (f->o.llama_rounding) {
        float *rounded = scratch(f, situ_count);
        LAUNCH(f, rf_round_input(layer->down.type, s, (uint32_t)situ_count, rounded, f->stream));
        s_in = rounded;
    }
    if (grouped) {
        float *picked = scratch(f, (size_t)picks * RF_INKLING_HIDDEN);
        LAUNCH(f, (q8 ? rf_moe_matvec_q8_0_grouped : rf_moe_matvec_q5_0_grouped)(
                      layer->down.data, layer->down_stride, RF_INKLING_HIDDEN, RF_INKLING_EXPERT_FF,
                      f->groups, picks, s_in, picked, f->stream));
        if (deferred != nullptr) {
            *deferred = picked;
            return;
        }
        LAUNCH(f, rf_moe_weighted_sum(picked, f->expert_weights, RF_INKLING_EXPERTS_USED,
                                      RF_INKLING_HIDDEN, n, out, f->stream));
    } else {
        LAUNCH(f, (q8 ? rf_moe_matvec_sum_q8_0 : rf_moe_matvec_sum_q5_0)(
                      layer->down.data, layer->down_stride, RF_INKLING_HIDDEN, RF_INKLING_EXPERT_FF,
                      f->ids, f->expert_weights, RF_INKLING_EXPERTS_USED, s_in, out, f->stream));
    }
}

/* The experts of a prefill batch: routed, then the picks sorted by expert and each expert's
 * rows read once for all its picks. */
static void experts_prefill(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer,
                            const float *x, const uint16_t *x16, float *out)
{
    const struct rf_inkling_model *m = f->m;
    const uint32_t n = f->n;
    float *logits = scratch(f, (size_t)n * RF_INKLING_EXPERTS);
    float *norm = scratch(f, (size_t)n * RF_INKLING_EXPERTS_USED);
    const struct rf_inkling_router_f32_args args =
        router_args(f, layer, x, n, logits, norm, nullptr);
    LAUNCH(f, rf_inkling_router_f32(&args, f->stream));
    const uint32_t picks = n * RF_INKLING_EXPERTS_USED;
    LAUNCH(f, rf_moe_sort(f->ids, picks, RF_INKLING_EXPERTS, f->sorted, f->stream));
    if (m->is_exl3) {
        const size_t situ_count = (size_t)picks * RF_INKLING_EXPERT_FF;
        LAUNCH(f, rf_exl3_moe_pack64(f->sorted, f->stream));
        uint32_t max_tiles = picks / 64U + RF_INKLING_EXPERTS;
        if (max_tiles > RF_MOE_MAX_TILES) {
            max_tiles = RF_MOE_MAX_TILES;
        }
        uint16_t *xh_g =
            (uint16_t *)(void *)scratch(f, ((size_t)picks * RF_INKLING_HIDDEN + 1U) / 2U);
        uint16_t *xh_u =
            (uint16_t *)(void *)scratch(f, ((size_t)picks * RF_INKLING_HIDDEN + 1U) / 2U);
        float *gate = scratch(f, situ_count);
        float *up = scratch(f, situ_count);
        uint16_t *xh_d =
            (uint16_t *)(void *)scratch(f, ((size_t)picks * RF_INKLING_EXPERT_FF + 1U) / 2U);
        float *picked = scratch(f, (size_t)picks * RF_INKLING_HIDDEN);

        LAUNCH(f, rf_exl3_moe_had128_in_dual(x16 != nullptr ? nullptr : x, x16, RF_INKLING_HIDDEN,
                                             layer->exl3_moe_gate.suh, layer->exl3_moe_up.suh,
                                             f->ids, RF_INKLING_HIDDEN, picks,
                                             RF_INKLING_EXPERTS_USED, xh_g, xh_u, f->stream));
        LAUNCH(f, rf_exl3_moe_gemm_dual(&layer->exl3_moe_gate, &layer->exl3_moe_up, xh_g, xh_u,
                                        f->sorted, max_tiles, gate, up, f->stream));
        LAUNCH(f,
               rf_exl3_moe_swiglu_had128_in(gate, up, nullptr, nullptr, m->situ_beta,
                                            m->situ_linear_beta, layer->exl3_moe_down.suh, f->ids,
                                            RF_INKLING_EXPERT_FF, picks, xh_d, f->stream));
        LAUNCH(f, rf_exl3_moe_gemm(&layer->exl3_moe_down, xh_d, f->sorted, max_tiles, picked,
                                   f->stream));
        LAUNCH(f, rf_moe_weighted_sum(picked, f->expert_weights, RF_INKLING_EXPERTS_USED,
                                      RF_INKLING_HIDDEN, n, out, f->stream));
        return;
    }
    struct view in = dense(x);
    if (f->o.llama_rounding) {
        in = round_view(f, RF_Q4_K, in, RF_INKLING_HIDDEN);
    }
    /* the GEMMs take their inputs as f16 (their products would round them to it anyway) */
    const uint16_t *in16 = x16 != nullptr ? x16 : to_f16(f, in, RF_INKLING_HIDDEN);
    const size_t situ_count = (size_t)picks * RF_INKLING_EXPERT_FF;
    uint16_t *s16 = (uint16_t *)(void *)scratch(f, situ_count / 2);
    if (f->o.llama_rounding) {
        float *s = scratch(f, situ_count);
        LAUNCH(f, rf_moe_gemm_situ_q4_k(layer->gate_up.data, layer->gate_up_stride,
                                        RF_INKLING_EXPERT_FF, RF_INKLING_HIDDEN, f->sorted, picks,
                                        RF_INKLING_EXPERTS_USED, in16, RF_INKLING_HIDDEN,
                                        m->situ_beta, m->situ_linear_beta, s, nullptr, f->stream));
        float *rounded = scratch(f, situ_count);
        LAUNCH(f, rf_round_input(layer->down.type, s, (uint32_t)situ_count, rounded, f->stream));
        LAUNCH(f, rf_to_f16(rounded, RF_INKLING_EXPERT_FF, picks, RF_INKLING_EXPERT_FF, s16,
                            RF_INKLING_EXPERT_FF, f->stream));
    } else {
        LAUNCH(f,
               rf_moe_gemm_situ_q4_k(layer->gate_up.data, layer->gate_up_stride,
                                     RF_INKLING_EXPERT_FF, RF_INKLING_HIDDEN, f->sorted, picks,
                                     RF_INKLING_EXPERTS_USED, in16, RF_INKLING_HIDDEN, m->situ_beta,
                                     m->situ_linear_beta, nullptr, s16, f->stream));
    }
    float *picked = scratch(f, (size_t)picks * RF_INKLING_HIDDEN);
    LAUNCH(f, (layer->down.type == RF_Q8_0 ? rf_moe_gemm_q8_0 : rf_moe_gemm_q5_0)(
                  layer->down.data, layer->down_stride, RF_INKLING_HIDDEN, RF_INKLING_EXPERT_FF,
                  f->sorted, picks, s16, picked, f->stream));
    LAUNCH(f, rf_moe_weighted_sum(picked, f->expert_weights, RF_INKLING_EXPERTS_USED,
                                  RF_INKLING_HIDDEN, n, out, f->stream));
}

/* The mixture of experts of a visit, from the normalized input to ffn_moe_out. *picked set:
 * the experts' outputs, still to be summed (experts_tile), and the result not yet written. */
static float *experts(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer, int slot,
                      const float *x, const uint16_t *x16, const float **picked)
{
    float *out = scratch(f, (size_t)f->n * RF_INKLING_HIDDEN);
    *picked = nullptr;
    if (f->n > RF_BATCH_MAX && layer->router.type == RF_F32) {
        experts_prefill(f, layer, x, x16, out);
        return out;
    }
    /* one tile, untraced: the sum can go into the convolution after */
    const bool defer = f->n <= RF_BATCH_MAX && f->o.trace == nullptr;
    for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
        experts_tile(f, layer, slot, x + (size_t)t0 * RF_INKLING_HIDDEN, tile(f, t0),
                     out + (size_t)t0 * RF_INKLING_HIDDEN, defer ? picked : nullptr);
    }
    trace(f, "ffn_moe_out", slot, out, RF_INKLING_HIDDEN);
    return out;
}

/* A post-attention or post-FFN convolution (no taps) with the residual add after it:
 * x = conv(x) in place, sum = base + x. sum null: the convolution alone. picked not null:
 * x is the weighted sum of these expert outputs, which the convolution forms (experts). */
static float *conv_add(struct rf_inkling_forward *f, const float *weight, int slot,
                       uint32_t channel, float *x, const float *base, float *sum,
                       const float *picked)
{
    /* in place, or for a prefill batch apart, so that its tokens go in parallel */
    float *y = f->n > RF_BATCH_MAX ? scratch(f, (size_t)f->n * RF_INKLING_HIDDEN) : x;
    const struct rf_inkling_conv_args args = {
        .x = x,
        .weight = weight,
        .history = history(f, slot, channel),
        .backup = backup(f, slot, channel),
        .channels = RF_INKLING_HIDDEN,
        .inv_scale = 1.0f / sqrtf(5.0f),
        .y = y,
        .base = base,
        .sum = sum,
        .tokens = f->n,
        .picked = picked,
        .expert_weights = f->expert_weights,
        .n_used = RF_INKLING_EXPERTS_USED,
    };
    /* One token, untraced, the experts already summed: left for the mix after it. */
    if (f->n == 1 && picked == nullptr && f->o.trace == nullptr && f->ok) {
        flush_conv(f);
        f->conv = args;
        f->conv_pending = true;
        return y;
    }
    LAUNCH(f, rf_inkling_short_conv(&args, f->stream));
    return y;
}

/* The previous loop pass's blocks after its first core block, and its output. */
struct core_bank {
    struct blocks blocks;
    const float *out;
};

/*
 * One layer visit (graph::build_layer): `slot` names its caches, ip its physical layer.
 * messages (4 columns, as mix() leaves them) is null on the first pass and outside the core.
 * The output goes to out.
 */
static void visit(struct rf_inkling_forward *f, int slot, int ip, const float *cur,
                  struct blocks *blocks, const float *messages, const float *tau, float *out)
{
    const struct rf_inkling_layer *layer = &f->m->layers[ip];
    const size_t n = f->n;
    struct view normed[3] = {0};
    attention_inputs(f, layer, cur, blocks, messages, normed);
    float *attn = attention(f, layer, slot, normed, tau);

    /* The first layer of each block starts a new stream; its input joins the blocks. */
    float *ffn_inp = nullptr;
    if (ip % RF_INKLING_BLOCK == 0) {
        if (blocks->n == MAX_BLOCKS) {
            launch(f, hipErrorInvalidValue, "too many residual blocks");
            return;
        }
        blocks->b[blocks->n++] = cur;
        attn = conv_add(f, layer->attn_post_conv, slot, CONV_ATTN, attn, nullptr, nullptr, nullptr);
        ffn_inp = attn;
    } else {
        /* (On the first layer of a block attn_out is ffn_inp, the name llama.cpp keeps.) */
        float *sum = scratch(f, n * RF_INKLING_HIDDEN);
        attn = conv_add(f, layer->attn_post_conv, slot, CONV_ATTN, attn, cur, sum, nullptr);
        trace(f, "attn_out", slot, attn, RF_INKLING_HIDDEN);
        if (f->o.trace != nullptr) { /* the trace may have replaced attn_out */
            LAUNCH(f, rf_add(cur, attn, (uint32_t)(n * RF_INKLING_HIDDEN), sum, f->stream));
        }
        ffn_inp = sum;
    }
    trace(f, "ffn_inp", slot, ffn_inp, RF_INKLING_HIDDEN);

    const float *x = nullptr;
    uint16_t *x16 = inputs16(f, 1);
    if (messages == nullptr) {
        x = mix_then(f, blocks, ffn_inp, layer->ffn_res_query, 1, &layer->ffn_norm, 1, x16);
    } else {
        const float *h = mix(f, blocks, ffn_inp, layer->ffn_res_query, 1);
        x = control_norm(f, layer, 3, dense(h), column(messages, RF_INKLING_LOOP_CONTROLS, 3),
                         layer->ffn_norm, x16);
    }
    const float *picked = nullptr;
    float *ffn = experts(f, layer, slot, x, x16, &picked);
    ffn = conv_add(f, layer->ffn_post_conv, slot, CONV_FFN, ffn, ffn_inp, out, picked);
    trace(f, "ffn_out", slot, ffn, RF_INKLING_HIDDEN);
    if (f->o.trace != nullptr) { /* the trace may have replaced ffn_out */
        LAUNCH(f, rf_add(ffn_inp, ffn, (uint32_t)(n * RF_INKLING_HIDDEN), out, f->stream));
    }
    trace(f, "l_out", slot, out, RF_INKLING_HIDDEN);
}

/* Visit `slot` of physical layer ip with the core's messages from `bank` (null: none). Its
 * output stays; everything else it took from the arena is given back. */
static const float *visit_kept(struct rf_inkling_forward *f, int slot, int ip, const float *cur,
                               struct blocks *blocks, const struct core_bank *bank,
                               const float *tau)
{
    float *out = scratch(f, (size_t)f->n * RF_INKLING_HIDDEN);
    const size_t mark = f->arena_used;
    const float *messages = nullptr;
    if (bank != nullptr) {
        messages =
            mix(f, &bank->blocks, bank->out, f->m->layers[ip].msg_query, RF_INKLING_LOOP_CONTROLS);
    }
    visit(f, slot, ip, cur, blocks, messages, tau, out);
    f->arena_used = mark;
    return out;
}

/* Log-scaled position of the global layers: 1 + alpha * log(max(1, (pos + 1) / floor)). */
static float tau_at(const struct rf_inkling_model *m, uint32_t pos)
{
    const float t = ((float)pos + 1.0f) * (1.0f / m->log_scale_floor);
    return logf(fmaxf(t, 1.0f)) * m->log_scale_alpha + 1.0f;
}

/* The embedding rows of the batch's tokens, normalized (build_inputs). */
static const float *embed(struct rf_inkling_forward *f, const int32_t *tokens, uint32_t n)
{
    float *x = scratch(f, (size_t)n * RF_INKLING_HIDDEN);
    if (f->m->is_exl3) {
        const size_t row_u16 =
            (size_t)((RF_INKLING_HIDDEN + RF_EXL3_EMBED_GROUP - 1U) / RF_EXL3_EMBED_GROUP) *
            (1U + 16U * f->m->exl3_embd_bits);
        for (uint32_t t = 0; t < n && f->ok; t++) {
            if (!rf_exl3_dequant_embed_row(f->m->exl3_embd + (size_t)tokens[t] * row_u16,
                                           RF_INKLING_HIDDEN, f->m->exl3_embd_bits,
                                           f->m->exl3_embd_signs, f->embd[t])) {
                f->ok = false;
            }
        }
    } else {
        for (uint32_t t = 0; t < n && f->ok; t++) {
            if (!rf_dequantize_row(RF_Q4_K, f->m->token_embd, (size_t)tokens[t], RF_INKLING_HIDDEN,
                                   f->embd[t])) {
                f->ok = false;
            }
        }
    }
    LAUNCH(f, hipMemcpyAsync(x, f->embd, (size_t)n * sizeof f->embd[0], hipMemcpyHostToDevice,
                             f->stream));
    /* f->embd is pageable host memory: the copy is done once the call returns. */
    LAUNCH(f, rf_rms_norm(x, f->m->token_embd_norm, n, RF_INKLING_HIDDEN, f->m->rms_eps, x,
                          f->stream));
    return x;
}

/* Precomputed embedding rows (e.g. encoded image patches) enter without token_embd_norm. */
static const float *embed_rows(struct rf_inkling_forward *f, const float *embd, uint32_t n)
{
    float *x = scratch(f, (size_t)n * RF_INKLING_HIDDEN);
    LAUNCH(f, hipMemcpyAsync(x, embd, (size_t)n * RF_INKLING_HIDDEN * sizeof(float),
                             hipMemcpyHostToDevice, f->stream));
    return x;
}

/* The drafter's target features: visit `visit`'s input (or the final norm) of the batch. */
static void feature(struct rf_inkling_forward *f, uint32_t at, const float *x)
{
    if (f->features == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < RF_INKLING_FEATURES; i++) {
        if (f->o.feature_visits[i] == at) {
            LAUNCH(f, hipMemcpy2DAsync(
                          f->features + (size_t)i * RF_INKLING_HIDDEN,
                          (size_t)RF_INKLING_FEATURES * RF_INKLING_HIDDEN * sizeof(float), x,
                          RF_INKLING_HIDDEN * sizeof(float), RF_INKLING_HIDDEN * sizeof(float),
                          f->n, hipMemcpyDeviceToDevice, f->stream));
        }
    }
}

/* Slot of core layer ip on loop pass `pass` (LEARNINGS.md 2.2). */
static int core_slot(int pass, int ip)
{
    return pass == 0
               ? ip
               : RF_INKLING_LAYERS + (pass - 1) * (RF_INKLING_CORE_END - RF_INKLING_CORE_FIRST) +
                     (ip - RF_INKLING_CORE_FIRST);
}

/* The layer visits of a batch, from the embedding to the final stream and its blocks. */
static const float *layers(struct rf_inkling_forward *f, const float *x, struct blocks *blocks,
                           const float *tau)
{
    const float *cur = x;
    uint32_t n_visit = 0;
    for (int il = 0; il < RF_INKLING_CORE_FIRST; il++) {
        feature(f, n_visit++, cur);
        cur = visit_kept(f, il, il, cur, blocks, nullptr, tau);
    }
    const float *prelude = cur;
    const struct blocks prelude_blocks = *blocks;
    for (int pass = 0; pass < RF_INKLING_PASSES; pass++) {
        /* The bank: the previous pass's blocks after its first core block, and its output. */
        struct core_bank bank = {0};
        if (pass > 0) {
            for (uint32_t i = prelude_blocks.n + 1; i < blocks->n; i++) {
                bank.blocks.b[bank.blocks.n++] = blocks->b[i];
            }
            bank.out = cur;
            cur = prelude;
            *blocks = prelude_blocks;
        }
        for (int ip = RF_INKLING_CORE_FIRST; ip < RF_INKLING_CORE_END; ip++) {
            feature(f, n_visit++, cur);
            cur = visit_kept(f, core_slot(pass, ip), ip, cur, blocks, pass > 0 ? &bank : nullptr,
                             tau);
        }
    }
    for (int il = RF_INKLING_CORE_END; il < RF_INKLING_LAYERS; il++) {
        feature(f, n_visit++, cur);
        cur = visit_kept(f, il, il, cur, blocks, nullptr, tau);
    }
    return cur;
}

/* The arena for a prefill batch (4 GiB at 2048 tokens) only once one comes; nothing in it is
 * live between batches. */
static bool arena_for(struct rf_inkling_forward *f, uint32_t n)
{
    if (n <= f->arena_tokens) {
        return true;
    }
    void *grown = nullptr;
    if (!RF_HIP_CHECK(hipFree(f->arena)) ||
        !RF_HIP_CHECK(
            hipMalloc(&grown, (size_t)ARENA_FLOATS * RF_INKLING_PREFILL_MAX * sizeof(float)))) {
        f->arena = nullptr;
        f->arena_tokens = 0;
        return false;
    }
    f->arena = grown;
    f->arena_tokens = RF_INKLING_PREFILL_MAX;
    return true;
}

static bool tokens_valid(const int32_t *tokens, uint32_t n)
{
    for (uint32_t t = 0; t < n; t++) {
        if (tokens[t] < 0 || tokens[t] >= RF_INKLING_VOCAB_PADDED) {
            return false;
        }
    }
    return true;
}

static bool ensure_kv_cap(struct rf_inkling_forward *f, uint32_t need);

static void clear_sparse_range(struct rf_inkling_forward *f, uint32_t rows)
{
    if (f->sparse_logits == nullptr) {
        return;
    }
    const uint32_t clr = rows <= RF_BATCH_MAX ? rows : RF_BATCH_MAX;
    for (uint32_t i = 0; i < clr; i++) {
        f->sparse_logits[i].count = 0;
    }
}

static bool range_has_sparse(const struct rf_inkling_forward *f, uint32_t off, uint32_t count)
{
    if (f->sparse_logits == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < count; i++) {
        if (f->sparse_logits[off + i].count == 0) {
            return false;
        }
    }
    return true;
}

static bool run_output_head(struct rf_inkling_forward *f, struct view hv, uint32_t tokens,
                            bool any_logits, bool any_argmax, bool allow_sparse)
{
    const struct rf_inkling_model *m = f->m;
    const bool screen_ok = m->has_screen && !f->o.llama_rounding && f->o.trace == nullptr &&
                           tokens <= RF_BATCH_MAX && f->screen_scratch != nullptr;
    const bool want_screen = any_logits ? isfinite(f->screen_margin) : any_argmax;
    if (screen_ok && want_screen) {
        const struct rf_lm_screen_args args = {
            .type = m->output.type,
            .weights = m->output.data,
            .screen = &m->screen,
            .x = hv.p,
            .tokens = tokens,
            .margin = any_logits ? f->screen_margin : 0.0f,
            .softcap = m->logit_softcap,
            .logits_stride = RF_INKLING_VOCAB_PADDED,
            .scratch = f->screen_scratch,
            .logits = f->logits,
        };
        LAUNCH(f, rf_lm_screen_head(&args, f->stream));
        if (allow_sparse && any_logits && f->sparse_logits != nullptr) {
            bool fell_back = true;
            LAUNCH(f, rf_lm_screen_read_sparse(f->screen_scratch, RF_INKLING_VOCAB, tokens,
                                               f->sparse_logits, &fell_back, f->stream));
            return !fell_back;
        }
        return false;
    }
    clear_sparse_range(f, tokens);
    if (m->is_exl3) {
        exl3_linear_run(f, &m->exl3_output, hv, f->logits);
    } else {
        matvec(f, &m->output, hv, f->logits);
    }
    LAUNCH(f, rf_softcap(f->logits, tokens * RF_INKLING_VOCAB_PADDED, m->logit_softcap, f->stream));
    return false;
}

static void project_output(struct rf_inkling_forward *f, const float *h, uint32_t n, uint32_t n_out,
                           float *logits, int32_t *argmax)
{
    bool sparse_ok = false;
    if (logits != nullptr || argmax != nullptr) {
        f->n = n_out; /* the output of the last n_out tokens only */
        const struct view hv = dense(h + (size_t)(n - n_out) * RF_INKLING_HIDDEN);
        sparse_ok =
            run_output_head(f, hv, n_out, logits != nullptr, argmax != nullptr, argmax == nullptr);
        /* per token RF_INKLING_VOCAB_PADDED values, the padding included */
        if (f->o.trace != nullptr) {
            trace(f, "result_output", -1, f->logits,
                  n == 1 ? RF_INKLING_VOCAB : RF_INKLING_VOCAB_PADDED);
        }
        f->n = n;
    }
    if (logits != nullptr && !sparse_ok) {
        LAUNCH(f, hipMemcpy2DAsync(logits, RF_INKLING_VOCAB * sizeof *logits, f->logits,
                                   RF_INKLING_VOCAB_PADDED * sizeof(float),
                                   RF_INKLING_VOCAB * sizeof *logits, n_out, hipMemcpyDeviceToHost,
                                   f->stream));
    }
    if (argmax != nullptr) {
        LAUNCH(f, rf_argmax_rows(f->logits, n_out, RF_INKLING_VOCAB, RF_INKLING_VOCAB_PADDED,
                                 f->argmax, f->stream));
        LAUNCH(f, hipMemcpyAsync(argmax, f->argmax, n_out * sizeof *argmax, hipMemcpyDeviceToHost,
                                 f->stream));
    }
}

void rf_inkling_forward_set_screen_margin(struct rf_inkling_forward *f, float margin)
{
    f->screen_margin = margin;
}

void rf_inkling_forward_set_sparse_logits(struct rf_inkling_forward *f,
                                          struct rf_sparse_logits *out)
{
    f->sparse_logits = out;
}

/* n tokens or raw embedding rows; the output (logits and argmax, either may be null) of the last
 * n_out. Exactly one of tokens and embd must be non-null. */
static bool run(struct rf_inkling_forward *f, const int32_t *tokens, const float *embd, uint32_t n,
                uint32_t n_out, float *logits, int32_t *argmax)
{
    if (refused(f) || (tokens == nullptr) == (embd == nullptr) || n == 0 ||
        n > RF_INKLING_PREFILL_MAX || n > f->o.max_context - f->pos ||
        (n > RF_BATCH_MAX && f->o.trace != nullptr) ||
        (tokens != nullptr && !tokens_valid(tokens, n))) {
        return false;
    }
    if (!arena_for(f, n) || !ensure_kv_cap(f, f->pos + n)) {
        return false;
    }
    f->ok = true;
    f->conv_pending = false; /* (a failed pass may have left one) */
    f->n = n;
    f->arena_used = 0;
    const struct rf_inkling_model *m = f->m;
    float tau[RF_INKLING_PREFILL_MAX];
    float ones[RF_INKLING_PREFILL_MAX];
    for (uint32_t t = 0; t < n; t++) {
        tau[t] = tau_at(m, f->pos + t);
        ones[t] = 1.0f;
    }
    f->tau_global = nullptr;
    f->tau_window = nullptr;
    if (n > RF_BATCH_MAX) { /* pageable: each copy is done once its call returns */
        float *global = scratch(f, n);
        float *window = scratch(f, n);
        LAUNCH(f, hipMemcpyAsync(global, tau, n * sizeof tau[0], hipMemcpyHostToDevice, f->stream));
        LAUNCH(f,
               hipMemcpyAsync(window, ones, n * sizeof ones[0], hipMemcpyHostToDevice, f->stream));
        f->tau_global = global;
        f->tau_window = window;
    }
    struct blocks blocks = {0};
    const float *inp = tokens != nullptr ? embed(f, tokens, n) : embed_rows(f, embd, n);
    const float *cur = layers(f, inp, &blocks, tau);

    float *h = mix_then(f, &blocks, cur, m->output_res_query, 1, &m->output_norm, 1, nullptr);
    feature(f, RF_INKLING_VISITS, h);
    trace(f, "result_norm", -1, h, RF_INKLING_HIDDEN);
    project_output(f, h, n, n_out, logits, argmax);
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->pos += n;
        /* a prefill or embedding batch keeps no rewind backup */
        f->last_batch = tokens != nullptr && n <= RF_BATCH_MAX ? n : 0;
    } else {
        f->last_batch = 0;
    }
    f->seqs[f->current].pos = f->pos;
    f->seqs[f->current].last_batch = f->last_batch;
    f->seqs[f->current].batch_features_valid = false;
    return settle(f, f->ok);
}

static void load_sequence(struct rf_inkling_forward *f, uint32_t i);

static void attend_slice(struct rf_inkling_forward *f, const struct rf_inkling_layer *layer,
                         int slot, uint32_t off, uint32_t n, const float *tau,
                         struct attention_io io)
{
    const uint32_t pos = f->pos;
    float *q = io.q + (size_t)off * RF_INKLING_Q_WIDTH;
    float *k = io.k + (size_t)off * RF_INKLING_KV_WIDTH;
    float *v = io.v + (size_t)off * RF_INKLING_KV_WIDTH;
    float *rel = io.rel + (size_t)off * RF_INKLING_REL * RF_INKLING_HEADS;
    const size_t taps = (size_t)off * RF_INKLING_CONV * RF_INKLING_HEADS_KV;
    struct rf_inkling_attention_prep_args prep = prep_args(f, layer, slot);
    prep.q = q;
    prep.k = k;
    prep.k_taps = io.k_taps != nullptr ? io.k_taps + taps : nullptr;
    prep.v = v;
    prep.v_taps = io.v_taps != nullptr ? io.v_taps + taps : nullptr;
    prep.rel = rel;
    prep.k_cache = cache(f, slot, false);
    prep.v_cache = cache(f, slot, true);
    prep.cache_pos = pos;
    prep.tokens = n;
    prep.k_backup = backup_for(f, slot, CONV_K, n);
    prep.v_backup = backup_for(f, slot, CONV_V, n);
    for (uint32_t t = 0; t < n; t++) {
        prep.tau[t] = layer->global ? tau[t] : 1.0f;
    }
    LAUNCH(f, rf_inkling_attention_prep(&prep, f->stream));

    const bool has_tier = layer->global && f->tier.keys != nullptr;
    const struct rf_inkling_tier tier = slot_tier(f, slot);
    if (has_tier) {
        LAUNCH(f, rf_inkling_tier_store(cache(f, slot, false), cache(f, slot, true),
                                        RF_INKLING_HEADS_KV, f->o.max_context, pos, n, tier,
                                        f->stream));
    }
    const bool tiered =
        has_tier && f->tier_top > 0 && pos + n > (size_t)RF_INKLING_REL_EXTENT + f->tier_top;
    if (tiered) {
        select_old_keys(f, tier, q, pos, n, io.sink + (size_t)off * RF_INKLING_HEADS);
    }
    float *gate = io.gate + (size_t)off * RF_INKLING_Q_WIDTH;
    const struct rf_inkling_attention_args args = {
        .q = q,
        .k_cache = cache(f, slot, false),
        .v_cache = cache(f, slot, true),
        .n_keys = pos + 1,
        .n_head = RF_INKLING_HEADS,
        .n_head_kv = RF_INKLING_HEADS_KV,
        .window = layer->global ? 0 : RF_INKLING_WINDOW,
        .rel_bias = layer->rel_bias,
        .rel = rel,
        .n_rel = RF_INKLING_REL,
        .extent = RF_INKLING_REL_EXTENT,
        .sink = io.sink + (size_t)off * RF_INKLING_HEADS,
        .scale = 1.0f / sqrtf((float)RF_INKLING_HEAD_SIZE),
        .out = io.kqv + (size_t)off * RF_INKLING_Q_WIDTH,
        .gate = gate,
        .gated = gate,
        .n_queries = n,
        .ring = f->kv_ring[slot],
        .scratch = f->attn_scratch,
        .scratch_floats = f->attn_scratch_floats,
        .counters = f->attn_counters,
        .scores = tiered ? f->tier_scores : nullptr,
        .scores_stride = f->tier_stride,
        .threshold = f->tier_threshold,
        .recent = RF_INKLING_REL_EXTENT,
        .tail = tiered && f->tier_tail_on ? f->tier_tail : nullptr,
    };
    LAUNCH(f, rf_inkling_attention(&args, f->stream));
}

static float *attention_step_batch(struct rf_inkling_forward *f,
                                   const struct rf_inkling_layer *layer, int slot,
                                   const struct view normed[3],
                                   const struct rf_inkling_batch_slot *slots, const uint32_t *offs,
                                   const float *tau, uint32_t n_slots)
{
    const size_t n = f->n;
    float *q = scratch(f, n * RF_INKLING_Q_WIDTH);
    float *k = scratch(f, n * RF_INKLING_KV_WIDTH);
    float *v = scratch(f, n * RF_INKLING_KV_WIDTH);
    float *rel = scratch(f, n * RF_INKLING_REL * RF_INKLING_HEADS);
    float *sink = scratch(f, n * RF_INKLING_HEADS);
    float *gate = scratch(f, n * RF_INKLING_Q_WIDTH);
    float *k_taps = nullptr;
    float *v_taps = nullptr;
    if (f->m->is_exl3) {
        attention_proj_exl3(f, layer, normed, q, rel, gate, k, v);
        matvec(f, &layer->sink, normed[0], sink);
        if (layer->global) {
            k_taps = scratch(f, n * RF_INKLING_CONV * RF_INKLING_HEADS_KV);
            v_taps = scratch(f, n * RF_INKLING_CONV * RF_INKLING_HEADS_KV);
            matvec(f, &layer->k_conv_proj, normed[1], k_taps);
            matvec(f, &layer->v_conv_proj, normed[2], v_taps);
        }
    } else {
        struct projections p = {0};
        project(f, &p, &layer->q, normed[0], q);
        project(f, &p, &layer->rel, normed[0], rel);
        project(f, &p, &layer->sink, normed[0], sink);
        project(f, &p, &layer->gate, normed[0], gate);
        project(f, &p, &layer->k, normed[1], k);
        project(f, &p, &layer->v, normed[2], v);
        if (layer->global) {
            k_taps = scratch(f, n * RF_INKLING_CONV * RF_INKLING_HEADS_KV);
            v_taps = scratch(f, n * RF_INKLING_CONV * RF_INKLING_HEADS_KV);
            project(f, &p, &layer->k_conv_proj, normed[1], k_taps);
            project(f, &p, &layer->v_conv_proj, normed[2], v_taps);
        }
        project_run(f, &p);
    }

    float *kqv = scratch(f, n * RF_INKLING_Q_WIDTH);
    const struct attention_io io = {.q = q,
                                    .k = k,
                                    .v = v,
                                    .rel = rel,
                                    .sink = sink,
                                    .gate = gate,
                                    .k_taps = k_taps,
                                    .v_taps = v_taps,
                                    .kqv = kqv};
    for (uint32_t b = 0; b < n_slots; b++) {
        load_sequence(f, slots[b].seq);
        attend_slice(f, layer, slot, offs[b], slots[b].n, tau + offs[b], io);
    }
    load_sequence(f, slots[0].seq);

    float *out = scratch(f, n * RF_INKLING_HIDDEN);
    if (f->m->is_exl3) {
        const struct view gv = {.p = gate, .stride = RF_INKLING_Q_WIDTH, .p16 = nullptr};
        exl3_linear_run(f, &layer->exl3_out, gv, out);
    } else {
        matvec(f, &layer->out, (struct view){.p = gate, .stride = RF_INKLING_Q_WIDTH}, out);
    }
    return out;
}

static void conv_add_step_batch(struct rf_inkling_forward *f, const float *weight, int slot,
                                uint32_t channel, float *x, const float *base, float *sum,
                                const float *picked, const struct rf_inkling_batch_slot *slots,
                                const uint32_t *offs, uint32_t n_slots)
{
    for (uint32_t b = 0; b < n_slots; b++) {
        load_sequence(f, slots[b].seq);
        const uint32_t off = offs[b];
        const uint32_t nb = slots[b].n;
        const struct rf_inkling_conv_args args = {
            .x = x + (size_t)off * RF_INKLING_HIDDEN,
            .weight = weight,
            .history = history(f, slot, channel),
            .backup = backup_for(f, slot, channel, nb),
            .channels = RF_INKLING_HIDDEN,
            .inv_scale = 1.0f / sqrtf(5.0f),
            .y = x + (size_t)off * RF_INKLING_HIDDEN,
            .base = base != nullptr ? base + (size_t)off * RF_INKLING_HIDDEN : nullptr,
            .sum = sum != nullptr ? sum + (size_t)off * RF_INKLING_HIDDEN : nullptr,
            .tokens = nb,
            .picked = picked != nullptr
                          ? picked + (size_t)off * RF_INKLING_EXPERTS_USED * RF_INKLING_HIDDEN
                          : nullptr,
            .expert_weights = f->expert_weights + (size_t)off * RF_INKLING_EXPERTS_USED,
            .n_used = RF_INKLING_EXPERTS_USED,
        };
        LAUNCH(f, rf_inkling_short_conv(&args, f->stream));
    }
    load_sequence(f, slots[0].seq);
}

static void visit_step_batch(struct rf_inkling_forward *f, int slot, int ip, const float *cur,
                             struct blocks *blocks, const float *messages,
                             const struct rf_inkling_batch_slot *slots, const uint32_t *offs,
                             const float *tau, uint32_t n_slots, float *out)
{
    const struct rf_inkling_layer *layer = &f->m->layers[ip];
    const size_t n = f->n;
    struct view normed[3] = {0};
    attention_inputs(f, layer, cur, blocks, messages, normed);
    float *attn = attention_step_batch(f, layer, slot, normed, slots, offs, tau, n_slots);

    const float *ffn_inp = nullptr;
    if (ip % RF_INKLING_BLOCK == 0) {
        if (blocks->n == MAX_BLOCKS) {
            launch(f, hipErrorInvalidValue, "too many residual blocks");
            return;
        }
        blocks->b[blocks->n++] = cur;
        conv_add_step_batch(f, layer->attn_post_conv, slot, CONV_ATTN, attn, nullptr, nullptr,
                            nullptr, slots, offs, n_slots);
        ffn_inp = attn;
    } else {
        float *sum = scratch(f, n * RF_INKLING_HIDDEN);
        conv_add_step_batch(f, layer->attn_post_conv, slot, CONV_ATTN, attn, cur, sum, nullptr,
                            slots, offs, n_slots);
        ffn_inp = sum;
    }

    const float *x = nullptr;
    if (messages == nullptr) {
        x = mix_then(f, blocks, ffn_inp, layer->ffn_res_query, 1, &layer->ffn_norm, 1, nullptr);
    } else {
        const float *h = mix(f, blocks, ffn_inp, layer->ffn_res_query, 1);
        x = control_norm(f, layer, 3, dense(h), column(messages, RF_INKLING_LOOP_CONTROLS, 3),
                         layer->ffn_norm, nullptr);
    }
    const float *picked = nullptr;
    float *ffn = experts(f, layer, slot, x, nullptr, &picked);
    conv_add_step_batch(f, layer->ffn_post_conv, slot, CONV_FFN, ffn, ffn_inp, out, picked, slots,
                        offs, n_slots);
}

static const float *visit_kept_step_batch(struct rf_inkling_forward *f, int slot, int ip,
                                          const float *cur, struct blocks *blocks,
                                          const struct core_bank *bank,
                                          const struct rf_inkling_batch_slot *slots,
                                          const uint32_t *offs, const float *tau, uint32_t n_slots)
{
    float *out = scratch(f, (size_t)f->n * RF_INKLING_HIDDEN);
    const size_t mark = f->arena_used;
    const float *messages = nullptr;
    if (bank != nullptr) {
        messages =
            mix(f, &bank->blocks, bank->out, f->m->layers[ip].msg_query, RF_INKLING_LOOP_CONTROLS);
    }
    visit_step_batch(f, slot, ip, cur, blocks, messages, slots, offs, tau, n_slots, out);
    f->arena_used = mark;
    return out;
}

static const float *layers_step_batch(struct rf_inkling_forward *f, const float *x,
                                      struct blocks *blocks,
                                      const struct rf_inkling_batch_slot *slots,
                                      const uint32_t *offs, const float *tau, uint32_t n_slots)
{
    const float *cur = x;
    uint32_t n_visit = 0;
    for (int il = 0; il < RF_INKLING_CORE_FIRST; il++) {
        feature(f, n_visit++, cur);
        cur = visit_kept_step_batch(f, il, il, cur, blocks, nullptr, slots, offs, tau, n_slots);
    }
    const float *prelude = cur;
    const struct blocks prelude_blocks = *blocks;
    for (int pass = 0; pass < RF_INKLING_PASSES; pass++) {
        struct core_bank bank = {0};
        if (pass > 0) {
            for (uint32_t i = prelude_blocks.n + 1; i < blocks->n; i++) {
                bank.blocks.b[bank.blocks.n++] = blocks->b[i];
            }
            bank.out = cur;
            cur = prelude;
            *blocks = prelude_blocks;
        }
        for (int ip = RF_INKLING_CORE_FIRST; ip < RF_INKLING_CORE_END; ip++) {
            feature(f, n_visit++, cur);
            cur = visit_kept_step_batch(f, core_slot(pass, ip), ip, cur, blocks,
                                        pass > 0 ? &bank : nullptr, slots, offs, tau, n_slots);
        }
    }
    for (int il = RF_INKLING_CORE_END; il < RF_INKLING_LAYERS; il++) {
        feature(f, n_visit++, cur);
        cur = visit_kept_step_batch(f, il, il, cur, blocks, nullptr, slots, offs, tau, n_slots);
    }
    return cur;
}

static bool validate_inkling_step_batch(const struct rf_inkling_forward *f,
                                        const struct rf_inkling_batch_slot *slots, uint32_t n_slots,
                                        int32_t *all_tokens, uint32_t *offs, float *tau,
                                        uint32_t *total_out, bool *any_logits, bool *any_argmax)
{
    uint32_t total = 0;
    for (uint32_t b = 0; b < n_slots; b++) {
        if (slots[b].seq >= f->n_seqs || slots[b].tokens == nullptr || slots[b].n == 0 ||
            slots[b].n > RF_BATCH_MAX - total) {
            return false;
        }
        for (uint32_t j = 0; j < b; j++) {
            if (slots[j].seq == slots[b].seq) {
                return false;
            }
        }
        const struct sequence *q = &f->seqs[slots[b].seq];
        if (q->failed || slots[b].n > f->o.max_context - q->pos ||
            !tokens_valid(slots[b].tokens, slots[b].n)) {
            return false;
        }
        offs[b] = total;
        for (uint32_t t = 0; t < slots[b].n; t++) {
            all_tokens[total + t] = slots[b].tokens[t];
            tau[total + t] = tau_at(f->m, q->pos + t);
        }
        total += slots[b].n;
        *any_logits = *any_logits || slots[b].logits != nullptr;
        *any_argmax = *any_argmax || slots[b].argmax != nullptr;
    }
    *total_out = total;
    return true;
}

static void output_inkling_step_batch(struct rf_inkling_forward *f, const float *h,
                                      const struct rf_inkling_batch_slot *slots,
                                      const uint32_t *offs, uint32_t n_slots, uint32_t total,
                                      bool any_logits, bool any_argmax)
{
    if (f->features != nullptr) {
        const size_t feat_tok = (size_t)RF_INKLING_FEATURES * RF_INKLING_HIDDEN;
        for (uint32_t b = 0; b < n_slots; b++) {
            const struct sequence *q = &f->seqs[slots[b].seq];
            LAUNCH(f, hipMemcpyAsync(q->batch_features, f->features + (size_t)offs[b] * feat_tok,
                                     (size_t)slots[b].n * feat_tok * sizeof(float),
                                     hipMemcpyDeviceToDevice, f->stream));
        }
    }
    if (!any_logits && !any_argmax) {
        return;
    }
    (void)run_output_head(f, dense(h), total, any_logits, any_argmax, true);
    if (any_argmax) {
        LAUNCH(f, rf_argmax_rows(f->logits, total, RF_INKLING_VOCAB, RF_INKLING_VOCAB_PADDED,
                                 f->argmax, f->stream));
    }
    for (uint32_t b = 0; b < n_slots; b++) {
        if (slots[b].logits != nullptr && !range_has_sparse(f, offs[b], slots[b].n)) {
            LAUNCH(f, hipMemcpy2DAsync(slots[b].logits, RF_INKLING_VOCAB * sizeof(float),
                                       f->logits + (size_t)offs[b] * RF_INKLING_VOCAB_PADDED,
                                       RF_INKLING_VOCAB_PADDED * sizeof(float),
                                       RF_INKLING_VOCAB * sizeof(float), slots[b].n,
                                       hipMemcpyDeviceToHost, f->stream));
        }
        if (slots[b].argmax != nullptr) {
            LAUNCH(f, hipMemcpyAsync(slots[b].argmax, f->argmax + offs[b],
                                     (size_t)slots[b].n * sizeof(int32_t), hipMemcpyDeviceToHost,
                                     f->stream));
        }
    }
}

bool rf_inkling_forward_step_batch(struct rf_inkling_forward *f,
                                   const struct rf_inkling_batch_slot *slots, uint32_t n_slots)
{
    if (f == nullptr || slots == nullptr || n_slots == 0 || n_slots > RF_BATCH_MAX) {
        return false;
    }
    const uint32_t prev_cur = f->current;
    f->seqs[prev_cur].pos = f->pos;
    f->seqs[prev_cur].last_batch = f->last_batch;
    if (n_slots == 1) {
        if (slots[0].seq >= f->n_seqs) {
            return false;
        }
        load_sequence(f, slots[0].seq);
        const bool ok = rf_inkling_forward_batch(f, slots[0].tokens, slots[0].n, slots[0].logits,
                                                 slots[0].argmax);
        f->seqs[slots[0].seq].pos = f->pos;
        f->seqs[slots[0].seq].last_batch = f->last_batch;
        load_sequence(f, prev_cur);
        return ok;
    }

    int32_t all_tokens[RF_BATCH_MAX] = {0};
    uint32_t offs[RF_BATCH_MAX];
    float tau[RF_BATCH_MAX];
    uint32_t total = 0;
    bool any_logits = false;
    bool any_argmax = false;
    if (!validate_inkling_step_batch(f, slots, n_slots, all_tokens, offs, tau, &total, &any_logits,
                                     &any_argmax) ||
        !arena_for(f, total)) {
        return false;
    }
    for (uint32_t b = 0; b < n_slots; b++) {
        load_sequence(f, slots[b].seq);
        if (!ensure_kv_cap(f, f->pos + slots[b].n)) {
            load_sequence(f, prev_cur);
            return false;
        }
    }

    load_sequence(f, slots[0].seq);
    f->ok = true;
    f->conv_pending = false;
    f->n = total;
    f->arena_used = 0;
    f->tau_global = nullptr;
    f->tau_window = nullptr;

    struct blocks blocks = {0};
    const float *inp = embed(f, all_tokens, total);
    const float *cur = layers_step_batch(f, inp, &blocks, slots, offs, tau, n_slots);

    const struct rf_inkling_model *m = f->m;
    const float *h = mix_then(f, &blocks, cur, m->output_res_query, 1, &m->output_norm, 1, nullptr);
    feature(f, RF_INKLING_VISITS, h);
    output_inkling_step_batch(f, h, slots, offs, n_slots, total, any_logits, any_argmax);

    LAUNCH(f, hipStreamSynchronize(f->stream));
    for (uint32_t b = 0; b < n_slots; b++) {
        struct sequence *q = &f->seqs[slots[b].seq];
        if (f->ok) {
            q->pos += slots[b].n;
            q->last_batch = slots[b].n;
            q->batch_features_valid = f->features != nullptr;
        } else {
            q->last_batch = 0;
            q->batch_features_valid = false;
            q->failed = true;
        }
    }
    load_sequence(f, prev_cur);
    return f->ok;
}

bool rf_inkling_forward_batch(struct rf_inkling_forward *f, const int32_t *tokens, uint32_t n,
                              float *logits, int32_t *argmax)
{
    return n <= RF_BATCH_MAX && run(f, tokens, nullptr, n, n, logits, argmax);
}

bool rf_inkling_forward_prefill(struct rf_inkling_forward *f, const int32_t *tokens, uint32_t n,
                                float *logits, int32_t *argmax)
{
    return run(f, tokens, nullptr, n, 1, logits, argmax);
}

bool rf_inkling_forward_embd(struct rf_inkling_forward *f, const float *embd, uint32_t n,
                             float *logits, int32_t *argmax)
{
    return run(f, nullptr, embd, n, 1, logits, argmax);
}

bool rf_inkling_forward_token(struct rf_inkling_forward *f, int32_t token, float *logits)
{
    return rf_inkling_forward_batch(f, &token, 1, logits, nullptr);
}

bool rf_inkling_forward_rewind(struct rf_inkling_forward *f, uint32_t keep)
{
    if (keep == f->last_batch) {
        return true;
    }
    if (refused(f) || keep > f->last_batch || f->last_batch < 2) {
        return false;
    }
    const size_t channels = (size_t)RF_INKLING_VISITS * RF_INKLING_CONV_CHANNELS;
    const bool ok =
        RF_HIP_CHECK(rf_inkling_conv_rollback(f->history, f->backup, channels, keep, f->stream)) &&
        RF_HIP_CHECK(hipStreamSynchronize(f->stream));
    if (ok) {
        f->pos -= f->last_batch - keep;
        f->last_batch = keep;
        f->seqs[f->current].pos = f->pos;
        f->seqs[f->current].last_batch = keep;
    }
    return settle(f, ok);
}

const float *rf_inkling_forward_features(const struct rf_inkling_forward *f)
{
    if (f->features == nullptr) {
        return nullptr;
    }
    const struct sequence *q = &f->seqs[f->current];
    return q->batch_features_valid ? q->batch_features : f->features;
}

uint32_t rf_inkling_forward_position(const struct rf_inkling_forward *f)
{
    return f->pos;
}

bool rf_inkling_forward_set_tier_top(struct rf_inkling_forward *f, uint32_t top)
{
    if (f->tier.keys == nullptr && top > 0) {
        return false;
    }
    f->tier_top = top;
    return true;
}

bool rf_inkling_forward_set_tier_tail(struct rf_inkling_forward *f, bool on)
{
    if (f->tier.keys == nullptr && on) {
        return false;
    }
    f->tier_tail_on = on;
    return true;
}

bool rf_inkling_forward_seek(struct rf_inkling_forward *f, uint32_t pos)
{
    if (refused(f) || pos >= f->o.max_context || !ensure_kv_cap(f, pos + 1)) {
        return false;
    }
    f->pos = pos;
    f->last_batch = 0;
    f->seqs[f->current].pos = pos;
    f->seqs[f->current].last_batch = 0;
    f->seqs[f->current].batch_features_valid = false;
    for (uint32_t i = 0; i < RF_INKLING_SNAPSHOTS; i++) {
        f->seqs[f->current].saved[i] = UINT32_MAX;
    }
    return true;
}

/* A window layer's ring: its window and a prefill batch (whose keys all go in before its
 * attention). */
enum {
    RING_ROWS = RF_INKLING_WINDOW + RF_INKLING_PREFILL_MAX,
    KV_INIT_CAP = 4096 /* initial non-ring KV rows per sequence; grows up to max_context */
};

static uint32_t initial_kv_cap(const struct rf_inkling_forward *f)
{
    if (f->o.tier_top > 0 || f->o.max_context < KV_INIT_CAP) {
        return f->o.max_context;
    }
    return KV_INIT_CAP;
}

/* Layer of visit slot (core_slot's inverse). */
static int slot_layer(int slot)
{
    return slot < RF_INKLING_LAYERS
               ? slot
               : RF_INKLING_CORE_FIRST +
                     (slot - RF_INKLING_LAYERS) % (RF_INKLING_CORE_END - RF_INKLING_CORE_FIRST);
}

static bool slot_is_ring(const struct rf_inkling_forward *f, int slot)
{
    return !f->m->layers[slot_layer(slot)].global && !f->o.full_window_caches &&
           f->o.max_context > RING_ROWS;
}

static void record_kv_slot(int slot, uint32_t r, uint32_t ring, size_t *first,
                           size_t first_out[RF_INKLING_VISITS],
                           uint32_t rows_out[RF_INKLING_VISITS],
                           uint32_t ring_out[RF_INKLING_VISITS])
{
    if (rows_out != nullptr) {
        rows_out[slot] = r;
    }
    if (ring_out != nullptr) {
        ring_out[slot] = ring;
    }
    if (first_out != nullptr) {
        first_out[slot] = *first;
    }
    *first += 2 * (size_t)r;
}

/* Each slot's rows for a sequence of `cap` non-ring rows: a ring for a window layer, cap for
 * a global layer (or all layers when full_window_caches / short context). */
static size_t layout_kv_for(const struct rf_inkling_forward *f, uint32_t cap,
                            size_t first_out[RF_INKLING_VISITS],
                            uint32_t rows_out[RF_INKLING_VISITS],
                            uint32_t ring_out[RF_INKLING_VISITS], uint32_t *ring_slots_out)
{
    size_t first = 0;
    uint32_t rings = 0;
    /* the rings first, so that a snapshot copies their rows in one go (copy_window) */
    for (int slot = 0; slot < RF_INKLING_VISITS; slot++) {
        if (slot_is_ring(f, slot)) {
            record_kv_slot(slot, RING_ROWS, RING_ROWS, &first, first_out, rows_out, ring_out);
            rings++;
        }
    }
    for (int slot = 0; slot < RF_INKLING_VISITS; slot++) {
        if (!slot_is_ring(f, slot)) {
            record_kv_slot(slot, cap, 0, &first, first_out, rows_out, ring_out);
        }
    }
    if (ring_slots_out != nullptr) {
        *ring_slots_out = rings;
    }
    return first;
}

static void plan_kv(struct rf_inkling_forward *f, uint32_t cap)
{
    f->kv_total = layout_kv_for(f, cap, f->kv_first, f->kv_rows, f->kv_ring, &f->ring_slots);
}

/* Copies ring rows + live non-ring rows [0..n_rows) from src_kv (cap src_cap) into dst_kv
 * (cap dst_cap). */
static bool copy_kv_rows(struct rf_inkling_forward *f, uint16_t *dst_kv, uint32_t dst_cap,
                         const uint16_t *src_kv, uint32_t src_cap, uint32_t n_rows)
{
    size_t src_first[RF_INKLING_VISITS] = {0};
    size_t dst_first[RF_INKLING_VISITS] = {0};
    uint32_t rings = 0;
    (void)layout_kv_for(f, src_cap, src_first, nullptr, nullptr, &rings);
    (void)layout_kv_for(f, dst_cap, dst_first, nullptr, nullptr, nullptr);
    const size_t row_bytes = RF_INKLING_KV_WIDTH * sizeof(uint16_t);
    bool ok = true;
    if (rings > 0) {
        const size_t ring_bytes = 2 * (size_t)rings * RING_ROWS * row_bytes;
        ok = RF_HIP_CHECK(
            hipMemcpyAsync(dst_kv, src_kv, ring_bytes, hipMemcpyDeviceToDevice, f->stream));
    }
    if (ok && n_rows > 0) {
        const size_t live_bytes = (size_t)n_rows * row_bytes;
        for (int slot = 0; ok && slot < RF_INKLING_VISITS; slot++) {
            if (slot_is_ring(f, slot)) {
                continue;
            }
            const uint16_t *sk = src_kv + src_first[slot] * RF_INKLING_KV_WIDTH;
            const uint16_t *sv = sk + (size_t)src_cap * RF_INKLING_KV_WIDTH;
            uint16_t *dk = dst_kv + dst_first[slot] * RF_INKLING_KV_WIDTH;
            uint16_t *dv = dk + (size_t)dst_cap * RF_INKLING_KV_WIDTH;
            ok = RF_HIP_CHECK(
                     hipMemcpyAsync(dk, sk, live_bytes, hipMemcpyDeviceToDevice, f->stream)) &&
                 RF_HIP_CHECK(
                     hipMemcpyAsync(dv, sv, live_bytes, hipMemcpyDeviceToDevice, f->stream));
        }
    }
    return ok && RF_HIP_CHECK(hipStreamSynchronize(f->stream));
}

static bool ensure_kv_cap(struct rf_inkling_forward *f, uint32_t need)
{
    struct sequence *q = &f->seqs[f->current];
    if (q->failed) {
        return false;
    }
    if (need <= q->kv_cap) {
        return true;
    }
    if (need > f->o.max_context) {
        return false;
    }
    uint32_t cap = q->kv_cap > 0 ? q->kv_cap : initial_kv_cap(f);
    while (cap < need) {
        cap = cap <= f->o.max_context / 2 ? cap * 2 : f->o.max_context;
    }
    const size_t total_rows = layout_kv_for(f, cap, nullptr, nullptr, nullptr, nullptr);
    const size_t bytes = total_rows * RF_INKLING_KV_WIDTH * sizeof(uint16_t);
    uint16_t *next_kv = nullptr;
    if (!RF_HIP_CHECK(hipMalloc((void **)&next_kv, bytes))) {
        q->failed = true;
        return false;
    }
    bool ok = true;
    if (q->kv != nullptr && (f->pos > 0 || f->ring_slots > 0)) {
        ok = copy_kv_rows(f, next_kv, cap, q->kv, q->kv_cap, f->pos);
    } else {
        ok = RF_HIP_CHECK(hipMemsetAsync(next_kv, 0, bytes, f->stream)) &&
             RF_HIP_CHECK(hipStreamSynchronize(f->stream));
    }
    if (!ok) {
        (void)RF_HIP_CHECK(hipFree(next_kv));
        q->failed = true;
        return false;
    }
    if (q->kv != nullptr) {
        (void)RF_HIP_CHECK(hipFree(q->kv));
    }
    q->kv = next_kv;
    q->kv_cap = cap;
    f->kv = q->kv;
    plan_kv(f, cap);
    return true;
}

/* Each global slot's place in the tier (tier_first), and the tier's size: keys, then values
 * (rf_inkling_tier.h), of each global slot. *key_words: the keys' part. */
static size_t plan_tier(struct rf_inkling_forward *f, size_t *key_words)
{
    size_t rows = 0;
    size_t global_slots = 0;
    for (int slot = 0; slot < RF_INKLING_VISITS; slot++) {
        if (f->m->layers[slot_layer(slot)].global) {
            f->tier_first[slot] = rows * RF_INKLING_HEADS_KV;
            rows += f->o.max_context;
            global_slots++;
        }
    }
    *key_words = (size_t)RF_INKLING_TIER_KEY_WORDS * rows * RF_INKLING_HEADS_KV;
    return *key_words +
           global_slots * rf_inkling_tier_value_words(RF_INKLING_HEADS_KV, f->o.max_context);
}

static size_t kv_bytes(const struct rf_inkling_forward *f)
{
    return f->kv_total * RF_INKLING_KV_WIDTH * sizeof(uint16_t);
}

static size_t history_bytes(void)
{
    return (size_t)RF_INKLING_VISITS * RF_INKLING_CONV_CHANNELS * 3 * sizeof(float);
}

static size_t backup_bytes(void)
{
    return (size_t)RF_INKLING_VISITS * RF_INKLING_CONV_CHANNELS * RF_INKLING_CONV_BACKUP *
           sizeof(float);
}

static size_t features_bytes(void)
{
    return (size_t)RF_INKLING_PREFILL_MAX * RF_INKLING_FEATURES * RF_INKLING_HIDDEN * sizeof(float);
}

bool rf_inkling_forward_reset(struct rf_inkling_forward *f)
{
    f->pos = 0;
    f->last_batch = 0;
    f->seqs[f->current].pos = 0;
    f->seqs[f->current].last_batch = 0;
    f->seqs[f->current].batch_features_valid = false;
    for (uint32_t i = 0; i < RF_INKLING_SNAPSHOTS; i++) {
        f->seqs[f->current].saved[i] = UINT32_MAX;
    }
    f->seqs[f->current].failed = !(RF_HIP_CHECK(hipMemset(f->kv, 0, kv_bytes(f))) &&
                                   RF_HIP_CHECK(hipMemset(f->history, 0, history_bytes())));
    return !refused(f);
}

/* The window layers' keys and values of the RF_INKLING_WINDOW positions before f->pos, between
 * the rings and a snapshot's copy (row: position mod RF_INKLING_WINDOW): out of the rings, or
 * back into them. */
static void copy_window(struct rf_inkling_forward *f, uint16_t *saved, bool out)
{
    if (f->ring_slots == 0) {
        return; /* every row is kept by position */
    }
    const size_t row = RF_INKLING_KV_WIDTH * sizeof(uint16_t);
    const size_t ring_pitch = (size_t)RING_ROWS * row;
    const size_t saved_pitch = (size_t)RF_INKLING_WINDOW * row;
    for (uint32_t q = f->pos > RF_INKLING_WINDOW ? f->pos - RF_INKLING_WINDOW : 0; q < f->pos;) {
        uint32_t n = f->pos - q;
        n = n < RING_ROWS - q % RING_ROWS ? n : RING_ROWS - q % RING_ROWS;
        n = n < RF_INKLING_WINDOW - q % RF_INKLING_WINDOW
                ? n
                : RF_INKLING_WINDOW - q % RF_INKLING_WINDOW;
        uint16_t *ring = f->kv + (size_t)(q % RING_ROWS) * RF_INKLING_KV_WIDTH;
        uint16_t *kept = saved + (size_t)(q % RF_INKLING_WINDOW) * RF_INKLING_KV_WIDTH;
        /* K and V of each ring slot: 2 x ring_slots runs, a ring apart */
        LAUNCH(f,
               out ? hipMemcpy2DAsync(kept, saved_pitch, ring, ring_pitch, n * row,
                                      2 * (size_t)f->ring_slots, hipMemcpyDeviceToDevice, f->stream)
                   : hipMemcpy2DAsync(ring, ring_pitch, kept, saved_pitch, n * row,
                                      2 * (size_t)f->ring_slots, hipMemcpyDeviceToDevice,
                                      f->stream));
        q += n;
    }
}

static size_t window_bytes(const struct rf_inkling_forward *f)
{
    return 2 * (size_t)f->ring_slots * RF_INKLING_WINDOW * RF_INKLING_KV_WIDTH * sizeof(uint16_t);
}

/* The current sequence's buffers and position into the pass's, from sequence i. */
static void load_sequence(struct rf_inkling_forward *f, uint32_t i)
{
    const struct sequence *q = &f->seqs[i];
    f->current = i;
    f->kv = q->kv;
    if (q->kv_cap > 0) {
        plan_kv(f, q->kv_cap);
    }
    f->history = q->history;
    f->backup = q->backup;
    f->tier.keys = q->tier;
    f->tier.values = q->tier != nullptr ? q->tier + f->tier_key_words : nullptr;
    f->pos = q->pos;
    f->last_batch = q->last_batch;
}

bool rf_inkling_forward_use(struct rf_inkling_forward *f, uint32_t sequence)
{
    if (sequence >= f->n_seqs) {
        return false;
    }
    f->seqs[f->current].pos = f->pos;
    f->seqs[f->current].last_batch = f->last_batch;
    load_sequence(f, sequence);
    return true;
}

uint32_t rf_inkling_forward_sequences(const struct rf_inkling_forward *f)
{
    return f->n_seqs;
}

bool rf_inkling_forward_save(struct rf_inkling_forward *f, uint32_t snapshot)
{
    struct sequence *q = &f->seqs[f->current];
    if (refused(f) || !f->o.snapshot || snapshot >= RF_INKLING_SNAPSHOTS) {
        return false;
    }
    q->saved[snapshot] = UINT32_MAX;
    f->ok = true;
    LAUNCH(f, hipMemcpyAsync(q->saved_history[snapshot], f->history, history_bytes(),
                             hipMemcpyDeviceToDevice, f->stream));
    copy_window(f, q->saved_window[snapshot], true);
    LAUNCH(f, hipStreamSynchronize(f->stream));
    f->last_batch = 0;
    q->last_batch = 0;
    if (f->ok) {
        q->saved[snapshot] = f->pos;
    }
    return settle(f, f->ok);
}

bool rf_inkling_forward_restore(struct rf_inkling_forward *f, uint32_t snapshot)
{
    struct sequence *q = &f->seqs[f->current];
    if (refused(f) || !f->o.snapshot || snapshot >= RF_INKLING_SNAPSHOTS ||
        q->saved[snapshot] == UINT32_MAX || q->saved[snapshot] > f->pos) {
        return false;
    }
    const uint32_t pos = f->pos;
    f->pos = q->saved[snapshot];
    f->ok = true;
    LAUNCH(f, hipMemcpyAsync(f->history, q->saved_history[snapshot], history_bytes(),
                             hipMemcpyDeviceToDevice, f->stream));
    copy_window(f, q->saved_window[snapshot], false);
    LAUNCH(f, hipStreamSynchronize(f->stream));
    f->last_batch = 0;
    q->last_batch = 0;
    q->batch_features_valid = false;
    if (!f->ok) {
        f->pos = pos;
        return settle(f, false);
    }
    q->pos = f->pos;
    for (uint32_t i = 0; i < RF_INKLING_SNAPSHOTS; i++) {
        if (q->saved[i] != UINT32_MAX && q->saved[i] > f->pos) {
            q->saved[i] = UINT32_MAX;
        }
    }
    return true;
}

uint32_t rf_inkling_forward_saved(const struct rf_inkling_forward *f, uint32_t snapshot)
{
    return snapshot < RF_INKLING_SNAPSHOTS ? f->seqs[f->current].saved[snapshot] : UINT32_MAX;
}

bool rf_inkling_forward_clone(struct rf_inkling_forward *f, uint32_t from)
{
    if (from >= f->n_seqs || f->seqs[from].failed) {
        return false;
    }
    if (from == f->current) {
        return true;
    }
    const struct sequence *source = &f->seqs[from];
    struct sequence *q = &f->seqs[f->current];
    q->failed = false; /* whatever a failed call left in it is written over */
    f->pos = 0;
    q->pos = 0;
    if (source->pos > 0 && !ensure_kv_cap(f, source->pos)) {
        return settle(f, false);
    }
    if (!RF_HIP_CHECK(hipMemcpyAsync(q->fixed_block, source->fixed_block, f->seq_bytes,
                                     hipMemcpyDeviceToDevice, f->stream)) ||
        !copy_kv_rows(f, q->kv, q->kv_cap, source->kv, source->kv_cap, source->pos)) {
        return settle(f, false);
    }
    f->pos = source->pos;
    q->pos = source->pos;
    f->last_batch = 0;
    q->last_batch = 0;
    q->batch_features_valid = false;
    for (uint32_t i = 0; i < RF_INKLING_SNAPSHOTS; i++) {
        q->saved[i] = source->saved[i];
    }
    return true;
}

struct inkling_state_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t pos;
    uint32_t ring_slots;
};

static constexpr uint32_t inkling_state_magic = 0x494B4B56u; /* "IKKV" */

static bool inkling_io_kv(struct rf_inkling_forward *f, struct rf_kvcache_io *io, uint32_t pos,
                          bool save)
{
    const size_t row_bytes = RF_INKLING_KV_WIDTH * sizeof(uint16_t);
    for (int slot = 0; slot < RF_INKLING_VISITS; slot++) {
        const uint32_t rows =
            f->kv_ring[slot] > 0 && pos > f->kv_ring[slot] ? f->kv_ring[slot] : pos;
        const size_t bytes = (size_t)rows * row_bytes;
        uint16_t *k = f->kv + f->kv_first[slot] * RF_INKLING_KV_WIDTH;
        uint16_t *v = k + (size_t)f->kv_rows[slot] * RF_INKLING_KV_WIDTH;
        const bool ok = save ? (rf_gpu_save_device(io, k, bytes, f->stream) &&
                                rf_gpu_save_device(io, v, bytes, f->stream))
                             : (rf_gpu_load_device(io, k, bytes, f->stream) &&
                                rf_gpu_load_device(io, v, bytes, f->stream));
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool rf_inkling_forward_save_state(struct rf_inkling_forward *f, struct rf_kvcache_io *io)
{
    if (refused(f) || io == nullptr || f->tier.keys != nullptr) {
        return false;
    }
    const struct inkling_state_hdr hdr = {
        .magic = inkling_state_magic,
        .version = 1u,
        .pos = f->pos,
        .ring_slots = f->ring_slots,
    };
    return rf_kvcache_write(io, &hdr, sizeof hdr) &&
           rf_gpu_save_device(io, f->history, history_bytes(), f->stream) &&
           inkling_io_kv(f, io, f->pos, true);
}

bool rf_inkling_forward_load_state(struct rf_inkling_forward *f, struct rf_kvcache_io *io,
                                   uint32_t *pos_out)
{
    if (io == nullptr || pos_out == nullptr || f->tier.keys != nullptr) {
        return false;
    }
    struct inkling_state_hdr hdr = {0};
    if (!rf_kvcache_read(io, &hdr, sizeof hdr) || hdr.magic != inkling_state_magic ||
        hdr.version != 1u || hdr.pos > f->o.max_context || hdr.ring_slots != f->ring_slots) {
        return false;
    }
    if (!rf_inkling_forward_reset(f) || (hdr.pos > 0 && !ensure_kv_cap(f, hdr.pos))) {
        return false;
    }
    if (!rf_gpu_load_device(io, f->history, history_bytes(), f->stream) ||
        !inkling_io_kv(f, io, hdr.pos, false)) {
        (void)rf_inkling_forward_reset(f);
        return false;
    }
    f->pos = hdr.pos;
    f->seqs[f->current].pos = hdr.pos;
    f->last_batch = 0;
    f->seqs[f->current].last_batch = 0;
    f->seqs[f->current].batch_features_valid = false;
    *pos_out = hdr.pos;
    return true;
}

/* What the buffers' sizes depend on, but the pass's options. */
struct sizes {
    size_t tier_words;
    size_t key_words;
    size_t tail_floats;
    bool features;
    bool tiers;
};

/* Every buffer but the arena (which grows: arena_for), from c (rf_carver). */
static void carve_buffers(struct rf_inkling_forward *f, const struct sizes *z, struct rf_carver *c)
{
    const size_t used = (size_t)RF_INKLING_PREFILL_MAX * RF_INKLING_EXPERTS_USED;
    const size_t counters =
        (size_t)RF_INKLING_ATTENTION_GROUPS * RF_INKLING_HEADS_KV * sizeof(uint32_t);
    f->attn_scratch = rf_carve(c, f->attn_scratch_floats * sizeof(float));
    f->attn_counters = rf_carve(c, counters);
    f->ids = rf_carve(c, used * sizeof(int32_t));
    f->expert_weights = rf_carve(c, used * sizeof(float));
    f->logits = rf_carve(c, (size_t)RF_BATCH_MAX * RF_INKLING_VOCAB_PADDED * sizeof(float));
    f->screen_scratch =
        f->m->has_screen ? rf_carve(c, rf_lm_screen_scratch_bytes(RF_INKLING_VOCAB)) : nullptr;
    f->argmax = rf_carve(c, RF_BATCH_MAX * sizeof(int32_t));
    f->counter = rf_carve(c, COUNTERS * sizeof(uint32_t));
    f->groups = rf_carve(c, sizeof(struct rf_moe_groups));
    f->sorted = rf_carve(c, sizeof(struct rf_moe_sorted));
    f->features = z->features ? rf_carve(c, features_bytes()) : nullptr;
    if (z->tiers) {
        f->tier_scores =
            rf_carve(c, (size_t)RF_BATCH_MAX * RF_INKLING_HEADS * f->tier_stride * sizeof(float));
        f->tier_threshold = rf_carve(c, (size_t)RF_BATCH_MAX * RF_INKLING_HEADS * sizeof(uint32_t));
        f->tier_tail = rf_carve(c, z->tail_floats * sizeof(float));
    }
}

/* Sequence q's fixed buffers (conv history, optional tier, snapshots), from c (rf_carver). */
static void carve_sequence(const struct rf_inkling_forward *f, const struct sizes *z,
                           struct sequence *q, struct rf_carver *c)
{
    q->history = rf_carve(c, history_bytes());
    q->backup = rf_carve(c, backup_bytes());
    q->batch_features = z->features ? rf_carve(c, (size_t)RF_BATCH_MAX * RF_INKLING_FEATURES *
                                                      RF_INKLING_HIDDEN * sizeof(float))
                                    : nullptr;
    q->tier = z->tiers ? rf_carve(c, z->tier_words * sizeof(uint32_t)) : nullptr;
    for (uint32_t i = 0; i < RF_INKLING_SNAPSHOTS; i++) {
        q->saved_history[i] = f->o.snapshot ? rf_carve(c, history_bytes()) : nullptr;
        q->saved_window[i] = f->o.snapshot ? rf_carve(c, window_bytes(f)) : nullptr;
        q->saved[i] = UINT32_MAX;
    }
}

/* Every sequence's buffers (fixed block + growable initial KV); sequence 0 current. */
static bool create_sequences(struct rf_inkling_forward *f, const struct sizes *z)
{
    f->n_seqs = f->o.sequences > 0 ? f->o.sequences : 1;
    f->seqs = calloc(f->n_seqs, sizeof *f->seqs);
    if (f->seqs == nullptr) {
        return false;
    }
    struct rf_carver count = {0};
    carve_sequence(f, z, &f->seqs[0], &count);
    f->seq_bytes = count.used;
    const uint32_t init_cap = initial_kv_cap(f);
    for (uint32_t i = f->n_seqs; i-- > 0;) { /* each starts empty; 0 is left current */
        struct sequence *q = &f->seqs[i];
        if (!RF_HIP_CHECK(hipMalloc(&q->fixed_block, f->seq_bytes))) {
            return false;
        }
        struct rf_carver c = {.base = q->fixed_block};
        carve_sequence(f, z, q, &c);
        load_sequence(f, i);
        if (!ensure_kv_cap(f, init_cap) || !rf_inkling_forward_reset(f)) {
            return false;
        }
    }
    return true;
}

bool rf_inkling_forward_create(const struct rf_inkling_model *model,
                               const struct rf_inkling_forward_options *options,
                               struct rf_inkling_forward **out)
{
    if (options->max_context == 0 || options->max_context > RF_INKLING_ATTENTION_MAX_KEYS) {
        return false;
    }
    struct rf_inkling_forward *f = calloc(1, sizeof *f);
    if (f == nullptr) {
        return false;
    }
    f->embd = malloc((size_t)RF_INKLING_PREFILL_MAX * sizeof *f->embd);
    if (f->embd == nullptr) {
        free(f);
        return false;
    }
    f->m = model;
    f->o = *options;
    f->screen_margin = NAN;
    plan_kv(f, initial_kv_cap(f));
    /* a batch at any position (prefill attention takes none) */
    f->attn_scratch_floats =
        rf_inkling_attention_scratch(RF_INKLING_HEADS, options->max_context, RF_BATCH_MAX);
    size_t key_words = 0;
    const struct sizes z = {
        .tier_words = plan_tier(f, &key_words),
        .key_words = key_words,
        .tail_floats = TIER_TAIL_FLOATS + rf_inkling_tier_tail_partials(
                                              RF_INKLING_HEADS, options->max_context, RF_BATCH_MAX),
        .features = options->features,
        .tiers = options->tier_top > 0};
    f->tier_key_words = key_words;
    f->tier_top = options->tier_top;
    f->tier_tail_on = options->tier_top > 0 && options->tier_tail;
    f->tier_stride = (size_t)options->max_context + RF_BATCH_MAX;
    struct rf_carver count = {0};
    carve_buffers(f, &z, &count);
    void *block = nullptr;
    void *arena = nullptr;
    bool ok = RF_HIP_CHECK(hipStreamCreate(&f->stream)) &&
              RF_HIP_CHECK(hipMalloc(&block, count.used)) &&
              RF_HIP_CHECK(hipMalloc(&arena, (size_t)ARENA_FLOATS * RF_BATCH_MAX * sizeof(float)));
    f->block = block;
    f->arena = arena;
    f->arena_tokens = RF_BATCH_MAX;
    if (ok) {
        struct rf_carver c = {.base = block};
        carve_buffers(f, &z, &c);
    }
    ok = ok && RF_HIP_CHECK(hipMemset(f->counter, 0, COUNTERS * sizeof(uint32_t))) &&
         RF_HIP_CHECK(hipMemset(f->attn_counters, 0,
                                (size_t)RF_INKLING_ATTENTION_GROUPS * RF_INKLING_HEADS_KV *
                                    sizeof(uint32_t))) &&
         create_sequences(f, &z);
    if (!ok) {
        rf_inkling_forward_free(f);
        return false;
    }
    f->moe_counters = f->counter + ROUTER_COUNTERS;
    f->control_counters = f->moe_counters + RF_INKLING_MOE_DECODE_COUNTERS;
    *out = f;
    return true;
}

void rf_inkling_forward_free(struct rf_inkling_forward *f)
{
    if (f == nullptr) {
        return;
    }
    if (f->seqs != nullptr) {
        for (uint32_t i = 0; i < f->n_seqs; i++) {
            if (f->seqs[i].fixed_block != nullptr) {
                (void)RF_HIP_CHECK(hipFree(f->seqs[i].fixed_block));
            }
            if (f->seqs[i].kv != nullptr) {
                (void)RF_HIP_CHECK(hipFree(f->seqs[i].kv));
            }
        }
    }
    void *buffers[] = {f->block, f->arena};
    for (size_t i = 0; i < sizeof buffers / sizeof buffers[0]; i++) {
        if (buffers[i] != nullptr) {
            (void)RF_HIP_CHECK(hipFree(buffers[i]));
        }
    }
    if (f->stream != nullptr) {
        (void)RF_HIP_CHECK(hipStreamDestroy(f->stream));
    }
    free(f->seqs);
    free(f->embd);
    free(f);
}
