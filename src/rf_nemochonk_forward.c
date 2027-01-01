/*
 * The NemoChonk forward pass (rf_nemochonk_forward.h): the wide residual's reads and writes,
 * GDP and MQA mixers, the latent MoE and the dense FFNs, for a pass of one token or more.
 */
#include "rf_nemochonk_forward.h"

#include "rf_dense_ops.h"
#include "rf_dflash_ops.h"
#include "rf_dflash_walk.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_kvcache.h"
#include "rf_nemochonk.h"
#include "rf_nemochonk_dflash.h"
#include "rf_nemochonk_ops.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_sample.h"
#include "rf_vision_ops.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
    IDX_HEADS = RF_NEMOCHONK_INDEXER_HEADS,
    IDX_DIM = RF_NEMOCHONK_INDEXER_DIM,
    IDX_Q = IDX_HEADS * IDX_DIM,
    IDX_TOP_K = RF_NEMOCHONK_INDEXER_TOP_K,
    DSA_CHUNK = 160,                        /* tokens per DSA prefill chunk (4 x 40 WGPs) */
    DSA_BATCH_CHUNK = 16,                   /* tokens per non-flash DSA chunk (uses s->scores) */
    MTP_LAYER = RF_NEMOCHONK_LAYERS,        /* the drafter's block, for the traces */
    MTP_FRONTIER_MAX = 2,                   /* max Tree-MTP frontier nodes per batched level */
    GROUP_TOKENS = RF_MOE_MAX_PICKS / USED, /* the tokens of one rf_moe_group */
    DF_LAYERS = RF_NEMOCHONK_DFLASH_LAYERS,
    DF_TARGETS = RF_NEMOCHONK_DFLASH_TARGETS,
    DF_FEATURES = RF_NEMOCHONK_DFLASH_FEATURES,
    DF_Q = RF_NEMOCHONK_DFLASH_Q,
    DF_KV = RF_NEMOCHONK_DFLASH_KV,
    DF_FF = RF_NEMOCHONK_DFLASH_FF,
    DF_BLOCK = RF_NEMOCHONK_DFLASH_BLOCK,
    DF_WINDOW = RF_NEMOCHONK_DFLASH_WINDOW,
    DF_RING = RF_NEMOCHONK_DFLASH_RING,
    DF_COEF = RF_NEMOCHONK_DFLASH_COEF,
    DF_RANK = RF_NEMOCHONK_DFLASH_RANK,
    DF_TOP_K = RF_NEMOCHONK_DFLASH_TOP_K,
    DF_INJECT_CHUNK = 256,
    KV_INIT_CAP = 4096, /* initial per-sequence KV rows; doubles up to max_context on demand */
};

static uint32_t initial_kv_cap(uint32_t max_context)
{
    return max_context < KV_INIT_CAP ? max_context : KV_INIT_CAP;
}

static_assert(DF_TOP_K + 0 <= RF_TOP_K_MAX + 0 && DF_TOP_K + 0 <= RF_DFLASH_TOP_K_MAX + 0 &&
              DF_TOP_K + 0 <= RF_DRAFT_DIST_MAX + 0);

static_assert(RF_NEMOCHONK_SSM_DIM + 0 == RF_NEMOCHONK_DELTA_DIM + 0 &&
              RF_NEMOCHONK_SSM_VALUE + 0 == RF_NEMOCHONK_DELTA_VALUE + 0 &&
              RF_NEMOCHONK_SSM_STEPS + 0 == RF_NEMOCHONK_DELTA_STEPS + 0);
static_assert(RF_NEMOCHONK_HEAD_DIM + 0 <= RF_NEMOCHONK_ATTENTION_DIM_MAX + 0 &&
              RF_NEMOCHONK_SSM_VALUE + 0 <= RF_NEMOCHONK_GATE_DIM_MAX + 0);
static_assert(UP_ROWS + 0 >= RF_NEMOCHONK_DENSE_FF + 0); /* scratch.ff holds either */
static_assert(ATTENTION + 2 * RF_NEMOCHONK_HEAD_DIM + IDX_DIM + IDX_HEADS <=
              RF_NEMOCHONK_SSM_CHANNELS + 0);
static_assert(HIDDEN + IDX_Q <= RF_NEMOCHONK_SSM_CHANNELS + 0);
static_assert((size_t)DSA_BATCH_CHUNK *
                  ((IDX_TOP_K + RF_NEMOCHONK_ATTENTION_TILE - 1) / RF_NEMOCHONK_ATTENTION_TILE) <=
              (size_t)RF_BATCH_MAX * RF_NEMOCHONK_ATTENTION_SPLITS);
static_assert(RF_NEMOCHONK_EXPERTS + 0 <= RF_NEMOCHONK_ROUTE_EXPERTS_MAX + 0 &&
              USED + 0 <= RF_NEMOCHONK_ROUTE_USED_MAX + 0);
static_assert(RF_NEMOCHONK_VOCAB + 0 <= RF_TOP_K_MAX_N + 0 &&
              RF_TOP_K_MAX + 0 <= RF_DRAFT_DIST_MAX + 0);

/* A GDP block's recurrent state (slot 0 of the states' ring). */
struct layer_state {
    float *conv;  /* CONV_STATE */
    float *delta; /* DELTA_STATE */
};

/* One attention layer's (or MTP's) KV cache pointers inside a nemochonk_kv_slab. */
struct kv_layer_ptrs {
    void *k;            /* F16 [cap, HEAD_DIM] or packed Q4 [cap, RF_NEMOCHONK_KV_Q4_ROW_BYTES] */
    void *v;            /* F16 [cap, HEAD_DIM] or packed Q4 [cap, RF_NEMOCHONK_KV_Q4_ROW_BYTES] */
    int8_t *idx_k;      /* per-row int8 [cap, IDX_DIM] (DSA lightning indexer keys) */
    float *idx_k_scale; /* per-row f32 scale [cap] */
};

/* Refcounted MQA + MTP KV slab (packed Q4 in production, F16 in llama_rounding/trace/kv_f16).
 * Shared read-only across cloned sequences as prefix_kv [0 .. prefix_len) (prefix_len a multiple
 * of RF_NEMOCHONK_ATTENTION_TILE), while each sequence owns a private tail slab kv. */
struct nemochonk_kv_slab {
    void *block;
    uint32_t cap;
    uint32_t refcount;
    struct kv_layer_ptrs layers[RF_NEMOCHONK_LAYERS];
    struct kv_layer_ptrs mtp;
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
    float *idx_scores;      /* DSA_CHUNK x max_context (only when max_context > IDX_TOP_K) */
    uint32_t *idx_visible;  /* DSA_CHUNK x IDX_TOP_K (only when max_context > IDX_TOP_K) */
    void *idx_sel_scratch;  /* parallel radix select scratch for T <= RF_NEMOCHONK_BATCH_MAX */
    uint32_t *mtp_idx_base; /* IDX_TOP_K indices from MTP level 0 for draft levels 1..3 reuse */
    float *router, *probs, *weights; /* EXPERTS, EXPERTS, USED */
    int32_t *ids;                    /* USED */
    float *latent, *routed;          /* LATENT */
    float *picked; /* USED x LATENT: a prefill chunk's or a batch's down products, a pick's each */
    struct rf_moe_sorted *sorted; /* a prefill's picks by expert (one, not a token's) */
    struct rf_moe_groups *groups; /* a batch's picks by expert, GROUP_TOKENS at a time */
    struct rf_nemochonk_moe_groups *wide_groups; /* single-pass MoE group for T = 2..16 */
    float *ff;                                   /* UP_ROWS: the experts' up, or a dense FFN's */
    float *rounded;                              /* ROUNDED_MAX */
    uint16_t *x16;                               /* a GEMM's input as f16, ROUNDED_MAX */
    uint16_t *lat16;         /* f16 latent inputs for fused MoE prefill, LATENT */
    float *logits;           /* VOCAB, for RF_BATCH_MAX tokens */
    int32_t *argmax;         /* RF_BATCH_MAX */
    void *screen_scratch;    /* RaBitQ LM-head screen scratch (when m->has_screen) */
    void *up_screen_scratch; /* RaBitQ routed up_exps screen scratch (when o.up_screen) */
    void *q3a_scratch;       /* Q3_A half2 x + xsum scratch (when o.gdp_q3) */
    void *delta_wy_scratch;  /* WY-WMMA GDP prefill scratch (~13.3 MiB when tokens > 8) */
    float *col_partial;      /* ColGemv partial sums (RF_BATCH_MAX x 32 x HIDDEN) */
    /* the drafter's: its input, (embedding, hidden state) normed side by side (2 HIDDEN); its
     * residual before and after the attention (HIDDEN each); its pick's probability,
     * rf_top_prob's scratch, and rf_top_k's scratch/outputs for sampled MTP drafting */
    float *eh, *resid, *resid2;
    float *top_p, *top_parts;
    float *mtp_top;
    int32_t *mtp_ids;
    float *mtp_vals;
    void *sign_scratch; /* 1-bit sign shortlist scratch for full-vocab MTP draft head */
    /* DFlash2 drafter scratch (shared across sequences, allocated only when m->dflash != null). */
    struct {
        float *features; /* tokens * DF_FEATURES */
        float *g;        /* DF_INJECT_CHUNK * HIDDEN */
        uint16_t *x16;   /* max(DF_INJECT_CHUNK * DF_FEATURES, DF_BLOCK * DF_FF) */
        uint16_t *act16; /* DF_BLOCK * DF_FF */
        float *x;        /* DF_BLOCK * HIDDEN */
        float *xn;       /* DF_BLOCK * HIDDEN */
        float *coef;     /* DF_BLOCK * DF_COEF */
        float *conv;     /* DF_BLOCK * HIDDEN */
        float *q;        /* DF_BLOCK * DF_Q */
        float *k;        /* DF_INJECT_CHUNK * DF_KV */
        float *v;        /* DF_INJECT_CHUNK * DF_KV */
        float *attn;     /* DF_BLOCK * DF_Q */
        float *out;      /* DF_BLOCK * HIDDEN */
        float *ffn_inp;  /* DF_BLOCK * HIDDEN */
        float *part_o;   /* DF_BLOCK * DF_HEADS * DF_SPLIT_MAX * DF_HEAD_DIM */
        float *part_m;   /* DF_BLOCK * DF_HEADS * DF_SPLIT_MAX */
        float *part_l;   /* DF_BLOCK * DF_HEADS * DF_SPLIT_MAX */
        float *sel_gate; /* (DF_BLOCK - 1) * DF_RANK */
        float *top;      /* (DF_BLOCK - 1) * RF_TOP_K_SCRATCH */
        int32_t *ids;    /* (DF_BLOCK - 1) * DF_TOP_K */
        float *unary;    /* (DF_BLOCK - 1) * DF_TOP_K */
    } df;
};

/* The recurrent states at a position (rf_nemochonk_forward_save), UINT32_MAX for none. */
struct snapshot {
    uint32_t position;
    void *state; /* slot_bytes */
    float *h;    /* MTP drafter: the model's hidden state before the position, HIDDEN */
    uint16_t *df_k[DF_LAYERS]; /* DFlash2 KV ring snapshots */
    uint16_t *df_v[DF_LAYERS];
};

/* One conversation's state: its caches, GDP ring, snapshots and drafter state. */
struct sequence {
    bool ok; /* false after a HIP error: every later call fails until a reset or clone */
    uint32_t position;
    void *device;                        /* GDP ring, snapshots, h_rows, context_rows */
    struct nemochonk_kv_slab *prefix_kv; /* shared immutable KV [0 .. prefix_len), nullable */
    uint32_t prefix_len;                 /* multiple of RF_NEMOCHONK_ATTENTION_TILE */
    struct nemochonk_kv_slab *kv;        /* private tail KV [prefix_len .. prefix_len + cap) */
    struct layer_state layers[RF_NEMOCHONK_LAYERS];
    /* GDP's states, every block's conv and delta, in `slots` spans of slot_bytes (a ring,
     * rf_ops.h: the pass starts from span `slot`): what a reset zeroes and a snapshot keeps of
     * the slot (the caches are by position and need neither) */
    void *state;
    uint32_t slot;
    /* the last pass, for a rewind: where it started, its tokens, and whether each token's
     * states were kept (fewer tokens than slots) and nothing ran since */
    uint32_t last_position, last_slot, last_n;
    uint32_t delta_have_mask;
    float *delta_log;
    int8_t last_parents[RF_BATCH_MAX];
    bool rewindable;
    bool last_is_tree;
    struct snapshot snaps[RF_NEMOCHONK_SNAPSHOTS];
    /*
     * The drafter (options.drafter): its attention cache lives in prefix_kv/kv.mtp; mpos,
     * the positions it has taken (mpos <= position: the model's tokens from mpos on wait for
     * it); h_rows, the model's hidden states (its final norm's) at positions mpos - 1 on,
     * h_rows_max of them (zeros before position 0).
     */
    uint32_t mpos;
    float *h_rows;
    int32_t *tokens; /* host: the token at each position, max_context */
    /* DFlash2 drafter state: 5 fixed SWA KV rings + deferred pre-rewind feature buffer. */
    uint16_t *df_k[DF_LAYERS];
    uint16_t *df_v[DF_LAYERS];
    float *df_pending; /* RF_BATCH_MAX * DF_FEATURES */
    uint32_t df_injected;
    /* The context's tokens past draft_vocab that the drafter picks from too (draft_context):
     * their output rows, n_context of them, the ids they are of, and whether each id has one */
    uint8_t *context_rows;
    int32_t *context_ids; /* host */
    bool *in_context;     /* host, RF_NEMOCHONK_VOCAB */
    uint32_t n_context;
};

struct rf_nemochonk_forward {
    const struct rf_nemochonk_model *m;
    struct rf_nemochonk_forward_options o;
    hipStream_t stream;
    bool stream_made;
    uint32_t n;                             /* the pass's tokens */
    bool exact_batch;                       /* true in forward_batch / forward_batch_tree */
    const struct rf_nemochonk_tree *tree;   /* non-null during tree verify or Tree-MTP level pass */
    bool mtp_idx_valid;                     /* true when s.mtp_idx_base holds level-0 top-K keys */
    bool mtp_idx_reuse;                     /* true on MTP draft levels > 0 to skip 200K indexer */
    uint32_t mtp_idx_base_pos;              /* base position covered by s.mtp_idx_base */
    uint32_t mtp_idx_depth;                 /* draft depth (> 0) for MTP key reuse */
    float screen_margin;                    /* finite <= 0 to screen host logits; NaN to disable */
    struct rf_sparse_logits *sparse_logits; /* optional host sparse survivors [batch_max] */
    void *scratch_device;
    size_t scratch_bytes;
    size_t seq_bytes;
    size_t slot_bytes;
    size_t delta_layer_log_floats;
    uint32_t n_gdp_layers;
    uint32_t gdp_layer_idx[RF_NEMOCHONK_LAYERS];
    uint32_t gdp_delta_offs[RF_NEMOCHONK_LAYERS];
    uint32_t slots;
    uint32_t h_rows_max;
    float *h_draft;   /* HIDDEN */
    int32_t *pending; /* host: a drafter pass's tokens, h_rows_max */
    struct sequence *seqs;
    uint32_t n_seqs;
    struct sequence *sq; /* the current sequence */
    struct scratch s;
    float *host_embd; /* HIDDEN */
    float *host_wide; /* WIDE x scratch tokens */
};

#define LAUNCH(f, expr) rf_hip_latch(&(f)->sq->ok, (f)->sq->ok ? (expr) : hipSuccess, #expr)

static bool has_mtp(const struct rf_nemochonk_forward *f)
{
    return f->o.drafter && f->m->mtp != nullptr;
}

static bool has_dflash(const struct rf_nemochonk_forward *f)
{
    return f->o.drafter && f->m->dflash != nullptr;
}

static bool use_wmma_attn(const struct rf_nemochonk_forward *f)
{
    return !f->o.llama_rounding;
}

static bool kv_is_q4(const struct rf_nemochonk_forward *f)
{
    return use_wmma_attn(f) && !f->o.kv_f16;
}

static size_t kv_row_bytes(const struct rf_nemochonk_forward *f)
{
    return kv_is_q4(f) ? (size_t)RF_NEMOCHONK_KV_Q4_ROW_BYTES
                       : (size_t)RF_NEMOCHONK_HEAD_DIM * sizeof(uint16_t);
}

static const struct kv_layer_ptrs *kv_layer_of(const struct nemochonk_kv_slab *slab, int layer)
{
    if (slab == nullptr) {
        return nullptr;
    }
    return layer == MTP_LAYER ? &slab->mtp : &slab->layers[layer];
}

static struct rf_nemochonk_kv_view make_kv_view(const struct rf_nemochonk_forward *f,
                                                const struct sequence *q, int layer)
{
    const struct kv_layer_ptrs *tail = kv_layer_of(q->kv, layer);
    const struct kv_layer_ptrs *pfx = kv_layer_of(q->prefix_kv, layer);
    return (struct rf_nemochonk_kv_view){
        .k = tail != nullptr ? tail->k : nullptr,
        .v = tail != nullptr ? tail->v : nullptr,
        .prefix_k = pfx != nullptr ? pfx->k : nullptr,
        .prefix_v = pfx != nullptr ? pfx->v : nullptr,
        .prefix_len = q->prefix_len,
        .q4 = kv_is_q4(f),
    };
}

static struct rf_nemochonk_idx_view make_idx_view(const struct sequence *q, int layer)
{
    const struct kv_layer_ptrs *tail = kv_layer_of(q->kv, layer);
    const struct kv_layer_ptrs *pfx = kv_layer_of(q->prefix_kv, layer);
    return (struct rf_nemochonk_idx_view){
        .keys = tail != nullptr ? tail->idx_k : nullptr,
        .scales = tail != nullptr ? tail->idx_k_scale : nullptr,
        .prefix_keys = pfx != nullptr ? pfx->idx_k : nullptr,
        .prefix_scales = pfx != nullptr ? pfx->idx_k_scale : nullptr,
        .prefix_len = q->prefix_len,
    };
}

/* A tensor of `count` values a token, for `tokens` tokens. */
static void trace(struct rf_nemochonk_forward *f, const char *name, int layer, void *data,
                  size_t count, uint32_t tokens)
{
    if (f->o.trace == nullptr || !f->sq->ok) {
        return;
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->sq->ok) {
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
        f->sq->ok = false;
        return x;
    }
    /* MXFP4's products take Q8_0 inputs; Q4_K and Q6_K take Q8_K inputs */
    const enum rf_qtype round_type = type == RF_MXFP4 ? RF_Q8_0 : type;
    LAUNCH(f, rf_round_input(round_type, x, k * tokens, f->s.rounded, f->stream));
    return f->s.rounded;
}

/* Whether a product goes on the matrix instructions: a prefill pass (more than RF_BATCH_MAX
 * tokens) of Q8_0, Q4_K or Q6_K weights, not rounding as llama.cpp does (the GEMM takes f16
 * inputs). F32 weights (the router fallback) then take a tiled F32 product. */
static bool gemm_product(const struct rf_nemochonk_forward *f, const struct rf_weight *w)
{
    const bool dense = w->type == RF_Q8_0 || w->type == RF_Q4_K || w->type == RF_Q6_K;
    return !f->exact_batch && f->n > RF_BATCH_MAX && dense && w->k % 256 == 0 &&
           w->k <= ROUNDED_MAX && !f->o.llama_rounding;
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
        if (w->type == RF_Q8_0) {
            LAUNCH(f, rf_gemm_q8_0(&segment, w->k, f->n, f->stream));
        } else if (w->type == RF_Q4_K) {
            LAUNCH(f, rf_gemm_q4_k_segments(&segment, 1, w->k, f->n, f->stream));
        } else {
            LAUNCH(f, rf_gemm_q6_k(&segment, w->k, f->n, f->stream));
        }
        return;
    }
    if (!f->exact_batch && f->n > RF_BATCH_MAX && w->type == RF_F32 && y_stride == w->rows &&
        !f->o.llama_rounding) {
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
            LAUNCH(f, rf_matvec_f32_tokens((const float *)(const void *)w->data, w->rows, w->k, x,
                                           w->k, out, y_stride, tile, f->stream));
            break;
        case RF_Q8_0:
            LAUNCH(f, rf_matvec_q8_0_tokens(w->data, w->rows, w->k, x, w->k, out, y_stride, tile,
                                            f->stream));
            break;
        case RF_Q4_K: {
            const struct rf_q4_k_segment seg = {.weights = w->data,
                                                .x = x,
                                                .y = out,
                                                .x_stride = w->k,
                                                .y_stride = y_stride,
                                                .rows = w->rows};
            LAUNCH(f, rf_matvec_q4_k_segments_tokens(&seg, 1, w->k, tile, f->stream));
            break;
        }
        case RF_Q6_K:
            LAUNCH(f, rf_matvec_q6_k_tokens(w->data, w->rows, w->k, x, w->k, out, y_stride, tile,
                                            f->stream));
            break;
        default:
            f->sq->ok = false;
        }
    }
}

/* One of several products of the same input (products). */
struct output {
    const struct rf_weight *w;
    float *y;
    size_t y_stride;
};

static void products_q8_0(struct rf_nemochonk_forward *f, const float *x, const struct output *outs,
                          uint32_t count)
{
    const uint32_t k = outs[0].w->k;
    const float *in = product_input(f, RF_Q8_0, k, x, f->n);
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

static void products_q4_k(struct rf_nemochonk_forward *f, const float *x, const struct output *outs,
                          uint32_t count)
{
    const uint32_t k = outs[0].w->k;
    struct rf_q4_k_segment segments[RF_Q4_K_MAX_SEGMENTS];
    if (gemm_product(f, outs[0].w)) {
        LAUNCH(f, rf_to_f16(x, k, f->n, k, f->s.x16, k, f->stream));
        for (uint32_t i = 0; i < count; i++) {
            segments[i] = (struct rf_q4_k_segment){.weights = outs[i].w->data,
                                                   .x16 = f->s.x16,
                                                   .y = outs[i].y,
                                                   .y_stride = outs[i].y_stride,
                                                   .rows = outs[i].w->rows};
        }
        LAUNCH(f, rf_gemm_q4_k_segments(segments, count, k, f->n, f->stream));
        return;
    }
    const float *in = product_input(f, RF_Q4_K, k, x, f->n);
    for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
        const uint32_t tile = f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
        for (uint32_t i = 0; i < count; i++) {
            segments[i] = (struct rf_q4_k_segment){.weights = outs[i].w->data,
                                                   .x = in + (size_t)t0 * k,
                                                   .y = outs[i].y + t0 * outs[i].y_stride,
                                                   .x_stride = k,
                                                   .y_stride = outs[i].y_stride,
                                                   .rows = outs[i].w->rows};
        }
        LAUNCH(f, rf_matvec_q4_k_segments_tokens(segments, count, k, tile, f->stream));
    }
}

/* Products of one unrounded input x, grouped by type: Q4_K segments (both matvec and prefill
 * GEMM) and non-GEMM Q8_0 segments fuse into one launch per group, even when a layer mixes Q4_K
 * projections with Q8_0 small matrices (e.g. alpha/beta or indexer). */
static void products(struct rf_nemochonk_forward *f, const float *x, const struct output *outs,
                     uint32_t count)
{
    struct output q8[RF_MATVEC_SEGMENTS_MAX];
    struct output q4[RF_Q4_K_MAX_SEGMENTS];
    uint32_t n_q8 = 0;
    uint32_t n_q4 = 0;
    for (uint32_t i = 0; i < count; i++) {
        const struct rf_weight *w = outs[i].w;
        if (w->type == RF_Q8_0 && !gemm_product(f, w) && n_q8 < RF_MATVEC_SEGMENTS_MAX &&
            (n_q8 == 0 || w->k == q8[0].w->k)) {
            q8[n_q8++] = outs[i];
        } else if (w->type == RF_Q4_K && n_q4 < RF_Q4_K_MAX_SEGMENTS &&
                   (n_q4 == 0 || w->k == q4[0].w->k)) {
            q4[n_q4++] = outs[i];
        } else {
            product_rounded(f, w, product_input(f, w->type, w->k, x, f->n), outs[i].y,
                            outs[i].y_stride);
        }
    }
    if (n_q4 > 0) {
        products_q4_k(f, x, q4, n_q4);
    }
    if (n_q8 > 0) {
        products_q8_0(f, x, q8, n_q8);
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
/* A state of a block's in the states' ring, the pass starting from the current slot. */
static struct rf_ring ring(const struct rf_nemochonk_forward *f, float *slot0)
{
    return (struct rf_ring){.base = slot0,
                            .stride = f->slot_bytes / sizeof(float),
                            .slots = f->slots,
                            .from = f->sq->slot};
}

static bool gdp_uses_q3a(const struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y)
{
    return !y->attention && f->o.gdp_q3 && !f->o.llama_rounding && f->n <= RF_NEMOCHONK_BATCH_MAX &&
           y->q3_q != nullptr && f->s.q3a_scratch != nullptr;
}

static void gdp_launch_delta_gated(struct rf_nemochonk_forward *f,
                                   const struct rf_nemochonk_layer *y, int layer,
                                   struct sequence *q, const struct layer_state *st, uint32_t off,
                                   uint32_t nb)
{
    const struct scratch *s = &f->s;
    const uint32_t channels = RF_NEMOCHONK_SSM_CHANNELS;
    uint32_t write_mask = 0U;
    uint32_t log_mask = 0U;
    if (f->tree != nullptr) {
        uint8_t order[RF_BATCH_MAX] = {0};
        uint32_t wmask = 1U;
        rf_nemochonk_tree_dfs_plan(f->tree, nb, order, &wmask);
        if (q->delta_log != nullptr && nb >= 5U && nb < f->slots) {
            for (uint32_t t = 1U; t < nb; t++) {
                if (f->tree->parent[t] == 0) {
                    wmask |= 1U << t;
                }
            }
            write_mask = wmask;
            log_mask = ((1U << nb) - 1U) & ~wmask;
        } else {
            write_mask = (1U << nb) - 1U;
        }
    } else if (nb >= f->slots) {
        write_mask = 1U << (nb - 1U);
    } else if (q->delta_log != nullptr && nb >= 5U) {
        write_mask = 3U | (1U << (nb - 1U));
        log_mask = ((1U << nb) - 1U) & ~write_mask;
    } else {
        write_mask = (1U << nb) - 1U;
    }
    q->delta_have_mask = write_mask;
    float *log_dst =
        log_mask != 0U
            ? (q->delta_log + (size_t)f->gdp_layer_idx[layer] * f->delta_layer_log_floats)
            : nullptr;
    const struct rf_ring delta_ring = {.base = st->delta,
                                       .stride = f->slot_bytes / sizeof(float),
                                       .slots = f->slots,
                                       .from = q->slot};
    const struct rf_nemochonk_delta_gated_args dga = {
        .mixed = s->mixed + (size_t)off * channels,
        .alpha = s->gates + (size_t)off * SSM_GATES,
        .beta = s->gates + (size_t)off * SSM_GATES + SSM_ALPHA,
        .gate_token = SSM_GATES,
        .dt_bias = y->ssm_dt,
        .a = y->ssm_a,
        .gate = s->gate + (size_t)off * RF_NEMOCHONK_SSM_INNER,
        .norm_weight = y->ssm_norm,
        .tree = f->tree,
        .state = delta_ring,
        .log_dst = log_dst,
        .out = s->inner + (size_t)off * RF_NEMOCHONK_SSM_INNER,
        .heads = RF_NEMOCHONK_SSM_HEADS,
        .tokens = nb,
        .write_state_mask = write_mask,
        .log_mask = log_mask,
        .norm_eps = f->m->rms_eps,
    };
    LAUNCH(f, rf_nemochonk_delta_gated(&dga, f->stream));
}

static void gdp(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y, int layer,
                struct layer_state *st, bool x_prepped)
{
    struct scratch *s = &f->s;
    const uint32_t channels = RF_NEMOCHONK_SSM_CHANNELS;
    if (gdp_uses_q3a(f, y)) {
        const struct rf_nemochonk_q3a_segment q3_segs[4] = {
            {y->q3_q, s->qkv, channels, y->q.rows},
            {y->q3_k, s->qkv + RF_NEMOCHONK_SSM_Q, channels, y->k.rows},
            {y->q3_v, s->qkv + RF_NEMOCHONK_SSM_Q + RF_NEMOCHONK_SSM_K, channels, y->v.rows},
            {y->q3_gate, s->gate, RF_NEMOCHONK_SSM_INNER, y->gate.rows},
        };
        if (y->alpha.type == RF_Q8_0 && y->beta.type == RF_Q8_0) {
            const struct rf_matvec_segment q8_segs[2] = {
                {.weights = y->alpha.data,
                 .rows = y->alpha.rows,
                 .y = s->gates,
                 .y_stride = SSM_GATES},
                {.weights = y->beta.data,
                 .rows = y->beta.rows,
                 .y = s->gates + SSM_ALPHA,
                 .y_stride = SSM_GATES},
            };
            LAUNCH(f, rf_nemochonk_q3a_gdp_tokens(q3_segs, 4, q8_segs, 2, HIDDEN, s->x, HIDDEN,
                                                  f->n, s->q3a_scratch, x_prepped, f->stream));
        } else {
            LAUNCH(f, rf_nemochonk_q3a_gdp_tokens(q3_segs, 4, nullptr, 0, HIDDEN, s->x, HIDDEN,
                                                  f->n, s->q3a_scratch, x_prepped, f->stream));
            const struct output ab_outs[] = {
                {&y->alpha, s->gates, SSM_GATES},
                {&y->beta, s->gates + SSM_ALPHA, SSM_GATES},
            };
            products(f, s->x, ab_outs, sizeof ab_outs / sizeof ab_outs[0]);
        }
    } else {
        const struct output outs[] = {
            {&y->q, s->qkv, channels},
            {&y->k, s->qkv + RF_NEMOCHONK_SSM_Q, channels},
            {&y->v, s->qkv + RF_NEMOCHONK_SSM_Q + RF_NEMOCHONK_SSM_K, channels},
            {&y->alpha, s->gates, SSM_GATES},
            {&y->beta, s->gates + SSM_ALPHA, SSM_GATES},
            {&y->gate, s->gate, RF_NEMOCHONK_SSM_INNER},
        };
        products(f, s->x, outs, sizeof outs / sizeof outs[0]);
    }
    if (f->tree != nullptr) {
        LAUNCH(f, rf_nemochonk_conv_tree(s->qkv, y->ssm_conv, ring(f, st->conv), channels, f->n,
                                         f->tree, s->mixed, f->stream));
        gdp_launch_delta_gated(f, y, layer, f->sq, st, 0, f->n);
    } else if (f->n <= RF_NEMOCHONK_BATCH_MAX) {
        LAUNCH(f, rf_nemochonk_conv(s->qkv, y->ssm_conv, ring(f, st->conv), channels, f->n,
                                    s->mixed, f->stream));
        gdp_launch_delta_gated(f, y, layer, f->sq, st, 0, f->n);
    } else {
        LAUNCH(f, rf_nemochonk_conv(s->qkv, y->ssm_conv, ring(f, st->conv), channels, f->n,
                                    s->mixed, f->stream));
        if (!f->exact_batch && f->n > RF_BATCH_MAX && !f->o.llama_rounding &&
            f->o.trace == nullptr && s->delta_wy_scratch != nullptr) {
            LAUNCH(f, rf_nemochonk_delta_prefill_wy(
                          s->mixed, s->gates, s->gates + SSM_ALPHA, SSM_GATES, y->ssm_dt, y->ssm_a,
                          RF_NEMOCHONK_SSM_HEADS, f->n, ring(f, st->delta), s->delta_wy_scratch,
                          s->inner, f->stream));
        } else {
            LAUNCH(f, rf_nemochonk_delta(s->mixed, s->gates, s->gates + SSM_ALPHA, SSM_GATES,
                                         y->ssm_dt, y->ssm_a, RF_NEMOCHONK_SSM_HEADS, f->n,
                                         ring(f, st->delta), s->inner, f->stream));
        }
        LAUNCH(f, rf_nemochonk_gate_norm(s->inner, s->gate, y->ssm_norm, RF_NEMOCHONK_SSM_HEADS,
                                         RF_NEMOCHONK_SSM_VALUE, f->n, f->m->rms_eps, f->stream));
    }
    product(f, &y->o, s->inner, s->out);
}

/* Whether a pass's attention goes on the matrix instructions: as gemm_product. */
static bool flash_attention(const struct rf_nemochonk_forward *f)
{
    return !f->exact_batch && f->n > RF_BATCH_MAX && !f->o.llama_rounding;
}

static void launch_sparse_decode_attn(struct rf_nemochonk_forward *f,
                                      const struct rf_nemochonk_kv_view *kv, const float *q,
                                      const uint32_t *visible, uint32_t p0, uint32_t top_k,
                                      uint32_t tokens, float scale, float *out)
{
    struct scratch *s = &f->s;
    if (use_wmma_attn(f)) {
        for (uint32_t k0 = 0; k0 < tokens; k0 += RF_BATCH_MAX) {
            const uint32_t kn = tokens - k0 < RF_BATCH_MAX ? tokens - k0 : RF_BATCH_MAX;
            const struct rf_nemochonk_attention_wmma_args wa = {
                .q = q + (size_t)k0 * ATTENTION,
                .kv = *kv,
                .visible = visible + (size_t)k0 * top_k,
                .positions = p0 + k0,
                .top_k = top_k,
                .tokens = kn,
                .scale = scale,
                .scratch = s->scores,
                .out = out + (size_t)k0 * ATTENTION,
            };
            LAUNCH(f, rf_nemochonk_attention_wmma(&wa, f->stream));
        }
    } else {
        LAUNCH(f, rf_nemochonk_attention_sparse(q, (const uint16_t *)kv->k, (const uint16_t *)kv->v,
                                                visible, p0, top_k, RF_NEMOCHONK_HEADS,
                                                RF_NEMOCHONK_HEAD_DIM, tokens, scale, s->scores,
                                                out, f->stream));
    }
}

static bool mtp_try_reuse_dsa(struct rf_nemochonk_forward *f, float scale, int layer)
{
    if (layer != MTP_LAYER || !f->mtp_idx_reuse || !f->mtp_idx_valid || f->mtp_idx_depth == 0 ||
        f->o.trace != nullptr || f->o.llama_rounding) {
        return false;
    }
    struct scratch *s = &f->s;
    const struct sequence *q = f->sq;
    const struct rf_nemochonk_kv_view kv = make_kv_view(f, q, layer);
    const uint32_t depth = f->mtp_idx_depth;
    const uint32_t top_k = IDX_TOP_K + depth;
    const uint32_t base_pos = f->mtp_idx_base_pos;
    if (f->tree == nullptr) {
        if (f->n != 1 || q->kv == nullptr || base_pos + depth >= q->prefix_len + q->kv->cap) {
            return false;
        }
        uint32_t extra[RF_BATCH_MAX] = {0};
        for (uint32_t d = 0; d < depth; d++) {
            extra[d] = base_pos + 1U + d;
        }
        LAUNCH(f, hipMemcpyAsync(s->idx_visible, s->mtp_idx_base, IDX_TOP_K * sizeof(uint32_t),
                                 hipMemcpyDeviceToDevice, f->stream));
        LAUNCH(f, hipMemcpyAsync(s->idx_visible + IDX_TOP_K, extra, depth * sizeof(uint32_t),
                                 hipMemcpyHostToDevice, f->stream));
        launch_sparse_decode_attn(f, &kv, s->qkv, s->idx_visible, q->position + 1U, top_k, 1, scale,
                                  s->inner);
        return true;
    }
    /* Tree frontier: every node in this frontier has exact tree depth == `depth`. */
    const uint32_t first = f->tree->first;
    uint32_t extra[RF_BATCH_MAX * RF_BATCH_MAX] = {0};
    for (uint32_t r = 0; r < f->n; r++) {
        uint32_t chain[RF_BATCH_MAX] = {0};
        uint32_t cur = first + r;
        uint32_t k = 0;
        while (cur > 0 && k < RF_BATCH_MAX) {
            chain[k++] = cur;
            const int8_t par = f->tree->parent[cur];
            if (par < 0) {
                return false;
            }
            cur = (uint32_t)par;
        }
        if (k != depth) {
            return false;
        }
        for (uint32_t d = 0; d < depth; d++) {
            extra[r * depth + d] = base_pos + chain[depth - 1U - d];
        }
    }
    for (uint32_t r = 0; r < f->n; r++) {
        uint32_t *dst = s->idx_visible + (size_t)r * top_k;
        LAUNCH(f, hipMemcpyAsync(dst, s->mtp_idx_base, IDX_TOP_K * sizeof(uint32_t),
                                 hipMemcpyDeviceToDevice, f->stream));
        LAUNCH(f, hipMemcpyAsync(dst + IDX_TOP_K, extra + (size_t)r * depth,
                                 depth * sizeof(uint32_t), hipMemcpyHostToDevice, f->stream));
    }
    launch_sparse_decode_attn(f, &kv, s->qkv, s->idx_visible, q->position + 1U, top_k, f->n, scale,
                              s->inner);
    return true;
}

/* Sparse MQA attention (DSA, when position + n > IDX_TOP_K): scores cached indexer keys,
 * selects causal top-IDX_TOP_K positions, and runs sparse MQA attention in chunks of DSA_CHUNK. */
static void attention_sparse(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                             const float *x_in, const float *idx_w, float scale, int layer)
{
    if (mtp_try_reuse_dsa(f, scale, layer)) {
        return;
    }
    struct scratch *s = &f->s;
    const struct rf_nemochonk_kv_view kv = make_kv_view(f, f->sq, layer);
    const struct rf_nemochonk_idx_view iv = make_idx_view(f->sq, layer);
    const bool wmma = flash_attention(f);
    uint32_t sparse_from = 0;
    if (wmma && f->o.trace == nullptr && f->sq->position < IDX_TOP_K) {
        /* Positions < IDX_TOP_K attend to all prior positions: fast dense flash attention. */
        sparse_from = IDX_TOP_K - f->sq->position;
        if (sparse_from > f->n) {
            sparse_from = f->n;
        }
        LAUNCH(f, rf_nemochonk_attention_prefill_kv(s->qkv, &kv, nullptr, f->sq->position + 1, 0,
                                                    sparse_from, scale, s->inner, f->stream));
    }
    const uint32_t sparse_n = f->n - sparse_from;
    if (sparse_n == 0) {
        return;
    }
    float *idx_q_in = s->mixed;
    float *idx_q = idx_q_in + (size_t)sparse_n * HIDDEN;
    LAUNCH(f, rf_layer_norm(x_in + (size_t)sparse_from * HIDDEN, y->index_q_norm, y->index_q_bias,
                            sparse_n, HIDDEN, f->m->norm_eps, idx_q_in, nullptr, f->stream));
    const uint32_t saved_n = f->n;
    f->n = sparse_n;
    product(f, &y->index_q, idx_q_in, idx_q);
    f->n = saved_n;
    const float idx_scale = 1.0f / sqrtf((float)IDX_Q);
    const uint32_t chunk = wmma ? DSA_CHUNK : DSA_BATCH_CHUNK;
    for (uint32_t off = 0; off < sparse_n; off += chunk) {
        const uint32_t t0 = sparse_from + off;
        const uint32_t n = sparse_n - off < chunk ? sparse_n - off : chunk;
        const uint32_t p0 = f->sq->position + 1 + t0;
        const size_t stride = (size_t)p0 + n - 1;
        const struct rf_nemochonk_indexer_score_args is = {
            .q = idx_q + (size_t)off * IDX_Q,
            .keys = iv,
            .weights = idx_w + (size_t)t0 * IDX_HEADS,
            .positions = p0,
            .heads = IDX_HEADS,
            .dim = IDX_DIM,
            .tokens = n,
            .scale = idx_scale,
            .score_stride = stride,
            .scores = s->idx_scores,
            .prefill = wmma,
        };
        LAUNCH(f, rf_nemochonk_indexer_score_view(&is, f->stream));
        trace(f, "indexer_score", layer, s->idx_scores, stride, n);
        if (wmma) {
            LAUNCH(f, rf_nemochonk_indexer_select(s->idx_scores, p0, IDX_TOP_K, n, stride,
                                                  s->idx_visible, f->stream));
        } else {
            LAUNCH(f,
                   rf_nemochonk_indexer_select_fast(s->idx_scores, p0, IDX_TOP_K, n, stride,
                                                    s->idx_sel_scratch, s->idx_visible, f->stream));
        }
        trace(f, "indexer_top_k", layer, s->idx_visible, IDX_TOP_K, n);
        if (layer == MTP_LAYER && !wmma && off + n == sparse_n && f->o.trace == nullptr &&
            !f->o.llama_rounding && s->mtp_idx_base != nullptr && p0 + n - 1U > IDX_TOP_K) {
            LAUNCH(f, hipMemcpyAsync(s->mtp_idx_base, s->idx_visible + (size_t)(n - 1U) * IDX_TOP_K,
                                     IDX_TOP_K * sizeof(uint32_t), hipMemcpyDeviceToDevice,
                                     f->stream));
            f->mtp_idx_base_pos = f->sq->position + t0 + n - 1U;
            f->mtp_idx_valid = true;
        }
        if (wmma) {
            LAUNCH(f, rf_nemochonk_attention_prefill_kv(
                          s->qkv + (size_t)t0 * ATTENTION, &kv, s->idx_visible, p0, IDX_TOP_K, n,
                          scale, s->inner + (size_t)t0 * ATTENTION, f->stream));
        } else {
            launch_sparse_decode_attn(f, &kv, s->qkv + (size_t)t0 * ATTENTION, s->idx_visible, p0,
                                      IDX_TOP_K, n, scale, s->inner + (size_t)t0 * ATTENTION);
        }
    }
}

/* Computes each tree node's depth from root (node 0) and the max depth of this launch's slice. */
static uint32_t tree_depths(const struct rf_nemochonk_tree *tree, uint32_t tokens,
                            uint8_t depth[RF_BATCH_MAX])
{
    uint32_t max_depth = 0;
    uint32_t total = (uint32_t)tree->first + tokens;
    if (total > RF_BATCH_MAX) {
        total = RF_BATCH_MAX;
    }
    depth[0] = 0;
    for (uint32_t t = 1; t < total; t++) {
        const int8_t par = tree->parent[t];
        depth[t] = (par >= 0 && (uint32_t)par < t) ? (uint8_t)(depth[par] + 1U) : 0U;
        if (t >= tree->first && depth[t] > max_depth) {
            max_depth = depth[t];
        }
    }
    return max_depth;
}

/* Tree variant of DSA sparse MQA attention: masks non-ancestor tree nodes to -INFINITY in
 * indexer scores, then runs exact radix top-k selection and sparse attention. In the rare 7-token
 * crossing window where tree_base < IDX_TOP_K < tree_base + 1 + max_depth, runs dense tree
 * attention first and overwrites only the nodes whose ancestor chain exceeds IDX_TOP_K. */
static void attention_sparse_tree(struct rf_nemochonk_forward *f,
                                  const struct rf_nemochonk_layer *y, const float *idx_w,
                                  float scale, const uint8_t depth[RF_BATCH_MAX], int layer)
{
    if (mtp_try_reuse_dsa(f, scale, layer)) {
        return;
    }
    struct scratch *s = &f->s;
    const struct rf_nemochonk_kv_view kv = make_kv_view(f, f->sq, layer);
    const struct rf_nemochonk_idx_view iv = make_idx_view(f->sq, layer);
    float *idx_q_in = s->mixed;
    float *idx_q = idx_q_in + (size_t)f->n * HIDDEN;
    LAUNCH(f, rf_layer_norm(s->x, y->index_q_norm, y->index_q_bias, f->n, HIDDEN, f->m->norm_eps,
                            idx_q_in, nullptr, f->stream));
    product(f, &y->index_q, idx_q_in, idx_q);
    const float idx_scale = 1.0f / sqrtf((float)IDX_Q);
    const uint32_t tree_base = f->sq->position - f->tree->first;
    const uint32_t p_score = tree_base + 1U;
    const uint32_t p_sel = f->sq->position + 1U;
    const size_t stride = (size_t)f->sq->position + f->n;
    const struct rf_nemochonk_indexer_score_args is = {
        .q = idx_q,
        .keys = iv,
        .weights = idx_w,
        .tree = f->tree,
        .positions = p_score,
        .heads = IDX_HEADS,
        .dim = IDX_DIM,
        .tokens = f->n,
        .scale = idx_scale,
        .score_stride = stride,
        .scores = s->idx_scores,
    };
    LAUNCH(f, rf_nemochonk_indexer_score_view(&is, f->stream));
    if (tree_base >= IDX_TOP_K) {
        LAUNCH(f, rf_nemochonk_indexer_select_fast(s->idx_scores, p_sel, IDX_TOP_K, f->n, stride,
                                                   s->idx_sel_scratch, s->idx_visible, f->stream));
        launch_sparse_decode_attn(f, &kv, s->qkv, s->idx_visible, p_sel, IDX_TOP_K, f->n, scale,
                                  s->inner);
        return;
    }
    if (use_wmma_attn(f)) {
        const struct rf_nemochonk_attention_wmma_args wa = {
            .q = s->qkv,
            .kv = kv,
            .tree = f->tree,
            .positions = p_score,
            .tokens = f->n,
            .scale = scale,
            .scratch = s->scores,
            .out = s->inner,
        };
        LAUNCH(f, rf_nemochonk_attention_wmma(&wa, f->stream));
    } else {
        LAUNCH(f,
               rf_nemochonk_attention_tree(s->qkv, (const uint16_t *)kv.k, (const uint16_t *)kv.v,
                                           p_score, RF_NEMOCHONK_HEADS, RF_NEMOCHONK_HEAD_DIM, f->n,
                                           f->tree, scale, s->scores, s->inner, f->stream));
    }
    for (uint32_t tok = 0; tok < f->n; tok++) {
        const uint32_t node = (uint32_t)f->tree->first + tok;
        if (node >= RF_BATCH_MAX || tree_base + 1U + depth[node] <= IDX_TOP_K) {
            continue;
        }
        LAUNCH(f, rf_nemochonk_indexer_select_fast(s->idx_scores + (size_t)tok * stride,
                                                   p_sel + tok, IDX_TOP_K, 1, stride,
                                                   s->idx_sel_scratch, s->idx_visible, f->stream));
        launch_sparse_decode_attn(f, &kv, s->qkv + (size_t)tok * ATTENTION, s->idx_visible,
                                  p_sel + tok, IDX_TOP_K, 1, scale,
                                  s->inner + (size_t)tok * ATTENTION);
    }
}

/* Projects and stores only K, V, and normalized INT8/F16 indexer K for `f->n` tokens at
 * `q->position` (used for historical MTP catch-up / prefix tokens whose outputs are discarded). */
static void attention_store_kv_only(struct rf_nemochonk_forward *f,
                                    const struct rf_nemochonk_layer *y, const float *x_in,
                                    int layer)
{
    struct scratch *s = &f->s;
    const struct sequence *q = f->sq;
    if (q->position < q->prefix_len || q->kv == nullptr) {
        f->sq->ok = false;
        return;
    }
    const uint32_t dim = RF_NEMOCHONK_HEAD_DIM;
    const uint32_t slot = q->position - q->prefix_len;
    const struct kv_layer_ptrs *dst = kv_layer_of(q->kv, layer);
    float *k = s->qkv;
    float *v = k + dim;
    float *idx_k = k + (size_t)f->n * 2 * dim;
    const struct output outs[3] = {
        {&y->k, k, (size_t)2 * dim},
        {&y->v, v, (size_t)2 * dim},
        {&y->index_k, idx_k, IDX_DIM},
    };
    products(f, x_in, outs, 3);
    struct rf_nemochonk_kv_store_args kvs = {
        .k = k,
        .v = v,
        .idx_k = idx_k,
        .idx_norm = y->index_k_norm,
        .idx_bias = y->index_k_bias,
        .idx_i8_dst = dst->idx_k + (size_t)slot * IDX_DIM,
        .idx_scale_dst = dst->idx_k_scale + slot,
        .dim = dim,
        .idx_dim = IDX_DIM,
        .tokens = f->n,
        .norm_eps = f->m->norm_eps,
    };
    if (kv_is_q4(f)) {
        kvs.k_q4_dst = (uint8_t *)dst->k + (size_t)slot * RF_NEMOCHONK_KV_Q4_ROW_BYTES;
        kvs.v_q4_dst = (uint8_t *)dst->v + (size_t)slot * RF_NEMOCHONK_KV_Q4_ROW_BYTES;
    } else {
        kvs.k_dst = (uint16_t *)dst->k + (size_t)slot * dim;
        kvs.v_dst = (uint16_t *)dst->v + (size_t)slot * dim;
    }
    LAUNCH(f, rf_nemochonk_kv_store(&kvs, f->stream));
}

/* MQA attention over the positions so far: x_in into f->s.out. Always caches per-row INT8 indexer
 * keys; dense up to IDX_TOP_K positions, DSA sparse past IDX_TOP_K. */
static void attention_from(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                           const float *x_in, int layer)
{
    struct scratch *s = &f->s;
    const struct sequence *q = f->sq;
    if (q->position < q->prefix_len || q->kv == nullptr) {
        f->sq->ok = false;
        return;
    }
    const uint32_t dim = RF_NEMOCHONK_HEAD_DIM;
    const uint32_t slot = q->position - q->prefix_len;
    const struct kv_layer_ptrs *dst = kv_layer_of(q->kv, layer);
    uint8_t depth[RF_BATCH_MAX] = {0};
    uint32_t tree_base = q->position;
    bool sparse = q->position + f->n > IDX_TOP_K;
    if (f->tree != nullptr) {
        const uint32_t max_depth = tree_depths(f->tree, f->n, depth);
        tree_base = q->position - f->tree->first;
        sparse = tree_base + 1U + max_depth > IDX_TOP_K;
    }
    float *k = s->qkv + (size_t)f->n * ATTENTION;
    float *v = k + dim;
    float *idx_k = k + (size_t)f->n * 2 * dim;
    float *idx_w = idx_k + (size_t)f->n * IDX_DIM;
    const struct output outs[5] = {
        {&y->q, s->qkv, ATTENTION},         {&y->k, k, (size_t)2 * dim},
        {&y->v, v, (size_t)2 * dim},        {&y->index_k, idx_k, IDX_DIM},
        {&y->index_proj, idx_w, IDX_HEADS},
    };
    products(f, x_in, outs, sparse ? 5 : 4);
    struct rf_nemochonk_kv_store_args kvs = {
        .k = k,
        .v = v,
        .idx_k = idx_k,
        .idx_norm = y->index_k_norm,
        .idx_bias = y->index_k_bias,
        .idx_i8_dst = dst->idx_k + (size_t)slot * IDX_DIM,
        .idx_scale_dst = dst->idx_k_scale + slot,
        .dim = dim,
        .idx_dim = IDX_DIM,
        .tokens = f->n,
        .norm_eps = f->m->norm_eps,
    };
    if (kv_is_q4(f)) {
        kvs.k_q4_dst = (uint8_t *)dst->k + (size_t)slot * RF_NEMOCHONK_KV_Q4_ROW_BYTES;
        kvs.v_q4_dst = (uint8_t *)dst->v + (size_t)slot * RF_NEMOCHONK_KV_Q4_ROW_BYTES;
    } else {
        kvs.k_dst = (uint16_t *)dst->k + (size_t)slot * dim;
        kvs.v_dst = (uint16_t *)dst->v + (size_t)slot * dim;
    }
    LAUNCH(f, rf_nemochonk_kv_store(&kvs, f->stream));
    const float scale = 1.0f / sqrtf((float)dim);
    const struct rf_nemochonk_kv_view kv = make_kv_view(f, q, layer);
    if (f->tree != nullptr) {
        if (sparse) {
            attention_sparse_tree(f, y, idx_w, scale, depth, layer);
        } else if (use_wmma_attn(f)) {
            const struct rf_nemochonk_attention_wmma_args wa = {
                .q = s->qkv,
                .kv = kv,
                .tree = f->tree,
                .positions = tree_base + 1U,
                .tokens = f->n,
                .scale = scale,
                .scratch = s->scores,
                .out = s->inner,
            };
            LAUNCH(f, rf_nemochonk_attention_wmma(&wa, f->stream));
        } else {
            LAUNCH(f, rf_nemochonk_attention_tree(s->qkv, (const uint16_t *)kv.k,
                                                  (const uint16_t *)kv.v, tree_base + 1U,
                                                  RF_NEMOCHONK_HEADS, dim, f->n, f->tree, scale,
                                                  s->scores, s->inner, f->stream));
        }
    } else if (sparse) {
        attention_sparse(f, y, x_in, idx_w, scale, layer);
    } else if (flash_attention(f)) {
        LAUNCH(f, rf_nemochonk_attention_prefill_kv(s->qkv, &kv, nullptr, q->position + 1, 0, f->n,
                                                    scale, s->inner, f->stream));
    } else if (use_wmma_attn(f)) {
        for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
            const uint32_t n = f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
            const struct rf_nemochonk_attention_wmma_args wa = {
                .q = s->qkv + (size_t)t0 * ATTENTION,
                .kv = kv,
                .positions = q->position + 1 + t0,
                .tokens = n,
                .scale = scale,
                .scratch = s->scores,
                .out = s->inner + (size_t)t0 * ATTENTION,
            };
            LAUNCH(f, rf_nemochonk_attention_wmma(&wa, f->stream));
        }
    } else {
        for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
            const uint32_t n = f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
            LAUNCH(f, rf_nemochonk_attention(
                          s->qkv + (size_t)t0 * ATTENTION, (const uint16_t *)kv.k,
                          (const uint16_t *)kv.v, q->position + 1 + t0, RF_NEMOCHONK_HEADS, dim, n,
                          scale, s->scores, s->inner + (size_t)t0 * ATTENTION, f->stream));
        }
    }
    trace(f, "kqv_out", layer, s->inner, ATTENTION, f->n);
    product(f, &y->o, s->inner, s->out);
}

static void attention(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y, int layer)
{
    attention_from(f, y, f->s.x, layer);
}

/* Whether a pass's experts go on the matrix instructions: as gemm_product. */
static bool gemm_experts(const struct rf_nemochonk_forward *f)
{
    return !f->exact_batch && f->n > RF_BATCH_MAX && !f->o.llama_rounding;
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
    if (f->o.trace == nullptr) {
        /* Fused path: up_exps + clamped ReLU^2 -> f16 directly into s->x16, then down_exps. */
        for (uint32_t t0 = 0; t0 < f->n; t0 += most) {
            const uint32_t n = f->n - t0 < most ? f->n - t0 : most;
            sort_chunk(f, t0, n);
            LAUNCH(f, rf_to_f16(s->latent + (size_t)t0 * latent, latent, n, latent, s->lat16,
                                latent, f->stream));
            LAUNCH(f, rf_moe_gemm_mxfp4_relu2_f16(y->up_exps.data, up_stride, ff, latent, s->sorted,
                                                  n * USED, USED, s->lat16, RF_NEMOCHONK_RELU_CLAMP,
                                                  s->x16, f->stream));
            if (y->down_exps_paired) {
                LAUNCH(f,
                       rf_moe_gemm_mxfp4_paired(y->down_exps.data, down_stride, latent, ff,
                                                s->sorted, n * USED, s->x16, s->picked, f->stream));
            } else {
                LAUNCH(f, rf_moe_gemm_mxfp4(y->down_exps.data, down_stride, latent, ff, s->sorted,
                                            n * USED, 1, s->x16, s->picked, f->stream));
            }
            LAUNCH(f, rf_moe_weighted_sum(s->picked, s->weights + (size_t)t0 * USED, USED, latent,
                                          n, s->routed + (size_t)t0 * latent, f->stream));
        }
        return;
    }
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
        if (y->down_exps_paired) {
            LAUNCH(f, rf_moe_gemm_mxfp4_paired(y->down_exps.data, down_stride, latent, ff,
                                               s->sorted, n * USED, s->x16, s->picked, f->stream));
        } else {
            LAUNCH(f, rf_moe_gemm_mxfp4(y->down_exps.data, down_stride, latent, ff, s->sorted,
                                        n * USED, 1, s->x16, s->picked, f->stream));
        }
        LAUNCH(f, rf_moe_weighted_sum(s->picked, s->weights + (size_t)t0 * USED, USED, latent, n,
                                      s->routed + (size_t)t0 * latent, f->stream));
    }
    trace(f, "ffn_moe_out", layer, s->routed, latent, f->n);
}

/* Groups the picks of the n tokens from t0 (up to GROUP_TOKENS) by expert, into s->groups. */
static void group_chunk(struct rf_nemochonk_forward *f, uint32_t t0, uint32_t n, uint32_t used)
{
    LAUNCH(f, rf_moe_group(f->s.ids + (size_t)t0 * used, n * used, f->s.groups, f->stream));
}

/*
 * The experts of a batch (2 to RF_BATCH_MAX tokens), each expert's rows read once for all the
 * picks of it: consecutive tokens share experts (4 tokens of code pick 28.5 distinct of their
 * 40 a layer, notes/2026-12-18-nemochonk-batch-experts.md). The picks grouped GROUP_TOKENS
 * tokens at a time; up, relu^2, down, then the weighted sum, each value as experts() gets it
 * for a token alone.
 */
/* Operating point for routed up_exps RaBitQ pre-ReLU^2 screening: ~0.0046 mean KL across 64
 * real tokens while cutting up_exps memory traffic ~1.5x (bit-identical across T = 1..8). */
static const float up_screen_z1 = 1.2f;
static const float up_screen_z2 = 1.2f;
static const float up_screen_tau = 0.25f;

static bool experts_use_wide(const struct rf_nemochonk_forward *f,
                             const struct rf_nemochonk_layer *y, uint32_t used)
{
    return !gemm_experts(f) && f->n > 1 && f->n <= RF_NEMOCHONK_BATCH_MAX &&
           f->n * used <= RF_NEMOCHONK_MOE_MAX_PICKS && f->o.trace == nullptr && f->o.up_screen &&
           !f->o.llama_rounding && y->up_screen.first != nullptr &&
           f->s.up_screen_scratch != nullptr && y->down_exps_paired;
}

static void experts_grouped_wide(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                                 uint32_t used, bool grouped_already)
{
    struct scratch *s = &f->s;
    const uint32_t latent = RF_NEMOCHONK_LATENT;
    const uint32_t ff = RF_NEMOCHONK_EXPERT_FF;
    const size_t up_expert_stride = (size_t)ff * rf_qtype_row_bytes(RF_MXFP4, latent);
    const size_t down_expert_stride = (size_t)latent * rf_qtype_row_bytes(RF_MXFP4, ff);
    const float *in = product_input(f, RF_MXFP4, latent, s->latent, f->n);
    if (!grouped_already) {
        LAUNCH(f, rf_nemochonk_moe_group(s->ids, f->n * used, s->wide_groups, f->stream));
    }
    const struct rf_nemochonk_up_screen_args args = {
        .raw = y->up_exps.data,
        .expert_stride = up_expert_stride,
        .screen = &y->up_screen,
        .x = in,
        .tokens = f->n,
        .n_used = used,
        .z1 = up_screen_z1,
        .z2 = up_screen_z2,
        .tau = up_screen_tau,
        .relu_limit = RF_NEMOCHONK_RELU_CLAMP,
        .scratch = s->up_screen_scratch,
        .y = s->ff,
    };
    LAUNCH(f, rf_nemochonk_moe_up_screened_wide(&args, s->wide_groups, f->stream));
    LAUNCH(f, rf_nemochonk_moe_down_paired_wide(y->down_exps.data, down_expert_stride, latent, ff,
                                                s->wide_groups, f->n * used, s->ff, s->picked,
                                                f->stream));
    LAUNCH(f,
           rf_nemochonk_moe_weighted_sum_norm(s->picked, s->weights, y->routed_norm, used, latent,
                                              f->n, f->m->rms_eps, s->routed, f->stream));
}

static void experts_grouped_down(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                                 uint32_t used, uint32_t gtok, const float *in)
{
    struct scratch *s = &f->s;
    const uint32_t latent = RF_NEMOCHONK_LATENT;
    const uint32_t ff = RF_NEMOCHONK_EXPERT_FF;
    const uint32_t up_rows = used * ff;
    const size_t down_expert_stride = (size_t)latent * rf_qtype_row_bytes(RF_MXFP4, ff);
    if (y->down_exps_paired && f->n <= RF_NEMOCHONK_BATCH_MAX &&
        f->n * used <= RF_NEMOCHONK_MOE_MAX_PICKS) {
        LAUNCH(f, rf_nemochonk_moe_group(s->ids, f->n * used, s->wide_groups, f->stream));
        LAUNCH(f, rf_nemochonk_moe_down_paired_wide(y->down_exps.data, down_expert_stride, latent,
                                                    ff, s->wide_groups, f->n * used, in, s->picked,
                                                    f->stream));
        return;
    }
    for (uint32_t t0 = 0; t0 < f->n; t0 += gtok) {
        const uint32_t n = f->n - t0 < gtok ? f->n - t0 : gtok;
        if (f->n > gtok) {
            group_chunk(f, t0, n, used);
        }
        if (y->down_exps_paired) {
            LAUNCH(f, rf_nemochonk_moe_down_paired_grouped(
                          y->down_exps.data, down_expert_stride, latent, ff, s->groups, n * used,
                          in + (size_t)t0 * up_rows, s->picked + (size_t)t0 * used * latent,
                          f->stream));
        } else {
            LAUNCH(f, rf_moe_matvec_mxfp4_grouped(y->down_exps.data, down_expert_stride, latent, ff,
                                                  s->groups, n * used, 1, in + (size_t)t0 * up_rows,
                                                  ff, s->picked + (size_t)t0 * used * latent,
                                                  f->stream));
        }
    }
}

static bool experts_grouped(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                            int layer, uint32_t used, bool grouped_already)
{
    struct scratch *s = &f->s;
    const uint32_t latent = RF_NEMOCHONK_LATENT;
    const uint32_t ff = RF_NEMOCHONK_EXPERT_FF;
    const uint32_t up_rows = used * ff;
    const uint32_t gtok = RF_MOE_MAX_PICKS / used;
    const size_t up_expert_stride = (size_t)ff * rf_qtype_row_bytes(RF_MXFP4, latent);
    const float *in = product_input(f, RF_MXFP4, latent, s->latent, f->n);
    const bool fused_relu2 = f->o.trace == nullptr;
    const bool screen_up = fused_relu2 && f->o.up_screen && !f->o.llama_rounding &&
                           y->up_screen.first != nullptr && s->up_screen_scratch != nullptr;
    if (screen_up && y->down_exps_paired && f->n <= RF_NEMOCHONK_BATCH_MAX &&
        f->n * used <= RF_NEMOCHONK_MOE_MAX_PICKS) {
        experts_grouped_wide(f, y, used, grouped_already);
        return true;
    }
    for (uint32_t t0 = 0; t0 < f->n; t0 += gtok) {
        const uint32_t n = f->n - t0 < gtok ? f->n - t0 : gtok;
        group_chunk(f, t0, n, used);
        if (screen_up) {
            const struct rf_nemochonk_up_screen_args args = {
                .raw = y->up_exps.data,
                .expert_stride = up_expert_stride,
                .screen = &y->up_screen,
                .x = in + (size_t)t0 * latent,
                .tokens = n,
                .n_used = used,
                .z1 = up_screen_z1,
                .z2 = up_screen_z2,
                .tau = up_screen_tau,
                .relu_limit = RF_NEMOCHONK_RELU_CLAMP,
                .scratch = s->up_screen_scratch,
                .y = s->ff + (size_t)t0 * up_rows,
            };
            LAUNCH(f, rf_nemochonk_moe_up_screened_grouped(&args, s->groups, f->stream));
        } else if (fused_relu2) {
            LAUNCH(f, rf_moe_matvec_mxfp4_grouped_relu2(
                          y->up_exps.data, up_expert_stride, ff, latent, s->groups, n * used, used,
                          in + (size_t)t0 * latent, latent, RF_NEMOCHONK_RELU_CLAMP,
                          s->ff + (size_t)t0 * up_rows, f->stream));
        } else {
            LAUNCH(f,
                   rf_moe_matvec_mxfp4_grouped(y->up_exps.data, up_expert_stride, ff, latent,
                                               s->groups, n * used, used, in + (size_t)t0 * latent,
                                               latent, s->ff + (size_t)t0 * up_rows, f->stream));
        }
    }
    if (!fused_relu2) {
        trace(f, "ffn_moe_up", layer, s->ff, up_rows, f->n);
        LAUNCH(f, rf_nemochonk_relu2(s->ff, up_rows * f->n, RF_NEMOCHONK_RELU_CLAMP, f->stream));
        trace(f, "ffn_moe_relu_sqr", layer, s->ff, up_rows, f->n);
    }
    in = product_input(f, RF_MXFP4, up_rows, s->ff, f->n);
    experts_grouped_down(f, y, used, gtok, in);
    if (f->o.trace == nullptr) {
        LAUNCH(f, rf_nemochonk_moe_weighted_sum_norm(s->picked, s->weights, y->routed_norm, used,
                                                     latent, f->n, f->m->rms_eps, s->routed,
                                                     f->stream));
        return true;
    }
    LAUNCH(f, rf_moe_weighted_sum(s->picked, s->weights, used, latent, f->n, s->routed, f->stream));
    trace(f, "ffn_moe_out", layer, s->routed, latent, f->n);
    return false;
}

/* The routed experts of the pass's tokens, a token at a time: up of s->latent into s->ff,
 * relu^2, and down with the router's weighted sum into s->routed. Returns true when y->routed_norm
 * was already fused into s->routed. */
static bool experts(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y, int layer,
                    uint32_t used, bool grouped_already)
{
    if (gemm_experts(f)) {
        experts_gemm(f, y, layer);
        return false;
    }
    if (f->n > 1 && (f->n <= RF_BATCH_MAX || f->exact_batch)) {
        return experts_grouped(f, y, layer, used, grouped_already);
    }
    struct scratch *s = &f->s;
    const uint32_t latent = RF_NEMOCHONK_LATENT;
    const uint32_t ff = RF_NEMOCHONK_EXPERT_FF;
    const uint32_t up_rows = used * ff;
    const size_t up_stride = (size_t)ff * rf_qtype_row_bytes(RF_MXFP4, latent);
    const size_t down_stride = (size_t)latent * rf_qtype_row_bytes(RF_MXFP4, ff);
    const float *in = product_input(f, RF_MXFP4, latent, s->latent, f->n);
    const bool fused_relu2 = f->o.trace == nullptr;
    const bool screen_up = fused_relu2 && f->o.up_screen && !f->o.llama_rounding &&
                           y->up_screen.first != nullptr && s->up_screen_scratch != nullptr;
    for (uint32_t t = 0; t < f->n; t++) {
        if (screen_up) {
            const struct rf_nemochonk_up_screen_args args = {
                .raw = y->up_exps.data,
                .expert_stride = up_stride,
                .screen = &y->up_screen,
                .x = in + (size_t)t * latent,
                .tokens = 1,
                .n_used = used,
                .z1 = up_screen_z1,
                .z2 = up_screen_z2,
                .tau = up_screen_tau,
                .relu_limit = RF_NEMOCHONK_RELU_CLAMP,
                .scratch = s->up_screen_scratch,
                .y = s->ff + (size_t)t * up_rows,
            };
            LAUNCH(f, rf_nemochonk_moe_up_screened(&args, s->ids + (size_t)t * used, f->stream));
        } else if (fused_relu2) {
            LAUNCH(f, rf_moe_matvec_mxfp4_relu2(y->up_exps.data, up_stride, ff, latent,
                                                s->ids + (size_t)t * used, used,
                                                in + (size_t)t * latent, 0, RF_NEMOCHONK_RELU_CLAMP,
                                                s->ff + (size_t)t * up_rows, f->stream));
        } else {
            LAUNCH(f, rf_moe_matvec_mxfp4(y->up_exps.data, up_stride, ff, latent,
                                          s->ids + (size_t)t * used, used, in + (size_t)t * latent,
                                          0, s->ff + (size_t)t * up_rows, f->stream));
        }
    }
    if (!fused_relu2) {
        trace(f, "ffn_moe_up", layer, s->ff, up_rows, f->n);
        LAUNCH(f, rf_nemochonk_relu2(s->ff, up_rows * f->n, RF_NEMOCHONK_RELU_CLAMP, f->stream));
        trace(f, "ffn_moe_relu_sqr", layer, s->ff, up_rows, f->n);
    }
    in = product_input(f, RF_MXFP4, up_rows, s->ff, f->n);
    if (y->down_exps_paired) {
        for (uint32_t t = 0; t < f->n; t++) {
            LAUNCH(f, rf_nemochonk_moe_down_paired(y->down_exps.data, down_stride, latent, ff,
                                                   s->ids + (size_t)t * used, used,
                                                   in + (size_t)t * up_rows, s->picked, f->stream));
            if (f->o.trace == nullptr) {
                LAUNCH(f, rf_nemochonk_moe_weighted_sum_norm(
                              s->picked, s->weights + (size_t)t * used, y->routed_norm, used,
                              latent, 1, f->m->rms_eps, s->routed + (size_t)t * latent, f->stream));
            } else {
                LAUNCH(f,
                       rf_moe_weighted_sum(s->picked, s->weights + (size_t)t * used, used, latent,
                                           1, s->routed + (size_t)t * latent, f->stream));
            }
        }
        if (f->o.trace == nullptr) {
            return true;
        }
    } else {
        for (uint32_t t = 0; t < f->n; t++) {
            LAUNCH(f, rf_moe_matvec_sum_mxfp4(
                          y->down_exps.data, down_stride, latent, ff, s->ids + (size_t)t * used,
                          s->weights + (size_t)t * used, used, in + (size_t)t * up_rows,
                          s->routed + (size_t)t * latent, f->stream));
        }
    }
    trace(f, "ffn_moe_out", layer, s->routed, latent, f->n);
    return false;
}

/* Fused Q8_0 / Q4_K up + clamped ReLU^2 when not on GEMM; product + relu2 otherwise. */
static void up_relu2(struct rf_nemochonk_forward *f, const struct rf_weight *w, const float *x,
                     float *y)
{
    if (gemm_product(f, w) || (w->type != RF_Q8_0 && w->type != RF_Q4_K)) {
        product(f, w, x, y);
        LAUNCH(f, rf_nemochonk_relu2(y, w->rows * f->n, RF_NEMOCHONK_RELU_CLAMP, f->stream));
        return;
    }
    const float *in = product_input(f, w->type, w->k, x, f->n);
    for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
        const uint32_t tile = f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
        if (w->type == RF_Q4_K) {
            LAUNCH(f, rf_nemochonk_q4_k_relu2(w->data, w->rows, w->k, in + (size_t)t0 * w->k, w->k,
                                              RF_NEMOCHONK_RELU_CLAMP, y + (size_t)t0 * w->rows,
                                              w->rows, tile, f->stream));
        } else {
            LAUNCH(f, rf_nemochonk_q8_0_relu2(w->data, w->rows, w->k, in + (size_t)t0 * w->k, w->k,
                                              RF_NEMOCHONK_RELU_CLAMP, y + (size_t)t0 * w->rows,
                                              w->rows, tile, f->stream));
        }
    }
}

/* The router's logits: uses exact BF16 copy when available (WMMA on prefill, half-bandwidth
 * matvec on decode/batch), falling back to F32 otherwise. */
static void router_logits(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y)
{
    struct scratch *s = &f->s;
    const uint32_t n = f->n;
    if (y->router_bf16 == nullptr) {
        product(f, &y->router, s->shortcut, s->router);
        return;
    }
    if (!f->exact_batch && n > RF_BATCH_MAX && !f->o.llama_rounding) {
        LAUNCH(f, rf_to_f16(s->shortcut, HIDDEN, n, HIDDEN, s->x16, HIDDEN, f->stream));
        const struct rf_q4_k_segment seg = {.weights = (const uint8_t *)y->router_bf16,
                                            .x16 = s->x16,
                                            .y = s->router,
                                            .rows = RF_NEMOCHONK_EXPERTS,
                                            .y_stride = RF_NEMOCHONK_EXPERTS};
        LAUNCH(f, rf_gemm_bf16(&seg, HIDDEN, n, 1, nullptr, f->stream));
        return;
    }
    for (uint32_t t0 = 0; t0 < n; t0 += RF_BATCH_MAX) {
        const uint32_t tile = n - t0 < RF_BATCH_MAX ? n - t0 : RF_BATCH_MAX;
        LAUNCH(f, rf_matvec_bf16_tokens(y->router_bf16, RF_NEMOCHONK_EXPERTS, HIDDEN,
                                        s->shortcut + (size_t)t0 * HIDDEN, HIDDEN,
                                        s->router + (size_t)t0 * RF_NEMOCHONK_EXPERTS,
                                        RF_NEMOCHONK_EXPERTS, tile, f->stream));
    }
}

/* The latent MoE: experts on shortcut, the shared expert on x. When `hc_ffn` is non-null, writes
 * directly into f->s.streams (fusing down + latent_up + add + hc_write on non-GEMM passes);
 * otherwise writes into f->s.out (for MTP). */
static void moe_tail_col(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                         const struct rf_nemochonk_hc *hc_ffn)
{
    const struct scratch *s = &f->s;
    for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
        const uint32_t tile = f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
        struct rf_nemochonk_col_moe_tail_args args = {
            .down = &y->down_col,
            .shared_x = s->ff + (size_t)t0 * RF_NEMOCHONK_EXPERT_FF,
            .latent_w = y->latent_up.data,
            .routed_x = s->routed + (size_t)t0 * RF_NEMOCHONK_LATENT,
            .latent_k = RF_NEMOCHONK_LATENT,
            .tokens = tile,
            .scratch = s->col_partial,
        };
        if (hc_ffn != nullptr) {
            args.streams = s->streams + (size_t)t0 * WIDE;
            args.hc_mix = hc_ffn->mix;
            args.hc_write = hc_ffn->write;
        } else {
            args.out = s->out + (size_t)t0 * HIDDEN;
        }
        LAUNCH(f, rf_nemochonk_col_gemv_moe_tail(&args, f->stream));
    }
}

static void moe_tail_col_q4k(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                             const struct rf_nemochonk_hc *hc_ffn)
{
    const struct scratch *s = &f->s;
    for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
        const uint32_t tile = f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
        struct rf_nemochonk_col_q4k_moe_tail_args args = {
            .down = &y->down_col4k,
            .shared_x = s->ff + (size_t)t0 * RF_NEMOCHONK_EXPERT_FF,
            .latent_w = y->latent_up.data,
            .routed_x = s->routed + (size_t)t0 * RF_NEMOCHONK_LATENT,
            .latent_k = RF_NEMOCHONK_LATENT,
            .tokens = tile,
            .scratch = s->col_partial,
        };
        if (hc_ffn != nullptr) {
            args.streams = s->streams + (size_t)t0 * WIDE;
            args.hc_mix = hc_ffn->mix;
            args.hc_write = hc_ffn->write;
        } else {
            args.out = s->out + (size_t)t0 * HIDDEN;
        }
        LAUNCH(f, rf_nemochonk_col_gemv_q4k_moe_tail(&args, f->stream));
    }
}

static void moe_tail(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                     const struct rf_nemochonk_hc *hc_ffn)
{
    struct scratch *s = &f->s;
    const uint32_t n = f->n;
    const bool col_ok = n <= RF_BATCH_MAX || (f->exact_batch && n <= RF_NEMOCHONK_BATCH_MAX);
    if (y->down_col.qs != nullptr && y->latent_up.type == RF_Q8_0 && !f->o.llama_rounding &&
        !gemm_product(f, &y->down) && col_ok) {
        moe_tail_col(f, y, hc_ffn);
        return;
    }
    if (y->down_col4k.qs != nullptr && y->latent_up.type == RF_Q8_0 && !f->o.llama_rounding &&
        !gemm_product(f, &y->down) && col_ok) {
        moe_tail_col_q4k(f, y, hc_ffn);
        return;
    }
    const bool tail_q8 = y->down.type == RF_Q8_0 && y->latent_up.type == RF_Q8_0;
    const bool tail_q4 =
        y->down.type == RF_Q4_K && y->latent_up.type == RF_Q8_0 && !f->o.llama_rounding;
    if (gemm_product(f, &y->down) || (!tail_q8 && !tail_q4)) {
        product(f, &y->down, s->ff, s->extra);
        product(f, &y->latent_up, s->routed, s->out);
        LAUNCH(f, rf_add(s->extra, s->out, HIDDEN * n, s->out, f->stream));
        if (hc_ffn != nullptr) {
            write_streams(f, hc_ffn, s->out);
        }
        return;
    }
    const float *shared_in = s->ff;
    const float *routed_in = s->routed;
    if (f->o.llama_rounding) {
        const size_t sh_n = (size_t)n * RF_NEMOCHONK_EXPERT_FF;
        const size_t rt_n = (size_t)n * RF_NEMOCHONK_LATENT;
        LAUNCH(f, rf_round_input(RF_Q8_0, s->ff, (uint32_t)sh_n, s->rounded, f->stream));
        LAUNCH(f, rf_round_input(RF_Q8_0, s->routed, (uint32_t)rt_n, s->rounded + sh_n, f->stream));
        shared_in = s->rounded;
        routed_in = s->rounded + sh_n;
    }
    const uint16_t *hc_mix = hc_ffn != nullptr ? hc_ffn->mix : nullptr;
    const float *hc_write = hc_ffn != nullptr ? hc_ffn->write : nullptr;
    for (uint32_t t0 = 0; t0 < n; t0 += RF_BATCH_MAX) {
        const uint32_t tile = n - t0 < RF_BATCH_MAX ? n - t0 : RF_BATCH_MAX;
        struct rf_nemochonk_moe_tail_args tail = {
            .down_w = y->down.data,
            .shared_x = shared_in + (size_t)t0 * RF_NEMOCHONK_EXPERT_FF,
            .down_k = RF_NEMOCHONK_EXPERT_FF,
            .latent_w = y->latent_up.data,
            .routed_x = routed_in + (size_t)t0 * RF_NEMOCHONK_LATENT,
            .latent_k = RF_NEMOCHONK_LATENT,
            .rows = HIDDEN,
            .tokens = tile,
            .hc_mix = hc_mix,
            .hc_write = hc_write,
        };
        if (hc_ffn != nullptr) {
            tail.streams = s->streams + (size_t)t0 * WIDE;
        } else {
            tail.out = s->out + (size_t)t0 * HIDDEN;
        }
        if (tail_q4) {
            LAUNCH(f, rf_nemochonk_moe_tail_q4_k(&tail, f->stream));
        } else {
            LAUNCH(f, rf_nemochonk_moe_tail(&tail, f->stream));
        }
    }
}

static void moe(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y, int layer,
                const struct rf_nemochonk_hc *hc_ffn)
{
    struct scratch *s = &f->s;
    const struct rf_nemochonk_model *m = f->m;
    const uint32_t n = f->n;
    const bool wide_grp = experts_use_wide(f, y, USED);
    const bool fused_router_lat = y->router_bf16 != nullptr && y->latent_down.type == RF_Q8_0 &&
                                  !f->o.llama_rounding && !gemm_product(f, &y->latent_down) &&
                                  n <= RF_NEMOCHONK_BATCH_MAX;
    if (fused_router_lat) {
        const struct rf_nemochonk_router_latent_q8_args rla = {
            .router_bf16 = y->router_bf16,
            .router_y = s->router,
            .router_y_stride = RF_NEMOCHONK_EXPERTS,
            .router_rows = RF_NEMOCHONK_EXPERTS,
            .latent_q8_0 = y->latent_down.data,
            .latent_y = s->latent,
            .latent_y_stride = RF_NEMOCHONK_LATENT,
            .latent_rows = RF_NEMOCHONK_LATENT,
            .x = s->shortcut,
            .x_stride = HIDDEN,
            .k = HIDDEN,
            .tokens = n,
        };
        LAUNCH(f, rf_nemochonk_router_latent_q8_0(&rla, f->stream));
    } else {
        router_logits(f, y);
    }
    if (wide_grp) {
        LAUNCH(f, rf_nemochonk_route_group(s->router, y->router_bias, RF_NEMOCHONK_EXPERTS, USED,
                                           m->bias_on_logits, n, m->expert_scale, s->probs, s->ids,
                                           s->weights, s->wide_groups, f->stream));
    } else {
        LAUNCH(f, rf_nemochonk_route(s->router, y->router_bias, RF_NEMOCHONK_EXPERTS, USED,
                                     m->bias_on_logits, n, m->expert_scale, s->probs, s->ids,
                                     s->weights, f->stream));
    }
    trace(f, "ffn_moe_probs", layer, s->probs, RF_NEMOCHONK_EXPERTS, n);
    trace(f, "ffn_moe_topk", layer, s->ids, USED, n);
    trace(f, "ffn_moe_weights_scaled", layer, s->weights, USED, n);

    if (!fused_router_lat) {
        product(f, &y->latent_down, s->shortcut, s->latent);
    }
    if (!experts(f, y, layer, USED, wide_grp)) {
        LAUNCH(f, rf_rms_norm(s->routed, y->routed_norm, n, RF_NEMOCHONK_LATENT, m->rms_eps,
                              s->routed, f->stream));
    }

    up_relu2(f, &y->up, s->x, s->ff);
    moe_tail(f, y, hc_ffn);
}

static void dense_ffn(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y)
{
    struct scratch *s = &f->s;
    up_relu2(f, &y->up, s->x, s->ff);
    const bool col_ok = f->n <= RF_BATCH_MAX || (f->exact_batch && f->n <= RF_NEMOCHONK_BATCH_MAX);
    if (y->down_col.qs != nullptr && !f->o.llama_rounding && !gemm_product(f, &y->down) && col_ok) {
        for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
            const uint32_t tile = f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
            LAUNCH(f, rf_nemochonk_col_gemv_q8(&y->down_col, s->ff + (size_t)t0 * y->down.k, tile,
                                               s->col_partial, s->streams + (size_t)t0 * WIDE,
                                               y->hc_ffn.mix, y->hc_ffn.write, nullptr, f->stream));
        }
        return;
    }
    if (y->down_col4k.qs != nullptr && !f->o.llama_rounding && !gemm_product(f, &y->down) &&
        col_ok) {
        for (uint32_t t0 = 0; t0 < f->n; t0 += RF_BATCH_MAX) {
            const uint32_t tile = f->n - t0 < RF_BATCH_MAX ? f->n - t0 : RF_BATCH_MAX;
            LAUNCH(f,
                   rf_nemochonk_col_gemv_q4k(&y->down_col4k, s->ff + (size_t)t0 * y->down.k, tile,
                                             s->col_partial, s->streams + (size_t)t0 * WIDE,
                                             y->hc_ffn.mix, y->hc_ffn.write, nullptr, f->stream));
        }
        return;
    }
    product(f, &y->down, s->ff, s->out);
    write_streams(f, &y->hc_ffn, s->out);
}

static void dflash_capture(struct rf_nemochonk_forward *f, uint32_t finished_layer,
                           const float *src)
{
    const struct rf_nemochonk_dflash *d = f->m->dflash;
    const size_t row = (size_t)HIDDEN * sizeof(float);
    for (uint32_t k = 0; k < DF_TARGETS; k++) {
        if (d->targets[k] == finished_layer) {
            LAUNCH(f, hipMemcpy2DAsync(f->s.df.features + (size_t)k * HIDDEN, DF_TARGETS * row, src,
                                       row, row, f->n, hipMemcpyDeviceToDevice, f->stream));
        }
    }
}

static void block(struct rf_nemochonk_forward *f, int layer)
{
    const struct rf_nemochonk_layer *y = &f->m->layers[layer];
    struct layer_state *st = &f->sq->layers[layer];
    struct scratch *s = &f->s;
    /* the MoE's router and latent read the streams before the mixer's write */
    const struct rf_nemochonk_read reads[] = {
        {.weights = y->hc_attn.read, .norm = y->attn_norm, .y = s->x},
        {.weights = y->hc_moe_read, .norm = y->pre_exp_norm, .y = s->shortcut},
    };
    const uint32_t n_reads = y->ffn == RF_NEMOCHONK_FFN_MOE ? 2U : 1U;
    const bool prep_q3 = gdp_uses_q3a(f, y);
    if (prep_q3) {
        LAUNCH(f, rf_nemochonk_hc_read_norm_q3a(s->streams, HIDDEN, f->n, f->m->rms_eps, reads,
                                                n_reads, s->q3a_scratch, f->stream));
    } else {
        read_streams(f, s->streams, f->n, reads, n_reads);
    }
    if (has_dflash(f) && layer > 0) {
        dflash_capture(f, (uint32_t)(layer - 1), s->x);
    }
    trace(f, "attn_norm", layer, s->x, HIDDEN, f->n);
    if (y->attention) {
        attention(f, y, layer);
    } else {
        gdp(f, y, layer, st, prep_q3);
    }
    write_streams(f, &y->hc_attn, s->out);
    if (y->ffn != RF_NEMOCHONK_FFN_NONE) {
        const struct rf_nemochonk_read read = {
            .weights = y->hc_ffn.read, .norm = y->ffn_norm, .y = s->x};
        read_streams(f, s->streams, f->n, &read, 1);
        if (y->ffn == RF_NEMOCHONK_FFN_MOE) {
            moe(f, y, layer, &y->hc_ffn);
        } else {
            dense_ffn(f, y);
        }
    }
    trace(f, "l_out", layer, s->streams, WIDE, f->n);
}

/* The tokens' embeddings into the streams, each copied to all three. */
static bool embed(struct rf_nemochonk_forward *f, const int32_t *tokens)
{
    for (uint32_t t = 0; t < f->n; t++) {
        if (!rf_dequantize_row(f->m->token_embd_type, f->m->token_embd, (size_t)tokens[t], HIDDEN,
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

/* Copies pre-computed embedding rows (f->n x HIDDEN) into all 3 residual streams on device. */
static void embed_from_rows(struct rf_nemochonk_forward *f, const float *embd)
{
    for (uint32_t t = 0; t < f->n; t++) {
        const float *src = embd + (size_t)t * HIDDEN;
        float *wide = f->host_wide + (size_t)t * WIDE;
        for (size_t i = 0; i < HIDDEN; i++) {
            for (size_t s = 0; s < RF_NEMOCHONK_STREAMS; s++) {
                wide[i * RF_NEMOCHONK_STREAMS + s] = src[i];
            }
        }
    }
    LAUNCH(f, hipMemcpyAsync(f->s.streams, f->host_wide, (size_t)f->n * WIDE * sizeof(float),
                             hipMemcpyHostToDevice, f->stream));
}

/* The tokens' embeddings, a row each, into y (on the device). */
static bool embed_rows(struct rf_nemochonk_forward *f, const int32_t *tokens, uint32_t n, float *y)
{
    for (uint32_t t = 0; t < n; t++) {
        if (!rf_dequantize_row(f->m->token_embd_type, f->m->token_embd, (size_t)tokens[t], HIDDEN,
                               f->host_wide + (size_t)t * HIDDEN)) {
            return false;
        }
    }
    LAUNCH(f, hipMemcpyAsync(y, f->host_wide, (size_t)n * HIDDEN * sizeof(float),
                             hipMemcpyHostToDevice, f->stream));
    return true;
}

static bool can_screen_head(const struct rf_nemochonk_forward *f, uint32_t rows, bool any_logits,
                            bool any_argmax)
{
    if (!f->m->has_screen || f->o.llama_rounding || f->o.trace != nullptr ||
        rows > RF_NEMOCHONK_BATCH_MAX) {
        return false;
    }
    return (!any_logits && any_argmax) || (any_logits && isfinite(f->screen_margin));
}

static void clear_sparse_range(struct rf_nemochonk_forward *f, uint32_t rows)
{
    if (f->sparse_logits == nullptr) {
        return;
    }
    const uint32_t clr = rows <= RF_NEMOCHONK_BATCH_MAX ? rows : RF_NEMOCHONK_BATCH_MAX;
    for (uint32_t i = 0; i < clr; i++) {
        f->sparse_logits[i].count = 0;
    }
}

static bool range_has_sparse(const struct rf_nemochonk_forward *f, uint32_t off, uint32_t count)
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

static void screen_head_rows(struct rf_nemochonk_forward *f, const float *in_x, uint32_t rows,
                             float margin, bool want_sparse, float *fallback_logits)
{
    struct scratch *s = &f->s;
    for (uint32_t r0 = 0; r0 < rows; r0 += RF_BATCH_MAX) {
        const uint32_t tile = rows - r0 < RF_BATCH_MAX ? rows - r0 : RF_BATCH_MAX;
        LAUNCH(f,
               rf_nemochonk_screen_head(f->m->output.type, f->m->output.data, &f->m->screen,
                                        in_x + (size_t)r0 * HIDDEN, tile, margin, s->screen_scratch,
                                        s->logits + (size_t)r0 * RF_NEMOCHONK_VOCAB, f->stream));
        if (!want_sparse) {
            continue;
        }
        bool fell_back = true;
        LAUNCH(f, rf_nemochonk_screen_read_sparse(s->screen_scratch, RF_NEMOCHONK_VOCAB, tile,
                                                  f->sparse_logits + r0, &fell_back, f->stream));
        if (fell_back && fallback_logits != nullptr) {
            LAUNCH(f, hipMemcpyAsync(fallback_logits + (size_t)r0 * RF_NEMOCHONK_VOCAB,
                                     s->logits + (size_t)r0 * RF_NEMOCHONK_VOCAB,
                                     (size_t)tile * RF_NEMOCHONK_VOCAB * sizeof(float),
                                     hipMemcpyDeviceToHost, f->stream));
        }
    }
}

/* The final read and the output for the last `rows` tokens of the pass. When `head_x` is non-null,
 * it already holds all `f->n` tokens' `hc_head_read + output_norm` rows (computed by
 * drafter_finish_run) so the final read_streams launch is skipped. */
static void output(struct rf_nemochonk_forward *f, uint32_t rows, float *head_x, float *logits,
                   int32_t *argmax)
{
    struct scratch *s = &f->s;
    float *in_x = s->x;
    if (head_x != nullptr && f->o.trace == nullptr) {
        in_x = head_x + (size_t)(f->n - rows) * HIDDEN;
    } else {
        const struct rf_nemochonk_read read = {
            .weights = f->m->hc_head_read, .norm = f->m->output_norm, .y = s->x};
        read_streams(f, s->streams + (size_t)(f->n - rows) * WIDE, rows, &read, 1);
    }
    trace(f, "result_norm", -1, in_x, HIDDEN, rows);
    if (logits == nullptr && argmax == nullptr) {
        return;
    }
    const bool use_screen = can_screen_head(f, rows, logits != nullptr, argmax != nullptr);
    const bool want_sparse =
        use_screen && logits != nullptr && argmax == nullptr && f->sparse_logits != nullptr;
    if (use_screen) {
        const float margin = logits == nullptr ? 0.0f : f->screen_margin;
        screen_head_rows(f, in_x, rows, margin, want_sparse, logits);
    } else {
        clear_sparse_range(f, rows);
        const uint32_t n = f->n;
        f->n = rows;
        product(f, &f->m->output, in_x, s->logits);
        f->n = n;
    }
    trace(f, "result_output", -1, s->logits, RF_NEMOCHONK_VOCAB, rows);
    if (logits != nullptr && !want_sparse) {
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

/* ------------------------------------------------------------------- the drafter */

/* x into y, rms-normed with weight, for the pass's tokens. */
static void norm_rows(struct rf_nemochonk_forward *f, const float *x, const float *weight,
                      uint32_t rows, float *y)
{
    LAUNCH(f, rf_rms_norm(x, weight, rows, HIDDEN, f->m->rms_eps, y, f->stream));
}

enum mtp_pick {
    MTP_NO_PICK = 0,
    MTP_TOP1,
    MTP_TOPK
};

/*
 * The drafter on n tokens (up to the scratch's) at positions from pos, token t with the
 * model's hidden state h + t x HIDDEN (llama.cpp's build_mtp). With MTP_TOP1: the last one's
 * own hidden state into h_draft, and its most likely next token of the output's first
 * draft_vocab + n_context rows and that token's probability into s.argmax[0] and s.top_p. With
 * MTP_TOPK: its top RF_TOP_K_MAX row indices and logits into s.mtp_ids and s.mtp_vals.
 */
static void mtp_pick_head(struct rf_nemochonk_forward *f, const struct rf_nemochonk_mtp *d,
                          const float *tail_resid, uint32_t out_rows, uint32_t draft_off,
                          enum mtp_pick pick)
{
    const struct sequence *q = f->sq;
    const struct scratch *s = &f->s;
    float *h_out = f->h_draft + (size_t)draft_off * HIDDEN;
    norm_rows(f, tail_resid, d->head_norm, out_rows, h_out);
    trace(f, "result_norm", -1, h_out, HIDDEN, out_rows);
    if (f->o.draft_shortlist && f->m->has_sign_head && f->o.draft_vocab == RF_NEMOCHONK_VOCAB &&
        q->n_context == 0 && !f->o.llama_rounding && f->o.trace == nullptr &&
        out_rows <= MTP_FRONTIER_MAX) {
        if (pick == MTP_TOPK) {
            LAUNCH(f, rf_nemochonk_sign_shortlist_head(
                          f->m->output.type, f->m->output.data, &f->m->sign_head, h_out, out_rows,
                          RF_TOP_K_MAX, s->sign_scratch, s->mtp_ids, s->mtp_vals, f->stream));
        } else {
            LAUNCH(f, rf_nemochonk_sign_shortlist_head(
                          f->m->output.type, f->m->output.data, &f->m->sign_head, h_out, out_rows,
                          1, s->sign_scratch, s->argmax, s->top_p, f->stream));
        }
        return;
    }
    struct rf_weight out = f->m->output;
    out.rows = f->o.draft_vocab;
    const uint32_t vocab_stride = out.rows + q->n_context;
    f->n = out_rows;
    if (q->n_context == 0) {
        product(f, &out, h_out, s->logits);
    } else { /* the context's rows after the first draft_vocab, in one launch with them */
        const struct rf_weight context = {
            .data = q->context_rows, .type = out.type, .rows = q->n_context, .k = out.k};
        const struct output outs[] = {{&out, s->logits, vocab_stride},
                                      {&context, s->logits + out.rows, vocab_stride}};
        products(f, h_out, outs, 2);
    }
    trace(f, "result_output", -1, s->logits, out.rows, out_rows);
    if (pick == MTP_TOPK) {
        LAUNCH(f, rf_top_k(s->logits, vocab_stride, out_rows, vocab_stride, RF_TOP_K_MAX,
                           s->mtp_top, s->mtp_ids, s->mtp_vals, f->stream));
    } else {
        LAUNCH(f,
               rf_top_prob(s->logits, vocab_stride, s->top_parts, s->argmax, s->top_p, f->stream));
    }
}

static void mtp_pass(struct rf_nemochonk_forward *f, const int32_t *tokens, const float *embd,
                     uint32_t n, uint32_t pos, float *h, const struct rf_nemochonk_tree *tree,
                     uint32_t out_rows, uint32_t draft_off, enum mtp_pick pick)
{
    const struct rf_nemochonk_mtp *d = f->m->mtp;
    const struct rf_nemochonk_layer *y = &d->layer;
    struct sequence *q = f->sq;
    struct scratch *s = &f->s;
    const uint32_t model_position = q->position;
    const struct rf_nemochonk_tree *prev_tree = f->tree;
    const bool prev_exact_batch = f->exact_batch;
    q->position = pos;
    f->tree = tree;
    f->exact_batch = false;
    f->n = n;
    trace(f, "mtp_h_input", -1, h, HIDDEN, n);
    if (embd != nullptr) {
        LAUNCH(f, hipMemcpyAsync(s->x, embd, (size_t)n * HIDDEN * sizeof(float),
                                 hipMemcpyHostToDevice, f->stream));
    } else if (!embed_rows(f, tokens, n, s->x)) {
        q->ok = false;
    }
    const struct rf_nemochonk_dual_norm_args eh_norm = {
        .x0 = s->x,
        .w0 = d->enorm,
        .y0 = s->eh,
        .x1 = h,
        .w1 = d->hnorm,
        .y1 = s->eh + HIDDEN,
        .tree1 = (tree != nullptr && tree->first > 0) ? tree : nullptr,
        .y0_stride = (size_t)2U * HIDDEN,
        .y1_stride = (size_t)2U * HIDDEN,
        .rows = n,
        .n = HIDDEN,
        .eps = f->m->rms_eps,
    };
    LAUNCH(f, rf_nemochonk_dual_rms_norm(&eh_norm, f->stream));
    product(f, &d->eh_proj, s->eh, s->resid);
    norm_rows(f, s->resid, y->attn_norm, n, s->x);

    const bool want_out = pick != MTP_NO_PICK && out_rows > 0 && out_rows <= n;
    uint32_t kv_only_n = 0U;
    if (f->o.trace == nullptr && tree == nullptr) {
        kv_only_n = want_out ? (n - out_rows) : n;
    }
    if (kv_only_n > 0) {
        f->n = kv_only_n;
        attention_store_kv_only(f, y, s->x, MTP_LAYER);
        if (!want_out) {
            f->exact_batch = prev_exact_batch;
            f->tree = prev_tree;
            q->position = model_position;
            return;
        }
    }

    const uint32_t tail_n = kv_only_n > 0 ? out_rows : n;
    const float *x_tail = s->x + (size_t)kv_only_n * HIDDEN;
    const float *resid_tail = s->resid + (size_t)kv_only_n * HIDDEN;
    q->position = pos + kv_only_n;
    f->n = tail_n;
    attention_from(f, y, x_tail, MTP_LAYER);
    LAUNCH(f, rf_add(resid_tail, s->out, HIDDEN * tail_n, s->resid2, f->stream));
    const struct rf_nemochonk_dual_norm_args ffn_norms = {
        .x0 = s->resid2,
        .w0 = y->ffn_norm,
        .y0 = s->x,
        .x1 = resid_tail,
        .w1 = y->pre_exp_norm,
        .y1 = s->shortcut,
        .rows = tail_n,
        .n = HIDDEN,
        .eps = f->m->rms_eps,
    };
    LAUNCH(f, rf_nemochonk_dual_rms_norm(&ffn_norms, f->stream));
    moe(f, y, MTP_LAYER, nullptr);
    LAUNCH(f, rf_add(s->resid2, s->out, HIDDEN * tail_n, s->resid2, f->stream));
    if (want_out) {
        mtp_pick_head(f, d, s->resid2 + (size_t)(tail_n - out_rows) * HIDDEN, out_rows, draft_off,
                      pick);
    }
    f->exact_batch = prev_exact_batch;
    f->tree = prev_tree;
    q->position = model_position;
}

/* After the drafter took c of the waiting tokens: their rows go, the next is row 0. */
static void took(struct rf_nemochonk_forward *f, uint32_t c)
{
    if (c == 0) {
        return;
    }
    struct sequence *q = f->sq;
    const uint32_t left = q->position - q->mpos - c; /* rows c + 1 on */
    if (left + 1 > c) {                              /* they overlap: in steps */
        for (uint32_t r = 0; r <= left; r++) {
            LAUNCH(f, hipMemcpyAsync(q->h_rows + (size_t)r * HIDDEN,
                                     q->h_rows + (size_t)(c + r) * HIDDEN, HIDDEN * sizeof(float),
                                     hipMemcpyDeviceToDevice, f->stream));
        }
    } else {
        LAUNCH(f, hipMemcpyAsync(q->h_rows, q->h_rows + (size_t)c * HIDDEN,
                                 (size_t)(left + 1) * HIDDEN * sizeof(float),
                                 hipMemcpyDeviceToDevice, f->stream));
    }
    q->mpos += c;
}

/* The drafter, if there is one, takes every token the model took. */
static void catch_up(struct rf_nemochonk_forward *f)
{
    struct sequence *q = f->sq;
    while (has_mtp(f) && q->ok && q->mpos < q->position) {
        const uint32_t left = q->position - q->mpos;
        const uint32_t c = left < f->s.tokens ? left : f->s.tokens;
        mtp_pass(f, q->tokens + q->mpos, nullptr, c, q->mpos, q->h_rows, nullptr, 0, 0,
                 MTP_NO_PICK);
        took(f, c);
    }
}

/* ------------------------------------------------------------------- DFlash2 drafter */

static void add_context(struct rf_nemochonk_forward *f, const int32_t *tokens, uint32_t n);

static void dflash_linear(struct rf_nemochonk_forward *f, const struct rf_dflash_mat *m,
                          const uint16_t *x16, uint32_t tokens, float *y)
{
    const struct rf_weight *w = &m->w;
    if (tokens <= RF_DENSE_WMMA16_MAX_TOKENS) {
        const struct rf_dense_segment seg = {
            .weights = w->data, .y = y, .y_stride = w->rows, .rows = w->rows, .scale = m->scale};
        LAUNCH(f, rf_gemm_wmma16_segments(w->type, &seg, 1, w->k, x16, w->k, tokens, f->stream));
    } else if (w->type == RF_NVFP4) {
        const struct rf_dense_segment seg = {
            .weights = w->data, .y = y, .y_stride = w->rows, .rows = w->rows, .scale = m->scale};
        LAUNCH(f, rf_gemm_nvfp4_segments(&seg, 1, w->k, x16, w->k, tokens, f->stream));
    } else if (w->type == RF_Q8_0) {
        const struct rf_q4_k_segment seg = {
            .weights = w->data, .x16 = x16, .y = y, .rows = w->rows, .y_stride = w->rows};
        LAUNCH(f, rf_gemm_q8_0(&seg, w->k, tokens, f->stream));
    } else {
        const struct rf_q4_k_segment seg = {
            .weights = w->data, .x16 = x16, .y = y, .rows = w->rows, .y_stride = w->rows};
        LAUNCH(f, rf_gemm_bf16(&seg, w->k, tokens, 1, nullptr, f->stream));
    }
}

static void dflash_inject_buf(struct rf_nemochonk_forward *f, const float *features, uint32_t pos0,
                              uint32_t n)
{
    const struct rf_nemochonk_dflash *d = f->m->dflash;
    const struct sequence *q = f->sq;
    for (uint32_t t0 = 0; t0 < n && q->ok; t0 += DF_INJECT_CHUNK) {
        const uint32_t tn = n - t0 < DF_INJECT_CHUNK ? n - t0 : DF_INJECT_CHUNK;
        LAUNCH(f, rf_to_f16(features + (size_t)t0 * DF_FEATURES, DF_FEATURES, tn, DF_FEATURES,
                            f->s.df.x16, DF_FEATURES, f->stream));
        dflash_linear(f, &d->fc, f->s.df.x16, tn, f->s.df.g);
        LAUNCH(f,
               rf_rms_norm(f->s.df.g, d->enc_norm, tn, HIDDEN, d->rms_eps, f->s.df.g, f->stream));
        LAUNCH(f, rf_to_f16(f->s.df.g, HIDDEN, tn, HIDDEN, f->s.df.x16, HIDDEN, f->stream));
        for (uint32_t il = 0; il < DF_LAYERS && q->ok; il++) {
            const struct rf_nemochonk_dflash_layer *ly = &d->layers[il];
            if (tn <= RF_DENSE_WMMA16_MAX_TOKENS) {
                const struct rf_dense_segment segs[2] = {
                    {.weights = ly->k.w.data,
                     .y = f->s.df.k,
                     .y_stride = DF_KV,
                     .rows = DF_KV,
                     .scale = ly->k.scale},
                    {.weights = ly->v.w.data,
                     .y = f->s.df.v,
                     .y_stride = DF_KV,
                     .rows = DF_KV,
                     .scale = ly->v.scale},
                };
                LAUNCH(f, rf_gemm_wmma16_segments(ly->k.w.type, segs, 2, HIDDEN, f->s.df.x16,
                                                  HIDDEN, tn, f->stream));
            } else if (ly->k.w.type == RF_NVFP4) {
                const struct rf_dense_segment segs[2] = {
                    {.weights = ly->k.w.data,
                     .y = f->s.df.k,
                     .y_stride = DF_KV,
                     .rows = DF_KV,
                     .scale = ly->k.scale},
                    {.weights = ly->v.w.data,
                     .y = f->s.df.v,
                     .y_stride = DF_KV,
                     .rows = DF_KV,
                     .scale = ly->v.scale},
                };
                LAUNCH(f,
                       rf_gemm_nvfp4_segments(segs, 2, HIDDEN, f->s.df.x16, HIDDEN, tn, f->stream));
            } else {
                dflash_linear(f, &ly->k, f->s.df.x16, tn, f->s.df.k);
                dflash_linear(f, &ly->v, f->s.df.x16, tn, f->s.df.v);
            }
            const struct rf_nemochonk_dflash_rope_args ra = {
                .q = nullptr,
                .k = f->s.df.k,
                .v = f->s.df.v,
                .q_norm = nullptr,
                .k_norm = ly->k_norm,
                .q_out = nullptr,
                .k_out = nullptr,
                .k_cache = q->df_k[il],
                .v_cache = q->df_v[il],
                .tokens = tn,
                .pos0 = pos0 + t0,
                .ring_cap = DF_RING,
                .eps = d->rms_eps,
                .rope_theta = ly->no_rope ? 0.0f : d->rope_base,
            };
            LAUNCH(f, rf_nemochonk_dflash_qk_rope_kv(&ra, f->stream));
        }
    }
}

static void dflash_flush(struct rf_nemochonk_forward *f)
{
    struct sequence *q = f->sq;
    if (!has_dflash(f) || !q->ok || q->df_injected >= q->position) {
        return;
    }
    const uint32_t pending = q->position - q->df_injected;
    if (pending > RF_NEMOCHONK_BATCH_MAX) {
        q->ok = false;
        return;
    }
    dflash_inject_buf(f, q->df_pending, q->df_injected, pending);
    if (q->ok) {
        q->df_injected = q->position;
    }
}

static void dflash_conv(struct rf_nemochonk_forward *f, const float *x, const float *base,
                        uint32_t side, uint32_t rows, float *out)
{
    const struct rf_dflash_conv_args a = {
        .x = x,
        .coef = f->s.df.coef,
        .base = base,
        .out = out,
        .channels = HIDDEN,
        .group = RF_NEMOCHONK_DFLASH_GROUP,
        .tokens = rows,
        .side = side,
        .taps = RF_NEMOCHONK_DFLASH_TAPS,
    };
    LAUNCH(f, rf_dflash_conv(&a, f->stream));
}

static void dflash_block_layer(struct rf_nemochonk_forward *f, uint32_t il, uint32_t pos0,
                               uint32_t rows)
{
    const struct rf_nemochonk_dflash *d = f->m->dflash;
    const struct rf_nemochonk_dflash_layer *ly = &d->layers[il];
    const struct sequence *q = f->sq;
    const uint32_t width = rows * HIDDEN;

    LAUNCH(f,
           rf_rms_norm(f->s.df.x, ly->attn_norm, rows, HIDDEN, d->rms_eps, f->s.df.xn, f->stream));
    LAUNCH(f, rf_to_f16(f->s.df.xn, HIDDEN, rows, HIDDEN, f->s.df.x16, HIDDEN, f->stream));
    dflash_linear(f, &ly->attn_conv, f->s.df.x16, rows, f->s.df.coef);
    dflash_conv(f, f->s.df.xn, ly->attn_conv_base, 0, rows, f->s.df.conv);

    LAUNCH(f, rf_to_f16(f->s.df.conv, HIDDEN, rows, HIDDEN, f->s.df.x16, HIDDEN, f->stream));
    const struct rf_dense_segment qkv[3] = {
        {.weights = ly->q.w.data,
         .y = f->s.df.q,
         .y_stride = DF_Q,
         .rows = DF_Q,
         .scale = ly->q.scale},
        {.weights = ly->k.w.data,
         .y = f->s.df.k,
         .y_stride = DF_KV,
         .rows = DF_KV,
         .scale = ly->k.scale},
        {.weights = ly->v.w.data,
         .y = f->s.df.v,
         .y_stride = DF_KV,
         .rows = DF_KV,
         .scale = ly->v.scale},
    };
    LAUNCH(f, rf_gemm_wmma16_segments(ly->q.w.type, qkv, 3, HIDDEN, f->s.df.x16, HIDDEN, rows,
                                      f->stream));

    const struct rf_nemochonk_dflash_rope_args ra = {
        .q = f->s.df.q,
        .k = f->s.df.k,
        .v = nullptr,
        .q_norm = ly->q_norm,
        .k_norm = ly->k_norm,
        .q_out = f->s.df.q,
        .k_out = f->s.df.k,
        .k_cache = nullptr,
        .v_cache = nullptr,
        .tokens = rows,
        .pos0 = pos0,
        .ring_cap = 0,
        .eps = d->rms_eps,
        .rope_theta = ly->no_rope ? 0.0f : d->rope_base,
    };
    LAUNCH(f, rf_nemochonk_dflash_qk_rope_kv(&ra, f->stream));

    const struct rf_nemochonk_dflash_attn_args aa = {
        .q = f->s.df.q,
        .k_ctx = q->df_k[il],
        .v_ctx = q->df_v[il],
        .k_blk = f->s.df.k,
        .v_blk = f->s.df.v,
        .part_o = f->o.llama_rounding ? nullptr : f->s.df.part_o,
        .part_m = f->o.llama_rounding ? nullptr : f->s.df.part_m,
        .part_l = f->o.llama_rounding ? nullptr : f->s.df.part_l,
        .out = f->s.df.attn,
        .block = rows,
        .ctx_len = pos0,
        .window = DF_WINDOW,
        .ring_cap = DF_RING,
        .max_splits = f->o.llama_rounding ? 0U : (uint32_t)RF_NEMOCHONK_DF_SPLIT_MAX,
        .scale = 1.0f / sqrtf((float)RF_NEMOCHONK_DF_HEAD_DIM),
    };
    LAUNCH(f, rf_nemochonk_dflash_attention(&aa, f->stream));

    LAUNCH(f, rf_to_f16(f->s.df.attn, DF_Q, rows, DF_Q, f->s.df.x16, DF_Q, f->stream));
    dflash_linear(f, &ly->o, f->s.df.x16, rows, f->s.df.out);
    dflash_conv(f, f->s.df.out, ly->attn_conv_base, 1, rows, f->s.df.conv);
    LAUNCH(f, rf_add(f->s.df.conv, f->s.df.x, width, f->s.df.ffn_inp, f->stream));

    LAUNCH(f, rf_rms_norm(f->s.df.ffn_inp, ly->ffn_norm, rows, HIDDEN, d->rms_eps, f->s.df.xn,
                          f->stream));
    LAUNCH(f, rf_to_f16(f->s.df.xn, HIDDEN, rows, HIDDEN, f->s.df.x16, HIDDEN, f->stream));
    dflash_linear(f, &ly->ffn_conv, f->s.df.x16, rows, f->s.df.coef);
    dflash_conv(f, f->s.df.xn, ly->ffn_conv_base, 0, rows, f->s.df.conv);

    LAUNCH(f, rf_to_f16(f->s.df.conv, HIDDEN, rows, HIDDEN, f->s.df.x16, HIDDEN, f->stream));
    LAUNCH(f, rf_gemm_swiglu(ly->gate.w.type, ly->gate.w.data, ly->gate.scale, ly->up.w.data,
                             ly->up.scale, DF_FF, HIDDEN, f->s.df.x16, HIDDEN, rows, nullptr,
                             f->s.df.act16, DF_FF, f->stream));
    dflash_linear(f, &ly->down, f->s.df.act16, rows, f->s.df.out);
    dflash_conv(f, f->s.df.out, ly->ffn_conv_base, 1, rows, f->s.df.conv);
    LAUNCH(f, rf_add(f->s.df.conv, f->s.df.ffn_inp, width, f->s.df.x, f->stream));
}

static void dflash_head_topk(struct rf_nemochonk_forward *f, const float *draft_h, uint32_t most)
{
    const struct sequence *q = f->sq;
    const bool use_shortlist = f->o.draft_shortlist && f->m->has_sign_head &&
                               f->o.draft_vocab == RF_NEMOCHONK_VOCAB && q->n_context == 0 &&
                               !f->o.llama_rounding && f->o.trace == nullptr;
    if (use_shortlist) {
        for (uint32_t r0 = 0; r0 < most; r0 += 2U) {
            const uint32_t tile = most - r0 < 2U ? most - r0 : 2U;
            LAUNCH(f, rf_nemochonk_sign_shortlist_head(
                          f->m->output.type, f->m->output.data, &f->m->sign_head,
                          draft_h + (size_t)r0 * HIDDEN, tile, DF_TOP_K, f->s.sign_scratch,
                          f->s.df.ids + (size_t)r0 * DF_TOP_K,
                          f->s.df.unary + (size_t)r0 * DF_TOP_K, f->stream));
        }
        return;
    }
    const uint32_t base_rows = f->o.draft_vocab;
    const uint32_t vocab_stride = base_rows + q->n_context;
    const struct rf_dense_segment head_segs[2] = {
        {.weights = f->m->output.data,
         .y = f->s.logits,
         .y_stride = vocab_stride,
         .rows = base_rows},
        {.weights = q->context_rows,
         .y = f->s.logits + base_rows,
         .y_stride = vocab_stride,
         .rows = q->n_context},
    };
    const uint32_t seg_count = q->n_context > 0 ? 2U : 1U;
    LAUNCH(f, rf_gemm_wmma16_segments(f->m->output.type, head_segs, seg_count, HIDDEN, f->s.df.x16,
                                      HIDDEN, most, f->stream));
    LAUNCH(f, rf_top_k(f->s.logits, vocab_stride, most, vocab_stride, DF_TOP_K, f->s.df.top,
                       f->s.df.ids, f->s.df.unary, f->stream));
}

static bool dflash_draft(struct rf_nemochonk_forward *f, int32_t next, uint32_t n, float p_min,
                         const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                         int32_t *drafts, struct rf_draft_dist *dists, uint32_t *made)
{
    const struct rf_nemochonk_dflash *d = f->m->dflash;
    struct sequence *q = f->sq;
    if (!has_dflash(f) || !q->ok || n == 0 || n > RF_NEMOCHONK_DRAFT_MAX || next < 0 ||
        next >= RF_NEMOCHONK_VOCAB || !(p_min >= 0.0f && p_min <= 1.0f) || q->position == 0) {
        return false;
    }
    dflash_flush(f);
    if (!q->ok) {
        return false;
    }
    const uint32_t room = q->position < f->o.max_context ? f->o.max_context - q->position - 1 : 0;
    const uint32_t most = n < room ? n : room;
    if (most == 0) {
        return q->ok;
    }
    q->rewindable = false;
    add_context(f, &next, 1);

    const uint32_t pos0 = q->position;
    const uint32_t max_rows = f->o.max_context - pos0;
    const uint32_t rows = max_rows < DF_BLOCK ? max_rows : DF_BLOCK;
    int32_t block_tokens[DF_BLOCK];
    block_tokens[0] = next;
    for (uint32_t i = 1; i < rows; i++) {
        block_tokens[i] = d->mask_token;
    }
    if (!embed_rows(f, block_tokens, rows, f->s.df.x)) {
        return false;
    }
    for (uint32_t il = 0; il < DF_LAYERS && q->ok; il++) {
        dflash_block_layer(f, il, pos0, rows);
    }
    LAUNCH(f, rf_rms_norm(f->s.df.x, d->out_norm, rows, HIDDEN, d->rms_eps, f->s.df.xn, f->stream));

    const float *draft_h = f->s.df.xn + HIDDEN;
    LAUNCH(f, rf_to_f16(draft_h, HIDDEN, most, HIDDEN, f->s.df.x16, HIDDEN, f->stream));
    const uint32_t base_rows = f->o.draft_vocab;
    dflash_head_topk(f, draft_h, most);
    dflash_linear(f, &d->sel_hidden, f->s.df.x16, most, f->s.df.sel_gate);

    int32_t ids[RF_NEMOCHONK_DRAFT_MAX * DF_TOP_K];
    float unary[RF_NEMOCHONK_DRAFT_MAX * DF_TOP_K];
    float gate[RF_NEMOCHONK_DRAFT_MAX * DF_RANK];
    const hipMemcpyKind kind = hipMemcpyDeviceToHost;
    LAUNCH(f, hipMemcpyAsync(ids, f->s.df.ids, (size_t)most * DF_TOP_K * sizeof *ids, kind,
                             f->stream));
    LAUNCH(f, hipMemcpyAsync(unary, f->s.df.unary, (size_t)most * DF_TOP_K * sizeof *unary, kind,
                             f->stream));
    LAUNCH(f, hipMemcpyAsync(gate, f->s.df.sel_gate, (size_t)most * DF_RANK * sizeof *gate, kind,
                             f->stream));
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (!q->ok) {
        return false;
    }
    if (q->n_context > 0) {
        for (uint32_t i = 0; i < most * DF_TOP_K; i++) {
            if (ids[i] >= (int32_t)base_rows) {
                const uint32_t ci = (uint32_t)ids[i] - base_rows;
                ids[i] = ci < q->n_context ? q->context_ids[ci] : -1;
            }
        }
    }
    const struct rf_dflash_tables tables = {
        .prev = d->sel_prev,
        .next = d->sel_next,
        .type = d->sel_type,
        .rank = DF_RANK,
        .top_k = DF_TOP_K,
        .vocab = RF_NEMOCHONK_VOCAB,
        .softcap = 0.0f,
    };
    *made = sp != nullptr
                ? rf_dflash_walk_sample(&tables, next, ids, unary, gate, most, p_min, sp, uniform,
                                        rng_ctx, drafts, dists)
                : rf_dflash_walk(&tables, next, ids, unary, gate, most, p_min, drafts, nullptr);
    return true;
}

/* Room in h_rows for a pass of n tokens' rows, after those waiting: else the drafter takes
 * those first. */
static void make_room(struct rf_nemochonk_forward *f, uint32_t n)
{
    if (f->sq->position + 1 - f->sq->mpos + n > f->h_rows_max) {
        catch_up(f);
    }
}

static bool ensure_kv_cap(struct rf_nemochonk_forward *f, uint32_t need);
static struct nemochonk_kv_slab *slab_alloc(const struct rf_nemochonk_forward *f, uint32_t cap);
static void slab_release(struct nemochonk_kv_slab *slab);
static void copy_slab_range(struct rf_nemochonk_forward *f, struct nemochonk_kv_slab *dst,
                            uint32_t dst_off, const struct nemochonk_kv_slab *src, uint32_t src_off,
                            uint32_t n_main, uint32_t n_mtp);

static bool mtp_read_pick(struct rf_nemochonk_forward *f, float p_min,
                          const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                          int32_t *pick_out, struct rf_draft_dist *dist_out)
{
    struct sequence *q = f->sq;
    if (sp != nullptr && sp->temperature > 0.0f && uniform != nullptr) {
        int32_t ids[RF_TOP_K_MAX] = {0};
        float vals[RF_TOP_K_MAX] = {0};
        LAUNCH(f, hipMemcpyAsync(ids, f->s.mtp_ids, sizeof ids, hipMemcpyDeviceToHost, f->stream));
        LAUNCH(f,
               hipMemcpyAsync(vals, f->s.mtp_vals, sizeof vals, hipMemcpyDeviceToHost, f->stream));
        LAUNCH(f, hipStreamSynchronize(f->stream));
        if (!q->ok) {
            return false;
        }
        for (uint32_t c = 0; c < RF_TOP_K_MAX; c++) {
            if (ids[c] >= (int32_t)f->o.draft_vocab) {
                const uint32_t ci = (uint32_t)ids[c] - f->o.draft_vocab;
                ids[c] = ci < q->n_context ? q->context_ids[ci] : -1;
            }
        }
        int32_t pick = -1;
        if (!rf_sample_topk_draft(ids, vals, RF_TOP_K_MAX, p_min, sp, uniform, rng_ctx, &pick,
                                  dist_out) ||
            pick < 0 || pick >= RF_NEMOCHONK_VOCAB) {
            return false;
        }
        *pick_out = pick;
        return true;
    }
    int32_t pick = -1;
    float p = 0.0f;
    LAUNCH(f, hipMemcpyAsync(&pick, f->s.argmax, sizeof pick, hipMemcpyDeviceToHost, f->stream));
    LAUNCH(f, hipMemcpyAsync(&p, f->s.top_p, sizeof p, hipMemcpyDeviceToHost, f->stream));
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (!q->ok || pick < 0 || p < p_min) {
        return false;
    }
    if ((uint32_t)pick >= f->o.draft_vocab) { /* one of the context's */
        pick = q->context_ids[(uint32_t)pick - f->o.draft_vocab];
    }
    *pick_out = pick;
    if (dist_out != nullptr) {
        *dist_out = (struct rf_draft_dist){.ids = {pick}, .probs = {1.0f}, .count = 1};
    }
    return true;
}

static bool mtp_draft(struct rf_nemochonk_forward *f, int32_t next, uint32_t n, float p_min,
                      const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                      int32_t *drafts, struct rf_draft_dist *dists, uint32_t *made)
{
    struct sequence *q = f->sq;
    if (!f->o.drafter || !q->ok || n == 0 || n > RF_NEMOCHONK_DRAFT_MAX || next < 0 ||
        next >= RF_NEMOCHONK_VOCAB || !(p_min >= 0.0f && p_min <= 1.0f) || q->position == 0) {
        return false;
    }
    /* next and the drafts must fit in the context, in the batch that checks them */
    const uint32_t room = q->position < f->o.max_context ? f->o.max_context - q->position - 1 : 0;
    const uint32_t most = n < room ? n : room;
    if (most > 0 && !ensure_kv_cap(f, q->position + most)) {
        return false;
    }
    q->rewindable = false; /* the drafter has taken the model's tokens of its last pass */
    /* The tokens waiting go through the drafter with next, in the first draft's pass: one
     * pass instead of two. Traced, every pass is of the tokens llama.cpp's graph takes. */
    const uint32_t waiting = q->position - q->mpos;
    if (waiting + 1 > f->s.tokens || f->o.trace != nullptr) {
        catch_up(f);
    }
    const enum mtp_pick mode =
        (sp != nullptr && sp->temperature > 0.0f && uniform != nullptr) ? MTP_TOPK : MTP_TOP1;
    f->mtp_idx_valid = false;
    f->mtp_idx_reuse = false;
    f->mtp_idx_depth = 0;
    int32_t token = next;
    for (uint32_t i = 0; i < most && q->ok; i++) {
        if (i == 0) {
            const uint32_t w = q->position - q->mpos;
            memcpy(f->pending, q->tokens + q->mpos, w * sizeof *f->pending);
            f->pending[w] = next;
            f->mtp_idx_reuse = false;
            mtp_pass(f, f->pending, nullptr, w + 1, q->mpos, q->h_rows, nullptr, 1, 0, mode);
            took(f, w); /* next is the model's to take: the drafter takes it again after */
        } else {
            f->mtp_idx_reuse = true;
            f->mtp_idx_depth = i;
            mtp_pass(f, &token, nullptr, 1, q->position + i, f->h_draft, nullptr, 1, 0, mode);
            f->mtp_idx_reuse = false;
        }
        int32_t pick = -1;
        if (!mtp_read_pick(f, p_min, sp, uniform, rng_ctx, &pick,
                           dists != nullptr ? &dists[i] : nullptr)) {
            break;
        }
        drafts[i] = pick;
        (*made)++;
        token = pick;
    }
    f->mtp_idx_valid = false;
    return q->ok;
}

bool rf_nemochonk_forward_draft(struct rf_nemochonk_forward *f, int32_t next, uint32_t n,
                                float p_min, int32_t *drafts, uint32_t *made)
{
    if (drafts == nullptr || made == nullptr) {
        return false;
    }
    *made = 0;
    if (has_dflash(f)) {
        return dflash_draft(f, next, n, p_min, nullptr, nullptr, nullptr, drafts, nullptr, made);
    }
    return mtp_draft(f, next, n, p_min, nullptr, nullptr, nullptr, drafts, nullptr, made);
}

bool rf_nemochonk_forward_draft_sample(struct rf_nemochonk_forward *f, int32_t next, uint32_t n,
                                       float p_min, const struct rf_sample_params *sp,
                                       rf_uniform_fn uniform, void *rng_ctx, int32_t *drafts,
                                       struct rf_draft_dist *dists, uint32_t *made)
{
    if (drafts == nullptr || made == nullptr || sp == nullptr || uniform == nullptr ||
        dists == nullptr) {
        return false;
    }
    *made = 0;
    if (has_dflash(f)) {
        return dflash_draft(f, next, n, p_min, sp, uniform, rng_ctx, drafts, dists, made);
    }
    return mtp_draft(f, next, n, p_min, sp, uniform, rng_ctx, drafts, dists, made);
}

/* Calibrated expected-value VerifyPlanner for Adaptive Tree-MTP (beam width <= 2). */
static constexpr float planner_pass_cost[RF_BATCH_MAX] = {1.000f, 1.120f, 1.240f, 1.345f,
                                                          1.465f, 1.575f, 1.685f, 1.780f};
static constexpr float planner_draft_cost = 0.050f;
static constexpr float planner_token_value = 0.58f;
static constexpr float planner_next_prior = 0.62f;
static constexpr float tree_branch_top1_max = 0.85f;
static constexpr float tree_branch_p_min = 0.14f;
static constexpr float tree_branch_mass_min = 0.35f;
static constexpr float tree_path_p_min = 0.15f;

static float planner_logit(float p)
{
    const float c = fminf(fmaxf(p, 1e-3f), 0.999f);
    return logf(c / (1.0f - c));
}

static float planner_logistic(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

static float planner_accept_prob(float p_best, float p_alt, bool later, bool sampled)
{
    const float alt = p_alt > 0.0f ? planner_logit(p_alt) : -7.0f;
    const float l = later ? 1.0f : 0.0f;
    if (sampled) {
        return planner_logistic(-0.102f + 1.170f * planner_logit(p_best) - 0.346f * l +
                                0.704f * alt);
    }
    return planner_logistic(-0.128f + 1.067f * planner_logit(p_best) - 0.385f * l + 0.526f * alt);
}

static float planner_alt_prob(float p_best, float p_alt, bool later)
{
    if (p_alt <= 0.0f) {
        return 0.0f;
    }
    return planner_logistic(-0.281f + 0.560f * planner_logit(p_best) +
                            0.084f * (later ? 1.0f : 0.0f) + 1.170f * planner_logit(p_alt));
}

struct tree_cand {
    uint32_t parent;
    int32_t token;
    float score;
    struct rf_draft_dist dist;
};

static void tree_remap_ids(const struct rf_nemochonk_forward *f, int32_t *ids, uint32_t count)
{
    const struct sequence *q = f->sq;
    for (uint32_t c = 0; c < count; c++) {
        if (ids[c] >= (int32_t)f->o.draft_vocab) {
            const uint32_t ci = (uint32_t)ids[c] - f->o.draft_vocab;
            ids[c] = ci < q->n_context ? q->context_ids[ci] : -1;
        }
    }
}

static bool tree_top2_raw(const int32_t *ids, const float *vals, int32_t *id0_out, int32_t *id1_out,
                          float *p0_out, float *p1_out)
{
    int32_t b0 = -1;
    int32_t b1 = -1;
    float v0 = -INFINITY;
    float v1 = -INFINITY;
    for (uint32_t c = 0; c < RF_TOP_K_MAX; c++) {
        const int32_t id = ids[c];
        const float v = vals[c];
        if (id < 0 || id >= RF_NEMOCHONK_VOCAB || !isfinite(v)) {
            continue;
        }
        if (b0 < 0 || v > v0 || (v == v0 && id < b0)) {
            b1 = b0;
            v1 = v0;
            b0 = id;
            v0 = v;
        } else if (b1 < 0 || v > v1 || (v == v1 && id < b1)) {
            b1 = id;
            v1 = v;
        }
    }
    if (b0 < 0) {
        return false;
    }
    double z = 0.0;
    for (uint32_t c = 0; c < RF_TOP_K_MAX; c++) {
        if (ids[c] >= 0 && ids[c] < RF_NEMOCHONK_VOCAB && isfinite(vals[c])) {
            z += exp((double)(vals[c] - v0));
        }
    }
    if (!(z > 0.0) || !isfinite(z)) {
        return false;
    }
    *id0_out = b0;
    *id1_out = b1;
    *p0_out = (float)(1.0 / z);
    *p1_out = b1 >= 0 ? (float)(exp((double)(v1 - v0)) / z) : 0.0f;
    return true;
}

static void tree_expand_greedy_row(uint32_t parent, float parent_cp, const int32_t *ids,
                                   const float *vals, float p_min, bool allow_branch, bool is_root,
                                   struct tree_cand *cands, uint32_t *n_cands)
{
    int32_t id0 = -1;
    int32_t id1 = -1;
    float p0 = 0.0f;
    float p1 = 0.0f;
    if (!tree_top2_raw(ids, vals, &id0, &id1, &p0, &p1)) {
        return;
    }
    const bool pair_ok =
        is_root && allow_branch && id1 >= 0 && p1 >= tree_branch_p_min && (p0 + p1) >= p_min;
    if (p0 < p_min && !pair_ok) {
        return;
    }
    const float s0 =
        p_min > 0.0f ? parent_cp * planner_accept_prob(p0, p1, !is_root, false) : parent_cp * p0;
    if (!is_root && s0 < tree_path_p_min) {
        return;
    }
    cands[(*n_cands)++] = (struct tree_cand){
        .parent = parent,
        .token = id0,
        .score = s0,
        .dist = {.ids = {id0}, .probs = {1.0f}, .count = 1},
    };
    if (!allow_branch || id1 < 0 || id1 == id0) {
        return;
    }
    const float s1 = p_min > 0.0f ? parent_cp * planner_alt_prob(p0, p1, !is_root) : parent_cp * p1;
    if (p0 < tree_branch_top1_max && p1 >= tree_branch_p_min && s1 >= tree_path_p_min) {
        cands[(*n_cands)++] = (struct tree_cand){
            .parent = parent,
            .token = id1,
            .score = s1,
            .dist = {.ids = {id1}, .probs = {1.0f}, .count = 1},
        };
    }
}

static float dist_prob_of(const struct rf_draft_dist *d, int32_t token)
{
    for (uint32_t i = 0; i < d->count; i++) {
        if (d->ids[i] == token) {
            return d->probs[i];
        }
    }
    return 0.0f;
}

static void tree_expand_sample_row(uint32_t parent, float parent_cp, const int32_t *ids,
                                   const float *vals, float p_min,
                                   const struct rf_sample_params *sp, rf_uniform_fn uniform,
                                   void *rng_ctx, bool allow_branch, bool is_root,
                                   struct tree_cand *cands, uint32_t *n_cands)
{
    int32_t dummy0 = -1;
    int32_t dummy1 = -1;
    float p0 = 0.0f;
    float p1 = 0.0f;
    if (!tree_top2_raw(ids, vals, &dummy0, &dummy1, &p0, &p1)) {
        return;
    }
    int32_t pick1 = -1;
    struct rf_draft_dist dist1 = {0};
    if (!rf_sample_topk_draft(ids, vals, RF_TOP_K_MAX, p_min, sp, uniform, rng_ctx, &pick1,
                              &dist1) ||
        pick1 < 0 || pick1 >= RF_NEMOCHONK_VOCAB) {
        return;
    }
    const float s0 = p_min > 0.0f ? parent_cp * planner_accept_prob(p0, p1, !is_root, true)
                                  : parent_cp * (0.5f + 0.5f * p0);
    if (!is_root && s0 < tree_path_p_min) {
        return;
    }
    cands[(*n_cands)++] =
        (struct tree_cand){.parent = parent, .token = pick1, .score = s0, .dist = dist1};
    if (!allow_branch) {
        return;
    }
    const float q1 = dist_prob_of(&dist1, pick1);
    if (parent_cp * (1.0f - q1) < tree_branch_mass_min) {
        return;
    }
    int32_t pick2 = -1;
    struct rf_draft_dist dist2 = {0};
    if (rf_sample_topk_draft_next(&dist1, &pick1, 1, tree_branch_mass_min, uniform, rng_ctx, &pick2,
                                  &dist2) &&
        pick2 >= 0 && pick2 < RF_NEMOCHONK_VOCAB) {
        const float alt_est =
            p_min > 0.0f ? planner_alt_prob(p0, p1, !is_root) : 0.45f * (1.0f - q1);
        cands[(*n_cands)++] = (struct tree_cand){
            .parent = parent,
            .token = pick2,
            .score = parent_cp * (alt_est < 1.0f - q1 ? alt_est : 1.0f - q1),
            .dist = dist2,
        };
    }
}

static void tree_sort_cands(struct tree_cand *cands, uint32_t n)
{
    for (uint32_t i = 1; i < n; i++) {
        const struct tree_cand cur = cands[i];
        uint32_t j = i;
        while (j > 0 && cur.score > cands[j - 1].score) {
            cands[j] = cands[j - 1];
            j--;
        }
        cands[j] = cur;
    }
}

struct tree_frontier {
    uint32_t nodes[MTP_FRONTIER_MAX];
    int32_t tokens[MTP_FRONTIER_MAX];
    float cp[MTP_FRONTIER_MAX];
    uint32_t count;
};

static bool mtp_tree_run_level(struct rf_nemochonk_forward *f, uint32_t level, uint32_t base_pos,
                               int32_t next, struct rf_nemochonk_tree *tree,
                               const struct tree_frontier *fr,
                               int32_t ids[MTP_FRONTIER_MAX * RF_TOP_K_MAX],
                               float vals[MTP_FRONTIER_MAX * RF_TOP_K_MAX])
{
    struct sequence *q = f->sq;
    if (level == 0) {
        f->mtp_idx_valid = false;
        f->mtp_idx_reuse = false;
        f->mtp_idx_depth = 0;
        const uint32_t w = q->position - q->mpos;
        memcpy(f->pending, q->tokens + q->mpos, w * sizeof *f->pending);
        f->pending[w] = next;
        mtp_pass(f, f->pending, nullptr, w + 1, q->mpos, q->h_rows, nullptr, 1, 0, MTP_TOPK);
        took(f, w);
    } else {
        const uint32_t first = fr->nodes[0];
        tree->first = (uint8_t)first;
        f->mtp_idx_reuse = true;
        f->mtp_idx_depth = level;
        mtp_pass(f, fr->tokens, nullptr, fr->count, base_pos + first, f->h_draft, tree, fr->count,
                 first, MTP_TOPK);
        f->mtp_idx_reuse = false;
    }
    const size_t total = (size_t)fr->count * RF_TOP_K_MAX;
    LAUNCH(f, hipMemcpyAsync(ids, f->s.mtp_ids, total * sizeof *ids, hipMemcpyDeviceToHost,
                             f->stream));
    LAUNCH(f, hipMemcpyAsync(vals, f->s.mtp_vals, total * sizeof *vals, hipMemcpyDeviceToHost,
                             f->stream));
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (!q->ok) {
        return false;
    }
    tree_remap_ids(f, ids, (uint32_t)total);
    return true;
}

static bool valid_draft_tree_args(const struct rf_nemochonk_forward *f, int32_t next, uint32_t n,
                                  float p_min, const struct rf_sample_params *sp,
                                  rf_uniform_fn uniform, const int32_t *drafts,
                                  const int8_t *parents, const struct rf_draft_dist *dists,
                                  const uint32_t *made)
{
    if (drafts == nullptr || parents == nullptr || made == nullptr) {
        return false;
    }
    if (sp != nullptr && (uniform == nullptr || dists == nullptr)) {
        return false;
    }
    const struct sequence *q = f->sq;
    return has_mtp(f) && q->ok && n > 0 && n <= RF_NEMOCHONK_DRAFT_MAX && next >= 0 &&
           next < RF_NEMOCHONK_VOCAB && p_min >= 0.0f && p_min <= 1.0f && q->position > 0;
}

struct tree_expand_ctx {
    float p_min;
    const struct rf_sample_params *sp;
    rf_uniform_fn uniform;
    void *rng_ctx;
    bool sampled;
    bool allow_branch;
};

static struct tree_frontier
mtp_tree_expand_level(const struct tree_expand_ctx *ec, const struct tree_frontier *fr,
                      const int32_t *ids, const float *vals, bool is_root, uint32_t most,
                      struct rf_nemochonk_tree *tree, int32_t *drafts, int8_t *parents,
                      struct rf_draft_dist *dists, float *node_reach, uint32_t *made)
{
    struct tree_cand cands[MTP_FRONTIER_MAX * 2] = {0};
    uint32_t n_cands = 0;
    for (uint32_t r = 0; r < fr->count; r++) {
        const int32_t *row_ids = ids + (size_t)r * RF_TOP_K_MAX;
        const float *row_vals = vals + (size_t)r * RF_TOP_K_MAX;
        if (ec->sampled) {
            tree_expand_sample_row(fr->nodes[r], fr->cp[r], row_ids, row_vals, ec->p_min, ec->sp,
                                   ec->uniform, ec->rng_ctx, ec->allow_branch, is_root, cands,
                                   &n_cands);
        } else {
            tree_expand_greedy_row(fr->nodes[r], fr->cp[r], row_ids, row_vals, ec->p_min,
                                   ec->allow_branch, is_root, cands, &n_cands);
        }
    }
    tree_sort_cands(cands, n_cands);
    const uint32_t rem = most - *made;
    uint32_t take = n_cands < MTP_FRONTIER_MAX ? n_cands : MTP_FRONTIER_MAX;
    if (take > rem) {
        take = rem;
    }
    struct tree_frontier next_fr = {.count = take};
    for (uint32_t i = 0; i < take; i++) {
        const uint32_t idx = *made;
        const uint32_t node = idx + 1U;
        drafts[idx] = cands[i].token;
        parents[idx] = (int8_t)cands[i].parent;
        tree->parent[node] = (int8_t)cands[i].parent;
        if (dists != nullptr) {
            dists[idx] = cands[i].dist;
        }
        node_reach[idx] = cands[i].score;
        next_fr.nodes[i] = node;
        next_fr.tokens[i] = cands[i].token;
        next_fr.cp[i] = cands[i].score;
        (*made)++;
    }
    return next_fr;
}

static uint32_t planner_choose_prefix(const float *node_reach, uint32_t made)
{
    uint32_t best_k = 0;
    float best_val = -planner_pass_cost[0];
    float expected = 0.0f;
    for (uint32_t k = 1; k <= made && k < RF_BATCH_MAX; k++) {
        expected += node_reach[k - 1];
        const float val = expected * planner_token_value - planner_pass_cost[k];
        if (val > best_val) {
            best_val = val;
            best_k = k;
        }
    }
    return best_k;
}

bool rf_nemochonk_forward_draft_tree(struct rf_nemochonk_forward *f, int32_t next, uint32_t n,
                                     float p_min, const struct rf_sample_params *sp,
                                     rf_uniform_fn uniform, void *rng_ctx, int32_t *drafts,
                                     int8_t *parents, struct rf_draft_dist *dists, uint32_t *made)
{
    if (made != nullptr) {
        *made = 0;
    }
    if (!valid_draft_tree_args(f, next, n, p_min, sp, uniform, drafts, parents, dists, made)) {
        return false;
    }
    struct sequence *q = f->sq;
    const uint32_t room = q->position < f->o.max_context ? f->o.max_context - q->position - 1 : 0;
    const uint32_t tree_max = RF_BATCH_MAX - 1;
    const uint32_t cap = n < tree_max ? n : tree_max;
    const uint32_t most = cap < room ? cap : room;
    if (most == 0) {
        return q->ok;
    }
    if (!ensure_kv_cap(f, q->position + most)) {
        return false;
    }
    q->rewindable = false;
    q->last_is_tree = false;
    if (q->position - q->mpos + 1 > f->s.tokens || f->o.trace != nullptr) {
        catch_up(f);
    }
    const uint32_t base_pos = q->position;
    const struct tree_expand_ctx ec = {
        .p_min = p_min,
        .sp = sp,
        .uniform = uniform,
        .rng_ctx = rng_ctx,
        .sampled = sp != nullptr && sp->temperature > 0.0f && uniform != nullptr,
        .allow_branch = most > 1 && f->o.trace == nullptr,
    };
    struct rf_nemochonk_tree tree = {.parent = {-1}, .first = 0};
    struct tree_frontier fr = {.nodes = {0}, .tokens = {next}, .cp = {1.0f}, .count = 1};
    float node_reach[RF_NEMOCHONK_DRAFT_MAX] = {0};

    for (uint32_t level = 0; level < most && *made < most && fr.count > 0 && q->ok; level++) {
        if (p_min > 0.0f && level > 0 && *made + 1U < RF_BATCH_MAX) {
            const float row_delta = planner_pass_cost[*made + 1U] - planner_pass_cost[*made];
            if (fr.cp[0] * planner_next_prior * planner_token_value <=
                row_delta + planner_draft_cost) {
                break;
            }
        }
        int32_t ids[MTP_FRONTIER_MAX * RF_TOP_K_MAX] = {0};
        float vals[MTP_FRONTIER_MAX * RF_TOP_K_MAX] = {0};
        if (!mtp_tree_run_level(f, level, base_pos, next, &tree, &fr, ids, vals)) {
            return false;
        }
        fr = mtp_tree_expand_level(&ec, &fr, ids, vals, level == 0, most, &tree, drafts, parents,
                                   dists, node_reach, made);
    }
    if (p_min > 0.0f && *made > 0) {
        *made = planner_choose_prefix(node_reach, *made);
    }
    return q->ok;
}

/* The drafter picks from the output rows of the context's tokens past draft_vocab too: those
 * of n tokens that have none yet get theirs, while there is room. */
static void add_context(struct rf_nemochonk_forward *f, const int32_t *tokens, uint32_t n)
{
    struct sequence *q = f->sq;
    const size_t row = rf_qtype_row_bytes(f->m->output.type, f->m->output.k);
    for (uint32_t t = 0; t < n && q->n_context < f->o.draft_context; t++) {
        const int32_t id = tokens[t];
        if ((uint32_t)id < f->o.draft_vocab || q->in_context[id]) {
            continue;
        }
        LAUNCH(f, hipMemcpyAsync(q->context_rows + q->n_context * row,
                                 f->m->output.data + (size_t)id * row, row, hipMemcpyDeviceToDevice,
                                 f->stream));
        q->in_context[id] = true;
        q->context_ids[q->n_context++] = id;
    }
}

static bool drafter_prepare_run(struct rf_nemochonk_forward *f, const int32_t *tokens, uint32_t n)
{
    struct sequence *q = f->sq;
    if (has_mtp(f)) {
        make_room(f, n);
        memcpy(q->tokens + q->position, tokens, n * sizeof *tokens);
        add_context(f, tokens, n);
        return true;
    }
    if (has_dflash(f)) {
        const uint32_t pending = q->position - q->df_injected;
        if (n > RF_NEMOCHONK_BATCH_MAX || pending + n > RF_NEMOCHONK_BATCH_MAX) {
            dflash_flush(f);
            if (!q->ok) {
                return false;
            }
        }
        add_context(f, tokens, n);
    }
    return true;
}

static bool drafter_finish_run(struct rf_nemochonk_forward *f, uint32_t n)
{
    struct sequence *q = f->sq;
    if (has_mtp(f)) { /* the pass's hidden states, for the MTP drafter */
        const struct rf_nemochonk_read read = {.weights = f->m->hc_head_read,
                                               .norm = f->m->output_norm,
                                               .y = q->h_rows +
                                                    (size_t)(q->position + 1 - q->mpos) * HIDDEN};
        read_streams(f, f->s.streams, n, &read, 1);
        return false;
    }
    if (!has_dflash(f)) {
        return false;
    }
    const struct rf_nemochonk_read read = {
        .weights = f->m->hc_head_read, .norm = f->m->output_norm, .y = f->s.x};
    read_streams(f, f->s.streams, n, &read, 1);
    dflash_capture(f, RF_NEMOCHONK_LAYERS - 1, f->s.x);
    if (n <= RF_NEMOCHONK_BATCH_MAX) {
        const uint32_t off = q->position - q->df_injected;
        LAUNCH(f, hipMemcpyAsync(q->df_pending + (size_t)off * DF_FEATURES, f->s.df.features,
                                 (size_t)n * DF_FEATURES * sizeof(float), hipMemcpyDeviceToDevice,
                                 f->stream));
        return false;
    }
    dflash_inject_buf(f, f->s.df.features, q->position, n);
    return true;
}

/* n tokens at the next positions; the output for all of them (all) or the last. */
static bool run(struct rf_nemochonk_forward *f, const int32_t *tokens, uint32_t n, bool all,
                float *logits, int32_t *argmax)
{
    struct sequence *q = f->sq;
    if (!q->ok || n == 0 || n > f->s.tokens || (all && n > RF_NEMOCHONK_BATCH_MAX) ||
        n > f->o.max_context - q->position) {
        return false;
    }
    if (!ensure_kv_cap(f, q->position + n)) {
        return false;
    }
    for (uint32_t t = 0; t < n; t++) {
        if (tokens[t] < 0 || tokens[t] >= RF_NEMOCHONK_VOCAB) {
            return false;
        }
    }
    if (!drafter_prepare_run(f, tokens, n)) {
        return false;
    }
    f->n = n;
    if (!embed(f, tokens)) {
        return false;
    }
    for (int layer = 0; layer < RF_NEMOCHONK_LAYERS; layer++) {
        block(f, layer);
    }
    const bool df_injected_now = drafter_finish_run(f, n);
    float *head_x =
        has_mtp(f) ? (q->h_rows + (size_t)(q->position + 1 - q->mpos) * HIDDEN) : nullptr;
    output(f, all ? n : 1, head_x, logits, argmax);
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (q->ok) {
        q->rewindable = (all || n <= RF_BATCH_MAX) && n < f->slots;
        q->last_is_tree = false;
        q->last_position = q->position;
        q->last_slot = q->slot;
        q->last_n = n;
        q->position += n;
        q->slot = (q->slot + n) % f->slots;
        if (df_injected_now) {
            q->df_injected = q->position;
        }
    }
    return q->ok;
}

bool rf_nemochonk_forward_token(struct rf_nemochonk_forward *f, int32_t token, float *logits,
                                int32_t *argmax)
{
    return run(f, &token, 1, true, logits, argmax);
}

bool rf_nemochonk_forward_batch(struct rf_nemochonk_forward *f, const int32_t *tokens, uint32_t n,
                                float *logits, int32_t *argmax)
{
    f->exact_batch = true;
    const bool ok = run(f, tokens, n, true, logits, argmax);
    f->exact_batch = false;
    return ok;
}

static void gdp_step_batch(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                           int layer, const struct rf_nemochonk_batch_slot *slots,
                           const uint32_t *offs, uint32_t n_slots, bool x_prepped)
{
    struct scratch *s = &f->s;
    const uint32_t channels = RF_NEMOCHONK_SSM_CHANNELS;
    if (gdp_uses_q3a(f, y)) {
        const struct rf_nemochonk_q3a_segment q3_segs[4] = {
            {y->q3_q, s->qkv, channels, y->q.rows},
            {y->q3_k, s->qkv + RF_NEMOCHONK_SSM_Q, channels, y->k.rows},
            {y->q3_v, s->qkv + RF_NEMOCHONK_SSM_Q + RF_NEMOCHONK_SSM_K, channels, y->v.rows},
            {y->q3_gate, s->gate, RF_NEMOCHONK_SSM_INNER, y->gate.rows},
        };
        if (y->alpha.type == RF_Q8_0 && y->beta.type == RF_Q8_0) {
            const struct rf_matvec_segment q8_segs[2] = {
                {.weights = y->alpha.data,
                 .rows = y->alpha.rows,
                 .y = s->gates,
                 .y_stride = SSM_GATES},
                {.weights = y->beta.data,
                 .rows = y->beta.rows,
                 .y = s->gates + SSM_ALPHA,
                 .y_stride = SSM_GATES},
            };
            LAUNCH(f, rf_nemochonk_q3a_gdp_tokens(q3_segs, 4, q8_segs, 2, HIDDEN, s->x, HIDDEN,
                                                  f->n, s->q3a_scratch, x_prepped, f->stream));
        } else {
            LAUNCH(f, rf_nemochonk_q3a_gdp_tokens(q3_segs, 4, nullptr, 0, HIDDEN, s->x, HIDDEN,
                                                  f->n, s->q3a_scratch, x_prepped, f->stream));
            const struct output ab_outs[] = {
                {&y->alpha, s->gates, SSM_GATES},
                {&y->beta, s->gates + SSM_ALPHA, SSM_GATES},
            };
            products(f, s->x, ab_outs, sizeof ab_outs / sizeof ab_outs[0]);
        }
    } else {
        const struct output outs[] = {
            {&y->q, s->qkv, channels},
            {&y->k, s->qkv + RF_NEMOCHONK_SSM_Q, channels},
            {&y->v, s->qkv + RF_NEMOCHONK_SSM_Q + RF_NEMOCHONK_SSM_K, channels},
            {&y->alpha, s->gates, SSM_GATES},
            {&y->beta, s->gates + SSM_ALPHA, SSM_GATES},
            {&y->gate, s->gate, RF_NEMOCHONK_SSM_INNER},
        };
        products(f, s->x, outs, sizeof outs / sizeof outs[0]);
    }
    for (uint32_t b = 0; b < n_slots; b++) {
        f->sq = &f->seqs[slots[b].seq];
        struct layer_state *st = &f->sq->layers[layer];
        const uint32_t off = offs[b];
        const uint32_t nb = slots[b].n;
        LAUNCH(f, rf_nemochonk_conv(s->qkv + (size_t)off * channels, y->ssm_conv, ring(f, st->conv),
                                    channels, nb, s->mixed + (size_t)off * channels, f->stream));
        gdp_launch_delta_gated(f, y, layer, f->sq, st, off, nb);
    }
    f->sq = &f->seqs[slots[0].seq];
    product(f, &y->o, s->inner, s->out);
}

static void attend_step_batch_slot(struct rf_nemochonk_forward *f,
                                   const struct rf_nemochonk_layer *y, int layer, const float *k,
                                   const float *v, const float *idx_k, const float *idx_w,
                                   const float *idx_q, uint32_t off, uint32_t nb, float scale,
                                   float idx_scale)
{
    struct scratch *s = &f->s;
    const struct sequence *q = f->sq;
    const uint32_t dim = RF_NEMOCHONK_HEAD_DIM;
    if (q->position < q->prefix_len || q->kv == nullptr) {
        f->sq->ok = false;
        return;
    }
    const uint32_t slot = q->position - q->prefix_len;
    const struct kv_layer_ptrs *dst = kv_layer_of(q->kv, layer);
    struct rf_nemochonk_kv_store_args kvs = {
        .k = k + (size_t)off * 2 * dim,
        .v = v + (size_t)off * 2 * dim,
        .idx_k = idx_k + (size_t)off * IDX_DIM,
        .idx_norm = y->index_k_norm,
        .idx_bias = y->index_k_bias,
        .idx_i8_dst = dst->idx_k + (size_t)slot * IDX_DIM,
        .idx_scale_dst = dst->idx_k_scale + slot,
        .dim = dim,
        .idx_dim = IDX_DIM,
        .tokens = nb,
        .norm_eps = f->m->norm_eps,
    };
    if (kv_is_q4(f)) {
        kvs.k_q4_dst = (uint8_t *)dst->k + (size_t)slot * RF_NEMOCHONK_KV_Q4_ROW_BYTES;
        kvs.v_q4_dst = (uint8_t *)dst->v + (size_t)slot * RF_NEMOCHONK_KV_Q4_ROW_BYTES;
    } else {
        kvs.k_dst = (uint16_t *)dst->k + (size_t)slot * dim;
        kvs.v_dst = (uint16_t *)dst->v + (size_t)slot * dim;
    }
    LAUNCH(f, rf_nemochonk_kv_store(&kvs, f->stream));
    const struct rf_nemochonk_kv_view kv = make_kv_view(f, q, layer);
    const struct rf_nemochonk_idx_view iv = make_idx_view(q, layer);
    if (idx_q != nullptr && q->position + nb > IDX_TOP_K) {
        for (uint32_t t0 = 0; t0 < nb; t0 += RF_BATCH_MAX) {
            const uint32_t tn = nb - t0 < RF_BATCH_MAX ? nb - t0 : RF_BATCH_MAX;
            const uint32_t p0 = q->position + 1 + t0;
            const size_t stride = (size_t)p0 + tn - 1;
            const struct rf_nemochonk_indexer_score_args is = {
                .q = idx_q + (size_t)(off + t0) * IDX_Q,
                .keys = iv,
                .weights = idx_w + (size_t)(off + t0) * IDX_HEADS,
                .positions = p0,
                .heads = IDX_HEADS,
                .dim = IDX_DIM,
                .tokens = tn,
                .scale = idx_scale,
                .score_stride = stride,
                .scores = s->idx_scores,
            };
            LAUNCH(f, rf_nemochonk_indexer_score_view(&is, f->stream));
            LAUNCH(f,
                   rf_nemochonk_indexer_select_fast(s->idx_scores, p0, IDX_TOP_K, tn, stride,
                                                    s->idx_sel_scratch, s->idx_visible, f->stream));
            launch_sparse_decode_attn(f, &kv, s->qkv + (size_t)(off + t0) * ATTENTION,
                                      s->idx_visible, p0, IDX_TOP_K, tn, scale,
                                      s->inner + (size_t)(off + t0) * ATTENTION);
        }
        return;
    }
    for (uint32_t t0 = 0; t0 < nb; t0 += RF_BATCH_MAX) {
        const uint32_t tn = nb - t0 < RF_BATCH_MAX ? nb - t0 : RF_BATCH_MAX;
        if (use_wmma_attn(f)) {
            const struct rf_nemochonk_attention_wmma_args wa = {
                .q = s->qkv + (size_t)(off + t0) * ATTENTION,
                .kv = kv,
                .positions = q->position + 1 + t0,
                .tokens = tn,
                .scale = scale,
                .scratch = s->scores,
                .out = s->inner + (size_t)(off + t0) * ATTENTION,
            };
            LAUNCH(f, rf_nemochonk_attention_wmma(&wa, f->stream));
        } else {
            LAUNCH(f, rf_nemochonk_attention(
                          s->qkv + (size_t)(off + t0) * ATTENTION, (const uint16_t *)kv.k,
                          (const uint16_t *)kv.v, q->position + 1 + t0, RF_NEMOCHONK_HEADS, dim, tn,
                          scale, s->scores, s->inner + (size_t)(off + t0) * ATTENTION, f->stream));
        }
    }
}

static void attention_step_batch(struct rf_nemochonk_forward *f, const struct rf_nemochonk_layer *y,
                                 int layer, const struct rf_nemochonk_batch_slot *slots,
                                 const uint32_t *offs, uint32_t n_slots)
{
    struct scratch *s = &f->s;
    const uint32_t dim = RF_NEMOCHONK_HEAD_DIM;
    const uint32_t total = f->n;
    bool any_sparse = false;
    for (uint32_t b = 0; b < n_slots; b++) {
        if (f->seqs[slots[b].seq].position + slots[b].n > IDX_TOP_K) {
            any_sparse = true;
        }
    }
    float *k = s->qkv + (size_t)total * ATTENTION;
    float *v = k + dim;
    float *idx_k = k + (size_t)total * 2 * dim;
    float *idx_w = idx_k + (size_t)total * IDX_DIM;
    const struct output outs[5] = {
        {&y->q, s->qkv, ATTENTION},         {&y->k, k, (size_t)2 * dim},
        {&y->v, v, (size_t)2 * dim},        {&y->index_k, idx_k, IDX_DIM},
        {&y->index_proj, idx_w, IDX_HEADS},
    };
    products(f, s->x, outs, any_sparse ? 5 : 4);

    float *idx_q = nullptr;
    if (any_sparse) {
        float *idx_q_in = s->mixed;
        idx_q = idx_q_in + (size_t)total * HIDDEN;
        LAUNCH(f, rf_layer_norm(s->x, y->index_q_norm, y->index_q_bias, total, HIDDEN,
                                f->m->norm_eps, idx_q_in, nullptr, f->stream));
        product(f, &y->index_q, idx_q_in, idx_q);
    }

    const float scale = 1.0f / sqrtf((float)dim);
    const float idx_scale = 1.0f / sqrtf((float)IDX_Q);
    for (uint32_t b = 0; b < n_slots; b++) {
        f->sq = &f->seqs[slots[b].seq];
        attend_step_batch_slot(f, y, layer, k, v, idx_k, idx_w, idx_q, offs[b], slots[b].n, scale,
                               idx_scale);
    }
    f->sq = &f->seqs[slots[0].seq];
    product(f, &y->o, s->inner, s->out);
}

static void block_step_batch(struct rf_nemochonk_forward *f, int layer,
                             const struct rf_nemochonk_batch_slot *slots, const uint32_t *offs,
                             uint32_t n_slots)
{
    const struct rf_nemochonk_layer *y = &f->m->layers[layer];
    struct scratch *s = &f->s;
    const struct rf_nemochonk_read reads[] = {
        {.weights = y->hc_attn.read, .norm = y->attn_norm, .y = s->x},
        {.weights = y->hc_moe_read, .norm = y->pre_exp_norm, .y = s->shortcut},
    };
    const uint32_t n_reads = y->ffn == RF_NEMOCHONK_FFN_MOE ? 2U : 1U;
    const bool prep_q3 = gdp_uses_q3a(f, y);
    if (prep_q3) {
        LAUNCH(f, rf_nemochonk_hc_read_norm_q3a(s->streams, HIDDEN, f->n, f->m->rms_eps, reads,
                                                n_reads, s->q3a_scratch, f->stream));
    } else {
        read_streams(f, s->streams, f->n, reads, n_reads);
    }
    if (has_dflash(f) && layer > 0) {
        dflash_capture(f, (uint32_t)(layer - 1), s->x);
    }
    if (y->attention) {
        attention_step_batch(f, y, layer, slots, offs, n_slots);
    } else {
        gdp_step_batch(f, y, layer, slots, offs, n_slots, prep_q3);
    }
    write_streams(f, &y->hc_attn, s->out);
    if (y->ffn != RF_NEMOCHONK_FFN_NONE) {
        const struct rf_nemochonk_read read = {
            .weights = y->hc_ffn.read, .norm = y->ffn_norm, .y = s->x};
        read_streams(f, s->streams, f->n, &read, 1);
        if (y->ffn == RF_NEMOCHONK_FFN_MOE) {
            moe(f, y, layer, &y->hc_ffn);
        } else {
            dense_ffn(f, y);
        }
    }
}

static bool validate_nemochonk_step_batch(const struct rf_nemochonk_forward *f,
                                          const struct rf_nemochonk_batch_slot *slots,
                                          uint32_t n_slots, int32_t *all_tokens, uint32_t *offs,
                                          uint32_t *total_out, bool *any_logits, bool *any_argmax)
{
    uint32_t total = 0;
    const uint32_t max_tok =
        f->s.tokens < RF_NEMOCHONK_BATCH_MAX ? f->s.tokens : RF_NEMOCHONK_BATCH_MAX;
    for (uint32_t b = 0; b < n_slots; b++) {
        if (slots[b].seq >= f->n_seqs || slots[b].tokens == nullptr || slots[b].n == 0 ||
            slots[b].n > max_tok - total) {
            return false;
        }
        for (uint32_t j = 0; j < b; j++) {
            if (slots[j].seq == slots[b].seq) {
                return false;
            }
        }
        const struct sequence *q = &f->seqs[slots[b].seq];
        if (!q->ok || slots[b].n > f->o.max_context - q->position) {
            return false;
        }
        for (uint32_t i = 0; i < slots[b].n; i++) {
            if (slots[b].tokens[i] < 0 || slots[b].tokens[i] >= RF_NEMOCHONK_VOCAB) {
                return false;
            }
            all_tokens[total + i] = slots[b].tokens[i];
        }
        offs[b] = total;
        total += slots[b].n;
        *any_logits = *any_logits || slots[b].logits != nullptr;
        *any_argmax = *any_argmax || slots[b].argmax != nullptr;
    }
    *total_out = total;
    return true;
}

static void drafter_finish_step_batch(struct rf_nemochonk_forward *f,
                                      const struct rf_nemochonk_batch_slot *slots,
                                      const uint32_t *offs, uint32_t n_slots, uint32_t total)
{
    struct scratch *s = &f->s;
    const struct rf_nemochonk_read head_read = {
        .weights = f->m->hc_head_read, .norm = f->m->output_norm, .y = s->x};
    read_streams(f, s->streams, total, &head_read, 1);

    if (has_mtp(f)) {
        for (uint32_t b = 0; b < n_slots; b++) {
            const struct sequence *q = &f->seqs[slots[b].seq];
            LAUNCH(f, hipMemcpyAsync(q->h_rows + (size_t)(q->position + 1 - q->mpos) * HIDDEN,
                                     s->x + (size_t)offs[b] * HIDDEN,
                                     (size_t)slots[b].n * HIDDEN * sizeof(float),
                                     hipMemcpyDeviceToDevice, f->stream));
        }
    } else if (has_dflash(f)) {
        dflash_capture(f, RF_NEMOCHONK_LAYERS - 1, s->x);
        for (uint32_t b = 0; b < n_slots; b++) {
            const struct sequence *q = &f->seqs[slots[b].seq];
            const uint32_t df_off = q->position - q->df_injected;
            LAUNCH(f, hipMemcpyAsync(q->df_pending + (size_t)df_off * DF_FEATURES,
                                     s->df.features + (size_t)offs[b] * DF_FEATURES,
                                     (size_t)slots[b].n * DF_FEATURES * sizeof(float),
                                     hipMemcpyDeviceToDevice, f->stream));
        }
    }
}

static void output_nemochonk_step_batch(struct rf_nemochonk_forward *f,
                                        const struct rf_nemochonk_batch_slot *slots,
                                        const uint32_t *offs, uint32_t n_slots, uint32_t total,
                                        bool any_logits, bool any_argmax)
{
    struct scratch *s = &f->s;
    drafter_finish_step_batch(f, slots, offs, n_slots, total);
    if (!any_logits && !any_argmax) {
        return;
    }
    const bool use_screen = can_screen_head(f, total, any_logits, any_argmax);
    const bool want_sparse = use_screen && any_logits && f->sparse_logits != nullptr;
    if (use_screen) {
        const float margin = !any_logits ? 0.0f : f->screen_margin;
        screen_head_rows(f, s->x, total, margin, want_sparse, nullptr);
    } else {
        clear_sparse_range(f, total);
        product(f, &f->m->output, s->x, s->logits);
    }
    if (any_argmax) {
        LAUNCH(f, rf_argmax_rows(s->logits, total, RF_NEMOCHONK_VOCAB, RF_NEMOCHONK_VOCAB,
                                 s->argmax, f->stream));
    }
    for (uint32_t b = 0; b < n_slots; b++) {
        if (slots[b].logits != nullptr &&
            !(want_sparse && range_has_sparse(f, offs[b], slots[b].n))) {
            LAUNCH(f,
                   hipMemcpyAsync(slots[b].logits, s->logits + (size_t)offs[b] * RF_NEMOCHONK_VOCAB,
                                  (size_t)slots[b].n * RF_NEMOCHONK_VOCAB * sizeof(float),
                                  hipMemcpyDeviceToHost, f->stream));
        }
        if (slots[b].argmax != nullptr) {
            LAUNCH(f, hipMemcpyAsync(slots[b].argmax, s->argmax + offs[b],
                                     (size_t)slots[b].n * sizeof(int32_t), hipMemcpyDeviceToHost,
                                     f->stream));
        }
    }
}

bool rf_nemochonk_forward_step_batch(struct rf_nemochonk_forward *f,
                                     const struct rf_nemochonk_batch_slot *slots, uint32_t n_slots)
{
    if (f == nullptr || slots == nullptr || n_slots == 0 || n_slots > RF_NEMOCHONK_BATCH_MAX) {
        return false;
    }
    struct sequence *const prev_sq = f->sq;
    if (n_slots == 1) {
        if (slots[0].seq >= f->n_seqs) {
            return false;
        }
        f->sq = &f->seqs[slots[0].seq];
        const bool ok = rf_nemochonk_forward_batch(f, slots[0].tokens, slots[0].n, slots[0].logits,
                                                   slots[0].argmax);
        f->sq = prev_sq;
        return ok;
    }

    int32_t all_tokens[RF_NEMOCHONK_BATCH_MAX] = {0};
    uint32_t offs[RF_NEMOCHONK_BATCH_MAX];
    uint32_t total = 0;
    bool any_logits = false;
    bool any_argmax = false;
    if (!validate_nemochonk_step_batch(f, slots, n_slots, all_tokens, offs, &total, &any_logits,
                                       &any_argmax)) {
        return false;
    }
    for (uint32_t b = 0; b < n_slots; b++) {
        f->sq = &f->seqs[slots[b].seq];
        if (!ensure_kv_cap(f, f->sq->position + slots[b].n) ||
            !drafter_prepare_run(f, slots[b].tokens, slots[b].n)) {
            f->sq = prev_sq;
            return false;
        }
    }

    f->sq = &f->seqs[slots[0].seq];
    f->exact_batch = true;
    f->n = total;
    if (!embed(f, all_tokens)) {
        f->exact_batch = false;
        f->sq = prev_sq;
        return false;
    }
    for (int layer = 0; layer < RF_NEMOCHONK_LAYERS; layer++) {
        block_step_batch(f, layer, slots, offs, n_slots);
    }
    output_nemochonk_step_batch(f, slots, offs, n_slots, total, any_logits, any_argmax);

    LAUNCH(f, hipStreamSynchronize(f->stream));
    bool all_ok = true;
    for (uint32_t b = 0; b < n_slots; b++) {
        all_ok = all_ok && f->seqs[slots[b].seq].ok;
    }
    for (uint32_t b = 0; b < n_slots; b++) {
        struct sequence *q = &f->seqs[slots[b].seq];
        if (all_ok) {
            q->rewindable = slots[b].n < f->slots;
            q->last_is_tree = false;
            q->last_position = q->position;
            q->last_slot = q->slot;
            q->last_n = slots[b].n;
            q->position += slots[b].n;
            q->slot = (q->slot + slots[b].n) % f->slots;
        } else {
            q->ok = false;
        }
    }
    f->exact_batch = false;
    f->sq = prev_sq;
    return all_ok;
}

bool rf_nemochonk_forward_batch_tree(struct rf_nemochonk_forward *f, const int32_t *tokens,
                                     const int8_t *parents, uint32_t n, float *logits,
                                     int32_t *argmax)
{
    if (tokens == nullptr || parents == nullptr || n == 0 || n > RF_BATCH_MAX || parents[0] != -1) {
        return false;
    }
    struct rf_nemochonk_tree tree = {.first = 0};
    tree.parent[0] = -1;
    for (uint32_t i = 1; i < n; i++) {
        if (parents[i] < 0 || (uint32_t)parents[i] >= i) {
            return false;
        }
        tree.parent[i] = parents[i];
    }
    f->tree = &tree;
    f->exact_batch = true;
    const bool ok = run(f, tokens, n, true, logits, argmax);
    f->exact_batch = false;
    f->tree = nullptr;
    if (ok) {
        memcpy(f->sq->last_parents, parents, n * sizeof *parents);
        f->sq->last_is_tree = true;
    }
    return ok;
}

static bool materialize_delta_target(struct rf_nemochonk_forward *f, struct sequence *q,
                                     uint32_t base_tok, const uint8_t *steps, uint32_t n_steps,
                                     uint32_t target_tok)
{
    struct rf_nemochonk_delta_replay_args ra = {
        .state_base = q->state,
        .log_base = q->delta_log,
        .slot_stride = f->slot_bytes / sizeof(float),
        .layer_log_stride = f->delta_layer_log_floats,
        .n_layers = f->n_gdp_layers,
        .n_steps = n_steps,
        .heads = RF_NEMOCHONK_SSM_HEADS,
        .from_slot = (q->last_slot + 1U + base_tok) % f->slots,
        .to_slot = (q->last_slot + 1U + target_tok) % f->slots,
    };
    memcpy(ra.layer_delta_offs, f->gdp_delta_offs, f->n_gdp_layers * sizeof *ra.layer_delta_offs);
    memcpy(ra.step_tokens, steps, n_steps * sizeof *ra.step_tokens);
    LAUNCH(f, rf_nemochonk_delta_replay(&ra, f->stream));
    if (q->ok) {
        q->delta_have_mask |= 1U << target_tok;
    }
    return q->ok;
}

static bool keep_tree_replay_delta(struct rf_nemochonk_forward *f, struct sequence *q,
                                   const uint32_t *path, uint32_t keep)
{
    const uint32_t target = path[keep - 1U];
    if (f->n_gdp_layers == 0 || q->delta_log == nullptr ||
        (q->delta_have_mask & (1U << target)) != 0U) {
        return true;
    }
    uint32_t m = keep - 1U;
    while (m > 0U && (q->delta_have_mask & (1U << path[m])) == 0U) {
        m--;
    }
    uint8_t steps[RF_NEMOCHONK_DELTA_REPLAY_STEPS_MAX] = {0};
    const uint32_t n_steps = keep - 1U - m;
    for (uint32_t k = 0; k < n_steps; k++) {
        steps[k] = (uint8_t)path[m + 1U + k];
    }
    return materialize_delta_target(f, q, path[m], steps, n_steps, target);
}

bool rf_nemochonk_forward_keep_tree(struct rf_nemochonk_forward *f, const uint32_t *path,
                                    uint32_t keep, uint32_t n)
{
    struct sequence *q = f->sq;
    if (!q->ok || !q->rewindable || !q->last_is_tree || path == nullptr || n != q->last_n ||
        keep == 0 || keep > n || path[0] != 0) {
        return false;
    }
    for (uint32_t i = 1; i < keep; i++) {
        if (path[i] <= path[i - 1] || path[i] >= n ||
            q->last_parents[path[i]] != (int8_t)path[i - 1]) {
            return false;
        }
    }
    if (!keep_tree_replay_delta(f, q, path, keep)) {
        return false;
    }
    const hipMemcpyKind kind = hipMemcpyDeviceToDevice;
    const size_t kv_row = kv_row_bytes(f);
    const size_t idx_row = IDX_DIM * sizeof(int8_t);
    for (uint32_t i = 1; i < keep; i++) {
        if (path[i] == i) {
            continue;
        }
        const uint32_t dst_pos = q->last_position + i;
        const uint32_t src_pos = q->last_position + path[i];
        const uint32_t dst_slot = dst_pos - q->prefix_len;
        const uint32_t src_slot = src_pos - q->prefix_len;
        for (int l = 0; l < RF_NEMOCHONK_LAYERS; l++) {
            if (!f->m->layers[l].attention) {
                continue;
            }
            const struct kv_layer_ptrs *st = &q->kv->layers[l];
            LAUNCH(f, hipMemcpyAsync((uint8_t *)st->k + (size_t)dst_slot * kv_row,
                                     (const uint8_t *)st->k + (size_t)src_slot * kv_row, kv_row,
                                     kind, f->stream));
            LAUNCH(f, hipMemcpyAsync((uint8_t *)st->v + (size_t)dst_slot * kv_row,
                                     (const uint8_t *)st->v + (size_t)src_slot * kv_row, kv_row,
                                     kind, f->stream));
            LAUNCH(f, hipMemcpyAsync(st->idx_k + (size_t)dst_slot * IDX_DIM,
                                     st->idx_k + (size_t)src_slot * IDX_DIM, idx_row, kind,
                                     f->stream));
            LAUNCH(f, hipMemcpyAsync(st->idx_k_scale + dst_slot, st->idx_k_scale + src_slot,
                                     sizeof(float), kind, f->stream));
        }
        if (has_mtp(f)) {
            q->tokens[dst_pos] = q->tokens[src_pos];
            const size_t base_h = (size_t)(q->last_position + 1U - q->mpos);
            LAUNCH(f, hipMemcpyAsync(q->h_rows + (base_h + i) * HIDDEN,
                                     q->h_rows + (base_h + path[i]) * HIDDEN,
                                     HIDDEN * sizeof(float), kind, f->stream));
        } else if (has_dflash(f)) {
            const size_t base_df = (size_t)(q->last_position - q->df_injected);
            LAUNCH(f, hipMemcpyAsync(q->df_pending + (base_df + i) * DF_FEATURES,
                                     q->df_pending + (base_df + path[i]) * DF_FEATURES,
                                     DF_FEATURES * sizeof(float), kind, f->stream));
        }
    }
    q->slot = (q->last_slot + 1U + path[keep - 1]) % f->slots;
    q->position = q->last_position + keep;
    q->rewindable = false;
    q->last_is_tree = false;
    return q->ok;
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
    /* Catch up MTP's KV cache during multi-token prefill (KV-only, skipping block-40 MoE and DSA)
     * so the first decode step or draft round never stalls on a deferred 4096-token catch_up. */
    if (has_mtp(f) && f->sq->ok && f->sq->mpos < f->sq->position && n > RF_NEMOCHONK_BATCH_MAX &&
        f->o.trace == nullptr && !f->o.llama_rounding) {
        f->sq->rewindable = false;
        catch_up(f);
        LAUNCH(f, hipStreamSynchronize(f->stream));
    }
    return f->sq->ok;
}

/* n pre-computed embedding rows at the next positions; output for the last. */
static bool run_embd(struct rf_nemochonk_forward *f, const float *embd, uint32_t n, float *logits,
                     int32_t *argmax)
{
    struct sequence *q = f->sq;
    if (!q->ok || embd == nullptr || n == 0 || n > f->s.tokens ||
        n > f->o.max_context - q->position) {
        return false;
    }
    if (!ensure_kv_cap(f, q->position + n)) {
        return false;
    }
    if (has_mtp(f)) {
        catch_up(f);
        if (!q->ok) {
            return false;
        }
    } else if (has_dflash(f)) {
        dflash_flush(f);
        if (!q->ok) {
            return false;
        }
    }
    f->n = n;
    embed_from_rows(f, embd);
    for (int layer = 0; layer < RF_NEMOCHONK_LAYERS; layer++) {
        block(f, layer);
    }
    if (has_mtp(f)) {
        const struct rf_nemochonk_read read = {
            .weights = f->m->hc_head_read, .norm = f->m->output_norm, .y = q->h_rows + HIDDEN};
        read_streams(f, f->s.streams, n, &read, 1);
    } else if (has_dflash(f)) {
        const struct rf_nemochonk_read read = {
            .weights = f->m->hc_head_read, .norm = f->m->output_norm, .y = f->s.x};
        read_streams(f, f->s.streams, n, &read, 1);
        dflash_capture(f, RF_NEMOCHONK_LAYERS - 1, f->s.x);
    }
    float *head_x = has_mtp(f) ? (q->h_rows + HIDDEN) : nullptr;
    output(f, 1, head_x, logits, argmax);
    if (has_mtp(f)) {
        mtp_pass(f, nullptr, embd, n, q->position, q->h_rows, nullptr, 0, 0, MTP_NO_PICK);
        LAUNCH(f, hipMemcpyAsync(q->h_rows, q->h_rows + (size_t)n * HIDDEN, HIDDEN * sizeof(float),
                                 hipMemcpyDeviceToDevice, f->stream));
    } else if (has_dflash(f)) {
        dflash_inject_buf(f, f->s.df.features, q->position, n);
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (q->ok) {
        q->rewindable = false;
        q->position += n;
        q->slot = (q->slot + n) % f->slots;
        if (has_mtp(f)) {
            q->mpos = q->position;
        } else if (has_dflash(f)) {
            q->df_injected = q->position;
        }
    }
    return q->ok;
}

bool rf_nemochonk_forward_embd(struct rf_nemochonk_forward *f, const float *embd, size_t n,
                               float *logits, int32_t *argmax)
{
    if (embd == nullptr || n == 0) {
        return false;
    }
    for (size_t at = 0; at < n;) {
        const size_t left = n - at;
        const uint32_t take = left < f->s.tokens ? (uint32_t)left : f->s.tokens;
        const bool last = take == left;
        if (!run_embd(f, embd + at * HIDDEN, take, last ? logits : nullptr,
                      last ? argmax : nullptr)) {
            return false;
        }
        at += take;
    }
    return true;
}

/* ------------------------------------------------------------------- state */

bool rf_nemochonk_forward_drafts(const struct rf_nemochonk_forward *f)
{
    return f->o.drafter;
}

bool rf_nemochonk_forward_has_mtp(const struct rf_nemochonk_forward *f)
{
    return has_mtp(f);
}

uint32_t rf_nemochonk_forward_position(const struct rf_nemochonk_forward *f)
{
    return f->sq->position;
}

bool rf_nemochonk_forward_use(struct rf_nemochonk_forward *f, uint32_t sequence)
{
    if (sequence >= f->n_seqs) {
        return false;
    }
    f->sq = &f->seqs[sequence];
    return true;
}

uint32_t rf_nemochonk_forward_sequences(const struct rf_nemochonk_forward *f)
{
    return f->n_seqs;
}

bool rf_nemochonk_forward_rewind(struct rf_nemochonk_forward *f, uint32_t keep)
{
    struct sequence *q = f->sq;
    if (!q->ok || !q->rewindable || q->last_is_tree || keep == 0 || keep > q->last_n) {
        return false;
    }
    const uint32_t target = keep - 1U;
    if (f->n_gdp_layers > 0 && q->delta_log != nullptr &&
        (q->delta_have_mask & (1U << target)) == 0U) {
        uint32_t base = target;
        while (base > 0U && (q->delta_have_mask & (1U << base)) == 0U) {
            base--;
        }
        uint8_t steps[RF_NEMOCHONK_DELTA_REPLAY_STEPS_MAX] = {0};
        const uint32_t n_steps = target - base;
        for (uint32_t k = 0; k < n_steps; k++) {
            steps[k] = (uint8_t)(base + 1U + k);
        }
        if (!materialize_delta_target(f, q, base, steps, n_steps, target)) {
            return false;
        }
    }
    q->position = q->last_position + keep;
    q->slot = (q->last_slot + keep) % f->slots;
    q->last_n = keep; /* as if it had been a pass of those alone: no rewind takes more */
    return true;
}

/* The current slot of the states. */
static void *state_slot(const struct rf_nemochonk_forward *f)
{
    return (uint8_t *)f->sq->state + (size_t)f->sq->slot * f->slot_bytes;
}

bool rf_nemochonk_forward_reset(struct rf_nemochonk_forward *f)
{
    struct sequence *q = f->sq;
    /* after a failed call too: nothing of what it left is kept */
    slab_release(q->prefix_kv);
    q->prefix_kv = nullptr;
    q->prefix_len = 0;
    q->slot = 0;
    q->rewindable = false;
    q->mpos = 0;
    q->df_injected = 0;
    for (uint32_t i = 0; i < q->n_context; i++) {
        q->in_context[q->context_ids[i]] = false;
    }
    q->n_context = 0;
    q->ok = RF_HIP_CHECK(hipMemsetAsync(q->state, 0, f->slot_bytes, f->stream)) &&
            (q->h_rows == nullptr || /* the hidden state before position 0 */
             RF_HIP_CHECK(hipMemsetAsync(q->h_rows, 0, HIDDEN * sizeof(float), f->stream))) &&
            RF_HIP_CHECK(hipStreamSynchronize(f->stream));
    q->position = 0;
    for (int k = 0; k < RF_NEMOCHONK_SNAPSHOTS; k++) {
        q->snaps[k].position = UINT32_MAX;
    }
    return q->ok;
}

/* The states to snapshot sn (to_snapshot) or back from it. */
static void copy_snapshot(struct rf_nemochonk_forward *f, const struct snapshot *sn,
                          bool to_snapshot)
{
    struct sequence *q = f->sq;
    void *to = to_snapshot ? sn->state : state_slot(f);
    const void *from = to_snapshot ? state_slot(f) : sn->state;
    LAUNCH(f, hipMemcpyAsync(to, from, f->slot_bytes, hipMemcpyDeviceToDevice, f->stream));
    if (has_mtp(f)) { /* the drafter has taken every token (save): row 0 is the last's */
        LAUNCH(f, hipMemcpyAsync(to_snapshot ? sn->h : q->h_rows, to_snapshot ? q->h_rows : sn->h,
                                 HIDDEN * sizeof(float), hipMemcpyDeviceToDevice, f->stream));
    } else if (has_dflash(f)) {
        const size_t ring_bytes = (size_t)DF_RING * DF_KV * sizeof(uint16_t);
        for (uint32_t il = 0; il < DF_LAYERS; il++) {
            LAUNCH(f, hipMemcpyAsync(to_snapshot ? sn->df_k[il] : q->df_k[il],
                                     to_snapshot ? q->df_k[il] : sn->df_k[il], ring_bytes,
                                     hipMemcpyDeviceToDevice, f->stream));
            LAUNCH(f, hipMemcpyAsync(to_snapshot ? sn->df_v[il] : q->df_v[il],
                                     to_snapshot ? q->df_v[il] : sn->df_v[il], ring_bytes,
                                     hipMemcpyDeviceToDevice, f->stream));
        }
    }
    /* the snapshot is of the whole pass: a rewind after it would leave it holding tokens that
     * went; after a restore the last pass is not the model's */
    q->rewindable = false;
    LAUNCH(f, hipStreamSynchronize(f->stream));
}

bool rf_nemochonk_forward_save(struct rf_nemochonk_forward *f, uint32_t snapshot)
{
    struct sequence *q = f->sq;
    if (!q->ok || snapshot >= RF_NEMOCHONK_SNAPSHOTS) {
        return false;
    }
    struct snapshot *sn = &q->snaps[snapshot];
    catch_up(f);
    dflash_flush(f);
    copy_snapshot(f, sn, true);
    sn->position = q->ok ? q->position : UINT32_MAX;
    return q->ok;
}

static bool trim_prefix_kv(struct rf_nemochonk_forward *f, struct sequence *q, uint32_t pos)
{
    if (pos >= q->prefix_len) {
        return true;
    }
    const uint32_t align = RF_NEMOCHONK_ATTENTION_TILE;
    const uint32_t new_pfx = (pos / align) * align;
    const uint32_t rem = pos - new_pfx;
    if (rem > 0) {
        if (q->kv == nullptr || q->kv->cap < rem) {
            const uint32_t cap = rem > KV_INIT_CAP ? rem : initial_kv_cap(f->o.max_context);
            struct nemochonk_kv_slab *tail = slab_alloc(f, cap);
            if (tail == nullptr) {
                q->ok = false;
                return false;
            }
            slab_release(q->kv);
            q->kv = tail;
        }
        copy_slab_range(f, q->kv, 0, q->prefix_kv, new_pfx, rem, has_mtp(f) ? rem : 0U);
    }
    q->prefix_len = new_pfx;
    if (new_pfx == 0) {
        slab_release(q->prefix_kv);
        q->prefix_kv = nullptr;
    }
    return true;
}

bool rf_nemochonk_forward_restore(struct rf_nemochonk_forward *f, uint32_t snapshot)
{
    struct sequence *q = f->sq;
    if (!q->ok || snapshot >= RF_NEMOCHONK_SNAPSHOTS) {
        return false;
    }
    const struct snapshot *sn = &q->snaps[snapshot];
    if (sn->position == UINT32_MAX || sn->position > q->position) {
        return false;
    }
    if (!trim_prefix_kv(f, q, sn->position)) {
        return false;
    }
    copy_snapshot(f, sn, false);
    q->position = sn->position;
    q->mpos = has_mtp(f) ? sn->position : 0U;
    q->df_injected = has_dflash(f) ? sn->position : 0U;
    for (int k = 0; k < RF_NEMOCHONK_SNAPSHOTS; k++) { /* those after it are of what went */
        if (q->snaps[k].position != UINT32_MAX && q->snaps[k].position > q->position) {
            q->snaps[k].position = UINT32_MAX;
        }
    }
    return q->ok;
}

uint32_t rf_nemochonk_forward_saved(const struct rf_nemochonk_forward *f, uint32_t snapshot)
{
    return snapshot < RF_NEMOCHONK_SNAPSHOTS ? f->sq->snaps[snapshot].position : UINT32_MAX;
}

/* Shares src's MQA + MTP KV prefix [0 .. shared) via refcounted nemochonk_kv_slab (0-copy for
 * shared prefixes aligned to RF_NEMOCHONK_ATTENTION_TILE = 64) and copies only the private tail
 * into dst->kv. Falls back to flat copy when !use_wmma_attn(f) (llama_rounding/trace). */
static bool clone_kv_shared(struct rf_nemochonk_forward *f, struct sequence *dst,
                            struct sequence *src)
{
    slab_release(dst->prefix_kv);
    dst->prefix_kv = nullptr;
    dst->prefix_len = 0;

    const uint32_t src_mtp = has_mtp(f) ? src->mpos : 0U;
    if (src->position == 0 && src_mtp == 0) {
        return true;
    }
    const uint32_t align = RF_NEMOCHONK_ATTENTION_TILE;
    if (use_wmma_attn(f) && src->prefix_len == 0 && src->position >= align) {
        const uint32_t shared = (src->position / align) * align;
        const uint32_t rem_main = src->position - shared;
        const uint32_t rem_mtp = has_mtp(f) && src->mpos > shared ? src->mpos - shared : 0U;
        uint32_t tail_cap = initial_kv_cap(f->o.max_context);
        if (tail_cap < rem_main) {
            tail_cap = rem_main;
        }
        struct nemochonk_kv_slab *src_tail = slab_alloc(f, tail_cap);
        if (src_tail == nullptr) {
            dst->ok = false;
            return false;
        }
        if (rem_main > 0 || rem_mtp > 0) {
            copy_slab_range(f, src_tail, 0, src->kv, shared, rem_main, rem_mtp);
        }
        src->prefix_kv = src->kv;
        src->prefix_len = shared;
        src->kv = src_tail;
    }
    if (src->prefix_len > 0) {
        dst->prefix_kv = src->prefix_kv;
        dst->prefix_kv->refcount++;
        dst->prefix_len = src->prefix_len;
    }
    const uint32_t tail_main =
        src->position > dst->prefix_len ? src->position - dst->prefix_len : 0;
    const uint32_t tail_mtp = src_mtp > dst->prefix_len ? src_mtp - dst->prefix_len : 0;
    const uint32_t need = src->position > src_mtp ? src->position : src_mtp;
    if (tail_main > 0 || tail_mtp > 0) {
        if (!ensure_kv_cap(f, need)) {
            return false;
        }
        copy_slab_range(f, dst->kv, 0, src->kv, 0, tail_main, tail_mtp);
    }
    return true;
}

bool rf_nemochonk_forward_clone(struct rf_nemochonk_forward *f, uint32_t from)
{
    if (from >= f->n_seqs || !f->seqs[from].ok) {
        return false;
    }
    struct sequence *src = &f->seqs[from];
    struct sequence *dst = f->sq;
    if (src == dst) {
        return true;
    }
    /* Catch up MTP / flush DFlash on src so main & drafter share the exact same prefix_len. */
    if (has_mtp(f) && src->mpos < src->position) {
        f->sq = src;
        catch_up(f);
        f->sq = dst;
        if (!src->ok) {
            return false;
        }
    } else if (has_dflash(f) && src->df_injected < src->position) {
        f->sq = src;
        dflash_flush(f);
        f->sq = dst;
        if (!src->ok) {
            return false;
        }
    }
    dst->ok = true; /* whatever a failed call left in it is written over */
    dst->position = 0;
    dst->mpos = 0;
    dst->df_injected = 0;
    if (!clone_kv_shared(f, dst, src)) {
        return false;
    }
    LAUNCH(f, hipMemcpyAsync(dst->device, src->device, f->seq_bytes, hipMemcpyDeviceToDevice,
                             f->stream));
    LAUNCH(f, hipStreamSynchronize(f->stream));
    dst->position = src->position;
    dst->slot = src->slot;
    dst->mpos = src->mpos;
    dst->df_injected = src->df_injected;
    dst->rewindable = false;
    for (int k = 0; k < RF_NEMOCHONK_SNAPSHOTS; k++) {
        dst->snaps[k].position = src->snaps[k].position;
    }
    if (f->o.drafter) {
        if (has_mtp(f)) {
            memcpy(dst->tokens, src->tokens, (size_t)src->position * sizeof *dst->tokens);
        }
        memcpy(dst->context_ids, src->context_ids,
               (size_t)src->n_context * sizeof *dst->context_ids);
        memcpy(dst->in_context, src->in_context, RF_NEMOCHONK_VOCAB * sizeof *dst->in_context);
        dst->n_context = src->n_context;
    }
    return dst->ok;
}

struct nemochonk_state_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t pos;
    uint32_t n_context;
    uint32_t has_drafter;
    uint32_t draft_vocab;
    uint32_t draft_context;
    uint32_t kv_q4;
};

static constexpr uint32_t nemochonk_state_magic = 0x4E434B56u; /* "NCKV" */

static bool io_device(struct rf_kvcache_io *io, void *ptr, size_t bytes, hipStream_t stream,
                      bool save)
{
    return save ? rf_gpu_save_device(io, ptr, bytes, stream)
                : rf_gpu_load_device(io, ptr, bytes, stream);
}

static bool save_split_device(struct rf_kvcache_io *io, const void *pfx_ptr, size_t pfx_bytes,
                              const void *tail_ptr, size_t tail_bytes, hipStream_t stream)
{
    if (pfx_bytes > 0 && !rf_gpu_save_device(io, pfx_ptr, pfx_bytes, stream)) {
        return false;
    }
    if (tail_bytes > 0 && !rf_gpu_save_device(io, tail_ptr, tail_bytes, stream)) {
        return false;
    }
    return true;
}

static bool nemochonk_io_kv_layer(const struct rf_nemochonk_forward *f, struct rf_kvcache_io *io,
                                  const struct sequence *q, int layer, uint32_t pos, bool save)
{
    const size_t rb = kv_row_bytes(f);
    const size_t ib = IDX_DIM * sizeof(int8_t);
    const size_t sb = sizeof(float);
    const struct kv_layer_ptrs *tail = kv_layer_of(q->kv, layer);
    if (tail == nullptr) {
        return false;
    }
    if (!save) {
        return rf_gpu_load_device(io, tail->k, (size_t)pos * rb, f->stream) &&
               rf_gpu_load_device(io, tail->v, (size_t)pos * rb, f->stream) &&
               rf_gpu_load_device(io, tail->idx_k, (size_t)pos * ib, f->stream) &&
               rf_gpu_load_device(io, tail->idx_k_scale, (size_t)pos * sb, f->stream);
    }
    const uint32_t pfx = q->prefix_len;
    const uint32_t rem = pos - pfx;
    const struct kv_layer_ptrs *p = pfx > 0 ? kv_layer_of(q->prefix_kv, layer) : nullptr;
    if (pfx > 0 && p == nullptr) {
        return false;
    }
    const void *pk = p != nullptr ? p->k : nullptr;
    const void *pv = p != nullptr ? p->v : nullptr;
    const void *pik = p != nullptr ? p->idx_k : nullptr;
    const void *pis = p != nullptr ? p->idx_k_scale : nullptr;
    return save_split_device(io, pk, (size_t)pfx * rb, tail->k, (size_t)rem * rb, f->stream) &&
           save_split_device(io, pv, (size_t)pfx * rb, tail->v, (size_t)rem * rb, f->stream) &&
           save_split_device(io, pik, (size_t)pfx * ib, tail->idx_k, (size_t)rem * ib, f->stream) &&
           save_split_device(io, pis, (size_t)pfx * sb, tail->idx_k_scale, (size_t)rem * sb,
                             f->stream);
}

static bool nemochonk_io_kv(const struct rf_nemochonk_forward *f, struct rf_kvcache_io *io,
                            const struct sequence *q, uint32_t pos, bool save)
{
    for (int i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
        if (!f->m->layers[i].attention) {
            continue;
        }
        if (!nemochonk_io_kv_layer(f, io, q, i, pos, save)) {
            return false;
        }
    }
    return true;
}

static bool nemochonk_io_mtp(struct rf_nemochonk_forward *f, struct rf_kvcache_io *io,
                             struct sequence *q, uint32_t pos, uint32_t n_context, bool save)
{
    const size_t row_bytes = rf_qtype_row_bytes(f->m->output.type, f->m->output.k);
    const bool tok_ok = save ? rf_kvcache_write(io, q->tokens, (size_t)pos * sizeof *q->tokens)
                             : rf_kvcache_read(io, q->tokens, (size_t)pos * sizeof *q->tokens);
    const bool ctx_ok =
        n_context == 0 ||
        (save ? rf_kvcache_write(io, q->context_ids, (size_t)n_context * sizeof *q->context_ids)
              : rf_kvcache_read(io, q->context_ids, (size_t)n_context * sizeof *q->context_ids));
    return io_device(io, q->h_rows, HIDDEN * sizeof(float), f->stream, save) && tok_ok && ctx_ok &&
           io_device(io, q->context_rows, (size_t)n_context * row_bytes, f->stream, save) &&
           nemochonk_io_kv_layer(f, io, q, MTP_LAYER, pos, save);
}

static bool nemochonk_io_dflash(struct rf_nemochonk_forward *f, struct rf_kvcache_io *io,
                                struct sequence *q, uint32_t pos, uint32_t n_context, bool save)
{
    const size_t row_bytes = rf_qtype_row_bytes(f->m->output.type, f->m->output.k);
    const uint32_t ring_rows = pos < DF_RING ? pos : (uint32_t)DF_RING;
    const size_t kv_bytes = (size_t)ring_rows * DF_KV * sizeof(uint16_t);
    const bool ctx_ok =
        n_context == 0 ||
        (save ? rf_kvcache_write(io, q->context_ids, (size_t)n_context * sizeof *q->context_ids)
              : rf_kvcache_read(io, q->context_ids, (size_t)n_context * sizeof *q->context_ids));
    if (!ctx_ok ||
        !io_device(io, q->context_rows, (size_t)n_context * row_bytes, f->stream, save)) {
        return false;
    }
    for (uint32_t il = 0; il < DF_LAYERS; il++) {
        if (!io_device(io, q->df_k[il], kv_bytes, f->stream, save) ||
            !io_device(io, q->df_v[il], kv_bytes, f->stream, save)) {
            return false;
        }
    }
    return true;
}

static uint32_t drafter_kind_of(const struct rf_nemochonk_forward *f)
{
    if (has_dflash(f)) {
        return 2u;
    }
    if (has_mtp(f)) {
        return 1u;
    }
    return 0u;
}

static bool nemochonk_io_drafter(struct rf_nemochonk_forward *f, struct rf_kvcache_io *io,
                                 struct sequence *q, uint32_t pos, uint32_t n_context,
                                 uint32_t kind, bool save)
{
    if (kind == 1u) {
        return nemochonk_io_mtp(f, io, q, pos, n_context, save);
    }
    if (kind == 2u) {
        return nemochonk_io_dflash(f, io, q, pos, n_context, save);
    }
    return true;
}

static bool restore_context_ids(struct sequence *q, uint32_t n_context)
{
    for (uint32_t i = 0; i < n_context; i++) {
        const int32_t id = q->context_ids[i];
        if (id < 0 || id >= RF_NEMOCHONK_VOCAB) {
            return false;
        }
        q->in_context[id] = true;
    }
    q->n_context = n_context;
    return true;
}

bool rf_nemochonk_forward_save_state(struct rf_nemochonk_forward *f, struct rf_kvcache_io *io)
{
    struct sequence *q = f->sq;
    if (!q->ok || io == nullptr) {
        return false;
    }
    if (has_mtp(f)) {
        if (q->mpos > q->position) {
            q->mpos = q->position;
        }
        catch_up(f);
        LAUNCH(f, hipStreamSynchronize(f->stream));
        if (!q->ok) {
            return false;
        }
    } else if (has_dflash(f)) {
        dflash_flush(f);
        LAUNCH(f, hipStreamSynchronize(f->stream));
        if (!q->ok) {
            return false;
        }
    }
    const uint32_t drafter_kind = drafter_kind_of(f);
    const struct nemochonk_state_hdr hdr = {
        .magic = nemochonk_state_magic,
        .version = 3u,
        .pos = q->position,
        .n_context = f->o.drafter ? q->n_context : 0u,
        .has_drafter = drafter_kind,
        .draft_vocab = f->o.draft_vocab,
        .draft_context = f->o.draft_context,
        .kv_q4 = kv_is_q4(f) ? 1u : 0u,
    };
    return rf_kvcache_write(io, &hdr, sizeof hdr) &&
           io_device(io, state_slot(f), f->slot_bytes, f->stream, true) &&
           nemochonk_io_kv(f, io, q, q->position, true) &&
           nemochonk_io_drafter(f, io, q, q->position, q->n_context, drafter_kind, true);
}

bool rf_nemochonk_forward_load_state(struct rf_nemochonk_forward *f, struct rf_kvcache_io *io,
                                     uint32_t *pos_out)
{
    if (io == nullptr || pos_out == nullptr) {
        return false;
    }
    const uint32_t drafter_kind = drafter_kind_of(f);
    struct nemochonk_state_hdr hdr = {0};
    if (!rf_kvcache_read(io, &hdr, sizeof hdr) || hdr.magic != nemochonk_state_magic ||
        hdr.version != 3u || hdr.pos > f->o.max_context || hdr.has_drafter != drafter_kind ||
        hdr.kv_q4 != (kv_is_q4(f) ? 1u : 0u)) {
        return false;
    }
    if (f->o.drafter &&
        (hdr.draft_vocab != f->o.draft_vocab || hdr.draft_context != f->o.draft_context ||
         hdr.n_context > f->o.draft_context)) {
        return false;
    }
    struct sequence *q = f->sq;
    if (!rf_nemochonk_forward_reset(f) || (hdr.pos > 0 && !ensure_kv_cap(f, hdr.pos))) {
        return false;
    }
    bool ok = io_device(io, q->state, f->slot_bytes, f->stream, false) &&
              nemochonk_io_kv(f, io, q, hdr.pos, false) &&
              nemochonk_io_drafter(f, io, q, hdr.pos, hdr.n_context, drafter_kind, false);
    if (ok && f->o.drafter) {
        ok = restore_context_ids(q, hdr.n_context);
    }
    if (!ok) {
        (void)rf_nemochonk_forward_reset(f);
        return false;
    }
    q->position = hdr.pos;
    q->mpos = has_mtp(f) ? hdr.pos : 0u;
    q->df_injected = has_dflash(f) ? hdr.pos : 0u;
    q->slot = 0;
    q->rewindable = false;
    *pos_out = hdr.pos;
    return true;
}

/* ------------------------------------------------------------------- setup */

/* Hands out device memory from one allocation: a first pass with base null only counts. */
struct carve {
    uint8_t *base;
    size_t used;
};

/* Where the next `bytes` go, 256-byte aligned. */
static size_t place(struct carve *c, size_t bytes)
{
    const size_t at = (c->used + 255) & ~(size_t)255;
    c->used = at + bytes;
    return at;
}

static void *take(struct carve *c, size_t count, size_t size)
{
    const size_t at = place(c, count * size);
    return c->base != nullptr ? c->base + at : nullptr;
}

/* One sequence's fixed device buffers: its GDP ring, snapshots, and drafter h_rows/context. */
static void lay_out_sequence(struct rf_nemochonk_forward *f, struct sequence *q, struct carve *c)
{
    /* a slot of the states: each block's conv and delta, take's alignment apart */
    size_t conv_at[RF_NEMOCHONK_LAYERS] = {0};
    size_t delta_at[RF_NEMOCHONK_LAYERS] = {0};
    struct carve slot = {0};
    uint32_t n_gdp = 0;
    for (int i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
        if (!f->m->layers[i].attention) {
            conv_at[i] = place(&slot, CONV_STATE * sizeof(float));
            delta_at[i] = place(&slot, DELTA_STATE * sizeof(float));
            f->gdp_layer_idx[i] = n_gdp;
            f->gdp_delta_offs[n_gdp] = (uint32_t)(delta_at[i] / sizeof(float));
            n_gdp++;
        }
    }
    f->n_gdp_layers = n_gdp;
    f->delta_layer_log_floats =
        (size_t)RF_NEMOCHONK_BATCH_MAX * RF_NEMOCHONK_SSM_HEADS * RF_NEMOCHONK_DELTA_LOG_STRIDE;
    f->slot_bytes = place(&slot, 0);
    q->state = take(c, f->slots * f->slot_bytes, 1);
    for (int i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
        struct layer_state *st = &q->layers[i];
        if (!f->m->layers[i].attention && q->state != nullptr) {
            st->conv = (float *)(void *)((uint8_t *)q->state + conv_at[i]);
            st->delta = (float *)(void *)((uint8_t *)q->state + delta_at[i]);
        }
    }
    for (int k = 0; k < RF_NEMOCHONK_SNAPSHOTS; k++) {
        q->snaps[k].state = take(c, f->slot_bytes, 1);
        q->snaps[k].h = has_mtp(f) ? take(c, HIDDEN, sizeof(float)) : nullptr;
        if (has_dflash(f)) {
            for (uint32_t il = 0; il < DF_LAYERS; il++) {
                q->snaps[k].df_k[il] = take(c, (size_t)DF_RING * DF_KV, sizeof(uint16_t));
                q->snaps[k].df_v[il] = take(c, (size_t)DF_RING * DF_KV, sizeof(uint16_t));
            }
        }
    }
    if (has_mtp(f)) {
        q->h_rows = take(c, (size_t)f->h_rows_max * HIDDEN, sizeof(float));
    }
    if (has_dflash(f)) {
        for (uint32_t il = 0; il < DF_LAYERS; il++) {
            q->df_k[il] = take(c, (size_t)DF_RING * DF_KV, sizeof(uint16_t));
            q->df_v[il] = take(c, (size_t)DF_RING * DF_KV, sizeof(uint16_t));
        }
        q->df_pending = take(c, (size_t)RF_NEMOCHONK_BATCH_MAX * DF_FEATURES, sizeof(float));
    }
    if (f->o.drafter) {
        q->context_rows =
            take(c, f->o.draft_context, rf_qtype_row_bytes(f->m->output.type, f->m->output.k));
    }
}

static void lay_out_kv_slab(const struct rf_nemochonk_forward *f, struct nemochonk_kv_slab *slab,
                            uint32_t cap, struct carve *c)
{
    const size_t rb = kv_row_bytes(f);
    if (has_mtp(f)) {
        slab->mtp.k = take(c, cap, rb);
        slab->mtp.v = take(c, cap, rb);
        slab->mtp.idx_k = take(c, (size_t)cap * IDX_DIM, sizeof(int8_t));
        slab->mtp.idx_k_scale = take(c, cap, sizeof(float));
    }
    for (int i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
        if (f->m->layers[i].attention) {
            slab->layers[i].k = take(c, cap, rb);
            slab->layers[i].v = take(c, cap, rb);
            slab->layers[i].idx_k = take(c, (size_t)cap * IDX_DIM, sizeof(int8_t));
            slab->layers[i].idx_k_scale = take(c, cap, sizeof(float));
        }
    }
}

static struct nemochonk_kv_slab *slab_alloc(const struct rf_nemochonk_forward *f, uint32_t cap)
{
    struct nemochonk_kv_slab *slab = calloc(1, sizeof *slab);
    if (slab == nullptr) {
        return nullptr;
    }
    struct carve count = {0};
    lay_out_kv_slab(f, slab, cap, &count);
    void *buf = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&buf, count.used))) {
        free(slab);
        return nullptr;
    }
    struct carve c = {.base = buf};
    lay_out_kv_slab(f, slab, cap, &c);
    slab->block = buf;
    slab->cap = cap;
    slab->refcount = 1;
    return slab;
}

static void slab_release(struct nemochonk_kv_slab *slab)
{
    if (slab == nullptr) {
        return;
    }
    if (--slab->refcount == 0) {
        if (slab->block != nullptr) {
            (void)RF_HIP_CHECK(hipFree(slab->block));
        }
        free(slab);
    }
}

static void copy_layer_range(struct rf_nemochonk_forward *f, const struct kv_layer_ptrs *dst,
                             uint32_t dst_off, const struct kv_layer_ptrs *src, uint32_t src_off,
                             uint32_t rows)
{
    if (rows == 0) {
        return;
    }
    const hipMemcpyKind kind = hipMemcpyDeviceToDevice;
    const size_t rb = kv_row_bytes(f);
    const size_t bytes = (size_t)rows * rb;
    const size_t idx_bytes = (size_t)rows * IDX_DIM * sizeof(int8_t);
    const size_t scale_bytes = (size_t)rows * sizeof(float);
    LAUNCH(f,
           hipMemcpyAsync((uint8_t *)dst->k + (size_t)dst_off * rb,
                          (const uint8_t *)src->k + (size_t)src_off * rb, bytes, kind, f->stream));
    LAUNCH(f,
           hipMemcpyAsync((uint8_t *)dst->v + (size_t)dst_off * rb,
                          (const uint8_t *)src->v + (size_t)src_off * rb, bytes, kind, f->stream));
    LAUNCH(f, hipMemcpyAsync(dst->idx_k + (size_t)dst_off * IDX_DIM,
                             src->idx_k + (size_t)src_off * IDX_DIM, idx_bytes, kind, f->stream));
    LAUNCH(f, hipMemcpyAsync(dst->idx_k_scale + dst_off, src->idx_k_scale + src_off, scale_bytes,
                             kind, f->stream));
}

static void copy_slab_range(struct rf_nemochonk_forward *f, struct nemochonk_kv_slab *dst,
                            uint32_t dst_off, const struct nemochonk_kv_slab *src, uint32_t src_off,
                            uint32_t n_main, uint32_t n_mtp)
{
    if (has_mtp(f) && n_mtp > 0) {
        copy_layer_range(f, &dst->mtp, dst_off, &src->mtp, src_off, n_mtp);
    }
    if (n_main > 0) {
        for (int i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
            if (f->m->layers[i].attention) {
                copy_layer_range(f, &dst->layers[i], dst_off, &src->layers[i], src_off, n_main);
            }
        }
    }
}

static bool ensure_kv_cap(struct rf_nemochonk_forward *f, uint32_t need)
{
    struct sequence *q = f->sq;
    if (!q->ok) {
        return false;
    }
    if (need > f->o.max_context) {
        return false;
    }
    const uint32_t tail_need = need > q->prefix_len ? need - q->prefix_len : 0U;
    const uint32_t min_cap = tail_need > 0 ? tail_need : 1U;
    if (q->kv != nullptr && min_cap <= q->kv->cap) {
        return true;
    }
    const uint32_t max_tail = f->o.max_context - q->prefix_len;
    uint32_t cap = q->kv != nullptr ? q->kv->cap : initial_kv_cap(f->o.max_context);
    if (cap > max_tail && max_tail > 0) {
        cap = max_tail;
    }
    while (cap < min_cap) {
        cap = cap <= max_tail / 2 ? cap * 2 : max_tail;
    }
    struct nemochonk_kv_slab *next = slab_alloc(f, cap);
    if (next == nullptr) {
        q->ok = false;
        return false;
    }
    const uint32_t tail_main = q->position > q->prefix_len ? q->position - q->prefix_len : 0U;
    const uint32_t tail_mtp = has_mtp(f) && q->mpos > q->prefix_len ? q->mpos - q->prefix_len : 0U;
    if (q->kv != nullptr && (tail_main > 0 || tail_mtp > 0)) {
        copy_slab_range(f, next, 0, q->kv, 0, tail_main, tail_mtp);
        LAUNCH(f, hipStreamSynchronize(f->stream));
    }
    if (!q->ok) {
        slab_release(next);
        return false;
    }
    slab_release(q->kv);
    q->kv = next;
    return true;
}

/* Shared pass scratch, reused across sequences. */
static void lay_out_scratch(struct rf_nemochonk_forward *f, struct carve *c)
{
    struct scratch *s = &f->s;
    const size_t tokens = s->tokens;
    if (has_mtp(f)) {
        f->h_draft = take(c, (size_t)RF_BATCH_MAX * HIDDEN, sizeof(float));
        s->eh = take(c, tokens * 2 * HIDDEN, sizeof(float));
        s->resid = take(c, tokens * HIDDEN, sizeof(float));
        s->resid2 = take(c, tokens * HIDDEN, sizeof(float));
        s->top_p = take(c, 1, sizeof(float));
        s->top_parts = take(c, RF_TOP_PROB_SCRATCH, sizeof(float));
        s->mtp_top = take(c, (size_t)MTP_FRONTIER_MAX * RF_TOP_K_SCRATCH, sizeof(float));
        s->mtp_ids = take(c, (size_t)MTP_FRONTIER_MAX * RF_TOP_K_MAX, sizeof(int32_t));
        s->mtp_vals = take(c, (size_t)MTP_FRONTIER_MAX * RF_TOP_K_MAX, sizeof(float));
    }
    if (f->o.drafter && f->m->has_sign_head) {
        s->sign_scratch = take(c, rf_nemochonk_sign_shortlist_scratch_bytes(), 1);
    }
    if (has_dflash(f)) {
        const size_t x16_inj = (size_t)DF_INJECT_CHUNK * DF_FEATURES;
        const size_t x16_blk = (size_t)DF_BLOCK * DF_FF;
        const size_t x16_n = x16_inj > x16_blk ? x16_inj : x16_blk;
        const size_t part_n = (size_t)DF_BLOCK * RF_NEMOCHONK_DF_HEADS * RF_NEMOCHONK_DF_SPLIT_MAX;
        s->df.features = take(c, tokens * DF_FEATURES, sizeof(float));
        s->df.g = take(c, (size_t)DF_INJECT_CHUNK * HIDDEN, sizeof(float));
        s->df.x16 = take(c, x16_n, sizeof(uint16_t));
        s->df.act16 = take(c, (size_t)DF_BLOCK * DF_FF, sizeof(uint16_t));
        s->df.x = take(c, (size_t)DF_BLOCK * HIDDEN, sizeof(float));
        s->df.xn = take(c, (size_t)DF_BLOCK * HIDDEN, sizeof(float));
        s->df.coef = take(c, (size_t)DF_BLOCK * DF_COEF, sizeof(float));
        s->df.conv = take(c, (size_t)DF_BLOCK * HIDDEN, sizeof(float));
        s->df.q = take(c, (size_t)DF_BLOCK * DF_Q, sizeof(float));
        s->df.k = take(c, (size_t)DF_INJECT_CHUNK * DF_KV, sizeof(float));
        s->df.v = take(c, (size_t)DF_INJECT_CHUNK * DF_KV, sizeof(float));
        s->df.attn = take(c, (size_t)DF_BLOCK * DF_Q, sizeof(float));
        s->df.out = take(c, (size_t)DF_BLOCK * HIDDEN, sizeof(float));
        s->df.ffn_inp = take(c, (size_t)DF_BLOCK * HIDDEN, sizeof(float));
        s->df.part_o = take(c, part_n * RF_NEMOCHONK_DF_HEAD_DIM, sizeof(float));
        s->df.part_m = take(c, part_n, sizeof(float));
        s->df.part_l = take(c, part_n, sizeof(float));
        s->df.sel_gate = take(c, (size_t)(DF_BLOCK - 1) * DF_RANK, sizeof(float));
        s->df.top = take(c, (size_t)(DF_BLOCK - 1) * RF_TOP_K_SCRATCH, sizeof(float));
        s->df.ids = take(c, (size_t)(DF_BLOCK - 1) * DF_TOP_K, sizeof(int32_t));
        s->df.unary = take(c, (size_t)(DF_BLOCK - 1) * DF_TOP_K, sizeof(float));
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
    if (f->o.max_context > IDX_TOP_K) {
        const size_t dsa_tokens = tokens < DSA_CHUNK ? tokens : DSA_CHUNK;
        s->idx_scores = take(c, dsa_tokens * f->o.max_context, sizeof(float));
        s->idx_visible = take(c, dsa_tokens * IDX_TOP_K, sizeof(uint32_t));
        s->idx_sel_scratch =
            take(c, rf_nemochonk_indexer_select_scratch_bytes(RF_NEMOCHONK_BATCH_MAX), 1);
        if (has_mtp(f)) {
            s->mtp_idx_base = take(c, IDX_TOP_K, sizeof(uint32_t));
        }
    }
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
    s->groups = take(c, 1, sizeof(struct rf_moe_groups));
    s->wide_groups = take(c, 1, sizeof(struct rf_nemochonk_moe_groups));
    size_t ff_elems = tokens * RF_NEMOCHONK_DENSE_FF;
    if (ff_elems < (size_t)RF_NEMOCHONK_BATCH_MAX * UP_ROWS) {
        ff_elems = (size_t)RF_NEMOCHONK_BATCH_MAX * UP_ROWS;
    }
    if (f->o.trace != nullptr) {
        ff_elems = tokens * UP_ROWS;
    }
    s->ff = take(c, ff_elems, sizeof(float));
    if (f->o.llama_rounding) {
        s->rounded = take(c, tokens * ROUNDED_MAX, sizeof(float));
    }
    s->x16 = take(c, (tokens < chunk ? tokens : chunk) * ROUNDED_MAX, sizeof(uint16_t));
    s->lat16 = take(c, (tokens < chunk ? tokens : chunk) * RF_NEMOCHONK_LATENT, sizeof(uint16_t));
    s->logits = take(c, (size_t)RF_NEMOCHONK_BATCH_MAX * RF_NEMOCHONK_VOCAB, sizeof(float));
    s->argmax = take(c, RF_NEMOCHONK_BATCH_MAX, sizeof(int32_t));
    if (f->m->has_screen) {
        s->screen_scratch = take(c, rf_nemochonk_screen_scratch_bytes(RF_NEMOCHONK_VOCAB), 1);
    }
    if (f->o.up_screen && f->m->has_up_screen) {
        s->up_screen_scratch = take(c,
                                    rf_nemochonk_up_screen_scratch_bytes(RF_NEMOCHONK_MOE_MAX_PICKS,
                                                                         RF_NEMOCHONK_EXPERT_FF),
                                    1);
    }
    if (f->o.gdp_q3 && f->m->has_gdp_q3) {
        s->q3a_scratch = take(c, rf_nemochonk_q3a_scratch_bytes(RF_NEMOCHONK_BATCH_MAX, HIDDEN), 1);
    }
    if (tokens > RF_BATCH_MAX && !f->o.llama_rounding) {
        s->delta_wy_scratch =
            take(c, rf_nemochonk_delta_wy_scratch_bytes(RF_NEMOCHONK_SSM_HEADS), 1);
    }
    s->col_partial = take(c, rf_nemochonk_col_q8_scratch_bytes(HIDDEN), 1);
}

void rf_nemochonk_forward_set_screen_margin(struct rf_nemochonk_forward *f, float margin)
{
    f->screen_margin = margin;
}

void rf_nemochonk_forward_set_sparse_logits(struct rf_nemochonk_forward *f,
                                            struct rf_sparse_logits *out)
{
    f->sparse_logits = out;
}

/* Allocates and zeroes one sequence; false on an error. */
static bool make_sequence(struct rf_nemochonk_forward *f, struct sequence *q)
{
    if (f->o.drafter) {
        if (has_mtp(f)) {
            q->tokens = calloc(f->o.max_context, sizeof *q->tokens);
            if (q->tokens == nullptr) {
                return false;
            }
        }
        q->context_ids = calloc(f->o.draft_context + 1, sizeof *q->context_ids);
        q->in_context = calloc(RF_NEMOCHONK_VOCAB, sizeof *q->in_context);
        if (q->context_ids == nullptr || q->in_context == nullptr) {
            return false;
        }
    }
    if (!RF_HIP_CHECK(hipMalloc(&q->device, f->seq_bytes)) ||
        !RF_HIP_CHECK(hipMemsetAsync(q->device, 0, f->seq_bytes, f->stream))) {
        return false;
    }
    if (f->slots > 1 && f->n_gdp_layers > 0) {
        const size_t log_bytes =
            (size_t)f->n_gdp_layers * f->delta_layer_log_floats * sizeof(float);
        if (!RF_HIP_CHECK(hipMalloc((void **)&q->delta_log, log_bytes)) ||
            !RF_HIP_CHECK(hipMemsetAsync(q->delta_log, 0, log_bytes, f->stream))) {
            return false;
        }
    }
    if (!RF_HIP_CHECK(hipStreamSynchronize(f->stream))) {
        return false;
    }
    struct carve c = {.base = q->device};
    lay_out_sequence(f, q, &c);
    q->ok = true;
    struct sequence *prev = f->sq;
    f->sq = q;
    const bool kv_ok = ensure_kv_cap(f, initial_kv_cap(f->o.max_context));
    f->sq = prev;
    if (!kv_ok) {
        return false;
    }
    for (int k = 0; k < RF_NEMOCHONK_SNAPSHOTS; k++) {
        q->snaps[k].position = UINT32_MAX;
    }
    return true;
}

bool rf_nemochonk_forward_create(const struct rf_nemochonk_model *model,
                                 const struct rf_nemochonk_forward_options *options,
                                 struct rf_nemochonk_forward **out)
{
    if (options->max_context == 0 || options->max_tokens == 0 ||
        (options->drafter &&
         ((model->mtp == nullptr && model->dflash == nullptr) || !options->rewind ||
          options->draft_vocab == 0 || options->draft_vocab > RF_NEMOCHONK_VOCAB ||
          options->draft_context > RF_NEMOCHONK_VOCAB - options->draft_vocab))) {
        return false;
    }
    struct rf_nemochonk_forward *f = calloc(1, sizeof *f);
    if (f == nullptr) {
        return false;
    }
    f->m = model;
    f->o = *options;
    f->screen_margin = NAN;
    f->slots = options->rewind ? RF_NEMOCHONK_BATCH_MAX + 1 : 1;
    f->s.tokens =
        options->max_tokens > RF_NEMOCHONK_BATCH_MAX ? options->max_tokens : RF_NEMOCHONK_BATCH_MAX;
    f->h_rows_max = f->s.tokens + 1;
    f->n_seqs = options->sequences > 0 ? options->sequences : 1;
    f->seqs = calloc(f->n_seqs, sizeof *f->seqs);
    f->host_embd = malloc(HIDDEN * sizeof(float));
    const size_t wide_rows = f->s.tokens > DF_BLOCK ? f->s.tokens : (size_t)DF_BLOCK;
    f->host_wide = malloc(wide_rows * WIDE * sizeof(float));
    if (has_mtp(f)) {
        f->pending = calloc(f->h_rows_max, sizeof *f->pending);
    }
    if (f->seqs == nullptr || f->host_embd == nullptr || f->host_wide == nullptr ||
        (has_mtp(f) && f->pending == nullptr)) {
        rf_nemochonk_forward_free(f);
        return false;
    }
    f->sq = &f->seqs[0];
    struct carve seq_c = {0};
    lay_out_sequence(f, f->sq, &seq_c);
    f->seq_bytes = seq_c.used;
    struct carve scr_c = {0};
    lay_out_scratch(f, &scr_c);
    f->scratch_bytes = scr_c.used;
    bool ok = RF_HIP_CHECK(hipStreamCreate(&f->stream));
    f->stream_made = ok;
    ok = ok && RF_HIP_CHECK(hipMalloc(&f->scratch_device, f->scratch_bytes)) &&
         RF_HIP_CHECK(hipMemsetAsync(f->scratch_device, 0, f->scratch_bytes, f->stream)) &&
         RF_HIP_CHECK(hipStreamSynchronize(f->stream));
    if (ok) {
        scr_c = (struct carve){.base = f->scratch_device};
        lay_out_scratch(f, &scr_c);
    }
    for (uint32_t i = 0; i < f->n_seqs && ok; i++) {
        ok = make_sequence(f, &f->seqs[i]);
    }
    if (!ok) {
        rf_nemochonk_forward_free(f);
        return false;
    }
    *out = f;
    return true;
}

void rf_nemochonk_forward_free(struct rf_nemochonk_forward *f)
{
    if (f == nullptr) {
        return;
    }
    if (f->seqs != nullptr) {
        for (uint32_t i = 0; i < f->n_seqs; i++) {
            struct sequence *q = &f->seqs[i];
            if (q->device != nullptr) {
                (void)RF_HIP_CHECK(hipFree(q->device));
            }
            if (q->delta_log != nullptr) {
                (void)RF_HIP_CHECK(hipFree(q->delta_log));
            }
            slab_release(q->prefix_kv);
            slab_release(q->kv);
            free(q->tokens);
            free(q->context_ids);
            free(q->in_context);
        }
    }
    if (f->scratch_device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(f->scratch_device));
    }
    if (f->stream_made) {
        (void)RF_HIP_CHECK(hipStreamDestroy(f->stream));
    }
    free(f->seqs);
    free(f->host_embd);
    free(f->host_wide);
    free(f->pending);
    free(f);
}
