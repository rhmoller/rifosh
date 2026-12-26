#ifndef RF_MUSE_OPS_H
#define RF_MUSE_OPS_H

/*
 * GPU kernel launchers specific to Muse Glimmer (src/kernels/muse_ops.hip and
 * src/kernels/muse_attention.hip):
 *
 * - rf_muse_qk_norm_rope: per-head QK RMSNorm (f_norm_rms_eps) + optional interleaved
 *   LLAMA_ROPE_TYPE_NORM (SWA layers) or NoPE (global layers) + f16 Q/K/V write into KV cache.
 * - rf_muse_attn_gate: y = attn_out * sigmoid(gate) into f32 and/or f16.
 * - rf_muse_post_add_pre_norm: fused post-sublayer RMSNorm (1e-8f) + residual add + optional
 *   next pre-sublayer RMSNorm (f_norm_rms_eps) into f32 and/or f16.
 * - rf_muse_logit_scale_cap: logits = cap > 0 ? cap * tanh((logits * scale) / cap) : logits *
 * scale.
 * - rf_muse_gqa_decode: WMMA Shared-KV Split-K 16:1 GQA (ToksPerWave = 1, T = 1..16, bit-invariant
 *   across T = 1..16 via absolute-position split boundaries) for SWA rings and Global KV.
 * - rf_muse_gqa_decode_f32: exact f32 scalar 16:1 GQA for --llama-rounding / tracing.
 * - rf_muse_gqa_prefill: causal WMMA flash attention for prefill (32Q / 2KV, d = 128).
 * - rf_muse_dflash_qk_rope_kv: NeoX RoPE + QK-norm + SWA KV cache write for DFlash-2 (32Q / 8KV).
 * - rf_muse_dflash_attention: non-causal block-diffusion 4:1 GQA for DFlash-2.
 * - rf_muse_dflash_window_visible: per-token SWA visibility count for DFlash-2.
 */

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RF_MUSE_OP_HEADS = 32,
    RF_MUSE_OP_KV_HEADS = 2,
    RF_MUSE_OP_HEAD_DIM = 128,
    RF_MUSE_OP_DFLASH_KV_HEADS = 8,
    /* Packed symmetric INT4 (per-32 FP16 scale) Global KV layout:
     * per 128-dim head: 64 bytes (16 uint32s of 8 nibbles) + 8 bytes (4 FP16 scales) = 72 bytes;
     * per token (2 KV heads): 144 bytes (3.56x smaller than F16's 512 bytes). */
    RF_MUSE_OP_KV_Q4_HEAD_BYTES = 72,
    RF_MUSE_OP_KV_Q4_ROW_BYTES = RF_MUSE_OP_KV_HEADS * RF_MUSE_OP_KV_Q4_HEAD_BYTES,
};

/*
 * Per-head RMSNorm on Q (tokens x 32 x 128) and K (tokens x 2 x 128) using `eps`, optional
 * interleaved NORM RoPE (`rope_theta > 0` for SWA, `0` for Global NoPE) at positions
 * `pos0 .. pos0 + tokens - 1`, and writes:
 * - Q (optionally multiplied by `attn_scale`) to `q16` (f16, [tokens, 32, 128]) and/or `q_f32`
 * - K and V to `k_cache` and `v_cache` (f16, [cap, 2, 128]), writing token t at slot
 *   `ring_cap > 0 ? (pos0 + t) % ring_cap : pos0 + t`.
 */
struct rf_muse_qk_rope_args {
    const float *q;      /* tokens x 4096 */
    const float *k;      /* tokens x 256 */
    const float *v;      /* tokens x 256 */
    const float *q_norm; /* 128 (with qk_scale_factor folded) */
    const float *k_norm; /* 128 */
    uint16_t *q16;       /* optional f16 Q output (scaled by attn_scale) */
    float *q_f32;        /* optional f32 Q output (unscaled, for trace / f32 attn) */
    float *k_f32;        /* optional f32 K output (for trace) */
    uint16_t *k_cache;   /* [cap, 2, 128] f16 (null when writing k_cache_q4) */
    uint16_t *v_cache;   /* [cap, 2, 128] f16 (null when writing v_cache_q4) */
    uint8_t *k_cache_q4; /* optional [cap, 144] packed Q4 Global KV */
    uint8_t *v_cache_q4; /* optional [cap, 144] packed Q4 Global KV */
    uint32_t tokens;
    uint32_t pos0;
    uint32_t ring_cap;  /* 0: linear Global KV; >0: SWA ring capacity */
    uint32_t kv_offset; /* subtracted from pos when ring_cap == 0 (shared-prefix tail start) */
    float eps;          /* f_norm_rms_eps */
    float rope_theta;   /* >0: RoPE (SWA); <=0: NoPE (Global) */
    float attn_scale;   /* 1 / sqrt(128) folded into q16 */
    bool neox_rope;     /* false: interleaved NORM (GGUF); true: split-half NeoX (HF EXL3) */
};

[[nodiscard]] hipError_t rf_muse_qk_norm_rope(const struct rf_muse_qk_rope_args *args,
                                              hipStream_t stream);

/*
 * Attention output gate: y[i] = attn_out[i] * (1 / (1 + exp(-gate[i]))), for `n` floats
 * (tokens * 4096). Writes `y` (f32) and/or `y16` (f16), at least one non-null.
 */
[[nodiscard]] hipError_t rf_muse_attn_gate(const float *attn_out, const float *gate, uint32_t n,
                                           float *y, uint16_t *y16, hipStream_t stream);

/*
 * Fused sublayer boundary for Muse Glimmer (any `n` a positive multiple of 256, e.g. 6656):
 *   1. post = rms_norm(sub_out, post_norm_w, post_eps)   (post_eps = 1e-8f)
 *   2. resid[t, i] += post[t, i]
 *   3. if next_pre_w != null: pre = rms_norm(resid, next_pre_w, pre_eps) -> pre_out / pre_out16
 *
 * `post_out` (optional, for golden tracing) receives step 1 before the residual add.
 */
struct rf_muse_post_pre_args {
    float *resid;             /* tokens x n, updated in place */
    const float *sub_out;     /* tokens x n */
    const float *post_norm_w; /* n */
    const float *next_pre_w;  /* optional n; null skips step 3 */
    float *post_out;          /* optional tokens x n (for trace) */
    float *pre_out;           /* optional tokens x n f32 */
    uint16_t *pre_out16;      /* optional tokens x n f16 */
    uint32_t tokens;
    uint32_t n;
    float post_eps; /* 1e-8f */
    float pre_eps;  /* f_norm_rms_eps */
};

[[nodiscard]] hipError_t rf_muse_post_add_pre_norm(const struct rf_muse_post_pre_args *args,
                                                   hipStream_t stream);

/*
 * Scales logits in place by `scale` and, when `softcap > 0`, applies
 * `softcap * tanhf(v / softcap)`.
 */
[[nodiscard]] hipError_t rf_muse_logit_scale_cap(float *logits, size_t n, float scale,
                                                 float softcap, hipStream_t stream);

/*
 * WMMA Shared-KV Split-K 16:1 GQA attention for T = 1..16 (bit-invariant across T = 1..16).
 * `q16` already holds `attn_scale` folded in ([tokens, 32, 128] f16).
 * `k_cache` and `v_cache` hold [cap, 2, 128] f16.
 * - SWA (`window > 0`, `ring_cap > 0`): token t at q_pos = pos0 + t attends to
 *   [q_pos >= window ? q_pos - window + 1 : 0 .. q_pos], reading slot `p % ring_cap`.
 * - Global (`window == 0`, `ring_cap == 0`): token t attends to [0 .. q_pos], reading slot `p`.
 * `keys_per_split` must be a positive multiple of 16; `part_o` needs
 * `tokens * 32 * splits * 128` floats and `part_m`, `part_l` each `tokens * 32 * splits` floats.
 */
struct rf_muse_gqa_decode_args {
    const uint16_t *q16;       /* [tokens, 32, 128] f16 (pre-scaled by 1/sqrt(128)) */
    const uint16_t *k_cache;   /* [cap, 2, 128] f16 (tail when prefix_len > 0) */
    const uint16_t *v_cache;   /* [cap, 2, 128] f16 (tail when prefix_len > 0) */
    const uint8_t *k_cache_q4; /* optional [cap, 144] packed Q4 Global KV tail */
    const uint8_t *v_cache_q4; /* optional [cap, 144] packed Q4 Global KV tail */
    const uint16_t *k_pfx;     /* optional [prefix_len, 2, 128] shared F16 prefix */
    const uint16_t *v_pfx;     /* optional [prefix_len, 2, 128] shared F16 prefix */
    const uint8_t *k_pfx_q4;   /* optional [prefix_len, 144] shared Q4 prefix */
    const uint8_t *v_pfx_q4;   /* optional [prefix_len, 144] shared Q4 prefix */
    float *part_o;             /* scratch: tokens * 32 * splits * 128 */
    float *part_m;             /* scratch: tokens * 32 * splits */
    float *part_l;             /* scratch: tokens * 32 * splits */
    float *out;                /* [tokens, 32, 128] f32 */
    uint32_t tokens;           /* 1..16 */
    uint32_t pos0;
    uint32_t window;         /* 0: Global; >0: SWA window (2048) */
    uint32_t ring_cap;       /* 0: Global; >0: SWA ring capacity */
    uint32_t prefix_len;     /* shared prefix length (0 or multiple of 16, Global only) */
    uint32_t keys_per_split; /* fixed per context (multiple of 16) for bit-invariance */
};

[[nodiscard]] hipError_t rf_muse_gqa_decode(const struct rf_muse_gqa_decode_args *args,
                                            hipStream_t stream);

/*
 * Exact scalar f32 16:1 GQA attention for T = 1..16 (used when --llama-rounding or trace is
 * enabled). `q` is unscaled f32 [tokens, 32, 128]; `scale` is 1 / sqrt(128).
 */
struct rf_muse_gqa_f32_args {
    const float *q;          /* [tokens, 32, 128] f32 */
    const uint16_t *k_cache; /* [cap, 2, 128] f16 */
    const uint16_t *v_cache; /* [cap, 2, 128] f16 */
    const uint16_t *k_pfx;   /* optional shared prefix [prefix_len, 2, 128] f16 */
    const uint16_t *v_pfx;   /* optional shared prefix [prefix_len, 2, 128] f16 */
    float *out;              /* [tokens, 32, 128] f32 */
    uint32_t tokens;         /* 1..16 */
    uint32_t pos0;
    uint32_t window;     /* 0: Global; >0: SWA window */
    uint32_t ring_cap;   /* 0: Global; >0: SWA ring capacity */
    uint32_t prefix_len; /* shared prefix length (Global only) */
    float scale;
};

[[nodiscard]] hipError_t rf_muse_gqa_decode_f32(const struct rf_muse_gqa_f32_args *args,
                                                hipStream_t stream);

/*
 * Causal WMMA flash attention for prefill (`tokens >= 1`, 32Q / 2KV, d = 128).
 * `q16` is [tokens, 32, 128] f16 (pre-scaled by 1/sqrt(128)); `k_cache`/`v_cache` hold all keys
 * through `pos0 + tokens - 1` (ring for SWA when `window > 0 && ring_cap > 0`, linear for Global).
 */
struct rf_muse_gqa_prefill_args {
    const uint16_t *q16;       /* [tokens, 32, 128] f16 (pre-scaled) */
    const uint16_t *k_cache;   /* [cap, 2, 128] f16 (tail when prefix_len > 0) */
    const uint16_t *v_cache;   /* [cap, 2, 128] f16 (tail when prefix_len > 0) */
    const uint8_t *k_cache_q4; /* optional [cap, 144] packed Q4 Global KV tail */
    const uint8_t *v_cache_q4; /* optional [cap, 144] packed Q4 Global KV tail */
    const uint16_t *k_pfx;     /* optional [prefix_len, 2, 128] shared F16 prefix */
    const uint16_t *v_pfx;     /* optional [prefix_len, 2, 128] shared F16 prefix */
    const uint8_t *k_pfx_q4;   /* optional [prefix_len, 144] shared Q4 prefix */
    const uint8_t *v_pfx_q4;   /* optional [prefix_len, 144] shared Q4 prefix */
    float *out;                /* [tokens, 32, 128] f32 */
    uint32_t tokens;
    uint32_t pos0;
    uint32_t window;     /* 0: Global; >0: SWA window */
    uint32_t ring_cap;   /* 0: Global; >0: SWA ring capacity */
    uint32_t prefix_len; /* shared prefix length (0 or multiple of 16, Global only) */
};

[[nodiscard]] hipError_t rf_muse_gqa_prefill(const struct rf_muse_gqa_prefill_args *args,
                                             hipStream_t stream);

/*
 * DFlash-2 QK-norm + NeoX RoPE (pairs (i, i + 64)) for 32Q / 8KV, d = 128.
 * - Context mode (`k_cache != null`): applies k_norm + NeoX RoPE to `k` and writes `k` and `v`
 *   into SWA ring `k_cache`/`v_cache` at `(pos0 + t) % ring_cap`. (`q` may be null.)
 * - Draft block mode (`k_cache == null`): applies q_norm + NeoX RoPE to `q` (into `q_out`) and
 *   k_norm + NeoX RoPE to `k` (into `k_out`) at positions `pos0 .. pos0 + tokens - 1`.
 */
struct rf_muse_dflash_rope_args {
    const float *q;      /* optional [tokens, 32, 128] */
    const float *k;      /* [tokens, 8, 128] */
    const float *v;      /* optional [tokens, 8, 128] (context mode) */
    const float *q_norm; /* optional [128] */
    const float *k_norm; /* [128] */
    float *q_out;        /* optional [tokens, 32, 128] f32 */
    float *k_out;        /* optional [tokens, 8, 128] f32 */
    uint16_t *k_cache;   /* optional [ring_cap, 8, 128] f16 */
    uint16_t *v_cache;   /* optional [ring_cap, 8, 128] f16 */
    uint32_t tokens;
    uint32_t pos0;
    uint32_t ring_cap;
    float eps;
    float rope_theta;
};

[[nodiscard]] hipError_t rf_muse_dflash_qk_rope_kv(const struct rf_muse_dflash_rope_args *args,
                                                   hipStream_t stream);

/*
 * Non-causal block-diffusion 4:1 GQA attention for DFlash-2 (32Q / 8KV, d = 128):
 * each block token `t` in `0..block-1` (at position `ctx_len + t`) attends to all context keys
 * in `[max(0, ctx_len + t - window + 1) .. ctx_len - 1]` from ring `k_ctx`/`v_ctx` PLUS all
 * `block` draft keys/values in `k_blk`/`v_blk`.
 */
struct rf_muse_dflash_attn_args {
    const float *q;        /* [block, 32, 128] f32 */
    const uint16_t *k_ctx; /* [ring_cap, 8, 128] f16 */
    const uint16_t *v_ctx; /* [ring_cap, 8, 128] f16 */
    const float *k_blk;    /* [block, 8, 128] f32 */
    const float *v_blk;    /* [block, 8, 128] f32 */
    float *part_o;         /* optional split-K WMMA scratch: block * 32 * max_splits * 128 */
    float *part_m;         /* optional split-K WMMA scratch: block * 32 * max_splits */
    float *part_l;         /* optional split-K WMMA scratch: block * 32 * max_splits */
    float *out;            /* [block, 32, 128] f32 */
    uint32_t block;        /* 1..16 */
    uint32_t ctx_len;      /* number of context tokens written before this block */
    uint32_t window;       /* 2048 */
    uint32_t ring_cap;     /* >= window */
    uint32_t max_splits;   /* capacity of part_o/part_m/part_l when part_o != null */
    float scale;           /* 1 / sqrt(128) */
};

[[nodiscard]] hipError_t rf_muse_dflash_attention(const struct rf_muse_dflash_attn_args *args,
                                                  hipStream_t stream);

/*
 * Gathers rows of an f32 matrix: out[r, c] = src[idx[r], c] (+ add[idx[r], c] if add != null),
 * for r in 0..rows-1, c in 0..cols-1 (cols a positive multiple of 4). Used for ViT-G/14 sparse
 * window permutation (sp_perm with learned pos_embd add) and inverse permutation (inv_perm).
 */
[[nodiscard]] hipError_t rf_muse_gather_rows(const float *src, const float *add, const int32_t *idx,
                                             uint32_t rows, uint32_t cols, float *out,
                                             hipStream_t stream);

/*
 * Contiguous 2x2 spatial average pool on a raster-order [grid_h, grid_w, dim] f32 patch grid,
 * producing [(grid_h / 2) * (grid_w / 2), dim] f32 rows (Muse Glimmer 1.5 video spatial
 * compression before pixel-shuffle). grid_w and grid_h must be positive even integers.
 */
[[nodiscard]] hipError_t rf_muse_pool_2x2(const float *src, uint32_t grid_w, uint32_t grid_h,
                                          uint32_t dim, float *out, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
