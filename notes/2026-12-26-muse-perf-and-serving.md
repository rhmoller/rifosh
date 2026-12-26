# Muse Glimmer 1.5 performance, packed Q4 Global KV, shared-prefix slots, and serving upgrades

2026-12-26 · Branch `muse-perf-and-serving` (`release` preset, `gfx1151`, ROCm 10.2).

## Summary

Focused on the highest-leverage improvements for Muse Glimmer 1.5 30B (both NVFP4 GGUF and EXL3
3.5bpw with DFlash-2 NVFP4) plus general serving upgrades benefiting all families:

1. **NVFP4 prefill & DFlash-2 speed (`gemm_dense.hip`, `muse_attention.hip`, `rf_muse_forward_dflash.c`, `rf_engine_muse.c`)**
   - Added `nvfp4_joined_block_64` (`BK = 64`, 36-byte half-block) with adaptive `TokTiles = 4`
     (`64 tok/WG`, `T <= 64`) and `TokTiles = 8` (`128 tok/WG`, `T > 64`) plus 128-bit LDS
     fragment loads (`b_lds128` / `b_joined_lds128`) in `rf_gemm_nvfp4_segments` and
     `rf_gemm_swiglu(RF_NVFP4)`.
   - Added Shared-KV Split-K WMMA non-causal 4:1 GQA (`dflash_wmma_split_kernel` +
     `dflash_wmma_merge_kernel`, 4 waves = 128 threads/WG sharing 1 KV tile across all 64
     queries of a KV head, reusing `f->s.part_*` with 0 extra VRAM; scalar f32 fallback under
     `--llama-rounding`/trace).
   - Cached `active_ids` / EXL3 block-ID uploads (`active_dirty`, `active_uploaded_seq`) so the
     pruned draft head only uploads when new tokens past `MUSE_PRUNED_BASE` appear; fused
     DFlash-2 K+V prefill injection (`tn > MUSE_BATCH && RF_NVFP4`) into a single 2-segment
     `rf_gemm_nvfp4_segments` launch; lowered Muse `.prefill_step` to `RF_MUSE_PREFILL_MAX`
     (`512`) for 4× more responsive cancellation and SSE `: prefill` progress.
2. **16-row LDS-shared GQA & packed 4-bit Global KV (`muse_ops.hip`, `muse_attention.hip`, `rf_muse_state.c`, `rf_muse_forward.c`)**
   - Packed symmetric INT4 per-32 FP16-scale Global KV (`RF_MUSE_OP_KV_Q4_HEAD_BYTES = 72`,
     `RF_MUSE_OP_KV_Q4_ROW_BYTES = 144` vs 512 B/row in F16 — **3.56× smaller** Global KV in
     RAM and NVMe disk caches, cutting 128K Global KV from `1.66 GiB → 0.47 GiB`/slot).
     Quantized on the fly in `qk_norm_rope_kernel` (`store_q4_head`) with zero extra launches or
     scratch; forced F16 when `llama_rounding || trace || kv_f16`. Bumped `muse_state_hdr` to
     version 2 with `global_q4`.
   - `gqa16_wmma_split16_kernel<bool Q4>` handles `T = 9..16` with 2 tokens/wave (1 KV tile
     load shared across all 16 tokens), `b_vec128`, `fast_expf`, and L0/L2 Q streaming (0
     scratch, 0 high-VGPR warnings).
   - Dynamic Global Split-K sizing (`pick_dynamic_global_kps`) targets `<= 32` splits (64 WGs on
     40 CUs) from current `pos0 + n`, avoiding both under-occupancy at 4K–32K prompts under a
     128K server context and over-splitting at 8K.
3. **Refcounted zero-copy shared-prefix Global KV across slots & `base_slot` BPE adoption (`muse_ops.hip`, `muse_attention.hip`, `rf_muse_state.c`, `rf_server_media.c`)**
   - `struct muse_kv_slab` refcounts an immutable Global KV prefix `[0 .. prefix_len)`
     (`prefix_len % 16 == 0`, wave-uniform tile dispatch with 0 warp divergence in decode, f32
     ref, and prefill kernels) across cloned Muse slots while each slot holds only a compact
     private tail slab.
   - `rf_muse_forward_clone` copies only valid snapshots (`copy_valid_snapshots`) proportional to
     `min(snap.pos, ring_cap)` instead of blindly copying the entire `618 MiB` `snap_block`.
   - `adopt_cached_prefix` in `src/rf_server_media.c` now also checks `m->base_slot`, preserving
     BPE prefix reuse across all four model families when active slots have been evicted.
4. **WebP image decoding & hybrid suffix-lookup polish (`src/CMakeLists.txt`, `rf_base64.c`, `rf_image.c`, `rf_spec.c`)**
   - Added optional `libwebp` (`RIFOSH_HAVE_WEBP=1`, `libwebp 1.6.0` on this host) support for
     `image/webp` data URIs in `rf_base64.c` and `decode_webp` in `rf_image.c` (with dimension /
     pixel-cap checks, MSan unpoisoning, unit/server tests, and fuzz corpus seed
     `fuzz/corpus/image/valid_webp`).
   - Tightened hybrid suffix-lookup preemption ahead of neural drafters (`min_match = 6` under
     rejection sampling / `5` greedy, `min_drafts = 6` for `cheap_verify` dense trunks and `3`
     for MoE) and added exponential `lookup_skip` backoff (`2, 4, 8, 16`) on zero-acceptance
     lookup misses.

## Measurements (`release` preset, 2026-12-26)

### Microbenchmarks (`./build/release/bench/bench_muse --json`)

| Metric | Before | After | Change |
|---|---:|---:|---:|
| `muse.nvfp4_ffn_t1_bw` | 221.90 GB/s | 218.66–222.61 GB/s | ~flat |
| `muse.nvfp4_ffn_t16_ms` | 1.24 ms | 1.235 ms | ~flat |
| `muse.nvfp4_ffn_t512_ms` | 14.27 ms | **11.91 ms** | **-16.5%** |
| `muse.gqa16_t16_4k_ms` | 0.10 ms | **0.090 ms** | **-10.0%** |
| `muse.gqa16_t16_32k_ms` | 0.58 ms | **0.539 ms** | **-7.1%** |
| `muse.gqa16_q4_t16_32k_ms` | 0.58 ms (F16) | **0.428 ms** | **-26.2%** (3.56× smaller KV) |
| `muse.dflash_attn_2k_ms` | — | **0.047 ms** | — |

### End-to-end (`./build/release/bench/bench_engine MODEL --draft DFLASH --prompt N --tokens 64`)

| Checkpoint & Context | Metric | Before | After | Change |
|---|---|---:|---:|---:|
| NVFP4 + DFlash-2, 512 tok (`--reps 2`) | Prefill | 487.5 tok/s | **568.5 tok/s** | **+16.6%** |
| | Plain decode | 11.6 tok/s | **11.8 tok/s** | +1.7% |
| | Drafted (`14.75/rd`) | 179.8 tok/s | 179.2 tok/s | -0.3% |
| NVFP4 + DFlash-2, 8192 tok (`--reps 1`) | Prefill | 471.4 tok/s | **536.2 tok/s** | **+13.7%** |
| | Plain decode | 11.4 tok/s | **11.6 tok/s** | +1.8% |
| | Drafted (`14.75/rd`) | 172.3 tok/s | **172.9 tok/s** | +0.3% |
| NVFP4 + DFlash-2, 32768 tok (`--reps 1`) | Prefill | — | **490.6 tok/s** | — |
| | Plain decode | — | **11.3 tok/s** | — |
| | Drafted (`14.75/rd`) | — | **164.3 tok/s** | — |
| EXL3 3.5bpw + DFlash-2, 512 tok (`--reps 2`) | Prefill | 499.6 tok/s | 498.0 tok/s | -0.3% |
| | Plain decode | 12.2 tok/s | 12.3 tok/s | +0.8% |
| | Drafted (`14.75/rd`) | 182.9 tok/s | 181.0 tok/s | -1.0% |

Sampled coding check (`./build/release/src/rifosh generate Muse-Glimmer-1.5-30B-NVFP4.gguf -p "Write a C23 ring buffer implementation with push, pop, and full/empty checks:" -n 192 --temp 0.6 --top-p 0.95 --seed 42 --draft dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`): `25.12 tok/s` (`2.58 tok/pass`, `0/74` passes skipped).

### Fidelity & verification

- `test_muse_golden`: 4/4 passed (`KL = 6.36e-13` teacher-forced, `KL = 0.000428` free-running,
  `0/202048` WMMA16 `T=6 vs T=1` bit diffs, `8.00 tok/round` 32/32 DFlash-2 parity).
- `test_muse_swa` (2659-token prompt with packed Q4 Global KV active): 1/1 passed — every
  greedy token matches llama.cpp's CPU F16 golden dump (`worst rel err = 0.0584`, `worst KL =
  0.00675`).
- `test_muse_ops`: 4/4 passed including Q4 write/decode/prefill, split shared-prefix +
  private-tail Q4 GQA (`0` bit diffs vs flat Q4), and single-split + multi-split `block=7`
  DFlash-2 WMMA.
- `test_family_muse`: 13/13 passed (clone, snapshots, sampled drafting, fault recovery,
  `state_io_roundtrip` with Q4 Global KV v2 format).
- `kernels.no_scratch`: 0 bytes scratch across all kernels, 0 high-VGPR warnings in
  `gemm_dense.hip` and `muse_attention.hip`.

## Dead ends (with measured numbers)

- **Barrier-free direct global `X` loads in NVFP4 WMMA16**: removing LDS prefetch of `X` in
  `gemm_dense.hip`'s `T <= 16` WMMA16 path regressed `muse.nvfp4_ffn_t16_ms` from **`1.24 →
  2.95 ms`** because `FF = 19968` causes 40 KB strided L0 cacheline thrashing across waves.
  Keeping `nvfp4_joined_block` (`BK = 256`) + LDS prefetch + `b_joined_lds128` kept `1.235 ms`.
- **`BK = 64` in NVFP4 WMMA16**: regressed `muse.nvfp4_ffn_t16_ms` from **`1.24 → 1.59 ms`**.
  `BK = 64` helps only in the compute-bound prefill path (`T > 16`).
- **`BK = 128, TokTiles = 4` in NVFP4 prefill**: regressed `muse.nvfp4_ffn_t512_ms` from
  **`14.27 → 14.41 ms`** due to LDS pressure limiting occupancy; halving `BK` to `64` and raising
  `TokTiles = 8` (`128 tok/WG`, 18.4 KB LDS) dropped it to **`11.91 ms`**.
- **Holding `qf0[8]` in registers inside `gqa16_wmma_split16_kernel`**: hit `255 VGPRs`
  (1 wave/SIMD, `0.50 ms` at 32K Q4); streaming both `qp0` and `qp1` through L0/L2 via
  `b_vec128` dropped VGPRs below the warning threshold and cut 32K Q4 GQA to **`0.428 ms`**.
- **Raising static `pick_global_kps` split cap `64 → 128`**: caused `bench_engine --prompt 8192`
  (`max_context = 8320`) to pick `kps = 128` (65 tiny splits + heavier merge), dipping drafted
  decode from `172.3 → 168.9 tok/s`. Switching to `pick_dynamic_global_kps(pos0 + n,
  f->max_splits)` targeting `<= 32` splits (while keeping `max_splits <= 64`) recovered
  **`172.9 tok/s`** at 8K and keeps 4K–32K prompts at full 64-WG occupancy even when the server
  runs with `--context 131072`.

## Open questions

- Native Meta INT4 QAT safetensors for Muse Glimmer 1.5 remains open in `backlog.md` if even
  higher prefill (`~775 tok/s`) and lower VRAM (`~15 GB`) are wanted without EXL3.
- Shared-prefix KV slabs (`muse_kv_slab`) could be generalized to Qwen4/Inkling/NemoChonk
  global KV caches if multi-slot 64K–128K memory pressure on those families becomes a bottleneck.
