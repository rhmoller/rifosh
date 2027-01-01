# Packed Q4 KV Cache, INT8 QSA Indexer, Zero-Copy Shared-Prefix Slabs, and 4-Wave WMMA Decode Attention (NemoChonk & Qwen4)

Date: 2027-01-01
Branch: `kv-quant-and-sparse-wmma`

## Motivation

Two high-leverage items remained at the top of `notes/progress.md` ("Next"):

1. **KV-cache quantization & shared-prefix slabs on MoE families (NemoChonk & Qwen4):**
   Muse Glimmer 1.5 already shipped packed per-32 symmetric INT4 Global KV (`3.56×` smaller) and
   refcounted zero-copy `muse_kv_slab` prefix sharing across cloned slots. NemoChonk and Qwen4
   still stored F16 K/V (and F16 pooled QSA indexer keys on Qwen4) in flat per-sequence slabs
   duplicated on every clone (`1.27 GiB/slot` on NemoChonk and `3.18 GiB/slot` on Qwen4 at 128K
   with MTP).
2. **NemoChonk decode/batch MQA attention (`attention_sparse` / dense / tree):**
   The scalar F32 `attention_split_kernel` read K/V at `~100 GB/s` (`1.34 ms` at 16K dense,
   `190 µs` at 2K sparse) because `q` occupied 128 of 212 VGPRs, limiting occupancy and hiding
   latency poorly.

## Design

### 1. NemoChonk 4-Wave D-Split WMMA Attention + Packed Q4 KV + Shared Slabs

- **4-wave D-split WMMA Split-K LDS-Q kernel (`src/kernels/nemochonk_attention.hip`):**
  `rf_nemochonk_attention_wmma` handles all three decode/batch modes (`Mode 0` dense causal,
  `Mode 1` sparse DSA, `Mode 2` dense tree) in both F16 and packed Q4 KV, across flat or split
  `prefix + tail` slabs (`struct rf_nemochonk_kv_view`), while remaining 0-ULP batch-invariant
  (`T = 1` bits equal token 0 of `T = 6`).
  - 4 waves (128 threads) load all 16 query heads into LDS (`8,448 B`) once per split.
  - Each 16-key tile issues all K and V loads upfront across 128 threads (`16 keys × 8`
    32-element groups), unpacks K into LDS, computes `QK^T` via 4 WMMAs per wave (64 dims/wave,
    only 32 VGPRs per accumulator), reduces scores across waves via padded LDS, unpacks
    register-resident V into bank-conflict-free LDS, and runs 4 `PV` WMMAs per wave.
  - Total LDS is `21,120 B` (`20.6 KiB` → 3 WGs/CU = 12 waves/CU), with **0 bytes of scratch**
    across all 6 template instantiations (`Q4 ∈ {false, true} × Mode ∈ {0, 1, 2}`).
- **Packed per-32 symmetric INT4 K/V (`RF_NEMOCHONK_KV_Q4_ROW_BYTES = 144`):**
  8 groups × (`16 B` packed nibbles `+8` bias + `2 B` FP16 scale) = `144 B/row` vs `512 B/row`
  F16 (**`3.56×` smaller K/V**). Quantization runs fused inside `kv_store_kernel`. Prefill
  flash attention (`rf_nemochonk_attention_prefill_kv`) and lightning indexer scoring
  (`rf_nemochonk_indexer_score_view`) read split prefix + tail Q4/INT8 slabs directly.
- **Refcounted zero-copy shared-prefix KV slabs (`struct nemochonk_kv_slab`):**
  `src/rf_nemochonk_forward.c` replaces flat per-sequence KV buffers with `prefix_kv` (immutable
  shared `[0 .. prefix_len)`, aligned to `RF_NEMOCHONK_ATTENTION_TILE = 64`) plus private tail
  `kv`. `rf_nemochonk_forward_clone` promotes `src->kv` to shared `prefix_kv` and increments its
  refcount (zero-copy for the shared prefix), copying only the `< 64`-token tail.
  `rf_nemochonk_forward_restore` trims `prefix_len` cleanly when restoring below `prefix_len`.
  NVMe state serialization (`nemochonk_state_hdr` version `2 → 3` with `kv_q4`) streams split
  prefix + tail slabs seamlessly. Exact F16 + scalar F32 fallback stays active under
  `llama_rounding` (and `kv_f16` forces F16 KV).
- **Pre-existing bug fix uncovered during 4K/32K benchmarking:**
  `rf_nemochonk_forward_batch` set `f->exact_batch = true` before calling `run() →
  drafter_prepare_run() → make_room() → catch_up() → mtp_pass(n = 4096)`. With `exact_batch`
  still true, `gemm_experts()` returned false on `n = 4096` and routed `mtp_pass` through
  `experts_grouped`, overflowing `s->ff` (`up_pass2_fused_kernel` GPU memory access fault).
  `mtp_pass` now saves, clears, and restores `f->exact_batch`.

### 2. Qwen4 Packed Q4 K/V + INT8 QSA Indexer Keys + Shared Slabs

- **Packed per-32 symmetric INT4 K/V (`RF_QWEN4_KV_Q4_HEAD_BYTES = 144`):**
  Matches the same 32-element symmetric INT4 + FP16 scale format (`288 B/layer/tok` for 2 KV
  heads vs `1,024 B/layer/tok` F16, **`3.56×` smaller**). Quantization is fused into
  `rf_qwen4_attention_prep` (with `rf_qwen4_kv_store_q4` for traced paths).
  - `attention_chunk_kernel<true>` loads all 32 keys and 32 values upfront across 256 threads
    (`32 keys × 8` 32-element groups) and reuses `sh.key` to unpack V after `QK^T` (zero extra
    LDS, 0 scratch).
  - `attention_prefill_kernel<true>` unpacks Q4 K/V on the fly with split `prefix + tail` views.
- **Per-row symmetric INT8 QSA pooled indexer keys (`rf_qwen4_quantize_i8`):**
  Stores pooled 128-dim QSA blocks as `128 B` INT8 + `4 B` F32 scale (`132 B/block` vs `256 B`
  F16, **`1.94×` smaller**), halving QSA scan bandwidth. Both decode (`index_score_kernel<true>`)
  and WMMA prefill (`index_score_prefill_kernel<true>`) support INT8 + split prefix slabs with
  zero scratch.
- **Refcounted zero-copy shared-prefix KV slabs (`struct qwen4_kv_slab`):**
  `src/rf_qwen4_state.c` / `rf_qwen4_forward.c` / `rf_qwen4_forward_dflash.c` split per-sequence
  KV into shared immutable `prefix_kv` (`[0 .. prefix_len)`, aligned to `RF_QWEN4_PREFIX_ALIGN =
  32`, a multiple of `RF_QWEN4_KPOOL = 4` so every pooled block `< prefix_len / 4` is complete
  and frozen in `prefix_kv`) plus private tail `kv`, covering main, MTP, and DFlash2 KV.
  `qwen4_state_hdr` bumped `1 → 2` with `kv_q4`. Exact F16 fallback stays active under
  `llama_rounding || kv_f16`.

## Measured Results (Idle GPU, `release`, 2027-01-01)

### Microbenchmarks

**NemoChonk (`bench_nemochonk --tokens 4`):**

| Benchmark | Before (F16 scalar) | After (WMMA F16 / WMMA Q4) | Speedup / Savings |
|---|---:|---:|---|
| `attention_16k` (dense 16K, 8 layers) | `1337.6 µs` (`128.0 MiB`) | `1002.1 µs` (F16) / **`575.4 µs`** (Q4, `36.0 MiB`) | **`1.33×`** (F16) / **`2.32×`** (Q4), `3.56×` fewer bytes |
| `sp2k` (sparse 2048, 8 layers) | `189.8 µs` (`16.0 MiB`) | **`132.1 µs`** (F16) / **`133.7 µs`** (Q4, `4.5 MiB`) | **`1.44×` / `1.42×`**, `3.56×` fewer bytes |
| `dsa_16k` (score + select + sparse) | `530.5 µs` (`32.5 MiB`) | **`422.4 µs`** (`21.0 MiB`) | **`-20.4%`** (`-108.1 µs`) |
| `dsa_96k_t4` (4-tok verify at 96K) | `1962.8 µs` (`115.0 MiB`) | **`1599.0 µs`** (`103.5 MiB`) | **`-18.5%`** (`-363.8 µs`/pass) |

**Qwen4 (`bench_qwen4 --tokens 10`):**

| Benchmark | Before (F16) | After (Q4 K/V & INT8 QSA) | Speedup / Savings |
|---|---:|---:|---|
| `attn_2k` (`T=1`, 10 layers) | `390.1 µs` (`40.0 MiB`) | **`248.6 µs`** (`11.2 MiB`) | **`1.57×`**, `3.56×` fewer bytes |
| `attn_2k_t4` (`T=4` verify) | `1040.7 µs` (`40.0 MiB`) | **`816.0 µs`** (`11.2 MiB`) | **`-21.6%`** (`-224.7 µs`/pass) |
| `qsa_96k` (`T=1`, 96K blocks) | `600.4 µs` (`60.0 MiB`, `104.8 GB/s`) | **`152.0 µs`** (`30.9 MiB`, `213.5 GB/s`) | **`3.95×`** |
| `qsa_96k_t4` (`T=4` verify at 96K) | `900.7 µs` (`60.0 MiB`) | **`351.8 µs`** (`30.9 MiB`) | **`2.56×`** (`-548.9 µs`/pass) |

### End-to-End (`bench_engine`, quiet GPU)

| Model + Drafter | Prompt | Prefill | Plain Decode | Drafted Decode |
|---|---:|---:|---:|---:|
| NemoChonk `MXFP4_MOE-Q4K` + imatrix `MTP Q4_K` | `512` | `1270.4 tok/s` | `69.3 tok/s` | `217.6 tok/s` (`5.30` kept) |
| NemoChonk `MXFP4_MOE-Q4K` + imatrix `MTP Q4_K` | `32,768` | `1359.7 tok/s` | `57.7 tok/s` | `148.2 tok/s` (`6.00` kept) |
| Qwen4 `Q4_K_M` + `MTP Q4_K_M` | `512` | `1920.0 tok/s` | `67.5 tok/s` | `177.8 tok/s` (`4.73` kept) |
| Qwen4 `Q4_K_M` + `MTP Q4_K_M` | `32,768` | `1572.8 tok/s` | `64.8 tok/s` | `197.8 tok/s` (`6.00` kept) |

### Memory & NVMe Disk-Cache Footprint

| Family | Per-layer / token (Before → After) | 128K Slot w/ MTP (Before → After) | 4 × 128K Slots Sharing 64K Prefix |
|---|---|---|---|
| **NemoChonk** (8 main + 1 MTP) | `1,156 B → 420 B` (**`2.75×`**; K/V `3.56×`) | `1.27 GiB → 0.46 GiB` | `5.08 GiB → 1.15 GiB` (**`4.4×`**) |
| **Qwen4** (10 main + 1 MTP) | `2,368 B → 865 B` (**`2.74×`**; K/V `3.56×`, QSA pooled `1.94×`) | `3.18 GiB → 1.16 GiB` | `12.72 GiB → 2.90 GiB` (**`4.4×`**) |

### Fidelity & Verification

- **Zero scratch:** `kernels.no_scratch` passes across all **1,316 kernels** (0 spilling, 0 new
  high-VGPR warnings).
- **NemoChonk golden (`test_nemochonk_golden` 12/12):** exact 4/4 greedy llama.cpp tokens on
  `forward_in_f32_picks_llama_cpp_tokens`, exact 4/4 greedy tokens on 2,282-token
  `dsa_long_prompt_matches_llama_cpp` (`1124, 2250, 62031, 24329`), `KL = 3.22e-7` on
  `dsa_prefill_matches_batches` (`1124 / 1124`), `KL = 3.42e-6` on 40-token
  `a_prefill_pass_matches_batches` (`180207 / 180207`). `test_nemochonk_spec` 18/18 (MTP 87%,
  DFlash2 92%).
- **Qwen4 golden & spec (`test_qwen4_golden` 12/12, `test_qwen4_spec` 15/15, `test_qwen4_dflash`
  5/5):** exact llama.cpp greedy tokens on short and 2,631-token QSA prompts (`2272 / 2272`),
  `prefill_matches_batches` `KL = 6.44e-5`, `qsa_prefill_matches_batches` `KL = 0.0213` (below
  llama.cpp's own `0.024` ubatch rounding shift).
- **Shared-prefix & split-slab coverage:** `tests/family_suite.c` adds
  `a_long_clone_shares_prefix_and_diverges_independently` (96-tok shared prefix, clone,
  independent divergence, restore below `prefix_len`, and split-slab NVMe state I/O) passing
  across all families; `test_nemochonk_ops` (38/38) and `test_qwen4_ops` (42/42) verify Q4 KV,
  WMMA modes, INT8 QSA, split-prefix bit-exactness, and `T=1` batch invariance.
