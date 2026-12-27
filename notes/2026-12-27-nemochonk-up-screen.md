# NemoChonk Nano Pre-ReLU² Screening on Routed `up_exps` (2026-12-27)

## Summary

Implemented **Venture 1** from the algorithmic roofline backlog: a RaBitQ 1+2-bit Walsh-Hadamard
(`3 × 256`) pre-ReLU² screen on NemoChonk Nano 95B-A7B's 28 routed MXFP4 `up_exps` layers
(`src/kernels/nemochonk_up_screen.hip`, `src/rf_nemochonk.c`, `src/rf_nemochonk_forward.c`,
`src/rf_engine_nemochonk.c`).

- Plain decode (`bench_engine 128/128`, `MXFP4_MOE-Q4K`): **59.5 → 64.2 tok/s** (`+7.9%`,
  `-1.23 ms/tok`; **+33.8%** over the pre-roofline `48.0 tok/s` baseline).
- Plain decode at 8k ctx (`bench_engine 8192/32`): **57.9 → 62.3 tok/s** (`+7.6%`, `-1.22 ms/tok`).
- Stock `MXFP4_MOE` (`Q8_0`) plain decode (`128/128`): **44.4 → 47.1 tok/s** (`+6.1%`, `-1.29 ms/tok`).
- Tree-MTP greedy verbatim edit (`256 tok`): **105.7 → 116.6 tok/s** (`8.58 ms/tok`,
  `30.3 → 24.9 ms/pass`, **+10.3%**, **+55.8%** over pre-roofline `74.9 tok/s`).
- Tree-MTP greedy quicksort (`256 tok`): **85.3 → 86.9 tok/s** (`27.3 → 25.8 ms/pass`,
  **0-ULP byte-exact parity** vs plain decode).
- Tree-MTP sampled code (`T=0.7, min_p=0.005`): **74.1 → 76.2 tok/s** (`+2.9%`);
  Tree-MTP sampled prose (`T=1.0, min_p=0.005`): `26.1 → 22.9 ms/pass` (`-12.1%` per verify pass).
- Full-model quality across 64 real code+prose tokens (all 28 MoE layers): **mean KL = `0.0046`**
  (`max KL = 0.0228`, 59/64 greedy match vs unscreened). Zero VGPR scratch across all kernels.

## Why RaBitQ 1+2-bit Won (and What We Ruled Out)

Live activation probing across all 28 MoE layers (`512` experts, `4096 × 768` MXFP4, `446.2 MiB/tok`
at `T=1`, `~1.7 GB/pass` at `T=5`) showed:

- **`up_exps`:** `88.6%` of entries are `<= 0.0`, `98.4%` are `<= 0.50`, `99.7%` are `<= 1.00`;
  the top `1.6%` (`> 0.50`) carry **98.5%** of total ReLU² energy. Zeroing `< 0.25` across all 28
  layers yields `mean KL = 0.0046`.
- **`dense_up` (4 layers, `12288 × 3072`, `85 MiB` Q4_K):** true post-attention sparsity is
  `74.1% <= 0.0`, `78.1% <= 0.25`, `81.2% <= 0.50` (`mean KL = 0.0013` at `0.25`, `0.0031` at
  `0.50`). Too small on Q4_K (`< 0.15 ms/tok` max possible savings at `T=1`, ~0 at `T=5`) to
  justify a separate `K=3072` screen kernel.
- **`up_shexp` (28 layers, `4096 × 3072`, `198 MiB` Q4_K):** true post-attention sparsity is only
  `52.3% <= 0.0`, `62.3% <= 0.25`, `70.7% <= 0.50` (`mean KL = 0.0030–0.0075`), and shared across
  all tokens in speculative verify — too dense to win.

Eleven candidate algorithms were benchmarked offline on 64 real `(latent, up_exps, up_out)` dumps
and the two winners were benchmarked on gfx1151 across 28 cold MoE layers (`2.40 ms` raw MXFP4
baseline):

1. **SVD low-rank predictors (rejected):** `up_exps` is full-rank (`rank 64` captures only `16%`
   of Frobenius energy).
2. **Dynamic top-D `|x|` column pruning (rejected):** `relL2 = 0.59–2.0`, far too noisy.
3. **In-place MXFP4 bit-plane cascade, 0 extra VRAM (rejected on GPU):** hit `2.58–2.70 ms`
   (slower than raw `2.40 ms`) because MXFP4's 24 per-32 block scales forced 24× per-row float
   rescales and a `52.9%` Pass-1 footprint.
4. **RaBitQ 1+2-bit Walsh-Hadamard `3 × 256` (winner):** one scale per 768 weights allows pure
   integer `v_and_b32` + `v_bcnt_u32_b32` accumulation across all 24 words, leaving raw MXFP4
   untouched in place (zero prefill GEMM impact, zero golden/trace impact).

## Implementation & Key GPU Findings (`src/kernels/nemochonk_up_screen.hip`)

- **Table & VRAM guard (`src/rf_nemochonk.c`):** `build_up_screen` allocates `10.94 GiB` across the
  28 MoE layers (`first` 1-bit `128-bit` coalesced layout, `second` 2-bit row-major, `scales`
  `4 × fp16` for `f1, f2, e1, e2`) only when `hipMemGetInfo` reports `>= total + 8 GiB` free,
  falling back cleanly to raw `up_exps` on tighter hosts. `up_screen_build_kernel` stages each
  408-byte MXFP4 row into LDS (`42 VGPRs`, 0 scratch) before applying the 2-round `3 × 256` WHT.
- **Operating point (`z1 = 1.2, z2 = 1.2, tau = 0.25`):** passes `~39.8%` of rows to Pass 2 2-bit
  refinement and `~15.4%` to exact raw MXFP4 + clamped ReLU². Zeroing sub-threshold `0 < v <= 0.25`
  rows also cascades a secondary win into paired sparse `down_exps`.
- **Zero-LDS unified Pass 2 (`95 VGPRs`, 0 scratch):**
  - Staging `x` and `hdr->query` in dynamic LDS (`3,456 B * tokens = 17.3 KB` at `T=5`) capped
    occupancy to 1 WG/CU (2 waves/SIMD) and stalled `T=5..6`. Reading `x` (`3..24 KB`) and
    `hdr->query` (`0.4..3 KB`) directly through the 32 KB per-CU L0 vector cache with `0 B` LDS
    and `#pragma nounroll` on the 3-block outer loop lifted occupancy to full waves/SIMD.
  - A grouped Pass 2 (`q1_group_item`, 32 B) suffered 4-sub-wave divergence (`ecnt == 1` vs
    `ecnt > 1`) and 2× queue traffic on `count == 1` rows, regressing live Tree-MTP quicksort
    (`90 → 81 tok/s`). Keeping 16 B `q1_item` emitted consecutively per expert in
    `up_pass1_grouped_kernel` lets L2 absorb Pass 2 reuse with zero divergence, achieving
    **`1.38×–1.48×` across all `T = 1..6`** (`2.406 → 1.623 ms` at `T=1`, `6.906 → 4.901 ms`
    at `T=5`, `7.776 → 5.539 ms` at `T=6`).
- **0-ULP batch invariance:** `up_prepare_kernel` prepares each token independently;
  `up_pass1_grouped_kernel` shares `first` + `scales` loads across picks in a group while scoring
  each pick identically to `up_pass1_single_kernel`; `up_pass2_fused_kernel` executes the exact
  same code per surviving item for `T = 1..RF_BATCH_MAX`. Enabled by default in
  `rf_engine_nemochonk.c` (`up_screen = n->m->has_up_screen`), kept `false` by default in
  `rf_nemochonk_forward_options` so golden/llama.cpp parity tests remain exact.

## Measurements (Quiet GPU, Strix Halo `gfx1151`, `release`, 2026-12-27)

| Workload (`MXFP4_MOE-Q4K` + imatrix `MTP Q4_K`) | Roofline (`f89e814`) | + `up_screen` (`nemochonk-up-screen`) | Delta |
|---|---:|---:|---:|
| Plain decode (`bench_engine 128/128`, med. of 3) | 59.5 tok/s (`16.81 ms`) | **64.2 tok/s** (`15.58 ms`) | **+7.9%** (`-1.23 ms/tok`) |
| Plain decode (`rifosh generate` 256 tok) | 59.54 tok/s (`16.80 ms`) | **62.14 tok/s** (`16.09 ms`) | **+4.4%** (`-0.71 ms/tok`) |
| Plain decode at 8k ctx (`bench_engine 8192/32`) | 57.9 tok/s (`17.27 ms`) | **62.3 tok/s** (`16.05 ms`) | **+7.6%** (`-1.22 ms/tok`) |
| 8k prefill (`bench_engine 8192/32`) | 1,303.9 tok/s | **1,337.1 tok/s** | +2.5% |
| Stock `MXFP4_MOE` (`Q8_0`) plain decode (`128/128`) | 44.4 tok/s (`22.52 ms`) | **47.1 tok/s** (`21.23 ms`) | **+6.1%** (`-1.29 ms/tok`) |
| Tree-MTP greedy verbatim edit (`256 tok`) | 105.72 tok/s (`30.3 ms/pass`) | **116.61 tok/s** (`8.58 ms/tok`, `24.9 ms/pass`) | **+10.3%** (`-5.3 ms/pass`) |
| Tree-MTP greedy quicksort (`256 tok`, byte-exact) | 85.29 tok/s (`27.3 ms/pass`) | **86.90 tok/s** (`11.51 ms/tok`, `25.8 ms/pass`) | **+1.9%** (`-1.5 ms/pass`) |
| Tree-MTP sampled code (`T=0.7, min_p=0.005`) | 74.06 tok/s (`13.50 ms/tok`) | **76.21 tok/s** (`13.12 ms/tok`) | **+2.9%** |
| Tree-MTP sampled prose (`T=1.0, min_p=0.005`) | 74.95 tok/s (`26.1 ms/pass`) | **74.92 tok/s** (`22.9 ms/pass`, `1.71` vs `1.95` tok/pass) | **`-12.1%` ms/pass** |

*Trade-off note:* Because the `10.94 GiB` screen table brings active GPU allocations to `~60 GiB`
(`~63 GiB` with MTP), repeated CLI invocations on a 124 GiB host partially evict the 49 GiB GGUF
from Linux page cache (`~16.8 s` reload vs `6.5 s` warm), whereas persistent `rifosh serve` loads
once.

Verification: `test_nemochonk_ops` (`up_screen_matches_exact_and_is_batch_invariant`),
`kernels.no_scratch` (0 VGPR scratch across all 5 kernels), `test_nemochonk_golden`,
`test_nemochonk_spec`, `test_family_nemochonk`, `diff -u` byte-exact 256-token greedy parity, and
full `./tools/check.sh commit`.
