# NemoChonk Venture 5: NVFP4 DFlash2-Code, Shared 262k Sign-Shortlist Head, and WMMA Verify Crossover (2026-12-28)

## Summary

Investigated DFlash2-Code drafting bottlenecks and the high-`T` (`T = 8..16`) WMMA verify
crossover on NemoChonk Nano 95B-A7B (`MXFP4_MOE-Q4K` + `dflash2-code`, Strix Halo `gfx1151`).

What shipped:
1. **Per-tensor-scaled `NVFP4` (4.5 bpw) on-load quantization for DFlash2** (`src/rf_nemochonk_dflash.h`,
   `src/rf_nemochonk_dflash.c`, `src/rf_nemochonk_forward.c`):
   quantizes `fc` and all 5 DFlash2 layers (`q, k, v, o, gate, up, down, attn_conv, ffn_conv`;
   keeping tiny `sel_hidden` in `Q8_0`) to `RF_NVFP4` with per-tensor scale `tensor_amax / 192.0f`
   so every sub-block scale lands cleanly inside normal UE4M3 (`[0.0078..16.0]`) without FP16
   overflow. Cuts DFlash2 device weight traffic nearly in half (`~854 MiB -> ~455 MiB`, `1.88×`
   smaller) with zero acceptance loss, routed through existing `rf_gemm_wmma16_segments`,
   `rf_gemm_swiglu`, and `rf_gemm_nvfp4_segments`.
2. **Shared 262,144-vocab 1-bit sign shortlist (`sign_head`) for both MTP and DFlash2**
   (`src/rf_nemochonk.h`, `src/rf_nemochonk.c`, `src/rf_nemochonk_forward.c`,
   `src/rf_engine_nemochonk.c`):
   lifts the 51 MiB `sign_head` table from `rf_nemochonk_mtp` onto `rf_nemochonk_model` and
   tiles `rf_nemochonk_sign_shortlist_head` in 2-row chunks (`top_k = 32`) inside `dflash_draft`.
   Eliminates the 32,768-token draft vocabulary truncation and `context_rows` copy, allowing
   DFlash2 to draft across all 262,144 vocabulary tokens.

## Measurements (`MXFP4_MOE-Q4K` + `dflash2-code`, `n_draft = 5, p_min = 0.40`)

| Workload | Baseline (`Q8_0`, 32k head) | Venture 5 (`NVFP4`, 262k `sign_head`) | Delta |
|---|---:|---:|---:|
| `quicksort_g` (greedy) | `54.8 tok/s` (31.1 ms/pass, 1.70 tok/pass) | **`67.0 tok/s`** (25.8 ms/pass, 1.73 tok/pass) | **`+22.3%`** |
| `verbatim_edit` (thinking+code) | `72.2 tok/s` (28.2 ms/pass, 2.04 tok/pass) | **`78.5 tok/s`** (26.0 ms/pass, 2.04 tok/pass) | **`+8.7%`** |
| `verbatim_code` (verbatim file edit) | `152.2 tok/s` (36.5 ms/pass, 5.56 tok/pass) | **`154.5 tok/s`** (35.5 ms/pass, 5.48 tok/pass) | **`+1.5%`** |
| `code_t0.7` (sampled) | `64.4 tok/s` (26.6 ms/pass) | **`66.9 tok/s`** (22.8 ms/pass) | **`+3.9%`** |
| `prose_t1.0` (sampled) | `60.8 tok/s` (23.8 ms/pass, 1.45 tok/pass) | **`69.0 tok/s`** (24.6 ms/pass, 1.70 tok/pass) | **`+13.5%`** |
| **5-workload mean** | **`80.9 tok/s`** | **`87.2 tok/s`** | **`+7.8%`** |

## Findings on High-`T` Multi-Token Drafting & WMMA Verify Crossover

- **Why WMMA verify does not unlock a free `T = 8..16` speedup on NemoChonk:**
  Venture 4's latency sweep showed that after Ventures 1 & 2 (`up_screen`, `ColQ4K`, pair-plane
  sparse `down_exps`), 0-ULP exact single-group sparse GEMV beats dense FP16 WMMA all the way
  through `T = 14` (`T = 10`: `54.35 vs 63.21 ms`; `T = 12`: `59.40 vs 66.63 ms`; `T = 14`:
  `66.21 vs 69.87 ms`), with WMMA only crossing over at `T = 16` (`72.98 vs 76.12 ms`).
  Because dense WMMA loses all three activation/pre-ReLU² sparsity skips, switching verify to
  WMMA at `T = 8..14` would be strictly slower AND break 0-ULP exactness.
- **High-`T` DFlash2 sweep (`n_draft = 5 / 6 / 7 / 15`):**
  With `NVFP4 + sign_head`:
  - `n_draft = 5, p_min = 0.40`: **`87.2 tok/s`** mean (`verbatim_code 154.5`, `prose_t1.0 69.0`)
  - `n_draft = 6, p_min = 0.35`: `85.1 tok/s` mean (`quicksort_g 69.2`, `verbatim_code 148.8`)
  - `n_draft = 7, p_min = 0.30`: `84.7 tok/s` mean (`code_t0.7 75.3`, `quicksort_g 64.0`)
  - `n_draft = 15, p_min = 0.20` (pre-NVFP4): `67.4 tok/s` mean (`acc` drops to `21–30%` on
    thinking/prose, inflating pass latency to `41–48 ms`).
  Kept `RF_NEMOCHONK_SPEC_DFLASH_N_DRAFT = 5` / `0.40` as the optimal default. Tree-MTP remains
  faster on mixed thinking/prose (`104.4` vs `87.2 tok/s` mean) while NVFP4 DFlash2-Code edges
  ahead on pure verbatim code edits (`154.5` vs `151.1 tok/s`).

## Verification

- Full `./tools/check.sh commit` green (18/18), including `test_nemochonk_spec_dflash` and
  `test_family_nemochonk_dflash`.
