# Adaptive Tree-MTP for NemoChonk Nano 95B-A7B

Date: 2026-12-27. Preset: `release` (ROCm 10.2, amdclang 24.0.0, gfx1151, Strix Halo 128 GB).

## 1. Architecture

Added adaptive branching tree drafting and 100% bit-exact tree verification for NemoChonk's official
1-layer Mistral MTP drafter (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q4K-imatrix.gguf`), staying
within NemoChonk's single-group `T <= 6` MoE ceiling (`RF_NEMOCHONK_SPEC_N_DRAFT = 4`, `TREE_5`):

- **Bit-exact GPU tree kernels (`rf_nemochonk_ops.h`, `kernels/nemochonk.hip`,
  `kernels/nemochonk_attention.hip`)** — zero scratch memory (`kernels.no_scratch` clean), verified
  bit-for-bit (`memcmp == 0`) against single-token decode along every root-to-leaf path:
  - `rf_nemochonk_conv_tree` & `rf_nemochonk_delta_tree`: reload parent state from the GDP ring
    only on branch switches (`parent[t] != prev_node`), writing each node's post-state to
    `ring_at(ring, from + 1 + t)` with zero extra VGPRs.
  - `rf_nemochonk_attention_tree`: dense MQA attention supporting both full-tree verify
    (`tree->first == 0`) and batched MTP level slices (`tree->first > 0`), using fast
    `score_tile` on prefix tiles and exact ancestor-chain `score_tile_sparse` on the final tile.
  - `rf_nemochonk_indexer_score_tree`: masks non-ancestor tree positions to `-INFINITY` so
    existing `rf_nemochonk_indexer_select` and `rf_nemochonk_attention_sparse` remain bit-exact
    past `IDX_TOP_K = 2048` (with an exact dense+sparse hybrid fallback on the 7-token crossing
    window `tree_base < 2048 < tree_base + 1 + max_depth`).
- **Lossless multi-child tree rejection sampling (`rf_sample.{h,c}`, `rf_spec.{h,c}`, `main.c`,
  `rf_server_cache.c`)**:
  - `rf_sample_verify_tree` implements exact sequential SpecInfer/EAGLE-2 multi-child rejection
    sampling (`p <- norm(max(0, p - q))` after each rejected sibling) for both unfiltered and
    filtered (`top_k`, `top_p`, `min_p`, penalties, `-INFINITY` masks) paths.
  - `rf_sample_topk_draft_next` draws distinct siblings without replacement and emits the exact
    renormalized residual proposal distribution.
  - `rf_spec_run` runs zero-overhead linear `batch` + `keep` whenever `draft_tree` produces an
    unbranched chain, and `batch_tree` + `keep_tree` only when a branch is present.
- **Batched frontier Tree-MTP drafting & KV compaction (`rf_nemochonk_forward.{h,c}`,
  `rf_nemochonk_spec.c`)**:
  - `rf_nemochonk_forward_draft_tree`: beam-2 adaptive expansion using batched 1–2 node `mtp_pass`
    levels (`tree.first > 0`). When confident (`p0 >= 0.85` greedy, or primary sampled draw leaves
    `< 35%` mass), emits a pure linear chain; when uncertain (`p1 >= 0.14` greedy, or remaining
    mass `>= 0.35` sampled), expands two branches in parallel (only 2 `mtp_pass` calls for a
    4-draft `2×2` tree vs 4 sequential calls).
  - `rf_nemochonk_forward_keep_tree`: selects GDP ring slot `(last_slot + 1 + path[keep - 1])`
    and compacts winning MQA KV (`k`, `v`, `idx_k`) and MTP state rows (`tokens`, `h_rows`) in
    ascending order whenever a non-primary branch wins.

## 2. Measured Benchmarks (`release`, Strix Halo, 2026-12-27)

Command: `build/release/src/rifosh generate $MODEL -p "$PROMPT" -n 256 --draft $MTP --draft-n 4
--draft-p-min 0.30 ...` on imatrix `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K.gguf` +
`mtp-NemoChonk-Nano-95B-A7B-Preview-Q4K-imatrix.gguf` (3-seed averages on seeds `42, 43, 44` for
sampled workloads; greedy outputs verified byte-for-byte identical via `diff` against plain
decode).

| Workload (256 tok, `4 / 0.30`) | Plain | Linear MTP (`4 / 0.30`) | **Tree-MTP (`4 / 0.30`)** | Delta vs Linear |
|---|---:|---:|---:|---:|
| Greedy Python (`def quicksort`) | 48.0 tok/s | 76.88 tok/s (`2.93 AL`) | **76.50 tok/s** (`2.93 AL`) | -0.5% (parity) |
| Verbatim Code Edit (greedy) | 48.7 tok/s | 70.97 tok/s (`2.58 AL`) | **74.85 tok/s** (`2.83 AL`) | **+5.5%** (`-9` target passes) |
| Chat Code (`effort=low`, `T=0.7`, 3-seed) | 47.7 tok/s | 57.51 tok/s (`1.77 AL`) | 57.31 tok/s (`1.83 AL`) | -0.3% (`+0.06 AL`) |
| Chat Thinking (`effort=high`, `T=1.0`, 3-seed) | 47.9 tok/s | 59.53 tok/s (`1.86 AL`) | **61.88 tok/s** (`1.97 AL`) | **+3.9%** (`+0.11 AL`) |
| Prose (`effort=low`, `T=1.0`, 3-seed median / mean) | 48.2 tok/s | 54.76 / 57.72 tok/s (`1.70 AL`) | 54.57 / 55.80 tok/s (`1.65 AL`) | -0.3% median |
| **5-workload mean** | **48.1 tok/s** | **64.52 tok/s** | **65.27 tok/s** | **+1.2%** |

### Tuning Takeaways

- **`n_draft = 4` (`TREE_5`) beats `n_draft = 5` (`TREE_6`)**: NemoChonk's 512-expert MoE verify
  cost steps `+2.39 ms` from `T=4 → T=5` (`31.53 → 33.92 ms`) and jumps `+5.23 ms` from
  `T=5 → T=6` (`33.92 → 39.15 ms`), setting a strict ~14–15% marginal acceptance breakeven per
  extra tree node (`T=6` dropped greedy `quicksort` from `76.7` to `68.2 tok/s`).
- **Threshold discipline**: keeping `sampled_cap` unchanged, using `TREE_BRANCH_P_MIN = 0.14`
  (greedy) and `TREE_BRANCH_MASS_MIN = 0.35` (sampled, without root-pair override) avoids
  over-drafting on high-entropy prose while capturing `+5.5%` on branching greedy code edits and
  `+3.9%` on `effort=high` sampled thinking.
