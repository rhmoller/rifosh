# Native multi-shard split GGUFs & official Qwen4 MTP loading (2027-01-02)

Date: 2027-01-02. Branch: `model-files` (off `8840936`).

## Why

After the Linux distribution & Strix Halo setup pass (`8840936`), an external user cloning
`rifosh` still hit three model-file barriers:

1. **Multi-shard split GGUFs (`-00001-of-0000N.gguf`)**: Hugging Face caps single files at 50 GB,
   so 95B checkpoints such as `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`MXFP4_MOE`) and
   our hybrid `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K` (`51.6 GB`) ship as two shards
   (`-00001-of-00002.gguf` + `-00002-of-00002.gguf`). `rf_gguf_open` previously mapped only one
   file, requiring users to build `llama.cpp` and run `llama-gguf-split --merge` first.
2. **Official `ggml-org` Qwen4 MTP helpers**: `ggml-org/Qwen4-35B-A3B-GGUF` publishes
   `mtp-Qwen4-35B-A3B-BF16.gguf` (`3.76 GB`), `Q8_0.gguf` (`2.01 GB`), and `Q4_0.gguf`
   (`1.15 GB`), not a `Q4_K_M` sidecar. `rf_qwen4.c` previously refused `BF16` copies of the
   unused `token_embd.weight` / `output.weight` tables and accepted only pre-quantized `Q4_K` /
   `Q6_K` experts in `blk.40`, forcing users to run `llama-quantize` locally.
3. **Repository links & unsupported-quant hints**: `README.md` listed bare filenames without
   Hugging Face `org/repo` links or `hf download` commands, and GGUF loaders gave generic type
   refusals without naming the checkpoint format each family expects.

## What changed

### 1. Native multi-shard split-GGUF loading (`src/rf_gguf.[ch]`, `src/rf_loader.c`, `src/rf_nemochonk.[ch]`, `tests/test_gguf.c`, `tests/gpu/test_loader.c`)

- **`rf_gguf_open` (`src/rf_gguf.c`) & `rf_nemochonk_load` (`src/rf_nemochonk.c`)**: `rf_gguf_open`
  recognizes `<prefix>-NNNNN-of-MMMMM.gguf` (`1 <= N <= M`, `2 <= M <= 1024`; opening any shard
  opens the full ordered set `00001..MMMMM`), and `rf_nemochonk_load` drops its legacy
  `split.count > 1` refusal now that multi-shard GGUFs open natively. Maps and parses
  each shard, retains shard 0's KV metadata, validates matching `general.alignment` and optional
  `split.no` / `split.count` / `split.tensors.count`, rejects duplicate tensor names across
  shards, aligns each shard's virtual offset in the combined data section to `alignment`, and
  shifts each tensor's `t->offset` into the combined virtual data section while keeping `t->data`
  pointed directly into its shard mapping. Also detects a single renamed shard carrying
  `split.count > 1` and reports that all `-00001-of-0000N.gguf` shards must remain beside it.
- **`rf_loader_data_size` & `rf_loader_copy` / `rf_loader_upload` (`src/rf_loader.c`)**: copies
  virtual `[from, end)` ranges seamlessly across shard mappings (zero-filling any `< alignment`
  inter-shard padding gap) and releases mapped pages per shard via `rf_gguf_release` as each
  16 MiB chunk uploads through pinned host memory. Host-only tensor skips (`l->host[]`) preserve
  device alignment across shard boundaries.
- **Tests**: `test_gguf` tests 3-shard split GGUFs with unaligned shard ends, opening via shard 2,
  missing shards, renamed shards with `split.count > 1`, invalid shard numbers, duplicate tensor
  names across shards, and mismatched `split.tensors.count` / `general.alignment`. `test_loader`
  tests GPU copies, inter-shard padding, cross-shard host-tensor skips, and `rf_loader_upload` on
  a shard-2 tensor.

### 2. Direct loading of official `ggml-org` Qwen4 MTP helpers (`src/rf_quant.[ch]`, `src/rf_qwen4.c`, `tests/test_quant.c`, `tests/model/test_qwen4_model.c`)

- **`rf_quant` (`src/rf_quant.[ch]`)**: added `RF_Q4_0 = 2` dequantization, `rf_float_to_bf16`,
  and ggml-compatible CPU block encoders `rf_quantize_q4_k` (weighted least-squares sub-block
  scale/min search + 6-bit scale/min packing) and `rf_quantize_q6_k` (RMSE-refined signed 16-way
  sub-block scales + 6-bit `ql`/`qh` packing), covered by round-trip accuracy tests in
  `test_quant.c`.
- **`load_mtp` (`src/rf_qwen4.c`)**:
  - Dropped the unused type check on the MTP sidecar's skipped `token_embd.weight` and
    `output.weight` tensors (the drafter uses the trunk's embeddings and LM head).
  - Kept the zero-conversion `rf_loader_copy` fast path unchanged when `blk.40` is already in
    fast `Q4_K` / `Q6_K` / `BF16` layout (`mtp-Qwen4-35B-A3B-Q4_K_M.gguf`).
  - Added multi-threaded pthread on-load conversion (`convert_and_load_mtp`, up to 16 workers)
    for official `BF16`, `F16`, `F32`, `Q8_0`, and `Q4_0` MTP sidecars, converting `blk.40` into
    the exact ~536 MiB `Q4_K`/`Q6_K`/`BF16`/`F32` GPU layout (`attn_v`, `ffn_down_exps`,
    `ffn_down_shexp` → `Q6_K`; remaining dense/expert projections → `Q4_K`; `hc_*` and
    `indexer.{q,k}_proj` → `BF16`; norms and routers → `F32`) and releasing mapped file pages
    after upload.
  - Added `official_bf16_mtp_helper_quantizes_on_load` in `tests/model/test_qwen4_model.c`.

### 3. Loader quant hints & documentation (`src/rf_inkling_model.c`, `src/rf_qwen4.c`, `src/rf_nemochonk.c`, `README.md`)

- Appended expected checkpoint format hints (`Q4_K_M`, `MXFP4_MOE`, Hybrid `MXFP4_MOE-Q4K`, EXL3
  safetensors directory) to unsupported-quant loader errors.
- Updated `README.md` to make MTP the sole recommended drafter for Qwen4 35B-A3B and NemoChonk
  Nano 95B-A7B, added Hugging Face links and `hf download` commands for all four model families,
  and fixed multimodal `rifosh generate` CLI flag ordering in the examples.

## Measurements & Verification (2027-01-02, `release` preset, Strix Halo `gfx1151`)

- **Live Qwen4 official `BF16` MTP (`ggml-org/Qwen4-35B-A3B-GGUF`) vs pre-quantized `Q4_K_M` MTP**:
  - Command:
    ```sh
    build/release/src/rifosh generate ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf \
        -p "def quicksort(arr):" -n 96 \
        --draft ~/models/qwen4-35b-a3b/mtp-1207/mtp-Qwen4-35B-A3B-BF16.gguf
    ```
  - Warm-cache load (`21.5 GB` trunk + `3.76 GB` `BF16` MTP quantized on load to `536 MiB`):
    `4.6 s`; greedy output byte-for-byte identical to `Q4_K_M` MTP; decode **`128.41 tok/s`
    (`7.79 ms/token`)**, **`68 / 79` drafts accepted (`86.1%`, `3.52` tokens/pass)** vs
    pre-quantized `Q4_K_M` MTP's `109.71 tok/s` (`66 / 81 = 81.5%`, `3.28` tokens/pass).
  - Full `test_qwen4_spec` suite run with
    `RIFOSH_QWEN4_MTP=~/models/qwen4-35b-a3b/mtp-1207/mtp-Qwen4-35B-A3B-BF16.gguf`: **15 / 15
    tests passed** (`96%` / `91%` / `85%` / `70%` draft acceptance at `n_draft = 1 / 2 / 3 / 7`,
    `89%` at `n_draft = 3, p_min = 0.5`).
- **Live 2-shard split NemoChonk (`51.6 GB` across `-00001-of-00002.gguf` + `-00002-of-00002.gguf`)
  vs single-file parity**:
  - Command:
    ```sh
    build/release/src/rifosh generate \
        ~/models/nemochonk/hf-upload/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K-00001-of-00002.gguf \
        -p "def quicksort(arr):" -n 64 \
        --draft ~/models/nemochonk/hf-upload/mtp-NemoChonk-Nano-95B-A7B-Preview-Q4K-imatrix.gguf
    ```
  - Loaded 2-shard trunk + MTP drafter in `23.2 s` (vs `23.0 s` single-file), decoded at
    **`112.02 tok/s` (`8.93 ms/token`)**, **`40 / 64` drafts accepted (`62.5%`, `2.74`
    tokens/pass)**, with **`0` bytes diff** (`diff -u`) against the unsplit `MXFP4_MOE-Q4K.gguf`.
- **Kernel ISA parity**: `tools/kernel_code.sh` before and after: **1,335 / 1,335 kernel hashes
  identical** (`0` diff lines).
