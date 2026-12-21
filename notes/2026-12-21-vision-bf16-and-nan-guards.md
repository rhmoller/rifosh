# Vision BF16 WMMA and non-finite guards (2026-12-21)

Fixes a Pixtral FP16 activation overflow on real screenshots (`1280×720` PNG on NemoChonk
Nano) that produced `NaN` image embeddings and caused sampled decoding to loop on token 0
(`<unk>`), and adds fail-fast non-finite guards on vision embeddings and LLM logits.

## Root cause

In NemoChonk's Pixtral ViT, layer 29 has `ln2.weight` up to `11.69`, driving FFN SwiGLU
activations past FP16's finite ceiling (`65,504`) on high-contrast patches. On a `1280×720`
screenshot (`mountains-final.png`), `rf_swiglu` cast `silu(gate) * up` to `_Float16`,
producing `±Inf` on 2 patches (`4096` `inf`s in `layer_out-29`, `max_abs = 3.5e+05`).
`mm.input_norm` then computed `inf / sqrt(inf²) = NaN`, yielding `6,144` `NaN`s in
`projected_embd` (and `3,072` `NaN`s already at `704×396`, while `688×387` stayed just below
`65,504`).

Once `NaN` embeddings entered the LLM residual streams, all logits became `NaN`:
- Under greedy decoding (`temperature = 0`), GPU `rf_argmax_rows` returned `-1`, which
  `rf_nemochonk_forward_token`/`_draft` rejected with HTTP 500 (`the forward pass failed`).
- Under sampled decoding (`temperature = 0.7`, NemoChonk default), host `rf_sample`
  (`draw_unfiltered`) zeroed every `NaN` weight and returned `last = 0` (`<unk>`), streaming
  `<unk>` continuously until interrupted.

Qwen4's ViT also reached `max_abs = 1.045e+04` at `layer_out-26` on the same image, within
~6× of FP16 overflow.

## Changes

- **Native BF16 WMMA GEMM (`src/rf_kernels.h`, `src/kernels/gemm.hip`,
  `src/kernels/prim/math.h`):** added `x_bf16` to `struct rf_q4_k_segment` and
  `gemm_bf16_native_kernel` using RDNA3's `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`
  directly on raw BF16 weights and BF16 inputs (both `k % 256 == 0` and `k % 16 == 0`, with
  optional bias, `y16`, and multi-split). Full FP32 exponent range (`±3.4e38`) eliminates
  activation overflow and drops the 16 `bf16 → f16` weight conversions per fragment.
- **BF16 activation outputs (`src/rf_vision_ops.h`, `src/kernels/vision_ops.hip`):**
  `rf_swiglu`, `rf_gelu_tanh`, and `rf_gelu_erf` now write round-to-nearest-even BF16
  (`bf16_bits_of`) to `y16`.
- **Vision encoders (`src/rf_nemochonk_vision.c`, `src/rf_qwen4_vision.c`,
  `src/rf_inkling_vision.c`, `bench/vision.c`):** switched FFN `down` and MLP projector
  `mm_2` calls to `x_bf16 = true` (normed inputs and attention stay in `f16` where values are
  strictly bounded and `f16`'s extra mantissa bits keep teacher-forced accuracy tight).
- **Non-finite guards (`src/rf_engine.c`, `src/rf_spec.h`, `src/rf_spec.c`,
  `src/rf_server.c`):**
  - `rf_engine_encode_image` rejects any non-finite float in `out->embd` (freeing it so it
    is never cached in `embd_cache` or fed into the LLM).
  - `rf_server.c` (`decode`, `pick`) checks `logits_finite` before sampling and rejects
    out-of-range tokens (`< 0` or `>= vocab`); `rf_spec.c` (`first_token`, `verify`) fails
    without emitting if `pick` or greedy argmax returns an invalid token ID.
- **Tests (`tests/gpu/test_gemm.c`, `tests/gpu/test_vision_ops.c`, `tests/test_spec_run.c`,
  `tests/toy/toy_family.[ch]`, `tests/test_server_toy.py`):** added GPU tests for native BF16
  WMMA and BF16 activations on values `> 1e5`, spec tests for `-1` picks, and `TOY_NAN_ENCODE`
  / `TOY_NAN_LOGITS` server tests verifying 500 / SSE error responses.

## Verification (release, 2026-12-21)

- `mountains-final.png` (`1280×720`) through `rf_nemochonk_vision_encode`:
  `layer_out-29` `max_abs = 3.772e+05`, `nan = 0`, `inf = 0`; `projected_embd`
  `max_abs = 2.085`, `nan = 0`, `inf = 0` (`1,221` tokens).
- Golden ViT verification (same tolerances, none loosened):
  - `test_inkling_vision`: **passed** (`exact` teacher-forced `projected 1.8e-3` cos `0.999998`,
    LLM KL `6.52e-4`; `resize` `projected 1.72e-3` cos `0.999999`, LLM KL `4.98e-4`).
  - `test_qwen4_vision`: **passed** (`exact` teacher-forced `projected 1.59e-3` cos `0.999999`,
    LLM KL `5.86e-3`; `resize` `projected 1.58e-3` cos `0.999999`, LLM KL `0.48`).
  - `test_nemochonk_vision` ViT checks: `exact` teacher-forced worst `layer_out-19` `3.66e-3`
    (cos `0.999997`), `projected 1.88e-3` (cos `0.999998`); `resize` teacher-forced worst
    `layer_out-29` `1.72e-3` (cos `0.999999`), free-running `layer_out-29` `0.03` (cos
    `0.999560`), `projected 0.113` (cos `0.993781`).
- GPU/unit/server tests (`test_gemm`, `test_vision_ops`, `test_spec_run`, `test_engine_toy`,
  `test_server_toy.vision`) and `tools/check.sh commit`: all non-OOM steps passed (NemoChonk
  95B LLM model tests could not allocate 52.5 GB while the local `rifosh serve` process held
  GPU memory).
