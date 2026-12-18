# NemoChonk's forward pass, a token at a time (2026-12-18)

Milestone 3 of the plan (notes/2026-12-17-nemochonk-nano-plan.md): NemoChonk Nano's model
file, its kernels and a one-token forward pass, held to llama.cpp's golden dump. New:
`rf_nemochonk.c` (the loader), `rf_nemochonk_forward.c` (the pass),
`kernels/nemochonk.hip` (`rf_nemochonk_ops.h`: the wide residual's read and write, GDP's
convolution, delta rule and gated norm, attention with one KV head, the router, the clamped
ReLU^2), and the modules `nemochonk` and `kernels_nemochonk` in `tools/layers.py`. The
products are the shared ones: `rf_matvec_q8_0_tokens`, `rf_matvec_f32` (the router), the MXFP4
expert kernels (notes/2026-12-18-nemochonk-mxfp4.md).

## The file

One file: the two published ones merged by llama.cpp's
`llama-gguf-split --merge` (into `~/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf`,
53.38 GB, 1048 tensors, 2026-12-18). The loader refuses a split file, saying so. It reads the
layout from the file (the mixer by `head_count_kv`, the FFN by the two width arrays: 8 MQA
blocks, 4 dense FFNs, 28 MoE blocks, 8 blocks with no FFN) and checks every tensor's shape
and type. Token embeddings stay in the mapping (a row dequantized on the host a token, as
Qwen4's), the rest goes to the device: 48.90 GiB, loaded in 4.9 s from the page cache.

## The graph, as llama.cpp has it (src/models/nemochonk.cpp)

What the plan did not say, or said otherwise:

- The 3 streams sit side by side, value i's three together (`[3 i + s]`). A read is a
  weighted sum of the three, then the RMS norm; a write is the 3 x 3 mix (F16) of the streams
  plus each stream's weight times the update.
- The MoE's router and latent down projection read the streams before the token mixer writes
  them (`hc_moe_read`, `ffn_pre_exp_norm`); the shared expert reads them after it
  (`hc_ffn_read`, `ffn_norm`). The routed sum is RMS-normed (`ffn_routed_norm`), projected up,
  and added to the shared expert.
- GDP: q, k and v come from three products (q 3072, k 3 x 3072, v 3 x 1536), convolved
  together. The three delta updates of a token use one k and one v each; the decay applies on
  the first, q is read after the last. llama.cpp pads v from 64 to 128 to make the state
  square, but a column of the state depends only on its own v, so the pass keeps the 64
  columns that are read (24 x 128 x 64 floats a block).
- MQA has no position encoding and no norms on q or k; 16 query heads of 256, one KV head.

## Against the golden dump

`tests/model/test_nemochonk_golden.c`, on `~/models/nemochonk/golden/cpu-france` (the
prompt "The capital of France is" and 3 greedy steps), release, 2026-12-18:

    RIFOSH_NEMOCHONK=~/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf \
    RIFOSH_NEMOCHONK_GOLDEN_DIR=~/models/nemochonk/golden/cpu-france \
    build/release/tests/test_nemochonk_golden

- Teacher forcing (each traced tensor replaced by llama.cpp's, its rounding emulated): every
  name within float rounding but three. `l_out` 19 of 360 above 1e-5 (worst 3.0e-3) and
  `ffn_moe_up` 2 of 252 (worst 7.7e-4): an input within ~1e-7 of a Q8_0 rounding boundary
  between two traces rounds the other way. `kqv_out` 7 of 72 above 1e-5, worst 2.7e-5: the
  softmax is added in another order, through exp. Experts: the same 2520 choices.
- Free running: llama.cpp's 4 greedy tokens in both modes. Some experts differ (a near tie
  goes the other way, and the drift grows from there): 59 of 2520 with the rounding, 52 in
  f32. With them the tensors drift to ~14% at mid-depth, and the logits end 4.1% (rounding)
  and 2.6% (f32) from llama.cpp's. The count moves with any change that moves a bit: 44 with
  the rounding before attention's q went back to f32 (below), which made each op closer.

The test counts an expert choice as different when it holds an expert llama.cpp's does not.
Compared in order, as Inkling's test compares, 133 of 252 differed: near-equal experts swap
places in the list without changing it.

### What it took

Each found by the comparison, in this order:

| | effect on the dump | fix |
|---|---|---|
| The pass zeroed its memory with `hipMemset`, on the null stream, and ran on a non-blocking stream: the zeroing could land after the first token's embedding. | the first token's `attn_norm-0` 100% off | `hipMemsetAsync` on the pass's stream, then a sync. (Inkling's and Qwen4's streams are blocking: not affected.) |
| A plain f32 KV cache. llama.cpp's is F16 (the dump converts F16 tensors to f32, so its index says f32). | `kqv_out` 2.4e-4 | f16 caches, always, as Qwen4's. Rounding q to f16 as well (as I read ggml's flash attention for an F16 cache) left it at 1.6e-4; q in f32 gives 2.7e-5, as LEARNINGS says for Inkling. |
| The streams rounded to f16 for the F16 mix, as ggml rounds the input of an F16 product. llama.cpp's CPU backend does not, here. (Why not was not looked into.) | `l_out` 2e-4 in every block | the streams go in as f32: `l_out` 1e-8 |
| The read's three products added in double. ggml's x86 `vec_dot_f32` adds a row shorter than its vectors in float, with the products fused (FMA). | `attn_norm-0` 3.7e-8 (1 ulp here and there); free running, `l_out-0` 6.5e-4, as Q8_0 rounding turns ulps into flips | `fmaf` in order: `attn_norm-0` bit for bit, free-running `l_out-0` 2e-6 |
| Q8_0 rounding of a block of subnormals (squares of tiny activations): 127 / amax is inf, 0 x inf NaN. ggml's x86 code turns the NaN into an int8 and multiplies it by the f16 scale, 0. | `ffn_moe_out` NaN in 2 of 252 | a block whose f16 scale is 0 rounds to zeros: `rf_round_input` and `rf_ggml_round_input`, Q8_K too (the same with an infinite iscale). Tested on both. |

The mix's own sum in double or in float with FMA gave the same bits on the dump.

## Speed

Not tuned. Decode, after the 6-token prompt, 64 greedy tokens: 32.09 ms a token, 31.2
tok/s (a scratch program over `rf_nemochonk_forward_token`, argmax only; release,
2026-12-18). A token reads ~5.3 GB (the Q8_0 matrices 3.55 GB, the output 0.85, ten
experts in each of 28 blocks 0.94; from the file's tensors, not measured), so ~165 GB/s.
Where the time goes is not measured.

## Open

- DSA: attention is dense, as llama.cpp's is up to its top_k (2048) positions. The indexer's
  tensors are loaded and checked, not used.
- Batches, prefill (the plan's milestone 4 on), the engine (`rf_engine_nemochonk.c`: then the
  five exports in `tools/exports.py`'s KEPT go), the chat format, MTP.
- Why llama.cpp's CPU backend multiplies the F16 mix by f32 streams.
