# 2026-12-04 — The whole model runs

Branch `expert-matvec`, after the MoE fusion entry. Goal: token ids in, logits out, on the
GPU, checked against the golden dump (`q4km-cpu-france`: the 5-token prompt "The capital of
France is", then 2 decode steps).

## What was built

| Piece | Where |
|---|---|
| Model loader: checks hparams, uploads the GGUF data section (256 MB copies), points every tensor of the graph at it | `src/rf_model.{h,c}` |
| Kernels for everything but the MoE: rms_norm, f32 and Q6_K matvecs, input rounding as llama.cpp's CPU backend does it, depth mix, loop control, clip, short convolution, KV store, attention (rel bias, sinks, SWA window, GQA), router, softcap and elementwise ops | `src/kernels/ops.hip`, `src/rf_ops.h` |
| The forward pass, one token at a time: 6 prelude layers, 12 core layers × 3 passes with loop messages, 6 coda layers, output; 48 KV caches and conv histories | `src/rf_forward.{h,c}` |
| Q6_K and F32 on the CPU side: dequantize, reference matvec, Q8_K input rounding | `src/rf_quant.c`, fixtures from gguf-py |
| Token ids → text (byte-level BPE decode only; no encoder yet) | `src/rf_vocab.{h,c}` |
| `rifosh generate MODEL 371,151451,... [-n N] [--llama-rounding]`: greedy decoding with timings | `src/main.c` |

The pass follows llama.cpp's graph (`src/models/inkling2*.cpp`) op for op. The trace hook
(`rf_forward_options.trace`) hands each intermediate tensor to a callback under llama.cpp's
name, and the callback may overwrite it. That is how the test below feeds llama.cpp's
values back in.

## Does it match llama.cpp?

**Tokens: yes.** All three golden steps pick llama.cpp's token, both with matmul inputs in f32
and with llama.cpp's 8-bit input rounding emulated:

```
$ build/release/src/rifosh generate ~/.lmstudio/.../Inkling-2-Mini-Q4_K_M.gguf 371,151451,149879,151194,149884 -n 40
The capital of France is Paris.

A. Proper noun
B. Common noun
...
```

**Every op, on llama.cpp's inputs** (`test_forward_golden`, `every_op_matches_llama_cpp_on_its_inputs`).
Each traced tensor is compared with the golden one, then replaced by it, so every op is
checked on exactly llama.cpp's inputs. All 336 visits are covered: global layers, the loop
controllers on passes 1 and 2, and the output. Relative error is ‖ours − llama‖ / ‖llama‖,
with llama.cpp's rounding emulated:

| Tensor | Compared | Above 1e-5 | Worst |
|---|---|---|---|
| ffn_moe_logits, probs, weights_norm | 336 each | 0 | 2.0e-7 |
| ffn_moe_topk | 336 | 0 differ | exact |
| ffn_out, l_out | 336 each | 0 | 2.1e-7 |
| result_norm, result_output | 3 each | 0 | 1.6e-7 |
| Qcur, Kcur, Vcur, Rcur, kqv_out, ffn_inp, attn_out | 280–336 each | 2–7 each | 8e-4 (attn_out 3.6e-3) |
| ffn_moe_out | 336 | 61 | 3.2e-3 |

Typical error is float rounding (~1e-7). The outliers are *rounding flips*. An input value
that lies within ~1e-7 of a Q8 rounding boundary rounds the other way, which moves its
matmul by up to ~1e-3. Our inputs differ from llama.cpp's by ~1e-7 wherever we compute them
ourselves (a norm, a depth mix), so flips are rare. ffn_moe_out has the most because it
re-rounds 8 × 1152 SITU outputs per visit, and one flip among 9216 values is enough. The
test bounds the outliers: none above 1e-2, at most a third of ffn_moe_out comparisons and a
twentieth of any other above 1e-5.

**Free running** (no forcing), the flips compound over 48 visits:

| Mode | result_output rel err (worst of 3) | Visits with other experts |
|---|---|---|
| llama.cpp rounding | 2.4% | 72 of 336 |
| f32 inputs | 5.0% | 115 of 336 |

The tokens still match, with margins of several logits. The rounding flips make exact
free-running agreement impossible in either mode. Only teacher forcing can show that each op
is right.

### Precision findings

- **Attention Q stays f32.** Rounding Q to f16, as llama.cpp's non-flash path does, makes
  kqv_out 2.2e-5 off; keeping it f32 gives 2.4e-7. The golden dump used flash attention.
  Emulating the non-flash f16 softmax weights also made the error worse. K and V are f16 in
  the cache, as in llama.cpp.
- **Router scale after the trace.** llama.cpp's `ffn_moe_weights_norm` is traced before the
  ×8 `ggml_scale`, so rifosh does the scale as a separate op. Then a forced weights_norm
  takes effect.
- On the first layer of each block, llama.cpp names the attention output `ffn_inp`, not
  `attn_out`. The latter is missing from the dump for those layers.

## Mutation checks

Bugs planted one at a time (the scripts are in this session's scratchpad; rerun them by hand):

| Mutation | Caught by |
|---|---|
| ops: SWA window off by one; rel-bias extent ignored; GQA interleaved instead of grouped; sink sign; sink dropped from the sum; conv lag order; conv history shift; τ ignored; router tie order; router bias ignored; router norm; mix scores unnormalized; attention reads the wrong V dim | `test_ops` |
| forward: pass 2 shares pass 1's slots; bank includes the prelude output; loop messages Q/V swapped; global conv divisor 5 for 9; a windowed layer with messages shares one input; global K uses the Q norm | teacher-forced test only (**tokens still right**) |
| forward: FFN controller uses the Q weights; block pushes the attention output; blocks not reset per pass | all three forward tests |
| mix states in reverse order; sink left out of the softmax max | nothing: equivalent (softmax over states does not depend on order; the max subtraction cancels) |

Six real bugs still pick the right tokens on this prompt. A token-only check would have let
them through.

`test_ops` also covers ground the 7-token dump never reaches: 1500 and 3000 keys (past the
1024 window and the bias extent), τ = 1.25, router ties, and argument rejection.

## Speed: first measurement

`rifosh generate` on the golden prompt, `-n 40`, release preset:

```
prompt: 5 tokens in 0.128 s (39.11 tok/s)      # token by token, no batched prefill
decode: 40 tokens in 1.031 s (38.80 tok/s, 25.77 ms/token)
```

That is 3262 MiB / 25.77 ms ≈ **133 GB/s**, 55% of the 240 GB/s ceiling (70 tok/s). A
kernel trace (`rocprofv3 --kernel-trace`, 20 decode tokens, per token) shows where it goes:

| Kernels | Launches | ms | Note |
|---|---|---|---|
| gate+up+SITU (Q4_K, 8 experts) | 48 | 5.15 | as benchmarked in isolation |
| down+sum (Q8_0 20, Q5_0 28) | 48 | 3.94 | as benchmarked |
| dense Q4_K matvecs (attention, conv projections) | 332 | 4.06 | 715 MiB budget: ~0.9 ms over ideal |
| matvec_f32 (loop controllers, router) | 336 | 2.52 | ~271 MiB: ~110 GB/s |
| mix | 120 | 2.03 | **tiny data; 17 µs each** |
| matvec_q6_k (output, some attn_v) | 21 | 1.84 | output alone ideal 1.58 |
| rms_norm | 394 | 1.76 | 4.5 µs each, latency |
| clip, short_conv, attention, router, others | ~800 | 1.40 | |
| **Busy** | **2061** | **22.7** | |
| Span, gaps included (under the profiler) | | 27.1 | ~2 µs per launch |

The MoE runs as fast inside the model as in its benchmark. Most of the remaining ~11 ms is
not bandwidth:

- **mix** is about 1.8 ms slower than it should be (guess: one block per query serializing
  over 2304 values, not measured).
- **~2000 launches** cost ~4.4 ms in gaps.
- **rms_norm** and the small elementwise kernels could be folded into their neighbours.
- **matvec_f32** reaches only ~110 GB/s.

## Open questions and next steps

1. **Speed**, in order of ms to win: the mix kernel, launch count (fuse norms and elementwise
   ops into neighbours, then HIP graphs), matvec_f32 bandwidth, the dense Q4_K shapes.
2. A longer golden dump (hundreds of tokens), to see whether the 2–5% free-running drift
   ever changes a greedy token, and to run the full model past the 1024 window. Today only
   `test_ops` reaches past it.
3. f32 or rounded inputs by default? Both pick llama.cpp's tokens here. f32 is the default
   (no rounding kernels, less traffic); rounding stays for checking.
4. A tokenizer encoder (GPT-2 pre-tokenizer + merges), so the CLI takes text.
5. Batched prefill: the prompt now runs token by token at decode speed.

*Since:* all five were taken up. 1: the [mix](2026-12-04-mix-kernel.md) and
[launch fusion](2026-12-04-launch-fusion.md) entries (HIP graphs gave ~6% a call there and were
not pursued). 2 and 3: [long golden dumps](2026-12-04-long-golden.md); f32 stays the default.
4: [tokenizer](2026-12-04-tokenizer.md). 5: [batched forward](2026-12-04-batched-forward.md),
then [prefill](2026-12-04-prefill.md).
