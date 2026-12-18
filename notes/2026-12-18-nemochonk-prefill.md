# NemoChonk's prefill on the matrix instructions (2026-12-18)

Milestone 4 of the plan (notes/2026-12-17-nemochonk-nano-plan.md), its first half: a pass of
many tokens. The pass of several tokens came first (commit 386b377: each op loops over a
pass's tokens, the products in tiles of 8 through `rf_matvec_q8_0_tokens`, each token with
the bits it gets alone). That made a 512-token prefill 4.58 s, 112 tok/s; llama.cpp on
Vulkan prompts at 670 (notes/2026-12-18-nemochonk-start.md). Now a pass of more than
`RF_BATCH_MAX` tokens, without `llama_rounding`, takes:

- its Q8_0 products (all its dense matrices) on `rf_gemm_q8_0`, a `q8_0_block` for
  `launch_gemm` in `prim/wmma_blocks.h`: 8 Q8_0 blocks, 272 bytes for 256 weights;
- its experts on `rf_moe_gemm_mxfp4`, the expert down GEMM with an `mxfp4_format`, up then
  down, the picks sorted by expert (`rf_moe_sort`, now up to 512 experts) in chunks of 1638
  tokens (the sort's 16384 picks), then `rf_moe_weighted_sum`;
- its router on `rf_gemm_f32`, Qwen4's router prefill kernel moved to `gemm_f32.hip`, its
  extra row optional.

A pass of up to `RF_BATCH_MAX` tokens keeps the batch kernels and their bits.

## Measured

A scratch timing program (not in the tree): load the merged MXFP4_MOE file, create a pass
with `max_context` N + 64 and `max_tokens` N, prefill N tokens (ids 1000 + (7919 i mod
50000)), then 4 batches of 8 and 16 single tokens; twice, the second run shown. Release
preset, 2026-12-18, nothing else on the GPU.

| Prompt | Before | Q8_0 GEMM | + expert GEMMs | + router GEMM |
|---|---|---|---|---|
| 512 | 112 tok/s (4.58 s) | 193 (2.66 s) | 781 (0.655 s) | 958 (0.534 s) |
| 1024 | | | | 1012 |
| 2048 | | | 196 (see below) | 894 (2.29 s) |
| 4096 | | | | 751 (5.45 s) |

Batches and single tokens did not move: a batch of 8 91.5 ms (11.4 ms a token), a token at
position ~540 33.2 ms.

Where a 512-token prefill went, from timers around each part of a layer (a
`hipStreamSynchronize` before and after each, so the parts add up to more than the pass;
first run):

| Part | Before the router GEMM | After |
|---|---|---|
| GDP (its 7 products, convolution, delta rule, norm) | 0.175 s | 0.179 s |
| of which the convolution and the delta rule | | 0.078 s |
| Attention (8 MQA layers) | 0.030 | 0.030 |
| Router | 0.144 | 0.022 |
| Latent down | 0.004 | 0.004 |
| Experts | 0.219 | 0.221 |
| Shared expert | 0.031 | 0.032 |
| Dense FFNs | 0.016 | 0.016 |

## The bits

A prefill of more than 8 tokens no longer gives the bits of batches: the GEMMs take f16
inputs and sum in another order, as Qwen4's and Inkling's prefill do. A new golden test,
`a_prefill_pass_matches_batches`, runs 40 tokens (the golden prompt, then the model's own
greedy tokens) as one prefill and as batches of 8 and compares the last token: the same next
token; KL divergence 9.39e-9 with the Q8_0 and expert GEMMs, 9.78e-8 with the router's too;
logits within 0.0059, then 0.020. The bound is 1e-6. The batch test still checks a prefill of
up to 8 tokens bit for bit.

## Kernels unchanged

The down GEMM learned to share a token's input between its picks (NemoChonk's up projection:
10 picks, one input). A runtime `per_row` argument changed every down kernel's code. Putting
the kernel's body in an `always_inline` device function, called with 1 by the old kernel and
with `per_row` by a new one, still changed the Q5_0 and Q6_K kernels (Q6_K: 955 instructions
against 940). What kept them: the body stays in the kernel, and the sharing comes as a last
argument of type `one_input` (empty, `per_row()` a constant 1) or `shared_input`. With
`RF_EXPERTS_SORT_MAX` at its old 256, `tools/kernel_code.sh` on this tree's objects against
HEAD's (386b377, built in a worktree) showed every existing kernel's hash, and only new
kernels added; `f32_gemm_kernel<true>` has the old `router_prefill_kernel`'s hash.

Raising the sort to 512 experts changes `rf_moe_sorted`'s layout, so the sort, the three situ
kernels and the down kernels read other offsets (that alone changes their hashes), and each
expert GEMM launches 256 more pick tiles, which return at once. `tools/bench.sh` (release,
2026-12-18): every metric within 1.5% of `bench/baseline.json`. It has no metric of the
expert GEMMs: their cost for Qwen4 and Inkling is unmeasured (small, guess).

## Dead ends and surprises

- **2048 tokens fell back.** The expert GEMMs needed the pass's picks in one sort, at most
  16384: 2048 tokens make 20480, and the pass took the per-token experts, 196 tok/s. Chunks
  of 1638 tokens fixed it. All the chunks' up products come first, so that `ffn_moe_up` is
  still traced whole before the relu^2; the down loop sorts each chunk again (one launch).
- **No profiler.** `rocprofv3` is not in ROCm 10.2's `/opt/rocm/bin` (only `rocprof` and
  `rocprofv2`), so `tools/budget.py` cannot run here now. `rocprofv2 --kernel-trace` failed to
  allocate the model's 52.5 GB (`hipMalloc`: `hipErrorUnknown`). Hence the timers.
- **Grouped expert kernels for batches: not worth it (arithmetic, not measured).** A batch of
  8 tokens picks 80 experts of 512; distinct ones expected: 512 (1 - (1 - 10/512)^8) ≈ 74.6.
  Grouping the picks by expert would save at most ~7% of the experts' bytes, which are most
  of a batch's time (0.149 s of 4 batches' 0.34 s by the timers).

## Open questions and next steps

- Attention for many queries: each query of a prefill reads every key it sees, one workgroup
  per query and head; 4096 tokens prefill at 751 tok/s against 894 at 2048. A flash kernel
  for MQA (16 query heads on one KV head, dim 256) is next for long prompts.
- GDP's delta rule runs its tokens in order, 48 workgroups of 128 threads with ~10 barriers a
  token: with the convolution 0.078 s of a 512-token prefill. The norms of q and k, the decay
  and sigmoid(beta) do not depend on the state and could be computed for all tokens first;
  a chunked delta rule would go further.
- The rollback ring for the convolution and delta states (for drafts), when there is a
  drafter: the MTP head is in no published GGUF.
- The expert GEMMs' share of a prefill against llama.cpp's: not profiled (see above).
