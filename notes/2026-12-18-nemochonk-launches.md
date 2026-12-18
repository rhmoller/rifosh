# NemoChonk's decode: fewer launches (2026-12-18)

After [attention](2026-12-18-nemochonk-attention.md), a token at short context took 31-32 ms
and read ~5.5 GB of weights (GDP's products 2.0 GB, the output 0.82, the routed experts
0.89, the shared experts 0.71, the dense FFNs 0.31, MQA's products 0.22, the router 0.17,
the latent products 0.13): ~25 ms at 220 GB/s. A token was 1037 launches (counted by a
`hipLaunchKernel` wrapper linked before the HIP library), and LEARNINGS has ~2.6 us of gap
on the GPU between back-to-back launches.

Two fusions, each with the bits of what it replaces:

- `rf_nemochonk_hc_read_norm`: a read of the streams and its RMS norm in one kernel, where
  they were `rf_nemochonk_hc_read` then `rf_rms_norm`; up to two reads of the same streams
  in one launch (a MoE block reads them twice before its mixer). It sums as the read did and
  norms as `rms_norm_row` does (prim/norm.h's `norm_scale`). `rf_nemochonk_hc_read` is gone.
- `rf_matvec_q8_0_segments`: up to 8 Q8_0 matrices of one k on the same inputs in one
  launch, each row computed by the code of `rf_matvec_q8_0_tokens` (its body moved into
  `q8_0_group`, inlined into both kernels). GDP's six products of its input (q, k, v, alpha,
  beta, gate; alpha is 24 rows and beta 72) and MQA's q, k and v take it in passes of up to 8
  tokens, unless they go on the GEMM.

1037 launches a token became 732.

## Measured

`time_ctx` (the attention entry's scratch program) built against this tree and against
HEAD's in a separate worktree, run alternately, twice each; release, 2026-12-18, nothing
else on the GPU; contexts 512 and 2048:

| | HEAD | now |
|---|---|---|
| Token | 31.42-31.79 ms (31.5-31.8 tok/s) | 29.81-29.89 ms (33.5 tok/s) |
| Batch of 8, a token | 11.2-11.3 ms | 10.2-10.3 ms |
| Prefill of 2048 | 1002-1003 tok/s | 1016-1018 tok/s |

(The attention entry's 845 tok/s for 2048 was that run's; HEAD here gives 1002.)

`rifosh serve`, the attention entry's 9033-token request: the prompt in 10.07 s (897 tok/s;
10.69 s before), then 423 tokens at 31.3 tok/s (29.5 before); the answer right. A tool
request after it (102 tokens): 32.4 tok/s, a call to the tool.

The trace timer (a scratch program: the forward pass's trace callback, a synchronize at each
traced tensor, the time between them; 8 tokens at position ~520): a GDP block without an
FFN 0.326 ms (62.5 MiB of products, ~200 GB/s); a MoE block's tail from the routed experts'
output (the routed norm, the shared expert, the latent up product, the add, the write)
0.195 ms for 28 MiB (~150 GB/s); the routed experts ~0.11 ms each way (~150-170 GB/s); the
output 3.7 ms (230 GB/s).

## The bits

- `test_nemochonk_golden`: unchanged. `attn_norm` matches llama.cpp's dump exactly (0 of
  360 above 1e-5), `kqv_out` 2.67e-5, the 40-token prefill against batches KL 3.05e-8, the
  batch test bit for bit.
- `test_nemochonk_ops` `residual_reads_match_the_reference_bit_for_bit`: the reads' sums
  computed on the CPU as ggml adds them, then `rf_rms_norm` on the GPU, against the fused
  kernel, bit for bit; 1000 and 3072 values, 3 tokens, one read and two.
- `test_draft_ops` `q8_0_segments_give_each_matrix_its_bits_alone`: 3 segments (one a single
  row, each its own output stride) for 1 to 8 tokens, 8 segments, one; against
  `rf_matvec_q8_0_tokens` bit for bit. Bad arguments.
- `tools/kernel_code.sh`: `matvec_q8_0_kernel<2>` the same; `<1>` and `<3>` to `<8>` not.
  Their disassembly against HEAD's differs in registers and order, not in arithmetic: the
  same float operations in the same order for 1 (one an FMA dual-issued in HEAD's and not
  here), 3, 4, 5, 7 and 8; for 6 the scheduler interleaves the independent sums otherwise.
  With `q8_0_group` not forced inline it was not inlined for 8 tokens.

## Open

- The MoE block's tail at ~150 GB/s: the routed norm, the shared expert's relu^2, the add
  before the write are launches of their own (fusable into the products or the write).
- The routed experts' down at ~150-166 GB/s (`bench_nemochonk`'s `moe_down_sum` 166).
- The router, F32 512 x 3072 (6 MiB a block), is 64 workgroups of a wave a row.
- 732 launches, ~1.9 ms of gaps (guess, as above).
