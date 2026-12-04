# 2026-12-04 — Contraction policy: `-ffp-contract=on` for C and HIP

Branch `expert-matvec`. Every C and HIP file of rifosh now compiles with `-ffp-contract=on`
(top-level CMakeLists.txt, and `tools/no_scratch.sh`, which compiles the kernels itself).
A multiply fuses into an add only within one expression, as written, never across
statements.

## Why

- **HIP's default is `fast`**: the backend fuses a multiply into an add in a later statement,
  so rounding followed the code's shape, not the source. That changed bits three times:
  the mix's softmax ([entry](2026-12-04-mix-kernel.md)), conv + residual add when the two
  kernels were fused ([entry](2026-12-04-launch-fusion.md)), and the batched Q4_K matvec
  when its token loop moved into a helper ([entry](2026-12-04-batched-forward.md)). Each
  needed a test that compared two of our own kernels to find it.
- **For C, the compilers disagreed.** clang's default is `on`; gcc's in an ISO mode
  (`-std=c2x`) is `off`. With `-march=native` (FMA on Zen 5), the gcc and clang builds of
  the CPU reference rounded `a * b + c` differently. A check with gcc 16.2 and ROCm's clang:

  | | `a * b + c` | `t = a * b; t + c` |
  |---|---|---|
  | gcc default (ISO C) | separate | separate |
  | gcc `on`, clang default / `on` | FMA | separate |
  | `fast` (either) | FMA | FMA |

## What changed

Device code, `fast` → `on`, counted in the gfx1151 assembly (FMA-family instructions):

| file | fast | on |
|---|---|---|
| ops.hip | 13871 | 11694 |
| draft.hip | 2042 | 1958 |
| flash.hip | 1314 | 1243 |
| gemm.hip | 879 | 823 |
| moe_legacy.hip | 899 | 881 |
| moe_decode.hip | 787 | 767 |
| tier.hip | 1622 | 1614 |
| moe_q4_k.hip | 2512 | 2514 |

**Speed: no change.** Same machine state, `fast` then `on` twice: n=1 19.66 / 19.68,
19.67 ms; n=4 36.29 / 35.98, 35.98; n=8 51.40 / 51.09, 51.38; prefill 4096 tokens 1319 /
1317, 1320 tok/s. The kernels are bandwidth- or latency-bound; the FMAs lost are not on the
critical path.

**Tests: all pass** (the gate, and the model tier with the golden dump). The bit-equality
tests (batch against single token, fused against separate kernels) compare our kernels with
each other, so both sides changed alike.

**Against llama.cpp:** teacher-forced (each op fed llama.cpp's inputs), every count and
worst error is identical under both flags. Free running, the runs drift differently, as
rounding flips compound: with llama.cpp's rounding, the top-k picks that differ from
llama.cpp went 83 → 105 of 336, and the final logits' error 0.024 → 0.053; in f32 114 → 114
and 0.050 → 0.053. All three steps still pick llama.cpp's token. One 5-token prompt cannot
say which flag drifts less. A longer dump (progress.md, Next) can. ggml's CPU code is built
by gcc in GNU mode, i.e. `fast`, in its own code shape, so neither flag copies its rounding
in general. Where it matters, the source must say so.

## The pragmas stay

The nine `#pragma clang fp contract(off)` (ops.hip, moe_legacy.hip) are still needed under
`on`: changed to `on`, six tests failed (`grouped_experts_give_each_token_its_own_bits_*`,
four in `test_forward_batch`), so some guard one expression, not only a later statement.

## The batched Q4_K kernel keeps its shape, for another reason

`segments_q4_k` was kept in one piece because moving its token loop into a helper changed
which products `fast` fused. Under `on` the helper gives the same bits (test_batch passes),
but the `__builtin_amdgcn_sched_barrier` inside it no longer keeps the next tokens' loads
back: 173 → 256 VGPRs at T = 8 (T = 5: 224, T = 6: 251), 168-324 bytes of scratch at T = 7
and 8, and a batch of 8 went 51 → 82 ms. `#pragma unroll 1` on the block loop did not
help. The kernel stays as it was; its comment now gives this reason.
