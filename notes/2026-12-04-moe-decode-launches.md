# 2026-12-04 — One launch for a token's experts: 20.0 → 19.65 ms a token

Branch `expert-matvec`. A decode visit's experts took three launches (router, gate+up with
SITU, down with the weighted sum), a batch's four (router, grouped gate+up, grouped down,
weighted sum). `rf_moe_decode` (src/kernels/moe_decode.hip) runs a token's three in one.
Batches keep their four: every way of fusing them tried here ran slower.

## Results

`bench_forward`, the same build with a temporary switch between the two paths, two runs
each, ms a batch:

| n | separate kernels | fused (one token) / fused (batch, best version) |
|---|---|---|
| 1 | 20.01, 19.97 | **19.63, 19.65** |
| 2 | 26.90 | 26.91 |
| 4 | 36.59, 36.62 | 36.87, 36.94 |
| 8 | 52.02, 52.37 | 52.85, 52.89 |

One token: -0.35 ms (1.7%), 96 fewer launches a token. The fused kernel takes 219 us (Q8_0
down) and 185 us (Q5_0) a visit, against 106 + 103 + 10 (+ two gaps) and 106 + 68 + 10.

## The gap is on the GPU

A whole decode token captured in a HIP graph and replayed 50 times: 20.05 ms a token against
20.00 ms launched normally. The CPU side of a launch costs nothing; what a kernel boundary
costs is GPU-side. In the profile the gap before a kernel is ~2.2 us after a small kernel and
~6.6 us after a large one (gate+up, grouped down). The runtime knobs `HIP_FORCE_DEV_KERNARG`
and `ROC_USE_FGS_KERNARG=0` change nothing; `ROC_SYSTEM_SCOPE_SIGNAL=0` hangs.

## How one kernel runs three

The grid is the router's 32 workgroups, then gate+up's 72 x 8, then down's 72, each in the
separate kernel's order. Each phase calls the separate kernel's device code (now in
`moe_q4_k.h`, `moe_pairs.h`, `router.h`; the old kernels are wrappers around the same
functions) with the coordinates its workgroup had there, so every output is the same bits.
Phases wait through counters in global memory:

- `routed`: the router's last workgroup stores the launch's number (the caller counts
  launches, so nothing needs resetting).
- `gated[e]`: each gate+up workgroup of expert e adds 1. A down workgroup waits for expert e
  just before the first step of its loop that reads e's inputs (a hook in
  `moe_matvec_sum_body`, which takes its pairs in steps of 256 so that the whole workgroup
  reaches the hook together). Down rows of the first experts start while gate+up finishes
  the last.
- `finished`: the last down workgroup sets the others back to 0.

This relies on AMD GPUs starting a kernel's workgroups in order of their index: whatever a
workgroup waits for has started, and waits only for earlier ones.

What mattered for speed (each measured on the batch version, where it was largest):

- **Polling with acquire loads empties the caches.** On gfx11 an agent-scope acquire is a
  load followed by `buffer_gl0_inv` and `buffer_gl1_inv`. Hundreds of waiting workgroups
  polling that way, and every thread fencing after the wait, kept invalidating the GL1 that
  the working workgroups read their inputs through. Relaxed polling, then one acquire by one
  thread: n=8 54.2 → 52.9 ms. The sleep between polls (1 to 16) does not matter.
- **One address per counter, a 128-byte line each.** The first version counted all gate+up
  workgroups on one word, and every empty workgroup of a batch counted too (~11K atomics on a
  few addresses at n=4): 2x slower than the separate kernels.
- **Registers are per kernel.** Down's registers set the fused kernel's: 141 VGPRs for one
  token (gate+up alone 140, so no loss there), 162-196 for a batch, which took grouped
  gate+up from 12 waves a SIMD to 7-9.

## Batches: what was tried

| Version | n=4 | n=8 |
|---|---|---|
| separate kernels | 36.6 | 52.0 |
| all in one launch, counters shared | 42.0 | 63.5 |
| one launch, a counter per group, empty groups not counted | 39.9 | 58.9 |
| two launches: router + gate+up, then down + weighted sum | 37.3 | 54.1 |
| the same, router + gate+up held to 120 VGPRs (12 waves, as alone) | 37.1 | 53.7 |
| the same, relaxed polling | 36.9 | 52.9 |
| the same, the group count in the `routed` word (empty workgroups never acquire) | 36.9 | 52.9 |

At n=8, router + gate+up is 443 us against 36.5 + 2.4 + 385 separately, and down + weighted
sum 378 us against 361 + 6.6 + 4.3. Each separate grouped kernel already runs at ~240 GB/s
on the distinct experts' bytes, so fusing them can only save gaps, and the waits cost more
than that. The 121 → 120 VGPR edge is worth noting for any kernel: 120 is 12 waves a SIMD,
121 is 10.

## Tests

`test_batch.c`: `moe_decode_is_router_situ_and_sum` compares ids, router weights, SITU and
output bit for bit with the three separate calls, for the model's shapes (the unrolled
kernels, Q8_0 and Q5_0 down) and two general ones, over four launches through the same
counters, which must end at 0 but for `routed`. Taking out down's wait for gate+up fails it.
`moe_decode_rejects_bad_arguments`. The golden and batch model tests run the fused path for
every single token.

## Next

- The router is slow for its 1.2 MB: 10 us for one token, 26 at n=4, 36.5 at n=8, because
  each wave reads its expert's row again for every token, a token at a time. Reading the row
  once for all tokens keeps each token's sum order (the bits) and should bring a batch's
  router near 5 us: ~1.5 ms of a batch of 8.
