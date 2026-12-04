# 2026-12-04 — Launch fusion: 1677 → 865 launches, 23.6 → 19.7 ms per token

Branch `expert-matvec`, after the [rms_norm entry](2026-12-04-rms-norm-kernel.md). After the
mix and rms_norm fixes, most small kernels were ~1–2 µs of work behind a ~2.5 µs boundary
each. This round cut the number of launches.

## Where the gap comes from

- **Not the host.** Enqueueing a whole token (all launches, no waiting) takes 1.8 ms of host
  time against 19.7 ms of GPU time, measured with a temporary timer around `layers()`. The
  GPU is never starved.
- **Not fixed by HIP graphs.** `bench_ops` replayed the mix's 120 calls and rms_norm's 394
  calls once captured in a graph: 4.90 → 4.73 and 2.74 → 2.57 µs per call. That is ~6%, and
  the cost was turning position and key count into device-side values. Not pursued.
- **Not runtime knobs.** `HIP_FORCE_DEV_KERNARG`, `GPU_MAX_HW_QUEUES=1`,
  `HSA_ENABLE_SDMA=0` and `DEBUG_CLR_KERNARG_HDP_FLUSH_WA=0` change nothing (±0.05%).
- What is left is GPU-side: each kernel boundary on one stream costs ~2.5 µs (a guess at the
  cause: the barrier and the cache writeback/invalidate between dependent dispatches). The
  profile's span minus busy time is 2.25 ms over 865 launches.

So the only lever is fewer kernels.

## What was fused

Rows in order of the work. "Same bits" means equal to the separate calls on every output,
history and cache; `tests/gpu/test_fused.c` checks each fused kernel against the calls it
replaces, bit for bit.

| Fusion | Launches per token | Same bits? |
|---|---|---|
| Loop controller: 2 norms + down projection, then gain/forget projections + update | 576 → 192 | no: the matvec sums run in another order (test to 2e-6 relative) |
| All dense Q4_K projections of a visit (q, rel, sink, gate, k, v, both conv taps) in one launch of up to 8 segments | ~330 → 48 | yes, each segment equals the one-matrix kernel |
| clip q, conv k, clip k, conv v, V norm, clip rel, store K/V → `rf_attention_prep` | 7 → 1 per visit | yes |
| depth mix + the rms_norm after it (attention inputs without messages, FFN without messages, output) | −~100 | yes |
| attention + its sigmoid gate | 48 → 0 extra | yes |
| post-attention and post-FFN convolution + residual add | −88 | yes, after a fix (below) |
| router matvec + router + scale, with the last workgroup running the router | 3 → 1 per visit | yes |

The controller kernels: down reads both inputs into registers as float4s, normalizes them
as rms_norm does (same pair sum), then takes 4 rows of the 64 × 4608 projection per
workgroup. Up gives each channel to a half-wave (16 lanes × float4 = one 64-wide row of gain
and forget), 2 channels per thread with all loads issued first. `bench_ops` (96 controllers
with their own 2.36 MB of weights each, 226 MB a token): 3243 µs in the first version
(scalar loads, 23 µs per down kernel), **1655 µs** after vectorizing and sweeping rows per
workgroup (1, 2, 4) and channels per thread (2, 4, 8). Down runs at ~150 GB/s, up at
~167 GB/s; each is ~7–8 µs, so latency, not bandwidth.

The router's matvec loop is now unrolled by 6 so that several loads are in flight (same sum
order).

## Results

`rifosh generate -n 64` on the golden prompt, release preset, two runs each:

| Step | ms per token | tok/s |
|---|---|---|
| Before (rms_norm commit) | 23.59 | 42.4 |
| Fused loop controller | 21.95 | 45.5 |
| + segmented projections, attention prep | 20.20 | 49.5 |
| + mix+norm, gated attention, conv+add, fused router | **19.66** | **50.9** |

Per-token profile now (`rocprofv3`, 20 decode tokens): 865 launches, 18.1 ms busy, 20.3 ms
span. Dense projections run at ~226 GB/s in one launch (2.39 ms, was 4.9 ms over ~330
launches at 94–200 GB/s).

## Same bits, and the traced path

The teacher-forced golden test gives the same counts as after the controller fusion. The
controller changed some values, since its sums run in another order: Qcur 2, Kcur 1,
Vcur 5, Rcur 2, kqv_out 2, ffn_inp 5, attn_out 7, ffn_moe_out 64 above 1e-5. All within
bounds. Everything after it was bit-identical.

A traced run may replace a tensor with llama.cpp's value. A fused kernel would already have
used the old value. So when tracing is on, the forward pass re-runs the consumer after the
trace. This applies to the KV store after Kcur/Vcur, the gate after kqv_out, and the add
after attn_out/ffn_out. The router splits back into matvec, router and scale. This means
the golden test does not see the fused versions of these. That is the reason for
`test_fused.c`.

**It found a bug the golden test could not.** The fused conv + add let `-ffp-contract=fast`
turn `(x + s) * inv` and `base + that` into one FMA. The separate kernels round the product
first. In the traced run, the add re-ran unfused, so the golden counts did not move. One
`#pragma clang fp contract(off)` fixed it. This is the third time contraction has changed
rounding (mix softmax, the add here). It is worth making `-ffp-contract=on` the default
(open question 2 of the [mix entry](2026-12-04-mix-kernel.md)).

## Next

- What remains per token: MoE gate+up 5.1 ms and down 4.0 ms (ideal 4.8 + 3.6), dense Q4_K
  2.4 + 0.9 (out), output Q6_K 1.6, controllers 1.5, mix 0.85, router 0.6, the rest ~0.9,
  gaps ~2.3.
- Gaps: 865 launches at ~2.6 µs. The next cuts would be the MoE pair (gate+up and down),
  the controller pair, and the out projection with the conv+add after it.
- Batched forward and the DSpark drafter: one weight read for several tokens.
