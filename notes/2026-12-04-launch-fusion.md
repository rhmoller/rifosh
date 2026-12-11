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

## The convolution in the mix after it (2026-12-05)

At position 2000 a decode token was 580 launches, 18.98 ms busy and 20.50 wall: 1.5 ms of
gaps. 88 of the launches were `short_conv_add_kernel` (2.0 us, then a 2.1 us gap), and each
was followed by a `mix_kernel` whose last state (cur) is its output. Both are elementwise
over the 2304 channels.

Now for one token `conv_add` only records its arguments (`rf_forward.conv_pending`), and the
next `mix_then` with one column whose cur is that output passes them to the mix
(`rf_mix_states.conv`). The mix computes channel i's convolution as it loads cur
(`conv_state`: `conv_window`, then the add with contraction off, as `conv_add_channel`
does), and writes y, the sum and the history. Any other launch runs the pending convolution
first: `LAUNCH` calls `flush_conv` before evaluating its expression, so nothing can read y,
the sum or the history before they are written. Not for:

- batches: a token's convolution needs the tokens before it in the batch, which the mix
  workgroups of those tokens do not wait for;
- mixes of several columns (the global layers' Q, K and V inputs): one workgroup would move
  the history on while the others still read the old one (28 a token remain);
- traced passes, and the experts' deferred sum (`picked`), which have their own kernel.

Same bits: `test_forward_batch` compares batches against single tokens (which now take the
fused path) bit for bit, `test_forward_golden` and `test_golden` pass, and the new
`mix_with_its_convolution_is_the_two_launches` (`test_fused`) checks the output, y, sum and
history against the two launches, with and without the add, normed or not.

580 -> 512 launches a token. The mixes that took a convolution grew ~2 us (`mix_kernel<2u,
true>` 4.9 -> 7.1). `bench_forward` at position 2000, one token, three runs: 20.46-20.54 ->
19.87-19.93 ms. That is more than the 60 launches' kernels and gaps (~0.25 ms) would give.
I don't know why; a guess is the gap after a long kernel (the next launch now has its mix's
work to overlap).

## A core visit's three controllers in one launch (2026-12-05)

A core visit ran its Q, K and V loop controllers as three `control_fused_kernel` launches in
a row, ~17 us each, each mostly waiting between its phases (down, then up, then the norm).
They are independent: `rf_loop_controllers` now takes up to three of the same shape, each on
its own counters (the forward pass has three sets), and runs them in one launch. Every
controller's down workgroups come first, then the up ones, then the norms, so the
workgroups a phase waits for are dispatched before it. The kernel picks its controller with
a switch on constant indices: a variable index into the by-value arguments would have put
them all in scratch (LEARNINGS). Otherwise (no counters, more than RF_BATCH_MAX tokens,
shapes that differ, shared counters) they run one after another as before.

Same bits: `controllers_in_one_launch_are_each_alone` (`test_batch`) compares out, normed and
low with each controller alone, at 1, 5 and 8 tokens, twice on the same counters; the model
tests pass. 512 -> 464 launches a token. `bench_forward` at position 2000, ms a batch:

| n | 1 | 2 | 4 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| before both fusions | 20.46-20.54 | 29.29 | 38.03 | 45.55 | 49.56 | 53.37 |
| the convolution in the mix | 19.87-19.93 | | | | | |
| and the controllers | 19.72-19.78 | 28.72 | 37.42 | 45.16 | 49.07 | 52.86 |

## Next

- What remains per token: MoE gate+up 5.1 ms and down 4.0 ms (ideal 4.8 + 3.6), dense Q4_K
  2.4 + 0.9 (out), output Q6_K 1.6, controllers 1.5, mix 0.85, router 0.6, the rest ~0.9,
  gaps ~2.3.
- Gaps: 865 launches at ~2.6 µs. The next cuts would be the MoE pair (gate+up and down),
  the controller pair, and the out projection with the conv+add after it.
- Batched forward and the DSpark drafter: one weight read for several tokens.

*Since:* the MoE pair is one launch a token ([entry](2026-12-04-moe-decode-launches.md)), and
so is the controller pair, with the norm after it
([batch segments](2026-12-04-batch-segments.md#one-launch-for-both-kernels)). The out
projection was not fused with its convolution; the convolution went into the mix after it
(above). The batched pass and the drafter: [batched forward](2026-12-04-batched-forward.md),
[DSpark](2026-12-04-dspark-drafter.md).
