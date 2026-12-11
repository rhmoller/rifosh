# 2026-12-04 — rms_norm: the mix kernel's fix, carried over

Branch `expert-matvec`, after the [mix kernel entry](2026-12-04-mix-kernel.md). rms_norm had
the same two costs the mix had: two global passes over the row around a reduction, and f64
sums. It runs 394 times per decode token.

## The shapes

Counted on the golden prompt with a temporary debug print, as for the mix. Per decode token:

| Rows × n | Weight | Calls | Where |
|---|---|---|---|
| 1 × 2304 | none | 192 | the loop controllers' norms of the stream and the message |
| 1 × 2304 | yes | 154 | attention, FFN and output norms; the embedding norm |
| 8 × 128 | none | 48 | the per-head V norm |

`bench_ops` now replays these 394 calls too (metric `ops.rms_norm.us_per_token`).

## Result

| Version | µs per token (bench) | µs per call | In model, ms per token |
|---|---|---|---|
| Two passes, f64 sum | 1847 | 4.69 | 1.76 |
| One read into registers (weight too), float-pair sum, one reduction, FMA-corrected divide | **1073** | **2.72** | **0.73** |

`bench_ops`, release preset, three runs within 0.3%. The in-model numbers come from a
`rocprofv3` kernel trace of `rifosh generate` over 20 decode tokens. A call is now ~1 µs of
kernel and ~1.8 µs of launch gap, so the next win is launch count, not the kernel.

Decode, `rifosh generate -n 64` on the golden prompt, two runs: 24.5 → **23.6 ms per token
(40.8 → 42.3 tok/s)**.

## Same bits

- `rms_norm_matches_ggml_bit_for_bit` (it replaces the 4e-6 tolerance test) compares with a
  CPU reference in ggml's order: float squares summed in double, in sequence. The CPU
  reference must match exactly. Shapes: 3 × 2304 weighted in place, 8 × 128, 1 × 100,
  2 × 3000. Magnitudes run from 3/4096 to 12288, with and without one outlier 300× the rest
  in each row (where a float sum loses the small squares). The old f64 kernel passes it; so
  does the new one.
- The teacher-forced golden test gives exactly the previous counts (Qcur 2, Vcur 7,
  attn_out 7, ffn_moe_out 61 above 1e-5).
- Mutations: dropping the pair sum's low part, an uncorrected divide, skipping the last
  element, or ignoring the weight each fail the bit-exact test (and the first two the mix
  tests too).

`rf_rms_norm` now rejects n > `RF_NORM_MAX_N` (3072), like `rf_mix`: the row lives in
registers, 12 values per thread. The model needs 2304 at most.

## Next

- Launches: ~2000 per token at ~1.8 µs of gap each (~4 ms). Fold the norms into the kernels
  next to them, e.g. the mix and the norm that follows it. The two controller norms could
  also go into the controller's down projection. Then HIP graphs.
- The 8 × 128 V norm leaves half of each 256-thread workgroup idle. It is small (48 calls)
  and not worth a kernel of its own yet.

*Since:* the norms were folded into their neighbours, the controllers' two into the down
projection and the V norm into `rf_attention_prep` ([launch fusion](2026-12-04-launch-fusion.md)).
HIP graphs were measured: ~6% a call there, and nothing for a whole token
([one launch for the experts](2026-12-04-moe-decode-launches.md#the-gap-is-on-the-gpu)). Not
pursued.
