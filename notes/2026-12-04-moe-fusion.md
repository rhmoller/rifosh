# 2026-12-04: Fusing SITU and the weighted sum into the expert kernels

Branch `expert-matvec`. Every number is `bench_moe --tokens 100` on the release preset:
decode shape, 8 experts, 48 layer visits per token, GB/s of weight bytes read.

## What was asked, and what was done instead

The request was to fuse SITU and the router-weighted sum into the down kernel, so that
gate+up writes raw gate/up values and down does everything after.

The weighted sum went into down, as asked. **SITU went into the gate+up kernel instead**,
because it was slow in down. Both separate launches are gone either way: one token's MoE is
now two kernels, `rf_moe_matvec_situ_q4_k` and `rf_moe_matvec_sum_q8_0` / `_q5_0`.

## SITU in down: tried, too slow

Down reads `x` (8 experts × 1152) many times: every row of every expert. To apply SITU on the
way in, each workgroup computed `situ(gate, up)` for all 8 × 1152 inputs into LDS (36 KB),
then ran the matvec against LDS. A workgroup had to cover all 8 experts, so it could own the
weighted sum of its rows too.

| Down kernel variant | GB/s |
|---|---|
| Unfused down, x from global (before) | 208.6 |
| SITU staged in LDS, all experts per workgroup, 16 rows | 126 |
| Same, SITU replaced by a plain copy into LDS | 146 |
| Same with 4 / 8 / 32 rows per workgroup | 89 / 120 / 154 |
| Same structure, x read from global, no LDS staging | 204 |

The copy-only row says most of the loss is the staging itself, not the transcendentals: 36 KB
of LDS per workgroup cuts occupancy, and every workgroup repeats the 8 × 1152 staging. More rows
per workgroup amortize it but cannot reach the 204 of the global-read version (guess: too few
workgroups left to hide memory latency at 32 rows; not profiled).

## SITU in gate+up: free

gate+up computes each gate row and its up row anyway; they only have to land in the same wave.
The kernel's 8-lanes-per-row layout now pairs row groups: group 2j computes gate row j and
group 2j + 1 up row j. After the 8-lane reduction, one `__shfl_xor` across 8 lanes brings up
next to gate, and lane 0 of the even group writes `situ(gate, up)`. Each workgroup still
streams 32 rows, now 16 gate rows and the matching 16 up rows. VGPRs stay at 140, occupancy at
10 waves.

| Kernel | GB/s |
|---|---|
| gate_up (plain) | 211.7 |
| gate_up_situ | 210.5 |

Within run-to-run noise (an earlier run gave 213 for both). Its output is half the size too:
1152 floats per expert instead of 2304.

## The weighted sum in down

`moe_matvec_sum<Pair>` in `moe_legacy.hip`. A workgroup owns a tile of rows for all experts.
Partial sums per (expert, row, block pair) go to LDS; then each (expert, row) is reduced in order
and multiplied by its router weight; then each row adds the 8 products in order of expert.
This follows llama.cpp exactly: `ffn_moe_weighted = down * weights` rounds each product to
float, and `ffn_moe_out` adds the views one after another.

| Kernel | Tile 16 rows | Tile 32 rows |
|---|---|---|
| down_sum (whole token) | ~203.6 | 204.0 |
| down_sum_q8_0 | | 211.0 (unfused 216.2) |
| down_sum_q5_0 | | 198.9 (unfused 196.5) |

Tile 32 is the default (`sum_tile_rows_wanted`). Unfused down is 205.9 in the same run, so the
fusion costs ~1% and removes a launch plus a 8 × 2304 round trip.

Q8_0 loses ~5 GB/s against unfused; Q5_0 does not. Cause unknown. Guesses: the integer division
that maps a flat index to (expert, pair), or the `ids[e]` load per pair. Not investigated.

## Correctness

- `tests/gpu/test_moe_fused.c`: both kernels against CPU references (`rf_situ`,
  `rf_moe_matvec_sum_ref`) on the model shape, partial tiles, run-time k, repeated experts,
  negative and zero router weights, one expert, and real blocks. `sum_adds_experts_in_order`
  pins the order of the sum exactly: weights 1e8, −1e8, 1 for one expert three times give d
  only if the products are added left to right. Argument checks for each rule in
  `rf_kernels.h`.
- Mutations, each caught: gate/up swapped, wrong shuffle partner, unpaired rows, SITU written
  by the up group, beta not inverted, linear_beta 0 not special, router weight ignored, last
  expert dropped, every expert reading input 0 or id 0, a misaligned reduction, the sum in
  reverse order, dropping the beta validation. Not caught: sizing each expert's partials by the
  full tile instead of the rows present. That is an equivalent mutant: the layout stays
  consistent between write and read, and only rows past the end are computed and thrown away.
- UBSan caught a real bug on the first run: the launcher computed `1 / beta` before
  validating beta, so beta 0 divided by zero on the host.
- `tests/model/test_golden_moe.c`: `situ_matches_llama_cpp_bit_for_bit` and
  `weighted_sum_matches_llama_cpp_bit_for_bit`, over every visit of the golden dump: from
  llama.cpp's own `ffn_moe_down` and `ffn_moe_weights_norm`, our float order and roundings give
  `ffn_moe_out` exactly, bit for bit.
- `tests/model/test_golden_moe_gpu.c`, the fused kernels over the whole golden dump against
  `ffn_moe_out` (error / Σ|router · w · x|):

  | Path | Max | RMS err / RMS |
  |---|---|---|
  | down+sum on llama.cpp's rounded SITU output | 1.49e-07 | 1.43e-07 |
  | gate_up+SITU then down+sum, all f32, from the MoE input | 0.0073 | 0.0105 |

  The first is tight (checked). The second is reported: it is the f32-input difference from
  llama.cpp, ~1%, as for the unfused kernels.

## Next

- The whole model (requested 2026-12-04).
- The Q8_0 sum kernel's 5 GB/s.
