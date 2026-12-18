# NemoChonk: the MXFP4 expert kernels, faster

Branch `nemochonk`, 2026-12-18. After grouping a batch's experts
([batch experts](2026-12-18-nemochonk-batch-experts.md)), the routed experts were still most
of what a token costs and most of what a token adds to a batch. Their kernels read at 166-188
GB/s where the bus gives ~240 ([mxfp4](2026-12-18-nemochonk-mxfp4.md)). Now 195-200, and a
grouped batch 189.

All numbers by `bench_nemochonk` (release, 100 tokens, launch gaps included, nothing else on
the GPU) unless they say otherwise; each run twice, both given where they differ.

## The down's inputs: a unit of neighbouring rows to neighbouring threads

`moe_matvec_sum_body` gave the threads of a workgroup the units (4 MXFP4 blocks, 128 weights)
of its tile in memory order: neighbouring threads, neighbouring units of a row. At the latent
down's k = 4096 a row is 32 units, so the 32 lanes of a wave each read a different 512 bytes
of f32 input: each float4 load of the inputs is 32 cache lines, 7.5 bytes of input read for
every byte of weight. LEARNINGS.md 3.1 has the vector cache, not the bus, as the bound of
such kernels.

Now neighbouring threads take one unit of neighbouring rows: their inputs are the same 512
bytes, one line a load. The weights' loads touch as many lines as before (a lane's 68 bytes
were 68 bytes from its neighbour's, now a row's 2176). Each row's partials are where they were
and added in the same order, so every value has the same bits. The partials of a row are
padded by a float, so that a wave's writes (32 rows, a unit each) and the sums' reads fall in
different banks. `moe_down_sum`:

| Order | GB/s |
|---|---|
| along the rows (before) | 167.7 |
| along the rows, padded | 175.7 |
| **by row, padded** | **201.5** / 201.8 |
| 2 units of a row to neighbouring threads | 202.5 / 202.4 |
| 4 | 201.9 / 201.8 |
| 8 | 195.2 / 195.3 |
| by row, 8-row tiles (96 workgroups) where the 16 rows give 48 | 197.2 / 197.2 |

1, 2 and 4 are within noise of each other; by row is the simplest. As written in the end (the
choice at run time, see below) 200.0 / 199.8.

**Inkling's Q8_0 and Q5_0 rows** (k = 1152, 18 units) lost by it: `bench_moe` down_sum 204.5
against the baseline's 205.9, down_sum_q8_0 210.1 against 214.0, down_sum_q5_0 197.3 against
198.5. So the order is the unit type's choice (`units_by_row`, `prim/quant_blocks.h`): MXFP4
only, for rows of more than 8 units (`by_row`, `moe_pairs.h`). The other types' code is kept
as it was, in the branch they take.

## The grouped kernel, the same

The grouped kernel (`tile_partials`) had the same order and the same inputs, a chunk of up to
4 picks at a time. `moe_batch4` (new in `bench_nemochonk`: 4 tokens' up and down, grouped, and
the weighted sum, over 28 layers of 32 experts; its bandwidth on the distinct experts' bytes,
2220.1 MiB a pass):

| Order | GB/s | us a pass |
|---|---|---|
| along the rows (before) | 164.7 | 14133 |
| by row, up and down | 179.6 | 12966 |
| **by row for the down only** (rows of more than 8 units) | **189.7** | 12274 |

The up's rows are 6 units: its inputs were 6 lines a load already, and by row its weights'
loads lose their neighbours (the one-token up kernel by row: 188 to 169).

## The up's tile

`moe_matvec_pairs` (the one-token up) took ceil(256 / 6) = 43 rows a workgroup: 258 units for
256 threads, so every workgroup ran a second round for 2 threads. 42 rows (252 units):
`moe_up` 188.0 to 195.4 / 195.6; 84 rows (two units a thread) 191.1 / 191.2. The kernel's code
is unchanged, only the launch: floor, not ceil, where the minimum of 16 rows does not decide
(Inkling's k = 1152 keeps 16).

## Checks

- `tools/kernel_code.sh` on the release objects, before this work and after: two kernels
  differ, `moe_matvec_sum<mxfp4_quad>` and `moe_pairs_grouped_tokens<mxfp4_quad>`; all of
  Inkling's and Qwen4's are the same.
- `test_batch` `grouped_experts_give_each_token_its_own_bits_mxfp4` now has a down of 9 units
  a row (k = 1152, 28-row tiles), so its rows go by row: a padding left out of the grouped
  partials' index fails it (token 7). `test_moe_fused` `sum_mxfp4_matches_reference` runs
  both orders (k = 4096, and 128, 384 and 768).
- The NemoChonk tests (golden, the drafter's, the spec tests, the family suite) pass; the
  golden batches give each token its one-token bits.
- `tools/bench.sh`: within 5% everywhere, nemochonk.moe_down_sum +20%; `bench/baseline.json`
  updated in this commit (`--update` rewrites every metric with the run's values).

## Measured

`rifosh generate MODEL -f PROMPT -n 256 --context 4096 [--draft mtp-... --draft-n 3
--draft-p-min 0.5]`, release, 2026-12-18, the drafter entry's prompts, nothing else on the GPU;
every drafted run's text the plain run's, byte for byte.

| | before | after |
|---|---|---|
| plain, ms a token (code, prose, chat) | 29.84, 30.03, 30.06 | 29.13-29.18, 29.11-29.16, 29.32-29.47 |
| plain, tok/s | 33.5, 33.3, 33.3 | 34.3, 34.3, 33.9-34.1 |
| drafted, code | 55.3 | 57.5, 57.8, 57.9, 57.9 (one run 55.5) |
| drafted, prose | 52.6 | 54.6, 54.9 |
| drafted, chat | 44.4 | 46.0, 46.0 |

The one 55.5 on code was in the first of two sweeps; four more runs were 57.5-57.9 (why,
not looked into).

## Dead ends

- **The down as a product a pick, then the weighted sum** (`rf_moe_matvec_mxfp4` with an
  input each, `rf_moe_weighted_sum`; the same bits): 160.7 / 161.1 GB/s against the fused
  kernel's 167.7, before the change. Not the fused kernel's 48 workgroups, then.
- **The one-token up by row**: 188 to 169.4 (above).

## Open

- The kernels are at 189-200 GB/s of ~240; the launch gaps of 28 launches a part are in that.
  What is left in the kernel itself is not measured (no `rocprofv3` here).
- `moe_pairs_grouped_tokens<mxfp4_quad>` took 250 VGPRs, now 215 (`llvm-readelf --notes` on
  the release object, as `tools/no_scratch.sh` reads them); not looked into why.
- The F32 router once for a batch: ~0.9 ms of a batch of 4 (batch experts entry). **Not
  tried.**
