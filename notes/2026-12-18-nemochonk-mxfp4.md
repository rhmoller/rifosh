# MXFP4 expert kernels on the GPU (2026-12-18)

NemoChonk Nano's routed experts are MXFP4 (notes/2026-12-18-nemochonk-start.md): up 4096 rows
of the 768-wide latent, down 768 rows of 4096, 10 of 512 a token in each of 28 layers. This
is their decode kernels: `rf_moe_matvec_mxfp4` (an output per expert) and
`rf_moe_matvec_sum_mxfp4` (the router-weighted sum), tested against `rf_matvec_ref` and
`rf_moe_matvec_sum_ref`, the CPU reference checked against gguf-py.

## Four blocks are a Q8_0 pair

An MXFP4 block is 17 bytes, byte-aligned. Four of them are 68 bytes, 17 words, 128 weights:
the size of a Q8_0 pair. So MXFP4 joins the Q8_0 and Q5_0 kernels of `moe_legacy.hip`
(`moe_pairs.h`), its unit four blocks (`mxfp4_quad`) where theirs is two. The templates now
take the unit's width from the type (`Pair::weights`), and the width compiled in for speed
from it too (`Pair::fixed_pairs`: 18 for Q8_0 and Q5_0, k = 1152; none for MXFP4). Inkling's
and Qwen4's 275 kernels are unchanged: `tools/kernel_code.sh` before and after (release,
2026-12-18) differs only by the two new kernels.

## Decoding the codes: 75 against 203 GB/s

Measured with a scratch program on the latent shapes (10 of 128 experts, random ids each
call, so the 32 MiB cache holds none; 300 calls after a warm-up; release, 2026-12-18):

| decoding | up (10 x 4096 x 768) | down + sum (768 x 4096) |
|---|---|---|
| each code's value from its bits (shifts, compare, select: ~8 operations a weight) | 222.7 us, 75.0 GB/s | 209.6 us, 79.7 GB/s |
| two byte permutes look up 4 codes in the table, as ggml's HIP kernels do | 82.2 us, 203.2 GB/s | 112.2 us, 149.0 GB/s |

A unit holds twice the weights of a Q8_0 pair in the same bytes, so the work a byte doubles;
with eight operations a weight the kernel was bound by them, not by the bus. The permute
form (`e2m1_doubled_bytes`): the table's positive half (0, 1, 2, 3, 4, 6, 8, 12) and its
negative half in two registers each, `v_perm_b32` on the low 3 bits of 4 codes in each, and
bit 3 selects between them; then the Q8_0 pair's signed-byte dot product.

## The sum's tile

`moe_matvec_sum` gives a workgroup 32 rows of every expert's output; 768 rows are then 24
workgroups for the GPU's 40 compute units. Down + sum by rows a workgroup, two runs each:

| rows | 4 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|
| GB/s | 125.2 / 125.5 | 172.3 / 171.5 | 164.5 / 165.3 | 176.9 / 178.5 | 150.0 / 150.4 |

The launcher now halves the tile, down to 16, while the grid has fewer workgroups than the 40
compute units. Inkling's 2304 rows keep 32 (72 workgroups), the best measured for them
(moe_legacy.hip's comment); its kernels' code is unchanged and so are its launches. Then
92.9-93.4 us, 178.9-179.8 GB/s.

## In bench_nemochonk

`bench_nemochonk` (new, in `tools/bench.sh`): the two parts over 28 layers of 32 experts each
(3.0 GB; a token reads 10 of each layer's, so none twice), launch gaps included. Release,
2026-12-18, 100 tokens, two runs:

| part | MiB a token | us a token | GB/s |
|---|---|---|---|
| moe_up | 446.2 | 2487.7 / 2488.4 | 188.1 / 188.0 |
| moe_down_sum | 446.2 | 2798.6 / 2818.5 | 167.2 / 166.0 |

5.3 ms a token for the routed experts, against the plan's 892.5 MiB at 240 GB/s = 3.9 ms. Not
tuned further: the forward pass comes first.

## Tests

- `test_moe_matvec` `mxfp4_up_and_down`: the latent shapes, the common cases at k = 768 (a
  row of 6 units, where a workgroup takes 43 rows), a row of 1000 units, the gguf-py fixture,
  and only subnormal scales (e 0 and 1) with inputs of 2^100, so that a wrong subnormal is
  above the tolerance: among normal blocks (the fixture) it is not, and a mutation of
  `e8m0_half` (`0x00200000 << e` to `0x00400000 << e`) passed until this case.
- `test_moe_fused` `sum_mxfp4_matches_reference`: the latent shape, a repeated expert with a
  negative and a zero weight, one expert, 32 experts (a tile of 15 rows), and the order of the
  sum. No fixture case there: the fixture's scales up to 2^126 overflow float, and whether a
  weighted sum of such rows is inf or finite depends on the order of the additions.
- Mutations of the permute decoding (a table byte, the negative table, the sign bit's
  position, the select swapped) each fail both tests.
- No kernel uses scratch (`kernels.no_scratch`).

## Left for later

- No batched (grouped) MXFP4 kernel yet: the up projection's input is the token's, not the
  pick's, so the pairs' grouped kernel does not fit it as it is. Batched decode is milestone 4.
- Both kernels are exported for the forward pass, which does not exist yet: `tools/exports.py`
  fails on them until it calls them.
- The down + sum is 179 against the up's 203 GB/s; a model-specific fused kernel is the plan's
  milestone 7.
