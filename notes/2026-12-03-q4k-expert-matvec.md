# 2026-12-03 — Q4_K expert matvec (gate+up, decode)

Branch `expert-matvec`. Kernel `src/kernels/moe_q4k.hip`, launcher `rf_moe_matvec_q4k` in
`src/rf_kernels.h`.

(Since renamed: the kernel is `src/kernels/moe_q4_k.hip`, the launcher `rf_moe_matvec_q4_k`,
the test in `tests/gpu/test_moe_matvec.c`, the fixtures from `tools/fixtures/make_quant_fixtures.py`.)

> **Renamed since** ([down projection entry](2026-12-03-down-projection.md)): the kernel is
> `src/kernels/moe_q4_k.hip` and the launcher `rf_moe_matvec_q4_k`; `rf_q4k_*` became
> `rf_dequantize` / `rf_matvec_ref` in `src/rf_quant.h`; the test is
> `tests/gpu/test_moe_matvec.c`, the fixture generator `tools/fixtures/make_quant_fixtures.py`,
> and the benchmark `bench_moe` (metric `moe.gate_up.*`). The commands below use the old names.

## The job

Per layer visit, `blk.N.ffn_gate_up_exps.weight` (Q4_K, 128 experts × 2304 rows × 2304) times
the normed residual, for the 8 experts the router picked: 8 × 2304 outputs (gate is the first
1152 rows, up the next 1152). One row is 9 Q4_K blocks of 144 bytes; one expert is
2,985,984 bytes. 48 visits per token read 1093.5 MiB, a third of the token's weights.

## Correctness

- `rf_q4k_dequantize` (C) matches gguf-py on 64 fixture blocks to one rounding: 27 real
  blocks from three layers and experts, 5 edge blocks (zero and extreme scales), 32 random.
  Fixture generator: `tools/fixtures/make_q4k_fixture.py`.
- `rf_q4k_matvec_ref` accumulates in double and also returns Σ|w·x| per row, which sets the
  tolerance for the GPU test: `1e-5 · Σ|w·x|`. A float sum in another order cannot be judged
  against the result itself when terms cancel.
- `tests/gpu/test_moe_q4k.c`: the model shape, 37 and 41 rows (not a multiple of the 32 rows per
  workgroup), repeated and out-of-order expert ids, per-expert inputs, k of 256 and 1280
  (the run-time loop), the fixture's extreme blocks, and argument rejection. Output is
  pre-filled with NaN so an unwritten row fails.
- **Mutation check.** Each of these planted bugs made the tests fail: the high half using the
  low half's scale (kernel), the upper min bits from the wrong byte (C reference), a lane's
  byte offset halved, the high half's input offset wrong, a reduction step missing.

## Speed

Measured with `build/release/bench/bench_moe_q4k --tokens 100` (release preset, ROCm clang):
24 layer-sized tensors in `hipMalloc` memory, per token 48 launches with 8 random distinct
experts each, after 3 warm-up tokens. Weight bytes are random; speed does not depend on them.

| Layout | VGPRs | Waves/SIMD | GB/s |
|---|---|---|---|
| 1 wave (32 lanes) per row, 4 bytes per lane, 9 blocks fully unrolled | 134 | 10 | 178 |
| the same, not unrolled | 36 | 16 | 199 |
| the same, unrolled, 2/4/8/16 consecutive rows per wave | | | 180 / 165 / 163 / 161 |
| 8 lanes per row, 16-byte loads, fully unrolled | 256 + 516 B scratch | 5 | 84 |
| 8 lanes per row, 16-byte loads, not unrolled | 61 | 16 | 213 |
| **8 lanes per row, 16-byte loads, unrolled by 3** (kept) | 139–144 | 10 | **215** |

The last two were run alternately three times each: 212.5–212.8 against 214.5–214.9 GB/s,
a small but consistent gap.

- **Register pressure was the first wall.** Full unrolling raised VGPRs and cut occupancy;
  in the 16-byte layout it spilled to scratch and halved the speed. Check
  `-Rpass-analysis=kernel-resource-usage` before believing any unroll pragma:

  ```sh
  /opt/rocm/lib/llvm/bin/clang++ -x hip --offload-arch=gfx1151 -std=c++20 -O3 -Isrc \
      -c src/kernels/moe_q4k.hip -o /dev/null --offload-device-only \
      -Rpass-analysis=kernel-resource-usage
  ```

- **Wider loads per lane won**: one 16-byte load of nibbles per lane per block instead of
  four bytes, with 8 lanes reducing a row instead of 32.
- **Giving a wave several consecutive rows lost bandwidth**, in the 4-byte layout. That differs
  from the bandwidth probe, where few long-running blocks won. (Guess: the probe streams one
  contiguous range per block, while rows of different experts are scattered, so per-row
  parallelism matters more than block lifetime here.)

### Where the time goes

Measured with rocprofv3 on 20 tokens:

```sh
rocprofv3 --kernel-trace --output-format csv -d prof -o run -- \
    build/release/bench/bench_moe_q4k --tokens 20
```

Then I took the median kernel duration and the gaps between consecutive launches from
`run_kernel_trace.csv`:

- Kernel: 105.7 µs median per visit, ideal at 240 GB/s is 99.5 µs: **226 GB/s, 94%**.
- Gap between launches: 6.7 µs median, so about 5% of the token's gate+up time is idle GPU.
- Per token: 5.33 ms against an ideal 4.78 ms.

## Other changes

- The LSan suppression moved from `tests/lsan.supp` into the harness
  (`__lsan_default_suppressions` in `tests/rf_test.c`), so a GPU test run by hand is quiet
  like it is under CTest.
- The launcher requires wave32 (gfx1151 has no other) and caches the wave-size query.
- The gate caught real defects in the new tests: the dequantize test would have read past the
  reference if its element count was wrong, and `RF_REQUIRE` after a partial allocation
  leaked. Lesson for tests that own several buffers: one cleanup path, not `RF_REQUIRE`.
- In HIP, an explicit `size_t{a * b}` does not satisfy
  `bugprone-implicit-widening-of-multiplication-result`; advancing a pointer by a constant
  does, and was slightly faster (212.5 → 215 GB/s), though within noise of a rebuild.

## Open questions

- 6% between the kernel and the ceiling: worth trying 2 blocks per lane group, or
  prefetching the next block's header?
- With a real router, experts repeat across consecutive tokens. Does anything in the cache
  hierarchy help, or is every token a cold read? (Not measured; the benchmark's experts are
  uniform random.)
- ~~The kernel is not yet compared with llama.cpp's own `ffn_moe_gate_up` output.~~ Done in
  the [GGUF reader entry](2026-12-03-gguf-reader-and-golden-moe.md): it matches to 1e-7 of
  Σ|w·x| on llama.cpp's rounded input.

## Next

The down projection: `ffn_down_exps`, Q8_0 on 12 layers and Q5_0 on 12, shape
1152 → 2304, per-expert inputs (`x_stride = k`). Same test and benchmark pattern.
