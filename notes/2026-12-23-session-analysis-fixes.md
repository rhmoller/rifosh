# 2026-12-23 — Botface session analysis & five fixes

Analysis of four real botface agent sessions run on 2026-12-23 against `rifosh serve`
(`nemochonk-q4k`, 154 turns, 45 min LLM wall time) surfaced five high-impact bottlenecks and
observability gaps. All five were fixed and verified under `./tools/check.sh commit` (release,
gcc `-fanalyzer`, clang-tidy + tidy-hip, ASan, MSan, TSan, fuzz, and all 4 model families).

## 1. Telemetry NVMe stall (`40.3 ms` → `0.21 ms`) + `TCP_NODELAY`

- **Cause:** On the host, reading `/sys/class/hwmon/hwmon1/temp1_input` (`nvme`) blocked for
  `38.52 ms` synchronously on the main inference/event loop thread during every `/v1/metrics` or
  `/v1/metrics/stream` tick, and reading 32 `cpufreq` files added another `1.80 ms` (`40.3 ms`
  total per tick). On 500 ms SSE streams this stole ~7.7% of decode wall time and added ~40 ms
  per prefill chunk.
- **Fix:** Moved NVMe hwmon temperature sampling to a 5 s background pthread
  (`rf_srv_metrics_start`/`rf_srv_metrics_stop` in `src/rf_server_metrics.c`, with clean
  `pthread_cond_timedwait` shutdown and an idle-only fallback for `rf_serve_connection`), cached
  `sample_cpu_freq_mhz()` with a 2 s TTL, and set `TCP_NODELAY` on accepted connections in
  `admit()` (`src/rf_server.c`).
- **Measured (2026-12-23, `release`, `build/release/tests/rifosh_toy serve`, 20× `GET /v1/metrics`
  on host with live `nvme_temp_c` & `cpu_freq_mhz`):** median `0.208 ms` (min `0.138 ms`, max
  `2.843 ms` on cold cpufreq read), down from `40.3 ms` (~190× faster). Verified race-free under
  `ctest --preset tsan -LE model` (46/46).

## 2. NVMe KV cache `ensure_dir` (`mkdir -p`), error logging & save cadence

- **Cause:** `ensure_dir()` in `src/rf_kvcache.c` called single-level `mkdir()`, so nested
  `cache-dir` paths like `~/.cache/rifosh/kv` failed silently with `ENOENT` whenever the parent
  directory did not exist. Meanwhile `save_points()` in `src/rf_server_cache.c` also triggered a
  synchronous `maybe_save_checkpoint()` for `reply` before decoding began.
- **Fix:** Made `ensure_dir()` create parent directories recursively, logged disk KV save
  failures in `save_slot_to_disk()` / `save_prefix_to_disk()`, and dropped the redundant
  pre-decode `reply` disk checkpoint save (retaining `HEAD` checkpoint saves plus end-of-turn,
  eviction, and unload saves). Added `nested_cache_dir_is_created` in `tests/test_kvcache.c`.

## 3. Engine-aligned `prefill_step`

- **Cause:** `rf_server_cache.c` used a hardcoded `PREFILL_STEP = 2048`, while NemoChonk's
  engine chunks prefill at `PREFILL_TOKENS = 1536`. Every 2048-token server step split into
  `1536 + 512`, adding 157 extra 512-token MoE passes (+40.9%) across 75 large-prefill turns.
- **Fix:** Exposed `uint32_t prefill_step` on `struct rf_engine_model` / `struct rf_engine`
  (`1536` for NemoChonk, `0` → default `2048` for 512-token families) and used `prefill_step_of`
  in `rf_server_cache.c`.

## 4. Fused `Q4_K` `up_relu2` and hybrid `Q4_K`/`Q8_0` `moe_tail` kernels

- **Cause:** On `nemochonk-q4k` (hybrid requant with Q4_K shared expert weights and Q8_0
  `latent_up`), `up_relu2()` and `moe()` fell back to separate unfused launches (~116 extra
  kernel launches per decode/verify pass).
- **Fix:** Added `rf_nemochonk_q4_k_relu2` and `rf_nemochonk_moe_tail_q4_k` in
  `src/kernels/nemochonk.hip` and wired them in `src/rf_nemochonk_forward.c`. Both have 0 bytes
  of scratch and `< 230` VGPRs (`kernels.no_scratch`). Verified equivalence across
  `T = 1, 3, 4, 5, 8` in `tests/gpu/test_nemochonk_ops.c`.
- **Kernel microbenchmarks (2026-12-23, `release`, `build/release/bench/bench_nemochonk --tokens 50`):**
  - `moe_tail_q4_t1`: `2341.0 µs/token`, `199.3 GB/s` (vs Q8_0 `moe_tail_t1`: `3898.5 µs`, `210.0 GB/s`)
  - `moe_tail_q4_t4`: `3318.6 µs/pass`, `140.6 GB/s` (vs Q8_0 `moe_tail_t4`: `3996.1 µs`, `204.9 GB/s`)
  - Layout sweep on `moe_tail_q4_t4`: `R = 2` with static 256 B LDS `sums[T][16]` (`3318.6 µs`)
    beat dynamic LDS `sums` (`3486.8 µs` with `sched_barrier`, `3559.4 µs` without), tiled LDS +
    prefetch (`3726.7 µs`), and `R = 1` (`3917.1 µs`).
- **End-to-end `nemochonk-q4k` (2026-12-23, `release`, `build/release/src/rifosh generate` on
  `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K.gguf`, CRC32 prompt):**
  - Plain (`-n 100`): `49.21 tok/s` (`20.32 ms/token`)
  - MTP drafted (`--draft mtp-...-Q8_0.gguf`, `-n 200`): `62.41 tok/s` (`16.02 ms/token`,
    `2.46 tok/pass`, 118/283 accepted, bit-identical output to plain)

## 5. Speculative `tokens_per_round` & draft stats telemetry

- **Fix:** Threaded `struct rf_spec_stats` (`rounds`, `drafted`, `accepted`, `skipped`) into
  `struct generation` and `struct server_activity`, emitting `active.tokens_per_round` in
  `/v1/metrics`, `timings.{draft_rounds,draft_drafted,draft_accepted,draft_skipped,tokens_per_round}`
  in final JSON/SSE responses, and `(drafted, X.XX tok/rd)` in server generation logs.
