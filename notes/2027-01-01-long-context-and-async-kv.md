# Long-context DSA, sparse LM-head return, and async NVMe KV saves

Date: 2027-01-01 (preset `release`, Strix Halo `gfx1151`, NemoChonk `MXFP4_MOE-Q4K` + `mtp-Q4K-imatrix`).

## Motivation (real-session log analysis)

Seven Dec 29–31 `botface2` coding sessions on `nemochonk-q4k` (2,782 turns, 511.5 min client
LLM wall time) broke down as:

- Decode: 393.0 min (76.8%) — 80% thinking-heavy (`81.1 tok/s`), 20% tool/code (`101.7 tok/s`),
  slowing from `23.59 ms/rd` at 0–20K context to `32.83 ms/rd` (+39%) at 180K context.
- Prefill: 53.2 min (10.4%) — dropping `1,274 → 959 tok/s` (-25%) past 110K context.
- Synchronous end-of-turn NVMe KV cache saves before `[DONE]`: 45.1 min (8.8% overall;
  12.1%–14.3% on Dec 31's 180K–200K sessions), firing on 50% of turns (`fresh >= 256`,
  `1.55 s` median, `4.14 s` p90, `12.5 s` max).
- Vision encode: 13.9 min (2.7%). Pre-token non-encode overhead: 7.5 min (1.5%).

Three targeted changes address the async NVMe stall, the 100K–200K DSA slowdown, and the
per-round sampled LM-head D2H/CPU copy.

## 1. Non-blocking NVMe KV saves (`rf_kvcache.c`, `rf_server_cache.c`, `rf_server_sched.c`)

- Added two-phase host-RAM capture and background flush (`rf_kvcache_capture`,
  `rf_kvcache_flush_blob`, `rf_kvcache_blob_free`) plus a single background writer thread
  (`struct server_kv_writer`) in `rf_server_cache.c`.
- `finish_req_at()` now sends and flushes `[DONE]` to the client *before* triggering
  `rf_srv_cache_save_slot_async()`.
- Raised periodic in-turn disk checkpointing from `256` fresh tokens to `8192`
  (`KVCACHE_PERIODIC_DELTA`), skipping redundant writes via `cache.disk_saved_n` while still
  saving on eviction, HEAD checkpoint, unload, and shutdown.
- `try_restore_from_disk()` waits only when a queued/in-flight write for the same model holds
  more tokens than the best RAM hit (`kvwrite_drain_longer`), so hot-RAM turns never stall.

Live check (`rifosh serve nemochonk-q4k --cache-dir ... --context 131072`, `release`,
2027-01-01): post-last-token-to-`[DONE]` latency dropped to **`0.0–0.1 ms`** across both 1.5K
and 97K turns while background NVMe saves completed after the reply; restart restore recovered
`620/623` tokens in `0.01 s`.

## 2. DSA lightning indexer, parallel radix select, and MTP draft key reuse (`nemochonk_attention.hip`, `rf_nemochonk_forward.c`)

### Split-FP16 WMMA `index_score` + per-row INT8 `idx_k` cache

- Profiling the 8 MQA layers (`probe_dsa`, 2027-01-01) showed `index_score_kernel` was scalar
  compute-bound at `T = 4..7` (`5,372 us` at 196K `T=4`, `8,815 us` at 196K `T=7`) and read
  `idx_k` twice for `T = 5..8` (`idx_t_tile = 4`).
- Implemented split-FP16 WMMA (`q = q_hi + q_lo`, `< 1e-6` vs F32, 100% batch-invariant and
  tree bit-exact) packing `4 tokens × 4 heads = 16` rows per WMMA M-tile against 64 keys/step
  (`idx_wmma_t_tile = 8`, single pass for `T = 1..8`).
- Quantized NemoChonk's `idx_k` cache from FP16 (`256 B/pos`) to symmetric per-row INT8
  (`int8_t[128]` + `float scale >= 0`, `132 B/pos`, `1.94×` smaller) fused inside
  `rf_nemochonk_kv_store`, bumping `nemochonk_state_hdr.version` to `2`. Because `scale >= 0`
  factors outside `ReLU(q · int8_k)` and the 4-head sum, scaling costs one float multiply per
  key after WMMA in decode, tree, and prefill (`idx_k` cache + disk KV shrink ~10% overall).
- Golden verification (`test_nemochonk_dsa` on `cpu-dsa`, 2282-token prompt + 3 decode steps):
  exact greedy token match at all steps (`1124, 2250, 62031, 24329`), `indexer_top_k`
  `332/49152` (`0.67%` drift), `kqv_out` worst `0.0741`, and prefill-vs-batch `KL = 3.53e-7`.

### Multi-WG 2-level parallel `index_select_fast`

- `rf_nemochonk_indexer_select_fast` parallelizes histogram + candidate compaction across
  `40 / tokens` workgroups per token for `positions >= 32768`, finishing with LDS bitonic sort
  for bit-exact ascending order and tie-breaking.
- Two dead ends caught during measurement:
  1. Enabling multi-WG select at `16K` (`sel_fast_min_pos = 8192`) regressed `105 → 208 us`
     from 4-kernel launch overhead; raising `sel_fast_min_pos = 32768` eliminated the regression.
  2. At 196K keys, a single 11-bit top float bucket routinely exceeds `select_cand_cap = 5120`,
     triggering the single-WG DRAM fallback (`2,050 us`). Adding a conditional GPU Pass 2
     parallel 11-bit histogram on bits `20..10` (`index_select_hist2_kernel` + `cut2`) cut
     196K `T=4` select from `1,752 → 611 us` (`2.87×`) and `T=5` from `1,937 → 716 us`.

### MTP draft key reuse (`mtp_try_reuse_dsa`)

- For MTP draft levels `1..3` (both linear and Tree-MTP, disabled under `trace` or
  `llama_rounding`), reuses level-0's top-2048 indices saved in `s->mtp_idx_base` plus the
  node's `depth` causal draft ancestor positions (`top_k = 2048 + depth`), skipping the entire
  200K indexer (`index_q_norm`, `index_q`, `index_score_tree`, `index_select`) on draft
  levels `1..3`.

## 3. Sparse-survivor LM-head return (`rf_sample.c`, `nemochonk_screen.hip`, `rf_nemochonk_forward.c`, `rf_server_sched.c`)

- Under `min_p`-only sampling (`nemochonk-q4k` default), the RaBitQ LM-head screen already
  computes exact logits only for surviving rows (`~10–50` per token), yet previously copied
  `T × 262,144` floats (`1–5.24 MB`) D2H and scanned all 262,144 floats on the CPU.
- Embedded a 256-row inline survivor buffer (`~9.2 KiB`) inside the existing 32 KiB
  `screen_scratch` header (with overflow fallback up to `RF_SPARSE_LOGITS_MAX = 4096`) and
  added `rf_nemochonk_screen_read_sparse` + bit-exact `rf_sample*_sparse` (verified across
  200 random seeds in `test_sample.c` and GPU tests in `test_nemochonk_ops.c`).

## Measurements (`release`, 2027-01-01, quiet GPU)

### `bench_nemochonk --tokens 50` (8 MQA layers)

| Benchmark | Before (FP16 scalar) | After (WMMA + INT8 + select_fast) | Speedup |
|---|---:|---:|---:|
| `dsa_16k` (`T=1`) | `535.7 us/tok` | `530.2 us/tok` (`32.5 MiB`) | `1.01×` |
| `dsa_96k_t1` (`T=1`) | `1662.3 us/tok` | `1362.0 us/tok` (`115.0 MiB`) | `1.22×` |
| `dsa_96k_t4` (`T=4`) | `3377.6 us/pass` | `1968.5 us/pass` (`115.0 MiB`) | `1.72×` |
| `dsa_pref_96k` (512 tok @ 96K) | `126120.2 us/pass` | `117407.8 us/pass` | `1.07×` (`-8.7 ms`) |

### 8-layer DSA breakdown (`probe_dsa`, 15 iters, 2027-01-01)

| Context & `T` | Before (`score` / `sel` / `total`) | After (`score` / `sel_fast` / `total`) | Speedup (`Δ`) |
|---|---|---|---|
| `98,304`, `T=4` | `2725 / 454 / 3862 us` | `870 / 386 / 1938 us` | `1.99×` (`-1.92 ms/pass`) |
| `98,304`, `T=5` | `3273 / 448 / 4478 us` | `1206 / 447 / 2390 us` | `1.87×` (`-2.09 ms/pass`) |
| `98,304`, `T=7` | `4470 / 584 / 5988 us` | `1250 / 613 / 2789 us` | `2.15×` (`-3.20 ms/pass`) |
| `196,608`, `T=1` | `2039 / 842 / 3093 us` | `1497 / 333 / 2042 us` | `1.51×` (`-1.05 ms/pass`) |
| `196,608`, `T=4` | `5372 / 1752 / 7812 us` | `1618 / 611 / 2915 us` | `2.68×` (`-4.90 ms/pass`) |
| `196,608`, `T=5` | `6496 / 1937 / 9185 us` | `2253 / 716 / 3722 us` | `2.47×` (`-5.46 ms/pass`) |
| `196,608`, `T=7` | `8815 / 1975 / 11746 us` | `2285 / 1034 / 4272 us` | `2.75×` (`-7.47 ms/pass`) |

### End-to-end `rifosh serve` (`nemochonk-q4k` + `mtp-Q4K-imatrix`, `--context 131072 --cache-dir`, 2027-01-01)

| Workload | Prompt | Prefill | Decode | Round time | Post-token to `[DONE]` |
|---|---:|---:|---:|---:|---:|
| Short greedy | 1,486 | — | `96.3 tok/s` (`2.12 tok/rd`) | `22.2 ms/rd` | `0.1 ms` |
| Short sampled (`t=0.6, min_p=0.005`) | 1,486 | — | `96.1 tok/s` (`2.07 tok/rd`) | `21.8 ms/rd` | `0.0 ms` |
| 96K turn 1 sampled | 96,046 | `1,265 tok/s` (`75.94 s`) | `85.7 tok/s` (`1.90 tok/rd`) | `22.4 ms/rd` | `0.1 ms` |
| 96K turn 2 sampled (cached) | 96,817 | `0.75 s` | `98.0 tok/s` (`2.35 tok/rd`) | `24.2 ms/rd` | `0.1 ms` |
| 97K turn 3 greedy (cached) | 97,083 | `0.37 s` | `88.0 tok/s` (`2.17 tok/rd`) | `24.9 ms/rd` | `0.1 ms` |
