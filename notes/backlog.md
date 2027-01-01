# Backlog

Collected 2026-12-11 by reading every entry in this folder: what was left unfinished, and the
ideas nobody tried. Each item says what is known and links the entry it comes from. What was
measured and rejected is not here; its entry keeps the numbers. [progress.md](progress.md)
"Next" names what comes first. This is the whole list, in no order of worth.

An item leaves when it is done or decided against, and the entry that did it says so.

Marks: **not tried**; **bounded** (measured, the most it can give is known, not built);
**question** (something seen and not explained).

## Inkling: decode (18.86 ms a token plain, the bus allows 14.25)

- **Launch gaps.** ~464 launches a token. A gap is ~2.2 µs after a short kernel and ~6.6 µs
  after one of 100-500 µs. The steps of ~4.5 µs look like a poll with backoff (guess: power
  management or the command processor). `power_dpm_force_performance_level` is `auto` and
  needs root to change: **not tried**.
  ([batch segments](2026-12-04-batch-segments.md#launch-gaps-what-the-68-µs-is))
- **Gate+up is 6% under the bus** (226 GB/s for the kernel alone). Two blocks per lane group,
  or the next block's header fetched ahead: **not tried**.
  ([Q4_K matvec](2026-12-03-q4k-expert-matvec.md))
- **The Q8_0 down kernel loses ~5 GB/s with the weighted sum in it** (211.0 against 216.2);
  Q5_0 does not. **Question.** Guesses: the division that maps a flat index to (expert, pair),
  or the `ids[e]` load per pair. ([MoE fusion](2026-12-04-moe-fusion.md))
- ~~**The output projection is read whole every token** (362 MiB, 1.6 ms at the bus). A reduced
  or screened vocabulary: **not tried**.~~ **Done** (2026-12-29,
  [backports](2026-12-29-qwen4-inkling-backports.md)): 0-ULP exact RaBitQ 1+2-bit LM-head screen
  with exact inverse `logit_softcap` (`src/kernels/lm_screen.hip`) lifted Inkling plain decode
  `52.0 → 55.9 tok/s` (`+7.5%`) and DSpark drafted `121.5 → 125.6 tok/s` (`+3.4%`).
- **Other quantizations of the model.** A4-H4-E4i reads 2750 MiB a token against the stock
  file's 3262, a ceiling of ~83 tok/s against 70. The notes record no run of rifosh on it.
  ([LEARNINGS 3](LEARNINGS.md))
- **The depth mix is still ~1.4 µs a state**: one workgroup's arithmetic and memory latency.
  More workgroups a mix would need a reduction across them, twice: **not tried**.
  ([mix kernel](2026-12-04-mix-kernel.md#later-every-load-up-front-2026-12-05))
- **Attention at short context is ~16 µs a call for 8 workgroups**, a chain of round trips.
  More workgroups a head means smaller chunks, which change the bits and lengthen the combine
  at long context: **not tried**. ([long context](2026-12-04-long-context-attention.md#next))
- Do experts that repeat from one token to the next come from a cache, or is every token a
  cold read? Not measured. ([Q4_K matvec](2026-12-03-q4k-expert-matvec.md))
- The kernels alone reach 220-232 GB/s. Is anything left in them worth chasing before the
  gaps? ([progress](progress.md))

## Inkling: batches and the drafted round (~44 ms for 4.1 tokens on code)

- **The round is bytes.** The batch's grouped MoE is 30.7 of 50.3 ms (7 tokens, position
  2000), at ~198-205 GB/s on the distinct experts. Each drafter part is near the bus too.
  What is left is fewer bytes or fewer launches. ([batch segments](2026-12-04-batch-segments.md#next))
- **Batch attention**: 60 µs a call at 5 tokens and 86 at 8, against 29 for one token, for the
  same bytes: ~3.2 ms of a 42 ms batch, ~4.7 of 53. Three variants gave ~0.2 ms and were not
  kept. More workgroups that share a chunk's keys in cache: **not tried**.
  ([batch segments](2026-12-04-batch-segments.md#the-batch-attention-kernels-at-position-2000-2026-12-05-not-changed))
- The scan of the ISA for loads that wait on the load before them also found the
  llama-rounding kernels: not looked into. ([batch segments](2026-12-04-batch-segments.md))
- **A lower-precision output head for the drafter's base logits**: at most ~0.6 ms of a round,
  and it may cost accepted drafts as the 4-bit `w2` did: **not tried**.
  ([batch segments](2026-12-04-batch-segments.md#next))
- **The drafter during a prefill reads its weights every 8 tokens** (18 launches and 13 MB):
  ~70 ms of reading and ~35 ms of launches for a 7998-token prompt (estimates), ~2% of a
  drafted prefill. Once a pass needs a Q8_0 block in the GEMM kernel, f16 weights in the
  drafter's keys and values, and a check of acceptance. **Bounded**, not built.
  ([audit](2026-12-06-audit.md#finding-3-inklings-drafter-during-a-prefill))
- **Drafting the next round while the batch checks this one**: **not tried**, for either
  model. ([Qwen4](2026-12-05-qwen4.md))

## Inkling: prefill (~1740 tok/s in passes of 2048)

- **The GEMMs run at ~45-50% of the measured matrix-instruction peak** (47-50 TFLOPS) and
  are ~65% of the kernel time. That decoding the weights bounds them near 65-75% is a guess
  from instruction counts. The stub that measured decoding no longer does (it runs slower
  than the real kernel), so there is no measurement of it now.
  ([prefill](2026-12-04-prefill.md#next))
- **Attention's relative bias is ~44 of 145 ms**, scalar multiply-adds that do not overlap
  the matrix instructions. On the matrix instructions with f16 bias rows: changes precision,
  **not tried**.
  ([prefill](2026-12-04-prefill.md#row-groups-for-the-expert-kernels-and-the-attention-bias-2026-12-05))
- **The controllers' down kernel stays at 0.44-0.46 ms a call** (~85 ms a prefill) after
  three more layouts. **Question** (guess: its access pattern). A k split with a deterministic
  reduction would need scratch in the arguments, for at most ~20 ms a prefill: **bounded**.
  ([prefill](2026-12-04-prefill.md#again-2026-12-05))
- Lanes 0-15 decoding a pair's low-nibble sub-block and lanes 16-31 its high one: counted as
  about even, **not tried**. ([prefill](2026-12-04-prefill.md#next))
- **A thin margin.** Since the packed decoding, the batch test's prompt of arbitrary tokens
  has a largest logit gap of 0.87 against a bound of 1.0.
  ([prefill](2026-12-04-prefill.md#packed-dequantization))

## Inkling: long context and the two-tier cache

- **The tier as the default past some context.** Its fidelity rests on two texts, 64 steps
  each. More texts first. Where it starts to pay (guess: ~16K) is not measured either.
  ([two-tier](2026-12-04-two-tier-kv.md#next))
- **Scores in f16, or the select's first histogram made by the scan**, to cut the score
  traffic (written once, read by the select twice and by the tail): **not tried**.
- The tail is ~128 µs a call, about twice its bytes' time at the bus.
- **The tail in the old-keys kernel**: at most ~0.15-0.2 ms of a 23.9 ms token at 64K.
  **Bounded**, not built.
- Exact global attention reads 32 KiB of keys and values per key per step at ~160-180 GB/s
  (42.0 ms a token at 128K). ([progress](progress.md))

## Qwen4: decode (~16.4 ms a token plain, the bus allows ~11.4-12.2)

- **The weight kernels run at 205 GB/s, 2.0 ms a token over the bus** (measured 2026-12-06 at
  25.5K tokens): `segments_q4_k` 195 GB/s (0.5 ms over), `hc_up` 187 (0.4), `qwen4_gate_up`
  200 (0.4), `matvec_split` BF16 208 (0.25). Not chased kernel by kernel since.
  ([Qwen4](2026-12-05-qwen4.md), "Decode bandwidth audit")
- 771 launches a token, ~2 ms of gaps. q and k in one product would save 10 launches, ~0.02
  ms (estimate): not built. ([audit](2026-12-06-audit.md#rejected-q-k-and-v-in-one-product))
- At short depth an attention span call is ~32 µs where the old kernel took ~24: not chased
  (0.3 ms a token at most). ([Qwen4](2026-12-05-qwen4.md))
- **Sampled decoding.** ~0.4 ms a token between sampling and the greedy path was not found.
  Temperature alone took ~1.3 ms a token (a double `exp` over the vocabulary): the sampler's
  own `exp`, vectorized, makes a draw over NemoChonk's vocabulary 0.16 ms. **Done**
  ([sampler](2026-12-18-sampler-and-drafts.md)). Dense D2H logit copies on screened `min_p`
  rounds are now replaced by ~9.2 KiB inline sparse-survivor reads across NemoChonk, Qwen4,
  and Inkling ([long-context](2027-01-01-long-context-and-async-kv.md), `lm_screen.hip`).

## Qwen4: prefill (~2063 tok/s on 1024 tokens)

- ~~**The delta rule is 341 ms of 4.15 s**, bound by its arithmetic. A chunked form in f32:
  ~80 ms at best (estimate), with another rounding than decode's. On the matrix instructions
  it could be several times faster, but the state would go through f16 every chunk: a fidelity
  experiment of its own. Not built.~~ **Done** (2026-12-29,
  [backports](2026-12-29-qwen4-inkling-backports.md)): chunkwise parallel WY-WMMA prefill
  (`src/kernels/qwen4_delta_wy.hip`, `CT = 16`, 8.25 MiB MALL scratch, active `n >= 64`) lifted
  1024-tok prefill `1922.8 → 2062.7 tok/s` (`+7.3%`) with 0 extra VRAM and full golden/vision
  parity.
  ([audit](2026-12-06-audit.md#rejected-the-delta-rule-without-barriers-or-in-chunks))
- **Question:** the mixer's down product, the same launch on the same bytes, takes 1360 µs
  after the post-and-norm kernel and 915 after `to_f16` (guess: part of a kernel's writes is
  paid by the next one). ([audit](2026-12-06-audit.md#built-a-prefills-mixer-moves-256-mb-less))

## Qwen4: drafting (DFlash2: 42 ms a round for 5 tokens on code)

- **DFlash2 loses to plain decoding on short sampled turns** (an agent's tool calls: 53.0
  against 57.5 tok/s at 4K, temperature 1, thinking on). The MTP head is the default drafter
  since 2026-12-12 for that reason. How many drafts it keeps sampled is not logged.
  ([drafters](2026-12-12-qwen4-drafters.md#open-questions-and-next-steps))
- A quantized drafter file: Q4_K layers keep as many drafts and gain ~9% sampled, 2-12%
  greedy (since 2026-12-12, not the default file). Q8_0 layers would need a Q8_0 product in
  Qwen4's pass, which it has not. ([drafters](2026-12-12-qwen4-drafters.md))
- The output head is read for the block's 7 rows (417 MB), and again by the model's batch a
  moment later.
- **A cut of the draft by what a wider batch costs**, as gufo's `dflash2_policy.hpp` has:
  **not tried**. The settings now come from three prompts, one run each.
- The model's batch is 34 of the 42 ms. gufo's 136 tok/s on code against our 122 is there, not
  in the drafter (guess: not measured on this machine).
- Lists: gufo reports 200 tok/s, we 104. Not looked into.
- The injection is 25 launches a pass; the five layers' key and value weights stacked into
  one product would make it 5. 0.5 ms a pass, so not first.
- The MTP head's draft step is 2.5 ms: its output product ~0.9, the rest launches and the
  sync for each pick (guess). ([Qwen4](2026-12-05-qwen4.md), milestone 9)

All but the last from [DFlash2](2026-12-10-dflash2.md#open-questions-and-next-steps).

## Qwen4: the KV cache (packed INT4 K/V + INT8 QSA pooled keys)

- ~~**A smaller cache, as vLLM's recipe has it.**~~ **Done** (2027-01-01,
  [entry](2027-01-01-kv-quant-shared-slabs-and-sparse-wmma.md)): packed per-32 symmetric INT4
  K/V (`288 B/layer/tok`, `3.56×` smaller than F16; `attn_2k` `390.1 → 248.6 µs`, `1.57×`;
  `attn_2k_t4` `1040.7 → 816.0 µs`, `-21.6%`), per-row symmetric INT8 QSA pooled keys
  (`132 B/block`, `1.94×` smaller; `qsa_96k` `600.4 → 152.0 µs`, `3.95×` at `213.5 GB/s`;
  `qsa_96k_t4` `900.7 → 351.8 µs`, `2.56×`), and refcounted zero-copy `qwen4_kv_slab`
  shared-prefix slots (`3.18 → 1.16 GiB`/128K slot w/ MTP, `2.74×` smaller; exact F16 fallback
  under `llama_rounding || kv_f16`).

## Server

- **Not implemented:** `logprobs` and `n` other than 1: refused with a 400 (since 2026-12-11;
  they were ignored). `tool_choice` (`"auto"`, `"none"`, `"required"`, named), `response_format`
  (`"text"`, `"json_object"`, `"json_schema"`), and vision (`inkling2v`, `pixtral`,
  `qwen3vl_merger`) are implemented.
  ([server](2026-12-05-server.md), [looked into](2026-12-11-server-backlog.md#5-parameters-ignored-or-refused))
- ~~**No key, and a log that takes a request's text as it came**~~: **Done** — `--api-key` /
  `RIFOSH_API_KEY` Bearer auth with non-loopback startup warning, and `rf_srv_say()` flattens
  control bytes (`< 0x20`, `0x7F`) so client strings cannot inject log lines or escapes.
- ~~**One request at a time**~~: **Done** ([continuous batching](2026-12-30-continuous-batching.md)):
  `rf_server_sched.c` interleaves prefill chunks and multi-slot batched decode across all 4
  GPU families.
- ~~**Inkling keeps one sequence and no snapshot**~~: it keeps both since phase 4
  ([entry](2026-12-11-phase4-contract.md#2-inkling-keeps-sequences-and-snapshots-the-engine-runs-the-speculation-loop)).
  A failed pass refuses its sequence until a reset, as Qwen4's does (since 2026-12-11,
  [entry](2026-12-11-architecture-leftovers.md#7-phase-4s-leftovers)).
- ~~**A client that stops reading** holds the others up for up to 120 s~~: **Done**
  ([continuous batching](2026-12-30-continuous-batching.md)): bounded non-blocking `POLLOUT`
  per-connection output buffering pauses decoding for full slow sockets without stalling
  concurrent clients.
- ~~**A prefill of several passes does not look whether its client left**~~: fixed (`PREFILL_STEP`
  2048-token chunking checks disconnects between chunks and preserves the partial prefix,
  [entry](2026-12-19-prefill-cancel-and-nemochonk-slots.md)).
- **A model's load stalls the server** for its seconds (1.9 s from the page cache, 6.9-8.7
  s from disk), `GET`s too; and eviction cannot tell a lack of memory from another failure.
  ([several models](2026-12-11-serve-several.md#open))
- ~~**Inkling's DSpark keeps few sampled tokens**~~: DSpark now supports lossless top-K
  rejection sampling (`rf_inkling_draft_block_sample` + `rf_sample_verify`, 2027-01-01).
- ~~**Inkling has no snapshot at the reply**~~: fixed (`rf_chat_inkling.c` sets `reply_start`
  before `<|end_message|>`), divergence is logged, and all families keep a 3-turn
  rolling checkpoint ring plus a pinned shared-base sequence with grow-on-demand KV
  ([entry](2026-12-20-shared-prefix-slots.md)).
- ~~**A buffer that fails in a request answered during a reply** counts against the reply too~~:
  **Done** (`rf_server.c` adjusts `s->busy->failures` by `rf_buf_failures() - before` around
  background requests).

## Tests and tools

- **535 surviving mutants are not triaged**: a test for each real gap, a reason for each
  equivalent; `rf_sample.c` and `rf_tokenizer.c` first. Seen on the way: `rf_http_header` and
  `framing` read one header past `n_headers` under `<` → `<=` and no test notices (guess: a
  real gap); `rf_sample.c`'s `top_k` survives `i++` → `i--`, not read yet.
  ([checks](2026-12-07-checks.md))
- Should the `mutate` preset be MSan, to kill reads past the end that stay inside an array?
- **The kernels are not mutated**: there is no device-side pass. The planted-bug scripts of
  the [whole-model entry](2026-12-04-whole-model.md) were in a session's scratchpad.
- An SMT check that the kernels' 32-bit index arithmetic cannot overflow at the largest
  contexts (guess, **not tried**).
- ~~**The server with the DFlash2 drafter** is covered only through the engine's tests~~:
  **Done** (`tests/model/test_server.py` now tests Muse DFlash-2 and Qwen4 DFlash2 end to end
  over HTTP).
- The server's side of a failed `realloc` is not tested: nothing fails one in a running
  server, and a third hook was not added. The non-blocking `accept` was read from the code,
  not reproduced. ([server](2026-12-05-server.md))
- **The benchmarks' 5% tolerance and the short kernels.** `ops.control` and `ops.mix` moved
  4-9% with the machine's state alone, twice.
  ([test overhead](2026-12-04-test-overhead.md), [audit](2026-12-06-audit.md))
- ~~**A stale baseline.** `qwen4.prefill_hc_down` reads 20.6% better than `bench/baseline.json`~~:
  **Done** (`bench/baseline.json` updated to `23443.0 us`).
- No benchmark of attention or of the DeltaNet recurrence; the model's profile covers them.
- `test_golden_moe_gpu` is 37 s under ASan (guess: the CPU's Σ|w·x|). Profile it before
  shortening it.
- Can the device code be compiled once for the presets that share a compiler (release and
  gcc both use ROCm's clang)?
- Which of `-ffp-contract=fast` and `on` drifts less from llama.cpp free running: the long
  dumps that could say exist now; not compared. ([fp-contract](2026-12-04-fp-contract.md))
- **Code quality, from the survey**: a fixed set of 5-10 change requests run by an agent now
  and then, recording turns, tokens and diff size; pairwise judgments of this repo's code to
  see which metrics agree; the primary papers behind the 2026 claims.
  ([metrics](2026-12-05-code-quality-metrics.md))

## Architecture

All from the [architecture review](2026-12-11-architecture-review.md), which has the design
(2.1) and the order (5). The bugs and the four phases are done, and so are their leftovers
([entry](2026-12-11-architecture-leftovers.md)); what is still open:

- **The server's mutants nobody has looked at**: 22 of `rf_server.c`'s survivors are listed
  as not triaged, most where a `malloc`, a `socket` or a `recv` would have to fail. The list
  is stale since the server fixes (2026-12-11) moved some lines. It needs `tools/mutate.py`
  on `rf_server.c`, about 20 minutes, run when asked.
  ([entry](2026-12-11-architecture-leftovers.md#3-the-servers-untriaged-mutants-not-done))
- **The ports** (phase 2, part B): the review's section 3 lists the candidates. Done: the
  expert products' fixed rows (+1.5%), one f16 conversion, the dense Q4_K rows of 8 blocks
  (+9.2%); the global-load audit, the router's select and the pair sums measured at nothing.
  The rest are **not tried**, most for want of a benchmark that times them (the attention
  templates, Qwen4's wins for Inkling). Qwen4's mixer output converted to f16 once a layer
  (Inkling's projection batch, the part that applies): no change, reverted.
  ([entry](2026-12-11-phase2-ports.md#not-tried-and-why))
- **Run-time shapes (`rf_hparams`)**: with a second checkpoint size of a family, its file the
  test ([phase 4](2026-12-11-phase4-contract.md#3-what-phase-4-leaves)).

## The machine and the toolchain

- **Strix Halo's XDNA 2 NPU (~50 TOPS INT8 / Block FP16 on the same unified LPDDR5X fabric)**:
  explore whether `/dev/accel/accel0` (amdxdna) can accelerate or overlap anything without
  stealing memory bandwidth from the iGPU's 240 GB/s decode wall — e.g. compute-heavy /
  low-bandwidth sidecars whose working set fits in NPU SRAM tiles (vision patch encoder prefill,
  small DFlash2 / MTP drafter projections, DSA lightning-indexer INT8 scoring, or RaBitQ / 1-bit
  sign shortlist screening overlapped asynchronously with GPU MoE passes): **not tried**.
  ([first-principles](2027-01-01-nemochonk-first-principles.md#open-questions-and-next-steps))
- **First-run GPU DPM clock wake after multi-second CPU GGUF load**: under
  `power_dpm_force_performance_level = auto`, the first short 256-token CLI decode after a `16.6 s`
  CPU load runs ~6–7% slower (`84.0–87.7` vs `90.09 tok/s` warm); firing a tiny async GPU warmup
  during final tensor upload could pre-wake GFXCLK/FCLK before token 0: **not tried**.
  ([first-principles](2027-01-01-nemochonk-first-principles.md#open-questions-and-next-steps))
- **Kernels reading the file's mapping gave another text.** With `hipHostRegister` of the
  data section, 128 tokens differ from the device copy's, the same in two runs each. Not
  chased, since prefill was 15% slower that way. **Question.**
  ([audit](2026-12-06-audit.md#rejected-the-kernels-read-the-mapping-zero-copy))
- **The matrix instruction's f32 results are off by ~2^-17 from exact sums of small
  integers** (guess: its internal sums are narrower than f32). Not looked into. Maybe
  related: joined fragments moved the model's KLD up in the dense kernel (0.00162 → 0.00269)
  and down in the experts (0.00183 → 0.00162). **Question.**
  ([prefill](2026-12-04-prefill.md#half-fragments-for-the-experts-2026-12-05))

## NemoChonk Nano (begun 2026-12-18, branch `nemochonk`)

The plan is [2026-12-17](2026-12-17-nemochonk-nano-plan.md); what is done, in
[the first entry](2026-12-18-nemochonk-start.md).

- **Attention at long context, decode and prefill**: decode 15.7 tok/s at a 9033-token
  context, a prompt that long 476 tok/s, 4 GiB of scores' scratch at 131072. A split over
  positions for decode, a flash kernel for prefill: 29.5 tok/s and 845 there, 30.2 tok/s at
  16384. **Done** ([attention](2026-12-18-nemochonk-attention.md)).
- ~~**Decode attention reads K and V at ~100 GB/s**~~: **Done** (2027-01-01,
  [entry](2027-01-01-kv-quant-shared-slabs-and-sparse-wmma.md)): 4-wave D-split WMMA LDS-Q
  decode/batch kernel (`rf_nemochonk_attention_wmma`) + packed per-32 symmetric INT4 K/V
  (`144 B/row`, `3.56×` smaller K/V, `0` scratch, 0-ULP batch-invariant) cut `attention_16k`
  `1337.6 → 1002.1 µs` (F16) / **`575.4 µs`** (Q4, `2.32×`), `sp2k` `189.8 → 132.1 / 133.7 µs`
  (`1.44× / 1.42×`), and `dsa_96k_t4` `1962.8 → 1599.0 µs` (`-18.5%`).
- **Decode at short context**, where its ~5.5 GB of weights take ~25 ms at 220 GB/s: the
  streams' reads with their norms, and GDP's and MQA's products of one input, each in one
  launch: 1037 launches a token to 732, 31.4-31.8 ms to 29.8. **Done**
  ([launches](2026-12-18-nemochonk-launches.md)). MoE tail (`q8_0_relu2`, fused `down +
  latent_up + add + hc_write`, `183.6 GB/s`), fused `route + weights`, and multi-token F32
  router (`rf_matvec_f32_tokens`, 128 WGs): `-145` launches/tok, plain decode `30.57 -> 33.84
  tok/s` (`+10.7%`). **Done** ([DSA + MoE tail](2026-12-20-nemochonk-dsa-moe.md)). The routed
  experts' kernels: 166-188 to 195-200 GB/s. **Done**
  ([expert kernels](2026-12-18-nemochonk-expert-kernels.md))
- ~~**DSA**~~: past 2048 positions lightning-indexer scoring, signed radix top-2048 selection,
  and sparse MQA run on trunk and MTP (`0/65536` misses and `< 6e-6` rel err on llama.cpp's
  inputs; `1.64×` faster than dense MQA at 16K). **Done**
  ([DSA + MoE tail](2026-12-20-nemochonk-dsa-moe.md)).
- **One sequence**: the server caches one NemoChonk conversation whatever `--slots` says; a
  sequence is its KV caches (1 GiB at 131072) and states. **Done**
  ([entry](2026-12-19-prefill-cancel-and-nemochonk-slots.md)).
- ~~**GDP's delta rule runs a pass's tokens in order**~~: **Done**
  ([WY-WMMA](2026-12-28-nemochonk-delta-wy-prefill.md)): 2-stage chunkwise parallel WY-WMMA
  (`CT = 16`, 0 scratch) sped up 32-layer GDP prefill `2.97×` (`435.0 → 146.5 ms`), lifting 4k
  prefill `1,357.7 → 1,529.8 tok/s` and 8k `1,339.0 → 1,486.7 tok/s` (`KL = 1.03e-8`).
- **Grouped expert kernels for batches**: the ~7% bound from random picks was wrong; 4
  consecutive tokens pick 28.5 distinct experts of 40. A batch of 4 47.3 to 41.8 ms.
  **Done** ([batch experts](2026-12-18-nemochonk-batch-experts.md))
- **A rollback ring for the convolution and delta states**, for drafts: 9 slots (~225 MiB),
  a rewind moves the slot index. **Done** ([drafter](2026-12-18-nemochonk-drafter.md)).
- **No `rocprofv3` in ROCm 10.2's `/opt/rocm/bin`**, so `tools/budget.py` cannot trace here;
  `rocprofv2` could not allocate the model. Find the package that has it. **Question.**
  ([prefill](2026-12-18-nemochonk-prefill.md#dead-ends-and-surprises))
- **The MTP drafter**: in no published GGUF; exported from Mistral's safetensors, loaded,
  drafting from 32768 rows of the output: decode 42.6-52.2 tok/s greedy where plain is 33.6.
  **Done** ([drafter](2026-12-18-nemochonk-drafter.md)).
- **The drafted round**: profiled; the drafter is ~1.5 ms a step, the rest the model's batch,
  where the routed experts were 13.6 of the 16.3 ms 3 more tokens add. Grouped: a batch of 4
  41.8 ms, code 55.3 tok/s; its kernel by row, 189.7 GB/s, code 57.5-57.9
  ([expert kernels](2026-12-18-nemochonk-expert-kernels.md)). Multi-token F32 router
  (`rf_matvec_f32_tokens`, `3.3×` faster 4-token router) **Done**
  ([DSA + MoE tail](2026-12-20-nemochonk-dsa-moe.md)).
- **Context tokens in the drafter's short vocabulary**: up to 8192 rows of the context's
  tokens past 32768; code 57.9 to 62.1 tok/s, prose 54.9 to 58.3, chat 46.0 to 45.3 (more
  first drafts under p_min). **Done** ([sampler and drafts](2026-12-18-sampler-and-drafts.md)).
  Left: chat's p_min with them; the drafter on agent requests. **Not tried.**
- **The MoE layer's other kernels at short context**: shared expert + `latent_up` + `hc_write`
  fused (`183.6 GB/s`), F32 router (`154 GB/s` T=1, `3.3×` faster T=4), small-row Q8_0 4-wave
  launch (`latent_down`). **Done** ([DSA + MoE tail](2026-12-20-nemochonk-dsa-moe.md)).
- **The GGUF's chat template is a stub**; rifosh's chat format follows llama.cpp's
  `mistralai-NemoChonk.jinja`. **Done** ([engine](2026-12-18-nemochonk-engine.md#the-chat-template)).
- **`rifosh generate` adds no BOS**, where the file asks for one (`add_bos_token`): a prompt
  writes `<s>` itself. Whether generate should follow the file, for every model. **Question.**

## Vision (2026-12-20)

The plan and what was measured for it: [vision](2026-12-20-vision-plan.md). All five phases
(plumbing, shared kernels, NemoChonk Nano, Inkling 2 Mini, Qwen4 35B-A3B) are complete
([plumbing](2026-12-20-vision-plumbing.md), [kernels](2026-12-20-vision-kernels.md),
[NemoChonk](2026-12-20-nemochonk-vision.md), [Inkling](2026-12-20-inkling-vision.md),
[Qwen4](2026-12-20-qwen4-vision.md)).

- **Default image caps**: llama.cpp's (2116 / 1024 / 2116 merged tokens for NemoChonk, Inkling,
  Qwen4) or the models' own (3025 / 4096 / 16384). Currently llama.cpp's defaults with
  `--image-max-tokens` to override.
- **EXIF orientation**: applied by neither llama.cpp nor rifosh. **Not tried.**

## Coding-agent serving (ideas from peer engines, 2026-12-20)

Surveyed peer local/agent engines (Gufo on Strix Halo, oMLX on Apple Silicon, SGLang,
vLLM/Snowflake Arctic, llama.cpp + LLGuidance, ik_llama.cpp/ExLlamaV3) for the highest-leverage
gaps when serving local coding agents:

- **SSD-backed KV and recurrent-state cache** (*inspired by oMLX, Gufo `--cache-disk`*):
  **Done** ([kvcache](2026-12-22-kvcache.md), [fixes](2026-12-23-session-analysis-fixes.md)):
  `--cache-dir` / `--cache-max-gb` persists `RFKV0001` checkpoints with SHA-256 model
  fingerprinting and 128-bit integrity verification across all families (`80×` Turn-2 restore
  on NemoChonk 14K context).
- **Block-level shared prefix / radix cache** (*inspired by SGLang RadixAttention, oMLX*):
  share the immutable system prompt, tool declarations, and common repo prefix across slots in
  RAM instead of duplicating 10–30K tokens per `--slots` entry (checkpointing recurrent
  conv/DeltaNet states at turn boundaries, which snapshots already support). **Done for Muse
  Glimmer 1.5, NemoChonk, and Qwen4** via refcounted zero-copy shared-prefix KV slabs
  (`muse_kv_slab`, `nemochonk_kv_slab`, `qwen4_kv_slab`) + `base_slot` BPE adoption across all
  families ([Muse](2026-12-26-muse-perf-and-serving.md),
  [NemoChonk & Qwen4](2027-01-01-kv-quant-shared-slabs-and-sparse-wmma.md)); generalizing
  shared-prefix KV slabs to Inkling remains open.
- **Prefix-cache diagnostics and `cached_tokens` reporting**: **Done**
  ([entry](2026-12-20-coding-agent-serving.md)): divergence offset + escaped token snippets
  logged on snapshot restore/miss; Inkling reply-boundary snapshot fixed.
- **Suffix-tree speculative decoding (`SuffixDecoding`)** (*inspired by Snowflake Arctic /
  vLLM*): **Done** ([entry](2026-12-20-coding-agent-serving.md)): `rf_lookup` hybrid +
  `--draft lookup` standalone across all three families, plus sampled adaptive draft length and
  zero-acceptance backoff in `rf_spec.c`.
- **Zero-overhead constrained decoding for `tool_choice` and `response_format`** (*inspired by
  LLGuidance, XGrammar*): **Done** ([entry](2026-12-20-coding-agent-serving.md)):
  `rf_constraint` supports `tool_choice` (`"required"` and named function) and
  `response_format` (`json_object`, `json_schema`).
- **Rotated low-bit KV compression** (*inspired by TurboQuant / PolarQuant*): in-register
  Walsh–Hadamard rotation before 3–4 bit KV quantization, generalizing Inkling's two-tier KV
  and Qwen4's NVFP4/FP8 KV idea to keep more 64K–128K agent slots resident in unified RAM.
  **Not tried.**
- ~~**Continuous batching across concurrent slots**~~: **Done**
  ([entry](2026-12-30-continuous-batching.md)): `rf_engine_step_batch()`, `rf_spec_stepper`,
  non-blocking `POLLOUT` streaming with backpressure, and prefill/decode interleaving across
  all four GPU families with zero `.hip` kernel changes (`3.15×` B=4 aggregate scaling on Muse
  NVFP4 plain, `2.60×` Muse+DFlash2, `2.33×` NemoChonk plain, `2.00×` Inkling plain, `1.80×`
  Qwen4 plain; sub-second mid-turn sidecars across all MoE and drafted configs).

## Muse Glimmer 1.5 & EXL3 (2026-12-24)

- **Native Meta INT4 QAT safetensors for Muse Glimmer 1.5**: peer Strix Halo engines loading
  Meta's packed groupwise INT4 QAT safetensors directly reach `775–794 tok/s` prefill
  (`46–47.4 TFLOP/s`, vs `490` NVFP4 / `514` EXL3) while matching Meta's DFlash-2 training
  distribution at ~15 GB VRAM (`15.2–15.3 tok/s` plain, `57–87 tok/s` code). **Not tried.**
- ~~**Packed INT4 global KV & LDS-shared multi-row GQA for Muse Glimmer 1.5**~~: **Done**
  ([entry](2026-12-26-muse-perf-and-serving.md)): symmetric per-32 INT4 Global KV (`3.56×`
  smaller in RAM and NVMe disk cache, `0.47 GiB`/slot at 128K, greedy-exact on `test_muse_swa`,
  `worst KL = 0.00675`), `gqa16_wmma_split16_kernel` (`0.58 → 0.428 ms` at 32K, `-26.2%`), and
  dynamic Global Split-K sizing (`164.3 tok/s` drafted decode at 32K context).
- ~~**Inkling 2 Mini DSpark rejection sampling**~~: **Done** (2027-01-01):
  `rf_inkling_markov_pick` optional `logits_out` + `rf_top_k` + `rf_inkling_draft_block_sample`
  wired into `rf_inkling_spec_model` so Inkling DSpark uses `rf_sample_topk_draft` +
  `rf_sample_verify` like the other three families.

## Beyond the dense roofline: algorithmic optimization ventures (2026-12-27)

After the 2026-12-27 NemoChonk roofline + `up_exps` screening passes
([roofline](2026-12-27-nemochonk-roofline.md), [up-screen](2026-12-27-nemochonk-up-screen.md)),
`MXFP4_MOE-Q4K` runs at `64.2 tok/s` plain (`15.6 ms/tok`) and `75–116.6 tok/s` Tree-MTP.
Remaining per-token DRAM bytes are dominated by dense attention/GDP/shared-up projections
(~1.2–1.4 GB), remaining screened `up_exps` (~0.7 GB), dense `Q4_K` `down_shexp` (~0.35 GB), and
expert-union fanout during `T=5` speculative verification. Strix Halo's 59 TFLOPS FP16 WMMA
compute stays ~95% idle during decode. Remaining unexplored algorithmic directions:

- ~~**Pre-ReLU² screening on `up_exps` and `up_shexp`**~~: **Done for `up_exps`**
  (`59.5 → 64.2 tok/s` plain, `105.7 → 116.6 tok/s` Tree-MTP verbatim edit, `mean KL = 0.0046`,
  0-ULP batch-invariant; `up_shexp` measured at `52.3% <= 0` and `dense_up` bounded at `< 0.15 ms`,
  both skipped). ([entry](2026-12-27-nemochonk-up-screen.md))
- ~~**Native 4-bit column-major / pair-plane `down_shexp` (`Q4_K` or `MXFP4`)**~~: **Done**
  (`ColQ4K`, exact 4.5 bpw `qs[col][rows/2]` + SoA `hdr[sb][4][rows]`, single-pass `T=1..8`,
  0 scratch, 0-ULP batch-invariant across all 4 `dense_down` + 28 `down_shexp` + MTP;
  `64.2 → 64.9 tok/s` plain, `62.3 → 62.9` at 8k, `116.6 → 129.4–130.4 tok/s` Tree-MTP
  verbatim edit, `-9–15%` ms/pass on sampled verify). ([entry](2026-12-28-nemochonk-col-q4k.md))
- ~~**Asymmetric role-aware quantization (`EXL3` trellis on dense `up`/projections + paired `MXFP4`
  on sparse `down` + `Q8_0` screened LM head)**~~: **Done (shipped on-load `Q3_A` GDP + full
  EXL3/LM-head study).** Cold-DRAM (`>= 192 MiB`) benchmarks proved Venture 1's `up_screen`
  MXFP4 already beats EXL3 on routed `up_exps` (`1.07 vs 1.19–1.30 ms` at `T=1`, `4.56 vs
  5.50–6.14 ms` at `T=5`), RaBitQ-screened `Q8_0` LM head costs only `+0.033 / +0.051 ms`
  greedy over `Q6_K`, and `GDP q+k+v+gate` is 4.6–12× more 3-bit-robust than other dense
  projections. Shipped on-load 3.50-bpw asymmetric `Q3_A` (`nemochonk_q3a.hip`, `0x3C003C00`
  FP16 `v_dot2_f32_f16`, 0 scratch, 0-ULP `T=1..16`), lifting `MXFP4_MOE-Q4K` plain decode
  `64.9 → 68.9 tok/s`, Tree-MTP mean `104.4 → 107.6 tok/s`, DFlash2 mean `87.2 → 89.3 tok/s`,
  and stock `Q8_0` plain `~46.5 → 58.6 tok/s` (`99.4 tok/s` Tree-MTP, `mean_KL = 0.00168`).
  Offline Hessian-calibrated EXL3 dense checkpoints remain open if one is ever published
  (`+13.3%` plain, `+1.0%` at `T=5` verify).
  ([entry](2026-12-28-nemochonk-asymmetric-quant-and-q3a.md))
- ~~**Stronger lookup/neural speculation & approximate drafting**~~: **Done.** Shipped RaBitQ
  `up_screen` on MTP block 40, single-group 0-ULP wide MoE (`T = 1..16`, beating WMMA through
  `T = 14`), and match-length-gated lookup bursts (`match_len >= 7 → T = 7`), lifting Tree-MTP
  5-workload mean `100.8 → 104.4 tok/s` (`quicksort_g +10.3%`, `code_t0.7 +8.4%`). Ruled out
  approximate MTP `K < 10` routing and unbounded `T = 16` lookup bursts.
  ([entry](2026-12-28-nemochonk-wide-batch-and-mtp-screen.md))
- ~~**Higher-`T` multi-token drafting to unlock Strix Halo's 59 TFLOPS WMMA reserve**~~: **Done
  (shipped `NVFP4` DFlash2 + shared 262k `sign_head`; WMMA crossover bounded).** Quantizing
  DFlash2-Code to per-tensor `RF_NVFP4` (`~854 → ~455 MiB`) and lifting 262k `sign_head` onto
  `rf_nemochonk_model` lifted DFlash2-Code mean `80.9 → 87.2 tok/s` (`quicksort_g +22.3%`,
  `verbatim_code 154.5 tok/s`). Measured that sparse exact GEMV beats dense WMMA through
  `T = 14` (`T = 16` crossover), and higher `n_draft` (`6/7/15`) regresses mixed workloads.
  ([entry](2026-12-28-nemochonk-dflash2-nvfp4-and-wmma.md))
- ~~**Chunkwise parallel WY-formulation for Gated Delta Rule prefill + sparse prefill
  `down_exps`**~~: **Done (WY-WMMA shipped; sparse prefill `down_exps` ruled out).** 2-stage
  WY-WMMA (`CT = 16, M = 48, TILE_CHUNKS = 16`, 13.3 MiB, 0 scratch) sped up 32-layer GDP
  prefill `2.97×` (`435.0 → 146.5 ms`), lifting 4k prefill `1,357.7 → 1,529.8 tok/s` (`+12.7%`)
  and 8k prefill `1,339.0 → 1,486.7 tok/s` (`+11.0%`) at `KL = 1.03e-8`. Real 2048-token
  prefill had only `0.23%` all-zero 16-wide K-tiles (`46.3%` single columns), ruling out WMMA
  K-tile skipping in `moe_gemm_down_paired_kernel`.
  ([entry](2026-12-28-nemochonk-delta-wy-prefill.md))
