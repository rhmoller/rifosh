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
- **The output projection is read whole every token** (362 MiB, 1.6 ms at the bus). A reduced
  or screened vocabulary: **not tried**. ([LEARNINGS 3](LEARNINGS.md))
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
  Temperature alone still takes ~1.3 ms a token (a double `exp` over the vocabulary): a
  vectorized `exp`, or the softmax on the GPU, **not tried**. A drafted batch's rows are all
  copied to the host (1 MiB each) though the picks may stop at the first (as the note has
  it; not checked in the code again). ([Qwen4](2026-12-05-qwen4.md), [server](2026-12-05-server.md))

## Qwen4: prefill (~1890 tok/s on 7896 tokens)

- **The delta rule is 341 ms of 4.15 s**, bound by its arithmetic. A chunked form in f32:
  ~80 ms at best (estimate), with another rounding than decode's. On the matrix instructions
  it could be several times faster, but the state would go through f16 every chunk: a fidelity
  experiment of its own. Not built.
  ([audit](2026-12-06-audit.md#rejected-the-delta-rule-without-barriers-or-in-chunks))
- **Question:** the mixer's down product, the same launch on the same bytes, takes 1360 µs
  after the post-and-norm kernel and 915 after `to_f16` (guess: part of a kernel's writes is
  paid by the next one). ([audit](2026-12-06-audit.md#built-a-prefills-mixer-moves-256-mb-less))

## Qwen4: drafting (DFlash2: 42 ms a round for 5 tokens on code)

- **A quantized drafter file** (Q4_K or Q8_0) would halve the layers' 475 MB of the block's
  0.9 GB and 7.1 ms. What it costs in acceptance is not measured.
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

## Server

- **Not implemented:** `tool_choice`, `response_format` and `logprobs` are ignored (not
  refused: `logprobs` was thought refused), `n` other than 1 is refused. Refusing what is not
  done with a 400, and `"none"` by rendering no tools: small, **not built**. The plan calls
  `n > 1`, `logprobs`, grammars and images not planned.
  ([server](2026-12-05-server.md), [looked into](2026-12-11-server-backlog.md#5-parameters-ignored-or-refused))
- **One request at a time, and nothing else answered meanwhile**: `/health` sent during a
  reply waits for its end (2.72 s on the toy). Answering `GET` and `OPTIONS` between tokens:
  medium, **not built**. No batching across requests.
  ([looked into](2026-12-11-server-backlog.md#2-one-request-at-a-time-and-health-waits-too))
- ~~**Inkling keeps one sequence and no snapshot**~~: it keeps both since phase 4
  ([entry](2026-12-11-phase4-contract.md#2-inkling-keeps-sequences-and-snapshots-the-engine-runs-the-speculation-loop)).
  Left: a failed pass does not refuse its sequence until a reset, as Qwen4's do. The server
  never meets it: a failed reply empties its slot
  ([looked into](2026-12-11-server-backlog.md#7-inklings-failed-pass-as-the-server-sees-it)).
- **Run-time shapes (`rf_hparams`)**: each family's shapes are compile-time enums, one
  checkpoint size a family. Wanted with a second size of a family, and tested by its file
  ([phase 4](2026-12-11-phase4-contract.md#3-what-phase-4-leaves)).
- **A client that stops reading** holds the others up for up to 120 s, once 2.7 MB of its
  reply are unread (13000 tokens of a stream). Replies queued per connection: **bounded**, not
  built. ([audit](2026-12-06-audit.md#finding-4-a-client-that-stops-reading))
- **A client that leaves a non-streamed reply is not noticed**: the reply runs to its end
  (300 tokens, 6 s on the toy, for a client gone at 0.5 s; up to the context on a real model).
  A stream notices at the next token. A `poll` for `POLLRDHUP` between tokens: small, **not
  built**. ([looked into](2026-12-11-server-backlog.md#1-a-client-that-leaves-is-noticed-only-at-the-next-write))
- **A prompt that cannot fit the context is still tokenized**: one word costs 0.33 s a MiB
  (Inkling) and 0.45 (Qwen4). Refused by its bytes over context x the longest token (46 and
  128 bytes) first, the worst is ~0.2 and ~0.8 s at the default context. Small, **not built**.
  ([looked into](2026-12-11-server-backlog.md#3-a-prompt-that-cannot-fit-is-still-tokenized))
- `timings`' prefill rate is over the new tokens only, as llama.cpp's is; llama.cpp also sends
  `cache_n`, which rifosh's `timings` lacks. Trivial, **not built**.
  ([looked into](2026-12-11-server-backlog.md#4-the-prompt-rate-counts-only-the-new-tokens))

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
- **The server with the DFlash2 drafter** is covered only through the engine's tests;
  `test_server.py` runs the MTP head. ([DFlash2](2026-12-10-dflash2.md))
- The server's side of a failed `realloc` is not tested: nothing fails one in a running
  server, and a third hook was not added. The non-blocking `accept` was read from the code,
  not reproduced. ([server](2026-12-05-server.md))
- **The benchmarks' 5% tolerance and the short kernels.** `ops.control` and `ops.mix` moved
  4-9% with the machine's state alone, twice.
  ([test overhead](2026-12-04-test-overhead.md), [audit](2026-12-06-audit.md))
- **A stale baseline.** `qwen4.prefill_hc_down` reads 20.6% better than `bench/baseline.json`
  (29.1 → 23.1 ms a pass) with the same kernel code. It wants a commit of its own.
  ([DFlash2](2026-12-10-dflash2.md))
- **The decode budget's parts are from 2026-12-04** ([progress](progress.md)): the total is
  measured since (18.86 ms a token), the table's rows are not.
- No benchmark of attention or of the DeltaNet recurrence; the model's profile covers them.
- `test_golden_moe_gpu` is 37 s under ASan (guess: the CPU's Σ|w·x|). Profile it before
  shortening it.
- Can the device code be compiled once for the presets that share a compiler (release and
  gcc both use ROCm's clang)?
- Which of `-ffp-contract=fast` and `on` drifts less from llama.cpp free running: the long
  dumps that could say exist now; not compared. ([fp-contract](2026-12-04-fp-contract.md))
- **Code quality, from the survey**: a ratchet on per-function metrics (fail only a changed
  function that got worse); a fixed set of 5-10 change requests run by an agent now and then,
  recording turns, tokens and diff size; pairwise judgments of this repo's code to see which
  metrics agree; the primary papers behind the 2026 claims.
  ([metrics](2026-12-05-code-quality-metrics.md))

## Architecture

All from the [architecture review](2026-12-11-architecture-review.md), which has the design
(2.1) and the order (5). The bugs and the four phases are done; what they left is below.

- **The loop controllers' refusal is tested, but not that it comes before the copy.** The
  test sees the message, which the code before the fix gave too, later. A way to see whether
  the device copy ran (the loader counting its copies, say) would close it. **Not tried.**
  ([entry](2026-12-11-review-bugs.md#later-the-three-fixes-without-a-test-2026-12-11))
- **The last drafted round drafts one token more than it needs** (`rf_spec_run`, `most =
  steps - emitted`): a row nobody reads, and a drafted reply ends one token before the
  context does, where a plain one fills it. **Not tried**: `steps - emitted - 1`, and a plain
  pass when that is 0. ([entry](2026-12-11-phase0-seams.md#3-the-family-suite))
- **The server's mutants nobody has looked at**: 22 of `rf_server.c`'s 61 survivors are
  listed as not triaged, most where a `malloc`, a `socket` or a `recv` would have to fail.
  Each is a missing test or a change that changes nothing.
  ([entry](2026-12-11-phase0-seams.md#6-mutation))
- **One budget table.** `progress.md`'s is by parts of the model, by hand, of 2026-12-04;
  `tools/budget.py` gives one by kernel from a trace, for either model. Not yet joined, and
  Qwen4 has none on the board. ([entry](2026-12-11-phase0-seams.md#7-the-four-tools))
- **Left of phase 1, for phase 2:** `rf_qwen4_to_f16` against `rf_to_f16` (another kernel,
  so with a measurement); the launchers general by what they compute but one model's by
  use; Inkling's launchers' names. **Not tried.**
  ([entry](2026-12-11-phase1-boundaries.md#open-questions-and-next-steps))
- **The ports** (phase 2, part B): the review's section 3 lists the candidates. Done: the
  expert products' fixed rows (+1.5%), one f16 conversion; the global-load audit found
  nothing where it looked. Round 2: the dense Q4_K rows of 8 blocks (+9.2%); the router's
  select and the pair sums measured at nothing. The rest are **not tried**, most for want of
  a benchmark that times them (the attention templates, Qwen4's wins for Inkling).
  ([entry](2026-12-11-phase2-ports.md#not-tried-and-why))
- **Left of phase 3**: Qwen4's scratch grown on its first prefill, as Inkling's arena is; one
  trace helper for both models (their callbacks differ); Qwen4 on Inkling's projection batch,
  for want of a Qwen4 prefill benchmark. **Not tried.**
  ([entry](2026-12-11-phase3-host-blocks.md))
- **Left of phase 4**: run-time shapes (`rf_hparams`) and Inkling's failed passes (Server,
  above); a tagged union for the chat specials and the stream's state (47 uses, no change in
  behaviour); the two tokenizers' matchers kept apart (two regexes that match differently);
  `bench_forward` and `bench_prefill` still Inkling's, beside `bench_engine`.
  ([entry](2026-12-11-phase4-contract.md))

## The machine and the toolchain

- **Kernels reading the file's mapping gave another text.** With `hipHostRegister` of the
  data section, 128 tokens differ from the device copy's, the same in two runs each. Not
  chased, since prefill was 15% slower that way. **Question.**
  ([audit](2026-12-06-audit.md#rejected-the-kernels-read-the-mapping-zero-copy))
- **The matrix instruction's f32 results are off by ~2^-17 from exact sums of small
  integers** (guess: its internal sums are narrower than f32). Not looked into. Maybe
  related: joined fragments moved the model's KLD up in the dense kernel (0.00162 → 0.00269)
  and down in the experts (0.00183 → 0.00162). **Question.**
  ([prefill](2026-12-04-prefill.md#half-fragments-for-the-experts-2026-12-05))
- **When ROCm moves to LLVM 23**: 32 kernels spill to scratch under the system's clang 23
  that ROCm's clang 22 keeps in registers, all of `moe_q4_k.hip`'s among them.
  ([audit](2026-12-06-audit.md#finding-5-the-scratch-check-read-other-kernels-than-the-builds))
