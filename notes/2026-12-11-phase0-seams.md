# Phase 0: seams and tools (2026-12-11)

The first phase of the [architecture review](2026-12-11-architecture-review.md)'s order
(section 5): the seams the later phases are tested through and the tools they are measured
with. Branch `phase0-seams`, on `06877dc`. No kernel changed: `tools/kernel_code.sh` gives the
same 269 hashes before and after.

Everything here ran on 2026-12-11, in the `release` preset unless it says otherwise.

## Summary

| Item of phase 0 | What there is now |
|---|---|
| `rf_engine_open` takes the families | yes; `rf_engine.c` and `rf_server.c` are in `rifosh_core`, `main.c` has no `#ifdef` |
| The toy family | `tests/toy/`: no model, no GPU; `rifosh_toy` is `rifosh` with it |
| The family suite | 11 cases; the toy, Inkling with DSpark, Qwen4 with MTP and with DFlash2 pass |
| The server's tests on the toy, in the quick gate | 4 groups, 330 checks, 17 s, in every preset; the hooks left the server |
| A fuzz target for whole requests | `fuzz_serve`, 17 seeds |
| `rf_server.c` and `rf_engine.c` mutated | 508 of 570 and 56 of 59 killed; the rest listed, 42 with why |
| Every launcher has a GPU test | `tools/launchers.py`: 106 launchers, none without |
| A script that alternates two binaries | `tools/alternate.py` |
| A script from a trace to the budget's table | `tools/budget.py`, rows for both models |
| A baseline of the system compiler's spills | `tests/system_compiler_spills.txt`: 30 kernels |

What the new tests found in the server, fixed here:

- With a drafter, a reply whose turn ended on the last token `max_tokens` allowed was reported
  as cut off (`length`). Without one, `stop`. Now `stop` both ways.
- A body announced larger than 32 MiB was answered `431 Request Header Fields Too Large`. Now
  `413`.
- Four places that did a thing a second time (the context's end twice, an empty stop
  string, a copy of tokens that is written again). No fault in what was answered; removed.

## 1. The seam

`rf_engine_open(families, options, engine, error, size)` takes the list of families, ending
with a null. The engine no longer names a model: `rf_engine.c` and `rf_server.c` moved from
`rifosh_gpu` to `rifosh_core`, so a build without HIP has them. The list of the models is
`src/rf_families.c` (empty without HIP), each family declared in its own
`rf_engine_<model>.h`. `struct rf_serve_options` carries the list to the engine.

`main.c` lost its four `#ifdef RIFOSH_HAVE_GPU`: `generate` and `serve` are always there, and
a build without a family says so:

```
$ build/msan/src/rifosh serve x.gguf
architecture rftest: rifosh runs no model
```

(`cli.serve_refuses_architecture` and `cli.generate_refuses_architecture`, now in every
preset.) `tools/layers.py`: 12 modules, no violations; `main.c` and `rf_families.[ch]` are the
module `app`, the only one that may name both models' engine files.

## 2. The toy family

`tests/toy/toy_family.c` is a family as Inkling's and Qwen4's are (`struct rf_engine_model`),
with nothing behind it. Its next token is a function of the text decoded so far:

- After `say:SCRIPT` in the prompt, the turn is the script, token by token, then the end of
  the turn. A script may spell control tokens (`<think>`, a tool call).
- Otherwise a hash of all the text picks a letter, or ends the turn one time in 31 (never
  after `ramble:`). The letters leave out h, l and w, so the text tokenizes back to the same
  tokens (the toy vocabulary merges only those).

So a prompt continued from a cache, a snapshot or a clone must go on exactly as from the
start, and a test can ask for a reply by its text. The logits put that token at 5, another
letter at 4 and the rest at -20, so a sampler has a choice of two.

The drafter knows the function. `struct toy_controls` (in `rifosh_toy serve` from the
environment) makes it wrong, unsure or silent every so many drafts, makes a pass or a draft
call fail, fails a buffer in a pass (`rf_buf_fail`), slows every pass, or lets the drafter
fall behind on passes it does not draft for (`TOY_DRAFT_LAGS`: then no snapshots and no rows
to sample from, as for Inkling's DSpark).

The file is the toy tokenizer's image (`tests/toy_tokenizer.h`) with an architecture and
Qwen4's seven ChatML control tokens, so the server's chat format on it is Qwen4's.

Two mistakes in the toy, found by its own tests:

- The next scripted token was the first token of the rest of the script. Inside a character
  of several bytes the rest starts in the middle of it, and tokenizes to something else:
  `café` came out as `caf` and garbage. It is now the token after the turn's tokens so far.
- The drafter stopped drafting at the context's end. The models' drafters do not know the
  context, so the toy hid what section 3 found. It drafts on now, and its pass refuses.

## 3. The family suite

`tests/family_suite.c`, one engine a build, with the drafter: drafted decoding gives the plain
tokens; stopped and continued, the same; sampled drafting gives the sampled tokens; drafting
runs to the context's end; a reset starts over; a prefill of nothing is refused; a snapshot
goes back exactly and forgets what came after; sequences do not see each other; a clone is a
copy; a failed pass costs its sequence until a reset. A family without snapshots, with one
sequence, or without a way to make a pass fail passes those cases by not having them.

| Build | Files | Cases | Time |
|---|---|---|---|
| `test_family_toy` | the toy's | 11 | 0.00 s |
| `test_family_inkling` | Inkling 2 Mini Q4_K_M, DSpark Q8_0 | 11 (5 have nothing to check) | 13.9 s |
| `test_family_qwen4` | Qwen4 35B-A3B Q4_K_M, MTP | 11 (1 has nothing to check) | 16.9 s |
| `test_family_qwen4_dflash` | the same, DFlash2 BF16 | 11 (1 has nothing to check) | 15.1 s |

(The one case no model has: a failed pass. Only the toy can be told to fail one.)

**What it found.** The first version asked a context of n tokens for n - prompt + 1 drafted
tokens, which is what plain decoding gives (the model holds all but the last token it gave).
Inkling refused (`speculate failed`); so would Qwen4 have. `rf_spec_run` drafts up to
`steps - emitted` tokens in the last round, one more than it needs, so its pass holds the last
token too. The server never asks for more than n - prompt, so nothing was wrong in use. The
suite now states that contract, and that the last token still fits a plain step afterwards.

## 4. The server on the toy

`tests/test_server_toy.py RIFOSH_TOY TOY_FILE [GROUP...]`, over HTTP, standard library only.
Four groups, a CTest test each so that they run side by side:

| Group | What | Checks | Time |
|---|---|---|---|
| `requests` | endpoints, chats, tool calls, streams, completions, every parameter's limits, a continued prompt, sampling by seed, errors, the log; with the drafter and without, the same answers | 158 | 0.2 s |
| `caches` | slots, snapshots and their edges, a shared first message, which slot gives way, the context's end, a drafter that falls behind | 88 | 0.6 s |
| `failures` | a pass that fails in a reply or in the prompt, a buffer that cannot grow, a port that is taken, a host that is none, a file that is not there, the model's id | 51 | 0.6 s |
| `connections` | a request behind a long reply, idle, deaf, slow and leaving clients, 65 connections, a body over 32 MiB, a request behind a large one, the timings, SIGTERM in a reply | 33 | 15.4 s |

(`ctest --preset release -R test_server_toy`, the four side by side: 15.5 s. The
connections group waits on real clocks.) Every expected text and token count is exact. The four hook tests moved here from
`tests/model/test_server.py` (a failed pass, out of memory, a request during a generation, a
client that does not read), and the hooks left `rf_server.c`: `RIFOSH_FAIL_STEP` and
`RIFOSH_FAIL_BUFFER` are the toy's `TOY_FAIL_PASS` and `TOY_FAIL_BUFFER`.
`RIFOSH_IDLE_SECONDS` stays: it is the server's own. The model test keeps what only a model
shows; both share `tests/serving.py`.

`tests/test_engine_toy.c` (10 cases) is the engine itself, on the toy and on a family that
records what it is asked: which family a file gets, the message when none runs it, the
drafting defaults and their most, what the engine answers for a family without the optional
calls, the end token from the file or else the family.

### What the tests found

**A drafted reply that ends on the last token allowed.** `rifosh_toy serve`, a script of
three letters (four tokens with the end of the turn), `max_tokens` 3, 4 and 5:

| `max_tokens` | Without a drafter | With one, before | With one, now |
|---|---|---|---|
| 3 | `length`, 3 tokens | `length`, 3 | `length`, 3 |
| 4 | `stop`, 4 | **`length`**, 4 | `stop`, 4 |
| 5 | `stop`, 4 | `stop`, 4 | `stop`, 4 |

`speculate` set `length` whenever the steps ran out, though `emit` had already said whether
the limit or the model ended the reply. The line is gone. A mutant of it survived the first
mutation run, which is how it was seen. (`test_end_at_the_limit`, both servers.)

**431 for a body that is too large.** The server folded "the body is announced over 32 MiB"
into the parser's "the head is too large". It answers 413 with `the body is larger than 32
MiB` now, still before the body comes. (`test_many_connections`.)

**The test's own pipe.** The helper left the server's log in a pipe and read it at the end. A
pipe holds 64 KiB, about 360 requests' lines; then the server waited in `write`, and the test
with it for its 300 s timeout. It looked like a server that hangs on one token id of 400. The
helper reads the log as it comes now.

**Three lines that did nothing**, each seen as a mutant no test could kill, each removed:

- `emit` ended a reply at the context's end, and `generate` had cut `max_tokens` to the
  context before. Either alone does it; `generate`'s stays.
- `stop_param` left out an empty stop string of a list (not one given by itself).
  `rf_stop_feed` skips an empty one either way.
- `start_conversation` copied the first message's tokens into the new cache. `generate` writes
  the whole cache when the reply is through, or empties it.

**A check that caught nothing.** The fuzz target asked that all the server sent be whole
responses. A server that sends nothing passes that, and a mutant that ended
`rf_serve_connection`'s loop before its first round survived. The target now also asks for
an answer when the client's bytes start with a whole request, or with one that is wrong
already.

**The tests' own slips**, for whoever writes the next: a response's head and body are two
writes, so one `recv` may hold only the head (the 413 check failed 1 run of 3 under ASan
beside the other groups); and a count over pieces of a stream counted a status line twice
when it lay whole in the overlap kept from the piece before.

Not faults, but learned on the way:

- Qwen4's template opens every prompt with a system message of its own (the reasoning
  effort, and the tools if any): 41 tokens of the toy's without tools. So "a new conversation
  goes on from another's first message" only ever means the tools: a client's own system
  message is the second message.
- `{"messages": []}` is answered (the preamble and a reply header are a prompt), and
  `max_tokens: 1.5` is taken as 1. Left as they are.

## 5. The fuzz target

`fuzz/fuzz_serve.c`: an input's first byte says how the server runs (a drafter, 1 to 4 slots,
a failing pass, a failing buffer); the rest is what a client sends on one connection. All the
server sends back must be whole responses: a status line and headers, a body of the length it
names that is JSON if it says so, or for a stream events to the end, each JSON or `[DONE]`
last. A server is started for every input, so an input says all about its run.

The seam is `rf_serve_connection(options, fd)` in `rf_server.h`: the server on a connection
that is already there (the fuzz target's is a socket pair, a thread is the client). It shares
`attend()` with `rf_serve`'s rounds. `rf_serve_options.quiet` turns the log off. One line in
`tools/exports.py`'s `KEPT`, as `rf_gguf_parse` has.

`tools/fuzz.sh serve 60`, twice: 47,149 runs at 772 a second before the last tests and
fixes, on a quiet machine; 24,290 at 398 a second after them, with a mutation run on the
CPU. No crash either time. `fuzz_serve_replay fuzz/corpus/serve` replays the 17 seeds in every
preset.

## 6. Mutation

`tools/mutate.py` knows `src/rf_engine.c` (tests: `test_engine_toy`, `test_family_toy`) and
`src/rf_server.c` (the four groups and the fuzz corpus; a Python test's target is
`rifosh_toy`). `--jobs 16`, the `mutate` preset (ASan and UBSan).

`rf_engine.c`: 59 mutants, 54 killed at first. Two more with a test (a list of families
longer than the message's room). The three left change nothing and are in
`tests/surviving_mutants.txt` with why. 8 s.

`rf_server.c`, three runs:

| Run | Tests | Mutants | Killed | Survived | Time |
|---|---|---|---|---|---|
| 1 | the first toy tests (the model test's cases, moved) | 574 | 403 (70.3%) | 170 | 678 s |
| 2 | with a second round, written from run 1's survivors | 577 | 500 (86.8%) | 76 | 951 s |
| 3 | with a third, from run 2's, and the three lines removed | 570 | 508 (89.3%) | 61 | 1163 s |

(One mutant does not compile, each run.) Run 1's survivors by function said where the tests
were thin: the parameters' limits, the caches' choices, the connections. Run 2's were read
one by one: each is now a test, a removed line, a reason in `tests/surviving_mutants.txt`, or
under "Not triaged" there.

Of run 3's 61 survivors, 39 have their reason beside them (a tie, a boundary where both
sides give the same, a second guard behind a first, descriptor 0, a clock read to its last
digit) and 22 are under "Not triaged": a failing `malloc` or `socket`, `EINTR` and `EAGAIN`
where `poll` said otherwise, and some nobody has looked at. `tools/mutate.py --baseline` on
three of the file's functions (29 mutants) exits 0 with the file as written; the whole file
was not run a fourth time.

**Run 2 killed mutants that live.** Thirteen of run 3's survivors were "killed" in run 2. The
413 check read one `recv` and failed now and then under load (section 4), whatever the
mutant. A test that fails by chance does not only fail the gate now and then: it makes
the mutation score better than it is. Run 3 is with that check fixed.

One reason was tried, not argued: without the loop that sets every connection's descriptor
to -1 the mutate preset's tests pass (ASan does not see an uninitialised read), and the msan
preset's fail at once (`use-of-uninitialized-value` in `serve_round`, tried in a copy of the
tree).

The run is slower than the others': the connections group waits on real clocks (a reply
that takes longer than a connection may idle, 15 s in all), and a survivor pays all of it.
The full gate's `mutants` step runs every listed file, so it grows by this run (at 8 jobs,
not measured).

## 7. The four tools

**`tools/launchers.py`** reads the release build's objects as `tools/exports.py` does: every
external symbol of a `src/kernels/*.hip` object must be referenced by an object of
`tests/gpu/`. 106 launchers, none without, so `UNTESTED` is empty (the audit's seven were given
tests on 2026-12-06). In the gate after the exports, `quick` too.

**`tools/alternate.py [--base REV] [--rounds N] BENCH`** builds the base in a worktree of its
own and runs the benchmark of both in turns.

Dead end: the first version ran base, tree a round and called a metric better or worse when
every round agreed. Three rounds of `bench_ops`, the tree against `06877dc`, kernels
identical by hash:

```
ops.control.us_per_token    1765.20  1770.80  -0.3%  -0.7% .. -0.3%  worse
ops.mix.us_per_token         539.40   541.20  -0.3%  -1.0% .. -0.3%  worse
ops.rms_norm.us_per_token   1085.00  1087.30  -0.2%  -0.3% .. -0.2%  worse
```

Three rounds agree by chance one time in four, and the tree always ran second. (A mutation
run had the CPU at the time, which is the kind of machine this must stand.) Now a round is
base tree tree base, the next tree base base tree, and a verdict needs every round to agree
and the change to be more than the noise: the most two runs of one binary were apart within
a round.

The new one, `tools/alternate.py bench_ops` (4 rounds, 44 s), the same tree and base, while
another program had the GPU (`qwen-tts-demo`, not this work's):

```
metric                                 base        tree   change            rounds   noise
ops.control.us_per_token            2650.12     2621.28    +1.1%    -2.6% .. +3.9%   11.0%  same
ops.control_fused.us_per_token      2593.02     2683.88    -3.5%    -3.6% .. -0.3%    5.2%  same
ops.control_decode.us_per_token     2313.23     2374.43    -2.6%    -3.6% .. -0.2%    4.9%  same
ops.mix.us_per_token                1152.45     1080.17    +6.3%    -0.4% ..+12.6%   15.2%  same
ops.rms_norm.us_per_token           1951.00     2117.12    -8.5%   -18.3% .. -0.1%   37.6%  same
```

Two metrics were worse in every round, by less than the noise: "same". It has not yet been
run on a quiet machine, nor on a change that is faster.

**`tools/budget.py`** takes a `rocprofv3` kernel trace, or a command to trace, cuts it into
passes at the argmax that ends a greedy pass, and prints the table. `tools/budget/inkling.rows`
and `qwen4.rows` fold the kernels into the budget's rows.

`rocprofv3 --kernel-trace --output-format csv -- build/release/src/rifosh generate MODEL -p
"The capital of France is" -n 20`, each model once, with a mutation run on the CPU (so the
gaps are a loaded host's). Inkling 2 Mini Q4_K_M, `tools/budget.py --rows
tools/budget/inkling.rows`:

| Kernels | Launches | ms | % | µs a launch |
|---|---|---|---|---|
| Experts, one launch a visit (router, gate+up+SITU, down+sum) | 48 | 9.59 | 49.1% | 199.9 |
| Dense Q4_K matvecs (attention and small tensors) | 96 | 3.36 | 17.2% | 35.0 |
| Q6_K matvecs (output projection, some attn_v) | 21 | 1.86 | 9.5% | 88.4 |
| Loop controllers and router (F32, BF16) | 48 | 1.35 | 6.9% | 28.1 |
| Attention (prep and the kernel) | 96 | 1.06 | 5.4% | 11.0 |
| Mix, norms, convolutions, softcap | 151 | 0.99 | 5.1% | 6.6 |
| Argmax | 2 | 0.00 | 0.0% | 2.4 |
| Runtime fills and copies | 2 | 0.00 | 0.0% | 1.7 |
| **Kernels** | **464** | **18.21** | 93.2% | |
| Gaps: between launches, and the host between passes | | 1.32 | 6.8% | 2.8 |
| **Span, under the profiler** | | **19.53** | | |

A token: the mean of 20 decode passes, 19.39 to 19.87 ms each; 51.2 tok/s under the profiler.

Qwen4 35B-A3B Q4_K_M, `--rows tools/budget/qwen4.rows`:

| Kernels | Launches | ms | % | µs a launch |
|---|---|---|---|---|
| Experts (route, gate+up, down, sum) | 160 | 3.91 | 21.9% | 24.4 |
| Q6_K matvecs (output projection and others) | 21 | 3.34 | 18.8% | 159.2 |
| Dense Q4_K matvecs | 82 | 2.84 | 15.9% | 34.6 |
| Hyper-connections (the mixer, pre-mix, post-combine) | 163 | 2.47 | 13.9% | 15.2 |
| BF16 matvecs | 161 | 2.05 | 11.5% | 12.7 |
| Gated DeltaNet (the delta rule, its short convolution) | 60 | 0.76 | 4.3% | 12.7 |
| Attention (prep, chunks, combine, rope) | 32.5 | 0.23 | 1.3% | 6.9 |
| Norms and small ops | 82.5 | 0.19 | 1.1% | 2.3 |
| Runtime fills and copies | 7 | 0.01 | 0.1% | 1.6 |
| Argmax | 2 | 0.01 | 0.1% | 5.3 |
| **Kernels** | **771** | **15.81** | 88.7% | |
| Gaps: between launches, and the host between passes | | 2.01 | 11.3% | 2.6 |
| **Span, under the profiler** | | **17.82** | | |

A token: the mean of 20 decode passes, 17.34 to 18.68 ms each; 56.1 tok/s under the profiler.

Inkling's 464 launches a token is the number the notes have had since 2026-12-05, counted
another way. Qwen4's 771 was not on the board before.

**The spills' baseline.** `tools/no_scratch.sh --baseline FILE` replaces `--list-only`: in the
Debug presets (the system's clang 23.1.3) the kernels with scratch must be the 30 of 267
that `tests/system_compiler_spills.txt` lists, no more and no fewer. `--write-baseline` writes it.
Tried on a copy: a line taken out fails as a new spill, a line added fails as stale, and a
baseline made with another compiler's version says so. Release is as before: no kernel may.
The first list had 32: two were kernels of `moe_q4k.hip.o`, an object left in `build/asan`
from before that source was renamed, which a `*.hip.o` on the command line took and the
build does not link. The gate's own test failed on them as stale, which is the check
working. The file's header now says to write it from a new build directory.
Only the set is held, not each kernel's bytes: the bytes move with any change to those
kernels, and the set is what says a kernel came near.

## 8. What was run

- `tools/check.sh` (the commit tier, changed tests only): passes, 489 s. Release's tests
  but the long one 356 s (with another program on the GPU); asan's, msan's and tsan's
  without the model tests 15 to 16 s each; the fuzz corpora 29 s. The run before it failed
  on the two stale lines of section 7's baseline, and on nothing else.
- `tools/kernel_code.sh` on the release build's kernel objects, before the first change and
  after the last: the same 269 hashes.
- The model tests this touched, in release: `test_engine`, `test_server` (44.9 s), and the
  three family suites of section 3.
- clang-tidy and gcc's analyzer found things in the new tests and the fuzz target, none in
  `src/`: an enum with mixed initialisers, arguments that looked swapped, missing includes,
  bit operations on signed values. Fixed as they asked.

Not run: `tools/check.sh full`, `tools/bench.sh` (no kernel changed, by hash).

## Open questions and next steps

- **`rf_spec_run`'s last round drafts one token more than it needs** (section 3): a row
  nobody reads, and one token fewer at the context's end than plain decoding gives. `most =
  steps - emitted - 1` would do, with a plain pass when that is 0. Not changed here: phase 0
  moves no generation code. Not measured.
- **The server's survivors that are not triaged** (section 6), most in the socket code.
- **Three of the review's bugs still have no test**: loop controllers that are not F32, an
  `output.weight` that is not Q6_K under the drafter, the loaders' out-of-memory message.
  The toy does not reach the models' loaders; they need a model file made wrong, or a failing
  `calloc`.
- **The budget's table in `progress.md`** is Inkling's of 2026-12-04 by parts of the model.
  `tools/budget.py` gives it by kernel; the two are not yet one table.
- Phase 1 next: boundaries and names, zero ISA change.
