# 2026-12-04 — Long golden dumps: rifosh past 1024 positions against llama.cpp

Branch `expert-matvec`. The golden dump so far covers 5 prompt tokens and 2 decode steps. The
window layers' ring, the prefill of a long prompt and the positions past the 1024-key window
had been checked only against rifosh itself (rings against full caches, batches against
single tokens). They are now checked against llama.cpp over 1700 steps.

## The dumps

`rf_golden_dump` gains `-f PROMPT_FILE` and `--top K` (each step's K largest logits, written
to meta.tsv as `top STEP id:logit,...`). It now parses special tokens in the prompt as
llama-cli does, so a chat turn can be written out. Tensors are left out (`--filter '^$'`):
1700 steps of them would take gigabytes. Both dumps come from the CPU backend (`--ngl 0`), at
llama.cpp 351214714:

| Dump | Prompt | Steps | Positions | What it covers |
|---|---|---|---|---|
| `prompt/` | 1584 tokens: a chat turn asking about the start of llama.cpp's README (`tools/fixtures/golden_long_prompt.txt`) | 512 | 1583-2095 | the rings wrap inside one prefill |
| `decode/` | 35 tokens: a chat turn asking for an essay on the history of computing (`tools/fixtures/golden_long_decode.txt`) | 1200 | 34-1234 | the rings wrap one decode step at a time; the same text on both sides of 1024 |

The CPU runs took 40 s and 95 s. The meta files are 176 KB and 387 KB. The
commands are in the README (Golden references).

## What is compared, and why not the whole top 16

`test_forward_long` feeds rifosh llama.cpp's tokens (teacher forcing), with the production
kernels and no trace: prefill for the prompt, then one token at a time. It compares each
step's logits on llama.cpp's 16 ids. Where a cell has two numbers, f32 is first, then
llama.cpp's rounding.

| | prompt/, from 1024 | decode/, below 1024 | decode/, from 1024 |
|---|---|---|---|
| steps that pick llama.cpp's token (f32) | 502 of 513 | 973 of 993 | 206 of 208 |
| worst error within 5 of the top logit | 3.59 / 3.69 | 2.62 / 1.78 | 2.52 / 0.98 |
| probability-weighted mean error | 0.160 / 0.183 | 0.103 / 0.104 | 0.096 / 0.080 |
| worst error anywhere in the 16 | 9.69 / 11.99 | 6.05 / 5.46 | 4.09 / 3.40 |

Far down the 16, a logit can be off by ~10, for example 1.7 against llama.cpp's 11.4, 25
below a top of 27.2. Those tokens carry no probability, and the tail swings with small
differences in the state. The first long run looked alarming for that reason: a mean of 2.2
for the worst of the 16. The decode dump settled it. The error has the same size before and
after position 1024, and on the prompt dump the prefill and token-at-a-time paths give the
same errors (prompt fed one token at a time: the same buckets to within noise). So these are
Q4 and rounding differences in the tail, not a long-context bug.

Every disagreement is at a near tie. In f32 the largest llama.cpp margin at a disagreement
was 0.51; with llama.cpp's rounding it was 0.61. rifosh's top logit itself is off by up to
~2.5 at some steps. The test treats a margin below 1.0 as a tie.

## Free running, and the f32 question

rifosh's own greedy tokens (argmax on the device, no logits read back) follow llama.cpp's
except at near ties. At a tie that goes the other way the test continues with llama.cpp's
token, because the decode dump's very first step is a tie at a margin of 0.047. Free
running gives exactly the teacher-forced f32 counts (502 and 1179), so the argmax path and
the logits path agree.

That answers the open question from the [whole-model entry](2026-12-04-whole-model.md#does-it-match-llamacpp).
Over 1714 steps, f32 changes no token where llama.cpp's choice is clear. It differs at 22 +
11 near ties, and llama.cpp's rounding differs at 23 + 11. Rounding brings no measurable
fidelity, so f32 stays the default.

## Can it see a long-context bug?

These are mutations of the window layers' attention (`.window` in rf_forward.c), on the
decode dump:

| Mutation | Tokens (f32) | weighted mean past 1024 / below, f32 | rounded |
|---|---|---|---|
| none | 1179 / 1201 | 0.096 / 0.103 = 0.93 | 0.77 |
| the oldest 8 of 1024 keys dropped | 1179 | 0.133 / 0.103 = 1.29 | 1.44 |
| 64 dropped | 1179 | 1.41 | 1.45 |
| 256 dropped | 1177 | 1.25 | |

Dropping a quarter of the window changes two tokens in 1200. Logits that matter move little,
because the window layers barely attend to their oldest keys. The ratio of the error past
1024 to the error before it is the sharp signal. The run is deterministic, so the test
bounds it at 1.15, and that catches all three mutations. A prefill ring too small for the
batch (1536 rows for 1584 tokens) is refused by the attention kernel ("invalid argument"),
so the test fails loudly there too.

The bounds:
- no disagreement at a margin of 1.0 or more;
- the worst error within 5 of the top below 7, and the probability-weighted mean below 0.4
  (about twice the worst measured);
- on the decode dump, the weighted mean past 1024 below 1.15 times the mean before it.

The prompt dump has no steps below 1024, so it gets only the absolute bounds. An 8-key
mutation moves it from 0.160 to 0.159, which is too little to see.

## Cost

`test_forward_long` takes ~2 minutes in release: 6 tests, 4 x 1714 teacher-forced steps
with logits read back, plus 2 x 1714 free-running ones. It is labelled `slow` and is
built only without sanitizers: under asan it took 136 s more and would check nothing new.
The gate's release run includes it (release tests 48 → 163 s).
`tools/check.sh` defaults `RIFOSH_GOLDEN_LONG_DIR` to `~/models/inkling2/golden/long`.
