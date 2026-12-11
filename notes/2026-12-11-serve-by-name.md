# 2026-12-11: serve by name, with defaults for a coding agent

Asked: launching the server for agentic coding should need only the model. Before, it took
the model's path, the drafter's path (in another folder here: Inkling under `~/.lmstudio`,
its DSpark under `~/models`), and `--context` (default 16384, short for an agent).

Decided with the user:

- **A models file** names each model with its settings: `~/.config/rifosh/models.conf`, or
  `$XDG_CONFIG_HOME/rifosh/models.conf`, or `$RIFOSH_CONFIG`. Not a drafter found beside the
  model: here the files are in different folders.
- **The coding settings are `serve`'s own defaults**, not a profile: a context of 131072
  tokens and 2 slots (the agent and one subagent), where it was 16384 and 4.

## What it is

```ini
[qwen4]
model = ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf
draft = ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-DFlash2-BF16.gguf
```

- `rifosh serve qwen4`. A model argument with a `/`, or one ending in `.gguf`, is a path as
  before, and the file is not read for it.
- A setting is a flag of `serve` without its dashes. They go through the same function as
  the flags (`serve_flag` in `main.c`), so they cannot drift apart. The flags on the command
  line come after the file's settings and win. `--no-draft` is new, to leave out the file's
  drafter.
- `~/` is `$HOME`. A relative path is relative to the models file's folder.
- The name is the model's id in the API (`/v1/models`, a reply's `model`), unless `alias` or
  `--alias` says another. Before, the id was the file's name, `Qwen4-35B-A3B-Q4_K_M`.
- `rifosh models` lists the names, their settings with the paths made whole, and `(missing)`
  beside a file that cannot be read.
- Errors say where: `models.conf, line 3: fast = yes is not a setting of serve`. A name that
  is not in the file lists the names that are.
- The parser is `rf_config` (core: text in, sections of key = value out, no model in it).
  - It refuses: a setting before any section, a name or a key twice, an empty value, and
    characters outside the name set or the key set.
  - Values run to the end of the line, `#` included: a path may hold one.
- The user's `~/.config/rifosh/models.conf` was written with `qwen4` (with DFlash2) and
  `inkling` (with DSpark).

## Measured

Memory: release, 2026-12-11. The command was `rifosh serve MODEL --draft FILE --context
131072 --slots N`, and the figure is VRAM+GTT used by `rocm-smi --showmeminfo vram gtt`
once `/health` answered, less what was used before. Script:
`/tmp/claude-1000/s/414972628756/scratchpad/mem.sh` (a session's scratchpad).

| | 1 slot MiB | 2 slots MiB | a slot MiB |
|---|---|---|---|
| Qwen4 + DFlash2 | 26593 | 30891 | 4298 |
| Qwen4 + MTP | 26281 | 30329 | 4048 |
| Inkling + DSpark | 23635 | 30089 | 6454 |

So the defaults take about 30 GiB of the 120 GiB GTT with either model. At 65536 tokens an
Inkling slot was 3636 MiB ([phase 4](2026-12-11-phase4-contract.md)); at 131072 it is 6454,
about double, as its global caches are.

Speed on a coding request, through the server at its new defaults. Release, 2026-12-11.
The request was a chat asking for an LRU cache module with pytest tests, `max_tokens` 1024,
seeds 1-3, thinking off (`reasoning_effort` `off` for Qwen4, `none` for Inkling), and the
model's own sampling (temperature 1.0; Qwen4 top_p 0.95, top_k 20). The figure is the
reply's `timings.predicted_per_second`. Script: `codebench.py` in the same scratchpad.

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| Qwen4 + DFlash2 | 92.2 | 94.0 | 102.6 |
| Qwen4 + MTP | 85.0 | 81.5 | 87.0 |
| Qwen4, no drafter | 60.3 | 60.3 | 60.2 |
| Inkling + DSpark | 56.4 | 65.5 | 57.6 |
| Inkling, no drafter | 49.2 | 49.3 | 49.5 |

DFlash2 is the drafter to name for Qwen4 on code. Inkling's DSpark gains less sampled
(+20%) than greedy: 122.2 tok/s with 6.53 tokens kept (bench_engine).

Sampling stays the model's own (`general.sampling.*`). A coding client sends its own
temperature anyway, and nothing here measured a better one for code.

## Tests

- `tests/test_config.c`:
  - A file with comments, `\r\n` and blanks.
  - Each refusal, with its message and line.
  - No memory at each of the three allocations (`--wrap=malloc,calloc`).
  - `RF_PROPERTY(models_written_out_read_back, 300)`: random models written out with random
    blanks, comments and line ends read back the same.
- `fuzz/fuzz_config.c` and its corpus, 7 seeds. On any bytes, what is accepted keeps
  rf_config.h's rules, and what is refused says a line.
- `test_server_toy.py`'s `test_named_models` (the failures group):
  - A name brings its model, drafter, context and slots.
  - Flags win, and `--no-draft` drops the drafter.
  - Without settings there are 2 slots, and the context is 131072, which the toy, at most
    65536, refuses.
  - The name is the id, and an alias wins over it.
  - The output of `rifosh models`, `(missing)` included.
  - Refusals: an unknown name, a wrong flag, a wrong setting with its line, a section
    without a model, a broken line, no models file, a name's missing model file.
  - A `.gguf` is a path.
- `rifosh serve qwen4` from the user's file: `/v1/models` says `qwen4`, n_ctx 131072,
  drafter on. A reply came back at 119.8 tok/s (12 tokens).

The gate found three faults in the parser's first version:

- ASan's pointer-pair check flagged `nl - text` after a `memchr`. Lines and the `=` are now
  found by index (`strcspn`).
- UBSan flagged `memchr` called on null for an empty input.
- The analyzer could not see that the storing pass finds what the counting pass counted. The
  storing pass now stores only within those counts.

It also found `rf_config_get`, used by the tests alone; they now look a setting up
themselves.

## Open

- Inkling's DSpark keeps few sampled tokens. Whether the `-w2q8` drafter or another
  `--draft-p-min` does better on code was not measured.
- A model whose context is below 131072 refuses the default. It needs `--context`, and its
  error says the range. Capping the default at the model's own limit was not done: both
  models take 1M.
