# 2026-12-11: one server, several models

Asked: should a request be able to switch models, loading and unloading on demand? Assessed
first, in plain words:

- **The API's part.** A request names its `model` and `/v1/models` lists them. Loading and
  unloading are not in it. The server never read `model`: a request for Inkling sent to a
  Qwen4 server got Qwen4, without a word.
- **Against swapping.** A model unloaded takes its cached conversations with it. A coding
  agent lives on that reuse: a 100K-token conversation is 55-70 s of prefill again
  (1400-1800 tok/s). A load also stalls the server, which is one thread, for its seconds.
- **For several loaded at once.** Both models fit in memory together, so nothing needs to
  be swapped here. Measured below: 63.4 GiB of the 120 GiB GTT.

Built: one server serves several models, each loaded at its first request and then kept. A
model is unloaded only to make room.

## What it is

- `rifosh serve qwen4 inkling` serves both. `rifosh serve` with no name serves every model
  of the models file. A path works as before, and so does a mix of paths and names.
- **`/v1/models`** lists every model, with `meta.loaded`. `meta.drafter` is the loaded
  engine's, or for a model not loaded yet whether it names one.
- **A request's `model`** is matched against each model's id (the alias, or for a name the
  name) and its file's name without `.gguf`.
  - With no `model`, or a null one, the request goes to the first model.
  - Anything else is a 404 that names what is served:
    `no model "gpt-4" here; the models are qwen4, inkling`.
  - This holds with one model too. A client that sends a fixed `model` it was not given now
    learns that.
- **Loading.** The first model is loaded at the start, and each other at its first request.
  The log says `inkling loaded in 1.9 s: 2 cache slots of 131072 tokens, drafter on`.
  `/health` and the other `GET`s wait during a load, as they wait during a prefill.
- **Eviction.** A model that cannot be opened while others are loaded unloads the one used
  longest ago and tries again, until it opens or nothing else is loaded. Then it is a 503,
  `the model big could not be loaded`.
  - The engine's error does not say whether memory was the cause. So a model that cannot load
    for another reason (a context it refuses, a broken file) also makes the others unload
    first, and they load again at their next request.
  - Missing files are found at the start (`rifosh: c: cannot read ...`), which covers the
    common case.
- **Settings.**
  - Each model keeps its own context, slots and drafter from the models file.
  - A flag on the command line applies to every model. `--draft` and `--alias` name one
    model's files, so with several they are refused: `--draft is one model's: give it in the
    models file`.
  - `host` and `port` in the file are the server's: two models that ask for different ones
    are refused.
  - Two models with one id are refused (`two models are a: give one an alias`).
- **Code.**
  - In `rf_server.c`, a `struct model` holds each model's engine, caches, buffers, sampling
    defaults and ids. The request code reaches it through `s->m`, chosen per POST by
    `choose_model`.
  - `rf_serve_options` takes a list of `rf_serve_model`.
  - The start log is now `rifosh: ready in 2.6 s on http://...`, after one `loaded` line per
    model.

## Measured

Release, 2026-12-11. The command was `rifosh serve qwen4 inkling` (Qwen4 with DFlash2, Inkling
with DSpark, 131072 tokens, 2 slots each). One 8-token chat request was sent to each model in
turn. Memory is VRAM+GTT by `rocm-smi`, less what was used before. "Cold" means the four files
were dropped from the page cache first, with `posix_fadvise(POSIX_FADV_DONTNEED)`. Script:
`/tmp/claude-1000/s/414972628756/scratchpad/several.sh` (a session's scratchpad).

| | cold | warm |
|---|---|---|
| Qwen4 loaded, at the start | 8.7 s | 2.6 s |
| Inkling loaded, at its first request | 6.9 s | 1.9 s |
| That first Inkling request, whole | 7.89 s | 2.25 s |
| Inkling again | 0.19 s | 0.21 s |
| Qwen4 after Inkling | 0.49 s | 0.21 s |
| Inkling after Qwen4 | 0.21 s | 0.20 s |
| GPU memory, Qwen4 alone | 30889 MiB | 30889 MiB |
| GPU memory, both | 64934 MiB | 64931 MiB |

So switching models costs nothing once both are loaded. Their conversations stay cached in
each one's own slots. About 55 GiB of the GTT is left over.

## Tests

- `test_server_toy.py`'s `test_several_models` (the failures group):
  - `/v1/models` lists both, the first loaded.
  - A request for the second loads it, and the first stays loaded.
  - A file's name picks its model, and no `model` goes to the first.
  - `gpt-4` and `5` are 404s with their messages.
  - The log says when each model loads.
- The toy family's new `TOY_OPEN_MAX` makes a toy beyond that many fail to open with "out
  of memory". With 1:
  - The second model unloads the first.
  - Back on the first, its conversation is gone: 0 tokens reused, where the same
    continuation reused some before.
  - A model that cannot load at all (context 100000 on the toy) is a 503 after the others
    made room, and they load again.
  - The log says what made room and why.
- Also tested:
  - A flag is every model's.
  - `--draft` and `--alias` with two models are refused, as are one id twice, a missing
    file, and two ports.
  - `rifosh serve` alone serves the whole file.
- `test_starting`, `test_limits` and `test_named_models` now expect the new log lines and
  `meta.loaded`.

## Open

- A load stalls the server for its seconds: 1.9-8.7 s here. Loading on a thread, with
  `between_tokens`-style answers meanwhile, was not done.
- Eviction cannot tell a lack of memory from another failure. A family could say which,
  through `rf_engine` (a flag beside the error), if this ever matters.
- Nothing measures memory before a load. With three or more large models, the one used
  longest ago is unloaded by trial: a failed open costs its time.
