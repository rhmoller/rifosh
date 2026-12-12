# Qwen4: which drafter, on a coding agent's requests (2026-12-12)

Why: botface sessions on `rifosh serve qwen4` (DFlash2) decoded at 50-75 tok/s, where the
notes promise 92-122. The sessions' logs (`~/.local/state/botface/sessions/`, rifosh's own
`timings` for each reply) say where it goes:

- Turns that are mostly thinking ran at 54-61 tok/s, plain decoding's speed: a 10.9K-token
  thinking turn at 60.6, 1261 tokens at 57.4.
- Turns that write code or a tool call's JSON ran at 75-103: an 8692-token file at 80.4.
- Short turns (under 100 tokens, most of an agent's tool calls) ran at 42-50.
- Botface sends no sampling, so requests use the model's own: temperature 1.0, top_k 20,
  top_p 0.95 (`general.sampling.*`), with thinking on (`reasoning_effort` high, Qwen4's
  default).

The notes' 92-122 tok/s were greedy, or sampled with thinking off, on short prompts. So the
drafters were measured again, on the requests the agent sends.

## The drafters

| Name | File | Where from |
|---|---|---|
| dflash2 | `Qwen4-35B-A3B-DFlash2-BF16.gguf` | RadixArk's safetensors ([dflash2](2026-12-10-dflash2.md)) |
| dflash2-incoai | `Qwen4-35B-A3B-DFlash2-incoai-BF16.gguf` | `incoai/Qwen4-35B-A3B-DFlash2`, RadixArk's fine-tuned "on long-context data" (2026-12-08) |
| dflash2-q6k, -q4k | `dflash2-quant/Qwen4-35B-A3B-DFlash2-q{6,4}_k.gguf` | dflash2 with its layers' matrices Q6_K or Q4_K, the selector's tables Q8_0 |
| dflash2-incoai-q4k | `dflash2-quant/Qwen4-35B-A3B-DFlash2-incoai-q4_k.gguf` | dflash2-incoai the same way |
| mtp-orig | `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` | the MTP head we had (2026-12-04, imatrix) |
| mtp-1204 | `mtp-1204/mtp-Qwen4-35B-A3B-Q4_K_M.gguf` | ggml-org's BF16 sidecar before the update (`d41263c`), quantized as below |
| mtp-1207 | `mtp-1207/mtp-Qwen4-35B-A3B-Q4_K_M.gguf` | ggml-org's BF16 sidecar after it (`a13293c`), quantized as below |

Paths are under `~/models/qwen4-35b-a3b/`.

**The MTP update.** Qwen replaced the MTP weights of `Qwen/Qwen4-35B-A3B` on 2026-12-07
(`e45bb95`, "Update MTP weights (1207)": shards 31-33; the card says "to improve generation
speed; the main model weights remain unchanged"). A second commit of the same name on
2026-12-08 (`c93e56b`) changed only README.md. ggml-org uploaded new sidecars at 18:28 the
same day (BF16 sha256 `1b19d16f…` before, `1897fef7…` after). They publish BF16, Q8_0 and
Q4_0; the Q4_K_M sidecar we had is not among them, in this or any earlier revision.

rifosh's MTP loader wants `token_embd` as Q4_K and `output` as the model's type (Q6_K), so
neither published quantization loads. Each BF16 sidecar was quantized to the types of the old
file, tensor for tensor (llama.cpp `b12821-13-g351214714`, build-hip):

    llama-quantize --tensor-type attn_q=q4_k --tensor-type attn_k=q4_k \
        --tensor-type attn_v=q6_k --tensor-type attn_output=q4_k \
        --tensor-type ffn_down_exps=q6_k --tensor-type ffn_down_shexp=q6_k \
        --tensor-type ffn_gate_exps=q4_k --tensor-type ffn_up_exps=q4_k \
        --tensor-type ffn_gate_shexp=q4_k --tensor-type ffn_up_shexp=q4_k \
        --tensor-type eh_proj=q4_k --tensor-type hc_=bf16 --tensor-type indexer=bf16 \
        --output-tensor-type q6_k --token-embedding-type q4_k \
        mtp-Qwen4-35B-A3B-BF16.gguf mtp-Qwen4-35B-A3B-Q4_K_M.gguf Q4_K_M

ggml-org publishes no imatrix, so these have none. mtp-1204 against mtp-orig says that
costs nothing (below).

**incoai's drafter.** Its `config.json` is RadixArk's byte for byte; the weights differ. There
is no converter here (gufo's `convert_dflash2.py` is not on this machine), so the GGUF was made
from ours: each of its 81 tensors matched to the RadixArk tensor it was made from (equal
values under the cast to its type), then written over with incoai's tensor of that name.
Fed RadixArk's own safetensors, the same script gives our file back byte for byte; every
tensor matched the source of its own name. The script is in this session's scratchpad
(`regguf.py`), not kept.

**dzannotti's Q8_0 DFlash2** (`dzannotti/Qwen4-35B-A3B-DFlash2-GGUF`, RadixArk's weights, all
49 matrices Q8_0) does not load: the drafter's products take F32, BF16, Q4_K and Q6_K
(`multiplies()` in `rf_qwen4_dflash.c`), and Qwen4 has no Q8_0 product. The quantized files
above test the same thing in types rifosh reads. `selector_hidden` has to stay BF16: as Q8_0
the load fails ("tensor selector_hidden.weight is q8_0, which rifosh does not read there").

    llama-quantize --tensor-type selector_predecessor=q8_0 --tensor-type selector_successor=q8_0 \
        --tensor-type selector_hidden=bf16 Qwen4-35B-A3B-DFlash2-BF16.gguf OUT.gguf q4_k   # or q6_k

## On the agent's requests

Eight requests from two botface sessions (lua2wasm and botface2, 2026-12-11 and -12), rebuilt
from the session log (the system text, the messages kept and added, the session's 13 tools):
the rebuilt prompts have the token counts the log has (4044 for the first, for one). Each
was sent to its own `rifosh serve MODEL --alias qwen4 --port 8091 --context 65536 --slots 1
--draft FILE` (release, `e0dd5f1`), streamed, with `max_tokens` 400 and seeds 1 and 2, the
model's own sampling and thinking on. The figure is the reply's
`timings.predicted_per_second`. Every config gave the same text for every request (md5 of
the reasoning, content and tool calls), as sampled drafting should.

Geometric mean over the 16 runs (the arithmetic of tokens over time agrees within 4 tok/s):

| drafter | tok/s | vs none |
|---|---|---|
| none | 57.2 | 1.00 |
| dflash2 | 59.6, 59.8 | 1.04 |
| dflash2-incoai | 63.1 | 1.10 |
| dflash2-q6k | 64.8 | 1.13 |
| dflash2-q4k | 65.2 | 1.14 |
| dflash2-incoai-q4k | 69.3 | 1.21 |
| mtp-orig | 69.4 | 1.21 |
| mtp-1204 | 69.7 | 1.22 |
| mtp-1207 | 77.2, 77.8 | 1.35 |

The two figures are two runs, an hour apart: a request's speed moved +0.3% (dflash2) and
+0.8% (mtp-1207) on average between them, at most 7.7% on one request.

By request (seed 1; context in tokens, then tok/s):

| request | context | out | none | dflash2 | dflash2-q4k | mtp-orig | mtp-1207 |
|---|---|---|---|---|---|---|---|
| a tool call | 4044 | 129 | 57.5 | 53.0 | 56.8 | 72.6 | 94.6 |
| thinking | 9189 | 400 | 57.3 | 64.7 | 71.0 | 70.1 | 74.1 |
| a tool call | 15788 | 94 | 57.7 | 61.4 | 66.9 | 74.2 | 89.1 |
| thinking | 24881 | 400 | 57.1 | 52.6 | 56.6 | 60.0 | 61.6 |
| a file's code | 29033 | 341 | 56.8 | 80.9 | 83.0 | 77.5 | 91.9 |
| thinking | 43306 | 400 | 56.3 | 59.9 | 66.7 | 63.4 | 67.1 |

- DFlash2 loses to plain decoding on short sampled turns (53.0 against 57.5 at 4K): seven
  drafts a round, mostly rejected at temperature 1, cost a block of 8 rows each time.
- MTP drafts at most 3 and gains on every request. The update gained most on short turns
  and code (72.6 -> 94.6, 77.5 -> 91.9), least on long thinking (60.0 -> 61.6).
- Quantizing DFlash2's layers made it ~9% faster here and kept as many drafts (below).
  incoai's weights gained another ~6% sampled.
- mtp-orig and mtp-1204 are the same speed: the imatrix did not matter.

## Greedy, on three prompts

`rifosh generate Qwen4-35B-A3B-Q4_K_M.gguf -f PROMPT -n 300 [--draft FILE]`, release, the
three prompts of [dflash2](2026-12-10-dflash2.md#speed) written again (code: a
recursive-descent parser in C, thinking off; prose: a story, thinking high, so the 300 tokens
are thinking; list: the states and capitals, thinking off). One run each. tok/s, then drafts
kept:

| drafter | code | prose | list |
|---|---|---|---|
| none | 60.9 | 61.1 | 60.7 |
| dflash2 | 114.6 (73.4%) | 73.3 (62.2%) | 78.8 (64.7%) |
| dflash2-incoai | 111.6 (74.1%) | 71.1 (46.5%) | 73.4 (52.4%) |
| dflash2-q6k | 119.5 (72.0%) | 80.1 (60.5%) | 85.1 (62.2%) |
| dflash2-q4k | 116.7 (70.7%) | 82.2 (61.4%) | 86.1 (63.7%) |
| dflash2-incoai-q4k | 111.8 (66.8%) | 78.1 (46.7%) | 79.8 (51.2%) |
| mtp-orig | 87.0 (81.3%) | 69.8 (68.5%) | 78.9 (75.6%) |
| mtp-1207 | 102.9 (84.4%) | 74.8 (59.9%) | 85.9 (73.4%) |

Each prompt gave the same text with every drafter. Tokens a pass on code: mtp-orig 2.58,
mtp-1207 3.40 (of at most 4), dflash2 4.67.

Greedy, DFlash2 still wins on code (by 12-16 tok/s); sampled with thinking, as an agent runs,
the MTP head wins on every request. incoai's weights keep fewer drafts greedy on prose and
lists but more sampled (guess: its fine-tune's data was sampled, or long-context; not known).

## MTP's draft count

The MTP head's defaults, 3 drafts and a cut at 0.5 (`RF_QWEN4_SPEC_N_DRAFT`, `_P_MIN`), were
set with the old head. The new one takes 3.40 tokens a pass of at most 4 on code, so more
drafts might pay. The same eight requests, `serve ... --draft-n N [--draft-p-min P]`:

| drafts, cut | tok/s (geometric mean) | tokens / time |
|---|---|---|
| 3, 0.5 | 77.8 | 74.0 |
| 4, 0.5 | 74.4 | 71.2 |
| 5, 0.5 | 75.7 | 71.5 |
| 3, none | 72.3 | 67.2 |

Greedy (tok/s, drafts kept): 4 drafts 100.0 (75.3%), 72.7, 82.3; 5 drafts 103.9 (76.8%),
69.0, 78.2; against 3 drafts' 102.9, 74.8, 85.9 for code, prose and list. The defaults stay.

Memory, `rifosh serve MODEL --draft FILE` at its defaults (131072 tokens, 2 slots), the rise
in `rocm-smi`'s VRAM and GTT used after the first request: 29.62 GiB with the MTP head, 30.20
with DFlash2 (the README's 30.2); with one slot 25.62, so a slot is 4.0 GiB with the head.

## Decided

- `qwen4`'s drafter in the README's models file is mtp-1207, how to make it beside it.
- The gate's `RIFOSH_QWEN4_MTP` stays the old file: `RIFOSH_QWEN4_MTP_GOLDEN_DIR` was dumped
  from it.

## Open questions and next steps

- How many drafts DFlash2 keeps sampled, by request, is not known: the server logs and
  `timings` give no count. A `draft_n`/`draft_accepted` in `timings` would say.
- DFlash2 with a cut that weighs a wider batch's cost (backlog) might stop it losing on short
  sampled turns. Not tried.
- A sampled `generate` (temperature, seed) would let the bench measure what an agent sees,
  without a server.
- The thinking itself is where most tokens go. A lower temperature for thinking, or less of
  it, was not measured.
