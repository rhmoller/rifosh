# NemoChonk's MTP drafter (2026-12-18)

NemoChonk Nano was trained with a multi-token-prediction head: one more block (layer 40 in
the GGUF's numbering, MQA and a latent MoE like the model's) that takes the model's final
hidden state and the next token's embedding and predicts the token after it. No published
GGUF has it: Mistral's safetensors do, and llama.cpp's converter writes it with `--mtp`.
rifosh now loads it beside the model and drafts with it: decode 33.6 tok/s plain, 42.6-52.2
with the drafter, the same text.

## The file

The head is 2081 tensors (`mtp.*`), 1.75 GiB in BF16, spread over three of the four 50 GB
shards of `mistralai/NemoChonk-Nano-95B-A7B-Preview`. Downloading the shards for it would
have been 190 GB; instead:

1. Each shard's safetensors header by an HTTP range request (8 bytes of length, then the
   JSON), and from them the byte ranges of every `mtp.*` tensor, and of `tok_embeddings` and
   `output` (the converter wants them; ~3 GiB).
2. The ranges fetched with `curl -r`, ranges closer than 4 MiB merged into one request: 1791
   MiB for the head (six requests), 3 GiB for the two shared tensors. Written as two small
   safetensors files, named as a two-shard checkpoint, beside the repo's `params.json` and
   `tekken.json`.
3. llama.cpp's converter (build 80ca635e1), in a venv with torch (CPU), `mistral_common` and
   its own `gguf-py`:
   `python convert_hf_to_gguf.py DIR --mistral-format --mtp --outtype q8_0 --outfile mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`.
   29 tensors, 3.3 GB: the head's block 40 and its `nextn` tensors, plus `token_embd` and
   `output`, which are byte for byte the model's (checked: the MXFP4_MOE file has them
   Q8_0 too). Its block 40 has the model's MoE blocks' types, but for `indexer.proj`, F32
   (the model's is Q8_0).

The loader (`rf_nemochonk_load_drafter`) checks the architecture against the model's (41
blocks, the 41st MQA and MoE, the same eps, expert scale and bias), takes the shared
tensors from the model instead of copying them, and uploads the rest: ~1.6 GB of VRAM
(the file's 3.3 GB less the two shared tensors' 1.7).

## llama.cpp with it

`llama-server -c 8192`, temperature 0, 400 tokens at most, build-hip 80ca635e1:

| Prompt | Plain | `--spec-type draft-mtp` | Accepted |
|---|---|---|---|
| Code | 28.85 tok/s | 31.9 | 188 of 369 |
| Planets | 28.85 | 29.5 | 118 of 276 |

So the head works; llama.cpp gains little from it here (why: not looked into; its pass of 4
tokens may cost it near 4 tokens' time, a guess).

## The drafter in the forward pass

Following llama.cpp's `build_mtp`: e = rms(embedding of the token) · enorm, h = rms(the
model's final hidden state, after `output_norm`) · hnorm; x = eh_proj · [e; h]; then an MQA
layer and a latent MoE layer as the model's, then `shared_head_norm` and the output matrix.
Position p takes token p with the hidden state of position p - 1 (zeros at 0); a second draft
step takes the first draft with the drafter's own hidden state. The block reuses the model's
attention and MoE code (`attention()` and `moe()` with layer 40), with its own KV cache.

- **Rewind.** GDP's convolution and delta states are a ring of RF_BATCH_MAX + 1 slots
  (`struct rf_ring`, out of Qwen4's into `rf_ops.h`, its device side in `prim/ring.h`): a
  pass of up to 8 tokens writes each token's state to its own slot, and taking back the end
  of a pass is moving the slot index (`rf_nemochonk_forward_rewind`). The kernels'
  per-token states are the same bits as before (test_nemochonk_ops checks a ring against
  states kept step by step). ~225 MiB with rewind on.
- **Catch-up.** The drafter keeps the model's hidden states of the tokens it has not taken
  yet (rows from `mpos`), and takes them in the first draft step's pass, with the token it
  drafts from: one pass, not two. A pass that would overflow those rows has it catch up first.
- **The short vocabulary.** The output matrix is 855 MB of Q8_0; reading it every draft step
  would cost ~3.9 ms at 220 GB/s (arithmetic). The drafter picks from the first `draft_vocab` rows (tekken's ids are
  roughly by frequency): the first 32768 ids are 87% of the tokens of code, 80.5% of Python,
  86% of English prose (the tokens of sample texts of each kind, tokenized with tekken,
  2026-12-18), an eighth of the bytes. The pick and its probability come from `rf_top_prob` (out of Qwen4's), the
  probability over the short vocabulary only.
- **Spec.** `rf_nemochonk_spec.c` gives rf_spec what it needs (prompt, draft, batch, keep);
  the engine loads `--draft` and sets the defaults. Defaults: 3 drafts, p_min 0.5, 32768
  rows.

## Tests

- `test_nemochonk_mtp` (the golden test built with NEMOCHONK_MTP) against a dump of
  llama.cpp's drafter (`tools/golden.sh --mtp`, prompt "The capital of France is", 3 draft
  steps): teacher-forced, every op within the model's bounds (ffn_moe_up 1 of 9 above 1e-5,
  worst 1.05e-3; result_norm 1 of 3, 4.9e-4; kqv_out 6 of 9, 2.1e-4; the rest 0), and the
  drafts llama.cpp's (1046, 3339, 1460).
  Free running, our hidden states differ from llama.cpp's by ~3% (guess: its CPU's MXFP4
  products against ours), and its drafter has near ties there (step 1: 1046 and 1044 0.047 apart; step 2: 3339
  and 13125 0.018): we draft 1044 at step 1. So free running, a draft must be llama.cpp's pick
  or within 0.1 of its logit; on llama.cpp's hidden states our logits are within 6.2e-3
  relative, ~0.1 at these logits.
- `test_nemochonk_spec`: 79-87% of drafts kept on a code prompt; a round's tokens caught up
  in the first draft give the drafts of catching up first; the short vocabulary; a snapshot
  takes the drafter back; snapshots without the drafter; arguments.
- The family suite now runs NemoChonk with its drafter: drafted decoding gives plain
  decoding's tokens, greedy and sampled, stopped and gone on, to the end of the context.
- The golden test's batches check that a rewind gives the bits of the shorter pass.

## Measured

`rifosh generate MODEL -f PROMPT -n 256 --context 4096 [--draft mtp-... --draft-n N
--draft-p-min P]`, release, 2026-12-18, nothing else on the GPU; three prompts: the
quicksort docstring (code), "The planets of the solar system, in order from the sun, are"
(prose), and `<s>[INST]Write a short story about a lighthouse keeper who finds a message in a
bottle.[/INST]` (chat). Every drafted run's text was the plain run's, byte for byte.

Plain: 33.60, 33.41, 33.29 tok/s, with the ring on one slot (the launches entry had 33.5 by
its own program; not compared side by side).

tok/s with 32768 rows, by drafts a round (n) and p_min:

| n, p_min | code | prose | chat |
|---|---|---|---|
| 2, 0 | 48.2 | 45.5 | 40.4 |
| 2, 0.3 | 49.4 | 46.9 | 42.6 |
| 2, 0.5 | 50.2 | 48.4 | 42.8 |
| 2, 0.7 | 50.7 | 46.5 | 41.7 |
| 3, 0 | 47.6 | 45.9 | 37.4 |
| 3, 0.3 | 49.2 | 48.2 | 41.3 |
| **3, 0.5** | **52.2** | **49.5** | **42.6** |
| 3, 0.7 | 51.3 | 48.2 | 42.1 |
| 4, 0 | 45.0 | 41.9 | 34.9 |
| 4, 0.3 | 48.2 | 45.4 | 40.6 |
| 4, 0.5 | 51.6 | 48.1 | 43.1 |
| 4, 0.7 | 52.2 | 47.9 | 42.8 |
| 5, 0 | 41.9 | 38.6 | 31.2 |
| 5, 0.3 | 45.6 | 43.4 | 38.6 |
| 5, 0.5 | 50.5 | 47.7 | 42.4 |
| 5, 0.7 | 52.3 | 47.7 | 42.7 |

At 3 and 0.5: code 146 of 231 drafts kept, 2.34 tokens a pass of the model; prose 137 of
233, 2.16; chat 99 of 183, 1.63, and 24 of 156 rounds without a draft.

By the drafter's vocabulary (`RF_NEMOCHONK_SPEC_VOCAB` rebuilt for each), at 3 and 0.5, tok/s
and drafts kept:

| Rows | code | prose | chat |
|---|---|---|---|
| 8192 | 46.3, 49% | 44.9, 49% | 39.9, 45% |
| 16384 | 50.4, 58% | 47.4, 52% | 40.9, 49% |
| **32768** | **52.1, 63%** | **49.6, 59%** | **42.6, 54%** |
| 65536 | 54.0, 71% | 48.3, 58% | 41.8, 56% |
| 131072 | 56.0, 80% | 47.2, 60% | 40.0, 56% |
| 262144 (all) | 51.1, 80% | 45.4, 64% | 37.8, 58% |

(32768 run twice, in both sweeps: 52.2 and 52.1, 49.5 and 49.6, 42.6 and 42.6.) Code wants
more rows (guess: its identifiers' tokens sit past 32768), prose and chat fewer; 32768 is the best on two
of three and the default. The whole vocabulary keeps the most drafts and is slower than half
of it on every prompt: its 855 MB a step is ~3.9 ms at 220 GB/s (arithmetic). On code against
131072 rows: 19.56 - 17.85 ms a token at ~2.7 tokens a pass of the model, ~4.6 ms more a
round, about the other half's 427 MB read ~2.5 times (arithmetic).

## Dead ends and surprises

- The free-running golden comparison cannot ask for llama.cpp's exact drafts: the drafter's
  near ties on the dump's prompt flip with the ~3% our MXFP4 hidden states differ by. The
  test asks for a pick within 0.1 of llama.cpp's best logit, and compares no further once
  the drafts part.

- A snapshot's save had the drafter catch up first, also when there was none: the server
  without `--draft` crashed on its first chat. The family suite runs with the drafter now, so
  only the server test (plain) saw it; `test_nemochonk_spec` now keeps snapshots without the
  drafter too.

## Open

- A round (the model's pass of up to 4 tokens, and up to 3 draft steps) takes ~38-45 ms for
  1.6-2.3 tokens (ms a token times tokens a pass, at 3 and 0.5: code 44.8, prose 43.6, chat
  38.3), where a plain token takes 29.8. A batch of 4 touches up to 40 experts a MoE layer,
  where one token touches 10; how the round's time splits between the batch and the
  drafter is not profiled.
- Context tokens added to the short vocabulary (the first 32768 ids plus the prompt's
  tokens: 96.9% of code, 94.4% of Python, 93.4% of prose). **Not tried.**
- Sampled requests over the server, and an agent's requests: not measured yet.
