# NemoChonk Nano: llama.cpp on the box, a golden dump, MXFP4 and Tekken's tokenizer (2026-12-18)

The first piece of work on `mistralai/NemoChonk-Nano-95B-A7B-Preview` (architecture
`nemochonk`), after the plan of [2026-12-17](2026-12-17-nemochonk-nano-plan.md): run it in
llama.cpp to see what it is worth here before building anything (the plan's "Milestone 0"),
then what every later step stands on: a golden dump, the MXFP4 format and the tokenizer.
Branch `nemochonk`.

## The file

`AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF`, `MXFP4_MOE`, two files (31.28 GB and
22.10 GB) in `~/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE/`, both matching
the repo's `.sha256`. Mistral publishes no GGUF; this one is a community conversion. The
repo's other quants: IQ1_S to Q4_K_M (59.05 GB, two files); no MTP drafter in any of them.

What the file holds (gguf-py, llama.cpp `80ca635e1`):

| Tensors | Type | Count | GiB |
|---|---|---|---|
| Routed experts (`ffn_up_exps`, `ffn_down_exps`) | MXFP4 | 56 | 44.62 |
| Matrices: mixers, shared experts, dense FFNs, latent projections, indexer | Q8_0 | 400 | 3.31 |
| `token_embd`, `output` | Q8_0 | 2 | 1.59 |
| Router (`ffn_gate_inp`), norms, convolutions, wide-residual weights | F32 | 518 | 0.17 |
| `hc_*_mix` | F16 | 72 | 0.00 |

49.70 GiB, 40 blocks, no MTP layer (blk.40 is not in it). The plan's numbers hold (49.7 GiB,
53.4 GB). Names and shapes it did not give:

- A GDP mixer: `attn_q` [3072 -> 3072], `attn_k` [3072 -> 9216], `attn_v` [3072 -> 4608],
  `attn_gate` [3072 -> 1536], `attn_output` [1536 -> 3072], `ssm_alpha` [3072 -> 24],
  `ssm_beta` [3072 -> 72], `ssm_conv1d` [4, 16896], `ssm_a`, `ssm_dt.bias`, `ssm_norm` [1536].
- An attention mixer (blk.3): `attn_q` [3072 -> 4096], `attn_k` and `attn_v` [3072 -> 256],
  `attn_output` [4096 -> 3072], no gate; the indexer's `indexer.attn_k` [3072 -> 128],
  `indexer.attn_q_b` [3072 -> 512], `indexer.proj` [3072 -> 4], `indexer.k_norm` (weight and
  bias, 128), `indexer.q_norm` (weight and bias, 3072).
- A MoE block: `ffn_gate_inp` F32 [3072 -> 512], `exp_probs_b.bias` [512],
  `ffn_latent_down` [3072 -> 768], `ffn_up_exps` [768 -> 4096] and `ffn_down_exps`
  [4096 -> 768] over 512 experts, `ffn_routed_norm` [768], `ffn_latent_up` [768 -> 3072],
  `ffn_up_shexp` [3072 -> 4096], `ffn_down_shexp` [4096 -> 3072], `ffn_pre_exp_norm`,
  `hc_moe_read`.
- A dense FFN (blk.0, 1, 38, 39): `ffn_up` [3072 -> 12288], `ffn_down` [12288 -> 3072].
- The first file holds the experts of blk.3 to blk.22, the second blk.23 to blk.37.

## llama.cpp on the box

llama.cpp `80ca635e1` (#35028, the commit that added `nemochonk`), rebuilt 2026-12-18 in
`~/code/3rdparty/llama.cpp` (`build-hip`, `build-vulkan`; the builds of 2026-11-27/29 did
not know the architecture). Nothing else ran but the screensaver.

    llama-bench -m NemoChonk-...-MXFP4_MOE-00001-of-00002.gguf -ngl 99 -fa on -lm none \
        -p 512,2048 -n 128 -d 0,4096 -r 3

| Backend | pp512 | pp2048 | tg128 | pp2048 @ d4096 | tg128 @ d4096 |
|---|---|---|---|---|---|
| Vulkan (RADV) | 669 | 674 | **34.65** | 652 | 33.98 |
| ROCm (HIP) | 327 | 316 | 26.91 ± 2.66 | 328 | 28.43 |

- Decode on Vulkan is 80% of the plan's 43.1 tok/s bus ceiling (5.57 GB a token). The
  review of the plan guessed 31-32 for rifosh from its other models' 73-75%; llama.cpp
  already does better, so rifosh has to reach ~40 to be worth it on speed alone.
- HIP processes prompts at half Vulkan's rate *(guess: no fast MXFP4 path on gfx1151)*.
- `llama-completion -lm none` (this llama.cpp's `--no-mmap`): "The capital of Denmark is
  Copenhagen. It is the largest city in Denmark and the second largest city in the Nordic
  region. ..." Greedy text is sound.

**The GGUF's chat template is a stub.** 786 characters: system prompt, `[MODEL_SETTINGS]`,
`[INST]`, nothing else. With it llama-server's `--jinja` put the thinking into `content` and
the tools never reached the prompt (11 tokens; the model answered "I have no tools"). With
llama.cpp's own `models/templates/mistralai-NemoChonk.jinja` (`--chat-template-file`, 4958
characters, 102 lines) all is right: thinking in `reasoning_content`, a tool call
`get_weather({"city": "Copenhagen", "unit": "c"})`, and a sound answer after the tool's
result, at 32.6-34.3 tok/s through the server (Vulkan, `-c 32768`, temperature 1.0, top_p
1.0, min_p 0.005). rifosh's chat format will follow that template, not the file's.

## A golden dump

    GOLDEN_BUILD=build/golden-nemochonk RIFOSH_MODEL=<the first file> \
        tools/golden.sh ~/models/nemochonk/golden/cpu-france --filter . --top 8 -n 3

The tool needed no change. 4 steps (the 6-token prompt `1 2599 9056 1398 10188 1460`, then
3 greedy tokens: " Paris", ".", " It"), 20377 tensors, 2.8 GB. llama.cpp loads both files
from the first.

## MXFP4

`RF_MXFP4` (39) in `rf_quant`: 32 weights in 17 bytes, an E8M0 exponent and 16 bytes of E2M1
codes, as ggml's `dequantize_row_mxfp4`: weight i is `kv[q] * 2^(e - 128)`, kv the doubled
E2M1 values. Every weight is exact, subnormal scales (e = 0, 1) included, until e > 252
overflows the largest code. ggml-cpu rounds a dot product's input to Q8_0 for MXFP4 weights,
so `rf_ggml_round_input` does.

Checked as the other formats are, against gguf-py's numpy dequantizer
(`tools/fixtures/make_quant_fixtures.py --mxfp4`, a mode of its own so the Inkling fixtures
are not rewritten): 224 blocks, 176 of them real (two rows of `ffn_up_exps`, the last row of
a `ffn_down_exps`), 8 edge cases (the two subnormal exponents, the first normal one,
e = 127 and 128, e = 252, e = 254 with small codes), 40 random. `test_quant` also checks the
values bit for bit on six exponents, the reference matrix-vector product on the real rows,
and the input rounding.

## Tekken's tokenizer: tekken-num3

The file says `tokenizer.ggml.pre = "tekken-num3"` (gpt2 BPE, 262144 tokens, 1000 control
tokens `<unk>` to `<SPECIAL_999>`). llama.cpp has no hand-written splitter for it: it runs
the regex through std::regex on the collapsed text, as it does GPT-4o's. The regex is
GPT-4o's but for two things:

- no contractions after a word (`it's` is `it` and `'s`);
- `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}` for numbers. The lookahead holds when the
  digits after the match are a multiple of three, so in a run of r digits the first word is
  r % 3 of them (3 when that is 0) and the rest go in threes; `\p{N}{1,2}` never gets a turn.

`RF_PRE_TEKKEN_NUM3` reuses the GPT-4o matcher's letter alternatives with the contractions
off, and its tail (punctuation and whitespace, now `rest_at`, shared).

- `tests/data/tokenizer_nemochonk.bin`: 131 cases from `llama-tokenize`
  (`tools/tokenizer_fixture.py ... nemochonk`): the shared texts, Tekken's control tokens in
  and out of parsing, and two cases of its own (digit runs, contractions). The tool now
  passes `--no-bos`: Tekken asks llama.cpp for a BOS, rifosh's `rf_tokenize` adds none (the
  chat format does); the other models add none either, so their fixtures do not change.
  `test_tokenizer_nemochonk` (`RIFOSH_NEMOCHONK`, the first file): every id the same, and the
  ids decode back to every valid text.
- The fixture tells the regexes apart: with the digits grouped from the left, 18 cases
  fail; with the contractions back, 3.
- Unit tests on the toy vocabulary, in every preset: a toy word "987" (in no toy test's text)
  shows which three digits make a word, for tekken-num3 (`12987` is `12` `987`) and for
  GPT-4o (`98712987` is `987` `129` `87`).
- `test_tokenizer_llama` and `test_tokenizer_qwen4` still pass against this llama.cpp.

## The toolchain moved under us

ROCm went from 7.2.4 to 10.2 on 2026-12-17 at 23:33. The system clang 23 could no longer link
its device libraries, so the `asan` and `tidy` presets built no kernel, and under ROCm's
clang 24 the release build's `kernels.no_scratch` failed on 40 kernels. Nothing in this work
caused either: `tools/kernel_code.sh` gives the same hashes for `main` and this branch, both
built with clang 24. The first gate on this work (`tools/check.sh commit --keep-going`,
757 s) failed those three steps alone. The fix, every build on ROCm's clang, the device code
generated by file, and the Q4_K segments' plans scanned again, is its own entry:
[2026-12-18-clang24.md](2026-12-18-clang24.md).

## Open questions and next steps

- Two files: merge them (`llama-gguf-split --merge`, 50 GB more on disk) or teach `rf_gguf`
  a model in several files. Only the tokenizer test reads the file so far, and the first one
  is enough for it.
- MTP: no published GGUF has the drafter. It has to be exported from Mistral's safetensors
  (llama.cpp's converter, `--mtp`); their size is not checked (the card says MXFP4).
- Next: the GPU kernels for MXFP4 (expert matvecs, then the prefill's matrix instructions),
  then the forward pass against the golden dump.
