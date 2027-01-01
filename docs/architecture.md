# How rifosh works

rifosh runs large language models on one machine, a Strix Halo box, and tries to make every
token come out as fast as its memory bus allows. This page explains the ideas an inference
engine is built on, and then how rifosh's code is laid out around them. The numbers are
rifosh's own, measured on that machine; each one links to the note it comes from.

- **Part 1, the theory:** [one token at a time](#1-a-model-makes-one-token-at-a-time) ·
  [decode is a memory problem](#2-decode-is-a-memory-problem) ·
  [where a token's time goes](#3-where-a-tokens-time-goes) ·
  [three regimes](#4-three-regimes-three-kernel-paths) ·
  [mixture of experts](#5-mixture-of-experts) ·
  [attention, caches and state](#6-attention-caches-and-state) ·
  [speculative decoding](#7-speculative-decoding) · [exactness](#8-exactness)
- **Part 2, the code:** [the layers](#9-the-layers) ·
  [a request, start to finish](#10-a-request-start-to-finish) ·
  [the engine contract](#11-the-engine-contract) · [the four models](#12-the-four-models) ·
  [the kernels](#13-the-kernels) · [where things are](#14-where-things-are) ·
  [how a change is checked](#15-how-a-change-is-checked)

---

# Part 1: the theory

## 1. A model makes one token at a time

A language model is a function from the tokens so far to a score for every possible next token
(the logits). Text comes out by calling it again and again: pick a token, append it, run the
model once more.

```mermaid
flowchart LR
    P["prompt<br/>'Write a parser in C'"] --> T["tokenizer<br/>text → token ids"]
    T --> PF["PREFILL<br/>one pass over all<br/>prompt tokens at once"]
    PF --> L["logits<br/>a score per token<br/>of the vocabulary"]
    L --> S["sampler<br/>argmax, or<br/>temperature + top-k/top-p"]
    S --> N["next token"]
    N --> D["DECODE<br/>one pass for<br/>one new token"]
    D --> L
    N --> O["detokenize<br/>→ streamed text"]
    PF -.->|"leaves behind"| C[("cache:<br/>keys, values,<br/>recurrent state")]
    C -.->|"read and extended"| D
```

Two phases matter, and they behave nothing alike:

- **Prefill** reads the prompt, thousands of tokens in one go. It is a large matrix product,
  and the arithmetic units are what limit it.
- **Decode** makes the reply, one token a pass. Every pass must read every weight the token
  needs, to do very little arithmetic with each. The memory bus is what limits it.

A pass does not start from scratch: what each layer worked out for earlier tokens is kept in a
**cache** (attention's keys and values, a recurrent layer's state), so a new token only
computes its own part.

## 2. Decode is a memory problem

The **roofline** says which limit applies. A kernel's *arithmetic intensity* is the work it
does per byte it reads. Below the machine's balance point, the bus cannot feed the arithmetic
units fast enough; above it, the units are the limit.

![Roofline of Strix Halo](img/roofline.svg)

On this machine the bus delivers ~240 GB/s
([LEARNINGS 3.1](../notes/LEARNINGS.md#31-measured-gpu-read-bandwidth)) and the matrix units
~47-50 TFLOP/s ([inference fundamentals](../notes/2026-12-11-inference-fundamentals.md)), so
the balance point is ~208 FLOPs a byte. A decode step with 4.5-bit weights does about 3.6. It
is a long way into memory-bound territory, which leads to the one formula that rules decode:

> **tokens per second ≤ memory bandwidth ÷ bytes read per token**

Everything that makes decode faster either reads fewer bytes (smaller numbers, fewer
weights, less cache), reads them at closer to the bus's speed, or gets more than one token out
of each read.

## 3. Where a token's time goes

For Inkling 2 Mini, the bytes a token reads add up to a ceiling of ~70 tokens a second. The
measured token takes 19.4 ms instead of 14.25: the gap is what is left to win.

![One Inkling token: bytes read and time taken](img/decode-budget.svg)

Two lessons hide in that picture:

- **The experts are most of the bytes, and most of the time.** Their kernel is already near
  the bus, so the gains left are elsewhere.
- **Launches cost time of their own.** 464 kernels a token, with a few microseconds of idle
  GPU between each, add up to 1.3 ms. That is why rifosh **fuses** kernels: one launch for a
  layer visit's whole expert block: router, gate and up, down and the weighted sum.

## 4. Three regimes, three kernel paths

How many tokens a pass carries decides which limit applies, and rifosh has a kernel path for
each ([`src/rf_linear.h`](../src/rf_linear.h) picks one for a weight's type and the pass's size).

| Regime | Tokens a pass | What limits it | rifosh's path |
|---|---|---|---|
| **Decode** | 1 | the bus: every weight read for one token | matrix-vector kernels that read quantized blocks (GGUF or EXL3 trellis) straight from memory and unpack them in registers |
| **Verify a draft** | 2-16 (`RF_BATCH_MAX` / `RF_SPEC_BATCH_MAX`) | still the bus: the weights are read once for all the tokens | batched matvec kernels (MoE, up to 8 tokens) or barrier-free 1-tile WMMA16 (`gemm_dense.hip` / `exl3.hip`, up to 16 tokens) |
| **Prefill** | up to 2048 a pass (1536 for NemoChonk, 512 for Muse) | the arithmetic units | `rf_linear_f16` / `rf_gemm_nvfp4_segments` / `rf_exl3_linear_segments` / `rf_exl3_moe_gemm_dual`: inputs as f16, weights unpacked into the matrix instructions' (WMMA) tiles |

The middle row is the one speculative decoding lives on (section 7): 8–16 tokens cost little
more than one, because the weights dominate and are read once.

## 5. Mixture of experts (and dense models)

Three of rifosh's four models are **mixture-of-experts** models; the fourth, Muse Glimmer 1.5
30B, is a **dense** model (NVFP4 GGUF or 3.5bpw EXL3) that leans on wide 16-token WMMA16
speculative verification to amortize its ~15–18 GB per-token weight read. In an MoE model, each
layer has many small
feed-forward networks (experts), and a router sends each token to a few of them. Most of the
model's weights are experts, but a token reads only the ones it was sent to.

```mermaid
flowchart LR
    X["token's hidden state"] --> R{"router<br/>a score per expert"}
    R -->|"top 8 or 10"| E1["expert 17"]
    R -->|"top 8 or 10"| E2["expert 42"]
    R -->|"top 8 or 10"| E3["… 6 or 8 more"]
    R -.->|"the other 120, 248 or 502:<br/>not read at all"| Z["unused experts"]
    X --> SH["shared expert<br/>(Qwen4, NemoChonk)"]
    E1 & E2 & E3 --> W(("weighted<br/>sum"))
    SH --> W
    W --> Y["layer output"]
```

| | Inkling 2 Mini | Qwen4 35B-A3B | NemoChonk Nano 95B-A7B |
|---|---|---|---|
| Experts a layer | 128, 8 used | 256, 8 used, plus a shared one | 512 in a 768-wide latent, 10 used, plus a shared one (28 of 40 layers) |
| Share of weights in experts | ~94% | most of 35B; ~3B used a token | 44.6 of 49.7 GiB (~90%); ~6B used a token |

In decode this is what makes a 35B or 95B model fast: a token reads only a few billion weights'
worth. In prefill the trick is the reverse. Many tokens of a batch pick the same experts, so
rifosh sorts the picks by expert and reads each expert's weights once for all the tokens that
chose it.

## 6. Attention, caches and state

Attention lets each token look back at earlier ones. Each earlier token leaves a **key** and a
**value** in the cache; a new token's **query** scores every key and takes the weighted sum of
the values. The cache grows with the context, and at long context reading it costs more than
the weights do.

The models cut that cost in different ways:

| Technique | What it saves | Where |
|---|---|---|
| **Grouped- / multi-query attention** | several query heads share one key/value head: fewer bytes cached | Inkling 3 to 1, Qwen4 8 to 1, NemoChonk 16 to 1 (MQA), Muse 16 to 1 (32Q/2KV GQA) |
| **Sliding window** | most layers look back only 1024 or 2048 tokens | Inkling: 20 of 24 layers (1024); Muse: 39 of 52 layers (2048) |
| **Linear recurrence** | no cache at all: a fixed per-head state (128×128 or 128×64), updated each token | Qwen4: 30 of 40 layers (Gated DeltaNet); NemoChonk: 32 of 40 layers (GDP) |
| **Sparse attention** | an indexer picks the top 2048 keys (or 512 blocks of 4) past position 2048 | Qwen4's 10 attention layers (QSA); NemoChonk's 8 MQA layers and MTP head (DSA) |
| **Two tiers** (opt-in) | a 2-bit copy of the keys picks which full keys to read | Inkling's global layers, past ~32K |

Two kernel ideas recur:

- **Split keys** in decode: one query against 100K keys would keep one workgroup busy and the
  rest of the GPU idle, so the keys are split across many workgroups, each with a partial
  softmax, combined at the end.
- **Flash attention** in prefill: the N×N score matrix is never written out; tiles of keys and
  values pass through on-chip memory with a running softmax.

A recurrent state cannot be cut back to an earlier position the way a key/value cache can be
truncated. So rifosh keeps **snapshots** of a sequence at the places a chat goes back to: where
the system prompt and tools end, and where the model's reply begins (section 10).

## 7. Speculative decoding

Decode is bound by reading the weights, and a pass over 8 tokens reads them once. So a small,
cheap **drafter** guesses the next few tokens, and the big model checks them all in one pass.
It keeps the guesses up to the first one it disagrees with, and its own pick at that place
comes free.

![Speculative decoding on a timeline](img/speculative.svg)

```mermaid
flowchart TD
    A["last committed token"] --> B{"ask the drafter?<br/>(it is skipped for a while<br/>after rounds it got nothing right)"}
    B -->|yes| C["drafter proposes up to n tokens,<br/>stopping at one it is less<br/>than p_min sure of"]
    B -->|no| E
    C --> E["the model runs the token<br/>and the drafts in one pass"]
    E --> F["verify each draft: exact match<br/>(greedy) or lossless rejection<br/>sampling (rf_sample_verify)"]
    F --> G["add the model's pick (or residual<br/>draw) after the last kept draft: ≥ 1 token"]
    G --> H["take the rejected drafts back:<br/>the model and drafter stand<br/>after the last kept token"]
    H --> A
```

The output preserves the target distribution exactly (bit-identical to plain decoding when
greedy, and exact marginal distribution under lossless rejection sampling for DFlash-2 and MTP,
[`notes/2026-12-22-rejection-sampling.md`](../notes/2026-12-22-rejection-sampling.md)): the
drafter only changes how many tokens come out of a pass. The loop is written once
([`src/rf_spec.c`](../src/rf_spec.c)) over what it needs of a model, and each model brings its
drafters:

| Model | Drafter | How it drafts |
|---|---|---|
| Inkling 2 Mini | DSpark (368M, separate file) | a block of up to 7 drafts at once, reading the model's hidden states |
| Qwen4 | MTP head (one more layer) | one draft a step, 3 a round by default (`p_min = 0.50`) |
| Qwen4 | DFlash2 (5 layers, separate file) | a block of 7 drafts in one pass, with a candidate selector |
| NemoChonk | MTP head (one more layer, separate file) | one draft a step, 4 a round by default (`p_min = 0.30`), over the first 32768 output rows plus up to 8192 context tokens |
| Muse Glimmer 1.5 | DFlash-2 (5 layers, NVFP4, separate file) | a block of 15 drafts in one pass, with deferred feature injection and a pruned 40K output head |
| Any family | Suffix lookup (`rf_lookup.c`, `--draft lookup`) | zero-VRAM 65K-window 3-gram hash-chain lookup, running standalone or automatically ahead of neural drafters |

How much a drafter wins depends on the text. Code is predictable and drafts well. Prose and
a model's thinking do not, and sampling at temperature 1 makes guessing harder still. On a
coding agent's real requests the MTP head beats DFlash2, although DFlash2 wins on greedy code
prompts ([notes](../notes/2026-12-12-qwen4-drafters.md)).

## 8. Exactness

A fast engine that gives other tokens is not useful, so rifosh holds itself to llama.cpp's
output:

- **Golden dumps.** llama.cpp writes every named intermediate of a pass (per layer: Q, K, V,
  attention output, router picks, expert output, the residual stream, logits) to files. Tests
  run the same tokens through rifosh and compare tensor by tensor.
- **Teacher forcing.** Long comparisons feed both engines the same tokens, so one flipped
  token does not derail everything after it, and measure how far the distributions drift (KL
  divergence).
- **Order of arithmetic.** Floating-point addition is not associative; a different summation
  order can flip a near-tie in a router or a logit. Where it matters, rifosh sums in the order
  llama.cpp does, or with compensated float sums that are as exact as doubles.

---

# Part 2: the code

Host code is C23, GPU kernels are HIP, and there are no dependencies beyond ROCm. Every file in
`src/` belongs to one module, and which module may include which is checked by a tool
([`tools/layers.py`](../tools/layers.py)), so the structure below is not a wish: the build
fails if it breaks.

## 9. The layers

```mermaid
flowchart TD
    subgraph APP["app: the command line"]
        main["main.c<br/>generate · serve · models · tokenize"]
        fam["rf_families.c<br/>the list of model families"]
    end
    subgraph SRV["server"]
        server["rf_server*.c<br/>OpenAI + Anthropic APIs, /v1/metrics<br/>slots, snapshots, NVMe KV cache"]
    end
    subgraph ENG["engine: model-agnostic"]
        engine["rf_engine.c<br/>open · prefill · step · speculate<br/>sequences · snapshots"]
    end
    subgraph CHAT["chat"]
        chat["rf_chat*.c<br/>request → prompt text,<br/>tokens → reasoning / text / tool calls"]
    end
    subgraph JOIN["one file per model joins it to the engine"]
        ei["rf_engine_inkling.c"]
        eq["rf_engine_qwen4.c"]
        en["rf_engine_nemochonk.c"]
        em["rf_engine_muse.c"]
    end
    subgraph MODELS["models: know nothing of each other"]
        ink["rf_inkling_*<br/>load · forward · DSpark · vision"]
        qw["rf_qwen4_*<br/>load · forward · state · MTP · DFlash2 · vision"]
        nm["rf_nemochonk_*<br/>load · forward · MTP · vision"]
        mu["rf_muse_*<br/>load · forward · state · DFlash2 · vision"]
    end
    subgraph KER["GPU kernels (HIP)"]
        ki["kernels/inkling_*"]
        kq["kernels/qwen4_*"]
        kn["kernels/nemochonk_*"]
        km["kernels/muse_*"]
        ks["kernels/ shared by format or role<br/>gemm · gemm_dense · gemm_f32 · exl3 · exl3_moe<br/>moe_* · dflash · vision_* · ops"]
        kp["kernels/prim/<br/>reductions · norms · quant blocks · WMMA tiles"]
    end
    subgraph CORE["core: no one model's"]
        core["GGUF · safetensors · EXL3 · tokenizer · vocab · sampling · spec/lookup<br/>quant formats · loader · kvcache · image · video · JSON · HTTP · GPU runtime"]
    end

    main --> server
    main --> engine
    main --> fam
    fam --> ei & eq & en & em
    server --> engine
    server --> chat
    engine --> chat
    ei --> engine
    eq --> engine
    en --> engine
    em --> engine
    ei --> ink
    eq --> qw
    en --> nm
    em --> mu
    ki --> ink
    kq --> qw
    kn --> nm
    km --> mu
    ki & kq & kn & km --> ks
    ks --> kp
    ink & qw & nm & mu & engine & server & chat & ks --> core
```

The arrows are "may include". The rules that matter:

- **The models know nothing of each other.** Inkling's, Qwen4's, NemoChonk's and Muse's files
  never include one another.
- **Shared code knows none of them.** The engine, the server and the chat formats reach a
  model only through `rf_engine_<model>.c`, the one file where a model meets them.
- **The command line names the families**, in one list (`rf_families.c`), and nothing else.

So adding a model is a forward pass of its own, one engine file, and one line in the list.
The server, the API, the caches and the speculative loop come with it.

## 10. A request, start to finish

What happens when a coding agent sends a chat request to `rifosh serve`:

```mermaid
sequenceDiagram
    autonumber
    participant C as client (agent)
    participant S as rf_server
    participant Ch as rf_chat
    participant Tk as rf_tokenizer
    participant E as rf_engine
    participant F as model family
    participant G as GPU kernels

    C->>S: POST /v1/chat/completions or /v1/messages<br/>messages, tools, stream
    S->>S: parse HTTP + JSON, pick the model by "model"
    S->>Ch: render the model's chat template
    Ch-->>S: prompt text (system, tools, turns, reply header)
    S->>Tk: tokenize
    Tk-->>S: token ids
    S->>S: find the slot (or NVMe cache) whose<br/>cached tokens share the longest prefix
    S->>E: restore a snapshot, disk checkpoint, or clone<br/>another slot's system prompt and tools
    S->>E: prefill the new tokens in engine-aligned chunks<br/>(answering GETs and sending : prefill progress)
    E->>F: prefill (passes of 512, 1536, or 2048)
    F->>G: matrix-instruction kernels
    loop until a stop token, a stop string or max_tokens
        S->>E: speculate (or step)
        E->>F: draft, then verify in one batch
        F->>G: batched decode kernels
        F-->>E: kept tokens
        E-->>S: tokens
        S->>Ch: tokens → reasoning / content / tool-call deltas
        S-->>C: SSE chunks
    end
    S->>E: snapshot at the reply's start
    S-->>C: final chunk: finish_reason, usage, timings
```

The step to notice is the cache lookup. An agent sends the whole conversation every turn,
tens of thousands of tokens. rifosh keeps a few conversations (**slots**), each with its tokens
and snapshots. A new turn usually shares all but its last few hundred tokens with a slot, so
only those are prefilled. In a botface session, a turn of 29,033 tokens prefilled its 1,366
new ones and showed its first token after 1.1 s; the whole prompt would have taken ~20 s.

## 11. The engine contract

Everything model-specific sits behind one struct,
[`struct rf_engine_model`](../src/rf_engine_model.h). The engine, the server and the command
line call through it and never see the model.

| Member | What a family gives |
|---|---|
| `architecture` | the GGUF `general.architecture` (or EXL3 safetensors `config.json` model type) it runs: the engine picks the family by the file |
| `n_draft`, `p_min`, `n_draft_max`, `prefill_step` | its drafter's best measured defaults and engine-aligned prefill step |
| `open`, `close` | load the model, drafter and tokenizer; set up the forward pass |
| `position`, `reset` | where the next token goes; back to the start |
| `prefill`, `step` | many tokens, or one: logits or the argmax out |
| `spec` | the model and drafter as the shared speculative loop needs them |
| `use`, `save`, `restore`, `saved`, `clone` | optional: several sequences and their snapshots |
| `save_state`, `load_state` | optional: chunked serialization to/from NVMe (`rf_kvcache`) |
| `encode_image`, `encode_video_pair`, `prefill_chunks` | optional: stepped vision/video encoding and multimodal chunked prefill |

A **toy family** in `tests/toy/` implements the same struct on the CPU, so the engine and the
server are tested without a model or a GPU.

## 12. The four models

All four run stock GGUF files (NemoChonk also supports hybrid `MXFP4` + `Q4_K`/`Q6_K` dense
requants, and Inkling, Qwen4, and Muse also load ExLlamaV3 safetensors checkpoints directly
using existing GGUF drafters and vision encoders), each with a dedicated forward pass and
vision encoder.

**Inkling 2 Mini** ([LEARNINGS 2](../notes/LEARNINGS.md#2-the-model-exactly)): 24 physical
layers, the middle 12 run three times, so a token makes 48 layer visits.

```mermaid
flowchart LR
    emb["embedding<br/>+ norm"] --> pre["prelude<br/>layers 0-5"]
    pre --> c1["core, pass 1<br/>layers 6-17"]
    pre --> c2["core, pass 2<br/>layers 6-17"]
    pre --> c3["core, pass 3<br/>layers 6-17"]
    c1 -.->|"messages through<br/>loop controllers"| c2
    c2 -.->|"messages"| c3
    c3 --> coda["coda<br/>layers 18-23"]
    coda --> out["depth mix · norm<br/>output head · soft-cap"]
```

Each visit has its own cache. Every 6th layer attends globally; the rest look back 1024
tokens. Each core pass starts again from the prelude's output, steered by what the previous
pass sends through small learned gates.

**Qwen4 35B-A3B** ([notes](../notes/2026-12-05-qwen4.md)): 40 layers in a repeating pattern of
three linear-recurrence layers and one attention layer, each followed by a mixture of experts.

```mermaid
flowchart LR
    emb["embedding<br/>→ 4 residual streams"] --> ple["n-gram embeddings<br/>(layer 1: 16 hashed lookups<br/>into a 13 GiB table)"]
    ple --> blk
    subgraph blk["× 10"]
        direction LR
        d1["DeltaNet<br/>+ MoE"] --> d2["DeltaNet<br/>+ MoE"] --> d3["DeltaNet<br/>+ MoE"] --> at["sparse attention<br/>+ MoE"]
    end
    blk --> mix["hyper-connection mix<br/>→ output head"]
    mix -.->|"drafters read it"| mtp["MTP head (one more layer)<br/>or DFlash2"]
```

Instead of one residual stream it keeps four (**hyper-connections**), mixed before and after
every block. 30 of its 40 token mixers are Gated DeltaNet, whose state does not grow with the
context; only the 10 attention layers keep keys and values.

**NemoChonk Nano 95B-A7B Preview** ([notes](../notes/2026-12-18-nemochonk-engine.md)): 40
blocks carrying three static **wide residual** streams, mixing 32 Gated DeltaProduct (GDP)
linear-recurrence layers with 8 multi-query attention layers (no position encoding).

```mermaid
flowchart LR
    emb["embedding<br/>→ 3 residual streams"] --> blk
    subgraph blk["40 blocks"]
        direction LR
        m["32 GDP (3 delta updates)<br/>+ 8 MQA (16:1, DSA >2048)"] --> f["4 dense FFN · 28 latent MoE<br/>(512 MXFP4, top 10 + shared)<br/>· 8 mixer-only"]
    end
    blk --> out["stream read · norm<br/>→ output head"]
    out -.->|"drafter reads it"| mtp["MTP head<br/>(block 40: MQA + latent MoE)"]
```

Each MoE block projects the hidden state down into a 768-wide latent space for its 512 MXFP4
routed experts (top 10) alongside a full-width shared expert, both with clamped ReLU²
activations. Only the 8 MQA layers keep a KV cache (1 KV head each, so a 131K slot fits in
~1.5 GiB with the MTP drafter).

**Muse Glimmer 1.5 30B** ([notes](../notes/2026-12-22-muse-glimmer.md),
[EXL3](../notes/2026-12-24-exl3.md)): 52 dense layers (NVFP4 GGUF or 3.5bpw EXL3; hidden 6656,
SwiGLU 19968, 32Q/2KV 16:1 GQA), alternating 3 sliding-window layers (window 2048, interleaved
RoPE) with 1 global NoPE layer, paired with a 5-layer NVFP4 DFlash-2 drafter and a 50-layer
ViT-G/14 sparse-window vision/video encoder.

```mermaid
flowchart LR
    emb["embedding"] --> blk
    subgraph blk["× 13"]
        direction LR
        s1["SWA 2048<br/>+ SwiGLU"] --> s2["SWA 2048<br/>+ SwiGLU"] --> s3["SWA 2048<br/>+ SwiGLU"] --> g["Global NoPE<br/>+ SwiGLU"]
    end
    blk --> out["norm · output head<br/>· scale + softcap"]
    out -.->|"drafter reads 5 layers"| df["DFlash-2 (5L NVFP4)<br/>pruned 40K head · 15 drafts"]
```

Dense 30B plain decode reads ~16 GB a token (~13.8 tok/s at ~225 GB/s), so Muse relies on
1-tile WMMA16 verification (`gemm_dense.hip`) and Split-K 16:1 GQA (`muse_attention.hip`) to
verify up to 16 tokens for nearly the same weight read, reaching 63+ tok/s on code.

## 13. The kernels

`src/kernels/` is organised by who may use what:

| Folder or files | What | Used by |
|---|---|---|
| `prim/` | building blocks inlined into kernels: wave and block reductions, compensated sums, RMS norm, quantized block decoders, WMMA fragment layouts, recurrent state rings | every kernel |
| `ops.hip`, `gemm.hip`, `gemm_dense.hip`, `gemm_f32.hip`, `lm_screen.hip`, `exl3.hip`, `exl3_moe.hip`, `moe_q4_k.hip`, `moe_legacy.hip`, `dflash.hip`, `vision_ops.hip`, `vision_attention.hip` | shared kernels by format or role: dense Q4_K/Q6_K/Q8_0/NVFP4 and EXL3 (all 11 bitrates & 3 codebooks) matvecs and WMMA16/prefill GEMMs, RaBitQ LM-head screening with inline sparse survivors, MoE products (Q4_K, Q8_0, Q5_0, MXFP4, EXL3), DFlash helpers, and ViT vision ops/attention | all models |
| `inkling_*.hip` | attention (decode and flash), loop control, depth mix, two-tier keys, DSpark, fused MoE decode | Inkling |
| `qwen4_*.hip` | DeltaNet (decode & WY-WMMA prefill), sparse attention, hyper-connections, MoE, prefill, DFlash2 | Qwen4 |
| `nemochonk*.hip` | wide residual, GDP (decode & WY-WMMA prefill, `Q3_A`), MQA + WMMA/INT8 DSA, router, clamped ReLU², `ColQ4K`, RaBitQ LM-head/`up_exps` screens, DFlash2 | NemoChonk |
| `muse_ops.hip`, `muse_attention.hip` | QK RMSNorm + RoPE, sigmoid attention gate, post-norm, packed Q4 Global KV + shared-prefix slabs, WMMA Split-K 16:1 GQA, 2×2 video pool | Muse Glimmer |

The C host code reaches kernels only through small launcher functions declared in
`rf_ops.h`, `rf_kernels.h`, `rf_screen.h`, `rf_dense_ops.h`, `rf_exl3_ops.h`, `rf_dflash_ops.h`,
`rf_vision_ops.h`, and each model's `*_ops.h`. A host file never sees HIP device code, and a
kernel never sees host structures.

## 14. Where things are

| Area | Files |
|---|---|
| Command line | `main.c`, `rf_families.c`, `rf_config.c` (the models file) |
| Serving | `rf_server.c`, `rf_server_sched.c` (continuous batching), `rf_server_cache.c` (async NVMe KV + prefix cache), `rf_server_media.c`, `rf_server_endpoints.c`, `rf_server_anthropic.c`, `rf_server_metrics.c`, `rf_kvcache.c`, `rf_http.c`, `rf_json.c` |
| Chat & constraints | `rf_chat.c`, `rf_chat_inkling.c`, `rf_chat_qwen4.c`, `rf_chat_nemochonk.c`, `rf_chat_muse.c`, `rf_chat_constraint*.c` |
| Multimodal I/O | `rf_base64.c`, `rf_sha256.c`, `rf_image.c` (Wuffs + WebP + resize), `rf_video.c` (ffprobe/ffmpeg), `rf_vision_common.c` |
| Engine | `rf_engine.c`, `rf_engine_model.h`, `rf_engine_inkling.c`, `rf_engine_qwen4.c`, `rf_engine_nemochonk.c`, `rf_engine_muse.c` |
| Text | `rf_tokenizer.c` (GGUF and HuggingFace `tokenizer.json` BPE), `rf_vocab.c` (ids back to text) |
| Decoding | `rf_sample.c` (penalties, top-k, top-p, min-p, temperature, rejection sampling, sparse-survivor sampling), `rf_spec.c` (speculative loop & continuous stepper), `rf_lookup.c` (suffix lookup), `rf_dflash_walk.c` |
| Model files | `rf_gguf.c` (GGUF), `rf_safetensors.c` (sharded safetensors), `rf_exl3.c` (EXL3 trellis & ring-trellis CPU reference), `rf_loader.c` (checked loading), `rf_quant.c` (block formats) |
| Inkling | `rf_inkling_model.c`, `rf_inkling_forward.c`, `rf_inkling_draft.c`, `rf_inkling_spec.c`, `rf_inkling_vision.c` |
| Qwen4 | `rf_qwen4.c`, `rf_qwen4_forward.c`, `rf_qwen4_state.c`, `rf_qwen4_spec.c`, `rf_qwen4_dflash*.c`, `rf_qwen4_vision.c` |
| NemoChonk | `rf_nemochonk.c`, `rf_nemochonk_forward.c`, `rf_nemochonk_spec.c`, `rf_nemochonk_vision.c` |
| Muse Glimmer | `rf_muse.c`, `rf_muse_forward.c`, `rf_muse_forward_dflash.c`, `rf_muse_state.c`, `rf_muse_dflash.c`, `rf_muse_spec.c`, `rf_muse_vision.c` |
| GPU plumbing | `rf_gpu.c`, `rf_carver.h` (many buffers from one allocation), `rf_linear.c` |
| Measuring | `bench/` (bandwidth, kernels, engine), `tools/bench.sh`, `tools/alternate.py`, `tools/budget.py` |

## 15. How a change is checked

One script, [`tools/check.sh`](../tools/check.sh), is the gate. It runs before work is
committed, and it decides, not a reviewer's memory.

```mermaid
flowchart LR
    subgraph checks["static checks"]
        f["format"] --> cp["cppcheck"] --> ly["module layers"]
    end
    subgraph builds["seven builds"]
        direction TB
        rel["release<br/>+ exports · launchers"]
        san["ASan · MSan · TSan"]
        oth["gcc · clang-tidy · fuzz"]
    end
    subgraph runs["tests"]
        u["unit and property tests"] --> gp["GPU kernels vs CPU<br/>references, awkward sizes"] --> gd["whole models vs<br/>llama.cpp golden dumps"] --> co["fuzz corpora"]
    end
    checks --> builds --> runs
```

Beside the gate:

- **Fuzzing** for everything that reads bytes from outside: GGUF and safetensors files, HTTP,
  JSON, chat requests, constrained schemas, media headers, the models file, and full server
  requests (`fuzz_serve`).
- **Mutation testing** (`tools/mutate.py`): change the code on purpose and check that some
  test fails.
- **Benchmarks against a baseline** (`tools/bench.sh`, `bench/baseline.json`): a speed claim
  comes with its measurement.
- **A notebook** (`notes/`): each piece of work gets a dated entry with what was measured, how,
  and the dead ends, and what is settled moves to [`LEARNINGS.md`](../notes/LEARNINGS.md).

---

*Further reading:* [inference fundamentals](../notes/2026-12-11-inference-fundamentals.md) goes
deeper into the GPU side (waves, memory hierarchy, coalescing, numerics), with pointers into
the kernels to study.
