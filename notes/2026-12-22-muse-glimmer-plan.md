# Muse Glimmer 1.5 — architecture, Strix Halo experiments and implementation plan (2026-12-22)

Architecture analysis, empirical Strix Halo (`gfx1151`) GPU microbenchmarks, prerequisite
refactorings, and phased implementation plan for running Meta's **Muse Glimmer 1.5**
(`general.architecture = "muse-glimmer"`, 30B dense multimodal LLM + DFlash-2 speculative
drafter + 50-layer ViT-G/14 vision encoder) in rifosh for **agentic coding workloads**.

References inspected:
- Upstream `llama.cpp` checkout at `80ca635e1` (2026-12-17): `src/models/muse-glimmer.cpp`,
  `src/models/dflash.cpp`, `src/models/dflash2.cpp`, `conversion/muse_glimmer.py`,
  `models/templates/muse-glimmer.jinja`, `models/templates/muse-spark.jinja`,
  `common/parsers/muse-glimmer.cpp`, `tools/mtmd/models/muse-glimmer.cpp`,
  `tools/mtmd/mtmd-image.cpp`, `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.c`.
- Muse Glimmer 1.5 release delta (2026-12-18, `llama.cpp` PR #35153): `use_ij_pos_encoding`
  in vision, `xhigh` reasoning effort, updated ATEM / Muse Spark Open template, native
  NVFP4 QAD checkpoints and DFlash-2 drafter.
- Local hardware measurements on this Strix Halo box (2026-12-22, Section 3). Every number
  not directly measured on this machine is marked *(guess)*.

## Verdict

**High-value target for Strix Halo, and architecturally distinct from rifosh's three MoE
families. Reaching competitive coding-agent speed requires three specific kernel regimes
that we have now prototyped and verified on `gfx1151`.**

- **Quantization choice (Section 2.3):** Meta ships **two official QAD/QAT 4-bit checkpoints**
  trained against the BF16 teacher — **`Muse-Glimmer-1.5-30B-NVFP4`** (`-1.3%` avg accuracy
  vs BF16, plus native W4A16 `NVFP4-assistant` DFlash-2 and QAD-trained `1×16` NVFP4 global
  KV) and **`Muse-Glimmer-1.5-30B-INT4`** (`-2.0%` avg accuracy, group-256 = native `Q4_K`,
  distributed as `INT4-Q4_K.gguf` and Unsloth `UD-Q4_K_XL`). On Strix Halo's 240 GB/s bus
  (where we are bandwidth-limited, not 24 GB VRAM-limited), **native `NVFP4` QAD** (with
  optional `Q6_K` on attention/`output` rather than BF16, **15.3–16.4 GB**, ~85–89 ms/round)
  and **Meta `INT4-Q4_K` / `UD-Q4_K_XL`** (**15.3–15.7 GB**, ~81–85 ms/round) sit squarely on
  the quality/speed Pareto frontier — beating PTQ `Q4_K_M` / `IQ4_XS` / `MXFP4` on quality
  while running ~20% faster than `Q5_K_M`.
- **Memory:** ~14.91–16.4 GB weights (`NVFP4` QAD or `INT4-Q4_K` / `UD-Q4_K_XL`) +
  ~1.5–1.9 GB 4-bit DFlash-2 (`NVFP4-assistant` or `Q4_K`) + **1.74 GiB per 128K F16 KV slot**
  (`0.91 GiB` FP8 KV, or **`0.54 GiB` with Meta's native NVFP4 global KV + F16 SWA**) +
  ~3.6 GiB BF16 `mmproj`. Fits comfortably in 116.9 GiB free GTT with 2–4 active coding-agent
  slots plus a pinned shared-prefix base slot.
- **Why dense flips the speed calculus:** Inkling (4.4B active), Qwen4 (3B active), and
  NemoChonk (6B active) are MoE models where batched verification reads additional experts
  as `T` grows. Muse Glimmer is **30B dense**: plain `T=1` decode is bus-capped at ~70 ms/tok
  (~14 tok/s), **but verifying `T=1..16` tokens reads the exact same 14.91 GB of weights
  once**. Speculative decoding (DFlash-2 + suffix lookup) is therefore the primary throughput
  multiplier rather than a secondary bonus.
- **Three bottlenecks proved on `gfx1151` (2026-12-22):**
  1. **Scalar matvec collapses on batched verify** (`T=8` drops to 114–129 GB/s on FFN shapes).
     A **1-tile WMMA16 kernel (`tile_tokens = 16`)** holds **182–195 GB/s flat from `T=1` to
     `T=16`** (`81.0–81.8 ms` for all 52 layers + output head) and is **bit-for-bit
     batch-invariant across `T=1..16`**, preserving `tests/family_suite.h`'s `drafted == plain`
     contract.
  2. **Naive per-token 16:1 GQA attention blows up on coding-agent contexts** (`163.8 ms` at
     128K `T=8`, `328.4 ms` at `T=16`). A **WMMA Shared-KV Split-K 16:1 GQA kernel
     (`ToksPerWave = 1`, 0 bytes scratch)** shares one KV DRAM read across 8 tokens × 16 Q
     heads, cutting 128K `T=8` to **13.44 ms** (12.2× faster) and 32K `T=8` to **3.60 ms**
     (11.3× faster).
  3. **First-class NVFP4 matches `Q4_K` speed while saving ~1.5–2 GB over `Q4_K_M`:** Using a
     branchless FP16 UE4M3 scale decoder (`0/256` mismatches) and joined half-wave WMMA loads,
     `NVFP4` hits **214.1 GB/s** (`T=1` matvec), **185.6 GB/s** (`T=16` WMMA16), and
     **28.5–29.5 TFLOP/s** (`T=512..2048` prefill) with 0 scratch — running Meta's native QAD
     NVFP4 checkpoints at 4.50 bpw across *every* layer including `ffn_down` and `output`.
- **Projected coding-agent throughput *(guess, from measured 52L+out + attention + 5L DFlash-2
  kernel totals)*:**
  - Plain decode (`T=1`): **~13.2–13.9 tok/s** (8K–32K), **~11.9 tok/s** (128K).
  - DFlash-2 (4-bit, pruned 40K draft head = `8.07 ms`): ~95–98 ms/round at 8K–32K, ~108 ms
    at 128K → **~52–84 tok/s** at 5–8 accepted tokens/round *(guess)*.
  - Hybrid `rf_lookup` burst (`T=16`, skipping DFlash-2 on verbatim edits/diffs): ~85–90 ms
    /round → **~135–175 tok/s** *(guess)*.
  - Prefill (`T=512..2048`): 52L linears measured **871 ms (`588 tok/s`, Q4_K)** / **904 ms
    (`567 tok/s`, NVFP4)** → **~480–530 tok/s** end-to-end with attention & norms *(guess)*.

## 1. Model specification (from `llama.cpp` & Glimmer 1.5 delta)

### 1.1 LLM trunk (`general.architecture = "muse-glimmer"`)

52 dense transformer blocks (~29.8B trunk parameters, ~30B total with vision):

- **Dimensions:** `n_embd = 6656` (`26 × 256`), `n_ff = 19968` (`78 × 256`, SwiGLU),
  `n_head = 32`, `n_head_kv = 2` (**16:1 GQA**), `head_dim = 128`, `n_vocab = 202,048`
  (200K BPE + 2,048 specials), `n_ctx_train = 1,048,576`.
- **Embedding norm:** Immediately after `tok_embd` lookup (and before layer 0), apply an
  **unweighted RMSNorm** (`embd_norm`) using `f_norm_rms_eps`.
- **Hybrid 3:1 SWA / Global pattern:**
  - **39 Sliding-Window Attention layers** (`il % 4 != 3`, `n_swa = 2048`): apply **interleaved
    `LLAMA_ROPE_TYPE_NORM`** (adjacent pairs `(2i, 2i+1)`, *not* NeoX) with `rope_freq_base_swa`
    (500,000) to Q and K.
  - **13 Global Attention layers** (`il % 4 == 3`: layers `3, 7, 11, ..., 51`): **NoPE** (no
    RoPE at all).
- **Subtle normalization & scaling invariants (verified in `src/models/muse-glimmer.cpp`):**
  1. **Two distinct RMSNorm epsilons:** Pre-sublayer norms (`attn_norm`, `ffn_norm`, whose
     Gemma-style `weight + 1` offset is already folded at GGUF conversion time) use
     `f_norm_rms_eps`. **Post-sublayer norms (`attn_post_norm`, `ffn_post_norm`) apply *before*
     the residual add using a hardcoded `post_norm_eps = 1e-8f`.**
  2. **QK-Norm:** `attn_q_norm` absorbs `qk_scale_factor` at GGUF conversion time; `attn_k_norm`
     is ones (both per-head `d = 128` RMSNorm with `f_norm_rms_eps`).
  3. **Attention output gate (`attn_gate`):** `6656 -> 4096` projection applied to **`attn_inp`
     (the pre-attention normed residual — identical input to `wq/wk/wv`)**, then
     `sigmoid(gate) * attn_out` elementwise before `wo` (`4096 -> 6656`). Because `wq`, `wk`,
     `wv`, and `attn_gate` share the exact same input vector, rifosh can execute all four in a
     single fused `8704 × 6656` projection launch!
  4. **Final head scaling & softcap:** After `output_norm` (`f_norm_rms_eps`),
     `logits = (output @ h) * logit_scale`, followed by optional `cap * tanh(logits / cap)`
     when `final_logit_softcapping > 0`.
  5. **DFlash target feature taps:** `t_layer_inp[il]` captures `inpL` *before* `attn_norm` on
     selected trunk layers (`MuseGlimmerAssistantModel` shifts HF `target_layer_ids` by `+1`).

Per-layer forward flow:
```
inp0 = rms_norm_unweighted(tok_embd[tok], eps)          # (or vision embd for image tokens)
for il in 0..51:
    tap[il] = inp                                       # if il in dflash target_layer_ids
    a_in = rms_norm(inp, attn_norm[il], eps)
    Q, K, V, G = linear_qkvg(a_in)                      # [4096, 256, 256, 4096] = 8704 rows
    Q = rms_norm_head(Q, attn_q_norm[il], eps)
    K = rms_norm_head(K, attn_k_norm[il], eps)
    if il % 4 != 3: Q, K = rope_norm(Q, K, pos, theta_swa)
    attn = gqa16(Q, K_cache, V_cache, swa=(il%4!=3 ? 2048 : inf))
    o = wo(attn * sigmoid(G))
    mid = inp + rms_norm(o, attn_post_norm[il], 1e-8f)  # fused with ffn_norm!
    f_in = rms_norm(mid, ffn_norm[il], eps)
    ff = ffn_down(silu(ffn_gate(f_in)) * ffn_up(f_in))
    inp = mid + rms_norm(ff, ffn_post_norm[il], 1e-8f)  # fused with next attn_norm!
h = rms_norm(inp, output_norm, eps)
logits = (output @ h) * logit_scale                     # + optional softcap
```

### 1.2 DFlash-2 speculative drafter (`general.architecture = "dflash"`)

Mirrors Qwen4's DFlash-2 (`src/models/dflash2.cpp`) with two architecture-specific details:
- **RoPE mismatch warning:** Unlike the Muse Glimmer trunk (`NORM` RoPE on SWA, NoPE on
  global), `MuseGlimmerAssistantModel` uses **NeoX RoPE** (`(i, i + d/2)`).
- **Hidden size & weights:** 5 draft layers at trunk `n_embd = 6656` (shares the trunk's
  `tok_embd` and `output` head without duplicating VRAM), plus `fc` feature projection from
  concatenated target taps, per-layer depthwise `attn_conv` / `ffn_conv` (`rf_dflash_conv`),
  and Markov-context selector (`selector_predecessor`, `selector_successor`, `selector_hidden`,
  and `dflash.selector_softcap_after_correction`).
- **4-bit quantization is mandatory for the drafter on Strix Halo:** At `n_embd = 6656`,
  5 BF16 layers alone are ~4–5 GB (~20+ ms/round just for the drafter!). Quantizing the
  5 DFlash-2 layers to 4-bit (`Q4_K` or `NVFP4`, ~1.3–1.9 GB) plus a pruned 40K draft head
  cuts the entire 5-layer draft pass to **8.07 ms** (measured, Section 3.5).

### 1.3 Tokenizer & chat format (ATEM / Muse Spark Open)

- **Tokenizer (`l4_202k`):** 200,000 BPE tokens + 2,048 special tokens (`n_vocab = 202,048`).
  Uses the **GPT-4o pre-tokenizer regex** (`convert_hf_to_gguf_update.py:198`), which rifosh
  **already implements** as `RF_PRE_GPT4O` in [rf_tokenizer.c](file:///home/rhm/code/rifosh/src/rf_tokenizer.c).
  Adding Muse Glimmer's `tokenizer.ggml.pre` alias (if distinct from `"gpt-4o"`) is a 1-line
  addition to `pre_names[]`.
- **Chat format (`RF_CHAT_MUSE`):** ATEM / Muse Spark Open (`models/templates/muse-glimmer.jinja`
  & `muse-spark.jinja`), using single control tokens `<|start|>`, `<|message|>`, `<|eot|>`,
  `<|eom|>` with routing headers (`to=self` for reasoning, `to=commentary`/`to=user` for
  content, `to=<tool>` for tool responses) and ATEM XML tool calls:
  ```xml
  <atem:function_calls>
  <atem:invoke name="TOOL_NAME">
  <atem:parameter name="PARAM">VALUE</atem:parameter>
  </atem:invoke>
  </atem:function_calls>
  ```
  Supports `reasoning_effort` (`low`, `medium`, `high`, `xhigh` on 1.5; map OpenAI `none`/`minimal`
  to `low` and `max` to `xhigh`).
- **Coding-agent prefix-cache hazard (date injection):** The stock template injects
  `Current date: YYYY-MM-DD` into the system header. Crossing midnight (or varying clock
  formatting) would invalidate the entire 32K–128K agent prefix cache. `rf_chat_muse.c` must
  pin the date string deterministically (from the request's system header if already present,
  or from a slot/server-configurable fixed date in `rf_chat_options`) so multi-turn coding
  sessions keep a 100% stable `head_end`.

### 1.4 Vision encoder (`clip.projector_type = "muse-glimmer"`)

50-layer ViT-G/14 (~1.8B params, ~3.6 GiB BF16 `mmproj`; still images only, video refused):
- `width = 1536` (`6 × 256`), 12 heads × `head_dim = 128`, `ff = 6144` (`24 × 256`),
  patch `14 × 14` (`k = 588`, same as Pixtral), LayerNorm (`rf_layer_norm`), exact erf GELU
  (`rf_gelu_erf`), non-interleaved 2D RoPE (`rf_rope_2d` with `pos_a = w, pos_b = h`,
  `interleaved = false`, matching Inkling's flag).
- Learned positional embedding with bilinear resize (Glimmer 1.0 uses H/W-swapped resize;
  Glimmer 1.5 PR #35153 adds `use_ij_pos_encoding` — support both via GGUF metadata flag).
- **Sparse window attention:** `sparse_factor = 4` (3 window-local layers : 1 global layer,
  plus final layer global), implemented by permuting tokens into contiguous window blocks via
  `sp_perm` after `ln_pre`, running block-diagonal non-causal attention on sparse layers and
  full non-causal attention on global layers, and unpermuting with `inv_perm` after block 49.
- **2×2 pixel-shuffle + 3-layer MLP projector:** `ds_perm` gather -> `6144 -> 4096 -> 4096 ->
  6656` (erf GELU, BF16 WMMA via existing `rf_gemm_bf16` with `x_bf16`).

## 2. Memory, weight, and KV cache budget (Strix Halo: 116.9 GiB GTT free, 241 GB/s)

### 2.1 Weight bytes per active pass

| Component | Shape (per layer / total) | `NVFP4` (4.50 bpw) | `Q4_K` (4.50 bpw) | `Q4_K_M` (`Q6_K` down/out) |
|---|---|---|---|---|
| `wq + wk + wv + attn_gate` (×52) | `8704 × 6656` | 1.695 GB | 1.695 GB | 1.695 GB |
| `wo` (×52) | `6656 × 4096` | 0.798 GB | 0.798 GB | 0.798 GB |
| `ffn_gate + ffn_up` (×52) | `39936 × 6656` | 7.775 GB | 7.775 GB | 7.775 GB |
| `ffn_down` (×52) | `6656 × 19968` | 3.888 GB | 3.888 GB | 5.670 GB (if all Q6_K) |
| `output` head (×1) | `202048 × 6656` | 0.756 GB | 0.756 GB | 1.103 GB (`Q6_K`) |
| **52L + output total** | | **14.91 GB** | **14.91 GB** | **15.26–17.04 GB** |
| `tok_embd` (lookup only, 1 row/tok) | `202048 × 6656` | 0.756 GB | 0.756 GB | 1.103 GB (`Q6_K`) |
| 5L 4-bit DFlash-2 (excl. shared embd/out) | 5L @ `d=6656` | ~1.3–1.9 GB | ~1.3–1.9 GB | ~1.3–1.9 GB |
| Vision `mmproj` (BF16, optional) | 50L ViT-G/14 | ~3.6 GB | ~3.6 GB | ~3.6 GB |

*(Note: `Q4_K` and `NVFP4` have the exact same storage density: `144 B / 256 = 0.5625 B/w`
for `Q4_K`, and `36 B / 64 = 0.5625 B/w` for `NVFP4` = 4.500 bpw. Native QAD `NVFP4` avoids
promoting `ffn_down` and `output` to `Q6_K`, saving 0.35–2.13 GB per verify round.)*

### 2.2 Per-slot KV cache (grow-on-demand global + fixed SWA rings)

- **Global KV (13 layers, `2 KV heads × 128 dim × K,V`):**
  - F16 KV: `13 × 2 × 128 × 2 × 2 B` = **13 KiB / token** (`13,312 B/tok`).
  - Optional FP8 E4M3 KV (with per-head/block F16 scale): **~6.5 KiB / token**.
  - **Native `NVFP4` (`1×16` blocks, no global scale) Global KV** (Meta trained Glimmer 1.5
    NVFP4 QAD with NVFP4 global KV + BF16 SWA KV): `13 × 2 × 128 × 2 × (9 B / 16)` =
    **3.66 KiB / token** (`3,744 B/tok`, **3.56× smaller than F16**!).
- **SWA KV (39 layers, fixed ring of `2048 + 16` tokens):**
  - F16 KV: `39 × 2064 × 1024 B` = **78.6 MiB / slot** (constant regardless of context length;
    always keep SWA in F16 as Meta does).
  - Plus 16-token rollback backup per SWA layer (~0.6 MiB) for speculative rewind.

| Context length | 1 slot (F16 KV) | 1 slot (FP8 KV) | 1 slot (NVFP4 Glob + F16 SWA) | 128K/1M global KV read/round (`T=8`) |
|---|---|---|---|---|
| 32,768 | 0.49 GiB | 0.28 GiB | **0.19 GiB** | 436 MB (F16) / 218 MB (FP8) / **123 MB (NVFP4)** |
| 131,072 (128K) | 1.74 GiB | 0.91 GiB | **0.54 GiB** | 1.74 GB (F16) / 0.87 GB (FP8) / **491 MB (NVFP4)** |
| 262,144 (256K) | 3.41 GiB | 1.74 GiB | **1.01 GiB** | 3.49 GB (F16) / 1.74 GB (FP8) / **981 MB (NVFP4)** |
| 1,048,576 (1M) | 13.39 GiB | 6.73 GiB | **3.83 GiB** | 13.96 GB (F16) / 6.98 GB (FP8) / **3.93 GB (NVFP4)** |

With grow-on-demand global KV (starting at 4096 tokens, doubling on demand as already done for
Inkling/Qwen4/NemoChonk), 4 agent slots + 1 pinned shared-base slot + trunk + 4-bit DFlash-2
+ vision `mmproj` use **~27–30 GiB** at 128K (F16 KV) or **~22–24 GiB** (NVFP4 global KV) —
easily coexisting in 116.9 GiB GTT.

### 2.3 Quantization quality vs. performance tradeoff on Strix Halo

Because Strix Halo has **116.9 GiB GTT** and **240 GB/s** bandwidth, quantization choice is
governed by **read bandwidth per round** rather than 24 GB VRAM capacity. And because Meta
released **two official QAD/QAT 4-bit checkpoints** alongside BF16, 4-bit beats PTQ alternatives
on *both* axes:

| Quantization | Source | Quality vs. BF16 | Active 52L+out read | Verify pass `T=8..16` | Verdict on Strix Halo |
|---|---|---|---|---|---|
| **Native `NVFP4` QAD** (`FFN`+`attn` NVFP4, `out` `Q6_K` or `NVFP4`) | Meta `Muse-Glimmer-1.5-30B-NVFP4` (repacked GGUF + `.scale`) | **~−1.3% avg** (best 4-bit; QAD-trained) | **14.91–15.26 GB** | **81.0–84.8 ms** (measured) | **Top pick (speed + quality).** Requires per-tensor `.scale` epilogue (Section 4.2). |
| **Hybrid `NVFP4` QAD** (`FFN` NVFP4, `attn`+`out` `Q6_K` / `Q8_0`) | Meta `NVFP4` (if `attn`/`lm_head` are BF16 in HF, quant to `Q6_K`/`Q8_0`) | **≤ −1.3% avg** (preserves BF16-trained attn/head) | **16.39–17.80 GB** | **~89–96 ms** *(guess)* | **Best quality 4-bit** if Meta's HF NVFP4 keeps `attn`/`lm_head` BF16 (avoids 23.2 GB BF16 attn penalty!). |
| **Meta `INT4-Q4_K` / Unsloth `UD-Q4_K_XL`** | Meta `Muse-Glimmer-1.5-30B-INT4` (group-256 QAT → `Q4_K`) | **~−2.0% avg** (~99.9% exact QAT map) | **15.26–15.7 GB** | **81.1–85.5 ms** (measured) | **Best day-1 bringup.** Zero new quant format risk; uses existing `Q4_K`/`Q6_K` ecosystem. |
| **PTQ `UD-IQ4_XS`** (from BF16, imatrix) | Unsloth Dynamic 3.1 (4.25 bpw) | KLD `0.0312`, Top-1 `94.86%` | ~15.0 GB | ~80–85 ms *(guess)* | Great for 16 GB VRAM cards, but PTQ trails Meta's QAD `NVFP4` and adds LUT kernel complexity. |
| **PTQ `Q4_K_M`** (from BF16) | Community `llama-quantize` (`Q6_K` on half `ffn_down`/out) | Worse than QAT/QAD 4-bit | ~16.5–17.0 GB | ~90–93 ms *(guess)* | **Strictly dominated** (slower `Q6_K` `ffn_down` AND PTQ loss). |
| **PTQ `MXFP4`** (from BF16, 4.25 bpw) | `llama-quantize` (E8M0/32 scales) | Worse than `NVFP4`/`Q4_K` | ~14.1 GB | ~76–78 ms *(guess)* | Only ~4 ms saved vs `NVFP4` with much coarser power-of-2 scales and no QAT. |
| **PTQ `UD-Q5_K_XL` / `Q5_K_M`** (from BF16) | ~5.6 bpw | Near-lossless PTQ (~−0.5–1%) *(guess)* | ~19.5–20.5 GB | **~102–108 ms** *(guess)* | **~20% slower** than 4-bit; only worthwhile for non-QAT community fine-tunes. |
| **DFlash-2 Drafter: `NVFP4-assistant` / `Q4_K`** | Meta W4A16 NVFP4 QAD (~2.8B) | Native QAD (no PTQ acceptance drop) | ~1.5–1.6 GB (+ pruned 40K head) | **8.07 ms** (measured) | **Mandatory over BF16** (BF16 drafter is ~25–28 ms/round). |

*(Note on Unsloth KLD charts: Unsloth excludes `UD-Q4_K_XL` and `NVFP4` from standard
`KLD(quant, BF16)` charts because QAT/QAD checkpoints shift weight distributions away from
naive BF16 rounding while preserving downstream task accuracy on DeepSWE / Terminal-Bench.
Always evaluate QAT/QAD vs PTQ on task accuracy or self-KLD, not raw `KLD(QAT, BF16)`.)*

## 3. Empirical Strix Halo (`gfx1151`) measurements (2026-12-22)

Measured on this machine (AMD Radeon 8060S `gfx1151`, ROCm 10.2 clang 24, `-std=c++20 -O3
-fno-offload-lto -ffp-contract=on --offload-arch=gfx1151`, nothing else on the GPU):
- Baseline bus (`./build/release/bench/bench_bandwidth --json`): **241.3 GB/s best / 237.7 GB/s
  median**, 116.9 GiB GTT free.
- Three standalone HIP benchmark suites were compiled, audited with `tools/no_scratch.sh`,
  numerically verified against CPU references, and timed with `hipEvent`:
  1. `exp_muse_kernels.hip` (20 kernels, **0 bytes scratch**; NVFP4 matvec `max_abs_err =
     9.54e-6`, NVFP4 WMMA `max_abs_err = 1.22e-4`).
  2. `exp_muse_round2.hip` (branchless FP16 UE4M3 verified **0 mismatches over 0..255**,
     joined half-wave NVFP4 WMMA, WMMA Shared-KV Split-K 16:1 GQA verified `max_abs_err =
     2.10e-5`; `ToksPerWave=1` has **0 bytes scratch**).
  3. `exp_muse_round3.hip` (full synthetic 52-layer linear pass + output + 5L 4-bit DFlash-2,
     cycling 4 weight slots = 1.09 GB > 32 MiB MALL to defeat cache reuse).

### 3.1 Dense verify & decode linears: matvec vs WMMA48 vs WMMA16x2

**FFN UP `[19968 × 6656]`** (`Q4_K`/`NVFP4` = 74.76 MB, `MXFP4` = 70.61 MB):

| `T` | rifosh `Q4_K` matvec | `NVFP4` matvec | rifosh `Q4_K` WMMA48 | `Q4_K` WMMA16x2 | `NVFP4` joined WMMA16x2 | `MXFP4` WMMA16x2 |
|---|---|---|---|---|---|---|
| 1 | **0.354 ms (211.0 GB/s)** | **0.349 ms (214.1 GB/s)** | 0.448 ms (166.9 GB/s) | 0.381 ms (196.0 GB/s) | 0.395 ms (189.3 GB/s) | 0.383 ms (184.4 GB/s) |
| 2 | 0.379 ms (197.2 GB/s) | 0.385 ms (194.2 GB/s) | 0.448 ms (166.7 GB/s) | 0.384 ms (194.9 GB/s) | — | 0.384 ms (183.8 GB/s) |
| 4 | 0.432 ms (173.1 GB/s) | 0.439 ms (170.1 GB/s) | 0.449 ms (166.6 GB/s) | **0.384 ms (194.8 GB/s)** | **0.397 ms (188.3 GB/s)** | 0.387 ms (182.4 GB/s) |
| 8 | 0.577 ms (129.5 GB/s) | 0.778 ms (96.1 GB/s) | 0.452 ms (165.4 GB/s) | **0.383 ms (195.0 GB/s)** | **0.399 ms (187.6 GB/s)** | 0.385 ms (183.4 GB/s) |
| 16 | — | — | 0.456 ms (163.9 GB/s) | **0.386 ms (193.6 GB/s)** | **0.403 ms (185.6 GB/s)** | 0.382 ms (185.1 GB/s) |

**FFN DOWN `[6656 × 19968]`** (`Q4_K` = 74.76 MB, `Q6_K` = 109.03 MB):

| `T` | rifosh `Q4_K` matvec | `Q4_K` WMMA16x2 | rifosh `Q6_K` matvec | `Q6_K` WMMA16x2 |
|---|---|---|---|---|
| 1 | **0.350 ms (213.8 GB/s)** | 0.395 ms (189.5 GB/s) | **0.574 ms (189.8 GB/s)** | 0.803 ms (135.8 GB/s) |
| 4 | 0.505 ms (148.0 GB/s) | **0.403 ms (185.4 GB/s)** | 0.623 ms (175.1 GB/s) | 0.803 ms (135.8 GB/s) |
| 8 | 0.655 ms (114.1 GB/s) | **0.425 ms (175.8 GB/s)** | 0.912 ms (119.5 GB/s) | **0.808 ms (134.9 GB/s)** |
| 16 | — | **0.447 ms (167.2 GB/s)** | — | **0.833 ms (130.9 GB/s)** |

**Key takeaways:**
- `WMMA16x2` (`tile_tokens = 16`, 2 waves/WG × 16 rows = 32 output rows/WG) beats scalar
  matvec already at `T = 4`, beats it by **1.51×–1.54× at `T = 8`**, and stays **completely
  flat through `T = 16`**.
- `Q4_K` / `NVFP4` on `ffn_down` (`0.425 ms`) is **1.9× faster** than `Q6_K` (`0.808 ms`).
- **NVFP4 optimization lesson:** Our first NVFP4 WMMA prototype hit only 143 GB/s / 11.1 TFLOP/s
  due to branching in `ue4m3_to_fp32` (128 branches/block) and reloading `d_word` 4× per block.
  Replacing it with branchless FP16 UE4M3 (`u >= 8: (u << 7) + (7 << 10)`, `u < 8` exact
  subnormal, `u == 0x7F -> 0`, **0/256 mismatches**) + loading `d_word` once + joined half-wave
  `v_permlanex16` jumped `NVFP4` to **185.6 GB/s (`T=16`)** and **28.5–29.5 TFLOP/s
  (`T=512..2048`)** with 0 scratch.

### 3.2 Prefill WMMA48 & fused `gate + up + SwiGLU` (`[19968 × 6656]`)

| `T` | 1-mat `Q4_K` | 1-mat `NVFP4` (joined) | Unfused `gate+up+SwiGLU` (`Q4_K`) | Fused `gate+up+SwiGLU` (`Q4_K`) | Fused `gate+up+SwiGLU` (`NVFP4`) |
|---|---|---|---|---|---|
| 16 | 0.396 ms | 0.403 ms | 0.956 ms | 0.856 ms | **0.835 ms** |
| 512 | 4.87 ms (28.0 TF) | **4.78 ms (28.5 TF)** | 10.75 ms | **9.19 ms (29.6 TF)** | 10.44 ms (26.1 TF) |
| 2048 | 18.33 ms (29.7 TF) | 18.48 ms (29.5 TF) | 42.02 ms | **35.59 ms (30.6 TF)** | 41.82 ms (26.0 TF) |

*(Fusing `gate + up + SwiGLU -> f16` saves 15% of FFN prefill time and eliminates the
`19968 × T × 4 B` intermediate global write/read; applying the same joined half-wave load to
the fused NVFP4 prefill kernel closes the remaining 10% gap to Q4_K.)*

### 3.3 Output head (`[202048 × 6656]`) vs pruned 40K draft head (`[40960 × 6656]`)

| `T` | Full `Q6_K` (1.10 GB) | Full `Q4_K`/`NVFP4` (756 MB) | Pruned 40K `Q6_K` | Pruned 40K `NVFP4`/`Q4_K` |
|---|---|---|---|---|
| 1 (matvec / w16) | 4.98 ms / 7.27 ms | 3.37 ms / 4.67 ms | 1.64 ms | **1.02 ms** |
| 8 (matvec / w16) | 7.24 ms / 7.75 ms | 5.43 ms / 4.79 ms | 1.68 ms | **1.04 ms** |
| 16 (w16) | 7.84 ms | 4.90 ms | 1.67 ms | **1.06 ms** |

Pruning the DFlash-2 draft head to 40,960 rows (`32K` top frequent vocab tokens + up to `8K`
dynamic tokens present in the active conversation/file) cuts the draft head from **4.90–7.84 ms
down to 1.06–1.67 ms** (saving **3.8–6.1 ms per draft round**).

### 3.4 Wide RMSNorm & fused residual boundary (`N = 6656`, ×104 calls/pass)

| `T` | 1-pass (`26/thr`, 0 scratch) | 2-pass streaming | 3-op separate (`post+add+pre`) | Fused (`post+add+pre+f16`) | Savings (×104) |
|---|---|---|---|---|---|
| 1 | 10.38 µs | 14.15 µs | 24.09 µs | **17.55 µs** | 0.68 ms |
| 8 | 10.26 µs | 13.91 µs | 24.45 µs | **17.91 µs** | 0.68 ms |
| 16 | 10.26 µs | 13.95 µs | 25.13 µs | **18.48 µs** | 0.69 ms |
| 512 | 51.66 µs | 62.68 µs | 309.56 µs | **288.68 µs** | 2.17 ms |

### 3.5 16:1 GQA Attention (`32Q / 2KV, d = 128`, F16 KV): naive vs WMMA Shared-KV Split-K

| `n_kv` (layers × MB/L) | Naive per-token `T=1 / 8 / 16` | **WMMA Shared-KV `ToksPerWave=1` (0 scratch)** `T=1 / 8 (1 WG) / 16 (2 WGs)` | Speedup (`T=8 / 16`) |
|---|---|---|---|
| 2,048 (×39 SWA, 2.1 MB) | 1.58 / 8.21 / 16.19 ms | **0.97 / 1.48 / 2.41 ms** | 5.5× / 6.7× |
| 8,192 (×13 Glob, 8.4 MB) | 1.74 / 10.44 / 20.42 ms | **0.77 / 1.13 / 1.89 ms** | 9.2× / 10.8× |
| 32,768 (×13 Glob, 33.6 MB) | 6.05 / 40.79 / 79.83 ms | **2.74 / 3.60 / 6.63 ms** | 11.3× / 12.0× |
| 65,536 (×13 Glob, 67.1 MB) | 12.21 / 82.88 / 162.78 ms | **5.63 / 6.86 / 12.78 ms** | 12.1× / 12.7× |
| 131,072 (×13 Glob, 134.2 MB) | 23.71 / 163.77 / 328.36 ms | **11.10 / 13.44 / 24.87 ms** | **12.2× / 13.2×** |

**Why `ToksPerWave = 1` wins over `ToksPerWave = 2`:** Attempting to pack 16 tokens into 1 WG
(`ToksPerWave = 2`, 2 tokens/wave) requires `float8 out_acc[2][8]` = 128 VGPRs for output
accumulators alone; ROCm clang hits 256 VGPRs and spills 216–244 bytes to scratch even when
streaming Q from L1, running slower (`31.22 ms` at 128K vs `24.87 ms` for 2 WGs of
`ToksPerWave = 1` with **0 bytes scratch**). We therefore standardize on **`ToksPerWave = 1`**:
1 WG per split for `T = 1..8`, 2 WGs per split for `T = 9..16`.

### 3.6 Full 52-layer synthetic linear pass + output + 5-layer 4-bit DFlash-2

Measured in `exp_muse_round3.hip` (cycling 4 weight slots = 1.09 GB > 32 MiB MALL):

| Workload | `Q4_K` + `Q4_K` out | `Q4_K` + `Q6_K` out | `NVFP4` all |
|---|---|---|---|
| Verify `T=1` (WMMA16, 14.91 GB) | 81.20 ms (183.6 GB/s) | 84.61 ms | **79.56 ms (187.4 GB/s)** |
| Verify `T=8` (WMMA16, 14.91 GB) | 81.09 ms (183.9 GB/s) | 84.78 ms | **81.01 ms (184.1 GB/s)** |
| Verify `T=16` (WMMA16, 14.91 GB) | 81.61 ms (182.7 GB/s) | 84.77 ms | **81.77 ms (182.3 GB/s)** |
| Prefill `T=512` (52L linears only) | **871.2 ms (588 tok/s)** | — | 903.5 ms (567 tok/s) |
| 5L 4-bit DFlash-2 (`block=16`), pruned 40K head | **8.07 ms** | — | — |
| 5L 4-bit DFlash-2 (`block=16`), full 202K head | **11.27 ms** | — | — |

### 3.7 End-to-end speculative round budget (NVFP4 / 4-bit, measured components + overhead)

| Context (`n_kv`) | 52L+out (`T=8/16`) | 39 SWA + 13 Glob attn | Norms/RoPE/Gate *(guess)* | 5L 4-bit DFlash-2 (40K) | **Total round (`T=8` / `T=16`)** *(guess)* |
|---|---|---|---|---|---|
| 8K (F16 KV) | 81.0 / 81.8 ms | 2.6 / 4.3 ms | ~3.5 ms | 8.1 ms | **95.2 / 97.7 ms** |
| 32K (F16 KV) | 81.0 / 81.8 ms | 5.1 / 9.0 ms | ~3.5 ms | 8.1 ms | **97.7 / 102.4 ms** |
| 128K (F16 KV) | 81.0 / 81.8 ms | 14.9 / 27.3 ms | ~3.5 ms | 8.1 ms | **107.5 / 120.7 ms** |
| 128K (FP8 KV) *(guess)* | 81.0 / 81.8 ms | ~8.5 / 15.0 ms | ~3.5 ms | 8.1 ms | **~101 / 108 ms** |
| 32K verbatim `rf_lookup` (`T=16`) | 81.8 ms | 9.0 ms | ~3.5 ms | **0 ms** | **~94.3 ms (up to 16 tok -> ~169 tok/s)** |

## 4. Max-speed architecture for agentic coding workloads

### 4.1 Dual-regime dense linears & bit-invariance across `T = 1..16`

`tests/family_suite.h` requires drafted decode to match plain decode bit-for-bit on greedy
runs (and sample from identical logits on sampled runs). Because `v_wmma_f32_16x16x16_f16_w32`
accumulates each token column `t` independently along `k` in the exact same order regardless
of whether `T = 1` or `T = 16`, **WMMA16 (`tile_tokens = 16`) is bit-for-bit batch-invariant
for `T = 1..16`**:
- **When a drafter is attached (DFlash-2 or `rf_lookup`):** both `step` (`T=1`) and `batch`
  (`T=1..16`) use **WMMA16**, guaranteeing `drafted == plain` bit-for-bit while staying flat at
  ~81 ms across `T=1..16`.
- **Plain non-drafted decode & `--llama-rounding` golden checks:** `step` (`T=1`) uses the
  212–214 GB/s scalar matvec (`~70 ms` for 52L+out, matching `llama.cpp` rounding when
  `--llama-rounding` is requested).
- **Prefill (`T > 16`):** uses 3-tile **WMMA48** (28–30.6 TFLOP/s) with fused `Q+K+V+gate`
  (`8704 × 6656`), fused `gate+up+SwiGLU (-> f16)` (`19968 × 6656`), and fused
  `post_norm(1e-8) + resid_add + pre_norm(eps) -> f16`.

### 4.2 First-class `NVFP4` support (including per-tensor `.scale`)

`block_nvfp4` (`RF_NVFP4 = 40`: 64 weights in 36 bytes = 4× `uint8` UE4M3 scales + 32 nibble
bytes across four 16-weight sub-blocks) is Meta's native QAD release format for Muse Glimmer.
Inspection of `llama.cpp/conversion/base.py:_repack_nvfp4` (lines 1364–1396) shows a critical
detail: when converting ModelOpt/HF NVFP4 checkpoints losslessly into GGUF, `llama.cpp`
preserves the exact UE4M3 block scale bits in `<name>.weight` and stores the FP32 tensor-level
`weight_scale_2` as a separate scalar tensor **`<name>.scale`**, multiplied at inference time
(`ggml_mul_mat_ext`). Supporting an optional `float weight_scale` (default `1.0f`) in our
NVFP4 matvec / WMMA16 / WMMA48 epilogues handles **both** lossless Meta QAD repacks (with
`.scale`) and `llama-quantize` NVFP4 GGUFs (without `.scale`) at zero memory-bandwidth cost:
- **Decode matvec:** `v_perm_b32` nibble lookup + branchless `ue4m3_to_f16_fast` (**214.1 GB/s**).
- **Verify WMMA16 & Prefill WMMA48:** 1-load `d_word` per block + joined half-wave
  `v_permlanex16` (**185.6 GB/s** verify, **28.5–29.5 TFLOP/s** prefill, 0 scratch).
- `Q4_K`, `Q6_K`, and `Q8_0` remain fully supported via the same WMMA16 / WMMA48 interface so
  users can run Meta's official `INT4-Q4_K` / Unsloth `UD-Q4_K_XL` and mixed-precision
  `NVFP4` FFN + `Q6_K`/`Q8_0` attention recipes interchangeably.

### 4.3 Speculative stack tuned for coding agents

Coding-agent sessions exhibit three regimes: (a) reasoning/planning (`temperature > 0`),
(b) novel code + ATEM XML tool calls, and (c) high-overlap code edits / file rewrites / diff
applications. The speculative stack handles all three without leaving throughput on the table:
1. **Dense verification policy (`cheap_verify = true`, landed in [rf_spec.c](file:///home/rhm/code/rifosh/src/rf_spec.c)):**
   - Under sampling (`temperature > 0`), skips MoE's rolling draft-length shrink (`sampled_cap`)
     and zero-streak skipping, since verifying 8–15 drafts costs the exact same 81 ms as verifying
     1 token; retains `p_min` gating and empty-draft backoff.
   - On strong suffix-lookup hits (`>= 5` matching tokens in prompt/conversation history), bursts
     all the way to `m->n_draft_max` (**15 drafts = 16 tokens/round**) and skips DFlash-2
     entirely (`0 ms` draft cost).
2. **4-bit DFlash-2 (`block_size = 8` or `16`) + pruned 40K draft head:**
   - Precomputes a static 32K most-frequent vocab table plus up to 8K unique token IDs gathered
     from the active prompt/file context (refreshed incrementally per turn), cutting the draft
     head from 202K rows (`4.90 ms`) to 40K rows (`1.06 ms`) and the whole 5-layer draft pass
     to **8.07 ms**.
   - Reuses the newly extracted model-agnostic `rf_dflash_walk` (including `softcap` for
     `dflash.selector_softcap_after_correction`) and `rf_dflash_ops` (`rf_top_k`,
     `rf_dflash_conv`).
3. **Constrained decoding (`rf_chat_constraint`) + prefix caching (`rf_server`):**
   - Extend [rf_chat_constraint.c](file:///home/rhm/code/rifosh/src/rf_chat_constraint.c) with
     an ATEM XML wrapper for `RF_CHAT_MUSE` (`to=self` optional thinking block followed by
     `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">`) and JSON
     `response_format` schemas.
   - Pin the ATEM system date deterministically so `head_end` stays cache-hot across midnight
     and across forked sub-agent slots via `rf_server`'s pinned shared-base sequence.

## 5. Prerequisite refactorings already landed (2026-12-22)

Four model-agnostic refactorings were completed ahead of Muse Glimmer implementation, with
zero model-specific logic leaking into `core` or `kernels` (`tools/layers.py` clean) and
bit-for-bit identical code hashes across all 360+ existing GPU kernels (`tools/kernel_code.sh`):

1. **`RF_NVFP4 = 40` CPU reference codec** ([rf_quant.h](file:///home/rhm/code/rifosh/src/rf_quant.h),
   [rf_quant.c](file:///home/rhm/code/rifosh/src/rf_quant.c),
   [test_quant.c](file:///home/rhm/code/rifosh/tests/test_quant.c)):
   Exact IEEE-754 UE4M3 scale decoder + E2M1 nibble dequantizer matching `ggml_dequantize_row_nvfp4`,
   enabled in `rf_qtype_supported`, `rf_dequantize`, and `rf_ggml_round_input`.
2. **Wide `rf_rms_norm` for `n > RF_NORM_MAX_N` (`3072`)**
   ([rf_ops.h](file:///home/rhm/code/rifosh/src/rf_ops.h),
   [ops.hip](file:///home/rhm/code/rifosh/src/kernels/ops.hip),
   [test_ops.c](file:///home/rhm/code/rifosh/tests/gpu/test_ops.c)):
   Leaves existing `rms_norm_kernel<true/false>` untouched for `n <= 3072` (identical hash) and
   adds zero-scratch 2-pass `rms_norm_wide_kernel<weighted>` for arbitrary `n` (tested at
   `3073` and `6656`).
3. **16-token speculative verify & dense-verify policy**
   ([rf_spec.h](file:///home/rhm/code/rifosh/src/rf_spec.h),
   [rf_spec.c](file:///home/rhm/code/rifosh/src/rf_spec.c),
   [rf_engine.h](file:///home/rhm/code/rifosh/src/rf_engine.h),
   [test_spec_run.c](file:///home/rhm/code/rifosh/tests/test_spec_run.c)):
   Lifted `RF_SPEC_BATCH_MAX` (`8 -> 16`) and `RF_ENGINE_DRAFT_MAX` (`7 -> 15`), decoupled
   existing MoE families' `sample_rows` and `n_draft_max` so they keep 8-row buffers, and added
   `rf_spec_model.cheap_verify` (keeps full `n_draft` under sampling and bursts strong lookup
   hits up to `n_draft_max`).
4. **Model-agnostic DFlash-2 host walk & GPU ops**
   ([rf_dflash_walk.h](file:///home/rhm/code/rifosh/src/rf_dflash_walk.h),
   [rf_dflash_walk.c](file:///home/rhm/code/rifosh/src/rf_dflash_walk.c),
   [rf_dflash_ops.h](file:///home/rhm/code/rifosh/src/rf_dflash_ops.h),
   [dflash.hip](file:///home/rhm/code/rifosh/src/kernels/dflash.hip),
   [test_dflash_walk.c](file:///home/rhm/code/rifosh/tests/test_dflash_walk.c)):
   Extracted `rf_dflash_walk` (adding optional `softcap` for
   `dflash.selector_softcap_after_correction`) and moved `rf_top_k` / `rf_dflash_conv` out of
   `qwen4_dflash.hip` into shared `kernels/dflash.hip` with bit-identical kernel hashes.

## 6. Target codebase layout (`tools/layers.py`)

New modules isolated from Inkling, Qwen4, and NemoChonk:

- **Shared `core` / `kernels` additions (model-agnostic):**
  - `src/kernels/prim/quant_blocks.h`, `src/kernels/prim/wmma_blocks.h`: `NVFP4` branchless
    UE4M3 + joined half-wave block decoders.
  - `src/kernels/gemm.hip`, `src/kernels/ops.hip`, `src/rf_linear.c`, `src/rf_kernels.h`:
    `rf_gemm_wmma16` (`Q4_K`, `Q6_K`, `NVFP4`, bit-invariant `T=1..16`), `rf_gemm_nvfp4`
    (WMMA48 prefill), `rf_matvec_nvfp4`, and fused `rf_gemm_swiglu_{q4_k,nvfp4}`.
  - `src/rf_tokenizer.c`: map Muse Glimmer's `tokenizer.ggml.pre` name (if new) to `RF_PRE_GPT4O`.
  - `src/kernels/vision_attention.hip` / `src/rf_vision_ops.h`: optional `window_tokens` field
    in `rf_vision_attention_args` for block-diagonal sparse window attention (reusable across
    any windowed ViT).
- **New `muse` family modules:**
  - `muse`: `src/rf_muse.{h,c}`, `src/rf_muse_ops.h`, `src/rf_muse_forward.{h,c}`,
    `src/rf_muse_forward_internal.h`, `src/rf_muse_state.c`, `src/rf_muse_dflash.{h,c}`,
    `src/rf_muse_spec.{h,c}`, `src/rf_muse_vision.{h,c}`.
  - `kernels_muse`: `src/kernels/muse_ops.hip` (fused `post_norm(1e-8)+resid+pre_norm+f16`,
    QK-norm + `NORM` RoPE, attention sigmoid gate, `logit_scale` + softcap),
    `src/kernels/muse_attention.hip` (`gqa16_wmma_split` `ToksPerWave=1` for SWA ring & global
    KV, plus prefill causal flash attention), `src/kernels/muse_dflash.hip` (pruned 40K head
    gather/projection, NeoX RoPE, window visibility).
  - `chat`: `src/rf_chat_muse.c` (`RF_CHAT_MUSE` in `rf_chat.h`, ATEM grammar in
    `rf_chat_constraint.c`).
  - `engine_muse`: `src/rf_engine_muse.{h,c}` (+ 1 line in `src/rf_families.c`).
  - Tests & bench: `tests/gpu/test_nvfp4.c`, `tests/gpu/test_muse_ops.c`,
    `tests/model/test_muse_golden.c`, `tests/model/test_muse_dflash.c`,
    `tests/model/test_muse_vision.c`, `tests/model/suite_muse.c`, `bench/bench_muse.c`,
    `tools/budget/muse.rows`, `tests/data/chat_muse.json`.

## 7. Phased implementation milestones

1. **M1 — Reference dumps, checkpoint audit & tokenizer**
   - Update local `~/code/3rdparty/llama.cpp` past PR #35153 (2026-12-18) and obtain a Muse
     Glimmer 1.5 GGUF (`NVFP4` and/or `Q4_K_M`), its DFlash-2 sidecar, and its `mmproj`.
   - Record exact GGUF metadata & tensor inventory (verifying `f_norm_rms_eps`, `logit_scale`,
     `final_logit_softcapping`, `rope_freq_base_swa`, `use_ij_pos_encoding`, DFlash-2 keys).
   - Generate CPU golden dumps via `tools/golden.sh`: short prompt + decode, long prompt
     (`> 2048` tokens exercising SWA eviction + global NoPE), DFlash-2 draft steps, and
     `cpu-vision-exact` / `cpu-vision-resize`.
   - Add `tokenizer.ggml.pre` alias if needed and verify byte-for-byte against `llama-tokenize`
     with a fixture + round-trip `RF_PROPERTY`.
2. **M2 — Shared `NVFP4` & `WMMA16` / fused SwiGLU GPU kernels**
   - Implement `NVFP4` matvec, `WMMA16` (`Q4_K`, `Q6_K`, `NVFP4`), `NVFP4` WMMA48 prefill, and
     fused `gate+up+SwiGLU (-> f16)` in `src/kernels/{prim/,gemm.hip,ops.hip}`.
   - Verify every kernel in `tests/gpu/test_nvfp4.c` and `tests/gpu/test_gemm.c`:
     - Exact match against CPU `rf_dequantize` (`RF_NVFP4`) on awkward sizes.
     - Bit-for-bit batch invariance across `T = 1..16` for all `WMMA16` kernels.
     - Zero scratch (`kernels.no_scratch`) and unchanged hashes on existing kernels.
3. **M3 — Muse Glimmer trunk loader, single-token & batched decode (`T = 1..16`)**
   - Implement `rf_muse.c` loader (merging `wq+wk+wv+attn_gate` at upload into one `8704`-row
     weight block per layer for 1-launch QKVG projection), `muse_ops.hip` (unweighted
     `embd_norm`, QK-norm + `NORM` RoPE, sigmoid attention gate, fused `post_norm(1e-8) +
     resid_add + pre_norm(eps) -> f16`, `logit_scale` + softcap), and `muse_attention.hip`
     (`gqa16_wmma_split` `ToksPerWave=1` for SWA ring + global KV).
   - Verify every traced tensor against both short and long (`> 2048`) golden dumps:
     teacher-forced ~1e-7 with `--llama-rounding`, free-running greedy tokens matching
     `llama.cpp`, and `T=1..16` WMMA16 batch output bit-identical to `T=1` WMMA16.
4. **M4 — Fast prefill (`T = 512..2048`) & multi-slot grow-on-demand KV**
   - Wire WMMA48 GEMMs, fused `gate+up+SwiGLU`, and causal flash attention (SWA window +
     global NoPE) for prefill; verify prefill output matches step-by-step decode within fp16
     tolerance and achieves ~480–530 tok/s *(guess)*.
   - Implement `rf_muse_state.c`: grow-on-demand global KV (4096 -> `max_context`), fixed SWA
     rings with 16-token rollback buffer, 4 snapshots (`HEAD` + 3-turn ring), and proportional
     `[0..pos)` `clone`.
5. **M5 — ATEM / Muse Spark Open chat, constrained decoding & engine/server integration**
   - Implement `src/rf_chat_muse.c` from Glimmer 1.5's jinja template (`low|medium|high|xhigh`,
     `to=self` reasoning, `<atem:function_calls><atem:invoke>` tool parsing, deterministic
     date pinning, image marker emission); test byte-for-byte against `tests/data/chat_muse.json`.
   - Extend `rf_chat_constraint.c` with ATEM tool-call + JSON schema grammar and fuzz it via
     `fuzz_constraint`.
   - Wire `rf_engine_muse.c`, `src/rf_families.c`, `tests/model/suite_muse.c`, and
     `test_server.muse` (joining `tests/family_suite.h` and `tools/check.sh`).
6. **M6 — 4-bit DFlash-2 drafter + pruned 40K head + hybrid `rf_lookup` burst**
   - Implement `rf_muse_dflash.c` reusing `rf_dflash_walk` and `rf_dflash_ops` (with NeoX RoPE,
     `t_layer_inp[il]` taps, 4-bit quantized drafter weights, shared trunk `tok_embd` /
     `output`, and dynamic `32K + 8K` pruned draft head).
   - Enable `cheap_verify = true`, `n_draft_max = 15`, `sample_rows = 16`, and hybrid
     `rf_lookup` burst.
   - Verify against DFlash-2 golden dump (`test_muse_dflash.c`), then benchmark greedy and
     sampled (`temp=0.6..1.0`) acceptance rates on coding-agent prompts (`bench_muse.c`).
7. **M7 — Still-image vision encoder (50-layer ViT-G/14)**
   - Add `window_tokens` support to `rf_vision_attention`, implement `rf_muse_vision.c`
     (patch-14 `im2col`, bilinear learned pos-emb + `use_ij_pos_encoding`, `sp_perm`/`inv_perm`
     3:1 sparse/global blocks, 2D RoPE `w/h`, `ds_perm` 2×2 pixel-shuffle, 3-layer erf-GELU
     BF16 MLP `6144 -> 4096 -> 4096 -> 6656`, stepped cancellation).
   - Verify against `cpu-vision-exact` and `cpu-vision-resize` golden dumps
     (`test_muse_vision.c`).
8. **M8 — Profiling, launch-gap audit & native NVFP4 / FP8 global KV**
   - Capture `tools/budget.py` profile (`tools/budget/muse.rows`) across 8K, 32K, and 128K
     contexts; eliminate any remaining launch gaps or sub-180 GB/s kernels.
   - For 128K–1M coding sessions, implement **native `NVFP4` (`1×16` blocks, no global scale)
     global KV** (matching Meta's QAD training recipe, **3.66 KiB/tok**, cutting 128K `T=8`
     attention from `13.44 ms` → ~4–5 ms *(guess)* while keeping the 39 SWA rings in F16 =
     80 MiB) or FP8 E4M3 global KV as fallback, verifying KLD/quality on long-context coding
     retrieval tasks.

## 8. Open questions to settle on the actual Glimmer 1.5 GGUFs

1. **Exact Glimmer 1.5 GGUF metadata & DFlash-2 sidecar:** Confirm `block_size` (8 vs 16),
   number of draft layers, `target_layer_ids`, `dflash.selector_softcap_after_correction`,
   `has_markov_context`, `final_logit_softcapping`, and whether `output` is untied.
2. **Exact ATEM / Muse Spark Open template delta in 1.5:** Diff HF's 1.5 `tokenizer_config.json`
   against `llama.cpp`'s `muse-glimmer.jinja` and `muse-spark.jinja` before freezing
   `tests/data/chat_muse.json`.
3. **Pruned 40K draft-head coverage on real code:** Measure how often the true DFlash-2 top-k
   tokens fall inside `32K frequent + 8K context` across C/Python/Rust/TS + ATEM XML tool
   traces; if any rare identifier misses hurt acceptance, test 48K or 64K (still ~1.3–1.7 ms).
4. **Sampled acceptance & `p_min` tuning:** Measure real DFlash-2 acceptance on coding-agent
   traces at recommended sampling parameters to pick default `n_draft` (likely `8` or `15`) and
   `p_min`.
5. **FP8 E4M3 KV fidelity on 13 NoPE global layers:** Verify whether 13 NoPE global layers
   tolerate FP8 E4M3 KV at 128K–1M without KLD regression in needle/code-retrieval tasks.

## 9. Verification criteria (per `CLAUDE.md`)

- `tools/check.sh commit` passes across all presets (`release`, `asan`, `msan`, `tsan`, `gcc`,
  `tidy`, `fuzz`), including `tools/layers.py`, `tools/exports.py`, `tools/launchers.py`, and
  `kernels.no_scratch` (0 bytes scratch on every kernel).
- `tools/kernel_code.sh` confirms existing Inkling, Qwen4, and NemoChonk kernels keep identical
  code hashes across shared changes.
- Teacher-forced golden tests match `llama.cpp` CPU reference to ~1e-7 (`--llama-rounding`),
  free-running greedy matches on short, long (`> 2048`), DFlash-2, and vision dumps, and
  `tests/family_suite.h` (`suite_muse.c`) passes including bit-identical drafted vs plain
  decoding, rollback, snapshots, clones, and `test_server.muse`.
