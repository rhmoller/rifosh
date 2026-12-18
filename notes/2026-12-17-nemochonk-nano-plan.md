# NemoChonk Nano 95B-A7B — feasibility and plan (2026-12-17)

Feasibility evaluation and high-level implementation plan for running
`mistralai/NemoChonk-Nano-95B-A7B-Preview` (architecture `nemochonk`) in rifosh, text only,
with its depth-3 MTP drafter, and serving it behind `rifosh serve`.

Reference: upstream `ggml-org/llama.cpp` PR #35028 (`14e7c7adc`, merged 2026-12-17),
`params.json`, `tekken.json` and `README.md` from
`mistralai/NemoChonk-Nano-95B-A7B-Preview`, and the published `MXFP4_MOE` / `Q4_K_M` GGUFs.
Nothing in this note has been run or measured on the Strix Halo box yet; all throughput
numbers are arithmetic from the tensor table or marked *(guess)*.

## Verdict

**Feasible, with no architectural blockers, and a clear fit for Strix Halo.**

- **Memory:** ~49.7 GiB weights (`MXFP4_MOE`) + ~1.65 GiB MTP drafter + ~1.57 GiB per 131K
  slot (~57 GiB total with 2 slots and scratch). Fits in the 120 GiB GTT budget with room to
  coexist alongside either Qwen4 (~30 GiB) or Inkling (~29 GiB).
- **Golden reference:** `llama.cpp` master already supports `nemochonk`, DSA long context,
  and `--mtp` sidecar export, so `tools/golden.sh` can produce tensor-by-tensor CPU dumps.
- **Architectural fit:** Hybrid linear-recurrence + sparse-attention, multi-stream residuals,
  shared+routed MoE, sidecar MTP, and recurrent-state snapshots all mirror Qwen4, with
  simpler residuals, simpler MoE activation, and a much smaller KV + recurrent cache.
- **Motivation:** Mistral reports 35.7 on Artificial Analysis Intelligence Index v5.0.2 vs.
  Qwen4 35B-A3B's 24.7 (FrontierCode 28.2 vs. 16.1; Terminal-Bench 32.8 vs. 21.2).

## 1. The model, from `params.json` and `src/models/nemochonk.cpp`

Text trunk: **95.19B total parameters, 5.95B active per decode token** (Mistral's 6.7B
accounts for MTP/vision). Vision encoder (30 layers) is stripped to `mmproj` and out of scope.

- **Dimensions:** `dim = 3072` (matches `RF_NORM_MAX_N`), `vocab = 262,144` (untied
  `tok_embd` and `output`), `max_position_embeddings = 1,048,576`, RMS norm `eps = 1e-5`,
  indexer LayerNorm `eps = 1e-6`, **NoPE** (no RoPE anywhere).
- **40 blocks** (72 Megatron sublayers) in pattern
  `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`:
  - `32` GDP linear-recurrence mixers (`M`) and `8` MQA+DSA attention mixers (`*`).
  - `4` dense FFNs (`-`, blocks 0, 1, 38, 39), `28` MoE FFNs (`E`), and `8` mixer-only
    blocks (`M`, no FFN: blocks 2, 6, 11, 16, 21, 26, 31, 35).
- **3-stream wide residuals (`dsv4_hc_mult = 3`):** static weights folded at GGUF conversion
  (`hc_*_read[3]`, `hc_*_write[3]`, diagonal `hc_*_mix[3x3]`, `hc_moe_read[3]`,
  `hc_head_read[3]`). Negligible weight bytes compared to Qwen4's dynamic hyper-connections.
- **Gated DeltaProduct (GDP, 32 layers):**
  - 24 QK/V heads, `qk_dim = 128`, `v_dim = 64`, `conv = 4`, **`num_householder = 3`**.
  - Separate projections: `wq` `[3072 -> 3072]`, `wk` `[3072 -> 9216]`, `wv` `[3072 -> 4608]`,
    `wg` `[3072 -> 1536]`, `wo` `[1536 -> 3072]`, `ssm_alpha` `[3072 -> 24]`,
    `ssm_beta` `[3072 -> 72]`.
  - Depthwise `conv1d` over `16,896` channels (`q || k_0..2 || v_0..2`, reordered by update
    step in GGUF) + `silu`; L2 norm on `q` and each `k_r` (`eps = 1e-6`);
    `beta = sigmoid(ssm_beta * x)` (`24 x 3`);
    `g = softplus(ssm_alpha * x + dt_b) * ssm_a` (`24`).
  - Per token, **3 sequential rank-1 delta updates** on a `128 x 64` F32 state per head:
    decay `exp(g)` applied on update 0 only; output `S^T q / sqrt(128)` read on update 2 only.
    (`llama.cpp` pads `v` to 128 for a square state; rifosh should keep the true `128 x 64`
    state — half the memory and bandwidth, ~20% fewer recurrence FMAs than Qwen4's DeltaNet.)
  - Mamba2 output gate: `out = rms_norm_per_head(out * silu(wg * x), 64, 1e-5) * ssm_norm`,
    then `wo`.
- **MQA + DSA sparse attention (8 layers + 1 MTP layer):**
  - **16:1 MQA:** 16 Q heads, **1 KV head**, `head_dim = 256`, scale `1/16`, NoPE.
  - **DSA Lightning Indexer** (`4` heads x `128`, `topk = 2048`, **unpooled**):
    - `k_idx = LayerNorm(indexer_attn_k * x, weight, bias, 1e-6)` cached per token.
    - For `n_kv <= 2048`, attention is dense causal.
    - Past `2048`: `q_idx = indexer_attn_q_b * LayerNorm(x, q_norm, q_norm_b)`,
      `w_idx = (indexer_proj * x) / sqrt(512)`,
      `score(t, j) = sum_h w_idx[h] * ReLU(q_idx[h] . k_idx[j])`; take causal top-2048 keys.
      Note `w_idx` can be negative, so scores are signed floats (radix select must map signed
      IEEE floats, unlike Qwen4's non-negative QSA scores).
- **Latent MoE + clamped squared-ReLU (28 layers + 1 MTP layer) & 4 dense FFNs:**
  - Activation: `act(x) = (max(0, 16 * tanh(x / 16)))^2`. Up + down only (no gate matrix).
  - **Shortcut MoE:** routed branch reads `shortcut = read(hc_moe_read, ffn_pre_exp_norm)`
    captured *before* the token mixer; shared expert reads post-mixer `read(hc_ffn_read, ffn_norm)`.
  - Router: `logits = ffn_gate_inp * shortcut` (`3072 -> 512`), `probs = sigmoid(logits)`,
    top-10 on `probs + ffn_exp_probs_b` (`router_bias_space = "score"`), normalize, scale by
    `3.16`.
  - Latent projection: `ffn_latent_down` (`3072 -> 768`) -> 512 experts (`768 -> 4096 -> 768`,
    native **MXFP4**) -> `ffn_routed_norm` (`768`) -> `ffn_latent_up` (`768 -> 3072`), added
    to shared expert (`3072 -> 4096 -> 3072`).
- **MTP drafter (depth 3):** 1 `*E` layer (`blk.40` in GGUF) + `eh_proj` (`6144 -> 3072`),
  `enorm`, `hnorm`, `shared_head_norm`. Exported as a separate `--mtp` GGUF; rifosh should
  reuse the trunk's `tok_embd` and `output` rather than uploading duplicate copies.
- **Tokenizer & chat format:** Tekken v15 (`n4-v6`, 262,144 vocab, 1,000 special tokens,
  right-to-left 3-digit number splitting regex). Chat template
  `models/templates/mistralai-NemoChonk.jinja` (102 lines): `[SYSTEM_PROMPT]`,
  `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]{"reasoning_effort":"low|high|max"}`, `[INST]`,
  `[THINK]`, `[TOOL_CALLS]name[ARGS]{...}`, `[TOOL_RESULTS]`. Recommended sampling:
  `temperature=1.0`, `top_p=1.0`, `min_p=0.005` (`rf_sample` already supports `min_p`).

## 2. Memory and bandwidth budget (Strix Halo: 120 GiB GTT, ~240 GB/s)

Computed from the exact tensor shapes. In stock `MXFP4_MOE`, routed experts are 90% of file
size but only **17% of decode traffic** (`892.5 MiB/tok`); the `Q8_0` non-expert matrices
(`gdp_32` 2.00 GiB, `output` 816 MiB, `moe_shared` 714 MiB, etc.) are **83%** (`4.37 GiB/tok`).

| Recipe | Weights | Decode read/tok (incl. 48 MiB GDP R+W) | Bus ceiling @ 240 GB/s | Plain decode *(guess)* | With 3-tok MTP *(guess)* |
|---|---|---|---|---|---|
| Stock `MXFP4_MOE` (experts MXFP4, rest Q8_0, router F32) | 49.7 GiB (53.4 GB) | 5.57 GB | 43.1 tok/s (23.2 ms) | ~32–36 tok/s | ~50–58 tok/s |
| Custom `MXFP4` experts + `Q4_K` non-experts + `Q6_K` output | 47.6 GiB (51.2 GB) | 3.77 GB | 63.7 tok/s (15.7 ms) | ~46–52 tok/s | ~65–75 tok/s |
| Stock `Q4_K_M` (experts requantized to Q4_K/Q6_K) | ~55.0 GiB (59.1 GB) | ~3.8–4.0 GB | ~60–63 tok/s | ~44–50 tok/s | ~62–72 tok/s |

- **MTP drafter:** ~1.65 GiB weights (excl. shared `tok_embd`/`output`). One draft step reads
  932 MiB (`MXFP4_MOE`) or 709 MiB (`Q6_K` output), mostly the `262,144 x 3072` output head
  (`630–816 MiB`, ~3.1–4.1 ms bus time per draft step).
- **Prefill *(guess)*:** Active body is 5.15B params/tok (10.3 GFLOP/tok). At 10–15 effective
  TFLOP/s WMMA + ~0.035 ms/tok GDP recurrence: ~950–1,400 tok/s at short context.
- **Per-slot state (with F16 KV + F16 indexer K, `128 x 64` GDP state, 9-slot ring + 2 snapshots):**
  - KV: `8 KiB/tok`; DSA indexer K: `2 KiB/tok` F16 (`1 KiB/tok` FP8); GDP state: `24 MiB`;
    conv1d history: `6.2 MiB`.
  - At `131,072` tokens: **1.57 GiB/slot** (two slots = 3.14 GiB).
  - At `1,048,576` tokens: **10.32 GiB/slot** (fits in 120 GiB GTT).
  - Long-context decode scan: top-2048 attention is fixed at 16 MiB/tok; unpooled indexer scan
    is 256 MiB/tok at 131K (F16) / 128 MiB/tok (FP8), and 2.0 GiB/tok at 1M (F16) / 1.0 GiB (FP8).

## 3. Codebase layout and module boundaries

Follows `tools/layers.py` so NemoChonk stays isolated from Inkling and Qwen4:

- **Shared `core` / `kernels` changes (no model knowledge):**
  - `src/rf_quant.{h,c}`: add `RF_MXFP4 = 39` (`rf_qtype_supported`, CPU dequantizer,
    reference matvec, `rf_ggml_round_input`).
  - `src/kernels/prim/quant_blocks.h`, `src/kernels/prim/wmma_blocks.h`, `src/kernels/gemm.hip`,
    `src/rf_linear.c`, `src/rf_kernels.h`:
    - Add **MXFP4** MoE decode/batched matvec + prefill WMMA GEMM kernels (handling 17-byte
      unaligned blocks cleanly without `flat_load` or scratch spills).
    - Add dense `rf_gemm_q8_0` (reusing existing Q8_0 WMMA block decoder) and dispatch `Q8_0`
      in `rf_linear` / `rf_linear_f16`.
    - Bump `RF_EXPERTS_SORT_MAX` (`256 -> 512`), `RF_MOE_SORT_MAX_PICKS` (`16384 -> 20480+`
      for 2048-token prefill x 10 experts), and handle `RF_MOE_MAX_PICKS` (64-bit mask fits
      4-token MTP verify `4 x 10 = 40`; cap batch verify at 6 or widen mask if needed).
  - `src/rf_tokenizer.{h,c}`: add `RF_PRE_TEKKEN_V15` (hand-written matcher for Tekken v15's
    regex, matching `llama-tokenize` byte-for-byte).
  - Split GGUFs: 4-bit+ GGUFs on HF are 2-shard (>50 GB). Merge locally with
    `llama-gguf-split --merge` first; multi-shard support in `src/rf_gguf.c` is optional later.
- **New modules (add to `tools/layers.py`):**
  - `nemochonk`: `rf_nemochonk.{h,c}`, `rf_nemochonk_ops.h`, `rf_nemochonk_forward.{h,c}`,
    `rf_nemochonk_forward_internal.h`, `rf_nemochonk_state.c`, `rf_nemochonk_spec.{h,c}`.
  - `kernels_nemochonk`: `src/kernels/nemochonk_common.h`, `nemochonk_gdp.hip`,
    `nemochonk_attention.hip`, `nemochonk_moe.hip`, `nemochonk.hip`, `nemochonk_prefill.hip`.
  - `chat`: `src/rf_chat_nemochonk.c` (+ enum `RF_CHAT_NEMOCHONK` in `rf_chat.h`).
  - `engine_nemochonk`: `src/rf_engine_nemochonk.{h,c}` (+ 1 line in `src/rf_families.c`).
  - Tests & bench: `tests/gpu/test_mxfp4.c`, `tests/gpu/test_nemochonk*.c`,
    `tests/model/test_nemochonk*.c`, `tests/model/suite_nemochonk.c`, `bench/bench_nemochonk.c`,
    `tools/budget/nemochonk.rows`.

## 4. Milestones

1. **Golden dumps & tokenizer (`RF_PRE_TEKKEN_V15`).**
   - Build upstream `llama.cpp` master (post-PR #35028) with HIP; merge an `MXFP4_MOE` GGUF
     (and export its `--mtp` sidecar).
   - Dump CPU golden references via `tools/golden.sh`: short prompt + decode steps, long prompt
     (>2048 tokens to exercise DSA), and MTP draft steps.
   - Port Tekken v15 pre-tokenizer into `src/rf_tokenizer.c` and verify against `llama-tokenize`
     with a fixture (`tools/tokenizer_fixture.py`) + round-trip `RF_PROPERTY`.
2. **Quantization & shared kernel prerequisites.**
   - Implement `RF_MXFP4` CPU reference in `src/rf_quant.c` (checked against `gguf-py` in
     `tests/test_quant.c`).
   - Add MXFP4 decode/batched MoE kernels (up + clamped `relu^2`, down + weighted sum),
     MXFP4 MoE prefill WMMA GEMM, and dense `rf_gemm_q8_0`. Test each in `tests/gpu/` against
     CPU references on awkward sizes and check `tools/no_scratch.sh`.
   - Lift `RF_EXPERTS_SORT_MAX` (512) and `RF_MOE_SORT_MAX_PICKS` (20480+).
   - *(Optional fast-path: bring up Milestones 3–4 on `Q4_K_M` first if separating forward-pass
     validation from MXFP4 kernel work is preferred.)*
3. **Single-token forward pass (correctness first).**
   - Loader (`rf_nemochonk.c`): validate all GGUF metadata and per-block tensor shapes across
     the 4 block types (`M-`, `M`, `*E`, `ME`), upload to device.
   - Forward pass (`rf_nemochonk_forward.c`): static 3-stream wide residuals, GDP (`128 x 64`,
     3 Householder updates, Mamba2 gate + per-head RMSNorm), dense MQA (NoPE, 16:1 heads),
     shortcut Latent MoE (clamped `relu^2`), dense FFNs, output head.
   - Verify every traced tensor against the short golden dump (teacher-forced ~1e-7 with
     `--llama-rounding`, free-running greedy tokens matching `llama.cpp`).
4. **Batched decode, prefill & DSA (>2048 tokens).**
   - Batched decode (up to 4–6 tokens, bit-identical to single-token decode) + rollback ring on
     GDP and conv1d states.
   - Prefill pass (WMMA GEMMs, chunked/register-resident GDP, MQA flash attention).
   - DSA Lightning Indexer: LayerNorm with bias, indexer K cache, signed-float radix top-2048
     selection, sparse MQA decode + tiled WMMA indexer prefill. Verify against the long golden
     dump (>2048 tokens).
5. **Chat format, engine integration & serving.**
   - Implement `src/rf_chat_nemochonk.c` from `mistralai-NemoChonk.jinja` (`low|high|max`
     `reasoning_effort`, `[THINK]`, `[TOOL_CALLS]...[ARGS]...`, `[TOOL_RESULTS]`, reject
     images); check byte-for-byte against jinja2 fixtures (`tests/data/chat_nemochonk.json`).
   - Wire `rf_engine_nemochonk.c` + `rf_families.c`, multi-slot state and recurrent snapshots
     (`head_end` / `reply_start`), and join `tests/family_suite.h` (`suite_nemochonk.c`).
6. **MTP speculative decoding.**
   - Load the `--mtp` sidecar (reusing trunk's `tok_embd` and `output`), run 1–3 draft steps
     through `rf_spec.c`, verify against the MTP golden dump, and tune `n_draft` / `p_min` on
     both greedy code and sampled agent requests (`temperature=1.0`, `min_p=0.005`).
7. **Bandwidth tuning & quantization experiments.**
   - Profile decode with `tools/budget.py` (`tools/budget/nemochonk.rows`) and prefill on real
     prompts; fuse hot launches (e.g., GDP `wq/wk/wv/wg`, wide-residual read+norm, router+latent
     down) and verify zero scratch spills (`kernels.no_scratch`).
   - Benchmark a custom requant (native `MXFP4` routed experts + `Q4_K` GDP/shared/dense +
     `Q6_K` output) and measure KLD/quality vs. `MXFP4_MOE` for the ~1.5x decode ceiling gain.
   - Evaluate FP8 indexer K cache if 256K–1M contexts are used in practice.

## 5. Verification criteria (per `CLAUDE.md`)

- `tools/check.sh` (`commit` tier) passes cleanly across all presets (`release`, `asan`, `msan`,
  `tsan`, `gcc`, `tidy`), including `tools/layers.py`, `tools/exports.py`, `tools/launchers.py`,
  and `kernels.no_scratch`.
- Every new GPU kernel has a `tests/gpu/` test against a CPU reference on awkward sizes.
- Golden dump tests pass for short prompt, >2048 DSA long prompt, and MTP drafter.
- `test_family_nemochonk` passes the full `tests/family_suite.h` contract (drafted, stopped,
  continued, restored, cloned == plain decoding).
- `rf_chat_nemochonk` matches jinja2 byte-for-byte on fixtures and is covered by fuzz/unit tests.

## Open questions

- **Quantization target for everyday serving:** Does a custom `MXFP4` experts + `Q4_K`
  non-experts + `Q6_K` output GGUF preserve quality on coding/agent tasks while raising plain
  decode from ~32–36 to ~46–52 tok/s *(guess)*? Needs KLD and prompt evaluation against stock
  `MXFP4_MOE`.
- **FP8 vs. F16 indexer K cache:** `llama.cpp` uses F16 today; at 131K context F16 costs only
  ~1.1 ms/tok at the bus, so F16 matches golden dumps cleanly first, with FP8 as an opt-in
  optimization for 256K–1M contexts.
- **MTP acceptance at sampled `temperature=1.0, min_p=0.005`:** Each MTP step reads ~709–932
  MiB (mostly the 262k output head). Whether 2 or 3 drafts with a probability cutoff beats
  plain decoding on real agent requests (as Qwen4's MTP did at 77 vs. 57 tok/s) must be
  measured.
- **Split GGUF UX:** Is requiring `llama-gguf-split --merge` acceptable, or is multi-shard
  support in `rf_gguf.c` worth adding so HF shards load directly?
- **Upstream stability:** PR #35028 landed today (2026-12-17); check for follow-up fixes to
  DSA long-context, MTP, or `mistralai-NemoChonk.jinja` before pinning the golden-dump commit.
