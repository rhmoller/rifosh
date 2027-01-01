# rifosh — what we know before writing any code

rifosh (Run Inference Fast On Strix Halo) is a from-scratch inference engine in C23 for exactly one machine, a Strix Halo box with a Radeon 8060S (gfx1151). It began with one model, Thinking Machines' Inkling 2 Mini, which most of this file is about; Qwen4 35B-A3B followed (notes/2026-12-05-qwen4.md).

This file collects what earlier work established: the llama.cpp HIP branches, the hipfire experiments, and what other people report for the same model and hardware. Every item says where it comes from. Items marked *(claim)* are other people's numbers that we have not reproduced.

Collected 2026-12-02.

## 1. The machine

Read from the running system on 2026-12-02.

| Item | Value |
|---|---|
| CPU / GPU | AMD Ryzen AI Max+ 395 with Radeon 8060S (gfx1151, RDNA 3.5) |
| RAM visible to Linux | 124 GiB |
| GPU memory | 512 MiB dedicated carve-out, 120 GiB GTT (`mem_info_gtt_total` = 128849018880) |
| Kernel | 7.3.6-17-omarchy (from 2026-12-17; 7.2.15-4 before), booted with `ttm.pages_limit=31457280` (120 GiB of 4 KiB pages) and, since that update, a second `ttm.pages_limit=30652690` that wins: 116.9 GiB of GTT (`mem_info_gtt_total` = 125553418240) |
| Vulkan | RADV STRIX_HALO, Mesa 26.3.1 (26.2.5 before 2026-12-17) |
| ROCm | 10.2 (rocm-core 10.2-1, hip-runtime-amd 10.1-2), `/opt/rocm`, amdclang 24.0.0git, from 2026-12-17; 7.2.4 with amdclang 22.0.0git before |
| Host compilers | gcc 16.2.1 and clang 23.1.5; both accept `-std=c23` (`constexpr`, `typeof`, `nullptr`, `bool`, attributes checked) |

Model files already on disk:

- `~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf` (16.28 GiB, stock) and `mmproj-Inkling-2-Mini-BF16.gguf` (vision projector)
- `~/models/inkling2/` — our own requants: `A4-H4`, `A5-H5`, `A4-H4-E4`, `A4-H4-E4i` (13.87 GiB), `NVFP4-Q6_K-ctrlbf16` (16.11 GiB), and smaller `-G*` variants down to 9.51 GiB
- `~/models/inkling2/dspark/dspark-Inkling-2-Mini-Q8_0.gguf` (0.47 GiB drafter) and a `-w2q8` variant

## 2. The model, exactly

Source: `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp` and `src/llama-graph.cpp` in our llama.cpp tree, plus the GGUF metadata of the stock Q4_K_M file. This is the reference rifosh has to match.

### 2.1 Dimensions

| Parameter | Value |
|---|---|
| Architecture name | `inkling2_loop` |
| Hidden size | 2304 |
| Physical layers | 24 |
| Loop | layers 6–17 run 3 times, so 48 layer visits per token (6 + 36 + 6) |
| Attention heads | 24 query heads, 8 key/value heads (3:1 grouped), head size 128 |
| Projection widths | Q 3072, K 1024, V 1024, output 3072 → 2304 |
| Global-attention layers | 5, 11, 17, 23 (the last layer of each block of 6) |
| Sliding-window layers | the other 20, window 1024 |
| Experts | 128 per layer, 8 used per token, expert width 1152 |
| Vocabulary | 200058 real tokens, tables padded to 201024 |
| Context | 1048576 |
| Short-convolution length | 4 taps (3 tokens of history) |
| Residual block size | 6 |
| Loop controller rank | 64 |
| Tensors in the file | 704 |

Constants: RMS-norm epsilon 1e-6; Q/K clip 22.627 (16·√2); relative clip 8.0; relative length 16; relative extent 1024; log-scale floor 8192 and alpha 0.1; SiTU betas 4.0 and 25.0; expert weight scale 8.0; final logit soft-cap 30.0. There is no RoPE.

Parameter split: one expert is 2304×2304 (merged gate and up) plus 1152×2304 (down), about 7.96 M weights. With 128 experts over 24 layers that is about 24.5 B, so the experts are roughly 94% of the model.

### 2.2 Order of layer visits

1. Prelude: layers 0–5.
2. Core: layers 6–17, three passes. Every pass starts again from the prelude output, not from the previous pass's output.
3. Coda: layers 18–23.

Each of the 48 visits has its own KV cache and its own convolution state. Pass 0 uses the physical layer's slot; pass p ≥ 1 uses slot `24 + (p−1)·12 + (layer−6)`. Weights are shared between passes.

From pass 1 onward, each core layer receives four messages from the previous pass (for Q, K, V and the feed-forward input). The message source is a "bank": the previous pass's residual streams after its first core block, plus that pass's final output. In practice the bank is [stream of layers 6–11] and the output is the stream of layers 12–17.

### 2.3 Building blocks

**Depth mix.** Used wherever a layer reads from earlier blocks. Take the finished residual streams of earlier blocks plus the current stream, RMS-normalise each (no learned weight), score each against a learned query vector, softmax the scores with scale 1/√2304, and return the score-weighted sum of the normalised states. Queries per layer: `attn_res_query` (one column on window layers, three on global layers for separate Q, K, V inputs; layer 0 has none), `ffn_res_query`, and on core layers `loop_msg_query` (four columns). The model also has one `output_res_query`.

**Residual streams.** The first layer of every block of 6 (layers 0, 6, 12, 18) pushes its input onto the list of finished streams and starts a new stream from its attention output alone. All other layers add the attention output to their input.

**Loop control.** `out = cur − forget·cur + gain·message`. The gate input is RMS-norm(cur) and RMS-norm(message) concatenated (4608), projected down to rank 64, then `gain = tanh(W_gain·g)` and `forget = tanh(W_forget·g)`. There is one such controller for each of Q, K, V and FFN on each core layer.

**Short convolution.** A causal depthwise convolution over the last 4 values of each channel, with a residual: `out = (x + conv(x)) / √5`. On global layers the K and V convolutions also add input-dependent taps (4 taps per KV head, from `attn_k_conv_proj` / `attn_v_conv_proj`), and the divisor becomes 3. It is applied to K, V, the attention output and the feed-forward output, so each visit keeps 3 tokens of history for 2·1024 + 2·2304 = 6656 channels.

**Clip.** Optionally multiply by a learned per-channel scale, then shrink the vector so its L2 norm is at most a threshold: `x · t / max(|x|, t)`.

### 2.4 One layer visit

1. **Inputs.** Depth-mix gives the attention input (three separate inputs on global layers). On loop passes 1 and 2 each of Q, K, V then goes through its loop controller. Apply the input norm: one shared `attn_norm` on window layers, separate `attn_q/k/v_inp_norm` on global layers.
2. **Projections.**
   - Q = `attn_q`·x, per head scaled by `attn_q_clip` and clipped at 22.627.
   - K = short-conv(`attn_k`·x), clipped at 22.627 per KV head.
   - V = short-conv(`attn_v`·x), RMS-normalised per KV head.
   - R = `attn_rel`·x (16 values per head), scaled by `attn_rel_clip` and clipped at 8.0.
   - Sink logit t = `attn_sink_proj`·x, one per head.
   - On global layers Q and R are multiplied by τ = 1 + 0.1·ln(max(1, (pos+1)/8192)), which is 1 for the first 8191 positions.
3. **Position bias.** For key distance d = pos_q − pos_k, bias = Σ_r `attn_rel_bias`[r, d]·R[r] when 0 ≤ d < 1024, and 0 otherwise. This holds on global layers too: keys more than 1023 back get no positional bias.
4. **Attention.** Logit = q·k/√128 + bias − t. The softmax has one extra zero-logit sink term in the denominator, so attention weights can sum to less than 1.
5. **Output.** Multiply the attention output (3072) elementwise by sigmoid(`attn_gate`·x), project with `attn_output`, then short-conv.
6. **Residual** as described above.
7. **Feed-forward input.** Depth-mix with `ffn_res_query`, loop controller on passes 1 and 2, then `ffn_norm`.
8. **Routing.** Logits = `ffn_gate_inp`·x in float32; probabilities = sigmoid; add `exp_probs_b` for selection only; take the top 8. Weights = the unbiased probabilities of the selected experts, divided by (their sum + 1e-20), times 8.0.
9. **Experts.** `gate_up` = W·x (2304 wide); split into gate and up halves of 1152. Activation: `4·tanh(gate/4)·sigmoid(gate) · 25·tanh(up/25)`. Project down to 2304 and take the weighted sum over the 8 experts.
10. Short-conv on the result, then add to the stream.

### 2.5 Input and output

- Input: embedding row, then RMS-norm with `token_embd_norm`. Image embeddings from the vision projector skip that norm.
- Output: depth-mix with `output_res_query`, `output_norm`, `output` projection to 201024, soft-cap `30·tanh(x/30)`, then drop the padding rows.

### 2.6 The DSpark drafter

`dspark-Inkling-2-Mini-Q8_0.gguf` is a separate 368 M model (architecture name `dflash`): 3 blocks, hidden 2304, feed-forward 9216, 24/8 heads, RoPE on 128 dims, window 1025, block size 8, a Markov head (`markov_w1`, `markov_w2`) and no confidence head. It reads the target model's hidden states at layer visits 5, 23, 41 and at the final norm (index 48), so the main forward pass has to expose those four states.

How it computes (checked by acceptance equal to llama.cpp's, `notes/2026-12-04-dspark-drafter.md`):

- The four features are the *inputs* of visits 5, 23 and 41 and the final norm's output.
- Per committed target token at position p, each layer stores K = rope(head_norm(W_k_ctx·c)·k_ctx_norm, p) and V = W_v_ctx·c at p, with c = rms_norm(Σ ctx_mix[i]·feature_i)·ctx_norm. The block's own K/V go after them and are thrown away.
- A block of n drafts: the anchor (last token's embedding, rms-normed with `token_embd_norm`) and mask embedding rows 0..n−1 at the next n+1 positions; non-causal attention over the context and the block (layers 0 and 2 see the last 1025 keys); NeoX rope base 1e6, rms eps 1e-6. Base logits use the *target's* `output` (Q6_K), without soft-cap.
- Markov head, one draft at a time: joint = joint_proj·[state, w1[prev], hidden_i, f_rnn] + b (5120 → 768, three parts); state = cand + sigmoid(j0)·(state − cand) with cand = tanh(j1); logits += w2·tanh(j2) + b2. prev starts at the anchor token, state at 0; f_rnn = rms_norm(Σ markov_ctx_mix[i]·feature_i)·markov_ctx_norm of the last committed token.
- Acceptance is prompt-dependent: 69% of 3-token drafts on code, ~23% on "The capital of France is" (llama.cpp and rifosh alike).
- The Markov w2 rows have norms ~1.2 (max 3.3) and |tanh(j2)| reaches 16, so a norm bound cannot prune the vocabulary for the argmax.
- w2 as Q8_0 (32-value blocks, F16 scale), quantized at load, accepts exactly the same drafts as BF16 on five prompts and reads 272 bytes a row instead of 512: the pick goes from 524 to 324 µs a step. rifosh's drafts are then no longer bit-for-bit llama.cpp's; the output tokens are unaffected. ([notes/2026-12-04-batch-segments.md](2026-12-04-batch-segments.md))
- Drafting until the drafter's own probability falls under p_min = 0.8 (up to 7 drafts) beats any fixed draft length on every prompt tried; the late drafts of a fixed length are mostly rejected. In float that probability can be exactly 1.
- On prose the drafter's first draft is usually under p_min, in runs of rounds; skipping the drafter after two such rounds keeps speculation from costing more than plain decoding.

### 2.7 Qwen4's DFlash2 drafter

Qwen4 35B-A3B has two drafters: the MTP head (one more block, one draft a pass) and RadixArk's
DFlash2, a 5-layer transformer that drafts 7 tokens in one pass
(`notes/2026-12-10-dflash2.md`, checked tensor by tensor against llama.cpp master).

- It reads the model through an attention cache. Each token the model takes leaves keys and
  values there, made from the token mixer's mixed read at layers 20, 24, 28, 32 and 36. It
  has no embedding and no head of its own: it uses the model's `token_embd` and `output`.
- A block is the token to draft from and 7 mask tokens. Attention is causal with a window of
  2048, and the 2-tap convolutions around each sublayer look back only, so a shorter block
  gives its rows the same values.
- A selector picks among each position's 16 most likely tokens, given the pick before: a
  rank-256 score on top of the logit. The walk's softmax over the 16 is the probability to cut
  drafts by.
- llama.cpp's `kqv_out` is the attention's output before the `attn_output` product.
- Drafting until that probability falls under 0.5 (up to 7) is the best of the settings tried:
  122 tok/s on code, 104 on a list, 76 on prose, plain 61. Without a cut 7 drafts lose to plain
  decoding on prose.
- A round's drafter cost is one block, ~7 ms, nearly the same for 4 rows as for 8: it is the
  bytes of its layers and of the output head, 0.9 GB.
- Greedy speeds say little about an agent's. Sampled at the model's temperature 1.0 with
  thinking on, on eight of botface's requests (4K-43K tokens), DFlash2 gave 1.04x plain
  decoding and lost on short turns (53.0 against 57.5 tok/s); the MTP head gave 1.21x, and
  1.35x with Qwen's update of 2026-12-07 (77 tok/s). Greedy on code DFlash2 still wins, 115
  against 103 (`notes/2026-12-12-qwen4-drafters.md`).
- Its layers as Q4_K (the selector's tables Q8_0, `selector_hidden` BF16) keep as many drafts
  as BF16 and are ~9% faster sampled.
- The MTP update of 2026-12-07 (`Qwen/Qwen4-35B-A3B` `e45bb95`) is the drafter to use: on code
  3.40 tokens a pass where the old head gave 2.58. ggml-org's sidecars of it are BF16, Q8_0
  and Q4_0, none of which rifosh's loader takes (`token_embd` Q4_K, `output` the model's
  type): it is quantized to the old file's types, as the entry says.
- A prompt's pass gives a token other last bits when the prompt is cut elsewhere: products of
  few rows sum in a number of parts that depends on the pass's size. Tests that compare
  passes bit for bit must cut them alike.

## 3. The decode budget: bytes read per token

Computed from the tensor tables of the files on disk, assuming one token at a time and 8 distinct experts per visit. This is arithmetic, not a measurement.

| Weights read per token | Stock Q4_K_M | Our A4-H4-E4i | Our NVFP4-Q6_K-ctrlbf16 |
|---|---|---|---|
| Experts, gate+up | 1094 MiB | 1088 MiB | 1175 MiB |
| Experts, down | 820 MiB | 547 MiB | 587 MiB |
| Attention and small tensors | 715 MiB | 704 MiB | 1021 MiB |
| Output projection, all rows | 362 MiB | 248 MiB | 362 MiB |
| Loop controllers | 217 MiB (F32) | 109 MiB (BF16) | 109 MiB (BF16) |
| Router | 54 MiB | 54 MiB | 54 MiB |
| **Total** | **3262 MiB** | **2750 MiB** | **3308 MiB** |
| Memory traffic per 1 tok/s | 3.42 GB/s | 2.88 GB/s | 3.47 GB/s |

What follows from this:

- Single-stream decode is bound by memory bandwidth. At 30 tok/s the stock file already needs about 100 GB/s of weight reads; 60 tok/s needs about 205 GB/s.
- The experts are about 60% of the traffic, but the non-expert parts are not small: attention projections, the output projection and the loop controllers together are 1.0–1.5 GiB per token.
- Cheap wins on bytes: the output projection is read in full for every token (a reduced or screened vocabulary would cut up to 362 MiB), and the loop controllers are stored in F32 in the stock file.
- Prefill is a different regime: with many tokens per batch the same weights are reused, so prefill is compute-bound and decode is bandwidth-bound. They need different kernels.

KV cache size follows from the layout: 8 global streams (layers 5 and 23 once, 11 and 17 three times), each 2·1024 values per token. That is 32 KiB per token in F16, so 32 GiB at 1M context, plus 40 window streams of 1024 tokens each.

Measured (2026-12-04, split-key attention): from 128K to 512K keys a token's decode costs 0.20 µs more per key, ~160 GB/s on those 32 KiB; 47.7 ms per token at 128K, 127 ms at 512K. The window streams are rings of 1032 rows (window plus a batch). A batch of up to 8 tokens reads the keys once.

Measured (2026-12-04, two-tier KV, opt-in): keeping every global key also as 2-bit rotated codes (56 bytes a key and head) and attending exactly to each query's top 4096 by them plus its newest 1024 gives 30.0 ms a token at 128K against 47.0, with the same top-1 as exact attention on 64 of 64 steps of real text (KLD mean 0.002). Top 1024: 28.5 ms, 95.3%. On unified memory the gain is only the bytes not read; JetBrains' streaming and prefetching exist for PCIe.

Measured (2026-12-04, the two-tier tail): adding back the left-out keys from the tier (scan score as logit, v_scale x signs as value) cuts KLD 2-3x (128K, top 4096: 0.0021 → 0.0010; top 1024: 0.0055 → 0.0020) for 1.7 ms a token at 128K. The values matter: the tail's weight in the denominator alone does not help, a per-1024-key mean value gets half the gain. The tail is dense on real text: 99% of left-out keys score within 16 of the top-k threshold.

Measured (2026-12-05, gfx1151 WMMA): each half-wave of `v_wmma_f32_16x16x16_f16` computes its rows of D from its own copy of A and B: garbage in lanes 16-31's A or B spoils only their outputs, and k permuted alike in both is fine. So the copies need not be decoded twice: decode half a fragment a half-wave, swap halves with `v_permlanex16`, and read B in the matching order. That paid in the expert GEMMs (402 → 373 ms). In the dense one it first lost (the halves' different B addresses doubled its LDS reads), and with two row groups a wave it gained 4% of the kernel but worsened the model against batches of 8 (KLD mean 0.00162 → 0.00269, one top-1 flip in 20 prompts) from a summation-order change that is last-bit on random data: check `--compare` after any change to the order of a GEMM's sums ([notes/2026-12-04-prefill.md](2026-12-04-prefill.md#two-row-groups-in-the-dense-kernel-2026-12-05)).

Measured (2026-12-04, gfx1151 kernel shape): a weighted sum of +-1 vectors for 3 heads ran no faster on WMMA (A with 3 useful rows of 16) than on `v_dot2_f32_f16`; what helped was the data layout (word planes and transposed sign words, so a wave's loads are consecutive and one shift gives a pair of f16 signs) and keeping LDS small enough that workgroups overlap their loads with each other's arithmetic.

Measured (2026-12-04, prefill): with 512 tokens a batch the products are compute-bound (~4 G multiply-adds a token: experts 3.1 G, dense 0.9 G). gfx1151's `v_wmma_f32_16x16x16_f16` (wave32) does them at 10-20 TFLOPS in rifosh's kernels, f16 weights and inputs with f32 sums. Its layout: A lane l % 16 holds row l % 16 for k 0..15, B lane l % 16 column l % 16, D lane l column l % 16 of rows 2v + l / 16 (v 0..7); lanes 16-31 repeat A and B. Prefill 140 → 502 tok/s; llama.cpp's ROCm build does 971 (`llama-bench -p 512`), Vulkan 716. The f16 rounding moves the last prompt token's distribution by KLD ~5e-4 on real text.

### 3.1 Measured: GPU read bandwidth

Measured with `bench/bench_bandwidth` (release preset, ROCm clang) on 2026-12-03. A kernel streams a 4 GiB buffer in 16-byte loads, four in flight per thread, and every read is checked against a CPU checksum.

| Memory | Best read, GB/s |
|---|---|
| `hipMalloc` | 240–242 |
| `hipHostMalloc`, fine-grained | 238–239 |
| `hipHostMalloc`, coarse-grained | 238–240 |
| `hipMallocManaged` | 239–241 |
| anonymous `mmap` + `hipHostRegister` | 240–242 |

- **About 240 GB/s is the practical ceiling.** A 16 GiB buffer gives the same 240.7 GB/s, so caches play no part. That is about 94% of the 256 GB/s a 256-bit LPDDR5X-8000 bus would give *(claim: the memory spec is not read from this system)*.
- **The kind of memory makes no measurable difference.** That includes a registered anonymous host mapping. A registered read-only *file* mapping is another matter (measured 2026-12-06, [notes/2026-12-06-audit.md](2026-12-06-audit.md#rejected-the-kernels-read-the-mapping-zero-copy)): decode reads the model from it as fast as from the device copy (18.75 against 18.83 ms a token), but a 7998-token prefill is 15% slower (guess: the page cache's 4 KiB pages), and the weights would be the kernel's to evict. The model is copied.
- **Oversubscribing the GPU costs about 12%.** The best grid was 15 blocks of 256 threads, fewer than one per compute unit (20 reported), each streaming a long contiguous range. 80 or more blocks drop to 211–221 GB/s. Decode kernels should give each block a long run of weights rather than launching one block per small tile.
- **Ceilings from section 3's budget:** about 70 tok/s for the stock Q4_K_M (3262 MiB per token) and about 83 tok/s for A4-H4-E4i (2750 MiB), if every weight byte were read at the measured 240 GB/s and nothing else took time.
- `hipMemGetInfo` reports 120 GiB free: `hipMalloc` draws on GTT, not on the 512 MiB carve-out.

- **f64 is slow on gfx1151.** In the depth-mix kernel (latency-bound, tiny data), the f64 sums that copy ggml's `ggml_float` took 3.3 of 7.5 µs per call. A float-pair (TwoSum) sum, with an FMA-corrected divide and a Newton-step reciprocal, gave bit-identical results over 800 random calls at nearly float speed ([notes/2026-12-04-mix-kernel.md](2026-12-04-mix-kernel.md)). The same change made rms_norm 2.4× faster, and it is bit-exact against ggml's sequential double sum, outliers included ([notes/2026-12-04-rms-norm-kernel.md](2026-12-04-rms-norm-kernel.md)).
- **Small kernels are launch-bound, and the gap is on the GPU.** After those fixes, a 2304-float rms_norm is ~1 µs of kernel and ~1.8 µs of gap between back-to-back launches on one stream; in the whole decode pass the gap averages ~2.6 µs over 865 launches. The host enqueues a token's launches in 1.8 ms of a 19.7 ms token, HIP graphs save only ~6% per call, and ROCm's kernarg/queue/SDMA environment knobs change nothing. Fusing kernels is the only lever found ([notes/2026-12-04-launch-fusion.md](2026-12-04-launch-fusion.md)).
- **rifosh compiles C and HIP with `-ffp-contract=on`** (since [notes/2026-12-04-fp-contract.md](2026-12-04-fp-contract.md)): a multiply fuses into an add only within one expression. HIP's default, `fast`, fused across statements, so rounding followed code shape, not source: it fused the mix's `score * scale - max`, where ggml rounds the scaled score first; conv + residual add fused `(x + s) * inv + base` once the two kernels were one; moving the batched Q4_K matvec's token loop into a helper changed which FMA `acc += d*a - m*b` became. For C, gcc's default in ISO mode is `off` and clang's `on`, so the two builds disagreed. `on` costs no speed. Use `#pragma clang fp contract(off)` where ggml rounds an intermediate inside one expression; LLVM fuses only if both the multiply and the add allow it. The nine such pragmas are still needed under `on` (six tests fail without them).
- **Scratch memory slows every kernel, not just its own.** Indexing a by-value kernel-argument array with a variable (`a.tau[t]`) put the whole argument struct in scratch, ~200 B per thread written to DRAM on each launch. That one small kernel cost ~1 ms per token in total, because the MoE kernels after it ran 8–10% slower (seen as `GL2C_MC_WRREQ` in `rocprofv3 --pmc`). A kernel's `.amdhsa_private_segment_fixed_size` in the device assembly shows scratch use; the `kernels.no_scratch` test (`tools/no_scratch.sh`) now fails on any. Register spills land there too: the 8-token Q4_K matvec spilled 80 B until a `__builtin_amdgcn_sched_barrier` stopped the compiler from hoisting all eight tokens' loads ([notes/2026-12-04-batched-forward.md](2026-12-04-batched-forward.md)).
- **ROCm's clang 24 links device code with full LTO by default, and that spills.** Its offload driver (the only one from ROCm 10.2) compiles each HIP file to bitcode and generates the code after a link: 40 of rifosh's 275 kernels then used scratch, all 32 of the Q4_K MoE file's (up to 1 KiB). `-fno-offload-lto` generates the code file by file: none. A plan tuned on the edge of the registers moves with the compiler too: the batched Q4_K matvec's per-T plans, chosen under clang 22, were up to 37% slower under clang 24 at T = 6..8 until scanned again ([notes/2026-12-18-clang24.md](2026-12-18-clang24.md)).
- **A kernel's body moved into an `always_inline` device function is another kernel.** The expert down GEMM's body, called from two kernels with a constant 1 and with a runtime argument, compiled the Q5_0 and Q6_K kernels to other code (955 instructions against 940); kept in the kernel, with the new parameter as a last argument of an empty type (`one_input`, a constexpr 1) or a one-field one, the old kernels kept their code. `tools/kernel_code.sh` against a worktree build of the commit before is what shows it ([notes/2026-12-18-nemochonk-prefill.md](2026-12-18-nemochonk-prefill.md#kernels-unchanged)).
- **`#pragma unroll N` with N a template constant can silently not unroll.** Written as `#pragma unroll (T == 1 ? 3 : 1)` it drew a warning; with a `constexpr` variable it compiled but did not unroll, and the one-token Q4_K matvec lost ~4%. A separate `if constexpr (T == 1)` branch with a literal `#pragma unroll 3` works.
- **llama.cpp runs Inkling 2's GPT-4o pre-tokenizer regex through `std::regex` on a collapsed string**: ASCII as is, every other code point one byte for its class (whitespace, number, letter, punctuation, mark, symbol, other) from llama.cpp's own tables. So a non-ASCII letter is both "upper" and "lower" case for the regex; `\s` above ASCII is llama.cpp's whitespace table; matching is ECMAScript (first alternative that matches, with backtracking, not the longest). Invalid UTF-8 costs one byte and becomes U+FFFD. Words that are whole tokens skip BPE (`ignore_merges`). A hand-written matcher with these rules gives llama.cpp's ids exactly ([notes/2026-12-04-tokenizer.md](2026-12-04-tokenizer.md)).
- **A matvec with several tokens is bound by its input reads.** In an 8-lanes-a-row Q4_K kernel, each lane reads 4 bytes of input per weight per token, and every row of the workgroup reads the same input from the vector cache (~64 bytes a clock per CU). The dense kernel fell from 213 GB/s at one token to 142 at 4 and 101 at 8. Shared input sums, a prefetch and inputs in LDS (bank conflicts) did not help. Two rows per lane group from one input read did: 172 and 114. The grouped MoE kernel has the same slope (211 → 157 → 91 GB/s at 1, 4 and 8 tokens per expert). ([notes/2026-12-04-batch-segments.md](2026-12-04-batch-segments.md)) One token is bound so too where a row is long: NemoChonk's MXFP4 down (k = 4096, 32 units of 128 weights a row, f32 inputs) gave neighbouring lanes neighbouring units of a row, each its own 512 bytes of input, 32 lines a load; a unit of neighbouring rows to neighbouring lanes (the same input) took it 167.7 → 201.5 GB/s, the same bits. With short rows it lost: 6 units 188 → 169, 18 units 0.6-1.8%. ([notes/2026-12-18-nemochonk-expert-kernels.md](2026-12-18-nemochonk-expert-kernels.md))
- **Count a workgroup's tasks against its threads.** The grouped down kernel gave each of 256 threads a 64-weight pair. 16 rows at k = 1152 is 288 pairs, so every pass ended with 32 threads working. 14 rows did more for a batch (n = 8 48.04 → 47.23 ms) than two rows per thread or decoding each weight once for all picks did. Those two helped elsewhere or were guesses. ([notes/2026-12-04-batch-segments.md](2026-12-04-batch-segments.md))
- **When the weights fit in cache, spread the tokens over workgroups instead of reusing the weights.** The loop controller's down kernel ran 16 workgroups that each walked the batch's tokens: 27.9 µs at 8 tokens. Batching its reductions only made it spill. Giving each token its own row of workgroups, the repeats read from cache, made it 13.1 µs. For 2048-token prefill the same change lost 1.5%, so it applies only up to batch size. ([notes/2026-12-04-batch-segments.md](2026-12-04-batch-segments.md))
- **A test of a phase wait must make the stale value wrong.** The fused controller's first test ran the two-launch version just before it into the same buffers. An up phase that did not wait for down read the previous run's identical `low`, and the test passed. Filling the intermediate with NaN before each run made the missing wait fail. ([notes/2026-12-04-batch-segments.md](2026-12-04-batch-segments.md))
- **LDS in a kernel can turn its global loads into flat loads.** Staging the Q6_K inputs in LDS made the compiler read the weights with `flat_load`, which also wait on the LDS counter, and the kernel lost 40 GB/s at T = 2. `__builtin_assume(!__builtin_amdgcn_is_shared(p) && ...)` did not survive an array of row pointers; pointers in `address_space(1)` (C-style cast only) did. Check the ISA for `flat_` after adding LDS. ([notes/2026-12-04-batch-segments.md](2026-12-04-batch-segments.md))
- **The host's sampler can cost as much as a fused kernel saves.** libm's double `exp`, one a token over a 262144-token vocabulary, took 0.94 ms of a 1.22 ms draw: 1.4 ms of NemoChonk's 30.5 ms sampled token, and a drafted round samples each row of its batch. An `exp` of the sampler's own for x <= 0 (2^k times a Taylor series, no call or branch, within an ulp of libm's), in loops that vectorize, made a draw 0.16 ms; sampled plain decode 32.8 to 34.1 tok/s, drafted on code 50.0 to 55.4 at temperature 0.7 ([notes/2026-12-18-sampler-and-drafts.md](2026-12-18-sampler-and-drafts.md)).
- **A launch costs more after a long kernel.** The next kernel starts ~2.1 µs after one under ~60 µs ends, and 6.6 µs after a 100-500 µs one (11.2 past ~750 µs) under the profiler. Without the profiler it is ~1.7 against ~4-5.5 µs. LDS, grid shape, registers and bytes written do not change it. Launches to remove first are the ones that follow the MoE kernels. ([notes/2026-12-04-batch-segments.md](2026-12-04-batch-segments.md))
- **Fusing a wide elementwise kernel into a per-channel one can lose its parallelism.** One thread per channel doing every token's 8 loads in turn ran in 9 workgroups and was slower than the two launches; a wave per token for that phase fixed it. ([notes/2026-12-04-batch-segments.md](2026-12-04-batch-segments.md))
- **Tie a kernel's counter lines to the size of their allocation at compile time.** Adding a third phase to the fused controller put its counter one line past the 64 words allocated. The word started non-zero, the reset never happened, and the next launch spun forever. A static_assert now ties the lines used to `RF_INKLING_CONTROL_COUNTERS`. ([notes/2026-12-04-batch-segments.md](2026-12-04-batch-segments.md))
- **An FP32 tile kernel that reads LDS and then waits on each read runs at LDS latency.** The prefill controller's down kernel issued a `ds_load` and an `s_waitcnt lgkmcnt(0)` before every 8 FMAs. With few waves per SIMD (32-64 workgroups), loading 16 k's into registers before their products took it from 0.52 to 0.48 ms. Summing each tile's products before adding them to the total kept its error near the batch kernel's: one float over 2304 products was 1e-5 off. ([notes/2026-12-04-prefill.md](2026-12-04-prefill.md#the-loop-controllers-as-tiled-products))
- **`v = in ? p[i] : 0` can become a branch per load, and a pointer from the kernel arguments is then reloaded and waited for in each branch.** The depth mix read its states that way: 36 serialized `s_load_b64` + `s_waitcnt lgkmcnt(0)` for 4 states, ~1.8 µs a state. Clamping the index (`p[in ? i : 0]`) and selecting the value after made all loads go out together; with the norm's weights loaded up front too, the normed mix went 7.2-12.8 → 4.3-9.2 µs and a decode token 19.33 → 19.08 ms. Look for `s_load` followed by `s_waitcnt lgkmcnt(0)` inside a kernel's load phase. The Markov pick had the vector form: each conditional 2-byte scale load waited on (`s_waitcnt vmcnt(1)`) before the next row pair's loads; unconditional loads took it 327 → 276 µs ([notes/2026-12-04-batch-segments.md](2026-12-04-batch-segments.md#the-markov-pick-loads-up-front-2026-12-05)). Issuing loads early has a catch: `vmcnt` counts in order, so a later wait for anything loaded after them (q into LDS before a barrier) waits for them too. In the attention kernel early value loads paid only with 128+ workgroups; with 8-40 they were slower ([notes/2026-12-04-long-context-attention.md](2026-12-04-long-context-attention.md#values-loaded-with-the-keys-2026-12-05)). ([notes/2026-12-04-mix-kernel.md](2026-12-04-mix-kernel.md#later-every-load-up-front-2026-12-05))
- **A prefetch the compiler can move is not a prefetch.** Loads issued a block ahead into registers came out of the compiler sunk past the block's products, to just before the barrier that waits for them; `__atomic_signal_fence(__ATOMIC_SEQ_CST)` after them (a compiler-only fence) keeps them in place. Issue them after a barrier, not before one: `__syncthreads` is a workgroup-scope fence, which in WGP mode waits `vmcnt(0)`. And casting an f32 product to f16 can become one `v_fma_mixlo_f16`, a single rounding that differs from f32-then-f16 on ties; `__asm__("" : "+v"(x))` on the f32 keeps the two roundings (the contract pragma does not) ([notes/2026-12-04-prefill.md](2026-12-04-prefill.md#the-inputs-f16-a-block-ahead-2026-12-05)).
- **Consecutive tokens share experts.** On greedy decode of real text, the distinct experts of n consecutive tokens are 76% of the 8n picks at n = 2, 57% at n = 4 and 41% at n = 8. A batch that reads each distinct expert once reads that much less expert weight. NemoChonk Nano (10 of 512 experts) is alike: 86% at n = 2, 71% at n = 4, where random picks would give 99%; grouping a batch's experts took its drafted decode from 52.2 to 55.3 tok/s on code ([notes/2026-12-18-nemochonk-batch-experts.md](2026-12-18-nemochonk-batch-experts.md)).

### 3.2 Confirmed by a golden dump

A CPU-backend run of llama.cpp (commit `35121471409d`, stock Q4_K_M, `tools/golden.sh`) agrees with section 2:

- Visits run in cache-slot order 0–17, 24–47, 18–23, which is prelude, core pass 0, passes 1 and 2, then coda.
- The residual stream is 2304 wide.
- 8 distinct experts are chosen out of 128, and their normalised weights sum to 1 before the ×8 scale.
- The logits are 200058 wide (padding dropped) and lie within the ±30 soft cap.
- 8 visits per token multiply Q and R by τ, matching the 8 global-attention visits.
- The prompt "The capital of France is" continues greedily as " Paris.".

The CPU path uses an F16 KV cache and flash attention, so the golden K and V go through F16 rounding.

The CPU path also quantizes the input vector of every quantized matrix product to 8 bits first: to Q8_K (an f32 scale per 256) for Q4_K weights, and to Q8_0 (an f16 scale per 32, rounded half-to-even on x86) for Q8_0 and Q5_0. llama.cpp's HIP backend quantizes it to Q8_1. Measured over a whole dump ([notes/2026-12-03-gguf-reader-and-golden-moe.md](2026-12-03-gguf-reader-and-golden-moe.md)):

- With the input rounded the same way (`rf_ggml_round_input`), rifosh's dequantizers and kernels reproduce `ffn_moe_gate_up` and `ffn_moe_down` to about 1e-7 of Σ|w·x|.
- With the input kept in f32, as rifosh's kernels take it, the expert outputs differ from llama.cpp's by 0.6% RMS (gate+up) and 1% (down). That is llama.cpp's quantization error, not ours.
- `ffn_moe_situ` is exactly `4 tanh(g/4) · sigmoid(g) · 25 tanh(u/25)`, bit for bit.

The whole forward pass reproduces the dump op for op ([notes/2026-12-04-whole-model.md](2026-12-04-whole-model.md)):

- **Teacher forcing.** Each traced tensor is replaced by llama.cpp's before the next op runs, with the input rounding emulated. Every op of all 336 visits (global layers, loop controllers and the output included) then matches to ~1e-7 relative.
- **Rounding flips.** An input within ~1e-7 of a Q8 rounding boundary can round the other way and move its matmul by up to ~1e-3. These flips compound over 48 visits, so a free-running pass cannot match exactly in either mode. The logits end 2.4% (rounded inputs) or 5% (f32 inputs) from llama.cpp's.
- **Over 1714 steps, past 1024 positions** ([notes/2026-12-04-long-golden.md](2026-12-04-long-golden.md)). Fed llama.cpp's tokens, rifosh picks llama.cpp's token at every step but near ties. Every disagreement had a llama.cpp margin below 0.61, in f32 and with the rounding alike, so f32 costs no fidelity. The logits that carry probability are off by ~0.1 on average (probability-weighted) and by at most ~3.7. Far down the top 16 a logit can be off by ~10, so the tail is no measure.
- **The window layers barely use their oldest keys.** Dropping the oldest 256 of the 1024 changes 2 tokens in 1200. An end-to-end check against llama.cpp sees a window bug only as a ratio: the error past position 1024 against the error before it on the same text. The ratio rises from 0.93 to 1.29 when the oldest 8 keys are dropped. Greedy tokens still match.
- **Attention Q stays f32.** The dump used flash attention, which keeps Q in f32. Rounding Q to f16, as the non-flash path does, is 100× further off. K and V are f16 in the cache. NemoChonk's dump agrees: f16 Q 1.6e-4 off, f32 2.7e-5 ([notes/2026-12-18-nemochonk-forward.md](2026-12-18-nemochonk-forward.md#what-it-took)).
- **A Q8_0 block of subnormals rounds to zeros.** Its amax is under ~4e-37, so 127 / amax is inf and x · inf is NaN; ggml's x86 code turns that into an int8 and multiplies by the f16 scale, which is 0. Squares of tiny activations make such blocks (NemoChonk's ReLU^2: `ffn_moe_out` NaN in 2 of 252 before `rf_round_input` and `rf_ggml_round_input` gave zeros; Q8_K the same).
- **ggml adds a row shorter than its vectors in float, fused.** `vec_dot_f32` with k = 3 (NemoChonk's read of its three streams) is `fmaf` in order from the first product; a double sum differed by an ulp here and there, and free running that grew to 6.5e-4 after one block, as Q8_0 rounding turns ulps into flips ([notes/2026-12-18-nemochonk-forward.md](2026-12-18-nemochonk-forward.md#what-it-took)).
- **Trace names.** On the first layer of each 6-layer block, the attention output is traced as `ffn_inp`; no `attn_out` exists there. `ffn_moe_weights_norm` is traced before the ×8 scale.

Two traps in making the dump:

- With a ROCm device present, llama.cpp puts the weights in the ROCm host buffer even at `-ngl 0`. They are not repacked for the CPU, and by default (`op_offload`) the scheduler sends some ops to the GPU. `tools/golden.sh` turns op offload off; a dump made with it on was not purely CPU and differed by up to 1e-3 relative within four layers.
- **The MoE input (`ffn_norm` times the normed residual) is an unnamed graph node.** The dump tool writes each dumped matrix product's input as `<name>.src1` so that it can be compared.

### 3.3 Muse Glimmer 1.5 (NVFP4, SWA rings, and ViT-G/14, 2026-12-22)

- **1 wave per row beats 8 lanes/row on dense NVFP4 matvec.** An 8-lanes-per-row NVFP4 matvec (4 disjoint rows/wave, 36 B/row/iter) ran at `160.5 GB/s` on FFN shapes (`10.34 tok/s` plain decode on 30B); moving to 1 wave/row (32 lanes/row, 8 consecutive 36-byte blocks = 288 contiguous bytes/iter of one row, branchless FP16 UE4M3 + `plus_1024`) jumped to `217–221 GB/s` (`13.78 tok/s` plain decode, ~`225 GB/s` end-to-end effective model bandwidth, 0 scratch).
- **SWA ring capacity must include the maximum prefill chunk.** When `qk_norm_rope` writes all `n` tokens of a prefill chunk (`n <= 512`) into the SWA ring before flash attention reads `[pos0 - W + 1 .. pos0 + n - 1]`, a ring sized `W + batch` (`2064`) clobbers slots still needed by token `pos0`. Sizing `ring_cap = W + prefill_max` (`2048 + 512 = 2560`) fixes it with negligible VRAM cost (`~40 MiB` across 39 SWA layers).
- **llama.cpp's CPU `GGML_TYPE_NVFP4` dot product rounds inputs to `GGML_TYPE_Q8_0`** (`ggml_vec_dot_nvfp4_q8_0`). Emulating `RF_Q8_0` input rounding under `--llama-rounding` drops Muse Glimmer's teacher-forced `result_output` error from `3.5e-3` to `2.22e-7` (`KL = 8.68e-13`).
- **RDNA3 WMMA attention boundary tiles must mask out-of-range V rows before multiplying.** With `pv` softmax weights padded to `0.0` for `k >= k_end`, any `NaN`/`Inf` in uninitialized/out-of-bounds `V` cache entries still produces `0.0 * NaN = NaN` in `v_wmma_f32_16x16x16_f16`. Zeroing `vf` lanes with `k >= k_end` prevents `NaN` propagation on partial boundary tiles.
- **Muse Glimmer 1.5 ViT-G/14 activations exceed FP16 range in deep layers.** Layer 49 reaches `max_abs = 195,437` (`3×` FP16 max) on `test-1.jpeg`, so `ffn_down`, `mm_1`, and `mm_2` require native BF16 WMMA (`x_bf16 = true`). Still images sum both temporal Conv3d patch tensors (`v.patch_embd.weight + v.patch_embd.weight.1`), and `v.position_embd.weight` interpolates with `GGML_SCALE_MODE_BILINEAR` (no `align_corners`, `pixel_offset = 0.5f`, no `w/h` swap).
- **NVFP4 `gemm_dense.hip` tile sizing differs between decode (`T <= 16`) and prefill (`T > 16`) (2026-12-26).** For `T <= 16` WMMA16, barrier-free direct global `X` loads thrash L0 on `FF = 19968` (`1.24 → 2.95 ms`) and `BK = 64` loses (`1.59 ms`); keeping `BK = 256` with LDS prefetch + 128-bit LDS loads stays at `1.235 ms`. For prefill (`T > 16`), halving `BK` to `64` with adaptive `TokTiles = 4/8` (`128 tok/WG`, 18.4 KB LDS) beats `BK = 128, TokTiles = 4` (`14.41 ms`) and cuts `muse.nvfp4_ffn_t512_ms` from `14.27 → 11.91 ms` (-16.5%, NVFP4 prefill `487.5 → 568.5 tok/s`).
- **Packed 4-bit Global NoPE KV and L0-streamed Q in 16-row GQA (2026-12-26).** Symmetric INT4 per-32 FP16-scale quantization of Muse's 13 Global NoPE KV layers shrinks Global KV `3.56×` (`512 → 144 B/row`, `1.66 → 0.47 GiB` at 128K) while matching llama.cpp CPU F16 greedily on the 2659-token SWA golden test (`worst KL = 0.00675`). In 16-row `gqa16_wmma_split16_kernel` (2 tokens/wave), holding `qf0[8]` in registers alongside two `out_acc[8]` hit `255 VGPRs` (`0.50 ms` at 32K); streaming both `qp0` and `qp1` through L0/L2 dropped VGPRs below the warning threshold and cut 32K Q4 GQA to `0.428 ms` (`-26.2%` vs F16 `0.58 ms`). ([notes/2026-12-26-muse-perf-and-serving.md](notes/2026-12-26-muse-perf-and-serving.md))

### 3.4 EXL3 on gfx1151 (2026-12-24)

- **In-register DPP + 8-`ds_bpermute` B transpose beats LDS staging by >3×.** Replacing warp-private `sm.b` LDS staging + `s_waitcnt lgkmcnt(0)` with unconditional `__shfl` in `b_frag_from_dq` first cut `ffn_3p5_t512` from `45.8 → 21.5 ms`; pairing adjacent even/odd lanes via unconditional 1-cycle VALU DPP `quad_perm` (`__shfl_xor(..., 1, 32)`) before 8 `ds_bpermute` (halving DS pipe traffic), combined with adaptive `MTILES = 2/4/8` prefill and 3-word half-integer loads, dropped `ffn_3p5_t512` to `12.96 ms` (beating NVFP4 `14.71 ms`) and `gate_4p0_t512` to `4.01 ms` (`34.2 TFLOP/s`), with 0 bytes of scratch (`bench_exl3`, `release`, 2026-12-24). Note: `__shfl_xor` must be invoked unconditionally outside lane-parity branches so EXEC masking does not zero partner lanes.
- **Barrier-free L0/L2 WMMA16 for `T <= 16`.** Eliminating `sm.a` LDS and all K-loop `__syncthreads()` in `exl3_wmma16_*` and reading active token rows directly with 128-bit `half8` loads (guarded by `l16 < tokens`) cut `ffn_3p5_t16` from `1.48 → 1.07 ms` (beating NVFP4 `1.24 ms`) and lifted Muse 30B DFlash-2 from `142.5 → 183.5 tok/s` (+28.8%, beating NVFP4 `176.0 tok/s`).
- **Unified single-loop MoE GEMM vs multi-template dispatch and fused SwiGLU LDS limits.** Inlining four separate `MTILES = 1..4` template instantiations inside one `exl3_moe_gemm_kernel` inflated VGPRs to `211`; unifying into one K-loop with uniform `count > 16/32/48` guards dropped VGPRs to **`102`** (`9.2 KB` LDS = 6 WGs/CU, 0 scratch), enabling `rf_exl3_moe_pack64` to coalesce adjacent expert tiles up to 64 picks/WG. A fused `gate+up+SwiGLU` prefill kernel at 32 picks/tile needed 20.8–24.7 KB LDS (2–3 WGs/CU) and ran slower than `pack64` + `rf_exl3_moe_gemm_dual`.
- **Full-rate 16-bit codeword hash (`v_pk_mul_lo_u16` + `v_mad_u32_u16`) and 4× k-tile prefetch.** On RDNA 3.5, 32-bit `v_mul_lo_u32` is quarter-rate; splitting the 16-bit EXL3 state multiply into two full-rate packed/16-bit instructions plus `__builtin_amdgcn_sad_u8` / `sad_hi_u8` for MUL1 and 4× k-tile prefetch across all bitrates (including 7/8-bit) reaches `207.5 GB/s` on `gate_3p5_t1` and `236.1 GB/s` on `head_8p0_t1` (`98.4%` of the 240 GB/s bus, `bench_exl3`, `release`, 2026-12-24).
- **Narrow (`N < 4096`) bit-invariant projections and narrow MoE groups need split-K + absorbed `had_out`.** Routing `n_blocks < 32` dense projections through 4-token split-K `fdot2` and narrow long-K MoE experts (`n_blocks <= 12 && k_tiles >= 64`) through split-K=4 grouped `fdot2` with deferred output $H_{128} \cdot \text{svh}$ absorbed inside `swiglu_had128_in` preserves exact batch-invariance while saturating all 40 CUs, lifting Inkling plain decode `47.2 → 54.3 tok/s` (+15%, beating Q4_K_M `51.8`), Inkling DSpark `T = 1` base `46.5 → 52.4 tok/s`, and Qwen4 MTP/DFlash2 `T = 1` base `47.3 → 52.0–52.6 tok/s`.
- **Qwen4 EXL3 plain decode byte budget (`3.17bpw_h4_ng8` vs Q4_K_M).** Because Qwen4's EXL3 checkpoint uses 7 bpw for dense mixers/shared experts (`1,240 MB/tok`), plain decode reads **2,599 MB/tok** vs Q4_K_M's **2,296 MB/tok** (+13.2%); at `55.6 tok/s`, EXL3 sustains higher end-to-end effective bandwidth (`144.5 GB/s` vs `140.8 GB/s`) and beats Q4_K_M by +10.4% (MTP `176.7` vs `160.1`) to +24.4% (DFlash2 `241.9` vs `194.4`) on speculative decode where dense reads amortize and 3-bit MoE dominates.
- **Qwen4 GDN V-to-K head mapping differs between GGUF and HuggingFace/EXL3.** GGUF maps V-head `h` to K-head `h % 16` (permuted at conversion), whereas HF/EXL3 uses grouped GQA order `h / 2`. Selecting `k_head_grouped` inside `qwen4_deltanet.hip` avoids touching Hadamard-rotated EXL3 trellis matrices and matches GGUF drafter acceptance identically (`4.25` MTP, `6.88` DFlash2). ([notes/2026-12-24-exl3.md](2026-12-24-exl3.md))

### 3.5 NemoChonk Nano algorithmic roofline (2026-12-27)

- **Dense roofline (`active_bytes / DRAM_BW`) is a ceiling on kernel work, not on inference speed.** At `48 tok/s` plain decode on `MXFP4_MOE-Q4K`, rifosh already saturated ~90% of Strix Halo's ~212–230 GB/s bus. Breaking past it to `59.5 tok/s` plain and `75–106 tok/s` Tree-MTP came from algorithmic changes that eliminate DRAM bytes whose contribution is provably zero or provably irrelevant to the output: output-space pruning (RaBitQ LM-head screen), activation-space pruning (ReLU² column/pair-plane skipping), and draft/verify economics (1-bit sign shortlist + expected-value `VerifyPlanner`). ([notes/2026-12-27-nemochonk-roofline.md](2026-12-27-nemochonk-roofline.md))
- **Output-head screening decouples LM-head precision from decode speed.** A rotated 1+2-bit RaBitQ sketch (`~194 MiB`, `8.3256σ` / `2^-50` bound) skips >99.9% of exact rows on the `262,144 × 3,072` LM head for greedy and `min_p`-only sampled passes (`rf_sample.c` applies `min_p` before temperature), cutting ~660 MB/tok to ~110 MB/tok (`48.0 → 55.0 tok/s`, +14.6%) with 0-ULP parity. Because exact matvec touches <0.1% of rows, keeping the LM head at `Q6_K`/`Q8_0` has near-zero runtime cost.
- **Activation sparsity only wins when the sparse layout avoids bit-width expansion.** NemoChonk's ReLU² zeroes ~85–90% of FFN intermediates, but expanding 4.5-bit `Q4_K` `down_shexp` into 8.5-bit `ColQ8` broke even at `T=1` and regressed at `T=5`. Restricting `ColQ8` to lossless `Q8_0` down layers + the 4 ultra-sparse `12288`-wide dense FFN layers, while repacking MXFP4 routed `down_exps` *in place* into pair-planes (`0` extra VRAM, ~75% pair-planes skipped, 0-ULP batch-invariant across group sizes 1–5), lifted plain decode `55.0 → 59.5 tok/s` (`MXFP4_MOE-Q4K`) and `37.0 → 44.4 tok/s` (`Q8_0`).
- **Full-vocab 1-bit sign shortlists beat truncated draft vocabularies.** Replacing the `32k + 8k` draft-vocab truncation with a single-pass 51.4 MiB 1,536-col 1-bit sign shortlist over all 262,144 tokens (shared across beam-2 Tree-MTP frontiers) + exact `GatherGemv` on top 2,048 candidates lifts acceptance ~6–8 pp while cutting draft-head cost 2–4×; pairing it with a logistic expected-value `VerifyPlanner` lifts Tree-MTP sampled prose `54.6 → 75.0 tok/s` (+37.3%) and greedy verbatim edits `74.9 → 105.7 tok/s` (+41.2%).
- **0-ULP wave-local Gated Delta Rule prefill (`delta_prefill_kernel`)**: matching single-token `delta_kernel` bit-for-bit across 4k chunks requires matching both the 4-part `pair_sum` L2 norm order and exact left-to-right 4-lane shuffle reduction `((p0 + p1) + p2) + p3` (avoiding butterfly XOR reordering). Together with 4,096-token chunks (`RF_MOE_SORT_MAX_PICKS = 40960`), fused `rf_moe_gemm_mxfp4_relu2_f16` (`groups = 2`), and dense/sparse MQA split at `IDX_TOP_K = 2048`, 8k prefill rose `1,174 → 1,304 tok/s` (+11.1%). Increasing `RF_MOE_TILE` from `32` to `64` did *not* help (`1271.9` vs `1273.0 tok/s`) because `acc[2][4]` cut occupancy on `moe_gemm_down_paired_kernel`.
- **Pre-ReLU² screening on routed `up_exps` (`nemochonk_up_screen.hip`)**: `88.6%` of routed `up_exps` entries are `<= 0` and `98.4% <= 0.50` (`> 0.50` carries `98.5%` of ReLU² energy), whereas true post-attention `up_shexp` is much denser (`52.3% <= 0`) and shared across verify tokens. On GPU, in-place MXFP4 bit-plane cascades failed (`2.58–2.70 ms` vs `2.40 ms` raw) due to 24 per-32 block rescales, while RaBitQ 1+2-bit Walsh-Hadamard `3 × 256` (one scale per 768 weights, `10.94 GiB` across 28 layers, `z1=z2=1.2, tau=0.25`, `mean KL = 0.0046`) runs `1.48×` at `T=1` (`1.62 ms`) and `1.40–1.41×` at `T=5..6`, lifting plain decode `59.5 → 64.2 tok/s` and Tree-MTP verbatim edits `105.7 → 116.6 tok/s`. Two GPU pitfalls in Pass 2: (1) dynamic LDS staging (`17.3 KB` at `T=5`) collapsed CU occupancy to 2 waves/SIMD — reading `x` + `query` directly via the 32 KB L0 cache with `0 B` LDS + `#pragma nounroll` (`95 VGPRs`) beat it by `0.8–1.2 ms` at `T=5..6`; (2) grouping Pass 2 into 32 B multi-pick items caused 4-sub-wave divergence and regressed live Tree-MTP (`90 → 81 tok/s`), whereas 16 B items emitted consecutively per expert let L2 absorb reuse cleanly. ([notes/2026-12-27-nemochonk-up-screen.md](2026-12-27-nemochonk-up-screen.md))
- **Lossless column-major `ColQ4K` (`nemochonk_sparse.hip`, 2026-12-28)**: packing 2 adjacent rows per byte (`qs[col][rows/2]`) + SoA super-block headers (`hdr[sb][4][rows]`, exact 4.5 bpw) gives 1-column skip granularity without `Q4_K → Q8_0` expansion, beating `row_q4k` on `down_shexp` up to `75%` active (`1.17` vs `1.36 ms` at `T=1, 48%`) and `ColQ8` on `dense_down` (`0.181` vs `0.236 ms` while saving `79.5 MiB` VRAM). Key kernel lessons: (1) straight-line unrolled 16-col prefetch (`64×4, 16 slots`, 55–82 VGPRs) beats wave-ballot `ctz` loops (`1.17` vs `1.58 ms`) by avoiding serial bit-scan dependency chains; (2) handling `T = 5..8` in a single weight pass (`#pragma nounroll` 4-col chunks, 0 scratch) avoids reading `down_shexp` + `latent_up` twice on Tree-MTP verify batches (`-4.4 ms/pass` vs `t0 += 4` tiling). ([notes/2026-12-28-nemochonk-col-q4k.md](2026-12-28-nemochonk-col-q4k.md))
- **Wide sparse MoE verify vs WMMA crossover, NVFP4 DFlash2, WY-WMMA GDP prefill, and role-aware `Q3_A` (2026-12-28)**:
  - *Sparse GEMV beats dense WMMA through `T = 14`*: after `up_screen`, `ColQ4K`, and pair-plane `down_exps`, single-group exact sparse GEMV (`T = 1..16`, `RF_NEMOCHONK_MOE_MAX_PICKS = 160`) beats dense FP16 WMMA up to `T = 14` (`66.2 vs 69.9 ms`, crossover at `T = 16`), with `T = 7` (`4.95 ms/tok`) as the single-pass dense + single-group MoE sweet spot. ([wide-batch](2026-12-28-nemochonk-wide-batch-and-mtp-screen.md), [dflash2](2026-12-28-nemochonk-dflash2-nvfp4-and-wmma.md))
  - *Chunkwise parallel WY-WMMA GDP prefill (`nemochonk_delta_wy.hip`)*: 2-stage 10-bit F16 WY-WMMA (`CT = 16, M = 48, TILE_CHUNKS = 16`, 13.3 MiB MALL-resident scratch, `grid = (heads, nc)` for L2 `mixed` sharing, 0 scratch) cuts 32-layer GDP prefill `2.97×` (`435.0 → 146.5 ms`, 4k prefill `+12.7%` to `1,529.8 tok/s`, 8k `+11.0%` to `1,486.7 tok/s`) while holding golden `KL = 1.03e-8` (100× tighter than `1e-6`, making 21-bit Dekker WY unnecessary). Real 2048-token prefill has `86.7%` elementwise ReLU² zeros and `46.3%` all-zero single K-columns across 32 picks, but only `0.23%` all-zero 16-wide K-tiles — ruling out WMMA K-tile skipping. ([delta-wy](2026-12-28-nemochonk-delta-wy-prefill.md))
  - *Role-aware `Q3_A` (`nemochonk_q3a.hip`) & `0x3C003C00` FP16 `fdot2`*: `GDP q+k+v+gate` is 4.6–12× more 3-bit-robust than `up_shexp`, `MQA/O`, or `latent_down/up` (`mean_KL = 0.00168` from `Q8_0`, `32/32` top-1). Unpacking paired 3-bit weights directly into FP16 `[1.0, 1.875]` via `((u & 0x03800380U) | 0x3C003C00U)` and reading L1-cached `half2` inputs (avoiding 4-way LDS bank conflicts on `sub * 16`) beats `Q4_K` by `11–30%` across all `T = 1..8` with 0 scratch and 0-ULP batch invariance, lifting `MXFP4_MOE-Q4K` to `68.9 tok/s` plain / `107.6 tok/s` Tree-MTP / `89.3 tok/s` DFlash2 and stock `Q8_0` to `58.6 tok/s` plain / `99.4 tok/s` Tree-MTP. ([asymmetric-quant](2026-12-28-nemochonk-asymmetric-quant-and-q3a.md))
- **NemoChonk Round 2 & cross-model backports (2026-12-28..29)**:
  - *Deduplicated RaBitQ LM-head screen + exact softcap (`nemochonk_screen.hip`, `lm_screen.hip`)*: emitting deduplicated `(active_mask << 24) | row` across `T` tokens and staging `Q6_K` inputs in LDS cuts sampled `min_p` LM-head cost `-30%` to `2.45×`. Extending the screen to `k = 2048` (`2 × 1024` WHT) and `k = 2304` (`9 × 256` WHT) with exact inverse `softcap * atanhf(tanhf(lmax/cap) + margin/cap)` and float32 `tanh` saturation tie handling (`fminf(lmax, 8.5 * cap)`) gives 0-ULP bit-exact `+7.5%` to `+9.8%` decode and `+3.4%` to `+7.7%` drafted speedups on Inkling 2 Mini and Qwen4 35B-A3B. ([screen-dedup](2026-12-28-nemochonk-screen-dedup.md), [backports](2026-12-29-qwen4-inkling-backports.md))
  - *Micro-fusions vs HIP graphs on ROCm 10.2 `gfx1151`*: wave-only routing, folding `q3a_prep_x` into `hc_read_norm`, folding `alpha/beta` into `q3a_gdp_tokens`, and fusing `moe_weighted_sum_norm` / `kv_store` cut launches `758 → 650` and beat monolithic `hipGraphLaunch` (which regressed `-29.5%` to `-52.7%` at `T = 1` on ROCm 10.2). Never fuse a multi-WG FP64-heavy kernel (`hc_write`) into a 1-WG kernel (`hc_read_norm`). ([fusions](2026-12-28-nemochonk-fusions-and-graphs.md))
  - *0-ULP `f32` `Q4_K` scheduling beats `half2` `Q4_K`*: under ROCm 10.2 clang 24 (`-fno-offload-lto`), precomputing `sums[]` once per WG (`1` barrier instead of `2 × blocks`) + `R = 2` + `sched_barrier` reaches `144–196 GB/s` bit-exact `f32` across `T = 2..7` (beating L1 `half2` `fdot2` prototypes), lifting `q4_k_relu2` up to `+33.7%` at `T = 7` and NemoChonk Tree-MTP mean to `110.9 tok/s` (`verbatim_code 163.7`). Meanwhile `Q2_A` on `GDP q+k` (`mean_KL = 0.0271`) exceeded quality bounds and pair-deduplicated `up_screen` Pass 2 lost `-4%` to MALL/L2 reuse. ([venture10](2026-12-29-nemochonk-venture10-q4k-q2a-upscreen.md))
  - *Qwen4 WY-WMMA prefill crossover*: `CT = 16` WY-WMMA DeltaNet prefill (`8.25 MiB` MALL scratch, 0 extra VRAM) lifts 1024-tok prefill `+7.3%` (`1922.8 → 2062.7 tok/s`), while gating it at `n >= 64` preserves single-launch F32 speed and exactness on short chunks (such as resized vision prompts). ([backports](2026-12-29-qwen4-inkling-backports.md))

### 3.6 Continuous batching on Strix Halo (2026-12-30)

- **Existing speculative-verify kernels deliver continuous batching with zero `.hip` changes.** Packing `n_slots` sequences' tokens into one shared weight pass while looping per-sequence stateful ops (KV/SWA attention, DeltaNet/GDP recurrence, short convolutions, residual banks) scales B=4 aggregate decode **`3.15×`** on dense Muse NVFP4 (`13.6 → 42.9 tok/s`), **`2.60×`** on Muse+DFlash2 (`21.9 → 56.9 tok/s`), **`2.33×`** on NemoChonk (`55.3 → 128.6`), **`2.00×`** on Inkling (`43.7 → 87.2`), and **`1.80×`** on Qwen4 (`66.3 → 119.4`), while letting mid-turn 16-token sidecars finish in `0.37–1.55 s` instead of queuing behind a 200-token turn.
- **Engine capability fields belong on static `rf_engine_model` descriptors, not `open_model()`.** `rf_engine_open()` initializes `e->batch_max` and `e->cheap_verify` from `e->model->*` after `open_model()` returns; setting them inside `open_model()` silently left `e->batch_max = 0`, causing both the scheduler and `family_suite.c` to fall back to solo execution. `family_suite.c` now enforces `RF_REQUIRE(e->batch_max >= 2)`.
- **Non-blocking `POLLOUT` buffering must cover plain HTTP replies and pause `POLLIN` on backpressure.** A deaf pipelining client (`flood_without_reading`) blocks the event loop if `send_response_plain` calls blocking `send_bytes`, and half-closed offline fuzz sockets (`s->conns == nullptr`) must bypass `client_left` EOF cancellation so single-shot replay tests complete cleanly. ([continuous-batching](2026-12-30-continuous-batching.md))

### 3.7 Long-context NemoChonk DSA, sparse LM head, and async NVMe KV (2027-01-01)

- **Split-FP16 WMMA + per-row INT8 `idx_k` breaks the long-context DSA bottleneck.** Scalar F32 `index_score` is compute/shuffle bound at `T = 4..7` (`8.8 ms` at 196K `T=7`). Splitting `q = q_hi + q_lo` into two-term FP16 WMMA (`16×16×16`, `< 1e-6` vs F32, 100% batch-invariant and tree bit-exact, `T = 1..8` in one pass) and quantizing `idx_k` from FP16 (`256 B/pos`) to per-row symmetric INT8 (`132 B/pos`, scale `>= 0` factored out once after `ReLU` and the 4-head sum) cuts 196K `T=4..7` `index_score` by `2.88×–3.86×` (`5.37 → 1.62 ms` at `T=4`, `8.82 → 2.29 ms` at `T=7`) while keeping `test_nemochonk_dsa` exact on greedy tokens (`KL = 3.53e-7` prefill vs batches, `0.67%` top-k drift).
- **Parallel GPU radix top-k needs a 32K threshold and 2-level refinement at 196K.** Multi-WG `index_select_fast` regressed at 16K (`105 → 208 us`) from 4-kernel launch overhead (`sel_fast_min_pos = 32768`), and at 196K a single 11-bit top float bucket routinely exceeds `select_cand_cap = 5120`, falling back to single-WG DRAM (`2,050 us`). Adding a conditional GPU Pass 2 parallel 11-bit histogram on bits `20..10` cut 196K `T=4` select `1,752 → 611 us` (`2.87×`) with bit-exact tie-breaking and ascending index order.
- **Inline sparse survivor return removes full-vocab D2H/CPU scans on `min_p` turns.** Embedding a 256-row inline `(code, vals[T])` buffer (~9.2 KiB) inside `screen_scratch`'s existing 32 KiB header and sampling directly from sorted survivors matches dense `rf_sample*` bit-for-bit while bringing sampled `min_p` decode (`96.1 tok/s`) to parity with greedy (`96.3 tok/s`).
- **Synchronous end-of-turn NVMe KV saves must stay off the response path.** At 100K–200K context, flushing a `1–2 GiB` KV checkpoint before `[DONE]` consumed `8.8%` of wall time overall (`12–14%` at 200K). Flushing `[DONE]` first, capturing the state into host RAM, offloading NVMe writes to a background thread, and raising the periodic checkpoint delta from `256 → 8192` tokens cuts post-token tail latency to `0.0–0.1 ms` while preserving crash/restart restore. ([long-context-and-async-kv](2027-01-01-long-context-and-async-kv.md))

### 3.8 First-principles NemoChonk MTP, GDP tree verify, DSA prefill, and MoE bottleneck lessons (2027-01-01)

- **Terminal MTP blocks only need KV + indexer keys on historical tokens.** Because nothing stacks above MTP Layer 40, historical/catch-up tokens (`[0 .. n_wait - 2]`) only need `wk + wv + index_k` + Q4/INT8 cache writes; skipping `wq`, DSA, MQA, `wo`, and the `1.6 GiB` 512-expert MTP MoE on prefix tokens and catching MTP up eagerly at the end of `forward_prompt` lifts 4K–32K drafted decode by `1.62×–1.96×` (`115.2 → 225.7 tok/s` at 32K) and plain decode by `+12–29%`.
- **Tree-verify recurrent state writes can be deferred via DFS + rank-1 delta logs.** Walking verify trees in DFS order keeps linear parent→child GDP states in registers, and logging compact `(k_hat, g, delta)` tuples (`2,320 B/head` vs `65,536 B/head` full state, `28×` smaller) for depth `>= 2` nodes avoids writing `40 MiB/node` for rejected branches while replaying `keep >= 3` across all 32 layers in a single `0.35 ms` kernel launch.
- **MoE `3072 → 768 → 3072` latent bottlenecks cannot take data-free 3–4 bit quantization under speculative decoding.** Unlike overcomplete `3072 → 8192` `GDP q+k+v+gate` (`Q3_A`), `ffn_latent_down/up` is a `4×` linear bottleneck shared by all 512 experts. Even Hadamard-rotated `3.50-bpw HQ3_A` (LS scale) and `4.50-bpw HQ4_A` shift logits enough against a frozen `Q8_0`-trained MTP drafter to lose `0.08–0.26 tok/pass` (`~1.0–2.5 ms/tok`), outweighing a `0.34 ms` DRAM saving. Lossless `0-ULP` fusion (`router_bf16` + `Q8_0 latent_down` in one `320`-WG launch) wins without touching acceptance.
- **On `gfx1151` (20 WGPs / 40 CUs), multi-row `R >= 2` GEMV starves `<= 1024`-row matrices and LDS staging loses at `T <= 4` when vectors fit in `32 KiB` L1 TCP.** Launching `8` waves × `R = 2..4` on `512`-row BF16 routers produced only `16–32` WGs (`router_bf16_t4`: `598 → 1589 µs`), whereas `4` waves × `R = 1` (`128 + 192 = 320` WGs = `100%` of `gfx1151` WG slots) keeps every CU busy. Similarly, staging `3–12 KiB` `routed_x` in LDS at `T <= 4` adds 87 barriers/pass for data already resident in L1 TCP; gating LDS staging and 1-float/lane 16-col wave-ballot `ColQ4K` at `T >= 5` accelerates wide verify trees without slowing `T <= 4`.
- **4-WG/WGP 13-bit radix select + in-wave `8×8` byte butterfly MXFP4 transpose unlock prefill occupancy.** Shrinking long-context prefill `index_select` from 1024 threads / `36.9 KiB` LDS (`1` WG/WGP) to 256 threads / `32 KiB` LDS (`4` WGs/WGP, `float4` 13-bit + conditional 10-bit sub-bin Pass 1) and sparse prefill MQA from `49.8 KiB` (`2` WGs/WGP) to `25.7 KiB` (`5` WGs/WGP) cuts `dsa_pref_96k` `-42.5%` (`116.86 → 67.22 ms`, `1.74×`), while replacing `144` strided byte loads in `rf_moe_gemm_mxfp4_paired` with `8` coalesced `uint2` loads + a 3-step `__shfl_xor`/`v_perm_b32` transpose lifts 4K–32K prefill to `1,567–1,605 tok/s`. ([first-principles](2027-01-01-nemochonk-first-principles.md))
