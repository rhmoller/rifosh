# Inference Optimization Fundamentals (2026-12-11)

A first-principles guide to optimizing LLM inference on Strix Halo (`gfx1151`, RDNA 3.5), grounded in the hardware numbers and refactored source layout of `rifosh`.

---

## 1. The Core Mental Model: The Roofline (Bytes vs. FLOPs)

Almost every optimization decision in LLM inference starts with one number: **Arithmetic Intensity (AI)** — how many math operations (FLOPs) you do per byte loaded from memory.

Every GPU has two ceilings:
- **Memory bandwidth ceiling** (how fast bytes come off RAM): on Strix Halo, **~240 GB/s** (`bench/bandwidth.c`).
- **Compute ceiling** (how fast the ALUs / matrix units run): on Strix Halo's WMMA FP16 units, **~47–50 TFLOPS** ([backlog.md](backlog.md)).

Divide compute by bandwidth to get the **machine balance point**:

```
50,000 GFLOP/s / 240 GB/s ≈ 208 FLOPs/byte
```

- If a kernel does **fewer** than ~208 FLOPs per byte loaded, the compute units sit idle waiting for RAM. You are **memory-bandwidth-bound**.
- If a kernel does **more** than ~208 FLOPs per byte loaded, RAM keeps up and the ALUs are saturated. You are **compute-bound**.

This splits LLM inference into **three distinct regimes**, which is why `rifosh` has three different kernel paths (`n == 1`, `n = 2..8`, `n > 8`, dispatched for dense Q4_K/Q6_K via `src/rf_linear.c`):

| Regime | Batch size (`T`) | What bounds it | Speed ceiling formula | How you make it faster |
|---|---|---|---|---|
| **Decode** | `1` token | **Memory bandwidth** (reading weights + KV cache) | `BW / bytes_per_token` | Read fewer bytes (quantization, sparse KV); stream at 240 GB/s; cut launch gaps |
| **Speculative verify** | `2..8` tokens | **Weight BW + Activation cache BW** | Still mostly weight BW, *plus* L1/vector cache pressure from reading `T` activations per weight | Share weight reads across `T` tokens; compute multiple output rows per activation load (`R = 2..4`); group shared MoE experts |
| **Prefill** | `64..2048` tokens | **Compute** (matrix units + dequantization ALU) | `TFLOPS / FLOPs_per_token` | Use matrix instructions (`WMMA`); tile inputs in LDS; minimize dequant instructions |

**Always calculate the physical ceiling first.** For Inkling 2 Mini Q4_K_M ([LEARNINGS.md](LEARNINGS.md) §3), one decoded token touches **3,262 MiB** of weights:

```
3.42 GB / 240 GB/s = 14.25 ms/token ≈ 70 tok/s ceiling
```

You can *never* beat 70 tok/s on plain decode without reading fewer bytes (e.g., smaller quant, or speculative decoding). Knowing the ceiling tells you immediately whether a kernel at 225 GB/s is basically done or a kernel at 90 GB/s has a 2.5× bug.

---

## 2. The 5 GPU Hardware Concepts That Actually Matter

You do not need to memorize all of GPU architecture to write fast kernels—90% of real-world inference optimization comes down to five concepts:

### 1. Waves (SIMT Execution)
On AMD RDNA 3.5 (`gfx1151`), threads don't run independently; they execute in lockstep groups of **32 threads called a wave** (NVIDIA calls this a "warp").
- A **workgroup** (block) is typically 4–8 waves (128–256 threads; `threads = 256` in `src/kernels/prim/reduce.h:59`).
- **Intra-wave communication (`__shfl_xor`) is nearly free** — lanes exchange registers directly with **no barrier** (see `wave_sum` / `wave_max` in `src/kernels/prim/reduce.h:19-33` and `wave_combine` in `src/kernels/inkling_draft.hip:484`).
- **Inter-wave communication (`__syncthreads()` + LDS)** stalls the whole workgroup. Replacing an 8-step LDS tree reduction with wave shuffles + 1 LDS step eliminates 7 barriers (though as [2026-12-11-phase2-ports.md](2026-12-11-phase2-ports.md) showed for `route_kernel`, always measure whether barriers are actually the bottleneck).
- **Divergence** happens when threads inside the *same* wave take different `if/else` paths: the hardware executes *both* paths serially with a mask.

### 2. The Memory Hierarchy & Register Spilling ("Scratch")
From fastest to slowest:
1. **VGPRs (Vector Registers):** Private to each thread. On `gfx1151`, a wave gets up to **256 VGPRs** shared across active waves on a SIMD.
   - **Rule #1:** Never spill registers. When a kernel needs more than 256 VGPRs (or indexes a local array with a runtime variable), the compiler puts values in **scratch memory** — which is actually slow DRAM. As [LEARNINGS.md](LEARNINGS.md) notes, *one* kernel spilling to scratch slows down subsequent kernels too because it pollutes DRAM traffic. That is why `tools/no_scratch.sh` exists.
2. **LDS (Local Data Share / Shared Memory):** ~64 KiB of fast on-chip SRAM shared by all waves in a workgroup. Used to stage input tiles (prefill GEMM, attention K/V, staged Q6_K) or reduce across waves.
3. **L1 / L2 Caches:** Hardware-managed caches. Small weights or reused activations sit here.
4. **Unified Memory / GTT (DRAM):** 120 GiB at ~240 GB/s.

### 3. Coalescing & Memory-Level Parallelism (Hiding Latency)
DRAM has huge latency (~hundreds of cycles), so GPUs stay fast by **having many loads in flight at once**:
- **Coalescing:** Adjacent lanes (`lane 0, 1, 2, ...`) should read adjacent addresses in memory so the hardware merges them into wide cache-line transactions, ideally 16-byte loads (`uint4` / `float4`).
- **Don't serialize loads:** Writing `v = in ? ptr[i] : 0` can make the compiler branch around each load and wait (`s_waitcnt`) before issuing the next. Clamping the index (`ptr[in ? i : 0]`) lets the hardware fire all loads together ([LEARNINGS.md](LEARNINGS.md)).
- **Watch `flat_load` vs `global_load`:** On AMD GPUs, `vmcnt` tracks global memory loads and `lgkmcnt` tracks LDS/scalar loads. A `flat_load` (generic pointer that *might* point to LDS or DRAM) forces waits on **both** counters. When a kernel uses LDS, qualifying weight pointers with `address_space(1)` forces `global_load` and avoids false stalls (`q6_k_global` / `q6_k_scales` in `src/kernels/prim/quant_blocks.h:268-278`, used by `matvec_q6_k_kernel` in `src/kernels/ops.hip:63-123`, gained +40 GB/s from this).
- **Occupancy vs. Oversubscription:** You want enough waves in flight to hide memory latency, *but* launching too many tiny workgroups on Strix Halo hurts bandwidth by ~12% ([LEARNINGS.md](LEARNINGS.md) §3.1) because concurrent streams thrash DRAM row buffers.

### 4. Launch Overhead & Kernel Fusion
Launching a GPU kernel isn't free. On Strix Halo / ROCm, back-to-back launches have a **~2–6 µs idle gap on the GPU** between kernels.
- 1 kernel gap = 2.5 µs (tiny).
- 800 launches per token × 2.5 µs = **2.0 ms of dead air** (over 10% of a 16 ms token).
- **Kernel fusion** combines consecutive small ops (e.g., `norm + RoPE + f16 store`, `matmul + activation`, or multiple projections sharing `k` into `segments_q4_k` in `src/kernels/moe_q4_k.hip:126`) into one launch. Fusion gives a **double win**: it removes the launch gap *and* avoids writing intermediate tensors out to DRAM and reading them right back.

### 5. Numerics & Hardware Quirks
- **FP64 (`double`) is slow on consumer GPUs:** `gfx1151` has very low double-precision throughput. When you need double-like summation accuracy (e.g. RMS norm sums matching `llama.cpp`), **compensated float summation (Knuth TwoSum / `pair_sum` in `src/kernels/prim/reduce.h:77-128`)** runs at FP32 speed with FP64 accuracy.
- **Matrix instructions (`WMMA`) run in FP16/BF16:** `v_wmma_f32_16x16x16_f16` multiplies two 16×16 FP16 tiles and accumulates into FP32 in a few cycles—~10× faster than scalar FP32 FMAs. That is why prefill converts inputs to FP16 (`rf_to_f16` in `src/kernels/gemm.hip:646`) and dequantizes weights directly into FP16 fragments (`src/kernels/prim/wmma_blocks.h` + `src/kernels/gemm.hip:55-116`).
- **Summation order changes greedy tokens:** Floating-point addition isn't associative (`(a+b)+c != a+(b+c)`). A 1-ULP difference in a router or logit near a tie can flip an expert or token. That is why `rifosh` uses `-ffp-contract=on`, teacher-forced golden comparisons, and KL-divergence checks (`--compare`) rather than blindly trusting "looks close enough".

---

## 3. Domain-Specific LLM Inference Concepts

Once the GPU mental model is clear, LLM optimization becomes four concrete techniques:

1. **Quantization (Shrink the Bytes)**
   - In decode, memory traffic is directly proportional to bits per weight: FP16 = 16 bits, Q8_0 ≈ 8.5 bits, Q6_K ≈ 6.6 bits, Q4_K ≈ 4.5 bits.
   - Block quantization (like GGUF's Q4_K: 256 weights per 144-byte block with per-sub-block scales/mins; see `src/kernels/prim/quant_blocks.h`) keeps accuracy high while cutting decode bytes ~3.5×.
   - *Tradeoff:* Decode gets ~3.5× faster; prefill gets harder because you have to **dequantize on the fly** inside the GEMM inner loop without letting bit-unpacking instructions starve the WMMA units.

2. **KV Cache & Attention Bottlenecks**
   - At short context (<4K), weights dominate decode. At long context (64K–512K), reading the KV cache dominates (e.g. Inkling's global layers read 32 KiB/key → +25 ms at 128K).
   - **GQA (Grouped Query Attention):** Multiple query heads share one K/V head, cutting KV bytes by the group ratio (3× in Inkling, 8× in Qwen4).
   - **Split-KV / Flash Attention:**
     - In **decode** (1 query vs 100K keys), 1 workgroup per head leaves 19 of 20 CUs idle. Split the keys into chunks across many workgroups, compute partial online-softmax `(max, sum, out)` per chunk, and combine them.
     - In **prefill** (`N` queries vs `N` keys), materializing the `N × N` attention matrix in DRAM costs `O(N^2)` memory and bandwidth. **Flash Attention** tiles Q, K, V in LDS/registers and uses **online softmax** (updating running max `m` and rescaling the running numerator/denominator as each K/V tile arrives) so the `N × N` matrix never touches DRAM.
   - **Sparse / Sliding-Window / Two-Tier KV:** Skip reading old keys that don't contribute (`src/kernels/inkling_tier.hip` 2-bit rotated codes, Qwen4 QSA indexer in `src/kernels/qwen4_attention.hip`, sliding windows).

3. **Mixture of Experts (MoE)**
   - Only a small fraction of weights are active per token (e.g., 8 of 128 experts → fast decode).
   - *Decode challenge:* Route dynamically on the GPU, then gather 8 non-contiguous expert matrices.
   - *Batch/Prefill challenge:* Across `T` tokens, many tokens pick the **same** experts (~50% overlap at `T=8`). Sorting/grouping picks by expert (`rf_moe_group` in `src/kernels/ops.hip` for batches, `rf_moe_sort` in `src/kernels/gemm.hip` into 32-pick tiles for prefill) lets you read each expert's weights **once** instead of `T` times.

4. **Speculative Decoding (Breaking the Bandwidth Ceiling)**
   - Plain decode is hard-capped at `BW / model_bytes`.
   - To beat the ceiling without losing accuracy, use a tiny **drafter** (DSpark, MTP, DFlash2) to guess `k` future tokens cheaply, then verify all `k+1` tokens in **one batched forward pass** of the big model.
   - Because reading the big model's weights for 5–8 tokens takes roughly ~1.5–2× the time of 1 token (not 5–8×), if the drafter gets ~4 tokens accepted, you get ~2× the throughput with **mathematically identical output distributions**.

---

## 4. The Optimization Workflow

Good inference work follows a tight measurement loop (modeled in [2026-12-06-audit.md](2026-12-06-audit.md) and [2026-12-11-phase2-ports.md](2026-12-11-phase2-ports.md)):

1. **Calculate the theoretical ceiling** (bytes read ÷ 240 GB/s, or FLOPs ÷ 50 TFLOPS).
2. **Profile to find where time actually goes** (`rocprofv3 --kernel-trace` for per-kernel times & launch gaps; `--pmc` for L2/DRAM counters). Optimize the biggest slice of wall time, not the prettiest kernel.
3. **Diagnose *why* the target kernel is below ceiling:**
   - Check `tools/no_scratch.sh` (register count & scratch spills).
   - Inspect disassembled ISA (`llvm-objdump`) for `flat_load`, serialized `s_load` + `s_waitcnt lgkmcnt(0)`, un-unrolled loops, or `v_mul_f64` (accidental FP64).
   - Run an ablation (e.g., remove the math keeping only loads, or read the same cache line repeatedly) to prove whether it is memory-bound, cache-bound, latency-bound, or ALU-bound.
4. **Make one small change, verify correctness first** (unit test vs CPU ref → golden dump / KLD), **then measure speed** (`tools/bench.sh` / `tools/alternate.py` / `bench/engine.c`, multiple alternating runs).
5. **Keep a notebook of dead ends.** Half of GPU optimization ideas sound great on paper and lose 3% on real silicon; recording *why* stops you from rediscovering them later (e.g., full-row unrolling dropping `qwen4_gate_up` to 93.7 GB/s in [2026-12-11-phase2-ports.md](2026-12-11-phase2-ports.md)).

---

## 5. Hands-On Study Path Inside This Repo

Work through these five areas in order:

1. **Memory bandwidth & basic primitives:** `bench/bandwidth.c`, `src/kernels/prim/reduce.h` (wave reductions, `pair_sum` TwoSum), and `src/kernels/prim/norm.h` (how a 40-line RMS norm hits the bus).
2. **Quantized decode matvec & cache pressure:** `src/kernels/ops.hip:39-123` (`matvec_q6_k_kernel`) alongside its decoder in `src/kernels/prim/quant_blocks.h:262-382`, plus `segments_q4_k` in `src/kernels/moe_q4_k.hip:126` (compile-time block-count specialization `<9, T>` and `<8, T>`). Together they show dequantization, `address_space(1)`, multi-row reuse `R`, and LDS input staging for batches.
3. **WMMA prefill GEMM:** `src/kernels/prim/wmma_blocks.h` (fragment layouts, `x_prefetch`, block decoders) and `src/kernels/gemm.hip:1-133` (`gemm_kernel`) alongside [2026-12-04-prefill.md](2026-12-04-prefill.md).
4. **Flash & Split-KV Attention:** `src/kernels/inkling_flash.hip` (285 lines — a full, compact WMMA Flash Attention kernel) and `src/kernels/inkling_attention.hip:563-798` (`load_early_values` through `attention_kernel`).
5. **Profiling & disciplined experimentation:** [2026-12-06-audit.md](2026-12-06-audit.md) and [2026-12-11-phase2-ports.md](2026-12-11-phase2-ports.md) — turning hypotheses into measurements, inspecting `flat_load` / spills in disassembly, and rejecting changes that don't move the clock.
