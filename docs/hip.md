# HIP in rifosh

Every GPU kernel in rifosh is written in **HIP**, AMD's C++ dialect for GPU programs. This
page explains HIP from the ground up, with rifosh's own code as the examples: how a kernel is
written, launched and compiled, how its threads are organised, where its data lives, and what
makes one fast on this GPU. For how the kernels fit into the engine, see
[How rifosh works](architecture.md).

- [1. What HIP is](#1-what-hip-is)
- [2. Host and device](#2-host-and-device)
- [3. Threads: grid, workgroup, wave, lane](#3-threads-grid-workgroup-wave-lane)
- [4. A first kernel](#4-a-first-kernel)
- [5. Launching from C](#5-launching-from-c)
- [6. Streams: the GPU runs behind the host](#6-streams-the-gpu-runs-behind-the-host)
- [7. Memory](#7-memory)
- [8. Working together: shuffles, LDS, barriers](#8-working-together-shuffles-lds-barriers)
- [9. Matrix instructions](#9-matrix-instructions)
- [10. What makes a kernel fast here](#10-what-makes-a-kernel-fast-here)
- [11. How it is built](#11-how-it-is-built)
- [12. Tools for looking inside](#12-tools-for-looking-inside)
- [13. A glossary for CUDA readers](#13-a-glossary-for-cuda-readers)

## 1. What HIP is

HIP is C++ with a few additions: a way to mark functions that run on the GPU, a syntax to launch
them, built-in variables that tell a thread who it is, and a runtime library to allocate GPU
memory and move data. It is close to CUDA by design, nearly name for name, so most CUDA knowledge
carries over. It is compiled by clang into code for one GPU architecture, here **gfx1151**: the
Radeon 8060S in the Strix Halo chip, of AMD's RDNA 3.5 generation.

rifosh uses HIP in a deliberately narrow way:

- **Kernels are HIP C++** (C++20), in `src/kernels/*.hip`.
- **Everything else is C23.** The engine, the models' host code, the server: none of it is C++.
- **The two meet through small `extern "C"` launcher functions**, declared in plain C headers
  (`rf_ops.h`, `rf_kernels.h`, `rf_dense_ops.h`, `rf_exl3_ops.h`, each model's `*_ops.h`).
  Host code calls the HIP *runtime* API (allocate, copy, synchronise) directly, but never sees
  device code.

## 2. Host and device

A HIP program has two sides. The **host** is the CPU running ordinary code. The **device** is
the GPU, running **kernels**: functions that thousands of threads run at once, each on its own
piece of the data.

```mermaid
flowchart LR
    subgraph host["host: CPU, C23"]
        fw["forward pass<br/>rf_qwen4_forward.c"] --> la["launcher<br/>rf_rms_norm(...)"]
    end
    subgraph hipfile["a .hip file, C++"]
        la2["extern #quot;C#quot; rf_rms_norm<br/>checks sizes, picks a variant"] --> k["launch rms_norm_kernel<br/>rows workgroups of 256"]
    end
    subgraph device["device: GPU"]
        q[("stream:<br/>a queue of work")] --> run["rows × 256 threads<br/>run the kernel"]
    end
    la --> la2
    k -->|"enqueue, returns at once"| q
    run <--> mem[("GPU memory<br/>weights, activations")]
```

The function qualifiers say where code runs:

| Qualifier | Runs on | Called from |
|---|---|---|
| `__global__` | device | host, by a launch: this is a **kernel** |
| `__device__` | device | device code: helpers inlined into kernels |
| (none) | host | host |

rifosh's device helpers live in `src/kernels/prim/` as `inline __device__` functions in headers,
so every kernel that needs a reduction or a quantized block decoder gets its own inlined copy.

## 3. Threads: grid, workgroup, wave, lane

A launch starts a **grid** of **workgroups** (CUDA: blocks). Each workgroup has the same number
of threads (rifosh: 256), runs on one compute unit, and its threads can share fast on-chip
memory and wait for each other. The hardware runs threads in groups of 32 called **waves**
(CUDA: warps): the 32 **lanes** of a wave execute the same instruction at the same time, each on
its own data.

![HIP's execution hierarchy and memory hierarchy on gfx1151](img/hip-hierarchy.svg)

A thread finds out who it is from built-in variables:

| Variable | Meaning |
|---|---|
| `blockIdx.x` | which workgroup of the grid |
| `blockDim.x` | threads a workgroup (256) |
| `threadIdx.x` | which thread of the workgroup, 0-255 |
| `threadIdx.x / 32` | which wave of the workgroup, 0-7 |
| `threadIdx.x % 32` | which lane of the wave, 0-31 |

Two consequences shape every kernel:

- **Lockstep.** If lanes of one wave take different sides of an `if`, the wave runs both sides,
  each with the other lanes switched off (**divergence**). Branches that split whole waves are
  free; branches that split lanes cost both paths.
- **Many waves in flight.** A memory load takes hundreds of cycles. A compute unit hides that by
  switching to another wave while one waits, so it needs several resident at once (up to 32 a
  compute unit here). How many fit, the **occupancy**, depends on how many registers and how much
  LDS each wave uses.

## 4. A first kernel

The F32 matrix-vector product, `y = W x`, from `src/kernels/ops.hip`. One wave computes one row:
each lane multiplies a strided part of the row, then the 32 partial sums are added together.

```cpp
// One wave per row.
__global__ __launch_bounds__(threads) void matvec_f32_kernel(const float *weights, uint32_t rows,
                                                             uint32_t k, const float *x, float *y)
{
    const unsigned row = blockIdx.x * waves_per_group + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    if (row >= rows) {
        return;
    }
    const float acc = matvec_f32_row(weights, k, x, row, lane);
    if (lane == 0) {
        y[row] = acc;
    }
}
```

And the row itself, from `src/kernels/prim/reduce.h`:

```cpp
inline __device__ float matvec_f32_row(const float *weights, uint32_t k, const float *x,
                                       unsigned row, unsigned lane)
{
    const auto *w = reinterpret_cast<const float4 *>(weights + static_cast<size_t>(row) * k);
    const auto *in = reinterpret_cast<const float4 *>(x);
    float acc = 0.0f;
#pragma unroll 6
    for (unsigned i = lane; i < k / 4; i += wave) {   // lane 0 reads float4 0, 32, 64, ...
        const float4 a = w[i];
        const float4 b = in[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return wave_sum(acc);                             // the 32 partial sums, added (section 8)
}
```

Five things to notice, all typical:

- **Index arithmetic picks the work.** `blockIdx` and `threadIdx` decide the row and the slice of
  it. There is no loop over rows: the grid is the loop.
- **Lanes read neighbouring addresses.** In one step, lanes 0-31 read 32 consecutive `float4`s,
  512 contiguous bytes. The hardware merges them into a few wide transactions (**coalescing**).
- **16-byte loads** (`float4`) move more per instruction than 4-byte ones.
- **`#pragma unroll`** lets the compiler issue several iterations' loads before the first one
  returns, so more memory requests are in flight at once.
- **`__launch_bounds__(threads)`** promises the kernel is never launched with more than 256
  threads a workgroup, so the compiler can budget registers for exactly that.

## 5. Launching from C

The launch syntax is C++, so it lives in the `.hip` file, inside a launcher that C code can call.
`rf_rms_norm`, from `src/kernels/ops.hip`:

```cpp
extern "C" hipError_t rf_rms_norm(const float *x, const float *weight, uint32_t rows, uint32_t n,
                                  float eps, float *y, hipStream_t stream)
{
    if (n > RF_NORM_MAX_N) {
        return hipErrorInvalidValue;              // refuse what the kernel cannot do
    }
    if (rows == 0 || n == 0) {
        return hipSuccess;
    }
    if (weight != nullptr) {                      // a template picks the variant at compile time
        rms_norm_kernel<true><<<rows, threads, 0, stream>>>(x, weight, n, eps, y, nullptr);
    } else {
        rms_norm_kernel<false><<<rows, threads, 0, stream>>>(x, weight, n, eps, y, nullptr);
    }
    return hipGetLastError();                     // did the launch itself go wrong?
}
```

`kernel<<<grid, block, shared_bytes, stream>>>(args...)` launches `grid` workgroups of `block`
threads on `stream`, with `shared_bytes` of LDS sized at launch. Most rifosh kernels size
their LDS in the source and pass 0; the expert kernels size it by the batch. Here the grid is
one workgroup per row.

On the C side, every launch in a forward pass goes through one macro
(`src/rf_qwen4_forward_internal.h`):

```c
#define LAUNCH(f, expr) rf_hip_latch(&(f)->sq->ok, (f)->sq->ok ? (expr) : hipSuccess, #expr)

LAUNCH(f, rf_round_input(type, x, n, f->s.rounded, f->stream));
```

The first failure prints what failed and clears `ok`; every launch after it is skipped, and the
pass reports the failure once at the end. Errors in HIP are return values, never exceptions, so
something has to check every one: `RF_HIP_CHECK` (in `rf_gpu.h`) does it for single calls.

## 6. Streams: the GPU runs behind the host

A launch does not run the kernel. It puts it on a **stream**, a queue the GPU works through in
order, and returns at once. The host can enqueue a whole token's 464 kernels while the GPU is
still on the first ones; it waits only when it needs a result.

```mermaid
sequenceDiagram
    participant H as host (C)
    participant S as stream
    participant G as GPU
    H->>S: launch rms_norm
    H->>S: launch matvec
    H->>S: launch attention
    Note over H: returns at once,<br/>enqueues the rest
    S->>G: rms_norm
    G-->>S: done
    S->>G: matvec
    H->>S: hipMemcpyAsync(logits → host)
    H->>S: hipStreamSynchronize
    Note over H: waits here
    G-->>S: done, copy done
    S-->>H: logits ready
```

Work on one stream runs in order, so kernels see each other's writes without any extra
synchronisation. rifosh runs a forward pass on one stream and waits for it only when the host
needs a result: the logits, the chosen token, or a drafter's picks.

One measured cost: between two kernels on a stream, the GPU sits idle for ~2-6 µs
([LEARNINGS 3.1](../notes/LEARNINGS.md#31-measured-gpu-read-bandwidth)). The host is not the
problem (it enqueues a token's launches in a fraction of the token's time), and HIP graphs saved
only ~6%. The lever that works is **fusion**: fewer, larger kernels.

## 7. Memory

| Kind | Declared as | Size here | Who sees it | Speed |
|---|---|---|---|---|
| **Registers** | local variables | up to 256 a lane | one lane | fastest; spills go to scratch |
| **LDS** | `__shared__` | up to 64 KiB a workgroup | one workgroup | on chip |
| **Global** | `hipMalloc` | 120 GiB (GTT) | every thread, and the host | ~240 GB/s |
| **Scratch** | (what does not fit in registers) | per thread | one lane | DRAM speed: avoid |

On Strix Halo the GPU has no memory of its own to speak of. `hipMalloc` takes memory from the
same LPDDR5X the CPU uses, through the GTT, and every kind of allocation reads at the same
~240 GB/s (measured: `hipMalloc`, `hipHostMalloc`, managed memory, registered host pages). rifosh
still copies the model into one `hipMalloc` block at load (`rf_loader.c`): reading straight
from the file's mapping was as fast for decode but 15% slower for prefill.

**Scratch** deserves a warning. When a kernel needs more registers than it may have, or indexes
an array in registers with a value known only at run time, the compiler puts the values in
scratch, which is DRAM. One small kernel doing that slowed the kernels after it by 8-10% by
filling the memory system with writes. `tools/no_scratch.sh` fails the build if any kernel uses
scratch.

**Address spaces.** A plain pointer in HIP is *generic*: it might point at LDS or at global
memory, so loads through it wait on both kinds of counters. Where a kernel uses LDS and reads
weights, rifosh marks the weight pointer as global explicitly, and the wait for LDS no longer
holds up the weight stream (`src/kernels/prim/quant_blocks.h`):

```cpp
using q6_k_global = const __attribute__((address_space(1))) uint8_t;
```

That one line gained 40 GB/s in the Q6_K matrix-vector kernel.

## 8. Working together: shuffles, LDS, barriers

Threads cooperate at two levels, and the cheap one comes first.

**Within a wave: shuffles.** Lanes can read each other's registers directly, with no memory and
no waiting. A sum over the wave in five steps (`src/kernels/prim/reduce.h`):

```cpp
inline __device__ float wave_sum(float v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {   // 16, 8, 4, 2, 1
        v += __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave));
    }
    return v;   // every lane holds the total
}
```

```mermaid
flowchart LR
    a["32 values"] -->|"lane i += lane i^16"| b["16 sums<br/>(each twice)"]
    b -->|"i^8"| c["8"] -->|"i^4"| d["4"] -->|"i^2"| e["2"] -->|"i^1"| f["1 total<br/>in every lane"]
```

**Across a workgroup: LDS and a barrier.** Waves cannot read each other's registers. Each wave
writes its partial result to LDS, `__syncthreads()` waits until every wave of the workgroup has
got there, and then everyone reads all the partials:

```cpp
template <typename T> __device__ T group_sum(T v)
{
    __shared__ T partial[waves_per_group];   // 8 slots in LDS
    v = wave_sum(v);                         // 1. each wave sums its own 32
    if (threadIdx.x % wave == 0) {
        partial[threadIdx.x / wave] = v;     // 2. lane 0 of each wave writes its sum
    }
    __syncthreads();                         // 3. wait for all 8 waves
    T total = 0;
    for (unsigned i = 0; i < waves_per_group; i++) {
        total += partial[i];                 // 4. everyone adds the 8, in the same order
    }
    __syncthreads();                         // 5. before anyone reuses partial[]
    return total;
}
```

A barrier stalls the whole workgroup, so kernels use as few as they can: shuffles first, one
trip through LDS at the end.

**Across workgroups**, within one launch, there is no barrier at all. rifosh's fused kernels
(a whole mixture-of-experts block in one launch) wait for each other through counters in global
memory (`src/kernels/phase_wait.h`). That is safe only because AMD GPUs start a kernel's
workgroups in index order, so a workgroup only ever waits for lower-numbered ones that have
already started.

## 9. Matrix instructions

For prefill, where the arithmetic is the limit, gfx1151 has **WMMA** instructions: one
instruction for a whole wave that multiplies two 16×16 tiles of f16 and adds the result into a
16×16 tile of f32. HIP exposes it as a compiler built-in (`src/kernels/inkling_flash.hip`):

```cpp
acc[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, acc[b]);
```

The hard part is not the call but the layout. Each lane holds a fixed piece of each tile, and
the inputs must arrive in that layout. The weights are 1.5–8 bit quantized blocks (GGUF or EXL3
trellis) in memory, so prefill and WMMA16 GEMMs unpack them straight into the registers the
instruction reads (`src/kernels/prim/wmma_blocks.h`, or in-register DPP + `ds_bpermute`
transposes in `src/kernels/exl3_common.h`; deep vision layers also use native BF16 WMMA). That
unpacking runs on the same wave as the matrix instructions and competes with them for its time,
so much of the prefill work in the notes is about doing less of it per tile.

## 10. What makes a kernel fast here

Decode kernels are limited by memory (see the
[roofline](architecture.md#2-decode-is-a-memory-problem)), so most of the craft is reading
memory well. The checklist rifosh's kernels follow, each item from a measurement in the notes:

| Do | Why |
|---|---|
| Read each byte of DRAM once, in wide loads, neighbouring lanes on neighbouring addresses | the bus is the limit: 240 GB/s is the whole budget |
| Give each workgroup a long contiguous run of weights, rather than many tiny workgroups | oversubscribing the GPU cost ~12% of bandwidth |
| Keep many loads in flight: unroll, and clamp an index instead of branching around a load | a load that waits for the one before it leaves the bus idle |
| Reduce in registers with shuffles; one LDS step at the end | barriers stall all 8 waves |
| Use no scratch; watch kernels near 256 registers | a spill slows the kernels after it too |
| Fuse small kernels | each launch costs ~2-6 µs of idle GPU |
| Avoid `double` | f64 is very slow on this GPU; compensated float sums give the same bits |
| Mind the order of floating-point sums | a different order can flip a token; rifosh compiles with `-ffp-contract=on` so the compiler fuses multiply-adds only where the source says |

## 11. How it is built

CMake treats HIP as a language of its own. `CMakeLists.txt` sets the target GPU and the dialect:

```cmake
set(CMAKE_HIP_ARCHITECTURES gfx1151)
set(CMAKE_HIP_STANDARD 20)
```

```mermaid
flowchart LR
    hip[".hip files<br/>(C++20)"] --> clang["ROCm clang<br/>-x hip"]
    clang --> hostobj["host part:<br/>launcher stubs"]
    clang --> devobj["device part:<br/>gfx1151 machine code"]
    hostobj & devobj --> fat["object file with an<br/>embedded code bundle"]
    c[".c files (C23)"] --> cc["clang or gcc"] --> cobj["objects"]
    fat & cobj --> ld["link with the<br/>HIP runtime"] --> exe["rifosh"]
    exe -->|"at start"| gpu["the runtime loads<br/>the gfx1151 code<br/>onto the GPU"]
```

Every `.hip` file compiles twice in one go: once for the host (the launchers, and stubs that
know how to start each kernel) and once for the device. The device code is machine code for
gfx1151 only, so a binary built here runs on this GPU and no other. There is no just-in-time
compilation at run time.

The C code is compiled by gcc or clang without any HIP compiler at all; it includes only
`<hip/hip_runtime_api.h>`, the runtime's C API. A build without a GPU leaves the kernels out
entirely, and the CPU-only tests still run.

## 12. Tools for looking inside

| Tool | What it tells |
|---|---|
| `rocprofv3 --kernel-trace` | each kernel's time and the gaps between them; `tools/budget.py` turns a trace into the decode budget table |
| `rocprofv3 --pmc` | hardware counters: cache hits, DRAM reads and writes (how the scratch problem was found) |
| `tools/no_scratch.sh` | fails if any kernel uses scratch; lists kernels near the register limit |
| `tools/kernel_code.sh` | hashes every kernel's machine code, to prove a refactor did not change it |
| `llvm-objdump` & `llvm-readelf --notes` on the device code | the instructions themselves (`global_load` against `flat_load`, waits, spills) and per-kernel VGPR/SGPR/LDS counts |
| `bench/` | bandwidth and per-kernel benchmarks against what the bytes allow |
| `tests/gpu/` | every kernel against a CPU reference, on awkward sizes |

## 13. A glossary for CUDA readers

| CUDA | HIP | Here |
|---|---|---|
| warp (32) | wavefront | 32 on RDNA (64 on AMD's data-centre GPUs) |
| thread block | block / workgroup | 256 threads |
| shared memory | LDS (`__shared__`) | up to 64 KiB |
| SM | compute unit (CU) | 40 on the Radeon 8060S |
| `cudaMalloc`, `cudaMemcpyAsync` | `hipMalloc`, `hipMemcpyAsync` | the same, renamed |
| `__shfl_xor_sync` | `__shfl_xor` | no mask argument |
| tensor cores, `wmma::mma_sync` | WMMA, `__builtin_amdgcn_wmma_*` | 16×16×16, f16 in, f32 out |
| PTX / SASS | AMDGCN ISA | readable with `llvm-objdump` |
| nvcc | clang (`hipcc`) | `-x hip`, `--offload-arch=gfx1151` |

---

*Further reading:* [inference fundamentals](../notes/2026-12-11-inference-fundamentals.md) has
a study path through the kernels, and [LEARNINGS](../notes/LEARNINGS.md) has the measurements
behind every rule above.
