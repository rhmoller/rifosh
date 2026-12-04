// One token's experts in one launch (rf_moe_decode, rf_ops.h): the router, gate+up with SITU,
// and down with the router-weighted sum, which otherwise take three launches. Between
// dependent kernels the GPU idles ~2-7 us (the same from a HIP graph), and the last
// workgroups of each kernel leave most of it idle; here the next phase fills that time.
// 20.0 -> 19.65 ms a token (48 visits).
//
// The grid is the phases' workgroups one after another, router, gate+up, down, each in the
// order of the separate kernel's grid (gate+up expert by expert). Phases wait for each other
// through counters in global memory, each on its own 128-byte line (atomics on one address
// are serialized):
//   routed     the router's last workgroup, once it has routed, stores the launch's number
//              (`launch`, which the caller changes each time, so that it needs no reset).
//   gated[e]   each gate+up workgroup of expert e adds 1 when it is done. A down workgroup
//              waits for an expert's count as it reaches the expert's rows, so the first
//              experts' down rows start while gate+up finishes the last.
//   finished   the last down workgroup sets gated and finished back to 0.
// Waiting cannot deadlock because AMD GPUs start a kernel's workgroups in order of their
// index: when a workgroup waits, the ones it waits for have started, and they wait only for
// earlier ones.
//
// Each phase runs the device code of the separate kernel (moe_q4_k.h, moe_pairs.h, router.h)
// with the coordinates its workgroup would have had there, so the results are the same bits.
//
// Batches (rf_moe_matvec_situ_q4_k_grouped etc.) stay separate kernels: fused the same way
// they ran 1-3% slower, even split in two launches so that down's registers did not cost
// gate+up waves (notes/2026-12-04-moe-decode-launches.md).

#include "moe_pairs.h"
#include "moe_q4_k.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "router.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned threads = 256;
static_assert(rf_q4k::threads == threads && rf_pairs::threads == threads &&
              rf_routing::router_max_experts == threads);

// Counter i is word i * line of the buffer.
constexpr unsigned line = 32;
constexpr unsigned routed = 0;
constexpr unsigned finished = 1;
constexpr unsigned first_gated = 2;
static_assert((first_gated + rf_routing::router_max_used) * line <= RF_MOE_DECODE_COUNTERS);

// The work of one launch, and its grid.
struct decode_plan {
    rf_moe_decode_args a;
    rf_q4k::situ_params sp;
    uint32_t row_blocks; // k / 256
    uint32_t pairs;      // ff / 64
    uint32_t tile_rows;  // down rows a workgroup
    unsigned router_groups;
    unsigned gate_x;
    unsigned gate_groups;
    unsigned down_groups;
};

__device__ uint32_t *counter(const decode_plan &p, unsigned i)
{
    return p.a.counters + static_cast<size_t>(i) * line;
}

// Returns once *c == target, with what was written before it got there visible to the whole
// workgroup. Polled with relaxed loads: on gfx11 an acquire invalidates the L0 and GL1 caches,
// and hundreds of waiting workgroups doing that at every poll would empty the caches the
// working ones read their inputs through. One acquire, by one thread, once (GL1 is shared by
// the workgroup's waves; the barrier's own acquire covers the L0 of a second CU in WGP mode).
__device__ void wait_for(const uint32_t *c, uint32_t target)
{
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != target) {
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
}

// Adds 1 to counter i once the workgroup's writes are visible to whoever sees the new count;
// returns the count before, to every thread.
__device__ uint32_t arrive(const decode_plan &p, unsigned i)
{
    __shared__ uint32_t before;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); // each wave's own stores done
    __syncthreads();
    if (threadIdx.x == 0) {
        before =
            __hip_atomic_fetch_add(counter(p, i), 1U, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    return before;
}

template <bool fixed> __device__ void gate_up_phase(const decode_plan &p, unsigned b)
{
    const rf_moe_decode_args &a = p.a;
    const unsigned e = b / p.gate_x;
    rf_q4k::moe_matvec_q4_k_body<fixed ? 9 : 0, true>(
        b - e * p.gate_x, e, a.gate_up, a.gate_up_stride, 2 * a.ff, p.row_blocks, a.router.ids,
        a.router.x, a.router.x_stride, a.router.n_used, p.sp, a.s);
    (void)arrive(p, first_gated + e);
}

template <typename Pair, bool fixed> __device__ void down_phase(const decode_plan &p, unsigned b)
{
    const rf_moe_decode_args &a = p.a;
    __shared__ unsigned waited;
    if (threadIdx.x == 0) {
        waited = 0;
    }
    __syncthreads();
    // before reading expert e's inputs, wait for its gate+up (the whole workgroup calls this)
    const auto ready = [&p](unsigned e) {
        while (waited <= e) { // the same for every thread: barriers separate the updates
            wait_for(counter(p, first_gated + waited), p.gate_x);
            if (threadIdx.x == 0) {
                waited++;
            }
            __syncthreads();
        }
    };
    rf_pairs::moe_matvec_sum_body<Pair, fixed ? 18 : 0>(
        b, 0, a.down, a.down_stride, a.router.k, p.pairs, p.tile_rows, a.router.ids,
        a.router.scaled, a.router.n_used, a.s, a.out, ready);
    if (arrive(p, finished) == p.down_groups - 1) {
        // every workgroup that waits on gated is past its waits
        for (unsigned e = threadIdx.x; e < a.router.n_used; e += threads) {
            *counter(p, first_gated + e) = 0;
        }
        if (threadIdx.x == 0) {
            *counter(p, finished) = 0;
        }
    }
}

template <typename Pair, bool fixed>
__global__ __launch_bounds__(threads) void moe_decode_kernel(decode_plan p)
{
    unsigned b = blockIdx.x;
    if (b < p.router_groups) {
        if (rf_routing::router_f32_block<1>(p.a.router, b, 0, p.router_groups)) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __syncthreads();
            if (threadIdx.x == 0) {
                __hip_atomic_store(counter(p, routed), p.a.launch, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        return;
    }
    b -= p.router_groups;
    wait_for(counter(p, routed), p.a.launch);
    if (b < p.gate_groups) {
        gate_up_phase<fixed>(p, b);
    } else {
        down_phase<Pair, fixed>(p, b - p.gate_groups);
    }
}

bool aligned(const void *p, uintptr_t alignment)
{
    return reinterpret_cast<uintptr_t>(p) % alignment == 0;
}

template <typename Pair>
void launch(const decode_plan &p, bool fixed, size_t lds, hipStream_t stream)
{
    const unsigned grid = p.router_groups + p.gate_groups + p.down_groups;
    if (fixed) {
        moe_decode_kernel<Pair, true><<<grid, threads, lds, stream>>>(p);
    } else {
        moe_decode_kernel<Pair, false><<<grid, threads, lds, stream>>>(p);
    }
}

bool valid(const rf_moe_decode_args &a)
{
    const rf_router_f32_args &r = a.router;
    const bool router_ok = r.n_expert > 0 && r.n_expert <= rf_routing::router_max_experts &&
                           r.n_used > 0 && r.n_used <= rf_routing::router_max_used &&
                           r.n_used <= r.n_expert && r.k > 0 && r.k % rf_q4k::block_weights == 0 &&
                           r.tokens <= 1 && r.groups == nullptr && aligned(r.weights, 16) &&
                           aligned(r.x, 16) && r.counter != nullptr && r.ids != nullptr &&
                           r.norm != nullptr && r.scaled != nullptr && r.logits != nullptr;
    const bool shapes_ok = a.ff > 0 && a.ff % rf_pairs::pair_weights == 0 &&
                           (a.down_type == RF_Q8_0 || a.down_type == RF_Q5_0) &&
                           a.situ_beta > 0.0f && aligned(a.gate_up, 16) &&
                           a.gate_up_stride % 16 == 0 && aligned(a.down, 4) &&
                           a.down_stride % 4 == 0 && aligned(a.s, 16);
    return router_ok && shapes_ok && a.out != nullptr && a.counters != nullptr && a.launch != 0;
}

} // namespace

extern "C" hipError_t rf_moe_decode(const struct rf_moe_decode_args *args, hipStream_t stream)
{
    decode_plan p = {};
    p.a = *args;
    rf_moe_decode_args &a = p.a;
    if (a.router.tokens > 1) {
        return hipErrorInvalidValue; // one token
    }
    a.router.tokens = 1;
    a.router.x_stride = a.router.k;
    if (!valid(a)) {
        return hipErrorInvalidValue;
    }
    p.sp = {a.situ_beta, 1.0f / a.situ_beta, a.situ_linear_beta,
            a.situ_linear_beta > 0.0f ? 1.0f / a.situ_linear_beta : 0.0f};
    p.row_blocks = a.router.k / rf_q4k::block_weights;
    p.pairs = a.ff / rf_pairs::pair_weights;
    const bool fixed = p.row_blocks == 9 && p.pairs == 18; // the model's 2304 and 1152

    // as rf_moe_matvec_sum_*'s launcher chooses them
    const size_t per_row = size_t{a.router.n_used} * (p.pairs + 1); // partials + weighted
    if (per_row > rf_pairs::max_partials) {
        return hipErrorInvalidValue;
    }
    p.tile_rows = static_cast<uint32_t>(
        std::min(rf_pairs::sum_tile_rows_wanted, rf_pairs::max_partials / per_row));
    const size_t lds = p.tile_rows * per_row * sizeof(float);
    p.router_groups = (a.router.n_expert + rf_routing::router_waves - 1) / rf_routing::router_waves;
    p.gate_x = (2 * a.ff + rf_q4k::rows_per_workgroup - 1) / rf_q4k::rows_per_workgroup;
    p.gate_groups = p.gate_x * a.router.n_used;
    p.down_groups = (a.router.k + p.tile_rows - 1) / p.tile_rows;
    if (a.down_type == RF_Q8_0) {
        launch<rf_pairs::q8_0_pair>(p, fixed, lds, stream);
    } else {
        launch<rf_pairs::q5_0_pair>(p, fixed, lds, stream);
    }
    return hipGetLastError();
}
