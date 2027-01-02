#ifndef RF_GPU_DIAG_H
#define RF_GPU_DIAG_H

/*
 * Linux host probes for actionable HIP diagnostics on Strix Halo: /dev/kfd and
 * /dev/dri/renderD* visibility and permissions, amdgpu GTT aperture vs system RAM, and
 * human-readable failure hints. Needs no HIP runtime headers and accepts a root prefix ("" or
 * "/" for the live system, a temporary directory for unit tests).
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum rf_gpu_node_state {
    RF_GPU_NODE_MISSING = 0,
    RF_GPU_NODE_DENIED = 1,
    RF_GPU_NODE_OK = 2,
};

struct rf_gpu_host_info {
    enum rf_gpu_node_state kfd;
    enum rf_gpu_node_state render;
    bool has_gtt_total;
    bool has_gtt_used;
    bool has_ram_total;
    uint64_t gtt_total_bytes;
    uint64_t gtt_used_bytes;
    uint64_t ram_total_bytes;
};

/* Probes Linux device nodes, amdgpu sysfs GTT limits, and /proc/meminfo under `root` ("" for /). */
void rf_gpu_diag_probe(const char *root, struct rf_gpu_host_info *out);

/*
 * Writes a hint explaining why no ROCm/HIP device could be opened (missing /dev/kfd or render
 * node, permission denied, or ROCm runtime visibility). True when a hint was written.
 */
[[nodiscard]] bool rf_gpu_diag_no_device(const struct rf_gpu_host_info *h, char *out,
                                         size_t out_size);

/* True when amdgpu's GTT aperture is capped below 75% of Linux-visible system RAM. */
[[nodiscard]] bool rf_gpu_diag_gtt_capped(const struct rf_gpu_host_info *h);

/*
 * Formats a concise allocation failure summary for `requested` bytes given optional HIP memory
 * info (`hip_total > 0` when valid) and Linux GTT/RAM state, including a kernel-parameter hint
 * when amdgpu's GTT aperture is capped below system RAM.
 */
void rf_gpu_diag_oom(const struct rf_gpu_host_info *h, size_t requested, uint64_t hip_free,
                     uint64_t hip_total, char *out, size_t out_size);

#ifdef __cplusplus
}
#endif

#endif
