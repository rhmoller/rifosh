#ifndef MEMBENCH_H
#define MEMBENCH_H

/*
 * GPU memory read bandwidth, measured on each kind of memory the engine could keep weights
 * in. On Strix Halo all of them are the same LPDDR5X; they differ in how the GPU maps and
 * caches the pages, which is what decides the speed.
 */

#include <stddef.h>
#include <stdint.h>

enum rf_mem_kind {
    RF_MEM_DEVICE,           /* hipMalloc */
    RF_MEM_HOST_COHERENT,    /* hipHostMalloc, fine-grained */
    RF_MEM_HOST_NONCOHERENT, /* hipHostMalloc, coarse-grained */
    RF_MEM_MANAGED,          /* hipMallocManaged */
    RF_MEM_REGISTERED,       /* anonymous mmap + hipHostRegister, as for a mapped model file */
    RF_MEM_KIND_COUNT,
};

const char *rf_mem_kind_name(enum rf_mem_kind kind);

struct rf_membuf {
    enum rf_mem_kind kind;
    size_t bytes;
    void *device; /* what kernels read */
    void *host;   /* the host mapping, when there is one */
};

/* bytes must be a multiple of 8. On failure *buf is left empty and safe to free. */
[[nodiscard]] bool rf_membuf_alloc(struct rf_membuf *buf, enum rf_mem_kind kind, size_t bytes);
void rf_membuf_free(struct rf_membuf *buf);

/* Fills the buffer on the GPU: word i becomes rf_splitmix64(seed + i). */
[[nodiscard]] bool rf_membench_fill(const struct rf_membuf *buf, uint64_t seed);

/* Reads the whole buffer once with `blocks` thread blocks; returns the wrapping sum of its words
 * and the kernel time in milliseconds. */
[[nodiscard]] bool rf_membench_read(const struct rf_membuf *buf, unsigned blocks,
                                    uint64_t *checksum, float *milliseconds);

uint64_t rf_splitmix64(uint64_t x);

/* What rf_membench_read must return after rf_membench_fill(buf, seed), computed on the CPU. */
uint64_t rf_membench_reference_checksum(size_t words, uint64_t seed);

#endif
