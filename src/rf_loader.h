#ifndef RF_LOADER_H
#define RF_LOADER_H

/*
 * What the models' loaders share: reading a GGUF file's keys and tensors with the checks a
 * loader makes of them, and copying its data section to the device. A loader looks every
 * tensor up twice: before the copy, so that a wrong file fails fast, and after it, when the
 * device pointers exist.
 */

#include "rf_gguf.h"
#include "rf_quant.h"
#include "rf_weight.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_LOADER_HOST = 3 /* tensors a file may keep off the device */
};

/* Loading context: the file being read and where to report the first problem. */
struct rf_loader {
    const struct rf_gguf *g;
    const char *arch; /* the file's general.architecture, which its keys begin with */
    uint8_t *device;  /* the copy of the data section; null until rf_loader_copy */
    /* Tensors read on the host, from the mapping, and left out of the copy: null, or set
     * before rf_loader_copy. */
    const struct rf_gguf_tensor *host[RF_LOADER_HOST];
    char *error;
    size_t error_size;
    bool ok; /* false once something failed: the first message is kept */
};

[[gnu::format(printf, 2, 3)]] void rf_loader_fail(struct rf_loader *l, const char *format, ...);

/* A device copy of `bytes` of host memory (a model's BF16 copy of weights the file holds as
 * F32), or null for none. A failed copy fails l with "cannot copy <what> to the device"; what
 * was allocated is still returned, for the model to free. */
[[nodiscard]] void *rf_loader_device_copy(struct rf_loader *l, const void *host, size_t bytes,
                                          const char *what);

/* Fails unless the file's general.architecture is l->arch. */
void rf_loader_check_architecture(struct rf_loader *l);

/* The key <arch>.<key>: an unsigned integer that must be `want`, one that must be there, and
 * a float that must be there. */
void rf_loader_expect_uint(struct rf_loader *l, const char *key, uint64_t want);
uint64_t rf_loader_uint(struct rf_loader *l, const char *key);
float rf_loader_float(struct rf_loader *l, const char *key);

/* The key <arch>.<key>: an array of exactly n integers (of any width, bools too; none
 * negative), into out. */
void rf_loader_uint_array(struct rf_loader *l, const char *key, uint64_t n, uint64_t *out);

/*
 * The tensor named, whose dimensions must be the ndim given (ne[0] first) and 1 beyond them.
 * Null, and a failure unless it is optional and missing.
 */
const struct rf_gguf_tensor *rf_loader_find(struct rf_loader *l, const char *name, uint32_t ndim,
                                            const uint64_t *ne, bool optional);

/* Where the tensor is on the device; null without the copy (the checking pass), for a host
 * tensor and for null. */
const void *rf_loader_device(const struct rf_loader *l, const struct rf_gguf_tensor *t);

/* The tensor of exactly this type, ne0 values or ne0 x ne1 (ne1 > 1), on the device. */
const void *rf_loader_tensor(struct rf_loader *l, const char *name, enum rf_qtype type,
                             uint64_t ne0, uint64_t ne1, bool optional);

/* The same of F32. */
const float *rf_loader_vector(struct rf_loader *l, const char *name, uint64_t ne0, uint64_t ne1,
                              bool optional);

/* A matrix of `rows` rows of k (times `experts` if > 1), of a type that `takes` accepts. */
struct rf_weight rf_loader_matrix(struct rf_loader *l, const char *name, uint64_t k, uint64_t rows,
                                  uint64_t experts, bool (*takes)(enum rf_qtype type));

/* The bytes of a file's data section. */
size_t rf_loader_data_size(const struct rf_gguf *g);

/*
 * Copies tensor t's bytes from the file to device memory at `to` (t->size bytes), as
 * rf_loader_copy copies the rest: through pinned memory of its own, letting go of the file's
 * pages. For a host tensor the device needs for a while (to make something else of it).
 * False, and l failed, on a HIP error.
 */
bool rf_loader_upload(struct rf_loader *l, const struct rf_gguf_tensor *t, void *to);

/*
 * Allocates device memory for the data section without l->host's tensors, *size bytes, and
 * copies it there: l->device, which the caller frees with hipFree, also after a failure. A
 * host tensor is left out with the padding after it, so that every other tensor is as aligned
 * on the device as in the file: the kernels read 16-byte-aligned weights.
 */
[[nodiscard]] bool rf_loader_copy(struct rf_loader *l, size_t *size);

#endif
