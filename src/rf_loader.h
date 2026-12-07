#ifndef RF_LOADER_H
#define RF_LOADER_H

/*
 * What the models' loaders share.
 */

#include "rf_gguf.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Copies n bytes of the mapped file g at `from`, a pointer into it, to device memory at `to`,
 * and lets go of the file's pages as it goes (rf_gguf_release). False on a HIP error, which is
 * printed.
 *
 * Not hipMemcpy from the mapping: the runtime pins what it copies from, past 1 MiB, and keeps
 * it (ROCm 7.2.4). The file's pages then stay resident for as long as the process lives, and
 * the kernel cannot take them back: the model is in memory twice. This copies through pinned
 * memory of its own, which costs a second copy on the host (notes/2026-12-06-audit.md).
 */
[[nodiscard]] bool rf_loader_upload(const struct rf_gguf *g, const uint8_t *from, size_t n,
                                    uint8_t *to);

#endif
