#ifndef RF_SHA256_H
#define RF_SHA256_H

/*
 * SHA-256 (FIPS 180-4), used to identify image payloads in prefix and embedding caches.
 */

#include <stddef.h>
#include <stdint.h>

enum {
    RF_SHA256_BYTES = 32
};

struct rf_sha256_ctx {
    uint32_t h[8];
    uint8_t buf[64];
    size_t used;
    uint64_t total;
};

void rf_sha256_init(struct rf_sha256_ctx *ctx);
void rf_sha256_update(struct rf_sha256_ctx *ctx, const void *data, size_t len);
void rf_sha256_final(struct rf_sha256_ctx *ctx, uint8_t out[RF_SHA256_BYTES]);

/* Computes the SHA-256 digest of `len` bytes at `data` into `out`. */
void rf_sha256(const uint8_t *data, size_t len, uint8_t out[RF_SHA256_BYTES]);

#endif
