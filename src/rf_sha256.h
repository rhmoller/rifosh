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

/* Computes the SHA-256 digest of `len` bytes at `data` into `out`. */
void rf_sha256(const uint8_t *data, size_t len, uint8_t out[RF_SHA256_BYTES]);

#endif
