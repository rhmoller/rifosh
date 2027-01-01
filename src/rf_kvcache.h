#ifndef RF_KVCACHE_H
#define RF_KVCACHE_H

/*
 * NVMe / disk KV+state cache persistence (notes/2026-12-22-kvcache.md): atomic save and
 * prefix-matched restore of a model sequence's KV cache and recurrent state. Model-agnostic
 * in core: each model family serializes its own binary payload through struct rf_kvcache_io.
 */

#include "rf_sha256.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_KVCACHE_MIN_TOKENS_DEFAULT = 256,
    RF_KVCACHE_MAX_IMAGES = 1024,
    RF_KVCACHE_STAGING_BYTES = 4u * 1024u * 1024u /* 4 MiB host buffer for GPU transfers */
};

#define RF_KVCACHE_DEFAULT_MAX_BYTES ((uint64_t)32u * 1024u * 1024u * 1024u) /* 32 GiB */

/* Vision span metadata persisted alongside the token sequence so disk prefix matching enforces
 * exact image/video content equality. */
struct rf_kvcache_span {
    uint32_t start;
    uint32_t count;
    uint8_t sha256[RF_SHA256_BYTES];
};

/* Streaming binary writer/reader passed to model save_state / load_state hooks. */
struct rf_kvcache_io;

/* Serialized in-memory KV+state snapshot produced by rf_kvcache_capture() for deferred or
 * background disk persistence via rf_kvcache_flush_blob(). */
struct rf_kvcache_blob;

/* Writes or reads exact `n` bytes of payload, updating the streaming integrity checksum. */
[[nodiscard]] bool rf_kvcache_write(struct rf_kvcache_io *io, const void *buf, size_t n);
[[nodiscard]] bool rf_kvcache_read(struct rf_kvcache_io *io, void *buf, size_t n);

/* Returns the reusable host staging buffer (at least RF_KVCACHE_STAGING_BYTES) owned by `io`,
 * for chunked device-to-host / host-to-device transfers. */
void *rf_kvcache_staging(const struct rf_kvcache_io *io, size_t *size_out);

/* Computes a SHA-256 fingerprint identifying the model + drafter files (size, mtime, path) and
 * inference options so incompatible state files are never loaded. */
void rf_kvcache_fingerprint(const char *arch, const char *model_path, const char *draft_path,
                            bool llama_rounding, uint32_t tier_top, bool tier_tail,
                            uint8_t out[RF_SHA256_BYTES]);

typedef bool (*rf_kvcache_save_fn)(void *ctx, struct rf_kvcache_io *io);
typedef bool (*rf_kvcache_load_fn)(void *ctx, struct rf_kvcache_io *io, uint32_t *pos_out);

/*
 * Atomically saves a sequence's tokens, vision spans, and model payload into `dir` under a key
 * derived from (model_fp, tokens), then evicts oldest *.rfkv files if total size exceeds
 * `max_bytes` (0 uses RF_KVCACHE_DEFAULT_MAX_BYTES). Creates `dir` if absent.
 */
[[nodiscard]] bool rf_kvcache_save(const char *dir, uint64_t max_bytes,
                                   const uint8_t model_fp[RF_SHA256_BYTES], const int32_t *tokens,
                                   uint32_t n_tokens, const struct rf_kvcache_span *spans,
                                   size_t n_spans, rf_kvcache_save_fn save_cb, void *ctx,
                                   uint64_t *bytes_written_out);

/*
 * Captures a sequence's tokens, vision spans, and serialized model payload into host memory
 * (zero disk I/O), returning an owned blob to persist later via rf_kvcache_flush_blob().
 * Returns null on invalid arguments, OOM, or callback failure.
 */
[[nodiscard]] struct rf_kvcache_blob *
rf_kvcache_capture(const char *dir, uint64_t max_bytes, const uint8_t model_fp[RF_SHA256_BYTES],
                   const int32_t *tokens, uint32_t n_tokens, const struct rf_kvcache_span *spans,
                   size_t n_spans, rf_kvcache_save_fn save_cb, void *ctx);

/* Atomically writes `blob` to disk, enforces the LRU byte budget, and frees `blob`. Thread-safe
 * with respect to GPU/engine state (touches only host memory and the filesystem). */
[[nodiscard]] bool rf_kvcache_flush_blob(struct rf_kvcache_blob *blob, uint64_t *bytes_written_out);

/* Frees a captured blob without writing it to disk (null-safe). */
void rf_kvcache_blob_free(struct rf_kvcache_blob *blob);

/*
 * Searches `dir` for the longest saved *.rfkv matching `model_fp` whose entire token+span
 * sequence is a strict prefix of `prompt[0..n_prompt)` with length > `min_tokens`. Restores
 * it via `load_cb`, verifies byte length and 128-bit payload integrity, updates its mtime for
 * LRU, and sets *restored_out to the restored token count (0 if no candidate matched).
 * Corrupted files are deleted cleanly; returns false only if a matching load failed midway
 * (leaving the target sequence reset/untrusted).
 */
[[nodiscard]] bool rf_kvcache_restore_best(const char *dir, const uint8_t model_fp[RF_SHA256_BYTES],
                                           const int32_t *prompt, uint32_t n_prompt,
                                           const struct rf_kvcache_span *prompt_spans,
                                           size_t n_prompt_spans, uint32_t min_tokens,
                                           rf_kvcache_load_fn load_cb, void *ctx,
                                           uint32_t *restored_out);

/* Counts *.rfkv files and their total byte size in `dir` (zeroes outputs if dir is null/absent). */
void rf_kvcache_stats(const char *dir, uint32_t *files_out, uint64_t *bytes_out);

#endif
