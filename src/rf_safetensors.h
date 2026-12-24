#ifndef RF_SAFETENSORS_H
#define RF_SAFETENSORS_H

/*
 * Reader for HuggingFace safetensors files and sharded model directories.
 *
 * A safetensors file starts with a little-endian uint64 header length `N`, followed by `N` bytes
 * of UTF-8 JSON mapping tensor names (plus optional "__metadata__") to
 *   {"dtype": "F16", "shape": [d0, ...], "data_offsets": [begin, end]}
 * followed by the raw tensor data section.
 *
 * A HuggingFace EXL3 model directory holds `config.json`, either `model.safetensors` or
 * `model.safetensors.index.json` + shard `*.safetensors` files, and `tokenizer.json`.
 *
 * All shards are memory-mapped read-only. Tensors are indexed in an open-addressing hash table
 * for O(1) lookup by name.
 */

#include <stddef.h>
#include <stdint.h>

enum {
    RF_ST_MAX_DIMS = 4,
};

enum rf_st_dtype : uint8_t {
    RF_ST_F32 = 0,
    RF_ST_F16,
    RF_ST_BF16,
    RF_ST_I8,
    RF_ST_U8,
    RF_ST_I16,
    RF_ST_U16,
    RF_ST_I32,
    RF_ST_U32,
    RF_ST_I64,
    RF_ST_U64,
    RF_ST_BOOL,
};

struct rf_st_tensor {
    char *name;
    size_t name_len;
    enum rf_st_dtype dtype;
    uint32_t ndim;
    uint64_t shape[RF_ST_MAX_DIMS];
    const uint8_t *data; /* pointer into mapped shard image */
    size_t size;         /* byte length */
    uint32_t shard;
};

struct rf_st_shard {
    const uint8_t *file;
    size_t file_size;
    void *mapping; /* nullptr when parsed from caller-owned buffer */
};

struct rf_safetensors {
    struct rf_st_shard *shards;
    size_t shard_count;
    struct rf_st_tensor *tensors;
    size_t tensor_count;
    size_t tensor_cap;
    /* Open-addressing hash table: 0 = empty, slot = tensor_index + 1. */
    uint32_t *slots;
    size_t slot_mask;
};

/* Element byte size for a safetensors dtype. */
[[nodiscard]] size_t rf_st_dtype_size(enum rf_st_dtype dtype);

/* Name of a safetensors dtype ("F16", "BF16", "I16", ...). */
[[nodiscard]] const char *rf_st_dtype_name(enum rf_st_dtype dtype);

/*
 * Parses one safetensors image in memory (caller-owned, must outlive `out`).
 * On failure, `out` is empty (safe to free) and `error` receives a message.
 */
[[nodiscard]] bool rf_st_parse(const uint8_t *file, size_t size, struct rf_safetensors *out,
                               char *error, size_t error_size);

/*
 * Opens a HuggingFace model directory (`model.safetensors.index.json` or `model.safetensors`)
 * or a single `.safetensors` file. Maps all shards read-only and indexes every tensor.
 */
[[nodiscard]] bool rf_st_open(const char *path, struct rf_safetensors *out, char *error,
                              size_t error_size);

void rf_st_free(struct rf_safetensors *st);

/* Looks up a tensor by exact NUL-terminated name, or nullptr if absent. */
const struct rf_st_tensor *rf_st_find(const struct rf_safetensors *st, const char *name);

/* True if `path` is a directory containing `config.json`. */
[[nodiscard]] bool rf_st_is_model_dir(const char *path);

/*
 * Reads `<dir>/config.json` and maps HuggingFace `architectures[0]` (or `model_type`) to
 * rifosh's canonical architecture string ("muse-glimmer", "qwen4", "inkling2_loop").
 * Returns false with an error message if unreadable or unsupported.
 */
[[nodiscard]] bool rf_st_probe_architecture(const char *dir, char *arch, size_t arch_size,
                                            char *error, size_t error_size);

/*
 * Releases OS page-cache pages of all mapped shards (madvise MADV_DONTNEED) after weights
 * have been uploaded to device memory.
 */
void rf_st_drop_pages(const struct rf_safetensors *st);

#endif
