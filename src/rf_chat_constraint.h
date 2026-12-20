#ifndef RF_CHAT_CONSTRAINT_H
#define RF_CHAT_CONSTRAINT_H

/*
 * Constrained decoding on host logits for structured outputs (response_format: json_object,
 * json_schema) and forced tool calls (tool_choice: "required", named function).
 *
 * Pre-classifies the model's vocabulary once into a compact rf_vocab_index (reusable across
 * requests), then per token step rejects >95% of tokens via a 256-bit first-byte bitmask or a
 * single string-safe flag before stepping the remaining candidates through a copyable byte-level
 * JSON/Schema + chat-wrapper automaton.
 */

#include "rf_chat.h"
#include "rf_json.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>

/* Pre-decoded vocabulary table shared across requests on one loaded model. */
struct rf_vocab_index {
    uint32_t n_vocab;
    char *bytes;       /* concatenated decoded bytes of all non-special tokens */
    uint32_t *offsets; /* n_vocab + 1 offsets into bytes */
    uint8_t *flags;    /* per-token bitmask (special, string-safe, whitespace) */
};

[[nodiscard]] bool rf_vocab_index_init(struct rf_vocab_index *idx, const struct rf_tokenizer *tok);
void rf_vocab_index_free(struct rf_vocab_index *idx);

struct rf_constraint;

/*
 * Builds a JSON / JSON-Schema constraint for response_format.
 * - schema == nullptr: json_object (any RFC 8259 JSON object).
 * - schema != nullptr: compiles the JSON Schema object (type, properties, required,
 *   additionalProperties, items, minItems, maxItems, enum, const, anyOf, oneOf, $defs/$ref).
 * - starts_in_think: true when the rendered prompt ends inside a thinking block (e.g. Qwen4's
 *   "<think>\n"); false when content starts immediately or opens its own block.
 * - strict_default: true when json_schema.strict is true (defaults additionalProperties to false).
 * Returns false with a message in error on invalid schema or OOM.
 */
[[nodiscard]] bool rf_constraint_create_json(const struct rf_vocab_index *vocab,
                                             const struct rf_chat_specials *sp, int32_t eos,
                                             bool starts_in_think, const struct rf_json *schema,
                                             bool strict_default, struct rf_constraint **out,
                                             char *error, size_t error_size);

/*
 * Builds a tool_choice constraint for "required" (forced_name == nullptr) or a specific named
 * function (forced_name != nullptr, forced_len bytes). Validates that `tools` is a non-empty
 * array and (when forced_name is set) contains that tool; compiles each tool's parameters JSON
 * schema for every chat format (Inkling JSON wrapper, NemoChonk [ARGS] JSON, and Qwen4 XML
 * <parameter=NAME>...</parameter> blocks). Returns false with a message in error.
 */
[[nodiscard]] bool rf_constraint_create_tool(const struct rf_vocab_index *vocab,
                                             const struct rf_chat_specials *sp, int32_t eos,
                                             bool starts_in_think, const struct rf_json *tools,
                                             const char *forced_name, size_t forced_len,
                                             struct rf_constraint **out, char *error,
                                             size_t error_size);

void rf_constraint_free(struct rf_constraint *c);

/* Masks disallowed tokens in logits[0..n_vocab) to -INFINITY. */
void rf_constraint_mask(const struct rf_constraint *c, float *logits);

/* Advances the constraint automaton by one emitted token. */
void rf_constraint_accept(struct rf_constraint *c, int32_t token);

#endif
