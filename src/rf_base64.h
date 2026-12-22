#ifndef RF_BASE64_H
#define RF_BASE64_H

/*
 * Base64 decoding (RFC 4648) and data: URI parsing for inline images in HTTP requests.
 */

#include <stddef.h>
#include <stdint.h>

/*
 * Decodes `in` (in_len bytes, ASCII whitespace ignored) into a newly allocated buffer *out of
 * *out_len bytes. Refuses inputs whose decoded size would exceed `max_out` before allocating,
 * and rejects invalid characters or malformed padding. On empty (or whitespace-only) input,
 * succeeds with *out = nullptr and *out_len = 0. On failure, *out = nullptr and *out_len = 0.
 */
[[nodiscard]] bool rf_base64_decode(const char *in, size_t in_len, size_t max_out, uint8_t **out,
                                    size_t *out_len);

/*
 * Parses an image data: URI of the form "data:<mime>[;<params>];base64,<payload>".
 * Refuses remote URLs (http://, https://), non-image media types (audio/, video/, etc.),
 * image/webp and image/svg+xml, and non-base64 data URIs. On success, *b64 and *b64_len point
 * into `uri` at the base64 payload. On failure, writes a short reason to error (if non-null).
 */
[[nodiscard]] bool rf_data_uri_parse(const char *uri, size_t uri_len, const char **b64,
                                     size_t *b64_len, char *error, size_t error_size);

/*
 * Parses a video data: URI of the form "data:video/<subtype>[;<params>];base64,<payload>".
 * Refuses remote URLs (http://, https://), non-video media types, and non-base64 data URIs.
 */
[[nodiscard]] bool rf_video_data_uri_parse(const char *uri, size_t uri_len, const char **b64,
                                           size_t *b64_len, char *error, size_t error_size);

#endif
