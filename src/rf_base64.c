#include "rf_base64.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static bool is_space(unsigned char c)
{
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

/* 0..63 for a base64 digit, -1 for invalid. */
static int decode_digit(unsigned char c)
{
    if (c >= 'A' && c <= 'Z') {
        return c - 'A';
    }
    if (c >= 'a' && c <= 'z') {
        return c - 'a' + 26;
    }
    if (c >= '0' && c <= '9') {
        return c - '0' + 52;
    }
    if (c == '+') {
        return 62;
    }
    if (c == '/') {
        return 63;
    }
    return -1;
}

/* Validates syntax and computes exact decoded byte count; false on invalid input. */
static bool measure_base64(const char *in, size_t in_len, size_t *decoded_out)
{
    size_t n_chars = 0;
    size_t pad = 0;
    for (size_t i = 0; i < in_len; i++) {
        const unsigned char c = (unsigned char)in[i];
        if (is_space(c)) {
            continue;
        }
        if (c == '=') {
            if (++pad > 2) {
                return false;
            }
        } else if (pad > 0 || decode_digit(c) < 0) {
            return false;
        }
        n_chars++;
    }
    if (n_chars == 0) {
        *decoded_out = 0;
        return true;
    }
    if ((n_chars & 3u) != 0) {
        return false;
    }
    *decoded_out = (n_chars / 4) * 3 - pad;
    return true;
}

bool rf_base64_decode(const char *in, size_t in_len, size_t max_out, uint8_t **out, size_t *out_len)
{
    *out = nullptr;
    *out_len = 0;
    if (in == nullptr && in_len > 0) {
        return false;
    }

    size_t decoded = 0;
    if (!measure_base64(in, in_len, &decoded) || decoded > max_out) {
        return false;
    }
    if (decoded == 0) {
        return true;
    }

    uint8_t *buf = malloc(decoded);
    if (buf == nullptr) {
        return false;
    }

    size_t pos = 0;
    uint32_t vals[4] = {0, 0, 0, 0};
    size_t g = 0;
    size_t g_pad = 0;
    for (size_t i = 0; i < in_len; i++) {
        const unsigned char c = (unsigned char)in[i];
        if (is_space(c)) {
            continue;
        }
        vals[g] = c == '=' ? 0u : (uint32_t)decode_digit(c);
        g_pad += c == '=' ? 1u : 0u;
        if (++g < 4) {
            continue;
        }
        const uint32_t triple = (vals[0] << 18) | (vals[1] << 12) | (vals[2] << 6) | vals[3];
        buf[pos++] = (uint8_t)(triple >> 16);
        if (g_pad < 2) {
            buf[pos++] = (uint8_t)((triple >> 8) & 0xFFu);
        }
        if (g_pad == 0) {
            buf[pos++] = (uint8_t)(triple & 0xFFu);
        }
        g = 0;
        g_pad = 0;
    }

    *out = buf;
    *out_len = decoded;
    return true;
}

static bool fail_uri(char *error, size_t error_size, const char *msg)
{
    if (error != nullptr && error_size > 0) {
        const size_t n = strlen(msg) < error_size - 1 ? strlen(msg) : error_size - 1;
        memcpy(error, msg, n);
        error[n] = '\0';
    }
    return false;
}

static char ascii_lower(char c)
{
    return (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
}

static bool ci_prefix(const char *s, size_t n, const char *prefix)
{
    const size_t plen = strlen(prefix);
    if (n < plen) {
        return false;
    }
    for (size_t i = 0; i < plen; i++) {
        if (ascii_lower(s[i]) != prefix[i]) {
            return false;
        }
    }
    return true;
}

static bool ci_equals(const char *s, size_t n, const char *lit)
{
    return n == strlen(lit) && ci_prefix(s, n, lit);
}

bool rf_data_uri_parse(const char *uri, size_t uri_len, const char **b64, size_t *b64_len,
                       char *error, size_t error_size)
{
    *b64 = nullptr;
    *b64_len = 0;
    if (uri == nullptr || uri_len == 0) {
        return fail_uri(error, error_size, "image_url is empty");
    }
    if (ci_prefix(uri, uri_len, "http://") || ci_prefix(uri, uri_len, "https://")) {
        return fail_uri(error, error_size,
                        "remote image URLs are not supported; use a base64 data: URI");
    }
    if (!ci_prefix(uri, uri_len, "data:")) {
        return fail_uri(error, error_size, "image_url must be a base64 data: URI");
    }

    const char *comma = memchr(uri + 5, ',', uri_len - 5);
    if (comma == nullptr) {
        return fail_uri(error, error_size, "malformed data: URI (missing comma)");
    }
    const char *meta = uri + 5;
    const size_t meta_len = (size_t)(comma - meta);

    /* Find the media type (up to the first ';') and check that the header ends with ";base64". */
    const char *semi = memchr(meta, ';', meta_len);
    if (semi == nullptr) {
        return fail_uri(error, error_size, "image data: URI must be base64-encoded");
    }
    const size_t mime_len = (size_t)(semi - meta);
    if (!ci_prefix(meta, mime_len, "image/")) {
        return fail_uri(error, error_size, "data: URI media type must be image/*");
    }
    if (ci_equals(meta, mime_len, "image/webp")) {
        return fail_uri(error, error_size, "WebP images are not supported");
    }
    if (ci_equals(meta, mime_len, "image/svg+xml")) {
        return fail_uri(error, error_size, "SVG images are not supported");
    }

    /* Check that the final semicolon-delimited parameter is "base64". */
    const char *last_semi = semi;
    for (const char *p = semi + 1; p < comma; p++) {
        if (*p == ';') {
            last_semi = p;
        }
    }
    const char *enc = last_semi + 1;
    const size_t enc_len = (size_t)(comma - enc);
    if (!ci_equals(enc, enc_len, "base64")) {
        return fail_uri(error, error_size, "image data: URI must be base64-encoded");
    }

    *b64 = comma + 1;
    *b64_len = uri_len - (size_t)((comma + 1) - uri);
    return true;
}

bool rf_video_data_uri_parse(const char *uri, size_t uri_len, const char **b64, size_t *b64_len,
                             char *error, size_t error_size)
{
    *b64 = nullptr;
    *b64_len = 0;
    if (uri == nullptr || uri_len == 0) {
        return fail_uri(error, error_size, "video_url is empty");
    }
    if (ci_prefix(uri, uri_len, "http://") || ci_prefix(uri, uri_len, "https://")) {
        return fail_uri(error, error_size,
                        "remote video URLs are not supported; use a base64 data: URI");
    }
    if (!ci_prefix(uri, uri_len, "data:")) {
        return fail_uri(error, error_size, "video_url must be a base64 data: URI");
    }

    const char *comma = memchr(uri + 5, ',', uri_len - 5);
    if (comma == nullptr) {
        return fail_uri(error, error_size, "malformed data: URI (missing comma)");
    }
    const char *meta = uri + 5;
    const size_t meta_len = (size_t)(comma - meta);

    const char *semi = memchr(meta, ';', meta_len);
    if (semi == nullptr) {
        return fail_uri(error, error_size, "video data: URI must be base64-encoded");
    }
    const size_t mime_len = (size_t)(semi - meta);
    if (!ci_prefix(meta, mime_len, "video/") || mime_len <= 6) {
        return fail_uri(error, error_size, "data: URI media type must be video/*");
    }

    const char *last_semi = semi;
    for (const char *p = semi + 1; p < comma; p++) {
        if (*p == ';') {
            last_semi = p;
        }
    }
    const char *enc = last_semi + 1;
    const size_t enc_len = (size_t)(comma - enc);
    if (!ci_equals(enc, enc_len, "base64")) {
        return fail_uri(error, error_size, "video data: URI must be base64-encoded");
    }

    *b64 = comma + 1;
    *b64_len = uri_len - (size_t)((comma + 1) - uri);
    return true;
}
