#include "rf_base64.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/* Reference base64 encoder for property round-trip tests. */
static size_t encode_ref(const uint8_t *in, size_t n, char *out)
{
    size_t pos = 0;
    size_t i = 0;
    while (i + 3 <= n) {
        const uint32_t v =
            ((uint32_t)in[i] << 16) | ((uint32_t)in[i + 1] << 8) | (uint32_t)in[i + 2];
        out[pos++] = alphabet[(v >> 18) & 63u];
        out[pos++] = alphabet[(v >> 12) & 63u];
        out[pos++] = alphabet[(v >> 6) & 63u];
        out[pos++] = alphabet[v & 63u];
        i += 3;
    }
    const size_t rem = n - i;
    if (rem == 1) {
        const uint32_t v = (uint32_t)in[i] << 16;
        out[pos++] = alphabet[(v >> 18) & 63u];
        out[pos++] = alphabet[(v >> 12) & 63u];
        out[pos++] = '=';
        out[pos++] = '=';
    } else if (rem == 2) {
        const uint32_t v = ((uint32_t)in[i] << 16) | ((uint32_t)in[i + 1] << 8);
        out[pos++] = alphabet[(v >> 18) & 63u];
        out[pos++] = alphabet[(v >> 12) & 63u];
        out[pos++] = alphabet[(v >> 6) & 63u];
        out[pos++] = '=';
    }
    return pos;
}

RF_TEST(rfc4648_vectors)
{
    static const struct {
        const char *enc;
        const char *dec;
    } cases[] = {
        {"", ""},
        {"Zg==", "f"},
        {"Zm8=", "fo"},
        {"Zm9v", "foo"},
        {"Zm9vYg==", "foob"},
        {"Zm9vYmE=", "fooba"},
        {"Zm9vYmFy", "foobar"},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        uint8_t *out = nullptr;
        size_t out_len = 0;
        RF_REQUIRE(rf_base64_decode(cases[i].enc, strlen(cases[i].enc), 64, &out, &out_len));
        const size_t want = strlen(cases[i].dec);
        RF_CHECK_UINT_EQ(out_len, want);
        if (want > 0) {
            RF_REQUIRE(out != nullptr);
            RF_CHECK_MEM_EQ(out, cases[i].dec, want);
        }
        char reenc[16];
        const size_t reenc_len = encode_ref((const uint8_t *)cases[i].dec, want, reenc);
        RF_CHECK_UINT_EQ(reenc_len, strlen(cases[i].enc));
        if (reenc_len > 0) {
            RF_CHECK_MEM_EQ(reenc, cases[i].enc, reenc_len);
        }
        free(out);
    }
}

RF_TEST(whitespace_and_rejections)
{
    uint8_t *out = nullptr;
    size_t out_len = 0;

    /* Embedded ASCII whitespace is skipped. */
    const char *ws = "  Zm9v\r\n\tYmFy  ";
    RF_REQUIRE(rf_base64_decode(ws, strlen(ws), 64, &out, &out_len));
    RF_CHECK_UINT_EQ(out_len, 6);
    RF_CHECK_MEM_EQ(out, "foobar", 6);
    free(out);

    /* Cap enforced before allocating. */
    RF_CHECK(!rf_base64_decode("Zm9vYmFy", 8, 5, &out, &out_len));
    RF_CHECK(out == nullptr && out_len == 0);

    /* Invalid lengths, characters, and padding. */
    static const char *const bad[] = {"Z", "Zg=", "Zg===", "Zg=A", "Z=g=", "Zm9!", "Zm9\x00"};
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        const size_t n = i == 6 ? 4 : strlen(bad[i]);
        RF_CHECK(!rf_base64_decode(bad[i], n, 64, &out, &out_len));
        RF_CHECK(out == nullptr && out_len == 0);
    }
}

RF_TEST(data_uri_parsing)
{
    const char *b64 = nullptr;
    size_t b64_len = 0;
    char err[128] = "";

    const char *ok_uri = "data:image/png;base64,Zm9v";
    RF_REQUIRE(rf_data_uri_parse(ok_uri, strlen(ok_uri), &b64, &b64_len, err, sizeof err));
    RF_CHECK_UINT_EQ(b64_len, 4);
    RF_CHECK_MEM_EQ(b64, "Zm9v", 4);

    const char *upper = "DATA:IMAGE/JPEG;charset=utf-8;BASE64,Zg==";
    RF_REQUIRE(rf_data_uri_parse(upper, strlen(upper), &b64, &b64_len, err, sizeof err));
    RF_CHECK_UINT_EQ(b64_len, 4);
    RF_CHECK_MEM_EQ(b64, "Zg==", 4);

    const char *webp = "data:image/webp;base64,Zm9v";
    RF_REQUIRE(rf_data_uri_parse(webp, strlen(webp), &b64, &b64_len, err, sizeof err));
    RF_CHECK_UINT_EQ(b64_len, 4);
    RF_CHECK_MEM_EQ(b64, "Zm9v", 4);

    static const char *const bad[] = {
        "",
        "http://example.com/a.png",
        "https://example.com/a.png",
        "file:///etc/passwd",
        "data:image/png;base64",
        "data:image/png,raw",
        "data:text/plain;base64,Zm9v",
        "data:video/mp4;base64,Zm9v",
        "data:audio/wav;base64,Zm9v",
        "data:image/svg+xml;base64,Zm9v",
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        err[0] = '\0';
        RF_CHECK(!rf_data_uri_parse(bad[i], strlen(bad[i]), &b64, &b64_len, err, sizeof err));
        RF_CHECK(err[0] != '\0');
    }
}

RF_PROPERTY(round_trip_random_bytes, 400)
{
    uint8_t raw[128];
    char enc[256];
    const size_t n = rf_gen_length(gen, sizeof raw);
    rf_gen_bytes(gen, raw, n);
    const size_t enc_len = encode_ref(raw, n, enc);

    uint8_t *dec = nullptr;
    size_t dec_len = 0;
    RF_REQUIRE(rf_base64_decode(enc, enc_len, sizeof raw, &dec, &dec_len));
    RF_CHECK_UINT_EQ(dec_len, n);
    if (n > 0) {
        RF_REQUIRE(dec != nullptr);
        RF_CHECK_MEM_EQ(dec, raw, n);
    }
    free(dec);
}
