#include "rf_sha256.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

static void to_hex(const uint8_t d[RF_SHA256_BYTES], char out[65])
{
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < RF_SHA256_BYTES; i++) {
        out[2 * i] = hex[d[i] >> 4];
        out[2 * i + 1] = hex[d[i] & 0x0Fu];
    }
    out[64] = '\0';
}

RF_TEST(fips_180_4_vectors)
{
    static const struct {
        const char *input;
        const char *hex;
    } vectors[] = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
        {"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqr"
         "lmnopqrsmnopqrstnopqrstu",
         "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"},
    };
    for (size_t i = 0; i < sizeof vectors / sizeof vectors[0]; i++) {
        uint8_t digest[RF_SHA256_BYTES];
        char hex[65];
        rf_sha256((const uint8_t *)vectors[i].input, strlen(vectors[i].input), digest);
        to_hex(digest, hex);
        RF_CHECK_STR_EQ(hex, vectors[i].hex);
    }
}

RF_TEST(one_million_a)
{
    static uint8_t buf[1000000];
    memset(buf, 'a', sizeof buf);
    uint8_t digest[RF_SHA256_BYTES];
    char hex[65];
    rf_sha256(buf, sizeof buf, digest);
    to_hex(digest, hex);
    RF_CHECK_STR_EQ(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

RF_TEST(padding_boundary_lengths)
{
    /* Exercise lengths 54..66 around the 56-byte single-vs-double padding block boundary. */
    uint8_t buf[66];
    for (size_t i = 0; i < sizeof buf; i++) {
        buf[i] = (uint8_t)i;
    }
    uint8_t prev[RF_SHA256_BYTES] = {0};
    for (size_t len = 54; len <= 66; len++) {
        uint8_t cur[RF_SHA256_BYTES];
        rf_sha256(buf, len, cur);
        RF_CHECK(memcmp(cur, prev, RF_SHA256_BYTES) != 0);
        memcpy(prev, cur, RF_SHA256_BYTES);
    }
}
