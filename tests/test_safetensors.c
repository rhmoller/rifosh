#include "rf_safetensors.h"
#include "rf_test.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *make_st(const char *hdr_json, const uint8_t *payload, size_t payload_len,
                        size_t *out_len)
{
    const size_t hlen = strlen(hdr_json);
    const size_t total = 8U + hlen + payload_len;
    uint8_t *buf = malloc(total);
    if (buf == nullptr) {
        return nullptr;
    }
    const uint64_t h64 = hlen;
    memcpy(buf, &h64, 8U);
    for (size_t i = 0; i < hlen; i++) {
        buf[8U + i] = (uint8_t)hdr_json[i];
    }
    if (payload_len > 0) {
        memcpy(buf + 8U + hlen, payload, payload_len);
    }
    *out_len = total;
    return buf;
}

RF_TEST(safetensors_parses_valid_header_and_metadata)
{
    const char *hdr =
        "{\"__metadata__\":{\"format\":\"pt\"},"
        "\"a.trellis\":{\"dtype\":\"I16\",\"shape\":[1,1,48],\"data_offsets\":[0,96]},"
        "\"a.mul1\":{\"dtype\":\"I32\",\"shape\":[],\"data_offsets\":[96,100]},"
        "\"a.suh\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[100,108]}}";
    uint8_t payload[108];
    for (size_t i = 0; i < sizeof payload; i++) {
        payload[i] = (uint8_t)i;
    }
    size_t len = 0;
    uint8_t *buf = make_st(hdr, payload, sizeof payload, &len);
    RF_CHECK(buf != nullptr);

    struct rf_safetensors st = {0};
    char err[128] = {0};
    RF_CHECK(rf_st_parse(buf, len, &st, err, sizeof err));
    RF_CHECK_UINT_EQ(st.tensor_count, 3);

    const struct rf_st_tensor *t = rf_st_find(&st, "a.trellis");
    RF_CHECK(t != nullptr);
    RF_CHECK_UINT_EQ(t->dtype, RF_ST_I16);
    RF_CHECK_UINT_EQ(t->ndim, 3);
    RF_CHECK_UINT_EQ(t->shape[0], 1);
    RF_CHECK_UINT_EQ(t->shape[1], 1);
    RF_CHECK_UINT_EQ(t->shape[2], 48);
    RF_CHECK_UINT_EQ(t->size, 96);
    RF_CHECK_UINT_EQ(t->data[5], 5);

    const struct rf_st_tensor *m = rf_st_find(&st, "a.mul1");
    RF_CHECK(m != nullptr);
    RF_CHECK_UINT_EQ(m->dtype, RF_ST_I32);
    RF_CHECK_UINT_EQ(m->ndim, 0);
    RF_CHECK_UINT_EQ(m->size, 4);
    RF_CHECK_UINT_EQ(m->data[0], 96);

    const struct rf_st_tensor *s = rf_st_find(&st, "a.suh");
    RF_CHECK(s != nullptr);
    RF_CHECK_UINT_EQ(s->dtype, RF_ST_F16);
    RF_CHECK_UINT_EQ(s->ndim, 1);
    RF_CHECK_UINT_EQ(s->shape[0], 4);
    RF_CHECK(rf_st_find(&st, "missing") == nullptr);

    rf_st_free(&st);
    free(buf);
}

RF_TEST(safetensors_rejects_bad_offsets_and_duplicates)
{
    const uint8_t payload[16] = {0};
    size_t len = 0;
    struct rf_safetensors st = {0};
    char err[128] = {0};

    /* Byte span mismatch */
    uint8_t *bad1 = make_st("{\"x\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[0,4]}}",
                            payload, 16, &len);
    RF_CHECK(!rf_st_parse(bad1, len, &st, err, sizeof err));
    free(bad1);

    /* Offset past EOF */
    uint8_t *bad2 = make_st("{\"x\":{\"dtype\":\"F16\",\"shape\":[16],\"data_offsets\":[0,32]}}",
                            payload, 16, &len);
    RF_CHECK(!rf_st_parse(bad2, len, &st, err, sizeof err));
    free(bad2);

    /* Duplicate name */
    uint8_t *bad3 = make_st("{\"x\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]},"
                            "\"x\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[4,8]}}",
                            payload, 16, &len);
    RF_CHECK(!rf_st_parse(bad3, len, &st, err, sizeof err));
    free(bad3);
}

RF_TEST(tokenizer_hf_parses_pair_and_string_merges)
{
    const char *json =
        "{\"added_tokens\":["
        "{\"id\":8,\"content\":\"<|bos|>\",\"special\":true},"
        "{\"id\":9,\"content\":\"<|user|>\",\"special\":false}"
        "],"
        "\"model\":{\"type\":\"BPE\","
        "\"vocab\":{\"h\":0,\"i\":1,\"hi\":2,\"Ġ\":3,\"a\":4,\"b\":5,\"ab\":6,\"!\":7},"
        "\"merges\":[[\"h\",\"i\"],\"a b\"]}}";
    struct rf_tokenizer tok = {0};
    char err[128] = {0};
    RF_CHECK(rf_tokenizer_parse_hf((const uint8_t *)json, strlen(json), RF_PRE_GPT4O, &tok, err,
                                   sizeof err));
    RF_CHECK_UINT_EQ(tok.vocab.count, 10);
    RF_CHECK(rf_tokenizer_is_control(&tok, 8));
    RF_CHECK(!rf_tokenizer_is_control(&tok, 9));
    RF_CHECK_INT_EQ(rf_tokenizer_find(&tok, "<|bos|>", 7), 8);

    const char *text = "<|bos|>hi ab!";
    int32_t ids[16];
    const size_t n = rf_tokenize(&tok, text, strlen(text), true, ids, 16);
    RF_CHECK_UINT_EQ(n, 5);
    RF_CHECK_INT_EQ(ids[0], 8); /* <|bos|> */
    RF_CHECK_INT_EQ(ids[1], 2); /* hi */
    RF_CHECK_INT_EQ(ids[2], 3); /* space (Ġ) */
    RF_CHECK_INT_EQ(ids[3], 6); /* ab */
    RF_CHECK_INT_EQ(ids[4], 7); /* ! */

    rf_tokenizer_free(&tok);
}
