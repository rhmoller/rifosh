/*
 * rf_http: request heads that parse, that are refused and why, and the response writers.
 */

#include "rf_buf.h"
#include "rf_http.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static enum rf_http_result parse(const char *s, struct rf_http_request *req)
{
    return rf_http_parse(s, strlen(s), req);
}

RF_TEST(a_post_with_a_body)
{
    const char *s = "POST /v1/chat/completions?x=1 HTTP/1.1\r\n"
                    "Host: localhost:8080\r\n"
                    "Content-Type:application/json \r\n"
                    "content-length: 17\r\n"
                    "\r\n"
                    "{\"model\":\"rifo\"}x";
    struct rf_http_request req;
    RF_REQUIRE(parse(s, &req) == RF_HTTP_OK);
    RF_CHECK(rf_http_span_is(req.method, "POST"));
    RF_CHECK(rf_http_span_is(req.path, "/v1/chat/completions"));
    RF_CHECK(rf_http_span_is(req.query, "x=1"));
    RF_CHECK_INT_EQ(req.minor_version, 1);
    RF_CHECK_UINT_EQ(req.n_headers, 3);
    RF_CHECK_UINT_EQ(req.content_length, 17);
    RF_CHECK_UINT_EQ(req.head_length, strlen(s) - 17);
    RF_CHECK(req.keep_alive);
    const struct rf_http_span *type = rf_http_header(&req, "CONTENT-TYPE");
    RF_CHECK(type != nullptr && rf_http_span_is(*type, "application/json"));
    RF_CHECK(!rf_http_span_is(req.method, "PUT"));
    RF_CHECK(!rf_http_span_is(req.method, "POSX"));
    RF_CHECK(rf_http_header(&req, "Accept") == nullptr);
    /* Same length and first letter as Content-Type must not match. */
    RF_CHECK(rf_http_header(&req, "Content-Test") == nullptr);
}

RF_TEST(bare_line_feeds_and_http_1_0)
{
    struct rf_http_request req;
    RF_REQUIRE(parse("GET /health HTTP/1.0\nX-A: 1\n\n", &req) == RF_HTTP_OK);
    RF_CHECK(rf_http_span_is(req.path, "/health"));
    RF_CHECK(req.query.n == 0);
    RF_CHECK_INT_EQ(req.minor_version, 0);
    RF_CHECK(!req.keep_alive);
    RF_CHECK_UINT_EQ(req.content_length, 0);
    RF_REQUIRE(parse("GET / HTTP/1.0\r\nConnection: Keep-Alive\r\n\r\n", &req) == RF_HTTP_OK);
    RF_CHECK(req.keep_alive);
    RF_REQUIRE(parse("GET / HTTP/1.1\r\nConnection: TE, close\r\n\r\n", &req) == RF_HTTP_OK);
    RF_CHECK(!req.keep_alive);
}

RF_TEST(expect_100_continue)
{
    struct rf_http_request req;
    RF_REQUIRE(parse("POST / HTTP/1.1\r\nExpect: 100-Continue\r\nContent-Length: 5\r\n\r\n",
                     &req) == RF_HTTP_OK);
    RF_CHECK(req.expect_continue);
    RF_REQUIRE(parse("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\n", &req) == RF_HTTP_OK);
    RF_CHECK(!req.expect_continue);
    /* another expectation is not this one, and an HTTP/1.0 client is not sent a 100 */
    RF_REQUIRE(parse("POST / HTTP/1.1\r\nExpect: something\r\n\r\n", &req) == RF_HTTP_OK);
    RF_CHECK(!req.expect_continue);
    RF_REQUIRE(parse("POST / HTTP/1.0\r\nExpect: 100-continue\r\n\r\n", &req) == RF_HTTP_OK);
    RF_CHECK(!req.expect_continue);
}

RF_TEST(an_unfinished_head_asks_for_more)
{
    struct rf_http_request req;
    RF_CHECK(parse("", &req) == RF_HTTP_INCOMPLETE);
    RF_CHECK(parse("GET / HTTP/1.1\r\nHost: x\r\n", &req) == RF_HTTP_INCOMPLETE);
    RF_CHECK(parse("GET / HTTP/1.1\r\nHost: x\r\n\r", &req) == RF_HTTP_INCOMPLETE);
}

RF_TEST(malformed_heads_are_bad_requests)
{
    struct rf_http_request req;
    const char *bad[] = {
        "\r\n\r\n",
        "\n\n",
        " / HTTP/1.1\r\n\r\n",
        "GET  / HTTP/1.1\r\n\r\n",
        "GET / HTTP/1.1 \r\n\r\n",
        "GET /\r\n\r\n",
        "GET /\x7f HTTP/1.1\r\n\r\n",
        "G(T / HTTP/1.1\r\n\r\n",
        "GET / http/1.1\r\n\r\n",
        "GET / HTTP/1.10\r\n\r\n",
        "GET /a b HTTP/1.1\r\n\r\n",
        "GET / HTTP/1.1\r\nHost : x\r\n\r\n",
        "GET / HTTP/1.1\r\n: x\r\n\r\n",
        "GET / HTTP/1.1\r\nHost x\r\n\r\n",
        "GET / HTTP/1.1\r\nA: 1\r\n folded\r\n\r\n",
        "GET / HTTP/1.1\r\nA: 1\rB: 2\r\n\r\n",
        "GET / HTTP/1.1\r\nA: \x01\r\n\r\n",
        "GET / HTTP/1.1\r\nA: x\x01\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: 1, 1\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: 99999999999999999999999\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length:\r\n\r\n",
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        if (!RF_CHECK(parse(bad[i], &req) == RF_HTTP_BAD)) {
            rf_test_fail(__FILE__, __LINE__, "accepted: %s", bad[i]);
        }
    }
    /* equal repeats are one length */
    RF_CHECK(parse("POST / HTTP/1.1\r\nContent-Length: 3\r\ncontent-length: 3\r\n\r\n", &req) ==
             RF_HTTP_OK);
    /* Exact (SIZE_MAX - 9) / 10 boundary before the final digit succeeds. */
    char max_len_req[128];
    const size_t boundary = ((SIZE_MAX - 9) / 10) * 10;
    (void)snprintf(max_len_req, sizeof max_len_req,
                   "POST / HTTP/1.1\r\nContent-Length: %zu\r\n\r\n", boundary);
    RF_REQUIRE(parse(max_len_req, &req) == RF_HTTP_OK);
    RF_CHECK_UINT_EQ(req.content_length, boundary);
}

/* A version is HTTP/ digit . digit: anything else is malformed (400); other digits than 1.0
 * and 1.1 are a version we do not speak (505). Each digit's bounds both ways. */
RF_TEST(versions_are_two_digits_and_only_1_0_and_1_1_are_spoken)
{
    struct rf_http_request req;
    static const char *const malformed[] = {"HTTP//.1", "HTTP/:.1", "HTTP/1./",  "HTTP/1.:",
                                            "HTTP/1x1", "HTTPS1.1", "HTTP/1.1 ", "HTTP/11"};
    for (size_t i = 0; i < sizeof malformed / sizeof *malformed; i++) {
        char head[64];
        (void)snprintf(head, sizeof head, "GET / %s\r\n\r\n", malformed[i]);
        if (!RF_CHECK(parse(head, &req) == RF_HTTP_BAD)) {
            (void)fprintf(stderr, "  %s\n", malformed[i]);
        }
    }
    static const char *const unspoken[] = {"HTTP/0.9", "HTTP/9.1", "HTTP/1.9", "HTTP/0.0"};
    for (size_t i = 0; i < sizeof unspoken / sizeof *unspoken; i++) {
        char head[64];
        (void)snprintf(head, sizeof head, "GET / %s\r\n\r\n", unspoken[i]);
        if (!RF_CHECK(parse(head, &req) == RF_HTTP_BAD_VERSION)) {
            (void)fprintf(stderr, "  %s\n", unspoken[i]);
        }
    }
    RF_REQUIRE(parse("GET / HTTP/1.0\r\n\r\n", &req) == RF_HTTP_OK);
    RF_CHECK_INT_EQ(req.minor_version, 0);
}

RF_TEST(other_refusals_have_their_own_status)
{
    struct rf_http_request req;
    RF_CHECK(parse("GET / HTTP/2.0\r\n\r\n", &req) == RF_HTTP_BAD_VERSION);
    RF_CHECK(parse("GET / HTTP/1.2\r\n\r\n", &req) == RF_HTTP_BAD_VERSION);
    RF_CHECK(parse("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", &req) ==
             RF_HTTP_NO_LENGTH);

    struct rf_buf many = {0};
    rf_buf_append_str(&many, "GET / HTTP/1.1\r\n");
    for (int i = 0; i <= RF_HTTP_MAX_HEADERS; i++) {
        rf_buf_printf(&many, "X-%d: %d\r\n", i, i);
    }
    rf_buf_append_str(&many, "\r\n");
    RF_CHECK(parse(rf_buf_str(&many), &req) == RF_HTTP_TOO_LARGE);
    rf_buf_free(&many);

    struct rf_buf huge = {0};
    rf_buf_append_str(&huge, "GET / HTTP/1.1\r\nX: ");
    while (huge.length < RF_HTTP_MAX_HEAD) {
        rf_buf_append_char(&huge, 'a');
    }
    RF_CHECK(parse(rf_buf_str(&huge), &req) == RF_HTTP_TOO_LARGE);
    rf_buf_free(&huge);
}

RF_TEST(response_heads)
{
    struct rf_buf b = {0};
    rf_http_response_head(&b, 200, "application/json", 2, true, nullptr);
    RF_CHECK_STR_EQ(rf_buf_str(&b), "HTTP/1.1 200 OK\r\n"
                                    "Content-Type: application/json\r\n"
                                    "Content-Length: 2\r\n"
                                    "Connection: keep-alive\r\n"
                                    "\r\n");
    rf_buf_truncate(&b, 0);
    /* with an origin, the CORS headers that let its pages call */
    rf_http_response_head(&b, 403, "application/json", 2, true, "https://a.example");
    RF_CHECK_STR_EQ(rf_buf_str(&b), "HTTP/1.1 403 Forbidden\r\n"
                                    "Content-Type: application/json\r\n"
                                    "Content-Length: 2\r\n"
                                    "Connection: keep-alive\r\n"
                                    "Access-Control-Allow-Origin: https://a.example\r\n"
                                    "Access-Control-Allow-Headers: *\r\n"
                                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                                    "\r\n");
    rf_buf_truncate(&b, 0);
    /* a stream ends with the connection */
    rf_http_response_head(&b, 200, "text/event-stream", SIZE_MAX, true, nullptr);
    RF_CHECK(strstr(rf_buf_str(&b), "Content-Length") == nullptr);
    RF_CHECK(strstr(rf_buf_str(&b), "Connection: close\r\n") != nullptr);
    RF_CHECK(strstr(rf_buf_str(&b), "Cache-Control: no-cache\r\n") != nullptr);
    rf_buf_truncate(&b, 0);
    rf_http_sse_event(&b, "{\"a\":1}", 7);
    RF_CHECK_STR_EQ(rf_buf_str(&b), "data: {\"a\":1}\n\n");
    rf_buf_free(&b);
    RF_CHECK_STR_EQ(rf_http_reason(403), "Forbidden");
    RF_CHECK_STR_EQ(rf_http_reason(404), "Not Found");
    RF_CHECK_STR_EQ(rf_http_reason(299), "");
}

/* --- Properties ---------------------------------------------------------------------------- */

struct gen_header {
    char name[16];
    char value[24];
};

/* n characters of set, NUL-terminated. */
static void gen_chars(struct rf_gen *gen, char *out, size_t n, const char *set)
{
    const size_t k = strlen(set);
    for (size_t i = 0; i < n; i++) {
        out[i] = set[rf_gen_below(gen, k)];
    }
    out[n] = '\0';
}

static void gen_line_end(struct rf_gen *gen, struct rf_buf *b)
{
    rf_buf_append_str(b, rf_gen_chance(gen, 70) ? "\r\n" : "\n");
}

static void gen_ows(struct rf_gen *gen, struct rf_buf *b)
{
    while (rf_gen_chance(gen, 25)) {
        rf_buf_append_char(b, rf_gen_chance(gen, 50) ? ' ' : '\t');
    }
}

static bool span_equals(struct rf_http_span s, const char *text)
{
    return s.n == strlen(text) && (s.n == 0 || memcmp(s.p, text, s.n) == 0);
}

/*
 * A request head built from random parts (methods, targets, versions, headers with whitespace
 * around their values, either line end, a Content-Length, a Connection) parses back into
 * those parts; and every shorter prefix of it is only incomplete, never an error.
 */
RF_PROPERTY(generated_heads_parse_into_their_parts, 400)
{
    static const char tchar[] = "abcxyzABCXYZ019!#$%&'*+-.^_`|~";
    static const char pchar[] = "abcXYZ0123456789-._~!$&'()*+,;=:@%/";
    static const char vchar[] = "abc XYZ09!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
    struct rf_buf b = {0};

    char method[12];
    gen_chars(gen, method, 1 + rf_gen_length(gen, 10), "GETPOSDLUAC");
    char path[24] = "/";
    gen_chars(gen, path + 1, rf_gen_length(gen, 20), pchar);
    char query[24] = "";
    const bool has_query = rf_gen_chance(gen, 30);
    if (has_query) {
        gen_chars(gen, query, rf_gen_length(gen, 20), "abc=&%+/?:@");
    }
    const int minor = (int)rf_gen_below(gen, 2);
    rf_buf_printf(&b, "%s %s%s%s HTTP/1.%d", method, path, has_query ? "?" : "", query, minor);
    gen_line_end(gen, &b);

    struct gen_header headers[RF_HTTP_MAX_HEADERS];
    const size_t n_headers = rf_gen_length(gen, 12);
    const bool has_length = rf_gen_chance(gen, 50);
    const size_t length_at = has_length ? (size_t)rf_gen_below(gen, n_headers + 1) : SIZE_MAX;
    const size_t content_length = (size_t)rf_gen_below(gen, 100000);
    const uint64_t connection = rf_gen_below(gen, 3); /* none, close, keep-alive */
    size_t n = 0;
    for (; n < n_headers; n++) {
        struct gen_header *h = &headers[n];
        h->name[0] = 'X';
        h->name[1] = '-';
        gen_chars(gen, h->name + 2, 1 + rf_gen_length(gen, 12), tchar);
        gen_chars(gen, h->value, rf_gen_length(gen, 22), vchar);
        /* the value as the parser keeps it: no whitespace at either end */
        size_t end = strlen(h->value);
        while (end > 0 && h->value[end - 1] == ' ') {
            h->value[--end] = '\0';
        }
        const size_t start = strspn(h->value, " ");
        memmove(h->value, h->value + start, end - start + 1);
    }
    if (has_length) {
        memmove(&headers[length_at + 1], &headers[length_at], (n - length_at) * sizeof *headers);
        (void)snprintf(headers[length_at].name, sizeof headers->name, "Content-Length");
        (void)snprintf(headers[length_at].value, sizeof headers->value, "%zu", content_length);
        n++;
    }
    if (connection != 0) {
        (void)snprintf(headers[n].name, sizeof headers->name, "Connection");
        (void)snprintf(headers[n].value, sizeof headers->value,
                       connection == 1 ? "close" : "keep-alive");
        n++;
    }
    for (size_t i = 0; i < n; i++) {
        rf_buf_printf(&b, "%s:", headers[i].name);
        gen_ows(gen, &b);
        rf_buf_append_str(&b, headers[i].value);
        gen_ows(gen, &b);
        gen_line_end(gen, &b);
    }
    gen_line_end(gen, &b);
    const size_t head = b.length;
    rf_buf_append_str(&b, "body bytes, not looked at");

    struct rf_http_request req;
    const enum rf_http_result result = rf_http_parse(b.data, b.length, &req);
    if (!RF_CHECK(result == RF_HTTP_OK)) {
        (void)fprintf(stderr, "  %.*s\n", (int)head, b.data);
        rf_buf_free(&b);
        return;
    }
    RF_CHECK(span_equals(req.method, method));
    RF_CHECK(span_equals(req.path, path));
    RF_CHECK(span_equals(req.query, query));
    RF_CHECK_INT_EQ(req.minor_version, minor);
    RF_CHECK_UINT_EQ(req.head_length, head);
    RF_CHECK_UINT_EQ(req.content_length, has_length ? content_length : 0);
    if (!RF_CHECK_INT_EQ(req.keep_alive, connection == 0 ? minor == 1 : connection == 2)) {
        (void)fprintf(stderr, "  %.*s\n", (int)head, b.data);
    }
    RF_REQUIRE(req.n_headers == n);
    for (size_t i = 0; i < n; i++) {
        RF_CHECK(span_equals(req.headers[i].name, headers[i].name));
        RF_CHECK(span_equals(req.headers[i].value, headers[i].value));
        const struct rf_http_span *found = rf_http_header(&req, headers[i].name);
        RF_CHECK(found != nullptr);
    }
    for (size_t k = 0; k < head; k++) {
        if (!RF_CHECK(rf_http_parse(b.data, k, &req) == RF_HTTP_INCOMPLETE)) {
            (void)fprintf(stderr, "  the first %zu bytes of: %.*s\n", k, (int)head, b.data);
            break;
        }
    }
    rf_buf_free(&b);
}

/* Exactly RF_HTTP_MAX_HEADERS headers (including uppercase 'Z') must parse and look up without
 * reading past req->headers[n_headers - 1]. */
RF_TEST(max_headers_boundary_and_uppercase_z)
{
    struct rf_buf b = {0};
    rf_buf_append_str(&b, "GET / HTTP/1.1\r\n");
    for (size_t i = 0; i < RF_HTTP_MAX_HEADERS - 1; i++) {
        rf_buf_printf(&b, "X-H-%zu: v%zu\r\n", i, i);
    }
    rf_buf_append_str(&b, "X-Z: zebra\r\n\r\n");
    struct rf_http_request req;
    RF_REQUIRE(rf_http_parse(b.data, b.length, &req) == RF_HTTP_OK);
    RF_CHECK_UINT_EQ(req.n_headers, RF_HTTP_MAX_HEADERS);
    const struct rf_http_span *z = rf_http_header(&req, "x-z");
    RF_REQUIRE(z != nullptr);
    RF_CHECK(span_equals(*z, "zebra"));
    RF_CHECK(rf_http_header(&req, "X-Missing") == nullptr);
    rf_buf_free(&b);
}
