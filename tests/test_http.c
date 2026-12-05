/*
 * rf_http: request heads that parse, that are refused and why, and the response writers.
 */

#include "rf_buf.h"
#include "rf_http.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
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
    RF_CHECK(rf_http_header(&req, "Accept") == nullptr);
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
        "GET  / HTTP/1.1\r\n\r\n",
        "GET / HTTP/1.1 \r\n\r\n",
        "GET /\r\n\r\n",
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
    rf_http_response_head(&b, 200, "application/json", 2, true);
    RF_CHECK_STR_EQ(rf_buf_str(&b), "HTTP/1.1 200 OK\r\n"
                                    "Content-Type: application/json\r\n"
                                    "Content-Length: 2\r\n"
                                    "Connection: keep-alive\r\n"
                                    "Access-Control-Allow-Origin: *\r\n"
                                    "Access-Control-Allow-Headers: *\r\n"
                                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                                    "\r\n");
    rf_buf_truncate(&b, 0);
    /* a stream ends with the connection */
    rf_http_response_head(&b, 200, "text/event-stream", SIZE_MAX, true);
    RF_CHECK(strstr(rf_buf_str(&b), "Content-Length") == nullptr);
    RF_CHECK(strstr(rf_buf_str(&b), "Connection: close\r\n") != nullptr);
    RF_CHECK(strstr(rf_buf_str(&b), "Cache-Control: no-cache\r\n") != nullptr);
    rf_buf_truncate(&b, 0);
    rf_http_sse_event(&b, "{\"a\":1}", 7);
    RF_CHECK_STR_EQ(rf_buf_str(&b), "data: {\"a\":1}\n\n");
    rf_buf_free(&b);
    RF_CHECK_STR_EQ(rf_http_reason(404), "Not Found");
    RF_CHECK_STR_EQ(rf_http_reason(299), "");
}
