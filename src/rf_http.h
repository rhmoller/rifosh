#ifndef RF_HTTP_H
#define RF_HTTP_H

/*
 * HTTP/1.1 for the server (RFC 9112), the parts a local API server needs: a request-head
 * parser over a buffer (no sockets here), bodies by Content-Length only, and the response
 * heads, including the one for a server-sent event stream.
 *
 * A request's head is the request line and the header lines up to an empty line. Line ends may
 * be CRLF or a bare LF (RFC 9112 2.2). Obsolete line folding, a Transfer-Encoding (chunked
 * bodies), conflicting Content-Lengths and anything but HTTP/1.0 or 1.1 are refused.
 */

#include "rf_buf.h"

#include <stddef.h>

enum {
    RF_HTTP_MAX_HEAD = 16 * 1024,
    RF_HTTP_MAX_HEADERS = 64
};

enum rf_http_result {
    RF_HTTP_INCOMPLETE,  /* no empty line yet: read more */
    RF_HTTP_OK,          /* the head parsed; the body is content_length bytes after it */
    RF_HTTP_BAD,         /* 400 */
    RF_HTTP_TOO_LARGE,   /* 431: the head passes RF_HTTP_MAX_HEAD or has too many headers */
    RF_HTTP_NO_LENGTH,   /* 411: a Transfer-Encoding instead of a Content-Length */
    RF_HTTP_BAD_VERSION, /* 505 */
};

struct rf_http_span {
    const char *p; /* into the parsed buffer */
    size_t n;
};

struct rf_http_header {
    struct rf_http_span name;
    struct rf_http_span value; /* without the whitespace around it */
};

struct rf_http_request {
    struct rf_http_span method;
    struct rf_http_span path;  /* the target without its query */
    struct rf_http_span query; /* after '?', or empty */
    int minor_version;         /* HTTP/1.minor_version */
    struct rf_http_header headers[RF_HTTP_MAX_HEADERS];
    size_t n_headers;
    size_t head_length; /* bytes up to and with the empty line */
    size_t content_length;
    bool keep_alive; /* HTTP/1.1 unless "Connection: close"; 1.0 only with "keep-alive" */
    /* "Expect: 100-continue" (HTTP/1.1 only): the client waits for a 100 before its body */
    bool expect_continue;
};

/* Parses the head at the start of buf (length bytes so far). */
enum rf_http_result rf_http_parse(const char *buf, size_t length, struct rf_http_request *req);

/* The value of the first header named name (ASCII case ignored), or null. */
const struct rf_http_span *rf_http_header(const struct rf_http_request *req, const char *name);

/* Whether s is exactly text (case kept). */
bool rf_http_span_is(struct rf_http_span s, const char *text);

/* The reason phrase of a status the server sends ("" for others). */
const char *rf_http_reason(int status);

/*
 * A response head: status line, Content-Type, Content-Length (unless content_length is
 * SIZE_MAX: then a stream that ends with the connection), Connection, and with an origin in
 * cors ("*" for any) the CORS headers that let a web page of that origin call. Ends with the
 * empty line.
 */
void rf_http_response_head(struct rf_buf *b, int status, const char *content_type,
                           size_t content_length, bool keep_alive, const char *cors);

/* One server-sent event carrying data (one line: JSON has no raw newlines): "data: ...\n\n". */
void rf_http_sse_event(struct rf_buf *b, const char *data, size_t length);

#endif
