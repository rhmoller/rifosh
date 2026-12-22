#include "rf_http.h"

#include "rf_buf.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

static bool is_tchar(unsigned char c)
{
    if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
        return true;
    }
    return c != '\0' && strchr("!#$%&'*+-.^_`|~", c) != nullptr;
}

static char lower(char c)
{
    return c >= 'A' && c <= 'Z' ? (char)(c - 'A' + 'a') : c;
}

static bool equals_ignoring_case(struct rf_http_span s, const char *text)
{
    const size_t n = strlen(text);
    if (s.n != n) {
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        if (lower(s.p[i]) != lower(text[i])) {
            return false;
        }
    }
    return true;
}

bool rf_http_span_is(struct rf_http_span s, const char *text)
{
    return s.n == strlen(text) && memcmp(s.p, text, s.n) == 0;
}

/* The offset just past the empty line that ends the head, or 0 if there is none in the first
 * `length` bytes. */
static size_t head_end(const char *buf, size_t length)
{
    for (size_t i = 0; i < length; i++) {
        if (buf[i] != '\n') {
            continue;
        }
        if (i + 1 < length && buf[i + 1] == '\n') {
            return i + 2;
        }
        if (i + 2 < length && buf[i + 1] == '\r' && buf[i + 2] == '\n') {
            return i + 3;
        }
    }
    return 0;
}

/* The next line from *at (before end), without its CRLF or LF; false if a CR stands alone. */
static bool next_line(const char *buf, size_t end, size_t *at, struct rf_http_span *line)
{
    const char *nl = memchr(buf + *at, '\n', end - *at);
    size_t stop = end;
    size_t next = end;
    if (nl != nullptr) {
        stop = (size_t)(nl - buf);
        next = stop + 1;
    }
    if (stop > *at && buf[stop - 1] == '\r') {
        stop--;
    }
    *line = (struct rf_http_span){.p = buf + *at, .n = stop - *at};
    *at = next;
    return memchr(line->p, '\r', line->n) == nullptr;
}

/* "METHOD SP target SP HTTP/1.x" */
static enum rf_http_result request_line(struct rf_http_span line, struct rf_http_request *req)
{
    size_t i = 0;
    while (i < line.n && is_tchar((unsigned char)line.p[i])) {
        i++;
    }
    if (i == 0 || i >= line.n || line.p[i] != ' ') {
        return RF_HTTP_BAD;
    }
    req->method = (struct rf_http_span){line.p, i};
    const size_t target = ++i;
    while (i < line.n && line.p[i] > ' ' && line.p[i] < 0x7F) {
        i++;
    }
    if (i == target || i >= line.n || line.p[i] != ' ') {
        return RF_HTTP_BAD;
    }
    struct rf_http_span t = {line.p + target, i - target};
    const char *q = memchr(t.p, '?', t.n);
    req->path = t;
    req->query = (struct rf_http_span){0};
    if (q != nullptr) {
        req->path.n = (size_t)(q - t.p);
        req->query = (struct rf_http_span){q + 1, t.n - req->path.n - 1};
    }
    const struct rf_http_span version = {line.p + i + 1, line.n - i - 1};
    if (version.n != 8 || memcmp(version.p, "HTTP/", 5) != 0 || version.p[6] != '.' ||
        version.p[5] < '0' || version.p[5] > '9' || version.p[7] < '0' || version.p[7] > '9') {
        return RF_HTTP_BAD;
    }
    if (version.p[5] != '1' || version.p[7] > '1') {
        return RF_HTTP_BAD_VERSION;
    }
    req->minor_version = version.p[7] - '0';
    return RF_HTTP_OK;
}

/* "name: value" with optional whitespace around the value; no folding. */
static enum rf_http_result header_line(struct rf_http_span line, struct rf_http_header *h)
{
    size_t i = 0;
    while (i < line.n && is_tchar((unsigned char)line.p[i])) {
        i++;
    }
    if (i == 0 || i >= line.n || line.p[i] != ':') {
        return RF_HTTP_BAD;
    }
    h->name = (struct rf_http_span){line.p, i};
    size_t start = i + 1;
    size_t end = line.n;
    while (start < end && (line.p[start] == ' ' || line.p[start] == '\t')) {
        start++;
    }
    while (end > start && (line.p[end - 1] == ' ' || line.p[end - 1] == '\t')) {
        end--;
    }
    for (size_t k = start; k < end; k++) {
        const unsigned char c = (unsigned char)line.p[k];
        if ((c < ' ' && c != '\t') || c == 0x7F) {
            return RF_HTTP_BAD;
        }
    }
    h->value = (struct rf_http_span){line.p + start, end - start};
    return RF_HTTP_OK;
}

static bool parse_length(struct rf_http_span v, size_t *out)
{
    if (v.n == 0) {
        return false;
    }
    size_t n = 0;
    for (size_t i = 0; i < v.n; i++) {
        if (v.p[i] < '0' || v.p[i] > '9' || n > (SIZE_MAX - 9) / 10) {
            return false;
        }
        n = n * 10 + (size_t)(v.p[i] - '0');
    }
    *out = n;
    return true;
}

/* Whether the comma-separated list v holds token (case ignored). */
static bool list_has(struct rf_http_span v, const char *token)
{
    size_t i = 0;
    while (i < v.n) {
        while (i < v.n && (v.p[i] == ' ' || v.p[i] == '\t' || v.p[i] == ',')) {
            i++;
        }
        const size_t start = i;
        while (i < v.n && v.p[i] != ',' && v.p[i] != ' ' && v.p[i] != '\t') {
            i++;
        }
        if (i > start &&
            equals_ignoring_case((struct rf_http_span){v.p + start, i - start}, token)) {
            return true;
        }
    }
    return false;
}

/* Content-Length, Transfer-Encoding and Connection, from the parsed headers. */
static enum rf_http_result framing(struct rf_http_request *req)
{
    bool has_length = false;
    req->keep_alive = req->minor_version == 1;
    for (size_t i = 0; i < req->n_headers; i++) {
        const struct rf_http_header *h = &req->headers[i];
        size_t length = 0;
        if (equals_ignoring_case(h->name, "transfer-encoding")) {
            return RF_HTTP_NO_LENGTH;
        }
        if (equals_ignoring_case(h->name, "content-length")) {
            if (!parse_length(h->value, &length) || (has_length && length != req->content_length)) {
                return RF_HTTP_BAD;
            }
            has_length = true;
            req->content_length = length;
        } else if (equals_ignoring_case(h->name, "expect")) {
            req->expect_continue = req->minor_version == 1 && list_has(h->value, "100-continue");
        } else if (equals_ignoring_case(h->name, "connection")) {
            if (list_has(h->value, "close")) {
                req->keep_alive = false;
            } else if (list_has(h->value, "keep-alive")) {
                req->keep_alive = true;
            }
        }
    }
    return RF_HTTP_OK;
}

enum rf_http_result rf_http_parse(const char *buf, size_t length, struct rf_http_request *req)
{
    *req = (struct rf_http_request){0};
    const size_t scan = length < RF_HTTP_MAX_HEAD ? length : RF_HTTP_MAX_HEAD;
    const size_t end = head_end(buf, scan);
    if (end == 0) {
        return length >= RF_HTTP_MAX_HEAD ? RF_HTTP_TOO_LARGE : RF_HTTP_INCOMPLETE;
    }
    size_t at = 0;
    struct rf_http_span line;
    if (!next_line(buf, end, &at, &line)) {
        return RF_HTTP_BAD;
    }
    const enum rf_http_result first = request_line(line, req);
    if (first != RF_HTTP_OK) {
        return first;
    }
    for (;;) {
        if (!next_line(buf, end, &at, &line)) {
            return RF_HTTP_BAD;
        }
        if (line.n == 0) {
            break; /* the empty line */
        }
        if (req->n_headers == RF_HTTP_MAX_HEADERS) {
            return RF_HTTP_TOO_LARGE;
        }
        if (header_line(line, &req->headers[req->n_headers]) != RF_HTTP_OK) {
            return RF_HTTP_BAD;
        }
        req->n_headers++;
    }
    req->head_length = end;
    return framing(req);
}

const struct rf_http_span *rf_http_header(const struct rf_http_request *req, const char *name)
{
    for (size_t i = 0; i < req->n_headers; i++) {
        if (equals_ignoring_case(req->headers[i].name, name)) {
            return &req->headers[i].value;
        }
    }
    return nullptr;
}

const char *rf_http_reason(int status)
{
    switch (status) {
    case 200:
        return "OK";
    case 204:
        return "No Content";
    case 400:
        return "Bad Request";
    case 401:
        return "Unauthorized";
    case 403:
        return "Forbidden";
    case 404:
        return "Not Found";
    case 405:
        return "Method Not Allowed";
    case 411:
        return "Length Required";
    case 413:
        return "Content Too Large";
    case 431:
        return "Request Header Fields Too Large";
    case 500:
        return "Internal Server Error";
    case 503:
        return "Service Unavailable";
    case 505:
        return "HTTP Version Not Supported";
    default:
        return "";
    }
}

void rf_http_response_head(struct rf_buf *b, int status, const char *content_type,
                           size_t content_length, bool keep_alive, const char *cors)
{
    rf_buf_printf(b, "HTTP/1.1 %d %s\r\n", status, rf_http_reason(status));
    if (content_type != nullptr) {
        rf_buf_printf(b, "Content-Type: %s\r\n", content_type);
    }
    if (content_length != SIZE_MAX) {
        rf_buf_printf(b, "Content-Length: %zu\r\n", content_length);
    } else {
        rf_buf_append_str(b, "Cache-Control: no-cache\r\n");
    }
    rf_buf_append_str(b, keep_alive && content_length != SIZE_MAX ? "Connection: keep-alive\r\n"
                                                                  : "Connection: close\r\n");
    if (cors != nullptr) {
        rf_buf_printf(b,
                      "Access-Control-Allow-Origin: %s\r\n"
                      "Access-Control-Allow-Headers: *\r\n"
                      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
                      cors);
    }
    rf_buf_append_str(b, "\r\n");
}

void rf_http_sse_event(struct rf_buf *b, const char *data, size_t length)
{
    rf_buf_append_str(b, "data: ");
    rf_buf_append(b, data, length);
    rf_buf_append_str(b, "\n\n");
}
