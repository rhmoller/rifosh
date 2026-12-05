/*
 * rf_http_parse on arbitrary bytes. Every span it returns lies inside the head; a head that
 * parses parses the same from exactly its own bytes and is incomplete one byte short (so reading
 * more never changes an answer once given); and it only asks for more below the size limit.
 */

#include "fuzz_target.h"
#include "rf_http.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define FUZZ_ASSERT(condition)                                                                     \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

static void check_span(struct rf_http_span s, const char *buf, size_t head)
{
    FUZZ_ASSERT(s.n == 0 || (s.p >= buf && s.p + s.n <= buf + head));
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const char *buf = (const char *)data;
    static struct rf_http_request req;
    const enum rf_http_result r = rf_http_parse(buf, size, &req);
    if (r == RF_HTTP_INCOMPLETE) {
        FUZZ_ASSERT(size < RF_HTTP_MAX_HEAD);
        return 0;
    }
    if (r != RF_HTTP_OK) {
        return 0;
    }
    const size_t head = req.head_length;
    FUZZ_ASSERT(head > 0 && head <= size && head <= RF_HTTP_MAX_HEAD);
    check_span(req.method, buf, head);
    check_span(req.path, buf, head);
    check_span(req.query, buf, head);
    FUZZ_ASSERT(req.n_headers <= RF_HTTP_MAX_HEADERS);
    for (size_t i = 0; i < req.n_headers; i++) {
        check_span(req.headers[i].name, buf, head);
        check_span(req.headers[i].value, buf, head);
    }
    const size_t content_length = req.content_length;
    static struct rf_http_request again;
    FUZZ_ASSERT(rf_http_parse(buf, head, &again) == RF_HTTP_OK);
    FUZZ_ASSERT(again.head_length == head && again.content_length == content_length);
    FUZZ_ASSERT(rf_http_parse(buf, head - 1, &again) == RF_HTTP_INCOMPLETE);
    return 0;
}
