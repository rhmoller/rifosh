/*
 * `rifosh serve` on arbitrary bytes from a client: the whole server (rf_server.h) on the toy
 * family (tests/toy/toy_family.h), which needs no GPU. The input's first byte says how the
 * server runs (HOW below); the rest is what a client sends on one connection, then it stops
 * sending and reads to the end. Whatever the bytes, all the server sends back is whole
 * responses: a status line and headers; then a body of the length it names, which is JSON if
 * it says so; or, for a stream, events to the end of the connection, each JSON, or [DONE] as
 * the last. And a first request that came whole, or was wrong already, is answered. A server
 * is started for every input, so that an input says all there is to say about its run. With
 * FUZZ_SERVE_SHOW set, what the server sent goes to stdout (to look at an input: fuzz_serve_replay
 * FILE).
 */

#include "fuzz_target.h"
#include "rf_buf.h"
#include "rf_engine_model.h"
#include "rf_http.h"
#include "rf_json.h"
#include "rf_server.h"
#include "toy_family.h"

#include <poll.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/poll.h>
#include <sys/socket.h>
#include <unistd.h>

#define FUZZ_ASSERT(condition)                                                                     \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            (void)fprintf(stderr, "fuzz_serve: %s (line %d)\n", #condition, __LINE__);             \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

/* The first byte's bits. */
enum : unsigned {
    HOW_DRAFTER = 1,      /* with the toy's drafter (wrong, unsure or silent now and then) */
    HOW_SLOTS = 2 | 4,    /* 1 to 4 cache slots */
    HOW_FAIL_PASS = 8,    /* the model's third pass after a prompt fails */
    HOW_FAIL_BUFFER = 16, /* a buffer cannot grow in its second */
    HOW_CORS = 32         /* web pages of cors_origin may call (rf_serve_options.cors) */
};

static const char cors_origin[] = "http://a.example";

enum {
    CONTEXT = 1024
}; /* a chat with tools fits: a byte is a token of the toy's */

static const struct rf_engine_model *const families[] = {&toy_family, nullptr};

/* ---------------------------------------------------------------- the client */

struct client {
    int fd;
    const uint8_t *send;
    size_t size;
    struct rf_buf got;
};

/* Sends the bytes as the server takes them, reads what it answers meanwhile (a client that
 * only sent would fill the server's way out), then reads to the end. */
static void *client_run(void *arg)
{
    struct client *c = arg;
    size_t sent = 0;
    bool sending = true;
    const short both = (short)((unsigned)POLLIN | (unsigned)POLLOUT);
    for (;;) {
        if (sending && sent == c->size) {
            (void)shutdown(c->fd, SHUT_WR);
            sending = false;
        }
        struct pollfd p = {.fd = c->fd, .events = sending ? both : POLLIN};
        if (poll(&p, 1, -1) < 0) {
            continue;
        }
        const unsigned can = (unsigned)p.revents;
        if ((can & (unsigned)POLLOUT) != 0 && sending) {
            const ssize_t n =
                send(c->fd, c->send + sent, c->size - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n > 0) {
                sent += (size_t)n;
            } else {
                sending = false; /* the server closed: what it sent is still to read */
            }
        }
        if ((can & ~(unsigned)POLLOUT) != 0) { /* something to read, or the end */
            char piece[16384];
            const ssize_t n = recv(c->fd, piece, sizeof piece, MSG_DONTWAIT);
            if (n > 0) {
                rf_buf_append(&c->got, piece, (size_t)n);
            } else {
                return nullptr; /* the end (or a reset: the server closed with bytes unread) */
            }
        }
    }
}

/* ---------------------------------------------------------------- what the server sent */

static bool is_json(const char *p, size_t n)
{
    struct rf_json_doc doc;
    const bool ok = rf_json_parse(p, n, &doc, nullptr, 0);
    if (ok) {
        rf_json_free(&doc);
    }
    return ok;
}

/* The first `what` in p[0..n), or null. */
static const char *find(const char *p, size_t n, const char *what)
{
    const size_t k = strlen(what);
    for (size_t i = 0; i + k <= n; i++) {
        if (memcmp(p + i, what, k) == 0) {
            return p + i;
        }
    }
    return nullptr;
}

/* A stream's events, to the end of what was sent. */
static void check_events(const char *p, size_t n)
{
    static const char start[] = "data: ";
    static const char done[] = "[DONE]";
    while (n > 0) {
        FUZZ_ASSERT(n >= sizeof start - 1 && memcmp(p, start, sizeof start - 1) == 0);
        p += sizeof start - 1;
        n -= sizeof start - 1;
        const char *end = find(p, n, "\n\n");
        FUZZ_ASSERT(end != nullptr);
        const size_t size = (size_t)(end - p);
        if (size == sizeof done - 1 && memcmp(p, done, size) == 0) {
            FUZZ_ASSERT(size + 2 == n); /* the last */
        } else {
            FUZZ_ASSERT(is_json(p, size));
        }
        p += size + 2;
        n -= size + 2;
    }
}

/* Every response, one after another, and nothing else; before one, a 100 Continue may come
 * (the request asked for it). */
static void check_responses(const char *p, size_t n)
{
    static const char status_line[] = "HTTP/1.1 ";
    static const char length[] = "\r\nContent-Length: ";
    static const char go_on[] = "HTTP/1.1 100 Continue\r\n\r\n";
    while (n > 0) {
        if (n >= sizeof go_on - 1 && memcmp(p, go_on, sizeof go_on - 1) == 0) {
            p += sizeof go_on - 1;
            n -= sizeof go_on - 1;
            continue;
        }
        const char *blank = find(p, n, "\r\n\r\n");
        FUZZ_ASSERT(blank != nullptr);
        const size_t head = (size_t)(blank - p) + 4;
        FUZZ_ASSERT(head > sizeof status_line + 3 &&
                    memcmp(p, status_line, sizeof status_line - 1) == 0);
        const char *code = p + sizeof status_line - 1;
        FUZZ_ASSERT(code[0] >= '2' && code[0] <= '5' && code[0] != '3' && code[3] == ' ');
        const bool ok = memcmp(code, "200", 3) == 0 || memcmp(code, "204", 3) == 0;
        FUZZ_ASSERT(ok || code[0] >= '4');
        const char *named = find(p, head, length);
        if (named == nullptr) { /* a stream: to the end of the connection */
            FUZZ_ASSERT(ok && find(p, head, "\r\nContent-Type: text/event-stream\r\n") != nullptr &&
                        find(p, head, "\r\nConnection: close\r\n") != nullptr);
            check_events(p + head, n - head);
            return;
        }
        size_t body = 0;
        for (const char *d = named + sizeof length - 1; *d >= '0' && *d <= '9'; d++) {
            body = body * 10 + (size_t)(*d - '0');
        }
        FUZZ_ASSERT(body <= n - head);
        if (find(p, head, "\r\nContent-Type: application/json\r\n") != nullptr) {
            FUZZ_ASSERT(is_json(p + head, body));
        } else {
            FUZZ_ASSERT(ok); /* an error says what was wrong, in JSON */
        }
        p += head + body;
        n -= head + body;
    }
}

/* Whether what the client sent starts with a request the server must answer: a whole one, or
 * one that is wrong already. (Of a request that never finished arriving there is nothing to
 * say.) */
static bool must_answer(const uint8_t *sent, size_t n)
{
    struct rf_http_request req;
    const enum rf_http_result r = rf_http_parse((const char *)sent, n, &req);
    if (r == RF_HTTP_INCOMPLETE) {
        return false;
    }
    return r != RF_HTTP_OK || n - req.head_length >= req.content_length;
}

/* ---------------------------------------------------------------- one input */

static void set(const char *name, bool on, const char *value)
{
    if (on) {
        (void)setenv(name, value, 1);
    } else {
        (void)unsetenv(name);
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    if (size == 0) {
        return 0;
    }
    const uint8_t how = data[0];
    const bool drafter = (how & HOW_DRAFTER) != 0;
    set("TOY_WRONG_EVERY", drafter, "3");
    set("TOY_UNSURE_EVERY", drafter, "7");
    set("TOY_NOTHING_EVERY", drafter, "5");
    set("TOY_FAIL_PASS", (how & HOW_FAIL_PASS) != 0, "3");
    set("TOY_FAIL_BUFFER", (how & HOW_FAIL_BUFFER) != 0, "2");
    const struct rf_serve_model m = {.model = TOY_MODEL_FILE,
                                     .draft = drafter ? TOY_MODEL_FILE : nullptr,
                                     .context = CONTEXT,
                                     .p_min = -1.0f,
                                     .slots = 1 + (how & HOW_SLOTS) / 2};
    const struct rf_serve_options o = {.families = families,
                                       .models = &m,
                                       .n_models = 1,
                                       .cors = (how & HOW_CORS) != 0 ? cors_origin : nullptr,
                                       .quiet = true};
    int pair[2];
    FUZZ_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    struct client c = {.fd = pair[0], .send = data + 1, .size = size - 1};
    pthread_t thread;
    FUZZ_ASSERT(pthread_create(&thread, nullptr, client_run, &c) == 0);
    FUZZ_ASSERT(rf_serve_connection(&o, pair[1])); /* (closes its end) */
    FUZZ_ASSERT(pthread_join(thread, nullptr) == 0);
    (void)close(pair[0]);
    FUZZ_ASSERT(!c.got.failed);
    if (getenv("FUZZ_SERVE_SHOW") != nullptr) {
        (void)fwrite(rf_buf_str(&c.got), 1, c.got.length, stdout);
        (void)fputc('\n', stdout);
    }
    check_responses(rf_buf_str(&c.got), c.got.length);
    FUZZ_ASSERT(c.got.length > 0 || !must_answer(c.send, c.size));
    rf_buf_free(&c.got);
    return 0;
}
