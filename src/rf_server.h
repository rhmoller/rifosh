#ifndef RF_SERVER_H
#define RF_SERVER_H

/*
 * `rifosh serve`: the OpenAI API over HTTP (notes/2026-12-05-server.md), for models of the
 * families it is given (rf_engine), each in its own chat format (rf_chat).
 *
 *   GET  /health, /v1/models
 *   POST /v1/chat/completions   messages, tools, reasoning_effort; streamed or not
 *   POST /v1/completions        a raw prompt (text or token ids)
 *
 * Up to 64 connections are open at once (keep-alive, idle ones closed after 120 s); requests run
 * one at a time, the others waiting until it is done. Web pages may not call unless `cors`
 * names their origin.
 *
 * It serves one model or several. A request's "model" names one, by its id (`alias`, else the
 * file's name without .gguf) or its file's name; without one it goes to the first, and an id it
 * does not serve is a 404. The first model is loaded at the start, each other one at its first
 * request; it then stays. A model that cannot be loaded while others are unloads the one used
 * longest ago and tries again, until it is loaded or alone.
 *
 * Each model's engine holds a few sequences (`slots`): a request goes on from the one whose
 * tokens it starts with, or from the one's snapshot (rf_engine_save) its prompt leaves after;
 * otherwise the one used longest ago starts over. Every request uses the drafter if one is
 * loaded, a sampled one too: its tokens are the ones plain decoding would sample.
 */

#include "rf_engine.h"

#include <stddef.h>
#include <stdint.h>

/* One model to serve, and how. */
struct rf_serve_model {
    const char *model;
    const char *draft;         /* or null */
    const char *mmproj;        /* or null: vision projector */
    uint32_t image_max_tokens; /* 0: the family's default cap */
    const char *alias;         /* the model's id in the API; default the file name without .gguf */
    uint32_t context;
    uint32_t n_draft;
    float p_min;
    uint32_t slots; /* sequences the engine holds (rf_engine_options.sequences) */
};

struct rf_serve_options {
    const struct rf_engine_model *const *families; /* rf_engine_open's */
    const struct rf_serve_model *models;           /* the first is loaded at the start */
    size_t n_models;                               /* at least 1 */
    const char *host;                              /* an IPv4 address; default 127.0.0.1 */
    uint16_t port;
    /* the origin whose web pages may call ("*": any), with the CORS headers that let them;
     * null: none, and a request that names an Origin (a page's) is refused with a 403 */
    const char *cors;
    const char *api_key;      /* optional Bearer / x-api-key secret; null disables auth */
    const char *cache_dir;    /* optional NVMe KV+state cache directory; null disables */
    uint64_t cache_max_bytes; /* disk cache budget in bytes; 0: default (32 GiB) */
    size_t max_body;          /* max HTTP request body in bytes; 0: default (32 MiB) */
    bool quiet;               /* no log on stderr */
};

/* Serves until SIGINT or SIGTERM. Returns the process exit status. */
int rf_serve(const struct rf_serve_options *o);

/*
 * The server for one connection that is already there, without a listener (host and port are
 * not read): it starts as rf_serve does, answers the requests arriving on fd (a connected
 * stream socket) until the client closes it or a request ends the connection, closes fd and
 * stops. False if it could not start. For the fuzz target, which is the client on a socket
 * pair.
 */
bool rf_serve_connection(const struct rf_serve_options *o, int fd);

#endif
