#ifndef RF_SERVER_H
#define RF_SERVER_H

/*
 * `rifosh serve`: the OpenAI API over HTTP (notes/2026-12-05-server.md), for a model of one of
 * the families it is given (rf_engine), in its own chat format (rf_chat).
 *
 *   GET  /health, /v1/models
 *   POST /v1/chat/completions   messages, tools, reasoning_effort; streamed or not
 *   POST /v1/completions        a raw prompt (text or token ids)
 *
 * Up to 64 connections are open at once (keep-alive, idle ones closed after 120 s); requests run
 * one at a time, the others waiting until it is done. The engine holds a few sequences
 * (`slots`, Qwen4; Inkling one): a request goes on from the one whose tokens it starts with,
 * or from the one's snapshot (rf_engine_save) its prompt leaves after; otherwise the one used
 * longest ago starts over. Every request uses the drafter if one is loaded, a sampled one
 * too: its tokens are the ones plain decoding would sample.
 */

#include "rf_engine.h"

#include <stddef.h>
#include <stdint.h>

struct rf_serve_options {
    const struct rf_engine_model *const *families; /* rf_engine_open's */
    const char *model;
    const char *draft; /* or null */
    const char *host;  /* an IPv4 address; default 127.0.0.1 */
    uint16_t port;
    uint32_t context;
    const char *alias; /* the model's id in the API; default the file name without .gguf */
    uint32_t n_draft;
    float p_min;
    uint32_t slots; /* sequences the engine holds (rf_engine_options.sequences) */
    bool quiet;     /* no log on stderr */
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
