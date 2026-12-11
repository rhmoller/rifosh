/*
 * The whole forward pass per batch size: what checking n drafted tokens costs.
 *
 *   bench_forward MODEL [--position P] [--reps R] [--batch N] [--context C]
 *
 * Decodes a greedy continuation of a fixed prompt to position P + RF_BATCH_MAX (default P
 * 64), then, from position P, times R batches (default 20) of the next n real tokens for each
 * n from 1 to RF_BATCH_MAX, with argmax out, each rewound to P before the next (a single token
 * cannot be rewound: those go on from P). Real text matters: consecutive tokens share
 * experts, which a batch reads once. Prints ms per batch and per token. --batch times that
 * size only (for a profiler). --context C times the batches at position C instead, with the
 * caches holding whatever they hold (rf_inkling_forward_seek): the cost of attention over C keys
 * without filling them. --draft FILE then times blocks of 7 drafts (rf_inkling_draft_block, p_min
 * 0) with the drafter at the same position. Not part of tools/bench.sh: it needs the model file.
 */

#include "rf_inkling_draft.h"
#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
#include "rf_inkling_ops.h"
#include "rf_ops.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    MAX_POSITION = 4096
};

static double now(void)
{
    struct timespec t;
    (void)clock_gettime(CLOCK_MONOTONIC, &t); // NOLINT(misc-include-cleaner)
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

struct options {
    uint32_t position;
    uint32_t reps;
    uint32_t only;    /* 0: every batch size */
    uint32_t context; /* 0: real text up to the position */
    const char *draft;
};

static bool parse_args(int argc, char **argv, struct options *o)
{
    for (int i = 2; i < argc; i += 2) {
        if (i + 1 >= argc) {
            return false;
        }
        if (strcmp(argv[i], "--draft") == 0) {
            o->draft = argv[i + 1];
            continue;
        }
        const long v = strtol(argv[i + 1], nullptr, 10);
        if (strcmp(argv[i], "--position") == 0 && v >= 8 && v <= MAX_POSITION) {
            o->position = (uint32_t)v;
        } else if (strcmp(argv[i], "--reps") == 0 && v >= 1 && v <= 1000) {
            o->reps = (uint32_t)v;
        } else if (strcmp(argv[i], "--batch") == 0 && v >= 1 && v <= RF_BATCH_MAX) {
            o->only = (uint32_t)v;
        } else if (strcmp(argv[i], "--context") == 0 && v >= 1 &&
                   v <= RF_INKLING_ATTENTION_MAX_KEYS / 2) {
            o->context = (uint32_t)v;
        } else {
            return false;
        }
    }
    return argc >= 2;
}

/* The prompt and its greedy continuation, `count` tokens in all, one token at a time. */
static bool greedy(struct rf_inkling_forward *f, int32_t *seq, uint32_t count)
{
    static const int32_t prompt[] = {371, 151451, 149879, 151194, 149884};
    const uint32_t n_prompt = sizeof prompt / sizeof prompt[0];
    memcpy(seq, prompt, sizeof prompt);
    int32_t ids[RF_BATCH_MAX];
    if (!rf_inkling_forward_batch(f, prompt, n_prompt, nullptr, ids)) {
        return false;
    }
    int32_t next = ids[n_prompt - 1];
    for (uint32_t at = n_prompt; at < count; at++) {
        seq[at] = next;
        if (!rf_inkling_forward_batch(f, &seq[at], 1, nullptr, &next)) {
            return false;
        }
    }
    return true;
}

/* Back to position `position` with seq before it in the caches. */
static bool fill(struct rf_inkling_forward *f, const int32_t *seq, uint32_t position)
{
    if (!rf_inkling_forward_reset(f)) {
        return false;
    }
    for (uint32_t at = 0; at < position;) {
        const uint32_t n = position - at < RF_BATCH_MAX ? position - at : RF_BATCH_MAX;
        if (!rf_inkling_forward_batch(f, seq + at, n, nullptr, nullptr)) {
            return false;
        }
        at += n;
    }
    return true;
}

/* R batches of the n tokens at the same position; ms per batch, or a negative on failure. */
static double time_batches(struct rf_inkling_forward *f, const int32_t *tokens, uint32_t n,
                           uint32_t reps)
{
    int32_t ids[RF_BATCH_MAX];
    const double start = now();
    for (uint32_t r = 0; r < reps; r++) {
        if (!rf_inkling_forward_batch(f, tokens, n, nullptr, ids) ||
            (n >= 2 && !rf_inkling_forward_rewind(f, 0))) {
            return -1.0;
        }
    }
    return 1e3 * (now() - start) / (double)reps;
}

/* ms per block of 7 drafts at the bench's position, or a negative on failure. */
static double time_drafts(const struct rf_inkling_model *m, const struct options *o,
                          uint32_t max_context)
{
    struct rf_inkling_draft_model *dm = nullptr;
    char error[256] = "";
    if (!rf_inkling_draft_model_load(o->draft, &dm, error, sizeof error)) {
        (void)fprintf(stderr, "bench_forward: %s: %s\n", o->draft, error);
        return -1.0;
    }
    struct rf_inkling_draft *d = nullptr;
    double ms = -1.0;
    const uint32_t at = o->context > 0 ? o->context : o->position;
    if (rf_inkling_draft_create(dm, m, max_context, &d) && rf_inkling_draft_seek(d, at)) {
        int32_t drafts[RF_INKLING_DRAFT_BLOCK];
        uint32_t made = 0;
        bool ok = rf_inkling_draft_block(d, 1000, 7, 0.0f, drafts, &made); /* warm up */
        const double start = now();
        for (uint32_t r = 0; r < o->reps && ok; r++) {
            ok = rf_inkling_draft_block(d, 1000, 7, 0.0f, drafts, &made);
        }
        ms = ok ? 1e3 * (now() - start) / (double)o->reps : -1.0;
    }
    rf_inkling_draft_free(d);
    rf_inkling_draft_model_free(dm);
    return ms;
}

static bool run(struct rf_inkling_forward *f, const struct options *o, int32_t *seq)
{
    if (!greedy(f, seq, o->position + RF_BATCH_MAX)) {
        return false;
    }
    double one = 0.0;
    for (uint32_t n = 1; n <= RF_BATCH_MAX; n++) {
        if (o->only != 0 && n != o->only) {
            continue;
        }
        /* two batches to warm up, then from position P (or C) again */
        if (o->context > 0) {
            if (!rf_inkling_forward_seek(f, o->context) ||
                time_batches(f, seq + o->position, n, 2) < 0.0 ||
                !rf_inkling_forward_seek(f, o->context)) {
                return false;
            }
        } else if (!fill(f, seq, o->position) || time_batches(f, seq + o->position, n, 2) < 0.0 ||
                   !fill(f, seq, o->position)) {
            return false;
        }
        const double ms = time_batches(f, seq + o->position, n, o->reps);
        if (ms < 0.0) {
            return false;
        }
        one = one == 0.0 ? ms / n : one;
        printf("n=%u  %7.2f ms per batch  %6.2f ms per token  %.2fx one token\n", n, ms, ms / n,
               ms / one);
    }
    return true;
}

int main(int argc, char **argv)
{
    struct options o = {.position = 64, .reps = 20};
    if (!parse_args(argc, argv, &o)) {
        (void)fputs("usage: bench_forward MODEL [--position P] [--reps R] [--batch N] "
                    "[--context C] [--draft FILE]\n",
                    stderr);
        return 2;
    }
    struct rf_inkling_model *m = nullptr;
    char error[256] = "";
    if (!rf_inkling_model_load(argv[1], &m, error, sizeof error)) {
        (void)fprintf(stderr, "bench_forward: %s: %s\n", argv[1], error);
        return 1;
    }
    const uint32_t last = o.context > o.position ? o.context : o.position;
    const struct rf_inkling_forward_options fo = {.max_context = last + o.reps + 4 * RF_BATCH_MAX};
    struct rf_inkling_forward *f = nullptr;
    int status = 1;
    if (rf_inkling_forward_create(m, &fo, &f)) {
        static int32_t seq[MAX_POSITION + RF_BATCH_MAX];
        status = run(f, &o, seq) ? 0 : 1;
        if (status == 0 && o.draft != nullptr) {
            const double ms = time_drafts(m, &o, fo.max_context);
            status = ms < 0.0 ? 1 : 0;
            printf("drafter: %.2f ms per block of 7 drafts\n", ms);
        }
        rf_inkling_forward_free(f);
    }
    rf_inkling_model_free(m);
    return status;
}
