/*
 * Any family's speed as rifosh runs it, through rf_engine: a prompt's prefill, then greedy
 * decoding a token a pass, then (with a drafter) greedy decoding through the drafter.
 *
 *   bench_engine MODEL [--draft FILE] [--prompt N] [--tokens T] [--reps R]
 *
 * The prompt is a fixed English text, repeated to N tokens (default 512). Each of R runs
 * (default 3, after one untimed) starts the sequence again, prefills the prompt and decodes T
 * tokens (default 128). Prints the medians: prefill and decode tokens a second, and with the
 * drafter its decode tokens a second and drafts kept a round. A new family gets these numbers
 * with no code of its own. Needs the model file: not part of tools/bench.sh. Inkling's
 * kernel-level parts are bench_forward and bench_prefill.
 */

#include "rf_engine.h"
#include "rf_families.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    MAX_RUNS = 16,
};

static const char text[] =
    "The river that runs past the old mill was once the busiest road in the valley. Boats "
    "carried grain down to the town and brought back salt, cloth and news. When the railway "
    "came, the boats stopped, the mill wheel rusted, and the children of the millers left for "
    "the cities. Now the water is quiet, and in the evenings herons stand in the shallows. ";

struct options {
    const char *model;
    const char *draft;
    uint32_t prompt;
    uint32_t tokens;
    uint32_t reps;
};

static double now(void)
{
    struct timespec t;
    (void)clock_gettime(CLOCK_MONOTONIC, &t); // NOLINT(misc-include-cleaner)
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static bool parse_count(const char *s, uint32_t most, uint32_t *out)
{
    char *end = nullptr;
    const unsigned long v = strtoul(s, &end, 10);
    if (end == s || *end != '\0' || v == 0 || v > most) {
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_args(int argc, char **argv, struct options *o)
{
    *o = (struct options){.prompt = 512, .tokens = 128, .reps = 3};
    if (argc < 2) {
        return false;
    }
    o->model = argv[1];
    for (int i = 2; i < argc; i++) {
        const bool more = i + 1 < argc;
        if (strcmp(argv[i], "--draft") == 0 && more) {
            o->draft = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && more) {
            if (!parse_count(argv[++i], 65536, &o->prompt)) {
                return false;
            }
        } else if (strcmp(argv[i], "--tokens") == 0 && more) {
            if (!parse_count(argv[++i], 65536, &o->tokens)) {
                return false;
            }
        } else if (strcmp(argv[i], "--reps") == 0 && more) {
            if (!parse_count(argv[++i], MAX_RUNS - 1, &o->reps)) {
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
}

/* The text, again and again, to n tokens. */
static int32_t *prompt_tokens(const struct rf_engine *e, uint32_t n)
{
    int32_t *out = malloc((size_t)n * sizeof *out);
    const size_t length = strlen(text);
    int32_t *piece = malloc(length * sizeof *piece);
    const size_t k = out != nullptr && piece != nullptr
                         ? rf_tokenize(&e->tokenizer, text, length, false, piece, length)
                         : 0;
    if (k == 0 || k > length) {
        free(out);
        free(piece);
        return nullptr;
    }
    for (uint32_t i = 0; i < n; i++) {
        out[i] = piece[i % k];
    }
    free(piece);
    return out;
}

struct run {
    double prefill; /* tokens a second */
    double decode;
};

/* Prefill, then plain greedy decoding. */
static bool plain(struct rf_engine *e, const int32_t *prompt, const struct options *o,
                  struct run *r)
{
    int32_t next = 0;
    const double t0 = now();
    if (!rf_engine_reset(e) || !rf_engine_prefill(e, prompt, o->prompt, nullptr, &next)) {
        return false;
    }
    const double t1 = now();
    for (uint32_t i = 1; i < o->tokens; i++) {
        if (!rf_engine_step(e, next, nullptr, &next)) {
            return false;
        }
    }
    const double t2 = now();
    r->prefill = (double)o->prompt / (t1 - t0);
    r->decode = (double)(o->tokens - 1) / (t2 - t1);
    return true;
}

struct counter {
    uint32_t n;
    uint32_t most;
};

static bool count(void *ctx, int32_t token)
{
    (void)token;
    struct counter *c = ctx;
    return ++c->n < c->most;
}

/* Prefill and greedy decoding through the drafter: decode tokens a second, and kept drafts a
 * round. */
static bool drafted(struct rf_engine *e, const int32_t *prompt, const struct options *o,
                    double *rate, double *kept)
{
    struct counter c = {.most = o->tokens};
    struct rf_spec_stats stats = {0};
    if (!rf_engine_reset(e)) {
        return false;
    }
    const double t0 = now();
    if (!rf_engine_speculate(e, prompt, o->prompt, o->tokens, count, &c, &stats)) {
        return false;
    }
    const double seconds = now() - t0 - stats.prompt_seconds;
    *rate = (double)c.n / seconds;
    *kept = stats.rounds > 0 ? (double)stats.accepted / (double)stats.rounds : 0.0;
    return true;
}

static int by_value(const void *a, const void *b)
{
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, uint32_t n)
{
    qsort(v, n, sizeof *v, by_value);
    return n % 2 != 0 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

int main(int argc, char **argv)
{
    struct options o;
    if (!parse_args(argc, argv, &o)) {
        (void)fprintf(stderr, "usage: bench_engine MODEL [--draft FILE] [--prompt N] "
                              "[--tokens T] [--reps R]\n");
        return 2;
    }
    const struct rf_engine_options eo = {
        .model = o.model, .draft = o.draft, .context = o.prompt + o.tokens + 64};
    struct rf_engine e;
    char error[256] = "";
    if (!rf_engine_open(rf_families, &eo, &e, error, sizeof error)) {
        (void)fprintf(stderr, "bench_engine: %s\n", error);
        return 1;
    }
    int32_t *prompt = prompt_tokens(&e, o.prompt);
    double prefill[MAX_RUNS];
    double decode[MAX_RUNS];
    double spec[MAX_RUNS];
    double kept[MAX_RUNS];
    bool ok = prompt != nullptr;
    for (uint32_t r = 0; ok && r <= o.reps; r++) { /* run 0 untimed */
        struct run p = {0};
        ok = plain(&e, prompt, &o, &p);
        prefill[r] = p.prefill;
        decode[r] = p.decode;
        if (ok && e.drafter) {
            ok = drafted(&e, prompt, &o, &spec[r], &kept[r]);
        }
    }
    if (ok) {
        (void)printf("prompt %u tokens, %u decoded, median of %u\n", o.prompt, o.tokens, o.reps);
        (void)printf("prefill   %8.1f tokens/s\n", median(prefill + 1, o.reps));
        (void)printf("decode    %8.1f tokens/s\n", median(decode + 1, o.reps));
        if (e.drafter) {
            (void)printf("drafted   %8.1f tokens/s, %.2f drafts kept a round\n",
                         median(spec + 1, o.reps), median(kept + 1, o.reps));
        }
    } else {
        (void)fprintf(stderr, "bench_engine: a run failed\n");
    }
    free(prompt);
    rf_engine_close(&e);
    return ok ? 0 : 1;
}
