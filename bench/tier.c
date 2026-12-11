/*
 * Two-tier attention (rf_inkling_tier.h) against exact attention on real text:
 *
 *   bench_tier MODEL TOKENS [--context C] [--steps N] [--top K[,K...]] [--reps R]
 *
 * TOKENS is a file of comma-separated token ids (llama-tokenize --ids, brackets removed). The
 * first C tokens go in as a prompt (rf_inkling_forward_prefill; the tier is kept all the same).
 * Then, for each of N steps, the same two tokens run with the tier, with the tier and its tail
 * (rf_inkling_tier_tail), and exactly, from the same caches, and the first one's logits are
 * compared: top-1 agreement, KL divergence of each tier's distribution from the exact one,
 * and how often exact attention predicts the text. Then R single-token steps at position C
 * time all three. Up to 4 values of K, compared and timed in turn. Not part of
 * tools/bench.sh: it needs the model file.
 */

#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
#include "rf_inkling_ops.h"
#include "rf_ops.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    (void)clock_gettime(CLOCK_MONOTONIC, &t); // NOLINT(misc-include-cleaner)
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

enum {
    MAX_TOPS = 4
};

struct options {
    uint32_t context;
    uint32_t steps;
    uint32_t top; /* the one being measured */
    uint32_t tops[MAX_TOPS];
    uint32_t n_tops;
    uint32_t reps;
};

/* "K,K,...": up to MAX_TOPS values from 1 to 65536. */
static bool parse_tops(const char *text, struct options *o)
{
    o->n_tops = 0;
    for (const char *p = text; *p != '\0' && o->n_tops < MAX_TOPS;) {
        char *end = nullptr;
        const long v = strtol(p, &end, 10);
        if (end == p || v < 1 || v > 65536 || (*end != ',' && *end != '\0')) {
            return false;
        }
        o->tops[o->n_tops++] = (uint32_t)v;
        p = *end == ',' ? end + 1 : end;
    }
    return o->n_tops > 0;
}

static bool parse_args(int argc, char **argv, struct options *o)
{
    for (int i = 3; i < argc; i += 2) {
        if (i + 1 >= argc) {
            return false;
        }
        if (strcmp(argv[i], "--top") == 0) {
            if (!parse_tops(argv[i + 1], o)) {
                return false;
            }
            continue;
        }
        const long v = strtol(argv[i + 1], nullptr, 10);
        if (strcmp(argv[i], "--context") == 0 && v >= 1 && v <= RF_INKLING_ATTENTION_MAX_KEYS / 2) {
            o->context = (uint32_t)v;
        } else if (strcmp(argv[i], "--steps") == 0 && v >= 1 && v <= 100000) {
            o->steps = (uint32_t)v;
        } else if (strcmp(argv[i], "--reps") == 0 && v >= 0 && v <= 1000) {
            o->reps = (uint32_t)v;
        } else {
            return false;
        }
    }
    return argc >= 3;
}

/* The ids in the file, or null; *n gets how many. */
static int32_t *read_tokens(const char *path, uint32_t *n)
{
    FILE *file = fopen(path, "r");
    if (file == nullptr) {
        return nullptr;
    }
    size_t cap = 1 << 16;
    size_t count = 0;
    int32_t *ids = malloc(cap * sizeof *ids);
    char word[32];
    while (ids != nullptr && fscanf(file, " %31[0-9]%*[ ,\n]", word) == 1) {
        const long v = strtol(word, nullptr, 10);
        if (count == cap) {
            cap *= 2;
            int32_t *more = realloc(ids, cap * sizeof *ids);
            if (more == nullptr) {
                free(ids);
                ids = nullptr;
                break;
            }
            ids = more;
        }
        ids[count++] = (int32_t)v;
    }
    (void)fclose(file);
    *n = (uint32_t)count;
    return ids;
}

/* KL(exact || tier) of the softmaxes, and whether the argmaxes agree. */
static double kl_divergence(const float *exact, const float *tier, bool *same_top)
{
    size_t best_e = 0;
    size_t best_t = 0;
    for (size_t i = 1; i < RF_INKLING_VOCAB; i++) {
        best_e = exact[i] > exact[best_e] ? i : best_e;
        best_t = tier[i] > tier[best_t] ? i : best_t;
    }
    *same_top = best_e == best_t;
    double se = 0.0;
    double st = 0.0;
    for (size_t i = 0; i < RF_INKLING_VOCAB; i++) {
        se += exp((double)exact[i] - (double)exact[best_e]);
        st += exp((double)tier[i] - (double)tier[best_t]);
    }
    double kl = 0.0;
    for (size_t i = 0; i < RF_INKLING_VOCAB; i++) {
        const double le = (double)exact[i] - (double)exact[best_e] - log(se);
        const double lt = (double)tier[i] - (double)tier[best_t] - log(st);
        kl += exp(le) * (le - lt);
    }
    return kl;
}

static bool prefill(struct rf_inkling_forward *f, const int32_t *seq, uint32_t context)
{
    const double start = now();
    for (uint32_t at = 0; at < context;) {
        const uint32_t n =
            context - at < RF_INKLING_PREFILL_MAX ? context - at : RF_INKLING_PREFILL_MAX;
        if (!rf_inkling_forward_prefill(f, seq + at, n, nullptr, nullptr)) {
            return false;
        }
        at += n;
        if (at % 16384 == 0) {
            (void)fprintf(stderr, "prefill %u / %u (%.0f tok/s)\n", at, context,
                          (double)at / (now() - start));
        }
    }
    return true;
}

struct agreement {
    uint32_t agree;
    double kl_sum;
    double kl_max;
};

static void agreement_add(struct agreement *a, const float *exact, const float *tier)
{
    bool same = false;
    const double kl = kl_divergence(exact, tier, &same);
    a->agree += same;
    a->kl_sum += kl;
    a->kl_max = kl > a->kl_max ? kl : a->kl_max;
}

static void agreement_print(const struct options *o, uint32_t skip, const char *what,
                            const struct agreement *a, uint32_t predicted)
{
    printf("context %u + %u, top %u%s, %u steps: top-1 agreement %.1f%%, KLD mean %.5f max %.5f, "
           "exact predicts the text %.1f%%\n",
           o->context, skip, o->top, what, o->steps, 100.0 * a->agree / o->steps,
           a->kl_sum / o->steps, a->kl_max, 100.0 * predicted / o->steps);
}

/* The pair's logits with the tier (and its tail if `tail`), then back to before it. */
static bool tiered(struct rf_inkling_forward *f, const struct options *o, const int32_t *pair,
                   bool tail, float *logits)
{
    return rf_inkling_forward_set_tier_top(f, o->top) &&
           rf_inkling_forward_set_tier_tail(f, tail) &&
           rf_inkling_forward_batch(f, pair, 2, logits, nullptr) && rf_inkling_forward_rewind(f, 0);
}

/* Steps `skip` to skip + steps - 1 after the context. */
static bool compare(struct rf_inkling_forward *f, const struct options *o, const int32_t *seq,
                    uint32_t skip)
{
    float *tier = malloc((size_t)2 * RF_INKLING_VOCAB * sizeof *tier);
    float *tail = malloc((size_t)2 * RF_INKLING_VOCAB * sizeof *tail);
    float *exact = malloc((size_t)2 * RF_INKLING_VOCAB * sizeof *exact);
    bool ok = tier != nullptr && tail != nullptr && exact != nullptr;
    struct agreement plain = {0};
    struct agreement with_tail = {0};
    uint32_t predicted = 0;
    for (uint32_t s = 0; s < o->steps && ok; s++) {
        const int32_t *pair = seq + o->context + skip + s;
        int32_t ids[2] = {-1, -1};
        ok = tiered(f, o, pair, false, tier) && tiered(f, o, pair, true, tail) &&
             rf_inkling_forward_set_tier_top(f, 0) &&
             rf_inkling_forward_batch(f, pair, 2, exact, ids) && rf_inkling_forward_rewind(f, 1);
        if (ok) {
            agreement_add(&plain, exact, tier);
            agreement_add(&with_tail, exact, tail);
            predicted += ids[0] == pair[1];
        }
    }
    if (ok) {
        agreement_print(o, skip, "", &plain, predicted);
        agreement_print(o, skip, " and tail", &with_tail, predicted);
    }
    free(exact);
    free(tail);
    free(tier);
    return ok;
}

/* ms per single-token step at position C, with top keys (0: exact). */
static double time_steps(struct rf_inkling_forward *f, const struct options *o, const int32_t *seq,
                         uint32_t top, bool tail)
{
    if (!rf_inkling_forward_set_tier_top(f, top) || !rf_inkling_forward_set_tier_tail(f, tail)) {
        return -1.0;
    }
    double total = 0.0;
    for (uint32_t r = 0; r < o->reps + 2; r++) {
        int32_t id = 0;
        if (!rf_inkling_forward_seek(f, o->context)) {
            return -1.0;
        }
        const double start = now();
        if (!rf_inkling_forward_batch(f, seq + o->context, 1, nullptr, &id)) {
            return -1.0;
        }
        total += r >= 2 ? now() - start : 0.0;
    }
    return 1e3 * total / (double)o->reps;
}

/* The comparisons, each top in turn from where the last left the caches, then the timings. */
static bool measure(struct rf_inkling_forward *f, struct options *o, const int32_t *seq)
{
    for (uint32_t i = 0; i < o->n_tops; i++) {
        o->top = o->tops[i];
        if (!compare(f, o, seq, i * o->steps)) {
            return false;
        }
    }
    if (o->reps == 0) {
        return true;
    }
    const double exact = time_steps(f, o, seq, 0, false);
    printf("one token at %u: exact %.2f ms\n", o->context, exact);
    for (uint32_t i = 0; i < o->n_tops && exact >= 0.0; i++) {
        const double tier = time_steps(f, o, seq, o->tops[i], false);
        const double tail = time_steps(f, o, seq, o->tops[i], true);
        printf("one token at %u: top %u %.2f ms, and tail %.2f ms\n", o->context, o->tops[i], tier,
               tail);
        if (tier < 0.0 || tail < 0.0) {
            return false;
        }
    }
    return exact >= 0.0;
}

int main(int argc, char **argv)
{
    struct options o = {.context = 16384, .steps = 64, .tops = {1024}, .n_tops = 1, .reps = 10};
    if (!parse_args(argc, argv, &o)) {
        (void)fputs("usage: bench_tier MODEL TOKENS [--context C] [--steps N] [--top K[,K...]] "
                    "[--reps R]\n",
                    stderr);
        return 2;
    }
    uint32_t n_seq = 0;
    int32_t *seq = read_tokens(argv[2], &n_seq);
    const uint32_t steps = o.n_tops * o.steps;
    if (seq == nullptr || n_seq < o.context + steps + 1) {
        (void)fprintf(stderr, "bench_tier: %s: need %u tokens, have %u\n", argv[2],
                      o.context + steps + 1, n_seq);
        free(seq);
        return 1;
    }
    struct rf_inkling_model *m = nullptr;
    char error[256] = "";
    if (!rf_inkling_model_load(argv[1], &m, error, sizeof error)) {
        (void)fprintf(stderr, "bench_tier: %s: %s\n", argv[1], error);
        free(seq);
        return 1;
    }
    const struct rf_inkling_forward_options fo = {
        .max_context = o.context + steps + 2 * RF_BATCH_MAX, .tier_top = o.tops[0]};
    struct rf_inkling_forward *f = nullptr;
    int status = 1;
    if (rf_inkling_forward_create(m, &fo, &f) && rf_inkling_forward_set_tier_top(f, 0) &&
        prefill(f, seq, o.context)) {
        status = measure(f, &o, seq) ? 0 : 1;
    }
    rf_inkling_forward_free(f);
    rf_inkling_model_free(m);
    free(seq);
    return status;
}
