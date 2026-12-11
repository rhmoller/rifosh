/*
 * Prompt processing speed on real text:
 *
 *   bench_prefill MODEL TOKENS [--tokens N] [--batch P] [--reps R] [--compare C]
 *
 * TOKENS is a file of comma-separated token ids (as bench_tier's). Feeds the first N tokens
 * (default 2048) from position 0, P at a time (default RF_INKLING_PREFILL_MAX; up to RF_BATCH_MAX
 * through rf_inkling_forward_batch), R times (default 3, after one untimed run), and prints tokens
 * per second. --compare C instead feeds C prompts, the first N tokens in batches of P
 * (prefill) and in batches of RF_BATCH_MAX, each prompt P tokens longer than the last, and
 * compares the last token's logits: top-1 agreement and KL divergence. Not part of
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

struct options {
    uint32_t tokens;
    uint32_t batch;
    uint32_t reps;
    uint32_t compare;
};

static bool parse_args(int argc, char **argv, struct options *o)
{
    for (int i = 3; i < argc; i += 2) {
        if (i + 1 >= argc) {
            return false;
        }
        const long v = strtol(argv[i + 1], nullptr, 10);
        if (strcmp(argv[i], "--tokens") == 0 && v >= 1 && v <= RF_INKLING_ATTENTION_MAX_KEYS / 2) {
            o->tokens = (uint32_t)v;
        } else if (strcmp(argv[i], "--batch") == 0 && v >= 1 && v <= RF_INKLING_PREFILL_MAX) {
            o->batch = (uint32_t)v;
        } else if (strcmp(argv[i], "--reps") == 0 && v >= 1 && v <= 100) {
            o->reps = (uint32_t)v;
        } else if (strcmp(argv[i], "--compare") == 0 && v >= 1 && v <= 1000) {
            o->compare = (uint32_t)v;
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

/* The first o->tokens of seq from position 0; seconds, or a negative on failure. */
static double feed(struct rf_inkling_forward *f, const struct options *o, const int32_t *seq)
{
    if (!rf_inkling_forward_reset(f)) {
        return -1.0;
    }
    const double start = now();
    for (uint32_t at = 0; at < o->tokens;) {
        const uint32_t n = o->tokens - at < o->batch ? o->tokens - at : o->batch;
        int32_t top = 0;
        const bool ok = n <= RF_BATCH_MAX && o->batch <= RF_BATCH_MAX
                            ? rf_inkling_forward_batch(f, seq + at, n, nullptr, nullptr)
                            : rf_inkling_forward_prefill(f, seq + at, n, nullptr, &top);
        if (!ok) {
            return -1.0;
        }
        at += n;
    }
    return now() - start;
}

/* KL(a || b) of the softmaxes, and whether the argmaxes agree. */
static double kl_divergence(const float *a, const float *b, bool *same_top)
{
    size_t top_a = 0;
    size_t top_b = 0;
    for (size_t i = 1; i < RF_INKLING_VOCAB; i++) {
        top_a = a[i] > a[top_a] ? i : top_a;
        top_b = b[i] > b[top_b] ? i : top_b;
    }
    *same_top = top_a == top_b;
    double sa = 0.0;
    double sb = 0.0;
    for (size_t i = 0; i < RF_INKLING_VOCAB; i++) {
        sa += exp((double)a[i] - (double)a[top_a]);
        sb += exp((double)b[i] - (double)b[top_b]);
    }
    double kl = 0.0;
    for (size_t i = 0; i < RF_INKLING_VOCAB; i++) {
        const double la = (double)a[i] - (double)a[top_a] - log(sa);
        const double lb = (double)b[i] - (double)b[top_b] - log(sb);
        kl += exp(la) * (la - lb);
    }
    return kl;
}

/* The last token's logits of seq[0 .. end - 1] fed from position 0, `batch` at a time (prefill
 * above RF_BATCH_MAX). */
static bool last_logits(struct rf_inkling_forward *f, const int32_t *seq, uint32_t end,
                        uint32_t batch, float *logits, float *scratch)
{
    if (!rf_inkling_forward_reset(f)) {
        return false;
    }
    for (uint32_t at = 0; at < end;) {
        const uint32_t n = end - at < batch ? end - at : batch;
        const bool last = at + n == end;
        const bool ok =
            batch > RF_BATCH_MAX
                ? rf_inkling_forward_prefill(f, seq + at, n, last ? logits : nullptr, nullptr)
                : rf_inkling_forward_batch(f, seq + at, n, last ? scratch : nullptr, nullptr);
        if (!ok) {
            return false;
        }
        if (last && batch <= RF_BATCH_MAX) {
            memcpy(logits, scratch + (size_t)(n - 1) * RF_INKLING_VOCAB,
                   RF_INKLING_VOCAB * sizeof *logits);
        }
        at += n;
    }
    return true;
}

/* The prompts of --compare, through both paths. */
static bool compare(struct rf_inkling_forward *f, const struct options *o, const int32_t *seq)
{
    float *prefill = malloc(RF_INKLING_VOCAB * sizeof *prefill);
    float *exact = malloc(RF_INKLING_VOCAB * sizeof *exact);
    float *batch = malloc((size_t)RF_BATCH_MAX * RF_INKLING_VOCAB * sizeof *batch);
    bool ok = prefill != nullptr && exact != nullptr && batch != nullptr;
    uint32_t agree = 0;
    double kl_sum = 0.0;
    double kl_max = 0.0;
    for (uint32_t c = 0; c < o->compare && ok; c++) {
        const uint32_t end = o->tokens + c * o->batch;
        ok = last_logits(f, seq, end, o->batch, prefill, batch) &&
             last_logits(f, seq, end, RF_BATCH_MAX, exact, batch);
        bool same = false;
        const double kl = ok ? kl_divergence(exact, prefill, &same) : 0.0;
        agree += same ? 1 : 0;
        kl_sum += kl;
        kl_max = kl > kl_max ? kl : kl_max;
    }
    if (ok) {
        printf("%u prompts of %u+ tokens in batches of %u against %u: top-1 agreement %.1f%%, "
               "KLD mean %.5f max %.5f\n",
               o->compare, o->tokens, o->batch, (unsigned)RF_BATCH_MAX, 100.0 * agree / o->compare,
               kl_sum / o->compare, kl_max);
    }
    free(batch);
    free(exact);
    free(prefill);
    return ok;
}

int main(int argc, char **argv)
{
    struct options o = {.tokens = 2048, .batch = RF_INKLING_PREFILL_MAX, .reps = 3};
    if (!parse_args(argc, argv, &o)) {
        (void)fputs("usage: bench_prefill MODEL TOKENS [--tokens N] [--batch P] [--reps R] "
                    "[--compare C]\n",
                    stderr);
        return 2;
    }
    uint32_t n_seq = 0;
    int32_t *seq = read_tokens(argv[2], &n_seq);
    const uint32_t needed = o.tokens + (o.compare > 0 ? (o.compare - 1) * o.batch : 0);
    if (seq == nullptr || n_seq < needed) {
        (void)fprintf(stderr, "bench_prefill: %s: need %u tokens, have %u\n", argv[2], needed,
                      n_seq);
        free(seq);
        return 1;
    }
    struct rf_inkling_model *m = nullptr;
    char error[256] = "";
    if (!rf_inkling_model_load(argv[1], &m, error, sizeof error)) {
        (void)fprintf(stderr, "bench_prefill: %s: %s\n", argv[1], error);
        free(seq);
        return 1;
    }
    const struct rf_inkling_forward_options fo = {.max_context = needed};
    struct rf_inkling_forward *f = nullptr;
    int status = 1;
    if (o.compare > 0) {
        status = rf_inkling_forward_create(m, &fo, &f) && compare(f, &o, seq) ? 0 : 1;
    } else if (rf_inkling_forward_create(m, &fo, &f) && feed(f, &o, seq) >= 0.0) {
        double best = -1.0;
        status = 0;
        for (uint32_t r = 0; r < o.reps && status == 0; r++) {
            const double s = feed(f, &o, seq);
            status = s < 0.0 ? 1 : 0;
            best = best < 0.0 || s < best ? s : best;
        }
        if (status == 0) {
            printf("%u tokens in batches of %u: %.1f tok/s (best of %u)\n", o.tokens, o.batch,
                   (double)o.tokens / best, o.reps);
        }
    }
    rf_inkling_forward_free(f);
    rf_inkling_model_free(m);
    free(seq);
    return status;
}
