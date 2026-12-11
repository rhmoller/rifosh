/*
 * Model and GPU tiers: rifosh past the window layers' 1024 keys, against llama.cpp's CPU
 * backend. RIFOSH_GOLDEN_LONG_DIR holds two dumps (tools/golden.sh with -f, --top 16 and no
 * tensors; see notes/2026-12-04-long-golden.md):
 *   prompt/  a chat prompt of 1584 tokens (tools/fixtures/golden_long_prompt.txt), then 512
 *            greedy steps: the window rings wrap inside the prefill.
 *   decode/  a 35-token prompt (tools/fixtures/golden_long_decode.txt), then 1200 greedy steps:
 *            the rings wrap one decode step at a time, and the same text runs on both sides
 *            of 1024.
 * Each step keeps llama.cpp's 16 largest logits.
 *
 * Teacher-forced: rifosh is fed llama.cpp's tokens, as rifosh runs (no trace: the production
 * kernels), and each step's logits are compared with llama.cpp's. Only the logits that matter
 * are held to a bound: those within 5 of llama.cpp's largest, and the probability-weighted
 * mean over the 16. Far down the 16 a logit can be off by ~10 (the model's tail moves a lot
 * with small differences in the state) and it carries no probability. rifosh must pick
 * llama.cpp's token wherever llama.cpp's margin is clear, and past 1024 positions the error
 * must stay what it was before.
 *
 * Free running: rifosh's own greedy tokens (the argmax on the device) must be llama.cpp's
 * at every step but near ties, where it goes on with llama.cpp's token.
 *
 * Needs RIFOSH_GOLDEN_LONG_DIR, RIFOSH_MODEL and a GPU. Labels: model, gpu, slow.
 */

#include "rf_file.h"
#include "rf_gpu.h"
#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    TOP = 16,
    WINDOW = 1024, /* the window layers' keys */
    MAX_STEPS = 1 << 12,
    MAX_PROMPT = RF_INKLING_PREFILL_MAX,
};

/* A margin below this is a near tie, where float differences may pick either token. Measured
 * (2026-12-04): rifosh's largest logit is off by up to ~2.5, but disagreements came only
 * below a margin of 0.61. */
static const double tie_margin = 1.0;
/* Logits within this of llama.cpp's largest are held to a bound. */
static const double near_range = 5.0;

struct top {
    int32_t id[TOP];
    float logit[TOP];
};

struct long_dump {
    const char *name;
    int32_t prompt[MAX_PROMPT];
    size_t prompt_count;
    int32_t next[MAX_STEPS];   /* llama.cpp's greedy token after each step */
    struct top top[MAX_STEPS]; /* llama.cpp's largest logits at each step */
    size_t steps;
};

static bool parse_ids(const char *s, int32_t *out, size_t capacity, size_t *count)
{
    *count = 0;
    while (*s != '\0') {
        char *end = nullptr;
        const long v = strtol(s, &end, 10);
        if (end == s || *count == capacity) {
            return false;
        }
        out[(*count)++] = (int32_t)v;
        s = *end == ',' ? end + 1 : end;
    }
    return true;
}

/* "id:logit,..." largest first. */
static bool parse_top(const char *s, struct top *t)
{
    for (int i = 0; i < TOP; i++) {
        char *end = nullptr;
        t->id[i] = (int32_t)strtol(s, &end, 10);
        if (end == s || *end != ':' || t->id[i] < 0 || t->id[i] >= RF_INKLING_VOCAB) {
            return false;
        }
        s = end + 1;
        t->logit[i] = strtof(s, &end);
        if (end == s) {
            return false;
        }
        s = *end == ',' ? end + 1 : end;
    }
    return true;
}

/* One meta.tsv line: KEY \t STEP \t VALUE for the per-step keys; others are skipped. */
static bool parse_line(char *line, struct long_dump *d)
{
    char *tab = strchr(line, '\t');
    if (tab == nullptr) {
        return true;
    }
    *tab = '\0';
    char *end = nullptr;
    const long step = strtol(tab + 1, &end, 10);
    if (end == tab + 1 || *end != '\t' || step < 0 || step >= MAX_STEPS) {
        return true; /* not a per-step line */
    }
    const char *value = end + 1;
    if (strcmp(line, "input") == 0) {
        return step != 0 || parse_ids(value, d->prompt, MAX_PROMPT, &d->prompt_count);
    }
    if (strcmp(line, "next") == 0) {
        d->next[step] = (int32_t)strtol(value, nullptr, 10);
        d->steps = (size_t)step + 1 > d->steps ? (size_t)step + 1 : d->steps;
        return true;
    }
    return strcmp(line, "top") != 0 || parse_top(value, &d->top[step]);
}

/* The dump RIFOSH_GOLDEN_LONG_DIR/name, in a static buffer; skips without the variable. */
static const struct long_dump *load_dump(const char *name)
{
    static struct long_dump d;
    const char *dir = getenv("RIFOSH_GOLDEN_LONG_DIR");
    if (dir == nullptr || *dir == '\0') {
        RF_SKIP("RIFOSH_GOLDEN_LONG_DIR is not set");
    }
    char path[1024];
    (void)snprintf(path, sizeof path, "%s/%s/meta.tsv", dir, name);
    uint8_t *text = nullptr;
    size_t size = 0;
    if (!rf_read_file(path, &text, &size) || text == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "cannot read %s", path);
        return nullptr;
    }
    memset(&d, 0, sizeof d);
    d.name = name;
    bool ok = true;
    char *const last = (char *)text + size;
    for (char *line = (char *)text; ok && line < last;) {
        char *newline = memchr(line, '\n', (size_t)(last - line));
        if (newline == nullptr) {
            newline = last; /* rf_read_file leaves a byte after the end */
        }
        *newline = '\0';
        ok = parse_line(line, &d);
        line = newline + 1;
    }
    free(text);
    if (!ok || d.prompt_count == 0 || d.steps < 2) {
        rf_test_fail(__FILE__, __LINE__, "%s: bad dump", path);
        return nullptr;
    }
    return &d;
}

static const struct rf_inkling_model *load_model(void)
{
    static struct rf_inkling_model *model = nullptr;
    if (model != nullptr) {
        return model;
    }
    const char *path = getenv("RIFOSH_MODEL");
    if (path == nullptr || *path == '\0') {
        RF_SKIP("RIFOSH_MODEL is not set");
    }
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    char error[256] = "";
    if (!rf_inkling_model_load(path, &model, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "loading %s: %s", path, error);
        return nullptr;
    }
    return model;
}

/* The errors of the steps on one side of WINDOW. */
struct side {
    size_t steps;
    double near_worst;   /* largest |difference| of a logit within near_range of the top */
    double weighted_sum; /* of each step's probability-weighted mean |difference| */
    double tail_worst;   /* largest |difference| anywhere in the 16, for the record */
};

struct stats {
    size_t steps;
    size_t agree;
    size_t clear_disagree; /* disagreements where llama.cpp's margin was at least tie_margin */
    struct side side[2];   /* positions below WINDOW, and from it on */
};

static double max_of(double a, double b)
{
    return a > b ? a : b;
}

/* One step's logits against llama.cpp's 16 largest. */
static void compare(struct stats *s, const struct long_dump *d, size_t step, const float *logits,
                    int32_t argmax)
{
    const size_t position = d->prompt_count + step - 1;
    const struct top *t = &d->top[step];
    const double top = (double)t->logit[0];
    struct side *side = &s->side[position >= WINDOW ? 1 : 0];
    double z = 0.0;
    double weighted = 0.0;
    for (int i = 0; i < TOP; i++) {
        const double e = fabs((double)logits[t->id[i]] - (double)t->logit[i]);
        const double p = exp((double)t->logit[i] - top);
        z += p;
        weighted += p * e;
        side->tail_worst = max_of(side->tail_worst, e);
        if ((double)t->logit[i] >= top - near_range) {
            side->near_worst = max_of(side->near_worst, e);
        }
    }
    side->weighted_sum += weighted / z;
    side->steps++;
    s->steps++;
    const double margin = top - (double)t->logit[1];
    if (argmax == d->next[step]) {
        s->agree++;
    } else if (margin >= tie_margin) {
        s->clear_disagree++;
        printf("    %s step %zu (position %zu): %d, llama.cpp %d by a margin of %.3f\n", d->name,
               step, position, argmax, d->next[step], margin);
    }
}

/* Feeds llama.cpp's tokens and compares every step. */
static void teacher_forced(const struct rf_inkling_model *m, const struct long_dump *d,
                           bool llama_rounding, struct stats *s)
{
    struct rf_inkling_forward *f = nullptr;
    const struct rf_inkling_forward_options o = {.max_context = 4096,
                                                 .llama_rounding = llama_rounding};
    float *logits = malloc((size_t)RF_INKLING_VOCAB * sizeof *logits);
    if (!RF_CHECK(logits != nullptr && rf_inkling_forward_create(m, &o, &f))) {
        free(logits);
        return;
    }
    int32_t argmax = -1;
    bool ok = rf_inkling_forward_prefill(f, d->prompt, (uint32_t)d->prompt_count, logits, &argmax);
    if (ok) {
        compare(s, d, 0, logits, argmax);
    }
    for (size_t step = 1; ok && step < d->steps; step++) {
        ok = rf_inkling_forward_batch(f, &d->next[step - 1], 1, logits, &argmax);
        if (ok) {
            compare(s, d, step, logits, argmax);
        }
    }
    RF_CHECK(ok);
    rf_inkling_forward_free(f);
    free(logits);
}

static double weighted_mean(const struct side *side)
{
    return side->steps > 0 ? side->weighted_sum / (double)side->steps : 0.0;
}

static void report(const char *mode, const char *name, const struct stats *s)
{
    printf("  %s, %s, teacher-forced: %zu of %zu steps pick llama.cpp's token, %zu clear "
           "disagreements\n",
           mode, name, s->agree, s->steps, s->clear_disagree);
    for (int past = 0; past < 2; past++) {
        const struct side *side = &s->side[past];
        if (side->steps > 0) {
            printf("    positions %s %d (%zu steps): within %.0f of the top worst %.3f; "
                   "probability-weighted mean %.4f; anywhere in the %d worst %.3f\n",
                   past != 0 ? "from" : "below", WINDOW, side->steps, near_range, side->near_worst,
                   weighted_mean(side), TOP, side->tail_worst);
        }
    }
}

/*
 * Bounds, about twice the measured worst (notes/2026-12-04-long-golden.md): within 5 of the
 * top 3.7, probability-weighted mean 0.18.
 *
 * The sharp check is the decode dump's ratio of the weighted mean past WINDOW to the one
 * below it: measured 0.93 in f32 and 0.77 with llama.cpp's rounding. Mutations of the window
 * layers' keys hardly move the likely tokens (dropping the oldest 256 of the 1024 picks the
 * same tokens), but they move this ratio: the oldest 8 dropped give 1.29 and 1.44, 64
 * dropped 1.41 and 1.45. The run is deterministic, so a bound of 1.15 does not flake.
 */
static void check_teacher_forced(const char *name, bool llama_rounding)
{
    const struct rf_inkling_model *m = load_model();
    const struct long_dump *d = m != nullptr ? load_dump(name) : nullptr;
    if (d == nullptr) {
        return; /* load_model or load_dump failed the test (or skipped it) */
    }
    static struct stats s;
    memset(&s, 0, sizeof s);
    teacher_forced(m, d, llama_rounding, &s);
    report(llama_rounding ? "llama.cpp's rounding" : "f32", name, &s);
    RF_CHECK_UINT_EQ(s.steps, d->steps);
    RF_CHECK_UINT_EQ(s.clear_disagree, 0);
    RF_CHECK(s.side[1].steps > 0); /* the dump reaches past the window */
    for (int past = 0; past < 2; past++) {
        RF_CHECK(s.side[past].near_worst < 7.0);
        RF_CHECK(weighted_mean(&s.side[past]) < 0.4);
    }
    if (s.side[0].steps >= 100 && s.side[1].steps >= 100) {
        RF_CHECK(weighted_mean(&s.side[1]) < 1.15 * weighted_mean(&s.side[0]));
    }
}

RF_TEST(long_prompt_teacher_forced_with_llama_rounding)
{
    check_teacher_forced("prompt", true);
}

RF_TEST(long_prompt_teacher_forced_in_f32)
{
    check_teacher_forced("prompt", false);
}

RF_TEST(long_decode_teacher_forced_with_llama_rounding)
{
    check_teacher_forced("decode", true);
}

RF_TEST(long_decode_teacher_forced_in_f32)
{
    check_teacher_forced("decode", false);
}

/*
 * rifosh's own greedy tokens, as `rifosh generate` takes them (the argmax on the device, no
 * logits read back): llama.cpp's at every step but near ties. At a near tie that goes the
 * other way the run takes llama.cpp's token and goes on, so that one tie does not end the
 * comparison (the decode dump's very first step is one, a margin of 0.047).
 */
static void check_free_running(const char *name)
{
    const struct rf_inkling_model *m = load_model();
    const struct long_dump *d = m != nullptr ? load_dump(name) : nullptr;
    if (d == nullptr) {
        return; /* load_model or load_dump failed the test (or skipped it) */
    }
    struct rf_inkling_forward *f = nullptr;
    const struct rf_inkling_forward_options o = {.max_context = 4096};
    RF_REQUIRE(rf_inkling_forward_create(m, &o, &f));
    int32_t token = -1;
    bool ok = rf_inkling_forward_prefill(f, d->prompt, (uint32_t)d->prompt_count, nullptr, &token);
    size_t ties = 0;
    size_t first_tie = d->steps;
    for (size_t step = 0; ok && step < d->steps; step++) {
        if (token != d->next[step]) {
            const double margin = (double)d->top[step].logit[0] - (double)d->top[step].logit[1];
            if (!RF_CHECK(margin < tie_margin)) {
                printf("    %s step %zu: %d, llama.cpp %d by a margin of %.3f\n", name, step, token,
                       d->next[step], margin);
            }
            ties++;
            first_tie = first_tie < step ? first_tie : step;
            token = d->next[step];
        }
        ok = step + 1 == d->steps || rf_inkling_forward_batch(f, &token, 1, nullptr, &token);
    }
    RF_CHECK(ok);
    printf("  f32, %s, free running: %zu of %zu steps are llama.cpp's tokens; %zu near ties "
           "went the other way, the first at step %zu\n",
           name, d->steps - ties, d->steps, ties, first_tie);
    rf_inkling_forward_free(f);
}

RF_TEST(long_prompt_free_running_differs_only_at_near_ties)
{
    check_free_running("prompt");
}

RF_TEST(long_decode_free_running_differs_only_at_near_ties)
{
    check_free_running("decode");
}
