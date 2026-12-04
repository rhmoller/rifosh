#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef RIFOSH_HAVE_GPU
#include "rf_forward.h"
#include "rf_model.h"
#include "rf_ops.h"
#include "rf_vocab.h"

#include <errno.h>
#include <time.h>

enum {
    MAX_PROMPT = 4096
};

struct generate_args {
    const char *model;
    int32_t prompt[MAX_PROMPT];
    size_t prompt_count;
    long steps;
    uint32_t context;
    bool llama_rounding;
};

static bool parse_long(const char *text, long min, long max, long *out)
{
    char *end = nullptr;
    errno = 0;
    const long value = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno != 0 || value < min || value > max) {
        return false;
    }
    *out = value;
    return true;
}

/* "371,151451,149879": token ids separated by commas. */
static bool parse_tokens(const char *text, struct generate_args *a)
{
    const char *c = text;
    while (*c != '\0') {
        char *end = nullptr;
        errno = 0;
        const long id = strtol(c, &end, 10);
        if (end == c || errno != 0 || id < 0 || id >= RF_VOCAB || a->prompt_count == MAX_PROMPT) {
            return false;
        }
        a->prompt[a->prompt_count++] = (int32_t)id;
        c = *end == ',' ? end + 1 : end;
        if (*end != ',' && *end != '\0') {
            return false;
        }
    }
    return a->prompt_count > 0;
}

static bool parse_generate(int argc, char **argv, struct generate_args *a)
{
    *a = (struct generate_args){.steps = 32, .context = 4096};
    if (argc < 4) {
        return false;
    }
    a->model = argv[2];
    if (!parse_tokens(argv[3], a)) {
        return false;
    }
    for (int i = 4; i < argc; i++) {
        long value = 0;
        if (strcmp(argv[i], "--llama-rounding") == 0) {
            a->llama_rounding = true;
        } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc &&
                   parse_long(argv[i + 1], 0, 1 << 20, &value)) {
            a->steps = value;
            i++;
        } else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc &&
                   parse_long(argv[i + 1], 1, RF_ATTENTION_MAX_KEYS, &value)) {
            a->context = (uint32_t)value;
            i++;
        } else {
            return false;
        }
    }
    return true;
}

static double now(void)
{
    struct timespec t;
    /* CLOCK_MONOTONIC comes from <time.h>, through glibc's <bits/time.h>. */
    (void)clock_gettime(CLOCK_MONOTONIC, &t); // NOLINT(misc-include-cleaner)
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static int32_t argmax(const float *x, size_t n)
{
    size_t best = 0;
    for (size_t i = 1; i < n; i++) {
        if (x[i] > x[best]) {
            best = i;
        }
    }
    return (int32_t)best;
}

static void print_token(const struct rf_vocab *vocab, int32_t id)
{
    char text[256];
    const size_t n = rf_vocab_decode(vocab, id, text, sizeof text);
    (void)fwrite(text, 1, n < sizeof text ? n : sizeof text, stdout);
    (void)fflush(stdout);
}

/* Feeds the prompt, then decodes greedily; prints the text and the timing. */
static int run_generate(const struct generate_args *a, const struct rf_model *m,
                        const struct rf_vocab *vocab, float *logits)
{
    struct rf_forward *f = nullptr;
    const struct rf_forward_options o = {.max_context = a->context,
                                         .llama_rounding = a->llama_rounding};
    if (!rf_forward_create(m, &o, &f)) {
        (void)fputs("rifosh: cannot set up the forward pass\n", stderr);
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < a->prompt_count; i++) {
        print_token(vocab, a->prompt[i]);
    }
    const double start = now();
    bool ok = true;
    for (size_t i = 0; i < a->prompt_count && ok; i++) {
        ok = rf_forward_token(f, a->prompt[i], i + 1 == a->prompt_count ? logits : nullptr);
    }
    const double prompt_done = now();
    long generated = 0;
    for (; generated < a->steps && ok; generated++) {
        const int32_t next = argmax(logits, RF_VOCAB);
        print_token(vocab, next);
        ok = rf_forward_token(f, next, logits);
    }
    const double end = now();
    (void)putchar('\n');
    rf_forward_free(f);
    if (!ok) {
        (void)fputs("rifosh: the forward pass failed\n", stderr);
        return EXIT_FAILURE;
    }
    (void)fprintf(stderr, "prompt: %zu tokens in %.3f s (%.2f tok/s)\n", a->prompt_count,
                  prompt_done - start, (double)a->prompt_count / (prompt_done - start));
    if (generated > 0) {
        (void)fprintf(stderr, "decode: %ld tokens in %.3f s (%.2f tok/s, %.2f ms/token)\n",
                      generated, end - prompt_done, (double)generated / (end - prompt_done),
                      1e3 * (end - prompt_done) / (double)generated);
    }
    return EXIT_SUCCESS;
}

static int generate(const struct generate_args *a)
{
    struct rf_model *m = nullptr;
    char error[256] = "";
    const double start = now();
    if (!rf_model_load(a->model, &m, error, sizeof error)) {
        (void)fprintf(stderr, "rifosh: %s: %s\n", a->model, error);
        return EXIT_FAILURE;
    }
    (void)fprintf(stderr, "loaded %s in %.1f s\n", a->model, now() - start);
    struct rf_vocab vocab = {0};
    float *logits = malloc((size_t)RF_VOCAB * sizeof *logits);
    int status = EXIT_FAILURE;
    if (logits == nullptr || !rf_vocab_load(&m->gguf, &vocab)) {
        (void)fputs("rifosh: cannot read the vocabulary\n", stderr);
    } else {
        status = run_generate(a, m, &vocab, logits);
    }
    free(logits);
    rf_vocab_free(&vocab);
    rf_model_free(m);
    return status;
}
#endif

static const char usage[] =
    "usage: rifosh --version\n"
#ifdef RIFOSH_HAVE_GPU
    "       rifosh generate MODEL TOKEN,TOKEN,... [-n STEPS] [--context N] [--llama-rounding]\n"
    "         greedy decoding from a prompt of token ids\n"
#endif
    ;

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        puts("rifosh " RIFOSH_VERSION);
        return EXIT_SUCCESS;
    }
#ifdef RIFOSH_HAVE_GPU
    if (argc >= 2 && strcmp(argv[1], "generate") == 0) {
        static struct generate_args args;
        if (!parse_generate(argc, argv, &args)) {
            (void)fputs(usage, stderr);
            return EXIT_FAILURE;
        }
        return generate(&args);
    }
#endif
    (void)fputs(usage, stderr);
    return EXIT_FAILURE;
}
