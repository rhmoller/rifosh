#include "rf_engine.h"
#include "rf_families.h"
#include "rf_file.h"
#include "rf_gguf.h"
#include "rf_server.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"
#include "rf_vocab.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    MAX_PROMPT = RF_ENGINE_CONTEXT_MAX /* generate_args is static: 4 MB of ids */
};

struct generate_args {
    const char *model;
    int32_t prompt[MAX_PROMPT];
    size_t prompt_count;
    const char *text;      /* -p: the prompt as text, tokenized once the model is loaded */
    const char *text_file; /* -f: the same from a file */
    long steps;
    uint32_t context;
    bool llama_rounding;
    const char *draft; /* the DSpark drafter's file, or null */
    uint32_t n_draft;
    float p_min;
    uint32_t tier_top; /* 0: exact attention; else two-tier, this many keys a query */
    bool tier_tail;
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

/* "371,151451,149879": token ids separated by commas (checked against the model's vocabulary
 * once it is loaded). */
static bool parse_tokens(const char *text, struct generate_args *a)
{
    const char *c = text;
    while (*c != '\0') {
        char *end = nullptr;
        errno = 0;
        const long id = strtol(c, &end, 10);
        if (end == c || errno != 0 || id < 0 || id > INT32_MAX || a->prompt_count == MAX_PROMPT) {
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

/* A probability, 0 to 1. */
static bool parse_probability(const char *s, float *out)
{
    char *end = nullptr;
    const double v = strtod(s, &end);
    if (end == s || *end != '\0' || !(v >= 0.0 && v <= 1.0)) {
        return false;
    }
    *out = (float)v;
    return true;
}

static bool parse_generate(int argc, char **argv, struct generate_args *a)
{
    *a = (struct generate_args){.steps = 32, .context = 4096, .p_min = -1.0f};
    if (argc < 4) {
        return false;
    }
    a->model = argv[2];
    int i = 4;
    if (strcmp(argv[3], "-p") == 0 && argc > 4) {
        a->text = argv[4];
        i = 5;
    } else if (strcmp(argv[3], "-f") == 0 && argc > 4) {
        a->text_file = argv[4];
        i = 5;
    } else if (!parse_tokens(argv[3], a)) {
        return false;
    }
    for (; i < argc; i++) {
        long value = 0;
        if (strcmp(argv[i], "--llama-rounding") == 0) {
            a->llama_rounding = true;
        } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc &&
                   parse_long(argv[i + 1], 0, 1 << 20, &value)) {
            a->steps = value;
            i++;
        } else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) {
            a->draft = argv[++i];
        } else if (strcmp(argv[i], "--draft-n") == 0 && i + 1 < argc &&
                   parse_long(argv[i + 1], 1, RF_ENGINE_DRAFT_MAX, &value)) {
            a->n_draft = (uint32_t)value;
            i++;
        } else if (strcmp(argv[i], "--draft-p-min") == 0 && i + 1 < argc &&
                   parse_probability(argv[i + 1], &a->p_min)) {
            i++;
        } else if (strcmp(argv[i], "--tier-top") == 0 && i + 1 < argc &&
                   parse_long(argv[i + 1], 1, RF_ENGINE_CONTEXT_MAX, &value)) {
            a->tier_top = (uint32_t)value;
            i++;
        } else if (strcmp(argv[i], "--tier-tail") == 0) {
            a->tier_tail = true;
        } else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc &&
                   parse_long(argv[i + 1], 1, RF_ENGINE_CONTEXT_MAX, &value)) {
            a->context = (uint32_t)value;
            i++;
        } else {
            return false;
        }
    }
    return a->tier_top > 0 || !a->tier_tail; /* the tail goes with the tier */
}

static double now(void)
{
    struct timespec t;
    /* CLOCK_MONOTONIC comes from <time.h>, through glibc's <bits/time.h>. */
    (void)clock_gettime(CLOCK_MONOTONIC, &t); // NOLINT(misc-include-cleaner)
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void print_token(const struct rf_vocab *vocab, int32_t id)
{
    char text[256];
    const size_t n = rf_vocab_decode(vocab, id, text, sizeof text);
    (void)fwrite(text, 1, n < sizeof text ? n : sizeof text, stdout);
    (void)fflush(stdout);
}

struct printer {
    const struct rf_vocab *vocab;
};

// cppcheck-suppress constParameterCallback ; an rf_emit_fn
static bool print_emitted(void *ctx, int32_t token)
{
    const struct printer *p = ctx;
    print_token(p->vocab, token);
    return true;
}

/* The timing of drafted generation (seconds: the prompt and the decode) and the drafts. */
static void print_spec_stats(const struct generate_args *a, const struct rf_spec_stats *s,
                             double seconds)
{
    const double decode = seconds - s->prompt_seconds;
    (void)fprintf(stderr, "prompt: %zu tokens in %.3f s (%.2f tok/s)\n", a->prompt_count,
                  s->prompt_seconds, (double)a->prompt_count / s->prompt_seconds);
    if (a->steps > 0) {
        (void)fprintf(stderr, "decode: %ld tokens in %.3f s (%.2f tok/s, %.2f ms/token)\n",
                      a->steps, decode, (double)a->steps / decode, 1e3 * decode / (double)a->steps);
        (void)fprintf(stderr,
                      "drafts: %u of %u accepted (%.1f%%), %.2f tokens per target pass, %u of %u "
                      "passes without the drafter\n",
                      s->accepted, s->drafted,
                      100.0 * s->accepted / (s->drafted > 0 ? s->drafted : 1),
                      (double)(s->rounds + s->accepted) / (s->rounds > 0 ? s->rounds : 1),
                      s->skipped, s->rounds);
    }
}

/* Greedy decoding: the prompt in prefill passes, then a token a pass; prints the text and the
 * timing. False if a pass failed. */
static bool decode(struct rf_engine *e, const struct generate_args *a, const struct rf_vocab *vocab)
{
    const double start = now();
    int32_t next = 0;
    bool ok = rf_engine_prefill(e, a->prompt, (uint32_t)a->prompt_count, nullptr, &next);
    const double prompt_done = now();
    long generated = 0;
    for (; generated < a->steps && ok; generated++) {
        print_token(vocab, next);
        ok = rf_engine_step(e, next, nullptr, &next);
    }
    const double end = now();
    (void)putchar('\n');
    if (!ok) {
        return false;
    }
    (void)fprintf(stderr, "prompt: %zu tokens in %.3f s (%.2f tok/s)\n", a->prompt_count,
                  prompt_done - start, (double)a->prompt_count / (prompt_done - start));
    if (generated > 0) {
        (void)fprintf(stderr, "decode: %ld tokens in %.3f s (%.2f tok/s, %.2f ms/token)\n",
                      generated, end - prompt_done, (double)generated / (end - prompt_done),
                      1e3 * (end - prompt_done) / (double)generated);
    }
    return true;
}

/* Greedy decoding with the drafter: the same text, more tokens per target pass. */
static bool decode_drafted(struct rf_engine *e, const struct generate_args *a,
                           const struct rf_vocab *vocab)
{
    const double start = now();
    struct rf_spec_stats s;
    struct printer printer = {vocab};
    const bool ok = rf_engine_speculate(e, a->prompt, a->prompt_count, (uint32_t)a->steps,
                                        print_emitted, &printer, &s);
    const double end = now();
    (void)putchar('\n');
    if (ok) {
        print_spec_stats(a, &s, end - start);
    }
    return ok;
}

/* The -p or -f prompt as tokens, as llama.cpp tokenizes it (special tokens parsed). */
static bool tokenize_prompt(struct generate_args *a, const struct rf_tokenizer *t)
{
    uint8_t *data = nullptr;
    size_t size = a->text != nullptr ? strlen(a->text) : 0;
    if (a->text_file != nullptr && !rf_read_file(a->text_file, &data, &size)) {
        (void)fprintf(stderr, "rifosh: cannot read %s\n", a->text_file);
        return false;
    }
    const char *text = data != nullptr ? (const char *)data : a->text;
    const size_t n = rf_tokenize(t, text, size, true, a->prompt, MAX_PROMPT);
    free(data);
    if (n == 0 || n > MAX_PROMPT) {
        (void)fprintf(stderr, "rifosh: the prompt is %zu tokens; 1 to %d work\n",
                      n == SIZE_MAX ? 0 : n, MAX_PROMPT);
        return false;
    }
    a->prompt_count = n;
    return true;
}

/* The prompt's tokens for e: -p or -f tokenized, or the ids checked against its vocabulary. */
static bool prompt_tokens(struct generate_args *a, const struct rf_engine *e)
{
    if (a->text != nullptr || a->text_file != nullptr) {
        return tokenize_prompt(a, &e->tokenizer);
    }
    for (size_t i = 0; i < a->prompt_count; i++) {
        if ((uint32_t)a->prompt[i] >= e->vocab) {
            (void)fprintf(stderr, "rifosh: token %d: the model's ids are below %u\n", a->prompt[i],
                          e->vocab);
            return false;
        }
    }
    return true;
}

/* Loads the model behind the engine, as the server does, and generates greedily. */
static int generate(struct generate_args *a)
{
    const struct rf_engine_options o = {.model = a->model,
                                        .draft = a->draft,
                                        .context = a->context,
                                        .n_draft = a->n_draft,
                                        .p_min = a->p_min,
                                        .llama_rounding = a->llama_rounding,
                                        .tier_top = a->tier_top,
                                        .tier_tail = a->tier_tail};
    struct rf_engine e;
    char error[256] = "";
    const double start = now();
    if (!rf_engine_open(rf_families, &o, &e, error, sizeof error)) {
        (void)fprintf(stderr, "rifosh: %s: %s\n", a->model, error);
        return EXIT_FAILURE;
    }
    (void)fprintf(stderr, "loaded %s in %.1f s\n", a->model, now() - start);
    const struct rf_vocab *vocab = &e.tokenizer.vocab; /* the engine read it already */
    bool ok = prompt_tokens(a, &e);
    if (ok) {
        for (size_t i = 0; i < a->prompt_count; i++) {
            print_token(vocab, a->prompt[i]);
        }
        ok = e.drafter ? decode_drafted(&e, a, vocab) : decode(&e, a, vocab);
        if (!ok) {
            (void)fputs("rifosh: the forward pass failed\n", stderr);
        }
    }
    rf_engine_close(&e);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

static bool parse_serve(int argc, char **argv, struct rf_serve_options *o)
{
    *o = (struct rf_serve_options){.families = rf_families,
                                   .host = "127.0.0.1",
                                   .port = 8080,
                                   .context = 16384,
                                   .p_min = -1.0f,
                                   .slots = 4};
    if (argc < 3) {
        return false;
    }
    o->model = argv[2];
    for (int i = 3; i < argc; i++) {
        long value = 0;
        const bool has_value = i + 1 < argc;
        if (strcmp(argv[i], "--draft") == 0 && has_value) {
            o->draft = argv[++i];
        } else if (strcmp(argv[i], "--host") == 0 && has_value) {
            o->host = argv[++i];
        } else if (strcmp(argv[i], "--alias") == 0 && has_value) {
            o->alias = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && has_value &&
                   parse_long(argv[i + 1], 1, 65535, &value)) {
            o->port = (uint16_t)value;
            i++;
        } else if (strcmp(argv[i], "--context") == 0 && has_value &&
                   parse_long(argv[i + 1], 2, RF_ENGINE_CONTEXT_MAX, &value)) {
            o->context = (uint32_t)value;
            i++;
        } else if (strcmp(argv[i], "--slots") == 0 && has_value &&
                   parse_long(argv[i + 1], 1, 64, &value)) {
            o->slots = (uint32_t)value;
            i++;
        } else if (strcmp(argv[i], "--draft-n") == 0 && has_value &&
                   parse_long(argv[i + 1], 1, RF_ENGINE_DRAFT_MAX, &value)) {
            o->n_draft = (uint32_t)value;
            i++;
        } else if (strcmp(argv[i], "--draft-p-min") == 0 && has_value &&
                   parse_probability(argv[i + 1], &o->p_min)) {
            i++;
        } else {
            return false;
        }
    }
    return true;
}

/* FILE's text as token ids, comma-separated on one line (special tokens parsed, as
 * llama-tokenize does): the TOKENS file of bench_tier and the like. Needs no GPU. */
static int tokenize_file(const char *model, const char *path)
{
    struct rf_gguf gguf;
    char error[256] = "";
    if (!rf_gguf_open(model, &gguf, error, sizeof error)) {
        (void)fprintf(stderr, "rifosh: %s: %s\n", model, error);
        return EXIT_FAILURE;
    }
    struct rf_tokenizer t;
    if (!rf_tokenizer_load(&gguf, &t, error, sizeof error)) {
        (void)fprintf(stderr, "rifosh: %s\n", error);
        rf_gguf_free(&gguf);
        return EXIT_FAILURE;
    }
    uint8_t *data = nullptr;
    size_t size = 0;
    int32_t *ids = nullptr;
    size_t n = SIZE_MAX;
    if (!rf_read_file(path, &data, &size)) {
        (void)fprintf(stderr, "rifosh: cannot read %s\n", path);
    } else {
        n = rf_tokenize(&t, (const char *)data, size, true, nullptr, 0);
        ids = n != SIZE_MAX ? malloc((n > 0 ? n : 1) * sizeof *ids) : nullptr;
        if (ids == nullptr || rf_tokenize(&t, (const char *)data, size, true, ids, n) != n) {
            (void)fputs("rifosh: out of memory\n", stderr);
            n = SIZE_MAX;
        }
    }
    for (size_t i = 0; n != SIZE_MAX && i < n; i++) {
        (void)printf(i + 1 < n ? "%d," : "%d\n", ids[i]);
    }
    free(ids);
    free(data);
    rf_tokenizer_free(&t);
    rf_gguf_free(&gguf);
    return n != SIZE_MAX ? EXIT_SUCCESS : EXIT_FAILURE;
}

static const char usage[] =
    "usage: rifosh --version\n"
    "       rifosh tokenize MODEL FILE\n"
    "         FILE's text as token ids, comma-separated, as llama.cpp tokenizes it\n";

/* And what a build with model families has (rf_families.h). */
static const char usage_models[] =
    "       rifosh generate MODEL (TOKEN,TOKEN,... | -p TEXT | -f FILE) [-n STEPS] [--context N]\n"
    "                       [--llama-rounding] [--draft DRAFTER [--draft-n N] [--draft-p-min P]]\n"
    "                       [--tier-top K [--tier-tail]]\n"
    "         greedy decoding from a prompt of token ids, or of text tokenized as\n"
    "         llama.cpp does (special tokens such as <|end_message|> included); with a\n"
    "         drafter (Inkling-2's DSpark, Qwen4's MTP head or DFlash2), up to N tokens\n"
    "         drafted at a time (default 7; Qwen4's MTP head 3; at most 7), stopping at one\n"
    "         the drafter gives less than P (default 0.8; Qwen4 0.5), and checked in one pass:\n"
    "         the same text. --tier-top: "
    "global attention reads each query's K best keys by\n"
    "         a 2-bit copy of the keys (and its newest 1024), not all of them; --tier-tail\n"
    "         adds what the rest would give, from the copy. Faster past ~32K, not exact.\n"
    "       rifosh serve MODEL [--host ADDR] [--port N] [--context N] [--slots N] [--alias NAME]\n"
    "                    [--draft DRAFTER [--draft-n N] [--draft-p-min P]]\n"
    "         the OpenAI API (/v1/chat/completions, /v1/completions, /v1/models) on\n"
    "         http://ADDR:N (default 127.0.0.1:8080), context 16384 by default; with a\n"
    "         drafter every request is drafted, sampled ones too\n";

static void print_usage(void)
{
    (void)fputs(usage, stderr);
    if (rf_families[0] != nullptr) {
        (void)fputs(usage_models, stderr);
    }
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        puts("rifosh " RIFOSH_VERSION);
        return EXIT_SUCCESS;
    }
    if (argc == 4 && strcmp(argv[1], "tokenize") == 0) {
        return tokenize_file(argv[2], argv[3]);
    }
    if (argc >= 2 && strcmp(argv[1], "generate") == 0) {
        static struct generate_args args;
        if (!parse_generate(argc, argv, &args)) {
            print_usage();
            return EXIT_FAILURE;
        }
        return generate(&args);
    }
    if (argc >= 2 && strcmp(argv[1], "serve") == 0) {
        struct rf_serve_options o;
        if (!parse_serve(argc, argv, &o)) {
            print_usage();
            return EXIT_FAILURE;
        }
        return rf_serve(&o);
    }
    print_usage();
    return EXIT_FAILURE;
}
