#include "rf_file.h"
#include "rf_gguf.h"
#include "rf_tokenizer.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef RIFOSH_HAVE_GPU
#include "rf_draft.h"
#include "rf_engine.h"
#include "rf_forward.h"
#include "rf_model.h"
#include "rf_ops.h"
#include "rf_qwen4.h"
#include "rf_qwen4_forward.h"
#include "rf_qwen4_spec.h"
#include "rf_server.h"
#include "rf_spec.h"
#include "rf_vocab.h"

#include <errno.h>
#include <time.h>

enum {
    MAX_PROMPT = RF_ATTENTION_MAX_KEYS /* generate_args is static: 4 MB of ids */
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
                   parse_long(argv[i + 1], 1, RF_DRAFT_BLOCK - 1, &value)) {
            a->n_draft = (uint32_t)value;
            i++;
        } else if (strcmp(argv[i], "--draft-p-min") == 0 && i + 1 < argc &&
                   parse_probability(argv[i + 1], &a->p_min)) {
            i++;
        } else if (strcmp(argv[i], "--tier-top") == 0 && i + 1 < argc &&
                   parse_long(argv[i + 1], 1, RF_ATTENTION_MAX_KEYS, &value)) {
            a->tier_top = (uint32_t)value;
            i++;
        } else if (strcmp(argv[i], "--tier-tail") == 0) {
            a->tier_tail = true;
        } else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc &&
                   parse_long(argv[i + 1], 1, RF_ATTENTION_MAX_KEYS, &value)) {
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

/* Greedy decoding with the drafter: the same text, more tokens per target pass. */
static int run_speculative(const struct generate_args *a, const struct rf_model *m,
                           const struct rf_vocab *vocab)
{
    struct rf_draft_model *dm = nullptr;
    char error[256] = "";
    if (!rf_draft_model_load(a->draft, &dm, error, sizeof error)) {
        (void)fprintf(stderr, "rifosh: %s: %s\n", a->draft, error);
        return EXIT_FAILURE;
    }
    const struct rf_forward_options o = {.max_context = a->context,
                                         .llama_rounding = a->llama_rounding,
                                         .tier_top = a->tier_top,
                                         .tier_tail = a->tier_tail,
                                         .features = true,
                                         .feature_visits = {5, 23, 41, RF_VISITS}};
    struct rf_forward *f = nullptr;
    struct rf_draft *d = nullptr;
    if (!rf_forward_create(m, &o, &f) || !rf_draft_create(dm, m, a->context, &d)) {
        (void)fputs("rifosh: cannot set up the forward pass\n", stderr);
        rf_forward_free(f);
        rf_draft_model_free(dm);
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < a->prompt_count; i++) {
        print_token(vocab, a->prompt[i]);
    }
    const double start = now();
    struct rf_spec_stats s;
    struct printer printer = {vocab};
    uint32_t n_draft = a->n_draft;
    float p_min = a->p_min;
    rf_engine_draft_settings(false, &n_draft, &p_min);
    const bool ok = rf_spec_generate(f, d, a->prompt, a->prompt_count, (uint32_t)a->steps, n_draft,
                                     p_min, print_emitted, &printer, &s);
    const double end = now();
    (void)putchar('\n');
    rf_draft_free(d);
    rf_forward_free(f);
    rf_draft_model_free(dm);
    if (!ok) {
        (void)fputs("rifosh: the forward pass failed\n", stderr);
        return EXIT_FAILURE;
    }
    print_spec_stats(a, &s, end - start);
    return EXIT_SUCCESS;
}

/* Feeds the prompt (rf_forward_prefill), then decodes greedily; prints the text and the timing. */
static int run_generate(const struct generate_args *a, const struct rf_model *m,
                        const struct rf_vocab *vocab)
{
    if (a->draft != nullptr) {
        return run_speculative(a, m, vocab);
    }
    struct rf_forward *f = nullptr;
    const struct rf_forward_options o = {.max_context = a->context,
                                         .llama_rounding = a->llama_rounding,
                                         .tier_top = a->tier_top,
                                         .tier_tail = a->tier_tail};
    if (!rf_forward_create(m, &o, &f)) {
        (void)fputs("rifosh: cannot set up the forward pass\n", stderr);
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < a->prompt_count; i++) {
        print_token(vocab, a->prompt[i]);
    }
    const double start = now();
    bool ok = true;
    int32_t next = 0;
    for (size_t at = 0; at < a->prompt_count && ok;) {
        const size_t left = a->prompt_count - at;
        const uint32_t n = left < RF_PREFILL_MAX ? (uint32_t)left : RF_PREFILL_MAX;
        ok = rf_forward_prefill(f, a->prompt + at, n, nullptr, n == left ? &next : nullptr);
        at += n;
    }
    const double prompt_done = now();
    long generated = 0;
    for (; generated < a->steps && ok; generated++) {
        print_token(vocab, next);
        ok = rf_forward_batch(f, &next, 1, nullptr, &next);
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

/* The -p or -f prompt as tokens, as llama.cpp tokenizes it (special tokens parsed). */
static bool tokenize_prompt(struct generate_args *a, const struct rf_gguf *gguf)
{
    struct rf_tokenizer t;
    char error[256];
    if (!rf_tokenizer_load(gguf, &t, error, sizeof error)) {
        (void)fprintf(stderr, "rifosh: %s\n", error);
        return false;
    }
    uint8_t *data = nullptr;
    size_t size = a->text != nullptr ? strlen(a->text) : 0;
    if (a->text_file != nullptr && !rf_read_file(a->text_file, &data, &size)) {
        (void)fprintf(stderr, "rifosh: cannot read %s\n", a->text_file);
        rf_tokenizer_free(&t);
        return false;
    }
    const char *text = data != nullptr ? (const char *)data : a->text;
    const size_t n = rf_tokenize(&t, text, size, true, a->prompt, MAX_PROMPT);
    free(data);
    rf_tokenizer_free(&t);
    if (n == 0 || n > MAX_PROMPT) {
        (void)fprintf(stderr, "rifosh: the prompt is %zu tokens; 1 to %d work\n",
                      n == SIZE_MAX ? 0 : n, MAX_PROMPT);
        return false;
    }
    a->prompt_count = n;
    return true;
}

/* Qwen4 with its MTP drafter (rf_qwen4_spec_generate): the same text, faster. */
static int run_speculative_qwen4(const struct generate_args *a, const struct rf_qwen4_model *m,
                                 const struct rf_vocab *vocab)
{
    struct rf_qwen4_forward *f = nullptr;
    const struct rf_qwen4_forward_options o = {.max_context = a->context,
                                               .llama_rounding = a->llama_rounding,
                                               .drafter = true,
                                               .rewind = true};
    if (!rf_qwen4_forward_create(m, &o, &f)) {
        (void)fputs("rifosh: cannot set up the forward pass\n", stderr);
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < a->prompt_count; i++) {
        print_token(vocab, a->prompt[i]);
    }
    const double start = now();
    struct rf_spec_stats s;
    struct printer printer = {vocab};
    uint32_t n_draft = a->n_draft;
    float p_min = a->p_min;
    rf_engine_draft_settings(true, &n_draft, &p_min);
    const bool ok = rf_qwen4_spec_generate(f, a->prompt, a->prompt_count, (uint32_t)a->steps,
                                           n_draft, p_min, print_emitted, &printer, &s);
    const double end = now();
    (void)putchar('\n');
    rf_qwen4_forward_free(f);
    if (!ok) {
        (void)fputs("rifosh: the forward pass failed\n", stderr);
        return EXIT_FAILURE;
    }
    print_spec_stats(a, &s, end - start);
    return EXIT_SUCCESS;
}

/* Qwen4: greedy decoding, the prompt in prefill passes (with the drafter if given). */
static int run_generate_qwen4(const struct generate_args *a, const struct rf_qwen4_model *m,
                              const struct rf_vocab *vocab)
{
    if (a->draft != nullptr) {
        return run_speculative_qwen4(a, m, vocab);
    }
    struct rf_qwen4_forward *f = nullptr;
    const struct rf_qwen4_forward_options o = {.max_context = a->context,
                                               .llama_rounding = a->llama_rounding};
    if (!rf_qwen4_forward_create(m, &o, &f)) {
        (void)fputs("rifosh: cannot set up the forward pass\n", stderr);
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < a->prompt_count; i++) {
        print_token(vocab, a->prompt[i]);
    }
    const double start = now();
    bool ok = true;
    int32_t next = 0;
    for (size_t at = 0; at < a->prompt_count && ok;) {
        const size_t left = a->prompt_count - at;
        const uint32_t n = left < RF_QWEN4_PREFILL_MAX ? (uint32_t)left : RF_QWEN4_PREFILL_MAX;
        ok = rf_qwen4_forward_prefill(f, a->prompt + at, n, nullptr, n == left ? &next : nullptr);
        at += n;
    }
    const double prompt_done = now();
    long generated = 0;
    for (; generated < a->steps && ok; generated++) {
        print_token(vocab, next);
        ok = rf_qwen4_forward_token(f, next, nullptr, &next);
    }
    const double end = now();
    (void)putchar('\n');
    rf_qwen4_forward_free(f);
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

static int generate_qwen4(struct generate_args *a)
{
    if (a->tier_top != 0) {
        (void)fputs("rifosh: Qwen4 runs without tiers\n", stderr);
        return EXIT_FAILURE;
    }
    struct rf_qwen4_model *m = nullptr;
    char error[256] = "";
    const double start = now();
    if (!rf_qwen4_load(a->model, &m, error, sizeof error)) {
        (void)fprintf(stderr, "rifosh: %s: %s\n", a->model, error);
        return EXIT_FAILURE;
    }
    if (a->draft != nullptr && !rf_qwen4_load_mtp(m, a->draft, error, sizeof error)) {
        (void)fprintf(stderr, "rifosh: %s: %s\n", a->draft, error);
        rf_qwen4_free(m);
        return EXIT_FAILURE;
    }
    (void)fprintf(stderr, "loaded %s in %.1f s\n", a->model, now() - start);
    struct rf_vocab vocab = {0};
    int status = EXIT_FAILURE;
    if (!rf_vocab_load(&m->gguf, &vocab)) {
        (void)fputs("rifosh: cannot read the vocabulary\n", stderr);
    } else if ((a->text != nullptr || a->text_file != nullptr) && !tokenize_prompt(a, &m->gguf)) {
        status = EXIT_FAILURE;
    } else {
        status = run_generate_qwen4(a, m, &vocab);
    }
    rf_vocab_free(&vocab);
    rf_qwen4_free(m);
    return status;
}

/* Whether the file's general.architecture is qwen4exp (false if it cannot be read). */
static bool is_qwen4(const char *path)
{
    struct rf_gguf gguf;
    char error[256];
    if (!rf_gguf_open(path, &gguf, error, sizeof error)) {
        return false;
    }
    struct rf_gguf_string arch = {0};
    const bool qwen4 = rf_gguf_get_string(&gguf, "general.architecture", &arch) &&
                       rf_gguf_string_eq(arch, "qwen4exp");
    rf_gguf_free(&gguf);
    return qwen4;
}

static int generate(struct generate_args *a)
{
    if (is_qwen4(a->model)) {
        return generate_qwen4(a);
    }
    struct rf_model *m = nullptr;
    char error[256] = "";
    const double start = now();
    if (!rf_model_load(a->model, &m, error, sizeof error)) {
        (void)fprintf(stderr, "rifosh: %s: %s\n", a->model, error);
        return EXIT_FAILURE;
    }
    (void)fprintf(stderr, "loaded %s in %.1f s\n", a->model, now() - start);
    struct rf_vocab vocab = {0};
    int status = EXIT_FAILURE;
    if (!rf_vocab_load(&m->gguf, &vocab)) {
        (void)fputs("rifosh: cannot read the vocabulary\n", stderr);
    } else if ((a->text != nullptr || a->text_file != nullptr) && !tokenize_prompt(a, &m->gguf)) {
        status = EXIT_FAILURE;
    } else {
        status = run_generate(a, m, &vocab);
    }
    rf_vocab_free(&vocab);
    rf_model_free(m);
    return status;
}
#endif

#ifdef RIFOSH_HAVE_GPU
static bool parse_serve(int argc, char **argv, struct rf_serve_options *o)
{
    *o = (struct rf_serve_options){
        .host = "127.0.0.1", .port = 8080, .context = 16384, .p_min = -1.0f};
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
                   parse_long(argv[i + 1], 2, RF_ATTENTION_MAX_KEYS, &value)) {
            o->context = (uint32_t)value;
            i++;
        } else if (strcmp(argv[i], "--draft-n") == 0 && has_value &&
                   parse_long(argv[i + 1], 1, RF_DRAFT_BLOCK - 1, &value)) {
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
#endif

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
    "         FILE's text as token ids, comma-separated, as llama.cpp tokenizes it\n"
#ifdef RIFOSH_HAVE_GPU
    "       rifosh generate MODEL (TOKEN,TOKEN,... | -p TEXT | -f FILE) [-n STEPS] [--context N]\n"
    "                       [--llama-rounding] [--draft DRAFTER [--draft-n N] [--draft-p-min P]]\n"
    "                       [--tier-top K [--tier-tail]]\n"
    "         greedy decoding from a prompt of token ids, or of text tokenized as\n"
    "         llama.cpp does (special tokens such as <|end_message|> included); with a\n"
    "         drafter (Inkling-2's DSpark, Qwen4's MTP head), up to N tokens drafted at a\n"
    "         time (default 7; Qwen4 3, at most 7), stopping at one the drafter gives less\n"
    "         than P (default 0.8; Qwen4 0.5), and checked in one pass: the same text. --tier-top: "
    "global attention reads each query's K best keys by\n"
    "         a 2-bit copy of the keys (and its newest 1024), not all of them; --tier-tail\n"
    "         adds what the rest would give, from the copy. Faster past ~32K, not exact.\n"
    "       rifosh serve MODEL [--host ADDR] [--port N] [--context N] [--alias NAME]\n"
    "                    [--draft DRAFTER [--draft-n N] [--draft-p-min P]]\n"
    "         the OpenAI API (/v1/chat/completions, /v1/completions, /v1/models) on\n"
    "         http://ADDR:N (default 127.0.0.1:8080), context 16384 by default; greedy\n"
    "         requests use the drafter if given\n"
#endif
    ;

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        puts("rifosh " RIFOSH_VERSION);
        return EXIT_SUCCESS;
    }
    if (argc == 4 && strcmp(argv[1], "tokenize") == 0) {
        return tokenize_file(argv[2], argv[3]);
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
    if (argc >= 2 && strcmp(argv[1], "serve") == 0) {
        struct rf_serve_options o;
        if (!parse_serve(argc, argv, &o)) {
            (void)fputs(usage, stderr);
            return EXIT_FAILURE;
        }
        return rf_serve(&o);
    }
#endif
    (void)fputs(usage, stderr);
    return EXIT_FAILURE;
}
