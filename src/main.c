#include "rf_config.h"
#include "rf_engine.h"
#include "rf_families.h"
#include "rf_file.h"
#include "rf_gguf.h"
#include "rf_image.h"
#include "rf_safetensors.h"
#include "rf_sample.h"
#include "rf_server.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"
#include "rf_video.h"
#include "rf_vocab.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    MAX_PROMPT = RF_ENGINE_CONTEXT_MAX, /* generate_args is static: 4 MB of ids */
    MAX_GEN_IMAGES = 16,
    MAX_BODY_MIN = 1024,
    MAX_BODY_MAX = 1024 * 1024 * 1024 /* 1 GiB */
};

struct generate_args {
    const char *model;
    int32_t prompt[MAX_PROMPT];
    size_t prompt_count;
    const char *text;      /* -p: the prompt as text, tokenized once the model is loaded */
    const char *text_file; /* -f: the same from a file */
    const char *mmproj;    /* --mmproj: vision projector, or null */
    const char *images[MAX_GEN_IMAGES];
    size_t n_images;
    const char *video; /* --video: video file, or null */
    uint32_t image_max_tokens;
    long steps;
    uint32_t context;
    bool llama_rounding;
    const char *draft; /* the DSpark drafter's file, or null */
    uint32_t n_draft;
    float p_min;
    uint32_t tier_top; /* 0: exact attention; else two-tier, this many keys a query */
    bool tier_tail;
    struct rf_sample_params sample;
    uint64_t seed;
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

/* A float in [lo, hi]. */
static bool parse_float_in(const char *s, double lo, double hi, float *out)
{
    char *end = nullptr;
    const double v = strtod(s, &end);
    if (end == s || *end != '\0' || !(v >= lo && v <= hi)) {
        return false;
    }
    *out = (float)v;
    return true;
}

/* A probability, 0 to 1. */
static bool parse_probability(const char *s, float *out)
{
    return parse_float_in(s, 0.0, 1.0, out);
}

static bool generate_sample_flag(struct generate_args *a, const char *flag, const char *value)
{
    long v = 0;
    if (strcmp(flag, "--temp") == 0 && parse_float_in(value, 0.0, 100.0, &a->sample.temperature)) {
        return true;
    }
    if (strcmp(flag, "--top-p") == 0 && parse_probability(value, &a->sample.top_p)) {
        return true;
    }
    if (strcmp(flag, "--min-p") == 0 && parse_probability(value, &a->sample.min_p)) {
        return true;
    }
    if (strcmp(flag, "--top-k") == 0 && parse_long(value, 0, 1 << 20, &v)) {
        a->sample.top_k = (uint32_t)v;
        return true;
    }
    if (strcmp(flag, "--seed") == 0 && parse_long(value, 0, INT64_MAX, &v)) {
        a->seed = (uint64_t)v;
        return true;
    }
    return false;
}

static int generate_flag(struct generate_args *a, const char *flag, const char *value)
{
    long v = 0;
    if (strcmp(flag, "--llama-rounding") == 0) {
        a->llama_rounding = true;
        return 1;
    }
    if (strcmp(flag, "--tier-tail") == 0) {
        a->tier_tail = true;
        return 1;
    }
    if (value == nullptr) {
        return 0;
    }
    if (generate_sample_flag(a, flag, value)) {
        return 2;
    }
    if (strcmp(flag, "-n") == 0 && parse_long(value, 0, 1 << 20, &v)) {
        a->steps = v;
    } else if (strcmp(flag, "--draft") == 0) {
        a->draft = value;
    } else if (strcmp(flag, "--mmproj") == 0) {
        a->mmproj = value;
    } else if (strcmp(flag, "--image") == 0 && a->n_images < MAX_GEN_IMAGES) {
        a->images[a->n_images++] = value;
    } else if (strcmp(flag, "--video") == 0 && a->video == nullptr) {
        a->video = value;
    } else if (strcmp(flag, "--image-max-tokens") == 0 && parse_long(value, 1, 65536, &v)) {
        a->image_max_tokens = (uint32_t)v;
    } else if (strcmp(flag, "--draft-n") == 0 && parse_long(value, 1, RF_ENGINE_DRAFT_MAX, &v)) {
        a->n_draft = (uint32_t)v;
    } else if (strcmp(flag, "--draft-p-min") == 0 && parse_probability(value, &a->p_min)) {
        /* parsed into a->p_min */
    } else if (strcmp(flag, "--tier-top") == 0 && parse_long(value, 1, RF_ENGINE_CONTEXT_MAX, &v)) {
        a->tier_top = (uint32_t)v;
    } else if (strcmp(flag, "--context") == 0 && parse_long(value, 1, RF_ENGINE_CONTEXT_MAX, &v)) {
        a->context = (uint32_t)v;
    } else {
        return 0;
    }
    return 2;
}

static bool parse_generate(int argc, char **argv, struct generate_args *a)
{
    *a = (struct generate_args){
        .steps = 32,
        .context = 4096,
        .p_min = -1.0f,
        .sample = {.temperature = 0.0f, .top_p = 1.0f, .min_p = 0.0f, .top_k = 0},
        .seed = 1u};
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
        const int took = generate_flag(a, argv[i], i + 1 < argc ? argv[i + 1] : nullptr);
        if (took == 0) {
            return false;
        }
        i += took - 1;
    }
    return (a->tier_top > 0 || !a->tier_tail) && /* the tail goes with the tier */
           (a->n_images == 0 || a->mmproj != nullptr) &&
           (a->video == nullptr || (a->mmproj != nullptr && a->n_images == 0));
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

static int32_t cli_pick(void *ctx, float *logits)
{
    struct rf_sampler *sp = ctx;
    const int32_t tok = rf_sample(sp, logits);
    rf_sampler_accept(sp, tok);
    return tok;
}

static int32_t cli_verify(void *ctx, float *logits, int32_t draft, const struct rf_draft_dist *q,
                          bool *accepted)
{
    struct rf_sampler *sp = ctx;
    const int32_t tok = rf_sample_verify(sp, logits, draft, q, accepted);
    rf_sampler_accept(sp, tok);
    return tok;
}

static int32_t cli_verify_tree(void *ctx, float *logits, const int32_t *drafts,
                               const struct rf_draft_dist *qs, uint32_t n_drafts,
                               int32_t *accepted_index)
{
    struct rf_sampler *sp = ctx;
    const int32_t tok = rf_sample_verify_tree(sp, logits, drafts, qs, n_drafts, accepted_index);
    rf_sampler_accept(sp, tok);
    return tok;
}

static double cli_uniform(void *ctx)
{
    return rf_sampler_uniform(ctx);
}

/* Plain decoding (greedy when temperature == 0, sampled otherwise): the prompt in prefill
 * passes, then a token a pass; prints the text and the timing. False if a pass failed. */
static bool decode(struct rf_engine *e, const struct generate_args *a, const struct rf_vocab *vocab)
{
    const bool sampled = a->sample.temperature > 0.0f;
    struct rf_sampler sampler;
    float *logits = nullptr;
    if (sampled) {
        logits = malloc((size_t)e->vocab * sizeof *logits);
        if (logits == nullptr || !rf_sampler_init(&sampler, e->vocab, a->sample, a->seed)) {
            free(logits);
            return false;
        }
    }
    const struct rf_sample_params sp = a->sample;
    const bool screen_sampled = sampled && sp.min_p > 0.0f && sp.min_p <= 1.0f &&
                                sp.top_p >= 1.0f && sp.top_k == 0 && sp.presence_penalty == 0.0f &&
                                sp.frequency_penalty == 0.0f;
    if (screen_sampled) {
        rf_engine_set_screen_margin(e, logf(sp.min_p) - 1e-2f);
    }
    const double start = now();
    int32_t next = 0;
    bool ok = rf_engine_prefill(e, a->prompt, (uint32_t)a->prompt_count, logits,
                                sampled ? nullptr : &next);
    const double prompt_done = now();
    long generated = 0;
    for (; generated < a->steps && ok; generated++) {
        if (sampled) {
            next = cli_pick(&sampler, logits);
        }
        print_token(vocab, next);
        ok = rf_engine_step(e, next, logits, sampled ? nullptr : &next);
    }
    if (screen_sampled) {
        rf_engine_set_screen_margin(e, NAN);
    }
    const double end = now();
    (void)putchar('\n');
    if (sampled) {
        rf_sampler_free(&sampler);
        free(logits);
    }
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

/* Speculative decoding with the drafter (greedy or lossless rejection-sampled). */
static bool decode_drafted(struct rf_engine *e, const struct generate_args *a,
                           const struct rf_vocab *vocab)
{
    struct rf_spec_stats s;
    struct printer printer = {vocab};
    if (a->sample.temperature <= 0.0f) {
        const double start = now();
        const bool ok = rf_engine_speculate(e, a->prompt, a->prompt_count, (uint32_t)a->steps,
                                            print_emitted, &printer, &s);
        const double end = now();
        (void)putchar('\n');
        if (ok) {
            print_spec_stats(a, &s, end - start);
        }
        return ok;
    }
    if (e->sample_rows == 0) {
        return decode(e, a, vocab);
    }
    struct rf_sampler sampler;
    float *logits = malloc((size_t)e->sample_rows * e->vocab * sizeof *logits);
    if (logits == nullptr || !rf_sampler_init(&sampler, e->vocab, a->sample, a->seed)) {
        free(logits);
        return false;
    }
    const double start = now();
    const struct rf_spec_sampler sp = {.pick = cli_pick,
                                       .verify = cli_verify,
                                       .verify_tree = cli_verify_tree,
                                       .uniform = cli_uniform,
                                       .p = a->sample,
                                       .ctx = &sampler,
                                       .logits = logits};
    const bool ok = rf_engine_speculate_sampled(e, a->prompt, a->prompt_count, (uint32_t)a->steps,
                                                &sp, print_emitted, &printer, &s);
    const double end = now();
    (void)putchar('\n');
    rf_sampler_free(&sampler);
    free(logits);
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

/* Greedy decoding with one or more --image inputs prepended before the text prompt. */
static bool decode_images(struct rf_engine *e, const struct generate_args *a,
                          const struct rf_vocab *vocab)
{
    struct rf_vision_image enc[MAX_GEN_IMAGES] = {0};
    struct rf_prefill_chunk chunks[MAX_GEN_IMAGES + 1] = {0};
    size_t n_chunks = 0;
    size_t total_tokens = 0;
    bool ok = true;
    const double enc_start = now();

    for (size_t i = 0; i < a->n_images && ok; i++) {
        uint8_t *raw = nullptr;
        size_t raw_len = 0;
        struct rf_image_rgb rgb = {0};
        char err[160] = "";
        bool cancelled = false;
        if (!rf_read_file(a->images[i], &raw, &raw_len)) {
            (void)fprintf(stderr, "rifosh: cannot read %s\n", a->images[i]);
            ok = false;
        } else if (!rf_image_decode(raw, raw_len, &rgb, err, sizeof err)) {
            (void)fprintf(stderr, "rifosh: %s: %s\n", a->images[i], err);
            ok = false;
        } else if (!rf_engine_encode_image(e, &rgb, nullptr, nullptr, &enc[i], &cancelled) ||
                   cancelled) {
            (void)fprintf(stderr, "rifosh: %s: image encoding failed\n", a->images[i]);
            ok = false;
        } else {
            chunks[n_chunks++] = (struct rf_prefill_chunk){.embd = enc[i].embd,
                                                           .n = enc[i].n_tokens,
                                                           .grid_w = enc[i].grid_w,
                                                           .grid_h = enc[i].grid_h,
                                                           .n_pos = enc[i].n_pos};
            total_tokens += enc[i].n_tokens;
        }
        rf_image_rgb_free(&rgb);
        free(raw);
    }

    const double enc_done = now();
    if (ok) {
        chunks[n_chunks++] =
            (struct rf_prefill_chunk){.tokens = a->prompt, .n = (uint32_t)a->prompt_count};
        total_tokens += a->prompt_count;
        int32_t next = 0;
        const double prefill_start = now();
        ok = rf_engine_prefill_chunks(e, chunks, n_chunks, nullptr, &next);
        const double prefill_done = now();
        long generated = 0;
        for (; generated < a->steps && ok; generated++) {
            print_token(vocab, next);
            ok = rf_engine_step(e, next, nullptr, &next);
        }
        const double end = now();
        (void)putchar('\n');
        if (ok) {
            (void)fprintf(stderr, "encode: %zu image(s) in %.3f s\n", a->n_images,
                          enc_done - enc_start);
            (void)fprintf(stderr, "prompt: %zu tokens in %.3f s (%.2f tok/s)\n", total_tokens,
                          prefill_done - prefill_start,
                          (double)total_tokens / (prefill_done - prefill_start));
            if (generated > 0) {
                (void)fprintf(stderr, "decode: %ld tokens in %.3f s (%.2f tok/s, %.2f ms/token)\n",
                              generated, end - prefill_done,
                              (double)generated / (end - prefill_done),
                              1e3 * (end - prefill_done) / (double)generated);
            }
        }
    }

    for (size_t i = 0; i < a->n_images; i++) {
        rf_vision_image_free(&enc[i]);
    }
    return ok;
}

struct video_chunk_builder {
    struct rf_engine *e;
    struct rf_prefill_chunk *chunks;
    size_t n_chunks;
    int32_t *tok_buf;
    size_t tok_used;
    size_t tok_cap;
    size_t total_tokens;
};

static bool video_builder_text(struct video_chunk_builder *b, const char *text)
{
    const size_t n = rf_tokenize(&b->e->tokenizer, text, strlen(text), true,
                                 b->tok_buf + b->tok_used, b->tok_cap - b->tok_used);
    if (n == SIZE_MAX || b->tok_used + n > b->tok_cap) {
        return false;
    }
    if (n > 0) {
        b->chunks[b->n_chunks++] =
            (struct rf_prefill_chunk){.tokens = b->tok_buf + b->tok_used, .n = (uint32_t)n};
        b->tok_used += n;
        b->total_tokens += n;
    }
    return true;
}

static bool build_video_chunks(struct video_chunk_builder *b, const struct rf_video_frames *vf,
                               const char *path, struct rf_vision_image *enc)
{
    const bool is_muse = b->e->video_template == RF_VIDEO_MUSE_GLIMMER;
    if (is_muse && !video_builder_text(b, "<|vid_start|>")) {
        return false;
    }
    for (uint32_t g = 0; g < vf->n_pairs; g++) {
        const uint32_t i0 = g * 2u;
        const uint32_t i1 = i0 + 1u < vf->n_frames ? i0 + 1u : vf->n_frames - 1u;
        bool cancelled = false;
        if (!rf_engine_encode_video_pair(b->e, &vf->frames[i0], &vf->frames[i1], nullptr, nullptr,
                                         &enc[g], &cancelled) ||
            cancelled) {
            (void)fprintf(stderr, "rifosh: %s: video frame encoding failed\n", path);
            return false;
        }
        char pre[384] = "";
        if (is_muse) {
            (void)snprintf(pre, sizeof pre,
                           g == 0 ? "Time: %.1fs" : "<|vid_frame_separator|>Time: %.1fs",
                           vf->pair_timestamps[g]);
        } else {
            (void)snprintf(pre, sizeof pre, "<%.1f seconds><|vision_start|>",
                           vf->pair_timestamps[g]);
        }
        if (!video_builder_text(b, pre)) {
            return false;
        }
        b->chunks[b->n_chunks++] = (struct rf_prefill_chunk){.embd = enc[g].embd,
                                                             .n = enc[g].n_tokens,
                                                             .grid_w = enc[g].grid_w,
                                                             .grid_h = enc[g].grid_h,
                                                             .n_pos = enc[g].n_pos};
        b->total_tokens += enc[g].n_tokens;
        if (!is_muse && !video_builder_text(b, "<|vision_end|>")) {
            return false;
        }
    }
    return !is_muse || video_builder_text(b, "<|vid_end|>");
}

/* Greedy decoding with a --video input prepended before the text prompt. */
static bool decode_video(struct rf_engine *e, const struct generate_args *a,
                         const struct rf_vocab *vocab)
{
    if (!e->video) {
        (void)fputs("rifosh: this model does not support video input\n", stderr);
        return false;
    }
    struct rf_video_frames vf = {0};
    char err[160] = "";
    const double enc_start = now();
    if (!rf_video_decode_file(a->video, e->video_template, 0, nullptr, nullptr, &vf, err,
                              sizeof err)) {
        (void)fprintf(stderr, "rifosh: %s: %s\n", a->video, err);
        return false;
    }
    struct rf_vision_image *enc = calloc(vf.n_pairs, sizeof *enc);
    const size_t max_chunks = (size_t)vf.n_pairs * 3u + 3u;
    struct rf_prefill_chunk *chunks = calloc(max_chunks, sizeof *chunks);
    const size_t tok_cap = (size_t)vf.n_pairs * 32u + 32u;
    int32_t *tok_buf = calloc(tok_cap, sizeof *tok_buf);
    bool ok = enc != nullptr && chunks != nullptr && tok_buf != nullptr;

    struct video_chunk_builder b = {
        .e = e, .chunks = chunks, .tok_buf = tok_buf, .tok_cap = tok_cap};
    if (ok) {
        ok = build_video_chunks(&b, &vf, a->video, enc);
    }

    const double enc_done = now();
    if (ok) {
        b.chunks[b.n_chunks++] =
            (struct rf_prefill_chunk){.tokens = a->prompt, .n = (uint32_t)a->prompt_count};
        b.total_tokens += a->prompt_count;
        int32_t next = 0;
        const double prefill_start = now();
        ok = rf_engine_prefill_chunks(e, b.chunks, b.n_chunks, nullptr, &next);
        const double prefill_done = now();
        long generated = 0;
        for (; generated < a->steps && ok; generated++) {
            print_token(vocab, next);
            ok = rf_engine_step(e, next, nullptr, &next);
        }
        const double end = now();
        (void)putchar('\n');
        if (ok) {
            (void)fprintf(stderr, "encode: %u video frame(s) (%u pair(s)) in %.3f s\n", vf.n_frames,
                          vf.n_pairs, enc_done - enc_start);
            (void)fprintf(stderr, "prompt: %zu tokens in %.3f s (%.2f tok/s)\n", b.total_tokens,
                          prefill_done - prefill_start,
                          (double)b.total_tokens / (prefill_done - prefill_start));
            if (generated > 0) {
                (void)fprintf(stderr, "decode: %ld tokens in %.3f s (%.2f tok/s, %.2f ms/token)\n",
                              generated, end - prefill_done,
                              (double)generated / (end - prefill_done),
                              1e3 * (end - prefill_done) / (double)generated);
            }
        }
    }

    for (uint32_t g = 0; enc != nullptr && g < vf.n_pairs; g++) {
        rf_vision_image_free(&enc[g]);
    }
    free(tok_buf);
    free(chunks);
    free(enc);
    rf_video_frames_free(&vf);
    return ok;
}

/* Loads the model behind the engine, as the server does, and generates greedily. */
static int generate(struct generate_args *a)
{
    const struct rf_engine_options o = {.model = a->model,
                                        .draft = a->draft,
                                        .mmproj = a->mmproj,
                                        .image_max_tokens = a->image_max_tokens,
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
        if (a->n_images > 0) {
            ok = decode_images(&e, a, vocab);
        } else if (a->video != nullptr) {
            ok = decode_video(&e, a, vocab);
        } else {
            ok = e.drafter ? decode_drafted(&e, a, vocab) : decode(&e, a, vocab);
        }
        if (!ok) {
            (void)fputs("rifosh: the forward pass failed\n", stderr);
        }
    }
    rf_engine_close(&e);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

enum {
    SERVE_MODELS_MAX = 16
};

/* Whether s can be --cors: "*", or an origin ("https://example.com:8443"), which goes into
 * a header as it is: visible ASCII, no spaces. */
static bool is_origin(const char *s)
{
    for (const char *p = s; *p != '\0'; p++) {
        if (*p <= ' ' || *p >= 0x7F) {
            return false;
        }
    }
    return strcmp(s, "*") == 0 || strstr(s, "://") != nullptr;
}

/*
 * One of serve's flags, and the argument after it (or null for none), into o (--host, --port,
 * --cors) or m (the rest): how many of the two it took (1 or 2), or 0 if it is not one of
 * serve's flags or its value is wrong.
 */
static bool serve_server_flag(struct rf_serve_options *o, const char *flag, const char *value)
{
    long v = 0;
    if (strcmp(flag, "--host") == 0) {
        o->host = value;
    } else if (strcmp(flag, "--cors") == 0 && is_origin(value)) {
        o->cors = value;
    } else if (strcmp(flag, "--api-key") == 0 && value[0] != '\0') {
        o->api_key = value;
    } else if (strcmp(flag, "--cache-dir") == 0 && value[0] != '\0') {
        o->cache_dir = value;
    } else if (strcmp(flag, "--cache-max-gb") == 0 && parse_long(value, 1, 16384, &v)) {
        o->cache_max_bytes = (uint64_t)v * 1024ULL * 1024ULL * 1024ULL;
    } else if (strcmp(flag, "--port") == 0 && parse_long(value, 1, 65535, &v)) {
        o->port = (uint16_t)v;
    } else if (strcmp(flag, "--max-body") == 0 &&
               parse_long(value, MAX_BODY_MIN, MAX_BODY_MAX, &v)) {
        o->max_body = (size_t)v;
    } else {
        return false;
    }
    return true;
}

static int serve_flag(struct rf_serve_options *o, struct rf_serve_model *m, const char *flag,
                      const char *value)
{
    long v = 0;
    if (strcmp(flag, "--no-draft") == 0) {
        m->draft = nullptr;
        return 1;
    }
    if (strcmp(flag, "--no-mmproj") == 0) {
        m->mmproj = nullptr;
        return 1;
    }
    if (value == nullptr) {
        return 0;
    }
    if (serve_server_flag(o, flag, value)) {
        return 2;
    }
    if (strcmp(flag, "--draft") == 0) {
        m->draft = value;
    } else if (strcmp(flag, "--mmproj") == 0) {
        m->mmproj = value;
    } else if (strcmp(flag, "--alias") == 0) {
        m->alias = value;
    } else if (strcmp(flag, "--image-max-tokens") == 0 && parse_long(value, 1, 65536, &v)) {
        m->image_max_tokens = (uint32_t)v;
    } else if (strcmp(flag, "--context") == 0 && parse_long(value, 2, RF_ENGINE_CONTEXT_MAX, &v)) {
        m->context = (uint32_t)v;
    } else if (strcmp(flag, "--slots") == 0 && parse_long(value, 1, 64, &v)) {
        m->slots = (uint32_t)v;
    } else if (strcmp(flag, "--draft-n") == 0 && parse_long(value, 1, RF_ENGINE_DRAFT_MAX, &v)) {
        m->n_draft = (uint32_t)v;
    } else if (!(strcmp(flag, "--draft-p-min") == 0 && parse_probability(value, &m->p_min))) {
        return 0;
    }
    return 2;
}

/* ---------------------------------------------------------------- the models file */

/* The models file, once read, and the paths made of its settings. */
struct named {
    struct rf_config config;
    bool read;
    char path[1024]; /* the models file's */
    char paths[4 * SERVE_MODELS_MAX][1024];
    size_t n_paths;
};

/* The models file: $RIFOSH_CONFIG, else $XDG_CONFIG_HOME/rifosh/models.conf, else
 * ~/.config/rifosh/models.conf. False if none can be named. */
static bool config_path(char *path, size_t size)
{
    const char *given = getenv("RIFOSH_CONFIG");
    const char *xdg = getenv("XDG_CONFIG_HOME");
    const char *home = getenv("HOME");
    int n = -1;
    if (given != nullptr && given[0] != '\0') {
        n = snprintf(path, size, "%s", given);
    } else if (xdg != nullptr && xdg[0] == '/') {
        n = snprintf(path, size, "%s/rifosh/models.conf", xdg);
    } else if (home != nullptr && home[0] != '\0') {
        n = snprintf(path, size, "%s/.config/rifosh/models.conf", home);
    }
    return n > 0 && (size_t)n < size;
}

/* A path in the models file, made whole into out: ~/ is the home folder, and a relative path
 * is the file's folder's. False if it does not fit. */
static bool config_relative(const char *value, const char *config, char *out, size_t size)
{
    const char *home = getenv("HOME");
    const char *slash = strrchr(config, '/');
    const char *base = "";
    int base_n = 0;
    const char *rest = value;
    if (value[0] == '~' && value[1] == '/' && home != nullptr) {
        base = home;
        base_n = (int)strlen(home);
        rest = value + 1;
    } else if (value[0] != '/' && slash != nullptr) {
        base = config;
        base_n = (int)(slash - config + 1);
    }
    const int n = snprintf(out, size, "%.*s%s", base_n, base, rest);
    return n >= 0 && (size_t)n < size;
}

/* Reads the models file into n->config, once. False, said on stderr, without one or with a
 * wrong one; `missing` is what to say when there is none. */
static bool read_config(struct named *n, const char *missing)
{
    if (n->read) {
        return true;
    }
    uint8_t *data = nullptr;
    size_t size = 0;
    char error[160] = "";
    if (!config_path(n->path, sizeof n->path)) {
        (void)fputs("rifosh: no models file: neither RIFOSH_CONFIG nor HOME is set\n", stderr);
        return false;
    }
    FILE *f = fopen(n->path, "rb");
    if (f == nullptr) {
        (void)fprintf(stderr, "rifosh: %s, and there is no models file %s (README \"Serving\")\n",
                      missing, n->path);
        return false;
    }
    (void)fclose(f);
    if (!rf_read_file(n->path, &data, &size)) {
        return false;
    }
    n->read = rf_config_parse((const char *)data, size, &n->config, error, sizeof error);
    free(data);
    if (!n->read) {
        (void)fprintf(stderr, "rifosh: %s: %s\n", n->path, error);
    }
    return n->read;
}

static void free_named(struct named *n)
{
    rf_config_free(&n->config);
}

/* A path of the models file made whole and kept in n; null, said, if it is too long. */
static const char *keep_path(struct named *n, const char *value)
{
    if (n->n_paths == sizeof n->paths / sizeof n->paths[0] ||
        !config_relative(value, n->path, n->paths[n->n_paths], sizeof n->paths[0])) {
        (void)fprintf(stderr, "rifosh: %s: too long a path\n", value);
        return nullptr;
    }
    return n->paths[n->n_paths++];
}

/* serve's command line, and what it is made into. */
struct serve_setup {
    struct rf_serve_options o;
    struct rf_serve_model models[SERVE_MODELS_MAX];
    struct named named;
    /* the server-wide settings of the models file, and the model whose settings gave them */
    const char *host, *port, *cors, *api_key, *max_body, *cache_dir, *cache_max_gb;
    const char *host_from, *port_from, *cors_from, *api_key_from, *max_body_from, *cache_dir_from,
        *cache_max_gb_from;
};

/* A model's host, port or cors setting, which another model's must not contradict. */
static bool server_setting(const char *name, const struct rf_config_setting *s, const char **value,
                           const char **from)
{
    if (*from != nullptr && strcmp(*value, s->value) != 0) {
        (void)fprintf(stderr, "rifosh: %s and %s ask for another %s each\n", *from, name, s->key);
        return false;
    }
    *value = s->value;
    *from = name;
    return true;
}

/* The settings of model `name` into m (and o), as their flags would set them. False, said on
 * stderr, for no such model or a wrong setting. */
static bool apply_named(struct serve_setup *u, const char *name, struct rf_serve_model *m)
{
    struct named *n = &u->named;
    char missing[160];
    (void)snprintf(missing, sizeof missing, "%s is not a file", name);
    if (!read_config(n, missing)) {
        return false;
    }
    const struct rf_config_model *c = rf_config_find(&n->config, name);
    m->alias = name; /* the id in the API, unless the file or a flag says another */
    if (c == nullptr) {
        (void)fprintf(stderr, "rifosh: %s is neither a file nor a model of %s, which names:", name,
                      n->path);
        for (size_t i = 0; i < n->config.n_models; i++) {
            (void)fprintf(stderr, " %s", n->config.models[i].name);
        }
        (void)fputs(n->config.n_models > 0 ? "\n" : " none\n", stderr);
        return false;
    }
    for (size_t i = 0; i < c->n_settings; i++) {
        const struct rf_config_setting *s = &c->settings[i];
        const bool file = strcmp(s->key, "model") == 0 || strcmp(s->key, "mmproj") == 0 ||
                          strcmp(s->key, "cache-dir") == 0 ||
                          (strcmp(s->key, "draft") == 0 && strcmp(s->value, "lookup") != 0);
        const char *value = file ? keep_path(n, s->value) : s->value;
        char flag[64];
        (void)snprintf(flag, sizeof flag, "--%s", s->key);
        if (value == nullptr ||
            (strcmp(s->key, "host") == 0 && !server_setting(name, s, &u->host, &u->host_from)) ||
            (strcmp(s->key, "port") == 0 && !server_setting(name, s, &u->port, &u->port_from)) ||
            (strcmp(s->key, "cors") == 0 && !server_setting(name, s, &u->cors, &u->cors_from)) ||
            (strcmp(s->key, "api-key") == 0 &&
             !server_setting(name, s, &u->api_key, &u->api_key_from)) ||
            (strcmp(s->key, "max-body") == 0 &&
             !server_setting(name, s, &u->max_body, &u->max_body_from)) ||
            (strcmp(s->key, "cache-dir") == 0 &&
             !server_setting(name, s, &u->cache_dir, &u->cache_dir_from)) ||
            (strcmp(s->key, "cache-max-gb") == 0 &&
             !server_setting(name, s, &u->cache_max_gb, &u->cache_max_gb_from))) {
            return false;
        }
        if (strcmp(s->key, "model") == 0) {
            m->model = value;
        } else if (serve_flag(&u->o, m, flag, value) != 2) {
            (void)fprintf(stderr, "rifosh: %s, line %u: %s = %s is not a setting of serve\n",
                          n->path, s->line, s->key, s->value);
            return false;
        }
    }
    if (m->model == nullptr) {
        (void)fprintf(stderr, "rifosh: %s, line %u: [%s] has no model\n", n->path, c->line,
                      c->name);
        return false;
    }
    return true;
}

/* Whether the command line's model is a file's path, not a name in the models file. */
static bool is_path(const char *s)
{
    const size_t n = strlen(s);
    return strchr(s, '/') != nullptr || (n > 5 && strcmp(s + n - 5, ".gguf") == 0);
}

/*
 * The command line's models (argv[2] on: what does not start with --) into names, and its flags
 * checked. False, said on stderr, for a wrong flag or too many models; *one_only is the flag
 * given that names one model's file or id (--draft, --alias), or null.
 */
static bool serve_words(int argc, char **argv, const char **names, size_t *n_names,
                        const char **one_only)
{
    *n_names = 0;
    *one_only = nullptr;
    for (int i = 2; i < argc; i++) {
        if (strncmp(argv[i], "--", 2) != 0) {
            if (*n_names == SERVE_MODELS_MAX) {
                (void)fprintf(stderr, "rifosh: at most %d models\n", SERVE_MODELS_MAX);
                return false;
            }
            names[(*n_names)++] = argv[i];
            continue;
        }
        struct rf_serve_options o = {0};
        struct rf_serve_model m = {0};
        const char *value = i + 1 < argc ? argv[i + 1] : nullptr;
        const int took = serve_flag(&o, &m, argv[i], value);
        if (took == 0) {
            (void)fprintf(stderr, "rifosh: %s%s%s: not an option of serve, or a wrong value\n",
                          argv[i], value != nullptr ? " " : "", value != nullptr ? value : "");
            return false;
        }
        if ((strcmp(argv[i], "--draft") == 0 &&
             (value == nullptr || strcmp(value, "lookup") != 0)) ||
            strcmp(argv[i], "--mmproj") == 0 || strcmp(argv[i], "--alias") == 0) {
            *one_only = argv[i];
        }
        i += took - 1;
    }
    return true;
}

/*
 * serve's command line into u: its models (paths, or names in the models file whose settings
 * come first; none, every model of the file), then its flags, which win over the file's and
 * apply to every model. False, said on stderr, if wrong.
 */
static bool parse_serve(int argc, char **argv, struct serve_setup *u)
{
    u->o = (struct rf_serve_options){.families = rf_families, .host = "127.0.0.1", .port = 8080};
    const char *names[SERVE_MODELS_MAX];
    size_t n = 0;
    const char *one_only = nullptr;
    if (!serve_words(argc, argv, names, &n, &one_only)) {
        return false;
    }
    const bool every = n == 0;
    if (every && !read_config(&u->named, "no model is named")) {
        return false;
    }
    for (size_t i = 0; every && i < u->named.config.n_models && n < SERVE_MODELS_MAX; i++) {
        names[n++] = u->named.config.models[i].name;
    }
    if (n == 0) {
        (void)fprintf(stderr, "rifosh: %s names no model\n", u->named.path);
        return false;
    }
    if (n > 1 && one_only != nullptr) {
        (void)fprintf(stderr, "rifosh: %s is one model's: give it in the models file\n", one_only);
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        struct rf_serve_model *m = &u->models[i];
        *m = (struct rf_serve_model){.context = 131072, .p_min = -1.0f, .slots = 2};
        if (is_path(names[i])) {
            m->model = names[i];
        } else if (!apply_named(u, names[i], m)) {
            return false;
        }
        for (int k = 2; k < argc; k++) {
            if (strncmp(argv[k], "--", 2) == 0) {
                k += serve_flag(&u->o, m, argv[k], k + 1 < argc ? argv[k + 1] : nullptr) - 1;
            }
        }
    }
    if (u->o.api_key == nullptr) {
        const char *env_key = getenv("RIFOSH_API_KEY");
        if (env_key != nullptr && env_key[0] != '\0') {
            u->o.api_key = env_key;
        }
    }
    u->o.models = u->models;
    u->o.n_models = n;
    return true;
}

/* Whether a file can be read. */
static bool readable(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f != nullptr) {
        (void)fclose(f);
    }
    return f != nullptr;
}

/* `rifosh models`: the models file's names, each with its files and settings. */
static int list_models(void)
{
    static struct named n;
    if (!read_config(&n, "rifosh: no models to list")) {
        return EXIT_FAILURE;
    }
    (void)printf("%s:\n", n.path);
    for (size_t i = 0; i < n.config.n_models; i++) {
        const struct rf_config_model *m = &n.config.models[i];
        (void)printf("  %s\n", m->name);
        for (size_t k = 0; k < m->n_settings; k++) {
            const struct rf_config_setting *s = &m->settings[k];
            const bool file = strcmp(s->key, "model") == 0 || strcmp(s->key, "mmproj") == 0 ||
                              (strcmp(s->key, "draft") == 0 && strcmp(s->value, "lookup") != 0);
            char path[1024];
            const bool whole = file && config_relative(s->value, n.path, path, sizeof path);
            (void)printf("    %s = %s%s\n", s->key, whole ? path : s->value,
                         whole && !readable(path) ? "  (missing)" : "");
        }
    }
    free_named(&n);
    return EXIT_SUCCESS;
}

static bool open_tokenizer_any(const char *model, struct rf_gguf *gguf, bool *has_gguf,
                               struct rf_tokenizer *t)
{
    char error[256] = "";
    if (rf_st_is_model_dir(model)) {
        char arch[64] = "";
        enum rf_pre_tokenizer pre = RF_PRE_GPT4O;
        if (rf_st_probe_architecture(model, arch, sizeof arch, error, sizeof error) &&
            strcmp(arch, "qwen4exp") == 0) {
            pre = RF_PRE_QWEN35;
        }
        if (!rf_tokenizer_load_hf(model, pre, t, error, sizeof error)) {
            (void)fprintf(stderr, "rifosh: %s: %s\n", model, error);
            return false;
        }
        return true;
    }
    if (!rf_gguf_open(model, gguf, error, sizeof error)) {
        (void)fprintf(stderr, "rifosh: %s: %s\n", model, error);
        return false;
    }
    *has_gguf = true;
    if (!rf_tokenizer_load(gguf, t, error, sizeof error)) {
        (void)fprintf(stderr, "rifosh: %s\n", error);
        rf_gguf_free(gguf);
        *has_gguf = false;
        return false;
    }
    return true;
}

/* FILE's text as token ids, comma-separated on one line (special tokens parsed, as
 * llama-tokenize does): the TOKENS file of bench_tier and the like. Needs no GPU. */
static int tokenize_file(const char *model, const char *path)
{
    struct rf_gguf gguf = {0};
    bool has_gguf = false;
    struct rf_tokenizer t = {0};
    if (!open_tokenizer_any(model, &gguf, &has_gguf, &t)) {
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
    if (has_gguf) {
        rf_gguf_free(&gguf);
    }
    return n != SIZE_MAX ? EXIT_SUCCESS : EXIT_FAILURE;
}

static const char usage[] =
    "usage: rifosh --version\n"
    "       rifosh tokenize MODEL FILE\n"
    "         FILE's text as token ids, comma-separated, as llama.cpp tokenizes it\n";

/* And what a build with model families has (rf_families.h). */
static const char usage_models[] =
    "       rifosh generate MODEL (TOKEN,TOKEN,... | -p TEXT | -f FILE) [-n STEPS] [--context N]\n"
    "                       [--temp F] [--top-p F] [--top-k N] [--min-p F] [--seed N]\n"
    "                       [--llama-rounding] [--draft DRAFTER [--draft-n N] [--draft-p-min P]]\n"
    "                       [--mmproj MMPROJ [--image FILE]... [--video FILE]\n"
    "                        [--image-max-tokens N]]\n"
    "                       [--tier-top K [--tier-tail]]\n"
    "         greedy (default) or sampled (--temp > 0) decoding from a prompt of token ids, or\n"
    "         of text tokenized as\n"
    "         llama.cpp does (special tokens such as <|end_message|> included); with a\n"
    "         drafter (Inkling-2's DSpark, Qwen4's MTP head or DFlash2, NemoChonk's MTP\n"
    "         head or DFlash2, Muse Glimmer's DFlash2, or 'lookup' for zero-VRAM suffix lookup), "
    "up\n"
    "         to N tokens drafted at a time (default 7, MTP 3, Muse DFlash2 15; at most\n"
    "         15), stopping at one the drafter gives less than P (default 0.8; Qwen4 and\n"
    "         NemoChonk 0.5; Muse 0.0), and checked in one pass: the same text. --image\n"
    "         and --video supply multimodal inputs for --mmproj (on video-capable models).\n"
    "         --tier-top: global attention reads each query's K best keys by a 2-bit copy\n"
    "         of the keys (and its newest 1024), not all of them; --tier-tail adds what\n"
    "         the rest would give, from the copy. Faster past ~32K, not exact.\n"
    "       rifosh serve [NAME | MODEL]... [--host ADDR] [--port N] [--context N] [--slots N]\n"
    "                    [--alias NAME] [--draft DRAFTER [--draft-n N] [--draft-p-min P] | "
    "--no-draft]\n"
    "                    [--mmproj MMPROJ | --no-mmproj] [--image-max-tokens N]\n"
    "                    [--cache-dir DIR [--cache-max-gb N]] [--api-key KEY]\n"
    "                    [--max-body BYTES] [--cors ORIGIN]\n"
    "         the OpenAI (/v1/chat/completions, /v1/completions, /v1/models) and Anthropic\n"
    "         (/v1/messages) APIs on\n"
    "         http://ADDR:N (default 127.0.0.1:8080), with a context of 131072 tokens and 2\n"
    "         conversations cached by default; with a drafter every request is drafted,\n"
    "         sampled ones too. NAME is a model of the models file, whose settings are these\n"
    "         flags without their dashes; the flags given win over them, for every model.\n"
    "         With several models a request's \"model\" picks one, loaded at its first\n"
    "         request; with none named, every model of the file is served. Web pages\n"
    "         may call only with --cors: those of ORIGIN (\"https://host:port\"), any with *\n"
    "       rifosh models\n"
    "         the models file's names and settings: $RIFOSH_CONFIG, else\n"
    "         ~/.config/rifosh/models.conf (README \"Serving\")\n";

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
        static struct serve_setup setup;
        const int status = parse_serve(argc, argv, &setup) ? rf_serve(&setup.o) : EXIT_FAILURE;
        free_named(&setup.named);
        return status;
    }
    if (argc == 2 && strcmp(argv[1], "models") == 0) {
        return list_models();
    }
    print_usage();
    return EXIT_FAILURE;
}
