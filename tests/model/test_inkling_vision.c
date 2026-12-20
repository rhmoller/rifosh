/*
 * Model and GPU tiers: Inkling 2 Mini's vision encoder (rf_inkling_vision) and multimodal
 * prefill + DSpark feature injection (rf_inkling_forward_embd, rf_inkling_spec_embd) against
 * llama.cpp CPU golden dumps (cpu-vision-exact and cpu-vision-resize).
 *
 * Needs RIFOSH_INKLING_MMPROJ, RIFOSH_INKLING_VISION_EXACT_DIR,
 * RIFOSH_INKLING_VISION_RESIZE_DIR, RIFOSH_MODEL (and optionally RIFOSH_DRAFT) and a GPU.
 * Labels: model, gpu.
 */

#include "golden.h"
#include "rf_file.h"
#include "rf_gpu.h"
#include "rf_image.h"
#include "rf_inkling_draft.h"
#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
#include "rf_inkling_spec.h"
#include "rf_inkling_vision.h"
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    MAX_CHUNKS = 8,
    MAX_CHUNK_TOKENS = 256,
    DECODE_STEPS = 3
};

struct dump_chunk {
    bool is_image;
    uint32_t n;
    int32_t tokens[MAX_CHUNK_TOKENS];
};

struct vision_meta {
    char image_path[512];
    uint32_t image_max_tokens;
    struct dump_chunk chunks[MAX_CHUNKS];
    size_t n_chunks;
    int32_t next[DECODE_STEPS];
    bool has_next[DECODE_STEPS];
};

static bool parse_token_list(const char *s, int32_t *out, uint32_t *count)
{
    uint32_t n = 0;
    const char *p = s;
    while (*p != '\0' && *p != '\n' && *p != '\r') {
        if (n >= MAX_CHUNK_TOKENS) {
            return false;
        }
        char *end = nullptr;
        const long v = strtol(p, &end, 10);
        if (end == p) {
            return false;
        }
        out[n++] = (int32_t)v;
        p = end;
        if (*p == ',') {
            p++;
        }
    }
    *count = n;
    return n > 0;
}

static char *read_text_file(const char *path)
{
    uint8_t *raw = nullptr;
    size_t len = 0;
    if (!rf_read_file(path, &raw, &len)) {
        return nullptr;
    }
    char *s = malloc(len + 1);
    if (s != nullptr) {
        memcpy(s, raw, len);
        s[len] = '\0';
    }
    free(raw);
    return s;
}

static void parse_meta_line(const char *line, struct vision_meta *m)
{
    if (strncmp(line, "image\t", 6) == 0) {
        (void)snprintf(m->image_path, sizeof m->image_path, "%s", line + 6);
    } else if (strncmp(line, "image_max_tokens\t", 17) == 0) {
        m->image_max_tokens = (uint32_t)strtoul(line + 17, nullptr, 10);
    } else if (strncmp(line, "chunk_text\t", 11) == 0 && m->n_chunks < MAX_CHUNKS) {
        const char *tab = strchr(line + 11, '\t');
        if (tab != nullptr) {
            struct dump_chunk *c = &m->chunks[m->n_chunks++];
            c->is_image = false;
            (void)parse_token_list(tab + 1, c->tokens, &c->n);
        }
    } else if (strncmp(line, "chunk_image\t", 12) == 0 && m->n_chunks < MAX_CHUNKS) {
        const char *tab = strchr(line + 12, '\t');
        if (tab != nullptr) {
            struct dump_chunk *c = &m->chunks[m->n_chunks++];
            c->is_image = true;
            c->n = (uint32_t)strtoul(tab + 1, nullptr, 10);
        }
    } else if (strncmp(line, "next\t", 5) == 0) {
        const char *tab = strchr(line + 5, '\t');
        if (tab != nullptr) {
            const long step = strtol(line + 5, nullptr, 10);
            if (step >= 1 && step <= DECODE_STEPS) {
                m->next[step - 1] = (int32_t)strtol(tab + 1, nullptr, 10);
                m->has_next[step - 1] = true;
            }
        }
    }
}

static bool parse_vision_meta(const char *dir, struct vision_meta *m)
{
    memset(m, 0, sizeof *m);
    char path[512];
    (void)snprintf(path, sizeof path, "%s/meta.tsv", dir);
    char *text = read_text_file(path);
    if (text == nullptr) {
        return false;
    }
    char *line = text;
    while (line != nullptr && *line != '\0') {
        char *nl = strchr(line, '\n');
        if (nl != nullptr) {
            *nl = '\0';
        }
        parse_meta_line(line, m);
        line = nl != nullptr ? nl + 1 : nullptr;
    }
    free(text);
    return m->image_path[0] != '\0' && m->n_chunks > 0;
}

/* Finds a step tensor path in index.tsv by step and exact name (last match). */
static bool find_dump_tensor(const char *dir, int want_step, const char *want_name, char *out,
                             size_t out_size)
{
    char idx_path[512];
    (void)snprintf(idx_path, sizeof idx_path, "%s/index.tsv", dir);
    char *text = read_text_file(idx_path);
    if (text == nullptr) {
        return false;
    }
    bool found = false;
    char *line = text;
    while (line != nullptr && *line != '\0') {
        char *nl = strchr(line, '\n');
        if (nl != nullptr) {
            *nl = '\0';
        }
        char *cols[8] = {nullptr};
        size_t nc = 0;
        char *p = line;
        while (p != nullptr && nc < 8) {
            cols[nc++] = p;
            char *t = strchr(p, '\t');
            if (t != nullptr) {
                *t = '\0';
                p = t + 1;
            } else {
                p = nullptr;
            }
        }
        if (nc >= 7 && strcmp(cols[0], "step") != 0 &&
            (int)strtol(cols[0], nullptr, 10) == want_step && strcmp(cols[2], want_name) == 0) {
            (void)snprintf(out, out_size, "%s/%s", dir, cols[6]);
            found = true;
        }
        line = nl != nullptr ? nl + 1 : nullptr;
    }
    free(text);
    return found;
}

static void rel_and_cos(const float *got, const float *want, size_t n, double *rel_out,
                        double *cos_out)
{
    double err2 = 0.0;
    double ref2 = 0.0;
    double got2 = 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double a = (double)got[i];
        const double b = (double)want[i];
        const double d = a - b;
        err2 += d * d;
        ref2 += b * b;
        got2 += a * a;
        dot += a * b;
    }
    *rel_out = sqrt(err2 / (ref2 > 0.0 ? ref2 : 1.0));
    const double denom = sqrt(got2) * sqrt(ref2);
    *cos_out = denom > 0.0 ? dot / denom : 0.0;
}

struct vit_trace_ctx {
    const char *dir;
    bool force;
    size_t compared;
    double rel_patch;
    double rel_embd;
    double rel_pre_ln;
    double worst_layer;
    double worst_proj;
    double min_cos_layer;
    double cos_proj;
    int worst_layer_idx;
};

static void record_vit_metric(struct vit_trace_ctx *t, const char *name, int layer, double rel,
                              double cs)
{
    if (strcmp(name, "patch_embd") == 0) {
        t->rel_patch = rel;
    } else if (strcmp(name, "embeddings") == 0) {
        t->rel_embd = rel;
    } else if (strcmp(name, "pre_ln") == 0) {
        t->rel_pre_ln = rel;
    } else if (strcmp(name, "projected_embd") == 0) {
        t->worst_proj = rel;
        t->cos_proj = cs;
    } else {
        if (rel > t->worst_layer) {
            t->worst_layer = rel;
            t->worst_layer_idx = layer;
        }
        if (cs < t->min_cos_layer) {
            t->min_cos_layer = cs;
        }
    }
}

static bool on_vit_trace(void *ctx, const char *name, int layer, float *host, size_t count)
{
    struct vit_trace_ctx *t = ctx;
    char full[64];
    if (layer >= 0) {
        (void)snprintf(full, sizeof full, "%s-%d", name, layer);
    } else {
        (void)snprintf(full, sizeof full, "%s", name);
    }
    char path[512];
    if (!find_dump_tensor(t->dir, 0, full, path, sizeof path)) {
        rf_test_fail(__FILE__, __LINE__, "missing golden tensor %s in %s", full, t->dir);
        return false;
    }
    struct rf_tensor ref = {0};
    char err[128] = {0};
    if (!rf_tensor_load(path, &ref, err, sizeof err)) {
        rf_test_fail(__FILE__, __LINE__, "read %s: %s", path, err);
        return false;
    }
    bool replaced = false;
    RF_CHECK_UINT_EQ(ref.count, count);
    if (ref.count == count) {
        double rel = 0.0;
        double cs = 0.0;
        rel_and_cos(host, ref.data, count, &rel, &cs);
        t->compared++;
        if (getenv("RIFOSH_TRACE_VERBOSE") != nullptr) {
            printf("    %-16s (%s) rel %.4g  cos %.6f\n", full, t->force ? "forced" : "free", rel,
                   cs);
        }
        record_vit_metric(t, name, layer, rel, cs);
        if (t->force && strcmp(name, "projected_embd") != 0) {
            memcpy(host, ref.data, count * sizeof(float));
            replaced = true;
        }
    }
    rf_tensor_free(&ref);
    return replaced;
}

static bool cancel_at_two(void *ctx, uint32_t done, uint32_t total)
{
    uint32_t *seen = ctx;
    *seen = done;
    RF_CHECK_UINT_EQ(total, RF_INKLING_VIT_LAYERS);
    return done < 2;
}

static struct rf_inkling_model *shared_model(void)
{
    static struct rf_inkling_model *m = nullptr;
    static bool tried = false;
    if (tried) {
        return m;
    }
    tried = true;
    const char *path = getenv("RIFOSH_MODEL");
    if (path == nullptr || path[0] == '\0') {
        return nullptr;
    }
    char err[256] = {0};
    if (!rf_inkling_model_load(path, &m, err, sizeof err)) {
        rf_test_fail(__FILE__, __LINE__, "rf_inkling_model_load: %s", err);
        return nullptr;
    }
    return m;
}

static struct rf_inkling_draft_model *shared_draft_model(void)
{
    static struct rf_inkling_draft_model *dm = nullptr;
    static bool tried = false;
    if (tried) {
        return dm;
    }
    tried = true;
    const char *path = getenv("RIFOSH_DRAFT");
    if (path == nullptr || path[0] == '\0') {
        return nullptr;
    }
    char err[256] = {0};
    if (!rf_inkling_draft_model_load(path, &dm, err, sizeof err)) {
        rf_test_fail(__FILE__, __LINE__, "rf_inkling_draft_model_load: %s", err);
        return nullptr;
    }
    return dm;
}

static void check_prep_matches(const char *dir, const struct rf_inkling_vision *vis,
                               const struct rf_image_rgb *rgb)
{
    const struct rf_image_prep_params params = {
        .kind = RF_IMAGE_PREP_INKLING,
        .patch_size = RF_INKLING_VIT_PATCH,
        .merge = RF_INKLING_VIT_MERGE,
        .max_tokens = vis->max_tokens,
        .mean = {vis->mean[0], vis->mean[1], vis->mean[2]},
        .std = {vis->std[0], vis->std[1], vis->std[2]},
    };
    struct rf_image_f32 prep = {0};
    char err[128] = {0};
    RF_REQUIRE(RF_CHECK(rf_image_prep(rgb, &params, &prep, err, sizeof err)));
    char inp_path[512];
    RF_REQUIRE(RF_CHECK(find_dump_tensor(dir, 0, "inp_raw", inp_path, sizeof inp_path)));
    struct rf_tensor ref = {0};
    RF_REQUIRE(RF_CHECK(rf_tensor_load(inp_path, &ref, err, sizeof err)));
    const size_t n = (size_t)3 * prep.width * prep.height;
    RF_CHECK_UINT_EQ(ref.count, n);
    if (ref.count == n) {
        double max_abs = 0.0;
        for (size_t i = 0; i < n; i++) {
            const double d = fabs((double)prep.data[i] - (double)((const float *)ref.data)[i]);
            if (d > max_abs) {
                max_abs = d;
            }
        }
        RF_CHECK(max_abs < 1e-6);
    }
    rf_tensor_free(&ref);
    rf_image_f32_free(&prep);
}

static void check_multimodal_dspark(const struct rf_inkling_model *m,
                                    const struct rf_inkling_draft_model *dm,
                                    const struct vision_meta *meta, const float *embd,
                                    uint32_t n_embd_tokens, const int32_t *got)
{
    const struct rf_inkling_forward_options dfo = {
        .max_context = 512,
        .features = true,
        .feature_visits = {5, 23, 41, RF_INKLING_VISITS},
    };
    struct rf_inkling_spec live = {0};
    RF_REQUIRE(RF_CHECK(rf_inkling_forward_create(m, &dfo, &live.f)));
    RF_REQUIRE(RF_CHECK(rf_inkling_draft_create(dm, m, 512, &live.d)));

    int32_t d_next = -1;
    for (size_t i = 0; i < meta->n_chunks; i++) {
        const bool last = i + 1 == meta->n_chunks;
        if (meta->chunks[i].is_image) {
            RF_CHECK(rf_inkling_spec_embd(&live, embd, n_embd_tokens, nullptr,
                                          last ? &d_next : nullptr));
        } else {
            RF_CHECK(rf_inkling_spec_prompt(&live, meta->chunks[i].tokens, meta->chunks[i].n,
                                            nullptr, last ? &d_next : nullptr));
        }
    }
    RF_CHECK_INT_EQ(d_next, got[0]);
    RF_CHECK_UINT_EQ(rf_inkling_draft_position(live.d), rf_inkling_forward_position(live.f));
    int32_t drafts[RF_INKLING_DRAFT_BLOCK] = {0};
    uint32_t made = 0;
    RF_CHECK(rf_inkling_draft_block(live.d, d_next, 4, 0.0f, drafts, &made));
    RF_CHECK_UINT_EQ(made, 4);
    int32_t after = -1;
    RF_CHECK(rf_inkling_forward_batch(live.f, &d_next, 1, nullptr, &after));
    RF_CHECK_INT_EQ(after, got[1]);
    rf_inkling_draft_free(live.d);
    rf_inkling_forward_free(live.f);
}

static void check_multimodal_llm(const char *label, const char *dir, const struct vision_meta *meta,
                                 const float *embd, uint32_t n_embd_tokens)
{
    const struct rf_inkling_model *m = shared_model();
    if (m == nullptr) {
        return;
    }
    const struct rf_inkling_forward_options fo = {.max_context = 512, .llama_rounding = false};
    struct rf_inkling_forward *f = nullptr;
    RF_REQUIRE(RF_CHECK(rf_inkling_forward_create(m, &fo, &f)));
    static float logits[RF_INKLING_VOCAB];
    memset(logits, 0, sizeof logits);

    int32_t got[DECODE_STEPS] = {-1, -1, -1};
    for (size_t i = 0; i < meta->n_chunks; i++) {
        const bool last = i + 1 == meta->n_chunks;
        if (meta->chunks[i].is_image) {
            RF_CHECK(rf_inkling_forward_embd(f, embd, n_embd_tokens, last ? logits : nullptr,
                                             last ? &got[0] : nullptr));
        } else {
            RF_CHECK(rf_inkling_forward_prefill(f, meta->chunks[i].tokens, meta->chunks[i].n,
                                                last ? logits : nullptr, last ? &got[0] : nullptr));
        }
    }
    char lo_path[512];
    if (find_dump_tensor(dir, 1, "result_output", lo_path, sizeof lo_path)) {
        struct rf_tensor ref = {0};
        char err[128] = {0};
        if (RF_CHECK(rf_tensor_load(lo_path, &ref, err, sizeof err)) &&
            ref.count >= RF_INKLING_VOCAB) {
            const float *want_logits = (const float *)ref.data + (ref.count - RF_INKLING_VOCAB);
            const double kl = kl_divergence(want_logits, logits, RF_INKLING_VOCAB);
            printf("  %s LLM prefill: KL %.3g, next %d (want %d)\n", label, kl, got[0],
                   meta->next[0]);
            RF_CHECK(kl < 5e-2);
        }
        rf_tensor_free(&ref);
    }
    for (int s = 1; s < DECODE_STEPS; s++) {
        RF_CHECK(rf_inkling_forward_batch(f, &got[s - 1], 1, nullptr, &got[s]));
    }
    for (int s = 0; s < DECODE_STEPS; s++) {
        if (meta->has_next[s]) {
            RF_CHECK_INT_EQ(got[s], meta->next[s]);
        }
    }
    rf_inkling_forward_free(f);

    const struct rf_inkling_draft_model *dm = shared_draft_model();
    if (dm != nullptr) {
        check_multimodal_dspark(m, dm, meta, embd, n_embd_tokens, got);
    }
}

static void check_vision_dump(const char *label, const char *env_var)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    const char *mmproj = getenv("RIFOSH_INKLING_MMPROJ");
    const char *dir = getenv(env_var);
    if (mmproj == nullptr || mmproj[0] == '\0' || dir == nullptr || dir[0] == '\0') {
        RF_SKIP("set RIFOSH_INKLING_MMPROJ and Inkling vision golden dir");
    }
    struct vision_meta meta;
    RF_REQUIRE(RF_CHECK(parse_vision_meta(dir, &meta)));

    /* Decode image and verify against rgb.bin bit-for-bit */
    uint8_t *jpg = nullptr;
    size_t jpg_len = 0;
    char err[256] = {0};
    RF_REQUIRE(RF_CHECK(rf_read_file(meta.image_path, &jpg, &jpg_len)));
    struct rf_image_rgb rgb = {0};
    RF_REQUIRE(RF_CHECK(rf_image_decode(jpg, jpg_len, &rgb, err, sizeof err)));
    free(jpg);

    char rgb_path[512];
    (void)snprintf(rgb_path, sizeof rgb_path, "%s/rgb.bin", dir);
    uint8_t *ref_rgb = nullptr;
    size_t ref_rgb_len = 0;
    RF_REQUIRE(RF_CHECK(rf_read_file(rgb_path, &ref_rgb, &ref_rgb_len)));
    RF_CHECK_UINT_EQ(ref_rgb_len, (size_t)rgb.width * rgb.height * 3);
    RF_CHECK_MEM_EQ(rgb.pixels, ref_rgb, ref_rgb_len);
    free(ref_rgb);

    /* Load mmproj, verify preprocessing and stepped cancellation */
    struct rf_inkling_vision *vis = nullptr;
    RF_REQUIRE(
        RF_CHECK(rf_inkling_vision_load(mmproj, meta.image_max_tokens, &vis, err, sizeof err)));
    check_prep_matches(dir, vis, &rgb);

    float *cancel_embd = nullptr;
    uint32_t cancel_n = 0;
    bool cancelled = false;
    uint32_t seen_layers = 0;
    RF_CHECK(rf_inkling_vision_encode(vis, &rgb, cancel_at_two, &seen_layers, nullptr, nullptr,
                                      &cancel_embd, &cancel_n, &cancelled));
    RF_CHECK(cancelled);
    RF_CHECK(cancel_embd == nullptr);
    RF_CHECK_UINT_EQ(cancel_n, 0);
    RF_CHECK_UINT_EQ(seen_layers, 2);

    /* Teacher-forced ViT: every stage checked individually on llama.cpp's inputs */
    struct vit_trace_ctx fctx = {
        .dir = dir, .force = true, .min_cos_layer = 1.0, .worst_layer_idx = -1};
    float *forced_embd = nullptr;
    uint32_t forced_n = 0;
    cancelled = false;
    RF_REQUIRE(RF_CHECK(rf_inkling_vision_encode(vis, &rgb, nullptr, nullptr, on_vit_trace, &fctx,
                                                 &forced_embd, &forced_n, &cancelled)));
    free(forced_embd);
    RF_CHECK(!cancelled);
    RF_CHECK_UINT_EQ(fctx.compared, RF_INKLING_VIT_LAYERS + 4);
    printf("  %s ViT (teacher-forced): patch %.3g, embd %.3g, pre_ln %.3g, worst layer_out-%d "
           "%.3g (min cos %.6f), projected %.3g (cos %.6f)\n",
           label, fctx.rel_patch, fctx.rel_embd, fctx.rel_pre_ln, fctx.worst_layer_idx,
           fctx.worst_layer, fctx.min_cos_layer, fctx.worst_proj, fctx.cos_proj);
    RF_CHECK(fctx.rel_patch < 5e-3);
    RF_CHECK(fctx.rel_embd < 1e-5);
    RF_CHECK(fctx.rel_pre_ln < 1e-5);
    RF_CHECK(fctx.worst_layer < 5e-3);
    RF_CHECK(fctx.min_cos_layer > 0.99999);
    RF_CHECK(fctx.worst_proj < 5e-3);
    RF_CHECK(fctx.cos_proj > 0.99999);

    /* Full free-running ViT encode */
    struct vit_trace_ctx tctx = {.dir = dir, .min_cos_layer = 1.0, .worst_layer_idx = -1};
    float *embd = nullptr;
    uint32_t n_tokens = 0;
    cancelled = false;
    RF_REQUIRE(RF_CHECK(rf_inkling_vision_encode(vis, &rgb, nullptr, nullptr, on_vit_trace, &tctx,
                                                 &embd, &n_tokens, &cancelled)));
    RF_CHECK(!cancelled);
    RF_CHECK_UINT_EQ(tctx.compared, RF_INKLING_VIT_LAYERS + 4);
    printf("  %s ViT (free-running):   patch %.3g, embd %.3g, pre_ln %.3g, worst layer_out-%d "
           "%.3g (min cos %.6f), projected %.3g (cos %.6f)\n",
           label, tctx.rel_patch, tctx.rel_embd, tctx.rel_pre_ln, tctx.worst_layer_idx,
           tctx.worst_layer, tctx.min_cos_layer, tctx.worst_proj, tctx.cos_proj);
    RF_CHECK(tctx.rel_patch < 5e-3);
    RF_CHECK(tctx.rel_embd < 5e-3);
    RF_CHECK(tctx.rel_pre_ln < 5e-3);
    RF_CHECK(tctx.min_cos_layer > 0.999);
    RF_CHECK(tctx.cos_proj > 0.999);

    for (size_t i = 0; i < meta.n_chunks; i++) {
        if (meta.chunks[i].is_image) {
            RF_CHECK_UINT_EQ(n_tokens, meta.chunks[i].n);
        }
    }

    /* End-to-end multimodal LLM prefill + greedy decode + DSpark check */
    check_multimodal_llm(label, dir, &meta, embd, n_tokens);

    free(embd);
    rf_inkling_vision_free(vis);
    rf_image_rgb_free(&rgb);
}

RF_TEST(inkling_vision_matches_exact_golden)
{
    check_vision_dump("exact", "RIFOSH_INKLING_VISION_EXACT_DIR");
}

RF_TEST(inkling_vision_matches_resize_golden)
{
    check_vision_dump("resize", "RIFOSH_INKLING_VISION_RESIZE_DIR");
}
