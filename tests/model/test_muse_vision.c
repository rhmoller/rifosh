/*
 * Model and GPU tiers: Muse Glimmer 1.5 ViT-G/14 vision encoder (rf_muse_vision) + trunk
 * multimodal prefill against llama.cpp's CPU vision golden dump (golden/cpu-vision-exact).
 *
 * Needs RIFOSH_MUSE, RIFOSH_MUSE_MMPROJ, and RIFOSH_MUSE_VISION_GOLDEN_DIR. Labels: model, gpu.
 */

#include "golden.h"
#include "rf_file.h"
#include "rf_gpu.h"
#include "rf_image.h"
#include "rf_muse.h"
#include "rf_muse_forward.h"
#include "rf_muse_vision.h"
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

static void *xcalloc(size_t n, size_t size)
{
    void *p = calloc(n, size);
    if (p == nullptr) {
        abort();
    }
    return p;
}

static void parse_vision_meta_line(const char *p, struct vision_meta *m)
{
    if (strncmp(p, "image\t", 6) == 0) {
        (void)snprintf(m->image_path, sizeof m->image_path, "%s", p + 6);
        return;
    }
    if (strncmp(p, "image_max_tokens\t", 17) == 0) {
        m->image_max_tokens = (uint32_t)strtoul(p + 17, nullptr, 10);
        return;
    }
    if (strncmp(p, "chunk_text\t", 11) == 0 && m->n_chunks < MAX_CHUNKS) {
        const char *tab = strchr(p + 11, '\t');
        if (tab != nullptr) {
            struct dump_chunk *c = &m->chunks[m->n_chunks++];
            c->is_image = false;
            (void)parse_token_list(tab + 1, c->tokens, &c->n);
        }
        return;
    }
    if (strncmp(p, "chunk_image\t", 12) == 0 && m->n_chunks < MAX_CHUNKS) {
        const char *tab = strchr(p + 12, '\t');
        if (tab != nullptr) {
            struct dump_chunk *c = &m->chunks[m->n_chunks++];
            c->is_image = true;
            c->n = (uint32_t)strtoul(tab + 1, nullptr, 10);
        }
        return;
    }
    if (strncmp(p, "next\t", 5) == 0) {
        const char *tab = strchr(p + 5, '\t');
        if (tab != nullptr) {
            const long step = strtol(p + 5, nullptr, 10);
            if (step >= 1 && step <= DECODE_STEPS) {
                m->next[step - 1] = (int32_t)strtol(tab + 1, nullptr, 10);
                m->has_next[step - 1] = true;
            }
        }
    }
}

static bool load_vision_meta(const char *dir, struct vision_meta *m)
{
    *m = (struct vision_meta){0};
    char path[600];
    (void)snprintf(path, sizeof path, "%s/meta.tsv", dir);
    uint8_t *raw = nullptr;
    size_t len = 0;
    if (!rf_read_file(path, &raw, &len)) {
        return false;
    }
    char *s = malloc(len + 1);
    if (s == nullptr) {
        free(raw);
        return false;
    }
    memcpy(s, raw, len);
    s[len] = '\0';
    free(raw);

    char *p = s;
    while (*p != '\0') {
        char *nl = strchr(p, '\n');
        if (nl != nullptr) {
            *nl = '\0';
        }
        parse_vision_meta_line(p, m);
        p = nl != nullptr ? nl + 1 : p + strlen(p);
    }
    free(s);
    return m->image_path[0] != '\0' && m->n_chunks > 0;
}

static bool cancel_after_two(void *ctx, uint32_t done, uint32_t total)
{
    (void)done;
    (void)total;
    int *calls = ctx;
    return ++(*calls) <= 2;
}

static void rel_and_cos(const float *a, const float *b, size_t n, double *rel_out, double *cos_out)
{
    double err2 = 0.0;
    double ref2 = 0.0;
    double got2 = 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double x = (double)a[i];
        const double y = (double)b[i];
        const double d = x - y;
        err2 += d * d;
        got2 += x * x;
        ref2 += y * y;
        dot += x * y;
    }
    *rel_out = sqrt(err2 / (ref2 > 0.0 ? ref2 : 1.0));
    const double denom = sqrt(got2) * sqrt(ref2);
    *cos_out = denom > 0.0 ? dot / denom : 0.0;
}

struct vit_trace_ctx {
    const struct golden *g;
    bool force;
    double min_cos_layer;
    double worst_rel_layer;
    int worst_layer;
    double cos_proj;
    double rel_proj;
    size_t compared;
};

static bool trace_vit(void *ctx, const char *name, int layer, float *data, size_t count)
{
    struct vit_trace_ctx *tc = ctx;
    char full[64];
    if (layer >= 0) {
        (void)snprintf(full, sizeof full, "%s-%d", name, layer);
    } else {
        (void)snprintf(full, sizeof full, "%s", name);
    }
    const struct entry *e = golden_find(tc->g, 0, full);
    if (e == nullptr) {
        return false;
    }
    struct rf_tensor t = {0};
    bool replaced = false;
    if (golden_load(tc->g, e, &t) && t.count == count) {
        double rel = 0.0;
        double cs = 0.0;
        rel_and_cos(data, (const float *)t.data, count, &rel, &cs);
        tc->compared++;
        if (layer >= 0) {
            if (cs < tc->min_cos_layer) {
                tc->min_cos_layer = cs;
            }
            if (rel > tc->worst_rel_layer) {
                tc->worst_rel_layer = rel;
                tc->worst_layer = layer;
            }
        } else if (strcmp(name, "projected") == 0) {
            tc->cos_proj = cs;
            tc->rel_proj = rel;
        }
        if (tc->force && strcmp(name, "projected") != 0) {
            memcpy(data, t.data, count * sizeof(float));
            replaced = true;
        }
    }
    rf_tensor_free(&t);
    return replaced;
}

RF_TEST(muse_vision_matches_golden_and_cancels)
{
    const char *model_path = getenv("RIFOSH_MUSE");
    const char *mmproj_path = getenv("RIFOSH_MUSE_MMPROJ");
    const struct golden *g =
        require_golden_from("RIFOSH_MUSE_VISION_GOLDEN_DIR", "Muse Glimmer vision golden");
    if (g == nullptr) {
        return;
    }
    if (model_path == nullptr || mmproj_path == nullptr) {
        RF_SKIP("set RIFOSH_MUSE and RIFOSH_MUSE_MMPROJ");
    }
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU available");
    }

    struct vision_meta vm = {0};
    RF_REQUIRE(load_vision_meta(g->dir, &vm));

    uint8_t *img_bytes = nullptr;
    size_t img_len = 0;
    RF_REQUIRE(rf_read_file(vm.image_path, &img_bytes, &img_len));
    struct rf_image_rgb rgb = {0};
    char err[256] = "";
    RF_REQUIRE(rf_image_decode(img_bytes, img_len, &rgb, err, sizeof err));
    free(img_bytes);

    struct rf_muse_vision *vis = nullptr;
    if (!rf_muse_vision_load(mmproj_path, vm.image_max_tokens, &vis, err, sizeof err)) {
        rf_image_rgb_free(&rgb);
        rf_test_fail(__FILE__, __LINE__, "rf_muse_vision_load: %s", err);
        return;
    }

    /* 1. Verify stepped cancellation. */
    int calls = 0;
    float *c_embd = nullptr;
    uint32_t c_toks = 0;
    bool cancelled = false;
    RF_REQUIRE(rf_muse_vision_encode(vis, &rgb, cancel_after_two, &calls, nullptr, nullptr, &c_embd,
                                     &c_toks, &cancelled));
    RF_CHECK(cancelled);
    RF_CHECK(c_embd == nullptr);
    RF_CHECK_UINT_EQ(c_toks, 0U);
    RF_CHECK_INT_EQ(calls, 3);

    /* 2a. Teacher-forced vision encode against golden step 0. */
    struct vit_trace_ctx fctx = {.g = g, .force = true, .min_cos_layer = 2.0, .worst_layer = -1};
    float *tf_embd = nullptr;
    uint32_t tf_n = 0;
    cancelled = false;
    RF_REQUIRE(rf_muse_vision_encode(vis, &rgb, nullptr, nullptr, trace_vit, &fctx, &tf_embd, &tf_n,
                                     &cancelled));
    free(tf_embd);
    printf("  teacher-forced ViT (%zu tensors): worst layer %d rel=%.4g (min cos=%.6f), "
           "projected rel=%.4g (cos=%.6f)\n",
           fctx.compared, fctx.worst_layer, fctx.worst_rel_layer, fctx.min_cos_layer, fctx.rel_proj,
           fctx.cos_proj);
    RF_CHECK(fctx.min_cos_layer > 0.9999);
    RF_CHECK(fctx.cos_proj > 0.9999);

    /* 2b. Free-running vision encode against golden step 0. */
    struct vit_trace_ctx tctx = {.g = g, .force = false, .min_cos_layer = 2.0, .worst_layer = -1};
    float *embd = nullptr;
    uint32_t n_img = 0;
    cancelled = false;
    RF_REQUIRE(rf_muse_vision_encode(vis, &rgb, nullptr, nullptr, trace_vit, &tctx, &embd, &n_img,
                                     &cancelled));
    RF_REQUIRE(!cancelled && embd != nullptr && n_img > 0);
    printf("  free-running ViT (%ux%u -> %u tokens): worst layer %d rel=%.4g (min cos=%.6f), "
           "projected rel=%.4g (cos=%.6f)\n",
           rgb.width, rgb.height, n_img, tctx.worst_layer, tctx.worst_rel_layer, tctx.min_cos_layer,
           tctx.rel_proj, tctx.cos_proj);
    RF_CHECK(tctx.min_cos_layer > 0.99);
    RF_CHECK(tctx.cos_proj > 0.99);

    /* 3. Feed chunks into Muse Glimmer trunk and check greedy tokens + result_output KL! */
    struct rf_muse_model *m = nullptr;
    if (!rf_muse_load(model_path, &m, err, sizeof err)) {
        free(embd);
        rf_muse_vision_free(vis);
        rf_image_rgb_free(&rgb);
        rf_test_fail(__FILE__, __LINE__, "rf_muse_load: %s", err);
        return;
    }

    const struct rf_muse_forward_options fo = {.max_context = 2048, .rewind = true};
    struct rf_muse_forward *f = nullptr;
    RF_REQUIRE(rf_muse_forward_create(m, &fo, &f));

    float *logits = xcalloc((size_t)RF_MUSE_VOCAB, sizeof *logits);
    int32_t next = -1;
    bool ok = true;
    for (size_t ci = 0; ci < vm.n_chunks && ok; ci++) {
        const bool is_last = ci + 1 == vm.n_chunks;
        if (vm.chunks[ci].is_image) {
            RF_CHECK_UINT_EQ(vm.chunks[ci].n, n_img);
            ok = RF_CHECK(rf_muse_forward_embd(f, embd, n_img, is_last ? logits : nullptr,
                                               is_last ? &next : nullptr));
        } else {
            ok = RF_CHECK(rf_muse_forward_prompt(f, vm.chunks[ci].tokens, vm.chunks[ci].n,
                                                 is_last ? logits : nullptr,
                                                 is_last ? &next : nullptr));
        }
    }
    if (ok && RF_CHECK(vm.has_next[0])) {
        RF_CHECK_INT_EQ(next, vm.next[0]);

        const struct entry *e_out = golden_find(g, 1, "result_output");
        if (e_out != nullptr) {
            struct rf_tensor t = {0};
            if (RF_CHECK(golden_load(g, e_out, &t))) {
                const float *want = (const float *)t.data + t.count - RF_MUSE_VOCAB;
                const double kl = kl_divergence(want, logits, RF_MUSE_VOCAB);
                printf("  step 1 vision+trunk result_output KL(golden || ours): %.4g "
                       "(next=%d vs %d)\n",
                       kl, next, vm.next[0]);
                RF_CHECK(kl < 5e-2);
                rf_tensor_free(&t);
            }
        }

        int32_t cur = next;
        for (int s = 1; s < DECODE_STEPS && vm.has_next[s]; s++) {
            int32_t tok = -1;
            if (!RF_CHECK(rf_muse_forward_token(f, cur, nullptr, &tok))) {
                break;
            }
            RF_CHECK_INT_EQ(tok, vm.next[s]);
            cur = tok;
        }
    }

    free(logits);
    rf_muse_forward_free(f);
    rf_muse_free(m);
    free(embd);
    rf_muse_vision_free(vis);
    rf_image_rgb_free(&rgb);
}
