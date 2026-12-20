/*
 * Model and GPU tiers: Qwen4 35B-A3B's vision encoder (rf_qwen4_vision) and multimodal
 * prefill + 3D M-RoPE + QSA + PLE image token + MTP/DFlash2 drafting (rf_qwen4_forward_embd)
 * against llama.cpp CPU golden dumps (cpu-vision-exact and cpu-vision-resize).
 *
 * Needs RIFOSH_QWEN4_MMPROJ, RIFOSH_QWEN4_VISION_EXACT_DIR, RIFOSH_QWEN4_VISION_RESIZE_DIR,
 * RIFOSH_QWEN4 (and optionally RIFOSH_QWEN4_MTP / RIFOSH_QWEN4_DFLASH) and a GPU.
 * Labels: model, gpu.
 */

#include "golden.h"
#include "rf_file.h"
#include "rf_gpu.h"
#include "rf_image.h"
#include "rf_qwen4.h"
#include "rf_qwen4_forward.h"
#include "rf_qwen4_vision.h"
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
    uint32_t n_pos;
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
            char *end = nullptr;
            c->n = (uint32_t)strtoul(tab + 1, &end, 10);
            if (end != nullptr && *end == '\t') {
                c->n_pos = (uint32_t)strtoul(end + 1, nullptr, 10);
            }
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
        int nc = 0;
        char *p = line;
        while (nc < 8 && p != nullptr) {
            cols[nc++] = p;
            char *t = strchr(p, '\t');
            if (t != nullptr) {
                *t = '\0';
                p = t + 1;
            } else {
                p = nullptr;
            }
        }
        if (nc >= 7 && (int)strtol(cols[0], nullptr, 10) == want_step &&
            strcmp(cols[2], want_name) == 0) {
            (void)snprintf(out, out_size, "%s/%s", dir, cols[6]);
            found = true;
        }
        line = nl != nullptr ? nl + 1 : nullptr;
    }
    free(text);
    return found;
}

static double relative_rms(const float *a, const float *b, size_t n)
{
    double diff = 0.0;
    double norm = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = (double)a[i] - (double)b[i];
        diff += d * d;
        norm += (double)b[i] * (double)b[i];
    }
    return norm > 0.0 ? sqrt(diff / norm) : sqrt(diff);
}

static double cosine_similarity(const float *a, const float *b, size_t n)
{
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return na > 0.0 && nb > 0.0 ? dot / sqrt(na * nb) : 0.0;
}

struct vit_trace_ctx {
    const char *dir;
    bool force;
    double rel_patch;
    double rel_pos_emb;
    double worst_layer;
    double min_cos_layer;
    int worst_layer_idx;
    double rel_post_ln;
    double worst_proj;
    double cos_proj;
    uint32_t compared;
};

static bool on_vit_trace(void *ctx, const char *name, int layer, float *host, size_t count)
{
    struct vit_trace_ctx *t = ctx;
    char want_name[64];
    if (layer >= 0) {
        (void)snprintf(want_name, sizeof want_name, "%s-%d", name, layer);
    } else {
        (void)snprintf(want_name, sizeof want_name, "%s", name);
    }
    char path[512];
    if (!find_dump_tensor(t->dir, 0, want_name, path, sizeof path)) {
        rf_test_fail(__FILE__, __LINE__, "missing golden tensor %s in %s", want_name, t->dir);
        return false;
    }
    struct rf_tensor ref = {0};
    char err[128] = {0};
    if (!rf_tensor_load(path, &ref, err, sizeof err)) {
        rf_test_fail(__FILE__, __LINE__, "load %s: %s", path, err);
        return false;
    }
    RF_CHECK_UINT_EQ(ref.count, count);
    bool replaced = false;
    if (ref.count == count) {
        const float *r = ref.data;
        const double rel = relative_rms(host, r, count);
        const double cos = cosine_similarity(host, r, count);
        t->compared++;
        if (strcmp(name, "patch_bias") == 0) {
            t->rel_patch = rel;
        } else if (strcmp(name, "inp_pos_emb") == 0) {
            t->rel_pos_emb = rel;
        } else if (strcmp(name, "layer_out") == 0) {
            if (rel > t->worst_layer) {
                t->worst_layer = rel;
                t->worst_layer_idx = layer;
            }
            if (cos < t->min_cos_layer) {
                t->min_cos_layer = cos;
            }
        } else if (strcmp(name, "norm_b") == 0) {
            t->rel_post_ln = rel;
        } else if (strcmp(name, "projected_embd") == 0) {
            t->worst_proj = rel;
            t->cos_proj = cos;
        }
        if (t->force && strcmp(name, "projected_embd") != 0) {
            memcpy(host, r, count * sizeof *host);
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
    RF_CHECK_UINT_EQ(total, RF_QWEN4_VIT_LAYERS);
    return done < 2;
}

static struct rf_qwen4_model *shared_model(void)
{
    static struct rf_qwen4_model *m = nullptr;
    static bool tried = false;
    if (tried) {
        return m;
    }
    tried = true;
    const char *path = getenv("RIFOSH_QWEN4");
    if (path == nullptr || path[0] == '\0') {
        return nullptr;
    }
    char err[256] = {0};
    if (!rf_qwen4_load(path, &m, err, sizeof err)) {
        rf_test_fail(__FILE__, __LINE__, "rf_qwen4_load: %s", err);
        return nullptr;
    }
    const char *mtp = getenv("RIFOSH_QWEN4_MTP");
    if (mtp != nullptr && mtp[0] != '\0' && !rf_qwen4_load_drafter(m, mtp, err, sizeof err)) {
        rf_test_fail(__FILE__, __LINE__, "rf_qwen4_load_drafter(MTP): %s", err);
    }
    return m;
}

static void check_prep_matches(const char *dir, const struct rf_qwen4_vision *vis,
                               const struct rf_image_rgb *rgb)
{
    const struct rf_image_prep_params params = {
        .kind = RF_IMAGE_PREP_QWEN,
        .patch_size = RF_QWEN4_VIT_PATCH,
        .merge = RF_QWEN4_VIT_MERGE,
        .min_tokens = RF_QWEN4_VIT_MIN_TOKENS,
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

static bool find_dump_tensor_occ(const char *dir, int want_step, const char *want_name,
                                 const char *want_op, int occ, char *out, size_t out_size)
{
    char idx_path[512];
    (void)snprintf(idx_path, sizeof idx_path, "%s/index.tsv", dir);
    char *text = read_text_file(idx_path);
    if (text == nullptr) {
        return false;
    }
    bool found = false;
    int seen = 0;
    char *line = text;
    while (line != nullptr && *line != '\0') {
        char *nl = strchr(line, '\n');
        if (nl != nullptr) {
            *nl = '\0';
        }
        char *cols[8] = {nullptr};
        int nc = 0;
        char *p = line;
        while (nc < 8 && p != nullptr) {
            cols[nc++] = p;
            char *t = strchr(p, '\t');
            if (t != nullptr) {
                *t = '\0';
                p = t + 1;
            } else {
                p = nullptr;
            }
        }
        if (nc >= 7 && (int)strtol(cols[0], nullptr, 10) == want_step &&
            strcmp(cols[2], want_name) == 0 &&
            (want_op == nullptr || strcmp(cols[3], want_op) == 0)) {
            if (seen == occ) {
                (void)snprintf(out, out_size, "%s/%s", dir, cols[6]);
                found = true;
                break;
            }
            seen++;
        }
        line = nl != nullptr ? nl + 1 : nullptr;
    }
    free(text);
    return found;
}

struct llm_trace_ctx {
    const char *dir;
    int chunk;
    double worst_ple;
    double worst_q;
    double worst_k;
    uint32_t checked;
};

static bool match_mrope_trace(const char *name, int layer, int nth, const char **want,
                              const char **op, int *slot)
{
    if (strcmp(name, "ple_embd") == 0) {
        *want = "ple_embd";
        *op = nullptr;
        *slot = 0;
        return true;
    }
    if (layer == 2 && strcmp(name, "l_last") == 0) {
        *want = "l_last-2";
        *op = nullptr;
        *slot = 1;
        return true;
    }
    if (layer == 3 && strcmp(name, "Qcur") == 0 && nth == 0) {
        *want = "Qcur-3";
        *op = "ROPE";
        *slot = 2;
        return true;
    }
    if (layer == 3 && strcmp(name, "Kcur") == 0 && nth == 1) {
        *want = "Kcur-3";
        *op = "ROPE";
        *slot = 3;
        return true;
    }
    return false;
}

static void on_llm_mrope_trace(void *ctx, const char *name, int layer, int nth, void *data,
                               size_t count)
{
    struct llm_trace_ctx *t = ctx;
    const char *want = nullptr;
    const char *op = nullptr;
    int slot = -1;
    if (!match_mrope_trace(name, layer, nth, &want, &op, &slot)) {
        return;
    }
    char path[512];
    if (!find_dump_tensor_occ(t->dir, 1, want, op, t->chunk, path, sizeof path)) {
        return;
    }
    struct rf_tensor ref = {0};
    char err[128] = {0};
    if (!rf_tensor_load(path, &ref, err, sizeof err) || ref.count != count) {
        rf_tensor_free(&ref);
        return;
    }
    if (slot == 1) {
        (void)RF_HIP_CHECK(hipMemcpy(data, ref.data, count * sizeof(float), hipMemcpyHostToDevice));
        rf_tensor_free(&ref);
        return;
    }
    float *host = malloc(count * sizeof *host);
    if (host != nullptr &&
        RF_HIP_CHECK(hipMemcpy(host, data, count * sizeof *host, hipMemcpyDeviceToHost))) {
        const double rel = relative_rms(host, ref.data, count);
        t->checked++;
        double *worst = &t->worst_k;
        if (slot == 0) {
            worst = &t->worst_ple;
        } else if (slot == 2) {
            worst = &t->worst_q;
        }
        if (rel > *worst) {
            *worst = rel;
        }
    }
    free(host);
    rf_tensor_free(&ref);
}

/* Verifies exact PLE image-token lookup (248056) and 3D interleaved M-RoPE on chunk 1 +
 * post-image rope_pos on chunk 2 against llama.cpp's golden dump (teacher-forced at l_last-2). */
static void check_multimodal_mrope_ple(const char *label, const char *dir,
                                       const struct rf_qwen4_model *m,
                                       const struct vision_meta *meta, uint32_t grid_w,
                                       uint32_t grid_h)
{
    char proj_path[512];
    if (!find_dump_tensor(dir, 0, "projected_embd", proj_path, sizeof proj_path)) {
        return;
    }
    struct rf_tensor pref = {0};
    char err[128] = {0};
    RF_REQUIRE(RF_CHECK(rf_tensor_load(proj_path, &pref, err, sizeof err)));
    struct llm_trace_ctx ltc = {.dir = dir};
    const struct rf_qwen4_forward_options fo = {
        .max_context = 512, .llama_rounding = true, .trace = on_llm_mrope_trace, .trace_ctx = &ltc};
    struct rf_qwen4_forward *f = nullptr;
    RF_REQUIRE(RF_CHECK(rf_qwen4_forward_create(m, &fo, &f)));
    for (size_t i = 0; i < meta->n_chunks; i++) {
        ltc.chunk = (int)i;
        if (meta->chunks[i].is_image) {
            RF_CHECK(rf_qwen4_forward_embd(f, pref.data, grid_w, grid_h, nullptr, nullptr));
        } else {
            RF_CHECK(rf_qwen4_forward_prefill(f, meta->chunks[i].tokens, meta->chunks[i].n, nullptr,
                                              nullptr));
        }
    }
    printf("  %s LLM M-RoPE/PLE (forced l_last-2): ple_embd %.3g, Qcur-3 %.3g, Kcur-3 %.3g\n",
           label, ltc.worst_ple, ltc.worst_q, ltc.worst_k);
    RF_CHECK_UINT_EQ(ltc.checked, (uint32_t)(meta->n_chunks * 3));
    RF_CHECK(ltc.worst_ple == 0.0);
    /* l_last-2 is forced; hc_gate-3 (BF16, ~5e-5) is not, so Qcur-3 / Kcur-3 stay ~1e-6..2e-4. */
    RF_CHECK(ltc.worst_q < 5e-4);
    RF_CHECK(ltc.worst_k < 5e-4);
    rf_qwen4_forward_free(f);
    rf_tensor_free(&pref);
}

static void check_multimodal_llm(const char *label, const char *dir, const struct vision_meta *meta,
                                 const float *embd, uint32_t grid_w, uint32_t grid_h)
{
    const struct rf_qwen4_model *m = shared_model();
    if (m == nullptr) {
        return;
    }
    check_multimodal_mrope_ple(label, dir, m, meta, grid_w, grid_h);
    const bool has_mtp = m->mtp != nullptr;
    const struct rf_qwen4_forward_options fo = {.max_context = 512,
                                                .llama_rounding = false,
                                                .drafter = has_mtp,
                                                .rewind = has_mtp,
                                                .snapshot = true};
    struct rf_qwen4_forward *f = nullptr;
    RF_REQUIRE(RF_CHECK(rf_qwen4_forward_create(m, &fo, &f)));
    static float logits[RF_QWEN4_VOCAB];
    memset(logits, 0, sizeof logits);

    int32_t got[DECODE_STEPS] = {-1, -1, -1};
    for (size_t i = 0; i < meta->n_chunks; i++) {
        const bool last = i + 1 == meta->n_chunks;
        if (meta->chunks[i].is_image) {
            RF_CHECK(rf_qwen4_forward_embd(f, embd, grid_w, grid_h, last ? logits : nullptr,
                                           last ? &got[0] : nullptr));
        } else {
            RF_CHECK(rf_qwen4_forward_prefill(f, meta->chunks[i].tokens, meta->chunks[i].n,
                                              last ? logits : nullptr, last ? &got[0] : nullptr));
        }
    }

    char lo_path[512];
    if (find_dump_tensor(dir, 1, "result_output", lo_path, sizeof lo_path)) {
        struct rf_tensor ref = {0};
        char err[128] = {0};
        if (RF_CHECK(rf_tensor_load(lo_path, &ref, err, sizeof err)) &&
            ref.count >= RF_QWEN4_VOCAB) {
            const float *want_logits = (const float *)ref.data + (ref.count - RF_QWEN4_VOCAB);
            const double kl = kl_divergence(want_logits, logits, RF_QWEN4_VOCAB);
            printf("  %s LLM prefill: KL %.3g, next %d (want %d)\n", label, kl, got[0],
                   meta->next[0]);
            /* Qwen4 35B-A3B's 256-expert MoE + 4-stream HC amplifies rounding noise across 40
             * layers (llama.cpp's own GPU vs CPU dump has KL ~0.24 on this prompt). Exact op
             * equivalence is enforced above via ple_embd / Qcur-3 / Kcur-3; here we verify the
             * end-to-end distribution stays close and reproduces llama.cpp's greedy tokens. */
            RF_CHECK(kl < 0.5);
        }
        rf_tensor_free(&ref);
    }

    /* Save a snapshot right after multimodal prefill, decode 3 tokens, then verify restore + MTP.
     */
    RF_CHECK(rf_qwen4_forward_save(f, 0));
    for (int s = 1; s < DECODE_STEPS; s++) {
        RF_CHECK(rf_qwen4_forward_batch(f, &got[s - 1], 1, nullptr, &got[s]));
    }
    for (int s = 0; s < DECODE_STEPS; s++) {
        if (meta->has_next[s]) {
            RF_CHECK_INT_EQ(got[s], meta->next[s]);
        }
    }

    /* Snapshot restore must preserve decoupled rope_pos and reproduce decode token 2 identically.
     */
    RF_CHECK(rf_qwen4_forward_restore(f, 0));
    if (has_mtp) {
        int32_t drafts[RF_QWEN4_DRAFT_MAX] = {0};
        uint32_t made = 0;
        RF_CHECK(rf_qwen4_forward_draft(f, got[0], 3, 0.0f, drafts, &made));
        RF_CHECK(made > 0);
    }
    int32_t replayed = -1;
    RF_CHECK(rf_qwen4_forward_batch(f, &got[0], 1, nullptr, &replayed));
    RF_CHECK_INT_EQ(replayed, got[1]);
    rf_qwen4_forward_free(f);
}

static void check_vision_dump(const char *label, const char *env_var)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    const char *mmproj = getenv("RIFOSH_QWEN4_MMPROJ");
    const char *dir = getenv(env_var);
    if (mmproj == nullptr || mmproj[0] == '\0' || dir == nullptr || dir[0] == '\0') {
        RF_SKIP("set RIFOSH_QWEN4_MMPROJ and Qwen4 vision golden dir");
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
    struct rf_qwen4_vision *vis = nullptr;
    RF_REQUIRE(
        RF_CHECK(rf_qwen4_vision_load(mmproj, meta.image_max_tokens, &vis, err, sizeof err)));
    check_prep_matches(dir, vis, &rgb);

    float *cancel_embd = nullptr;
    uint32_t cancel_n = 0;
    uint32_t cancel_gw = 0;
    uint32_t cancel_gh = 0;
    bool cancelled = false;
    uint32_t seen_layers = 0;
    RF_CHECK(rf_qwen4_vision_encode(vis, &rgb, cancel_at_two, &seen_layers, nullptr, nullptr,
                                    &cancel_embd, &cancel_n, &cancel_gw, &cancel_gh, &cancelled));
    RF_CHECK(cancelled);
    RF_CHECK(cancel_embd == nullptr);
    RF_CHECK_UINT_EQ(cancel_n, 0);
    RF_CHECK_UINT_EQ(seen_layers, 2);

    /* Teacher-forced ViT */
    struct vit_trace_ctx fctx = {
        .dir = dir, .force = true, .min_cos_layer = 1.0, .worst_layer_idx = -1};
    float *forced_embd = nullptr;
    uint32_t forced_n = 0;
    cancelled = false;
    RF_REQUIRE(
        RF_CHECK(rf_qwen4_vision_encode(vis, &rgb, nullptr, nullptr, on_vit_trace, &fctx,
                                        &forced_embd, &forced_n, nullptr, nullptr, &cancelled)));
    free(forced_embd);
    RF_CHECK(!cancelled);
    RF_CHECK_UINT_EQ(fctx.compared, RF_QWEN4_VIT_LAYERS + 4);
    printf("  %s ViT (teacher-forced): patch %.3g, pos %.3g, worst layer_out-%d %.3g (min cos "
           "%.6f), post_ln %.3g, projected %.3g (cos %.6f)\n",
           label, fctx.rel_patch, fctx.rel_pos_emb, fctx.worst_layer_idx, fctx.worst_layer,
           fctx.min_cos_layer, fctx.rel_post_ln, fctx.worst_proj, fctx.cos_proj);
    RF_CHECK(fctx.rel_patch < 5e-3);
    RF_CHECK(fctx.rel_pos_emb < 1e-5);
    RF_CHECK(fctx.rel_post_ln < 1e-5);
    RF_CHECK(fctx.worst_layer < 5e-3);
    RF_CHECK(fctx.min_cos_layer > 0.99999);
    RF_CHECK(fctx.worst_proj < 5e-3);
    RF_CHECK(fctx.cos_proj > 0.99999);

    /* Free-running ViT */
    struct vit_trace_ctx tctx = {.dir = dir, .min_cos_layer = 1.0, .worst_layer_idx = -1};
    float *embd = nullptr;
    uint32_t n_tokens = 0;
    uint32_t grid_w = 0;
    uint32_t grid_h = 0;
    cancelled = false;
    RF_REQUIRE(RF_CHECK(rf_qwen4_vision_encode(vis, &rgb, nullptr, nullptr, on_vit_trace, &tctx,
                                               &embd, &n_tokens, &grid_w, &grid_h, &cancelled)));
    RF_CHECK(!cancelled);
    RF_CHECK_UINT_EQ(tctx.compared, RF_QWEN4_VIT_LAYERS + 4);
    RF_CHECK_UINT_EQ(n_tokens, grid_w * grid_h);
    printf("  %s ViT (free-running):   patch %.3g, pos %.3g, worst layer_out-%d %.3g (min cos "
           "%.6f), post_ln %.3g, projected %.3g (cos %.6f)\n",
           label, tctx.rel_patch, tctx.rel_pos_emb, tctx.worst_layer_idx, tctx.worst_layer,
           tctx.min_cos_layer, tctx.rel_post_ln, tctx.worst_proj, tctx.cos_proj);
    RF_CHECK(tctx.rel_patch < 5e-3);
    RF_CHECK(tctx.rel_pos_emb < 5e-3);
    RF_CHECK(tctx.min_cos_layer > 0.999);
    RF_CHECK(tctx.cos_proj > 0.999);

    for (size_t i = 0; i < meta.n_chunks; i++) {
        if (meta.chunks[i].is_image) {
            RF_CHECK_UINT_EQ(n_tokens, meta.chunks[i].n);
            const uint32_t n_pos = grid_w > grid_h ? grid_w : grid_h;
            RF_CHECK_UINT_EQ(n_pos, meta.chunks[i].n_pos);
        }
    }

    check_multimodal_llm(label, dir, &meta, embd, grid_w, grid_h);

    free(embd);
    rf_qwen4_vision_free(vis);
    rf_image_rgb_free(&rgb);
}

RF_TEST(qwen4_vision_matches_exact_golden)
{
    check_vision_dump("exact", "RIFOSH_QWEN4_VISION_EXACT_DIR");
}

RF_TEST(qwen4_vision_matches_resize_golden)
{
    check_vision_dump("resize", "RIFOSH_QWEN4_VISION_RESIZE_DIR");
}
