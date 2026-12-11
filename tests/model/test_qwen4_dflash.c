/*
 * Model and GPU tiers: Qwen4's DFlash2 drafter (rf_qwen4_dflash.h) against a golden dump of
 * llama.cpp master's CPU backend running it (tools/golden.sh --dflash2). The dump is of rounds:
 * the model's tokens injected into the drafter (even steps), then a block of the model's next
 * token and masks (odd steps), with the drafts of llama.cpp's greedy walk.
 *
 * The model runs the dump's tokens and the drafter drafts after each round's. Every traced
 * tensor of the drafter is compared with llama.cpp's of the same name and layer.
 *
 * Teacher-forced (each replaced by llama.cpp's as it goes, the model's features first) with
 * llama.cpp's input rounding: every tensor of the drafter within 1e-3, its drafts llama.cpp's,
 * and llama.cpp's own lattice, walked by rf_qwen4_dflash_walk with our gates, gives its drafts
 * and their probabilities.
 *
 * Free-running, with the rounding and in f32 as rifosh runs by default, the prompt in batches
 * and as one prefill pass. The model itself is then some way from llama.cpp's (FEATURES_BOUND:
 * its experts' picks differ where two are close, notes/2026-12-05-qwen4.md), so the drafter's
 * tensors are held to that distance, and its drafts to llama.cpp's where llama.cpp's walk was
 * sure of them: a block's drafts up to the first it gave less than DECISIVE.
 *
 * The file (rf_qwen4_dflash_load): its tensors on the device but the selector's two tables,
 * which stay in the mapping; a second drafter and files that are no DFlash2 drafter refused,
 * the model left as it was.
 *
 * Needs RIFOSH_QWEN4, RIFOSH_QWEN4_DFLASH, RIFOSH_QWEN4_DFLASH_GOLDEN_DIR and a GPU. Labels:
 * model, gpu. RIFOSH_TRACE_VERBOSE=1 prints every comparison.
 */

#include "golden.h"
#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_qwen4.h"
#include "rf_qwen4_dflash.h"
#include "rf_qwen4_dflash_walk.h"
#include "rf_qwen4_forward.h"
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    MAX_NAMES = 32,
    AFTER = RF_QWEN4_DFLASH_BLOCK - 1, /* a block's positions after its first */
    TOP_K = RF_QWEN4_DFLASH_TOP_K,
    RANK = RF_QWEN4_DFLASH_RANK,
};

/* How far the model's free-running features may be from llama.cpp's (measured: up to 0.14),
 * and with them what the drafter makes of them. */
#define FEATURES_BOUND 0.25
/* llama.cpp's probability for a draft from which a free-running run must draft it too. */
#define DECISIVE 0.6f

struct name_stats {
    char name[40];
    size_t compared;
    size_t missing;
    double worst;
    char where[64];
};

struct run {
    const struct golden *g;
    bool force;
    int round;    /* the dump's steps 2 round (the injection) and 2 round + 1 (the block) */
    size_t token; /* the pass's first token in the injection's step */
    float *host;
    float gate[AFTER * RANK]; /* the last block's selector gates */
    struct name_stats names[MAX_NAMES];
    size_t n_names;
};

static struct name_stats *stats_for(struct run *r, const char *name)
{
    for (size_t i = 0; i < r->n_names; i++) {
        if (strcmp(r->names[i].name, name) == 0) {
            return &r->names[i];
        }
    }
    if (r->n_names == MAX_NAMES) {
        return nullptr;
    }
    struct name_stats *s = &r->names[r->n_names++];
    *s = (struct name_stats){0};
    (void)snprintf(s->name, sizeof s->name, "%s", name);
    return s;
}

/* Whether the drafter traces the name in a pass of the model (the injection's step). */
static bool injected(const char *name)
{
    return strcmp(name, "features") == 0 || strcmp(name, "inp_g_embeddings") == 0 ||
           strcmp(name, "Kcur_injected") == 0 || strcmp(name, "Vcur_injected") == 0;
}

/* count values at data (device) against the golden tensor's from column `first` on. */
static void compare_values(struct run *r, struct name_stats *s, const struct rf_tensor *t,
                           size_t first, int layer, void *data, size_t count)
{
    const int step = 2 * r->round + (injected(s->name) ? 0 : 1);
    const size_t columns = r->g->input_tokens[step];
    const size_t per_token = columns > 0 ? t->count / columns : 0;
    if (per_token == 0 || t->count % columns != 0 || count % per_token != 0 ||
        first + count / per_token > columns) {
        rf_test_fail(__FILE__, __LINE__, "%s: golden has %zu values for %zu tokens, ours %zu",
                     s->name, t->count, columns, count);
        return;
    }
    const float *want = (const float *)t->data + first * per_token;
    if (!RF_HIP_CHECK(hipMemcpy(r->host, data, count * sizeof(float), hipMemcpyDeviceToHost))) {
        return;
    }
    s->compared++;
    if (r->force) {
        (void)RF_HIP_CHECK(hipMemcpy(data, want, count * sizeof(float), hipMemcpyHostToDevice));
    }
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < count; i++) {
        const double d = (double)r->host[i] - (double)want[i];
        err2 += d * d;
        ref2 += (double)want[i] * (double)want[i];
    }
    const double rel = sqrt(err2 / (ref2 > 0.0 ? ref2 : 1.0));
    if (!(rel <= s->worst)) {
        s->worst = rel;
        (void)snprintf(s->where, sizeof s->where, "round %d layer %d", r->round, layer);
    }
    if (getenv("RIFOSH_TRACE_VERBOSE") != nullptr) {
        printf("    round %d %-20s layer %2d  rel err %.3g\n", r->round, s->name, layer, rel);
    }
}

static void compare(void *ctx, const char *name, int layer, int nth, void *data, size_t count)
{
    (void)nth;
    struct run *r = ctx;
    static const char prefix[] = "dflash_";
    if (strncmp(name, prefix, sizeof prefix - 1) != 0) {
        return; /* the model's own */
    }
    name += sizeof prefix - 1;
    if (strcmp(name, "selector_gate") == 0) { /* llama.cpp gave it no name: kept for the walk */
        if (RF_CHECK(count <= sizeof r->gate / sizeof r->gate[0])) {
            (void)RF_HIP_CHECK(
                hipMemcpy(r->gate, data, count * sizeof(float), hipMemcpyDeviceToHost));
        }
        return;
    }
    struct name_stats *s = stats_for(r, name);
    if (s == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "too many trace names (%s)", name);
        return;
    }
    const bool inject = injected(name);
    const int step = 2 * r->round + (inject ? 0 : 1);
    char full[64];
    if (layer >= 0) {
        (void)snprintf(full, sizeof full, "%s-%d", name, layer);
    } else {
        (void)snprintf(full, sizeof full, "%s", name);
    }
    const struct entry *e = golden_find(r->g, step, full);
    struct rf_tensor t = {0};
    if (e == nullptr) {
        s->missing++;
        return;
    }
    if (!golden_load(r->g, e, &t)) {
        return;
    }
    /* the block's logits are of the positions after its first */
    size_t first = strcmp(name, "result_output") == 0 ? 1 : 0;
    if (inject) {
        first = r->token;
    }
    compare_values(r, s, &t, first, layer, data, count);
    if (strcmp(name, "Vcur_injected") == 0 && layer == RF_QWEN4_DFLASH_LAYERS - 1) {
        r->token += count / RF_QWEN4_DFLASH_KV; /* the pass's last trace */
    }
    rf_tensor_free(&t);
}

static void print_stats(const char *title, const struct run *r)
{
    printf("  %s\n", title);
    for (size_t i = 0; i < r->n_names; i++) {
        const struct name_stats *s = &r->names[i];
        printf("    %-20s %4zu compared %3zu missing  worst rel err %.3g  (%s)\n", s->name,
               s->compared, s->missing, s->worst, s->where);
    }
}

/* The model with its DFlash2 drafter, loaded once. */
static struct rf_qwen4_model *model(void)
{
    static struct rf_qwen4_model *m = nullptr;
    if (m != nullptr) {
        return m;
    }
    const char *path = getenv("RIFOSH_QWEN4");
    const char *drafter = getenv("RIFOSH_QWEN4_DFLASH");
    if (path == nullptr || *path == '\0') {
        RF_SKIP("RIFOSH_QWEN4 is not set (Qwen4-35B-A3B-Q4_K_M.gguf)");
    }
    if (drafter == nullptr || *drafter == '\0') {
        RF_SKIP("RIFOSH_QWEN4_DFLASH is not set (Qwen4-35B-A3B-DFlash2-BF16.gguf)");
    }
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    char error[256];
    if (!rf_qwen4_load(path, &m, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
        return nullptr;
    }
    if (!rf_qwen4_load_drafter(m, drafter, error, sizeof error) ||
        !RF_CHECK(m->dflash != nullptr)) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
        rf_qwen4_free(m);
        m = nullptr;
    }
    return m;
}

static const struct golden *golden(void)
{
    return require_golden_from("RIFOSH_QWEN4_DFLASH_GOLDEN_DIR",
                               "tools/golden.sh with llama.cpp master, Qwen4 and --dflash2");
}

/*
 * llama.cpp's lattice of the block at `step`, walked by rf_qwen4_dflash_walk: its candidates
 * in its order, their logits from its own, and our gates (r->gate, of the block just run).
 * The picks and their probabilities must be its own.
 */
static void walk_llama_lattice(const struct rf_qwen4_model *m, const struct run *r, int step)
{
    const struct golden *g = r->g;
    struct rf_tensor lattice = {0};
    struct rf_tensor logits = {0};
    const struct entry *le = golden_find(g, step, "lattice");
    const struct entry *oe = golden_find(g, step, "result_output");
    if (!RF_CHECK(le != nullptr && oe != nullptr) || !golden_load(g, le, &lattice)) {
        return;
    }
    if (!golden_load(g, oe, &logits)) {
        rf_tensor_free(&lattice);
        return;
    }
    int32_t ids[AFTER * TOP_K];
    float unary[AFTER * TOP_K];
    if (RF_CHECK(lattice.count == (size_t)RF_QWEN4_HIDDEN * RF_QWEN4_DFLASH_BLOCK &&
                 logits.count == (size_t)RF_QWEN4_VOCAB * RF_QWEN4_DFLASH_BLOCK)) {
        bool ok = true;
        for (size_t i = 0; i < AFTER; i++) {
            const float *row = (const float *)lattice.data + (i + 1) * RF_QWEN4_HIDDEN;
            for (size_t k = 0; k < TOP_K; k++) {
                const int32_t id = (int32_t)row[k];
                ok = ok && id >= 0 && id < RF_QWEN4_VOCAB;
                ids[i * TOP_K + k] = id;
                unary[i * TOP_K + k] =
                    ok ? ((const float *)logits.data)[(i + 1) * RF_QWEN4_VOCAB + (size_t)id] : 0.0f;
            }
        }
        const struct rf_qwen4_dflash *d = m->dflash;
        const struct rf_qwen4_dflash_tables tables = {.prev = d->sel_prev,
                                                      .next = d->sel_next,
                                                      .type = d->sel_type,
                                                      .rank = RANK,
                                                      .top_k = TOP_K,
                                                      .vocab = RF_QWEN4_VOCAB};
        int32_t drafts[AFTER] = {0};
        float p[AFTER] = {0};
        const uint32_t made = ok ? rf_qwen4_dflash_walk(&tables, g->tokens[step][0], ids, unary,
                                                        r->gate, AFTER, 0.0f, drafts, p)
                                 : 0;
        RF_CHECK_UINT_EQ(made, AFTER);
        for (uint32_t i = 0; i < made; i++) {
            RF_CHECK_INT_EQ(drafts[i], g->drafts[step][i]);
            RF_CHECK_NEAR(p[i], g->draft_p[step][i], 2e-3, 0.0);
        }
    }
    rf_tensor_free(&logits);
    rf_tensor_free(&lattice);
}

struct how {
    bool rounding;
    bool traced;
    bool forced;  /* the drafter runs on llama.cpp's features: every draft must be its */
    bool prefill; /* the prompt as one prefill pass, not in batches */
};

/* The model's tokens of the injection's step, in batches or as a prefill pass. */
static bool feed(struct rf_qwen4_forward *f, const int32_t *tokens, size_t n, bool prefill)
{
    if (prefill) {
        return rf_qwen4_forward_prompt(f, tokens, n, nullptr, nullptr);
    }
    for (size_t at = 0; at < n; at += RF_QWEN4_BATCH_MAX) {
        const size_t left = n - at;
        const uint32_t k = left < RF_QWEN4_BATCH_MAX ? (uint32_t)left : RF_QWEN4_BATCH_MAX;
        if (!rf_qwen4_forward_batch(f, tokens + at, k, nullptr, nullptr)) {
            return false;
        }
    }
    return true;
}

/* The dump's rounds: each block's drafts must be llama.cpp's. */
static void run_rounds(const struct rf_qwen4_model *m, struct run *r, struct how how)
{
    const struct golden *g = r->g;
    const struct rf_qwen4_forward_options o = {.max_context = 64,
                                               .llama_rounding = how.rounding,
                                               .trace = how.traced ? compare : nullptr,
                                               .trace_ctx = r,
                                               .drafter = true};
    struct rf_qwen4_forward *f = nullptr;
    if (!RF_CHECK(g->steps % 2 == 0) || !RF_CHECK(rf_qwen4_forward_create(m, &o, &f))) {
        return;
    }
    for (int round = 0; 2 * round < g->steps; round++) {
        const int block = 2 * round + 1;
        r->round = round;
        r->token = 0;
        int32_t drafts[RF_QWEN4_DRAFT_MAX] = {0};
        uint32_t made = 0;
        if (!RF_CHECK(feed(f, g->tokens[block - 1], g->input_tokens[block - 1], how.prefill)) ||
            !RF_CHECK(rf_qwen4_forward_draft(f, g->tokens[block][0], AFTER, 0.0f, drafts, &made))) {
            break;
        }
        RF_CHECK_UINT_EQ(made, AFTER);
        RF_CHECK_UINT_EQ(g->n_drafts[block], AFTER);
        for (uint32_t i = 0; i < made; i++) {
            if (!how.forced && g->draft_p[block][i] < DECISIVE) {
                break; /* a close call, and what follows it depends on it */
            }
            if (!RF_CHECK(drafts[i] == g->drafts[block][i])) {
                printf("    round %d draft %u: %d, llama.cpp %d\n", round, i, drafts[i],
                       g->drafts[block][i]);
            }
        }
        if (how.forced) {
            walk_llama_lattice(m, r, block);
        }
    }
    rf_qwen4_forward_free(f);
}

/* A traced run, its comparisons printed; every name compared and none over `bound` (the
 * model's features, which are not the drafter's doing, none over FEATURES_BOUND). */
static void against_llama_cpp(const char *title, bool force, bool rounding, double bound)
{
    const struct rf_qwen4_model *m = model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    struct run *r = calloc(1, sizeof *r);
    if (r == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        return;
    }
    r->g = g;
    r->force = force;
    r->host = malloc((size_t)RF_QWEN4_BATCH_MAX * RF_QWEN4_VOCAB * sizeof *r->host);
    if (r->host != nullptr) {
        run_rounds(m, r, (struct how){.rounding = rounding, .traced = true, .forced = force});
        print_stats(title, r);
        RF_CHECK(r->n_names > 0);
        for (size_t i = 0; i < r->n_names; i++) {
            const struct name_stats *s = &r->names[i];
            RF_CHECK(s->compared > 0 && s->missing == 0);
            const bool features = strcmp(s->name, "features") == 0;
            if (!RF_CHECK(s->worst < (features ? FEATURES_BOUND : bound))) {
                printf("    %s: %.3g\n", s->name, s->worst);
            }
        }
    }
    free(r->host);
    free(r);
}

RF_TEST(teacher_forced_drafter_matches_llama_cpp)
{
    against_llama_cpp("teacher-forced, llama.cpp's rounding:", true, true, 1e-3);
}

RF_TEST(free_running_drafter_stays_close_to_llama_cpp)
{
    against_llama_cpp("free-running, llama.cpp's rounding:", false, true, FEATURES_BOUND);
    against_llama_cpp("free-running, f32:", false, false, FEATURES_BOUND);
}

RF_TEST(a_prefilled_prompt_gives_llama_cpp_sure_drafts)
{
    const struct rf_qwen4_model *m = model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    struct run r = {.g = g};
    run_rounds(m, &r, (struct how){.prefill = true});
}

/* Whether the device bytes at `at` are the tensor's (its first and last 64). */
static bool same_bytes(const void *at, const struct rf_gguf_tensor *t)
{
    enum {
        N = 64
    };
    const uint8_t *device = at;
    uint8_t got[2 * N];
    const size_t n = t->size < N ? t->size : N;
    return device != nullptr && RF_HIP_CHECK(hipMemcpy(got, device, n, hipMemcpyDeviceToHost)) &&
           RF_HIP_CHECK(hipMemcpy(got + N, device + t->size - n, n, hipMemcpyDeviceToHost)) &&
           memcmp(got, t->data, n) == 0 && memcmp(got + N, t->data + t->size - n, n) == 0;
}

RF_TEST(the_device_copy_holds_the_drafter_but_the_selectors_tables)
{
    const struct rf_qwen4_model *m = model();
    if (m == nullptr) {
        return;
    }
    const struct rf_qwen4_dflash *d = m->dflash;
    const struct rf_gguf *g = &d->gguf;
    const struct rf_gguf_tensor *prev = rf_gguf_find_tensor(g, "selector_predecessor.weight");
    const struct rf_gguf_tensor *next = rf_gguf_find_tensor(g, "selector_successor.weight");
    RF_CHECK(prev != nullptr && next != nullptr);
    if (prev == nullptr || next == nullptr) {
        return;
    }
    RF_CHECK(d->sel_prev == prev->data && d->sel_next == next->data);
    RF_CHECK(d->sel_type == prev->type && d->sel_type == next->type);
    RF_CHECK_UINT_EQ(d->device_size,
                     g->file_size - (size_t)(g->data - g->file) - prev->size - next->size);
    const struct {
        const char *name;
        const void *data;
    } tensors[] = {
        {"fc.weight", d->fc.data},
        {"enc.output_norm.weight", d->enc_norm},
        {"output_norm.weight", d->out_norm},
        {"selector_hidden.weight", d->sel_hidden.data},
        {"blk.0.attn_norm.weight", d->layers[0].attn_norm},
        {"blk.0.attn_q.weight", d->layers[0].q.data},
        {"blk.0.attn_k.weight", d->layers[0].k.data},
        {"blk.1.attn_v.weight", d->layers[1].v.data},
        {"blk.1.attn_output.weight", d->layers[1].o.data},
        {"blk.1.attn_q_norm.weight", d->layers[1].q_norm},
        {"blk.2.attn_k_norm.weight", d->layers[2].k_norm},
        {"blk.2.attn_conv_proj.weight", d->layers[2].attn_conv.data},
        {"blk.2.attn_conv_base", d->layers[2].attn_conv_base},
        {"blk.3.ffn_norm.weight", d->layers[3].ffn_norm},
        {"blk.3.ffn_gate.weight", d->layers[3].gate.data},
        {"blk.3.ffn_up.weight", d->layers[3].up.data},
        {"blk.4.ffn_down.weight", d->layers[4].down.data},
        {"blk.4.ffn_conv_proj.weight", d->layers[4].ffn_conv.data},
        {"blk.4.ffn_conv_base", d->layers[4].ffn_conv_base},
    };
    for (size_t i = 0; i < sizeof tensors / sizeof tensors[0]; i++) {
        const struct rf_gguf_tensor *t = rf_gguf_find_tensor(g, tensors[i].name);
        RF_REQUIRE(t != nullptr);
        if (!RF_CHECK(same_bytes(tensors[i].data, t))) {
            printf("  %s differs\n", tensors[i].name);
        }
    }
    static const uint32_t targets[RF_QWEN4_DFLASH_TARGETS] = {20, 24, 28, 32, 36};
    RF_CHECK_MEM_EQ(d->targets, targets, sizeof targets);
    RF_CHECK_INT_EQ(d->mask_token, 248077);
    RF_CHECK(d->rms_eps == 1e-6f && d->rope_base == 1e7f);
    RF_CHECK(d->fc.k == RF_QWEN4_DFLASH_FEATURES && d->fc.rows == RF_QWEN4_HIDDEN);
    RF_CHECK(d->sel_hidden.k == RF_QWEN4_HIDDEN && d->sel_hidden.rows == RF_QWEN4_DFLASH_RANK);
    RF_CHECK(d->layers[4].k.rows == RF_QWEN4_DFLASH_KV &&
             d->layers[4].down.k == RF_QWEN4_DFLASH_FF &&
             d->layers[4].attn_conv.rows == RF_QWEN4_DFLASH_COEF);
}

/* The last test: it takes the drafter away and loads it again. */
RF_TEST(a_second_drafter_and_files_that_are_no_dflash2_are_refused)
{
    struct rf_qwen4_model *m = model();
    if (m == nullptr) {
        return;
    }
    const char *own = getenv("RIFOSH_QWEN4_DFLASH");
    const char *mtp = getenv("RIFOSH_QWEN4_MTP"); /* the other drafter, if it is here */
    const bool have_mtp = mtp != nullptr && *mtp != '\0';
    const struct rf_qwen4_dflash *loaded = m->dflash;
    char error[256] = "";
    RF_CHECK(!rf_qwen4_load_drafter(m, own, error, sizeof error));
    RF_CHECK(strstr(error, "loaded already") != nullptr);
    if (have_mtp) {
        error[0] = '\0';
        RF_CHECK(!rf_qwen4_load_drafter(m, mtp, error, sizeof error));
        RF_CHECK(strstr(error, "loaded already") != nullptr);
    }
    RF_CHECK(m->dflash == loaded && m->mtp == nullptr);

    /* with no drafter loaded: the model's own file and the MTP head's are no DFlash2 drafter,
     * and a file that is not there is none */
    rf_qwen4_dflash_free(m);
    RF_CHECK(m->dflash == nullptr);
    const char *others[] = {getenv("RIFOSH_QWEN4"), have_mtp ? mtp : nullptr,
                            "/nonexistent/drafter.gguf"};
    for (size_t i = 0; i < sizeof others / sizeof others[0]; i++) {
        if (others[i] == nullptr) {
            continue;
        }
        error[0] = '\0';
        RF_CHECK(!rf_qwen4_dflash_load(m, others[i], error, sizeof error));
        /* the last is no file; the others are files of another architecture */
        RF_CHECK(strstr(error, i + 1 < sizeof others / sizeof others[0]
                                   ? "architecture is not dflash"
                                   : "No such file") != nullptr);
        RF_CHECK(m->dflash == nullptr && m->mtp == nullptr);
    }
    if (!RF_CHECK(rf_qwen4_load_drafter(m, own, error, sizeof error))) {
        printf("  loading it again: %s\n", error);
    }
    RF_CHECK(m->dflash != nullptr);
}
