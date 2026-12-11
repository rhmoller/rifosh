/*
 * Model tier: the expert matmuls of every layer visit, recomputed on the CPU from the model's
 * weights and the golden dump's inputs, against llama.cpp's outputs in the same dump.
 *
 * For each step, visit, token and selected expert:
 *   ffn_moe_gate_up = W_gate_up[e] (Q4_K) · x,      x = ffn_moe_gate_up-<slot>.src1
 *   ffn_moe_situ    = situ(gate, up) of the above
 *   ffn_moe_down    = W_down[e] (Q8_0/Q5_0) · s,    s = ffn_moe_down-<slot>.src1 (the situ)
 *
 * The products are computed twice: with the input rounded as llama.cpp's CPU backend rounds it
 * (rf_ggml_round_input), which must match to float rounding, and with the input in f32, as
 * rifosh's kernels take it, whose difference is reported. Errors are measured against
 * sum |w * x| of the row, the scale of a dot product's rounding.
 *
 * Every RIFOSH_GOLDEN_ROW_STRIDE-th row is checked (default 7; 1 checks all, which takes
 * minutes under the sanitizers). Needs RIFOSH_GOLDEN_DIR and RIFOSH_MODEL. Label: model.
 */

#include "golden.h"
#include "inkling_golden.h"
#include "rf_gguf.h"
#include "rf_moe.h"
#include "rf_quant.h"
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Largest error allowed against sum |w * x| when the input is rounded as llama.cpp rounds it. */
#define TIGHT 1e-5

struct visit {
    int step;
    int slot;
    int layer;
    size_t tokens;
    struct rf_tensor topk;    /* i32 [8, tokens] */
    struct rf_tensor x;       /* [2304, tokens] */
    struct rf_tensor gate_up; /* [2304, 8, tokens] */
    struct rf_tensor situ;    /* [1152, 8, tokens] */
    struct rf_tensor down;    /* [2304, 8, tokens] */
    struct rf_tensor weights; /* ffn_moe_weights_norm: [8, tokens], before the scale of 8 */
    struct rf_tensor out;     /* ffn_moe_out: [2304, tokens] */
};

struct stats {
    const char *what;
    size_t rows;
    double max_ratio; /* largest |ref - golden| / sum |w * x| */
    double err2;      /* sum of (ref - golden)^2 */
    double ref2;      /* sum of golden^2 */
    char worst[160];
};

static void stats_add(struct stats *s, double ref, double golden, double magnitude,
                      const struct visit *v, size_t token, size_t k, size_t row)
{
    const double err = fabs(ref - golden);
    const double ratio = err / (magnitude > 0.0 ? magnitude : 1e-30);
    s->rows++;
    s->err2 += err * err;
    s->ref2 += golden * golden;
    if (ratio > s->max_ratio) {
        s->max_ratio = ratio;
        snprintf(s->worst, sizeof s->worst,
                 "step %d slot %d token %zu expert slot %zu row %zu: %.9g vs golden %.9g", v->step,
                 v->slot, token, k, row, ref, golden);
    }
}

static void stats_print(const struct stats *s)
{
    printf("  %-34s %8zu rows  max err/sum|wx| %.3g  rms err/rms %.3g\n    worst: %s\n", s->what,
           s->rows, s->max_ratio, sqrt(s->err2 / (s->ref2 > 0.0 ? s->ref2 : 1.0)), s->worst);
}

static size_t row_stride(void)
{
    const char *text = getenv("RIFOSH_GOLDEN_ROW_STRIDE");
    const long v = text != nullptr ? strtol(text, nullptr, 10) : 7;
    return v >= 1 ? (size_t)v : 7;
}

static bool load(const struct golden *g, int step, const char *base, int slot, const char *suffix,
                 size_t count, struct rf_tensor *t)
{
    char name[128];
    snprintf(name, sizeof name, "%s-%d%s", base, slot, suffix);
    const struct entry *e = golden_find(g, step, name);
    if (e == nullptr) {
        rf_test_fail(__FILE__, __LINE__,
                     "step %d has no %s (dump made before the expert "
                     "matmuls were in the default filter?)",
                     step, name);
        return false;
    }
    if (!golden_load(g, e, t)) {
        return false;
    }
    if (t->count != count) {
        rf_test_fail(__FILE__, __LINE__, "%s has %zu elements, expected %zu", name, t->count,
                     count);
        rf_tensor_free(t);
        return false;
    }
    return true;
}

static void free_visit(struct visit *v)
{
    rf_tensor_free(&v->topk);
    rf_tensor_free(&v->x);
    rf_tensor_free(&v->gate_up);
    rf_tensor_free(&v->situ);
    rf_tensor_free(&v->down);
    rf_tensor_free(&v->weights);
    rf_tensor_free(&v->out);
}

static bool load_visit(const struct golden *g, int step, int slot, struct visit *v)
{
    *v = (struct visit){.step = step, .slot = slot, .layer = layer_of_slot(slot)};
    v->tokens = g->input_tokens[step];
    const size_t n = v->tokens;
    bool ok = load(g, step, "ffn_moe_topk", slot, "", (size_t)EXPERTS_USED * n, &v->topk);
    ok = ok && load(g, step, "ffn_moe_gate_up", slot, ".src1", (size_t)HIDDEN * n, &v->x);
    ok = ok && load(g, step, "ffn_moe_gate_up", slot, "", (size_t)2 * EXPERT_FF * EXPERTS_USED * n,
                    &v->gate_up);
    ok = ok && load(g, step, "ffn_moe_down", slot, ".src1", (size_t)EXPERT_FF * EXPERTS_USED * n,
                    &v->situ);
    ok = ok && load(g, step, "ffn_moe_down", slot, "", (size_t)HIDDEN * EXPERTS_USED * n, &v->down);
    ok = ok &&
         load(g, step, "ffn_moe_weights_norm", slot, "", (size_t)EXPERTS_USED * n, &v->weights);
    ok = ok && load(g, step, "ffn_moe_out", slot, "", (size_t)HIDDEN * n, &v->out);
    if (ok && v->topk.dtype != RF_DTYPE_I32) {
        rf_test_fail(__FILE__, __LINE__, "ffn_moe_topk-%d is not i32", slot);
        ok = false;
    }
    if (!ok) {
        free_visit(v);
    }
    return ok;
}

static const struct rf_gguf_tensor *expert_tensor(const struct rf_gguf *m, int layer,
                                                  const char *what)
{
    char name[64];
    snprintf(name, sizeof name, "blk.%d.%s.weight", layer, what);
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(m, name);
    if (t == nullptr || t->ndim != 3 || t->ne[2] != EXPERTS) {
        rf_test_fail(__FILE__, __LINE__, "%s is missing or not an expert tensor", name);
        return nullptr;
    }
    return t;
}

/*
 * Checks out[token][k][row] = W[e] · in[token][k] for the selected experts, once with the
 * input rounded as llama.cpp rounds it and once in f32. in_stride is the distance between
 * inputs of consecutive (token, k): 0 within a token when all experts share one input.
 */
struct product {
    const struct rf_gguf_tensor *w;
    const float *in;
    size_t in_token_stride;
    size_t in_k_stride;
    const float *out; /* [rows, 8, tokens] */
};

static void check_product(const struct visit *v, const struct product *p, size_t stride,
                          struct stats *rounded, struct stats *f32)
{
    const size_t k = p->w->ne[0];
    const size_t rows = p->w->ne[1];
    const size_t row_bytes = rf_qtype_row_bytes(p->w->type, k);
    const size_t blocks = k / rf_qtype_block_weights(p->w->type);
    float *w = malloc(k * sizeof *w);
    float *xr = malloc(k * sizeof *xr);
    if (w == nullptr || xr == nullptr) {
        free(w);
        free(xr);
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        return;
    }
    const int32_t *ids = v->topk.data;
    for (size_t token = 0; token < v->tokens; token++) {
        for (size_t slot = 0; slot < EXPERTS_USED; slot++) {
            const int32_t e = ids[token * EXPERTS_USED + slot];
            if (e < 0 || e >= EXPERTS) {
                rf_test_fail(__FILE__, __LINE__, "expert id %d", (int)e);
                continue;
            }
            const float *x = p->in + token * p->in_token_stride + slot * p->in_k_stride;
            if (!rf_ggml_round_input(p->w->type, x, k, xr)) {
                rf_test_fail(__FILE__, __LINE__, "cannot round input for %s",
                             rf_qtype_name(p->w->type));
                continue;
            }
            const uint8_t *expert = p->w->data + (size_t)e * rows * row_bytes;
            const float *golden = p->out + (token * EXPERTS_USED + slot) * rows;
            for (size_t r = 0; r < rows; r += stride) {
                (void)rf_dequantize(p->w->type, expert + r * row_bytes, blocks, w);
                double sum_rounded = 0.0;
                double sum_f32 = 0.0;
                double magnitude = 0.0;
                for (size_t i = 0; i < k; i++) {
                    sum_rounded += (double)w[i] * (double)xr[i];
                    sum_f32 += (double)w[i] * (double)x[i];
                    magnitude += fabs((double)w[i] * (double)x[i]);
                }
                stats_add(rounded, sum_rounded, (double)golden[r], magnitude, v, token, slot, r);
                stats_add(f32, sum_f32, (double)golden[r], magnitude, v, token, slot, r);
            }
        }
    }
    free(w);
    free(xr);
}

/* Runs fn on every (step, visit) of the dump; false if anything could not be loaded. */
static bool each_visit(void (*fn)(const struct rf_gguf *, const struct visit *, void *), void *ctx)
{
    const struct golden *g = require_golden();
    const struct rf_gguf *m = require_model();
    if (g == nullptr || m == nullptr) {
        return false;
    }
    int slots[VISITS];
    expected_visit_slots(slots);
    for (int step = 0; step < g->steps; step++) {
        for (int i = 0; i < VISITS; i++) {
            struct visit v;
            if (!load_visit(g, step, slots[i], &v)) {
                return false;
            }
            fn(m, &v, ctx);
            free_visit(&v);
        }
    }
    return true;
}

struct product_ctx {
    size_t stride;
    struct stats rounded;
    struct stats f32;
};

static void gate_up_visit(const struct rf_gguf *m, const struct visit *v, void *ctx)
{
    struct product_ctx *c = ctx;
    const struct product p = {
        .w = expert_tensor(m, v->layer, "ffn_gate_up_exps"),
        .in = v->x.data,
        .in_token_stride = HIDDEN,
        .in_k_stride = 0,
        .out = v->gate_up.data,
    };
    if (p.w != nullptr) {
        check_product(v, &p, c->stride, &c->rounded, &c->f32);
    }
}

static void down_visit(const struct rf_gguf *m, const struct visit *v, void *ctx)
{
    struct product_ctx *c = ctx;
    const struct product p = {
        .w = expert_tensor(m, v->layer, "ffn_down_exps"),
        .in = v->situ.data,
        .in_token_stride = (size_t)EXPERT_FF * EXPERTS_USED,
        .in_k_stride = EXPERT_FF,
        .out = v->down.data,
    };
    if (p.w != nullptr) {
        check_product(v, &p, c->stride, &c->rounded, &c->f32);
    }
}

static void run_products(void (*fn)(const struct rf_gguf *, const struct visit *, void *),
                         const char *name)
{
    struct product_ctx c = {.stride = row_stride()};
    char rounded_name[64];
    char f32_name[64];
    snprintf(rounded_name, sizeof rounded_name, "%s, input as llama.cpp", name);
    snprintf(f32_name, sizeof f32_name, "%s, f32 input", name);
    c.rounded.what = rounded_name;
    c.f32.what = f32_name;
    RF_REQUIRE(each_visit(fn, &c));
    printf("every %zu%s row:\n", c.stride, c.stride == 1 ? "st" : "th");
    stats_print(&c.rounded);
    stats_print(&c.f32);
    RF_CHECK(c.rounded.rows > 0);
    if (c.rounded.max_ratio > TIGHT) {
        rf_test_fail(__FILE__, __LINE__, "%s: error %.3g of sum|wx| exceeds %.0e; worst at %s",
                     name, c.rounded.max_ratio, TIGHT, c.rounded.worst);
    }
}

RF_TEST(gate_up_matches_llama_cpp)
{
    run_products(gate_up_visit, "gate_up");
}

RF_TEST(down_matches_llama_cpp)
{
    run_products(down_visit, "down");
}

/* ffn_moe_situ from ffn_moe_gate_up by rf_situ (beta 4 and linear beta 25, checked in
 * test_model_file.c). */
static void situ_visit(const struct rf_gguf *m, const struct visit *v, void *ctx)
{
    (void)m;
    size_t *mismatches = ctx;
    const float *gu = v->gate_up.data;
    const float *s = v->situ.data;
    for (size_t i = 0; i < v->tokens * EXPERTS_USED; i++) {
        for (size_t j = 0; j < EXPERT_FF; j++) {
            const float gate = gu[(i * 2 * EXPERT_FF) + j];
            const float up = gu[(i * 2 * EXPERT_FF) + EXPERT_FF + j];
            const float want = s[i * EXPERT_FF + j];
            *mismatches += !rf_test_same_float(rf_situ(gate, up, 4.0f, 25.0f), want);
        }
    }
}

RF_TEST(situ_matches_llama_cpp_bit_for_bit)
{
    size_t mismatches = 0;
    RF_REQUIRE(each_visit(situ_visit, &mismatches));
    RF_CHECK_UINT_EQ(mismatches, 0);
}

/*
 * ffn_moe_out from ffn_moe_down and ffn_moe_weights_norm as llama.cpp computes it: each
 * expert's output times its weight times expert_weights_scale (8), each product rounded to
 * float, added in order of expert. The order and the roundings are the ones
 * rf_moe_matvec_sum_* follows (rf_kernels.h).
 */
static void weighted_sum_visit(const struct rf_gguf *m, const struct visit *v, void *ctx)
{
    (void)m;
    size_t *mismatches = ctx;
    const float *down = v->down.data;
    const float *w = v->weights.data;
    const float *out = v->out.data;
    for (size_t token = 0; token < v->tokens; token++) {
        for (size_t r = 0; r < HIDDEN; r++) {
            float sum = 0.0f;
            for (size_t i = 0; i < EXPERTS_USED; i++) {
                const float scaled = w[token * EXPERTS_USED + i] * 8.0f;
                const float product = down[(token * EXPERTS_USED + i) * HIDDEN + r] * scaled;
                sum = i == 0 ? product : sum + product;
            }
            const float want = out[token * HIDDEN + r];
            *mismatches += !rf_test_same_float(sum, want);
        }
    }
}

RF_TEST(weighted_sum_matches_llama_cpp_bit_for_bit)
{
    size_t mismatches = 0;
    RF_REQUIRE(each_visit(weighted_sum_visit, &mismatches));
    RF_CHECK_UINT_EQ(mismatches, 0);
}
