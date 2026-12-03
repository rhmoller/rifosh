/*
 * Model and GPU tiers: rifosh's expert matvec kernels on the golden dump's inputs, against
 * llama.cpp's ffn_moe_gate_up and ffn_moe_down (see test_golden_moe.c for the CPU side).
 *
 * Each kernel runs twice per token: on the input rounded as llama.cpp's CPU backend rounds it,
 * which must match to float rounding, and on the f32 input, as rifosh will run, whose
 * difference is reported. Every row is checked. One layer's expert tensors are on the GPU at a
 * time, and every visit of every step that uses the layer runs against them.
 *
 * Needs RIFOSH_GOLDEN_DIR, RIFOSH_MODEL and a GPU. Labels: model, gpu.
 */

#include "golden.h"
#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_quant.h"
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Largest error allowed against sum |w * x| on llama.cpp's rounded input. f32 accumulation in
 * another order than llama.cpp's: a few float epsilons, with room. */
#define TIGHT 1e-5

typedef hipError_t (*launcher)(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                               uint32_t k, const int32_t *ids, uint32_t n_ids, const float *x,
                               size_t x_stride, float *y, hipStream_t stream);

struct stats {
    size_t rows;
    double max_ratio;
    double err2;
    double ref2;
    char worst[160];
};

struct device_tensor {
    const struct rf_gguf_tensor *t;
    uint8_t *data;
    launcher launch;
    size_t row_bytes;
};

struct buffers {
    int32_t *ids;
    float *x;
    float *y;
    float *host_x; /* rounded inputs, 8 x 2304 */
    float *host_y;
    double *magnitude; /* sum |w * x| per row, from the CPU */
    float *w;          /* one dequantized row */
};

static launcher launcher_for(enum rf_qtype type)
{
    if (type == RF_Q4_K) {
        return rf_moe_matvec_q4_k;
    }
    if (type == RF_Q8_0) {
        return rf_moe_matvec_q8_0;
    }
    if (type == RF_Q5_0) {
        return rf_moe_matvec_q5_0;
    }
    return nullptr;
}

static bool upload(const struct rf_gguf *m, int layer, const char *what, struct device_tensor *d)
{
    char name[64];
    snprintf(name, sizeof name, "blk.%d.%s.weight", layer, what);
    *d = (struct device_tensor){.t = rf_gguf_find_tensor(m, name)};
    if (d->t == nullptr || d->t->ndim != 3 || d->t->ne[2] != EXPERTS ||
        launcher_for(d->t->type) == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "%s is missing or of an unexpected type", name);
        return false;
    }
    d->launch = launcher_for(d->t->type);
    d->row_bytes = rf_qtype_row_bytes(d->t->type, d->t->ne[0]);
    return RF_HIP_CHECK(hipMalloc((void **)&d->data, d->t->size)) &&
           RF_HIP_CHECK(hipMemcpy(d->data, d->t->data, d->t->size, hipMemcpyHostToDevice));
}

static void stats_add(struct stats *s, double got, double golden, double magnitude)
{
    const double err = fabs(got - golden);
    s->rows++;
    s->err2 += err * err;
    s->ref2 += golden * golden;
    const double ratio = err / (magnitude > 0.0 ? magnitude : 1e-30);
    if (ratio > s->max_ratio) {
        s->max_ratio = ratio;
        snprintf(s->worst, sizeof s->worst, "%.9g vs golden %.9g, sum|wx| %.3g", got, golden,
                 magnitude);
    }
}

/*
 * Runs one token's product on the GPU for 8 experts, with inputs `in` (8 inputs at in_stride
 * floats, or one shared when in_stride is 0), and adds its rows to `s`.
 */
static bool run_token(const struct device_tensor *d, const struct buffers *b, const int32_t *ids,
                      const float *in, size_t in_stride, const float *golden, struct stats *s)
{
    const size_t k = d->t->ne[0];
    const size_t rows = d->t->ne[1];
    const size_t inputs = in_stride == 0 ? 1 : EXPERTS_USED;
    const size_t expert_stride = rows * d->row_bytes;
    const bool ok =
        RF_HIP_CHECK(hipMemcpy(b->ids, ids, EXPERTS_USED * sizeof *ids, hipMemcpyHostToDevice)) &&
        RF_HIP_CHECK(hipMemcpy(b->x, in, inputs * k * sizeof *in, hipMemcpyHostToDevice)) &&
        RF_HIP_CHECK(d->launch(d->data, expert_stride, (uint32_t)rows, (uint32_t)k, b->ids,
                               EXPERTS_USED, b->x, in_stride, b->y, nullptr)) &&
        RF_HIP_CHECK(hipMemcpy(b->host_y, b->y, EXPERTS_USED * rows * sizeof *b->host_y,
                               hipMemcpyDeviceToHost));
    if (!ok) {
        return false;
    }
    for (size_t i = 0; i < EXPERTS_USED * rows; i++) {
        stats_add(s, (double)b->host_y[i], (double)golden[i], b->magnitude[i]);
    }
    return true;
}

/*
 * Runs both inputs (llama.cpp's rounding, then f32) for one token. Both are judged against
 * sum |w * x| of the f32 input, computed on the CPU.
 */
static bool run_both(const struct device_tensor *d, const struct buffers *b, const int32_t *ids,
                     const float *in, size_t in_stride, const float *golden, struct stats *rounded,
                     struct stats *f32)
{
    const size_t k = d->t->ne[0];
    const size_t rows = d->t->ne[1];
    const size_t blocks = k / rf_qtype_block_weights(d->t->type);
    for (size_t i = 0; i < EXPERTS_USED; i++) {
        const uint8_t *expert = d->t->data + (size_t)ids[i] * rows * d->row_bytes;
        const float *x = in + i * in_stride;
        for (size_t r = 0; r < rows; r++) {
            (void)rf_dequantize(d->t->type, expert + r * d->row_bytes, blocks, b->w);
            double magnitude = 0.0;
            for (size_t c = 0; c < k; c++) {
                magnitude += fabs((double)b->w[c] * (double)x[c]);
            }
            b->magnitude[i * rows + r] = magnitude;
        }
    }
    const size_t inputs = in_stride == 0 ? 1 : EXPERTS_USED;
    for (size_t i = 0; i < inputs; i++) {
        if (!rf_ggml_round_input(d->t->type, in + i * in_stride, k, b->host_x + i * k)) {
            rf_test_fail(__FILE__, __LINE__, "cannot round input for %s",
                         rf_qtype_name(d->t->type));
            return false;
        }
    }
    return run_token(d, b, ids, b->host_x, in_stride == 0 ? 0 : k, golden, rounded) &&
           run_token(d, b, ids, in, in_stride, golden, f32);
}

struct totals {
    struct stats gate_up_rounded, gate_up_f32, down_rounded, down_f32;
};

/* Loads one visit's five tensors and runs both products for each of its tokens. */
static bool run_visit(const struct golden *g, int step, int slot, const struct device_tensor *gu,
                      const struct device_tensor *dn, const struct buffers *b, struct totals *t)
{
    static const struct {
        const char *base;
        const char *suffix;
    } names[5] = {
        {"ffn_moe_topk", ""},      {"ffn_moe_gate_up", ".src1"}, {"ffn_moe_gate_up", ""},
        {"ffn_moe_down", ".src1"}, {"ffn_moe_down", ""},
    };
    struct rf_tensor tensors[5] = {0};
    bool ok = true;
    for (int i = 0; i < 5 && ok; i++) {
        char name[96];
        snprintf(name, sizeof name, "%s-%d%s", names[i].base, slot, names[i].suffix);
        const struct entry *e = golden_find(g, step, name);
        if (e == nullptr) {
            rf_test_fail(__FILE__, __LINE__, "step %d has no %s", step, name);
            ok = false;
        } else {
            ok = golden_load(g, e, &tensors[i]);
        }
    }
    const size_t n = g->input_tokens[step];
    ok = ok && tensors[0].dtype == RF_DTYPE_I32 && tensors[0].count == EXPERTS_USED * n &&
         tensors[1].count == (size_t)HIDDEN * n &&
         tensors[2].count == (size_t)HIDDEN * EXPERTS_USED * n &&
         tensors[3].count == (size_t)EXPERT_FF * EXPERTS_USED * n &&
         tensors[4].count == (size_t)HIDDEN * EXPERTS_USED * n;
    for (size_t tok = 0; tok < n && ok; tok++) {
        const int32_t *ids = (const int32_t *)tensors[0].data + tok * EXPERTS_USED;
        const size_t out = tok * EXPERTS_USED * HIDDEN;
        ok = run_both(gu, b, ids, (const float *)tensors[1].data + tok * HIDDEN, 0,
                      (const float *)tensors[2].data + out, &t->gate_up_rounded, &t->gate_up_f32) &&
             run_both(dn, b, ids, (const float *)tensors[3].data + tok * EXPERTS_USED * EXPERT_FF,
                      EXPERT_FF, (const float *)tensors[4].data + out, &t->down_rounded,
                      &t->down_f32);
    }
    for (int i = 0; i < 5; i++) {
        rf_tensor_free(&tensors[i]);
    }
    if (!ok) {
        rf_test_fail(__FILE__, __LINE__, "step %d slot %d failed", step, slot);
    }
    return ok;
}

static bool run_layer_visits(const struct golden *g, int layer, const struct device_tensor *gu,
                             const struct device_tensor *dn, const struct buffers *b,
                             struct totals *t)
{
    int slots[VISITS];
    expected_visit_slots(slots);
    for (int step = 0; step < g->steps; step++) {
        for (int v = 0; v < VISITS; v++) {
            if (layer_of_slot(slots[v]) == layer && !run_visit(g, step, slots[v], gu, dn, b, t)) {
                return false;
            }
        }
    }
    return true;
}

static void print_stats(const char *what, const struct stats *s)
{
    printf("  %-30s %8zu rows  max err/sum|wx| %.3g  rms err/rms %.3g\n    worst: %s\n", what,
           s->rows, s->max_ratio, sqrt(s->err2 / (s->ref2 > 0.0 ? s->ref2 : 1.0)), s->worst);
}

static void check_tight(const char *what, const struct stats *s)
{
    RF_CHECK(s->rows > 0);
    if (s->max_ratio > TIGHT) {
        rf_test_fail(__FILE__, __LINE__, "%s: error %.3g of sum|wx| exceeds %.0e (%s)", what,
                     s->max_ratio, TIGHT, s->worst);
    }
}

RF_TEST(kernels_match_llama_cpp_on_golden_inputs)
{
    const struct golden *g = require_golden();
    const struct rf_gguf *m = require_model();
    RF_REQUIRE(g != nullptr && m != nullptr);
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    struct buffers b = {0};
    b.host_x = malloc((size_t)EXPERTS_USED * HIDDEN * sizeof *b.host_x);
    b.host_y = malloc((size_t)EXPERTS_USED * HIDDEN * sizeof *b.host_y);
    b.magnitude = malloc((size_t)EXPERTS_USED * HIDDEN * sizeof *b.magnitude);
    b.w = malloc((size_t)HIDDEN * sizeof *b.w);
    bool ok = b.host_x != nullptr && b.host_y != nullptr && b.magnitude != nullptr &&
              b.w != nullptr &&
              RF_HIP_CHECK(hipMalloc((void **)&b.ids, EXPERTS_USED * sizeof *b.ids)) &&
              RF_HIP_CHECK(hipMalloc((void **)&b.x, (size_t)EXPERTS_USED * HIDDEN * sizeof *b.x)) &&
              RF_HIP_CHECK(hipMalloc((void **)&b.y, (size_t)EXPERTS_USED * HIDDEN * sizeof *b.y));
    RF_CHECK(ok);

    struct totals t = {0};
    for (int layer = 0; layer < PHYSICAL_LAYERS && ok; layer++) {
        struct device_tensor gu = {0};
        struct device_tensor dn = {0};
        ok = upload(m, layer, "ffn_gate_up_exps", &gu) && upload(m, layer, "ffn_down_exps", &dn) &&
             run_layer_visits(g, layer, &gu, &dn, &b, &t);
        (void)RF_HIP_CHECK(hipFree(gu.data));
        (void)RF_HIP_CHECK(hipFree(dn.data));
    }
    RF_CHECK(ok);
    print_stats("gate_up, input as llama.cpp", &t.gate_up_rounded);
    print_stats("gate_up, f32 input", &t.gate_up_f32);
    print_stats("down, input as llama.cpp", &t.down_rounded);
    print_stats("down, f32 input", &t.down_f32);
    check_tight("gate_up", &t.gate_up_rounded);
    check_tight("down", &t.down_rounded);

    (void)RF_HIP_CHECK(hipFree(b.y));
    (void)RF_HIP_CHECK(hipFree(b.x));
    (void)RF_HIP_CHECK(hipFree(b.ids));
    free(b.w);
    free(b.magnitude);
    free(b.host_y);
    free(b.host_x);
}
