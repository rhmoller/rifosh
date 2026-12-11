/*
 * Model and GPU tiers: rf_qwen4_load on the real Qwen4 file. The device copy must hold every
 * tensor's bytes (it skips the two host tables, so offsets shift past them), and the host
 * gathers must give what llama.cpp's graph gathered: the token embeddings (model.input_embed)
 * and the PLE n-gram rows (ple_embd), from the golden dump's prompt.
 *
 * The drafter (rf_qwen4_load_drafter, RIFOSH_QWEN4_MTP): its block's tensors on the device, its
 * copies of the embedding and the output left out.
 *
 * Needs RIFOSH_QWEN4, RIFOSH_QWEN4_GOLDEN_DIR (tools/golden.sh with llama.cpp master) and a GPU.
 * Labels: model, gpu.
 */

#include "golden.h"
#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_quant.h"
#include "rf_qwen4.h"
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct rf_qwen4_model *model(void)
{
    static struct rf_qwen4_model *m = nullptr;
    if (m != nullptr) {
        return m;
    }
    const char *path = getenv("RIFOSH_QWEN4");
    if (path == nullptr || *path == '\0') {
        RF_SKIP("RIFOSH_QWEN4 is not set (Qwen4-35B-A3B-Q4_K_M.gguf)");
    }
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    char error[256];
    if (!rf_qwen4_load(path, &m, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
        return nullptr;
    }
    return m; /* kept until the process exits */
}

/* The device bytes of the tensor named, back on the host (first and last up to n bytes). */
static bool same_bytes(const struct rf_qwen4_model *m, const void *at,
                       const struct rf_gguf_tensor *t)
{
    const uint8_t *device = at;
    if (device == nullptr) {
        return false;
    }
    enum {
        N = 64
    };
    uint8_t got[N];
    const size_t n = t->size < N ? t->size : N;
    if (!RF_HIP_CHECK(hipMemcpy(got, device, n, hipMemcpyDeviceToHost)) ||
        memcmp(got, t->data, n) != 0) {
        return false;
    }
    (void)m;
    if (!RF_HIP_CHECK(hipMemcpy(got, device + t->size - n, n, hipMemcpyDeviceToHost))) {
        return false;
    }
    return memcmp(got, t->data + t->size - n, n) == 0;
}

/* The weights are on the device and not also resident from the file: the kernel could not
 * take them back when the runtime had pinned the mapping to copy from it. */
RF_TEST(the_file_is_not_resident_after_the_copy)
{
    const struct rf_qwen4_model *m = model();
    if (m == nullptr) {
        return;
    }
    const size_t resident = rf_test_resident_file_bytes();
    printf("  %zu MiB of files resident, %zu MiB on the device\n", resident >> 20,
           m->device_size >> 20);
    RF_CHECK(resident < m->device_size / 8);
}

RF_TEST(device_copy_holds_every_tensor)
{
    const struct rf_qwen4_model *m = model();
    if (m == nullptr) {
        return;
    }
    const struct rf_gguf_tensor *embd = rf_gguf_find_tensor(&m->gguf, "token_embd.weight");
    const struct rf_gguf_tensor *ple = rf_gguf_find_tensor(&m->gguf, "per_layer_token_embd.weight");
    if (embd == nullptr || ple == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "the host tables are missing");
        return;
    }
    RF_CHECK(m->token_embd == embd->data && m->ple_table == ple->data);
    RF_CHECK_UINT_EQ(m->device_size, m->gguf.file_size - (size_t)(m->gguf.data - m->gguf.file) -
                                         embd->size - ple->size);
    size_t checked = 0;
    for (size_t i = 0; i < m->gguf.tensor_count; i++) {
        const struct rf_gguf_tensor *t = &m->gguf.tensors[i];
        if (t == embd || t == ple) {
            continue;
        }
        uint64_t offset = t->offset;
        offset -= embd->offset < t->offset ? embd->size : 0;
        offset -= ple->offset < t->offset ? ple->size : 0;
        RF_REQUIRE(offset + t->size <= m->device_size);
        /* as aligned on the device as in the file: the kernels read aligned weights */
        RF_CHECK_UINT_EQ(offset % m->gguf.alignment, 0);
        if (!RF_CHECK(same_bytes(m, m->device + offset, t))) {
            printf("  %.*s differs\n", (int)t->name.size, t->name.data);
        }
        checked++;
    }
    RF_CHECK_UINT_EQ(checked, m->gguf.tensor_count - 2);
}

/* The file's routers are BF16 values kept as F32: every layer has them as BF16 on the device,
 * each weight the upper half of the file's. */
RF_TEST(routers_are_kept_as_bf16_too)
{
    const struct rf_qwen4_model *m = model();
    if (m == nullptr) {
        return;
    }
    enum {
        WEIGHTS = (RF_QWEN4_EXPERTS + 1) * RF_QWEN4_HIDDEN
    };
    uint16_t *got = malloc(WEIGHTS * sizeof *got);
    if (got == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        return;
    }
    for (uint32_t i = 0; i < RF_QWEN4_LAYERS; i++) {
        char name[96];
        (void)snprintf(name, sizeof name, "blk.%u.ffn_gate_inp.weight", i);
        const struct rf_gguf_tensor *router = rf_gguf_find_tensor(&m->gguf, name);
        (void)snprintf(name, sizeof name, "blk.%u.ffn_gate_inp_shexp.weight", i);
        const struct rf_gguf_tensor *shared = rf_gguf_find_tensor(&m->gguf, name);
        const uint16_t *narrow = m->layers[i].router_bf16;
        if (!RF_CHECK(narrow != nullptr && router != nullptr && shared != nullptr) ||
            !RF_CHECK(RF_HIP_CHECK(
                hipMemcpy(got, narrow, WEIGHTS * sizeof *got, hipMemcpyDeviceToHost)))) {
            continue;
        }
        size_t wrong = 0;
        for (size_t w = 0; w < WEIGHTS; w++) {
            const size_t in_router = (size_t)RF_QWEN4_EXPERTS * RF_QWEN4_HIDDEN;
            const uint8_t *from = w < in_router ? router->data + w * sizeof(uint32_t)
                                                : shared->data + (w - in_router) * sizeof(uint32_t);
            uint32_t bits;
            memcpy(&bits, from, sizeof bits);
            wrong += bits != (uint32_t)got[w] << 16;
        }
        if (wrong != 0) {
            rf_test_fail(__FILE__, __LINE__, "layer %u: %zu weights differ", i, wrong);
        }
    }
    free(got);
}

RF_TEST(layers_and_pointers)
{
    const struct rf_qwen4_model *m = model();
    if (m == nullptr) {
        return;
    }
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(&m->gguf, "blk.39.ffn_down_exps.weight");
    RF_REQUIRE(t != nullptr);
    RF_CHECK(same_bytes(m, m->layers[39].down_exps.data, t));
    t = rf_gguf_find_tensor(&m->gguf, "output.weight");
    RF_REQUIRE(t != nullptr);
    RF_CHECK(same_bytes(m, m->output.data, t));
    t = rf_gguf_find_tensor(&m->gguf, "blk.1.ple_conv1d.weight");
    RF_REQUIRE(t != nullptr);
    RF_CHECK(same_bytes(m, (const uint8_t *)m->layers[1].ple_conv, t));
    for (uint32_t i = 0; i < RF_QWEN4_LAYERS; i++) {
        const struct rf_qwen4_layer *y = &m->layers[i];
        RF_CHECK(y->attention == (i % 4 == 3));
        RF_CHECK(y->attention ? y->q.data != nullptr && y->qkv_gate.data == nullptr
                              : y->qkv_gate.data != nullptr && y->q.data == nullptr);
        RF_CHECK((y->ple_key.data != nullptr) == (i == RF_QWEN4_PLE_LAYER));
        RF_CHECK(y->down_exps.type == RF_Q4_K || y->down_exps.type == RF_Q6_K);
    }
    RF_CHECK(m->hc_head.down.rows == RF_QWEN4_HC_RANK && m->layers[0].hc_attn.down.rows == 260);
    RF_CHECK(fabsf(m->rms_eps - 1e-6f) < 1e-12f && m->rope_base == 1e7f);
    RF_CHECK(m->ple_eos == 248044);
}

/* The golden column of `name` at step 0 (the prompt: one column a token). */
static bool golden_step0(const char *name, size_t per_token, struct rf_tensor *t)
{
    const struct golden *g = require_golden_from("RIFOSH_QWEN4_GOLDEN_DIR",
                                                 "tools/golden.sh with llama.cpp master and Qwen4");
    if (g == nullptr) {
        return false;
    }
    const struct entry *e = golden_find(g, 0, name);
    if (!RF_CHECK(e != nullptr) || !golden_load(g, e, t)) {
        return false;
    }
    return RF_CHECK(t->count == per_token * g->input_tokens[0]);
}

RF_TEST(host_gathers_match_llama_cpp)
{
    const struct rf_qwen4_model *m = model();
    if (m == nullptr) {
        return;
    }
    const struct golden *g = require_golden_from("RIFOSH_QWEN4_GOLDEN_DIR",
                                                 "tools/golden.sh with llama.cpp master and Qwen4");
    struct rf_tensor embd = {0};
    struct rf_tensor ple = {0};
    if (!golden_step0("model.input_embed", RF_QWEN4_HIDDEN, &embd) ||
        !golden_step0("ple_embd", (size_t)RF_QWEN4_PLE_HEADS * RF_QWEN4_PLE_DIM, &ple)) {
        rf_tensor_free(&embd);
        rf_tensor_free(&ple);
        return;
    }
    const size_t embd_row = rf_qtype_row_bytes(RF_Q4_K, RF_QWEN4_HIDDEN);
    const size_t ple_row = rf_qtype_row_bytes(RF_Q5_0, RF_QWEN4_PLE_DIM);
    float row[RF_QWEN4_HIDDEN];
    for (uint32_t pos = 0; pos < g->input_tokens[0]; pos++) {
        const int32_t token = g->tokens[0][pos];
        RF_REQUIRE(rf_dequantize(RF_Q4_K, m->token_embd + (size_t)token * embd_row,
                                 RF_QWEN4_HIDDEN / 256, row));
        RF_CHECK_MEM_EQ(row, (const float *)embd.data + (size_t)pos * RF_QWEN4_HIDDEN, sizeof row);

        uint32_t rows[RF_QWEN4_PLE_HEADS];
        rf_qwen4_ple_rows(m, g->tokens[0], pos, rows);
        for (uint32_t h = 0; h < RF_QWEN4_PLE_HEADS; h++) {
            RF_REQUIRE(rows[h] < m->ple_rows);
            RF_REQUIRE(rf_dequantize(RF_Q5_0, m->ple_table + (size_t)rows[h] * ple_row,
                                     RF_QWEN4_PLE_DIM / 32, row));
            const float *want =
                (const float *)ple.data + ((size_t)pos * RF_QWEN4_PLE_HEADS + h) * RF_QWEN4_PLE_DIM;
            bool same = true;
            for (uint32_t i = 0; i < RF_QWEN4_PLE_DIM; i++) {
                same = same && row[i] == want[i];
            }
            if (!RF_CHECK(same)) {
                printf("  position %u head %u: row %u differs\n", pos, h, rows[h]);
            }
        }
    }
    rf_tensor_free(&embd);
    rf_tensor_free(&ple);
}

RF_TEST(ple_window_is_cut_at_eos)
{
    const struct rf_qwen4_model *m = model();
    if (m == nullptr) {
        return;
    }
    /* position 2 after an eos at 1: the window is (t2, eos, eos), as at position 0 after
     * nothing is (t0, eos, eos) */
    const int32_t cut[3] = {11, m->ple_eos, 42};
    const int32_t start[1] = {42};
    uint32_t a[RF_QWEN4_PLE_HEADS];
    uint32_t b[RF_QWEN4_PLE_HEADS];
    rf_qwen4_ple_rows(m, cut, 2, a);
    rf_qwen4_ple_rows(m, start, 0, b);
    RF_CHECK_MEM_EQ(a, b, sizeof a);
    /* the token's own eos does not cut its window */
    const int32_t own[2] = {11, m->ple_eos};
    const int32_t other[2] = {12, m->ple_eos};
    rf_qwen4_ple_rows(m, own, 1, a);
    rf_qwen4_ple_rows(m, other, 1, b);
    RF_CHECK(memcmp(a, b, sizeof a) != 0);
}

/* The model with its drafter (RIFOSH_QWEN4_MTP), loaded once; null after a skip. */
static struct rf_qwen4_model *with_mtp(void)
{
    struct rf_qwen4_model *m = model();
    if (m == nullptr || m->mtp != nullptr) {
        return m;
    }
    const char *path = getenv("RIFOSH_QWEN4_MTP");
    if (path == nullptr || *path == '\0') {
        RF_SKIP("RIFOSH_QWEN4_MTP is not set (mtp-Qwen4-35B-A3B-Q4_K_M.gguf)");
    }
    char error[256];
    if (!rf_qwen4_load_drafter(m, path, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
        return nullptr;
    }
    return m;
}

RF_TEST(drafter_copy_holds_its_block)
{
    const struct rf_qwen4_model *m = with_mtp();
    if (m == nullptr) {
        return;
    }
    const struct rf_gguf *g = &m->mtp->gguf;
    const struct rf_gguf_tensor *embd = rf_gguf_find_tensor(g, "token_embd.weight");
    const struct rf_gguf_tensor *out = rf_gguf_find_tensor(g, "output.weight");
    RF_CHECK(embd != nullptr && out != nullptr);
    if (embd == nullptr || out == nullptr) {
        return;
    }
    RF_CHECK_UINT_EQ(m->mtp->device_size,
                     g->file_size - (size_t)(g->data - g->file) - embd->size - out->size);
    const struct rf_qwen4_layer *y = &m->layers[RF_QWEN4_MTP_LAYER];
    const struct {
        const char *name;
        const void *data;
    } tensors[] = {
        {"blk.40.attn_q.weight", y->q.data},
        {"blk.40.attn_v.weight", y->v.data},
        {"blk.40.ffn_down_exps.weight", y->down_exps.data},
        {"blk.40.hc_attn_down_inject.weight", y->hc_attn.down.data},
        {"blk.40.hc_ffn_up.weight", y->hc_ffn.up.data},
        {"blk.40.indexer.k_proj.weight", y->index_k.data},
        {"blk.40.nextn.eh_proj.weight", m->mtp->eh_proj.data},
        {"blk.40.nextn.enorm.weight", m->mtp->enorm},
        {"blk.40.nextn.hnorm.weight", m->mtp->hnorm},
        {"blk.40.nextn.hc_head_norm.weight", m->mtp->hc_head.norm},
        {"blk.40.nextn.hc_head_down.weight", m->mtp->hc_head.down.data},
        {"blk.40.nextn.hc_head_up.weight", m->mtp->hc_head.up.data},
    };
    for (size_t i = 0; i < sizeof tensors / sizeof tensors[0]; i++) {
        const struct rf_gguf_tensor *t = rf_gguf_find_tensor(g, tensors[i].name);
        RF_REQUIRE(t != nullptr && tensors[i].data != nullptr);
        if (!RF_CHECK(same_bytes(m, tensors[i].data, t))) {
            printf("  %s differs\n", tensors[i].name);
        }
    }
    RF_CHECK(y->attention && y->down_exps.type == RF_Q6_K && y->router.type == RF_F32);
    RF_CHECK(m->mtp->hc_head.down.rows == RF_QWEN4_HC_RANK);
    RF_CHECK(m->mtp->eh_proj.k == 2 * RF_QWEN4_HIDDEN && m->mtp->eh_proj.rows == RF_QWEN4_HIDDEN);
}

RF_TEST(drafter_refuses_the_model_and_a_second_load)
{
    struct rf_qwen4_model *m = with_mtp();
    if (m == nullptr) {
        return;
    }
    const struct rf_qwen4_mtp *loaded = m->mtp;
    char error[256] = "";
    RF_CHECK(!rf_qwen4_load_drafter(m, getenv("RIFOSH_QWEN4_MTP"), error, sizeof error));
    RF_CHECK(strstr(error, "loaded already") != nullptr);
    RF_CHECK(m->mtp == loaded);
}
