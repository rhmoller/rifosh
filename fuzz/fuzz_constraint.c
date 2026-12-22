/*
 * rf_chat_constraint on arbitrary JSON schemas, tool arrays, and token streams across all three
 * chat formats (Inkling, Qwen4, NemoChonk). Verifies that compilation never crashes or leaks,
 * rf_constraint_mask always leaves at least one finite logit, and stepping through random
 * allowed tokens never triggers UB, out-of-bounds access, or assertion failures.
 */

#include "fuzz_target.h"
#include "rf_chat.h"
#include "rf_chat_constraint.h"
#include "rf_gguf.h"
#include "rf_json.h"
#include "rf_tokenizer.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_ASSERT(condition)                                                                     \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

enum {
    SP_BASE = 108
};

enum {
    SP_IM_END = 108,
    SP_THINK,
    SP_THINK_END,
    SP_CALL,
    SP_CALL_END,
    SP_INK_HDR,
    SP_INK_THINK,
    SP_INK_TEXT,
    SP_INK_TOOL,
    SP_INK_END,
    SP_INK_EOS,
    SP_NEMO_EOS,
    SP_NEMO_CALL,
    SP_NEMO_ARGS,
    SP_NEMO_THINK,
    SP_NEMO_THINK_END,
    FUZZ_VOCAB_N
};

struct fuzz_vocab {
    bool ready;
    struct rf_gguf_string entries[FUZZ_VOCAB_N];
    char storage[FUZZ_VOCAB_N][24];
    int32_t specials[16];
    struct rf_tokenizer tok;
    struct rf_vocab_index idx;
};

static struct fuzz_vocab g_vocab;

static void set_entry(uint32_t id, const char *s)
{
    const size_t n = strlen(s);
    memcpy(g_vocab.storage[id], s, n + 1);
    g_vocab.entries[id] = (struct rf_gguf_string){.data = g_vocab.storage[id], .size = n};
}

static const struct rf_vocab_index *shared_vocab(void)
{
    if (g_vocab.ready) {
        return &g_vocab.idx;
    }
    uint32_t id = 0;
    for (int ch = 0x20; ch <= 0x7e; ch++) {
        g_vocab.storage[id][0] = (char)ch;
        g_vocab.storage[id][1] = '\0';
        g_vocab.entries[id] = (struct rf_gguf_string){.data = g_vocab.storage[id], .size = 1};
        id++;
    }
    set_entry(id++, "\n");
    set_entry(id++, "\t");
    set_entry(id++, "\": ");
    set_entry(id++, ",\n");
    set_entry(id++, "\"}");
    set_entry(id++, "true");
    set_entry(id++, "false");
    set_entry(id++, "null");
    set_entry(id++, "\n<function=");
    set_entry(id++, "<parameter=");
    set_entry(id++, "</parameter>\n");
    set_entry(id++, "</function>\n");
    set_entry(id++, ">\n");
    FUZZ_ASSERT(id == SP_BASE);
    for (uint32_t i = 0; i < 16; i++) {
        set_entry(SP_BASE + i, "<sp>");
        g_vocab.specials[i] = (int32_t)(SP_BASE + i);
    }
    g_vocab.tok.vocab.count = FUZZ_VOCAB_N;
    g_vocab.tok.vocab.tokens = g_vocab.entries;
    g_vocab.tok.special = g_vocab.specials;
    g_vocab.tok.special_count = 16;
    FUZZ_ASSERT(rf_vocab_index_init(&g_vocab.idx, &g_vocab.tok));
    g_vocab.ready = true;
    return &g_vocab.idx;
}

static void step_constraint(struct rf_constraint *c, const uint8_t *drive, size_t n_drive)
{
    float logits[FUZZ_VOCAB_N];
    const size_t steps = n_drive < 48 ? n_drive : 48;
    for (size_t s = 0; s < steps; s++) {
        for (uint32_t i = 0; i < FUZZ_VOCAB_N; i++) {
            logits[i] = -1.0f;
        }
        /* Bias the drive byte's preferred token highest, then a spread over the rest */
        const uint32_t pref = drive[s] % FUZZ_VOCAB_N;
        for (uint32_t i = 0; i < FUZZ_VOCAB_N; i++) {
            logits[(pref + i) % FUZZ_VOCAB_N] = (float)(FUZZ_VOCAB_N - i);
        }
        rf_constraint_mask(c, logits);
        int32_t best = -1;
        float best_v = -INFINITY;
        for (uint32_t i = 0; i < FUZZ_VOCAB_N; i++) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = (int32_t)i;
            }
        }
        FUZZ_ASSERT(best >= 0 && isfinite(best_v));
        rf_constraint_accept(c, best);
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    if (size < 2) {
        return 0;
    }
    const struct rf_vocab_index *vocab = shared_vocab();
    static const struct rf_chat_specials formats[3] = {
        {.format = RF_CHAT_QWEN4,
         .qwen4 = {.think = SP_THINK,
                   .think_end = SP_THINK_END,
                   .call = SP_CALL,
                   .call_end = SP_CALL_END,
                   .turn_ends = {SP_IM_END, -1, -1}}},
        {.format = RF_CHAT_INKLING,
         .inkling = {.header = SP_INK_HDR,
                     .thinking = SP_INK_THINK,
                     .text = SP_INK_TEXT,
                     .tool = SP_INK_TOOL,
                     .end = SP_INK_END,
                     .eos = SP_INK_EOS,
                     .others = {-1, -1, -1}}},
        {.format = RF_CHAT_NEMOCHONK,
         .nemochonk = {.think = SP_NEMO_THINK,
                       .think_end = SP_NEMO_THINK_END,
                       .call = SP_NEMO_CALL,
                       .args = SP_NEMO_ARGS,
                       .turn_ends = {SP_NEMO_EOS, -1, -1}}},
    };
    static const int32_t eos_ids[3] = {SP_IM_END, SP_INK_EOS, SP_NEMO_EOS};

    const uint8_t flags = data[0];
    const size_t fi = flags % 3U;
    const bool starts_think = (flags & 4U) != 0;
    const bool strict = (flags & 8U) != 0;
    const bool as_tool = (flags & 16U) != 0;

    /* Split remaining input into JSON schema/tools + token-driver bytes on NUL if present */
    const uint8_t *body = data + 1;
    const size_t body_len = size - 1;
    const uint8_t *sep = memchr(body, 0, body_len);
    const size_t json_len = sep != nullptr ? (size_t)(sep - body) : body_len;
    const uint8_t *drive = sep != nullptr ? sep + 1 : body;
    const size_t drive_len = sep != nullptr ? body_len - json_len - 1 : body_len;

    struct rf_json_doc doc = {0};
    if (!rf_json_parse((const char *)body, json_len, &doc, nullptr, 0)) {
        return 0;
    }

    char err[128] = "";
    struct rf_constraint *c = nullptr;
    bool ok = false;
    if (as_tool) {
        const char *forced = nullptr;
        size_t forced_len = 0;
        if ((flags & 32U) != 0 && doc.root->type == RF_JSON_ARRAY && doc.root->first != nullptr) {
            const struct rf_json *fn = rf_json_get(doc.root->first, "function");
            const struct rf_json *nm = rf_json_get(
                fn != nullptr && fn->type == RF_JSON_OBJECT ? fn : doc.root->first, "name");
            if (nm != nullptr && nm->type == RF_JSON_STRING) {
                forced = nm->text;
                forced_len = nm->length;
            }
        }
        ok = rf_constraint_create_tool(vocab, &formats[fi], eos_ids[fi], starts_think, doc.root,
                                       forced, forced_len, &c, err, sizeof err);
    } else {
        ok = rf_constraint_create_json(vocab, &formats[fi], eos_ids[fi], starts_think, doc.root,
                                       strict, &c, err, sizeof err);
    }
    if (ok) {
        FUZZ_ASSERT(c != nullptr);
        step_constraint(c, drive, drive_len);
        rf_constraint_free(c);
    } else {
        FUZZ_ASSERT(c == nullptr);
    }
    rf_json_free(&doc);
    return 0;
}
