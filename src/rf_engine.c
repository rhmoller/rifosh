#include "rf_engine.h"

#include "rf_chat.h"
#include "rf_draft.h"
#include "rf_forward.h"
#include "rf_gguf.h"
#include "rf_model.h"
#include "rf_qwen4.h"
#include "rf_qwen4_forward.h"
#include "rf_qwen4_spec.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool fail(char *error, size_t error_size, const char *message)
{
    (void)snprintf(error, error_size, "%s", message);
    return false;
}

static int32_t find(const struct rf_tokenizer *t, const char *text)
{
    return rf_tokenizer_find(t, text, strlen(text));
}

static bool inkling_specials(struct rf_engine *e)
{
    const struct rf_tokenizer *t = &e->tokenizer;
    struct rf_chat_specials *sp = &e->specials;
    *sp = (struct rf_chat_specials){.format = RF_CHAT_INKLING,
                                    .header = find(t, "<|message_model|>"),
                                    .thinking = find(t, "<|content_thinking|>"),
                                    .text = find(t, "<|content_text|>"),
                                    .tool = find(t, "<|content_invoke_tool_json|>"),
                                    .end = find(t, "<|end_message|>"),
                                    .eos = find(t, "<|content_model_end_sampling|>"),
                                    .others = {find(t, "<|message_user|>"),
                                               find(t, "<|message_system|>"),
                                               find(t, "<|message_tool|>")}};
    return sp->header >= 0 && sp->thinking >= 0 && sp->text >= 0 && sp->tool >= 0 && sp->end >= 0 &&
           sp->eos >= 0;
}

static bool qwen4_specials(struct rf_engine *e)
{
    const struct rf_tokenizer *t = &e->tokenizer;
    struct rf_chat_specials *sp = &e->specials;
    *sp = (struct rf_chat_specials){
        .format = RF_CHAT_QWEN4,
        .think = find(t, "<think>"),
        .think_end = find(t, "</think>"),
        .call = find(t, "<tool_call>"),
        .call_end = find(t, "</tool_call>"),
        .turn_ends = {find(t, "<|im_end|>"), find(t, "<|endoftext|>"), find(t, "<|im_start|>")}};
    return sp->think >= 0 && sp->think_end >= 0 && sp->call >= 0 && sp->call_end >= 0 &&
           sp->turn_ends[0] >= 0 && sp->turn_ends[1] >= 0 && sp->turn_ends[2] >= 0;
}

/* Whether the file's general.architecture is qwen4exp. */
static bool is_qwen4(const char *path, char *error, size_t error_size, bool *qwen4)
{
    struct rf_gguf gguf;
    if (!rf_gguf_open(path, &gguf, error, error_size)) {
        return false;
    }
    struct rf_gguf_string arch = {0};
    *qwen4 = rf_gguf_get_string(&gguf, "general.architecture", &arch) &&
             rf_gguf_string_eq(arch, "qwen4exp");
    rf_gguf_free(&gguf);
    return true;
}

static bool open_inkling(struct rf_engine *e, char *error, size_t error_size)
{
    if (!rf_model_load(e->o.model, &e->m, error, error_size)) {
        return false;
    }
    e->gguf = &e->m->gguf;
    e->vocab = RF_VOCAB;
    if (!rf_tokenizer_load(e->gguf, &e->tokenizer, error, error_size)) {
        return false;
    }
    if (!inkling_specials(e)) {
        return fail(error, error_size, "the model's chat tokens are missing");
    }
    if (e->o.draft != nullptr && !rf_draft_model_load(e->o.draft, &e->dm, error, error_size)) {
        return false;
    }
    const struct rf_forward_options fo = {.max_context = e->o.context,
                                          .features = e->dm != nullptr,
                                          .feature_visits = {5, 23, 41, RF_VISITS}};
    if (!rf_forward_create(e->m, &fo, &e->f) ||
        (e->dm != nullptr && !rf_draft_create(e->dm, e->m, e->o.context, &e->d))) {
        return fail(error, error_size, "cannot set up the forward pass");
    }
    e->drafter = e->d != nullptr;
    e->reply_header = e->specials.header;
    e->sequences = 1;
    return true;
}

static bool open_qwen4(struct rf_engine *e, char *error, size_t error_size)
{
    if (!rf_qwen4_load(e->o.model, &e->q, error, error_size)) {
        return false;
    }
    if (e->o.draft != nullptr && !rf_qwen4_load_mtp(e->q, e->o.draft, error, error_size)) {
        return false;
    }
    e->gguf = &e->q->gguf;
    e->vocab = RF_QWEN4_VOCAB;
    if (!rf_tokenizer_load(e->gguf, &e->tokenizer, error, error_size)) {
        return false;
    }
    if (!qwen4_specials(e)) {
        return fail(error, error_size, "the model's chat tokens are missing");
    }
    const bool drafter = e->q->mtp != nullptr;
    const struct rf_qwen4_forward_options fo = {.max_context = e->o.context,
                                                .drafter = drafter,
                                                .rewind = drafter,
                                                .snapshot = true,
                                                .sequences = e->o.sequences};
    if (!rf_qwen4_forward_create(e->q, &fo, &e->qf)) {
        return fail(error, error_size, "cannot set up the forward pass");
    }
    e->drafter = drafter;
    e->snapshots = true;
    e->sequences = rf_qwen4_forward_sequences(e->qf);
    e->reply_header = e->specials.turn_ends[2]; /* <|im_start|> */
    return true;
}

void rf_engine_draft_settings(bool qwen4, uint32_t *n_draft, float *p_min)
{
    if (*n_draft == 0) {
        *n_draft = qwen4 ? RF_QWEN4_SPEC_N_DRAFT : RF_SPEC_N_DRAFT;
    }
    if (qwen4 && *n_draft > RF_QWEN4_DRAFT_MAX) {
        *n_draft = RF_QWEN4_DRAFT_MAX;
    }
    if (*p_min < 0.0f) {
        *p_min = qwen4 ? RF_QWEN4_SPEC_P_MIN : RF_SPEC_P_MIN;
    }
}

bool rf_engine_open(const struct rf_engine_options *o, struct rf_engine *e, char *error,
                    size_t error_size)
{
    *e = (struct rf_engine){.o = *o};
    bool qwen4 = false;
    if (!is_qwen4(o->model, error, error_size, &qwen4)) {
        return false;
    }
    rf_engine_draft_settings(qwen4, &e->o.n_draft, &e->o.p_min);
    const bool ok = qwen4 ? open_qwen4(e, error, error_size) : open_inkling(e, error, error_size);
    uint64_t eos = 0;
    if (ok && rf_gguf_get_uint(e->gguf, "tokenizer.ggml.eos_token_id", &eos)) {
        e->eos = (int32_t)eos;
    } else if (ok) {
        e->eos = qwen4 ? e->specials.turn_ends[0] : e->specials.eos;
    }
    if (!ok) {
        rf_engine_close(e);
    }
    return ok;
}

void rf_engine_close(struct rf_engine *e)
{
    rf_draft_free(e->d);
    rf_forward_free(e->f);
    rf_draft_model_free(e->dm);
    rf_qwen4_forward_free(e->qf);
    rf_tokenizer_free(&e->tokenizer);
    rf_model_free(e->m);
    rf_qwen4_free(e->q);
    *e = (struct rf_engine){0};
}

uint32_t rf_engine_position(const struct rf_engine *e)
{
    return e->qf != nullptr ? rf_qwen4_forward_position(e->qf) : rf_forward_position(e->f);
}

bool rf_engine_use(struct rf_engine *e, uint32_t i)
{
    return e->qf != nullptr ? rf_qwen4_forward_use(e->qf, i) : i == 0;
}

bool rf_engine_draft_in_step(const struct rf_engine *e)
{
    return e->d == nullptr || rf_draft_position(e->d) == rf_forward_position(e->f);
}

bool rf_engine_reset(struct rf_engine *e)
{
    return e->qf != nullptr ? rf_qwen4_forward_reset(e->qf) : rf_forward_reset(e->f);
}

static_assert((unsigned)RF_SNAPSHOT_HEAD < (unsigned)RF_QWEN4_SNAPSHOTS,
              "a Qwen4 sequence keeps each kind");

bool rf_engine_save(struct rf_engine *e, enum rf_engine_snapshot which)
{
    return e->qf != nullptr && rf_qwen4_forward_save(e->qf, (uint32_t)which);
}

bool rf_engine_restore(struct rf_engine *e, enum rf_engine_snapshot which)
{
    return e->qf != nullptr && rf_qwen4_forward_restore(e->qf, (uint32_t)which);
}

uint32_t rf_engine_saved(const struct rf_engine *e, enum rf_engine_snapshot which)
{
    return e->qf != nullptr ? rf_qwen4_forward_saved(e->qf, (uint32_t)which) : UINT32_MAX;
}

bool rf_engine_clone(struct rf_engine *e, uint32_t from)
{
    return e->qf != nullptr && rf_qwen4_forward_clone(e->qf, from);
}

bool rf_engine_prefill(struct rf_engine *e, const int32_t *tokens, uint32_t n, float *logits,
                       int32_t *argmax)
{
    if (e->qf != nullptr) {
        return n == 0 || rf_qwen4_forward_prompt(e->qf, tokens, n, logits, argmax);
    }
    for (uint32_t at = 0; at < n;) {
        const uint32_t k = n - at < RF_PREFILL_MAX ? n - at : RF_PREFILL_MAX;
        const bool last = at + k == n;
        if (!rf_forward_prefill(e->f, tokens + at, k, last ? logits : nullptr,
                                last ? argmax : nullptr)) {
            return false;
        }
        at += k;
    }
    return true;
}

bool rf_engine_step(struct rf_engine *e, int32_t token, float *logits, int32_t *argmax)
{
    if (e->qf != nullptr) {
        return rf_qwen4_forward_batch(e->qf, &token, 1, logits, argmax);
    }
    return rf_forward_batch(e->f, &token, 1, logits, argmax);
}

bool rf_engine_speculate(struct rf_engine *e, const int32_t *prompt, size_t n_prompt,
                         uint32_t steps, rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats)
{
    if (!e->drafter) {
        return false;
    }
    if (e->qf != nullptr) {
        return rf_qwen4_spec_generate(e->qf, prompt, n_prompt, steps, e->o.n_draft, e->o.p_min,
                                      emit, ctx, stats);
    }
    return rf_spec_generate(e->f, e->d, prompt, n_prompt, steps, e->o.n_draft, e->o.p_min, emit,
                            ctx, stats);
}
