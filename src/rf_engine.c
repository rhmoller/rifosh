/*
 * The engine (rf_engine.h): picks the model family by the file's general.architecture, among
 * those the caller names, and hands each call to it (rf_engine_model.h).
 */
#include "rf_engine.h"
#include "rf_engine_model.h"

#include "rf_gguf.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The family of this architecture among the list's (it ends with a null), or null. */
static const struct rf_engine_model *model_named(const struct rf_engine_model *const *models,
                                                 const char *architecture, size_t n)
{
    for (size_t i = 0; models[i] != nullptr; i++) {
        if (strlen(models[i]->architecture) == n &&
            memcmp(models[i]->architecture, architecture, n) == 0) {
            return models[i];
        }
    }
    return nullptr;
}

/* The families' architectures into out (size bytes, cut short if need be): "a, b", or
 * "no model" for a list of none. */
static void list_models(const struct rf_engine_model *const *models, char *out, size_t size)
{
    size_t at = 0;
    for (size_t i = 0; models[i] != nullptr || i == 0; i++) {
        const bool none = models[i] == nullptr;
        const char *parts[2] = {i > 0 ? ", " : "", none ? "no model" : models[i]->architecture};
        for (size_t j = 0; j < 2; j++) {
            const size_t n = strlen(parts[j]);
            const size_t room = size - 1 - at;
            const size_t k = n < room ? n : room;
            memcpy(out + at, parts[j], k);
            at += k;
        }
        if (none) {
            break;
        }
    }
    out[at] = '\0';
}

/* The family that runs the file at path, or null with a message. */
static const struct rf_engine_model *model_of(const struct rf_engine_model *const *models,
                                              const char *path, char *error, size_t error_size)
{
    struct rf_gguf gguf;
    if (!rf_gguf_open(path, &gguf, error, error_size)) {
        return nullptr;
    }
    struct rf_gguf_string arch = {0};
    const bool named = rf_gguf_get_string(&gguf, "general.architecture", &arch);
    const struct rf_engine_model *model =
        named ? model_named(models, arch.data, arch.size) : nullptr;
    if (!named) {
        (void)snprintf(error, error_size, "the file names no general.architecture");
    } else if (model == nullptr) {
        char runs[256];
        list_models(models, runs, sizeof runs);
        const int shown = arch.size < 64 ? (int)arch.size : 64; /* a name, not the file's bytes */
        (void)snprintf(error, error_size, "architecture %.*s: rifosh runs %s", shown, arch.data,
                       runs);
    }
    rf_gguf_free(&gguf);
    return model;
}

/* rf_engine_options' n_draft and p_min, the family's defaults in place of 0 and below 0. */
static void draft_settings(const struct rf_engine_model *model, uint32_t *n_draft, float *p_min)
{
    if (*n_draft == 0) {
        *n_draft = model->n_draft;
    }
    if (model->n_draft_max != 0 && *n_draft > model->n_draft_max) {
        *n_draft = model->n_draft_max;
    }
    if (*p_min < 0.0f) {
        *p_min = model->p_min;
    }
}

bool rf_engine_open(const struct rf_engine_model *const *families,
                    const struct rf_engine_options *o, struct rf_engine *e, char *error,
                    size_t error_size)
{
    *e = (struct rf_engine){.o = *o};
    e->model = model_of(families, o->model, error, error_size);
    if (e->model == nullptr) {
        return false;
    }
    if (!e->model->open(e, error, error_size)) {
        rf_engine_close(e);
        return false;
    }
    /* after the family's open, which may have set those of the drafter it found */
    draft_settings(e->model, &e->o.n_draft, &e->o.p_min);
    uint64_t eos = 0;
    if (rf_gguf_get_uint(e->gguf, "tokenizer.ggml.eos_token_id", &eos)) {
        e->eos = (int32_t)eos;
    }
    return true;
}

void rf_engine_close(struct rf_engine *e)
{
    rf_tokenizer_free(&e->tokenizer);
    if (e->model != nullptr) {
        e->model->close(e->impl);
    }
    *e = (struct rf_engine){0};
}

uint32_t rf_engine_position(const struct rf_engine *e)
{
    return e->model->position(e->impl);
}

bool rf_engine_use(struct rf_engine *e, uint32_t i)
{
    return e->model->use != nullptr ? e->model->use(e->impl, i) : i == 0;
}

bool rf_engine_reset(struct rf_engine *e)
{
    return e->model->reset(e->impl);
}

bool rf_engine_save(struct rf_engine *e, enum rf_engine_snapshot which)
{
    return e->model->save != nullptr && e->model->save(e->impl, which);
}

bool rf_engine_restore(struct rf_engine *e, enum rf_engine_snapshot which)
{
    return e->model->restore != nullptr && e->model->restore(e->impl, which);
}

uint32_t rf_engine_saved(const struct rf_engine *e, enum rf_engine_snapshot which)
{
    return e->model->saved != nullptr ? e->model->saved(e->impl, which) : UINT32_MAX;
}

bool rf_engine_clone(struct rf_engine *e, uint32_t from)
{
    return e->model->clone != nullptr && e->model->clone(e->impl, from);
}

bool rf_engine_prefill(struct rf_engine *e, const int32_t *tokens, uint32_t n, float *logits,
                       int32_t *argmax)
{
    return n > 0 && e->model->prefill(e->impl, tokens, n, logits, argmax);
}

bool rf_engine_step(struct rf_engine *e, int32_t token, float *logits, int32_t *argmax)
{
    return e->model->step(e->impl, token, logits, argmax);
}

/* rf_spec_run over the family's model and drafter, with at most its drafter's drafts a round. */
static bool speculate(struct rf_engine *e, const int32_t *prompt, size_t n_prompt, uint32_t steps,
                      const struct rf_spec_sampler *sampler, rf_emit_fn emit, void *ctx,
                      struct rf_spec_stats *stats)
{
    struct rf_spec_model m;
    *stats = (struct rf_spec_stats){0};
    if (!e->model->spec(e->impl, &m)) {
        return false;
    }
    const uint32_t n_draft = e->o.n_draft < m.n_draft_max ? e->o.n_draft : m.n_draft_max;
    return rf_spec_run(&m, prompt, n_prompt, steps, n_draft, e->o.p_min, sampler, emit, ctx, stats);
}

bool rf_engine_speculate(struct rf_engine *e, const int32_t *prompt, size_t n_prompt,
                         uint32_t steps, rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats)
{
    *stats = (struct rf_spec_stats){0};
    return e->drafter && speculate(e, prompt, n_prompt, steps, nullptr, emit, ctx, stats);
}

bool rf_engine_speculate_sampled(struct rf_engine *e, const int32_t *prompt, size_t n_prompt,
                                 uint32_t steps, const struct rf_spec_sampler *sampler,
                                 rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats)
{
    *stats = (struct rf_spec_stats){0};
    return e->sample_rows > 0 && sampler != nullptr &&
           speculate(e, prompt, n_prompt, steps, sampler, emit, ctx, stats);
}
