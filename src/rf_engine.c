/*
 * The engine (rf_engine.h): picks the model family by the file's general.architecture, among
 * those the caller names, and hands each call to it (rf_engine_model.h).
 */
#include "rf_engine.h"
#include "rf_engine_model.h"

#include "rf_gguf.h"
#include "rf_image.h"
#include "rf_kvcache.h"
#include "rf_safetensors.h"
#include "rf_sample.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"
#include "rf_video.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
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

/* The family that runs the file (GGUF) or directory (HF EXL3) at path, or null with a message. */
static const struct rf_engine_model *model_of(const struct rf_engine_model *const *models,
                                              const char *path, char *error, size_t error_size)
{
    if (rf_st_is_model_dir(path)) {
        char arch[64] = {0};
        if (!rf_st_probe_architecture(path, arch, sizeof arch, error, error_size)) {
            return nullptr;
        }
        const struct rf_engine_model *model = model_named(models, arch, strlen(arch));
        if (model == nullptr) {
            char runs[256];
            list_models(models, runs, sizeof runs);
            (void)snprintf(error, error_size, "architecture %s: rifosh runs %s", arch, runs);
        }
        return model;
    }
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
    if (o->mmproj != nullptr && e->model->encode_image == nullptr) {
        (void)snprintf(error, error_size, "architecture %s does not support vision yet",
                       e->model->architecture);
        e->model = nullptr;
        return false;
    }
    if (!e->model->open(e, error, error_size)) {
        rf_engine_close(e);
        return false;
    }
    e->architecture = e->model->architecture;
    /* after the family's open, which may have set those of the drafter it found */
    draft_settings(e->model, &e->o.n_draft, &e->o.p_min);
    if (e->default_min_p == 0.0f) {
        e->default_min_p = e->model->default_min_p;
    }
    e->prefill_step = e->model->prefill_step;
    e->batch_max = e->model->step_batch != nullptr ? e->model->batch_max : 0;
    e->cheap_verify = e->model->cheap_verify;
    e->reasoning = e->model->reasoning;
    e->video_template = e->model->video_template;
    e->video =
        e->vision && e->model->encode_video_pair != nullptr && e->video_template != RF_VIDEO_NONE;
    e->state_io = e->model->save_state != nullptr && e->model->load_state != nullptr;
    uint64_t eos = 0;
    if (e->gguf != nullptr && rf_gguf_get_uint(e->gguf, "tokenizer.ggml.eos_token_id", &eos)) {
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

struct rf_engine_caps rf_engine_probe_caps(const struct rf_engine_model *const *families,
                                           const char *path)
{
    if (families == nullptr || path == nullptr) {
        return (struct rf_engine_caps){0};
    }
    char ignored[128];
    const struct rf_engine_model *model = model_of(families, path, ignored, sizeof ignored);
    if (model == nullptr) {
        return (struct rf_engine_caps){0};
    }
    return (struct rf_engine_caps){
        .reasoning = model->reasoning,
        .video_template =
            model->encode_video_pair != nullptr ? model->video_template : RF_VIDEO_NONE,
    };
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

bool rf_engine_save_state(struct rf_engine *e, struct rf_kvcache_io *io)
{
    return e->state_io && io != nullptr && e->model->save_state(e->impl, io);
}

bool rf_engine_load_state(struct rf_engine *e, struct rf_kvcache_io *io, uint32_t *pos_out)
{
    return e->state_io && io != nullptr && pos_out != nullptr &&
           e->model->load_state(e->impl, io, pos_out);
}

bool rf_engine_prefill(struct rf_engine *e, const int32_t *tokens, uint32_t n, float *logits,
                       int32_t *argmax)
{
    return n > 0 && e->model->prefill(e->impl, tokens, n, logits, argmax);
}

void rf_vision_image_free(struct rf_vision_image *img)
{
    free(img->embd);
    *img = (struct rf_vision_image){0};
}

static bool finish_vision_encode(bool ok, bool did_cancel, struct rf_vision_image *out,
                                 bool *cancelled)
{
    if (!ok) {
        rf_vision_image_free(out);
        return false;
    }
    if (did_cancel) {
        rf_vision_image_free(out);
        if (cancelled != nullptr) {
            *cancelled = true;
        }
        return true;
    }
    const size_t total = (size_t)out->n_tokens * out->embd_dim;
    if (out->embd == nullptr || total == 0) {
        rf_vision_image_free(out);
        return false;
    }
    for (size_t i = 0; i < total; i++) {
        if (!isfinite(out->embd[i])) {
            rf_vision_image_free(out);
            return false;
        }
    }
    return true;
}

bool rf_engine_encode_image(struct rf_engine *e, const struct rf_image_rgb *img,
                            rf_encode_progress_fn progress, void *ctx, struct rf_vision_image *out,
                            bool *cancelled)
{
    if (out != nullptr) {
        *out = (struct rf_vision_image){0};
    }
    if (cancelled != nullptr) {
        *cancelled = false;
    }
    if (!e->vision || e->model->encode_image == nullptr || img == nullptr || out == nullptr) {
        return false;
    }
    bool did_cancel = false;
    const bool ok = e->model->encode_image(e->impl, img, progress, ctx, out, &did_cancel);
    return finish_vision_encode(ok, did_cancel, out, cancelled);
}

bool rf_engine_encode_video_pair(struct rf_engine *e, const struct rf_image_rgb *frame0,
                                 const struct rf_image_rgb *frame1, rf_encode_progress_fn progress,
                                 void *ctx, struct rf_vision_image *out, bool *cancelled)
{
    if (out != nullptr) {
        *out = (struct rf_vision_image){0};
    }
    if (cancelled != nullptr) {
        *cancelled = false;
    }
    if (!e->video || e->model->encode_video_pair == nullptr || frame0 == nullptr ||
        frame1 == nullptr || out == nullptr) {
        return false;
    }
    bool did_cancel = false;
    const bool ok =
        e->model->encode_video_pair(e->impl, frame0, frame1, progress, ctx, out, &did_cancel);
    return finish_vision_encode(ok, did_cancel, out, cancelled);
}

bool rf_engine_prefill_chunks(struct rf_engine *e, const struct rf_prefill_chunk *chunks,
                              size_t n_chunks, float *logits, int32_t *argmax)
{
    if (chunks == nullptr || n_chunks == 0) {
        return false;
    }
    bool any_embd = false;
    for (size_t i = 0; i < n_chunks; i++) {
        if (chunks[i].n == 0 || (chunks[i].tokens == nullptr) == (chunks[i].embd == nullptr)) {
            return false;
        }
        if (chunks[i].embd != nullptr) {
            any_embd = true;
        }
    }
    if (!any_embd && n_chunks == 1) {
        return e->model->prefill(e->impl, chunks[0].tokens, chunks[0].n, logits, argmax);
    }
    if (e->model->prefill_chunks != nullptr) {
        return e->model->prefill_chunks(e->impl, chunks, n_chunks, logits, argmax);
    }
    if (any_embd && e->model->prefill_embd == nullptr) {
        return false;
    }
    for (size_t i = 0; i < n_chunks; i++) {
        const bool last = i + 1 == n_chunks;
        float *lo = last ? logits : nullptr;
        int32_t *am = last ? argmax : nullptr;
        const bool ok = chunks[i].embd != nullptr
                            ? e->model->prefill_embd(e->impl, &chunks[i], lo, am)
                            : e->model->prefill(e->impl, chunks[i].tokens, chunks[i].n, lo, am);
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool rf_engine_step(struct rf_engine *e, int32_t token, float *logits, int32_t *argmax)
{
    return e->model->step(e->impl, token, logits, argmax);
}

bool rf_engine_step_batch(struct rf_engine *e, const struct rf_batch_slot *slots, uint32_t n_slots)
{
    if (e->model->step_batch == nullptr || e->batch_max == 0 || slots == nullptr || n_slots == 0) {
        return false;
    }
    uint32_t total = 0;
    for (uint32_t i = 0; i < n_slots; i++) {
        if (slots[i].seq >= e->sequences || slots[i].n == 0 || slots[i].tokens == nullptr ||
            slots[i].n > e->batch_max - total) {
            return false;
        }
        for (uint32_t j = 0; j < i; j++) {
            if (slots[j].seq == slots[i].seq) {
                return false;
            }
        }
        total += slots[i].n;
    }
    return e->model->step_batch(e->impl, slots, n_slots);
}

bool rf_engine_spec_model(struct rf_engine *e, struct rf_spec_model *m)
{
    const int32_t *hist = e->lookup_tokens;
    const size_t n_hist = e->n_lookup_tokens;
    e->lookup_tokens = nullptr;
    e->n_lookup_tokens = 0;
    if (!e->drafter || !e->model->spec(e->impl, m)) {
        return false;
    }
    if (hist != nullptr && n_hist > 0) {
        m->lookup_tokens = hist;
        m->n_lookup_tokens = n_hist;
    }
    return true;
}

void rf_engine_set_lookup_history(struct rf_engine *e, const int32_t *tokens, size_t n)
{
    e->lookup_tokens = tokens;
    e->n_lookup_tokens = n;
}

void rf_engine_set_screen_margin(struct rf_engine *e, float margin)
{
    if (e->model->set_screen_margin != nullptr) {
        e->model->set_screen_margin(e->impl, margin);
    }
}

void rf_engine_set_sparse_logits(struct rf_engine *e, struct rf_sparse_logits *out)
{
    if (e->model->set_sparse_logits != nullptr) {
        e->model->set_sparse_logits(e->impl, out);
    }
}

static float screen_margin_for(const struct rf_spec_sampler *sampler)
{
    if (sampler == nullptr || sampler->constrained) {
        return NAN;
    }
    const struct rf_sample_params p = sampler->p;
    if (p.temperature > 0.0f && p.min_p > 0.0f && p.min_p <= 1.0f && p.top_p >= 1.0f &&
        p.top_k == 0 && p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f) {
        return logf(p.min_p) - 1e-2f;
    }
    return NAN;
}

/* rf_spec_run over the family's model and drafter, with at most its drafter's drafts a round. */
static bool speculate(struct rf_engine *e, const int32_t *prompt, size_t n_prompt, uint32_t steps,
                      const struct rf_spec_sampler *sampler, rf_emit_fn emit, void *ctx,
                      struct rf_spec_stats *stats)
{
    struct rf_spec_model m;
    *stats = (struct rf_spec_stats){0};
    const int32_t *hist = e->lookup_tokens;
    const size_t n_hist = e->n_lookup_tokens;
    e->lookup_tokens = nullptr;
    e->n_lookup_tokens = 0;
    if (!e->model->spec(e->impl, &m)) {
        return false;
    }
    if (hist != nullptr && n_hist > 0) {
        m.lookup_tokens = hist;
        m.n_lookup_tokens = n_hist;
    } else if (n_prompt >= 4) {
        m.lookup_tokens = prompt;
        m.n_lookup_tokens = n_prompt;
    }
    const uint32_t n_draft = e->o.n_draft < m.n_draft_max ? e->o.n_draft : m.n_draft_max;
    const float margin = screen_margin_for(sampler);
    if (isfinite(margin)) {
        rf_engine_set_screen_margin(e, margin);
    }
    const bool ok =
        rf_spec_run(&m, prompt, n_prompt, steps, n_draft, e->o.p_min, sampler, emit, ctx, stats);
    if (isfinite(margin)) {
        rf_engine_set_screen_margin(e, NAN);
    }
    return ok;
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
