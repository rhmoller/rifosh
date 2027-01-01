#ifndef RF_ENGINE_H
#define RF_ENGINE_H

/*
 * A model behind the server, of a family chosen by the file's general.architecture from the
 * families the caller names (rf_engine_model.h says what a family is; rf_families.h lists the
 * ones rifosh runs). The engine holds the model, its tokenizer, its chat format and its
 * sequences: tokens go in at the next positions, logits or the argmax come out. A sequence goes
 * back only to a snapshot (where the family keeps them) or to the start: a model's state
 * cannot simply be cut back where it has recurrent layers.
 *
 * Nothing here or in rf_engine.c is of one model or needs a GPU: a family brings both.
 */

#include "rf_chat.h"
#include "rf_gguf.h"
#include "rf_image.h"
#include "rf_kvcache.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"
#include "rf_video.h"

#include <stddef.h>
#include <stdint.h>

/* The most a command line may ask of any family. A family refuses a context past what it
 * holds, and n_draft is cut to its own most. */
enum {
    RF_ENGINE_CONTEXT_MAX = 1 << 20, /* tokens */
    RF_ENGINE_DRAFT_MAX = 15         /* drafts a round */
};

struct rf_engine_options {
    const char *model;
    const char *draft;         /* or null: the family's drafter */
    const char *mmproj;        /* or null: the family's vision projector */
    uint32_t image_max_tokens; /* 0: the family's default cap */
    uint32_t context;          /* tokens */
    /* drafts a round, at most, and the drafter's least probability for one: 0 and below 0
     * for the drafter's defaults, the best measured (each family's rf_engine_model); n_draft is
     * cut to the family's most and its drafter's */
    uint32_t n_draft;
    float p_min;
    /* sequences held at once (rf_engine_use), 0 meaning 1 */
    uint32_t sequences;
    /* For measuring (rifosh generate); a family without one refuses it. llama.cpp's rounding of
     * the products' inputs (both); two-tier attention, this many keys a query, and its tail
     * (a family's forward options say what they do). */
    bool llama_rounding;
    uint32_t tier_top;
    bool tier_tail;
};

struct rf_engine_model;

/* OpenRouter-style reasoning metadata for /v1/models (supported_efforts == nullptr when the
 * family does not expose reasoning effort levels). */
struct rf_engine_reasoning {
    const char *const *supported_efforts; /* null-terminated effort names, or null */
    const char *default_effort;           /* default effort name when omitted, or null */
    bool default_enabled;                 /* reasoning on by default */
    bool mandatory;                       /* reasoning cannot be disabled */
};

/* Static family capabilities probed from a GGUF header without loading weights. */
struct rf_engine_caps {
    struct rf_engine_reasoning reasoning;
    enum rf_video_template video_template; /* RF_VIDEO_NONE when video is unsupported */
};

struct rf_engine {
    /* read-only for the caller */
    const char *architecture; /* general.architecture of the loaded family */
    uint32_t vocab;           /* token ids are below it; logits hold this many */
    int32_t eos;              /* tokenizer.ggml.eos_token_id: the end of a completion */
    const struct rf_gguf *gguf;
    struct rf_tokenizer tokenizer;
    struct rf_chat_specials specials;
    bool drafter; /* greedy generation may go through rf_engine_speculate */
    /* Sampled generation may go through rf_engine_speculate_sampled, whose scratch is this
     * many rows of logits; 0 if it may not (no drafter). */
    uint32_t sample_rows;
    bool snapshots; /* rf_engine_save keeps them */
    bool state_io;  /* rf_engine_save_state / rf_engine_load_state supported */
    bool vision;    /* an mmproj is loaded: rf_engine_encode_image works */
    bool video;     /* mmproj loaded + family supports video: encode_video_pair works */
    enum rf_video_template video_template;
    uint32_t vision_embd;  /* floats per encoded image row (0 without vision) */
    uint32_t sequences;    /* held at once: rf_engine_use's choice */
    uint32_t batch_max;    /* max total tokens per rf_engine_step_batch (0: unsupported) */
    bool cheap_verify;     /* dense model: batched verify costs ~1x plain decode */
    uint32_t prefill_step; /* preferred tokens per prefill step (0: server default) */
    int32_t reply_header;  /* the token that opens the model's turn in a chat prompt */
    float default_min_p;   /* family fallback min_p when GGUF omits general.sampling.min_p */
    struct rf_engine_reasoning reasoning;
    /* private */
    struct rf_engine_options o;
    const struct rf_engine_model *model; /* the family */
    void *impl;                          /* and its own state */
    const int32_t *lookup_tokens;        /* optional history for the next speculate call */
    size_t n_lookup_tokens;
};

/*
 * Loads the model (and the drafter) and sets up its forward pass, with the family among
 * `families` (a list that ends with a null) that runs the file's architecture. False with a
 * message, which names the families when none of them does.
 */
[[nodiscard]] bool rf_engine_open(const struct rf_engine_model *const *families,
                                  const struct rf_engine_options *o, struct rf_engine *e,
                                  char *error, size_t error_size);
void rf_engine_close(struct rf_engine *e);

/* Probes a GGUF file's general.architecture and returns its family's static capabilities
 * (reasoning metadata and video template), or a zeroed struct if unmatched. */
struct rf_engine_caps rf_engine_probe_caps(const struct rf_engine_model *const *families,
                                           const char *path);

/* The position the next token takes; with drafting, whether the drafter is there too. */
[[nodiscard]] uint32_t rf_engine_position(const struct rf_engine *e);

/*
 * Makes sequence i (below e->sequences) the current one: every call after is about it, and the
 * others stay as they are. False if there is no such sequence.
 */
[[nodiscard]] bool rf_engine_use(struct rf_engine *e, uint32_t i);

/* Back to position 0; the snapshot goes. */
[[nodiscard]] bool rf_engine_reset(struct rf_engine *e);

/* The snapshots a sequence keeps (e->snapshots): head (system + tools) plus a 3-slot turn ring. */
enum rf_engine_snapshot {
    RF_SNAPSHOT_REPLY, /* where the model's latest reply starts */
    RF_SNAPSHOT_HEAD,  /* where the prompt's first message (system prompt and tools) ends */
    RF_SNAPSHOT_TURN0, /* rolling earlier turn boundary */
    RF_SNAPSHOT_TURN1, /* rolling earlier turn boundary */
    RF_ENGINE_SNAPSHOTS
};

/*
 * A snapshot of the current sequence at its position (e->snapshots), replacing that kind's
 * before, and going back to it, while the position is at or past it and there was no reset
 * since; snapshots past it go. rf_engine_saved: its position, or UINT32_MAX for none.
 */
[[nodiscard]] bool rf_engine_save(struct rf_engine *e, enum rf_engine_snapshot which);
[[nodiscard]] bool rf_engine_restore(struct rf_engine *e, enum rf_engine_snapshot which);
[[nodiscard]] uint32_t rf_engine_saved(const struct rf_engine *e, enum rf_engine_snapshot which);

/* Makes the current sequence a copy of sequence `from` (e->snapshots): its tokens, state and
 * snapshots. */
[[nodiscard]] bool rf_engine_clone(struct rf_engine *e, uint32_t from);

/* Serializes or restores the current sequence's KV cache and recurrent state (e->state_io). */
[[nodiscard]] bool rf_engine_save_state(struct rf_engine *e, struct rf_kvcache_io *io);
[[nodiscard]] bool rf_engine_load_state(struct rf_engine *e, struct rf_kvcache_io *io,
                                        uint32_t *pos_out);

/* n >= 1 tokens at the next positions, in as many passes as it takes; the last one's logits
 * (e->vocab floats) or argmax out, each if not null. */
[[nodiscard]] bool rf_engine_prefill(struct rf_engine *e, const int32_t *tokens, uint32_t n,
                                     float *logits, int32_t *argmax);

/* Encoded image rows from rf_engine_encode_image. */
struct rf_vision_image {
    float *embd;       /* n_tokens * embd_dim floats, owned (rf_vision_image_free) */
    uint32_t n_tokens; /* embedding rows produced */
    uint32_t embd_dim; /* floats per row (e->vision_embd) */
    uint32_t grid_w;   /* merged grid width (for 3D M-RoPE; 0 if 1D/NoPE) */
    uint32_t grid_h;   /* merged grid height */
    uint32_t n_pos;    /* position advance (max(grid_w, grid_h) for M-RoPE, else n_tokens) */
};

void rf_vision_image_free(struct rf_vision_image *img);

/* Called between encoding steps (done of total). Return false to cancel encoding. */
typedef bool (*rf_encode_progress_fn)(void *ctx, uint32_t done, uint32_t total);

/*
 * Encodes a decoded RGB image with the loaded vision projector (e->vision) in steps, calling
 * progress (if non-null) between them. Returns true with *cancelled set if progress asked to
 * stop (then *out is empty); false on an encoding error.
 */
[[nodiscard]] bool rf_engine_encode_image(struct rf_engine *e, const struct rf_image_rgb *img,
                                          rf_encode_progress_fn progress, void *ctx,
                                          struct rf_vision_image *out, bool *cancelled);

/*
 * Encodes a temporal pair of video frames (frame0, frame1) with the loaded vision projector
 * (e->video) in steps. Same cancellation and non-finite validation contract as
 * rf_engine_encode_image.
 */
[[nodiscard]] bool rf_engine_encode_video_pair(struct rf_engine *e,
                                               const struct rf_image_rgb *frame0,
                                               const struct rf_image_rgb *frame1,
                                               rf_encode_progress_fn progress, void *ctx,
                                               struct rf_vision_image *out, bool *cancelled);

/* One chunk of a multimodal prefill: either text token ids or encoded image embedding rows. */
struct rf_prefill_chunk {
    const int32_t *tokens; /* text chunk: n token ids (non-null iff embd == nullptr) */
    const float *embd;     /* image chunk: n rows of e->vision_embd floats */
    uint32_t n;            /* tokens or rows (>= 1) */
    uint32_t grid_w;       /* image grid width (0 for text or 1D/NoPE) */
    uint32_t grid_h;       /* image grid height */
    uint32_t n_pos;        /* position advance (0 means n) */
};

/* Prefills a sequence of text and/or image-embedding chunks, returning the last token's logits
 * or argmax (each if non-null). */
[[nodiscard]] bool rf_engine_prefill_chunks(struct rf_engine *e,
                                            const struct rf_prefill_chunk *chunks, size_t n_chunks,
                                            float *logits, int32_t *argmax);

/* One sequence's slice in a multi-sequence batched step (rf_engine_step_batch). */
struct rf_batch_slot {
    const int32_t *tokens; /* n >= 1 tokens at seq's next consecutive positions */
    float *logits;         /* optional host output [(last_only ? 1 : n) * e->vocab] */
    int32_t *argmax;       /* optional host argmax [last_only ? 1 : n] */
    uint32_t seq;          /* engine sequence index [0..e->sequences) */
    uint32_t n;            /* tokens to run for this sequence */
    bool last_only;        /* true: write logits/argmax for last token only; false: all n */
};

/* One token: rf_engine_prefill of one, without the batching. */
[[nodiscard]] bool rf_engine_step(struct rf_engine *e, int32_t token, float *logits,
                                  int32_t *argmax);

/* Multi-sequence batched forward pass (sum of slots[i].n <= e->batch_max). Advances each
 * distinct sequence by slots[i].n tokens in one shared weight pass. False if unsupported, on
 * bad arguments, or on a model error. */
[[nodiscard]] bool rf_engine_step_batch(struct rf_engine *e, const struct rf_batch_slot *slots,
                                        uint32_t n_slots);

/* Populates `m` with the family's speculative model hooks (using the current sequence) and
 * returns true if drafting is enabled. Consumes any pending rf_engine_set_lookup_history(). */
[[nodiscard]] bool rf_engine_spec_model(struct rf_engine *e, struct rf_spec_model *m);

/* Sets the full conversation token history for suffix-lookup drafting on the next
 * rf_engine_speculate* call (cleared after that call). */
void rf_engine_set_lookup_history(struct rf_engine *e, const int32_t *tokens, size_t n);

/* Sets the optional LM-head screening margin for sampled host-logit passes (finite <= 0 for
 * unconstrained min_p-only sampling; NaN disables screening). No-op if the model does not
 * screen. */
void rf_engine_set_screen_margin(struct rf_engine *e, float margin);

/* Sets an optional host buffer of sparse survivor logits (at least max(sample_rows, batch_max)
 * entries) populated on screened sampled passes instead of copying full-vocab dense logits. */
void rf_engine_set_sparse_logits(struct rf_engine *e, struct rf_sparse_logits *out);

/* Greedy generation with the drafter (e->drafter): rf_spec_run's contract. */
[[nodiscard]] bool rf_engine_speculate(struct rf_engine *e, const int32_t *prompt, size_t n_prompt,
                                       uint32_t steps, rf_emit_fn emit, void *ctx,
                                       struct rf_spec_stats *stats);

/* Sampled generation with the drafter (e->sample_rows > 0): rf_spec_run's, with a sampler. */
[[nodiscard]] bool rf_engine_speculate_sampled(struct rf_engine *e, const int32_t *prompt,
                                               size_t n_prompt, uint32_t steps,
                                               const struct rf_spec_sampler *sampler,
                                               rf_emit_fn emit, void *ctx,
                                               struct rf_spec_stats *stats);

#endif
