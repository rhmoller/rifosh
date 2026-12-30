#ifndef RF_SPEC_H
#define RF_SPEC_H

/*
 * Decoding with drafts, for any model with a drafter: the drafter proposes a few tokens after
 * the last committed one, the model checks them all in one batch, the longest prefix that
 * matches the model's own picks is kept, and the model's pick after it comes free. Because a
 * batch gives each token the same bits as one at a time, the tokens are exactly those of plain
 * decoding; the drafter only changes how many come out of each pass of the model.
 *
 * The loop is here once (rf_spec_run), over what it needs of a model (struct rf_spec_model):
 * rf_inkling_spec.h and rf_qwen4_spec.h give it theirs.
 */

#include "rf_sample.h"

#include <stddef.h>
#include <stdint.h>

/* Takes the next token; false to stop generating after it. */
typedef bool (*rf_emit_fn)(void *ctx, int32_t token);

/* Chooses the token at a position from its logits (the vocabulary's, which it may change);
 * returns a value outside [0, vocab) to fail the run (e.g. non-finite logits). */
typedef int32_t (*rf_pick_fn)(void *ctx, float *logits);

/* Verifies a sampled draft token against its sparse draft distribution `q` via lossless
 * rejection sampling; returns the accepted draft or a residual replacement token (outside
 * [0, vocab) on error) and sets *accepted accordingly. */
typedef int32_t (*rf_verify_fn)(void *ctx, float *logits, int32_t draft,
                                const struct rf_draft_dist *q, bool *accepted);

/* Multi-child lossless rejection sampling for tree verification (rf_sample_verify_tree). */
typedef int32_t (*rf_verify_tree_fn)(void *ctx, float *logits, const int32_t *drafts,
                                     const struct rf_draft_dist *qs, uint32_t n_drafts,
                                     int32_t *accepted_index);

/*
 * A sampler in the greedy pick's place, for drafting while sampling: `pick` is called once for
 * each token emitted (or bonus token after all drafts are accepted). When `verify` and `uniform`
 * are also provided and the model exposes `draft_sample`, rf_spec_run uses lossless speculative
 * rejection sampling instead of exact-match verification. logits is scratch for a round's rows:
 * as many times the vocabulary as a batch has tokens.
 */
struct rf_spec_sampler {
    rf_pick_fn pick;
    rf_verify_fn verify;           /* optional: lossless rejection sampling (null -> exact match) */
    rf_verify_tree_fn verify_tree; /* optional: multi-child tree rejection sampling */
    rf_uniform_fn uniform;         /* optional: draft RNG in [0, 1) when verify != null */
    struct rf_sample_params p;     /* target sampling params for shaping draft distributions */
    bool constrained;              /* grammar/JSON constraint masks logits before sampling */
    void *ctx;
    float *logits;
};

enum {
    RF_SPEC_BATCH_MAX = 16, /* a round's batch: the last token and its drafts */
    RF_SPEC_MAX_SKIP = 8    /* rounds without the drafter, at most, after it made nothing */
};

struct rf_spec_stats {
    uint32_t rounds;          /* passes of the model after the prompt */
    uint32_t skipped;         /* of them, without asking the drafter */
    uint32_t drafted;         /* tokens proposed (up to n_draft a round, fewer under p_min) */
    uint32_t accepted;        /* of them, kept */
    uint32_t lookup_drafted;  /* of drafted, proposed by prompt/suffix lookup */
    uint32_t lookup_accepted; /* of accepted, from prompt/suffix lookup */
    double prompt_seconds;
};

/*
 * When to leave the drafter out. After a round whose drafter made nothing, the next rounds do
 * not ask it (on prose such rounds come in runs, and a drafter costs a few ms a round even
 * then): 1 miss skips nothing, 2 in a row skip 1 round, 3 skip 2, then 4, up to
 * RF_SPEC_MAX_SKIP.
 */
struct rf_spec_backoff {
    uint32_t misses;
    uint32_t skip;
};

/* Whether this round asks the drafter; a round that does not is counted as skipped. */
[[nodiscard]] bool rf_spec_backoff_ask(struct rf_spec_backoff *b, struct rf_spec_stats *stats);

/* What the drafter made when asked: how many drafts. */
void rf_spec_backoff_made(struct rf_spec_backoff *b, uint32_t made);

/*
 * What the loop needs of a model and its drafter. Each function is false on an error, which
 * ends the run.
 */
struct rf_spec_model {
    void *ctx;
    size_t vocab;         /* floats in a token's logits */
    uint32_t n_draft_max; /* drafts a round, at most (under RF_SPEC_BATCH_MAX) */

    /* The prompt (at least one token) at the next positions, the drafter following; the last
     * token's logits (vocab floats) or the most likely next token out, whichever is not null.
     * False too when the model and the drafter are not set up to draft together. */
    bool (*prompt)(void *ctx, const int32_t *tokens, size_t n, float *logits, int32_t *next);

    /* Up to `most` drafts to follow `next`, the token at the next position, stopping before
     * one the drafter gives less than p_min: *made of them (0 is fine). May be null for
     * lookup-only drafting (rf_lookup). */
    bool (*draft)(void *ctx, int32_t next, uint32_t most, float p_min, int32_t *drafts,
                  uint32_t *made);

    /* Optional sampled drafter for lossless rejection sampling: proposes up to `most` drafts
     * sampled from its distribution shaped by `sp`, writing each position's sparse distribution
     * to `dists[0..*made)`. Null falls back to `draft` with exact-match verification. */
    bool (*draft_sample)(void *ctx, int32_t next, uint32_t most, float p_min,
                         const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                         int32_t *drafts, struct rf_draft_dist *dists, uint32_t *made);

    /* n tokens (1 to RF_SPEC_BATCH_MAX) at the next positions; each one's logits (n x vocab
     * floats) or most likely next token out, whichever is not null. Each token must get the
     * bits it gets in a batch of its own. */
    bool (*batch)(void *ctx, const int32_t *tokens, uint32_t n, float *logits, int32_t *picks);

    /* Of the last batch's n tokens the first `keep` (1 to n) stay, in the model and for the
     * drafter; the others are taken back. */
    bool (*keep)(void *ctx, uint32_t keep, uint32_t n);

    /* Optional adaptive tree drafting & verification (all null for linear-only models):
     * - draft_tree: proposes up to `most` draft nodes in topological order into drafts[0..*made)
     *   with parent indices in parents[0..*made) (relative to the full batch where node 0 is the
     *   anchor `next`, so parents[i] in [0, i]). When `sp` is non-null (sampled), fills
     *   dists[0..*made) with each child's sparse proposal distribution.
     * - batch_tree: evaluates n nodes (1..RF_SPEC_BATCH_MAX) with parents[0..n) (parents[0] = -1).
     * - keep_tree: compacts winning root-to-leaf path[0..keep) (path[0] == 0) into KV/state. */
    bool (*draft_tree)(void *ctx, int32_t next, uint32_t most, float p_min,
                       const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                       int32_t *drafts, int8_t *parents, struct rf_draft_dist *dists,
                       uint32_t *made);
    bool (*batch_tree)(void *ctx, const int32_t *tokens, const int8_t *parents, uint32_t n,
                       float *logits, int32_t *picks);
    bool (*keep_tree)(void *ctx, const uint32_t *path, uint32_t keep, uint32_t n);

    /* Optional conversation/prompt token history for suffix-lookup drafting (non-null enables
     * hybrid lookup ahead of `draft`, or lookup-only when `draft` is null; if `draft` is null
     * and lookup_tokens is null, `prompt` itself seeds the lookup). */
    const int32_t *lookup_tokens;
    size_t n_lookup_tokens;
    /* True for dense models whose batched verify reads weights once at nearly constant cost
     * across batch sizes: skips MoE's rolling draft-length shrink under sampling while keeping
     * p_min and zero-draft backoff. */
    bool cheap_verify;
};

/*
 * Feeds the prompt (at least one token) to the model, then emits up to `steps` tokens through
 * emit, drafting up to n_draft (1 to m->n_draft_max) at a time and stopping a round's drafts
 * before one the drafter gives less than p_min (0 to 1). After a round in which the drafter
 * made nothing, the next rounds go without it (rf_spec_backoff); their tokens still reach it.
 *
 * Without a sampler (null) the tokens are the model's greedy picks. With one (its logits:
 * RF_SPEC_BATCH_MAX x m->vocab floats) the batch gives each of its tokens' logits, the sampler
 * picks from the first, and while its pick is the next draft that draft is kept and the
 * sampler picks from its row. The first pick that is not the draft is the next token, and the
 * drafts from there are taken back. That is plain sampling, a pick a token from the logits it
 * has alone: the tokens are exactly those of plain decoding with the sampler. A draft is kept
 * as often as the sampler would have picked it.
 *
 * Generation ends after `steps` tokens or when emit returns false. Either way the model then
 * holds the prompt and every emitted token but the last (a stop at a draft inside a pass takes
 * the rest back), so the next call goes on with that token as its prompt, or with it and more.
 * No pass holds more than the prompt and steps - 1 tokens, as plain decoding's last does: a
 * context that holds plain decoding's steps holds drafting's.
 *
 * False on a bad argument or when the model fails; the tokens emitted until then stand.
 */
[[nodiscard]] bool rf_spec_run(const struct rf_spec_model *m, const int32_t *prompt,
                               size_t n_prompt, uint32_t steps, uint32_t n_draft, float p_min,
                               const struct rf_spec_sampler *sampler, rf_emit_fn emit, void *ctx,
                               struct rf_spec_stats *stats);

/*
 * Stateful round-by-round speculative decoder: the same algorithm as rf_spec_run, split so a
 * server scheduler can run one round per tick (admitting new requests between rounds) and
 * verify multiple concurrent sequences' linear drafts in a single batched forward pass.
 *
 * The caller has already prefilled the prompt, emitted `first_token` (so 1 of `steps` has been
 * emitted), and left `first_token` unfed in the model (position == n_prompt).
 */
struct rf_spec_stepper;

[[nodiscard]] bool rf_spec_stepper_create(const struct rf_spec_model *m, uint32_t steps,
                                          uint32_t n_draft, float p_min,
                                          const struct rf_spec_sampler *sampler, rf_emit_fn emit,
                                          void *ctx, struct rf_spec_stats *stats, int32_t first_tok,
                                          struct rf_spec_stepper **out);

void rf_spec_stepper_free(struct rf_spec_stepper *st);

/* Runs one full speculative round (linear or tree) on a single sequence. Sets *done_out when
 * generation has finished (stop, emit returned false, or steps reached). */
[[nodiscard]] bool rf_spec_stepper_round(struct rf_spec_stepper *st, bool *done_out);

/* Proposes up to `max_drafts` linear drafts (0: plain next token only) into `tokens_out`
 * (tokens_out[0] is the pending anchor token, *n_out is 1..1+max_drafts). Caller must ensure
 * the sequence is selected before calling. */
[[nodiscard]] bool rf_spec_stepper_propose_linear(struct rf_spec_stepper *st, uint32_t max_drafts,
                                                  int32_t *tokens_out, uint32_t *n_out);

/* Verifies the last proposed linear batch using its target `logits` (sampled) or `picks`
 * (greedy), rewinds the sequence when n > 1, emits accepted + bonus tokens, and sets *done_out.
 * Caller must ensure the sequence is selected before calling. */
[[nodiscard]] bool rf_spec_stepper_commit_linear(struct rf_spec_stepper *st, float *logits,
                                                 const int32_t *picks, bool *done_out);

#endif
