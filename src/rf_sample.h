#ifndef RF_SAMPLE_H
#define RF_SAMPLE_H

/*
 * Sampling a token from host logits, in llama.cpp's default order: the OpenAI penalties (over
 * the tokens generated so far), top-k, top-p, min-p, then temperature, then a draw. The filters
 * see the logits before temperature, as llama.cpp's do. A temperature of 0 or less is greedy
 * (the argmax after the penalties).
 *
 * The filters are exact (top-p keeps the fewest most probable tokens whose probabilities,
 * renormalized after top-k, reach p, the token that crosses included) without sorting the whole
 * vocabulary: candidates go into buckets by their distance from the largest logit and only the
 * buckets a filter needs are sorted.
 */

#include <stddef.h>
#include <stdint.h>

enum : uint16_t {
    RF_DRAFT_DIST_MAX = 32,     /* max distinct candidate tokens in a sparse draft distribution */
    RF_SPARSE_LOGITS_MAX = 4096 /* max surviving exact (id, logit) pairs from a screened LM head */
};

/*
 * Compact exact survivor logits returned by a screened LM head (e.g. RaBitQ screen under
 * min_p-only sampling): when count > 0, ids[0..count) and vals[0..count) hold every vocabulary
 * token within the screening margin of the row maximum, enabling O(count) sampling without
 * copying or scanning the full vocabulary. count == 0 indicates dense host logits were returned.
 */
struct rf_sparse_logits {
    uint32_t count;
    int32_t ids[RF_SPARSE_LOGITS_MAX];
    float vals[RF_SPARSE_LOGITS_MAX];
};

/*
 * A sparse draft distribution q over at most RF_DRAFT_DIST_MAX distinct token IDs (probabilities
 * non-negative and summing to <= 1; unlisted tokens have q = 0), used for lossless speculative
 * rejection sampling (rf_sample_verify).
 */
struct rf_draft_dist {
    int32_t ids[RF_DRAFT_DIST_MAX];
    float probs[RF_DRAFT_DIST_MAX];
    uint32_t count;
};

/* Returns a uniform double in [0, 1) (e.g. rf_sampler_uniform). */
typedef double (*rf_uniform_fn)(void *ctx);

struct rf_sample_params {
    float temperature;       /* <= 0: greedy */
    float top_p;             /* 1: off */
    uint32_t top_k;          /* 0: off */
    float min_p;             /* 0: off */
    float presence_penalty;  /* subtracted once from a token generated before */
    float frequency_penalty; /* subtracted per time it was generated */
};

/* The defaults the OpenAI API documents: temperature 1, top_p 1, the rest off. */
struct rf_sample_params rf_sample_defaults(void);

struct rf_sample_candidate {
    float logit;
    int32_t id;
};

struct rf_sampler {
    struct rf_sample_params p;
    uint32_t n_vocab;
    uint64_t rng[4];
    uint32_t *counts; /* per token, times generated */
    int32_t *touched; /* the tokens with a count, to clear them */
    uint32_t n_touched;
    struct rf_sample_candidate *cand; /* scratch, n_vocab */
    double *weights;                  /* scratch, n_vocab */
    uint32_t *counts_per_bucket;      /* scratch */
    double *mass_per_bucket;          /* scratch */
};

[[nodiscard]] bool rf_sampler_init(struct rf_sampler *s, uint32_t n_vocab,
                                   struct rf_sample_params p, uint64_t seed);
void rf_sampler_free(struct rf_sampler *s);

/* Whether the argmax of the raw logits is the answer (greedy, no penalties): no host logits
 * needed. */
bool rf_sampler_greedy(const struct rf_sampler *s);

/* A token from logits (n_vocab of them; changed: the penalties are applied in place). */
int32_t rf_sample(struct rf_sampler *s, float *logits);

/*
 * Lossless speculative rejection sampling (Leviathan et al. / Chen et al.) for a draft token
 * proposed from sparse distribution `q`: accepts `draft` with probability min(1, p(draft) /
 * q(draft)) and otherwise draws a replacement from norm(max(0, p - q)). The marginal output
 * distribution is identical to rf_sample(s, logits) for any `q`, including under top-k, top-p,
 * min-p, penalties, and logit-masked constraints. Sets *accepted to true iff `draft` was kept.
 */
[[nodiscard]] int32_t rf_sample_verify(struct rf_sampler *s, float *logits, int32_t draft,
                                       const struct rf_draft_dist *q, bool *accepted);

/*
 * Multi-child lossless speculative rejection sampling for tree verification (SpecInfer / EAGLE-2):
 * sequentially tests n_drafts sibling drafts `drafts[0..n_drafts)` against their sparse proposal
 * distributions `qs[0..n_drafts)`, updating the residual target distribution p <- norm(max(0, p -
 * q)) after each rejection. Sets *accepted_index to the accepted child index (0..n_drafts-1) or -1
 * when all children are rejected and a replacement token is drawn from the final residual.
 */
[[nodiscard]] int32_t rf_sample_verify_tree(struct rf_sampler *s, float *logits,
                                            const int32_t *drafts, const struct rf_draft_dist *qs,
                                            uint32_t n_drafts, int32_t *accepted_index);

/*
 * Sparse-survivor equivalents of rf_sample / rf_sample_verify / rf_sample_verify_tree for
 * unconstrained min_p-only sampling (top_p >= 1, top_k == 0, penalties == 0): bit-identical to
 * their dense counterparts on any screened survivor set containing all tokens >= max + log(min_p).
 * Returns -1 on invalid/empty input or any non-finite survivor logit.
 */
[[nodiscard]] int32_t rf_sample_sparse(struct rf_sampler *s, const struct rf_sparse_logits *sp);
[[nodiscard]] int32_t rf_sample_verify_sparse(struct rf_sampler *s,
                                              const struct rf_sparse_logits *sp, int32_t draft,
                                              const struct rf_draft_dist *q, bool *accepted);
[[nodiscard]] int32_t rf_sample_verify_tree_sparse(struct rf_sampler *s,
                                                   const struct rf_sparse_logits *sp,
                                                   const int32_t *drafts,
                                                   const struct rf_draft_dist *qs,
                                                   uint32_t n_drafts, int32_t *accepted_index);

/*
 * Shapes up to RF_DRAFT_DIST_MAX candidate (id, logit) pairs through top-k, top-p, min-p, and
 * temperature (in llama.cpp's order, skipping invalid ids < 0 or non-finite logits), builds the
 * normalized sparse draft distribution *dist_out (if non-null), and draws one token into
 * *pick_out using `uniform(rng_ctx)`. Returns false if no valid candidate remains, if p_min > 0
 * and the top raw (unfiltered, T=1) probability among the valid candidates is below p_min, or
 * on invalid arguments.
 */
[[nodiscard]] bool rf_sample_topk_draft(const int32_t *ids, const float *logits, uint32_t count,
                                        float p_min, const struct rf_sample_params *sp,
                                        rf_uniform_fn uniform, void *rng_ctx, int32_t *pick_out,
                                        struct rf_draft_dist *dist_out);

/*
 * Draws a distinct sibling candidate without replacement from a normalized sparse draft
 * distribution `base`, excluding `exclude[0..n_exclude)`. Fails (returns false) when the remaining
 * probability mass is below `min_mass` (or <= 0); otherwise writes the renormalized residual
 * distribution to *dist_out (for rf_sample_verify_tree) and draws *pick_out via uniform(rng_ctx).
 */
[[nodiscard]] bool rf_sample_topk_draft_next(const struct rf_draft_dist *base,
                                             const int32_t *exclude, uint32_t n_exclude,
                                             float min_mass, rf_uniform_fn uniform, void *rng_ctx,
                                             int32_t *pick_out, struct rf_draft_dist *dist_out);

/* Records a generated token for the penalties. */
void rf_sampler_accept(struct rf_sampler *s, int32_t token);

/* A uniform double in [0, 1) from the sampler's generator (xoshiro256**). */
double rf_sampler_uniform(struct rf_sampler *s);

#endif
