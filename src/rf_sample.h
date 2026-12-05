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

/* Records a generated token for the penalties. */
void rf_sampler_accept(struct rf_sampler *s, int32_t token);

/* A uniform double in [0, 1) from the sampler's generator (xoshiro256**). */
double rf_sampler_uniform(struct rf_sampler *s);

#endif
