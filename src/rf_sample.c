#include "rf_sample.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    BUCKETS = 4096,
    BUCKETS_PER_NAT = 64, /* the last bucket holds everything 64 nats or more below the max */
    /* top-k looks for up to NEAR_MAX tokens this near the max first: 16 nats holds 20 to 4096 of
     * them for 65-90% of Qwen4's tokens (8 nats: 7-44%, mostly fewer than 20) */
    NEAR_BUCKET = 16 * BUCKETS_PER_NAT,
    NEAR_MAX = 4096,
    LANES = 16 /* argmax's running maxima */
};

struct rf_sample_params rf_sample_defaults(void)
{
    return (struct rf_sample_params){.temperature = 1.0f, .top_p = 1.0f};
}

static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static uint64_t rotl(uint64_t x, unsigned k)
{
    return (x << k) | (x >> (64u - k));
}

static uint64_t next(uint64_t s[4])
{
    const uint64_t result = rotl(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
}

double rf_sampler_uniform(struct rf_sampler *s)
{
    return (double)(next(s->rng) >> 11) * 0x1.0p-53;
}

bool rf_sampler_init(struct rf_sampler *s, uint32_t n_vocab, struct rf_sample_params p,
                     uint64_t seed)
{
    *s = (struct rf_sampler){.p = p, .n_vocab = n_vocab};
    for (int i = 0; i < 4; i++) {
        s->rng[i] = splitmix64(&seed);
    }
    s->counts = calloc(n_vocab, sizeof *s->counts);
    s->touched = malloc(n_vocab * sizeof *s->touched);
    s->cand = malloc(n_vocab * sizeof *s->cand);
    s->weights = malloc(n_vocab * sizeof *s->weights);
    s->counts_per_bucket = malloc(BUCKETS * sizeof *s->counts_per_bucket);
    s->mass_per_bucket = malloc(BUCKETS * sizeof *s->mass_per_bucket);
    if (n_vocab == 0 || s->counts == nullptr || s->touched == nullptr || s->cand == nullptr ||
        s->weights == nullptr || s->counts_per_bucket == nullptr || s->mass_per_bucket == nullptr) {
        rf_sampler_free(s);
        return false;
    }
    return true;
}

void rf_sampler_free(struct rf_sampler *s)
{
    free(s->counts);
    free(s->touched);
    free(s->cand);
    free(s->weights);
    free(s->counts_per_bucket);
    free(s->mass_per_bucket);
    *s = (struct rf_sampler){0};
}

bool rf_sampler_greedy(const struct rf_sampler *s)
{
    return s->p.temperature <= 0.0f && s->p.presence_penalty == 0.0f &&
           s->p.frequency_penalty == 0.0f;
}

void rf_sampler_accept(struct rf_sampler *s, int32_t token)
{
    if (token < 0 || (uint32_t)token >= s->n_vocab) {
        return;
    }
    if (s->counts[token]++ == 0) {
        s->touched[s->n_touched++] = token;
    }
}

static void penalize(const struct rf_sampler *s, float *logits)
{
    for (uint32_t i = 0; i < s->n_touched; i++) {
        const int32_t t = s->touched[i];
        logits[t] -= s->p.presence_penalty + s->p.frequency_penalty * (float)s->counts[t];
    }
}

/*
 * The first id of the largest logit (NaNs never are; all of them if logits[0] is one: 0). The
 * largest value first, LANES running maxima side by side so that it vectorizes, then the first
 * id that has it.
 */
static int32_t argmax(const float *logits, uint32_t n)
{
    float lane[LANES];
    for (uint32_t j = 0; j < LANES; j++) {
        lane[j] = logits[0];
    }
    uint32_t i = 0;
    for (; i + LANES <= n; i += LANES) {
        for (uint32_t j = 0; j < LANES; j++) {
            lane[j] = logits[i + j] > lane[j] ? logits[i + j] : lane[j];
        }
    }
    float max = logits[0];
    for (uint32_t j = 0; j < LANES; j++) {
        max = lane[j] > max ? lane[j] : max;
    }
    for (; i < n; i++) {
        max = logits[i] > max ? logits[i] : max;
    }
    for (uint32_t b = 0; b < n; b++) {
        if (logits[b] == max) {
            return (int32_t)b;
        }
    }
    return 0;
}

static uint32_t bucket_of(float max, float logit)
{
    const float d = (max - logit) * (float)BUCKETS_PER_NAT;
    return d < (float)(BUCKETS - 1) ? (uint32_t)d : BUCKETS - 1;
}

/* Largest logit first; ties by id, for a stable answer. */
static int by_logit(const void *pa, const void *pb)
{
    const struct rf_sample_candidate *a = pa;
    const struct rf_sample_candidate *b = pb;
    if (a->logit != b->logit) {
        return a->logit < b->logit ? 1 : -1;
    }
    return (a->id > b->id) - (a->id < b->id);
}

/* The tokens of buckets 0 .. last into s->cand, sorted; returns how many. */
static uint32_t gather(struct rf_sampler *s, const float *logits, float max, uint32_t last)
{
    uint32_t n = 0;
    for (uint32_t i = 0; i < s->n_vocab; i++) {
        if (bucket_of(max, logits[i]) <= last) {
            s->cand[n++] = (struct rf_sample_candidate){.logit = logits[i], .id = (int32_t)i};
        }
    }
    qsort(s->cand, n, sizeof *s->cand, by_logit);
    return n;
}

/*
 * The tokens of buckets 0 .. NEAR_BUCKET into s->cand, sorted, if there are k to NEAR_MAX of
 * them: how many; 0 otherwise. With k of them the k most probable are among them, so the cut
 * after the sort keeps what counting every bucket would: one pass instead of two, and usually
 * enough (the logits of a model's few likely tokens are bunched near the max).
 */
static uint32_t gather_near(struct rf_sampler *s, const float *logits, float max, uint32_t k)
{
    uint32_t n = 0;
    for (uint32_t i = 0; i < s->n_vocab; i++) {
        if (bucket_of(max, logits[i]) <= NEAR_BUCKET) {
            if (n == NEAR_MAX) {
                return 0;
            }
            s->cand[n++] = (struct rf_sample_candidate){.logit = logits[i], .id = (int32_t)i};
        }
    }
    if (n < k) {
        return 0;
    }
    qsort(s->cand, n, sizeof *s->cand, by_logit);
    return n;
}

/* The first bucket by which the running sum of per_bucket reaches target, one more for
 * rounding (a superset is harmless: the cut after the sort is exact). */
static uint32_t bucket_reaching(const double *per_bucket, double target)
{
    double cum = 0.0;
    uint32_t b = 0;
    for (; b < BUCKETS - 1; b++) {
        cum += per_bucket[b];
        if (cum >= target) {
            break;
        }
    }
    return b < BUCKETS - 1 ? b + 1 : b;
}

/* How many of the sorted cand[0 .. n) top-p keeps, their mass taken out of z. */
static uint32_t top_p_cut(const struct rf_sample_candidate *cand, uint32_t n, float max, double z,
                          float top_p)
{
    double cum = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        cum += exp((double)(cand[i].logit - max)) / z;
        if (cum >= (double)top_p) {
            return i + 1;
        }
    }
    return n;
}

/* The k most probable into s->cand, sorted (k < n_vocab), then top-p of them if asked. */
static uint32_t top_k(struct rf_sampler *s, const float *logits, float max)
{
    const uint32_t k = s->p.top_k;
    uint32_t n = gather_near(s, logits, max, k);
    if (n == 0) { /* count the buckets, and gather those that hold the k */
        uint32_t *count = s->counts_per_bucket;
        memset(count, 0, BUCKETS * sizeof *count);
        for (uint32_t i = 0; i < s->n_vocab; i++) {
            count[bucket_of(max, logits[i])]++;
        }
        double running = 0.0;
        uint32_t last = 0;
        for (; last < BUCKETS - 1 && running + count[last] < k; last++) {
            running += count[last];
        }
        n = gather(s, logits, max, last);
    }
    n = n > k ? k : n;
    if (s->p.top_p >= 1.0f) {
        return n;
    }
    double z = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        z += exp((double)(s->cand[i].logit - max));
    }
    return top_p_cut(s->cand, n, max, z, s->p.top_p);
}

/* How many of the sorted cand[0 .. n) min-p keeps: those at least min_p as probable as the
 * first (always the first). */
static uint32_t min_p_cut(const struct rf_sample_candidate *cand, uint32_t n, float max,
                          float min_p)
{
    const float floor = max + logf(min_p);
    uint32_t keep = 1;
    while (keep < n && cand[keep].logit >= floor) {
        keep++;
    }
    return keep < n ? keep : n;
}

/*
 * The candidates in s->cand, most probable first: top-k, then top-p of what top-k kept (of all
 * tokens without it), then min-p. Each keeps a prefix of the sorted logits, so only the buckets
 * that hold the prefixes are sorted. Returns how many.
 */
static uint32_t candidates(struct rf_sampler *s, const float *logits, float max)
{
    const bool by_k = s->p.top_k > 0 && s->p.top_k < s->n_vocab;
    const bool by_p = s->p.top_p < 1.0f;
    uint32_t n = 0;
    if (!by_k && !by_p) {
        /* no prefix to find: min-p alone is a threshold, and the draw needs no order */
        const float floor = s->p.min_p > 0.0f ? max + logf(s->p.min_p) : -INFINITY;
        for (uint32_t i = 0; i < s->n_vocab; i++) {
            if (logits[i] >= floor) {
                s->cand[n++] = (struct rf_sample_candidate){.logit = logits[i], .id = (int32_t)i};
            }
        }
        return n;
    }
    double *mass = s->mass_per_bucket;
    memset(mass, 0, BUCKETS * sizeof *mass);
    if (by_k) { /* top-p then works on the k kept */
        n = top_k(s, logits, max);
    } else {
        double total = 0.0;
        for (uint32_t i = 0; i < s->n_vocab; i++) {
            const double w = exp((double)(logits[i] - max));
            mass[bucket_of(max, logits[i])] += w;
            total += w;
        }
        n = gather(s, logits, max, bucket_reaching(mass, (double)s->p.top_p * total));
        n = top_p_cut(s->cand, n, max, total, s->p.top_p);
    }
    return s->p.min_p > 0.0f ? min_p_cut(s->cand, n, max, s->p.min_p) : n;
}

int32_t rf_sample(struct rf_sampler *s, float *logits)
{
    penalize(s, logits);
    const int32_t best = argmax(logits, s->n_vocab);
    if (s->p.temperature <= 0.0f) {
        return best;
    }
    const float max = logits[best];
    /* one draw per token, however many candidates: a seed repeats whatever the filters cut */
    const double u01 = rf_sampler_uniform(s);
    const uint32_t n = candidates(s, logits, max);
    if (n <= 1) {
        return n == 1 ? s->cand[0].id : best;
    }
    double z = 0.0;
    const double t = (double)s->p.temperature;
    for (uint32_t i = 0; i < n; i++) {
        const double w = exp((double)(s->cand[i].logit - max) / t);
        s->weights[i] = w;
        z += w;
    }
    const double u = u01 * z;
    double cum = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        cum += s->weights[i];
        if (u < cum) {
            return s->cand[i].id;
        }
    }
    return s->cand[n - 1].id;
}
