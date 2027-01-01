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

/*
 * e^x for x <= 0, as the weights of logits below the max are: within an ulp of libm's exp, 0
 * below -708 (where libm's is subnormal or 0; the sums it goes into are at least 1), NaN for
 * NaN. Its own, with no branch or call, so that a loop of it vectorizes: libm's exp over a
 * vocabulary of 262144 took 0.94 ms of a draw's 1.22 (notes/2026-12-18-sampler-and-drafts.md).
 * 2^k times e^r for |r| <= ln 2 / 2, e^r by its Taylor series to r^13 (the next term below
 * 2^-60).
 */
static double exp_nonpositive(double x)
{
    const double c = x >= -708.0 ? x : -708.0; /* NaN too, so that k below is a number */
    const double k = floor(c * 0x1.71547652b82fep0 + 0.5); /* c / ln 2, rounded */
    const double r = (c - k * 0x1.62e42fefa3800p-1) - k * 0x1.ef35793c76730p-45; /* ln 2's parts */
    static const double taylor[] = {1.0 / 6227020800.0,
                                    1.0 / 479001600.0,
                                    1.0 / 39916800.0,
                                    1.0 / 3628800.0,
                                    1.0 / 362880.0,
                                    1.0 / 40320.0,
                                    1.0 / 5040.0,
                                    1.0 / 720.0,
                                    1.0 / 120.0,
                                    1.0 / 24.0,
                                    1.0 / 6.0,
                                    0.5,
                                    1.0,
                                    1.0};
    double e = taylor[0];
    for (size_t i = 1; i < sizeof taylor / sizeof taylor[0]; i++) {
        e = e * r + taylor[i];
    }
    const uint64_t bits = (uint64_t)((int64_t)k + 1023) << 52; /* 2^k: k is -1022 to 0 */
    double scale;
    memcpy(&scale, &bits, sizeof scale);
    const double below = x != x ? x : 0.0; /* NaN stays NaN */
    return x >= -708.0 ? e * scale : below;
}

/* weights[i] = e^((cand[i].logit - max) / t), apart from the sums so that it vectorizes */
static void weigh(double *weights, const struct rf_sample_candidate *cand, uint32_t n, float max,
                  double t)
{
    for (uint32_t i = 0; i < n; i++) {
        weights[i] = exp_nonpositive((double)(cand[i].logit - max) / t);
    }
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
        cum += exp_nonpositive((double)(cand[i].logit - max)) / z;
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
    weigh(s->weights, s->cand, n, max, 1.0);
    double z = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        z += s->weights[i];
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

/* Whether no filter is asked for: every token a candidate. */
static bool unfiltered(const struct rf_sampler *s)
{
    return (s->p.top_k == 0 || s->p.top_k >= s->n_vocab) && s->p.top_p >= 1.0f &&
           s->p.min_p <= 0.0f;
}

/*
 * The draw with no filter: every token weighed where it is (a NaN logit 0). No order is needed
 * and no candidates are gathered, so that each pass over the vocabulary vectorizes: at 262144
 * tokens the gather and the weights of the gathered took 0.30 ms of 0.32. (Min-p alone keeps
 * the gather: it weighs only the few it keeps.) The total is summed in LANES running sums, the
 * draw's search in order; the two differ only by the sums' rounding, as before.
 */
static double weigh_unfiltered(struct rf_sampler *s, const float *logits, float max)
{
    const uint32_t n = s->n_vocab;
    const double t = (double)s->p.temperature;
    double *w = s->weights;
    for (uint32_t i = 0; i < n; i++) {
        w[i] = logits[i] >= -INFINITY ? exp_nonpositive((double)(logits[i] - max) / t) : 0.0;
    }
    double lane[LANES] = {0};
    uint32_t i = 0;
    for (; i + LANES <= n; i += LANES) {
        for (uint32_t j = 0; j < LANES; j++) {
            lane[j] += w[i + j];
        }
    }
    double z = 0.0;
    for (; i < n; i++) {
        z += w[i];
    }
    for (uint32_t j = 0; j < LANES; j++) {
        z += lane[j];
    }
    return z;
}

static int32_t pick_weighted_array(const double *w, uint32_t n, double z, double u01)
{
    const double u = u01 * z;
    double cum = 0.0;
    uint32_t last = 0; /* the last token weighed, if rounding takes the draw past them all */
    for (uint32_t i = 0; i < n; i++) {
        if (w[i] > 0.0) {
            cum += w[i];
            last = i;
            if (u < cum) {
                return (int32_t)i;
            }
        }
    }
    return (int32_t)last;
}

static int32_t draw_unfiltered(struct rf_sampler *s, const float *logits, float max, double u01)
{
    const double z = weigh_unfiltered(s, logits, max);
    return pick_weighted_array(s->weights, s->n_vocab, z, u01);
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
        const float floor = max + logf(s->p.min_p);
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
        double *w = s->weights; /* the logits' weights, apart so that they vectorize */
        for (uint32_t i = 0; i < s->n_vocab; i++) {
            w[i] = exp_nonpositive((double)(logits[i] - max));
        }
        double total = 0.0;
        for (uint32_t i = 0; i < s->n_vocab; i++) {
            mass[bucket_of(max, logits[i])] += w[i];
            total += w[i];
        }
        n = gather(s, logits, max, bucket_reaching(mass, (double)s->p.top_p * total));
        n = top_p_cut(s->cand, n, max, total, s->p.top_p);
    }
    return s->p.min_p > 0.0f ? min_p_cut(s->cand, n, max, s->p.min_p) : n;
}

static int32_t sample_cands(struct rf_sampler *s, uint32_t n, float max, int32_t best, double u01)
{
    if (n <= 1) {
        return n == 1 ? s->cand[0].id : best;
    }
    weigh(s->weights, s->cand, n, max, (double)s->p.temperature);
    double z = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        z += s->weights[i];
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
    if (unfiltered(s)) {
        return draw_unfiltered(s, logits, max, u01);
    }
    const uint32_t n = candidates(s, logits, max);
    return sample_cands(s, n, max, best, u01);
}

static double draft_prob(const struct rf_draft_dist *q, int32_t id)
{
    double sum = 0.0;
    const uint32_t n = q->count <= RF_DRAFT_DIST_MAX ? q->count : RF_DRAFT_DIST_MAX;
    for (uint32_t i = 0; i < n; i++) {
        if (q->ids[i] == id && q->probs[i] > 0.0f) {
            sum += (double)q->probs[i];
        }
    }
    return sum;
}

static int32_t pick_cand_weights(const struct rf_sample_candidate *cand, const double *w,
                                 uint32_t n, double z, double u01)
{
    const double u = u01 * z;
    double cum = 0.0;
    uint32_t last = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (w[i] > 0.0) {
            cum += w[i];
            last = i;
            if (u < cum) {
                return cand[i].id;
            }
        }
    }
    return cand[last].id;
}

static double subtract_unfiltered(struct rf_sampler *s, const struct rf_draft_dist *q, double z)
{
    double z_res = z;
    const uint32_t qn = q->count <= RF_DRAFT_DIST_MAX ? q->count : RF_DRAFT_DIST_MAX;
    for (uint32_t c = 0; c < qn; c++) {
        const int32_t id = q->ids[c];
        if (id < 0 || (uint32_t)id >= s->n_vocab || !(q->probs[c] > 0.0f)) {
            continue;
        }
        const double sub = (double)q->probs[c] * z;
        const double cur = s->weights[id];
        const double cut = cur < sub ? cur : sub;
        s->weights[id] = cur - cut;
        z_res -= cut;
    }
    return z_res;
}

static int32_t verify_tree_unfiltered(struct rf_sampler *s, const float *logits, float max,
                                      int32_t best, const int32_t *drafts,
                                      const struct rf_draft_dist *qs, uint32_t n_drafts,
                                      int32_t *accepted_index)
{
    const double z0 = weigh_unfiltered(s, logits, max);
    if (!(z0 > 0.0)) {
        for (uint32_t j = 0; j < n_drafts; j++) {
            if (drafts[j] == best) {
                *accepted_index = (int32_t)j;
                return best;
            }
        }
        return best;
    }
    double z = z0;
    for (uint32_t j = 0; j < n_drafts; j++) {
        const int32_t d = drafts[j];
        const double q_d = draft_prob(&qs[j], d);
        const double p_d = d >= 0 && (uint32_t)d < s->n_vocab ? s->weights[d] / z : 0.0;
        const double u = rf_sampler_uniform(s);
        if (p_d > 0.0 && q_d > 0.0 && (p_d >= q_d || u * q_d < p_d)) {
            *accepted_index = (int32_t)j;
            return d;
        }
        z = subtract_unfiltered(s, &qs[j], z);
        if (!(z > 1e-15 * z0)) {
            return draw_unfiltered(s, logits, max, rf_sampler_uniform(s));
        }
    }
    return pick_weighted_array(s->weights, s->n_vocab, z, rf_sampler_uniform(s));
}

static double subtract_filtered(struct rf_sampler *s, uint32_t n, const struct rf_draft_dist *q,
                                double z)
{
    double z_res = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        const double pi = s->weights[i] / z;
        const double qi = draft_prob(q, s->cand[i].id);
        const double ri = pi > qi ? pi - qi : 0.0;
        s->weights[i] = ri;
        z_res += ri;
    }
    return z_res;
}

static void match_forced_draft(const int32_t *drafts, const struct rf_draft_dist *qs,
                               uint32_t n_drafts, int32_t tok, bool check_q,
                               int32_t *accepted_index)
{
    for (uint32_t j = 0; j < n_drafts; j++) {
        if (drafts[j] == tok && (!check_q || draft_prob(&qs[j], tok) > 0.0)) {
            *accepted_index = (int32_t)j;
            return;
        }
    }
}

static double cand_prob_of(const struct rf_sampler *s, uint32_t n, int32_t id, double z)
{
    for (uint32_t i = 0; i < n; i++) {
        if (s->cand[i].id == id) {
            return s->weights[i] / z;
        }
    }
    return 0.0;
}

static int32_t verify_tree_cands(struct rf_sampler *s, uint32_t n, float max, int32_t best,
                                 const int32_t *drafts, const struct rf_draft_dist *qs,
                                 uint32_t n_drafts, int32_t *accepted_index)
{
    if (n <= 1) {
        const int32_t only = n == 1 ? s->cand[0].id : best;
        match_forced_draft(drafts, qs, n_drafts, only, true, accepted_index);
        return only;
    }
    weigh(s->weights, s->cand, n, max, (double)s->p.temperature);
    double z = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        z += s->weights[i];
    }
    if (!(z > 0.0)) {
        match_forced_draft(drafts, qs, n_drafts, best, false, accepted_index);
        return best;
    }
    const double z_orig = z;
    for (uint32_t j = 0; j < n_drafts; j++) {
        const int32_t d = drafts[j];
        const double q_d = draft_prob(&qs[j], d);
        const double p_d = cand_prob_of(s, n, d, z);
        const double u = rf_sampler_uniform(s);
        if (p_d > 0.0 && q_d > 0.0 && (p_d >= q_d || u * q_d < p_d)) {
            *accepted_index = (int32_t)j;
            return d;
        }
        z = subtract_filtered(s, n, &qs[j], z);
        if (!(z > 1e-15)) {
            weigh(s->weights, s->cand, n, max, (double)s->p.temperature);
            return pick_cand_weights(s->cand, s->weights, n, z_orig, rf_sampler_uniform(s));
        }
    }
    return pick_cand_weights(s->cand, s->weights, n, z, rf_sampler_uniform(s));
}

static int32_t verify_tree_filtered(struct rf_sampler *s, const float *logits, float max,
                                    int32_t best, const int32_t *drafts,
                                    const struct rf_draft_dist *qs, uint32_t n_drafts,
                                    int32_t *accepted_index)
{
    const uint32_t n = candidates(s, logits, max);
    return verify_tree_cands(s, n, max, best, drafts, qs, n_drafts, accepted_index);
}

int32_t rf_sample_verify_tree(struct rf_sampler *s, float *logits, const int32_t *drafts,
                              const struct rf_draft_dist *qs, uint32_t n_drafts,
                              int32_t *accepted_index)
{
    *accepted_index = -1;
    if (drafts == nullptr || qs == nullptr || n_drafts == 0) {
        return rf_sample(s, logits);
    }
    penalize(s, logits);
    const int32_t best = argmax(logits, s->n_vocab);
    if (s->p.temperature <= 0.0f) {
        for (uint32_t j = 0; j < n_drafts; j++) {
            if (drafts[j] == best) {
                *accepted_index = (int32_t)j;
                return best;
            }
        }
        return best;
    }
    const float max = logits[best];
    if (unfiltered(s)) {
        return verify_tree_unfiltered(s, logits, max, best, drafts, qs, n_drafts, accepted_index);
    }
    return verify_tree_filtered(s, logits, max, best, drafts, qs, n_drafts, accepted_index);
}

int32_t rf_sample_verify(struct rf_sampler *s, float *logits, int32_t draft,
                         const struct rf_draft_dist *q, bool *accepted)
{
    *accepted = false;
    if (q == nullptr || q->count == 0) {
        const int32_t tok = rf_sample(s, logits);
        *accepted = tok == draft;
        return tok;
    }
    int32_t idx = -1;
    const int32_t tok = rf_sample_verify_tree(s, logits, &draft, q, 1, &idx);
    *accepted = idx == 0;
    return tok;
}

/* Validates sp, finds exact argmax (tie broken by lowest id), and fills s->cand[0..*n_out) in
 * ascending id order with every survivor >= max + logf(min_p) (matching dense candidates()). */
static bool sparse_prepare_cands(struct rf_sampler *s, const struct rf_sparse_logits *sp,
                                 int32_t *best_out, float *max_out, uint32_t *n_out)
{
    if (sp == nullptr || sp->count == 0 || sp->count > RF_SPARSE_LOGITS_MAX) {
        return false;
    }
    int32_t best = -1;
    float max = -INFINITY;
    for (uint32_t i = 0; i < sp->count; i++) {
        const int32_t id = sp->ids[i];
        const float v = sp->vals[i];
        if (id < 0 || (uint32_t)id >= s->n_vocab || !isfinite(v)) {
            return false;
        }
        if (best < 0 || v > max || (v == max && id < best)) {
            best = id;
            max = v;
        }
    }
    *best_out = best;
    *max_out = max;
    if (s->p.temperature <= 0.0f) {
        *n_out = 1;
        return true;
    }
    const float floor = max + logf(s->p.min_p);
    uint32_t n = 0;
    for (uint32_t i = 0; i < sp->count; i++) {
        const float v = sp->vals[i];
        if (v >= floor) {
            const struct rf_sample_candidate cur = {.logit = v, .id = sp->ids[i]};
            uint32_t j = n++;
            while (j > 0 && cur.id < s->cand[j - 1].id) {
                s->cand[j] = s->cand[j - 1];
                j--;
            }
            s->cand[j] = cur;
        }
    }
    *n_out = n;
    return true;
}

int32_t rf_sample_sparse(struct rf_sampler *s, const struct rf_sparse_logits *sp)
{
    int32_t best = -1;
    float max = 0.0f;
    uint32_t n = 0;
    if (!sparse_prepare_cands(s, sp, &best, &max, &n)) {
        return -1;
    }
    if (s->p.temperature <= 0.0f) {
        return best;
    }
    return sample_cands(s, n, max, best, rf_sampler_uniform(s));
}

int32_t rf_sample_verify_tree_sparse(struct rf_sampler *s, const struct rf_sparse_logits *sp,
                                     const int32_t *drafts, const struct rf_draft_dist *qs,
                                     uint32_t n_drafts, int32_t *accepted_index)
{
    *accepted_index = -1;
    if (drafts == nullptr || qs == nullptr || n_drafts == 0) {
        return rf_sample_sparse(s, sp);
    }
    int32_t best = -1;
    float max = 0.0f;
    uint32_t n = 0;
    if (!sparse_prepare_cands(s, sp, &best, &max, &n)) {
        return -1;
    }
    if (s->p.temperature <= 0.0f) {
        for (uint32_t j = 0; j < n_drafts; j++) {
            if (drafts[j] == best) {
                *accepted_index = (int32_t)j;
                return best;
            }
        }
        return best;
    }
    return verify_tree_cands(s, n, max, best, drafts, qs, n_drafts, accepted_index);
}

int32_t rf_sample_verify_sparse(struct rf_sampler *s, const struct rf_sparse_logits *sp,
                                int32_t draft, const struct rf_draft_dist *q, bool *accepted)
{
    *accepted = false;
    if (q == nullptr || q->count == 0) {
        const int32_t tok = rf_sample_sparse(s, sp);
        *accepted = tok == draft;
        return tok;
    }
    int32_t idx = -1;
    const int32_t tok = rf_sample_verify_tree_sparse(s, sp, &draft, q, 1, &idx);
    *accepted = idx == 0;
    return tok;
}

static uint32_t sort_valid_topk(const int32_t *ids, const float *logits, uint32_t count,
                                struct rf_sample_candidate *out)
{
    uint32_t n = 0;
    for (uint32_t c = 0; c < count; c++) {
        if (ids[c] < 0 || !isfinite(logits[c])) {
            continue;
        }
        const struct rf_sample_candidate cur = {.logit = logits[c], .id = ids[c]};
        uint32_t j = n++;
        while (j > 0 && (cur.logit > out[j - 1].logit ||
                         (cur.logit == out[j - 1].logit && cur.id < out[j - 1].id))) {
            out[j] = out[j - 1];
            j--;
        }
        out[j] = cur;
    }
    return n;
}

static uint32_t filter_topk(const struct rf_sample_candidate *cands, uint32_t n, float p_min,
                            const struct rf_sample_params *sp)
{
    const float max_s = cands[0].logit;
    if (p_min > 0.0f) {
        double raw_z = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            raw_z += exp_nonpositive((double)(cands[i].logit - max_s));
        }
        if (!(raw_z > 0.0) || !(1.0 / raw_z >= (double)p_min)) {
            return 0;
        }
    }
    if (sp->top_k > 0 && sp->top_k < n) {
        n = sp->top_k;
    }
    if (sp->top_p < 1.0f && n > 1) {
        double z = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            z += exp_nonpositive((double)(cands[i].logit - max_s));
        }
        if (z > 0.0) {
            n = top_p_cut(cands, n, max_s, z, sp->top_p);
        }
    }
    return sp->min_p > 0.0f && n > 1 ? min_p_cut(cands, n, max_s, sp->min_p) : n;
}

bool rf_sample_topk_draft(const int32_t *ids, const float *logits, uint32_t count, float p_min,
                          const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                          int32_t *pick_out, struct rf_draft_dist *dist_out)
{
    if (ids == nullptr || logits == nullptr || count == 0 || count > RF_DRAFT_DIST_MAX ||
        sp == nullptr || sp->temperature <= 0.0f || uniform == nullptr || pick_out == nullptr) {
        return false;
    }
    struct rf_sample_candidate cands[RF_DRAFT_DIST_MAX] = {0};
    uint32_t n = sort_valid_topk(ids, logits, count, cands);
    if (n == 0) {
        return false;
    }
    n = filter_topk(cands, n, p_min, sp);
    if (n == 0) {
        return false;
    }
    const float max_s = cands[0].logit;
    const double t = (double)sp->temperature;
    double w[RF_DRAFT_DIST_MAX] = {0};
    double z = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        w[i] = exp_nonpositive((double)(cands[i].logit - max_s) / t);
        z += w[i];
    }
    if (!(z > 0.0) || !isfinite(z)) {
        return false;
    }
    struct rf_draft_dist dist = {.count = n};
    for (uint32_t i = 0; i < n; i++) {
        dist.ids[i] = cands[i].id;
        dist.probs[i] = (float)(w[i] / z);
    }
    *pick_out = pick_cand_weights(cands, w, n, z, uniform(rng_ctx));
    if (dist_out != nullptr) {
        *dist_out = dist;
    }
    return true;
}

static bool excluded_id(const int32_t *exclude, uint32_t n_exclude, int32_t id)
{
    for (uint32_t i = 0; i < n_exclude; i++) {
        if (exclude[i] == id) {
            return true;
        }
    }
    return false;
}

bool rf_sample_topk_draft_next(const struct rf_draft_dist *base, const int32_t *exclude,
                               uint32_t n_exclude, float min_mass, rf_uniform_fn uniform,
                               void *rng_ctx, int32_t *pick_out, struct rf_draft_dist *dist_out)
{
    if (base == nullptr || base->count == 0 || base->count > RF_DRAFT_DIST_MAX ||
        uniform == nullptr || pick_out == nullptr) {
        return false;
    }
    struct rf_sample_candidate cands[RF_DRAFT_DIST_MAX] = {0};
    double w[RF_DRAFT_DIST_MAX] = {0};
    uint32_t n = 0;
    double rem = 0.0;
    for (uint32_t i = 0; i < base->count; i++) {
        const int32_t id = base->ids[i];
        const float pr = base->probs[i];
        if (id < 0 || !(pr > 0.0f) || excluded_id(exclude, n_exclude, id)) {
            continue;
        }
        cands[n] = (struct rf_sample_candidate){.id = id};
        w[n] = (double)pr;
        rem += (double)pr;
        n++;
    }
    if (n == 0 || !(rem > 1e-7) || rem < (double)min_mass) {
        return false;
    }
    if (dist_out != nullptr) {
        struct rf_draft_dist dist = {.count = n};
        for (uint32_t i = 0; i < n; i++) {
            dist.ids[i] = cands[i].id;
            dist.probs[i] = (float)(w[i] / rem);
        }
        *dist_out = dist;
    }
    *pick_out = pick_cand_weights(cands, w, n, rem, uniform(rng_ctx));
    return true;
}
