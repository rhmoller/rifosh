#include "rf_dflash_walk.h"

#include "rf_quant.h"
#include "rf_sample.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static_assert(RF_DFLASH_TOP_K_MAX + 0 <= RF_DRAFT_DIST_MAX + 0);

/* The row of token id in a table, as floats; false for a token the table does not have. */
static bool table_row(const struct rf_dflash_tables *t, const uint8_t *rows, int32_t id, float *out)
{
    if (id < 0 || (uint32_t)id >= t->vocab) {
        return false;
    }
    return rf_dequantize_row(t->type, rows, (size_t)id, t->rank, out);
}

/* The scores of a position's candidates after the token whose row, times the position's gate,
 * is cond; false if a candidate is no token. */
static bool scores(const struct rf_dflash_tables *t, const float *cond, const int32_t *ids,
                   const float *unary, float *score)
{
    float next[RF_DFLASH_RANK_MAX];
    const float inv_cap = t->softcap > 0.0f ? 1.0f / t->softcap : 0.0f;
    for (uint32_t c = 0; c < t->top_k; c++) {
        if (!table_row(t, t->next, ids[c], next)) {
            return false;
        }
        float sum = 0.0f;
        for (uint32_t r = 0; r < t->rank; r++) {
            sum += next[r] * cond[r];
        }
        float s = sum + unary[c];
        if (t->softcap > 0.0f) {
            s = tanhf(s * inv_cap) * t->softcap;
        }
        score[c] = s;
    }
    return true;
}

uint32_t rf_dflash_walk(const struct rf_dflash_tables *t, int32_t anchor, const int32_t *ids,
                        const float *unary, const float *gate, uint32_t rows, float p_min,
                        int32_t *drafts, float *p)
{
    if (t->rank == 0 || t->rank > RF_DFLASH_RANK_MAX || t->top_k == 0 ||
        t->top_k > RF_DFLASH_TOP_K_MAX) {
        return 0;
    }
    int32_t before = anchor;
    uint32_t made = 0;
    for (uint32_t i = 0; i < rows; i++) {
        float cond[RF_DFLASH_RANK_MAX];
        float score[RF_DFLASH_TOP_K_MAX];
        if (!table_row(t, t->prev, before, cond)) {
            break;
        }
        for (uint32_t r = 0; r < t->rank; r++) {
            cond[r] *= gate[(size_t)i * t->rank + r];
        }
        const int32_t *row_ids = ids + (size_t)i * t->top_k;
        if (!scores(t, cond, row_ids, unary + (size_t)i * t->top_k, score)) {
            break;
        }
        uint32_t best = 0;
        for (uint32_t c = 1; c < t->top_k; c++) {
            if (score[c] > score[best]) {
                best = c;
            }
        }
        float sum = 0.0f;
        for (uint32_t c = 0; c < t->top_k; c++) {
            sum += expf(score[c] - score[best]);
        }
        const float prob = 1.0f / sum;
        if (!(prob >= p_min)) { /* a NaN stops it too */
            break;
        }
        drafts[made] = row_ids[best];
        if (p != nullptr) {
            p[made] = prob;
        }
        made++;
        before = row_ids[best];
    }
    return made;
}

uint32_t rf_dflash_walk_sample(const struct rf_dflash_tables *t, int32_t anchor, const int32_t *ids,
                               const float *unary, const float *gate, uint32_t rows, float p_min,
                               const struct rf_sample_params *sp, rf_uniform_fn uniform,
                               void *rng_ctx, int32_t *drafts, struct rf_draft_dist *dists)
{
    if (sp == nullptr || sp->temperature <= 0.0f || uniform == nullptr) {
        const uint32_t made =
            rf_dflash_walk(t, anchor, ids, unary, gate, rows, p_min, drafts, nullptr);
        for (uint32_t i = 0; dists != nullptr && i < made; i++) {
            dists[i] = (struct rf_draft_dist){.ids = {drafts[i]}, .probs = {1.0f}, .count = 1};
        }
        return made;
    }
    if (t->rank == 0 || t->rank > RF_DFLASH_RANK_MAX || t->top_k == 0 ||
        t->top_k > RF_DFLASH_TOP_K_MAX) {
        return 0;
    }
    int32_t before = anchor;
    uint32_t made = 0;
    for (uint32_t i = 0; i < rows; i++) {
        float cond[RF_DFLASH_RANK_MAX];
        float score[RF_DFLASH_TOP_K_MAX];
        if (!table_row(t, t->prev, before, cond)) {
            break;
        }
        for (uint32_t r = 0; r < t->rank; r++) {
            cond[r] *= gate[(size_t)i * t->rank + r];
        }
        const int32_t *row_ids = ids + (size_t)i * t->top_k;
        if (!scores(t, cond, row_ids, unary + (size_t)i * t->top_k, score)) {
            break;
        }
        int32_t pick = -1;
        if (!rf_sample_topk_draft(row_ids, score, t->top_k, p_min, sp, uniform, rng_ctx, &pick,
                                  dists != nullptr ? &dists[made] : nullptr)) {
            break;
        }
        drafts[made++] = pick;
        before = pick;
    }
    return made;
}
