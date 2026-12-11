#include "rf_qwen4_dflash_walk.h"

#include "rf_quant.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* The row of token id in a table, as floats; false for a token the table does not have. */
static bool table_row(const struct rf_qwen4_dflash_tables *t, const uint8_t *rows, int32_t id,
                      float *out)
{
    if (id < 0 || (uint32_t)id >= t->vocab) {
        return false;
    }
    const size_t bytes = rf_qtype_row_bytes(t->type, t->rank);
    return bytes > 0 && rf_dequantize(t->type, rows + (size_t)id * bytes,
                                      t->rank / rf_qtype_block_weights(t->type), out);
}

/* The scores of a position's candidates after the token whose row, times the position's gate,
 * is cond; false if a candidate is no token. */
static bool scores(const struct rf_qwen4_dflash_tables *t, const float *cond, const int32_t *ids,
                   const float *unary, float *score)
{
    float next[RF_QWEN4_DFLASH_RANK];
    for (uint32_t c = 0; c < t->top_k; c++) {
        if (!table_row(t, t->next, ids[c], next)) {
            return false;
        }
        float sum = 0.0f;
        for (uint32_t r = 0; r < t->rank; r++) {
            sum += next[r] * cond[r];
        }
        score[c] = sum + unary[c];
    }
    return true;
}

uint32_t rf_qwen4_dflash_walk(const struct rf_qwen4_dflash_tables *t, int32_t anchor,
                              const int32_t *ids, const float *unary, const float *gate,
                              uint32_t rows, float p_min, int32_t *drafts, float *p)
{
    if (t->rank == 0 || t->rank > RF_QWEN4_DFLASH_RANK || t->top_k == 0 ||
        t->top_k > RF_QWEN4_DFLASH_TOP_K) {
        return 0;
    }
    int32_t before = anchor;
    uint32_t made = 0;
    for (uint32_t i = 0; i < rows; i++) {
        float cond[RF_QWEN4_DFLASH_RANK];
        float score[RF_QWEN4_DFLASH_TOP_K];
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
