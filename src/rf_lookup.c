#include "rf_lookup.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum : uint32_t {
    WINDOW = 1U << 16, /* 65536 most recent tokens (~768 KiB total tables) */
    MASK = WINDOW - 1U,
    BUCKETS = 1U << 16,
    MAX_CHAIN = 32,
    MAX_MATCH = 16,
    MIN_GRAM = 3,
};

static uint32_t hash3(int32_t a, int32_t b, int32_t c)
{
    uint32_t h = (uint32_t)a * 2654435761U;
    h ^= (uint32_t)b * 2246822519U;
    h ^= (uint32_t)c * 3266489917U;
    h ^= h >> 16;
    return h & (BUCKETS - 1U);
}

bool rf_lookup_init(struct rf_lookup *l, const int32_t *tokens, size_t n)
{
    *l = (struct rf_lookup){0};
    l->tokens = malloc(WINDOW * sizeof *l->tokens);
    l->prev = calloc(WINDOW, sizeof *l->prev);
    l->head = calloc(BUCKETS, sizeof *l->head);
    if (l->tokens == nullptr || l->prev == nullptr || l->head == nullptr) {
        rf_lookup_free(l);
        return false;
    }
    const size_t start = n > WINDOW ? n - WINDOW : 0;
    for (size_t i = start; i < n; i++) {
        rf_lookup_push(l, tokens[i]);
    }
    return true;
}

void rf_lookup_free(struct rf_lookup *l)
{
    if (l == nullptr) {
        return;
    }
    free(l->tokens);
    free(l->prev);
    free(l->head);
    *l = (struct rf_lookup){0};
}

void rf_lookup_push(struct rf_lookup *l, int32_t token)
{
    if (l == nullptr || l->tokens == nullptr) {
        return;
    }
    const uint32_t pos = l->count++;
    const uint32_t slot = pos & MASK;
    l->tokens[slot] = token;
    l->prev[slot] = 0;
    if (pos < MIN_GRAM - 1U || token < 0) {
        return;
    }
    const int32_t a = l->tokens[(pos - 2U) & MASK];
    const int32_t b = l->tokens[(pos - 1U) & MASK];
    if (a < 0 || b < 0) {
        return;
    }
    const uint32_t h = hash3(a, b, token);
    l->prev[slot] = l->head[h];
    l->head[h] = pos + 1U;
}

static uint32_t suffix_match_len(const struct rf_lookup *l, uint32_t occ, uint32_t tail)
{
    uint32_t len = 0;
    while (len < MAX_MATCH && occ >= len && tail >= len && l->count - (occ - len) <= WINDOW) {
        const int32_t a = l->tokens[(occ - len) & MASK];
        const int32_t b = l->tokens[(tail - len) & MASK];
        if (a < 0 || a != b) {
            break;
        }
        len++;
    }
    return len;
}

static uint32_t find_best_match(const struct rf_lookup *l, uint32_t tail, int32_t t0, int32_t t1,
                                int32_t t2, uint32_t *best_occ)
{
    uint32_t best_len = 0;
    uint32_t cur = l->prev[tail & MASK];
    for (uint32_t step = 0; step < MAX_CHAIN && cur != 0; step++) {
        const uint32_t occ = cur - 1U;
        if (occ >= tail || l->count - occ > WINDOW || occ < MIN_GRAM - 1U) {
            break;
        }
        cur = l->prev[occ & MASK];
        if (l->tokens[occ & MASK] != t2 || l->tokens[(occ - 1U) & MASK] != t1 ||
            l->tokens[(occ - 2U) & MASK] != t0) {
            continue;
        }
        if (occ + 1U >= l->count || l->tokens[(occ + 1U) & MASK] < 0) {
            continue;
        }
        const uint32_t mlen = suffix_match_len(l, occ, tail);
        if (mlen > best_len) {
            best_len = mlen;
            *best_occ = occ;
            if (best_len == MAX_MATCH) {
                break;
            }
        }
    }
    return best_len;
}

uint32_t rf_lookup_propose(const struct rf_lookup *l, uint32_t most, uint32_t min_match,
                           int32_t *drafts, uint32_t *match_len)
{
    if (match_len != nullptr) {
        *match_len = 0;
    }
    if (l == nullptr || l->tokens == nullptr || most == 0 || l->count <= MIN_GRAM) {
        return 0;
    }
    const uint32_t need = min_match < MIN_GRAM ? MIN_GRAM : min_match;
    const uint32_t tail = l->count - 1U;
    const int32_t t0 = l->tokens[(tail - 2U) & MASK];
    const int32_t t1 = l->tokens[(tail - 1U) & MASK];
    const int32_t t2 = l->tokens[tail & MASK];
    if (t0 < 0 || t1 < 0 || t2 < 0) {
        return 0;
    }
    uint32_t best_occ = 0;
    const uint32_t best_len = find_best_match(l, tail, t0, t1, t2, &best_occ);
    if (best_len < need) {
        return 0;
    }
    uint32_t cap = most;
    if (best_len == MIN_GRAM && cap > 2U) {
        cap = 2U;
    } else if (best_len == 4U && cap > 4U) {
        cap = 4U;
    }
    uint32_t made = 0;
    while (made < cap && best_occ + 1U + made < l->count) {
        const int32_t tok = l->tokens[(best_occ + 1U + made) & MASK];
        if (tok < 0) {
            break;
        }
        drafts[made++] = tok;
    }
    if (match_len != nullptr) {
        *match_len = best_len;
    }
    return made;
}
