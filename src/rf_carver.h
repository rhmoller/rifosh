#ifndef RF_CARVER_H
#define RF_CARVER_H

/*
 * One device allocation for many buffers: carve them all once with a null base to count the
 * bytes, allocate that many, then carve them the same way from the allocation. Each piece is
 * 256-byte aligned, as hipMalloc's are.
 */

#include <stddef.h>
#include <stdint.h>

struct rf_carver {
    uint8_t *base; /* null: only count */
    size_t used;
};

/* The next piece of `bytes`: null when counting. */
static inline void *rf_carve(struct rf_carver *c, size_t bytes)
{
    void *p = c->base != nullptr ? c->base + c->used : nullptr;
    c->used += (bytes + 255) & ~(size_t)255;
    return p;
}

#endif
