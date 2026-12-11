#ifndef RF_INKLING_GOLDEN_H
#define RF_INKLING_GOLDEN_H

/*
 * Inkling-2's side of the golden tests (golden.h is any model's): its sizes as the dumps have
 * them, and its 48 visits of 24 layers, as llama.cpp's graph names them.
 */

enum {
    HIDDEN = 2304,
    EXPERT_FF = 1152,
    PHYSICAL_LAYERS = 24,
    CORE_FIRST = 6,
    CORE_END = 18, /* one past the last core layer */
    PASSES = 3,
    VISITS = 48,
    EXPERTS = 128,
    EXPERTS_USED = 8,
};

/* Strips a "-<slot>" suffix: returns the slot, or -1 when the name is not base-<slot>. */
int slot_of(const char *name, const char *base);
/* Cache slot of each layer visit, in execution order (LEARNINGS.md 2.2). */
void expected_visit_slots(int slots[VISITS]);
/* The physical layer whose weights a cache slot uses. */
int layer_of_slot(int slot);

#endif
