#include "inkling_golden.h"

#include <stdlib.h>
#include <string.h>

int slot_of(const char *name, const char *base)
{
    size_t len = strlen(base);
    if (strncmp(name, base, len) != 0 || name[len] != '-') {
        return -1;
    }
    char *end = nullptr;
    long slot = strtol(name + len + 1, &end, 10);
    return *end == '\0' && slot >= 0 && slot < VISITS ? (int)slot : -1;
}

void expected_visit_slots(int slots[VISITS])
{
    int v = 0;
    for (int layer = 0; layer < CORE_FIRST; layer++) {
        slots[v++] = layer;
    }
    for (int pass = 0; pass < PASSES; pass++) {
        for (int layer = CORE_FIRST; layer < CORE_END; layer++) {
            slots[v++] = pass == 0 ? layer
                                   : PHYSICAL_LAYERS + (pass - 1) * (CORE_END - CORE_FIRST) +
                                         (layer - CORE_FIRST);
        }
    }
    for (int layer = CORE_END; layer < PHYSICAL_LAYERS; layer++) {
        slots[v++] = layer;
    }
}

int layer_of_slot(int slot)
{
    if (slot < PHYSICAL_LAYERS) {
        return slot;
    }
    return CORE_FIRST + (slot - PHYSICAL_LAYERS) % (CORE_END - CORE_FIRST);
}
