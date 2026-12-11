#ifndef RF_GOLDEN_H
#define RF_GOLDEN_H

/*
 * Loading a golden reference dump (tools/golden.sh), shared by the model-tier tests.
 *
 * A dump directory holds meta.tsv (n_vocab, the input tokens and greedy next token of each
 * step, or a block drafter's drafts) and index.tsv, one line per tensor file:
 *   step  order  name  op  dtype  shape  file  [srcs]
 * The srcs column (the op's source tensor names) is newer; dumps without it still load.
 */

#include "rf_gguf.h"
#include "rf_tensor_file.h"

#include <stddef.h>
#include <stdint.h>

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
    MAX_STEPS = 64,
    MAX_ENTRIES = 65536,
    MAX_STEP_TOKENS = 4096,
    MAX_DRAFTS = 8,
};

struct entry {
    int step;
    int order;
    const char *name;
    const char *dtype;
    const char *shape;
    const char *file;
};

struct golden {
    const char *dir;
    char *index_text;
    char *meta_text;
    struct entry *entries;
    size_t count;
    int steps;
    long long n_vocab;
    size_t input_tokens[MAX_STEPS];             /* how many tokens each step fed */
    int32_t tokens[MAX_STEPS][MAX_STEP_TOKENS]; /* and which */
    long long next_token[MAX_STEPS];
    /* a block drafter's dump (tools/golden.sh --dflash2): a block step's drafts and their
     * probabilities */
    size_t n_drafts[MAX_STEPS];
    int32_t drafts[MAX_STEPS][MAX_DRAFTS];
    float draft_p[MAX_STEPS][MAX_DRAFTS];
};

/*
 * The dump named by RIFOSH_GOLDEN_DIR, loaded once per process. Skips the whole test
 * executable when the variable is unset; fails the test (returning null) when the dump is
 * unreadable.
 */
const struct golden *require_golden(void);

/* The same for the dump another variable names (one dump a process); what says how to make it. */
const struct golden *require_golden_from(const char *variable, const char *what);

/*
 * The model file named by RIFOSH_MODEL (the stock Inkling-2-Mini-Q4_K_M.gguf), mapped once per
 * process. Skips like require_golden when the variable is unset.
 */
const struct rf_gguf *require_model(void);

/* The same for the model file another variable names (one model a process); what says which. */
const struct rf_gguf *require_model_from(const char *variable, const char *what);

/* The entry with this step and name, or null. */
const struct entry *golden_find(const struct golden *g, int step, const char *name);

/* The nth (from 0) entry with this step and name, for names a step repeats; or null. */
const struct entry *golden_find_nth(const struct golden *g, int step, const char *name, int nth);

/* Loads an entry's tensor; on failure, fails the test and returns false. */
bool golden_load(const struct golden *g, const struct entry *e, struct rf_tensor *t);

/* Strips a "-<slot>" suffix: returns the slot, or -1 when the name is not base-<slot>. */
int slot_of(const char *name, const char *base);

/* Cache slot of each layer visit, in execution order (LEARNINGS.md 2.2). */
void expected_visit_slots(int slots[VISITS]);

/* The physical layer whose weights a cache slot uses. */
int layer_of_slot(int slot);

#endif
