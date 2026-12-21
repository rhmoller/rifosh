#ifndef TOY_FAMILY_H
#define TOY_FAMILY_H

/*
 * The toy family: a model for the engine (rf_engine_model.h) that needs no GPU and no weights,
 * for the tests of everything above a family. Its file is tests/toy_tokenizer.h's image with
 * toy_options.architecture "toy" (tests/toy/toy_file.c writes one). It meets the whole
 * contract: sequences, snapshots, clones, a drafter, and passes that can be taken back.
 *
 * The next token is a function of the text so far, of nothing else:
 *
 * - After a turn's header ("<|im_start|>assistant\n" in ChatML), when the text before it says
 *   "say:SCRIPT" (the last one, up to the "<|im_end|>" after it): the turn is
 *   "assistant\n" SCRIPT "<|im_end|>", and the next token is how it goes on, as long as the
 *   turn so far is how it starts. A script may spell control tokens (<think>, <tool_call>):
 *   the model gives the tokens.
 * - Otherwise a letter chosen by a hash of the whole text, and the end of the turn after one
 *   text in 31. With "ramble:" anywhere in the text it does not end.
 *
 * So a prompt continued from a cache, a snapshot or a clone must go on exactly as from the
 * start, and a test can ask for an answer by its text. The logits put that token first, another
 * letter second (a sampler picks between the two) and the rest far behind.
 *
 * The drafter (any toy file as the engine's `draft`) knows the function. toy_controls says
 * when it is wrong or unsure, and which calls fail. `rifosh_toy serve` reads them from the
 * environment: TOY_WRONG_EVERY, TOY_UNSURE_EVERY, TOY_NOTHING_EVERY, TOY_FAIL_PASS,
 * TOY_FAIL_BUFFER, TOY_PASS_MS.
 */

#include "rf_engine.h"

#include <stdint.h>

extern const struct rf_engine_model toy_family;

/* What the toy does wrong, when told to. Zeroes: nothing. */
struct toy_controls {
    uint32_t wrong_every;   /* every so many drafts, one is the second choice */
    uint32_t unsure_every;  /* every so many drafts, one has probability 0.3 (the others 0.9) */
    uint32_t nothing_every; /* every so many calls, the drafter makes nothing */
    /* The pass after a prompt (a prefill) that fails, counted from 1: the model's N-th batch
     * or step since. Its sequence is refused from then on, until a reset or a clone. */
    uint32_t fail_pass;
    uint32_t fail_draft; /* the same of the drafter's calls */
    bool fail_prefill;   /* the next prefill fails (once) */
    /* In that pass a buffer fails (rf_buf_fail), as without memory; the pass itself works. */
    uint32_t fail_buffer;
    uint32_t pass_ms;      /* every pass sleeps this long */
    uint32_t encode_ms;    /* every image encoding step sleeps this long */
    uint32_t encode_steps; /* steps per encode_image call (0: default 4) */
    bool fail_encode;      /* the next encode_image fails (once) */
    bool nan_encode;       /* encode_image puts NaN in the embedding (for engine guard tests) */
    bool nan_logits;       /* outputs all-NaN logits / -1 argmax (for server guard tests) */
    bool split_tokens;     /* emit non-canonical single-byte tokens for merged script text */
    /* what the toy counted, since it was opened */
    uint32_t passes;
    uint32_t encodes;
    uint32_t draft_calls;
    uint32_t drafts;
};

/* The controls of an engine opened with the toy. */
[[nodiscard]] struct toy_controls *toy_controls(struct rf_engine *e);

enum {
    TOY_CONTEXT_MAX = 1 << 16, /* tokens a sequence holds, at most */
    TOY_N_DRAFT = 4,           /* the drafter's defaults, and its most a round */
    TOY_DRAFT_MAX = 7,
    TOY_VISION_EMBD = 4 /* floats per encoded image row */
};

#endif
