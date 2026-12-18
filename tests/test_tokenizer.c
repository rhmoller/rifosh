/*
 * The tokenizer's mechanics on a toy vocabulary (toy_tokenizer.h): whole words, BPE merge
 * order, special tokens, invalid UTF-8, the output contract and the loader's checks.
 * Agreement with llama.cpp on the real vocabulary is tests/model/test_tokenizer_llama.c.
 */

#include "rf_buf.h"
#include "rf_gguf.h"
#include "rf_test.h"
#include "rf_tokenizer.h"
#include "rf_vocab.h"
#include "toy_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct toy {
    struct toy_image image;
    struct rf_gguf gguf;
    struct rf_tokenizer t;
};

static bool toy_open(struct toy *toy, struct toy_options o, char *error, size_t size)
{
    *toy = (struct toy){.image = toy_build(o)};
    if (!rf_gguf_parse(toy->image.bytes, toy->image.size, &toy->gguf, error, size)) {
        return false;
    }
    return rf_tokenizer_load(&toy->gguf, &toy->t, error, size);
}

static void toy_close(struct toy *toy)
{
    rf_tokenizer_free(&toy->t);
    rf_gguf_free(&toy->gguf);
    free(toy->image.bytes);
}

/* Tokenizes text and checks the ids. */
static void check_ids(const struct toy *toy, const char *text, bool special, const int32_t *want,
                      size_t want_count)
{
    int32_t ids[64];
    const size_t n = rf_tokenize(&toy->t, text, strlen(text), special, ids, 64);
    if (RF_CHECK_UINT_EQ(n, want_count)) {
        RF_CHECK_MEM_EQ(ids, want, n * sizeof *ids);
    }
}

#define IDS(...) ((const int32_t[]){__VA_ARGS__}), sizeof((const int32_t[]){__VA_ARGS__}) / 4

RF_TEST(a_word_that_is_a_token_is_that_token)
{
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){0}, error, sizeof error));
    check_ids(&toy, "hello", true, IDS(TOY_HELLO));
    check_ids(&toy, " w", true, IDS(TOY_SPACE_W)); /* " w" is one word, "Ġw" one token */
    check_ids(&toy, "wow", true, IDS(TOY_WOW));    /* no merge makes it */
    check_ids(&toy, "wowx", true, IDS('w', 'o', 'w', 'x'));
    toy_close(&toy);
}

RF_TEST(bpe_merges_lowest_rank_first_then_leftmost)
{
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){0}, error, sizeof error));
    /* h e l l o x: he (0), ll (1), hell (2), hello (3), then x alone */
    check_ids(&toy, "hellox", true, IDS(TOY_HELLO, 'x'));
    /* "hel": "h e" (rank 0) before "e l" (rank 5) */
    check_ids(&toy, "hel", true, IDS(TOY_HE, 'l'));
    /* "lll": two "l l" of the same rank, the left one first */
    check_ids(&toy, "lll", true, IDS(TOY_LL, 'l'));
    /* "el" is a token, so a whole word; inside "xel" BPE finds "e l" */
    check_ids(&toy, "xel", true, IDS('x', TOY_EL));
    toy_close(&toy);
}

RF_TEST(words_split_as_the_regex_splits_them)
{
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){0}, error, sizeof error));
    /* "hello" and " hello" are different words: no merge crosses a word boundary, and
     * " hello" is not a token, so its space stays a byte (Ġ is byte 0x20's token). */
    check_ids(&toy, "hello hello", true, IDS(TOY_HELLO, ' ', TOY_HELLO));
    /* digits go three at a time, and never with letters */
    check_ids(&toy, "1234h", true, IDS('1', '2', '3', '4', 'h'));
    check_ids(&toy, "98712987", true, IDS(TOY_987, '1', '2', '9', '8', '7')); /* 987 129 87 */
    toy_close(&toy);
}

/* tekken-num3: numbers in threes from the right, and no contractions after a word. */
RF_TEST(tekken_num3_groups_numbers_from_the_right)
{
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){.pre = "tekken-num3"}, error, sizeof error));
    check_ids(&toy, "987", true, IDS(TOY_987));
    check_ids(&toy, "12987", true, IDS('1', '2', TOY_987));                   /* 12 987 */
    check_ids(&toy, "1987", true, IDS('1', TOY_987));                         /* 1 987 */
    check_ids(&toy, "987987", true, IDS(TOY_987, TOY_987));                   /* 987 987 */
    check_ids(&toy, "98712987", true, IDS('9', '8', '7', '1', '2', TOY_987)); /* 98 712 987 */
    check_ids(&toy, "hello987 987", true, IDS(TOY_HELLO, TOY_987, ' ', TOY_987));
    /* the run ends at a non-digit: each run is grouped on its own */
    check_ids(&toy, "1987x2987", true, IDS('1', TOY_987, 'x', '2', TOY_987));
    /* "hello's" is "hello" then "'s", where GPT-4o's regex keeps "hello's" one word: both
     * come out as the same bytes here, so this checks only that nothing else changed */
    check_ids(&toy, "hello's", true, IDS(TOY_HELLO, '\'', 's'));
    toy_close(&toy);
}

RF_TEST(special_tokens_split_the_text_longest_first)
{
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){0}, error, sizeof error));
    check_ids(&toy, "x<|a|>!y<|a|>", true, IDS('x', TOY_SPECIAL_A_BANG, 'y', TOY_SPECIAL_A));
    check_ids(&toy, "<|a|><|a|>", true, IDS(TOY_SPECIAL_A, TOY_SPECIAL_A));
    /* without parse_special, control tokens are text; user-defined ones still split */
    check_ids(&toy, "<|a|>", false, IDS('<', '|', 'a', '|', '>'));
    check_ids(&toy, "<|user|>", false, IDS(TOY_USER));
    toy_close(&toy);
}

RF_TEST(invalid_utf8_bytes_become_replacement_characters)
{
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){0}, error, sizeof error));
    /* 0xFF alone and a truncated 0xC3: U+FFFD (EF BF BD) each, as llama.cpp reads them */
    check_ids(&toy, "a\xFF", true, IDS('a', 0xEF, 0xBF, 0xBD));
    check_ids(&toy, "\xC3", true, IDS(0xEF, 0xBF, 0xBD));
    check_ids(&toy, "\xC3\xA9", true, IDS(0xC3, 0xA9)); /* valid: its two bytes */
    toy_close(&toy);
}

/*
 * This executable's malloc and realloc (-Wl,--wrap in tests/CMakeLists.txt) add up the bytes
 * asked of them while `counting`, then go to the real ones.
 */
static bool counting;
static size_t asked;

void *real_malloc(size_t size) __asm__("__real_malloc");
void *real_realloc(void *p, size_t size) __asm__("__real_realloc");
// NOLINTBEGIN(misc-use-internal-linkage): the linker has to find them
void *wrapped_malloc(size_t size) __asm__("__wrap_malloc");
void *wrapped_malloc(size_t size)
{
    asked += counting ? size : 0;
    return real_malloc(size);
}

void *wrapped_realloc(void *p, size_t size) __asm__("__wrap_realloc");
void *wrapped_realloc(void *p, size_t size)
{
    asked += counting ? size : 0;
    return real_realloc(p, size);
}
// NOLINTEND(misc-use-internal-linkage)

/* The bytes tokenizing n bytes of text asks of the allocator, and its tokens into ids. */
static size_t memory_asked(const struct toy *toy, const char *text, size_t n, int32_t *ids,
                           size_t *count)
{
    asked = 0;
    counting = true;
    *count = rf_tokenize(&toy->t, text, n, true, ids, n);
    counting = false;
    return asked;
}

/*
 * One word as long as the largest request body would ask for gigabytes at 264 bytes a byte
 * (what a word of 4-byte code points that all merge would need, taken for every word). It
 * asks for what its own bytes can need: 66 a byte, and the code points of the piece.
 */
RF_TEST(a_long_word_takes_memory_by_its_bytes)
{
    enum {
        N = 100000,
        A_BYTE = 80
    };
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){0}, error, sizeof error));
    char *text = malloc(N);
    int32_t *ids = malloc(N * sizeof *ids);
    if (text == nullptr || ids == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "no memory for the word");
        free(text);
        free(ids);
        toy_close(&toy);
        return;
    }
    size_t count = 0;

    memset(text, 'l', N); /* every pair a merge: as many bigrams as a word queues */
    RF_CHECK(memory_asked(&toy, text, N, ids, &count) < (size_t)A_BYTE * N);
    bool as_expected = count == N / 2;
    for (size_t i = 0; as_expected && i < count; i++) {
        as_expected = ids[i] == TOY_LL;
    }
    RF_CHECK(as_expected);

    /* 4-byte code points, each byte spelled in two: as many bytes and symbols as a word has */
    static const char grin[4] = {'\xF0', '\x9F', '\x98', '\x80'};
    for (size_t i = 0; i < N; i += sizeof grin) {
        memcpy(text + i, grin, sizeof grin);
    }
    RF_CHECK(memory_asked(&toy, text, N, ids, &count) < (size_t)A_BYTE * N);
    as_expected = count == N;
    for (size_t i = 0; as_expected && i < count; i++) {
        as_expected = ids[i] == (unsigned char)text[i];
    }
    RF_CHECK(as_expected);
    free(ids);
    free(text);
    toy_close(&toy);
}

RF_TEST(output_holds_at_most_capacity_and_the_count_is_the_whole)
{
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){0}, error, sizeof error));
    RF_CHECK_UINT_EQ(rf_tokenize(&toy.t, "xyz", 3, true, nullptr, 0), 3);
    int32_t ids[3] = {-1, -1, -1};
    RF_CHECK_UINT_EQ(rf_tokenize(&toy.t, "xyz", 3, true, ids, 2), 3);
    RF_CHECK(ids[0] == 'x' && ids[1] == 'y' && ids[2] == -1);
    RF_CHECK_UINT_EQ(rf_tokenize(&toy.t, "", 0, true, ids, 3), 0);
    RF_CHECK(rf_tokenizer_find(&toy.t, "hell", 4) == TOY_HELL);
    RF_CHECK(rf_tokenizer_find(&toy.t, "help", 4) == -1);
    toy_close(&toy);
}

/* Every tokenizer.ggml.pre name the loader knows gives its pre-tokenizer. */
RF_TEST(loader_knows_each_pre_tokenizer_by_its_names)
{
    static const struct {
        const char *name;
        enum rf_pre_tokenizer pre;
    } names[] = {{"inkling2", RF_PRE_GPT4O},
                 {"gpt-4o", RF_PRE_GPT4O},
                 {"qwen4", RF_PRE_QWEN35},
                 {"qwen35", RF_PRE_QWEN35},
                 {"tekken-num3", RF_PRE_TEKKEN_NUM3}};
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        struct toy toy;
        char error[128];
        if (RF_CHECK(
                toy_open(&toy, (struct toy_options){.pre = names[i].name}, error, sizeof error))) {
            RF_CHECK(toy.t.pre == names[i].pre);
        }
        toy_close(&toy);
    }
}

RF_TEST(loader_rejects_other_tokenizers_and_missing_parts)
{
    struct toy toy;
    char error[128];
    RF_CHECK(!toy_open(&toy, (struct toy_options){.model = "llama"}, error, sizeof error));
    RF_CHECK(strstr(error, "pre-tokenizer") != nullptr);
    toy_close(&toy);
    RF_CHECK(!toy_open(&toy, (struct toy_options){.pre = "qwen2"}, error, sizeof error));
    toy_close(&toy);
    RF_CHECK(!toy_open(&toy, (struct toy_options){.no_merges = true}, error, sizeof error));
    toy_close(&toy);
    RF_CHECK(!toy_open(&toy, (struct toy_options){.short_types = true}, error, sizeof error));
    toy_close(&toy);
}

/*
 * Any text, its pieces drawn from UTF-8 and from the toy's own words and special tokens so
 * that merges and splits happen, tokenizes to ids that decode back to that text, with or
 * without parse_special; and without it, no control token comes out.
 */
RF_PROPERTY(tokens_decode_back_to_the_text, 400)
{
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){0}, error, sizeof error));
    static const char *const pieces[] = {"he",    "ll",     "hello",    " w",  "wow", "el", " ",
                                         "<|a|>", "<|a|>!", "<|user|>", "<|a", "|>",  "!"};
    char text[96] = "";
    size_t n = 0;
    const size_t parts = rf_gen_length(gen, 12);
    for (size_t p = 0; p < parts; p++) {
        if (rf_gen_chance(gen, 50)) {
            const char *s = pieces[rf_gen_below(gen, sizeof pieces / sizeof *pieces)];
            const size_t len = strlen(s);
            if (n + len < sizeof text) {
                memcpy(text + n, s, len + 1);
                n += len;
            }
        } else {
            n += rf_gen_utf8(gen, text + n, sizeof text - n < 9 ? sizeof text - n : 9);
        }
    }
    const bool special = rf_gen_chance(gen, 50);
    int32_t ids[96];
    const size_t count = rf_tokenize(&toy.t, text, n, special, ids, 96);
    RF_REQUIRE(count <= 96);
    char back[sizeof text * 2];
    size_t m = 0;
    for (size_t i = 0; i < count; i++) {
        RF_CHECK(special || (ids[i] != TOY_SPECIAL_A && ids[i] != TOY_SPECIAL_A_BANG));
        m += rf_vocab_decode(&toy.t.vocab, ids[i], back + m, sizeof back - m);
        RF_REQUIRE(m < sizeof back);
    }
    RF_CHECK_UINT_EQ(m, n);
    if (m == n) {
        RF_CHECK_MEM_EQ(back, text, n);
    }
    toy_close(&toy);
}

/* No text of n bytes is fewer than n / longest tokens (rounded up): not with control tokens,
 * nor with invalid UTF-8, whose bytes are replacement characters of three. And some token is
 * that long. */
RF_PROPERTY(no_token_stands_for_more_than_the_longest, 400)
{
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){0}, error, sizeof error));
    size_t most = 0;
    for (size_t id = 0; id < toy.t.vocab.count; id++) {
        const size_t n = rf_vocab_decode(&toy.t.vocab, (int32_t)id, nullptr, 0);
        most = n > most ? n : most;
    }
    RF_CHECK_UINT_EQ(toy.t.longest, most);
    static const struct {
        const char *text;
        size_t n;
    } pieces[] = {{"hello", 5}, {"<|a|>!", 6}, {"<|user|>", 8},
                  {"\xff", 1},  {"\xc3", 1},   {" wow", 4}};
    char text[96] = "";
    size_t n = 0;
    const size_t parts = rf_gen_length(gen, 12);
    for (size_t p = 0; p < parts; p++) {
        if (rf_gen_chance(gen, 50)) {
            const size_t k = rf_gen_below(gen, sizeof pieces / sizeof *pieces);
            if (n + pieces[k].n <= sizeof text) {
                memcpy(text + n, pieces[k].text, pieces[k].n);
                n += pieces[k].n;
            }
        } else {
            n += rf_gen_utf8(gen, text + n, sizeof text - n < 9 ? sizeof text - n : 9);
        }
    }
    const size_t count = rf_tokenize(&toy.t, text, n, rf_gen_chance(gen, 50), nullptr, 0);
    RF_CHECK(count * toy.t.longest >= n);
    toy_close(&toy);
}

/* ---------------------------------------------------------------- marked stretches */

/* Tokenizes text with the stretches plain and checks the ids. */
static void check_marked(const struct toy *toy, const char *text, const struct rf_span *plain,
                         size_t n_plain, const int32_t *want, size_t want_count)
{
    int32_t ids[64];
    const size_t n = rf_tokenize_marked(&toy->t, text, strlen(text), plain, n_plain, ids, 64);
    if (RF_CHECK_UINT_EQ(n, want_count)) {
        RF_CHECK_MEM_EQ(ids, want, n * sizeof *ids);
    }
}

#define PLAIN(...)                                                                                 \
    ((const struct rf_span[]){__VA_ARGS__}),                                                       \
        sizeof((const struct rf_span[]){__VA_ARGS__}) / sizeof(struct rf_span)

RF_TEST(a_control_token_in_a_plain_stretch_is_text)
{
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){0}, error, sizeof error));
    /* the template's token, then the same spelling in someone's text */
    check_marked(&toy, "<|a|>x<|a|>", PLAIN({6, 5}),
                 IDS(TOY_SPECIAL_A, 'x', '<', '|', 'a', '|', '>'));
    check_marked(&toy, "<|a|>x<|a|>", PLAIN({0, 5}),
                 IDS('<', '|', 'a', '|', '>', 'x', TOY_SPECIAL_A));
    /* one byte of it is enough, the first or the last: a text cannot finish a token the
     * template began, nor begin one it ends */
    check_marked(&toy, "<|a|>", PLAIN({0, 1}), IDS('<', '|', 'a', '|', '>'));
    check_marked(&toy, "<|a|>", PLAIN({4, 1}), IDS('<', '|', 'a', '|', '>'));
    check_marked(&toy, "<|a|>", PLAIN({2, 1}), IDS('<', '|', 'a', '|', '>'));
    /* a stretch beside it leaves it a token */
    check_marked(&toy, "x<|a|>y", PLAIN({0, 1}, {6, 1}), IDS('x', TOY_SPECIAL_A, 'y'));
    /* the longer token has a plain byte, the shorter one inside it has none */
    check_marked(&toy, "<|a|>!", PLAIN({5, 1}), IDS(TOY_SPECIAL_A, '!'));
    /* after one that stays text, the next is found */
    check_marked(&toy, "<|a|><|a|>", PLAIN({1, 2}), IDS('<', '|', 'a', '|', '>', TOY_SPECIAL_A));
    /* an empty stretch has no byte */
    check_marked(&toy, "<|a|>", PLAIN({2, 0}), IDS(TOY_SPECIAL_A));
    check_marked(&toy, "<|a|>", PLAIN({2, 0}, {3, 1}), IDS('<', '|', 'a', '|', '>'));
    /* a user-defined token is one wherever it is written, as without parse_special */
    check_marked(&toy, "<|user|>", PLAIN({0, 8}), IDS(TOY_USER));
    /* merges go across a stretch's ends: it marks control tokens, it does not cut the text */
    check_marked(&toy, "hello", PLAIN({2, 2}), IDS(TOY_HELLO));
    /* the count without room for the ids */
    RF_CHECK_UINT_EQ(rf_tokenize_marked(&toy.t, "<|a|>x", 6, PLAIN({0, 5}), nullptr, 0), 6);
    RF_CHECK_UINT_EQ(rf_tokenize_marked(&toy.t, "", 0, nullptr, 0, nullptr, 0), 0);
    toy_close(&toy);
}

/*
 * The model of rf_tokenize_marked, written the long way: each special token, longest first,
 * takes its occurrences left to right where no byte is taken yet and, for a control token,
 * none is in a plain stretch; what is left between them is tokenized as text.
 */
enum {
    MODEL_TEXT = 96
};

struct model {
    int owner[MODEL_TEXT]; /* which of toy_special a byte is of, or -1 */
    bool plain[MODEL_TEXT];
};

enum {
    MODEL_USER = 2 /* toy_special's user-defined token: TOY_USER */
};

/* toy_special[which] takes its occurrences in the n bytes of text. */
static void model_take(struct model *m, const char *text, size_t n, int which)
{
    const char *spelled = toy_special[which];
    const size_t len = strlen(spelled);
    for (size_t i = 0; i + len <= n;) {
        bool takes = memcmp(text + i, spelled, len) == 0;
        for (size_t j = i; takes && j < i + len; j++) {
            takes = m->owner[j] < 0 && (which == MODEL_USER || !m->plain[j]);
        }
        for (size_t j = i; takes && j < i + len; j++) {
            m->owner[j] = which;
        }
        i += takes ? len : 1;
    }
}

static size_t marked_model(const struct toy *toy, const char *text, size_t n,
                           const struct rf_span *plain, size_t n_plain, int32_t *out,
                           size_t capacity)
{
    static_assert(TOY_SPECIAL_A + MODEL_USER == TOY_USER);
    struct model m = {0};
    if (!RF_CHECK(n <= MODEL_TEXT)) {
        return SIZE_MAX;
    }
    for (size_t i = 0; i < n; i++) {
        m.owner[i] = -1;
    }
    for (size_t k = 0; k < n_plain; k++) {
        for (size_t i = plain[k].start; i < plain[k].start + plain[k].size && i < n; i++) {
            m.plain[i] = true;
        }
    }
    for (int which = MODEL_USER; which >= 0; which--) { /* the longest first */
        model_take(&m, text, n, which);
    }
    size_t count = 0;
    for (size_t i = 0; i < n;) {
        size_t end = i;
        if (count >= capacity) {
            rf_test_fail(__FILE__, __LINE__, "the model's ids do not fit");
            return SIZE_MAX;
        }
        if (m.owner[i] >= 0) {
            out[count++] = TOY_SPECIAL_A + m.owner[i];
            end = i + strlen(toy_special[m.owner[i]]);
        } else {
            while (end < n && m.owner[end] < 0) {
                end++;
            }
            const size_t made =
                rf_tokenize(&toy->t, text + i, end - i, false, out + count, capacity - count);
            if (made > capacity - count) {
                rf_test_fail(__FILE__, __LINE__, "the model's ids do not fit");
                return SIZE_MAX;
            }
            count += made;
        }
        i = end;
    }
    return count;
}

/*
 * Any text of the toy's words, special tokens and pieces of them, with any plain stretches:
 * rf_tokenize_marked gives the model's ids. With no stretch that is rf_tokenize with
 * parse_special, with one over the whole text rf_tokenize without.
 */
RF_PROPERTY(marked_stretches_keep_control_tokens_text, 600)
{
    struct toy toy;
    char error[128];
    RF_REQUIRE(toy_open(&toy, (struct toy_options){0}, error, sizeof error));
    static const char *const pieces[] = {"he",     "hello",    " w",  "<|a|>", "<|a|>", "<|a|>!",
                                         "<|a|>!", "<|user|>", "<|a", "|>",    "!",     "<"};
    char text[96] = "";
    size_t n = 0;
    const size_t parts = rf_gen_length(gen, 14);
    for (size_t p = 0; p < parts; p++) {
        const char *s = pieces[rf_gen_below(gen, sizeof pieces / sizeof *pieces)];
        const size_t len = strlen(s);
        if (n + len < sizeof text) {
            memcpy(text + n, s, len + 1);
            n += len;
        }
    }
    /* up to four stretches in order, some empty, some touching, the last maybe past the end */
    struct rf_span plain[4];
    size_t n_plain = rf_gen_below(gen, 5);
    size_t at = 0;
    for (size_t k = 0; k < n_plain; k++) {
        at += rf_gen_below(gen, 9);
        plain[k] = (struct rf_span){at, rf_gen_below(gen, 8)};
        at += plain[k].size;
    }
    const unsigned kind = (unsigned)rf_gen_below(gen, 8);
    if (kind == 0) {
        n_plain = 0;
    } else if (kind == 1) {
        plain[0] = (struct rf_span){0, n + rf_gen_below(gen, 2)};
        n_plain = 1;
    }
    int32_t got[96];
    int32_t want[96];
    const size_t count = rf_tokenize_marked(&toy.t, text, n, plain, n_plain, got, 96);
    const size_t model = marked_model(&toy, text, n, plain, n_plain, want, 96);
    if (RF_CHECK_UINT_EQ(count, model)) {
        RF_CHECK_MEM_EQ(got, want, count * sizeof *got);
    }
    if (kind < 2) {
        const size_t plainly = rf_tokenize(&toy.t, text, n, kind == 0, want, 96);
        if (RF_CHECK_UINT_EQ(count, plainly)) {
            RF_CHECK_MEM_EQ(got, want, count * sizeof *got);
        }
    }
    toy_close(&toy);
}
