#ifndef RF_TEST_H
#define RF_TEST_H

/*
 * Minimal unit-test harness. A test file defines cases with RF_TEST and links against
 * rf_test, which provides main():
 *
 *     RF_TEST(adds_small_numbers)
 *     {
 *         RF_CHECK_INT_EQ(1 + 1, 2);
 *     }
 *
 * The executable runs every case, or only those whose name contains argv[1], and exits
 * non-zero if a check failed or no case ran. `--list` prints the case names.
 *
 * RF_CHECK_* records a failure and carries on; RF_REQUIRE leaves the test body, for
 * conditions the rest of the test depends on.
 */

#include <stddef.h>
#include <stdint.h>

struct rf_test_case {
    const char *name;
    void (*fn)(void);
    struct rf_test_case *next;
};

void rf_test_register(struct rf_test_case *test_case);

#define RF_TEST(test_name)                                                                         \
    static void rf_test_body_##test_name(void);                                                    \
    [[gnu::constructor]] static void rf_test_ctor_##test_name(void)                                \
    {                                                                                              \
        static struct rf_test_case test_case = {.name = #test_name,                                \
                                                .fn = rf_test_body_##test_name};                   \
        rf_test_register(&test_case);                                                              \
    }                                                                                              \
    static void rf_test_body_##test_name(void)

/*
 * Property tests: a case that holds for every input of a kind, checked on generated inputs.
 *
 *     RF_PROPERTY(escaped_strings_parse_back, 500)
 *     {
 *         char s[64];
 *         const size_t n = rf_gen_utf8(gen, s, sizeof s);
 *         ...checks on s...
 *     }
 *
 * The body runs `runs` times with gen, a generator seeded from the case's name (the same
 * inputs every time, as tests must be) and the run's index. gen->size grows from 0 to 100
 * over the runs and bounds the lengths the rf_gen_* functions pick, so the first failing run
 * is usually one of the smallest failing inputs; there is no other shrinking. At the first
 * failing run the case stops and names it: RIFOSH_SEED=SEED:RUN runs that one input again,
 * RIFOSH_SEED=SEED every run from another seed, RIFOSH_SEED=random from a new one each time
 * (printed), and RIFOSH_RUNS=K multiplies every case's runs by K for a longer search.
 */
struct rf_gen {
    uint64_t state;
    unsigned size; /* 0 to 100 */
};

#define RF_PROPERTY(test_name, runs)                                                               \
    static void rf_property_##test_name(struct rf_gen *gen);                                       \
    RF_TEST(test_name)                                                                             \
    {                                                                                              \
        rf_test_property(#test_name, (runs), rf_property_##test_name);                             \
    }                                                                                              \
    static void rf_property_##test_name(struct rf_gen *gen)

void rf_test_property(const char *name, unsigned runs, void (*body)(struct rf_gen *gen));

/* 64 random bits. */
uint64_t rf_gen_u64(struct rf_gen *g);
/* Uniform in 0 .. n - 1 (n > 0). */
uint64_t rf_gen_below(struct rf_gen *g, uint64_t n);
/* True percent times in 100. */
bool rf_gen_chance(struct rf_gen *g, unsigned percent);
/* A length in 0 .. max, up to max * size / 100 (at least 1 when max is). */
size_t rf_gen_length(struct rf_gen *g, size_t max);
/* n random bytes. */
void rf_gen_bytes(struct rf_gen *g, void *out, size_t n);
/*
 * Valid UTF-8 of at most capacity - 1 bytes, NUL-terminated (it may hold NULs too): mostly
 * ASCII, with control characters, quotes and backslashes, and two-, three- and four-byte
 * characters (no surrogates). Returns its length.
 */
size_t rf_gen_utf8(struct rf_gen *g, char *out, size_t capacity);

/*
 * Ends the whole test executable as skipped (exit status 77, which CTest reports as "Not Run"),
 * for a test that cannot run here, such as a GPU test without a GPU.
 */
#define RF_SKIP(reason) rf_test_skip(__FILE__, __LINE__, (reason))

[[noreturn]] void rf_test_skip(const char *file, int line, const char *reason);

#define RF_CHECK(expr) rf_test_check(__FILE__, __LINE__, (expr), #expr)

#define RF_REQUIRE(expr)                                                                           \
    do {                                                                                           \
        if (!rf_test_check(__FILE__, __LINE__, (expr), #expr)) {                                   \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define RF_CHECK_INT_EQ(actual, expected)                                                          \
    rf_test_check_int(__FILE__, __LINE__, (long long)(actual), (long long)(expected), #actual,     \
                      #expected)

#define RF_CHECK_UINT_EQ(actual, expected)                                                         \
    rf_test_check_uint(__FILE__, __LINE__, (unsigned long long)(actual),                           \
                       (unsigned long long)(expected), #actual, #expected)

#define RF_CHECK_STR_EQ(actual, expected)                                                          \
    rf_test_check_str(__FILE__, __LINE__, (actual), (expected), #actual, #expected)

#define RF_CHECK_MEM_EQ(actual, expected, size)                                                    \
    rf_test_check_mem(__FILE__, __LINE__, (actual), (expected), (size), #actual, #expected)

/* Passes when |actual - expected| <= abs_tol + rel_tol * max(|actual|, |expected|). */
#define RF_CHECK_NEAR(actual, expected, abs_tol, rel_tol)                                          \
    rf_test_check_near(__FILE__, __LINE__, (double)(actual), (double)(expected), (abs_tol),        \
                       (rel_tol), #actual, #expected)

/* Element-wise RF_CHECK_NEAR over two float arrays; reports the first and the worst mismatch. */
#define RF_CHECK_F32_ARRAY_NEAR(actual, expected, count, abs_tol, rel_tol)                         \
    rf_test_check_f32_array(__FILE__, __LINE__, (actual), (expected), (count), (abs_tol),          \
                            (rel_tol), #actual, #expected)

/*
 * The comparison behind the NEAR checks. Equal values always match, including equal
 * infinities; otherwise a NaN or an infinity on either side never matches.
 */
bool rf_test_near(double actual, double expected, double abs_tol, double rel_tol);

/* Whether two floats have the same bits: exact equality that also tells -0 from 0. */
bool rf_test_same_float(float a, float b);

/* The file pages resident in this process, in bytes (RssFile of /proc/self/status): what it
 * has mapped and read of its files. 0 if the kernel does not say. */
size_t rf_test_resident_file_bytes(void);

[[gnu::format(printf, 3, 4)]] void rf_test_fail(const char *file, int line, const char *format,
                                                ...);

bool rf_test_check(const char *file, int line, bool ok, const char *expr);
bool rf_test_check_int(const char *file, int line, long long actual, long long expected,
                       const char *actual_expr, const char *expected_expr);
bool rf_test_check_uint(const char *file, int line, unsigned long long actual,
                        unsigned long long expected, const char *actual_expr,
                        const char *expected_expr);
bool rf_test_check_str(const char *file, int line, const char *actual, const char *expected,
                       const char *actual_expr, const char *expected_expr);
bool rf_test_check_mem(const char *file, int line, const void *actual, const void *expected,
                       size_t size, const char *actual_expr, const char *expected_expr);
bool rf_test_check_near(const char *file, int line, double actual, double expected, double abs_tol,
                        double rel_tol, const char *actual_expr, const char *expected_expr);
bool rf_test_check_f32_array(const char *file, int line, const float *actual, const float *expected,
                             size_t count, double abs_tol, double rel_tol, const char *actual_expr,
                             const char *expected_expr);

#endif
