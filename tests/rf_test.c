#include "rf_test.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*
 * Sanitizer hooks: the runtime looks these functions up by name, so they need these reserved
 * names and external linkage.
 *
 * LeakSanitizer reads its built-in suppressions from __lsan_default_suppressions, so a test
 * binary run by hand behaves as it does under CTest. Only third-party code belongs here, each
 * with the reason. The HSA runtime under libamdhip64 allocates its device, queue and signal
 * state once per process and never frees it. A leak that passes through rifosh code on its way
 * into the runtime is still reported, because the stack must match the library to be
 * suppressed. print_suppressions=0 keeps the list of matched suppressions out of the output.
 */
// NOLINTBEGIN(cert-dcl37-c,cert-dcl51-cpp,bugprone-reserved-identifier,misc-use-internal-linkage,readability-identifier-naming)
const char *__lsan_default_suppressions(void);
const char *__lsan_default_suppressions(void)
{
    return "leak:libhsa-runtime64.so\n";
}

const char *__lsan_default_options(void);
const char *__lsan_default_options(void)
{
    return "print_suppressions=0";
}
// NOLINTEND(cert-dcl37-c,cert-dcl51-cpp,bugprone-reserved-identifier,misc-use-internal-linkage,readability-identifier-naming)

static struct rf_test_case *first_case;
static struct rf_test_case **next_slot = &first_case;
static unsigned failed_checks;

void rf_test_register(struct rf_test_case *test_case)
{
    test_case->next = nullptr;
    *next_slot = test_case;
    next_slot = &test_case->next;
}

void rf_test_fail(const char *file, int line, const char *format, ...)
{
    failed_checks++;
    printf("%s:%d: ", file, line);
    va_list args;
    va_start(args, format);
    vprintf(format, args);
    va_end(args);
    putchar('\n');
}

size_t rf_test_resident_file_bytes(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return 0;
    }
    static const char key[] = "RssFile:";
    char line[256];
    unsigned long long kb = 0;
    while (fgets(line, sizeof line, f) != nullptr) {
        if (strncmp(line, key, sizeof key - 1) == 0) {
            kb = strtoull(line + sizeof key - 1, nullptr, 10); /* 0 if it is no number */
            break;
        }
    }
    (void)fclose(f);
    return (size_t)kb * 1024;
}

bool rf_test_same_float(float a, float b)
{
    uint32_t x = 0;
    uint32_t y = 0;
    memcpy(&x, &a, sizeof x);
    memcpy(&y, &b, sizeof y);
    return x == y;
}

bool rf_test_near(double actual, double expected, double abs_tol, double rel_tol)
{
    if (actual == expected) {
        return true;
    }
    if (!isfinite(actual) || !isfinite(expected)) {
        return false;
    }
    double scale = fmax(fabs(actual), fabs(expected));
    return fabs(actual - expected) <= abs_tol + rel_tol * scale;
}

bool rf_test_check(const char *file, int line, bool ok, const char *expr)
{
    if (!ok) {
        rf_test_fail(file, line, "check failed: %s", expr);
    }
    return ok;
}

bool rf_test_check_int(const char *file, int line, long long actual, long long expected,
                       const char *actual_expr, const char *expected_expr)
{
    if (actual == expected) {
        return true;
    }
    rf_test_fail(file, line, "%s == %s failed: %lld vs %lld", actual_expr, expected_expr, actual,
                 expected);
    return false;
}

bool rf_test_check_uint(const char *file, int line, unsigned long long actual,
                        unsigned long long expected, const char *actual_expr,
                        const char *expected_expr)
{
    if (actual == expected) {
        return true;
    }
    rf_test_fail(file, line, "%s == %s failed: %llu (0x%llx) vs %llu (0x%llx)", actual_expr,
                 expected_expr, actual, actual, expected, expected);
    return false;
}

bool rf_test_check_str(const char *file, int line, const char *actual, const char *expected,
                       const char *actual_expr, const char *expected_expr)
{
    if (actual != nullptr && expected != nullptr && strcmp(actual, expected) == 0) {
        return true;
    }
    rf_test_fail(file, line, "%s == %s failed: \"%s\" vs \"%s\"", actual_expr, expected_expr,
                 actual != nullptr ? actual : "(null)", expected != nullptr ? expected : "(null)");
    return false;
}

bool rf_test_check_mem(const char *file, int line, const void *actual, const void *expected,
                       size_t size, const char *actual_expr, const char *expected_expr)
{
    const unsigned char *a = actual;
    const unsigned char *e = expected;
    for (size_t i = 0; i < size; i++) {
        if (a[i] != e[i]) {
            rf_test_fail(file, line, "%s == %s failed: byte %zu of %zu is 0x%02x vs 0x%02x",
                         actual_expr, expected_expr, i, size, (unsigned)a[i], (unsigned)e[i]);
            return false;
        }
    }
    return true;
}

bool rf_test_check_near(const char *file, int line, double actual, double expected, double abs_tol,
                        double rel_tol, const char *actual_expr, const char *expected_expr)
{
    if (rf_test_near(actual, expected, abs_tol, rel_tol)) {
        return true;
    }
    rf_test_fail(file, line, "%s ~= %s failed: %.17g vs %.17g (abs_tol %g, rel_tol %g)",
                 actual_expr, expected_expr, actual, expected, abs_tol, rel_tol);
    return false;
}

bool rf_test_check_f32_array(const char *file, int line, const float *actual, const float *expected,
                             size_t count, double abs_tol, double rel_tol, const char *actual_expr,
                             const char *expected_expr)
{
    size_t mismatches = 0;
    size_t first = 0;
    size_t worst = 0;
    double worst_error = -1.0;
    for (size_t i = 0; i < count; i++) {
        double a = (double)actual[i];
        double e = (double)expected[i];
        if (rf_test_near(a, e, abs_tol, rel_tol)) {
            continue;
        }
        if (mismatches == 0) {
            first = i;
        }
        mismatches++;
        /* A NaN or infinite element counts as the worst possible error. */
        double error = isfinite(a) && isfinite(e) ? fabs(a - e) : (double)INFINITY;
        if (error > worst_error) {
            worst_error = error;
            worst = i;
        }
    }
    if (mismatches == 0) {
        return true;
    }
    rf_test_fail(file, line,
                 "%s ~= %s failed: %zu of %zu elements differ (abs_tol %g, rel_tol %g); "
                 "first [%zu] %.9g vs %.9g; worst [%zu] %.9g vs %.9g",
                 actual_expr, expected_expr, mismatches, count, abs_tol, rel_tol, first,
                 (double)actual[first], (double)expected[first], worst, (double)actual[worst],
                 (double)expected[worst]);
    return false;
}

/* --- Property tests ------------------------------------------------------------------------ */

/* SplitMix64: a 64-bit state stepped by a constant and mixed; small, fast and good enough. */
static uint64_t splitmix(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15U);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9U;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBU;
    return z ^ (z >> 31);
}

uint64_t rf_gen_u64(struct rf_gen *g)
{
    return splitmix(&g->state);
}

uint64_t rf_gen_below(struct rf_gen *g, uint64_t n)
{
    /* below 2^64 mod n the values would be one more likely than the rest: drawn again */
    const uint64_t skip = (0 - n) % n;
    uint64_t x = rf_gen_u64(g);
    while (x < skip) {
        x = rf_gen_u64(g);
    }
    return x % n;
}

bool rf_gen_chance(struct rf_gen *g, unsigned percent)
{
    return rf_gen_below(g, 100) < percent;
}

size_t rf_gen_length(struct rf_gen *g, size_t max)
{
    size_t bound = max / 100 * g->size + max % 100 * g->size / 100;
    if (bound == 0 && max > 0) {
        bound = 1;
    }
    return (size_t)rf_gen_below(g, (uint64_t)bound + 1);
}

void rf_gen_bytes(struct rf_gen *g, void *out, size_t n)
{
    unsigned char *p = out;
    for (size_t i = 0; i < n; i += 8) {
        const uint64_t x = rf_gen_u64(g);
        memcpy(p + i, &x, n - i < 8 ? n - i : 8);
    }
}

/* One code point of the mix rf_gen_utf8 describes. */
static uint32_t gen_code_point(struct rf_gen *g)
{
    const uint64_t kind = rf_gen_below(g, 20);
    if (kind < 10) {
        return 0x20 + (uint32_t)rf_gen_below(g, 0x7F - 0x20);
    }
    if (kind < 12) {
        return rf_gen_chance(g, 10) ? 0x7F : (uint32_t)rf_gen_below(g, 0x20);
    }
    if (kind < 13) {
        return (uint32_t)"\"\\/"[rf_gen_below(g, 3)];
    }
    if (kind < 16) {
        return 0x80 + (uint32_t)rf_gen_below(g, 0x800 - 0x80);
    }
    if (kind < 19) {
        const uint32_t c = 0x800 + (uint32_t)rf_gen_below(g, 0x10000 - 0x800 - 0x800);
        return c < 0xD800 ? c : c + 0x800; /* past the surrogates */
    }
    return 0x10000 + (uint32_t)rf_gen_below(g, 0x110000 - 0x10000);
}

size_t rf_gen_utf8(struct rf_gen *g, char *out, size_t capacity)
{
    const size_t target = rf_gen_length(g, capacity - 1);
    size_t n = 0;
    while (n < target) {
        const uint32_t c = gen_code_point(g);
        unsigned char u[4];
        size_t len = 0;
        if (c < 0x80) {
            u[len++] = (unsigned char)c;
        } else if (c < 0x800) {
            u[len++] = (unsigned char)(0xC0 | c >> 6);
            u[len++] = (unsigned char)(0x80 | (c & 0x3F));
        } else if (c < 0x10000) {
            u[len++] = (unsigned char)(0xE0 | c >> 12);
            u[len++] = (unsigned char)(0x80 | (c >> 6 & 0x3F));
            u[len++] = (unsigned char)(0x80 | (c & 0x3F));
        } else {
            u[len++] = (unsigned char)(0xF0 | c >> 18);
            u[len++] = (unsigned char)(0x80 | (c >> 12 & 0x3F));
            u[len++] = (unsigned char)(0x80 | (c >> 6 & 0x3F));
            u[len++] = (unsigned char)(0x80 | (c & 0x3F));
        }
        if (n + len > capacity - 1) {
            break;
        }
        memcpy(out + n, u, len);
        n += len;
    }
    out[n] = '\0';
    return n;
}

void rf_test_property(const char *name, unsigned runs, void (*body)(struct rf_gen *gen))
{
    uint64_t seed = 0xCBF29CE484222325U; /* FNV-1a of the name */
    for (const char *c = name; *c != '\0'; c++) {
        seed = (seed ^ (unsigned char)*c) * 0x100000001B3U;
    }
    long long only = -1;
    const char *env = getenv("RIFOSH_SEED");
    if (env != nullptr && strcmp(env, "random") == 0) {
        struct timespec now;
        (void)timespec_get(&now, TIME_UTC);
        uint64_t mix = (uint64_t)now.tv_sec * 1000000000U + (uint64_t)now.tv_nsec;
        seed ^= splitmix(&mix);
        printf("%s: RIFOSH_SEED=%llu\n", name, (unsigned long long)seed);
    } else if (env != nullptr && *env != '\0') {
        char *end = nullptr;
        seed = strtoull(env, &end, 0);
        if (*end == ':') {
            only = strtoll(end + 1, nullptr, 0);
        }
    }
    const char *scale = getenv("RIFOSH_RUNS");
    const unsigned long times = scale != nullptr ? strtoul(scale, nullptr, 0) : 1;
    runs *= times > 0 ? (unsigned)times : 1U;

    for (unsigned run = 0; run < runs; run++) {
        if (only >= 0 && run != (unsigned long long)only) {
            continue;
        }
        uint64_t state = seed ^ (run * 0xD1B54A32D192ED03U);
        struct rf_gen gen = {.state = splitmix(&state),
                             .size = runs > 1 ? run * 100 / (runs - 1) : 100};
        const unsigned before = failed_checks;
        body(&gen);
        /* body changes failed_checks through rf_test_fail; cppcheck cannot see that */
        // cppcheck-suppress knownConditionTrueFalse
        if (failed_checks > before) {
            printf("%s: failed at run %u of %u (size %u); RIFOSH_SEED=%llu:%u%s runs it alone\n",
                   name, run, runs, gen.size, (unsigned long long)seed, run,
                   times > 1 ? " with the same RIFOSH_RUNS" : "");
            return;
        }
    }
}

void rf_test_skip(const char *file, int line, const char *reason)
{
    printf("%s:%d: skipped: %s\n", file, line, reason);
    exit(77);
}

int main(int argc, char **argv)
{
    const char *filter = nullptr;
    bool list_only = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--list") == 0) {
            list_only = true;
        } else {
            filter = argv[i];
        }
    }

    unsigned ran = 0;
    unsigned failed = 0;
    for (const struct rf_test_case *test_case = first_case; test_case != nullptr;
         test_case = test_case->next) {
        if (filter != nullptr && strstr(test_case->name, filter) == nullptr) {
            continue;
        }
        if (list_only) {
            puts(test_case->name);
            continue;
        }
        failed_checks = 0;
        test_case->fn();
        ran++;
        /* The test body changes failed_checks through rf_test_fail; cppcheck cannot see that. */
        // cppcheck-suppress knownConditionTrueFalse
        if (failed_checks > 0) {
            failed++;
            printf("FAIL %s\n", test_case->name);
        } else {
            printf("ok   %s\n", test_case->name);
        }
    }
    if (list_only) {
        return EXIT_SUCCESS;
    }

    printf("%u tests, %u failed\n", ran, failed);
    return ran > 0 && failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
