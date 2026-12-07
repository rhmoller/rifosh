#include "rf_test.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
