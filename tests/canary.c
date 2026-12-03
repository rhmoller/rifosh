/*
 * Deliberately broken code. Each mode commits one bug that a sanitizer must report, and
 * CTest passes the canary only when that report appears in the output. A build whose
 * instrumentation was lost or switched off therefore fails instead of going quietly green.
 *
 * The volatile qualifiers stop the compiler from diagnosing or deleting the bugs.
 */

#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int heap_overflow(void)
{
    volatile size_t size = 8;
    char *volatile block = malloc(size);
    if (block == nullptr) {
        return 2;
    }
    block[size] = 1;
    free(block);
    return 0;
}

static int use_after_free(void)
{
    char *volatile block = malloc(8);
    if (block == nullptr) {
        return 2;
    }
    block[0] = 1;
    free(block);
    return block[0];
}

static int leak(void)
{
    void *volatile block = malloc(64);
    block = nullptr;
    return block != nullptr;
}

static int signed_overflow(void)
{
    volatile int value = INT_MAX;
    int next = value + 1;
    return next == INT_MIN;
}

static int out_of_bounds_index(void)
{
    int table[4] = {1, 2, 3, 4};
    volatile int index = 4;
    return table[index];
}

static int uninitialised_read(void)
{
    int *volatile values = malloc(4 * sizeof(int));
    if (values == nullptr) {
        return 2;
    }
    if (values[1] != 0) {
        puts("non-zero");
    }
    free(values);
    return 0;
}

static int race_counter;

/*
 * pthreads rather than C11 <threads.h>: glibc's thrd_create starts the thread through an
 * internal symbol that ThreadSanitizer cannot intercept, and the runtime then crashes.
 */
static void *race_worker(void *arg)
{
    for (int i = 0; i < 100000; i++) {
        race_counter++;
    }
    return arg;
}

static int data_race(void)
{
    pthread_t first;
    pthread_t second;
    if (pthread_create(&first, nullptr, race_worker, nullptr) != 0) {
        return 2;
    }
    if (pthread_create(&second, nullptr, race_worker, nullptr) != 0) {
        return 2;
    }
    pthread_join(first, nullptr);
    pthread_join(second, nullptr);
    return race_counter == 0;
}

int main(int argc, char **argv)
{
    static const struct {
        const char *name;
        int (*run)(void);
    } modes[] = {
        {"heap-overflow", heap_overflow},
        {"use-after-free", use_after_free},
        {"leak", leak},
        {"signed-overflow", signed_overflow},
        {"out-of-bounds-index", out_of_bounds_index},
        {"uninitialised-read", uninitialised_read},
        {"data-race", data_race},
    };

    if (argc == 2) {
        for (size_t i = 0; i < sizeof modes / sizeof modes[0]; i++) {
            if (strcmp(argv[1], modes[i].name) == 0) {
                int result = modes[i].run();
                printf("canary %s returned %d without a sanitizer report\n", modes[i].name, result);
                return EXIT_SUCCESS;
            }
        }
    }
    fputs("usage: sanitizer_canary <mode>\n", stderr);
    return EXIT_FAILURE;
}
