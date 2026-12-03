/*
 * Replays corpus files through a fuzz target without libFuzzer, so the corpus runs as an
 * ordinary regression test under every compiler and sanitizer.
 *
 * Usage: <target>_replay <file-or-directory>...
 */

#include "fuzz_target.h"
#include "rf_file.h"

#include <dirent.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static bool replay_file(const char *path)
{
    uint8_t *data = nullptr;
    size_t size = 0;
    if (!rf_read_file(path, &data, &size)) {
        return false;
    }
    LLVMFuzzerTestOneInput(data, size);
    free(data);
    return true;
}

static bool replay_path(const char *path, unsigned *replayed)
{
    DIR *dir = opendir(path);
    if (dir == nullptr) {
        if (!replay_file(path)) {
            return false;
        }
        (*replayed)++;
        return true;
    }

    bool ok = true;
    const struct dirent *entry = nullptr;
    while (ok && (entry = readdir(dir)) != nullptr) {
        if (entry->d_name[0] == '.') {
            continue;
        }
        char child[4096];
        int length = snprintf(child, sizeof child, "%s/%s", path, entry->d_name);
        if (length < 0 || (size_t)length >= sizeof child) {
            fprintf(stderr, "%s/%s: path too long\n", path, entry->d_name);
            ok = false;
        } else if (replay_file(child)) {
            (*replayed)++;
        } else {
            ok = false;
        }
    }
    closedir(dir);
    return ok;
}

int main(int argc, char **argv)
{
    /* The empty input is always worth a run and needs no corpus file. */
    LLVMFuzzerTestOneInput(nullptr, 0);

    unsigned replayed = 0;
    for (int i = 1; i < argc; i++) {
        if (!replay_path(argv[i], &replayed)) {
            return EXIT_FAILURE;
        }
    }
    printf("replayed %u corpus inputs\n", replayed);
    return EXIT_SUCCESS;
}
