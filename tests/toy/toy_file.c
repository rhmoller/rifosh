/*
 * Writes the toy family's model file (toy_family.h): toy_file PATH. The build makes one for
 * the tests (tests/CMakeLists.txt).
 */
#include "toy_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc != 2) {
        (void)fputs("usage: toy_file PATH\n", stderr);
        return EXIT_FAILURE;
    }
    struct toy_image image = toy_build((struct toy_options){.architecture = "toy"});
    FILE *f = fopen(argv[1], "wb");
    const bool written = f != nullptr && fwrite(image.bytes, 1, image.size, f) == image.size;
    const bool closed = f != nullptr && fclose(f) == 0;
    free(image.bytes);
    if (!written || !closed) {
        (void)fprintf(stderr, "toy_file: cannot write %s\n", argv[1]);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
