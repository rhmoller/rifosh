#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        puts("rifosh " RIFOSH_VERSION);
        return EXIT_SUCCESS;
    }
    fputs("usage: rifosh --version\n", stderr);
    return EXIT_FAILURE;
}
