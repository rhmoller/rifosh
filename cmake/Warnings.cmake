# Warning flags shared by every target, plus the few code-generation flags that are not
# tied to a sanitizer. C and HIP get separate lists: several C warnings are invalid in C++,
# and the HIP compiler is always ROCm's clang even when C is built with gcc.

set(c_warnings
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wconversion
    -Wsign-conversion
    -Wdouble-promotion
    -Wformat=2
    -Wnull-dereference
    -Wundef
    -Wunused-macros
    -Wcast-qual
    -Wcast-align
    -Wpointer-arith
    -Wwrite-strings
    -Wbad-function-cast
    -Wmissing-prototypes
    -Wmissing-variable-declarations
    -Wredundant-decls
    -Wnested-externs
    -Winit-self
    -Wimplicit-fallthrough
    -Wvla
    -Walloca)

if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
    list(APPEND c_warnings
        -Wlogical-op
        -Wduplicated-cond
        -Wduplicated-branches
        -Wjump-misses-init
        -Wcast-align=strict
        -Wformat-overflow=2
        -Wformat-truncation=2
        -Wformat-signedness
        -Wstringop-overflow=4
        -Warray-bounds=2
        -Wshift-overflow=2
        -Wtrampolines)
elseif(CMAKE_C_COMPILER_ID MATCHES "Clang")
    list(APPEND c_warnings
        -Wcomma
        -Wassign-enum
        -Wconditional-uninitialized
        -Wloop-analysis
        -Wshift-sign-overflow
        -Wextra-semi-stmt
        -Wunreachable-code-aggressive
        -Warray-bounds-pointer-arithmetic
        -Wformat-type-confusion
        -Wthread-safety)
else()
    message(FATAL_ERROR "Unsupported compiler ${CMAKE_C_COMPILER_ID}: rifosh builds with gcc or clang")
endif()

set(hip_warnings
    -Wall
    -Wextra
    -Wshadow
    -Wconversion
    -Wsign-conversion
    -Wdouble-promotion
    -Wformat=2
    -Wnull-dereference
    -Wundef
    -Wcast-qual
    -Wcast-align
    -Wpointer-arith
    -Wmissing-prototypes
    -Wmissing-variable-declarations
    -Wimplicit-fallthrough
    -Wvla
    -Walloca
    -Wold-style-cast
    -Wcomma
    -Wconditional-uninitialized
    -Wloop-analysis
    -Wshift-sign-overflow
    -Wextra-semi-stmt
    -Wunreachable-code-aggressive)

if(RIFOSH_WERROR)
    list(APPEND c_warnings -Werror)
    list(APPEND hip_warnings -Werror)
endif()

target_compile_options(rifosh_options INTERFACE
    "$<$<COMPILE_LANGUAGE:C>:${c_warnings}>"
    "$<$<COMPILE_LANGUAGE:HIP>:${hip_warnings}>")

# A trailing array is a flexible array member only when declared as [].
target_compile_options(rifosh_options INTERFACE -fstrict-flex-arrays=3)

if(RIFOSH_NATIVE)
    # Host C only: kernels are compiled for CMAKE_HIP_ARCHITECTURES.
    target_compile_options(rifosh_options INTERFACE "$<$<COMPILE_LANGUAGE:C>:-march=native>")
endif()
