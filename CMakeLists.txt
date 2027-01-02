cmake_minimum_required(VERSION 3.28)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Build out of tree: use cmake -B build or a preset, e.g. cmake --preset release")
endif()

option(RIFOSH_HIP "Build the GPU code (HIP, ROCm)" ON)
set(RIFOSH_ROCM_PATH "" CACHE PATH
    "Explicit ROCm installation prefix (auto-detected across /opt/rocm, $ROCM_PATH, /usr when empty)")

include(cmake/Rocm.cmake)

project(rifosh
    VERSION 0.1.0
    DESCRIPTION "Run Inference Fast On Strix Halo: an inference engine for local LLM and VLM models on gfx1151"
    LANGUAGES C)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING
        "Build type (Release, Debug, RelWithDebInfo, MinSizeRel)" FORCE)
endif()

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(RIFOSH_WERROR "Treat compiler warnings as errors" OFF)
option(RIFOSH_NATIVE "Generate host code for the build machine (-march=native)" ON)
option(RIFOSH_WEBP "Enable WebP image decoding via libwebp when available" ON)
option(RIFOSH_BUILD_TESTS "Build the test and fuzz-replay suites" ON)
option(RIFOSH_BUILD_BENCH "Build the benchmark executables" ON)
set(RIFOSH_SANITIZE "" CACHE STRING
    "Sanitizers to build with: empty, address;undefined, memory or thread")
option(RIFOSH_FUZZ "Build libFuzzer binaries (clang only)" OFF)
option(RIFOSH_COVERAGE "Instrument for llvm-cov source coverage (clang only)" OFF)
option(RIFOSH_CLANG_TIDY "Run clang-tidy on every file as it compiles" OFF)
option(RIFOSH_GCC_ANALYZER "Compile with gcc -fanalyzer (gcc only)" OFF)

if(RIFOSH_HIP)
    # Kernels are HIP C++; everything that runs on the host stays C23.
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
        set(CMAKE_HIP_ARCHITECTURES gfx1151)
    endif()
    enable_language(HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_HIP_EXTENSIONS OFF)
    # hip::host gives C code the runtime API, with its headers as system headers.
    find_package(hip REQUIRED CONFIG)
endif()

# Every target links this to pick up the warning, sanitizer and instrumentation flags.
add_library(rifosh_options INTERFACE)

if(RIFOSH_HIP)
    # Debug builds keep host code unoptimised for the debugger and the sanitizers, but build
    # kernels at -O3 as release does. gfx1151 has no device-side sanitizers, so -O0 kernels
    # checked nothing more. They only made the model tests ~50x slower
    # (notes/2026-12-04-test-overhead.md). RelWithDebInfo's -O2 -g too: with it 17 of
    # inkling_control.hip's kernels kept 8 bytes of scratch (tools/no_scratch.sh).
    target_compile_options(rifosh_options INTERFACE
        "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<NOT:$<CONFIG:Release>>>:SHELL:-Xarch_device -O3>")
    # Device code is generated file by file, as before clang's new offload driver (the only
    # one from clang 24, ROCm 10.2). By default that driver links the device code with full
    # LTO, whose pipeline put 40 of the 275 kernels in scratch, every MoE one among them
    # (notes/2026-12-18-clang24.md).
    if(NOT DEFINED RIFOSH_HIP_HAS_NO_OFFLOAD_LTO)
        execute_process(
            COMMAND "${CMAKE_HIP_COMPILER}" -Werror -Wno-unused-command-line-argument
                    -fno-offload-lto -x c++ -fsyntax-only /dev/null
            RESULT_VARIABLE _offload_lto_rc
            OUTPUT_QUIET ERROR_QUIET)
        if(_offload_lto_rc EQUAL 0)
            set(_has_no_offload_lto TRUE)
        else()
            set(_has_no_offload_lto FALSE)
        endif()
        set(RIFOSH_HIP_HAS_NO_OFFLOAD_LTO "${_has_no_offload_lto}" CACHE INTERNAL
            "Whether CMAKE_HIP_COMPILER accepts -fno-offload-lto")
    endif()
    if(RIFOSH_HIP_HAS_NO_OFFLOAD_LTO)
        target_compile_options(rifosh_options INTERFACE
            "$<$<COMPILE_LANGUAGE:HIP>:-fno-offload-lto>")
    endif()
endif()

# Multiply-add contraction within one expression only, never across statements, so that the
# source decides where a product is rounded. HIP's default, `fast`, fused across statements:
# rounding followed the code's shape, and a refactor or a kernel fusion changed bits three
# times. For C, clang's default is `on` and gcc's (in ISO mode) `off`, so the two builds of
# the CPU reference rounded differently (notes/2026-12-04-fp-contract.md).
target_compile_options(rifosh_options INTERFACE "$<$<COMPILE_LANGUAGE:C,HIP>:-ffp-contract=on>")

# Put each C function and static object in its own section and garbage-collect unreferenced
# sections at link time (off under coverage so uncalled functions stay counted). This keeps
# unrelated tests' ELF hashes stable when new helpers are added to shared core files like
# rf_kvcache.c or rf_sample.c.
if(NOT RIFOSH_COVERAGE)
    target_compile_options(rifosh_options INTERFACE
        "$<$<COMPILE_LANGUAGE:C>:-ffunction-sections;-fdata-sections>")
    target_link_options(rifosh_options INTERFACE -Wl,--gc-sections)
endif()

include(GNUInstallDirs)
include(cmake/Warnings.cmake)
include(cmake/Sanitizers.cmake)
include(cmake/Analysis.cmake)

add_subdirectory(third_party/wuffs)
add_subdirectory(src)
if(RIFOSH_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
    add_subdirectory(fuzz)
elseif(RIFOSH_FUZZ)
    message(FATAL_ERROR "RIFOSH_FUZZ requires RIFOSH_BUILD_TESTS=ON")
endif()
if(RIFOSH_BUILD_BENCH)
    add_subdirectory(bench)
endif()

if(RIFOSH_HIP)
    message(STATUS "rifosh: ROCm=${RIFOSH_DETECTED_ROCM_PATH} arch=${CMAKE_HIP_ARCHITECTURES} "
                   "webp=${RIFOSH_WEBP_ENABLED} build=${CMAKE_BUILD_TYPE}")
else()
    message(STATUS "rifosh: GPU=OFF webp=${RIFOSH_WEBP_ENABLED} build=${CMAKE_BUILD_TYPE}")
endif()

if(TARGET tidy-hip)
    if(TARGET rifosh_gpu)
        add_dependencies(tidy-hip rifosh_gpu)
    endif()
    if(TARGET rf_membench)
        add_dependencies(tidy-hip rf_membench)
    endif()
endif()

# tools/coverage.sh reads this to know which binaries carry coverage data, and
# tools/bench.sh to know which benchmarks to run.
foreach(list_name IN ITEMS COVERAGE_BINARIES BENCH_BINARIES)
    get_property(binaries GLOBAL PROPERTY RIFOSH_${list_name})
    string(TOLOWER "${list_name}" file_stem)
    string(REPLACE "_" "-" file_stem "${file_stem}")
    file(GENERATE
        OUTPUT "${PROJECT_BINARY_DIR}/${file_stem}.txt"
        CONTENT "$<JOIN:${binaries},\n>\n")
endforeach()
