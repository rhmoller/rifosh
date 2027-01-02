# Sanitizer, fuzzer and coverage instrumentation, and the runtime options tests run with.
#
# Sanitizers instrument host code only. In HIP files every sanitizer flag is wrapped in
# -Xarch_host, because gfx1151 has no xnack and so no device-side AddressSanitizer: GPU
# kernels are checked by tests/gpu and the golden-tensor tests instead.

set(is_clang FALSE)
if(CMAKE_C_COMPILER_ID MATCHES "Clang")
    set(is_clang TRUE)
endif()

set(exclusive_count 0)
foreach(sanitizer IN LISTS RIFOSH_SANITIZE)
    if(NOT sanitizer MATCHES "^(address|undefined|memory|thread)$")
        message(FATAL_ERROR "Unknown sanitizer '${sanitizer}' in RIFOSH_SANITIZE")
    endif()
    if(NOT sanitizer STREQUAL "undefined")
        math(EXPR exclusive_count "${exclusive_count} + 1")
    endif()
endforeach()
if(exclusive_count GREATER 1)
    message(FATAL_ERROR "address, memory and thread sanitizers cannot be combined")
endif()

if(RIFOSH_HIP AND RIFOSH_SANITIZE)
    cmake_path(GET CMAKE_C_COMPILER PARENT_PATH c_compiler_dir)
    cmake_path(GET CMAKE_HIP_COMPILER PARENT_PATH hip_compiler_dir)
    if(NOT c_compiler_dir STREQUAL hip_compiler_dir)
        message(FATAL_ERROR
            "Sanitizers with HIP need C and HIP from the same clang (one sanitizer runtime): "
            "C is ${CMAKE_C_COMPILER} ${CMAKE_C_COMPILER_VERSION}, "
            "HIP is ${CMAKE_HIP_COMPILER} ${CMAKE_HIP_COMPILER_VERSION}")
    endif()
    if("address" IN_LIST RIFOSH_SANITIZE AND "undefined" IN_LIST RIFOSH_SANITIZE AND
       CMAKE_C_COMPILER_ID MATCHES "Clang" AND CMAKE_C_COMPILER_VERSION VERSION_LESS 24)
        # ROCm's clang 22 registered string-literal globals twice when ASan and UBSan were
        # combined, and ASan then aborted every test with a false odr-violation. Clang 24+
        # does not, and is what the sanitizer preset with HIP uses.
        message(FATAL_ERROR "ASan+UBSan builds with HIP need clang 24 or later")
    endif()
    if("memory" IN_LIST RIFOSH_SANITIZE OR "thread" IN_LIST RIFOSH_SANITIZE)
        # The ROCm runtime is not instrumented, which MSan cannot tolerate and which floods
        # TSan with reports from inside the runtime.
        message(FATAL_ERROR "MemorySanitizer and ThreadSanitizer builds need RIFOSH_HIP=OFF")
    endif()
endif()

set(sanitize_flags "")

if("address" IN_LIST RIFOSH_SANITIZE)
    # Leak detection comes with AddressSanitizer on Linux.
    #
    # -fsanitize=pointer-compare is left out on purpose: with clang 23 it also instruments
    # the comparison UBSan's pointer-overflow check emits, and then reports
    # invalid-pointer-pair on correct code such as `p == buffer + 2`.
    list(APPEND sanitize_flags -fsanitize=address -fsanitize=pointer-subtract)
endif()

if("undefined" IN_LIST RIFOSH_SANITIZE)
    list(APPEND sanitize_flags -fsanitize=undefined -fsanitize=float-divide-by-zero)
    if(is_clang)
        list(APPEND sanitize_flags
            -fsanitize=implicit-conversion
            -fsanitize=nullability
            -fsanitize=local-bounds)
    endif()
endif()

if("memory" IN_LIST RIFOSH_SANITIZE)
    if(NOT is_clang)
        message(FATAL_ERROR "MemorySanitizer needs clang")
    endif()
    list(APPEND sanitize_flags -fsanitize=memory -fsanitize-memory-track-origins=2)
endif()

if("thread" IN_LIST RIFOSH_SANITIZE)
    list(APPEND sanitize_flags -fsanitize=thread)
endif()

# Adds host-only instrumentation flags: as they are for C, behind -Xarch_host for HIP.
function(rifosh_add_host_flags)
    set(hip_flags "")
    foreach(flag IN LISTS ARGN)
        # SHELL: keeps each pair together; CMake would otherwise drop the repeated -Xarch_host
        # as a duplicate option, and every flag after the first would reach the GPU compile.
        list(APPEND hip_flags "SHELL:-Xarch_host ${flag}")
    endforeach()
    target_compile_options(rifosh_options INTERFACE
        "$<$<COMPILE_LANGUAGE:C>:${ARGN}>"
        "$<$<COMPILE_LANGUAGE:HIP>:${hip_flags}>")
endfunction()

if(sanitize_flags)
    # Any report is fatal, so a test cannot pass with a finding in its output.
    list(APPEND sanitize_flags -fno-sanitize-recover=all)
    rifosh_add_host_flags(${sanitize_flags} -fno-omit-frame-pointer -fno-optimize-sibling-calls)
    target_link_options(rifosh_options INTERFACE ${sanitize_flags})
endif()

if(RIFOSH_FUZZ)
    if(NOT is_clang)
        message(FATAL_ERROR "RIFOSH_FUZZ needs clang (libFuzzer)")
    endif()
    # Coverage feedback for all C code; the fuzz targets themselves add -fsanitize=fuzzer.
    target_compile_options(rifosh_options INTERFACE
        "$<$<COMPILE_LANGUAGE:C>:-fsanitize=fuzzer-no-link>")
    target_link_options(rifosh_options INTERFACE -fsanitize=fuzzer-no-link)
endif()

if(RIFOSH_COVERAGE)
    if(NOT is_clang)
        message(FATAL_ERROR "RIFOSH_COVERAGE needs clang (llvm-cov)")
    endif()
    # Host C code only; kernels are covered by the GPU and golden tests, not llvm-cov.
    target_compile_options(rifosh_options INTERFACE
        "$<$<COMPILE_LANGUAGE:C>:-fprofile-instr-generate;-fcoverage-mapping>")
    target_link_options(rifosh_options INTERFACE -fprofile-instr-generate)
endif()

if(RIFOSH_GCC_ANALYZER)
    if(NOT CMAKE_C_COMPILER_ID STREQUAL "GNU")
        message(FATAL_ERROR "RIFOSH_GCC_ANALYZER needs gcc")
    endif()
    # Applied only to production targets in src/CMakeLists.txt (not tests/ where RF_REQUIRE
    # early returns after allocations trigger exponential analyzer path explosion).
endif()

# Environment for every CTest test. Options for sanitizers that are not built in are ignored.
# LeakSanitizer suppressions for the ROCm runtime are compiled into the test harness
# (__lsan_default_suppressions in tests/rf_test.c), so they need no option here.
set(RIFOSH_TEST_ENV
    "ASAN_OPTIONS=detect_leaks=1:detect_stack_use_after_return=1:strict_string_checks=1:detect_invalid_pointer_pairs=2"
    "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1"
    "MSAN_OPTIONS=halt_on_error=1"
    "TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1")
if(RIFOSH_COVERAGE)
    list(APPEND RIFOSH_TEST_ENV "LLVM_PROFILE_FILE=${PROJECT_BINARY_DIR}/profraw/%p-%m.profraw")
endif()
