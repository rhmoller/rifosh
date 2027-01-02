# Warning flags shared by every target, plus the few code-generation flags that are not
# tied to a sanitizer. C and HIP get separate lists: several C warnings are invalid in C++,
# and the HIP compiler is always ROCm's clang even when C is built with gcc.

include(CheckCCompilerFlag)

# Probes a C flag with -Werror so Clang rejects unknown -W flags instead of warning on them.
function(rifosh_append_c_flag list_var flag cache_var)
    set(_saved_req "${CMAKE_REQUIRED_FLAGS}")
    set(CMAKE_REQUIRED_FLAGS "-Werror")
    check_c_compiler_flag("${flag}" ${cache_var})
    set(CMAKE_REQUIRED_FLAGS "${_saved_req}")
    if(${cache_var})
        list(APPEND ${list_var} "${flag}")
        set(${list_var} "${${list_var}}" PARENT_SCOPE)
    endif()
endfunction()

# Probes a Clang++ flag on CMAKE_HIP_COMPILER without running a full GPU offload link.
function(rifosh_append_hip_flag list_var flag cache_var)
    if(NOT DEFINED ${cache_var})
        execute_process(
            COMMAND "${CMAKE_HIP_COMPILER}" -Werror "${flag}" -x c++ -fsyntax-only /dev/null
            RESULT_VARIABLE _hip_flag_rc
            OUTPUT_QUIET ERROR_QUIET)
        if(_hip_flag_rc EQUAL 0)
            set(_hip_flag_ok TRUE)
        else()
            set(_hip_flag_ok FALSE)
        endif()
        set(${cache_var} "${_hip_flag_ok}" CACHE INTERNAL "HIP compiler accepts ${flag}")
    endif()
    if(${cache_var})
        list(APPEND ${list_var} "${flag}")
        set(${list_var} "${${list_var}}" PARENT_SCOPE)
    endif()
endfunction()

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
        -Wformat-overflow=2
        -Wformat-truncation=2
        -Wformat-signedness
        -Warray-bounds=2
        -Wshift-overflow=2)
    rifosh_append_c_flag(c_warnings -Wcast-align=strict RIFOSH_C_HAS_WCAST_ALIGN_STRICT)
    rifosh_append_c_flag(c_warnings -Wstringop-overflow=4 RIFOSH_C_HAS_WSTRINGOP_OVERFLOW4)
    rifosh_append_c_flag(c_warnings -Wtrampolines RIFOSH_C_HAS_WTRAMPOLINES)
elseif(CMAKE_C_COMPILER_ID MATCHES "Clang")
    list(APPEND c_warnings
        -Wcomma
        -Wassign-enum
        -Wconditional-uninitialized
        -Wloop-analysis
        -Wshift-sign-overflow
        -Wthread-safety)
    rifosh_append_c_flag(c_warnings -Wextra-semi-stmt RIFOSH_C_HAS_WEXTRA_SEMI_STMT)
    rifosh_append_c_flag(c_warnings -Wunreachable-code-aggressive RIFOSH_C_HAS_WUNREACHABLE_AGG)
    rifosh_append_c_flag(c_warnings -Warray-bounds-pointer-arithmetic RIFOSH_C_HAS_WARRAY_PTR_ARITH)
    rifosh_append_c_flag(c_warnings -Wformat-type-confusion RIFOSH_C_HAS_WFORMAT_TYPE_CONFUSION)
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
    -Wshift-sign-overflow)

if(RIFOSH_HIP)
    rifosh_append_hip_flag(hip_warnings -Wextra-semi-stmt RIFOSH_HIP_HAS_WEXTRA_SEMI_STMT)
    rifosh_append_hip_flag(hip_warnings -Wunreachable-code-aggressive
        RIFOSH_HIP_HAS_WUNREACHABLE_AGG)
endif()

if(RIFOSH_WERROR)
    list(APPEND c_warnings -Werror)
    list(APPEND hip_warnings -Werror)
endif()

target_compile_options(rifosh_options INTERFACE
    "$<$<COMPILE_LANGUAGE:C>:${c_warnings}>"
    "$<$<COMPILE_LANGUAGE:HIP>:${hip_warnings}>")

# A trailing array is a flexible array member only when declared as [].
set(flex_flags "")
rifosh_append_c_flag(flex_flags -fstrict-flex-arrays=3 RIFOSH_C_HAS_STRICT_FLEX_ARRAYS3)
if(flex_flags)
    target_compile_options(rifosh_options INTERFACE "$<$<COMPILE_LANGUAGE:C>:${flex_flags}>")
endif()
if(RIFOSH_HIP)
    set(hip_flex_flags "")
    rifosh_append_hip_flag(hip_flex_flags -fstrict-flex-arrays=3 RIFOSH_HIP_HAS_STRICT_FLEX_ARRAYS3)
    if(hip_flex_flags)
        target_compile_options(rifosh_options INTERFACE
            "$<$<COMPILE_LANGUAGE:HIP>:${hip_flex_flags}>")
    endif()
endif()

if(RIFOSH_NATIVE)
    # Host C only: kernels are compiled for CMAKE_HIP_ARCHITECTURES.
    target_compile_options(rifosh_options INTERFACE "$<$<COMPILE_LANGUAGE:C>:-march=native>")
endif()
