# Vendored Wuffs image decoder (pinned to llama.cpp's vendor/wuffs).
# Built without warnings, clang-tidy, gcc -fanalyzer, or coverage instrumentation; kept
# instrumented for sanitizers (minus -fsanitize=function under clang UBSan, because Wuffs
# dispatches its decoders through void * function pointers).

add_library(rf_wuffs STATIC
    wuffs-image.c
    wuffs-v0.4-impl.c)

set_target_properties(rf_wuffs PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
    C_VISIBILITY_PRESET hidden
    C_CLANG_TIDY "")

target_include_directories(rf_wuffs SYSTEM PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(rf_wuffs PRIVATE -w)

if(sanitize_flags)
    target_compile_options(rf_wuffs PRIVATE ${sanitize_flags}
        -fno-omit-frame-pointer -fno-optimize-sibling-calls)
    if("undefined" IN_LIST RIFOSH_SANITIZE AND is_clang)
        target_compile_options(rf_wuffs PRIVATE
            -fno-sanitize=function
            -fno-sanitize=implicit-conversion)
    endif()
    target_link_options(rf_wuffs PRIVATE ${sanitize_flags})
endif()

if(RIFOSH_FUZZ)
    target_compile_options(rf_wuffs PRIVATE -fsanitize=fuzzer-no-link)
    target_link_options(rf_wuffs PRIVATE -fsanitize=fuzzer-no-link)
endif()
