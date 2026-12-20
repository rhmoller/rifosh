# Static analysis and formatting: clang-tidy while compiling, and the format, format-check
# and cppcheck targets.

if(RIFOSH_CLANG_TIDY)
    find_program(CLANG_TIDY_EXE clang-tidy REQUIRED)
    # Checks and warnings-as-errors come from .clang-tidy.
    set(CMAKE_C_CLANG_TIDY "${CLANG_TIDY_EXE}")

    # CMake has no clang-tidy hook for HIP, so HIP files get their own target, built by the
    # tidy preset, with the configuration in .clang-tidy-hip. tools/tidy_hip.py hashes each
    # .hip file and its Ninja-tracked headers so untouched kernels are skipped in ~50 ms.
    if(RIFOSH_HIP)
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        add_custom_target(tidy-hip ALL
            COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/tidy_hip.py"
                "${PROJECT_BINARY_DIR}" "${CLANG_TIDY_EXE}"
                "${PROJECT_SOURCE_DIR}/.clang-tidy-hip" "${PROJECT_SOURCE_DIR}"
            COMMENT "Running incremental clang-tidy on HIP sources"
            VERBATIM)
    endif()
endif()

file(GLOB_RECURSE format_files CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/src/*.[ch]"
    "${PROJECT_SOURCE_DIR}/src/*.hip"
    "${PROJECT_SOURCE_DIR}/src/kernels/*.hip"
    "${PROJECT_SOURCE_DIR}/bench/*.[ch]"
    "${PROJECT_SOURCE_DIR}/bench/*.hip"
    "${PROJECT_SOURCE_DIR}/tools/golden/*.cpp"
    "${PROJECT_SOURCE_DIR}/tests/*.[ch]"
    "${PROJECT_SOURCE_DIR}/fuzz/*.[ch]")

find_program(CLANG_FORMAT_EXE clang-format)
if(CLANG_FORMAT_EXE)
    add_custom_target(format
        COMMAND "${CLANG_FORMAT_EXE}" -i ${format_files}
        COMMENT "Formatting sources"
        VERBATIM)
    add_custom_target(format-check
        COMMAND "${CLANG_FORMAT_EXE}" --dry-run --Werror ${format_files}
        COMMENT "Checking formatting"
        VERBATIM)
endif()

find_program(CPPCHECK_EXE cppcheck)
if(CPPCHECK_EXE)
    add_custom_target(cppcheck
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${PROJECT_BINARY_DIR}/cppcheck"
        COMMAND "${CPPCHECK_EXE}"
            "--project=${PROJECT_BINARY_DIR}/compile_commands.json"
            "--cppcheck-build-dir=${PROJECT_BINARY_DIR}/cppcheck"
            # C only: cppcheck does not understand HIP.
            "--file-filter=*.c"
            "-i${PROJECT_SOURCE_DIR}/third_party"
            --enable=warning,style,performance,portability
            --check-level=exhaustive
            --inline-suppr
            --suppress=missingIncludeSystem
            # The canary contains bugs on purpose.
            "--suppress=*:${PROJECT_SOURCE_DIR}/tests/canary.c"
            --error-exitcode=1
            --quiet
        COMMENT "Running cppcheck"
        VERBATIM)
endif()
