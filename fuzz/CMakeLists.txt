# rifosh_add_fuzzer(<name> [<library>...]) expects fuzz_<name>.c and the seed corpus in
# corpus/<name>/; it links the engine's core and any libraries named.
#
# With RIFOSH_FUZZ it builds the libFuzzer binary fuzz_<name>. In every other build it
# builds fuzz_<name>_replay, which runs the corpus through the same target as a plain
# test. Either way CTest runs the whole corpus once.
function(rifosh_add_fuzzer name)
    set(corpus "${CMAKE_CURRENT_SOURCE_DIR}/corpus/${name}")

    if(RIFOSH_FUZZ)
        add_executable(fuzz_${name} fuzz_${name}.c)
        target_link_libraries(fuzz_${name} PRIVATE rifosh_core ${ARGN} rifosh_options)
        target_link_options(fuzz_${name} PRIVATE -fsanitize=fuzzer)
        target_include_directories(fuzz_${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests")
        add_test(NAME fuzz_corpus.${name} COMMAND fuzz_${name} -runs=0 "${corpus}")
    else()
        add_executable(fuzz_${name}_replay fuzz_${name}.c standalone_main.c)
        target_compile_definitions(fuzz_${name}_replay PRIVATE _POSIX_C_SOURCE=200809L)
        target_link_libraries(fuzz_${name}_replay PRIVATE rifosh_core ${ARGN} rifosh_options)
        target_include_directories(fuzz_${name}_replay PRIVATE "${PROJECT_SOURCE_DIR}/tests")
        add_test(NAME fuzz_corpus.${name} COMMAND fuzz_${name}_replay "${corpus}")
        set_property(GLOBAL APPEND PROPERTY RIFOSH_COVERAGE_BINARIES
            "$<TARGET_FILE:fuzz_${name}_replay>")
    endif()

    set_tests_properties(fuzz_corpus.${name} PROPERTIES
        ENVIRONMENT "${RIFOSH_TEST_ENV}"
        TIMEOUT 300)
endfunction()

rifosh_add_fuzzer(cursor)
rifosh_add_fuzzer(base64)
rifosh_add_fuzzer(image)
rifosh_add_fuzzer(video)
rifosh_add_fuzzer(tensor_file rf_tensor_file)
rifosh_add_fuzzer(gguf)
rifosh_add_fuzzer(safetensors)
rifosh_add_fuzzer(tokenize)
rifosh_add_fuzzer(json)
rifosh_add_fuzzer(http)
rifosh_add_fuzzer(chat)
rifosh_add_fuzzer(constraint)
rifosh_add_fuzzer(config)

# The whole server on the toy family, which is a test's (tests/toy), and its model file.
rifosh_add_fuzzer(serve toy_family)
foreach(target fuzz_serve fuzz_serve_replay)
    if(TARGET ${target})
        target_compile_definitions(${target} PRIVATE
            TOY_MODEL_FILE="${PROJECT_BINARY_DIR}/tests/toy.gguf")
        if(RIFOSH_FUZZ)
            target_compile_definitions(${target} PRIVATE _POSIX_C_SOURCE=200809L) # setenv
        endif()
        add_dependencies(${target} toy_model)
    endif()
endforeach()
