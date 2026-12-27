add_library(rf_test STATIC rf_test.c)
target_include_directories(rf_test PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(rf_test PRIVATE rifosh_options m)

# The golden dumps' tensor files (tools/golden writes them): only tests and fuzz_tensor_file
# read them, so the reader lives here and not in the engine.
add_library(rf_tensor_file STATIC rf_tensor_file.c)
target_include_directories(rf_tensor_file PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(rf_tensor_file PUBLIC rifosh_core PRIVATE rifosh_options)

# rifosh_add_test(<name> <source>...) builds one test executable and registers it with CTest.
function(rifosh_add_test name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE rifosh_core rf_test rf_tensor_file rifosh_options)
    target_compile_definitions(${name} PRIVATE
        RIFOSH_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES ENVIRONMENT "${RIFOSH_TEST_ENV}" TIMEOUT 60)
    set_property(GLOBAL APPEND PROPERTY RIFOSH_COVERAGE_BINARIES "$<TARGET_FILE:${name}>")
endfunction()

rifosh_add_test(test_rf_test test_rf_test.c)
rifosh_add_test(test_base64 test_base64.c)
rifosh_add_test(test_sha256 test_sha256.c)
rifosh_add_test(test_kvcache test_kvcache.c)
target_compile_definitions(test_kvcache PRIVATE _POSIX_C_SOURCE=200809L _DEFAULT_SOURCE)
rifosh_add_test(test_image test_image.c)
rifosh_add_test(test_video test_video.c)
target_compile_definitions(test_video PRIVATE _POSIX_C_SOURCE=200809L _DEFAULT_SOURCE)
rifosh_add_test(test_cursor test_cursor.c)
rifosh_add_test(test_tensor_file test_tensor_file.c)
rifosh_add_test(test_quant test_quant.c)
rifosh_add_test(test_exl3 test_exl3.c)
target_link_libraries(test_exl3 PRIVATE m)
rifosh_add_test(test_safetensors test_safetensors.c)
rifosh_add_test(test_gguf test_gguf.c)
rifosh_add_test(test_vocab test_vocab.c)
rifosh_add_test(test_tokenizer test_tokenizer.c)
# its own malloc and realloc in front of the real ones, to add up what a long word asks for
target_link_options(test_tokenizer PRIVATE -Wl,--wrap=malloc -Wl,--wrap=realloc)
rifosh_add_test(test_json test_json.c)
rifosh_add_test(test_config test_config.c)
target_link_options(test_config PRIVATE -Wl,--wrap=malloc -Wl,--wrap=calloc)
rifosh_add_test(test_http test_http.c)
rifosh_add_test(test_sample test_sample.c)
rifosh_add_test(test_spec_run test_spec_run.c)
rifosh_add_test(test_dflash_walk test_dflash_walk.c)
target_link_libraries(test_dflash_walk PRIVATE m)
rifosh_add_test(test_chat test_chat.c)
# its own malloc and realloc in front of the real ones, to fail a reply's allocations one by one
target_link_options(test_chat PRIVATE -Wl,--wrap=malloc -Wl,--wrap=realloc)
rifosh_add_test(test_constraint test_constraint.c)
target_link_libraries(test_quant PRIVATE m)

# The toy family (toy/toy_family.h): a model behind the engine with no GPU and no weights, for
# the tests of everything above a family. toy_file writes its model file at build time.
add_library(toy_family STATIC toy/toy_family.c)
target_include_directories(toy_family PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/toy" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(toy_family PUBLIC rifosh_core PRIVATE rifosh_options)
target_compile_definitions(toy_family PRIVATE _POSIX_C_SOURCE=200809L) # nanosleep
add_executable(toy_file toy/toy_file.c)
target_include_directories(toy_file PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(toy_file PRIVATE rifosh_core rifosh_options)
set(TOY_MODEL_FILE "${CMAKE_CURRENT_BINARY_DIR}/toy.gguf")
add_custom_command(OUTPUT "${TOY_MODEL_FILE}"
    COMMAND toy_file "${TOY_MODEL_FILE}"
    DEPENDS toy_file
    COMMENT "Writing the toy family's model file"
    VERBATIM)
add_custom_target(toy_model ALL DEPENDS "${TOY_MODEL_FILE}")

# `rifosh` with the toy family in place of the models (toy/toy_families.c is its list): the
# command line and the server as they are, for their tests.
add_executable(rifosh_toy "${PROJECT_SOURCE_DIR}/src/main.c" toy/toy_families.c)
target_compile_definitions(rifosh_toy PRIVATE
    RIFOSH_VERSION="${PROJECT_VERSION}" _POSIX_C_SOURCE=200809L)
target_link_libraries(rifosh_toy PRIVATE toy_family rifosh_core rifosh_options)
add_dependencies(rifosh_toy toy_model)

# The family suite (family_suite.h): what the engine promises of any family, built once a
# family. The toy's runs everywhere.
function(rifosh_add_family_suite name fixture)
    rifosh_add_test(${name} family_suite.c ${fixture} ${ARGN})
    target_compile_definitions(${name} PRIVATE _POSIX_C_SOURCE=200809L _DEFAULT_SOURCE)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()
rifosh_add_family_suite(test_family_toy toy/suite_toy.c)
target_link_libraries(test_family_toy PRIVATE toy_family)
target_compile_definitions(test_family_toy PRIVATE TOY_MODEL_FILE="${TOY_MODEL_FILE}")
add_dependencies(test_family_toy toy_model)

# The engine itself, on the toy and on a family of the test's own.
rifosh_add_test(test_engine_toy test_engine_toy.c)
target_link_libraries(test_engine_toy PRIVATE toy_family)
target_compile_definitions(test_engine_toy PRIVATE TOY_MODEL_FILE="${TOY_MODEL_FILE}")
add_dependencies(test_engine_toy toy_model)

# `rifosh serve` on the toy, over HTTP, by a Python client (standard library only): the
# server's own logic, in every preset. A test a group, so that they run side by side.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    foreach(group requests caches failures connections vision)
        add_test(NAME test_server_toy.${group} COMMAND Python3::Interpreter
            ${CMAKE_CURRENT_SOURCE_DIR}/test_server_toy.py $<TARGET_FILE:rifosh_toy>
            "${TOY_MODEL_FILE}" ${group})
        set_tests_properties(test_server_toy.${group} PROPERTIES
            ENVIRONMENT "${RIFOSH_TEST_ENV}" TIMEOUT 300)
    endforeach()
endif()

# GPU tests run on the real GPU in every preset built with RIFOSH_HIP, and report "Not Run"
# (exit 77) when no GPU is visible. Label: gpu.
if(RIFOSH_HIP)
    rifosh_add_test(test_membench gpu/test_membench.c)
    target_link_libraries(test_membench PRIVATE rf_membench)
    set_tests_properties(test_membench PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_moe_matvec gpu/test_moe_matvec.c)
    target_link_libraries(test_moe_matvec PRIVATE rifosh_gpu m)
    set_tests_properties(test_moe_matvec PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_ops gpu/test_ops.c)
    target_link_libraries(test_ops PRIVATE rifosh_gpu m)
    set_tests_properties(test_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_linear gpu/test_linear.c)
    target_link_libraries(test_linear PRIVATE rifosh_gpu)
    set_tests_properties(test_linear PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_fused gpu/test_fused.c)
    target_link_libraries(test_fused PRIVATE rifosh_gpu m)
    set_tests_properties(test_fused PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_batch gpu/test_batch.c)
    target_link_libraries(test_batch PRIVATE rifosh_gpu rifosh_core m)
    set_tests_properties(test_batch PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_draft_ops gpu/test_draft_ops.c)
    target_link_libraries(test_draft_ops PRIVATE rifosh_gpu m)
    set_tests_properties(test_draft_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_tier gpu/test_tier.c)
    target_link_libraries(test_tier PRIVATE rifosh_gpu m)
    set_tests_properties(test_tier PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_gemm gpu/test_gemm.c)
    target_link_libraries(test_gemm PRIVATE rifosh_gpu m)
    set_tests_properties(test_gemm PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_dense_ops gpu/test_dense_ops.c)
    target_link_libraries(test_dense_ops PRIVATE rifosh_gpu m)
    set_tests_properties(test_dense_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_exl3_ops gpu/test_exl3_ops.c)
    target_link_libraries(test_exl3_ops PRIVATE rifosh_gpu m)
    set_tests_properties(test_exl3_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_moe_fused gpu/test_moe_fused.c)
    target_link_libraries(test_moe_fused PRIVATE rifosh_gpu m)
    set_tests_properties(test_moe_fused PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_qwen4_ops gpu/test_qwen4_ops.c)
    target_link_libraries(test_qwen4_ops PRIVATE rifosh_gpu m)
    set_tests_properties(test_qwen4_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_nemochonk_ops gpu/test_nemochonk_ops.c)
    target_link_libraries(test_nemochonk_ops PRIVATE rifosh_gpu m)
    set_tests_properties(test_nemochonk_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_muse_ops gpu/test_muse_ops.c)
    target_link_libraries(test_muse_ops PRIVATE rifosh_gpu m)
    set_tests_properties(test_muse_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_qwen4_dflash_ops gpu/test_qwen4_dflash_ops.c)
    target_link_libraries(test_qwen4_dflash_ops PRIVATE rifosh_gpu m)
    set_tests_properties(test_qwen4_dflash_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_vision_ops gpu/test_vision_ops.c)
    target_link_libraries(test_vision_ops PRIVATE rifosh_gpu m)
    set_tests_properties(test_vision_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    rifosh_add_test(test_loader gpu/test_loader.c)
    target_link_libraries(test_loader PRIVATE rifosh_gpu rifosh_core m)
    set_tests_properties(test_loader PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    # the model loaders when calloc fails: the linker puts the test's calloc in its place
    rifosh_add_test(test_load_fails gpu/test_load_fails.c)
    target_link_libraries(test_load_fails PRIVATE rifosh_gpu rifosh_core m)
    target_link_options(test_load_fails PRIVATE -Wl,--wrap=calloc)
    set_tests_properties(test_load_fails PROPERTIES LABELS gpu)
endif()

if(RIFOSH_HIP)
    # No kernel may use scratch memory, in any build (tools/no_scratch.sh reads the built
    # kernels). The kernels near the register limit go to kernel-registers.txt, for
    # tools/check.sh's summary.
    add_test(NAME kernels.no_scratch
             COMMAND "${PROJECT_SOURCE_DIR}/tools/no_scratch.sh"
                     --report "${CMAKE_BINARY_DIR}/kernel-registers.txt"
                     "${CMAKE_HIP_COMPILER}"
                     "$<TARGET_OBJECTS:rifosh_gpu>"
             COMMAND_EXPAND_LISTS)
endif()

# Model tests read real model data (a golden dump, later the model file itself) named by
# environment variables, and report "Not Run" without it. Label: model.
add_library(rf_golden STATIC model/golden.c model/inkling_golden.c)
target_include_directories(rf_golden PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/model")
target_link_libraries(rf_golden PUBLIC rf_tensor_file PRIVATE rifosh_core rf_test rifosh_options m)

# rifosh_add_model_test(<name> <source>) registers a model-tier test.
function(rifosh_add_model_test name source)
    rifosh_add_test(${name} ${source})
    target_link_libraries(${name} PRIVATE rf_golden m)
    set_tests_properties(${name} PROPERTIES LABELS model SKIP_RETURN_CODE 77 TIMEOUT 600)
endfunction()

rifosh_add_model_test(test_golden model/test_golden.c)
rifosh_add_model_test(test_model_file model/test_model_file.c)
rifosh_add_model_test(test_golden_moe model/test_golden_moe.c)
rifosh_add_model_test(test_tokenizer_llama model/test_tokenizer_llama.c)
rifosh_add_model_test(test_tokenizer_qwen4 model/test_tokenizer_llama.c)
target_compile_definitions(test_tokenizer_qwen4 PRIVATE FIXTURE="tokenizer_qwen4.bin"
    MODEL_VARIABLE="RIFOSH_QWEN4" MODEL_WHAT="Qwen4-35B-A3B-Q4_K_M.gguf" CASES=125)
rifosh_add_model_test(test_tokenizer_nemochonk model/test_tokenizer_llama.c)
target_compile_definitions(test_tokenizer_nemochonk PRIVATE FIXTURE="tokenizer_nemochonk.bin"
    MODEL_VARIABLE="RIFOSH_NEMOCHONK"
    MODEL_WHAT="NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf, its two files merged" CASES=131)
if(RIFOSH_HIP)
    rifosh_add_model_test(test_golden_moe_gpu model/test_golden_moe_gpu.c)
    target_link_libraries(test_golden_moe_gpu PRIVATE rifosh_gpu)
    set_tests_properties(test_golden_moe_gpu PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_qwen4_model model/test_qwen4_model.c)
    target_link_libraries(test_qwen4_model PRIVATE rifosh_gpu)
    set_tests_properties(test_qwen4_model PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_qwen4_spec model/test_qwen4_spec.c)
    target_link_libraries(test_qwen4_spec PRIVATE rifosh_gpu)
    set_tests_properties(test_qwen4_spec PROPERTIES LABELS "model;gpu")
    # the same source with the DFlash2 drafter (RIFOSH_QWEN4_DFLASH)
    rifosh_add_model_test(test_qwen4_spec_dflash model/test_qwen4_spec.c)
    target_compile_definitions(test_qwen4_spec_dflash PRIVATE QWEN4_DFLASH)
    target_link_libraries(test_qwen4_spec_dflash PRIVATE rifosh_gpu)
    set_tests_properties(test_qwen4_spec_dflash PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_muse_golden model/test_muse_golden.c)
    target_link_libraries(test_muse_golden PRIVATE rifosh_gpu)
    set_tests_properties(test_muse_golden PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_muse_swa model/test_muse_golden.c)
    target_compile_definitions(test_muse_swa PRIVATE MUSE_SWA)
    target_link_libraries(test_muse_swa PRIVATE rifosh_gpu)
    set_tests_properties(test_muse_swa PROPERTIES LABELS "model;gpu;slow")
    rifosh_add_model_test(test_muse_vision model/test_muse_vision.c)
    target_link_libraries(test_muse_vision PRIVATE rifosh_gpu)
    set_tests_properties(test_muse_vision PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_nemochonk_golden model/test_nemochonk_golden.c)
    target_link_libraries(test_nemochonk_golden PRIVATE rifosh_gpu)
    set_tests_properties(test_nemochonk_golden PROPERTIES LABELS "model;gpu")
    # and on the drafter's dump (RIFOSH_NEMOCHONK_MTP_GOLDEN_DIR, tools/golden.sh --mtp)
    rifosh_add_model_test(test_nemochonk_mtp model/test_nemochonk_golden.c)
    target_compile_definitions(test_nemochonk_mtp PRIVATE NEMOCHONK_MTP)
    target_link_libraries(test_nemochonk_mtp PRIVATE rifosh_gpu)
    set_tests_properties(test_nemochonk_mtp PROPERTIES LABELS "model;gpu")
    # and on the DSA long-prompt dump (RIFOSH_NEMOCHONK_DSA_GOLDEN_DIR)
    rifosh_add_model_test(test_nemochonk_dsa model/test_nemochonk_golden.c)
    target_compile_definitions(test_nemochonk_dsa PRIVATE NEMOCHONK_DSA)
    target_link_libraries(test_nemochonk_dsa PRIVATE rifosh_gpu)
    set_tests_properties(test_nemochonk_dsa PROPERTIES LABELS "model;gpu;slow")
    rifosh_add_model_test(test_nemochonk_spec model/test_nemochonk_spec.c)
    target_link_libraries(test_nemochonk_spec PRIVATE rifosh_gpu)
    set_tests_properties(test_nemochonk_spec PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_nemochonk_spec_dflash model/test_nemochonk_spec.c)
    target_compile_definitions(test_nemochonk_spec_dflash PRIVATE NEMOCHONK_DFLASH)
    target_link_libraries(test_nemochonk_spec_dflash PRIVATE rifosh_gpu)
    set_tests_properties(test_nemochonk_spec_dflash PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_nemochonk_vision model/test_nemochonk_vision.c)
    target_link_libraries(test_nemochonk_vision PRIVATE rifosh_gpu)
    set_tests_properties(test_nemochonk_vision PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_qwen4_golden model/test_qwen4_golden.c)
    target_link_libraries(test_qwen4_golden PRIVATE rifosh_gpu)
    set_tests_properties(test_qwen4_golden PROPERTIES LABELS "model;gpu")
    # the same source on the long-prompt dump (RIFOSH_QWEN4_QSA_GOLDEN_DIR): QSA's selection
    rifosh_add_model_test(test_qwen4_qsa model/test_qwen4_golden.c)
    target_compile_definitions(test_qwen4_qsa PRIVATE QWEN4_QSA)
    target_link_libraries(test_qwen4_qsa PRIVATE rifosh_gpu)
    set_tests_properties(test_qwen4_qsa PROPERTIES LABELS "model;gpu")
    # and on the drafter's dump (RIFOSH_QWEN4_MTP_GOLDEN_DIR, tools/golden.sh --mtp)
    rifosh_add_model_test(test_qwen4_mtp model/test_qwen4_golden.c)
    target_compile_definitions(test_qwen4_mtp PRIVATE QWEN4_MTP)
    target_link_libraries(test_qwen4_mtp PRIVATE rifosh_gpu)
    set_tests_properties(test_qwen4_mtp PROPERTIES LABELS "model;gpu")
    # the DFlash2 drafter on its dump (RIFOSH_QWEN4_DFLASH_GOLDEN_DIR, tools/golden.sh --dflash2)
    rifosh_add_model_test(test_qwen4_dflash model/test_qwen4_dflash.c)
    target_link_libraries(test_qwen4_dflash PRIVATE rifosh_gpu)
    set_tests_properties(test_qwen4_dflash PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_forward_golden model/test_forward_golden.c)
    target_link_libraries(test_forward_golden PRIVATE rifosh_gpu)
    set_tests_properties(test_forward_golden PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_forward_batch model/test_forward_batch.c)
    target_link_libraries(test_forward_batch PRIVATE rifosh_gpu)
    set_tests_properties(test_forward_batch PROPERTIES LABELS "model;gpu")
    # ~2 minutes of GPU work whose own host code is a text parser; under a sanitizer it would
    # repeat that for nothing new (test_forward_batch covers rf_inkling_forward's host side there).
    if(NOT RIFOSH_SANITIZE)
        rifosh_add_model_test(test_forward_long model/test_forward_long.c)
        target_link_libraries(test_forward_long PRIVATE rifosh_gpu)
        set_tests_properties(test_forward_long PROPERTIES LABELS "model;gpu")
    endif()
    rifosh_add_model_test(test_spec model/test_spec.c)
    target_link_libraries(test_spec PRIVATE rifosh_gpu)
    set_tests_properties(test_spec PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_inkling_vision model/test_inkling_vision.c)
    target_link_libraries(test_inkling_vision PRIVATE rifosh_gpu)
    set_tests_properties(test_inkling_vision PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_qwen4_vision model/test_qwen4_vision.c)
    target_link_libraries(test_qwen4_vision PRIVATE rifosh_gpu)
    set_tests_properties(test_qwen4_vision PROPERTIES LABELS "model;gpu")
    rifosh_add_model_test(test_engine model/test_engine.c)
    target_link_libraries(test_engine PRIVATE rifosh_gpu)
    set_tests_properties(test_engine PROPERTIES LABELS "model;gpu")
    # model files wrong in one tensor's type, made in the build directory (a few MiB each)
    rifosh_add_model_test(test_wrong_model model/test_wrong_model.c)
    target_link_libraries(test_wrong_model PRIVATE rifosh_gpu)
    target_link_options(test_wrong_model PRIVATE -Wl,--wrap=rf_loader_copy)
    target_compile_definitions(test_wrong_model PRIVATE
        WRONG_MODEL_FILE="${CMAKE_CURRENT_BINARY_DIR}/wrong_model.gguf"
        _POSIX_C_SOURCE=200809L) # ftruncate
    set_tests_properties(test_wrong_model PROPERTIES LABELS "model;gpu")
    # the family suite (family_suite.h), a build a model and drafter
    rifosh_add_family_suite(test_family_inkling model/suite_inkling.c model/suite_fail.c)
    rifosh_add_family_suite(test_family_qwen4 model/suite_qwen4.c model/suite_fail.c)
    rifosh_add_family_suite(test_family_qwen4_dflash model/suite_qwen4.c model/suite_fail.c)
    target_compile_definitions(test_family_qwen4_dflash PRIVATE QWEN4_DFLASH)
    rifosh_add_family_suite(test_family_nemochonk model/suite_nemochonk.c model/suite_fail.c)
    rifosh_add_family_suite(test_family_nemochonk_dflash model/suite_nemochonk.c model/suite_fail.c)
    target_compile_definitions(test_family_nemochonk_dflash PRIVATE NEMOCHONK_DFLASH)
    rifosh_add_family_suite(test_family_muse model/suite_muse.c model/suite_fail.c)
    foreach(suite test_family_inkling test_family_qwen4 test_family_qwen4_dflash
            test_family_nemochonk test_family_nemochonk_dflash test_family_muse)
        target_link_libraries(${suite} PRIVATE rifosh_gpu)
        # a pass made to fail (model/suite_fail.c)
        target_link_options(${suite} PRIVATE -Wl,--wrap=hipStreamCreate
            -Wl,--wrap=hipStreamSynchronize)
        set_tests_properties(${suite} PROPERTIES LABELS "model;gpu" TIMEOUT 600)
    endforeach()
    # `rifosh serve` with the models, split per family so edits to one family skip the others
    # and each model's tests cluster together while its weights stay hot in page cache.
    if(Python3_FOUND)
        foreach(fam inkling qwen4 nemochonk muse)
            add_test(NAME test_server.${fam} COMMAND Python3::Interpreter
                ${CMAKE_CURRENT_SOURCE_DIR}/model/test_server.py $<TARGET_FILE:rifosh> ${fam})
            set_tests_properties(test_server.${fam} PROPERTIES LABELS "model;gpu;slow"
                SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT
                "${RIFOSH_TEST_ENV};LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/lsan_rocm.supp:print_suppressions=0")
        endforeach()
    endif()
endif()

# The tests that take most of the suite's time (seconds in release, minutes in the Debug
# presets). Label: slow. `ctest -LE slow` leaves them out while iterating.
if(RIFOSH_HIP)
    set_property(TEST test_spec test_engine test_forward_batch test_golden_moe_gpu test_qwen4_qsa
        test_qwen4_spec test_qwen4_spec_dflash test_nemochonk_spec_dflash test_family_inkling
        test_family_qwen4 test_family_qwen4_dflash test_family_nemochonk
        test_family_nemochonk_dflash test_family_muse APPEND PROPERTY LABELS slow)
    if(NOT RIFOSH_SANITIZE)
        # long: two minutes of its own, left to the full gate (tools/check.sh)
        set_property(TEST test_forward_long APPEND PROPERTY LABELS slow long)
    endif()
endif()

# GPU tests take turns on the one GPU, so `ctest -j` runs only the CPU tests alongside them.
# Assign COST and family labels so fast GPU unit tests run first and each model family's tests
# run back-to-back while its 18-55 GB GGUF stays hot in page cache.
get_property(rifosh_tests DIRECTORY PROPERTY TESTS)
foreach(test IN LISTS rifosh_tests)
    get_test_property(${test} LABELS labels)
    if("gpu" IN_LIST labels)
        set_property(TEST ${test} PROPERTY RESOURCE_LOCK gpu)
        if(NOT "model" IN_LIST labels)
            set_property(TEST ${test} PROPERTY COST 500)
        elseif(test MATCHES "muse")
            set_property(TEST ${test} PROPERTY COST 150)
            set_property(TEST ${test} APPEND PROPERTY LABELS family_muse)
        elseif(test MATCHES "nemochonk")
            set_property(TEST ${test} PROPERTY COST 100)
            set_property(TEST ${test} APPEND PROPERTY LABELS family_nemochonk)
        elseif(test MATCHES "qwen4")
            set_property(TEST ${test} PROPERTY COST 200)
            set_property(TEST ${test} APPEND PROPERTY LABELS family_qwen4)
        else()
            set_property(TEST ${test} PROPERTY COST 300)
            set_property(TEST ${test} APPEND PROPERTY LABELS family_inkling)
        endif()
    endif()
endforeach()

add_test(NAME cli.version COMMAND rifosh --version)
set_tests_properties(cli.version PROPERTIES
    ENVIRONMENT "${RIFOSH_TEST_ENV}"
    PASS_REGULAR_EXPRESSION "^rifosh [0-9]+\\.[0-9]+\\.[0-9]+\n$")

add_test(NAME cli.usage COMMAND rifosh)
set_tests_properties(cli.usage PROPERTIES
    ENVIRONMENT "${RIFOSH_TEST_ENV}"
    WILL_FAIL TRUE)

# tokenize reads the GGUF's tokenizer: the small test model has none rifosh takes
add_test(NAME cli.tokenize_refuses COMMAND rifosh tokenize
    ${CMAKE_CURRENT_SOURCE_DIR}/data/small.gguf ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt)
set_tests_properties(cli.tokenize_refuses PROPERTIES
    ENVIRONMENT "${RIFOSH_TEST_ENV}"
    PASS_REGULAR_EXPRESSION "rifosh: tokenizer: ")

# The engine picks the model's family by general.architecture, among those rf_families.c
# names: the small test model's (rftest) is refused with the families rifosh runs, before any
# GPU or socket is touched (any list of them: a new family does not change the test). A build
# without a GPU has no family.
if(RIFOSH_HIP)
    set(rifosh_runs "[a-z0-9_-]+(, [a-z0-9_-]+)*")
else()
    set(rifosh_runs "no model")
endif()
add_test(NAME cli.serve_refuses_architecture COMMAND rifosh serve
    ${CMAKE_CURRENT_SOURCE_DIR}/data/small.gguf)
set_tests_properties(cli.serve_refuses_architecture PROPERTIES
    ENVIRONMENT "${RIFOSH_TEST_ENV}"
    PASS_REGULAR_EXPRESSION "architecture rftest: rifosh runs ${rifosh_runs}\n")
# generate loads its model the same way, behind the engine
add_test(NAME cli.generate_refuses_architecture COMMAND rifosh generate
    ${CMAKE_CURRENT_SOURCE_DIR}/data/small.gguf 1,2 -n 1)
set_tests_properties(cli.generate_refuses_architecture PROPERTIES
    ENVIRONMENT "${RIFOSH_TEST_ENV}"
    PASS_REGULAR_EXPRESSION "architecture rftest: rifosh runs ${rifosh_runs}\n")

# Sanitizer canaries: prove that each sanitizer in this build really reports its class of bug.
if(RIFOSH_SANITIZE)
    find_package(Threads REQUIRED)
    add_executable(sanitizer_canary canary.c)
    target_link_libraries(sanitizer_canary PRIVATE rifosh_options Threads::Threads)
    set_target_properties(sanitizer_canary PROPERTIES C_CLANG_TIDY "")

    function(rifosh_add_canary mode report)
        add_test(NAME canary.${mode} COMMAND sanitizer_canary ${mode})
        set_tests_properties(canary.${mode} PROPERTIES
            ENVIRONMENT "${RIFOSH_TEST_ENV}"
            PASS_REGULAR_EXPRESSION "${report}"
            TIMEOUT 60)
    endfunction()

    if("address" IN_LIST RIFOSH_SANITIZE)
        rifosh_add_canary(heap-overflow "AddressSanitizer: heap-buffer-overflow")
        rifosh_add_canary(use-after-free "AddressSanitizer: heap-use-after-free")
        rifosh_add_canary(leak "LeakSanitizer: detected memory leaks")
    endif()
    if("undefined" IN_LIST RIFOSH_SANITIZE)
        rifosh_add_canary(signed-overflow "runtime error: signed integer overflow")
        rifosh_add_canary(out-of-bounds-index "runtime error: index 4 out of bounds")
    endif()
    if("memory" IN_LIST RIFOSH_SANITIZE)
        rifosh_add_canary(uninitialised-read "MemorySanitizer: use-of-uninitialized-value")
    endif()
    if("thread" IN_LIST RIFOSH_SANITIZE)
        rifosh_add_canary(data-race "ThreadSanitizer: data race")
    endif()
endif()
