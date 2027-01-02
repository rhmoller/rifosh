add_library(rifosh_core STATIC
    rf_base64.c
    rf_buf.c
    rf_chat.c
    rf_chat_constraint.c
    rf_chat_constraint_nfa.c
    rf_chat_constraint_schema.c
    rf_chat_inkling.c
    rf_chat_muse.c
    rf_chat_nemochonk.c
    rf_chat_qwen4.c
    rf_config.c
    rf_cursor.c
    rf_dflash_walk.c
    rf_engine.c
    rf_exl3.c
    rf_file.c
    rf_gguf.c
    rf_gpu_diag.c
    rf_http.c
    rf_image.c
    rf_json.c
    rf_kvcache.c
    rf_lookup.c
    rf_moe.c
    rf_quant.c
    rf_safetensors.c
    rf_sample.c
    rf_server.c
    rf_server_anthropic.c
    rf_server_cache.c
    rf_server_endpoints.c
    rf_server_media.c
    rf_server_metrics.c
    rf_server_sched.c
    rf_sha256.c
    rf_spec.c
    rf_video.c
    rf_vocab.c
    rf_tokenizer.c)
find_package(Threads REQUIRED)
set(WEBP_FOUND FALSE)
if(RIFOSH_WEBP)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(WEBP QUIET IMPORTED_TARGET libwebp)
    endif()
    if(NOT WEBP_FOUND)
        find_path(WEBP_INCLUDE_DIR NAMES webp/decode.h)
        find_library(WEBP_LIBRARY NAMES webp)
        if(WEBP_INCLUDE_DIR AND WEBP_LIBRARY)
            set(WEBP_FOUND TRUE)
        endif()
    endif()
endif()
target_include_directories(rifosh_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(rifosh_core PUBLIC m Threads::Threads PRIVATE rf_wuffs rifosh_options)
if(WEBP_FOUND)
    if(TARGET PkgConfig::WEBP)
        target_link_libraries(rifosh_core PRIVATE PkgConfig::WEBP)
    else()
        target_include_directories(rifosh_core SYSTEM PRIVATE "${WEBP_INCLUDE_DIR}")
        target_link_libraries(rifosh_core PRIVATE "${WEBP_LIBRARY}")
    endif()
    target_compile_definitions(rifosh_core PRIVATE RIFOSH_HAVE_WEBP=1)
    set(RIFOSH_WEBP_ENABLED ON PARENT_SCOPE)
else()
    set(RIFOSH_WEBP_ENABLED OFF PARENT_SCOPE)
endif()
# rf_gguf.c maps files (mmap, fstat) and lets go of their pages: madvise is not POSIX, and
# glibc's posix_madvise(POSIX_MADV_DONTNEED) does nothing. rf_server.c and rf_spec.c time
# their work (clock_gettime).
target_compile_definitions(rifosh_core PRIVATE _POSIX_C_SOURCE=200809L _DEFAULT_SOURCE)

if(RIFOSH_HIP)
    # Host C that talks to the HIP runtime, plus the kernels.
    add_library(rifosh_gpu STATIC
        rf_inkling_draft.c
        rf_engine_inkling.c
        rf_engine_muse.c
        rf_engine_qwen4.c
        rf_engine_nemochonk.c
        rf_inkling_forward.c
        rf_inkling_vision.c
        rf_gpu.c
        rf_linear.c
        rf_inkling_spec.c
        rf_loader.c
        rf_inkling_model.c
        rf_muse.c
        rf_muse_dflash.c
        rf_muse_forward.c
        rf_muse_forward_dflash.c
        rf_muse_spec.c
        rf_muse_state.c
        rf_muse_vision.c
        rf_nemochonk.c
        rf_nemochonk_dflash.c
        rf_nemochonk_forward.c
        rf_nemochonk_spec.c
        rf_nemochonk_vision.c
        rf_qwen4.c
        rf_qwen4_dflash.c
        rf_qwen4_forward.c
        rf_qwen4_forward_dflash.c
        rf_qwen4_state.c
        rf_qwen4_spec.c
        rf_qwen4_vision.c
        rf_vision_common.c
        kernels/dflash.hip
        kernels/exl3.hip
        kernels/exl3_moe.hip
        kernels/inkling_draft.hip
        kernels/inkling_tier.hip
        kernels/gemm.hip
        kernels/gemm_dense.hip
        kernels/gemm_f32.hip
        kernels/inkling_flash.hip
        kernels/inkling_moe_decode.hip
        kernels/moe_q4_k.hip
        kernels/moe_legacy.hip
        kernels/lm_screen.hip
        kernels/ops.hip
        kernels/inkling_ops.hip
        kernels/inkling_mix.hip
        kernels/inkling_control.hip
        kernels/inkling_attention.hip
        kernels/qwen4.hip
        kernels/qwen4_hc.hip
        kernels/qwen4_hc_gemm.hip
        kernels/qwen4_moe.hip
        kernels/qwen4_deltanet.hip
        kernels/qwen4_delta_wy.hip
        kernels/qwen4_attention.hip
        kernels/qwen4_prefill.hip
        kernels/qwen4_dflash.hip
        kernels/nemochonk.hip
        kernels/nemochonk_attention.hip
        kernels/nemochonk_delta_wy.hip
        kernels/nemochonk_dflash.hip
        kernels/nemochonk_screen.hip
        kernels/nemochonk_sparse.hip
        kernels/nemochonk_draft_head.hip
        kernels/nemochonk_q3a.hip
        kernels/nemochonk_up_screen.hip
        kernels/muse_ops.hip
        kernels/muse_attention.hip
        kernels/vision_attention.hip
        kernels/vision_ops.hip)
    target_include_directories(rifosh_gpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(rifosh_gpu PUBLIC rifosh_core hip::host PRIVATE rifosh_options)
    target_compile_definitions(rifosh_gpu PRIVATE
        RIFOSH_HIP_ARCH="${CMAKE_HIP_ARCHITECTURES}"
        _POSIX_C_SOURCE=200809L)
endif()

# main.c knows no model: rf_families.c names the families, which need the GPU. Without one the
# list is empty, and `generate` and `serve` say so.
add_executable(rifosh main.c rf_families.c)
target_compile_definitions(rifosh PRIVATE
    RIFOSH_VERSION="${PROJECT_VERSION}" _POSIX_C_SOURCE=200809L)
target_link_libraries(rifosh PRIVATE rifosh_core rifosh_options)
if(RIFOSH_HIP)
    target_link_libraries(rifosh PRIVATE rifosh_gpu)
    target_compile_definitions(rifosh PRIVATE RIFOSH_HAVE_GPU)
endif()
install(TARGETS rifosh RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
set_property(GLOBAL APPEND PROPERTY RIFOSH_COVERAGE_BINARIES "$<TARGET_FILE:rifosh>")

if(RIFOSH_GCC_ANALYZER)
    target_compile_options(rifosh_core PRIVATE "$<$<COMPILE_LANGUAGE:C>:-fanalyzer>")
    target_compile_options(rifosh PRIVATE "$<$<COMPILE_LANGUAGE:C>:-fanalyzer>")
    if(RIFOSH_HIP)
        target_compile_options(rifosh_gpu PRIVATE "$<$<COMPILE_LANGUAGE:C>:-fanalyzer>")
    endif()
endif()
