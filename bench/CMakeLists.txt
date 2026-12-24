# Benchmarks. They are not CTest tests: tools/bench.sh runs them in the release preset and
# compares the results with bench/baseline.json. Their kernels are tested in tests/gpu.

if(NOT RIFOSH_HIP)
    return()
endif()

add_library(rf_membench STATIC membench.c membench_kernels.hip)
target_include_directories(rf_membench PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
# MAP_ANONYMOUS is not POSIX.
target_compile_definitions(rf_membench PRIVATE _DEFAULT_SOURCE)
target_link_libraries(rf_membench PUBLIC rifosh_gpu PRIVATE rifosh_options)

# rifosh_add_bench(<name> <source>...) builds bench_<name> for tools/bench.sh. The executable
# must accept --json and then print one result per line on stdout:
#   {"name": "...", "value": 123.4, "unit": "GB/s", "better": "higher"}
function(rifosh_add_bench name)
    add_executable(bench_${name} ${ARGN})
    target_link_libraries(bench_${name} PRIVATE rifosh_options ${RIFOSH_BENCH_LIBS})
    set_property(GLOBAL APPEND PROPERTY RIFOSH_BENCH_BINARIES "$<TARGET_FILE:bench_${name}>")
endfunction()

set(RIFOSH_BENCH_LIBS rf_membench)
rifosh_add_bench(bandwidth bandwidth.c)

rifosh_add_bench(moe moe.c)
target_link_libraries(bench_moe PRIVATE rifosh_gpu rifosh_core)

rifosh_add_bench(ops ops.c)
target_link_libraries(bench_ops PRIVATE rifosh_gpu rifosh_core)

rifosh_add_bench(qwen4 qwen4.c)
target_link_libraries(bench_qwen4 PRIVATE rifosh_gpu rifosh_core)

rifosh_add_bench(nemochonk nemochonk.c)
target_link_libraries(bench_nemochonk PRIVATE rifosh_gpu rifosh_core)

rifosh_add_bench(muse muse.c)
target_link_libraries(bench_muse PRIVATE rifosh_gpu rifosh_core)

rifosh_add_bench(exl3 exl3.c)
target_link_libraries(bench_exl3 PRIVATE rifosh_gpu rifosh_core)

rifosh_add_bench(vision vision.c)
target_link_libraries(bench_vision PRIVATE rifosh_gpu rifosh_core m)

# Needs the model file, so not a tools/bench.sh benchmark.
add_executable(bench_forward forward.c)
target_link_libraries(bench_forward PRIVATE rifosh_options rifosh_gpu rifosh_core)
# clock_gettime is POSIX.
target_compile_definitions(bench_forward PRIVATE _POSIX_C_SOURCE=200809L)

# Any family's prefill and decode through rf_engine; needs the model file.
add_executable(bench_engine engine.c ${PROJECT_SOURCE_DIR}/src/rf_families.c)
target_link_libraries(bench_engine PRIVATE rifosh_options rifosh_gpu rifosh_core)
target_compile_definitions(bench_engine PRIVATE _POSIX_C_SOURCE=200809L RIFOSH_HAVE_GPU)

# Two-tier attention against exact on real text; needs the model file.
add_executable(bench_tier tier.c)
target_link_libraries(bench_tier PRIVATE rifosh_options rifosh_gpu rifosh_core m)
target_compile_definitions(bench_tier PRIVATE _POSIX_C_SOURCE=200809L)

# Prompt processing speed on real text; needs the model file.
add_executable(bench_prefill prefill.c)
target_link_libraries(bench_prefill PRIVATE rifosh_options rifosh_gpu rifosh_core m)
target_compile_definitions(bench_prefill PRIVATE _POSIX_C_SOURCE=200809L)
