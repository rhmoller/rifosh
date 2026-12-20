# The golden-dump tool, built on its own against a llama.cpp build tree (it is not part of
# rifosh and needs no rifosh code). tools/golden.sh configures and runs it.

cmake_minimum_required(VERSION 3.28)
project(rf_golden_dump LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LLAMA_CPP_DIR "$ENV{HOME}/code/3rdparty/llama.cpp" CACHE PATH "llama.cpp source tree")
set(LLAMA_CPP_BUILD "${LLAMA_CPP_DIR}/build-hip" CACHE PATH "llama.cpp build tree")

find_library(LLAMA_LIB llama PATHS "${LLAMA_CPP_BUILD}/bin" NO_DEFAULT_PATH REQUIRED)
find_library(MTMD_LIB mtmd PATHS "${LLAMA_CPP_BUILD}/bin" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIB ggml PATHS "${LLAMA_CPP_BUILD}/bin" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE_LIB ggml-base PATHS "${LLAMA_CPP_BUILD}/bin" NO_DEFAULT_PATH REQUIRED)

# Recorded in every dump, so a golden set can be traced to the exact reference code.
execute_process(
    COMMAND git -C "${LLAMA_CPP_DIR}" describe --always --dirty --abbrev=12
    OUTPUT_VARIABLE llama_cpp_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)

add_executable(rf_golden_dump rf_golden_dump.cpp)
target_include_directories(rf_golden_dump PRIVATE
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/tools/mtmd")
target_compile_definitions(rf_golden_dump PRIVATE LLAMA_CPP_COMMIT="${llama_cpp_commit}")
target_compile_options(rf_golden_dump PRIVATE -Wall -Wextra -Werror)
target_link_libraries(rf_golden_dump PRIVATE ${MTMD_LIB} ${LLAMA_LIB} ${GGML_LIB} ${GGML_BASE_LIB})
set_target_properties(rf_golden_dump PROPERTIES BUILD_RPATH "${LLAMA_CPP_BUILD}/bin")
