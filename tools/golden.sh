#!/usr/bin/env bash
# Build the golden-dump tool against the llama.cpp tree and write a golden reference set.
#
#   tools/golden.sh OUT_DIR [rf_golden_dump options...]
#
# Defaults: the stock Q4_K_M model, the CPU backend (--ngl 0), the default prompt and 2 decode
# steps. Point the model-tier tests at the result with RIFOSH_GOLDEN_DIR=OUT_DIR.
#
#   LLAMA_CPP_DIR    llama.cpp source tree   (default ~/code/3rdparty/llama.cpp)
#   LLAMA_CPP_BUILD  its build tree          (default $LLAMA_CPP_DIR/build-hip)
#   RIFOSH_MODEL     model file              (default the stock Q4_K_M in ~/.lmstudio)
#   GOLDEN_BUILD     where the tool is built (default build/golden; one per llama.cpp tree)
#
# Qwen4 needs llama.cpp master (notes/2026-12-05-qwen4.md):
#   LLAMA_CPP_DIR=~/code/3rdparty/llama.cpp-master GOLDEN_BUILD=build/golden-master \
#   RIFOSH_MODEL=$RIFOSH_QWEN4 tools/golden.sh OUT_DIR --filter .

set -euo pipefail
cd "$(dirname "$0")/.."

out=${1:?usage: tools/golden.sh OUT_DIR [rf_golden_dump options...]}
shift

llama_dir=${LLAMA_CPP_DIR:-$HOME/code/3rdparty/llama.cpp}
llama_build=${LLAMA_CPP_BUILD:-$llama_dir/build-hip}
model=${RIFOSH_MODEL:-$HOME/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf}
golden_build=${GOLDEN_BUILD:-build/golden}

cmake -S tools/golden -B "$golden_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CPP_DIR="$llama_dir" -DLLAMA_CPP_BUILD="$llama_build" >/dev/null
cmake --build "$golden_build"

exec "$golden_build"/rf_golden_dump -m "$model" -o "$out" --ngl 0 "$@"
