# Linux distribution & prerequisite flexibility on Strix Halo (2027-01-02)

Date: 2027-01-02. Branch: `linux-flexibility` (off `1a6d7ad`).

## Why

rifosh targets AMD Strix Halo (`gfx1151`) on Linux, but its build and runtime diagnostics
assumed one specific machine layout:

1. `CMakePresets.json` hardcoded `/opt/rocm/lib/llvm/bin/clang`, `/opt/rocm/lib/llvm/bin/clang++`,
   and `CMAKE_PREFIX_PATH=/opt/rocm`. Distributions that package ROCm under `/usr` (Fedora
   `lib64/cmake/hip`, Debian/Ubuntu `lib/x86_64-linux-gnu/cmake/hip`) or custom `$ROCM_PATH` /
   `/opt/rocm-*` prefixes failed immediately at configure time.
2. Plain out-of-preset `cmake -B build` left `CMAKE_BUILD_TYPE` empty (unoptimised host C),
   built ~85 test/fuzz/bench binaries with no lean binary-only option and no `cmake --install`
   rule, and enforced `-Werror` with unprobed compiler flags.
3. `libwebp` was marked optional in `src/CMakeLists.txt`, yet configuring without `libwebp`
   failed to compile `src/rf_image.c` under `-Wunused-macros` (`RF_MSAN_UNPOISON` defined outside
   `#ifdef RIFOSH_HAVE_WEBP`), and both `test_image` and `test_server_toy.vision` unconditionally
   required WebP decoding to succeed.
4. Stock Linux kernels cap `amdgpu` GTT unified memory to ~50% of RAM (~62 GiB on a 128 GB Strix
   Halo), and fresh installs often lack `render`/`video` access to `/dev/kfd`, producing opaque
   `hipErrorOutOfMemory` or `hipErrorNoDevice` failures with no Linux guidance.

## What changed

### 1. Build & ROCm discovery (`cmake/Rocm.cmake`, `CMakeLists.txt`, `CMakePresets.json`, `cmake/Warnings.cmake`, `cmake/Sanitizers.cmake`)

- **Pre-`project()` ROCm discovery (`cmake/Rocm.cmake`)**: probes `-DRIFOSH_ROCM_PATH`,
  `$CMAKE_PREFIX_PATH`, `$ROCM_PATH`, `$HIP_PATH`, `hipconfig --path`, `/opt/rocm`, sorted
  `/opt/rocm-*`, `/usr/lib{64,}/rocm`, and `/usr` (including multiarch
  `lib/*-linux-gnu/cmake/hip/hip-config.cmake`). Resolves `CMAKE_HIP_COMPILER` across bundled
  ROCm LLVM and system `amdclang++`/`clang++`, and pairs `CMAKE_C_COMPILER` with the matching
  `clang` unless `-DCMAKE_C_COMPILER` or `$CC` was supplied. Fails early with a clear message
  when `RIFOSH_HIP=ON` and no HIP SDK is present.
- **Compiler flag probing & `-Werror` defaults**: probes `-fno-offload-lto`,
  `-fstrict-flex-arrays=3`, and newer GCC/Clang warning flags before enabling them. Defaults
  `RIFOSH_WERROR` to `OFF` for standalone and `release` user builds while keeping `RIFOSH_WERROR=ON`
  in all development presets and in `tools/check.sh`. Removed the `^/opt/rocm` path prefix check in
  `cmake/Sanitizers.cmake` so the Clang < 24 HIP+ASan guard applies to any ROCm location.
- **Generator parity, lean builds & install target**: defaults `CMAKE_BUILD_TYPE` to `Release` on
  single-config generators when unset, adds `RIFOSH_BUILD_TESTS` and `RIFOSH_BUILD_BENCH` options
  (both default `ON`), and adds `GNUInstallDirs` + `install(TARGETS rifosh)`.
- **Optional `libwebp` fix (`src/CMakeLists.txt`, `src/rf_image.c`, `tests/test_image.c`,
  `tests/test_server_toy.py`)**: adds `RIFOSH_WEBP` option and `find_path`/`find_library` fallback
  when `pkg-config` is absent, moves `RF_MSAN_UNPOISON` inside `#ifdef RIFOSH_HAVE_WEBP`, clarifies
  the no-`libwebp` runtime refusal message, and tests the expected refusal when built with
  `-DRIFOSH_WEBP=OFF`.

### 2. Strix Halo Linux HIP diagnostics & setup docs (`src/rf_gpu_diag.[ch]`, `src/rf_gpu.[ch]`, `tests/test_gpu_diag.c`, `README.md`)

- **`rf_gpu_diag` (host C23, zero HIP headers)**: probes `<root>/dev/kfd`,
  `<root>/dev/dri/renderD*`, `<root>/sys/class/drm/card*/device/mem_info_gtt_{total,used}`, and
  `<root>/proc/meminfo` (`MemTotal:`). Formats targeted hints for missing vs `EACCES` device nodes
  and flags capped GTT apertures (`gtt_total < 75%` of `MemTotal`, e.g. stock Linux's ~62 GiB cap
  on 128 GB RAM) with a `amdgpu.gttsize` / `ttm.pages_limit` hint.
- **`rf_gpu` & model loaders (`rf_loader.c`, `rf_muse.c`, `rf_inkling_model.c`, `rf_qwen4.c`,
  `rf_nemochonk_dflash.c`)**: `rf_gpu_available`, `rf_hip_check`, and `rf_hip_latch` print
  one-time stderr hints on `hipErrorNoDevice` / `hipErrorInitializationError`,
  `hipErrorNoBinaryForGpu` / `hipErrorInvalidDeviceFunction` (reporting visible `gcnArchName` vs
  compiled `RIFOSH_HIP_ARCH`), and `hipErrorOutOfMemory`. Model weight allocation failures populate
  the engine/HTTP error string via `rf_gpu_alloc_error` (routing `rf_muse.c`'s previously bare
  EXL3 `hipMalloc` through `RF_HIP_CHECK`).
- **`README.md`**: documents Strix Halo Linux `/dev/kfd` permissions, checking and raising
  `amdgpu` GTT limits (`ttm.pages_limit` / `amdgpu.gttsize`), preset vs Make/Ninja builds,
  `cmake --install`, and optional `libwebp` / `ffmpeg`.

## Verification (2027-01-02)

- **Kernel ISA parity**: `tools/kernel_code.sh /opt/rocm/lib/llvm/bin/clang++
  build/release/src/CMakeFiles/rifosh_gpu.dir/kernels/*.hip.o` before and after: **1,335 / 1,335
  kernel hashes identical** (`0` diff lines).
- **Synthetic distro ROCm layouts**: verified `cmake/Rocm.cmake` against Fedora-style
  `lib64/cmake/hip/hip-config.cmake` + `bin/amdclang(++)`, Debian/Ubuntu multiarch
  `lib/x86_64-linux-gnu/cmake/hip/hip-config.cmake`, symlinked `ROCM_PATH=/tmp/custom-rocm`, and
  explicit invalid `RIFOSH_ROCM_PATH` error reporting.
- **No-`libwebp` & lean `Unix Makefiles` builds**:
  - `CC=clang cmake -B /tmp/rf-nowebp -G Ninja -DRIFOSH_HIP=OFF -DRIFOSH_WEBP=OFF -DRIFOSH_WERROR=ON`:
    `test_image` and `test_server_toy.vision` pass (`2/2`).
  - `ROCM_PATH=/tmp/custom-rocm cmake -B /tmp/rf-gpu-make -G "Unix Makefiles"
    -DRIFOSH_BUILD_TESTS=OFF -DRIFOSH_BUILD_BENCH=OFF` + `cmake --install`: builds full GPU
    `rifosh` binary and installs `bin/rifosh` cleanly without Ninja or Python 3.
- **Unit tests & gate**: `test_gpu_diag` covers missing/denied `/dev/kfd` and `renderD*` nodes,
  capped vs tuned GTT OOM messages, and synthetic `/dev` + `/sys` + `/proc` trees across all
  sanitizer presets; full `tools/check.sh` (`commit` tier) passed.

## Open questions & next steps

- **Model & drafter file prerequisites** (deferred from this pass): native multi-shard split GGUF
  loading (`-00001-of-00002.gguf`) in `rf_gguf.c`, direct loading of stock published Hugging Face
  Qwen4 MTP / DFlash2 sidecars without local `llama-quantize` / `gufo` scripts, and explicit
  Hugging Face repo links in `README.md`.
