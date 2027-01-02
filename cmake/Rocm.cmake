# Auto-discovers a ROCm / HIP installation and its Clang toolchain across Linux distributions
# before project() runs. Honors explicit user overrides (-DRIFOSH_ROCM_PATH, -DCMAKE_PREFIX_PATH,
# -Dhip_DIR, -DCMAKE_HIP_COMPILER / $HIPCXX, -DCMAKE_C_COMPILER / $CC).

if(NOT RIFOSH_HIP)
    return()
endif()

function(rifosh_has_hip_cmake prefix out_var)
    set(found FALSE)
    if(prefix AND IS_DIRECTORY "${prefix}")
        if(EXISTS "${prefix}/lib/cmake/hip/hip-config.cmake" OR
           EXISTS "${prefix}/lib64/cmake/hip/hip-config.cmake" OR
           EXISTS "${prefix}/hip/cmake/hip-config.cmake")
            set(found TRUE)
        else()
            file(GLOB multiarch "${prefix}/lib/*-linux-gnu/cmake/hip/hip-config.cmake")
            if(multiarch)
                set(found TRUE)
            endif()
        endif()
    endif()
    set(${out_var} ${found} PARENT_SCOPE)
endfunction()

set(rifosh_rocm_root "")

if(RIFOSH_ROCM_PATH)
    rifosh_has_hip_cmake("${RIFOSH_ROCM_PATH}" _explicit_ok)
    if(NOT _explicit_ok)
        message(FATAL_ERROR
            "RIFOSH_ROCM_PATH='${RIFOSH_ROCM_PATH}' does not contain hip-config.cmake "
            "(checked lib/cmake/hip, lib64/cmake/hip, and lib/*-linux-gnu/cmake/hip).")
    endif()
    set(rifosh_rocm_root "${RIFOSH_ROCM_PATH}")
elseif(DEFINED hip_DIR AND EXISTS "${hip_DIR}/hip-config.cmake")
    cmake_path(GET hip_DIR PARENT_PATH _cmake_dir)
    cmake_path(GET _cmake_dir PARENT_PATH _lib_dir)
    cmake_path(GET _lib_dir PARENT_PATH _cand_root)
    if(IS_DIRECTORY "${_cand_root}")
        set(rifosh_rocm_root "${_cand_root}")
    endif()
else()
    set(_rocm_candidates "")
    foreach(_p IN LISTS CMAKE_PREFIX_PATH)
        list(APPEND _rocm_candidates "${_p}")
    endforeach()
    if(NOT "$ENV{CMAKE_PREFIX_PATH}" STREQUAL "")
        string(REPLACE ":" ";" _env_prefixes "$ENV{CMAKE_PREFIX_PATH}")
        list(APPEND _rocm_candidates ${_env_prefixes})
    endif()
    if(NOT "$ENV{ROCM_PATH}" STREQUAL "")
        list(APPEND _rocm_candidates "$ENV{ROCM_PATH}")
    endif()
    if(NOT "$ENV{HIP_PATH}" STREQUAL "")
        list(APPEND _rocm_candidates "$ENV{HIP_PATH}")
    endif()
    find_program(RIFOSH_HIPCONFIG_EXE NAMES hipconfig)
    if(RIFOSH_HIPCONFIG_EXE)
        execute_process(
            COMMAND "${RIFOSH_HIPCONFIG_EXE}" --path
            OUTPUT_VARIABLE _hipconfig_path
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(_hipconfig_path)
            list(APPEND _rocm_candidates "${_hipconfig_path}")
        endif()
    endif()
    list(APPEND _rocm_candidates "/opt/rocm")
    file(GLOB _opt_rocms LIST_DIRECTORIES true "/opt/rocm-*")
    if(_opt_rocms)
        list(SORT _opt_rocms COMPARE NATURAL ORDER DESCENDING)
        list(APPEND _rocm_candidates ${_opt_rocms})
    endif()
    list(APPEND _rocm_candidates "/usr/lib64/rocm" "/usr/lib/rocm" "/usr")

    foreach(_cand IN LISTS _rocm_candidates)
        rifosh_has_hip_cmake("${_cand}" _cand_ok)
        if(_cand_ok)
            set(rifosh_rocm_root "${_cand}")
            break()
        endif()
    endforeach()
endif()

if(NOT rifosh_rocm_root AND NOT (DEFINED hip_DIR AND EXISTS "${hip_DIR}/hip-config.cmake"))
    message(FATAL_ERROR
        "ROCm HIP development files (hip-config.cmake) were not found.\n"
        "Searched: RIFOSH_ROCM_PATH, $ROCM_PATH, $HIP_PATH, hipconfig --path, /opt/rocm*, "
        "/usr/lib64/rocm, /usr/lib/rocm, and /usr.\n"
        "Install your distribution's ROCm HIP SDK (e.g. rocm-hip-sdk, rocm-hip-devel, or "
        "libamdhip64-dev), set ROCM_PATH=/path/to/rocm (or -DRIFOSH_ROCM_PATH=...), or pass "
        "-DRIFOSH_HIP=OFF for a host-only CPU build.")
endif()

set(RIFOSH_DETECTED_ROCM_PATH "${rifosh_rocm_root}" CACHE INTERNAL "Detected ROCm prefix")
if(rifosh_rocm_root AND NOT "${rifosh_rocm_root}" IN_LIST CMAKE_PREFIX_PATH)
    list(APPEND CMAKE_PREFIX_PATH "${rifosh_rocm_root}")
endif()

# Resolve CMAKE_HIP_COMPILER before enable_language(HIP) unless already provided.
if(NOT CMAKE_HIP_COMPILER AND "$ENV{HIPCXX}" STREQUAL "")
    set(_hip_cxx "")
    set(_hip_cxx_candidates "")
    if(rifosh_rocm_root)
        list(APPEND _hip_cxx_candidates
            "${rifosh_rocm_root}/lib/llvm/bin/clang++"
            "${rifosh_rocm_root}/llvm/bin/clang++"
            "${rifosh_rocm_root}/bin/amdclang++")
    endif()
    foreach(_cand IN LISTS _hip_cxx_candidates)
        if(EXISTS "${_cand}" AND NOT IS_DIRECTORY "${_cand}")
            set(_hip_cxx "${_cand}")
            break()
        endif()
    endforeach()
    if(NOT _hip_cxx)
        find_program(_hip_cxx_prog NAMES amdclang++ clang++)
        if(_hip_cxx_prog)
            set(_hip_cxx "${_hip_cxx_prog}")
        else()
            file(GLOB _llvm_cxxs "/usr/lib/llvm-*/bin/clang++")
            if(_llvm_cxxs)
                list(SORT _llvm_cxxs COMPARE NATURAL ORDER DESCENDING)
                list(GET _llvm_cxxs 0 _hip_cxx)
            endif()
        endif()
    endif()
    if(NOT _hip_cxx)
        message(FATAL_ERROR
            "ROCm HIP CMake files were found at '${rifosh_rocm_root}', but no HIP Clang++ "
            "compiler (clang++ or amdclang++) was found. Install rocm-llvm / clang or pass "
            "-DCMAKE_HIP_COMPILER=/path/to/clang++.")
    endif()
    set(CMAKE_HIP_COMPILER "${_hip_cxx}" CACHE FILEPATH "HIP compiler" FORCE)
endif()

# Default host C compiler to the clang paired with CMAKE_HIP_COMPILER when neither -DCMAKE_C_COMPILER
# nor $CC was given, so plain `cmake -B build` and the `rocm` presets get a C23-capable compiler
# from the same LLVM toolchain (needed for HIP sanitizer builds too).
if(NOT CMAKE_C_COMPILER AND "$ENV{CC}" STREQUAL "" AND CMAKE_HIP_COMPILER)
    cmake_path(GET CMAKE_HIP_COMPILER PARENT_PATH _hip_bin)
    if(EXISTS "${_hip_bin}/clang" AND NOT IS_DIRECTORY "${_hip_bin}/clang")
        set(CMAKE_C_COMPILER "${_hip_bin}/clang" CACHE FILEPATH "C compiler" FORCE)
    elseif(EXISTS "${_hip_bin}/amdclang" AND NOT IS_DIRECTORY "${_hip_bin}/amdclang")
        set(CMAKE_C_COMPILER "${_hip_bin}/amdclang" CACHE FILEPATH "C compiler" FORCE)
    endif()
endif()
