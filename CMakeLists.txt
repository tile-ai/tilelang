# Learn a lot from the MLC - LLM Project
# https://github.com/mlc-ai/mlc-llm/blob/main/CMakeLists.txt

cmake_minimum_required(VERSION 3.26)

# Activate the build toolchain before project(): the MSVC environment has to be in
# place when the compilers are probed, and the generator resolves CMAKE_MAKE_PROGRAM
# there. CUDA detection lives in the same module but must run after project() instead
# -- see the second include below.
set(TILELANG_PRE_PROJECT_ONLY ON)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/FindPipCUDAToolkit.cmake)
unset(TILELANG_PRE_PROJECT_ONLY)

# Capture this CMakeLists.txt's directory once so `function()` bodies below
# can reference files shipped with the project. CMake 4.x resolves
# CMAKE_CURRENT_LIST_DIR inside a function() to the caller's listfile, which
# breaks resource paths when helpers are invoked from included Find modules
# (e.g. cmake/pypi-z3/FindZ3.cmake).
set(TILELANG_CMAKELISTS_DIR "${CMAKE_CURRENT_LIST_DIR}")

project(TILE_LANG C CXX)

# Detect CUDA toolkit: tries host installation first, then falls back to
# pip-installed packages (env WITH_PIP_CUDA_TOOLCHAIN or auto-detect). This has to
# run after project() so that an enabled language is available -- FindCUDAToolkit's
# imported-target setup calls find_package(Threads REQUIRED), which hard-errors
# otherwise. CMAKE_CUDA_COMPILER is published as a cache entry, so subprojects
# configured further down (add_subdirectory(${TVM_SOURCE}) below) still see it.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/FindPipCUDAToolkit.cmake)

_tilelang_get_native_windows_arch(_tilelang_native_windows_arch)

# MSVC-specific build configuration. Must run after project() so MSVC is
# defined, but before add_subdirectory(${TVM_SOURCE}) below so subprojects
# inherit these settings. CMake also sets MSVC=1 when the compiler is
# clang-cl (it simulates MSVC), so the same block applies to both toolchains.
if(MSVC)
  # Force CMP0141 NEW for every subdirectory regardless of its own
  # cmake_minimum_required. The bundled TVM declares 3.18; without this,
  # CMake injects /Zi into the legacy CMAKE_*_FLAGS_DEBUG default there
  # rather than via the generator expression, polluting cached flags and
  # also overriding the Embedded format we set just below.
  set(CMAKE_POLICY_DEFAULT_CMP0141 NEW)

  # Use /Z7 (Embedded) so debug info lives inside each .obj instead of a
  # side-channel vc140.pdb -- eliminates the parallel-write race (MSVC C1041)
  # and gives compiler caches a single artifact to hash. /Zi + /FS would
  # normally serialize PDB writes via mspdbsrv, but sccache wraps each cl.exe
  # in its own subprocess and observably breaks that coordination -- the build
  # still hits C1041 even with /FS on the command line. /FS is kept here as a
  # best-effort fallback for any consumer that re-enables /Zi locally; sccache
  # in front of cl.exe may neutralize it. clang-cl recognizes /FS as a no-op,
  # so it is safe to keep in the shared MSVC-compatible flag block.
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded"
      CACHE STRING "MSVC debug info format" FORCE)
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/FS>)

  # Exceptions: cl.exe enables C++ exceptions by default (with a C4530
  # warning), but clang-cl disables them unless /EHsc is passed explicitly.
  # The bundled TVM adds /EHsc inside its own subdirectory, but TileLang's
  # native targets (tilelang_objs, cuda_stub, ...) live above that scope and
  # never inherited the flag, so clang-cl rejected `throw` in those TUs.
  # Apply /EHsc and /bigobj globally so every MSVC-compatible target picks
  # them up regardless of subdirectory layering.
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
    $<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>)

  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
      AND (CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$"
           OR _tilelang_native_windows_arch STREQUAL "arm64"))
    add_compile_options(
      $<$<COMPILE_LANGUAGE:CXX>:/FI${TILELANG_CMAKELISTS_DIR}/cmake/windows_arm64_clang_compat.h>)
  endif()

  # clang-cl-specific compatibility shims. clang-cl is invoked with
  # MSVC-like flags but needs a couple of extra knobs to compile TVM/TileLang
  # cleanly:
  #   * -Wno-unused-command-line-argument: silence noise from MSVC-only
  #     flags injected by CMake/TVM (e.g. /FS, /Zc:preprocessor, /MP).
  #   * -fdelayed-template-parsing: TVM headers declare std::vector<T>
  #     members where T is only forward-declared at that point (e.g.
  #     std::vector<tvm::tir::Stmt> in src/transform/tvm_ffi_binder.h). cl.exe
  #     defers template parsing by default so the late stmt.h include in
  #     the .cc file resolves T before instantiation; modern clang parses
  #     templates eagerly and emits "incomplete type" errors. Re-enabling
  #     delayed parsing matches MSVC semantics without touching the headers.
  #   * -Wno-unknown-attributes: TVM's tvm-ffi headers spam
  #     [[msvc::forceinline]] which clang-cl recognizes only in some
  #     contexts; the warning floods build logs without changing codegen.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
    add_compile_options(
      $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-command-line-argument>
      $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unknown-attributes>
      $<$<COMPILE_LANGUAGE:CXX>:-fdelayed-template-parsing>)

    # Recent clang (VS 2026 bundles 22.x) warns on every C++20 TU that
    # -fdelayed-template-parsing is deprecated; the flag still takes effect,
    # and the warning floods CI logs. Feature-check the suppression so older
    # LLVM without this diagnostic group doesn't emit
    # -Wunknown-warning-option noise instead.
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-Wno-delayed-template-parsing-in-cxx20"
                            TILELANG_HAS_WNO_DELAYED_TEMPLATE_PARSING_IN_CXX20)
    if(TILELANG_HAS_WNO_DELAYED_TEMPLATE_PARSING_IN_CXX20)
      add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-delayed-template-parsing-in-cxx20>)
    endif()
  endif()
endif()

function(tilelang_get_python_interpreter OUTPUT_VAR)
  if(DEFINED Python_EXECUTABLE AND NOT "${Python_EXECUTABLE}" STREQUAL "" AND EXISTS "${Python_EXECUTABLE}")
    set(${OUTPUT_VAR} "${Python_EXECUTABLE}" PARENT_SCOPE)
    return()
  endif()

  if(DEFINED Python3_EXECUTABLE AND NOT "${Python3_EXECUTABLE}" STREQUAL "" AND EXISTS "${Python3_EXECUTABLE}")
    set(${OUTPUT_VAR} "${Python3_EXECUTABLE}" PARENT_SCOPE)
    return()
  endif()

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  set(${OUTPUT_VAR} "${Python3_EXECUTABLE}" PARENT_SCOPE)
endfunction()

function(tilelang_generate_windows_import_library DLL_PATH OUTPUT_VAR STEM)
  if(NOT WIN32)
    set(${OUTPUT_VAR} "${DLL_PATH}" PARENT_SCOPE)
    return()
  endif()

  if(NOT EXISTS "${DLL_PATH}")
    message(FATAL_ERROR "Cannot generate an import library from missing DLL: ${DLL_PATH}")
  endif()

  get_filename_component(_tilelang_dll_name "${DLL_PATH}" NAME_WE)
  set(_tilelang_import_dir "${CMAKE_BINARY_DIR}/windows-import-libs/${STEM}/${_tilelang_dll_name}")
  file(MAKE_DIRECTORY "${_tilelang_import_dir}")
  set(_tilelang_import_lib "${_tilelang_import_dir}/${STEM}.lib")
  if(NOT EXISTS "${_tilelang_import_lib}")
    tilelang_get_python_interpreter(_tilelang_python)
    find_program(_tilelang_dumpbin NAMES dumpbin dumpbin.exe)
    find_program(_tilelang_libexe NAMES lib lib.exe)
    if(NOT _tilelang_python OR NOT _tilelang_dumpbin OR NOT _tilelang_libexe)
      message(FATAL_ERROR "Could not find Python/dumpbin/lib.exe to generate an import library for ${DLL_PATH}")
    endif()

    set(_tilelang_def_file "${_tilelang_import_dir}/${STEM}.def")
    execute_process(
      COMMAND "${_tilelang_python}" "${TILELANG_CMAKELISTS_DIR}/cmake/generate_windows_import_lib.py"
              --dumpbin "${_tilelang_dumpbin}"
              --dll "${DLL_PATH}"
              --def "${_tilelang_def_file}"
      RESULT_VARIABLE _tilelang_def_result
    )
    if(NOT _tilelang_def_result EQUAL 0 OR NOT EXISTS "${_tilelang_def_file}")
      message(FATAL_ERROR "Failed to extract exports from ${DLL_PATH}")
    endif()

    set(_tilelang_machine "X64")
    if(CMAKE_GENERATOR_PLATFORM STREQUAL "Win32")
      set(_tilelang_machine "X86")
    elseif(CMAKE_GENERATOR_PLATFORM STREQUAL "ARM64")
      set(_tilelang_machine "ARM64")
    elseif(CMAKE_GENERATOR_PLATFORM STREQUAL "")
      string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _tilelang_system_processor)
      if(_tilelang_system_processor MATCHES "^(arm64|aarch64)$"
          OR _tilelang_native_windows_arch STREQUAL "arm64")
        set(_tilelang_machine "ARM64")
      endif()
    endif()
    execute_process(
      COMMAND "${_tilelang_libexe}" "/def:${_tilelang_def_file}" "/machine:${_tilelang_machine}" "/out:${_tilelang_import_lib}"
      RESULT_VARIABLE _tilelang_lib_result
    )
    if(NOT _tilelang_lib_result EQUAL 0 OR NOT EXISTS "${_tilelang_import_lib}")
      message(FATAL_ERROR "Failed to generate import library ${_tilelang_import_lib} from ${DLL_PATH}")
    endif()
  endif()

  set(${OUTPUT_VAR} "${_tilelang_import_lib}" PARENT_SCOPE)
endfunction()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND "$ENV{CIBUILDWHEEL}")
  # Warning came from tvm submodule
  string(APPEND CMAKE_CXX_FLAGS " -Wno-dangling-reference")
endif()

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.gitmodules" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
  find_package(Git QUIET)
  if(Git_FOUND)
    execute_process(
      COMMAND ${GIT_EXECUTABLE} submodule update --init --recursive
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      RESULT_VARIABLE TILELANG_GIT_SUBMODULE_RESULT
    )
    if(NOT TILELANG_GIT_SUBMODULE_RESULT EQUAL 0)
      message(
        FATAL_ERROR
          "Failed to initialize git submodules. Please run "
          "`git submodule update --init --recursive` and re-run CMake."
      )
    endif()
  else()
    message(
      FATAL_ERROR
        "Git is required to initialize TileLang submodules. "
        "Please install git or fetch the submodules manually."
    )
  endif()
endif()

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  message(STATUS "Using ccache: ${CCACHE_PROGRAM} with base_dir=${CMAKE_SOURCE_DIR}")
  if(APPLE OR WIN32)
    # Passing configs like `ccache base_dir=/xxx cc ...` is supported
    # (likely) since ccache 4.x, which has been provided by homebrew.
    # Our Linux builder image (manylinux2014 & manylinux_2_28) still
    # provides ccache 3.x and do not support this form.
    # `cibuildwheel` uses fixed folder on Linux (`/project`) as working directory,
    # so cache would work without setting `base_dir`.
    set(CCACHE_PROGRAM "${CCACHE_PROGRAM};base_dir=${CMAKE_SOURCE_DIR};hash_dir=false")
  endif()

  # Make ccache hits survive uv's PEP 517 build isolation on Windows.
  #
  # uv materializes each build into a freshly-named tempdir under
  #   %LOCALAPPDATA%\Temp\.tmpXXXXXXXX\builds-v0\.tmpYYYYYYYY
  # The path appears (a) as `-external:I` flags pointing at NVIDIA cu13 / z3
  # and (b) inside cl.exe's preprocessed `#line` directives. Both feed into
  # ccache's hash, so 3rdparty targets miss on every rebuild.
  #
  # ccache `-I*` / `-D*` options are already excluded from preprocessor-mode
  # hashing because they reflect in the preprocessed output. But `-external:I`
  # is an MSVC-specific extension ccache treats as opaque, so we tell it
  # explicitly to ignore that whole class of flags. Combined with
  # `prefix_command_cpp` below to rewrite #line paths in the preprocessed
  # text, the resulting result-key is stable across .tmpXXX rotations.
  if(WIN32)
    set(CCACHE_PROGRAM "${CCACHE_PROGRAM};ignore_options=-external:I*")

    # CMake emits concatenated -imsvc<path> for clang-cl. ccache 4.9 hashes
    # that form even in preprocessor mode, so PEP 517's random dependency
    # paths defeat hits despite the preprocessor wrapper below. A trailing
    # space makes CMake emit -imsvc <path>: ccache then omits the include
    # option from the preprocessor hash while retaining it in direct mode.
    foreach(_lang IN ITEMS C CXX)
      if(CMAKE_${_lang}_COMPILER_ID STREQUAL "Clang" AND
         CMAKE_${_lang}_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        set(CMAKE_INCLUDE_SYSTEM_FLAG_${_lang} "-imsvc ")
      endif()
    endforeach()
  endif()

  # Plug a wrapper around cl.exe -P so .tmpXXX path components in the
  # preprocessor output are normalized before ccache hashes them. Pick a
  # stable Python interpreter: the wrapper script's path is itself baked
  # into ccache's hashed config, so a path containing .tmpXXX would defeat
  # caching. Prefer the project's persistent .venv; skip the wrapper if no
  # stable interpreter is available (caching still works for tilelang_objs
  # but 3rdparty cross-rebuild hits will be reduced).
  if(WIN32)
    set(_tilelang_pep517_python "")
    foreach(_candidate
        "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe"
        "${CMAKE_SOURCE_DIR}/venv/Scripts/python.exe")
      if(EXISTS "${_candidate}")
        set(_tilelang_pep517_python "${_candidate}")
        break()
      endif()
    endforeach()
    if(_tilelang_pep517_python)
      set(_tilelang_pep517_wrapper
          "${_tilelang_pep517_python} ${CMAKE_SOURCE_DIR}/cmake/ccache_strip_pep517.py")
      set(CCACHE_PROGRAM
          "${CCACHE_PROGRAM};prefix_command_cpp=${_tilelang_pep517_wrapper}")
      message(STATUS "  ccache: stripping PEP 517 .tmpXXX paths via ${_tilelang_pep517_wrapper}")
    else()
      message(STATUS "  ccache: no stable .venv python found; PEP 517 .tmpXXX preprocessor leakage may reduce hits")
    endif()
  endif()
  set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE STRING "C compiler launcher")
  set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE STRING "CXX compiler launcher")
  set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE STRING "CUDA compiler launcher")
else()
  find_program(SCCACHE_PROGRAM sccache)
  if(SCCACHE_PROGRAM)
    message(STATUS "Using sccache: ${SCCACHE_PROGRAM}")
    set(CMAKE_C_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}" CACHE STRING "C compiler launcher")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}" CACHE STRING "CXX compiler launcher")
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}" CACHE STRING "CUDA compiler launcher")
  endif()
endif()

# Configs
include(cmake/BackendOptions.cmake)

set(PREBUILD_CYTHON ON)

# CUDA stub libraries (cuda/cudart/nvrtc) are used to build wheels that can run
# across different CUDA Toolkit major versions and/or on CPU-only machines by
# lazy-loading the real libraries at runtime (dlopen/dlsym on POSIX,
# LoadLibrary/GetProcAddress on Windows).
set(_TILELANG_USE_CUDA_STUBS_DEFAULT ON)
option(TILELANG_USE_CUDA_STUBS
       "Use stub libraries (cuda/cudart/nvrtc) for portable wheels"
       ${_TILELANG_USE_CUDA_STUBS_DEFAULT})
unset(_TILELANG_USE_CUDA_STUBS_DEFAULT)

# HIP stub libraries (hip/hiprtc) are used to build wheels that can be imported
# on machines without ROCm installed by avoiding hard DT_NEEDED dependencies on
# libamdhip64.so / libhiprtc.so.
#
# These stubs are currently POSIX-only (dlopen/dlsym via <dlfcn.h>).
if(WIN32 AND NOT CYGWIN)
  set(_TILELANG_USE_HIP_STUBS_DEFAULT OFF)
else()
  # Only meaningful when USE_ROCM is enabled.
  set(_TILELANG_USE_HIP_STUBS_DEFAULT ON)
endif()
option(TILELANG_USE_HIP_STUBS
       "Use POSIX dlopen-based HIP stub libraries (hip/hiprtc) for portable wheels"
       ${_TILELANG_USE_HIP_STUBS_DEFAULT})
unset(_TILELANG_USE_HIP_STUBS_DEFAULT)

# Optional path to HIP headers, used together with TILELANG_USE_HIP_STUBS=ON
# when the build host has no ROCm runtime installed (e.g. an NV-only machine
# producing a cross-target wheel). The directory must contain a `hip/` subtree.
# When unset, the resolution order is: $ENV{TILELANG_HIP_INCLUDE_DIR} ->
# /opt/rocm/include -> 3rdparty/hip-headers/include (vendored default).
set(TILELANG_HIP_INCLUDE_DIR "" CACHE PATH
    "Path to HIP headers when building with USE_ROCM=ON on a host without a ROCm runtime")

# The ascendcl stub library avoids a hard DT_NEEDED dependency on
# libascendcl.so, so Ascend-enabled wheels can be imported on machines without
# CANN installed.
#
# The stub is POSIX-only (dlopen/dlsym via <dlfcn.h>); the Ascend backend
# itself does not support Windows. Only meaningful when USE_ASCEND is enabled.
if(WIN32 AND NOT CYGWIN)
  set(_TILELANG_USE_ASCEND_STUBS_DEFAULT OFF)
else()
  set(_TILELANG_USE_ASCEND_STUBS_DEFAULT ON)
endif()
option(TILELANG_USE_ASCEND_STUBS
       "Use POSIX dlopen-based ascendcl stub library for portable wheels"
       ${_TILELANG_USE_ASCEND_STUBS_DEFAULT})
unset(_TILELANG_USE_ASCEND_STUBS_DEFAULT)
# Configs end

# Locate Python first so load_tvm_tirx.cmake can query external tvm_tirx & tvm_ffi.
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})

include(cmake/load_tvm_tirx.cmake)

# Include directories for TileLang (external tvm_tirx & tvm_ffi headers come from imported targets).
set(TILE_LANG_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src")

# Collect source files
file(GLOB TILE_LANG_SRCS
  src/*.cc
  src/support/*.cc
  src/layout/*.cc
  src/transform/*.cc
  src/transform/common/*.cc
  src/transform/layout_inference/*.cc
  src/transform/pipeline/*.cc
  src/op/*.cc
  src/backend/common/target_utils.cc
  src/backend/common/codegen/codegen_utils.cc
  src/backend/common/codegen/codegen_source_base.cc
  src/backend/common/codegen/codegen_c_base.cc
  src/backend/common/codegen/codegen_c_host.cc
  src/backend/common/codegen/codegen_py.cc
)

# Always include CPU-safe runtime helpers
list(APPEND TILE_LANG_SRCS
  src/runtime/error_helpers.cc
)
# Backend-local CMake files own native source lists, stubs, include paths, and
# compile definitions. Top-level CMake only selects and delegates.
include("${CMAKE_CURRENT_SOURCE_DIR}/src/cpu/CMakeLists.txt")
include("${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/CMakeLists.txt")
include("${CMAKE_CURRENT_SOURCE_DIR}/src/rocm/CMakeLists.txt")
include("${CMAKE_CURRENT_SOURCE_DIR}/src/metal/CMakeLists.txt")
include("${CMAKE_CURRENT_SOURCE_DIR}/src/webgpu/CMakeLists.txt")
include("${CMAKE_CURRENT_SOURCE_DIR}/src/ascend/CMakeLists.txt")
list(REMOVE_DUPLICATES TILE_LANG_SRCS)

# Detect release (wheel) builds: in CI (cibuildwheel) or scikit-build-core wheel builds,
# we strip source paths from LOG(WARNING) etc. for a cleaner user experience.
# Local dev builds keep full paths for debugging.
if(DEFINED ENV{CIBUILDWHEEL} OR "$ENV{SKBUILD_STATE}" STREQUAL "wheel")
  set(TILELANG_RELEASE_BUILD_DEFAULT ON)
else()
  set(TILELANG_RELEASE_BUILD_DEFAULT OFF)
endif()
option(TILELANG_RELEASE_BUILD "Strip source paths from log messages (for wheel releases)" ${TILELANG_RELEASE_BUILD_DEFAULT})

add_library(tilelang_objs OBJECT ${TILE_LANG_SRCS})
target_compile_features(tilelang_objs PUBLIC cxx_std_20)
target_link_libraries(tilelang_objs PUBLIC tvm_tirx::header tvm_ffi::header)

# A direct single-config CMake build with no selected build type otherwise
# compiles TileLang without optimization. Layout validation includes bounded
# exhaustive expression evaluation, which is prohibitively slow at -O0.
# Explicit Debug/Release configurations and multi-config generators keep their
# normal toolchain flags.
if(NOT CMAKE_CONFIGURATION_TYPES AND CMAKE_BUILD_TYPE STREQUAL "" AND
   CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  target_compile_options(tilelang_objs PRIVATE -O2)
endif()

# Set debug mode compile definitions
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  message(STATUS "Building TileLang with DEBUG mode")
  target_compile_definitions(tilelang_objs PRIVATE "TVM_LOG_DEBUG")
endif()

target_include_directories(tilelang_objs PRIVATE ${TILE_LANG_INCLUDES})
target_compile_definitions(tilelang_objs PRIVATE TILELANG_EXPORTS=1)
if(TILELANG_RELEASE_BUILD)
  target_compile_definitions(tilelang_objs PRIVATE TILELANG_RELEASE_BUILD=1)
endif()

add_library(tilelang SHARED $<TARGET_OBJECTS:tilelang_objs>)
target_link_libraries(tilelang PUBLIC tvm_tirx_compiler::shared tvm_runtime::shared tvm_ffi::shared)
set_target_properties(tilelang PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
if(WIN32)
  set_target_properties(tilelang PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()
set(TILELANG_OUTPUT_TARGETS tilelang)

# Build cython extension

add_custom_command(
  OUTPUT "${CMAKE_BINARY_DIR}/tilelang_cython_wrapper.cpp"
  COMMENT
    "Cythoning tilelang/jit/adapter/cython/cython_wrapper.pyx"
  COMMAND Python::Interpreter -m cython
          "${CMAKE_CURRENT_SOURCE_DIR}/tilelang/jit/adapter/cython/cython_wrapper.pyx"
          --module-name tilelang_cython_wrapper
          --cplus --output-file "${CMAKE_BINARY_DIR}/tilelang_cython_wrapper.cpp"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tilelang/jit/adapter/cython/cython_wrapper.pyx"
  VERBATIM)

if(NOT "${SKBUILD_SABI_VERSION}" STREQUAL "")
  set(USE_SABI USE_SABI ${SKBUILD_SABI_VERSION})
endif()

python_add_library(tilelang_cython_wrapper MODULE "${CMAKE_BINARY_DIR}/tilelang_cython_wrapper.cpp" ${USE_SABI} WITH_SOABI)
if(WIN32)
  # Python headers on Windows auto-link pythonXY_d.lib in Debug builds, but
  # some managed CPython distributions only ship the stable import library we
  # already link below.
  target_compile_definitions(tilelang_cython_wrapper PRIVATE Py_NO_LINK_LIB=1)
  if(DEFINED Python_VERSION_MAJOR AND DEFINED Python_VERSION_MINOR)
    target_link_options(tilelang_cython_wrapper PRIVATE
      "/NODEFAULTLIB:python${Python_VERSION_MAJOR}${Python_VERSION_MINOR}_d.lib")
  endif()
endif()

# Disable Cython's PEP-489 multi-phase init for the wrapper. The generated
# C++ depends on CPython's private `_xxsubinterpreters` module at import
# time, which is stripped from some distributor-built Python 3.12 builds
# (notably Red Hat's RHEL 9 system Python). Single-phase init avoids that
# dependency and matches Cython's own suggested workaround. See #2125.
target_compile_definitions(tilelang_cython_wrapper PRIVATE CYTHON_PEP489_MULTI_PHASE_INIT=0)

# PTO owns its packed-storage launch ABI independently of the Cython backend.
add_custom_command(
  OUTPUT "${CMAKE_BINARY_DIR}/tilelang_pto_wrapper.cpp"
  COMMENT
    "Cythoning tilelang/jit/adapter/pto/cython_wrapper.pyx"
  COMMAND Python::Interpreter -m cython
          "${CMAKE_CURRENT_SOURCE_DIR}/tilelang/jit/adapter/pto/cython_wrapper.pyx"
          --module-name tilelang_pto_wrapper
          --cplus --output-file "${CMAKE_BINARY_DIR}/tilelang_pto_wrapper.cpp"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tilelang/jit/adapter/pto/cython_wrapper.pyx"
  VERBATIM)

python_add_library(tilelang_pto_wrapper MODULE "${CMAKE_BINARY_DIR}/tilelang_pto_wrapper.cpp" ${USE_SABI} WITH_SOABI)
if(WIN32)
  target_compile_definitions(tilelang_pto_wrapper PRIVATE Py_NO_LINK_LIB=1)
  if(DEFINED Python_VERSION_MAJOR AND DEFINED Python_VERSION_MINOR)
    target_link_options(tilelang_pto_wrapper PRIVATE
      "/NODEFAULTLIB:python${Python_VERSION_MAJOR}${Python_VERSION_MINOR}_d.lib")
  endif()
endif()
target_compile_definitions(tilelang_pto_wrapper PRIVATE CYTHON_PEP489_MULTI_PHASE_INIT=0)

# Ascend Torch-NPU stream exchange extension. Pure CPython/DLPack (no CANN
# dependency), so it builds on every configuration like the other
# TILE_LANG_ASCEND_ALWAYS sources; torch_npu is imported lazily at call time.
add_custom_command(
  OUTPUT "${CMAKE_BINARY_DIR}/tilelang_ascend_npu_exchange.cpp"
  COMMENT
    "Cythoning tilelang/ascend/torch_npu_exchange.pyx"
  COMMAND Python::Interpreter -m cython
          "${CMAKE_CURRENT_SOURCE_DIR}/tilelang/ascend/torch_npu_exchange.pyx"
          --module-name tilelang_ascend_npu_exchange
          --cplus --output-file "${CMAKE_BINARY_DIR}/tilelang_ascend_npu_exchange.cpp"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tilelang/ascend/torch_npu_exchange.pyx"
  VERBATIM)

python_add_library(tilelang_ascend_npu_exchange MODULE "${CMAKE_BINARY_DIR}/tilelang_ascend_npu_exchange.cpp" ${USE_SABI} WITH_SOABI)
if(WIN32)
  target_compile_definitions(tilelang_ascend_npu_exchange PRIVATE Py_NO_LINK_LIB=1)
  if(DEFINED Python_VERSION_MAJOR AND DEFINED Python_VERSION_MINOR)
    target_link_options(tilelang_ascend_npu_exchange PRIVATE
      "/NODEFAULTLIB:python${Python_VERSION_MAJOR}${Python_VERSION_MINOR}_d.lib")
  endif()
endif()
target_compile_definitions(tilelang_ascend_npu_exchange PRIVATE CYTHON_PEP489_MULTI_PHASE_INIT=0)

# CPU-only heuristic for the Ascend DeepGEMM examples; no CANN dependency.
add_custom_command(
  OUTPUT "${CMAKE_BINARY_DIR}/tilelang_deepgemm_heuristics.c"
  COMMAND Python::Interpreter -m cython
          "${CMAKE_CURRENT_SOURCE_DIR}/examples/ascend/deepgemm/_heuristics.pyx"
          --module-name tilelang_deepgemm_heuristics
          --output-file "${CMAKE_BINARY_DIR}/tilelang_deepgemm_heuristics.c"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/examples/ascend/deepgemm/_heuristics.pyx"
  VERBATIM)
python_add_library(tilelang_deepgemm_heuristics MODULE
                   "${CMAKE_BINARY_DIR}/tilelang_deepgemm_heuristics.c" ${USE_SABI} WITH_SOABI)
target_compile_definitions(tilelang_deepgemm_heuristics PRIVATE CYTHON_PEP489_MULTI_PHASE_INIT=0)
if(WIN32)
  target_compile_definitions(tilelang_deepgemm_heuristics PRIVATE Py_NO_LINK_LIB=1)
  if(DEFINED Python_VERSION_MAJOR AND DEFINED Python_VERSION_MINOR)
    target_link_options(tilelang_deepgemm_heuristics PRIVATE
      "/NODEFAULTLIB:python${Python_VERSION_MAJOR}${Python_VERSION_MINOR}_d.lib")
  endif()
endif()
set_target_properties(tilelang_deepgemm_heuristics PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
install(TARGETS tilelang_deepgemm_heuristics
        LIBRARY DESTINATION tilelang/lib
        RUNTIME DESTINATION tilelang/lib
        ARCHIVE DESTINATION tilelang/lib)

# Ensure dev builds drop the extension into build/lib alongside other shared libs
set_target_properties(tilelang_cython_wrapper PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
set_target_properties(tilelang_pto_wrapper PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
set_target_properties(tilelang_ascend_npu_exchange PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# Install the extension into tilelang/lib inside the wheel
install(TARGETS tilelang_cython_wrapper
        LIBRARY DESTINATION tilelang/lib
        RUNTIME DESTINATION tilelang/lib
        ARCHIVE DESTINATION tilelang/lib)
install(TARGETS tilelang_pto_wrapper
        LIBRARY DESTINATION tilelang/lib
        RUNTIME DESTINATION tilelang/lib
        ARCHIVE DESTINATION tilelang/lib)
install(TARGETS tilelang_ascend_npu_exchange
        LIBRARY DESTINATION tilelang/lib
        RUNTIME DESTINATION tilelang/lib
        ARCHIVE DESTINATION tilelang/lib)

if(DEFINED TILELANG_ACTIVE_BACKEND_STUB_LINK)
  foreach(target IN LISTS TILELANG_OUTPUT_TARGETS)
    target_link_libraries(${target} PUBLIC ${TILELANG_ACTIVE_BACKEND_STUB_LINK})
  endforeach()
endif()

# Append stub targets after the linking loop so they don't link to themselves
if(DEFINED TILELANG_ACTIVE_BACKEND_STUB_TARGETS)
  list(APPEND TILELANG_OUTPUT_TARGETS ${TILELANG_ACTIVE_BACKEND_STUB_TARGETS})
endif()

unset(PATCHELF_EXECUTABLE CACHE)

set(TILELANG_BUILD_RPATH "")
if(APPLE)
  set(TILELANG_BUILD_RPATH "@loader_path;${TVM_TIRX_LIB_DIR};${TVM_FFI_LIB_DIR}")
  set(TILELANG_INSTALL_RPATH "@loader_path;@loader_path/../../tvm_tirx/lib;@loader_path/../../tvm_ffi/lib")
elseif(UNIX)
  set(TILELANG_BUILD_RPATH "\$ORIGIN:${TVM_TIRX_LIB_DIR}")
  if(TVM_FFI_LIB_DIR)
    string(APPEND TILELANG_BUILD_RPATH ":${TVM_FFI_LIB_DIR}")
  endif()
  set(TILELANG_INSTALL_RPATH "\$ORIGIN:\$ORIGIN/../../tvm_tirx/lib:\$ORIGIN/../../tvm_ffi/lib")
  if(DEFINED TILELANG_ACTIVE_BACKEND_RPATH_EXTRA)
    string(APPEND TILELANG_INSTALL_RPATH "${TILELANG_ACTIVE_BACKEND_RPATH_EXTRA}")
  endif()
  find_program(PATCHELF_EXECUTABLE patchelf)
  if (NOT PATCHELF_EXECUTABLE)
    message(STATUS "`patchelf` not found.")
  endif()
endif()

# Let TileLang and TVM split libraries find each other in the same directory
foreach(target IN LISTS TILELANG_OUTPUT_TARGETS)
  set_target_properties(${target} PROPERTIES BUILD_RPATH "${TILELANG_BUILD_RPATH}")
  set_target_properties(${target} PROPERTIES INSTALL_RPATH "${TILELANG_INSTALL_RPATH}")
  set_target_properties(${target} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  )
endforeach()

# Strip backend runtime dependencies for portable wheels
if(DEFINED TILELANG_ACTIVE_BACKEND_PATCHELF_REMOVE AND PATCHELF_EXECUTABLE)
  foreach(_needed IN LISTS TILELANG_ACTIVE_BACKEND_PATCHELF_REMOVE)
    set(_patchelf_remove_args "${_patchelf_remove_args} --remove-needed ${_needed}")
  endforeach()
  foreach(target IN LISTS TILELANG_OUTPUT_TARGETS)
    install(CODE "
      execute_process(
        COMMAND ${PATCHELF_EXECUTABLE}${_patchelf_remove_args}
          \"$<TARGET_FILE:${target}>\"
        WORKING_DIRECTORY \"${CMAKE_INSTALL_PREFIX}\"
        RESULT_VARIABLE patchelf_result
      )
      if(patchelf_result EQUAL 0)
        message(STATUS \"patchelf: removed dependencies from $<TARGET_FILE:${target}>\")
      else()
        message(WARNING \"patchelf failed for $<TARGET_FILE:${target}>\")
      endif()
    ")
  endforeach()
endif()

install(
  TARGETS ${TILELANG_OUTPUT_TARGETS}
  LIBRARY DESTINATION tilelang/lib
  RUNTIME DESTINATION tilelang/lib
  ARCHIVE DESTINATION tilelang/lib
)
