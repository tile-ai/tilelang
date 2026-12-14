# CUDA backend: source files, toolchain, stubs, and build configuration.
#
# Some CUDA-owned files are pure C++ registrations or analysis helpers used by
# common passes even when the CUDA toolchain is disabled. Keep those in the
# backend CMake file, but outside the USE_CUDA block.
file(GLOB TILE_LANG_CUDA_ALWAYS_SRCS
  src/cuda/codegen/intrin_rule_cuda.cc
  src/cuda/op/builtin.cc
  src/cuda/op/copy_analysis.cc
  src/cuda/target_utils.cc
  src/cuda/transform/lower_ptx_async_copy.cc
  src/cuda/transform/ptx_async_copy_injector.cc
)
list(APPEND TILE_LANG_SRCS ${TILE_LANG_CUDA_ALWAYS_SRCS})

if(NOT USE_CUDA)
  return()
endif()

message(STATUS "CUDA Backend is enabled")

find_package(CUDAToolkit REQUIRED)
if(CUDAToolkit_NVCC_EXECUTABLE)
  set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}" CACHE FILEPATH "CUDA compiler" FORCE)
elseif(WIN32)
  set(CMAKE_CUDA_COMPILER "${CUDAToolkit_BIN_DIR}/nvcc.exe" CACHE FILEPATH "CUDA compiler" FORCE)
else()
  set(CMAKE_CUDA_COMPILER "${CUDAToolkit_BIN_DIR}/nvcc" CACHE FILEPATH "CUDA compiler" FORCE)
endif()
add_compile_definitions("CUDA_MAJOR_VERSION=${CUDAToolkit_VERSION_MAJOR}")
# CUDA stubs derive runtime DLL/SONAME candidates from the same toolkit
# version parsed by find_package(CUDAToolkit).
set(TILELANG_CUDA_TOOLKIT_VERSION_DEFINITIONS
  "TILELANG_CUDA_TOOLKIT_VERSION_MAJOR=${CUDAToolkit_VERSION_MAJOR}"
  "TILELANG_CUDA_TOOLKIT_VERSION_MINOR=${CUDAToolkit_VERSION_MINOR}"
)

if(TILELANG_USE_CUDA_STUBS)
  # ============================================================================
  # CUDA Driver Stub Library (libstub_cuda.so / stub_cuda.dll)
  # ============================================================================
  # This library provides drop-in replacements for CUDA driver API functions.
  # Instead of linking directly against libcuda.so (which would fail on
  # CPU-only machines), we link against this stub which loads libcuda.so
  # lazily at runtime on first API call.
  #
  # The stub exports global C functions matching the CUDA driver API:
  #   - cuModuleLoadData, cuLaunchKernel, cuMemsetD32_v2, etc.
  # These can be called directly without any wrapper macros.
  # ============================================================================
  add_library(cuda_stub SHARED src/cuda/stubs/cuda.cc)
  target_include_directories(cuda_stub PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  # Export symbols with visibility="default" when building
  target_compile_definitions(cuda_stub PRIVATE TILELANG_CUDA_STUB_EXPORTS)
  if(WIN32)
    target_link_libraries(cuda_stub PRIVATE psapi)
  else()
    target_link_libraries(cuda_stub PRIVATE ${CMAKE_DL_LIBS})
  endif()
  set_target_properties(cuda_stub PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    # Keep stub filenames distinct from real CUDA libraries, so naive
    # substring-based library discovery does not confuse them with libcuda.
    OUTPUT_NAME "stub_cuda"
    WINDOWS_EXPORT_ALL_SYMBOLS ON
  )

  # ============================================================================
  # CUDA Runtime Stub Library (libstub_cudart.so / stub_cudart.dll)
  # ============================================================================
  # libcudart's SONAME includes its major version (e.g. libcudart.so.11.0 / .12 / .13).
  # Link against this stub instead of the real libcudart so a single wheel can
  # run in environments that provide different libcudart major versions.
  #
  # The stub exports a minimal set of CUDA Runtime API entrypoints used by
  # TileLang and lazily loads libcudart at runtime on first API call.
  # ============================================================================
  add_library(cudart_stub SHARED src/cuda/stubs/cudart.cc)
  target_include_directories(cudart_stub PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_definitions(cudart_stub PRIVATE TILELANG_CUDART_STUB_EXPORTS
                                                 ${TILELANG_CUDA_TOOLKIT_VERSION_DEFINITIONS})
  if(WIN32)
    target_link_libraries(cudart_stub PRIVATE psapi)
  else()
    target_link_libraries(cudart_stub PRIVATE ${CMAKE_DL_LIBS})
  endif()
  set_target_properties(cudart_stub PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    OUTPUT_NAME "stub_cudart"
    WINDOWS_EXPORT_ALL_SYMBOLS ON
  )
endif()

file(GLOB TILE_LANG_CUDA_ACTIVE_SRCS
  src/cuda/runtime.cc
  src/cuda/runtime_module.cc
  src/cuda/codegen/ptx.cc
  src/cuda/codegen/codegen_cuda.cc
  src/cuda/codegen/codegen_py.cc
  src/cuda/codegen/codegen_cutedsl.cc
  src/cuda/codegen/rt_mod_cuda.cc
  src/cuda/codegen/rt_mod_cutedsl.cc
  src/cuda/op/*.cc
  src/cuda/transform/*.cc
  src/cuda/transform/auto_schedule/*.cc
)
list(REMOVE_ITEM TILE_LANG_CUDA_ACTIVE_SRCS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/op/builtin.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/op/copy_analysis.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/transform/ptx_async_copy_injector.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/transform/lower_ptx_async_copy.cc")
list(APPEND TILE_LANG_SRCS ${TILE_LANG_CUDA_ACTIVE_SRCS})

list(APPEND TILE_LANG_INCLUDES ${CUDAToolkit_INCLUDE_DIRS})

# Register runtime libraries (stubs or real CUDA driver/runtime) for linking
if(TILELANG_USE_CUDA_STUBS)
  list(APPEND TILELANG_ACTIVE_BACKEND_STUB_LINK cuda_stub cudart_stub)
  list(APPEND TILELANG_ACTIVE_BACKEND_STUB_TARGETS cuda_stub cudart_stub)
else()
  list(APPEND TILELANG_ACTIVE_BACKEND_STUB_LINK CUDA::cuda_driver CUDA::cudart)
endif()

# Register additional RPATH for CUDA toolkit lib directory
if(UNIX)
  set(TILELANG_ACTIVE_BACKEND_RPATH_EXTRA ":\$ORIGIN/../../nvidia/cu${CUDAToolkit_VERSION_MAJOR}/lib")
endif()
