# Discover external apache-tvm-tirx and apache-tvm-ffi packages (Option B).
# Both packages expose CMake config modules via their Python config helpers.

if(NOT DEFINED tvm_ffi_DIR OR "${tvm_ffi_DIR}" STREQUAL "")
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m tvm_ffi.config --cmakedir
    OUTPUT_VARIABLE _tl_tvm_ffi_cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _tl_tvm_ffi_result
  )
  if(NOT _tl_tvm_ffi_result EQUAL 0 OR NOT EXISTS "${_tl_tvm_ffi_cmake_dir}")
    message(FATAL_ERROR
      "Failed to locate tvm_ffi CMake directory via `${Python_EXECUTABLE} -m tvm_ffi.config --cmakedir`. "
      "Ensure `apache-tvm-ffi>=0.1.16` is installed in the active Python environment.")
  endif()
  set(tvm_ffi_DIR "${_tl_tvm_ffi_cmake_dir}" CACHE PATH "Path to tvm_ffi CMake config")
endif()

find_package(tvm_ffi CONFIG REQUIRED)

if(NOT DEFINED tvm_tirx_DIR OR "${tvm_tirx_DIR}" STREQUAL "")
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m tvm_tirx.config --cmakedir
    OUTPUT_VARIABLE _tl_tvm_tirx_cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _tl_tvm_tirx_result
  )
  if(NOT _tl_tvm_tirx_result EQUAL 0 OR NOT EXISTS "${_tl_tvm_tirx_cmake_dir}")
    message(FATAL_ERROR
      "Failed to locate tvm_tirx CMake directory via `${Python_EXECUTABLE} -m tvm_tirx.config --cmakedir`. "
      "Ensure `apache-tvm-tirx` is installed in the active Python environment.")
  endif()
  set(tvm_tirx_DIR "${_tl_tvm_tirx_cmake_dir}" CACHE PATH "Path to tvm_tirx CMake config")
endif()

find_package(tvm_tirx CONFIG REQUIRED)

get_target_property(TVM_TIRX_COMPILER_LOCATION tvm_tirx_compiler::shared IMPORTED_LOCATION)
get_filename_component(TVM_TIRX_LIB_DIR "${TVM_TIRX_COMPILER_LOCATION}" DIRECTORY)

get_target_property(TVM_FFI_SHARED_LOCATION tvm_ffi::shared IMPORTED_LOCATION)
if(TVM_FFI_SHARED_LOCATION)
  get_filename_component(TVM_FFI_LIB_DIR "${TVM_FFI_SHARED_LOCATION}" DIRECTORY)
else()
  set(TVM_FFI_LIB_DIR "")
endif()

message(STATUS "Using external tvm_tirx ${tvm_tirx_VERSION}: include=${tvm_tirx_INCLUDE_DIR}, libdir=${TVM_TIRX_LIB_DIR}")
message(STATUS "Using external tvm_ffi: include=${tvm_ffi_INCLUDE_DIR}, libdir=${TVM_FFI_LIB_DIR}")
