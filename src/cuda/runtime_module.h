/*!
 * \file cuda/runtime_module.h
 * \brief Self-hosted CUDA runtime module for TileLang.
 *
 * Uses TileLang's CUDA driver/runtime lazy loaders (or direct toolkit
 * libraries when TILELANG_USE_CUDA_STUBS=OFF) without depending on private
 * tvm-tirx runtime headers.
 */
#ifndef TILELANG_CUDA_RUNTIME_MODULE_H_
#define TILELANG_CUDA_RUNTIME_MODULE_H_

#include <tvm/ffi/container/map.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/string.h>

#include <vector>

#include "backend/common/runtime/kernel_meta.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {

/*!
 * \brief Construct a runnable CUDA Module backed by libstub_cuda/libstub_cudart
 *        (or direct CUDA driver/runtime libraries when stubs are disabled).
 */
TL_DLL ffi::Module CreateTLCUDAModule(ffi::Bytes code, ffi::String fmt,
                                      std::vector<TLKernelMeta> kernels,
                                      ffi::Map<ffi::String, ffi::String> source);

}  // namespace tl
}  // namespace tvm

#endif  // TILELANG_CUDA_RUNTIME_MODULE_H_
