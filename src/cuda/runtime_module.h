/*!
 * \file cuda/runtime_module.h
 * \brief Self-hosted stubbed CUDA runtime module for TileLang (Option B).
 *
 * Uses TileLang's libstub_cuda / libstub_cudart lazy loaders instead of
 * depending on private tvm-tirx runtime headers or a single CUDA major version.
 */
#ifndef TILELANG_CUDA_RUNTIME_MODULE_H_
#define TILELANG_CUDA_RUNTIME_MODULE_H_

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/string.h>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

/*! \brief Per-kernel launch metadata serialized inside TileLang CUDA modules. */
struct TLKernelMeta {
  ffi::String name;
  ffi::Array<DLDataType> arg_types;
  ffi::Array<ffi::String> launch_param_tags;
  ffi::Array<ffi::String> arg_extra_tags;
};

/*!
 * \brief Construct a runnable CUDA Module backed by libstub_cuda/libstub_cudart.
 */
TL_DLL ffi::Module CreateTLCUDAModule(ffi::Bytes code, ffi::String fmt,
                                      std::vector<TLKernelMeta> kernels,
                                      ffi::Map<ffi::String, ffi::String> source);

}  // namespace tl
}  // namespace tvm

#endif  // TILELANG_CUDA_RUNTIME_MODULE_H_
