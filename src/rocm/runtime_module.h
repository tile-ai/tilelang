/*!
 * \file rocm/runtime_module.h
 * \brief Self-hosted stubbed ROCm runtime module for TileLang (Option B).
 *
 * Uses TileLang's libstub_hip lazy loader instead of depending on private
 * tvm-tirx runtime headers or a build-time libamdhip64.so.
 */
#ifndef TILELANG_ROCM_RUNTIME_MODULE_H_
#define TILELANG_ROCM_RUNTIME_MODULE_H_

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/string.h>

#include <vector>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

#ifndef TILELANG_TL_KERNEL_META_DEFINED
#define TILELANG_TL_KERNEL_META_DEFINED
/*! \brief Per-kernel launch metadata serialized inside TileLang device modules. */
struct TLKernelMeta {
  ffi::String name;
  ffi::Array<DLDataType> arg_types;
  ffi::Array<ffi::String> launch_param_tags;
  ffi::Array<ffi::String> arg_extra_tags;
};
#endif  // TILELANG_TL_KERNEL_META_DEFINED

/*!
 * \brief Construct a runnable ROCm Module backed by libstub_hip.
 */
TL_DLL ffi::Module CreateTLROCmModule(ffi::Bytes code, ffi::String fmt,
                                      std::vector<TLKernelMeta> kernels,
                                      ffi::Map<ffi::String, ffi::String> source);

}  // namespace tl
}  // namespace tvm

#endif  // TILELANG_ROCM_RUNTIME_MODULE_H_
