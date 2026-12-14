/*!
 * \file rocm/runtime_module.h
 * \brief Self-hosted ROCm runtime module for TileLang.
 *
 * Uses TileLang's libstub_hip lazy loader (or direct libamdhip64 when
 * TILELANG_USE_HIP_STUBS=OFF) without depending on private tvm-tirx runtime
 * headers.
 */
#ifndef TILELANG_ROCM_RUNTIME_MODULE_H_
#define TILELANG_ROCM_RUNTIME_MODULE_H_

#include <tvm/ffi/container/map.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/string.h>

#include <vector>

#include "backend/common/runtime/kernel_meta.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {

/*!
 * \brief Construct a runnable ROCm Module backed by libstub_hip (or direct
 *        libamdhip64 when stubs are disabled).
 */
TL_DLL ffi::Module CreateTLROCmModule(ffi::Bytes code, ffi::String fmt,
                                      std::vector<TLKernelMeta> kernels,
                                      ffi::Map<ffi::String, ffi::String> source);

}  // namespace tl
}  // namespace tvm

#endif  // TILELANG_ROCM_RUNTIME_MODULE_H_
