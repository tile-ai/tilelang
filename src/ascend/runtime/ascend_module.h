/*!
 * \file ascend/runtime/ascend_module.h
 * \brief Runnable tvm_ffi runtime module interface for Ascend device ELFs.
 */
#ifndef TILELANG_ASCEND_RUNTIME_ASCEND_MODULE_H_
#define TILELANG_ASCEND_RUNTIME_ASCEND_MODULE_H_

#include <tvm/ffi/container/map.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/string.h>

#include <vector>

#include "backend/common/runtime/kernel_meta.h"
#include "support/tl_export.h"

namespace tvm {
namespace ascend {

/*!
 * \brief Construct a runnable Ascend Module backed by libascendcl /
 * libstub_ascendcl.
 */
TL_DLL ffi::Module
AscendModuleCreate(ffi::Bytes code, ffi::String fmt,
                   std::vector<tl::TLKernelMeta> kernels,
                   ffi::Map<ffi::String, ffi::String> source);

} // namespace ascend
} // namespace tvm

#endif // TILELANG_ASCEND_RUNTIME_ASCEND_MODULE_H_
