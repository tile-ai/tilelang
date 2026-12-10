/*!
 * \file ascend/runtime/ascend_module.h
 * \brief Runnable tvm_ffi runtime module interface for Ascend device ELFs.
 */
#ifndef TILELANG_ASCEND_RUNTIME_ASCEND_MODULE_H_
#define TILELANG_ASCEND_RUNTIME_ASCEND_MODULE_H_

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

}  // namespace tl

namespace ascend {

/*!
 * \brief Construct a runnable Ascend Module backed by libascendcl / libstub_ascendcl.
 */
TL_DLL ffi::Module AscendModuleCreate(
    ffi::Bytes code, ffi::String fmt,
    std::vector<tl::TLKernelMeta> kernels,
    ffi::Map<ffi::String, ffi::String> source);

}  // namespace ascend
}  // namespace tvm

#endif  // TILELANG_ASCEND_RUNTIME_ASCEND_MODULE_H_
