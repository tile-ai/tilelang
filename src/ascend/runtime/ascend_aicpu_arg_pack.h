/*!
 * \file ascend/runtime/ascend_aicpu_arg_pack.h
 * \brief AI CPU parameter layout following the existing Ascend ACL conventions.
 */
#ifndef TVM_TL_ASCEND_RUNTIME_ASCEND_AICPU_ARG_PACK_H_
#define TVM_TL_ASCEND_RUNTIME_ASCEND_AICPU_ARG_PACK_H_

#include <cstddef>
#include <string>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/dtype.h>
#include <vector>

namespace tvm {
namespace ascend {

enum class AicpuArgKind {
  kBool,
  kInt32,
  kInt64,
  kUInt32,
  kUInt64,
  kFloat32,
  kHandle,
};

struct AicpuArgLayout {
  AicpuArgKind kind;
  size_t offset;
};

struct AicpuArgPackPlan {
  std::vector<AicpuArgLayout> args;
  size_t buffer_size{0};
};

/*!
 * \brief Plan offsets with Ascend's minimum-four-byte parameter and eight-byte
 * buffer alignment. AI CPU additionally requires a nonempty parameter buffer.
 * Scalar arguments are bool, int32/64, uint32/64 or float32; addresses use
 * opaque handles.
 */
AicpuArgPackPlan MakeAicpuArgPackPlan(const ffi::Array<DLDataType> &arg_types,
                                      const std::string &function_name);

} // namespace ascend
} // namespace tvm

#endif // TVM_TL_ASCEND_RUNTIME_ASCEND_AICPU_ARG_PACK_H_
