#ifndef TVM_TL_TRANSFORM_COMMON_MBARRIER_H_
#define TVM_TL_TRANSFORM_COMMON_MBARRIER_H_

#include <tvm/ffi/string.h>
#include <tvm/ir/expr.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/type.h>

#include <string>
#include <utility>

#include "op/builtin.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

using namespace tirx;

/*!
 * \brief Create an mbarrier tensor with shared.barrier storage scope.
 *
 * \param name The name of the tensor.
 * \param num_barriers The number of barriers in the tensor.
 * \return A TensorVar for mbarrier with shared.barrier scope.
 */
inline tirx::TensorVar CreateMBarrierBuffer(const ffi::String &name,
                                            int num_barriers) {
  RegisterTileLangMemoryScopes();
  tirx::TensorType tensor_ty({IntImm::Int32(num_barriers)}, PrimType::UInt(64),
                             runtime::MemoryScope::Get("shared.barrier"));
  return tirx::TensorVar(name, std::move(tensor_ty));
}

/*!
 * \brief Create a TensorLoad reference to a specific barrier slot.
 *
 * \param barrier_buf The shared.barrier scope tensor.
 * \param barrier_id  The index expression for the barrier slot.
 * \return A TensorLoad expression referencing the barrier.
 */
inline PrimExpr MakeBarrierRef(const tirx::TensorVar &barrier_buf,
                               PrimExpr barrier_id) {
  return TensorLoad(barrier_buf, {std::move(barrier_id)});
}

inline const std::string injected_mbarrier_name_ =
    "mbarrier"; // todo: avoid conflict with user-defined mbarriers

} // namespace tl
} // namespace tvm
#endif // TVM_TL_TRANSFORM_COMMON_MBARRIER_H_
