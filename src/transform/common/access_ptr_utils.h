/*!
 * \file access_ptr_utils.h
 * \brief Shared utilities for tl.access_ptr lowering helpers.
 */
#ifndef TVM_TL_TRANSFORM_COMMON_ACCESS_PTR_UTILS_H_
#define TVM_TL_TRANSFORM_COMMON_ACCESS_PTR_UTILS_H_

#include <tvm/ir/expr.h>
#include <tvm/tirx/expr.h>

#include <utility>

#include "support/check.h"

namespace tvm {
namespace tl {

namespace detail {

template <typename VisitExprFn>
tvm::TensorLoad VisitAccessPtrBase(const tvm::Expr &expr,
                                   VisitExprFn &&visit_expr) {
  const auto *base_load_node = expr.as<tvm::TensorLoadObj>();
  ICHECK(base_load_node) << "tl.access_ptr base must be TensorLoad, but got "
                         << expr;
  tvm::TensorLoad base_load =
      tvm::ffi::GetRef<tvm::TensorLoad>(base_load_node);

  tvm::ffi::Array<tvm::PrimExpr> indices;
  indices.reserve(base_load->indices.size());
  bool changed = false;
  for (const tvm::PrimExpr &index : base_load->indices) {
    tvm::PrimExpr new_index = visit_expr(index);
    changed = changed || !new_index.same_as(index);
    indices.push_back(std::move(new_index));
  }

  if (!changed) {
    return base_load;
  }
  return tvm::TensorLoad(base_load->source, std::move(indices), base_load->loc);
}

} // namespace detail

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_COMMON_ACCESS_PTR_UTILS_H_
