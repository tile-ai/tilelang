/*!
 * \file tl/metal/op/builtin.h
 * \brief Accessors for Metal matrix ops provided by apache/tvm-tirx.
 */

#ifndef TVM_TL_METAL_OP_BUILTIN_H_
#define TVM_TL_METAL_OP_BUILTIN_H_

#include <tvm/backend/metal/op/cooperative_tensor.h>
#include <tvm/ir/op.h>

namespace tvm {
namespace tl {

inline const Op &make_filled_simdgroup_matrix() {
  static const Op op = Op::Get("tirx.metal.make_filled_simdgroup_matrix");
  return op;
}
inline const Op &simdgroup_load() {
  static const Op op = Op::Get("tirx.metal.simdgroup_load");
  return op;
}
inline const Op &simdgroup_store() {
  static const Op op = Op::Get("tirx.metal.simdgroup_store");
  return op;
}
inline const Op &simdgroup_multiply_accumulate() {
  static const Op op = Op::Get("tirx.metal.simdgroup_multiply_accumulate");
  return op;
}

inline const Op &cooperative_tensor_fill() {
  return ::tvm::backend::metal::cooperative_tensor_fill_op();
}
inline const Op &cooperative_tensor_load() {
  return ::tvm::backend::metal::cooperative_tensor_load_op();
}
inline const Op &cooperative_tensor_store() {
  return ::tvm::backend::metal::cooperative_tensor_store_op();
}
inline const Op &cooperative_tensor_multiply_accumulate() {
  return ::tvm::backend::metal::cooperative_tensor_multiply_accumulate_op();
}

} // namespace tl
} // namespace tvm

#endif // TVM_TL_METAL_OP_BUILTIN_H_
