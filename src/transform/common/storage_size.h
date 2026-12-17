#ifndef TVM_TL_TRANSFORM_COMMON_STORAGE_SIZE_H_
#define TVM_TL_TRANSFORM_COMMON_STORAGE_SIZE_H_

#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/type.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/type.h>

#include <cstdint>

#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

/*! \brief Return whether a dtype uses packed four-bit buffer storage. */
inline bool IsPacked4BitStorage(const PrimType &dtype) {
  return dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn) ||
         (dtype.bits() == 4 && (IsIntType(dtype) || IsUIntType(dtype)));
}

/*! \brief Return whether a dtype is scalar packed FP4 (e2m1fn). */
inline bool IsPackedScalarFp4(const PrimType &dtype) {
  return dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn) &&
         dtype.IsScalar();
}

/*! \brief Return the physical storage bytes for a constant element count. */
inline int64_t GetBufferStorageSizeBytes(int64_t num_elements,
                                         const PrimType &dtype) {
  if (IsPacked4BitStorage(dtype)) {
    int64_t total_bits =
        num_elements * static_cast<int64_t>(dtype.bits()) * dtype.lanes();
    return (total_bits + 7) / 8;
  }
  int64_t elem_bytes = (static_cast<int64_t>(dtype.bits()) + 7) / 8;
  return num_elements * elem_bytes * dtype.lanes();
}

/*! \brief Return the physical storage bytes for a symbolic element count. */
inline PrimExpr GetBufferStorageSizeBytes(const PrimExpr &num_elements,
                                          const PrimType &dtype) {
  PrimType index_dtype = num_elements.ty();
  if (IsPacked4BitStorage(dtype)) {
    int64_t storage_bits = static_cast<int64_t>(dtype.bits()) * dtype.lanes();
    PrimExpr total_bits = num_elements * MakeConst(index_dtype, storage_bits);
    return tvm::ceildiv(total_bits, MakeConst(index_dtype, 8));
  }
  int64_t elem_bytes = (static_cast<int64_t>(dtype.bits()) + 7) / 8;
  int64_t storage_bytes = elem_bytes * dtype.lanes();
  return num_elements * MakeConst(index_dtype, storage_bytes);
}

/*!
 * \brief Return the physical storage bytes required by a compact tensor type.
 *
 * Byte-aligned element sizing rounds each scalar lane up to one byte.  Packed
 * FP4 and four-bit integer buffers are exceptions because their buffer ABI
 * stores two logical scalar values per byte.
 */
inline PrimExpr GetBufferStorageSizeBytes(const tirx::TensorType &tensor_ty) {
  PrimType index_dtype = PrimType::Int(32);
  if (!tensor_ty->shape.empty()) {
    index_dtype = tensor_ty->shape[0].ty();
  }
  if (!IsIntType(index_dtype) && !IsUIntType(index_dtype)) {
    index_dtype = PrimType::Int(32);
  }

  PrimExpr num_elements = MakeConst(index_dtype, 1);
  for (const PrimExpr &extent : tensor_ty->shape) {
    PrimExpr typed_extent = extent;
    if (typed_extent.ty() != index_dtype) {
      typed_extent = prim::cast(typed_extent, index_dtype);
    }
    num_elements = num_elements * typed_extent;
  }
  return GetBufferStorageSizeBytes(num_elements, tensor_ty->dtype);
}

/*! \brief Return the physical storage bytes required by a compact tensor. */
inline PrimExpr GetBufferStorageSizeBytes(const tirx::TensorVar &buffer) {
  return GetBufferStorageSizeBytes(buffer.ty());
}

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_COMMON_STORAGE_SIZE_H_
