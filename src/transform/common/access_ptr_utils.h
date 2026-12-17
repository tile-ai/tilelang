/*!
 * \file access_ptr_utils.h
 * \brief Shared utilities for tl.access_ptr (Form 1 TensorLoad and Form 2
 *        native pointer/byte-offset) inspection, construction, and lowering.
 */
#ifndef TVM_TL_TRANSFORM_COMMON_ACCESS_PTR_UTILS_H_
#define TVM_TL_TRANSFORM_COMMON_ACCESS_PTR_UTILS_H_

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/memory.h>

#include <utility>

#include "op/builtin.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

/*! \brief Convert a logical element offset into a byte offset for \p dtype. */
inline tvm::PrimExpr ElemOffsetToByteOffset(const tvm::PrimExpr &elem_offset,
                                            const tvm::PrimType &dtype) {
  int bits = dtype.bits() * dtype.lanes();
  ICHECK_GT(bits, 0);
  if (bits % 8 == 0) {
    int bytes = bits / 8;
    if (bytes == 1) {
      return elem_offset;
    }
    return elem_offset * MakeConst(elem_offset.ty(), bytes);
  }
  ICHECK_EQ(8 % bits, 0) << "Sub-byte element width must divide 8, got "
                         << dtype;
  int elems_per_byte = 8 / bits;
  return tvm::floordiv(elem_offset,
                       MakeConst(elem_offset.ty(), elems_per_byte));
}

/*! \brief Convert a byte offset into a logical element offset for \p dtype. */
inline tvm::PrimExpr ByteOffsetToElemOffset(const tvm::PrimExpr &byte_offset,
                                            const tvm::PrimType &dtype) {
  int bits = dtype.bits() * dtype.lanes();
  ICHECK_GT(bits, 0);
  if (bits % 8 == 0) {
    int bytes = bits / 8;
    if (bytes == 1) {
      return byte_offset;
    }
    return tvm::floordiv(byte_offset, MakeConst(byte_offset.ty(), bytes));
  }
  ICHECK_EQ(8 % bits, 0) << "Sub-byte element width must divide 8, got "
                         << dtype;
  int elems_per_byte = 8 / bits;
  return byte_offset * MakeConst(byte_offset.ty(), elems_per_byte);
}

/*! \brief Extract the pointee PrimType from a PtrType if available. */
inline tvm::ffi::Optional<tvm::PrimType>
GetPtrElementPrimType(const tvm::Type &ty) {
  if (const auto *ptr = ty.as<tvm::PtrTypeObj>()) {
    return ptr->element_type.as<tvm::PrimType>();
  }
  return std::nullopt;
}

/*! \brief Add two integer offsets, widening to the wider integer type if
 * needed. */
inline tvm::PrimExpr AddByteOffsets(const tvm::PrimExpr &lhs,
                                    const tvm::PrimExpr &rhs) {
  if (IsConstInt(lhs, 0)) {
    return rhs;
  }
  if (IsConstInt(rhs, 0)) {
    return lhs;
  }
  tvm::PrimType lty = lhs.ty();
  tvm::PrimType rty = rhs.ty();
  if (lty == rty) {
    return lhs + rhs;
  }
  tvm::PrimType target_ty = lty.bits() >= rty.bits() ? lty : rty;
  tvm::PrimExpr a = lty == target_ty ? lhs : tvm::prim::cast(lhs, target_ty);
  tvm::PrimExpr b = rty == target_ty ? rhs : tvm::prim::cast(rhs, target_ty);
  return a + b;
}

/*!
 * \brief Build a folded tirx.ptr_byte_offset(base, byte_offset) with result
 *        type \p ret_ty.
 *
 * Automatically folds nested ptr_byte_offset chains and elides zero offsets
 * when the base already has type \p ret_ty.
 */
inline tvm::Expr MakePtrByteOffset(const tvm::Type &ret_ty,
                                   const tvm::Expr &base,
                                   const tvm::PrimExpr &byte_offset,
                                   tvm::Location loc = tvm::UnknownLoc()) {
  tvm::Expr root = base;
  tvm::PrimExpr total_off = byte_offset;
  while (const auto *inner = root.as<tvm::CallObj>()) {
    if ((inner->op.same_as(tvm::tirx::ptr_byte_offset_op()) ||
         inner->op.same_as(tvm::tirx::handle_add_byte_offset_op())) &&
        inner->args.size() == 2U) {
      total_off = AddByteOffsets(inner->args[1].as_or_throw<tvm::PrimExpr>(),
                                 total_off);
      root = inner->args[0];
      continue;
    }
    break;
  }
  if (IsConstInt(total_off, 0) &&
      tvm::ffi::StructuralEqual()(root->ty, ret_ty)) {
    return root;
  }
  return tvm::Call(ret_ty, tvm::tirx::ptr_byte_offset_op(),
                   {std::move(root), std::move(total_off)}, std::nullopt, {},
                   std::move(loc));
}

/*! \brief Result of unpacking a native pointer expression chain. */
struct UnpackedPointerExpr {
  tvm::ffi::Optional<tvm::Var> var;
  tvm::PrimExpr byte_offset{tvm::IntImm::Int64(0)};
  bool has_byte_offset{false};
};

/*!
 * \brief Unpack a Form 2 / native pointer expression (Var, tensor_data_ptr,
 *        ptr_byte_offset, handle_add_byte_offset, reinterpret) into its base
 *        Var and accumulated byte offset.
 */
inline UnpackedPointerExpr UnpackPointerExpr(const tvm::Expr &expr) {
  UnpackedPointerExpr out;
  tvm::Expr cur = expr;
  while (cur.defined()) {
    if (auto v = cur.as<tvm::Var>()) {
      out.var = v.value();
      return out;
    }
    const auto *call = cur.as<tvm::CallObj>();
    if (!call) {
      return out;
    }
    if (call->op.same_as(tvm::tirx::tensor_data_ptr_op()) &&
        call->args.size() == 1U) {
      out.var = call->args[0].as<tvm::Var>();
      return out;
    }
    if ((call->op.same_as(tvm::tirx::ptr_byte_offset_op()) ||
         call->op.same_as(tvm::tirx::handle_add_byte_offset_op())) &&
        call->args.size() == 2U) {
      tvm::PrimExpr off = call->args[1].as_or_throw<tvm::PrimExpr>();
      out.byte_offset =
          out.has_byte_offset ? AddByteOffsets(off, out.byte_offset) : off;
      out.has_byte_offset = true;
      cur = call->args[0];
      continue;
    }
    if (call->op.same_as(tvm::tirx::reinterpret_op()) &&
        call->args.size() == 1U) {
      cur = call->args[0];
      continue;
    }
    return out;
  }
  return out;
}

/*!
 * \brief Extract the underlying buffer/tensor Var from any pointer or access
 *        expression (Var, TensorLoad, tl.access_ptr, tirx.address_of,
 *        tirx.tensor_data_ptr, tirx.ptr_byte_offset,
 * tirx.handle_add_byte_offset, tirx.reinterpret).
 */
inline tvm::ffi::Optional<tvm::Var>
ExtractPointerRootVar(const tvm::Expr &expr, bool peel_decl_tensor = false) {
  tvm::Expr cur = expr;
  while (cur.defined()) {
    if (auto v = cur.as<tvm::Var>()) {
      return v.value();
    }
    if (const auto *load = cur.as<tvm::TensorLoadObj>()) {
      cur = load->source;
      continue;
    }
    if (const auto *call = cur.as<tvm::CallObj>()) {
      if ((call->op.same_as(tl::access_ptr()) ||
           call->op.same_as(tvm::tirx::address_of_op()) ||
           call->op.same_as(tvm::tirx::tensor_data_ptr_op()) ||
           call->op.same_as(tvm::tirx::ptr_byte_offset_op()) ||
           call->op.same_as(tvm::tirx::handle_add_byte_offset_op()) ||
           call->op.same_as(tvm::tirx::reinterpret_op()) ||
           (peel_decl_tensor &&
            call->op.same_as(tvm::tirx::decl_tensor_op()))) &&
          !call->args.empty()) {
        cur = call->args[0];
        continue;
      }
    }
    return std::nullopt;
  }
  return std::nullopt;
}

/*! \brief Build a Form 2 tl.access_ptr(ptr_byte_offset(tv.data(), byte_off),
 * extent, rw_mask). */
inline tvm::Expr
MakeAccessPtrFromByteOffset(const tvm::tirx::TensorVar &tensor,
                            const tvm::PrimExpr &byte_offset,
                            const tvm::PrimExpr &extent, int rw_mask,
                            tvm::ffi::Optional<tvm::Type> ret_ty = std::nullopt,
                            tvm::Location loc = tvm::UnknownLoc()) {
  tvm::Type ptr_ty = ret_ty.value_or(tensor.ty()->DataPtrType());
  tvm::Expr base = MakePtrByteOffset(ptr_ty, tensor.data(), byte_offset, loc);
  return tvm::Call(ptr_ty, tl::access_ptr(),
                   {std::move(base), extent, tvm::IntImm::Int32(rw_mask)},
                   std::nullopt, {}, std::move(loc));
}

/*!
 * \brief Build a tl.access_ptr from a TensorVar and 1D linear element offset.
 *
 * Uses Form 1 (TensorLoad) when tensor is 1D or offset is constant 0, and
 * Form 2 (ptr_byte_offset) for non-zero linear offsets on multi-dim tensors.
 */
inline tvm::Expr
MakeAccessPtrFromElemOffset(const tvm::tirx::TensorVar &tensor,
                            const tvm::PrimExpr &elem_offset,
                            const tvm::PrimExpr &extent, int rw_mask,
                            tvm::Location loc = tvm::UnknownLoc()) {
  tvm::Type ptr_ty = tensor.ty()->DataPtrType();
  const size_t ndim = tensor.shape().size();
  if (ndim == 1U) {
    tvm::TensorLoad load(tensor, {elem_offset}, loc);
    return tvm::Call(ptr_ty, tl::access_ptr(),
                     {std::move(load), extent, tvm::IntImm::Int32(rw_mask)},
                     std::nullopt, {}, std::move(loc));
  }
  if (ndim > 1U && IsConstInt(elem_offset, 0)) {
    tvm::ffi::Array<tvm::PrimExpr> zeros;
    zeros.reserve(ndim);
    for (size_t i = 0; i < ndim; ++i) {
      zeros.push_back(MakeZero(tensor.shape()[i].ty(), loc));
    }
    tvm::TensorLoad load(tensor, std::move(zeros), loc);
    return tvm::Call(ptr_ty, tl::access_ptr(),
                     {std::move(load), extent, tvm::IntImm::Int32(rw_mask)},
                     std::nullopt, {}, std::move(loc));
  }
  tvm::PrimExpr byte_off = ElemOffsetToByteOffset(elem_offset, tensor.dtype());
  return MakeAccessPtrFromByteOffset(tensor, std::move(byte_off), extent,
                                     rw_mask, std::move(ptr_ty),
                                     std::move(loc));
}

namespace detail {

template <typename VisitExprFn>
tvm::TensorLoad VisitAccessPtrBase(const tvm::Expr &expr,
                                   VisitExprFn &&visit_expr) {
  const auto *base_load_node = expr.as<tvm::TensorLoadObj>();
  ICHECK(base_load_node) << "tl.access_ptr base must be TensorLoad, but got "
                         << expr;
  tvm::TensorLoad base_load = tvm::ffi::GetRef<tvm::TensorLoad>(base_load_node);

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
