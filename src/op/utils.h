/*!
 * \file tl/op/utils.h
 * \brief Common utilities for TL ops.
 */

#ifndef TVM_TL_OP_UTILS_H_
#define TVM_TL_OP_UTILS_H_

#include "./operator.h"
#include "cuda/stubs/cuda.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "support/tl_export.h"

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/runtime/base.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>

namespace tvm {
namespace tl {

using namespace tirx;

/*! \brief Whether a constant has an all-zero bit pattern, excluding -0.0. */
TL_DLL bool IsZeroBitPattern(const PrimExpr &expr);

// Maps TVM PrimType (plus optional logical dtype tag) to CUDA's
// CUtensorMapDataType enum value.
TL_DLL int to_CUtensorMapDataType(
    PrimType dtype, const ffi::Optional<ffi::String> &dtype_tag = std::nullopt);

// Reverses an array (used for row-major/column-major layout conversion).
template <typename T> ffi::Array<T> ReverseArray(ffi::Array<T> array) {
  return ffi::Array<T>{array.rbegin(), array.rend()};
}

// Check if an Expr is a buffer-like (TensorRegion/TensorLoad/tl.region)
// expression.
TL_DLL bool IsBufferLikeExpr(const Expr &expr);

// Normalize an argument (TensorRegion/TensorLoad/tl.region)
// to TensorRegion so ops can uniformly consume regions.
TL_DLL TensorRegion NormalizeToBufferRegion(const Expr &arg);

// Normalize an argument to TensorRegion together with an access mask.
// If the argument is a tl.region(...) bridge, preserve its encoded mask;
// otherwise fall back to the provided default mask.
TL_DLL AccessRegion NormalizeToAccessRegion(
    const Expr &arg, int default_access_mask = kAccessReadWrite);

// Build a full TensorRegion covering every axis [0, extent) of `tensor`.
inline TensorRegion FullTensorRegion(const tirx::TensorVar &tensor,
                                     Location loc = UnknownLoc()) {
  ffi::Array<Range> ranges;
  ranges.reserve(tensor.shape().size());
  for (const PrimExpr &ext : tensor.shape()) {
    ranges.push_back(Range::FromMinExtent(MakeZero(ext.ty(), loc), ext, loc));
  }
  return TensorRegion(tensor, std::move(ranges), TensorRegionType(), loc);
}

// Build a Bind(tensor, alloc_tensor(ty)) statement replacing legacy
// AllocBuffer.
inline Stmt MakeAllocTensorStmt(const tirx::TensorVar &tensor,
                                ffi::Map<ffi::String, ffi::Any> annos = {},
                                Location loc = UnknownLoc()) {
  TensorType tensor_ty = tensor.ty();
  Call alloc_call(tensor_ty, tirx::alloc_tensor_op(), {},
                  DictAttrs(std::move(annos)), {tensor_ty}, loc);
  return Bind(tensor, std::move(alloc_call), loc);
}

// Build a Form 1 tl.access_ptr(TensorLoad, extent, rw_mask) from a
// TensorRegion.
// - If `require_2d` is true, checks tensor ndim >= 2.
// - For 1D regions (when allowed), extent=region[0]->extent.
// - For ndim >= 2, extent is product of the last two extents.
TL_DLL Expr MakeAccessPtrFromRegion(const TensorRegion &region, int rw_mask,
                                    bool require_2d = false);

// Build a Form 1 tl.access_ptr(TensorLoad, 1, rw_mask) from a TensorLoad.
TL_DLL Expr MakeAccessPtrFromBufferLoad(const TensorLoad &load, int rw_mask);

// Substitute variables using a Map<Var, PrimExpr> with datatype legalization.
inline PrimExpr SubstituteMap(const PrimExpr &expr,
                              const ffi::Map<Var, PrimExpr> &vmap) {
  return tirx::SubstituteWithDataTypeLegalization(
      expr, [&](const Var &v) -> ffi::Optional<PrimExpr> {
        if (auto it = vmap.find(v); it != vmap.end()) {
          return (*it).second;
        }
        return std::nullopt;
      });
}

inline Stmt SubstituteMap(const Stmt &stmt,
                          const ffi::Map<Var, PrimExpr> &vmap) {
  return tirx::SubstituteWithDataTypeLegalization(
      stmt, [&](const Var &v) -> ffi::Optional<PrimExpr> {
        if (auto it = vmap.find(v); it != vmap.end()) {
          return (*it).second;
        }
        return std::nullopt;
      });
}

// Test whether any Var use in `expr` satisfies `pred(const VarObj*)`.
template <typename FPred> bool UsesVar(const Expr &expr, FPred &&pred) {
  bool found = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      expr,
      [&](const VarObj *var,
          TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
        if (kind == kTVMFFIDefRegionKindNone) {
          if (pred(var)) {
            found = true;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Skip();
        }
        return ffi::WalkResult::Advance();
      });
  return found;
}

// Unwrap a single-statement SeqStmt containing a For loop.
inline ffi::Optional<For> UnwrapSingleFor(const SeqStmt &body) {
  if (body->size() == 1) {
    return body[0].as<For>();
  }
  return std::nullopt;
}

inline bool IsFragmentBuffer(const tirx::TensorVar &buffer) {
  return buffer.defined() && buffer.scope().name() == "local.fragment";
}

inline bool IsFragmentBuffer(const ffi::Optional<tirx::TensorVar> &buffer) {
  return buffer.has_value() && IsFragmentBuffer(buffer.value());
}

// Expand a lower-rank layout by prepending the leading dimensions of `buffer`
// so that the resulting layout input shape matches `buffer.shape()`.
inline Layout ExpandLayoutToMatchBuffer(const Layout &layout,
                                        const tirx::TensorVar &buffer) {
  if (!layout.defined() || !buffer.defined()) {
    return layout;
  }
  const size_t buffer_ndim = buffer.shape().size();
  const size_t layout_ndim = layout->InputDim();
  if (buffer_ndim <= layout_ndim) {
    return layout;
  }

  ffi::Array<PrimExpr> leading_shape;
  leading_shape.reserve(buffer_ndim - layout_ndim);
  for (size_t i = 0; i < buffer_ndim - layout_ndim; ++i) {
    leading_shape.push_back(buffer.shape()[i]);
  }
  return layout->Expand(leading_shape);
}

inline bool IsSharedBuffer(const tirx::TensorVar &buffer,
                           bool allow_dynamic = true) {
  if (!buffer.defined()) {
    return false;
  }
  ffi::String scope = buffer.scope().name();
  if (allow_dynamic) {
    return scope == "shared" || scope == "shared.dyn";
  }
  return scope == "shared";
}

inline bool IsSharedBuffer(const ffi::Optional<tirx::TensorVar> &buffer,
                           bool allow_dynamic = true) {
  return buffer.has_value() && IsSharedBuffer(buffer.value(), allow_dynamic);
}

inline bool IsTmemBuffer(const tirx::TensorVar &buffer) {
  return buffer.defined() && buffer.scope().name() == "shared.tmem";
}

inline bool IsGlobalBuffer(const tirx::TensorVar &buffer) {
  return buffer.defined() && buffer.scope().name() == "global";
}

inline bool IsValidCPAsyncTransferBytes(int bytes) {
  return bytes == 4 || bytes == 8 || bytes == 16;
}

inline bool IsLocalBuffer(const tirx::TensorVar &buffer,
                          bool allow_var = false) {
  if (!buffer.defined()) {
    return false;
  }
  ffi::String scope = buffer.scope().name();
  if (allow_var) {
    return scope == "local" || scope == "local.var";
  }
  return scope == "local";
}

inline bool IsLocalVarBuffer(const tirx::TensorVar &buffer) {
  return buffer.defined() && buffer.scope().name() == "local.var";
}

// True when global packed FP4 is copied into f8f6f4/mxf8f6f4 unpacked FP4 SMEM.
inline bool IsFP4PackedToUnpackedStorageCopy(
    PrimType global_dtype, PrimType shared_dtype,
    const ffi::Optional<ffi::String> &shared_tag = std::nullopt) {
  (void)shared_dtype;
  return global_dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn) &&
         IsFloat4E2M1UnpackedTag(shared_tag);
}

inline bool IsValidTMALoadDtypePair(
    PrimType global_dtype, PrimType shared_dtype,
    const ffi::Optional<ffi::String> &global_tag = std::nullopt,
    const ffi::Optional<ffi::String> &shared_tag = std::nullopt) {
  if (IsFloat4E2M1UnpackedTag(global_tag) ||
      IsFloat4E2M1UnpackedTag(shared_tag)) {
    if (IsFloat4E2M1UnpackedTag(global_tag)) {
      return false;
    }
    return IsFP4PackedToUnpackedStorageCopy(global_dtype, shared_dtype,
                                            shared_tag);
  }
  return global_dtype == shared_dtype;
}

inline bool IsValidTMAStoreDtypePair(
    PrimType global_dtype, PrimType shared_dtype,
    const ffi::Optional<ffi::String> &global_tag = std::nullopt,
    const ffi::Optional<ffi::String> &shared_tag = std::nullopt) {
  return global_dtype == shared_dtype && !IsFloat4E2M1UnpackedTag(global_tag) &&
         !IsFloat4E2M1UnpackedTag(shared_tag);
}

inline bool IsValidTMADtypePair(
    bool is_load, PrimType global_dtype, PrimType shared_dtype,
    const ffi::Optional<ffi::String> &global_tag = std::nullopt,
    const ffi::Optional<ffi::String> &shared_tag = std::nullopt) {
  if (is_load) {
    return IsValidTMALoadDtypePair(global_dtype, shared_dtype, global_tag,
                                   shared_tag);
  }
  return IsValidTMAStoreDtypePair(global_dtype, shared_dtype, global_tag,
                                  shared_tag);
}

// Valid dtype pairs for TMA global->shared copies.
inline bool IsValidTMACopyDtypePair(
    PrimType global_dtype, PrimType shared_dtype,
    const ffi::Optional<ffi::String> &global_tag = std::nullopt,
    const ffi::Optional<ffi::String> &shared_tag = std::nullopt) {
  return IsValidTMALoadDtypePair(global_dtype, shared_dtype, global_tag,
                                 shared_tag);
}

// True only for the supported TMA load transition from packed global FP4 to
// unpacked shared FP4. The reverse store direction is not a valid TMA path.
inline bool IsFP4UnpackLoad(const tirx::TensorVar &src,
                            const tirx::TensorVar &dst,
                            const ffi::Map<Var, ffi::String> &dtype_tags = {}) {
  return IsGlobalBuffer(src) && IsSharedBuffer(dst) &&
         IsFP4PackedToUnpackedStorageCopy(src.dtype(), dst.dtype(),
                                          GetTensorDtypeTag(dtype_tags, dst));
}

inline bool IsFP4UnpackLoad(const tirx::TensorVar &src,
                            const tirx::TensorVar &dst,
                            const ffi::Optional<ffi::String> &dst_tag) {
  return IsGlobalBuffer(src) && IsSharedBuffer(dst) &&
         IsFP4PackedToUnpackedStorageCopy(src.dtype(), dst.dtype(), dst_tag);
}

} // namespace tl
} // namespace tvm

#endif // TVM_TL_OP_UTILS_H_
