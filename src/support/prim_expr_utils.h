/*!
 * \file support/prim_expr_utils.h
 * \brief Lightweight PrimExpr, IntImm, PrimType, and SeqStmt utilities.
 */
#ifndef TILELANG_SUPPORT_PRIM_EXPR_UTILS_H_
#define TILELANG_SUPPORT_PRIM_EXPR_UTILS_H_

#include <tvm/ffi/big_int.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/tirx/type.h>

#include <cstdint>
#include <optional>
#include <utility>

#include "support/check.h"

namespace tvm {
namespace tl {

// ---------------------------------------------------------------------------
// IntImm / BigInt helpers
// ---------------------------------------------------------------------------

inline int64_t IntImmVal(const IntImmObj *op) {
  ICHECK(op != nullptr);
  auto val = op->value.as<int64_t>();
  ICHECK(val.has_value()) << "IntImm out of int64 range: " << op->value;
  return *val;
}

inline int64_t IntImmVal(const IntImm &imm) { return IntImmVal(imm.get()); }

inline std::optional<int64_t> AsConstInt(const PrimExpr &expr) {
  if (const auto *imm = expr.as<IntImmObj>()) {
    return imm->value.as<int64_t>();
  }
  return std::nullopt;
}

using prim::IsConstInt;
using prim::MakeConst;

// ---------------------------------------------------------------------------
// PrimType / Type predicates & constant constructors
// ---------------------------------------------------------------------------

inline bool IsIntType(const PrimType &ty) {
  return ty.MatchesCode(DLDataTypeCode::kDLInt);
}

inline bool IsUIntType(const PrimType &ty) {
  return ty.MatchesCode(DLDataTypeCode::kDLUInt);
}

inline bool IsBoolType(const PrimType &ty) {
  return ty.MatchesCode(DLDataTypeCode::kDLBool);
}

inline bool IsFloat8Type(const PrimType &ty) {
  return ty.MatchesCode(
      DLDataTypeCode::kDLFloat8_e3m4, DLDataTypeCode::kDLFloat8_e4m3,
      DLDataTypeCode::kDLFloat8_e4m3b11fnuz, DLDataTypeCode::kDLFloat8_e4m3fn,
      DLDataTypeCode::kDLFloat8_e4m3fnuz, DLDataTypeCode::kDLFloat8_e5m2,
      DLDataTypeCode::kDLFloat8_e5m2fnuz, DLDataTypeCode::kDLFloat8_e8m0fnu);
}

inline bool IsFloatType(const PrimType &ty) {
  return IsFloat8Type(ty) ||
         ty.MatchesCode(DLDataTypeCode::kDLFloat, DLDataTypeCode::kDLBfloat,
                        DLDataTypeCode::kDLFloat6_e2m3fn,
                        DLDataTypeCode::kDLFloat6_e3m2fn,
                        DLDataTypeCode::kDLFloat4_e2m1fn);
}

inline bool IsPrimVoidType(const Type &ty) {
  const auto *pt = ty.as<PrimTypeObj>();
  return pt != nullptr && ffi::GetRef<PrimType>(pt).IsVoid();
}

inline bool IsHandleType(const Type &ty) {
  return ty.as<PtrTypeObj>() != nullptr ||
         ty.as<tirx::TensorMapTypeObj>() != nullptr;
}

inline PrimType ElementOf(const PrimType &ty) { return ty.WithLanes(1); }

inline PrimExpr MakeZero(const PrimType &ty, Location loc = UnknownLoc()) {
  return prim::MakeConst(ty, 0, loc);
}

inline PrimExpr MakeOne(const PrimType &ty, Location loc = UnknownLoc()) {
  return prim::MakeConst(ty, 1, loc);
}

// ---------------------------------------------------------------------------
// SeqStmt helpers
// ---------------------------------------------------------------------------

inline SeqStmt AsSeqStmt(Stmt stmt) {
  if (auto seq = stmt.as<SeqStmt>()) {
    return seq.value();
  }
  Location loc = stmt->loc;
  return SeqStmt({std::move(stmt)}, loc);
}

inline void FlattenSeqAppend(const Stmt &stmt, ffi::Array<Stmt> *out) {
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const Stmt &s : seq->seq) {
      FlattenSeqAppend(s, out);
    }
  } else {
    out->push_back(stmt);
  }
}

} // namespace tl
} // namespace tvm

#endif // TILELANG_SUPPORT_PRIM_EXPR_UTILS_H_
