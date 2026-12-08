/*!
 * \file support/tirx_compat.h
 * \brief Shared compatibility utilities, Scheme A dtype tag helpers,
 *        TileLang RegionStmt ops, MemoryScope registration, and DocTranslator
 *        metadata hooks for running TileLang on external apache/tvm-tirx.
 */
#ifndef TILELANG_SUPPORT_TIRX_COMPAT_H_
#define TILELANG_SUPPORT_TIRX_COMPAT_H_

#include <tvm/ffi/big_int.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/script/printer/doc_translator.h>
#include <tvm/script/printer/support.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/type.h>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>

#include "support/check.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {

// ---------------------------------------------------------------------------
// Arithmetic & string helpers (internalized from removed private TVM headers)
// ---------------------------------------------------------------------------

/*! \brief GCD returning non-negative result; ZeroAwareGCD(0, x) == |x|. */
TL_DLL int64_t ZeroAwareGCD(int64_t a, int64_t b);

/*! \brief Escape a string for C/C++ string literals. */
TL_DLL std::string StrEscape(const std::string& val);

// ---------------------------------------------------------------------------
// IntImm / BigInt helpers
// ---------------------------------------------------------------------------

inline int64_t IntImmVal(const IntImmObj* op) {
  ICHECK(op != nullptr);
  return static_cast<int64_t>(op->value);
}

inline int64_t IntImmVal(const IntImm& imm) { return static_cast<int64_t>(imm->value); }

inline std::optional<int64_t> AsConstInt(const PrimExpr& expr) {
  if (const auto* imm = expr.as<IntImmObj>()) {
    if (ffi::detail::BigIntUnsafe::CheckInt64(imm->value)) {
      return ffi::detail::BigIntUnsafe::GetInt64(imm->value);
    }
  }
  return std::nullopt;
}

inline bool IsConstInt(const PrimExpr& expr, int64_t expected) {
  auto val = AsConstInt(expr);
  return val.has_value() && *val == expected;
}

// ---------------------------------------------------------------------------
// PrimType / DLDataType helpers (replacing removed tvm::DataType)
// ---------------------------------------------------------------------------

inline bool IsIntType(const PrimType& ty) {
  return ty.MatchesCode(DLDataTypeCode::kDLInt);
}

inline bool IsUIntType(const PrimType& ty) {
  return ty.MatchesCode(DLDataTypeCode::kDLUInt);
}

inline bool IsBoolType(const PrimType& ty) {
  return ty.MatchesCode(DLDataTypeCode::kDLBool);
}

inline bool IsFloatType(const PrimType& ty) {
  const auto code = static_cast<DLDataTypeCode>(ty->dtype.code);
  return code == DLDataTypeCode::kDLFloat || code == DLDataTypeCode::kDLBfloat ||
         code == DLDataTypeCode::kDLFloat8_e3m4 || code == DLDataTypeCode::kDLFloat8_e4m3 ||
         code == DLDataTypeCode::kDLFloat8_e4m3b11fnuz ||
         code == DLDataTypeCode::kDLFloat8_e4m3fn ||
         code == DLDataTypeCode::kDLFloat8_e4m3fnuz ||
         code == DLDataTypeCode::kDLFloat8_e5m2 ||
         code == DLDataTypeCode::kDLFloat8_e5m2fnuz ||
         code == DLDataTypeCode::kDLFloat8_e8m0fnu ||
         code == DLDataTypeCode::kDLFloat6_e2m3fn ||
         code == DLDataTypeCode::kDLFloat6_e3m2fn ||
         code == DLDataTypeCode::kDLFloat4_e2m1fn;
}

inline bool IsHandleType(const Type& ty) {
  return ty.as<PtrTypeObj>() != nullptr || ty.as<tirx::TensorMapTypeObj>() != nullptr;
}

inline PrimType WithLanes(const PrimType& ty, int lanes) {
  DLDataType dt = ty->dtype;
  dt.lanes = static_cast<uint16_t>(lanes);
  return PrimType(dt);
}

inline PrimType ElementOf(const PrimType& ty) { return WithLanes(ty, 1); }

inline PrimExpr MakeConst(const PrimType& ty, int64_t value, Location loc = UnknownLoc()) {
  if (ty.IsScalar()) {
    if (IsBoolType(ty)) {
      return IntImm(PrimType::Bool(), value != 0 ? 1 : 0, loc);
    }
    if (IsFloatType(ty)) {
      return FloatImm(ty, static_cast<double>(value), loc);
    }
    return IntImm(ty, value, loc);
  }
  return prim::Broadcast(MakeConst(ElementOf(ty), value, loc),
                         IntImm(PrimType::Int(32), ty.lanes(), loc), loc);
}

inline PrimExpr MakeZero(const PrimType& ty, Location loc = UnknownLoc()) {
  return MakeConst(ty, 0, loc);
}

inline PrimExpr MakeOne(const PrimType& ty, Location loc = UnknownLoc()) {
  return MakeConst(ty, 1, loc);
}

// ---------------------------------------------------------------------------
// Scheme A custom dtype tag helpers (tfloat32 & float4_e2m1_unpacked)
// ---------------------------------------------------------------------------

constexpr const char* kDtypeTagsAttr = "tl.dtype_tags";
constexpr const char* kTFloat32Tag = "tfloat32";
constexpr const char* kFloat4E2M1UnpackedTag = "float4_e2m1_unpacked";

inline ffi::Optional<ffi::String> GetTensorDtypeTag(
    const ffi::Map<Var, ffi::String>& dtype_tags, const Var& tensor) {
  if (auto it = dtype_tags.find(tensor); it != dtype_tags.end()) {
    return (*it).second;
  }
  return std::nullopt;
}

inline bool IsTFloat32Tag(const ffi::Optional<ffi::String>& tag) {
  return tag.has_value() && tag.value() == kTFloat32Tag;
}

inline bool IsFloat4E2M1UnpackedTag(const ffi::Optional<ffi::String>& tag) {
  return tag.has_value() && tag.value() == kFloat4E2M1UnpackedTag;
}

// ---------------------------------------------------------------------------
// TileLang RegionStmt ops & custom intrinsic ops
// ---------------------------------------------------------------------------

namespace region_op {
TL_DLL const Op& kernel_root();
TL_DLL const Op& grid_launch();
TL_DLL const Op& warp_specialize();
TL_DLL const Op& volatile_scope();
TL_DLL const Op& coproc_scope();
TL_DLL const Op& pipeline_exec_scope();
TL_DLL const Op& kernel_name();
TL_DLL const Op& code_block();
TL_DLL const Op& lexical_alloc_scope();
}  // namespace region_op

/*! \brief TileLang annotated cast op (replaces CastNode::annotations & T.cast(x, T.tfloat32)). */
TL_DLL const Op& tl_cast_op();

/*! \brief TileLang isfinite op (removed from tvm-tirx core builtins). */
TL_DLL const Op& tl_isfinite_op();

/*! \brief Register all TileLang custom MemoryScopes idempotently. */
TL_DLL void RegisterTileLangMemoryScopes();

/*! \brief Convenience helper to register kDocTranslate metadata printing for a tl.* Object. */
template <typename ObjType>
void RegisterMetadataDocTranslate() {
  namespace printer = tvm::script::printer;
  ffi::reflection::TypeAttrDef<ObjType>().attr(
      printer::type_attr::kDocTranslate.name,
      printer::FDocTranslate::FromNative<
          +[](printer::DocTranslatorObj* d, ffi::AnyView value,
              const ffi::Object*) -> ffi::Optional<printer::ExprDoc> {
            return printer::AddMetadata(d, ffi::Any(value));
          }>());
}

// ---------------------------------------------------------------------------
// Analysis & binder utilities internalized from legacy TVM
// ---------------------------------------------------------------------------

/*!
 * \brief Compute the lowest common ancestor (LCA) statement of all accesses
 *        to each TensorVar (and its data pointer) in \p func.
 *
 * Returns a map from VarObj* -> const StmtObj* (nullptr when accessed across
 * the entire function body root).
 */
TL_DLL std::unordered_map<const VarObj*, const StmtObj*> DetectTensorVarAccessLCA(
    const tirx::Function& func);

/*!
 * \brief Try to solve a single linear integer equation `lhs == rhs` for one
 *        unbound variable in \p target_vars (replacement for SolveLinearEquations
 *        in tvm_ffi_binder.cc).
 *
 * Returns (var, bound_expr) if a unique exact integer binding is found.
 */
TL_DLL std::optional<std::pair<Var, PrimExpr>> TryBindLinearIntExpr(
    const PrimExpr& lhs, const PrimExpr& rhs, const ffi::Array<Var>& target_vars,
    sym::AnalyzerObj* analyzer = nullptr);

/*!
 * \brief Minimal index datatype rewriter (replacement for removed
 *        tirx::IndexDataTypeRewriter). Rewrites integer expressions in
 *        indices/loop bounds to target_dtype when requested.
 */
class TL_DLL IndexDataTypeRewriter : public tirx::StmtExprMutatorWithConstraintContext {
 public:
  explicit IndexDataTypeRewriter(PrimType target_dtype = PrimType::Int(32))
      : target_dtype_(std::move(target_dtype)) {}

  using tirx::StmtExprMutatorWithConstraintContext::Mutate_;

  ffi::UnchangedOr<PrimExpr> Mutate_(const IntImmObj* op, ffi::InplaceMode mode) override;
  ffi::UnchangedOr<Stmt> Mutate_(const ForObj* op, ffi::InplaceMode mode) override;
  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj* op, ffi::InplaceMode mode) override;
  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj* op, ffi::InplaceMode mode) override;

 protected:
  PrimExpr RewriteIndexExpr(const PrimExpr& expr);
  PrimType target_dtype_;
  bool is_enabled_{false};
};

}  // namespace tl
}  // namespace tvm

#endif  // TILELANG_SUPPORT_TIRX_COMPAT_H_
