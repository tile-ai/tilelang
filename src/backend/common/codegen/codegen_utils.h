/*!
 * \file backend/common/codegen/codegen_utils.h
 * \brief Shared utility functions for TileLang code generators and runtime
 * module builders.
 */

#ifndef TVM_TARGET_CODEGEN_UTILS_H_
#define TVM_TARGET_CODEGEN_UTILS_H_

#include <tvm/ffi/any.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>

#include "support/tl_export.h"

namespace tvm {
namespace codegen {

/*!
 * \brief Check if the outermost parentheses match.
 */
TL_DLL bool CheckOutermostParenthesesMatch(const std::string &s);

/*!
 * \brief Remove outermost parentheses if they match.
 */
TL_DLL std::string RemoveOutermostParentheses(const std::string &s);

/*!
 * \brief Format a floating point value as a C++ hexfloat literal.
 *
 * MSVC's std::hexfloat keeps trailing zero nybbles where libstdc++ emits the
 * shorter form. Normalize the spelling to the libstdc++/Linux style while
 * preserving the value represented by std::hexfloat.
 */
TL_DLL std::string FlexibleHexFormat(double value);

/*!
 * \brief Escape special characters in a string for C/Python string literals.
 */
TL_DLL std::string StrEscape(const std::string &val);

// ---------------------------------------------------------------------------
// PrimType dtype predicates shared across target code generators
// ---------------------------------------------------------------------------

inline bool IsFloat(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat);
}
inline bool IsFloat16(const PrimType &t) {
  return t.MatchesElementType(DLDataTypeCode::kDLFloat, 16);
}
inline bool IsBFloat16(const PrimType &t) {
  return t.MatchesElementType(DLDataTypeCode::kDLBfloat, 16);
}
inline bool IsFloat8E3M4(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e3m4);
}
inline bool IsFloat8E4M3(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3);
}
inline bool IsFloat8E4M3B11FNUZ(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3b11fnuz);
}
inline bool IsFloat8E4M3FN(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3fn);
}
inline bool IsFloat8E4M3FNUZ(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3fnuz);
}
inline bool IsFloat8E5M2(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2);
}
inline bool IsFloat8E5M2FNUZ(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2fnuz);
}
inline bool IsFloat8E8M0FNU(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e8m0fnu);
}
inline bool IsFloat8(const PrimType &t) {
  return t.MatchesCode(
      DLDataTypeCode::kDLFloat8_e3m4, DLDataTypeCode::kDLFloat8_e4m3,
      DLDataTypeCode::kDLFloat8_e4m3b11fnuz, DLDataTypeCode::kDLFloat8_e4m3fn,
      DLDataTypeCode::kDLFloat8_e4m3fnuz, DLDataTypeCode::kDLFloat8_e5m2,
      DLDataTypeCode::kDLFloat8_e5m2fnuz, DLDataTypeCode::kDLFloat8_e8m0fnu);
}
inline bool IsFloat6E3M2FN(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat6_e3m2fn);
}
inline bool IsFloat6E2M3FN(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat6_e2m3fn);
}
inline bool IsFloat6(const PrimType &t) {
  return IsFloat6E3M2FN(t) || IsFloat6E2M3FN(t);
}
inline bool IsFloat4E2M1FN(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn);
}
inline bool IsInt(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLInt);
}
inline bool IsUInt(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLUInt);
}
inline bool IsBool(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLBool);
}
inline bool IsVectorBool(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLBool) && !t.IsScalar();
}
inline bool IsHandle(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLOpaqueHandle) && !t.IsVoid();
}

// ---------------------------------------------------------------------------
// Immediate, annotation, scope, and launch metadata extraction helpers
// ---------------------------------------------------------------------------

inline int64_t GetIntImmArg(const Expr &e) {
  auto v = e.as_or_throw<IntImm>()->value.as<int64_t>();
  TVM_FFI_ICHECK(v.has_value()) << "IntImm out of int64 range: " << e;
  return *v;
}

inline bool GetBoolImmArg(const Expr &e) { return GetIntImmArg(e) != 0; }

inline std::string GetStringImmArg(const Expr &e) {
  return static_cast<std::string>(e.as_or_throw<StringImm>()->value);
}

inline std::optional<int64_t> TryExtractIntAny(const ffi::Any &val) {
  if (const auto *imm = val.as<IntImmObj>()) {
    return imm->value.as<int64_t>();
  }
  if (auto v = val.try_cast<int64_t>()) {
    return *v;
  }
  if (auto b = val.try_cast<bool>()) {
    return *b ? 1 : 0;
  }
  return std::nullopt;
}

inline std::string GetTensorScopeName(
    const VarObj *var,
    const std::unordered_map<const VarObj *, runtime::MemoryScope>
        &alloc_storage_scope,
    const char *default_scope = "global") {
  if (auto it = alloc_storage_scope.find(var);
      it != alloc_storage_scope.end()) {
    return std::string(it->second.name());
  }
  if (const auto *tensor_ty = var->ty.as<tirx::TensorTypeObj>()) {
    return std::string(tensor_ty->scope.name());
  }
  if (const auto *ptr_ty = var->ty.as<PtrTypeObj>()) {
    return std::string(ptr_ty->scope.name());
  }
  return default_scope;
}

/*! \brief Extract the element PrimType from a pointer call (address_of /
 * access_ptr / ptr_byte_offset / tensor_data_ptr / reinterpret). */
TL_DLL std::optional<PrimType> GetAccessPtrElementType(const Expr &expr);

/*! \brief Validate and return the transfer byte width (4, 8, or 16) for a
 * cp.async call. */
TL_DLL int GetTileLangCPAsyncTransferBytes(const CallObj *op);

/*! \brief Thread-block launch bounds extracted from a lowered device Function.
 */
struct LaunchConfigInfo {
  PrimExpr threadIdx_x_ext = IntImm::Int32(1);
  PrimExpr threadIdx_y_ext = IntImm::Int32(1);
  PrimExpr threadIdx_z_ext = IntImm::Int32(1);
  int64_t min_blocks_per_sm = 1;
};

/*! \brief Extract threadIdx extents and optional min_blocks_per_sm from a
 * device Function. */
TL_DLL LaunchConfigInfo ExtractLaunchConfig(const tirx::Function &f);

/*! \brief Extract positive 3D cluster dimensions from a Function's cluster_dims
 * attribute. */
TL_DLL std::optional<std::tuple<int64_t, int64_t, int64_t>>
ExtractClusterDims(const tirx::Function &f);

/*! \brief Resolve a device function's global symbol (falling back to GlobalVar
 * name_hint). */
TL_DLL std::string GetDeviceGlobalSymbol(const GlobalVar &gvar,
                                         const tirx::Function &f);

/*!
 * \brief Fallback scan of launch_thread_op regions and shared.dyn allocations
 *        when kKernelLaunchParams was not attached by LowerDeviceKernelLaunch.
 */
TL_DLL void CollectFallbackLaunchTags(
    const Stmt &body, ffi::Array<ffi::String> *launch_param_tags,
    const char *dyn_smem_tag = "tirx.use_dyn_shared_memory");

} // namespace codegen
} // namespace tvm

#endif // TVM_TARGET_CODEGEN_UTILS_H_
