/*!
 * \file backend/common/codegen/codegen_utils.h
 * \brief Shared utility functions for TileLang code generators and runtime
 * module builders.
 */

#ifndef TVM_TARGET_CODEGEN_UTILS_H_
#define TVM_TARGET_CODEGEN_UTILS_H_

#include <tvm/ffi/any.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/type.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>

#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"
#include "support/tl_export.h"

namespace tvm {
namespace codegen {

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
inline bool IsFloat8(const PrimType &t) { return tl::IsFloat8Type(t); }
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
  return tl::TryExtractIntAny(val);
}

inline bool IsHandleTaggedVar(const ffi::Map<Var, ffi::String> &dtype_tags,
                              const VarObj *var) {
  if (var == nullptr) {
    return false;
  }
  auto tag = tl::GetTensorDtypeTag(dtype_tags, ffi::GetRef<Var>(var));
  return tag.has_value() && tag.value() == tl::kHandleTag;
}

inline Expr
UnwrapHandleCarrierReinterpret(const ffi::Map<Var, ffi::String> &dtype_tags,
                               const Expr &expr) {
  if (const auto *call = expr.as<CallObj>();
      call != nullptr && call->op.same_as(tirx::reinterpret_op()) &&
      call->args.size() == 1U) {
    if (const auto *prim = call->ty.as<PrimTypeObj>();
        prim != nullptr && ffi::GetRef<PrimType>(prim) == PrimType::UInt(64)) {
      const Expr &src = call->args[0];
      if (src->ty.as<PtrTypeObj>() != nullptr) {
        return src;
      }
      if (const auto *load = src.as<TensorLoadObj>()) {
        if (IsHandleTaggedVar(dtype_tags, load->source.as<VarObj>())) {
          return src;
        }
      }
    }
  }
  return expr;
}

/*! \brief Validate and return the transfer byte width (4, 8, or 16) for a
 * cp.async call. */
TL_DLL int GetTileLangCPAsyncTransferBytes(const CallObj *op);

/*! \brief Parsed threadblock_swizzle_pattern annotation (device_func,
 * panel_size). */
struct ThreadblockSwizzlePattern {
  std::string func_name;
  int panel_size{0};
};

/*! \brief Extract (device_func, panel_size) from a threadblock_swizzle_pattern
 * annotation. */
TL_DLL ThreadblockSwizzlePattern
ExtractThreadblockSwizzlePattern(const ffi::Any &val);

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
