/*!
 * \file op/tl_ops.h
 * \brief Lightweight declarations for TileLang RegionStmt ops, core custom ops
 *        (tl.cast, tl.isfinite), and logical dtype tag helpers.
 */
#ifndef TILELANG_OP_TL_OPS_H_
#define TILELANG_OP_TL_OPS_H_

#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

// ---------------------------------------------------------------------------
// Logical dtype tag helpers (tfloat32 & float4_e2m1_unpacked)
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
TL_DLL const Op& pipeline_exec_scope();
TL_DLL const Op& kernel_name();
TL_DLL const Op& code_block();
TL_DLL const Op& lexical_alloc_scope();
}  // namespace region_op

/*! \brief TileLang annotated cast op (rounding/saturation/rbits/tfloat32). */
TL_DLL const Op& tl_cast_op();

/*! \brief TileLang isfinite op. */
TL_DLL const Op& tl_isfinite_op();

}  // namespace tl
}  // namespace tvm

#endif  // TILELANG_OP_TL_OPS_H_
