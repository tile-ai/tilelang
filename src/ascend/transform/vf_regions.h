/*!
 * \file tl/ascend/transform/vf_regions.h
 * \brief VF region helpers shared by the Ascend lowering passes.
 *
 * SIMT_VF and SIMD_VF are opaque code_block RegionStmt regions that survive to
 * codegen. AscendLayoutInference / AscendLowerTileOp visit their bodies without
 * generic block bookkeeping, and SIMT_VF additionally carries its own lane
 * scope: nested tile operators lower and infer against the region's
 * threadIdx.x lanes instead of the enclosing kernel's launch threads.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_VF_REGIONS_H_
#define TVM_TL_ASCEND_TRANSFORM_VF_REGIONS_H_

#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/type.h>

#include <optional>
#include <string>
#include <utility>

#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {
namespace ascend {

/*! \brief Region-local execution scope; while one is active, tile operators
 *  use the innermost region's thread var and bounds instead of the kernel's.
 */
struct RegionThreadScope {
  PrimVar thread_var{ffi::UnsafeInit{}};
  Range thread_bounds{ffi::UnsafeInit{}};
};

inline ffi::Optional<ffi::String>
GetCodeBlockName(const RegionStmtObj *op) {
  if (op == nullptr || !op->op.same_as(tl::region_op::code_block()) ||
      !op->attrs.defined()) {
    return std::nullopt;
  }
  if (auto val = op->attrs->dict.Get(tl::kBlockNameAttr)) {
    return val.value().try_cast<ffi::String>();
  }
  return std::nullopt;
}

inline bool IsVFRegionName(const ffi::String &name) {
  return name == "SIMD_VF" || name == "SIMT_VF";
}

inline bool IsVFRegion(const std::string &name_hint) {
  return name_hint == "SIMT_VF" || name_hint == "SIMD_VF";
}

inline bool IsVFRegion(const RegionStmtObj *op) {
  auto name = GetCodeBlockName(op);
  return name.has_value() && IsVFRegionName(name.value());
}

inline bool IsSimdVFRegion(const RegionStmtObj *op) {
  auto name = GetCodeBlockName(op);
  return name.has_value() && name.value() == "SIMD_VF";
}

inline bool IsSimtVFRegion(const RegionStmtObj *op) {
  auto name = GetCodeBlockName(op);
  return name.has_value() && name.value() == "SIMT_VF";
}

inline bool IsVFScopeMarker(const RegionStmtObj *op) {
  if (op == nullptr || !op->op.same_as(tl::region_op::code_block()) ||
      !op->attrs.defined()) {
    return false;
  }
  return op->attrs->dict.count("tl.simdvf_scope") ||
         op->attrs->dict.count("tl.simtvf_scope");
}

/*! \brief The region-local scope of a VF block: SIMT_VF returns its lane
 *  scope, SIMD_VF (scalar CCE code) keeps the enclosing scope.
 *
 *  The synthetic PrimVar is replaced by the real bound PrimVar when the
 *  visiting pass reaches the region's leading threadIdx.x launch_thread region.
 */
inline std::optional<std::pair<PrimVar, Range>>
VFRegionScope(const RegionStmtObj *op) {
  using namespace tirx;
  if (!IsSimtVFRegion(op)) {
    return std::nullopt;
  }
  ICHECK(op->body.defined() && !op->body->seq.empty())
      << "SIMT_VF block body must start with launch_thread RegionStmt";
  const auto *launch = op->body->seq[0].as<RegionStmtObj>();
  ICHECK(launch != nullptr && launch->op.same_as(tirx::launch_thread_op()))
      << "SIMT_VF block body must start with launch_thread RegionStmt";
  ICHECK_GE(launch->args.size(), 2U)
      << "SIMT_VF launch_thread RegionStmt must carry thread tag and extent";
  const auto *tag = launch->args[0].as<StringImmObj>();
  ICHECK(tag != nullptr && tag->value == "threadIdx.x")
      << "SIMT_VF block body must bind threadIdx.x first";
  PrimExpr threads = launch->args[1].as_or_throw<PrimExpr>();
  PrimType var_dtype = threads.ty();
  if (!launch->body_params.empty() &&
      launch->body_params[0]->ty.as<PrimTypeObj>() != nullptr) {
    var_dtype = launch->body_params[0]->ty.as_or_throw<PrimType>();
  }
  PrimVar active_thread_var("simtvf_tx", var_dtype);
  Range thread_bounds =
      Range::FromMinExtent(MakeZero(threads.ty()), threads);
  return std::make_pair(std::move(active_thread_var),
                        std::move(thread_bounds));
}

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_VF_REGIONS_H_
