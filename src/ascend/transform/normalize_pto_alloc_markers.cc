/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to you under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file normalize_pto_alloc_markers.cc
 * \brief NormalizePTOAllocMarkers validates explicit VMI register allocation
 * markers on `tirx.alloc_tensor` DictAttrs (and normalizes any legacy
 * region-level `tl.vmi.alloc_kind` maps onto the owning `alloc_tensor` Call).
 */

#include <tvm/ffi/cast.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <utility>

#include "ascend/target_utils.h"
#include "ascend/transform/attr.h"
#include "ascend/transform/vf_regions.h"
#include "ascend/transform/vmi_alloc.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

/*! \brief Context label used by marker normalization diagnostics. */
constexpr const char *kNormalizeContext = "NormalizePTOAllocMarkers";
/*! \brief Ascend VF scope attribute emitted by the frontend SIMD_VF frame. */
constexpr const char *kSimdVfScope = "tl.simdvf_scope";
/*! \brief Code-block name of the Ascend vector-function region. */
constexpr const char *kSimdVfBlock = "SIMD_VF";

/*! \brief Whether the target attribute selects the PTO pipeline. */
bool HasPtoTarget(const tirx::Function &func) {
  auto target = func->GetAttr<Target>(tvm::attr::kTarget);
  return target.has_value() && TargetIsPTO(target.value());
}

bool IsSimdVfScopeRegion(const RegionStmtObj *op) {
  return op != nullptr && op->op.same_as(tl::region_op::code_block()) &&
         op->attrs.defined() && op->attrs->dict.count(kSimdVfScope);
}

bool IsSimdVfRegionOrScope(const RegionStmtObj *op) {
  return ascend::IsSimdVFRegion(op) || IsSimdVfScopeRegion(op);
}

Optional<TensorVar> AsAllocTensorBind(const Stmt &stmt,
                                      const CallObj **out_call = nullptr) {
  const auto *bind = stmt.as<BindObj>();
  if (bind == nullptr) {
    return std::nullopt;
  }
  const auto *call = bind->value.as<CallObj>();
  if (call == nullptr || !call->op.same_as(tirx::alloc_tensor_op())) {
    return std::nullopt;
  }
  auto tv = bind->var.as<TensorVar>();
  if (!tv.has_value()) {
    return std::nullopt;
  }
  if (out_call != nullptr) {
    *out_call = call;
  }
  return tv;
}

// Validate that every marked VMI allocation lives inside a SIMD_VF region,
// attach any legacy region-level `tl.vmi.alloc_kind` entries directly onto the
// owning `tirx.alloc_tensor` Call's DictAttrs, and strip consumed/residual
// region-level maps.
class AllocMarkerNormalizer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit AllocMarkerNormalizer(const vmi::AllocMarkers &markers)
      : markers_(markers) {}

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    const bool block_inside_vf = inside_vf_ || IsSimdVfRegionOrScope(op);
    bool previous_inside_vf = inside_vf_;
    inside_vf_ = block_inside_vf;
    auto base_res = StmtExprMutator::Mutate_(op, inplace_mode);
    inside_vf_ = previous_inside_vf;

    RegionStmt region =
        base_res.IsUnchanged()
            ? GetRef<RegionStmt>(op)
            : std::move(base_res).ValueUnchecked().as_or_throw<RegionStmt>();

    if (!region->attrs.defined() ||
        !region->attrs->dict.count(tl::attr::kVmiAllocKind)) {
      return region.get() == op ? UnchangedOr<Stmt>(ffi::Unchanged())
                                : UnchangedOr<Stmt>(std::move(region));
    }

    DictAttrs new_attrs = region->attrs;
    new_attrs.CopyOnWrite()->dict.erase(tl::attr::kVmiAllocKind);
    return RegionStmt(region->op, region->args, region->body_params,
                      std::move(new_attrs), region->body, region->result_vars,
                      region->loc);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode inplace_mode) final {
    auto base_res = StmtExprMutator::Mutate_(op, inplace_mode);
    Bind bind = base_res.IsUnchanged()
                    ? GetRef<Bind>(op)
                    : std::move(base_res).ValueUnchecked().as_or_throw<Bind>();
    const CallObj *call = nullptr;
    auto tv_opt = AsAllocTensorBind(bind, &call);
    if (!tv_opt.has_value() || call == nullptr) {
      return bind.get() == op ? UnchangedOr<Stmt>(ffi::Unchanged())
                              : UnchangedOr<Stmt>(std::move(bind));
    }
    const TensorVar &tv = tv_opt.value();
    auto kind = markers_.kinds.find(tv);
    if (kind == markers_.kinds.end()) {
      return bind.get() == op ? UnchangedOr<Stmt>(ffi::Unchanged())
                              : UnchangedOr<Stmt>(std::move(bind));
    }
    ICHECK(inside_vf_)
        << kNormalizeContext << " `" << tl::attr::kVmiAllocKind
        << "` marks allocation `" << tv->name
        << "` that is not owned inside a `" << kSimdVfBlock
        << "` block; VMI allocations must be created inside T.SimdVF()";

    Map<String, Any> annos = GetCallAnnotations(call);
    auto existing = vmi::FindAllocKind(annos, kNormalizeContext);
    if (existing.has_value()) {
      ICHECK(existing.value() == kind->second)
          << kNormalizeContext << " found conflicting `"
          << tl::attr::kVmiAllocKind << "` values for one allocation: `"
          << existing.value() << "` vs `" << kind->second << "`";
      return bind.get() == op ? UnchangedOr<Stmt>(ffi::Unchanged())
                              : UnchangedOr<Stmt>(std::move(bind));
    }
    annos.Set(tl::attr::kVmiAllocKind, kind->second);
    Call updated_call(call->ty, call->op, call->args,
                      DictAttrs(std::move(annos)), call->ty_args, call->loc);
    return Bind(bind->var, std::move(updated_call), bind->loc);
  }

private:
  const vmi::AllocMarkers &markers_;
  bool inside_vf_{false};
};

Stmt NormalizePTOAllocMarkers(const Stmt &stmt) {
  vmi::AllocMarkers markers;
  vmi::CollectAllocMarkers(stmt, &markers, kNormalizeContext);
  auto normalizer = ffi::make_object<AllocMarkerNormalizer>(markers);
  return normalizer->Mutate(stmt, InplaceMode::kDisallow)
      .ValueOrUnchanged(stmt);
}

} // namespace

namespace transform {

using namespace tirx::transform;

Pass NormalizePTOAllocMarkers() {
  auto pass_func = [](tirx::Function func, IRModule, PassContext) {
    if (func->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
      return func;
    }
    if (!HasPtoTarget(func)) {
      return func;
    }
    Stmt body = tl::NormalizePTOAllocMarkers(func->body);
    if (body.same_as(func->body)) {
      return func;
    }
    auto *node = func.CopyOnWrite();
    node->body = SeqStmt(std::move(body));
    return func;
  };
  return CreateFunctionPass(pass_func, 0, "tl.NormalizePTOAllocMarkers");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.NormalizePTOAllocMarkers",
                        NormalizePTOAllocMarkers);
}

} // namespace transform

} // namespace tl
} // namespace tvm
