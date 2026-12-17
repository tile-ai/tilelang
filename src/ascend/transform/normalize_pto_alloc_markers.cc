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
 * \brief NormalizePTOAllocMarkers turns frontend VMI allocation-kind metadata
 * into scoped RegionStmt carriers; ImportPTOAllocMarkers attaches the kind to
 * the final alloc_tensor Bind after block lowering.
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

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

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
/*! \brief Context label used by marker import diagnostics. */
constexpr const char *kImportContext = "ImportPTOAllocMarkers";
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

/*! \brief Wrap a body in deterministic nested allocation-kind carriers. */
Stmt InsertCarriers(Stmt body,
                    const std::vector<std::pair<Var, String>> &carriers) {
  // The first allocation in allocation order is the outermost marker.
  for (auto it = carriers.rbegin(); it != carriers.rend(); ++it) {
    body = vmi::MakeAllocKindCarrier(it->first, it->second, std::move(body));
  }
  return body;
}

// Validate carriers that exist before normalization. Collection proves that
// each carrier names an active allocation, but identity alone does not prove
// placement: a carrier at the root or in another SIMD_VF must not be accepted
// in place of the marker for the actual owner. An existing carrier is a
// representation of the marker only when it sits inside the enclosing scope
// that owns the allocation's Bind(alloc_tensor) and inside SIMD_VF.
class ExistingCarrierPlacementValidator : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  ExistingCarrierPlacementValidator(const vmi::AllocMarkers &markers,
                                    const char *context)
      : markers_(markers), context_(context) {}

  void Validate(const Stmt &stmt) {
    if (markers_.carrier_datas.empty()) {
      return;
    }
    auto collector = ffi::make_object<OwnerCollector>(
        markers_.carrier_datas, &owner_scopes_, &scope_nodes_);
    collector->Collect(stmt);
    Visit(stmt);
  }

private:
  class OwnerCollector : public StmtExprVisitor {
  public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;

    OwnerCollector(
        const std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
            &carrier_datas,
        std::unordered_map<const VarObj *, std::vector<const StmtObj *>>
            *owner_scopes,
        std::unordered_set<const StmtObj *> *scope_nodes)
        : carrier_datas_(carrier_datas), owner_scopes_(owner_scopes),
          scope_nodes_(scope_nodes) {}

    void Collect(const Stmt &stmt) {
      scope_stack_.push_back(stmt.get());
      Visit(stmt);
      scope_stack_.pop_back();
    }

    Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
      bool pushed = false;
      if (!vmi::IsAllocKindCarrier(op)) {
        scope_stack_.push_back(op);
        pushed = true;
      }
      auto res = StmtExprVisitor::Visit_(op);
      if (pushed) {
        scope_stack_.pop_back();
      }
      return res;
    }

    Optional<VisitInterrupt> Visit_(const ForObj *op) final {
      scope_stack_.push_back(op);
      auto res = StmtExprVisitor::Visit_(op);
      scope_stack_.pop_back();
      return res;
    }

    Optional<VisitInterrupt> Visit_(const IfObj *op) final {
      scope_stack_.push_back(op);
      auto res = StmtExprVisitor::Visit_(op);
      scope_stack_.pop_back();
      return res;
    }

    Optional<VisitInterrupt> Visit_(const BindObj *op) final {
      if (auto tv = AsAllocTensorBind(GetRef<Stmt>(op))) {
        if (carrier_datas_.count(tv.value()) != 0 && !scope_stack_.empty()) {
          const StmtObj *owner = scope_stack_.back();
          (*owner_scopes_)[tv.value().get()].push_back(owner);
          scope_nodes_->insert(owner);
        }
      }
      return std::nullopt;
    }

  private:
    const std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
        &carrier_datas_;
    std::unordered_map<const VarObj *, std::vector<const StmtObj *>>
        *owner_scopes_;
    std::unordered_set<const StmtObj *> *scope_nodes_;
    std::vector<const StmtObj *> scope_stack_;
  };

  void PushScopeIfTracked(const StmtObj *node, bool *pushed) {
    if (scope_nodes_.count(node) != 0) {
      active_scopes_.push_back(node);
      *pushed = true;
    } else {
      *pushed = false;
    }
  }

  Optional<VisitInterrupt> Visit_(const SeqStmtObj *op) final {
    bool scope_pushed = false;
    PushScopeIfTracked(op, &scope_pushed);
    auto res = StmtExprVisitor::Visit_(op);
    if (scope_pushed) {
      active_scopes_.pop_back();
    }
    return res;
  }

  Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    bool scope_pushed = false;
    PushScopeIfTracked(op, &scope_pushed);
    auto res = StmtExprVisitor::Visit_(op);
    if (scope_pushed) {
      active_scopes_.pop_back();
    }
    return res;
  }

  Optional<VisitInterrupt> Visit_(const IfObj *op) final {
    bool scope_pushed = false;
    PushScopeIfTracked(op, &scope_pushed);
    auto res = StmtExprVisitor::Visit_(op);
    if (scope_pushed) {
      active_scopes_.pop_back();
    }
    return res;
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (auto tv = AsAllocTensorBind(GetRef<Stmt>(op))) {
      seen_allocs_.insert(tv.value().get());
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    bool scope_pushed = false;
    PushScopeIfTracked(op, &scope_pushed);
    if (vmi::IsAllocKindCarrier(op)) {
      ffi::String kind;
      Var data = vmi::DecodeAllocKindCarrier(op, &kind, context_);
      ValidateCarrier(data);
    }
    bool vf_pushed = IsSimdVfRegionOrScope(op);
    if (vf_pushed) {
      ++vf_depth_;
    }
    auto res = StmtExprVisitor::Visit_(op);
    if (vf_pushed) {
      --vf_depth_;
    }
    if (scope_pushed) {
      active_scopes_.pop_back();
    }
    return res;
  }

  void ValidateCarrier(const Var &data) {
    auto owners = owner_scopes_.find(data.get());
    if (owners != owner_scopes_.end()) {
      const bool inside_owner = std::any_of(
          owners->second.begin(), owners->second.end(),
          [this](const StmtObj *region) {
            return std::find(active_scopes_.begin(), active_scopes_.end(),
                             region) != active_scopes_.end();
          });
      ICHECK(inside_owner)
          << context_ << " found an existing `" << tl::attr::kVmiAllocKind
          << "` carrier for data Var `" << data->name
          << "` outside the owning marker region of its allocation; a "
             "misplaced carrier must not suppress the correct marker";
    }
    ICHECK(vf_depth_ > 0)
        << context_ << " found an existing `" << tl::attr::kVmiAllocKind
        << "` carrier for data Var `" << data->name << "` outside a `"
        << kSimdVfBlock
        << "` block; VMI allocation markers must stay inside T.SimdVF()";
    ICHECK(seen_allocs_.count(data.get()) != 0)
        << context_ << " found an existing `" << tl::attr::kVmiAllocKind
        << "` carrier for data Var `" << data->name
        << "` before its alloc_tensor Bind (ill-formed forward reference)";
  }

  const vmi::AllocMarkers &markers_;
  const char *context_;
  std::unordered_map<const VarObj *, std::vector<const StmtObj *>>
      owner_scopes_;
  std::unordered_set<const StmtObj *> scope_nodes_;
  std::unordered_set<const VarObj *> seen_allocs_;
  std::vector<const StmtObj *> active_scopes_;
  int vf_depth_{0};
};

// Consume frontend RegionStmt maps and emit scoped RegionStmt carriers inside
// the scope that owns each marked alloc_tensor Bind. The kind table is keyed
// by TensorVar identity, so no name, shape, or allocation-order heuristic can
// redirect a marker. Allocations, TensorVars, and statement order stay
// unchanged, and carriers exist only inside a SIMD_VF region; an allocation
// owned outside one is rejected instead of being relocated or inferred.
class AllocMarkerCarrierEmitter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit AllocMarkerCarrierEmitter(const vmi::AllocMarkers &markers)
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

    if (!region->attrs.defined() || vmi::IsAllocKindCarrier(region.get()) ||
        !region->attrs->dict.count(tl::attr::kVmiAllocKind)) {
      return region.get() == op ? UnchangedOr<Stmt>(ffi::Unchanged())
                                : UnchangedOr<Stmt>(std::move(region));
    }

    // Consumed and residual entries both disappear with the region map;
    // no allocation is revived for a residual entry.
    DictAttrs new_attrs = region->attrs;
    new_attrs.CopyOnWrite()->dict.erase(tl::attr::kVmiAllocKind);
    return RegionStmt(region->op, region->args, region->body_params,
                      std::move(new_attrs), region->body, region->result_vars,
                      region->loc);
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    Array<Stmt> mutated_children;
    mutated_children.reserve(op->seq.size());
    bool children_changed = false;
    for (const Stmt &child : op->seq) {
      auto res = Mutate(child, InplaceMode::kDisallow);
      if (!res.UnchangedOrSameAs(child)) {
        children_changed = true;
      }
      mutated_children.push_back(std::move(res).ValueOrUnchanged(child));
    }

    std::vector<std::pair<Var, String>> carriers;
    std::unordered_set<const VarObj *> emitted;
    ssize_t last_carrier_bind_idx = -1;

    for (size_t i = 0; i < mutated_children.size(); ++i) {
      const CallObj *alloc_call = nullptr;
      auto tv_opt = AsAllocTensorBind(mutated_children[i], &alloc_call);
      if (!tv_opt.has_value()) {
        continue;
      }
      const TensorVar &tv = tv_opt.value();
      auto kind = markers_.kinds.find(tv);
      if (kind == markers_.kinds.end()) {
        continue;
      }
      ICHECK(inside_vf_)
          << kNormalizeContext << " `" << tl::attr::kVmiAllocKind
          << "` marks allocation `" << tv->name
          << "` that is not owned inside a `" << kSimdVfBlock
          << "` block; VMI allocations must be created inside T.SimdVF()";
      if (markers_.carrier_datas.count(tv) != 0 ||
          markers_.annotation_datas.count(tv) != 0) {
        continue;
      }
      if (emitted.insert(tv.get()).second) {
        carriers.emplace_back(tv, kind->second);
        last_carrier_bind_idx = static_cast<ssize_t>(i);
      }
    }

    if (carriers.empty()) {
      if (!children_changed) {
        return ffi::Unchanged();
      }
      return SeqStmt(std::move(mutated_children), op->loc);
    }

    // Place the carriers immediately after the Bind(alloc_tensor) statements
    // inside this owning SeqStmt so every carrier's args[0] TensorVar is
    // already defined in scope while keeping carriers inside the owning
    // SIMD_VF / tl.simdvf_scope / nested block in allocation order.
    Array<Stmt> new_seq;
    for (ssize_t i = 0; i <= last_carrier_bind_idx; ++i) {
      new_seq.push_back(mutated_children[static_cast<size_t>(i)]);
    }
    Array<Stmt> suffix_stmts;
    for (size_t i = static_cast<size_t>(last_carrier_bind_idx + 1);
         i < mutated_children.size(); ++i) {
      suffix_stmts.push_back(mutated_children[i]);
    }
    Stmt suffix = suffix_stmts.empty()
                      ? Stmt(Evaluate(IntImm::Int32(0), op->loc))
                      : (suffix_stmts.size() == 1U
                             ? suffix_stmts[0]
                             : Stmt(SeqStmt(std::move(suffix_stmts), op->loc)));
    new_seq.push_back(InsertCarriers(std::move(suffix), carriers));
    return SeqStmt(std::move(new_seq), op->loc);
  }

private:
  const vmi::AllocMarkers &markers_;
  bool inside_vf_{false};
};

// Remove the temporary carriers and attach each kind to the Bind(alloc_tensor)
// whose TensorVar identity matches. The collection/validation pass has already
// proved every carrier names an active allocation and that no two
// representations disagree, so this pass only performs the identity match.
class AllocMarkerImporter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit AllocMarkerImporter(const vmi::AllocKindMap &kinds)
      : kinds_(kinds) {}

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (!vmi::IsAllocKindCarrier(op)) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    ffi::String kind;
    vmi::DecodeAllocKindCarrier(op, &kind, kImportContext);
    return Mutate(op->body, InplaceMode::kDisallow).ValueOrUnchanged(op->body);
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    Array<Stmt> seq;
    bool changed = false;
    for (const Stmt &child : op->seq) {
      auto res = Mutate(child, InplaceMode::kDisallow);
      if (!res.UnchangedOrSameAs(child)) {
        changed = true;
      }
      Stmt mutated = std::move(res).ValueOrUnchanged(child);
      FlattenSeqAppend(mutated, &seq);
    }
    if (!changed && seq.size() == op->seq.size()) {
      return ffi::Unchanged();
    }
    return SeqStmt(std::move(seq), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode inplace_mode) final {
    auto base_res = StmtExprMutator::Mutate_(op, inplace_mode);
    Bind bind = base_res.IsUnchanged()
                    ? GetRef<Bind>(op)
                    : std::move(base_res).ValueUnchecked().as_or_throw<Bind>();
    const CallObj *call = nullptr;
    auto tv = AsAllocTensorBind(bind, &call);
    if (!tv.has_value() || call == nullptr) {
      return bind.get() == op ? UnchangedOr<Stmt>(ffi::Unchanged())
                              : UnchangedOr<Stmt>(std::move(bind));
    }
    auto kind = kinds_.find(tv.value());
    if (kind == kinds_.end()) {
      return bind.get() == op ? UnchangedOr<Stmt>(ffi::Unchanged())
                              : UnchangedOr<Stmt>(std::move(bind));
    }
    Map<String, Any> annos = GetCallAnnotations(call);
    auto existing = vmi::FindAllocKind(annos, kImportContext);
    if (existing.has_value()) {
      ICHECK(existing.value() == kind->second)
          << kImportContext << " found conflicting `" << tl::attr::kVmiAllocKind
          << "` values for one allocation: `" << existing.value() << "` vs `"
          << kind->second << "`";
      return bind.get() == op ? UnchangedOr<Stmt>(ffi::Unchanged())
                              : UnchangedOr<Stmt>(std::move(bind));
    }
    annos.Set(tl::attr::kVmiAllocKind, kind->second);
    Call updated_call(call->ty, call->op, call->args,
                      DictAttrs(std::move(annos)), call->ty_args, call->loc);
    return Bind(bind->var, std::move(updated_call), bind->loc);
  }

private:
  const vmi::AllocKindMap &kinds_;
};

Stmt NormalizePTOAllocMarkers(const Stmt &stmt) {
  vmi::AllocMarkers markers;
  vmi::CollectAllocMarkers(stmt, &markers, kNormalizeContext);
  // Validate the placement of carriers that already exist before treating
  // them as existing markers. This runs after collection so an orphan carrier
  // still gets the more specific identity diagnostic.
  auto validator = ffi::make_object<ExistingCarrierPlacementValidator>(
      markers, kNormalizeContext);
  validator->Validate(stmt);
  // `markers.kinds` holds only TensorVars with an active allocation, so an
  // all-residual input reaches the emitter with an empty table on purpose:
  // its stale block maps still have to be removed. A function without any
  // marker is returned unchanged by the mutator.
  auto emitter = ffi::make_object<AllocMarkerCarrierEmitter>(markers);
  return emitter->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
}

Stmt ImportPTOAllocMarkers(const Stmt &stmt) {
  vmi::AllocMarkers markers;
  vmi::CollectAllocMarkers(stmt, &markers, kImportContext);
  if (markers.carrier_datas.empty()) {
    // Nothing was emitted for this function; leave final annotations and all
    // unrelated IR untouched.
    return stmt;
  }
  auto importer = ffi::make_object<AllocMarkerImporter>(markers.kinds);
  return importer->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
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

Pass ImportPTOAllocMarkers() {
  auto pass_func = [](tirx::Function func, IRModule, PassContext) {
    if (func->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
      return func;
    }
    if (!HasPtoTarget(func)) {
      return func;
    }
    Stmt body = tl::ImportPTOAllocMarkers(func->body);
    if (body.same_as(func->body)) {
      return func;
    }
    auto *node = func.CopyOnWrite();
    node->body = SeqStmt(std::move(body));
    return func;
  };
  return CreateFunctionPass(pass_func, 0, "tl.ImportPTOAllocMarkers");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.NormalizePTOAllocMarkers",
                        NormalizePTOAllocMarkers);
  refl::GlobalDef().def("tl.transform.ImportPTOAllocMarkers",
                        ImportPTOAllocMarkers);
}

} // namespace transform

} // namespace tl
} // namespace tvm
