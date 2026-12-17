/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements. See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership. The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License. You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied. See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file thread_storage_sync.cc
 */
#include <tvm/ffi/cast.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/container/variant.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/int_set.h>
#include <tvm/target/target.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/gpu.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include "transform/thread_storage_sync.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/access_ptr_utils.h"
#include "common/attr.h"
#include "common/constr_visitor.h"
#include "common/storage_size.h"
#include "common/thread_sync_types.h"
#include "cuda/op/builtin.h"
#include "op/builtin.h"
#include "op/tl_ops.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/memory_scope.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
using runtime::MemoryScope;

namespace {

struct ThreadAxis {
  Var var;
  Range dom;
  std::string thread_tag;
};

bool IsThreadIdxTag(std::string_view tag) {
  return tag == "threadIdx.x" || tag == "threadIdx.y" || tag == "threadIdx.z";
}

std::pair<PrimExpr, Optional<std::pair<PrimVar, Range>>>
ScalarizeVectorIndexWithRange(const PrimExpr &expr,
                              const std::string &var_name) {
  if (expr.ty().IsScalar()) {
    return {expr, std::nullopt};
  }
  Optional<std::pair<PrimVar, Range>> lane_binding;
  std::function<Optional<PrimExpr>(const PrimExpr &)> scalarize =
      [&](const PrimExpr &e) -> Optional<PrimExpr> {
    if (e.ty().IsScalar()) {
      return e;
    }
    if (const auto *ramp = e.as<prim::RampObj>()) {
      auto lanes_opt = tl::AsConstInt(ramp->lanes);
      if (!lanes_opt.has_value() || *lanes_opt <= 0) {
        return std::nullopt;
      }
      PrimType idx_dtype = ramp->base.ty();
      if (!lane_binding.has_value()) {
        PrimVar v(var_name, idx_dtype);
        Range r = Range::FromMinExtent(MakeZero(idx_dtype),
                                       MakeConst(idx_dtype, *lanes_opt));
        lane_binding = std::make_pair(v, r);
      }
      PrimVar lane_var = lane_binding.value().first;
      PrimExpr idx_expr = (lane_var.ty() == idx_dtype)
                              ? PrimExpr(lane_var)
                              : prim::cast(lane_var, idx_dtype);
      return ramp->base + idx_expr * ramp->stride;
    }
    if (const auto *bc = e.as<prim::BroadcastObj>()) {
      return bc->value;
    }
    if (const auto *cast = e.as<prim::CastObj>()) {
      if (auto inner = scalarize(cast->value)) {
        PrimType dst_elem = tl::ElementOf(cast->ty.as_or_throw<PrimType>());
        return inner.value().ty() == dst_elem
                   ? inner.value()
                   : prim::cast(inner.value(), dst_elem);
      }
      return std::nullopt;
    }
    if (const auto *add = e.as<prim::AddObj>()) {
      auto lhs = scalarize(add->a);
      auto rhs = scalarize(add->b);
      if (lhs.has_value() && rhs.has_value()) {
        PrimType elem_ty = tl::ElementOf(e.ty());
        PrimExpr l = lhs.value().ty() == elem_ty
                         ? lhs.value()
                         : prim::cast(lhs.value(), elem_ty);
        PrimExpr r = rhs.value().ty() == elem_ty
                         ? rhs.value()
                         : prim::cast(rhs.value(), elem_ty);
        return l + r;
      }
      return std::nullopt;
    }
    if (const auto *sub = e.as<prim::SubObj>()) {
      auto lhs = scalarize(sub->a);
      auto rhs = scalarize(sub->b);
      if (lhs.has_value() && rhs.has_value()) {
        PrimType elem_ty = tl::ElementOf(e.ty());
        PrimExpr l = lhs.value().ty() == elem_ty
                         ? lhs.value()
                         : prim::cast(lhs.value(), elem_ty);
        PrimExpr r = rhs.value().ty() == elem_ty
                         ? rhs.value()
                         : prim::cast(rhs.value(), elem_ty);
        return l - r;
      }
      return std::nullopt;
    }
    return std::nullopt;
  };
  auto res = scalarize(expr);
  if (!res.has_value()) {
    return {expr, std::nullopt};
  }
  return {res.value(), lane_binding};
}

PrimExpr ScalarizeVectorIndex(const PrimExpr &expr, const std::string &var_name,
                              tl::AnalyzerContext &analyzer) {
  auto [scalar, binding] = ScalarizeVectorIndexWithRange(expr, var_name);
  if (binding.has_value()) {
    analyzer.Bind(binding.value().first, binding.value().second);
  }
  return scalar;
}

sym::IntSet VectorIndexToIntSet(const PrimExpr &physical_index) {
  if (physical_index.ty().IsScalar()) {
    return sym::IntSet::SinglePoint(physical_index);
  }
  auto [scalar, binding] =
      ScalarizeVectorIndexWithRange(physical_index, "_vec_lane");
  if (scalar.ty().IsScalar()) {
    if (binding.has_value()) {
      ffi::Map<Var, sym::IntSet> dom_map;
      dom_map.Set(binding.value().first,
                  sym::IntSet::FromRange(binding.value().second));
      return sym::EvalSet(scalar, dom_map);
    }
    return sym::IntSet::SinglePoint(scalar);
  }
  return sym::IntSet::Vector(physical_index);
}

bool IsGlobalScope(const MemoryScope &scope) {
  std::string_view name(scope.name().data(), scope.name().size());
  return name == "global" || name.rfind("global.", 0) == 0;
}

bool IsStaticSharedScope(const MemoryScope &scope) {
  return scope == memory_scope::Shared();
}

bool IsDynamicSharedScope(const MemoryScope &scope) {
  return scope == memory_scope::SharedDyn();
}

ffi::Optional<Var> GetBufferDataVar(const Expr &data) {
  return UnpackPointerExpr(data).var;
}

int64_t ElemBytes(const PrimType &dtype) {
  return (static_cast<int64_t>(dtype.bits()) + 7) / 8;
}

Stmt MakeStorageSyncStmt(const MemoryScope &sync_scope,
                         Location loc = UnknownLoc()) {
  return Evaluate(Call(PrimType::Void(), tirx::gpu_storage_sync_op(),
                       {StringImm(sync_scope.name(), loc)}, std::nullopt, {},
                       loc),
                  loc);
}

std::array<ffi::Optional<Var>, 3>
ExtractThreadIdxVars(const std::vector<ThreadAxis> &threads) {
  std::array<ffi::Optional<Var>, 3> result;
  for (const ThreadAxis &ta : threads) {
    if (ta.thread_tag == "threadIdx.x") {
      result[0] = ta.var;
    } else if (ta.thread_tag == "threadIdx.y") {
      result[1] = ta.var;
    } else if (ta.thread_tag == "threadIdx.z") {
      result[2] = ta.var;
    }
  }
  return result;
}

// Conservatively inserts a shared-memory storage sync immediately after every
// ptx_wait_group statement unless an identical sync already follows.
class ThreadSyncAfterWaitGroupInserter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit ThreadSyncAfterWaitGroupInserter(MemoryScope sync_scope)
      : sync_scope_(std::move(sync_scope)) {}

  ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                                 InplaceMode inplace_mode) final {
    ffi::Array<Stmt> visited;
    visited.reserve(op->seq.size());
    bool changed = false;
    for (const Stmt &stmt : op->seq) {
      auto res = Mutate(stmt, inplace_mode);
      if (!res.UnchangedOrSameAs(stmt)) {
        changed = true;
      }
      visited.push_back(std::move(res).ValueOrUnchanged(stmt));
    }

    ffi::Array<Stmt> rewritten;
    rewritten.reserve(visited.size());
    for (int i = 0, n = static_cast<int>(visited.size()); i < n; ++i) {
      const Stmt &stmt = visited[i];
      rewritten.push_back(stmt);
      if (IsWaitGroupStmt(stmt)) {
        bool next_is_sync = false;
        if (i + 1 < n && IsStorageSyncStmt(visited[i + 1])) {
          next_is_sync = true;
        }
        if (!next_is_sync) {
          rewritten.push_back(MakeStorageSyncStmt(sync_scope_, stmt->loc));
          changed = true;
        }
      }
    }

    if (!changed) {
      return ffi::Unchanged();
    }
    return SeqStmt(std::move(rewritten), op->loc);
  }

private:
  MemoryScope sync_scope_;

  bool IsWaitGroupStmt(const Stmt &stmt) const {
    if (stmt.as<BindObj>()) {
      return false;
    }
    if (const auto *region = stmt.as<RegionStmtObj>()) {
      return IsWaitGroupStmt(region->body);
    }
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      if (seq->seq.size() == 1U) {
        return IsWaitGroupStmt(seq->seq[0]);
      }
      return false;
    }
    if (const auto *iff = stmt.as<IfObj>()) {
      if (!iff->else_case.has_value()) {
        return IsWaitGroupStmt(iff->then_case);
      }
      return false;
    }
    const auto *eval = stmt.as<EvaluateObj>();
    if (!eval) {
      return false;
    }
    const auto *call = eval->value.as<CallObj>();
    if (!call) {
      return false;
    }
    return call->op.same_as(tl::ptx_wait_group());
  }

  bool IsStorageSyncStmt(const Stmt &stmt) const {
    if (stmt.as<BindObj>()) {
      return false;
    }
    if (const auto *region = stmt.as<RegionStmtObj>()) {
      return IsStorageSyncStmt(region->body);
    }
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      if (seq->seq.size() == 1U) {
        return IsStorageSyncStmt(seq->seq[0]);
      }
      return false;
    }
    if (const auto *iff = stmt.as<IfObj>()) {
      if (!iff->else_case.has_value()) {
        return IsStorageSyncStmt(iff->then_case);
      }
      return false;
    }
    const auto *eval = stmt.as<EvaluateObj>();
    if (!eval) {
      return false;
    }
    const auto *call = eval->value.as<CallObj>();
    if (!call || !call->op.same_as(tirx::gpu_storage_sync_op()) ||
        call->args.size() != 1U) {
      return false;
    }
    const auto *scope = call->args[0].as<StringImmObj>();
    if (!scope) {
      return false;
    }
    return scope->value == sync_scope_.name();
  }
};

class ThreadSyncInserter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  ThreadSyncInserter(MemoryScope sync_scope,
                     const std::unordered_set<const ffi::Object *> &syncs)
      : sync_scope_(std::move(sync_scope)), syncs_(syncs) {}

  Stmt Apply(Stmt stmt) {
    if (syncs_.empty()) {
      return stmt;
    }
    return Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                                 InplaceMode inplace_mode) final {
    ffi::Array<Stmt> out;
    out.reserve(op->seq.size());
    bool changed = false;
    for (const Stmt &s : op->seq) {
      auto res = Mutate(s, inplace_mode);
      if (!res.UnchangedOrSameAs(s)) {
        changed = true;
      }
      Stmt mutated = std::move(res).ValueOrUnchanged(s);
      if (const auto *nested = mutated.as<SeqStmtObj>()) {
        for (const Stmt &sub : nested->seq) {
          out.push_back(sub);
        }
        changed = true;
      } else {
        out.push_back(std::move(mutated));
      }
    }
    if (!changed) {
      return ffi::Unchanged();
    }
    return SeqStmt(std::move(out), op->loc);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 InplaceMode inplace_mode) final {
    return WrapIfSynced(op, StmtExprMutator::Mutate_(op, inplace_mode));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const IfObj *op,
                                 InplaceMode inplace_mode) final {
    return WrapIfSynced(op, StmtExprMutator::Mutate_(op, inplace_mode));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const WhileObj *op,
                                 InplaceMode inplace_mode) final {
    return WrapIfSynced(op, StmtExprMutator::Mutate_(op, inplace_mode));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 InplaceMode inplace_mode) final {
    return WrapIfSynced(op, StmtExprMutator::Mutate_(op, inplace_mode));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                                 InplaceMode inplace_mode) final {
    return WrapIfSynced(op, StmtExprMutator::Mutate_(op, inplace_mode));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 InplaceMode inplace_mode) final {
    return WrapIfSynced(op, StmtExprMutator::Mutate_(op, inplace_mode));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 InplaceMode inplace_mode) final {
    return WrapIfSynced(op, StmtExprMutator::Mutate_(op, inplace_mode));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const AssertStmtObj *op,
                                 InplaceMode inplace_mode) final {
    return WrapIfSynced(op, StmtExprMutator::Mutate_(op, inplace_mode));
  }

private:
  ffi::UnchangedOr<Stmt> WrapIfSynced(const StmtObj *orig,
                                      ffi::UnchangedOr<Stmt> mutated) const {
    if (!syncs_.count(orig)) {
      return mutated;
    }
    Stmt s = std::move(mutated).ValueOrUnchanged(ffi::GetRef<Stmt>(orig));
    Stmt barrier = MakeStorageSyncStmt(sync_scope_, orig->loc);
    return SeqStmt({std::move(barrier), std::move(s)}, orig->loc);
  }

  MemoryScope sync_scope_;
  const std::unordered_set<const ffi::Object *> &syncs_;
};

PrimExpr MakeLinearThreadId(const std::vector<ThreadAxis> &thread_vars) {
  PrimType index_dtype = PrimType::Int(64);
  PrimExpr linear_thread_id = MakeConst(index_dtype, 0);
  PrimExpr stride = MakeConst(index_dtype, 1);
  static const char *kThreadTags[] = {"threadIdx.x", "threadIdx.y",
                                      "threadIdx.z"};
  for (const char *thread_tag : kThreadTags) {
    for (const ThreadAxis &iv : thread_vars) {
      if (iv.thread_tag != thread_tag) {
        continue;
      }
      PrimExpr index = prim::cast(
          iv.var.as_or_throw<PrimExpr>() - iv.dom->begin, index_dtype);
      linear_thread_id = linear_thread_id + index * stride;
      stride = stride * prim::cast(iv.dom->extent, index_dtype);
      break;
    }
  }
  return linear_thread_id;
}

using SyncConstraintMap =
    std::unordered_map<Call, std::vector<ConstrSet>, ffi::ObjectPtrHash,
                       ffi::ObjectPtrEqual>;

class SyncConstraintCollector : public ConstrVisitor {
public:
  using ConstrVisitor::Visit_;

  static SyncConstraintMap Collect(const Stmt &stmt) {
    auto collector = ffi::make_object<SyncConstraintCollector>();
    collector->Visit(stmt);
    return std::move(collector->constraints_);
  }

private:
  ffi::Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tirx::gpu_storage_sync_op()) && op->args.size() == 1U) {
      constraints_[ffi::GetRef<Call>(op)].push_back(GetConstrSet());
    }
    return ConstrVisitor::Visit_(op);
  }

  SyncConstraintMap constraints_;
};

class ThreadPartialSyncRewriter : public StmtExprMutatorWithConstraintContext {
public:
  using StmtExprMutatorWithConstraintContext::Mutate;
  using StmtExprMutatorWithConstraintContext::Mutate_;

  static Stmt Rewrite(Stmt stmt, int warp_size = 32) {
    auto rewriter = ffi::make_object<ThreadPartialSyncRewriter>(warp_size);
    rewriter->sync_constraints_ = SyncConstraintCollector::Collect(stmt);

    // Reserve ids from earlier ThreadSync invocations and explicit partial
    // syncs.
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        stmt,
        [&rewriter](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
          if ((call->op.same_as(tl::sync_thread_partial()) &&
               call->args.size() >= 2U) ||
              (call->op.same_as(tirx::gpu_storage_sync_op()) &&
               call->args.size() == 3U)) {
            if (const auto *id = call->args[1].as<IntImmObj>()) {
              rewriter->used_barrier_ids_.insert(
                  static_cast<size_t>(IntImmVal(id)));
            }
          }
          return ffi::WalkResult::Advance();
        });
    return rewriter->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

  explicit ThreadPartialSyncRewriter(int warp_size) : warp_size_(warp_size) {}

private:
  using BarrierKey = std::tuple<std::array<int64_t, 6>, size_t, std::string>;

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 InplaceMode inplace_mode) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U &&
        !op->body_params.empty()) {
      if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
        PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
        ThreadAxis axis{op->body_params[0],
                        Range::FromMinExtent(MakeZero(extent.ty()), extent),
                        std::string(tag_imm->value)};
        if (axis.thread_tag == "threadIdx.x") {
          tx_ = axis;
        } else if (axis.thread_tag == "threadIdx.y") {
          ty_ = axis;
        } else if (axis.thread_tag == "threadIdx.z") {
          tz_ = axis;
        }
      }
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                                 InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>();
        call && call->op.same_as(tirx::gpu_storage_sync_op())) {
      const auto &args = call->args;
      ICHECK(!args.empty());
      const auto *scope_node = args[0].as<StringImmObj>();
      ICHECK(scope_node != nullptr);
      std::string scope(scope_node->value);
      if (args.size() != 1U || (scope != "shared" && scope != "shared.dyn")) {
        return StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode);
      }
      analyzer_->SyncConstraintContext(this->constraints);
      return ProcessSharedSync_(ffi::GetRef<Call>(call), scope, op->loc);
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode);
  }

  Stmt ProcessSharedSync_(const Call &call, const std::string &scope,
                          const Location &loc) {
    sym::ConstIntBound bound_tx =
        analyzer_->const_int_bound(tx_.var.as_or_throw<PrimExpr>());
    sym::ConstIntBound bound_ty =
        analyzer_->const_int_bound(ty_.var.as_or_throw<PrimExpr>());
    sym::ConstIntBound bound_tz =
        analyzer_->const_int_bound(tz_.var.as_or_throw<PrimExpr>());

    if (IsFullThreadExtent(tx_, bound_tx) &&
        IsFullThreadExtent(ty_, bound_ty) &&
        IsFullThreadExtent(tz_, bound_tz)) {
      return Evaluate(call, loc);
    }

    auto dense_count =
        TryGetDenseThreadCount_(call, {bound_tx, bound_ty, bound_tz});
    size_t thread_count = dense_count
                              ? *dense_count
                              : CalculateThreadExtent(tx_, bound_tx) *
                                    CalculateThreadExtent(ty_, bound_ty) *
                                    CalculateThreadExtent(tz_, bound_tz);
    BarrierKey key{{bound_tx->min_value, bound_tx->max_value,
                    bound_ty->min_value, bound_ty->max_value,
                    bound_tz->min_value, bound_tz->max_value},
                   thread_count,
                   dense_count ? "" : scope};
    if (thread_count % warp_size_ != 0) {
      LOG(FATAL) << "[ThreadSync] Cannot lower a required shared-memory sync "
                 << "inside a divergent region with " << thread_count
                 << " participating threads (not a multiple of " << warp_size_
                 << "). Make the guarded thread range a warp multiple.";
    }

    size_t barrier_id = GetOrCreateBarrierId_(key);
    ffi::Array<Expr> new_args = {
        StringImm(scope, call->loc),
        IntImm::Int32(static_cast<int64_t>(barrier_id), call->loc),
        IntImm::Int32(static_cast<int64_t>(thread_count), call->loc)};
    return Evaluate(Call(PrimType::Void(), tl::sync_thread_partial(),
                         std::move(new_args), std::nullopt, {}, call->loc),
                    loc);
  }

  size_t GetOrCreateBarrierId_(const BarrierKey &key) {
    if (auto it = barrier_ids_.find(key); it != barrier_ids_.end()) {
      return it->second;
    }
    size_t barrier_id =
        static_cast<size_t>(ReservedNamedBarriers::kFirstUsedBarrier);
    while (used_barrier_ids_.count(barrier_id)) {
      ++barrier_id;
    }
    used_barrier_ids_.insert(barrier_id);
    barrier_ids_[key] = barrier_id;
    return barrier_id;
  }

  std::optional<size_t> TryGetDenseThreadCount_(
      const Call &call, const std::array<sym::ConstIntBound, 3> &bounds) const {
    auto it = sync_constraints_.find(call);
    if (it == sync_constraints_.end()) {
      return std::nullopt;
    }
    std::array<ThreadAxis, 3> thread_vars{tx_, ty_, tz_};
    size_t thread_count = 1;
    ffi::Array<Range> ranges;
    for (size_t i = 0; i < thread_vars.size(); ++i) {
      int64_t min_val = 0;
      int64_t extent_val = 1;
      if (analyzer_->const_int_bound.IsBound(thread_vars[i].var)) {
        const auto &bound = bounds[i];
        if (bound->min_value == sym::ConstIntBound::kNegInf ||
            bound->max_value == sym::ConstIntBound::kPosInf ||
            bound->min_value > bound->max_value) {
          return std::nullopt;
        }
        min_val = bound->min_value;
        extent_val = bound->max_value - min_val + 1;
      }
      PrimType dtype = thread_vars[i].var->ty.as_or_throw<PrimType>();
      ranges.push_back(Range::FromMinExtent(MakeConst(dtype, min_val),
                                            MakeConst(dtype, extent_val)));
      thread_count *= static_cast<size_t>(extent_val);
    }

    for (const ConstrSet &context : it->second) {
      AnalyzerContext proof;
      std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
          varying_vars;
      for (size_t i = 0; i < thread_vars.size(); ++i) {
        proof.Bind(thread_vars[i].var, ranges[i]);
        varying_vars.insert(thread_vars[i].var);
      }

      auto is_uniform = [&](const PrimExpr &expr) {
        bool uniform = true;
        ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
            expr,
            [&](const ffi::Object *node) -> ffi::Expected<ffi::WalkResult> {
              if (node->IsInstance<VarObj>()) {
                const auto *var = static_cast<const VarObj *>(node);
                uniform &= !IsHandleType(var->ty) &&
                           !var->ty.as<TensorTypeObj>() &&
                           !varying_vars.count(ffi::GetRef<Var>(var));
              } else if (node->IsInstance<CallObj>()) {
                const auto *c = static_cast<const CallObj *>(node);
                uniform &= c->op.same_as(prim::likely_op());
              }
              return uniform ? ffi::WalkResult::Advance()
                             : ffi::WalkResult::Interrupt();
            });
        return uniform;
      };

      ffi::Array<PrimExpr> predicates;
      for (const Constr &c : context.constrs_) {
        if (c.kind == Constr::kConstr) {
          if (!c.value.value().ty().IsScalar() ||
              SideEffect(c.value.value()) > CallEffectKind::kPure) {
            return std::nullopt;
          }
          predicates.push_back(c.value.value());
        } else if (c.kind == Constr::kBindValue) {
          if (!c.value.value().ty().IsScalar() ||
              SideEffect(c.value.value()) > CallEffectKind::kPure) {
            varying_vars.insert(c.var.value());
            continue;
          }
          if (!is_uniform(c.value.value())) {
            varying_vars.insert(c.var.value());
          }
          proof.Bind(c.var.value(), c.value.value());
        } else if (!c.var.value().same_as(tx_.var) &&
                   !c.var.value().same_as(ty_.var) &&
                   !c.var.value().same_as(tz_.var)) {
          varying_vars.insert(c.var.value());
          c.Populate(proof);
        }
      }
      for (const PrimExpr &predicate : predicates) {
        if (is_uniform(predicate)) {
          proof.EnterConstraint(predicate);
        }
      }
      for (const PrimExpr &predicate : predicates) {
        if (!proof.CanProve(predicate)) {
          return std::nullopt;
        }
      }
    }
    return thread_count;
  }

  size_t CalculateThreadExtent(const ThreadAxis &iv,
                               const sym::ConstIntBound &bound) {
    if (!analyzer_->const_int_bound.IsBound(iv.var)) {
      return 1;
    }
    auto extent = AsConstInt(iv.dom->extent);
    if (extent.has_value()) {
      int64_t z3_count =
          analyzer_->z3_prover.CountSatisfyingValues(iv.var, *extent);
      if (z3_count > 0) {
        return static_cast<size_t>(z3_count);
      }
    }
    return static_cast<size_t>(bound->max_value - bound->min_value + 1);
  }

  bool IsFullThreadExtent(const ThreadAxis &iv,
                          const sym::ConstIntBound &bound) const {
    if (!analyzer_->const_int_bound.IsBound(iv.var)) {
      return true;
    }
    auto min_opt = AsConstInt(iv.dom->begin);
    auto extent_opt = AsConstInt(iv.dom->extent);
    if (!min_opt.has_value() || !extent_opt.has_value()) {
      return true;
    }
    int64_t min_val = *min_opt;
    int64_t max_val = min_val + *extent_opt - 1;
    return min_val == bound->min_value && max_val == bound->max_value;
  }

  ThreadAxis tx_{PrimVar("tx", PrimType::Int(32)),
                 Range::FromMinExtent(IntImm::Int32(0), IntImm::Int32(1)),
                 "threadIdx.x"};
  ThreadAxis ty_{PrimVar("ty", PrimType::Int(32)),
                 Range::FromMinExtent(IntImm::Int32(0), IntImm::Int32(1)),
                 "threadIdx.y"};
  ThreadAxis tz_{PrimVar("tz", PrimType::Int(32)),
                 Range::FromMinExtent(IntImm::Int32(0), IntImm::Int32(1)),
                 "threadIdx.z"};
  std::map<BarrierKey, size_t> barrier_ids_;
  SyncConstraintMap sync_constraints_;
  std::unordered_set<size_t> used_barrier_ids_;
  sym::Analyzer analyzer_;
  int warp_size_;
};

struct ConditionThreadProperty {
  bool depends_on_runtime{false};
  bool is_block_uniform{true};
  bool requires_hoist{false};

  void Merge(const ConditionThreadProperty &other) {
    depends_on_runtime = depends_on_runtime || other.depends_on_runtime;
    is_block_uniform = is_block_uniform && other.is_block_uniform;
    requires_hoist = requires_hoist || other.requires_hoist;
  }
};

class ConditionThreadPropertyChecker : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit_;

  ConditionThreadPropertyChecker(
      AnalyzerContext *analyzer, const std::vector<ThreadAxis> &env_threads,
      const std::unordered_map<const VarObj *, ConditionThreadProperty>
          &let_var_properties,
      int warp_size = 32)
      : analyzer_(analyzer), env_threads_(env_threads),
        let_var_properties_(let_var_properties), warp_size_(warp_size) {}

  ConditionThreadProperty AnalyzeExpr(const PrimExpr &expr) {
    current_ = ConditionThreadProperty();
    this->Visit(expr);
    return current_;
  }

  ConditionThreadProperty AnalyzeCondition(const PrimExpr &expr,
                                           const ThreadAxis &iv) {
    current_ = ConditionThreadProperty();
    this->Visit(expr);
    auto extent_opt = AsConstInt(iv.dom->extent);
    ICHECK(extent_opt.has_value())
        << "AnalyzeCondition: thread extent must be a constant, but got: "
        << iv.dom->extent;
    int64_t thread_extent = *extent_opt;
    {
      auto guard = analyzer_->WithConstraint(expr);
      auto count = analyzer_->Sync()->z3_prover.CountSatisfyingValues(
          iv.var, thread_extent, /*min_consecutive=*/warp_size_);
      if (count < 0) {
        current_.requires_hoist = true;
      }
    }
    return current_;
  }

private:
  bool IsThreadVar(const VarObj *op) const {
    for (const ThreadAxis &iv : env_threads_) {
      if (iv.var.get() == op && IsThreadIdxTag(iv.thread_tag)) {
        return true;
      }
    }
    return false;
  }

  ffi::Optional<VisitInterrupt> Visit_(const VarObj *op) final {
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      return StmtExprVisitor::Visit_(op);
    }
    if (IsThreadVar(op)) {
      current_.is_block_uniform = false;
      return std::nullopt;
    }
    auto it = let_var_properties_.find(op);
    if (it != let_var_properties_.end()) {
      current_.Merge(it->second);
    } else if (!op->ty.as<TensorTypeObj>() && !IsHandleType(op->ty)) {
      current_.depends_on_runtime = true;
    }
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    current_.depends_on_runtime = true;
    for (const PrimExpr &index : op->indices) {
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(index));
    }
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::access_ptr()) ||
        op->op.same_as(tirx::address_of_op()) ||
        op->op.same_as(tirx::masked_load_op())) {
      current_.depends_on_runtime = true;
    }
    return StmtExprVisitor::Visit_(op);
  }

  AnalyzerContext *analyzer_;
  ConditionThreadProperty current_;
  const std::vector<ThreadAxis> &env_threads_;
  const std::unordered_map<const VarObj *, ConditionThreadProperty>
      &let_var_properties_;
  int warp_size_;
};

struct TileLangThreadSyncPlanner : public ConstrVisitor {
  using ConstrVisitor::Visit_;

  explicit TileLangThreadSyncPlanner(MemoryScope sync_scope, int warp_size = 32)
      : sync_scope_(std::move(sync_scope)), warp_size_(warp_size) {
    scope_.push_back(std::vector<StmtEntry>());
  }

  enum AccessType : uint8_t { kRead, kWrite, kSync, kAlloc, kReadAcquire };

  struct AccessEntry {
    std::vector<ThreadAxis> threads;
    ffi::Array<PrimExpr> buffer_indices;
    ConstrSet cset;
    ffi::Array<Range> buffer_ranges;
    ffi::Optional<Var> buffer;
    ffi::Optional<TensorVar> tensor_var;
    PrimType dtype{PrimType::Void()};
    ffi::Array<sym::IntSet> touched;
    AccessType type{kRead};
    MemoryScope scope;
    bool is_pointer_access{false};
    bool is_async_copy{false};
    bool is_atomic{false};
  };

  struct StmtEntry {
    const ffi::Object *stmt{nullptr};
    std::vector<AccessEntry> access;
  };

  std::vector<std::vector<StmtEntry>> scope_;
  std::unordered_map<const VarObj *, PrimExpr>
      shared_memory_alias_byte_offsets_;

  bool IsSharedDynVar(const VarObj *var) const {
    auto scope = GetVarMemoryScope(var);
    return scope.has_value() && IsDynamicSharedScope(scope.value());
  }

  PrimExpr AliasElemOffset(const VarObj *buffer_var, const PrimType &dtype,
                           const PrimType &index_dtype) const {
    auto it = shared_memory_alias_byte_offsets_.find(buffer_var);
    if (it == shared_memory_alias_byte_offsets_.end()) {
      return MakeConst(index_dtype, 0);
    }
    PrimExpr byte_offset = it->second;
    if (byte_offset.ty() != index_dtype) {
      byte_offset = prim::cast(byte_offset, index_dtype);
    }
    if (IsPackedScalarFp4(dtype)) {
      return byte_offset * MakeConst(index_dtype, 2);
    }
    int64_t elem_bytes = ElemBytes(dtype) * dtype.lanes();
    ICHECK_GT(elem_bytes, 0);
    return tvm::indexdiv(byte_offset, MakeConst(index_dtype, elem_bytes));
  }

  PrimExpr AddAliasElemOffset(const VarObj *buffer_var, const PrimType &dtype,
                              PrimExpr index) const {
    PrimType index_dtype = index.ty();
    PrimType scalar_index_dtype =
        index_dtype.IsScalar() ? index_dtype : ElementOf(index_dtype);
    PrimExpr elem_offset =
        AliasElemOffset(buffer_var, dtype, scalar_index_dtype);
    if (IsConstInt(elem_offset, 0)) {
      return index;
    }
    if (!index_dtype.IsScalar()) {
      elem_offset = prim::Broadcast(
          elem_offset,
          IntImm::Int32(static_cast<int64_t>(index_dtype.lanes())));
    }
    return index + elem_offset;
  }

  void RecordSharedMemoryAlias(const Var &alias_var, const Expr &value) {
    if (!IsSharedDynVar(alias_var.get())) {
      return;
    }
    Expr ptr_expr = value;
    if (const auto *decl_call = ptr_expr.as<CallObj>();
        decl_call && decl_call->op.same_as(tirx::decl_tensor_op()) &&
        !decl_call->args.empty()) {
      ptr_expr = decl_call->args[0];
    }
    UnpackedPointerExpr unpacked = UnpackPointerExpr(ptr_expr);
    if (!unpacked.var.has_value()) {
      return;
    }
    auto base_it =
        shared_memory_alias_byte_offsets_.find(unpacked.var.value().get());
    if (unpacked.has_byte_offset) {
      PrimExpr byte_offset = unpacked.byte_offset;
      if (base_it != shared_memory_alias_byte_offsets_.end()) {
        byte_offset = AddByteOffsets(base_it->second, byte_offset);
      }
      shared_memory_alias_byte_offsets_.insert_or_assign(alias_var.get(),
                                                         byte_offset);
    } else if (base_it != shared_memory_alias_byte_offsets_.end()) {
      shared_memory_alias_byte_offsets_.insert_or_assign(alias_var.get(),
                                                         base_it->second);
    }
  }

  ffi::Optional<ThreadAxis> GetThreadVar(const std::string &tag) const {
    for (const ThreadAxis &iv : env_threads_) {
      if (iv.thread_tag == tag) {
        return iv;
      }
    }
    for (const ThreadAxis &iv : env_threads_) {
      if (IsThreadIdxTag(iv.thread_tag)) {
        return iv;
      }
    }
    return std::nullopt;
  }

  bool IsBlockUniformCondition(const PrimExpr &condition) const {
    ffi::Map<Var, PrimExpr> sub1, sub2;
    for (const ThreadAxis &iv : env_threads_) {
      if (!IsThreadIdxTag(iv.thread_tag)) {
        continue;
      }
      PrimType ty = iv.var->ty.as_or_throw<PrimType>();
      sub1.Set(iv.var, PrimVar(iv.var->name + "<T1>", ty));
      sub2.Set(iv.var, PrimVar(iv.var->name + "<T2>", ty));
    }
    if (sub1.empty()) {
      return true;
    }
    ConstrSet cset = GetConstrSet();
    ConstrSet c1 =
        cset.RenameFrom("<T1>", sub1, std::nullopt, /*rename_ranges=*/false);
    ConstrSet c2 =
        cset.RenameFrom("<T2>", sub2, std::nullopt, /*rename_ranges=*/false);
    AnalyzerContext analyzer;
    c1.ToConstraints().Merge(c2.ToConstraints()).Populate(analyzer);
    PrimExpr lhs = detail::SubstituteVarsInPrimExpr(condition, sub1);
    PrimExpr rhs = detail::SubstituteVarsInPrimExpr(condition, sub2);
    PrimExpr agree = prim::Or(prim::And(lhs, rhs),
                              prim::And(prim::Not(lhs), prim::Not(rhs)));
    return analyzer.CanProve(agree);
  }

  bool IsWarpUniformCondition(const PrimExpr &condition) const {
    ffi::Map<Var, PrimExpr> sub1, sub2;
    for (const ThreadAxis &iv : env_threads_) {
      if (!IsThreadIdxTag(iv.thread_tag)) {
        continue;
      }
      PrimType ty = iv.var->ty.as_or_throw<PrimType>();
      sub1.Set(iv.var, PrimVar(iv.var->name + "<T1>", ty));
      sub2.Set(iv.var, PrimVar(iv.var->name + "<T2>", ty));
    }
    if (sub1.empty()) {
      return true;
    }

    PrimType index_dtype = PrimType::Int(64);
    PrimExpr linear_thread_id = MakeLinearThreadId(env_threads_);

    ConstrSet cset = GetConstrSet();
    ConstrSet c1 =
        cset.RenameFrom("<T1>", sub1, std::nullopt, /*rename_ranges=*/false);
    ConstrSet c2 =
        cset.RenameFrom("<T2>", sub2, std::nullopt, /*rename_ranges=*/false);
    AnalyzerContext analyzer;
    c1.ToConstraints().Merge(c2.ToConstraints()).Populate(analyzer);

    PrimExpr lhs = detail::SubstituteVarsInPrimExpr(condition, sub1);
    PrimExpr rhs = detail::SubstituteVarsInPrimExpr(condition, sub2);
    PrimExpr linear1 = detail::SubstituteVarsInPrimExpr(linear_thread_id, sub1);
    PrimExpr linear2 = detail::SubstituteVarsInPrimExpr(linear_thread_id, sub2);
    PrimExpr warp_size = MakeConst(index_dtype, warp_size_);
    PrimExpr same_warp =
        tvm::floordiv(linear1, warp_size) == tvm::floordiv(linear2, warp_size);
    PrimExpr agree = prim::Or(prim::And(lhs, rhs),
                              prim::And(prim::Not(lhs), prim::Not(rhs)));
    return analyzer.CanProve(prim::Or(prim::Not(same_warp), agree));
  }

  void RecordTensorAccess(const TensorVar &tensor,
                          const ffi::Array<PrimExpr> &indices,
                          const PrimType &val_dtype, AccessType type) {
    tensor_vars_.insert_or_assign(tensor.get(), tensor);
    MemoryScope scope = tensor.scope();
    if (!Enabled(tensor.get(), scope)) {
      return;
    }
    ICHECK(allow_append_) << tensor->name << " " << scope.name();
    AccessEntry e;
    e.cset = GetConstrSet();
    e.threads = env_threads_;
    e.buffer = tensor;
    e.tensor_var = tensor;
    e.dtype = ElementOf(val_dtype);
    for (const PrimExpr &index : indices) {
      PrimExpr physical_index =
          AddAliasElemOffset(tensor.get(), tensor.dtype(), index);
      e.buffer_indices.push_back(physical_index);
      e.touched.push_back(VectorIndexToIntSet(physical_index));
    }
    e.type = type;
    e.scope = scope;
    curr_stmt_.access.emplace_back(std::move(e));
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    TensorVar tensor = op->source.as_or_throw<TensorVar>();
    RecordTensorAccess(tensor, op->indices, op->ty.as_or_throw<PrimType>(),
                       kRead);
    return ConstrVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    allow_append_ = true;
    ICHECK_EQ(curr_stmt_.access.size(), 0U);
    curr_stmt_.stmt = op;

    TensorVar tensor = op->dest.as_or_throw<TensorVar>();
    RecordTensorAccess(tensor, op->indices, op->value.ty(), kWrite);
    auto intr = ConstrVisitor::Visit_(op);
    scope_.back().push_back(std::move(curr_stmt_));
    curr_stmt_ = StmtEntry();
    allow_append_ = false;
    return intr;
  }

  ffi::Optional<VisitInterrupt> Visit_(const EvaluateObj *op) final {
    allow_append_ = true;
    ICHECK_EQ(curr_stmt_.access.size(), 0U);
    curr_stmt_.stmt = op;
    auto intr = ConstrVisitor::Visit_(op);
    if (!curr_stmt_.access.empty()) {
      scope_.back().push_back(std::move(curr_stmt_));
      curr_stmt_ = StmtEntry();
    }
    allow_append_ = false;
    return intr;
  }

  ffi::Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    allow_append_ = true;
    ICHECK_EQ(curr_stmt_.access.size(), 0U);
    curr_stmt_.stmt = op;
    if (auto tv = op->var.as<TensorVar>()) {
      tensor_vars_.insert_or_assign(op->var.get(), tv.value());
    }
    RecordSharedMemoryAlias(op->var, op->value);
    auto intr = this->Visit(op->value);
    scope_.back().push_back(std::move(curr_stmt_));
    curr_stmt_ = StmtEntry();
    allow_append_ = false;
    if (auto prim_val = op->value.as<PrimExpr>()) {
      let_var_properties_[op->var.get()] =
          AnalyzeExprProperty(prim_val.value());
    }
    return intr;
  }

  ffi::Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U &&
        !op->body_params.empty()) {
      std::string tag(op->args[0].as_or_throw<StringImm>()->value);
      PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
      ICHECK(!tag.empty());
      env_threads_.push_back(ThreadAxis{
          op->body_params[0],
          Range::FromMinExtent(MakeZero(extent.ty()), extent), std::move(tag)});
      ffi::Optional<VisitInterrupt> intr;
      if (!in_device_env_) {
        in_device_env_ = true;
        scope_.push_back(std::vector<StmtEntry>());
        intr = ConstrVisitor::Visit_(op);
        Summarize(std::move(scope_.back()), nullptr);
        in_device_env_ = false;
        scope_.pop_back();
      } else {
        intr = ConstrVisitor::Visit_(op);
      }
      env_threads_.pop_back();
      return intr;
    }

    return ConstrVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    scope_.push_back(std::vector<StmtEntry>());
    auto intr = ConstrVisitor::Visit_(op);
    StmtEntry s;
    s.stmt = op;
    s.access = Summarize(std::move(scope_.back()), op);
    scope_.pop_back();
    if (!s.access.empty()) {
      ffi::Map<Var, sym::IntSet> relax_map;
      PrimExpr extent = Range::GetExtentFromBeginEnd(op->begin, op->end);
      relax_map.Set(op->var, sym::IntSet::FromRange(
                                 Range::FromMinExtent(op->begin, extent)));
      for (AccessEntry &e : s.access) {
        if (e.buffer.has_value()) {
          ICHECK(!e.touched.empty());
          ffi::Array<sym::IntSet> new_touched;
          for (const sym::IntSet &touched : e.touched) {
            new_touched.push_back(sym::EvalSet(touched, relax_map));
          }
          e.touched = std::move(new_touched);
        }
      }
      scope_.back().emplace_back(std::move(s));
    }
    return intr;
  }

  ffi::Optional<VisitInterrupt> Visit_(const IfObj *op) final {
    StmtEntry s;
    std::unordered_set<const ffi::Object *> syncs_before_then = syncs_inserted_;

    {
      auto guard = MakeGuard(op->condition);
      allow_append_ = true;
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->condition));

      std::vector<AccessEntry> cond_access = std::move(curr_stmt_.access);
      curr_stmt_.access.clear();
      allow_append_ = false;

      scope_.push_back(std::vector<StmtEntry>());
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->then_case));

      s.stmt = op;
      s.access = Summarize(std::move(scope_.back()), nullptr);
      scope_.pop_back();
      if (!cond_access.empty()) {
        s.access.insert(s.access.begin(), cond_access.begin(),
                        cond_access.end());
      }
    }

    std::unordered_set<const ffi::Object *> syncs_before_else = syncs_inserted_;

    if (op->else_case.has_value()) {
      auto guard = MakeGuard(prim::Not(op->condition));
      scope_.push_back(std::vector<StmtEntry>());
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->else_case.value()));
      auto v = Summarize(std::move(scope_.back()), nullptr);
      scope_.pop_back();
      s.access.insert(s.access.end(), v.begin(), v.end());
    }

    std::vector<const ffi::Object *> syncs_in_then;
    std::vector<const ffi::Object *> syncs_in_else;
    for (const ffi::Object *sync : syncs_inserted_) {
      if (syncs_before_then.count(sync) == 0 &&
          syncs_before_else.count(sync) != 0) {
        syncs_in_then.push_back(sync);
      } else if (syncs_before_else.count(sync) == 0) {
        syncs_in_else.push_back(sync);
      }
    }

    bool has_syncs_inside = !syncs_in_then.empty() || !syncs_in_else.empty();
    if (has_syncs_inside) {
      AnalyzerContext analyzer;
      GetConstrSet().Populate(analyzer);
      auto checker = ffi::make_object<ConditionThreadPropertyChecker>(
          &analyzer, env_threads_, let_var_properties_, warp_size_);
      auto tx_opt = GetThreadVar("threadIdx.x");
      if (tx_opt.has_value()) {
        const ThreadAxis &tx = tx_opt.value();
        auto must_hoist = [&](const PrimExpr &branch_condition,
                              const char *branch_name) {
          auto condition_prop = checker->AnalyzeCondition(branch_condition, tx);
          bool may_hoist = condition_prop.depends_on_runtime ||
                           condition_prop.requires_hoist;
          bool proven_uniform =
              may_hoist && IsBlockUniformCondition(branch_condition);
          bool is_block_uniform =
              condition_prop.is_block_uniform || proven_uniform;
          bool should_hoist =
              (condition_prop.depends_on_runtime && !is_block_uniform) ||
              (condition_prop.requires_hoist && !proven_uniform);

          if (!should_hoist && !is_block_uniform &&
              !IsWarpUniformCondition(branch_condition)) {
            LOG(FATAL)
                << "[ThreadSync] Cannot lower a required shared-memory sync "
                   "inside the "
                << branch_name
                << " branch: its participating threads are not warp-uniform. "
                   "A partial barrier requires every non-exited thread in each "
                   "participating warp to reach the barrier. Condition: "
                << branch_condition;
          }
          return should_hoist;
        };

        bool hoist_then =
            !syncs_in_then.empty() && must_hoist(op->condition, "then");
        bool hoist_else = !syncs_in_else.empty() &&
                          must_hoist(prim::Not(op->condition), "else");
        if (hoist_then || hoist_else) {
          LOG(WARNING)
              << "[ThreadSync] Hoisting sync out of an if whose condition is "
                 "not safe for an in-if sync. This is not a fix: both ends of "
                 "the conflict are inside the branch, so the hoisted barrier "
                 "no longer separates them and the race remains. Constraining "
                 "the condition -- a T.assume on the parameters it reads -- "
                 "keeps the barrier in place instead. Condition: "
              << op->condition;
          if (hoist_then) {
            for (const ffi::Object *sync : syncs_in_then) {
              syncs_inserted_.erase(sync);
            }
          }
          if (hoist_else) {
            for (const ffi::Object *sync : syncs_in_else) {
              syncs_inserted_.erase(sync);
            }
          }
          insert_syncs(op);
        }
      }
    }

    scope_.back().emplace_back(std::move(s));
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const WhileObj *op) final {
    StmtEntry s;
    {
      auto guard = MakeGuard(op->condition);
      allow_append_ = true;
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->condition));
      std::vector<AccessEntry> cond_access = std::move(curr_stmt_.access);
      curr_stmt_.access.clear();
      allow_append_ = false;

      scope_.push_back(std::vector<StmtEntry>());
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->body));
      s.stmt = op;
      s.access = Summarize(std::move(scope_.back()), nullptr);
      scope_.pop_back();
      if (!cond_access.empty()) {
        s.access.insert(s.access.begin(), cond_access.begin(),
                        cond_access.end());
      }
    }
    scope_.back().emplace_back(std::move(s));
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::tma_load()) ||
        op->op.same_as(tl::tma_load_im2col()) ||
        op->op.same_as(tl::tma_load_multicast()) ||
        op->op.same_as(tl::tma_load_gather4())) {
      tma_depth_++;
      for (const Expr &a : op->args) {
        if (auto intr = this->Visit(a)) {
          tma_depth_--;
          return intr;
        }
      }
      tma_depth_--;
      return std::nullopt;
    }

    if (op->op.same_as(tl::ptx_cp_async())) {
      cp_async_depth_++;
      for (const Expr &a : op->args) {
        if (auto intr = this->Visit(a)) {
          cp_async_depth_--;
          return intr;
        }
      }
      cp_async_depth_--;
      return std::nullopt;
    }

    bool is_atomic_op = op->op.same_as(tirx::atomic_add_op()) ||
                        op->op.same_as(tl::atomic_add_elem_op()) ||
                        op->op.same_as(tl::atomic_add_ret_elem_op()) ||
                        op->op.same_as(tl::atomic_addx2_elem_op()) ||
                        op->op.same_as(tl::atomic_addx2_ret_elem_op()) ||
                        op->op.same_as(tl::atomic_addx4_elem_op()) ||
                        op->op.same_as(tl::atomic_addx4_ret_elem_op()) ||
                        op->op.same_as(tl::atomic_load_elem_op()) ||
                        op->op.same_as(tl::atomic_store_elem_op()) ||
                        op->op.same_as(tl::atomic_or_elem_op()) ||
                        op->op.same_as(tl::atomic_max_elem_op()) ||
                        op->op.same_as(tl::atomic_max_ret_elem_op()) ||
                        op->op.same_as(tl::atomic_min_elem_op()) ||
                        op->op.same_as(tl::atomic_min_ret_elem_op());
    if (is_atomic_op) {
      if (!op->args.empty()) {
        atomic_dst_ptr_depth_++;
        if (auto intr = this->Visit(op->args[0])) {
          atomic_dst_ptr_depth_--;
          return intr;
        }
        atomic_dst_ptr_depth_--;
        for (size_t i = 1; i < op->args.size(); ++i) {
          TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->args[i]));
        }
      }
      return std::nullopt;
    }

    if (op->op.same_as(tirx::masked_load_op()) && op->args.size() >= 3U) {
      TensorVar tensor = op->args[0].as_or_throw<TensorVar>();
      ffi::Array<PrimExpr> indices;
      for (size_t i = 1; i + 1 < op->args.size(); ++i) {
        indices.push_back(op->args[i].as_or_throw<PrimExpr>());
      }
      RecordTensorAccess(tensor, indices, op->ty.as_or_throw<PrimType>(),
                         kRead);
      return ConstrVisitor::Visit_(op);
    }

    if (op->op.same_as(tirx::masked_store_op()) && op->args.size() >= 4U) {
      TensorVar tensor = op->args[0].as_or_throw<TensorVar>();
      PrimType val_ty = op->args[1].as_or_throw<PrimExpr>().ty();
      ffi::Array<PrimExpr> indices;
      for (size_t i = 2; i + 1 < op->args.size(); ++i) {
        indices.push_back(op->args[i].as_or_throw<PrimExpr>());
      }
      RecordTensorAccess(tensor, indices, val_ty, kWrite);
      return ConstrVisitor::Visit_(op);
    }

    if (op->op.same_as(tirx::address_of_op())) {
      ICHECK_EQ(op->args.size(), 1U);
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        TensorVar tensor = load->source.as_or_throw<TensorVar>();
        tensor_vars_.insert_or_assign(tensor.get(), tensor);
        PrimType dtype = tensor.dtype();
        MemoryScope scope = tensor.scope();
        const ffi::Array<PrimExpr> &shape = tensor.shape();
        ffi::Array<Range> buffer_ranges;
        ICHECK_EQ(shape.size(), load->indices.size());
        for (size_t i = 0; i < shape.size(); ++i) {
          PrimExpr min_idx =
              AddAliasElemOffset(tensor.get(), dtype, load->indices[i]);
          PrimExpr extent = MakeConst(shape[i].ty(), 1);
          buffer_ranges.push_back(Range::FromMinExtent(min_idx, extent));
        }
        if (Enabled(tensor.get(), scope)) {
          ICHECK(allow_append_);
          AccessEntry e;
          e.cset = GetConstrSet();
          e.threads = env_threads_;
          e.dtype = dtype;
          e.buffer = tensor;
          e.tensor_var = tensor;
          e.buffer_ranges = std::move(buffer_ranges);
          for (const PrimExpr &index : load->indices) {
            PrimExpr physical_index =
                AddAliasElemOffset(tensor.get(), dtype, index);
            e.touched.push_back(VectorIndexToIntSet(physical_index));
          }
          e.is_pointer_access = true;
          e.is_atomic = (atomic_dst_ptr_depth_ > 0);
          e.scope = scope;
          e.type = kRead;
          curr_stmt_.access.emplace_back(e);
          e.type = kWrite;
          curr_stmt_.access.emplace_back(std::move(e));
        }
        for (const PrimExpr &index : load->indices) {
          TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(index));
        }
        return std::nullopt;
      }
      return ConstrVisitor::Visit_(op);
    }

    if (op->op.same_as(tl::access_ptr()) && op->args.size() == 3U) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        TensorVar tensor = load->source.as_or_throw<TensorVar>();
        tensor_vars_.insert_or_assign(tensor.get(), tensor);
        MemoryScope scope = tensor.scope();
        PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
        const auto *flag = op->args[2].as<IntImmObj>();
        if (flag && Enabled(tensor.get(), scope)) {
          ICHECK(allow_append_);
          ffi::Array<PrimExpr> offsets = tensor.ty()->ElemOffset(load->indices);
          PrimExpr offset =
              offsets.empty() ? MakeConst(PrimType::Int(32), 0)
                              : AddAliasElemOffset(tensor.get(), tensor.dtype(),
                                                   offsets[0]);
          PrimExpr range_offset = offset;
          PrimExpr range_extent = extent;
          if (range_offset.ty() != range_extent.ty()) {
            PrimType wider =
                range_offset.ty().bits() >= range_extent.ty().bits()
                    ? range_offset.ty()
                    : range_extent.ty();
            if (range_offset.ty() != wider) {
              range_offset = prim::cast(range_offset, wider);
            }
            if (range_extent.ty() != wider) {
              range_extent = prim::cast(range_extent, wider);
            }
          }
          AccessEntry e;
          e.cset = GetConstrSet();
          e.threads = env_threads_;
          e.dtype = tensor.dtype();
          e.buffer = tensor;
          e.tensor_var = tensor;
          e.buffer_ranges = {Range::FromMinExtent(range_offset, range_extent)};
          e.is_pointer_access = true;
          e.is_atomic = (atomic_dst_ptr_depth_ > 0);
          e.touched = {sym::IntSet::FromRange(
              Range::FromMinExtent(range_offset, range_extent))};
          e.scope = scope;
          int64_t flag_val = IntImmVal(flag);
          if (flag_val & 1) {
            e.type = kRead;
            e.is_async_copy = (tma_depth_ > 0 || cp_async_depth_ > 0);
            curr_stmt_.access.emplace_back(e);
          }
          if (flag_val & 2) {
            e.type = kWrite;
            e.is_async_copy = (tma_depth_ > 0 || cp_async_depth_ > 0);
            curr_stmt_.access.emplace_back(e);
          }
        }
        for (const PrimExpr &index : load->indices) {
          TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(index));
        }
        TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->args[1]));
        return std::nullopt;
      }

      // Form 2: native pointer expr (tensor_data_ptr, ptr_byte_offset,
      // handle_add_byte_offset, reinterpret, or Var).
      UnpackedPointerExpr unpacked = UnpackPointerExpr(op->args[0]);
      if (unpacked.var.has_value()) {
        Var buffer_var = unpacked.var.value();
        if (auto tv = buffer_var.as<TensorVar>()) {
          tensor_vars_.insert_or_assign(buffer_var.get(), tv.value());
        }
        auto tv_it = tensor_vars_.find(buffer_var.get());
        ffi::Optional<PrimType> dtype_opt = GetPtrElementPrimType(op->ty);
        if ((!dtype_opt.has_value() || dtype_opt.value().IsVoid()) &&
            tv_it != tensor_vars_.end()) {
          dtype_opt = tv_it->second.dtype();
        }
        auto scope_opt = GetVarMemoryScope(buffer_var.get());
        PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
        const auto *flag = op->args[2].as<IntImmObj>();
        if (flag && dtype_opt.has_value() && !dtype_opt.value().IsVoid() &&
            scope_opt.has_value() &&
            Enabled(buffer_var.get(), scope_opt.value())) {
          ICHECK(allow_append_);
          PrimType dtype = dtype_opt.value();
          MemoryScope scope = scope_opt.value();
          PrimExpr raw_elem_offset =
              unpacked.has_byte_offset
                  ? ByteOffsetToElemOffset(unpacked.byte_offset, dtype)
                  : MakeConst(extent.ty(), 0);
          PrimExpr offset =
              AddAliasElemOffset(buffer_var.get(), dtype, raw_elem_offset);
          if (offset.ty() != extent.ty()) {
            PrimType wider = offset.ty().bits() >= extent.ty().bits()
                                 ? offset.ty()
                                 : extent.ty();
            if (offset.ty() != wider) {
              offset = prim::cast(offset, wider);
            }
            if (extent.ty() != wider) {
              extent = prim::cast(extent, wider);
            }
          }
          ffi::Array<Range> buffer_ranges;
          if (tv_it == tensor_vars_.end()) {
            buffer_ranges = {Range::FromMinExtent(offset, extent)};
          } else {
            const ffi::Array<PrimExpr> &buffer_shape = tv_it->second.shape();
            auto linear_to_indices = [](PrimExpr off,
                                        const ffi::Array<PrimExpr> &shape) {
              ffi::Array<PrimExpr> indices;
              PrimType index_dtype = off.ty();
              ICHECK(IsIntType(index_dtype) || IsUIntType(index_dtype))
                  << "Expected integer offset dtype in tl.access_ptr, got "
                  << index_dtype;
              PrimExpr remaining = std::move(off);
              for (size_t i = 0; i < shape.size(); ++i) {
                PrimExpr stride = MakeConst(index_dtype, 1);
                for (size_t j = i + 1; j < shape.size(); ++j) {
                  PrimExpr dim = shape[j];
                  if (dim.ty() != index_dtype) {
                    dim = prim::cast(dim, index_dtype);
                  }
                  stride = stride * dim;
                }
                PrimExpr idx = tvm::floordiv(remaining, stride);
                remaining = tvm::floormod(remaining, stride);
                indices.push_back(idx);
              }
              return indices;
            };
            ffi::Array<PrimExpr> start_indices =
                linear_to_indices(offset, buffer_shape);
            ffi::Array<PrimExpr> end_indices =
                linear_to_indices(offset + extent, buffer_shape);
            for (size_t i = 0; i < buffer_shape.size(); ++i) {
              buffer_ranges.push_back(Range::FromMinExtent(
                  start_indices[i], end_indices[i] - start_indices[i]));
            }
          }
          AccessEntry e;
          e.cset = GetConstrSet();
          e.threads = env_threads_;
          e.dtype = dtype;
          e.buffer = buffer_var;
          if (tv_it != tensor_vars_.end()) {
            e.tensor_var = tv_it->second;
          } else if (auto tv = buffer_var.as<TensorVar>()) {
            e.tensor_var = tv.value();
          }
          e.buffer_ranges = std::move(buffer_ranges);
          e.is_pointer_access = true;
          e.is_atomic = (atomic_dst_ptr_depth_ > 0);
          e.touched = {
              sym::IntSet::FromRange(Range::FromMinExtent(offset, extent))};
          e.scope = scope;
          int64_t flag_val = IntImmVal(flag);
          if (flag_val & 1) {
            e.type = kRead;
            e.is_async_copy = (tma_depth_ > 0 || cp_async_depth_ > 0);
            curr_stmt_.access.emplace_back(e);
          }
          if (flag_val & 2) {
            e.type = kWrite;
            e.is_async_copy = (tma_depth_ > 0 || cp_async_depth_ > 0);
            curr_stmt_.access.emplace_back(e);
          }
        }
      }
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->args[0]));
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->args[1]));
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->args[2]));
      return std::nullopt;
    }

    if (op->op.same_as(tirx::gpu_storage_sync_op()) ||
        op->op.same_as(tl::sync_thread_partial())) {
      ICHECK(allow_append_);
      const std::string s(op->args[0].as_or_throw<StringImm>()->value);
      if (s != "warp" && s != "cluster") {
        AccessEntry e;
        e.cset = GetConstrSet();
        e.threads = env_threads_;
        e.type = kSync;
        e.scope = MemoryScope::Get(s);
        curr_stmt_.access.emplace_back(std::move(e));
      }
      return std::nullopt;
    }

    if (op->op.same_as(tl::sync_grid())) {
      ICHECK(allow_append_);
      AccessEntry e;
      e.cset = GetConstrSet();
      e.threads = env_threads_;
      e.type = kSync;
      e.scope = sync_scope_;
      curr_stmt_.access.emplace_back(std::move(e));
      return std::nullopt;
    }

    return ConstrVisitor::Visit_(op);
  }

  void RegisterTensorVar(const TensorVar &tensor) {
    tensor_vars_.insert_or_assign(tensor.get(), tensor);
  }

  std::vector<AccessEntry> Summarize(std::vector<StmtEntry> seq,
                                     const ForObj *loop) {
    // Redirect all "shared.dyn" buffer accesses to the same buffer var
    // so that accesses across aliased dynamic smem buffers are planned
    // together.
    ffi::Optional<Var> shared_dyn_buf;
    for (StmtEntry &entry : seq) {
      for (AccessEntry &access : entry.access) {
        if (IsDynamicSharedScope(access.scope) && access.buffer.has_value()) {
          if (!shared_dyn_buf.has_value()) {
            shared_dyn_buf = access.buffer;
          } else {
            access.buffer = shared_dyn_buf;
          }
        }
      }
    }

    std::vector<AccessEntry> reads;
    std::vector<AccessEntry> writes;
    for (size_t i = 0; i < seq.size(); ++i) {
      const StmtEntry &s = seq[i];
      bool sync_before_stmt = (syncs_inserted_.count(s.stmt) != 0);
      if (sync_before_stmt) {
        reads.clear();
        writes.clear();
      }
      for (const AccessEntry &acc : s.access) {
        if (acc.type == kRead) {
          if (FindConflict(writes, acc, nullptr)) {
            sync_before_stmt = true;
            break;
          }
        } else if (acc.type == kWrite) {
          if (FindConflict(reads, acc, nullptr) ||
              FindConflict(writes, acc, nullptr)) {
            sync_before_stmt = true;
            break;
          }
        } else if (acc.type == kSync) {
          reads.clear();
          writes.clear();
        }
      }
      if (sync_before_stmt) {
        reads.clear();
        writes.clear();
      }
      for (const AccessEntry &acc : s.access) {
        if (acc.type == kRead) {
          reads.push_back(acc);
        } else if (acc.type == kWrite) {
          writes.push_back(acc);
        } else if (acc.type == kSync) {
          reads.clear();
          writes.clear();
        }
      }
      if (sync_before_stmt) {
        insert_syncs(s.stmt);
      }
    }

    if (loop != nullptr && !HasAtMostOneIteration(loop)) {
      bool has_read_in_scope = false;
      for (const StmtEntry &s : seq) {
        for (const AccessEntry &acc : s.access) {
          if (acc.type == kRead && acc.scope == sync_scope_) {
            has_read_in_scope = true;
            break;
          }
        }
        if (has_read_in_scope) {
          break;
        }
      }

      for (size_t i = 0; i < seq.size(); ++i) {
        const StmtEntry &s = seq[i];
        if (syncs_inserted_.count(s.stmt) != 0) {
          break;
        }
        if (reads.empty() && writes.empty()) {
          break;
        }
        bool need_loop_sync = false;
        for (const AccessEntry &acc : s.access) {
          if (acc.type == kRead) {
            if (FindConflict(writes, acc, loop)) {
              need_loop_sync = true;
              break;
            }
          } else if (acc.type == kWrite) {
            if (FindConflict(reads, acc, loop) ||
                FindConflict(writes, acc, loop)) {
              need_loop_sync = true;
              break;
            }
          } else if (acc.type == kSync) {
            reads.clear();
            writes.clear();
          }
        }
        if (need_loop_sync) {
          if (!has_read_in_scope) {
            insert_syncs(loop);
          } else {
            insert_syncs(s.stmt);
          }
          break;
        }
      }
    }

    int sync_count = 0;
    std::vector<AccessEntry> head, tail;
    AccessEntry esync;
    esync.cset = GetConstrSet();
    esync.threads = env_threads_;
    esync.type = kSync;
    esync.scope = sync_scope_;

    for (const StmtEntry &s : seq) {
      if (syncs_inserted_.count(s.stmt)) {
        if (sync_count != 0) {
          tail.clear();
        } else {
          head.push_back(esync);
        }
        ++sync_count;
      }
      for (const AccessEntry &acc : s.access) {
        if (acc.type == kSync) {
          if (sync_count != 0) {
            tail.clear();
          } else {
            head.push_back(esync);
          }
          ++sync_count;
        } else {
          if (sync_count != 0) {
            tail.push_back(acc);
          } else {
            head.push_back(acc);
          }
        }
      }
    }
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
  }

  std::unordered_set<const ffi::Object *> syncs_inserted_;

private:
  ConditionThreadProperty AnalyzeExprProperty(const PrimExpr &expr) const {
    AnalyzerContext analyzer;
    GetConstrSet().Populate(analyzer);
    auto checker = ffi::make_object<ConditionThreadPropertyChecker>(
        &analyzer, env_threads_, let_var_properties_, warp_size_);
    return checker->AnalyzeExpr(expr);
  }

  bool Enabled(const VarObj *buf, const MemoryScope &scope) const {
    (void)buf;
    return in_device_env_ && scope == sync_scope_;
  }

  void insert_syncs(const ffi::Object *obj) { syncs_inserted_.insert(obj); }

  bool PointerAccessIsDisjoint(const AccessEntry &lhs, const AccessEntry &rhs) {
    if (lhs.touched.size() != 1U || rhs.touched.size() != 1U) {
      return false;
    }
    if (!lhs.touched[0].HasLowerBound() || !lhs.touched[0].HasUpperBound() ||
        !rhs.touched[0].HasLowerBound() || !rhs.touched[0].HasUpperBound()) {
      return false;
    }
    ConstrSet prev_cset{lhs.cset};
    ConstrSet curr_cset{rhs.cset};
    AnalyzerContext analyzer;

    PrimExpr lhs_min = analyzer.Simplify(lhs.touched[0].min());
    PrimExpr lhs_max = analyzer.Simplify(lhs.touched[0].max());
    PrimExpr rhs_min = analyzer.Simplify(rhs.touched[0].min());
    PrimExpr rhs_max = analyzer.Simplify(rhs.touched[0].max());
    for (const PrimExpr &bound : {lhs_min, lhs_max, rhs_min, rhs_max}) {
      if (!IsIntType(bound.ty()) && !IsUIntType(bound.ty())) {
        return false;
      }
    }

    auto prev_tvars = ExtractThreadIdxVars(lhs.threads);
    auto curr_tvars = ExtractThreadIdxVars(rhs.threads);
    static const char *kPrevNames[] = {"tx1", "ty1", "tz1"};
    static const char *kCurrNames[] = {"tx2", "ty2", "tz2"};
    ffi::Map<Var, PrimExpr> prev_sub, curr_sub;
    for (size_t idx = 0; idx < 3; ++idx) {
      if (prev_tvars[idx].has_value()) {
        const Var &v = prev_tvars[idx].value();
        prev_sub.Set(v,
                     PrimVar(kPrevNames[idx], v->ty.as_or_throw<PrimType>()));
      }
      if (curr_tvars[idx].has_value()) {
        const Var &v = curr_tvars[idx].value();
        curr_sub.Set(v,
                     PrimVar(kCurrNames[idx], v->ty.as_or_throw<PrimType>()));
      }
    }

    prev_cset = prev_cset.RenameFrom("<PREV>", prev_sub, std::nullopt,
                                     /*rename_ranges=*/false);
    curr_cset = curr_cset.RenameFrom("<CURR>", curr_sub, std::nullopt,
                                     /*rename_ranges=*/false);
    lhs_min = detail::SubstituteVarsInPrimExpr(lhs_min, prev_sub);
    lhs_max = detail::SubstituteVarsInPrimExpr(lhs_max, prev_sub);
    rhs_min = detail::SubstituteVarsInPrimExpr(rhs_min, curr_sub);
    rhs_max = detail::SubstituteVarsInPrimExpr(rhs_max, curr_sub);
    prev_cset.ToConstraints()
        .Merge(curr_cset.ToConstraints())
        .Populate(analyzer);

    if (analyzer.CanProve(lhs_max < rhs_min,
                          sym::ProofStrength::kSymbolicBound)) {
      return true;
    }
    if (analyzer.CanProve(rhs_max < lhs_min,
                          sym::ProofStrength::kSymbolicBound)) {
      return true;
    }
    return false;
  }

  bool HasAtMostOneIteration(const ForObj *loop) const {
    if (loop == nullptr) {
      return false;
    }
    PrimExpr full_extent = Range::GetExtentFromBeginEnd(loop->begin, loop->end);
    PrimExpr step = loop->step;
    AnalyzerContext analyzer;
    GetConstrSet().Populate(analyzer);
    return analyzer.CanProve(
        prim::Or(full_extent <= MakeZero(full_extent.ty()),
                 prim::And(step > MakeZero(step.ty()), full_extent <= step)));
  }

  bool FindConflict(const AccessEntry &prev, const AccessEntry &curr,
                    const ForObj *loop) {
    if (HasAtMostOneIteration(loop)) {
      return false;
    }
    if (prev.type == kWrite && curr.type == kWrite && prev.is_async_copy &&
        curr.is_async_copy) {
      return false;
    }
    if (!prev.buffer.has_value() || !curr.buffer.has_value() ||
        !prev.buffer.value().same_as(curr.buffer.value())) {
      return false;
    }
    if (prev.is_atomic && curr.is_atomic) {
      return false;
    }
    if (prev.buffer_indices.size() != curr.buffer_indices.size()) {
      return true;
    }
    if (prev.is_pointer_access || curr.is_pointer_access) {
      if (prev.is_pointer_access && curr.is_pointer_access &&
          PointerAccessIsDisjoint(prev, curr)) {
        return false;
      }
      return true;
    }

    ffi::Map<Var, PrimExpr> loop_shift_sub;
    ffi::Optional<PrimExpr> adjusted_extent;
    if (loop != nullptr) {
      PrimExpr step = loop->step;
      loop_shift_sub.Set(loop->var, loop->var.as_or_throw<PrimExpr>() + step);
      PrimExpr full_extent =
          Range::GetExtentFromBeginEnd(loop->begin, loop->end);
      adjusted_extent = full_extent - step;
    }

    bool has_same_index = true;
    for (size_t i = 0; i < prev.buffer_indices.size(); ++i) {
      const PrimExpr &prev_indice = prev.buffer_indices[i];
      PrimExpr curr_indice = curr.buffer_indices[i];
      if (loop != nullptr) {
        curr_indice =
            detail::SubstituteVarsInPrimExpr(curr_indice, loop_shift_sub);
      }
      if (!prim::ExprDeepEqual()(prev_indice, curr_indice)) {
        has_same_index = false;
        break;
      }
    }

    bool same_index_means_same_byte =
        ElemBytes(prev.dtype) == ElemBytes(curr.dtype);
    if (has_same_index && same_index_means_same_byte) {
      PrimExpr prev_constr = prev.cset.ToConjunction();
      PrimExpr curr_constr = curr.cset.ToConjunction();

      AnalyzerContext analyzer;
      for (const ThreadAxis &iv : prev.threads) {
        analyzer.Bind(iv.var, iv.dom);
      }
      if (loop != nullptr) {
        analyzer.Bind(loop->var, Range::FromMinExtent(loop->begin,
                                                      adjusted_extent.value()));
      }
      bool prev_implies_curr = analyzer.Sync()->z3_prover.CanProve(
          prim::Or(prim::Not(prev_constr), curr_constr));
      bool curr_implies_prev = analyzer.Sync()->z3_prover.CanProve(
          prim::Or(prim::Not(curr_constr), prev_constr));
      if (prev_implies_curr && curr_implies_prev) {
        return false;
      }
    }

    bool range_is_overlap = true;
    auto prev_tvars = ExtractThreadIdxVars(prev.threads);
    auto curr_tvars = ExtractThreadIdxVars(curr.threads);

    for (size_t i = 0; i < prev.buffer_indices.size(); ++i) {
      int64_t prev_bytes = ElemBytes(prev.dtype);
      int64_t curr_bytes = ElemBytes(curr.dtype);

      const PrimExpr &prev_indice = prev.buffer_indices[i];
      PrimExpr curr_indice = curr.buffer_indices[i];
      if (loop != nullptr) {
        curr_indice =
            detail::SubstituteVarsInPrimExpr(curr_indice, loop_shift_sub);
      }

      PrimExpr prev_indice_bytes =
          prev_indice * MakeConst(ElementOf(prev_indice.ty()), prev_bytes);
      PrimExpr curr_indice_bytes =
          curr_indice * MakeConst(ElementOf(curr_indice.ty()), curr_bytes);

      ConstrSet prev_cset{prev.cset};
      ConstrSet curr_cset{curr.cset};
      AnalyzerContext analyzer;

      if (loop != nullptr) {
        analyzer.Bind(loop->var, Range::FromMinExtent(loop->begin,
                                                      adjusted_extent.value()));
      }

      bool is_same_iteration_waw =
          loop == nullptr && prev.type == kWrite && curr.type == kWrite;
      bool use_distinct_threads =
          prev.type != curr.type || is_same_iteration_waw;

      PrimExpr thread_condition = IntImm::Bool(false);
      ffi::Map<Var, PrimExpr> prev_sub, curr_sub;
      static const char *kThreadNames[] = {"tx", "ty", "tz"};
      for (size_t idx = 0; idx < 3; ++idx) {
        if (!prev_tvars[idx].has_value() || !curr_tvars[idx].has_value()) {
          continue;
        }
        const Var &old_prev_var = prev_tvars[idx].value();
        const Var &old_curr_var = curr_tvars[idx].value();
        PrimType ty = old_prev_var->ty.as_or_throw<PrimType>();
        if (!use_distinct_threads) {
          PrimVar shared_var(kThreadNames[idx], ty);
          prev_sub.Set(old_prev_var, shared_var);
          curr_sub.Set(old_curr_var, shared_var);
        } else {
          PrimVar prev_var(std::string(kThreadNames[idx]) + "1", ty);
          PrimVar curr_var(std::string(kThreadNames[idx]) + "2", ty);
          thread_condition = prim::Or(thread_condition, prev_var != curr_var);
          prev_sub.Set(old_prev_var, prev_var);
          curr_sub.Set(old_curr_var, curr_var);
        }
      }
      if (use_distinct_threads) {
        analyzer.EnterConstraint(thread_condition);
      }
      if (use_distinct_threads || loop != nullptr) {
        prev_cset = prev_cset.RenameFrom("<PREV>", prev_sub, std::nullopt,
                                         /*rename_ranges=*/false);
        curr_cset = curr_cset.RenameFrom("<CURR>", curr_sub, std::nullopt,
                                         /*rename_ranges=*/false);
      } else {
        prev_cset = prev_cset.Substitute(prev_sub);
        curr_cset = curr_cset.Substitute(curr_sub);
      }
      prev_cset.ToConstraints()
          .Merge(curr_cset.ToConstraints())
          .Populate(analyzer);

      bool provably_disjoint = false;
      prev_indice_bytes = analyzer.Simplify(
          detail::SubstituteVarsInPrimExpr(prev_indice_bytes, prev_sub));
      curr_indice_bytes = analyzer.Simplify(
          detail::SubstituteVarsInPrimExpr(curr_indice_bytes, curr_sub));

      prev_indice_bytes = analyzer.Simplify(
          ScalarizeVectorIndex(prev_indice_bytes, "prev_idx", analyzer));
      curr_indice_bytes = analyzer.Simplify(
          ScalarizeVectorIndex(curr_indice_bytes, "curr_idx", analyzer));

      if (prev_indice_bytes.ty().IsScalar() &&
          curr_indice_bytes.ty().IsScalar()) {
        if (prev_indice_bytes.ty() != curr_indice_bytes.ty()) {
          if (prev_indice_bytes.ty().bits() < curr_indice_bytes.ty().bits()) {
            prev_indice_bytes =
                prim::cast(prev_indice_bytes, curr_indice_bytes.ty());
          } else {
            curr_indice_bytes =
                prim::cast(curr_indice_bytes, prev_indice_bytes.ty());
          }
        }
        ICHECK(prev_indice_bytes.ty() == curr_indice_bytes.ty());
        provably_disjoint =
            analyzer.CanProve(prev_indice_bytes != curr_indice_bytes);
      } else {
        try {
          if (prev.touched[i].HasLowerBound() &&
              prev.touched[i].HasUpperBound() &&
              curr.touched[i].HasLowerBound() &&
              curr.touched[i].HasUpperBound()) {
            PrimExpr pmin = prev.touched[i].min();
            PrimExpr pmax = prev.touched[i].max();
            PrimExpr cmin = curr.touched[i].min();
            PrimExpr cmax = curr.touched[i].max();
            auto prev_min = analyzer.Simplify(detail::SubstituteVarsInPrimExpr(
                pmin * MakeConst(pmin.ty(), prev_bytes), prev_sub));
            auto prev_max = analyzer.Simplify(detail::SubstituteVarsInPrimExpr(
                pmax * MakeConst(pmax.ty(), prev_bytes), prev_sub));
            auto curr_min = analyzer.Simplify(detail::SubstituteVarsInPrimExpr(
                cmin * MakeConst(cmin.ty(), curr_bytes), curr_sub));
            auto curr_max = analyzer.Simplify(detail::SubstituteVarsInPrimExpr(
                cmax * MakeConst(cmax.ty(), curr_bytes), curr_sub));
            provably_disjoint = analyzer.CanProve(analyzer.Simplify(
                prim::Or(prev_min > curr_max, curr_min > prev_max)));
          }
        } catch (const std::exception &) {
          sym::ConstIntBound prev_bound =
              analyzer.ConstIntBound(prev_indice_bytes);
          sym::ConstIntBound curr_bound =
              analyzer.ConstIntBound(curr_indice_bytes);
          if ((prev_bound->min_value) > (curr_bound->max_value) ||
              (curr_bound->min_value) > (prev_bound->max_value)) {
            range_is_overlap = false;
            break;
          }
        }
      }

      if (provably_disjoint) {
        range_is_overlap = false;
        break;
      }
    }
    return range_is_overlap;
  }

  bool FindConflict(const std::vector<AccessEntry> &prev,
                    const AccessEntry &curr, const ForObj *loop) {
    for (const AccessEntry &x : prev) {
      if (FindConflict(x, curr, loop)) {
        return true;
      }
    }
    return false;
  }

  bool allow_append_{false};
  bool in_device_env_{false};
  int tma_depth_{0};
  int cp_async_depth_{0};
  int atomic_dst_ptr_depth_{0};
  StmtEntry curr_stmt_;
  std::vector<ThreadAxis> env_threads_;
  std::unordered_map<const VarObj *, ConditionThreadProperty>
      let_var_properties_;
  std::unordered_map<const VarObj *, TensorVar> tensor_vars_;
  MemoryScope sync_scope_;
  int warp_size_;
};

struct RegionScopedThreadSyncMutator : public StmtExprMutator {
  std::string target_block_name;
  MemoryScope scope;
  int warp_size;
  std::vector<TensorVar> outer_tensors;

  RegionScopedThreadSyncMutator(std::string target_block_name,
                                MemoryScope scope, int warp_size,
                                std::vector<TensorVar> params)
      : target_block_name(std::move(target_block_name)),
        scope(std::move(scope)), warp_size(warp_size),
        outer_tensors(std::move(params)) {}

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 InplaceMode inplace_mode) final {
    if (auto tv = op->var.as<TensorVar>()) {
      outer_tensors.push_back(tv.value());
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 InplaceMode inplace_mode) final {
    if (op->op.same_as(tl::region_op::code_block()) && op->attrs.defined()) {
      if (auto name_opt = op->attrs->dict.Get(tl::kBlockNameAttr)) {
        if (auto name = name_opt.value().try_cast<ffi::String>();
            name.has_value() && name.value() == target_block_name) {
          auto planner =
              ffi::make_object<TileLangThreadSyncPlanner>(scope, warp_size);
          for (const TensorVar &tv : outer_tensors) {
            planner->RegisterTensorVar(tv);
          }
          Stmt body = op->body;
          planner->Visit(body);
          auto inserter = ffi::make_object<ThreadSyncInserter>(
              scope, planner->syncs_inserted_);
          body = inserter->Apply(std::move(body));
          SeqStmt seq = body.as<SeqStmt>().value_or(SeqStmt({std::move(body)}));
          if (seq.same_as(op->body)) {
            return ffi::Unchanged();
          }
          return Stmt(RegionStmt(op->op, op->args, op->body_params, op->attrs,
                                 std::move(seq), op->result_vars, op->loc));
        }
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }
};

} // namespace

tirx::Function TileLangThreadSync(tirx::Function func,
                                  const std::vector<MemoryScope> &sync_scopes,
                                  const ThreadSyncOptions &opts) {
  if (sync_scopes.empty()) {
    return func;
  }
  Stmt stmt = func->body;
  int warp_size = 32;
  if (auto target = func->GetAttr(tvm::attr::kTarget); target.has_value()) {
    warp_size = static_cast<int>(
        target.value()->GetAttr<int64_t>("thread_warp_size").value_or(32));
  }
  for (const MemoryScope &sync_scope : sync_scopes) {
    if (!opts.region_block_name.empty()) {
      std::vector<TensorVar> params;
      for (const Var &param : func->params) {
        if (auto tv = param.as<TensorVar>()) {
          params.push_back(tv.value());
        }
      }
      auto mutator = ffi::make_object<RegionScopedThreadSyncMutator>(
          opts.region_block_name, sync_scope, warp_size, std::move(params));
      stmt =
          mutator->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
      continue;
    }
    if (IsStaticSharedScope(sync_scope)) {
      auto wait_inserter =
          ffi::make_object<ThreadSyncAfterWaitGroupInserter>(sync_scope);
      stmt = wait_inserter->Mutate(stmt, InplaceMode::kDisallow)
                 .ValueOrUnchanged(stmt);
    }
    auto planner =
        ffi::make_object<TileLangThreadSyncPlanner>(sync_scope, warp_size);
    for (const Var &param : func->params) {
      if (auto tv = param.as<TensorVar>()) {
        planner->RegisterTensorVar(tv.value());
      }
    }
    planner->Visit(stmt);
    auto inserter = ffi::make_object<ThreadSyncInserter>(
        sync_scope, planner->syncs_inserted_);
    stmt = inserter->Apply(std::move(stmt));
  }
  if (opts.enable_partial_sync) {
    stmt = ThreadPartialSyncRewriter::Rewrite(std::move(stmt), warp_size);
  }
  func.CopyOnWrite()->body = std::move(stmt);
  return func;
}

namespace transform {

tvm::transform::Pass ThreadSync(
    const ffi::Variant<ffi::String, ffi::Array<ffi::String>> &storage_scope) {
  ffi::Array<ffi::String> storage_scopes;
  if (auto scope = storage_scope.as<ffi::String>()) {
    storage_scopes.push_back(scope.value());
  } else {
    storage_scopes = storage_scope.get<ffi::Array<ffi::String>>();
  }

  std::vector<MemoryScope> sync_scopes;
  for (const ffi::String &scope : storage_scopes) {
    MemoryScope sync_scope = MemoryScope::Get(scope);
    if (!IsGlobalScope(sync_scope)) {
      sync_scopes.push_back(std::move(sync_scope));
    }
  }
  auto pass_func =
      [sync_scopes = std::move(sync_scopes)](tirx::Function f, IRModule m,
                                             tvm::transform::PassContext ctx) {
        (void)m;
        if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
          return f;
        }
        bool disable_syncthreads =
            ctx->GetConfig<bool>(kDisableThreadStorageSync).value_or(false);
        if (disable_syncthreads) {
          return f;
        }
        return tl::TileLangThreadSync(std::move(f), sync_scopes);
      };
  return tirx::transform::CreateFunctionPass(pass_func, 0, "tl.ThreadSync");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.ThreadSync", ThreadSync);
}

} // namespace transform
} // namespace tl
} // namespace tvm
