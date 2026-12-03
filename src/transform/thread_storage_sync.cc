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
#include "./common/constr_visitor.h"
#include "./common/thread_sync_types.h"
#include "arith/ir_mutator_with_analyzer.h"
#include "common/attr.h"
#include "cuda/op/builtin.h"
#include "runtime/thread_storage_scope.h"
#include "support/check.h"
#include "tir/transforms/ir_utils.h"
#include "tvm/ir/expr.h"
#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <tvm/arith/analyzer.h>
#include <tvm/arith/int_set.h>
#include <tvm/ffi/container/variant.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/cast.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
using arith::IRMutatorWithAnalyzer;
using runtime::StorageRank;
using runtime::StorageScope;

// Similar to ThreadSyncAfterWaitQueueInserter, but for explicit cp.async
// synchronization intrinsics (ptx_wait_group).
//
// In TileLang, cp.async copies may be lowered to explicit ptx_cp_async +
// ptx_commit_group, and pipelining can move ptx_wait_group away from the copy
// statement it originally guarded. tvm_storage_sync barriers inserted by
// ThreadSyncPlanner are based on memory conflicts and may end up *before* the
// wait_group, which is incorrect for cp.async because __syncthreads() does not
// wait for outstanding asynchronous copies.
//
// Correct usage requires:
//   ptx_wait_group(N);
//   tvm_storage_sync("shared");   // __syncthreads()
// before any cross-thread consumption of the shared memory written by cp.async.
//
// This rewriter conservatively inserts a shared-memory storage sync
// immediately after every ptx_wait_group statement unless an identical sync
// already follows.
class ThreadSyncAfterWaitGroupInserter : public StmtExprMutator {
public:
  explicit ThreadSyncAfterWaitGroupInserter(StorageScope sync_scope)
      : sync_scope_(std::move(sync_scope)) {}

  Stmt VisitStmt_(const SeqStmtNode *op) final {
    Array<Stmt> visited;
    visited.reserve(op->seq.size());
    for (const Stmt &stmt : op->seq) {
      visited.push_back(this->VisitStmt(stmt));
    }

    Array<Stmt> rewritten;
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
          rewritten.push_back(MakeStorageSyncStmt());
        }
      }
    }

    if (rewritten.empty()) {
      return Evaluate(0);
    }
    if (rewritten.size() == 1) {
      return rewritten[0];
    }
    return SeqStmt(rewritten);
  }

private:
  StorageScope sync_scope_;

  Stmt MakeStorageSyncStmt() const {
    return Evaluate(Call(DataType::Int(32), builtin::tvm_storage_sync(),
                         {StringImm(sync_scope_.to_string())}));
  }

  bool IsWaitGroupStmt(const Stmt &stmt) const {
    if (stmt.as<BindNode>()) {
      return false;
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      return IsWaitGroupStmt(attr->body);
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      if (seq->seq.size() == 1) {
        return IsWaitGroupStmt(seq->seq[0]);
      }
      return false;
    }
    if (const auto *block = stmt.as<SBlockNode>()) {
      return IsWaitGroupStmt(block->body);
    }
    if (const auto *realize = stmt.as<SBlockRealizeNode>()) {
      if (is_one(realize->predicate)) {
        return IsWaitGroupStmt(realize->block->body);
      }
      return false;
    }
    if (const auto *iff = stmt.as<IfThenElseNode>()) {
      if (!iff->else_case.defined()) {
        return IsWaitGroupStmt(iff->then_case);
      }
      return false;
    }

    const auto *eval = stmt.as<EvaluateNode>();
    if (!eval) {
      return false;
    }
    const auto *call = eval->value.as<CallNode>();
    if (!call) {
      return false;
    }
    return call->op.same_as(builtin::ptx_wait_group());
  }

  bool IsStorageSyncStmt(const Stmt &stmt) const {
    if (stmt.as<BindNode>()) {
      return false;
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      return IsStorageSyncStmt(attr->body);
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      if (seq->seq.size() == 1) {
        return IsStorageSyncStmt(seq->seq[0]);
      }
      return false;
    }
    if (const auto *block = stmt.as<SBlockNode>()) {
      return IsStorageSyncStmt(block->body);
    }
    if (const auto *realize = stmt.as<SBlockRealizeNode>()) {
      if (is_one(realize->predicate)) {
        return IsStorageSyncStmt(realize->block->body);
      }
      return false;
    }
    if (const auto *iff = stmt.as<IfThenElseNode>()) {
      if (!iff->else_case.defined()) {
        return IsStorageSyncStmt(iff->then_case);
      }
      return false;
    }

    const auto *eval = stmt.as<EvaluateNode>();
    if (!eval) {
      return false;
    }
    const auto *call = eval->value.as<CallNode>();
    if (!call) {
      return false;
    }
    if (!call->op.same_as(builtin::tvm_storage_sync())) {
      return false;
    }
    if (call->args.size() != 1) {
      return false;
    }
    const auto *scope = call->args[0].as<StringImmNode>();
    if (!scope) {
      return false;
    }
    return scope->value == sync_scope_.to_string();
  }
};

class ThreadSyncInserter : public StmtExprMutator {
public:
  ThreadSyncInserter(StorageScope sync_scope,
                     const std::unordered_set<const Object *> &syncs)
      : sync_scope_(std::move(sync_scope)), syncs_(syncs) {}

  Stmt VisitStmt(const Stmt &stmt) final {
    if (syncs_.empty())
      return stmt;
    if (syncs_.count(stmt.get())) {
      Stmt barrier =
          Evaluate(Call(DataType::Int(32), builtin::tvm_storage_sync(),
                        {StringImm(sync_scope_.to_string())}));
      // Mutate after query, to avoid stmt change.
      auto ret = StmtExprMutator::VisitStmt(stmt);
      ret = SeqStmt({barrier, ret});
      return ret;
    } else {
      return StmtExprMutator::VisitStmt(stmt);
    }
  }

private:
  // data structure.
  StorageScope sync_scope_;
  const std::unordered_set<const Object *> &syncs_;
};

namespace {

PrimExpr MakeLinearThreadId(const Array<IterVar> &thread_vars) {
  DataType index_dtype = DataType::Int(64);
  PrimExpr linear_thread_id = make_const(index_dtype, 0);
  PrimExpr stride = make_const(index_dtype, 1);
  static const char *kThreadTags[] = {"threadIdx.x", "threadIdx.y",
                                      "threadIdx.z"};
  for (const char *thread_tag : kThreadTags) {
    for (const auto &iv : thread_vars) {
      if (iv->thread_tag != thread_tag)
        continue;
      PrimExpr index = Cast(index_dtype, iv->var - iv->dom->min);
      linear_thread_id = linear_thread_id + index * stride;
      stride = stride * Cast(index_dtype, iv->dom->extent);
      break;
    }
  }
  return linear_thread_id;
}

using SyncConstraintMap = std::unordered_map<Call, std::vector<ConstrSet>,
                                             ObjectPtrHash, ObjectPtrEqual>;

class SyncConstraintCollector : public ConstrVisitor {
public:
  static SyncConstraintMap Collect(const Stmt &stmt) {
    SyncConstraintCollector collector;
    collector(stmt);
    return std::move(collector.constraints_);
  }

private:
  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::tvm_storage_sync()) && op->args.size() == 1) {
      // A shared Call node can occur under different predicates. Keep every
      // occurrence so that proving one context cannot authorize another.
      constraints_[GetRef<Call>(op)].push_back(GetConstrSet());
    }
    ConstrVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const SBlockNode *op) final {
    size_t old_size = constr_stack_.size();
    for (const IterVar &iv : op->iter_vars) {
      constr_stack_.emplace_back(iv->var, iv->dom);
    }
    ConstrVisitor::VisitStmt_(op);
    constr_stack_.resize(old_size);
  }

  void VisitStmt_(const SBlockRealizeNode *op) final {
    auto guard = MakeGuard(op->predicate);
    ConstrVisitor::VisitStmt_(op);
  }

  SyncConstraintMap constraints_;
};

} // namespace

class ThreadPartialSyncRewriter : public IRMutatorWithAnalyzer {
public:
  static Stmt Rewrite(Stmt stmt, int warp_size = 32) {
    arith::Analyzer analyzer;
    ThreadPartialSyncRewriter rewriter(&analyzer, warp_size);
    rewriter.sync_constraints_ = SyncConstraintCollector::Collect(stmt);
    // Reserve ids from earlier ThreadSync invocations and explicit partial
    // syncs. Reusing one for a disjoint thread range would let the two groups
    // complete each other's barrier phases.
    PostOrderVisit(stmt, [&rewriter](const ObjectRef &node) {
      const auto *call = node.as<CallNode>();
      if (call && call->op.same_as(builtin::tvm_storage_sync()) &&
          call->args.size() == 3) {
        if (const auto *id = call->args[1].as<IntImmNode>()) {
          rewriter.used_barrier_ids_.insert(static_cast<size_t>(id->value));
        }
      }
    });
    return rewriter(std::move(stmt));
  }

private:
  // Thread bounds, participant count, scope, and optional exact warp mask
  // identify a barrier. Proven pure dense or warp-mask groups use an empty
  // scope to allow reuse across storage scopes; warp-mask groups canonicalize
  // their bounds so equivalent sparse predicates share one ID while disjoint
  // groups with identical bounds and counts stay isolated.
  using BarrierKey = std::tuple<std::array<int64_t, 6>, size_t, std::string,
                                std::optional<uint64_t>>;

  struct BlockDomain {
    std::array<int64_t, 3> mins;
    std::array<int64_t, 3> extents;
    size_t total_threads;
  };

  explicit ThreadPartialSyncRewriter(arith::Analyzer *analyzer, int warp_size)
      : IRMutatorWithAnalyzer(analyzer), warp_size_(warp_size) {}

  Stmt VisitStmt_(const EvaluateNode *op) final {
    const CallNode *call = nullptr;
    if (op->value->IsInstance<CallNode>()) {
      call = op->value.as<CallNode>();
      if (call->op.same_as(builtin::tvm_storage_sync())) {
        const auto &args = call->args;
        ICHECK(!args.empty());
        const auto *scope_node = args[0].as<StringImmNode>();
        ICHECK(scope_node != nullptr);
        const std::string &scope = scope_node->value;

        if (args.size() != 1 || (scope != "shared" && scope != "shared.dyn")) {
          return IRMutatorWithAnalyzer::VisitStmt_(op);
        }

        return ProcessSharedSync_(GetRef<Call>(call), scope);
      }
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  static bool IsPureValueBuiltin_(const CallNode *call) {
    return call->op.same_as(builtin::likely()) ||
           call->op.same_as(builtin::if_then_else()) ||
           call->op.same_as(builtin::bitwise_and()) ||
           call->op.same_as(builtin::bitwise_or()) ||
           call->op.same_as(builtin::bitwise_xor()) ||
           call->op.same_as(builtin::bitwise_not()) ||
           call->op.same_as(builtin::shift_left()) ||
           call->op.same_as(builtin::shift_right());
  }

  static bool HasOpaqueCall_(const PrimExpr &expr) {
    bool has_opaque = false;
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      if (const auto *call = node.as<CallNode>()) {
        if (!IsPureValueBuiltin_(call)) {
          has_opaque = true;
        }
      }
    });
    return has_opaque;
  }

  static bool MentionsAnyVar_(
      const PrimExpr &expr,
      const std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> &vars) {
    bool found = false;
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      if (const auto *var = node.as<VarNode>()) {
        if (vars.count(GetRef<Var>(var))) {
          found = true;
        }
      }
    });
    return found;
  }

  std::optional<BlockDomain> TryGetBlockDomain_() const {
    std::array<IterVar, 3> thread_vars{tx_, ty_, tz_};
    BlockDomain domain{{0, 0, 0}, {1, 1, 1}, 1};
    for (size_t i = 0; i < thread_vars.size(); ++i) {
      const IterVar &iv = thread_vars[i];
      if (!analyzer_->const_int_bound.IsBound(iv->var) || !iv->dom.defined()) {
        continue;
      }
      const auto *min_node = iv->dom->min.as<IntImmNode>();
      const auto *ext_node = iv->dom->extent.as<IntImmNode>();
      if (min_node == nullptr || ext_node == nullptr || ext_node->value <= 0) {
        return std::nullopt;
      }
      domain.mins[i] = min_node->value;
      domain.extents[i] = ext_node->value;
      domain.total_threads *= static_cast<size_t>(ext_node->value);
    }
    return domain;
  }

  struct DenseWarpMaskResult {
    enum class Status { kExactMask, kUnavailable, kSplitsWarp } status;
    uint64_t mask = 0;
    size_t split_warp = 0;
  };

  DenseWarpMaskResult
  TryComputeDenseWarpMask_(const std::array<arith::ConstIntBound, 3> &bounds,
                           const BlockDomain &domain) const {
    if (warp_size_ <= 0 || domain.total_threads % warp_size_ != 0) {
      return {DenseWarpMaskResult::Status::kUnavailable};
    }
    size_t num_warps = domain.total_threads / warp_size_;
    if (num_warps == 0 || num_warps > 64) {
      return {DenseWarpMaskResult::Status::kUnavailable};
    }
    std::array<IterVar, 3> thread_vars{tx_, ty_, tz_};
    std::array<int64_t, 3> box_min{0, 0, 0};
    std::array<int64_t, 3> box_max{0, 0, 0};
    for (size_t i = 0; i < 3; ++i) {
      if (analyzer_->const_int_bound.IsBound(thread_vars[i]->var)) {
        if (bounds[i]->min_value < domain.mins[i] ||
            bounds[i]->max_value >= domain.mins[i] + domain.extents[i] ||
            bounds[i]->min_value > bounds[i]->max_value) {
          return {DenseWarpMaskResult::Status::kUnavailable};
        }
        box_min[i] = bounds[i]->min_value - domain.mins[i];
        box_max[i] = bounds[i]->max_value - domain.mins[i];
      }
    }
    std::array<int, 64> warp_counts{};
    for (int64_t z = box_min[2]; z <= box_max[2]; ++z) {
      for (int64_t y = box_min[1]; y <= box_max[1]; ++y) {
        for (int64_t x = box_min[0]; x <= box_max[0]; ++x) {
          size_t tid = static_cast<size_t>(x + domain.extents[0] *
                                                   (y + domain.extents[1] * z));
          warp_counts[tid / warp_size_]++;
        }
      }
    }
    uint64_t mask = 0;
    for (size_t w = 0; w < num_warps; ++w) {
      if (warp_counts[w] == warp_size_) {
        mask |= (uint64_t{1} << w);
      } else if (warp_counts[w] != 0) {
        return {DenseWarpMaskResult::Status::kSplitsWarp, 0, w};
      }
    }
    return {DenseWarpMaskResult::Status::kExactMask, mask, 0};
  }

  static PrimExpr ConjoinExprs_(const Array<PrimExpr> &exprs) {
    ICHECK(!exprs.empty());
    PrimExpr conj = exprs[0];
    for (size_t i = 1; i < exprs.size(); ++i) {
      conj = tirx::And(conj, exprs[i]);
    }
    return conj;
  }

  Map<Var, PrimExpr> MakeThreadSub_(size_t tid,
                                    const BlockDomain &domain) const {
    int64_t x = domain.mins[0] + static_cast<int64_t>(tid % domain.extents[0]);
    int64_t y =
        domain.mins[1] +
        static_cast<int64_t>((tid / domain.extents[0]) % domain.extents[1]);
    int64_t z =
        domain.mins[2] +
        static_cast<int64_t>(tid / (domain.extents[0] * domain.extents[1]));
    return Map<Var, PrimExpr>{
        {tx_->var, make_const(tx_->var.dtype(), x)},
        {ty_->var, make_const(ty_->var.dtype(), y)},
        {tz_->var, make_const(tz_->var.dtype(), z)},
    };
  }

  bool ProveConditionUniformity_(const PrimExpr &conj,
                                 const std::vector<Constr> &uniform_ranges,
                                 const Array<PrimExpr> &uniform_preds,
                                 const BlockDomain &domain,
                                 bool same_warp_only) const {
    arith::Analyzer proof;
    for (const Constr &r : uniform_ranges) {
      r.Populate(proof);
    }
    for (const PrimExpr &pred : uniform_preds) {
      proof.EnterConstraint(pred);
    }

    std::array<IterVar, 3> thread_vars{tx_, ty_, tz_};
    Map<Var, PrimExpr> sub1, sub2;
    PrimExpr linear1 = make_const(DataType::Int(64), 0);
    PrimExpr linear2 = make_const(DataType::Int(64), 0);
    int64_t stride = 1;
    for (size_t i = 0; i < 3; ++i) {
      const Var &tv = thread_vars[i]->var;
      Range dom =
          Range::FromMinExtent(make_const(tv.dtype(), domain.mins[i]),
                               make_const(tv.dtype(), domain.extents[i]));
      Var v1(tv->name_hint + "<T1>", tv.dtype());
      Var v2(tv->name_hint + "<T2>", tv.dtype());
      proof.Bind(v1, dom);
      proof.Bind(v2, dom);
      sub1.Set(tv, v1);
      sub2.Set(tv, v2);
      if (same_warp_only) {
        PrimExpr off1 = Cast(DataType::Int(64),
                             v1 - make_const(tv.dtype(), domain.mins[i]));
        PrimExpr off2 = Cast(DataType::Int(64),
                             v2 - make_const(tv.dtype(), domain.mins[i]));
        linear1 = linear1 + off1 * make_const(DataType::Int(64), stride);
        linear2 = linear2 + off2 * make_const(DataType::Int(64), stride);
        stride *= domain.extents[i];
      }
    }

    PrimExpr lhs = Substitute(conj, sub1);
    PrimExpr rhs = Substitute(conj, sub2);
    PrimExpr agree = tirx::Or(tirx::And(lhs, rhs),
                              tirx::And(tirx::Not(lhs), tirx::Not(rhs)));
    if (!same_warp_only) {
      return proof.CanProve(agree);
    }
    PrimExpr ws = make_const(DataType::Int(64), warp_size_);
    PrimExpr same_warp = FloorDiv(linear1, ws) == FloorDiv(linear2, ws);
    return proof.CanProve(tirx::Or(tirx::Not(same_warp), agree));
  }

  struct ParsedSyncContext {
    std::vector<Constr> uniform_ranges;
    Array<PrimExpr> uniform_preds;
    Array<PrimExpr> thread_preds;
    bool has_memory_guard = false;
  };

  struct WarpMaskResult {
    uint64_t mask;
    bool is_pure;
  };

  std::optional<ParsedSyncContext>
  ParseSyncContext_(const ConstrSet &context) const {
    ParsedSyncContext parsed;
    std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> thread_dependent{
        tx_->var, ty_->var, tz_->var};
    std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> non_uniform_opaque;
    std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> memory_bound_vars;
    Map<Var, PrimExpr> bind_subs;

    auto is_syntactically_uniform = [&](const PrimExpr &expr) {
      if (MentionsAnyVar_(expr, thread_dependent)) {
        return false;
      }
      bool uniform = true;
      PostOrderVisit(expr, [&](const ObjectRef &node) {
        if (const auto *load = node.as<BufferLoadNode>()) {
          std::string scope = load->buffer.scope();
          if (scope.rfind("local", 0) == 0 || scope == "warp") {
            uniform = false;
          }
        } else if (const auto *c = node.as<CallNode>()) {
          if (!IsPureValueBuiltin_(c) &&
              !c->op.same_as(builtin::tvm_access_ptr()) &&
              !c->op.same_as(builtin::address_of())) {
            uniform = false;
          }
        }
      });
      return uniform;
    };

    auto is_pure_scalar = [&](const PrimExpr &expr) {
      return expr.dtype().is_scalar() &&
             SideEffect(expr) <= CallEffectKind::kPure &&
             !HasOpaqueCall_(expr) &&
             !MentionsAnyVar_(expr, non_uniform_opaque);
    };

    for (const Constr &c : context.constrs_) {
      if (c.kind == Constr::kBindValue) {
        bool uniform = is_syntactically_uniform(c.value);
        if (!uniform) {
          thread_dependent.insert(c.var);
        }
        if (is_pure_scalar(c.value)) {
          if (MentionsAnyVar_(c.value, memory_bound_vars)) {
            memory_bound_vars.insert(c.var);
          }
          bind_subs.Set(c.var, Substitute(c.value, bind_subs));
        } else if (!uniform) {
          non_uniform_opaque.insert(c.var);
        } else {
          memory_bound_vars.insert(c.var);
        }
      } else if (c.kind == Constr::kBindRange) {
        if (c.var.same_as(tx_->var) || c.var.same_as(ty_->var) ||
            c.var.same_as(tz_->var)) {
          continue;
        }
        // Thread-dependent loop bounds can give threads different trip counts,
        // so an enclosed barrier is neither block-uniform nor statically
        // warp-masked.
        if (!is_syntactically_uniform(c.range->min) ||
            !is_syntactically_uniform(c.range->extent)) {
          return std::nullopt;
        }
        if (is_pure_scalar(c.range->min) && is_pure_scalar(c.range->extent)) {
          parsed.uniform_ranges.emplace_back(
              c.var,
              Range::FromMinExtent(Substitute(c.range->min, bind_subs),
                                   Substitute(c.range->extent, bind_subs)));
        }
      } else if (c.kind == Constr::kConstr) {
        if (is_syntactically_uniform(c.value)) {
          if (is_pure_scalar(c.value) &&
              !MentionsAnyVar_(c.value, memory_bound_vars)) {
            parsed.uniform_preds.push_back(Substitute(c.value, bind_subs));
          } else {
            parsed.has_memory_guard = true;
          }
          continue;
        }
        if (!is_pure_scalar(c.value)) {
          return std::nullopt;
        }
        parsed.thread_preds.push_back(Substitute(c.value, bind_subs));
      }
    }
    return parsed;
  }

  bool IsBlockUniformSync_(const Call &call,
                           const std::optional<BlockDomain> &domain) const {
    auto it = sync_constraints_.find(call);
    if (it == sync_constraints_.end() || it->second.empty()) {
      return true;
    }
    for (const ConstrSet &context : it->second) {
      auto parsed = ParseSyncContext_(context);
      if (!parsed.has_value()) {
        return false;
      }
      if (parsed->thread_preds.empty()) {
        continue;
      }
      if (!domain.has_value() ||
          !ProveConditionUniformity_(ConjoinExprs_(parsed->thread_preds),
                                     parsed->uniform_ranges,
                                     parsed->uniform_preds, *domain,
                                     /*same_warp_only=*/false)) {
        return false;
      }
    }
    return true;
  }

  std::optional<WarpMaskResult>
  TryGetExactWarpMask_(const Call &call, const BlockDomain &domain) const {
    if (warp_size_ <= 0 || domain.total_threads % warp_size_ != 0) {
      return std::nullopt;
    }
    size_t num_warps = domain.total_threads / warp_size_;
    if (num_warps == 0 || num_warps > 64) {
      return std::nullopt;
    }
    auto it = sync_constraints_.find(call);
    if (it == sync_constraints_.end() || it->second.empty()) {
      return std::nullopt;
    }

    std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> thread_var_set{
        tx_->var, ty_->var, tz_->var};
    uint64_t full_mask =
        (num_warps == 64) ? ~uint64_t{0} : ((uint64_t{1} << num_warps) - 1);
    std::optional<uint64_t> common_mask;
    bool all_pure = true;

    for (const ConstrSet &context : it->second) {
      auto parsed = ParseSyncContext_(context);
      if (!parsed.has_value()) {
        return std::nullopt;
      }
      all_pure &= !parsed->has_memory_guard;

      uint64_t mask = full_mask;
      if (!parsed->thread_preds.empty()) {
        PrimExpr conj = ConjoinExprs_(parsed->thread_preds);
        arith::Analyzer proof;
        for (const Constr &r : parsed->uniform_ranges) {
          r.Populate(proof);
        }
        for (const PrimExpr &pred : parsed->uniform_preds) {
          proof.EnterConstraint(pred);
        }

        if (!ProveConditionUniformity_(conj, parsed->uniform_ranges,
                                       parsed->uniform_preds, domain,
                                       /*same_warp_only=*/true)) {
          // If the predicate depends only on thread indices and demonstrably
          // splits a hardware warp, reject immediately instead of lowering an
          // invalid barrier.
          bool only_thread_vars = true;
          PostOrderVisit(conj, [&](const ObjectRef &node) {
            if (const auto *v = node.as<VarNode>()) {
              if (!thread_var_set.count(GetRef<Var>(v))) {
                only_thread_vars = false;
              }
            }
          });
          if (only_thread_vars) {
            for (size_t w = 0; w < num_warps; ++w) {
              bool saw_true = false;
              bool saw_false = false;
              for (int lane = 0; lane < warp_size_; ++lane) {
                PrimExpr val = proof.Simplify(Substitute(
                    conj, MakeThreadSub_(w * warp_size_ + lane, domain)));
                if (is_one(val)) {
                  saw_true = true;
                } else if (is_zero(val)) {
                  saw_false = true;
                }
                if (saw_true && saw_false) {
                  LOG(FATAL)
                      << "[ThreadSync] Cannot lower a required shared-memory "
                         "sync inside a divergent region whose participating "
                         "threads are not warp-uniform (warp "
                      << w << " is split). Condition: " << conj;
                }
              }
            }
          }
          return std::nullopt;
        }

        mask = 0;
        bool has_unknown_warp = false;
        Array<PrimExpr> warp_conds;
        warp_conds.reserve(num_warps);
        for (size_t w = 0; w < num_warps; ++w) {
          PrimExpr conj_w = proof.Simplify(
              Substitute(conj, MakeThreadSub_(w * warp_size_, domain)));
          warp_conds.push_back(conj_w);
          if (is_one(conj_w) || proof.CanProve(conj_w)) {
            mask |= (uint64_t{1} << w);
          } else if (!is_zero(conj_w) && !proof.CanProve(tirx::Not(conj_w))) {
            has_unknown_warp = true;
          }
        }
        if (has_unknown_warp) {
          // A dynamic warp-uniform guard whose warps cannot all participate
          // simultaneously (e.g. `(tx // 32 + ty) % 2 == k`) must not fall back
          // to a full-block barrier.
          if (proof.CanProve(tirx::Not(ConjoinExprs_(warp_conds)))) {
            LOG(FATAL)
                << "[ThreadSync] Cannot lower a required shared-memory sync "
                   "inside a divergent region with dynamic warp-level "
                   "participation that cannot cover the full block. "
                   "Condition: "
                << conj;
          }
          return std::nullopt;
        }
      }

      if (!common_mask.has_value()) {
        common_mask = mask;
      } else if (*common_mask != mask) {
        return std::nullopt;
      }
    }
    if (!common_mask.has_value()) {
      return std::nullopt;
    }
    return WarpMaskResult{*common_mask, all_pure};
  }

  Stmt ProcessSharedSync_(const Call &call, const std::string &scope) {
    // Get thread bounds
    auto bound_tx = analyzer_->const_int_bound(tx_);
    auto bound_ty = analyzer_->const_int_bound(ty_);
    auto bound_tz = analyzer_->const_int_bound(tz_);
    std::array<arith::ConstIntBound, 3> bounds{bound_tx, bound_ty, bound_tz};

    bool full_bounds = IsFullThreadExtent(tx_, bound_tx) &&
                       IsFullThreadExtent(ty_, bound_ty) &&
                       IsFullThreadExtent(tz_, bound_tz);
    auto domain = TryGetBlockDomain_();
    // Prove that every thread in the bounding box participates before sharing
    // an ID across scopes or trusting conservative full-block bounds.
    auto dense_count = TryGetDenseThreadCount_(call, bounds);

    if (full_bounds &&
        (dense_count.has_value() || IsBlockUniformSync_(call, domain))) {
      return Evaluate(IRMutatorWithAnalyzer::VisitExpr_(call.get()));
    }

    std::optional<uint64_t> warp_mask;
    bool warp_mask_is_pure = false;
    size_t thread_count = 0;
    if (dense_count.has_value()) {
      thread_count = *dense_count;
      if (domain.has_value()) {
        DenseWarpMaskResult dense_mask =
            TryComputeDenseWarpMask_(bounds, *domain);
        if (dense_mask.status == DenseWarpMaskResult::Status::kSplitsWarp) {
          LOG(FATAL) << "[ThreadSync] Cannot lower a required shared-memory "
                        "sync inside a divergent region whose participating "
                        "threads are not warp-uniform (warp "
                     << dense_mask.split_warp << " is split).";
        }
        if (dense_mask.status == DenseWarpMaskResult::Status::kExactMask) {
          warp_mask = dense_mask.mask;
          warp_mask_is_pure = true;
        }
      }
    } else {
      if (domain.has_value()) {
        if (auto exact = TryGetExactWarpMask_(call, *domain)) {
          warp_mask = exact->mask;
          warp_mask_is_pure = exact->is_pure;
        }
      }
      if (warp_mask.has_value()) {
        size_t num_warps = domain->total_threads / warp_size_;
        uint64_t full_mask =
            (num_warps == 64) ? ~uint64_t{0} : ((uint64_t{1} << num_warps) - 1);
        if (*warp_mask == 0) {
          return Evaluate(0);
        }
        if (*warp_mask == full_mask) {
          return Evaluate(IRMutatorWithAnalyzer::VisitExpr_(call.get()));
        }
        size_t active_warps = 0;
        for (uint64_t m = *warp_mask; m != 0; m &= m - 1) {
          ++active_warps;
        }
        thread_count = active_warps * static_cast<size_t>(warp_size_);
      } else {
        thread_count = CalculateThreadExtent(tx_, bound_tx) *
                       CalculateThreadExtent(ty_, bound_ty) *
                       CalculateThreadExtent(tz_, bound_tz);
        if (full_bounds && domain.has_value() &&
            thread_count == domain->total_threads) {
          return Evaluate(IRMutatorWithAnalyzer::VisitExpr_(call.get()));
        }
      }
    }

    if (thread_count % warp_size_ != 0) {
      // TODO(lei): This is a workaround for the case where the thread count is
      // not a multiple of the warp size. we should enhance the pass to analysis
      // index instead of buffer expression etc. bar.sync requires a
      // warp-multiple thread count; silently dropping the barrier causes a data
      // race.
      LOG(FATAL) << "[ThreadSync] Cannot lower a required shared-memory sync "
                 << "inside a divergent region with " << thread_count
                 << " participating threads (not a multiple of " << warp_size_
                 << "). "
                 << "Make the guarded thread range a warp multiple.";
    }

    BarrierKey key =
        warp_mask.has_value()
            ? BarrierKey{{0, 0, 0, 0, 0, 0},
                         thread_count,
                         warp_mask_is_pure ? "" : scope,
                         *warp_mask}
            : BarrierKey{{bound_tx->min_value, bound_tx->max_value,
                          bound_ty->min_value, bound_ty->max_value,
                          bound_tz->min_value, bound_tz->max_value},
                         thread_count,
                         dense_count ? "" : scope,
                         std::nullopt};

    // Create new sync call with barrier info
    size_t barrier_id = GetOrCreateBarrierId_(key);
    Array<PrimExpr> new_args = {StringImm(scope),
                                IntImm(DataType::Int(32), barrier_id),
                                IntImm(DataType::Int(32), thread_count)};
    return Evaluate(Call(call->dtype, call->op, new_args));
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
      const Call &call,
      const std::array<arith::ConstIntBound, 3> &bounds) const {
    auto it = sync_constraints_.find(call);
    if (it == sync_constraints_.end()) {
      return std::nullopt;
    }
    std::array<IterVar, 3> thread_vars{tx_, ty_, tz_};
    size_t thread_count = 1;
    Array<Range> ranges;
    for (size_t i = 0; i < thread_vars.size(); ++i) {
      int64_t min = 0, extent = 1;
      if (analyzer_->const_int_bound.IsBound(thread_vars[i]->var)) {
        const auto &bound = bounds[i];
        if (bound->min_value == arith::ConstIntBound::kNegInf ||
            bound->max_value == arith::ConstIntBound::kPosInf ||
            bound->min_value > bound->max_value) {
          return std::nullopt;
        }
        min = bound->min_value;
        extent = bound->max_value - min + 1;
      }
      DataType dtype = thread_vars[i]->var.dtype();
      ranges.push_back(Range::FromMinExtent(make_const(dtype, min),
                                            make_const(dtype, extent)));
      thread_count *= extent;
    }

    for (const ConstrSet &context : it->second) {
      // The current analyzer already assumes the branch predicates. Proving
      // them there would be circular; start with only the bounding box.
      arith::Analyzer proof;
      std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> varying_vars;
      for (size_t i = 0; i < thread_vars.size(); ++i) {
        proof.Bind(thread_vars[i]->var, ranges[i]);
        varying_vars.insert(thread_vars[i]->var);
      }
      auto is_uniform = [&](const PrimExpr &expr) {
        bool uniform = true;
        PostOrderVisit(expr, [&](const ObjectRef &node) {
          if (const auto *var = node.as<VarNode>()) {
            uniform &= !var->dtype.is_handle() &&
                       !varying_vars.count(GetRef<Var>(var));
          } else if (const auto *call = node.as<CallNode>()) {
            // Pure calls can still read implicit thread state, e.g.
            // get_warp_idx(). Only look through the identity hint likely().
            uniform &= call->op.same_as(builtin::likely());
          }
        });
        return uniform;
      };
      Array<PrimExpr> predicates;
      for (const Constr &c : context.constrs_) {
        if (c.kind == Constr::kConstr) {
          if (!c.value.dtype().is_scalar() ||
              SideEffect(c.value) > CallEffectKind::kPure) {
            return std::nullopt;
          }
          predicates.push_back(c.value);
        } else if (c.kind == Constr::kBindValue) {
          if (!c.value.dtype().is_scalar() ||
              SideEffect(c.value) > CallEffectKind::kPure) {
            // A captured memory read is not a block-uniform parameter.
            varying_vars.insert(c.var);
            continue;
          }
          if (!is_uniform(c.value)) {
            varying_vars.insert(c.var);
          }
          proof.Bind(c.var, c.value);
        } else if (!c.var.same_as(tx_->var) && !c.var.same_as(ty_->var) &&
                   !c.var.same_as(tz_->var)) {
          // Conservatively keep loop/block iterators in the proof obligation.
          varying_vars.insert(c.var);
          c.Populate(proof);
        }
      }
      // Scalar arithmetic on uniform parameters is uniform across the group.
      // Thread-dependent predicates remain conclusions, never assumptions.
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

  /*!
   * \brief Calculate the number of threads that satisfy current constraints.
   *
   * This method uses Z3's model enumeration (AllSAT) to precisely count
   * how many thread IDs satisfy all current constraints. This is essential
   * for cases like `if (threadIdx.x % 4 == 0)` where const_int_bound only
   * gives us the range [0, 127] but the actual number of satisfying threads
   * is 32 (i.e., 0, 4, 8, ..., 124).
   *
   * Falls back to range-based calculation if Z3 enumeration fails or returns
   * an invalid result.
   */
  size_t CalculateThreadExtent(const IterVar &iv,
                               const arith::ConstIntBound &bound) {
    if (!analyzer_->const_int_bound.IsBound(iv->var)) {
      return 1;
    }
    auto extent = *as_const_int(iv->dom->extent);
    // Always use Z3 enumeration to count satisfying values.
    // This handles constraints like `tx % 4 == 0` that const_int_bound cannot
    // detect. Z3 enumeration will return the exact count of satisfying values.
    int64_t z3_count =
        analyzer_->z3_prover.CountSatisfyingValues(iv->var, extent);
    if (z3_count > 0) {
      return static_cast<size_t>(z3_count);
    }

    // Fallback to range-based calculation if Z3 enumeration failed
    return static_cast<size_t>(bound->max_value - bound->min_value + 1);
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tvm::tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "threadIdx.x") {
        tx_ = iv;
      } else if (iv->thread_tag == "threadIdx.y") {
        ty_ = iv;
      } else if (iv->thread_tag == "threadIdx.z") {
        tz_ = iv;
      }
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  bool IsFullThreadExtent(const IterVar &iv,
                          const arith::ConstIntBound &bound) {
    if (!analyzer_->const_int_bound.IsBound(iv->var)) {
      return true;
    }

    if (!iv->dom.defined()) {
      return true;
    }

    const auto *min_node = iv->dom->min.as<IntImmNode>();
    const auto *extent_node = iv->dom->extent.as<IntImmNode>();

    int64_t min = min_node->value;
    int64_t extent = extent_node->value;
    int64_t max = min + extent - 1;

    return min == bound->min_value && max == bound->max_value;
  }

  // Member variables
  IterVar tx_ =
      IterVar(Range::FromMinExtent(0, 1), Var("tx"), IterVarType::kDataPar);
  IterVar ty_ =
      IterVar(Range::FromMinExtent(0, 1), Var("ty"), IterVarType::kDataPar);
  IterVar tz_ =
      IterVar(Range::FromMinExtent(0, 1), Var("tz"), IterVarType::kDataPar);
  std::map<BarrierKey, size_t> barrier_ids_;
  SyncConstraintMap sync_constraints_;
  // Named-barrier ids already taken in this function, including those assigned
  // by an earlier ThreadSync run for another storage scope.
  std::unordered_set<size_t> used_barrier_ids_;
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

/*!
 * \brief Analyze whether an if-condition is runtime-dependent and/or uniform
 * across all threads in a block.
 *
 * For sync hoisting decisions we care about two independent properties:
 *
 * 1. Does the condition depend on runtime values such as memory loads?
 * 2. Even if it does, is it still block-uniform, i.e. identical for every
 *    thread in the block?
 *
 * Example:
 * - `token_ids[tx] != -1` is runtime-dependent and non-uniform.
 * - `batch_sizes[bx] > 0` is runtime-dependent but block-uniform.
 *
 * Runtime-dependent, non-uniform conditions use the existing conservative
 * hoisting path. Thread-only conditions that otherwise remain in place need a
 * warp-uniformity proof before ThreadPartialSyncRewriter can lower them safely.
 */
class ConditionThreadPropertyChecker : public IRMutatorWithAnalyzer {
public:
  explicit ConditionThreadPropertyChecker(
      arith::Analyzer *analyzer, const Array<IterVar> &env_threads,
      const std::unordered_map<const VarNode *, ConditionThreadProperty>
          &let_var_properties,
      int warp_size = 32)
      : IRMutatorWithAnalyzer(analyzer), env_threads_(env_threads),
        let_var_properties_(let_var_properties), warp_size_(warp_size) {}

  /*!
   * \brief Analyze condition properties relevant to thread-sync hoisting.
   */
  ConditionThreadProperty AnalyzeExpr(const PrimExpr &expr) {
    current_ = ConditionThreadProperty();
    this->VisitExpr(expr);
    return current_;
  }

  ConditionThreadProperty AnalyzeCondition(const PrimExpr &expr,
                                           const IterVar &iv) {
    current_ = ConditionThreadProperty();
    this->VisitExpr(expr);
    auto extent_opt = as_const_int(iv->dom->extent);
    ICHECK(extent_opt != nullptr)
        << "AnalyzeCondition: thread extent must be a "
           "constant, but got: "
        << iv->dom->extent;
    int64_t thread_extent = *extent_opt;
    {
      With<arith::ConstraintContext> ctx(analyzer_, expr);
      auto count = analyzer_->z3_prover.CountSatisfyingValues(
          iv->var, thread_extent, /*min_consecutive=*/warp_size_);
      if (count < 0) {
        // ThreadPartialSyncRewriter cannot safely lower this condition.
        current_.requires_hoist = true;
      }
    }
    return current_;
  }

private:
  StorageScope GetScope(Var buffer_var) const {
    return StorageScope::Create(GetPtrStorageScope(std::move(buffer_var)));
  }

  bool IsThreadVar(const VarNode *op) const {
    for (const auto &iv : env_threads_) {
      if (iv->var.get() == op &&
          runtime::ThreadScope::Create(iv->thread_tag).rank == 1) {
        return true;
      }
    }
    return false;
  }

  bool IsThreadLocalScope(const StorageScope &scope) const {
    switch (scope.rank) {
    case StorageRank::kWarp:
    case StorageRank::kLocal:
    case StorageRank::kWMMAMatrixA:
    case StorageRank::kWMMAMatrixB:
    case StorageRank::kWMMAAccumulator:
    case StorageRank::kAMXTMM:
    case StorageRank::kMMAMatrixA:
    case StorageRank::kMMAMatrixB:
    case StorageRank::kMMAMatrixC:
    case StorageRank::kMetalSimdGroup:
      return true;
    case StorageRank::kGlobal:
    case StorageRank::kShared:
    case StorageRank::kTexture:
      return false;
    }
    return false;
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    if (IsThreadVar(op)) {
      current_.is_block_uniform = false;
      return GetRef<Var>(op);
    }
    auto it = let_var_properties_.find(op);
    if (it != let_var_properties_.end()) {
      current_.Merge(it->second);
    } else {
      // A kernel parameter, blockIdx or an enclosing serial loop var has no
      // compile-time value, so the participating set is unknown. Leave
      // is_block_uniform alone, so a condition built only from these
      // (`bx < 2`, `flags[bx] > 0`) keeps its sync in place.
      current_.depends_on_runtime = true;
    }
    return GetRef<Var>(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    current_.depends_on_runtime = true;
    // Do not mark local-scope loads as non-block-uniform solely based on
    // storage scope. Thread-local buffers (fragments) commonly hold
    // block-uniform data when populated from block-uniform global addresses
    // (e.g., T.copy(BlockMask[blockIdx.y, :], fragment)). If the load
    // indices actually depend on threadIdx, the recursive visit of indices
    // below (via IRMutatorWithAnalyzer::VisitExpr_) will correctly set
    // is_block_uniform = false through VisitExpr_(VarNode*).
    return IRMutatorWithAnalyzer::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::tvm_access_ptr()) ||
        op->op.same_as(builtin::address_of())) {
      current_.depends_on_runtime = true;
      // Do not mark local-scope tvm_access_ptr loads as non-block-uniform
      // solely based on storage scope. Thread-local buffers (fragments)
      // commonly hold block-uniform data when populated from block-uniform
      // global addresses (e.g., a per-thread fragment that every thread
      // fills with the same global value). If the access indices actually
      // depend on threadIdx, the recursive visit of args below (via
      // IRMutatorWithAnalyzer::VisitExpr_) will correctly mark the
      // condition as non-block-uniform through VisitExpr_(VarNode*).
      //
      // Mirrors the BufferLoadNode handling above(#90299d68); without this,
      // conditions like `T.any_of(local_fragment[:])` get hoisted out of the
      // if-body and break write-before-read sync between shared-memory loads
      // and mma/tma reads.
    }
    return IRMutatorWithAnalyzer::VisitExpr_(op);
  }

private:
  ConditionThreadProperty current_;
  const Array<IterVar> &env_threads_;
  const std::unordered_map<const VarNode *, ConditionThreadProperty>
      &let_var_properties_;
  int warp_size_;
};

struct TileLangThreadSyncPlanner : public ConstrVisitor {
  explicit TileLangThreadSyncPlanner(StorageScope sync_scope,
                                     int warp_size = 32)
      : sync_scope_(std::move(sync_scope)), warp_size_(warp_size) {
    scope_.push_back(std::vector<StmtEntry>());
  }

  /*! \brief Storage access type */
  enum AccessType : uint8_t {
    kRead,
    kWrite,
    kSync,
    kAlloc,
    // acquired version of read, only need to handle WAR dep.
    kReadAcquire
  };
  /*! \brief An access entry */
  struct AccessEntry {
    /*! \brief The thread index that access this entry */
    Array<IterVar> threads;
    /*! \brief The buffer variable, if any */
    Array<PrimExpr> buffer_indices;
    ConstrSet cset;
    /*! \brief The buffer ranges for pointer access */
    Array<Range> buffer_ranges;
    Var buffer = NullValue<Var>();
    Buffer buffer_name;
    /*! \brief The access data type */
    DataType dtype;
    /*! \brief The touched access range
     *
     * Has one IntSet for each index in the buffer being accessed.
     */
    Array<arith::IntSet> touched;
    /*! \brief The type of access */
    AccessType type;
    /*! \brief The storage scope */
    StorageScope scope;
    /*! \brief Whether the access is pointer access */
    bool is_pointer_access = false;
    /*! \brief Whether this access originates from an async copy context
     *         (e.g., inside a TMA load) and therefore multiple writes
     *         among themselves should not force barriers between them. */
    bool is_async_copy = false;
    /*! \brief Whether this access is part of an atomic RMW (e.g., atomic_add).
     *
     * If both sides of a dependency are atomic, we should not insert a thread
     * barrier between them. A barrier would artificially serialize atomics
     * across threads (and can even change observable results for atomics with
     * return values).
     */
    bool is_atomic = false;
  };
  /*! \brief Access pattern about a single statement */
  struct StmtEntry {
    /*! \brief The statement */
    const Object *stmt{};
    /*! \brief access patterns in the statement */
    std::vector<AccessEntry> access;
  };
  // access scope
  std::vector<std::vector<StmtEntry>> scope_;
  std::unordered_map<const VarNode *, PrimExpr>
      shared_memory_alias_byte_offsets_;
  StorageScope GetScope(Var buffer_var) const {
    return StorageScope::Create(GetPtrStorageScope(std::move(buffer_var)));
  }
  bool IsSharedDynPointer(const Var &buffer_var) const {
    return buffer_var->type_annotation.as<PointerTypeNode>() &&
           GetPtrStorageScope(buffer_var) == "shared.dyn";
  }
  PrimExpr AliasElemOffset(Var buffer_var, DataType dtype,
                           DataType index_dtype) const {
    auto it = shared_memory_alias_byte_offsets_.find(buffer_var.get());
    if (it == shared_memory_alias_byte_offsets_.end()) {
      return make_const(index_dtype, 0);
    }
    int elem_bytes = dtype.bytes() * dtype.lanes();
    ICHECK_GT(elem_bytes, 0);
    PrimExpr byte_offset = it->second;
    if (byte_offset.dtype() != index_dtype) {
      byte_offset = Cast(index_dtype, byte_offset);
    }
    return indexdiv(byte_offset, make_const(index_dtype, elem_bytes));
  }
  PrimExpr AddAliasElemOffset(Var buffer_var, DataType dtype,
                              PrimExpr index) const {
    DataType index_dtype = index.dtype();
    DataType scalar_index_dtype =
        index_dtype.is_scalar() ? index_dtype : index_dtype.element_of();
    PrimExpr elem_offset =
        AliasElemOffset(std::move(buffer_var), dtype, scalar_index_dtype);
    if (is_zero(elem_offset)) {
      return index;
    }
    if (!index_dtype.is_scalar()) {
      elem_offset = Broadcast(elem_offset,
                              IntImm(DataType::Int(32), index_dtype.lanes()));
    }
    return index + elem_offset;
  }
  void RecordSharedMemoryAlias(const Var &alias_var, const PrimExpr &value) {
    const auto *call = value.as<CallNode>();
    if (call == nullptr ||
        !call->op.same_as(builtin::handle_add_byte_offset()) ||
        call->args.size() != 2U) {
      return;
    }
    if (!IsSharedDynPointer(alias_var)) {
      return;
    }
    const auto *base = call->args[0].as<VarNode>();
    if (base == nullptr) {
      return;
    }
    PrimExpr byte_offset = call->args[1];
    auto base_it = shared_memory_alias_byte_offsets_.find(base);
    if (base_it != shared_memory_alias_byte_offsets_.end()) {
      byte_offset = byte_offset + base_it->second;
    }
    shared_memory_alias_byte_offsets_[alias_var.get()] = byte_offset;
  }
  IterVar GetThreadVar(const std::string &tag) const {
    for (const auto &iv : env_threads_) {
      if (iv->thread_tag == tag) {
        return iv;
      }
    }
    LOG(FATAL) << "Thread variable " << tag << " not found";
    return IterVar();
  }
  /*!
   * \brief Try to prove that every thread reaches the same verdict on
   *        \p condition, using the live constraint set as premises.
   *
   * `CanProve` quantifies over the free variables, so this is the
   * `forall unknowns, forall tx1, tx2` question -- which is how `tx < n` comes
   * out uniform under `assume(n % 128 == 0)`. Only ever *adds* uniformity to
   * the syntactic estimate: failing to prove agreement is not a proof of the
   * reverse.
   */
  bool IsBlockUniformCondition(const PrimExpr &condition) {
    Map<Var, PrimExpr> sub1, sub2;
    for (const auto &iv : env_threads_) {
      if (runtime::ThreadScope::Create(iv->thread_tag).rank != 1)
        continue;
      sub1.Set(iv->var, Var(iv->var->name_hint + "<T1>", iv->var.dtype()));
      sub2.Set(iv->var, Var(iv->var->name_hint + "<T2>", iv->var.dtype()));
    }
    if (sub1.empty()) {
      // Nothing is indexed by a thread, so the condition cannot diverge.
      return true;
    }
    ConstrSet cset = GetConstrSet();
    ConstrSet c1 =
        cset.RenameFrom("<T1>", sub1, std::nullopt, /*rename_ranges=*/false);
    ConstrSet c2 =
        cset.RenameFrom("<T2>", sub2, std::nullopt, /*rename_ranges=*/false);
    arith::Analyzer analyzer;
    c1.ToConstraints().Merge(c2.ToConstraints()).Populate(analyzer);
    PrimExpr lhs = Substitute(condition, sub1);
    PrimExpr rhs = Substitute(condition, sub2);
    // Spelled out rather than as an equality so that it stays a boolean query.
    PrimExpr agree = tirx::Or(tirx::And(lhs, rhs),
                              tirx::And(tirx::Not(lhs), tirx::Not(rhs)));
    return analyzer.CanProve(agree);
  }

  /*! \brief Return whether every hardware warp agrees on \p condition. */
  bool IsWarpUniformCondition(const PrimExpr &condition) {
    Map<Var, PrimExpr> sub1, sub2;
    for (const auto &iv : env_threads_) {
      if (runtime::ThreadScope::Create(iv->thread_tag).rank != 1)
        continue;
      sub1.Set(iv->var, Var(iv->var->name_hint + "<T1>", iv->var.dtype()));
      sub2.Set(iv->var, Var(iv->var->name_hint + "<T2>", iv->var.dtype()));
    }
    if (sub1.empty()) {
      return true;
    }

    DataType index_dtype = DataType::Int(64);
    PrimExpr linear_thread_id = MakeLinearThreadId(env_threads_);

    ConstrSet cset = GetConstrSet();
    ConstrSet c1 =
        cset.RenameFrom("<T1>", sub1, std::nullopt, /*rename_ranges=*/false);
    ConstrSet c2 =
        cset.RenameFrom("<T2>", sub2, std::nullopt, /*rename_ranges=*/false);
    arith::Analyzer analyzer;
    c1.ToConstraints().Merge(c2.ToConstraints()).Populate(analyzer);

    PrimExpr lhs = Substitute(condition, sub1);
    PrimExpr rhs = Substitute(condition, sub2);
    PrimExpr linear1 = Substitute(linear_thread_id, sub1);
    PrimExpr linear2 = Substitute(linear_thread_id, sub2);
    PrimExpr warp_size = make_const(index_dtype, warp_size_);
    PrimExpr same_warp =
        FloorDiv(linear1, warp_size) == FloorDiv(linear2, warp_size);
    PrimExpr agree = tirx::Or(tirx::And(lhs, rhs),
                              tirx::And(tirx::Not(lhs), tirx::Not(rhs)));
    return analyzer.CanProve(tirx::Or(tirx::Not(same_warp), agree));
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    Var buf = op->buffer->data;
    buffer_data_to_buffer_.Set(GetRef<Var>(buf.get()), op->buffer);
    StorageScope scope = GetScope(buf);
    if (Enabled(buf.get(), scope)) {
      ICHECK(allow_append_)
          << GetRef<BufferLoad>(op) << " " << scope.to_string();
      AccessEntry e{.cset = {constr_stack_}};
      e.threads = env_threads();
      e.buffer = buf;
      e.buffer_name = op->buffer;
      e.dtype = op->dtype.element_of();
      for (const auto &index : op->indices) {
        PrimExpr physical_index =
            AddAliasElemOffset(buf, op->buffer->dtype, index);
        e.buffer_indices.push_back(physical_index);
        e.touched.push_back(arith::IntSet::Vector(physical_index));
      }
      e.type = kRead;
      e.scope = scope;
      curr_stmt_.access.emplace_back(std::move(e));
    }
    // traverse child
    ConstrVisitor::VisitExpr_(op);
  }
  void VisitStmt_(const BufferStoreNode *op) final {
    allow_append_ = true;
    ICHECK_EQ(curr_stmt_.access.size(), 0U);
    curr_stmt_.stmt = op;

    Var buf = op->buffer->data;
    buffer_data_to_buffer_.Set(GetRef<Var>(buf.get()), op->buffer);
    StorageScope scope = GetScope(buf);
    if (Enabled(buf.get(), scope)) {
      AccessEntry e{.cset = {constr_stack_}};
      e.threads = env_threads();
      e.buffer = buf;
      e.buffer_name = op->buffer;
      e.dtype = op->value.dtype().element_of();
      for (const auto &index : op->indices) {
        PrimExpr physical_index =
            AddAliasElemOffset(buf, op->buffer->dtype, index);
        e.buffer_indices.push_back(physical_index);
        e.touched.push_back(arith::IntSet::Vector(physical_index));
      }
      e.type = kWrite;
      e.scope = scope;
      curr_stmt_.access.emplace_back(std::move(e));
    }
    // traverse child
    ConstrVisitor::VisitStmt_(op);
    // push to the scope
    scope_.back().push_back(curr_stmt_);
    // clear access entry.
    curr_stmt_.access.clear();
    allow_append_ = false;
  }
  void VisitStmt_(const EvaluateNode *op) final {
    allow_append_ = true;
    ICHECK_EQ(curr_stmt_.access.size(), 0U);
    curr_stmt_.stmt = op;
    ConstrVisitor::VisitStmt_(op);
    // push to the scope
    if (!curr_stmt_.access.empty()) {
      scope_.back().push_back(curr_stmt_);
      curr_stmt_.access.clear();
    }
    allow_append_ = false;
  }

  void VisitStmt_(const BindNode *op) final {
    allow_append_ = true;
    ICHECK_EQ(curr_stmt_.access.size(), 0U);
    curr_stmt_.stmt = op;
    RecordSharedMemoryAlias(op->var, op->value);
    this->VisitExpr(op->value);
    // push to the scope
    scope_.back().push_back(curr_stmt_);
    // clear access entry.
    curr_stmt_.access.clear();
    allow_append_ = false;
    // Record let var properties
    auto let_prop = AnalyzeExprProperty(op->value);
    let_var_properties_[op->var.get()] = let_prop;
  }
  void VisitStmt_(const SBlockNode *op) final {
    auto block = Downcast<SBlock>(op);
    for (const auto &buffer : block->alloc_buffers) {
      ICHECK(buffer->IsInstance<BufferNode>());
      buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
    ConstrVisitor::VisitStmt_(op);
  }
  void VisitStmt_(const AttrStmtNode *op) override {
    if (op->attr_key == tvm::tl::attr::coproc_scope) {
      IterVar iv = Downcast<IterVar>(op->node);
      env_threads_.push_back(iv);
      ConstrVisitor::VisitStmt_(op);
      env_threads_.pop_back();
    } else if (op->attr_key == tvm::tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      env_threads_.push_back(iv);
      ICHECK_NE(iv->thread_tag.length(), 0U);

      if (!in_device_env_) {
        in_device_env_ = true;
        scope_.push_back(std::vector<StmtEntry>());
        ConstrVisitor::VisitStmt_(op);
        // no need to take the result as the thread barrier automatically syncs.
        Summarize(std::move(scope_.back()), nullptr);
        in_device_env_ = false;
        scope_.pop_back();
      } else {
        ConstrVisitor::VisitStmt_(op);
      }
      env_threads_.pop_back();
    } else {
      ConstrVisitor::VisitStmt_(op);
    }
  }

  void VisitStmt_(const ForNode *op) final {
    scope_.push_back(std::vector<StmtEntry>());
    ConstrVisitor::VisitStmt_(op);
    StmtEntry s;
    s.stmt = op;
    s.access = Summarize(std::move(scope_.back()), op);
    scope_.pop_back();
    if (!s.access.empty()) {
      // relax the touched set to contain all ranges in the loop.
      std::unordered_map<const VarNode *, arith::IntSet> relax_map;
      relax_map[op->loop_var.get()] =
          arith::IntSet::FromRange(Range::FromMinExtent(op->min, op->extent));
      for (AccessEntry &e : s.access) {
        if (e.buffer.defined()) {
          ICHECK(!e.touched.empty());
          Array<arith::IntSet> new_touched;
          for (const auto &touched : e.touched) {
            new_touched.push_back(arith::EvalSet(touched, relax_map));
          }
          e.touched = std::move(new_touched);
        }
      }
    }
    if (!s.access.empty()) {
      scope_.back().emplace_back(std::move(s));
    }
  }

  /**
   * @brief Visit an IfThenElse statement and collect storage access summaries
   * for its branches.
   *
   * Visits the if-then-else node's condition and both branches to summarize
   * buffer reads, writes, and synchronization events under the condition's
   * constraints.
   *
   * IMPORTANT: Before preserving a partial barrier in a thread-divergent
   * branch, prove that every hardware warp agrees on branch participation.
   * Conditions already handled by the legacy conservative hoisting path keep
   * that behavior for compatibility.
   */
  void VisitStmt_(const IfThenElseNode *op) final {
    StmtEntry s;
    // Track syncs inserted before visiting the if body
    std::unordered_set<const Object *> syncs_before_then;
    std::unordered_set<const Object *> syncs_before_else;
    for (const auto &sync : syncs_inserted_) {
      syncs_before_then.insert(sync);
    }

    {
      auto guard = MakeGuard(op->condition);
      allow_append_ = true;
      this->VisitExpr(op->condition);

      // Preserve accesses collected from the condition expression so they
      // participate in dependency analysis. Otherwise, a write to shared memory
      // immediately followed by an if-condition reading that memory would not
      // trigger a sync before the if-statement.
      std::vector<AccessEntry> cond_access = std::move(curr_stmt_.access);
      allow_append_ = false;

      scope_.push_back(std::vector<StmtEntry>());
      {
        this->VisitStmt(op->then_case);
      }

      s.stmt = op;
      s.access = Summarize(std::move(scope_.back()), nullptr);
      scope_.pop_back();
      // Merge the condition's access summary into the if-statement's access
      // list so the planner can insert a sync before the if when necessary.
      if (!cond_access.empty()) {
        s.access.insert(s.access.begin(), cond_access.begin(),
                        cond_access.end());
      }
    }

    // Track syncs inserted after visiting then branch
    for (const auto &sync : syncs_inserted_) {
      syncs_before_else.insert(sync);
    }

    if (op->else_case) {
      auto guard = MakeGuard(tirx::Not(op->condition));
      scope_.push_back(std::vector<StmtEntry>());
      {
        this->VisitStmt(op->else_case.value());
      }
      auto v = Summarize(std::move(scope_.back()), nullptr);
      scope_.pop_back();
      s.access.insert(s.access.end(), v.begin(), v.end());
    }

    // Check if any syncs were inserted inside the if-then-else
    std::vector<const Object *> syncs_in_then;
    std::vector<const Object *> syncs_in_else;

    for (const auto &sync : syncs_inserted_) {
      if (syncs_before_then.count(sync) == 0 &&
          syncs_before_else.count(sync) != 0) {
        // Sync was inserted during then branch processing
        syncs_in_then.push_back(sync);
      } else if (syncs_before_else.count(sync) == 0) {
        // Sync was inserted during else branch processing
        syncs_in_else.push_back(sync);
      }
    }

    bool has_syncs_inside = !syncs_in_then.empty() || !syncs_in_else.empty();

    if (has_syncs_inside) {
      // Runtime-dependent conditions are only problematic when they can differ
      // across threads in the same block. Block-uniform runtime conditions
      // such as `batch_sizes[blockIdx.z] > 0` are safe to keep in-place.
      //
      // Separately, some threadIdx-only non-uniform conditions still need
      // hoisting when ThreadPartialSyncRewriter cannot lower them safely.
      arith::Analyzer analyzer;
      ConstrSet constr_set = GetConstrSet();
      constr_set.Populate(analyzer);
      ConditionThreadPropertyChecker checker(&analyzer, env_threads_,
                                             let_var_properties_, warp_size_);
      IterVar tx = GetThreadVar("threadIdx.x");
      auto must_hoist = [&](const PrimExpr &branch_condition,
                            const char *branch_name) {
        auto condition_prop = checker.AnalyzeCondition(branch_condition, tx);
        bool may_hoist =
            condition_prop.depends_on_runtime || condition_prop.requires_hoist;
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
                        must_hoist(tirx::Not(op->condition), "else");
      if (hoist_then || hoist_else) {
        LOG(WARNING)
            << "[ThreadSync] Hoisting sync out of an if whose condition is not "
               "safe for an in-if sync. This is not a fix: both ends of the "
               "conflict are inside the branch, so the hoisted barrier no "
               "longer separates them and the race remains. Constraining the "
               "condition -- a T.assume on the parameters it reads -- keeps "
               "the barrier in place instead. Condition: "
            << op->condition;
        if (hoist_then) {
          for (const auto &sync : syncs_in_then) {
            syncs_inserted_.erase(sync);
          }
        }
        if (hoist_else) {
          for (const auto &sync : syncs_in_else) {
            syncs_inserted_.erase(sync);
          }
        }
        insert_syncs(op);
      }
    }

    scope_.back().emplace_back(std::move(s));
  }

  void VisitStmt_(const WhileNode *op) final {
    StmtEntry s;
    {
      auto guard = MakeGuard(op->condition);
      allow_append_ = true;
      this->VisitExpr(op->condition);
      std::vector<AccessEntry> cond_access = std::move(curr_stmt_.access);
      allow_append_ = false;

      scope_.push_back(std::vector<StmtEntry>());
      {
        this->VisitStmt(op->body);
      }
      s.stmt = op;
      s.access = Summarize(std::move(scope_.back()), nullptr);
      scope_.pop_back();
      if (!cond_access.empty()) {
        s.access.insert(s.access.begin(), cond_access.begin(),
                        cond_access.end());
      }
    }
    scope_.back().emplace_back(std::move(s));
  }

  void VisitExpr_(const CallNode *op) final {
    // Mark async TMA load context so that tvm_access_ptr within the call
    // can be tagged accordingly.
    auto is_tma_load = [&]() {
      if (auto opt = op->op.as<Op>()) {
        const Op &call_op = opt.value();
        return call_op.same_as(tl::tma_load()) ||
               call_op.same_as(tl::tma_load_im2col()) ||
               call_op.same_as(tl::tma_load_multicast()) ||
               call_op.same_as(tl::tma_load_gather4());
      }
      return false;
    }();
    if (is_tma_load) {
      tma_depth_++;
      for (const auto &a : op->args) {
        this->VisitExpr(a);
      }
      tma_depth_--;
      return;
    }

    // Mark async cp.async load context so that tvm_access_ptr within the call
    // can be tagged accordingly. This allows the sync planner to avoid
    // inserting unnecessary barriers between back-to-back cp.async writes.
    auto is_cp_async = [&]() {
      if (auto opt = op->op.as<Op>()) {
        const Op &call_op = opt.value();
        return call_op.same_as(builtin::ptx_cp_async()) ||
               call_op.same_as(tl::ptx_cp_async());
      }
      return false;
    }();
    if (is_cp_async) {
      cp_async_depth_++;
      for (const auto &a : op->args) {
        this->VisitExpr(a);
      }
      cp_async_depth_--;
      return;
    }

    // Mark the pointer argument of atomic ops as atomic so the sync planner
    // doesn't insert barriers between atomics.
    auto is_atomic_op = [&]() {
      if (auto opt = op->op.as<Op>()) {
        const Op &call_op = opt.value();
        return call_op.same_as(tl::atomic_add_elem_op()) ||
               call_op.same_as(tl::atomic_add_ret_elem_op()) ||
               call_op.same_as(tl::atomic_addx2_elem_op()) ||
               call_op.same_as(tl::atomic_addx4_elem_op()) ||
               call_op.same_as(tl::atomic_load_elem_op()) ||
               call_op.same_as(tl::atomic_store_elem_op()) ||
               call_op.same_as(tl::atomic_max_elem_op()) ||
               call_op.same_as(tl::atomic_max_ret_elem_op()) ||
               call_op.same_as(tl::atomic_min_elem_op()) ||
               call_op.same_as(tl::atomic_min_ret_elem_op());
      }
      return false;
    }();
    if (is_atomic_op) {
      if (!op->args.empty()) {
        atomic_dst_ptr_depth_++;
        this->VisitExpr(op->args[0]);
        atomic_dst_ptr_depth_--;
        for (size_t i = 1; i < op->args.size(); ++i) {
          this->VisitExpr(op->args[i]);
        }
      }
      return;
    }
    if (op->op.same_as(builtin::address_of())) {
      ICHECK_EQ(op->args.size(), 1U);
      if (auto load = op->args[0].as<BufferLoadNode>()) {
        Buffer buffer = load->buffer;
        DataType dtype = buffer->dtype;
        const VarNode *buffer_var = buffer->data.as<VarNode>();
        buffer_data_to_buffer_.Set(GetRef<Var>(buffer_var), buffer);
        StorageScope scope = GetScope(GetRef<Var>(buffer_var));
        Array<Range> buffer_ranges;
        // from indices to buffer indices
        ICHECK(buffer->shape.size() == load->indices.size());
        // Use buffer shape and indices to compute the buffer_ranges for each
        // dimension.
        for (size_t i = 0; i < buffer->shape.size(); ++i) {
          PrimExpr min = AddAliasElemOffset(GetRef<Var>(buffer_var),
                                            buffer->dtype, load->indices[i]);
          PrimExpr extent = make_const(buffer->shape[i].dtype(), 1);
          buffer_ranges.push_back(Range::FromMinExtent(min, extent));
        }
        if (Enabled(buffer_var, scope)) {
          ICHECK(allow_append_);
          AccessEntry e{.cset = {constr_stack_}};
          e.threads = env_threads();
          e.dtype = dtype;
          e.buffer = Downcast<Var>(buffer->data);
          e.buffer_name = buffer;
          e.buffer_ranges = buffer_ranges;
          for (const auto &index : load->indices) {
            PrimExpr physical_index = AddAliasElemOffset(
                GetRef<Var>(buffer_var), buffer->dtype, index);
            e.touched.push_back(arith::IntSet::Vector(physical_index));
          }
          e.is_pointer_access = true;
          e.is_atomic = (atomic_dst_ptr_depth_ > 0);
          e.scope = scope;
          // address_of does not specify how its consumer uses the pointer, so
          // conservatively record both reads and writes. Keeping the read is
          // necessary to preserve loop-carried barriers: a write-only summary
          // can hoist the sync needed by the next iteration's opaque read.
          e.type = kRead;
          curr_stmt_.access.emplace_back(e);
          e.type = kWrite;
          curr_stmt_.access.emplace_back(e);
        }
        ConstrVisitor::VisitExpr_(load);
      } else {
        ConstrVisitor::VisitExpr_(op);
      }
    } else if (op->op.same_as(builtin::tvm_access_ptr())) {
      ICHECK_EQ(op->args.size(), 5U);
      DataType dtype = op->args[0].dtype();
      const VarNode *buffer_var = op->args[1].as<VarNode>();
      PrimExpr offset =
          AddAliasElemOffset(GetRef<Var>(buffer_var), dtype, op->args[2]);
      PrimExpr extent = op->args[3];
      const IntImmNode *flag = op->args[4].as<IntImmNode>();
      StorageScope scope = GetScope(GetRef<Var>(buffer_var));
      // The buffer scope.
      if (Enabled(buffer_var, scope)) {
        ICHECK(allow_append_);
        Array<Range> buffer_ranges;
        if (buffer_data_to_buffer_.find(GetRef<Var>(buffer_var)) ==
            buffer_data_to_buffer_.end()) {
          // cannot find buffer map, use the default buffer
          buffer_ranges = {Range::FromMinExtent(offset, extent)};
        } else {
          Buffer buffer = buffer_data_to_buffer_.at(GetRef<Var>(buffer_var));
          auto buffer_shape = buffer->shape;
          // convert 1d offset to multi-dimensional index
          auto linear_to_indices = [](PrimExpr offset,
                                      const Array<PrimExpr> &shape) {
            Array<PrimExpr> indices;
            DataType index_dtype = offset.dtype();
            ICHECK(index_dtype.is_int() || index_dtype.is_uint())
                << "Expected integer offset dtype in tvm_access_ptr, but got "
                << index_dtype;
            PrimExpr remaining = std::move(offset);
            for (size_t i = 0; i < shape.size(); ++i) {
              PrimExpr stride = make_const(index_dtype, 1);
              for (size_t j = i + 1; j < shape.size(); ++j) {
                PrimExpr dim = shape[j];
                if (dim.dtype() != index_dtype) {
                  dim = tirx::Cast(index_dtype, dim);
                }
                stride = stride * dim;
              }
              PrimExpr idx = FloorDiv(remaining, stride);
              remaining = FloorMod(remaining, stride);
              indices.push_back(idx);
            }
            return indices;
          };
          Array<PrimExpr> start_indices =
              linear_to_indices(offset, buffer_shape);
          Array<PrimExpr> end_indices =
              linear_to_indices(offset + extent, buffer_shape);
          for (size_t i = 0; i < buffer_shape.size(); ++i) {
            buffer_ranges.push_back(Range::FromMinExtent(
                start_indices[i], end_indices[i] - start_indices[i]));
          }
        }
        AccessEntry e{.cset = {constr_stack_}};
        e.threads = env_threads();
        e.dtype = dtype;
        e.buffer = GetRef<Var>(buffer_var);
        e.buffer_ranges = buffer_ranges;
        e.is_pointer_access = true;
        e.is_atomic = (atomic_dst_ptr_depth_ > 0);
        e.touched = {
            arith::IntSet::FromRange(Range::FromMinExtent(offset, extent))};
        e.scope = scope;
        if (flag->value & 1) {
          e.type = kRead;
          e.is_async_copy = (tma_depth_ > 0 || cp_async_depth_ > 0);
          curr_stmt_.access.emplace_back(e);
        }
        if (flag->value & 2) {
          e.type = kWrite;
          e.is_async_copy = (tma_depth_ > 0 || cp_async_depth_ > 0);
          curr_stmt_.access.emplace_back(e);
        }
      }
      ConstrVisitor::VisitExpr_(op);
    } else if (op->op.same_as(builtin::tvm_storage_sync())) {
      ICHECK(allow_append_);
      const std::string &s = op->args[0].as<StringImmNode>()->value;
      if (s != "warp" && s != "cluster") {
        StorageScope scope = StorageScope::Create(s);
        AccessEntry e{.cset = {constr_stack_}};
        e.threads = env_threads();
        e.type = kSync;
        e.scope = StorageScope::Create(s);
        curr_stmt_.access.emplace_back(std::move(e));
      }
    } else if (op->op.same_as(tl::sync_grid())) {
      // grid.sync() synchronizes every thread of every block and is a full
      // memory fence, so it subsumes a block-level barrier for any storage
      // scope planned here.
      ICHECK(allow_append_);
      AccessEntry e{.cset = {constr_stack_}};
      e.threads = env_threads();
      e.type = kSync;
      e.scope = sync_scope_;
      curr_stmt_.access.emplace_back(std::move(e));
    } else {
      ConstrVisitor::VisitExpr_(op);
    }
  }

  void SetBufferDataToBuffer(const Var &buffer_var, const Buffer &buffer) {
    buffer_data_to_buffer_.Set(buffer_var, buffer);
  }

  std::vector<AccessEntry> Summarize(std::vector<StmtEntry> seq,
                                     const ForNode *loop) {
    // Redirect all "shared.dyn" buffer access to the same buffer var
    // so that the accesses can be planned together.
    Var shared_dyn_buf;
    for (StmtEntry &entry : seq) {
      for (AccessEntry &access : entry.access) {
        if (access.scope.rank == StorageRank::kShared &&
            access.scope.tag == ".dyn" && access.buffer.defined()) {
          if (!shared_dyn_buf.defined()) {
            shared_dyn_buf = access.buffer;
          } else {
            access.buffer = shared_dyn_buf;
          }
        }
      }
    }

    // Unsynced reads and writes
    std::vector<AccessEntry> reads;
    std::vector<AccessEntry> writes;
    // if it is a loop, rotate two times to consider effect of loop.
    // simulation based approach to find dependencies
    for (size_t i = 0; i < seq.size(); ++i) {
      const StmtEntry &s = seq[i];
      // check if sync before statement is needed.
      bool sync_before_stmt = (syncs_inserted_.count(s.stmt) != 0);
      // Apply the syncs added already.

      if (sync_before_stmt) {
        reads.clear();
        writes.clear();
      }

      for (const AccessEntry &acc : s.access) {
        if (acc.type == kRead) {
          // Same-iteration conflict: loop=nullptr
          if (FindConflict(writes, acc, nullptr)) {
            sync_before_stmt = true;
            break;
          }
        } else if (acc.type == kWrite) {
          // Same-iteration conflict: loop=nullptr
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
      // If sync is inserted. remove the irrelevant things.
      if (sync_before_stmt) {
        reads.clear();
        writes.clear();
      }
      // Add the read/write of current statement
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
    if (loop != nullptr) {
      // Check if the loop body contains any reads in the same sync scope.
      // If there are reads, we conservatively keep the sync within the loop
      // body to preserve per-iteration ordering when needed. If there are no
      // reads (e.g., only writes to shared.dyn), we can safely hoist the sync
      // to before the loop to avoid redundant barriers.
      bool has_read_in_scope = false;
      for (const StmtEntry &s : seq) {
        for (const AccessEntry &acc : s.access) {
          if (acc.type == kRead && acc.scope == sync_scope_) {
            has_read_in_scope = true;
            break;
          }
        }
        if (has_read_in_scope)
          break;
      }
      // Loop-carried dependency analysis using symbolic iteration shift.
      // We compare accesses at iteration i (end of loop, stored in
      // reads/writes) with accesses at iteration i+step (beginning of next
      // iteration). By substituting loop_var -> loop_var + step in the "next
      // iteration" indices, we can precisely determine if there's a true
      // dependency.
      //
      // Examples:
      // - A[i] write, A[i] read: No loop-carry (same iteration access)
      // - A[i] write, A[i+1] read: After shift, comparing A[i] vs A[i+1],
      // disjoint
      // - A[i] write, A[i-1] read: After shift, comparing A[i] vs A[i],
      // conflict!
      // - A[i%2] write, A[i%2] read: After shift, comparing A[i%2] vs
      // A[(i+1)%2],
      //   which are disjoint for modulo buffering
      for (size_t i = 0; i < seq.size(); ++i) {
        const StmtEntry &s = seq[i];
        if (syncs_inserted_.count(s.stmt) != 0)
          break;
        if (reads.empty() && writes.empty())
          break;
        bool need_loop_sync = false;
        for (const AccessEntry &acc : s.access) {
          if (acc.type == kRead) {
            // Loop-carry conflict: pass loop for iteration shift analysis
            if (FindConflict(writes, acc, loop)) {
              need_loop_sync = true;
              break;
            }
          } else if (acc.type == kWrite) {
            // Loop-carry conflict: pass loop for iteration shift analysis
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
            // Mark the loop itself to receive a sync before it, instead of
            // inserting inside the loop body. This ensures a single sync is
            // emitted outside the loop and avoids per-iteration overhead.
            insert_syncs(loop);
          } else {
            // Fall back to inserting before the first conflicting statement
            // inside the loop to maintain correctness when reads are present.
            insert_syncs(s.stmt);
          }
          break;
        }
      }
    }
    // return the exposed entries, remove unnecessary ones.
    int sync_count = 0;
    // head are before first sync, tail are after last sync
    std::vector<AccessEntry> head, tail;
    AccessEntry esync{.cset = {constr_stack_}};
    esync.threads = this->env_threads();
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
  // The syncs inserted before each statement
  std::unordered_set<const Object *> syncs_inserted_;
  const Array<IterVar> &env_threads() const { return env_threads_; }

private:
  ConditionThreadProperty AnalyzeExprProperty(const PrimExpr &expr) const {
    arith::Analyzer analyzer;
    ConstrSet constr_set = GetConstrSet();
    constr_set.Populate(analyzer);
    ConditionThreadPropertyChecker checker(&analyzer, env_threads_,
                                           let_var_properties_, warp_size_);
    return checker.AnalyzeExpr(expr);
  }

  bool Enabled(const VarNode *buf, const StorageScope &scope) {
    return in_device_env() && scope == sync_scope_;
  }
  /*! \return whether we are in device environment. */
  bool in_device_env() const { return in_device_env_; }

  // whether access appending is enabled.
  bool allow_append_{false};
  // Whether we are in device environment
  bool in_device_env_{false};
  // Nesting depth of tma_load/tma_load_im2col calls
  int tma_depth_{0};
  // Nesting depth of cp.async calls (ptx_cp_async)
  int cp_async_depth_{0};
  // Whether we're visiting the pointer argument expression of an atomic call
  // (e.g., atomic_add/atomic_max/atomic_load). When > 0, accesses produced by
  // the pointer metadata ops are tagged as atomic.
  int atomic_dst_ptr_depth_{0};
  // the current free stmt entry.
  StmtEntry curr_stmt_;
  // The involving threads
  Array<IterVar> env_threads_;
  // Thread-uniform/runtime properties for let-bound vars visible in the
  // current lexical scope.
  std::unordered_map<const VarNode *, ConditionThreadProperty>
      let_var_properties_;
  // The buffer map
  Map<Var, Buffer> buffer_data_to_buffer_;
  // synchronization scope
  StorageScope sync_scope_;
  // warp size from target
  int warp_size_;

  void insert_syncs(const Object *obj) {
    if (syncs_inserted_.count(obj))
      return;
    syncs_inserted_.insert(obj);
  }
  bool PointerAccessIsDisjoint(const AccessEntry &lhs, const AccessEntry &rhs) {
    if (lhs.touched.size() != 1 || rhs.touched.size() != 1) {
      return false;
    }
    ConstrSet prev_cset{lhs.cset};
    ConstrSet curr_cset{rhs.cset};
    arith::Analyzer analyzer;

    struct ThreadVarInfo {
      const char *name_prev;
      const char *name_curr;
    } thread_vars[] = {
        {"tx1", "tx2"},
        {"ty1", "ty2"},
        {"tz1", "tz2"},
    };
    PrimExpr lhs_min = analyzer.Simplify(lhs.touched[0].min());
    PrimExpr lhs_max = analyzer.Simplify(lhs.touched[0].max());
    PrimExpr rhs_min = analyzer.Simplify(rhs.touched[0].min());
    PrimExpr rhs_max = analyzer.Simplify(rhs.touched[0].max());
    // A touched interval relaxed to (half-)unbounded carries TVM's symbolic
    // infinity sentinels, which are handle-typed vars: comparing them against
    // integer offsets throws a dtype mismatch inside tvm::less. An unbounded
    // side can never prove disjointness anyway (e.g. an atomic whose index is
    // a data-dependent load), so answer conservatively.
    for (const PrimExpr &bound : {lhs_min, lhs_max, rhs_min, rhs_max}) {
      if (!bound.dtype().is_int() && !bound.dtype().is_uint()) {
        return false;
      }
    }
    Map<Var, PrimExpr> prev_sub, curr_sub;
    for (unsigned idx = 0; idx != 3; ++idx) {
      auto &info = thread_vars[idx];
      Var old_prev_var = lhs.threads[lhs.threads.size() + idx - 3]->var;
      Var old_curr_var = rhs.threads[rhs.threads.size() + idx - 3]->var;
      prev_sub.Set(old_prev_var, Var(info.name_prev, old_prev_var.dtype()));
      curr_sub.Set(old_curr_var, Var(info.name_curr, old_curr_var.dtype()));
    }
    // Two threads here as well, so every per-thread bind needs its own copy;
    // sharing one would force the two thread variables to agree. Ranges stay
    // shared: an enclosing iteration variable is the same for both sides.
    prev_cset = prev_cset.RenameFrom("<PREV>", prev_sub, std::nullopt,
                                     /*rename_ranges=*/false);
    curr_cset = curr_cset.RenameFrom("<CURR>", curr_sub, std::nullopt,
                                     /*rename_ranges=*/false);
    lhs_min = Substitute(lhs_min, prev_sub);
    lhs_max = Substitute(lhs_max, prev_sub);
    rhs_min = Substitute(rhs_min, curr_sub);
    rhs_max = Substitute(rhs_max, curr_sub);
    // Lower to predicates before merging so that a variable bound to different
    // values on the two sides does not trip the analyzer's re-bind check.
    prev_cset.ToConstraints()
        .Merge(curr_cset.ToConstraints())
        .Populate(analyzer);

    if (analyzer.CanProve(lhs_max < rhs_min,
                          arith::ProofStrength::kSymbolicBound)) {
      return true;
    }
    if (analyzer.CanProve(rhs_max < lhs_min,
                          arith::ProofStrength::kSymbolicBound)) {
      return true;
    }
    return false;
  }
  void print_access_tentry(const AccessEntry &access,
                           bool print_constr = false) {
    std::ostringstream output;

    output << "Access Entry Information:\n";
    output << "  Buffer: " << access.buffer << "\n";
    output << "  Buffer Name: " << access.buffer_name << "\n";
    output << "  Data Type: " << access.dtype << "\n";

    std::string type_str;
    switch (access.type) {
    case kRead:
      type_str = "Read";
      break;
    case kWrite:
      type_str = "Write";
      break;
    case kSync:
      type_str = "Sync";
      break;
    case kAlloc:
      type_str = "Alloc";
      break;
    case kReadAcquire:
      type_str = "ReadAcquire";
      break;
    default:
      type_str = "Unknown";
      break;
    }
    output << "  Access Type: " << type_str << "\n";

    output << "  Storage Scope: " << access.scope.to_string() << "\n";

    output << "  Threads: [";
    for (size_t i = 0; i < access.threads.size(); ++i) {
      if (i > 0)
        output << ", ";
      output << access.threads[i]->thread_tag;
    }
    output << "]\n";

    if (print_constr) {
      output << "  Constraint: {";
      arith::Analyzer analyzer_;
      access.cset.Populate(analyzer_);
      output << analyzer_.z3_prover.GetSMTLIB2(std::nullopt);
      output << "}\n";
    }

    output << "  Buffer Indices: [";
    for (size_t i = 0; i < access.buffer_indices.size(); ++i) {
      if (i > 0)
        output << ", ";
      output << access.buffer_indices[i];
    }
    output << "]\n";

    if (!access.buffer_ranges.empty()) {
      output << "  Buffer Ranges: [";
      for (size_t i = 0; i < access.buffer_ranges.size(); ++i) {
        if (i > 0)
          output << ", ";
        output << "[" << access.buffer_ranges[i]->min << ", "
               << access.buffer_ranges[i]->extent << "]";
      }
      output << "]\n";
    }

    if (!access.touched.empty()) {
      output << "  Touched Ranges: [";
      for (size_t i = 0; i < access.touched.size(); ++i) {
        if (i > 0)
          output << ", ";
        output << access.touched[i];
      }
      output << "]\n";
    }

    output << "  Flags: ";
    output << "is_pointer_access="
           << (access.is_pointer_access ? "true" : "false");
    output << ", is_async_copy=" << (access.is_async_copy ? "true" : "false");

    LOG(WARNING) << output.str();
  }
  /*!
   * \brief Check if two access entries conflict, considering loop-carried
   * dependencies.
   *
   * For loop-carry analysis, we use symbolic iteration shift: instead of
   * treating loop_carry as a simple flag, we substitute loop_var with
   * loop_var + step in the "next iteration" access indices and check if they
   * overlap with the "current iteration" access indices.
   *
   * For unit-step loops, this proves that A[i] and A[i+1] are disjoint and
   * detects the distance-one dependency between A[i] and A[i-1].
   *
   * \param prev The access entry from the previous/current iteration
   * \param curr The access entry to check against
   * \param loop The loop node for loop-carry analysis, nullptr for
   * same-iteration
   * \return true if the accesses conflict and need synchronization
   */
  bool FindConflict(const AccessEntry &prev, const AccessEntry &curr,
                    const ForNode *loop) {
    // Special case: ignore conflicts between async-copy writes (e.g., TMA
    // loads into shared memory). Multiple async writes do not require
    // interspersed barriers among themselves. We still respect conflicts with
    // reads to ensure visibility before consumption.
    if (prev.type == kWrite && curr.type == kWrite && prev.is_async_copy &&
        curr.is_async_copy) {
      return false;
    }
    // Access to different buffers does not conflict.
    if (!prev.buffer.same_as(curr.buffer)) {
      return false;
    }

    // Atomic ops already provide correctness for concurrent access.
    // Inserting a barrier between atomics is unnecessary and can change
    // program behavior (e.g., atomics with return values).
    if (prev.is_atomic && curr.is_atomic) {
      return false;
    }

    if (prev.buffer_indices.size() != curr.buffer_indices.size()) {
      // They are not the same indices, should be conflict.
      return true;
    }

    if (prev.is_pointer_access || curr.is_pointer_access) {
      // For accesses created via tvm_access_ptr we may still be able to prove
      // disjointness using their byte ranges. If both sides expose a touched
      // interval and we can show they don't overlap, skip the conflict.
      if (prev.is_pointer_access && curr.is_pointer_access &&
          PointerAccessIsDisjoint(prev, curr)) {
        return false;
      }
      // Otherwise fall back to the conservative answer: treat them as
      // overlapping.
      return true;
    }

    // Build substitution map for loop-carry analysis
    // For loop-carry, we compare: Iter(i) vs Iter(i+step)
    // prev represents access at iteration i (end of loop body)
    // curr represents access at iteration i+step (beginning of next iteration)
    Map<Var, PrimExpr> loop_shift_sub;
    PrimExpr adjusted_extent;
    if (loop != nullptr) {
      PrimExpr step =
          loop->step.value_or(make_const(loop->loop_var.dtype(), 1));
      loop_shift_sub.Set(loop->loop_var, loop->loop_var + step);
      // Only iterations with i + step < min + extent have a successor.
      adjusted_extent = loop->extent - step;
    }

    // Check if indices are the same (considering loop shift)
    bool has_same_index = true;
    for (size_t i = 0; i < prev.buffer_indices.size(); i++) {
      const auto &prev_indice = prev.buffer_indices[i];
      PrimExpr curr_indice = curr.buffer_indices[i];

      // For loop-carry, shift the curr index to represent next iteration
      if (loop != nullptr) {
        curr_indice = Substitute(curr_indice, loop_shift_sub);
      }

      if (!ExprDeepEqual()(prev_indice, curr_indice)) {
        has_same_index = false;
        break;
      }
    }

    // When shared-memory allocation reuse aliases buffers with different
    // element sizes, equal logical indices do not imply equal byte addresses
    // (e.g. float32 index i aliases fp8 index 4*i). Fall through to byte-range
    // analysis in that case so cross-thread WAR/RAW hazards are not missed.
    bool same_index_means_same_byte = prev.dtype.bytes() == curr.dtype.bytes();
    if (has_same_index && same_index_means_same_byte) {
      // Use Z3 to check if prev and curr constraints are equivalent.
      // If equivalent, the same set of threads execute both accesses, so no
      // sync is needed.
      PrimExpr prev_constr = prev.cset.ToConjunction();
      PrimExpr curr_constr = curr.cset.ToConjunction();

      arith::Analyzer analyzer;
      for (const auto &iv : prev.threads) {
        if (iv->dom.defined()) {
          analyzer.Bind(iv->var, iv->dom);
        }
      }
      // Add loop variable constraint for loop-carry analysis
      if (loop != nullptr) {
        analyzer.Bind(loop->loop_var,
                      Range::FromMinExtent(loop->min, adjusted_extent));
      }

      // Check P => C: ¬P ∨ C
      bool prev_implies_curr = analyzer.z3_prover.CanProve(
          tirx::Or(tirx::Not(prev_constr), curr_constr));
      // Check C => P: ¬C ∨ P
      bool curr_implies_prev = analyzer.z3_prover.CanProve(
          tirx::Or(tirx::Not(curr_constr), prev_constr));

      if (prev_implies_curr && curr_implies_prev) {
        // Same index, same participants: a collision would mean two threads
        // wrote one location (RAR never reaches FindConflict), which is
        // undefined behaviour rather than a hazard to order.
        return false;
      }
      // Unequal participation alone says nothing about two threads reaching the
      // same address; a real same-index hazard needs a non-injective index too,
      // which the cross-thread proof below decides. Fall through.
    }

    // Proving the addresses unequal shows the index is injective over the
    // participating threads, which rules out a hazard for any pair of indices.
    bool range_is_overlap = true;

    for (size_t i = 0; i < prev.buffer_indices.size(); i++) {
      auto prev_dtype = prev.dtype;
      auto curr_dtype = curr.dtype;

      const auto &prev_indice = prev.buffer_indices[i];
      PrimExpr curr_indice = curr.buffer_indices[i];

      // For loop-carry, shift the curr index to represent next iteration
      if (loop != nullptr) {
        curr_indice = Substitute(curr_indice, loop_shift_sub);
      }

      PrimExpr prev_indice_bytes = prev_indice * prev_dtype.bytes();
      PrimExpr curr_indice_bytes = curr_indice * curr_dtype.bytes();

      ConstrSet prev_cset{prev.cset};
      ConstrSet curr_cset{curr.cset};
      arith::Analyzer analyzer;

      // Add loop variable constraint for loop-carry analysis
      if (loop != nullptr) {
        analyzer.Bind(loop->loop_var,
                      Range::FromMinExtent(loop->min, adjusted_extent));
      }

      // A same-iteration WAW must model two distinct threads: program order
      // already orders writes from one thread, while writes from different
      // threads may target the same address and require a barrier. Keep the
      // existing loop-carried WAW model unchanged; correctly extending that
      // case also requires shifting its constraints and placing the barrier
      // inside the loop.
      bool is_same_iteration_waw =
          loop == nullptr && prev.type == kWrite && curr.type == kWrite;
      bool use_distinct_threads =
          prev.type != curr.type || is_same_iteration_waw;

      PrimExpr thread_condition = Bool(false);
      Map<Var, PrimExpr> prev_sub, curr_sub;

      const char *thread_names[] = {"tx", "ty", "tz"};
      for (unsigned idx = 0; idx != 3; ++idx) {
        Var old_prev_var = prev.threads[prev.threads.size() + idx - 3]->var;
        Var old_curr_var = curr.threads[curr.threads.size() + idx - 3]->var;

        if (!use_distinct_threads) {
          // For RAR/loop-carried WAW, share the thread instance.
          Var shared_var(thread_names[idx], old_prev_var.dtype());
          prev_sub.Set(old_prev_var, shared_var);
          curr_sub.Set(old_curr_var, shared_var);
        } else {
          // For RAW/WAR/same-iteration WAW: model cross-thread access.
          Var prev_var(std::string(thread_names[idx]) + "1",
                       old_prev_var.dtype());
          Var curr_var(std::string(thread_names[idx]) + "2",
                       old_curr_var.dtype());
          thread_condition =
              tirx::Or(thread_condition, tirx::NE(prev_var, curr_var));
          prev_sub.Set(old_prev_var, prev_var);
          curr_sub.Set(old_curr_var, curr_var);
        }
      }
      if (use_distinct_threads) {
        analyzer.EnterConstraint(thread_condition);
      }
      // Two instances in one analyzer, so per-instance binds need their own
      // copy; see ConstrSet::RenameFrom. They differ for cross-thread proofs
      // (RAW/WAR/same-iteration WAW) or for two loop iterations. Otherwise the
      // pair represents one execution, where renaming would only lose the bind.
      if (use_distinct_threads || loop != nullptr) {
        prev_cset = prev_cset.RenameFrom("<PREV>", prev_sub, std::nullopt,
                                         /*rename_ranges=*/false);
        curr_cset = curr_cset.RenameFrom("<CURR>", curr_sub, std::nullopt,
                                         /*rename_ranges=*/false);
      } else {
        prev_cset = prev_cset.Substitute(prev_sub);
        curr_cset = curr_cset.Substitute(curr_sub);
      }
      // Lower to predicates before merging: the analyzer already binds the loop
      // variable to an adjusted range above while each side still carries its
      // full range, so keeping the binds would trip the re-bind check.
      prev_cset.ToConstraints()
          .Merge(curr_cset.ToConstraints())
          .Populate(analyzer);
      bool provably_disjoint = false;

      prev_indice_bytes =
          analyzer.Simplify(Substitute(prev_indice_bytes, prev_sub));
      curr_indice_bytes =
          analyzer.Simplify(Substitute(curr_indice_bytes, curr_sub));

      // Handle Ramp expressions by creating a new index variable
      if (const RampNode *prev_ramp = prev_indice_bytes.as<RampNode>()) {
        DataType prev_index_dtype = prev_ramp->base.dtype();
        Var prev_idx("prev_idx", prev_index_dtype);
        analyzer.Bind(prev_idx, Range::FromMinExtent(0, prev_ramp->lanes));

        prev_indice_bytes = prev_ramp->base + prev_idx * prev_ramp->stride;
      }

      if (const RampNode *curr_ramp = curr_indice_bytes.as<RampNode>()) {
        DataType curr_index_dtype = curr_ramp->base.dtype();
        Var curr_idx("curr_idx", curr_index_dtype);
        analyzer.Bind(curr_idx, Range::FromMinExtent(0, curr_ramp->lanes));
        curr_indice_bytes = curr_ramp->base + curr_idx * curr_ramp->stride;
      }

      // Now handle the simplified expressions
      if (prev_indice_bytes.dtype().is_scalar() &&
          curr_indice_bytes.dtype().is_scalar()) {
        if (prev_indice_bytes.dtype() != curr_indice_bytes.dtype()) {
          if (prev_indice_bytes.dtype().bits() <
              curr_indice_bytes.dtype().bits()) {
            prev_indice_bytes =
                tirx::Cast(curr_indice_bytes.dtype(), prev_indice_bytes);
          } else {
            curr_indice_bytes =
                tirx::Cast(prev_indice_bytes.dtype(), curr_indice_bytes);
          }
        }
        ICHECK(prev_indice_bytes.dtype() == curr_indice_bytes.dtype());
        provably_disjoint =
            analyzer.CanProve(tirx::NE(prev_indice_bytes, curr_indice_bytes));
      } else {
        try {
          auto prev_min = analyzer.Simplify(
              Substitute(prev.touched[i].min() * prev_dtype.bytes(), prev_sub));
          auto prev_max = analyzer.Simplify(
              Substitute(prev.touched[i].max() * prev_dtype.bytes(), prev_sub));
          auto curr_min = analyzer.Simplify(
              Substitute(curr.touched[i].min() * curr_dtype.bytes(), curr_sub));
          auto curr_max = analyzer.Simplify(
              Substitute(curr.touched[i].max() * curr_dtype.bytes(), curr_sub));
          provably_disjoint = analyzer.CanProve(analyzer.Simplify(
              tirx::Or(prev_min > curr_max, curr_min > prev_max)));
        } catch (const std::exception &e) {
          auto prev_bound = analyzer.const_int_bound(prev_indice_bytes);
          auto curr_bound = analyzer.const_int_bound(curr_indice_bytes);
          if (prev_bound.defined() && curr_bound.defined()) {
            if ((prev_bound->min_value) > (curr_bound->max_value) ||
                (curr_bound->min_value) > (prev_bound->max_value)) {
              range_is_overlap = false;
              break;
            }
          }
        }
        // if (!provably_disjoint) {
        //   LOG(WARNING) << analyzer.z3_prover.GetStats();
        //   LOG(WARNING) <<
        //   analyzer.z3_prover.GetSMTLIB2(tirx::Not(tirx::Or(prev_min >
        //   curr_max, curr_min > prev_max)));
        // }
      }

      if (provably_disjoint) {
        range_is_overlap = false;
        break;
      }
    }

    return range_is_overlap;
  }

  bool FindConflict(const std::vector<AccessEntry> &prev,
                    const AccessEntry &curr, const ForNode *loop) {
    for (const AccessEntry &x : prev) {
      if (FindConflict(x, curr, loop)) {
        return true;
      }
    }
    return false;
  }
};

PrimFunc TileLangThreadSync(PrimFunc func,
                            const std::vector<StorageScope> &sync_scopes) {
  if (sync_scopes.empty()) {
    return func;
  }
  Stmt stmt = func->body;
  // Get warp size from target, defaulting to 32 if not available
  int warp_size = 32;
  if (auto target = func->GetAttr<Target>(tvm::attr::kTarget)) {
    warp_size = target.value()
                    ->GetAttr<Integer>("thread_warp_size", 32)
                    .value()
                    .IntValue();
  }
  for (const StorageScope &sync_scope : sync_scopes) {
    if (sync_scope.rank == StorageRank::kShared && sync_scope.tag.empty()) {
      stmt = ThreadSyncAfterWaitGroupInserter(sync_scope)(stmt);
    }
    TileLangThreadSyncPlanner planner(sync_scope, warp_size);
    for (const auto &[_, buffer] : func->buffer_map) {
      planner.SetBufferDataToBuffer(buffer->data, buffer);
    }
    planner(stmt);
    stmt = ThreadSyncInserter(sync_scope,
                              planner.syncs_inserted_)(std::move(stmt));
  }
  // Assign partial-sync ids only after all scopes have been planned. The same
  // thread group can then reuse an id across scopes, while disjoint groups and
  // explicitly numbered barriers remain isolated.
  func.CopyOnWrite()->body =
      ThreadPartialSyncRewriter::Rewrite(std::move(stmt), warp_size);
  return func;
}

using namespace tirx::transform;

namespace transform {

tvm::transform::Pass
ThreadSync(const ffi::Variant<String, Array<String>> &storage_scope) {
  Array<String> storage_scopes;
  if (auto scope = storage_scope.as<String>()) {
    storage_scopes.push_back(scope.value());
  } else {
    storage_scopes = storage_scope.get<Array<String>>();
  }

  std::vector<StorageScope> sync_scopes;
  for (const String &scope : storage_scopes) {
    StorageScope sync_scope = StorageScope::Create(scope);
    if (sync_scope.rank != StorageRank::kGlobal) {
      sync_scopes.push_back(std::move(sync_scope));
    }
  }
  auto pass_func = [sync_scopes = std::move(sync_scopes)](
                       PrimFunc f, const IRModule &m, const PassContext &ctx) {
    // Check if thread storage sync is disabled
    bool disable_syncthreads =
        ctx->GetConfig(kDisableThreadStorageSync, Bool(false)).value()->value;
    if (disable_syncthreads) {
      return f;
    }
    return tl::TileLangThreadSync(std::move(f), sync_scopes);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.ThreadSync", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.ThreadSync", ThreadSync);
}

} // namespace transform
} // namespace tl
} // namespace tvm
