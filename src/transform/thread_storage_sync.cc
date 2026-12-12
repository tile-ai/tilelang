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
#include "cuda/target_utils.h"
#include "runtime/thread_storage_scope.h"
#include "support/check.h"
#include "tir/transforms/ir_utils.h"
#include "tvm/ir/expr.h"
#include <algorithm>
#include <array>
#include <limits>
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
#include <tvm/tirx/expr_functor.h>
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

using SyncConstraintMap = std::unordered_map<Stmt, std::vector<ConstrSet>,
                                             ObjectPtrHash, ObjectPtrEqual>;

class SyncConstraintCollector : public ConstrVisitor {
public:
  struct Result {
    SyncConstraintMap constraints;
    std::unordered_set<size_t> used_barrier_ids;
    bool has_runtime_barrier_id = false;
  };

  static Result Collect(const Stmt &stmt) {
    SyncConstraintCollector collector;
    collector(stmt);
    // Collector and rewriter traverse statements in the same order; reverse so
    // each occurrence can pop its own context from the back.
    for (auto &[_, contexts] : collector.result_.constraints) {
      std::reverse(contexts.begin(), contexts.end());
    }
    return std::move(collector.result_);
  }

private:
  void VisitStmt_(const EvaluateNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (call && call->op.same_as(builtin::tvm_storage_sync()) &&
        call->args.size() == 1) {
      if (const auto *scope = call->args[0].as<StringImmNode>();
          scope && (scope->value == "shared" || scope->value == "shared.dyn")) {
        // Different Evaluate sites can share a Call node; record per Stmt site.
        result_.constraints[GetRef<Stmt>(op)].push_back(GetConstrSet());
      }
    }
    ConstrVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    // Reserve IDs from earlier ThreadSync runs and explicit partial syncs so
    // newly assigned barriers never alias them.
    if (op->op.same_as(builtin::tvm_storage_sync()) &&
        (op->args.size() == 2 || op->args.size() == 3)) {
      if (const auto *scope = op->args[0].as<StringImmNode>();
          scope && (scope->value == "shared" || scope->value == "shared.dyn")) {
        ReserveBarrierId_(op->args[1]);
      }
    } else if (op->op.same_as(tl::named_barrier_arrive()) &&
               op->args.size() == 2) {
      ReserveBarrierId_(op->args[0]);
    }
    ConstrVisitor::VisitExpr_(op);
  }

  void ReserveBarrierId_(const PrimExpr &value) {
    if (const auto *id = value.as<IntImmNode>()) {
      result_.used_barrier_ids.insert(static_cast<size_t>(id->value));
    } else {
      result_.has_runtime_barrier_id = true;
    }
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

  Result result_;
};

bool IsBitwiseOp(const CallNode *op) {
  return op->op.same_as(builtin::bitwise_and()) ||
         op->op.same_as(builtin::bitwise_or()) ||
         op->op.same_as(builtin::bitwise_xor()) ||
         op->op.same_as(builtin::bitwise_not()) ||
         op->op.same_as(builtin::shift_left()) ||
         op->op.same_as(builtin::shift_right());
}

bool IsThreadStateIntrinsic(const CallNode *op) {
  return op->op.same_as(tl::get_warp_idx()) ||
         op->op.same_as(tl::get_warp_idx_sync()) ||
         op->op.same_as(tl::get_lane_idx()) ||
         op->op.same_as(tl::get_warp_group_idx()) ||
         op->op.same_as(tl::tl_shuffle_elect());
}

bool IsThreadPrivateScope(const ffi::String &scope) {
  return !scope.empty() && !scope.starts_with("global") &&
         !scope.starts_with("shared") && !scope.starts_with("texture");
}

void SplitConjuncts(PrimExpr condition,
                    const std::unordered_map<const VarNode *, PrimExpr> &binds,
                    bool negate,
                    std::array<std::unordered_set<const VarNode *>, 2> &seen,
                    Array<PrimExpr> &out) {
  while (const auto *var = condition.as<VarNode>()) {
    auto it = binds.find(var);
    if (it == binds.end()) {
      break;
    }
    // A repeated SSA alias contributes identical conjuncts at this polarity.
    if (!seen[negate].insert(var).second) {
      return;
    }
    condition = it->second;
  }
  if (const auto *op = condition.as<NotNode>()) {
    SplitConjuncts(op->a, binds, !negate, seen, out);
    return;
  }
  if (!negate) {
    if (const auto *op = condition.as<AndNode>()) {
      SplitConjuncts(op->a, binds, false, seen, out);
      SplitConjuncts(op->b, binds, false, seen, out);
      return;
    }
  } else if (const auto *op = condition.as<OrNode>()) {
    SplitConjuncts(op->a, binds, true, seen, out);
    SplitConjuncts(op->b, binds, true, seen, out);
    return;
  }
  if (const auto *op = condition.as<CallNode>();
      op && op->op.same_as(builtin::likely()) && op->args.size() == 1) {
    SplitConjuncts(op->args[0], binds, negate, seen, out);
    return;
  }
  out.push_back(negate ? !condition : condition);
}

struct ConditionThreadProperty {
  bool runtime{false};
  bool block_uniform{true};
  bool reusable{true};
  bool reads_private_storage{false};

  void Merge(const ConditionThreadProperty &other) {
    runtime |= other.runtime;
    block_uniform &= other.block_uniform;
    reusable &= other.reusable;
    reads_private_storage |= other.reads_private_storage;
  }
};

class ConditionThreadPropertyChecker : public ExprVisitor {
public:
  ConditionThreadPropertyChecker(
      const Array<IterVar> &env_threads,
      const std::unordered_map<const VarNode *, ConditionThreadProperty> &binds)
      : env_threads_(env_threads), binds_(binds) {}

  ConditionThreadProperty Analyze(const PrimExpr &expr) {
    property_ = {};
    VisitExpr(expr);
    return property_;
  }

private:
  void VisitExpr_(const VarNode *op) final {
    if (const auto *ptr = op->type_annotation.as<PointerTypeNode>()) {
      property_.reads_private_storage |=
          IsThreadPrivateScope(ptr->storage_scope);
    }
    for (const auto &iv : env_threads_) {
      if (iv->var.get() == op &&
          runtime::ThreadScope::Create(iv->thread_tag).rank == 1) {
        property_.block_uniform = false;
        return;
      }
    }
    for (auto it = local_binds_.rbegin(); it != local_binds_.rend(); ++it) {
      if (it->first == op) {
        property_.Merge(it->second);
        return;
      }
    }
    if (auto it = binds_.find(op); it != binds_.end()) {
      property_.Merge(it->second);
    } else {
      // Parameters, blockIdx, and serial loop vars are shared across the block.
      property_.runtime = true;
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    property_.runtime = true;
    property_.reusable = false;
    property_.reads_private_storage |= IsThreadPrivateScope(op->buffer.scope());
    // Uniform fragment guards (e.g. T.any_of(local_fragment[:])) stay
    // block-uniform unless their indices depend on threadIdx.
    ExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const ProducerLoadNode *op) final {
    property_.runtime = true;
    property_.reusable = false;
    ExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const LetNode *op) final {
    ConditionThreadProperty saved = property_;
    ConditionThreadProperty value_prop = Analyze(op->value);
    property_ = saved;
    property_.runtime |= value_prop.runtime;
    property_.reusable &= value_prop.reusable;
    property_.reads_private_storage |= value_prop.reads_private_storage;
    if (!value_prop.reusable && !value_prop.block_uniform) {
      property_.block_uniform = false;
    }
    local_binds_.emplace_back(op->var.get(), value_prop);
    VisitExpr(op->body);
    local_binds_.pop_back();
  }

  void VisitExpr_(const CallNode *op) final {
    if (!IsBitwiseOp(op) && !op->op.same_as(builtin::likely()) &&
        !op->op.same_as(builtin::if_then_else())) {
      property_.runtime = true;
      property_.reusable = false;
      // Stateful calls and implicit thread intrinsics may vary per thread even
      // when their explicit arguments are uniform. Special call-arg annotations
      // (tvm_access_ptr, type_annotation) only describe pointer arguments.
      static const auto effects =
          Op::GetAttrMap<TCallEffectKind>("TCallEffectKind");
      auto call_op = op->op.as<Op>();
      int effect = (call_op.has_value() && effects.count(call_op.value()))
                       ? effects[call_op.value()]->value
                       : static_cast<int>(CallEffectKind::kOpaque);
      bool stateful =
          effect > static_cast<int>(CallEffectKind::kPure) &&
          effect != static_cast<int>(CallEffectKind::kSpecialCallArg);
      if (stateful || IsThreadStateIntrinsic(op)) {
        property_.block_uniform = false;
      }
    }
    ExprVisitor::VisitExpr_(op);
  }

  ConditionThreadProperty property_;
  const Array<IterVar> &env_threads_;
  const std::unordered_map<const VarNode *, ConditionThreadProperty> &binds_;
  std::vector<std::pair<const VarNode *, ConditionThreadProperty>> local_binds_;
};

// Rename Let-bound variables so instantiating a predicate for two distinct
// threads does not collapse their independent Let bindings in the prover.
class AlphaRenameLets : public ExprMutator {
public:
  explicit AlphaRenameLets(std::string suffix) : suffix_(std::move(suffix)) {}

private:
  PrimExpr VisitExpr_(const LetNode *op) final {
    PrimExpr value = VisitExpr(op->value);
    Var fresh(op->var->name_hint + suffix_, op->var.dtype());
    rename_.emplace_back(op->var.get(), fresh);
    PrimExpr body = VisitExpr(op->body);
    rename_.pop_back();
    return Let(fresh, value, body);
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    for (auto it = rename_.rbegin(); it != rename_.rend(); ++it) {
      if (it->first == op) {
        return it->second;
      }
    }
    return GetRef<PrimExpr>(op);
  }

  std::string suffix_;
  std::vector<std::pair<const VarNode *, Var>> rename_;
};

ConstrSet AlphaRenameConstrSetLets(const ConstrSet &cset,
                                   const std::string &suffix) {
  AlphaRenameLets renamer(suffix);
  ConstrSet out;
  out.constrs_.reserve(cset.constrs_.size());
  for (const Constr &c : cset.constrs_) {
    if (c.kind == Constr::kConstr) {
      out.constrs_.emplace_back(renamer(c.value), c.is_assume, c.is_assertion);
    } else if (c.kind == Constr::kBindValue) {
      out.constrs_.emplace_back(c.var, renamer(c.value));
    } else {
      out.constrs_.emplace_back(c.var,
                                Range::FromMinExtent(renamer(c.range->min),
                                                     renamer(c.range->extent)));
    }
  }
  return out;
}

/*!
 * \brief Try to prove that every thread in the block (or every lane in a
 *        hardware warp when \p warp_size > 0) reaches the same verdict on
 *        \p condition, using \p cset as premises.
 */
bool ProveConditionUniformity(const ConstrSet &cset,
                              const Array<IterVar> &env_threads,
                              const PrimExpr &condition, int warp_size = 0) {
  Map<Var, PrimExpr> sub1, sub2;
  for (const auto &iv : env_threads) {
    if (runtime::ThreadScope::Create(iv->thread_tag).rank != 1) {
      continue;
    }
    sub1.Set(iv->var, Var(iv->var->name_hint + "<T1>", iv->var.dtype()));
    sub2.Set(iv->var, Var(iv->var->name_hint + "<T2>", iv->var.dtype()));
  }
  if (sub1.empty()) {
    return true;
  }
  // Rename thread-dependent or private-storage loop ranges per thread instance
  // so two threads cannot be forced onto the same iteration value, while
  // keeping block-uniform loop variables shared across both instances.
  std::unordered_map<const VarNode *, ConditionThreadProperty> bound_props;
  ConditionThreadPropertyChecker prop_checker(env_threads, bound_props);
  for (const Constr &c : cset.constrs_) {
    if (c.kind == Constr::kBindValue) {
      bound_props[c.var.get()] = prop_checker.Analyze(c.value);
    } else if (c.kind == Constr::kBindRange && !sub1.count(c.var)) {
      ConditionThreadProperty range_prop;
      range_prop.runtime = true;
      range_prop.Merge(prop_checker.Analyze(c.range->min));
      range_prop.Merge(prop_checker.Analyze(c.range->extent));
      bound_props[c.var.get()] = range_prop;
      if (!range_prop.block_uniform || range_prop.reads_private_storage) {
        sub1.Set(c.var, Var(c.var->name_hint + "<T1>", c.var.dtype()));
        sub2.Set(c.var, Var(c.var->name_hint + "<T2>", c.var.dtype()));
      }
    }
  }
  ConstrSet c1 = AlphaRenameConstrSetLets(
      cset.RenameFrom("<T1>", sub1, std::nullopt, /*rename_ranges=*/false),
      "<T1>");
  ConstrSet c2 = AlphaRenameConstrSetLets(
      cset.RenameFrom("<T2>", sub2, std::nullopt, /*rename_ranges=*/false),
      "<T2>");
  arith::Analyzer analyzer;
  c1.ToConstraints().Merge(c2.ToConstraints()).Populate(analyzer);
  PrimExpr lhs = AlphaRenameLets("<T1>")(Substitute(condition, sub1));
  PrimExpr rhs = AlphaRenameLets("<T2>")(Substitute(condition, sub2));
  PrimExpr agree =
      tirx::Or(tirx::And(lhs, rhs), tirx::And(tirx::Not(lhs), tirx::Not(rhs)));
  if (warp_size <= 0) {
    return analyzer.CanProve(agree);
  }
  PrimExpr linear = MakeLinearThreadId(env_threads);
  PrimExpr ws = make_const(DataType::Int(64), warp_size);
  PrimExpr same_warp = FloorDiv(Substitute(linear, sub1), ws) ==
                       FloorDiv(Substitute(linear, sub2), ws);
  return analyzer.CanProve(tirx::Or(tirx::Not(same_warp), agree));
}

struct ThreadGuards {
  Array<PrimExpr> predicates;
  std::unordered_map<const VarNode *, PrimExpr> binds;
  ConstrSet uniform_premises;
  bool runtime_divergent{false};
  bool reusable{true};
};

// The planner queries a branch under its enclosing premises. The rewriter
// inspects every enclosing guard that a barrier must pass to be reached.
ThreadGuards AnalyzeThreadGuards(const ConstrSet &context,
                                 const Array<IterVar> &threads,
                                 const Optional<PrimExpr> &branch = {}) {
  ThreadGuards guards;
  auto is_env_thread = [&](const Var &var) {
    return std::any_of(threads.begin(), threads.end(),
                       [&](const IterVar &iv) { return iv->var.same_as(var); });
  };
  if (!branch.defined()) {
    // Fast path for unconditional barriers: skip SSA bind analysis when there
    // are no enclosing guard predicates or non-thread loop ranges.
    bool has_guard_or_loop = std::any_of(
        context.constrs_.begin(), context.constrs_.end(), [&](const Constr &c) {
          return (c.kind == Constr::kConstr && !c.is_assume &&
                  !c.is_assertion) ||
                 (c.kind == Constr::kBindRange && !is_env_thread(c.var));
        });
    if (!has_guard_or_loop) {
      return guards;
    }
  }
  ConstrSet premises;
  std::unordered_map<const VarNode *, ConditionThreadProperty> bound_properties;
  ConditionThreadPropertyChecker checker(threads, bound_properties);

  auto analyze = [&](const PrimExpr &condition) {
    auto condition_property = checker.Analyze(condition);
    bool reads_private = condition_property.reads_private_storage;
    if (reads_private) {
      // Preserve the existing uniform-fragment convention for private loads at
      // uniform indices, and classify the other conjuncts independently.
      guards.reusable = false;
      // Keep the planner's conservative handling of combined private/thread
      // guards; the rewriter also knows their static participant set.
      guards.runtime_divergent |=
          branch.defined() && !condition_property.block_uniform;
    }

    Array<PrimExpr> conjuncts;
    std::array<std::unordered_set<const VarNode *>, 2> seen;
    SplitConjuncts(condition, guards.binds, false, seen, conjuncts);
    for (const PrimExpr &conjunct : conjuncts) {
      if (is_one(conjunct)) {
        continue;
      }
      auto property = checker.Analyze(conjunct);
      guards.reusable &= property.reusable;
      if (!property.runtime && !property.block_uniform) {
        guards.predicates.push_back(conjunct);
      } else if (reads_private) {
        guards.runtime_divergent |= !property.block_uniform;
        continue;
      } else if (property.block_uniform ||
                 (property.reusable &&
                  ProveConditionUniformity(premises, threads, conjunct))) {
        premises.constrs_.emplace_back(conjunct);
        guards.uniform_premises.constrs_.emplace_back(conjunct);
      } else {
        guards.runtime_divergent = true;
      }
    }
    return reads_private;
  };

  for (const Constr &fact : context.constrs_) {
    bool reads_private = false;
    if (fact.kind == Constr::kBindValue) {
      const PrimExpr &value = fact.value;
      bound_properties[fact.var.get()] = checker.Analyze(value);
      if (value.dtype().is_scalar() &&
          SideEffect(value) <= CallEffectKind::kPure) {
        // Keep definitions as SSA; eager substitution blows up shared DAGs.
        guards.binds.emplace(fact.var.get(), value);
      }
      guards.uniform_premises.constrs_.push_back(fact);
    } else if (fact.kind == Constr::kBindRange) {
      if (!is_env_thread(fact.var)) {
        auto min_prop = checker.Analyze(fact.range->min);
        auto ext_prop = checker.Analyze(fact.range->extent);
        ConditionThreadProperty range_prop;
        range_prop.runtime = true;
        range_prop.Merge(min_prop);
        range_prop.Merge(ext_prop);
        bound_properties[fact.var.get()] = range_prop;
        // Only a thread-varying trip count makes a loop guard divergent; a
        // uniform extent with a thread-shifted start runs the same iterations
        // for every participating thread.
        if (!branch.defined() &&
            (!ext_prop.block_uniform || ext_prop.reads_private_storage)) {
          guards.runtime_divergent = true;
        }
      }
      guards.uniform_premises.constrs_.push_back(fact);
    } else if (fact.is_assume || fact.is_assertion) {
      // Assumptions and successful assertions are facts, not branches.
      auto assume_prop = checker.Analyze(fact.value);
      reads_private = assume_prop.reads_private_storage;
      if (assume_prop.block_uniform && assume_prop.reusable && !reads_private) {
        guards.uniform_premises.constrs_.push_back(fact);
      }
    } else if (!branch.defined()) {
      reads_private = analyze(fact.value);
    } else {
      reads_private = checker.Analyze(fact.value).reads_private_storage;
    }
    // Append after analyzing so a guard is never proved under itself.
    if (!reads_private) {
      premises.constrs_.push_back(fact);
    }
  }
  if (branch.defined()) {
    analyze(branch.value());
  }
  return guards;
}

bool IsSupportedIntScalar(DataType dtype) {
  return dtype.is_scalar() &&
         (dtype.is_int() || dtype.is_uint() || dtype.is_bool()) &&
         dtype.bits() >= 1 && dtype.bits() <= 64;
}

int64_t NormalizeInt(DataType dtype, uint64_t raw) {
  if (dtype.is_bool()) {
    return raw != 0 ? 1 : 0;
  }
  int bits = dtype.bits();
  if (bits >= 64) {
    return static_cast<int64_t>(raw);
  }
  uint64_t mask = (uint64_t{1} << bits) - 1;
  uint64_t u = raw & mask;
  if (dtype.is_int() && (u & (uint64_t{1} << (bits - 1)))) {
    u |= ~mask;
  }
  return static_cast<int64_t>(u);
}

// Direct zero-allocation evaluator for static scalar integer/boolean thread
// predicates. Handles all scalar widths up to 64 bits (including uint64
// bitwise-NOT and Let expressions) with generation-counted SSA memoization.
class ThreadExprEvaluator
    : public ExprFunctor<std::optional<int64_t>(const PrimExpr &)> {
public:
  ThreadExprEvaluator(
      std::array<const VarNode *, 3> axis_vars,
      const std::unordered_map<const VarNode *, PrimExpr> &binds)
      : axis_vars_(axis_vars) {
    bind_cache_.reserve(binds.size());
    for (const auto &[var, expr] : binds) {
      bind_cache_.emplace(var, BindEntry{expr, 0, std::nullopt, false});
    }
  }

  void BeginThread(int64_t x, int64_t y, int64_t z) {
    coords_ = {x, y, z};
    ++epoch_;
    local_lets_.clear();
  }

private:
  struct BindEntry {
    PrimExpr expr;
    uint32_t epoch{0};
    std::optional<int64_t> value;
    bool visiting{false};
  };

  using Result = std::optional<int64_t>;

  Result VisitExprDefault_(const Object *op) final { return std::nullopt; }

  Result VisitExpr_(const IntImmNode *op) final {
    if (!IsSupportedIntScalar(op->dtype)) {
      return std::nullopt;
    }
    return NormalizeInt(op->dtype, static_cast<uint64_t>(op->value));
  }

  Result VisitExpr_(const VarNode *op) final {
    for (auto it = local_lets_.rbegin(); it != local_lets_.rend(); ++it) {
      if (it->first == op) {
        return it->second;
      }
    }
    for (size_t i = 0; i < 3; ++i) {
      if (op == axis_vars_[i]) {
        return IsSupportedIntScalar(op->dtype)
                   ? Result(NormalizeInt(op->dtype,
                                         static_cast<uint64_t>(coords_[i])))
                   : std::nullopt;
      }
    }
    if (auto it = bind_cache_.find(op); it != bind_cache_.end()) {
      BindEntry &entry = it->second;
      if (entry.epoch == epoch_) {
        return entry.value;
      }
      if (entry.visiting) {
        return std::nullopt;
      }
      entry.visiting = true;
      entry.value = VisitExpr(entry.expr);
      entry.visiting = false;
      entry.epoch = epoch_;
      return entry.value;
    }
    return std::nullopt;
  }

  Result VisitExpr_(const CastNode *op) final {
    if (!IsSupportedIntScalar(op->dtype) ||
        !IsSupportedIntScalar(op->value.dtype())) {
      return std::nullopt;
    }
    auto v = VisitExpr(op->value);
    return v ? Result(NormalizeInt(op->dtype, static_cast<uint64_t>(*v)))
             : std::nullopt;
  }

  Result VisitExpr_(const NotNode *op) final {
    auto v = VisitExpr(op->a);
    return v ? Result(*v == 0 ? 1 : 0) : std::nullopt;
  }

  Result EvalLogic(const PrimExpr &a, const PrimExpr &b, bool is_or) {
    auto va = VisitExpr(a);
    if (!va) {
      return std::nullopt;
    }
    if (is_or ? (*va != 0) : (*va == 0)) {
      return is_or ? 1 : 0;
    }
    auto vb = VisitExpr(b);
    return vb ? Result(*vb != 0 ? 1 : 0) : std::nullopt;
  }

  Result VisitExpr_(const AndNode *op) final {
    return EvalLogic(op->a, op->b, /*is_or=*/false);
  }
  Result VisitExpr_(const OrNode *op) final {
    return EvalLogic(op->a, op->b, /*is_or=*/true);
  }
  Result VisitExpr_(const SelectNode *op) final {
    auto c = VisitExpr(op->condition);
    return c ? VisitExpr(*c != 0 ? op->true_value : op->false_value)
             : std::nullopt;
  }
  Result VisitExpr_(const LetNode *op) final {
    auto v = VisitExpr(op->value);
    if (!v) {
      return std::nullopt;
    }
    local_lets_.emplace_back(op->var.get(), *v);
    Result res = VisitExpr(op->body);
    local_lets_.pop_back();
    return res;
  }

  std::optional<std::pair<int64_t, int64_t>> EvalPair(const PrimExpr &a,
                                                      const PrimExpr &b) {
    auto va = VisitExpr(a);
    auto vb = va ? VisitExpr(b) : std::nullopt;
    return vb ? std::optional<std::pair<int64_t, int64_t>>({*va, *vb})
              : std::nullopt;
  }

  template <typename Fn>
  Result EvalBin(DataType dtype, const PrimExpr &a, const PrimExpr &b, Fn fn) {
    if (!IsSupportedIntScalar(dtype)) {
      return std::nullopt;
    }
    auto p = EvalPair(a, b);
    if (!p) {
      return std::nullopt;
    }
    return NormalizeInt(dtype, fn(static_cast<uint64_t>(p->first),
                                  static_cast<uint64_t>(p->second)));
  }

  Result EvalDivMod(DataType dtype, const PrimExpr &a, const PrimExpr &b,
                    bool is_mod, bool is_floor) {
    if (!IsSupportedIntScalar(dtype)) {
      return std::nullopt;
    }
    auto p = EvalPair(a, b);
    if (!p || p->second == 0) {
      return std::nullopt;
    }
    if (dtype.is_uint()) {
      uint64_t ua = static_cast<uint64_t>(p->first);
      uint64_t ub = static_cast<uint64_t>(p->second);
      return NormalizeInt(dtype, is_mod ? (ua % ub) : (ua / ub));
    }
    int64_t min_val = dtype.bits() >= 64 ? std::numeric_limits<int64_t>::min()
                                         : -(int64_t{1} << (dtype.bits() - 1));
    if (p->first == min_val && p->second == -1) {
      return std::nullopt;
    }
    int64_t q = p->first / p->second, r = p->first % p->second;
    if (is_floor && r != 0 && ((r < 0) != (p->second < 0))) {
      --q;
      r += p->second;
    }
    return NormalizeInt(dtype, static_cast<uint64_t>(is_mod ? r : q));
  }

  Result EvalMinMax(DataType dtype, const PrimExpr &a, const PrimExpr &b,
                    bool is_max) {
    if (!IsSupportedIntScalar(dtype)) {
      return std::nullopt;
    }
    auto p = EvalPair(a, b);
    if (!p) {
      return std::nullopt;
    }
    bool a_lt_b = dtype.is_uint() ? static_cast<uint64_t>(p->first) <
                                        static_cast<uint64_t>(p->second)
                                  : p->first < p->second;
    return (is_max ? !a_lt_b : a_lt_b) ? p->first : p->second;
  }

  template <typename Fn>
  Result EvalCmp(const PrimExpr &a, const PrimExpr &b, Fn fn) {
    auto p = EvalPair(a, b);
    if (!p) {
      return std::nullopt;
    }
    bool r = a.dtype().is_uint() ? fn(static_cast<uint64_t>(p->first),
                                      static_cast<uint64_t>(p->second))
                                 : fn(p->first, p->second);
    return r ? 1 : 0;
  }

  Result VisitExpr_(const AddNode *op) final {
    return EvalBin(op->dtype, op->a, op->b, std::plus<uint64_t>{});
  }
  Result VisitExpr_(const SubNode *op) final {
    return EvalBin(op->dtype, op->a, op->b, std::minus<uint64_t>{});
  }
  Result VisitExpr_(const MulNode *op) final {
    return EvalBin(op->dtype, op->a, op->b, std::multiplies<uint64_t>{});
  }
  Result VisitExpr_(const DivNode *op) final {
    return EvalDivMod(op->dtype, op->a, op->b, false, false);
  }
  Result VisitExpr_(const ModNode *op) final {
    return EvalDivMod(op->dtype, op->a, op->b, true, false);
  }
  Result VisitExpr_(const FloorDivNode *op) final {
    return EvalDivMod(op->dtype, op->a, op->b, false, true);
  }
  Result VisitExpr_(const FloorModNode *op) final {
    return EvalDivMod(op->dtype, op->a, op->b, true, true);
  }
  Result VisitExpr_(const MinNode *op) final {
    return EvalMinMax(op->dtype, op->a, op->b, false);
  }
  Result VisitExpr_(const MaxNode *op) final {
    return EvalMinMax(op->dtype, op->a, op->b, true);
  }
  Result VisitExpr_(const EQNode *op) final {
    return EvalCmp(op->a, op->b, std::equal_to<>{});
  }
  Result VisitExpr_(const NENode *op) final {
    return EvalCmp(op->a, op->b, std::not_equal_to<>{});
  }
  Result VisitExpr_(const LTNode *op) final {
    return EvalCmp(op->a, op->b, std::less<>{});
  }
  Result VisitExpr_(const LENode *op) final {
    return EvalCmp(op->a, op->b, std::less_equal<>{});
  }
  Result VisitExpr_(const GTNode *op) final {
    return EvalCmp(op->a, op->b, std::greater<>{});
  }
  Result VisitExpr_(const GENode *op) final {
    return EvalCmp(op->a, op->b, std::greater_equal<>{});
  }

  Result VisitExpr_(const CallNode *op) final {
    static const Op &op_likely = builtin::likely();
    static const Op &op_if_then_else = builtin::if_then_else();
    static const Op &op_bitwise_not = builtin::bitwise_not();
    static const Op &op_bitwise_and = builtin::bitwise_and();
    static const Op &op_bitwise_or = builtin::bitwise_or();
    static const Op &op_bitwise_xor = builtin::bitwise_xor();
    static const Op &op_shift_left = builtin::shift_left();
    static const Op &op_shift_right = builtin::shift_right();

    if (op->op.same_as(op_likely) && op->args.size() == 1) {
      return VisitExpr(op->args[0]);
    }
    if (op->op.same_as(op_if_then_else) && op->args.size() == 3) {
      auto c = VisitExpr(op->args[0]);
      return c ? VisitExpr(*c != 0 ? op->args[1] : op->args[2]) : std::nullopt;
    }
    if (!IsSupportedIntScalar(op->dtype)) {
      return std::nullopt;
    }
    if (op->op.same_as(op_bitwise_not) && op->args.size() == 1) {
      auto a = VisitExpr(op->args[0]);
      if (!a) {
        return std::nullopt;
      }
      return op->dtype.is_bool()
                 ? (*a == 0 ? 1 : 0)
                 : NormalizeInt(op->dtype, ~static_cast<uint64_t>(*a));
    }
    if (op->args.size() != 2) {
      return std::nullopt;
    }
    auto p = EvalPair(op->args[0], op->args[1]);
    if (!p) {
      return std::nullopt;
    }
    uint64_t ua = static_cast<uint64_t>(p->first);
    uint64_t ub = static_cast<uint64_t>(p->second);
    if (op->op.same_as(op_bitwise_and)) {
      return NormalizeInt(op->dtype, ua & ub);
    }
    if (op->op.same_as(op_bitwise_or)) {
      return NormalizeInt(op->dtype, ua | ub);
    }
    if (op->op.same_as(op_bitwise_xor)) {
      return NormalizeInt(op->dtype, ua ^ ub);
    }
    int bits = op->dtype.bits();
    if (op->dtype.is_bool() || p->second < 0 ||
        static_cast<uint64_t>(p->second) >= static_cast<uint64_t>(bits)) {
      return std::nullopt;
    }
    unsigned shift = static_cast<unsigned>(p->second);
    if (op->op.same_as(op_shift_left)) {
      return NormalizeInt(op->dtype, ua << shift);
    }
    if (op->op.same_as(op_shift_right)) {
      if (op->dtype.is_uint()) {
        uint64_t mask = bits == 64 ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1);
        return NormalizeInt(op->dtype, (ua & mask) >> shift);
      }
      int64_t res =
          (p->first >= 0) ? (p->first >> shift) : ~((~p->first) >> shift);
      return NormalizeInt(op->dtype, static_cast<uint64_t>(res));
    }
    return std::nullopt;
  }

  std::array<const VarNode *, 3> axis_vars_;
  std::array<int64_t, 3> coords_{0, 0, 0};
  std::unordered_map<const VarNode *, BindEntry> bind_cache_;
  std::vector<std::pair<const VarNode *, int64_t>> local_lets_;
  uint32_t epoch_{0};
};

struct WarpParticipation {
  int64_t count{0};
  uint64_t mask{0};
  bool full{false};
  bool split{false};
};

std::optional<WarpParticipation>
EvaluateThreadGuards(const ThreadGuards &guards,
                     const std::array<IterVar, 3> &axes, int warp_size) {
  const auto &predicates = guards.predicates;
  std::array<const VarNode *, 3> axis_vars;
  std::array<int64_t, 3> mins;
  std::array<int64_t, 3> extents;
  int64_t threads = 1;
  for (size_t axis = 0; axis < axes.size(); ++axis) {
    const Range &domain = axes[axis]->dom;
    const int64_t *min_val = as_const_int(domain->min);
    const int64_t *extent = as_const_int(domain->extent);
    if (!min_val || !extent || *extent <= 0 ||
        *extent > 64LL * warp_size / threads) {
      return std::nullopt;
    }
    axis_vars[axis] = axes[axis]->var.get();
    mins[axis] = *min_val;
    extents[axis] = *extent;
    threads *= *extent;
  }

  ThreadExprEvaluator eval(axis_vars, guards.binds);
  WarpParticipation result;
  int64_t x = mins[0], y = mins[1], z = mins[2];
  int64_t x_end = mins[0] + extents[0];
  int64_t y_end = mins[1] + extents[1];
  for (int64_t start = 0; start < threads; start += warp_size) {
    int64_t end = std::min(start + warp_size, threads);
    int64_t active_lanes = 0;
    for (int64_t thread = start; thread < end; ++thread) {
      eval.BeginThread(x, y, z);
      std::optional<arith::Analyzer> constant_folder;
      bool active = true;
      for (const PrimExpr &predicate : predicates) {
        auto val = eval(predicate);
        if (!val) {
          // Keep integer predicates allocation-free. For other scalar types,
          // use the existing folder with exact coordinates and SSA bindings
          // instead of duplicating floating-point semantics in the evaluator.
          if (!constant_folder) {
            constant_folder.emplace();
            const std::array<int64_t, 3> coords{x, y, z};
            for (size_t axis = 0; axis < axes.size(); ++axis) {
              constant_folder->Bind(
                  axes[axis]->var,
                  make_const(axes[axis]->var.dtype(), coords[axis]));
            }
            // Bind in definition order so aliases see their dependencies.
            for (const Constr &fact : guards.uniform_premises.constrs_) {
              if (fact.kind != Constr::kBindValue) {
                continue;
              }
              auto it = guards.binds.find(fact.var.get());
              if (it != guards.binds.end()) {
                constant_folder->Bind(fact.var, it->second);
              }
            }
          }
          PrimExpr folded = constant_folder->Simplify(predicate);
          if (const int64_t *value = as_const_int(folded)) {
            val = *value;
          }
        }
        ICHECK(val.has_value())
            << "[ThreadSync] Cannot determine partial sync participants for "
               "thread-dependent condition: "
            << predicate;
        if (*val == 0) {
          active = false;
          break;
        }
      }
      active_lanes += active;
      if (++x == x_end) {
        x = mins[0];
        if (++y == y_end) {
          y = mins[1];
          ++z;
        }
      }
    }
    if (active_lanes == 0) {
      continue;
    }
    result.count += active_lanes;
    result.split |= active_lanes != end - start;
    result.mask |= uint64_t{1} << (start / warp_size);
  }
  result.full = result.count == threads;
  return result;
}

PrimExpr ConjoinPredicates(const Array<PrimExpr> &predicates) {
  PrimExpr res = predicates[0];
  for (size_t i = 1; i < predicates.size(); ++i) {
    res = tirx::And(res, predicates[i]);
  }
  return res;
}

} // namespace

class ThreadPartialSyncRewriter : public IRMutatorWithAnalyzer {
public:
  static Stmt Rewrite(Stmt stmt, int warp_size, bool supports_partial_sync) {
    ICHECK_GT(warp_size, 0);
    arith::Analyzer analyzer;
    ThreadPartialSyncRewriter rewriter(&analyzer, warp_size,
                                       supports_partial_sync);
    auto collected = SyncConstraintCollector::Collect(stmt);
    rewriter.sync_constraints_ = std::move(collected.constraints);
    rewriter.used_barrier_ids_ = std::move(collected.used_barrier_ids);
    rewriter.has_runtime_barrier_id_ = collected.has_runtime_barrier_id;
    return rewriter(std::move(stmt));
  }

private:
  // Known groups are keyed by their exact warp mask. Unresolved groups retain
  // the legacy bounding-box and scope key.
  using BarrierKey = std::tuple<std::array<int64_t, 6>, size_t, std::string,
                                std::optional<uint64_t>>;

  explicit ThreadPartialSyncRewriter(arith::Analyzer *analyzer, int warp_size,
                                     bool supports_partial_sync)
      : IRMutatorWithAnalyzer(analyzer), warp_size_(warp_size),
        supports_partial_sync_(supports_partial_sync) {}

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

        return ProcessSharedSync_(GetRef<Stmt>(op), GetRef<Call>(call), scope);
      }
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  // Prove that `predicate` holds across every coordinate in the finite
  // bounding box `[bounds[i]->min_value, bounds[i]->max_value]`, that no axis
  // box exceeds its launch domain, and that any symbolic-extent axis is
  // actually upper-bounded by `predicate` (not merely capped by `var < N`).
  bool IsBoundingBoxDense_(const ThreadGuards &guards,
                           const std::array<IterVar, 3> &axes,
                           const std::array<arith::ConstIntBound, 3> &bounds,
                           const PrimExpr &predicate) const {
    arith::Analyzer box_analyzer;
    std::unordered_set<const VarNode *> bounded_axes;
    std::unordered_set<const VarNode *> symbolic_bounded_axes;
    for (size_t i = 0; i < axes.size(); ++i) {
      if (!analyzer_->const_int_bound.IsBound(axes[i]->var)) {
        continue;
      }
      int64_t lo = bounds[i]->min_value;
      int64_t hi = bounds[i]->max_value;
      if (lo == arith::ConstIntBound::kNegInf ||
          hi == arith::ConstIntBound::kPosInf || lo > hi) {
        return false;
      }
      uint64_t span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
      if (span >= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return false;
      }
      DataType axis_dtype = axes[i]->var.dtype();
      box_analyzer.Bind(
          axes[i]->var,
          Range::FromMinExtent(
              make_const(axis_dtype, lo),
              make_const(axis_dtype, static_cast<int64_t>(span + 1))));
      bounded_axes.insert(axes[i]->var.get());
      if (!axes[i]->dom.defined() || !as_const_int(axes[i]->dom->extent)) {
        symbolic_bounded_axes.insert(axes[i]->var.get());
      }
    }
    // Omit launch-domain `kBindRange` facts for bounded axes so a symbolic
    // extent bound like `N == 64` cannot vacuously hide holes or nonexistent
    // coordinates inside `[lo, hi]`.
    for (const Constr &fact : guards.uniform_premises.constrs_) {
      if (fact.kind == Constr::kBindRange &&
          bounded_axes.count(fact.var.get())) {
        continue;
      }
      fact.Populate(box_analyzer);
    }
    if (!box_analyzer.CanProve(predicate)) {
      return false;
    }
    // Require proof that each bounded box fits inside its launch domain
    // (e.g. `N >= 64` for `[0, 63]`; unconstrained symbolic `N` could be
    // smaller at runtime).
    for (size_t i = 0; i < axes.size(); ++i) {
      if (!bounded_axes.count(axes[i]->var.get()) || !axes[i]->dom.defined()) {
        continue;
      }
      PrimExpr lo_expr = make_const(axes[i]->var.dtype(), bounds[i]->min_value);
      PrimExpr hi_expr = make_const(axes[i]->var.dtype(), bounds[i]->max_value);
      if (!box_analyzer.CanProve(lo_expr >= axes[i]->dom->min) ||
          !box_analyzer.CanProve(hi_expr <
                                 axes[i]->dom->min + axes[i]->dom->extent)) {
        return false;
      }
    }
    // For symbolic-extent axes, verify `predicate` itself upper-bounds the axis
    // to `hi` rather than relying on `ConstIntBound`'s `INT_MAX - 1` cap for
    // `var < N`.
    if (!symbolic_bounded_axes.empty()) {
      arith::Analyzer ub_analyzer;
      for (const Constr &fact : guards.uniform_premises.constrs_) {
        if (fact.kind == Constr::kBindRange &&
            symbolic_bounded_axes.count(fact.var.get())) {
          ub_analyzer.EnterConstraint(
              ub_analyzer.Simplify(fact.var >= fact.range->min),
              fact.is_assume);
        } else {
          fact.Populate(ub_analyzer);
        }
      }
      ub_analyzer.EnterConstraint(ub_analyzer.Simplify(predicate));
      for (size_t i = 0; i < axes.size(); ++i) {
        if (!symbolic_bounded_axes.count(axes[i]->var.get())) {
          continue;
        }
        PrimExpr hi_expr =
            make_const(axes[i]->var.dtype(), bounds[i]->max_value);
        if (!ub_analyzer.CanProve(axes[i]->var <= hi_expr)) {
          return false;
        }
      }
    }
    return true;
  }

  Stmt ProcessSharedSync_(const Stmt &stmt, const Call &call,
                          const std::string &scope) {
    bool reusable = true;
    PrimExpr unresolved_pred;
    std::optional<WarpParticipation> group;
    std::optional<ThreadGuards> analyzed_guards;
    const std::array<IterVar, 3> axes{tx_, ty_, tz_};
    if (auto it = sync_constraints_.find(stmt); it != sync_constraints_.end()) {
      auto &contexts = it->second;
      ICHECK(!contexts.empty());
      analyzed_guards = AnalyzeThreadGuards(contexts.back(), env_threads_);
      contexts.pop_back();
      const ThreadGuards &guards = *analyzed_guards;
      std::optional<WarpParticipation> static_group;
      if (!guards.predicates.empty()) {
        static_group = EvaluateThreadGuards(guards, axes, warp_size_);
        if (static_group) {
          if (static_group->count == 0) {
            return Evaluate(0);
          }
          ICHECK(!static_group->split)
              << "[ThreadSync] Cannot lower a required shared-memory sync "
                 "inside a divergent region whose participating threads are "
                 "not warp-uniform.";
        } else {
          unresolved_pred = ConjoinPredicates(guards.predicates);
          // Symbolic or oversized launch extents: require a warp-uniformity
          // proof on the static guard predicates before lowering.
          ICHECK(ProveConditionUniformity(guards.uniform_premises, env_threads_,
                                          unresolved_pred, warp_size_))
              << "[ThreadSync] Cannot lower a required shared-memory sync "
                 "inside a divergent region whose participating threads are "
                 "not warp-uniform.";
        }
      }
      ICHECK(!guards.runtime_divergent) << "[ThreadSync] Cannot determine the "
                                           "number of participating threads "
                                           "under a runtime-divergent guard.";
      if (static_group) {
        group = static_group;
        reusable = guards.reusable;
      } else if (guards.predicates.empty()) {
        return Evaluate(call);
      }
    }

    if (group && group->full) {
      return Evaluate(call);
    }

    size_t thread_count;
    BarrierKey key;
    if (group) {
      thread_count = group->count;
      key = BarrierKey{{}, thread_count, reusable ? "" : scope, group->mask};
    } else {
      const std::array<arith::ConstIntBound, 3> bounds{
          analyzer_->const_int_bound(tx_),
          analyzer_->const_int_bound(ty_),
          analyzer_->const_int_bound(tz_),
      };
      if (unresolved_pred.defined()) {
        arith::Analyzer full_analyzer;
        analyzed_guards->uniform_premises.Populate(full_analyzer);
        if (full_analyzer.CanProve(unresolved_pred)) {
          return Evaluate(call);
        }
      }
      if (unresolved_pred.defined()) {
        for (size_t i = 0; i < axes.size(); ++i) {
          if (analyzer_->const_int_bound.IsBound(axes[i]->var) &&
              bounds[i]->min_value > bounds[i]->max_value) {
            return Evaluate(0);
          }
        }
        ICHECK(IsBoundingBoxDense_(*analyzed_guards, axes, bounds,
                                   unresolved_pred))
            << "[ThreadSync] Cannot determine the number of participating "
               "threads.";
        constexpr size_t kMaxParticipantCount =
            static_cast<size_t>(std::numeric_limits<int32_t>::max());
        thread_count = 1;
        for (size_t i = 0; i < axes.size(); ++i) {
          if (analyzer_->const_int_bound.IsBound(axes[i]->var)) {
            uint64_t extent = static_cast<uint64_t>(bounds[i]->max_value) -
                              static_cast<uint64_t>(bounds[i]->min_value) + 1;
            ICHECK(extent <= kMaxParticipantCount &&
                   thread_count <= kMaxParticipantCount / extent)
                << "[ThreadSync] Cannot determine the number of participating "
                   "threads.";
            thread_count *= static_cast<size_t>(extent);
          }
        }
      } else {
        if (IsFullThreadExtent(tx_, bounds[0]) &&
            IsFullThreadExtent(ty_, bounds[1]) &&
            IsFullThreadExtent(tz_, bounds[2])) {
          return Evaluate(call);
        }
        thread_count = CalculateThreadExtent(tx_, bounds[0]) *
                       CalculateThreadExtent(ty_, bounds[1]) *
                       CalculateThreadExtent(tz_, bounds[2]);
        if (thread_count == 0) {
          return Evaluate(0);
        }
      }
      key = BarrierKey{{bounds[0]->min_value, bounds[0]->max_value,
                        bounds[1]->min_value, bounds[1]->max_value,
                        bounds[2]->min_value, bounds[2]->max_value},
                       thread_count,
                       scope,
                       std::nullopt};
    }
    ICHECK(supports_partial_sync_) << "[ThreadSync] partial shared-memory sync "
                                      "is not supported for this target.";
    ICHECK_LE(thread_count,
              static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        << "[ThreadSync] Cannot determine the number of participating threads.";
    ICHECK_EQ(thread_count % warp_size_, 0)
        << "[ThreadSync] Cannot lower a required shared-memory sync with "
        << thread_count
        << " participating threads. Make the guarded thread range a warp "
           "multiple.";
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

    ICHECK(!has_runtime_barrier_id_)
        << "[ThreadSync] Cannot allocate a partial sync without risking a "
           "collision with an explicit runtime barrier ID.";

    size_t barrier_id =
        static_cast<size_t>(ReservedNamedBarriers::kFirstUsedBarrier);
    while (used_barrier_ids_.count(barrier_id)) {
      ++barrier_id;
    }
    constexpr size_t kNamedBarrierCount = 16;
    ICHECK_LT(barrier_id, kNamedBarrierCount)
        << "[ThreadSync] Cannot allocate a partial sync: named barrier IDs "
           "exhausted.";
    used_barrier_ids_.insert(barrier_id);
    barrier_ids_[key] = barrier_id;
    return barrier_id;
  }

  // Fallback for predicates with runtime-dependent participation or launch
  // bounds the static evaluator cannot resolve.
  size_t CalculateThreadExtent(const IterVar &iv,
                               const arith::ConstIntBound &bound) {
    if (!analyzer_->const_int_bound.IsBound(iv->var)) {
      return 1;
    }
    if (iv->dom.defined()) {
      if (const auto *extent = as_const_int(iv->dom->extent)) {
        int64_t count =
            analyzer_->z3_prover.CountSatisfyingValues(iv->var, *extent);
        if (count > 0) {
          return static_cast<size_t>(count);
        }
      }
    }
    ICHECK(bound->min_value != arith::ConstIntBound::kNegInf &&
           bound->max_value != arith::ConstIntBound::kPosInf)
        << "[ThreadSync] Cannot determine the number of participating threads.";
    if (bound->min_value > bound->max_value) {
      return 0;
    }
    return static_cast<size_t>(bound->max_value - bound->min_value + 1);
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key != tvm::tirx::attr::thread_extent) {
      return IRMutatorWithAnalyzer::VisitStmt_(op);
    }
    IterVar iv = Downcast<IterVar>(op->node);
    if (!iv->dom.defined()) {
      iv =
          IterVar(Range::FromMinExtent(make_zero(op->value.dtype()), op->value),
                  iv->var, iv->iter_type, iv->thread_tag);
    }
    IterVar saved_tx = tx_, saved_ty = ty_, saved_tz = tz_;
    if (iv->thread_tag == "threadIdx.x") {
      tx_ = iv;
    } else if (iv->thread_tag == "threadIdx.y") {
      ty_ = iv;
    } else if (iv->thread_tag == "threadIdx.z") {
      tz_ = iv;
    }
    env_threads_.push_back(iv);
    Stmt result = IRMutatorWithAnalyzer::VisitStmt_(op);
    env_threads_.pop_back();
    tx_ = saved_tx;
    ty_ = saved_ty;
    tz_ = saved_tz;
    return result;
  }

  bool IsFullThreadExtent(const IterVar &iv,
                          const arith::ConstIntBound &bound) {
    if (!analyzer_->const_int_bound.IsBound(iv->var)) {
      return true;
    }

    if (!iv->dom.defined()) {
      return true;
    }

    const auto *min = as_const_int(iv->dom->min);
    const auto *extent = as_const_int(iv->dom->extent);
    return min && extent && *min == bound->min_value &&
           *min + *extent - 1 == bound->max_value;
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
  bool has_runtime_barrier_id_ = false;
  Array<IterVar> env_threads_;
  int warp_size_;
  bool supports_partial_sync_;
};

struct TileLangThreadSyncPlanner : public ConstrVisitor {
  explicit TileLangThreadSyncPlanner(StorageScope sync_scope)
      : sync_scope_(std::move(sync_scope)) {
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
      if (!iv->dom.defined()) {
        iv = IterVar(
            Range::FromMinExtent(make_zero(op->value.dtype()), op->value),
            iv->var, iv->iter_type, iv->thread_tag);
      }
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
   * IMPORTANT: Only unresolved runtime-divergent branches are hoisted here;
   * static thread predicates are validated for warp uniformity and lowered to
   * partial barriers in ThreadPartialSyncRewriter once every enclosing guard
   * is known.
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
      ConstrSet context = GetConstrSet();
      // Thread-only predicates are checked when the barrier's full enclosing
      // guards are known; only unresolved runtime divergence needs hoisting.
      auto must_hoist = [&](const PrimExpr &condition) {
        return AnalyzeThreadGuards(context, env_threads_, condition)
            .runtime_divergent;
      };
      bool hoist_then = !syncs_in_then.empty() && must_hoist(op->condition);
      bool hoist_else = !syncs_in_else.empty() && must_hoist(!op->condition);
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

  /*!
   * \brief Whether \p sync is a partial barrier relative to the scope being
   * summarized.
   *
   * A sync summarized out of a thread-guarded branch (e.g. the named barrier
   * of one `T.ws` warp group) carries a guard predicate on a thread index
   * that the current scope does not. It orders its own threads' accesses only
   * against their later ones, not against other threads', so in this scope
   * it retires no pending access. Only `threadIdx` counts as a thread index:
   * binds and guards that are uniform across the block (e.g. on `blockIdx`,
   * such as a loop's `extent > 0`) do not make a sync partial.
   */
  bool IsPartialSync(const AccessEntry &sync) const {
    std::unordered_set<const VarNode *> thread_dependent;
    for (const IterVar &iv : sync.threads) {
      if (runtime::ThreadScope::Create(iv->thread_tag).rank == 1) {
        thread_dependent.insert(iv->var.get());
      }
    }
    auto depends_on_thread = [&](const PrimExpr &expr) {
      return UsesVar(expr, [&](const VarNode *var) {
        return thread_dependent.count(var) != 0;
      });
    };
    for (const Constr &c : sync.cset.constrs_) {
      if (c.kind == Constr::kBindValue && depends_on_thread(c.value)) {
        thread_dependent.insert(c.var.get());
      }
    }
    for (const Constr &c : sync.cset.constrs_) {
      if (c.kind != Constr::kConstr || !depends_on_thread(c.value)) {
        continue;
      }
      bool in_scope = std::any_of(constr_stack_.begin(), constr_stack_.end(),
                                  [&](const Constr &s) {
                                    return s.kind == Constr::kConstr &&
                                           ExprDeepEqual()(s.value, c.value);
                                  });
      if (!in_scope) {
        return true;
      }
    }
    return false;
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
          if (!IsPartialSync(acc)) {
            reads.clear();
            writes.clear();
          }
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
          if (!IsPartialSync(acc)) {
            reads.clear();
            writes.clear();
          }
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
            if (!IsPartialSync(acc)) {
              reads.clear();
              writes.clear();
            }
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
        // A partial sync stays an ordinary entry rather than becoming this
        // scope's sync, so it does not order other threads' accesses.
        if (acc.type == kSync && !IsPartialSync(acc)) {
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
  // The buffer map
  Map<Var, Buffer> buffer_data_to_buffer_;
  // synchronization scope
  StorageScope sync_scope_;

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
  bool supports_partial_sync = true;
  if (auto target = func->GetAttr<Target>(tvm::attr::kTarget)) {
    supports_partial_sync = TargetIsCuda(target.value());
    warp_size = target.value()
                    ->GetAttr<Integer>("thread_warp_size", 32)
                    .value()
                    .IntValue();
  }
  for (const StorageScope &sync_scope : sync_scopes) {
    if (sync_scope.rank == StorageRank::kShared && sync_scope.tag.empty()) {
      stmt = ThreadSyncAfterWaitGroupInserter(sync_scope)(stmt);
    }
    TileLangThreadSyncPlanner planner(sync_scope);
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
  func.CopyOnWrite()->body = ThreadPartialSyncRewriter::Rewrite(
      std::move(stmt), warp_size, supports_partial_sync);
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
