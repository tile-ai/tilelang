/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership. The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file loop_partition.cc
 * \brief Partition parallel loops onto threads
 */

#include "loop_partition.h"

#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/stmt_functor.h>

#include <string>
#include <utility>

#include "../op/reducer.h"
#include "../op/utils.h"
#include "loop_vectorize.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

class BufferIndiceSimplify : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit BufferIndiceSimplify(AnalyzerContext *analyzer)
      : analyzer_(analyzer) {}

private:
  UnchangedOr<Stmt> Mutate_(const BindObj *node, InplaceMode mode) final {
    Stmt orig = GetRef<Stmt>(node);
    Stmt stmt = StmtExprMutator::Mutate_(node, mode).ValueOrUnchanged(orig);
    if (const auto *bind = stmt.as<BindObj>()) {
      if (auto prim_val = bind->value.as<PrimExpr>()) {
        if (SideEffect(prim_val.value()) <= CallEffectKind::kPure) {
          // Refresh let aliases from the substituted IR before simplifying
          // uses. The analyzer may still bind them to the original loop
          // indices.
          analyzer_->Bind(bind->var, prim_val.value(), /*allow_override=*/true);
        }
      }
    }
    return stmt.same_as(orig) ? UnchangedOr<Stmt>(Unchanged())
                              : UnchangedOr<Stmt>(std::move(stmt));
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *node,
                                InplaceMode mode) final {
    PrimExpr orig = GetRef<PrimExpr>(node);
    TensorLoad load = StmtExprMutator::Mutate_(node, mode)
                          .ValueOrUnchanged(orig)
                          .as_or_throw<TensorLoad>();
    Array<PrimExpr> new_indices;
    new_indices.reserve(load->indices.size());
    bool changed = false;
    for (const PrimExpr &e : load->indices) {
      PrimExpr simp = analyzer_->Simplify(e);
      if (!simp.same_as(e))
        changed = true;
      new_indices.push_back(std::move(simp));
    }
    if (!changed) {
      return load.same_as(orig) ? UnchangedOr<PrimExpr>(Unchanged())
                                : UnchangedOr<PrimExpr>(std::move(load));
    }
    return TensorLoad(load->source, std::move(new_indices), load->loc);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *node,
                            InplaceMode mode) final {
    Stmt orig = GetRef<Stmt>(node);
    TensorStore store = StmtExprMutator::Mutate_(node, mode)
                            .ValueOrUnchanged(orig)
                            .as_or_throw<TensorStore>();
    Array<PrimExpr> new_indices;
    new_indices.reserve(store->indices.size());
    bool changed = false;
    for (const PrimExpr &e : store->indices) {
      PrimExpr simp = analyzer_->Simplify(e);
      if (!simp.same_as(e))
        changed = true;
      new_indices.push_back(std::move(simp));
    }
    if (!changed) {
      return store.same_as(orig) ? UnchangedOr<Stmt>(Unchanged())
                                 : UnchangedOr<Stmt>(std::move(store));
    }
    return TensorStore(store->dest, std::move(new_indices), store->value,
                       store->loc);
  }

  AnalyzerContext *analyzer_;
};

// Lower generic `tl.parallel_multiplicity` markers: the marked side effect
// must execute once per dynamic logical iteration of the partitioned loop,
// so it is guarded to the canonical replica (REP == 0). When the loop layout
// has no replication (or REP is provably zero) the marker is stripped. This
// mutator understands only execution multiplicity — it knows nothing about
// what the marked statement does.
class MultiplicityMarkerLowerer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Rewrite(Stmt stmt, const Optional<PrimExpr> &replica_guard) {
    auto lowerer = make_object<MultiplicityMarkerLowerer>(replica_guard);
    return lowerer->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
  }

  explicit MultiplicityMarkerLowerer(Optional<PrimExpr> replica_guard)
      : replica_guard_(std::move(replica_guard)) {}

private:
  UnchangedOr<Any> Mutate(AnyView input, InplaceMode mode) final {
    if (input.as<ExprObj>())
      return Unchanged();
    return StmtExprMutator::Mutate(input, mode);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    bool is_marker_op = op->op->name == attr::kParallelMultiplicity;
    bool has_marker_attr = op->attrs.defined() &&
                           op->attrs->dict.count(attr::kParallelMultiplicity);
    if (is_marker_op || has_marker_attr) {
      SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
      Stmt lowered_body = replica_guard_.has_value()
                              ? Stmt(If(replica_guard_.value(), std::move(body),
                                        std::nullopt, op->loc))
                              : Stmt(std::move(body));
      if (is_marker_op || !op->attrs.defined() ||
          op->attrs->dict.size() <= 1U) {
        return lowered_body;
      }
      Map<String, Any> new_attrs = op->attrs->dict;
      new_attrs.erase(attr::kParallelMultiplicity);
      return RegionStmt(
          op->op, op->args, op->body_params, DictAttrs(std::move(new_attrs)),
          SeqStmt(std::move(lowered_body)), op->result_vars, op->loc);
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  Optional<PrimExpr> replica_guard_;
};

class LoopPragmaUnroller : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  LoopPragmaUnroller() = default;

private:
  UnchangedOr<Stmt> Mutate_(const ForObj *node, InplaceMode mode) final {
    if (node->kind == ForKind::kDefault) {
      sym::Analyzer analyzer;
      PrimExpr extent = Range::GetExtentFromBeginEnd(node->begin, node->end);
      if (!AsConstInt(analyzer->Simplify(extent)).has_value()) {
        return StmtExprMutator::Mutate_(node, mode);
      }
      For new_for = GetRef<For>(node);
      auto *for_ptr = new_for.CopyOnWrite();
      for_ptr->kind = ForKind::kUnrolled;
      return new_for;
    }
    return StmtExprMutator::Mutate_(node, mode);
  }
};

class LoopPartitioner : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  LoopPartitioner() = default;

  Fragment Partition(const For &op, int num_thread, int vectorize_size) {
    this->Visit(op);
    PrimType dtype = PrimType::Int(32);
    if (!loop_vars_.empty()) {
      dtype = loop_vars_.back().ty();
    }
    PrimExpr flattened = MakeConst(dtype, 0);
    PrimExpr vector_extent = MakeConst(dtype, vectorize_size);
    PrimExpr thread_extent_const = MakeConst(dtype, num_thread);
    for (size_t i = 0; i < loop_vars_.size(); i++) {
      PrimExpr extent = loop_extents_[i];
      if (extent.ty() != dtype) {
        extent = prim::cast(extent, dtype);
      }
      PrimExpr lv = loop_vars_[i];
      if (lv.ty() != dtype) {
        lv = prim::cast(lv, dtype);
      }
      flattened = flattened * extent + lv;
    }
    PrimExpr access_idx = prim::FloorDiv(flattened, vector_extent);
    PrimExpr thd = prim::FloorMod(access_idx, thread_extent_const);
    PrimExpr idx =
        prim::FloorDiv(access_idx, thread_extent_const) * vector_extent +
        prim::FloorMod(flattened, vector_extent);

    auto fragment =
        Fragment(loop_extents_, loop_vars_, {idx}, thd, MakeConst(dtype, 1));
    if (has_fragment_) {
      // for fragment buffer, we don't need to replicate the loop layout
      auto thread_extent_opt = AsConstInt(fragment->ThreadExtent());
      ICHECK(thread_extent_opt.has_value() && *thread_extent_opt > 0)
          << "Expected positive constant thread extent, got "
          << fragment->ThreadExtent();
      int num_thread_fragment =
          static_cast<int>(num_thread / *thread_extent_opt);
      fragment = fragment->Replicate(num_thread_fragment);
    }
    return fragment;
  }

private:
  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto tv = op->source.as<TensorVar>();
        tv.has_value() && IsFragmentBuffer(tv.value())) {
      has_fragment_ = true;
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<TensorVar>();
        tv.has_value() && IsFragmentBuffer(tv.value())) {
      has_fragment_ = true;
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const ForObj *node) final {
    if (node->kind == ForKind::kParallel) {
      loop_vars_.push_back(node->var);
      loop_extents_.push_back(
          Range::GetExtentFromBeginEnd(node->begin, node->end));
    }
    return StmtExprVisitor::Visit_(node);
  }

  bool has_fragment_ = false;
  Array<PrimVar> loop_vars_;
  Array<PrimExpr> loop_extents_;
};

} // namespace

// Rewrite the parallel loop into a common loop, which is mapped to threads
For PartitionLoop(For op, PrimExpr thread_index, AnalyzerContext *analyzer,
                  const Fragment &loop_layout, bool require_padding_guard) {
  ICHECK(loop_layout.defined());
  ICHECK(thread_index.defined());
  ICHECK(analyzer != nullptr);
  // `op` is moved into `body` below; capture its location up front so
  // reconstructed statements can still inherit the source location of the
  // original loop.
  const Location op_loc = op->loc;
  int old_loop_depth = static_cast<int>(loop_layout->InputDim());
  int new_loop_depth = static_cast<int>(loop_layout->OutputDim());
  // Create the new loop iter var
  Array<PrimVar> vars;
  Array<PrimExpr> output_shape = loop_layout->OutputShape();
  for (int i = 0; i < new_loop_depth; i++) {
    PrimType var_ty = output_shape[i].ty();
    if (!IsIntType(var_ty) && !IsUIntType(var_ty)) {
      var_ty = PrimType::Int(32);
    }
    PrimVar var(std::string{static_cast<char>('i' + i)}, var_ty);
    analyzer->Bind(var, Range::FromMinExtent(MakeZero(var_ty), output_shape[i]),
                   /*allow_override=*/true);
    vars.push_back(var);
  }
  // Normalize the thread index against the layout thread range once, then
  // feed the normalized expression into the inverse layout directly. The
  // inverse indices, the bounds guard and the replicate index therefore all
  // use the same normalized expression, without needing a Var-keyed
  // substitution map.
  PrimExpr normalized_thread_index = thread_index;
  if (auto tr = loop_layout->ThreadRange()) {
    normalized_thread_index = thread_index - tr.value()->begin;
  }
  Array<PrimExpr> forward_inputs;
  forward_inputs.reserve(vars.size() + 1);
  for (const PrimVar &v : vars) {
    forward_inputs.push_back(v);
  }
  forward_inputs.push_back(normalized_thread_index);
  // create the substitute map, and the loop body
  Map<Var, PrimExpr> vmap;
  Stmt body = std::move(op);
  Array<PrimExpr> loop_mins;
  Array<PrimExpr> loop_extents;
  // Only the inverse layout is needed here; the accompanying IterMapLevel is
  // for callers that must distinguish exact from padded inversions.
  Layout inv_loop = loop_layout->InverseWithLevel(require_padding_guard).first;
  auto indices = inv_loop->Forward(forward_inputs);
  for (int i = 0; i < old_loop_depth; i++) {
    const ForObj *loop = body.as<ForObj>();
    if (loop == nullptr) {
      if (const auto *seq = body.as<SeqStmtObj>();
          seq != nullptr && seq->size() == 1U) {
        loop = seq->seq[0].as<ForObj>();
      }
    }
    ICHECK(loop != nullptr)
        << "No extra statements are allowed between nested parallel loops.";
    vmap.Set(loop->var, indices[i]);
    loop_mins.push_back(loop->begin);
    loop_extents.push_back(
        Range::GetExtentFromBeginEnd(loop->begin, loop->end));
    body = loop->body;
  }
  // substitute and re-construct the serial loop
  body = SubstituteMap(body, vmap);
  // Guard executes the recovered loop body only if each inverse-mapped iterator
  // falls back into the original For ranges. We first check every axis from the
  // old loop nest (old_loop_depth) and then the extra index produced by inverse
  // layouts that carry a replicate/thread component (`inv_output_shape`). Both
  // must stay within bounds to ensure correctness.
  PrimExpr guard = IntImm::Bool(true);
  for (int i = 0; i < old_loop_depth; i++) {
    PrimExpr index = indices[i];
    PrimExpr lower_bound = analyzer->Simplify(index >= loop_mins[i]);
    PrimExpr upper_bound =
        analyzer->Simplify(index < loop_mins[i] + loop_extents[i]);
    guard = prim::And(guard, prim::And(lower_bound, upper_bound));
  }
  auto inv_output_shape = inv_loop->OutputShape();
  if (inv_output_shape.size() > static_cast<size_t>(old_loop_depth)) {
    PrimExpr replicate_index = indices[old_loop_depth];
    PrimExpr replicate_extent = inv_output_shape[old_loop_depth];
    PrimExpr lower_bound =
        analyzer->Simplify(replicate_index >= MakeZero(replicate_index.ty()));
    PrimExpr upper_bound =
        analyzer->Simplify(replicate_index < replicate_extent);
    guard = prim::And(guard, prim::And(lower_bound, upper_bound));
  }
  {
    // Lower generic execution-multiplicity markers against this loop's
    // replicate index. REP exists only when the inverse layout carries a
    // replicate component; otherwise every physical execution is a distinct
    // logical iteration and the markers are simply stripped.
    Optional<PrimExpr> replica_guard;
    if (indices.size() > static_cast<size_t>(old_loop_depth)) {
      PrimExpr is_replica_zero = analyzer->Simplify(prim::EQ(
          indices[old_loop_depth], MakeZero(indices[old_loop_depth].ty())));
      if (!analyzer->CanProve(is_replica_zero)) {
        replica_guard = is_replica_zero;
      }
    }
    body = MultiplicityMarkerLowerer::Rewrite(std::move(body), replica_guard);
  }
  PrimExpr simplified_guard = analyzer->Simplify(guard);
  if (!analyzer->CanProve(simplified_guard)) {
    body = If(simplified_guard, SeqStmt(std::move(body)), std::nullopt, op_loc);
  }

  Array<PrimExpr> inv_input_shape = inv_loop->InputShape();
  for (int i = new_loop_depth - 1; i >= 0; i--) {
    PrimExpr loop_end = inv_input_shape[i];
    if (loop_end.ty() != vars[i].ty()) {
      loop_end = prim::cast(loop_end, vars[i].ty());
    }
    body = For(vars[i], MakeZero(vars[i].ty()), loop_end, MakeOne(vars[i].ty()),
               ForKind::kDefault, SeqStmt(std::move(body)), {}, op_loc);
    analyzer->Bind(vars[i],
                   Range::FromMinExtent(MakeZero(vars[i].ty()), loop_end),
                   /*allow_override=*/true);
  }

  auto simplifier = make_object<BufferIndiceSimplify>(analyzer);
  body =
      simplifier->Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);

  return body.as_or_throw<For>();
}

Fragment PlanLoopPartition(const For &op, size_t num_thread,
                           int vectorize_size) {
  auto partitioner = make_object<LoopPartitioner>();
  return partitioner->Partition(op, static_cast<int>(num_thread),
                                vectorize_size);
}

Fragment PlanLoopPartition(const For &op, int vectorize_size,
                           const Range &thread_range) {
  auto num_thread_opt = AsConstInt(thread_range->extent);
  ICHECK(num_thread_opt.has_value())
      << "Expected constant thread_range extent, got " << thread_range->extent;
  size_t num_thread = static_cast<size_t>(*num_thread_opt);
  auto partitioner = make_object<LoopPartitioner>();
  Fragment fragment =
      partitioner->Partition(op, static_cast<int>(num_thread), vectorize_size);
  return fragment->BindThreadRange(thread_range);
}

For PragmaUnrollLoop(For stmt) {
  auto unroller = make_object<LoopPragmaUnroller>();
  Stmt unrolled =
      unroller->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
  return unrolled.as_or_throw<For>();
}

Stmt LowerParallelLoop(For loop, const Fragment &loop_layout,
                       PrimExpr thread_index, const AnalyzerContext *analyzer,
                       const LayoutMap &layout_map,
                       Optional<PrimExpr> predicate, bool parallel_loop,
                       bool require_padding_guard, Optional<Target> target) {
  For result_loop = loop;
  // Strip parallel-loop layout/predicate annotations on the original loop.
  // After partitioning/vectorization, keeping them can confuse later passes.
  // Also, annotations may contain complex expressions; mutators do not visit
  // inside annotation payloads, so explicit removal here prevents stale state
  // from leaking into subsequent transforms.
  result_loop.CopyOnWrite()->annotations.erase(attr::kParallelLoopLayout);
  result_loop.CopyOnWrite()->annotations.erase(attr::kParallelLoopPredicate);
  result_loop.CopyOnWrite()->annotations.erase(
      attr::kParallelLoopRequiresPaddingGuard);

  // Step 1: Partition the loop based on the layout (if this is a parallel loop)
  if (parallel_loop) {
    // Do not carry partitioning's local bindings into vectorization or back to
    // the caller. Both stages start from the same enclosing analysis context.
    AnalyzerContext partition_analyzer =
        analyzer != nullptr ? *analyzer : AnalyzerContext();
    result_loop = PartitionLoop(result_loop, thread_index, &partition_analyzer,
                                loop_layout, require_padding_guard);
  }

  // Step 2: Vectorize the loop; the planner picks the size per loop
  // (1 = scalar) from its access analysis.
  result_loop = VectorizeLoop(result_loop, analyzer, layout_map,
                              /*vectorize_hint=*/-1, std::move(target));

  result_loop = PragmaUnrollLoop(result_loop);

  // Step 3: Wrap with predicate if provided and this is a parallel loop
  if (predicate.has_value() && parallel_loop) {
    return If(predicate.value(), SeqStmt(std::move(result_loop)), std::nullopt,
              loop->loc);
  }

  return result_loop;
}

} // namespace tl
} // namespace tvm
