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
#include "support/check.h"
#include <algorithm>
#include <tvm/ir/cast.h>

#include <tvm/tirx/analysis.h>
#include <tvm/tirx/stmt_functor.h>

#include <utility>

#include "../op/reducer.h"
#include "../op/utils.h"
#include "loop_vectorize.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

class BufferIndiceSimplify : public StmtExprMutator {
public:
  BufferIndiceSimplify(arith::Analyzer *analyzer) : analyzer_(analyzer) {}

private:
  Stmt VisitStmt_(const BindNode *node) final {
    auto bind = Downcast<Bind>(StmtExprMutator::VisitStmt_(node));
    if (SideEffect(bind->value) <= CallEffectKind::kPure) {
      // Refresh let aliases from the substituted IR before simplifying uses.
      // The analyzer may still bind them to the original loop indices.
      analyzer_->Bind(bind->var, bind->value, /*allow_override=*/true);
    }
    return bind;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *node) final {
    auto visited = StmtExprMutator::VisitExpr_(node);
    auto n = Downcast<BufferLoad>(visited);
    auto nptr = n.CopyOnWrite();
    nptr->indices = nptr->indices.Map(
        [&](const auto &e) { return analyzer_->Simplify(e); });
    return n;
  }
  Stmt VisitStmt_(const BufferStoreNode *node) final {
    auto visited = StmtExprMutator::VisitStmt_(node);
    auto n = Downcast<BufferStore>(visited);
    auto nptr = n.CopyOnWrite();
    nptr->indices = nptr->indices.Map(
        [&](const auto &e) { return analyzer_->Simplify(e); });
    return n;
  }
  arith::Analyzer *analyzer_;
};

// Lower generic `tl.parallel_multiplicity` markers: the marked side effect
// must execute once per dynamic logical iteration of the partitioned loop,
// so it is guarded to the canonical replica (REP == 0). When the loop layout
// has no replication (or REP is provably zero) the marker is stripped. This
// mutator understands only execution multiplicity — it knows nothing about
// what the marked statement does.
// The marker is a statement-level AttrStmt, so a statement-only mutator
// suffices (expression subtrees cannot carry it).
class MultiplicityMarkerLowerer : public StmtMutator {
public:
  static Stmt Rewrite(Stmt stmt, const Optional<PrimExpr> &replica_guard) {
    MultiplicityMarkerLowerer lowerer(replica_guard);
    return lowerer(std::move(stmt));
  }

private:
  explicit MultiplicityMarkerLowerer(Optional<PrimExpr> replica_guard)
      : replica_guard_(std::move(replica_guard)) {}

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == attr::kParallelMultiplicity) {
      Stmt body = VisitStmt(op->body);
      if (!replica_guard_.defined()) {
        return body;
      }
      return IfThenElse(replica_guard_.value(), body);
    }
    return StmtMutator::VisitStmt_(op);
  }

  Optional<PrimExpr> replica_guard_;
};

// Rewrite the parallel loop into a common loop, which is mapped to threads
For PartitionLoop(For op, PrimExpr thread_index, arith::Analyzer *analyzer,
                  const Fragment &loop_layout, bool require_padding_guard) {
  ICHECK(loop_layout.defined());
  ICHECK(thread_index.defined());
  // `op` is moved into `body` below; capture its span up front so reconstructed
  // statements can still inherit the source location of the original loop.
  const Span op_span = op->span;
  int old_loop_depth = loop_layout->InputDim();
  int new_loop_depth = loop_layout->OutputDim();
  // Create the new loop iter var
  Array<Var> vars;
  for (int i = 0; i < new_loop_depth; i++) {
    Var var =
        Var(std::string{char('i' + i)}, loop_layout->OutputShape()[i].dtype());
    analyzer->Bind(var, Range::FromMinExtent(make_zero(var->dtype),
                                             loop_layout->OutputShape()[i]));
    vars.push_back(var);
  }
  // Normalize the thread index against the layout thread range once, then
  // feed the normalized expression into the inverse layout directly. The
  // inverse indices, the bounds guard and the replicate index therefore all
  // use the same normalized expression, without needing a Var-keyed
  // substitution map.
  PrimExpr normalized_thread_index = thread_index;
  if (loop_layout->ThreadRange().defined()) {
    normalized_thread_index = thread_index - loop_layout->ThreadRange()->min;
  }
  Array<PrimExpr> forward_inputs(vars.begin(), vars.end());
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
    const ForNode *loop = body.as<ForNode>();
    ICHECK(loop != nullptr)
        << "No extra statements are allowed between nested parallel loops.";
    vmap.Set(loop->loop_var, indices[i]);
    loop_mins.push_back(loop->min);
    loop_extents.push_back(loop->extent);
    body = loop->body;
  }
  // substitute and re-construct the serial loop
  body = SubstituteWithDataTypeLegalization(
      body, [&](const Var &v) { return vmap.Get(v); });
  // Guard executes the recovered loop body only if each inverse-mapped iterator
  // falls back into the original For ranges. We first check every axis from the
  // old loop nest (old_loop_depth) and then the extra index produced by inverse
  // layouts that carry a replicate/thread component (`inv_output_shape`). Both
  // must stay within bounds to ensure correctness. Example: layout([i, j]) =
  // floor((i * 16 + j) / 32) may generate extra points when the new loop
  // enumerates 0..31; the guard drops iterations whose inverse-mapped (i, j)
  // or replicate index fall outside their original extents. This protects
  // non-surjective loop_layout mappings that otherwise over-cover the parallel
  // space.
  // Always build guard and let analyzer decide if it can be proved true.
  // This handles both non-bijective layouts and cases where loop extent
  // differs from layout input shape (e.g., loop extent=4 with
  // Fragment([8]->[1]) produces inverse index `tx % 8` ranging 0-7, requiring
  // guard `tx % 8 < 4`).
  PrimExpr guard = const_true();
  for (int i = 0; i < old_loop_depth; i++) {
    PrimExpr index = indices[i];
    DataType cmp_dtype = index.dtype();
    auto widen_for_bound = [&](DataType candidate) {
      if (cmp_dtype.is_uint() == candidate.is_uint()) {
        if (candidate.bits() > cmp_dtype.bits()) {
          cmp_dtype = candidate;
        }
      } else {
        DataType uint_dt = cmp_dtype.is_uint() ? cmp_dtype : candidate;
        DataType int_dt = cmp_dtype.is_uint() ? candidate : cmp_dtype;
        int required_bits = std::max(uint_dt.bits() + 1, int_dt.bits());
        int signed_bits =
            required_bits <= 16 ? 16 : (required_bits <= 32 ? 32 : 64);
        cmp_dtype = DataType::Int(signed_bits);
      }
    };
    widen_for_bound(loop_mins[i].dtype());
    widen_for_bound(loop_extents[i].dtype());
    PrimExpr cmp_index =
        index.dtype() == cmp_dtype ? index : cast(cmp_dtype, index);
    PrimExpr cmp_min = loop_mins[i].dtype() == cmp_dtype
                           ? loop_mins[i]
                           : cast(cmp_dtype, loop_mins[i]);
    PrimExpr cmp_extent = loop_extents[i].dtype() == cmp_dtype
                              ? loop_extents[i]
                              : cast(cmp_dtype, loop_extents[i]);
    PrimExpr lower_bound = analyzer->Simplify(cmp_index >= cmp_min);
    PrimExpr upper_bound = analyzer->Simplify(cmp_index < cmp_min + cmp_extent);
    guard = And(guard, And(lower_bound, upper_bound));
  }
  auto inv_output_shape = inv_loop->OutputShape();
  if (inv_output_shape.size() > static_cast<size_t>(old_loop_depth)) {
    PrimExpr replicate_index = indices[old_loop_depth];
    PrimExpr replicate_extent = inv_output_shape[old_loop_depth];
    PrimExpr lower_bound = analyzer->Simplify(
        replicate_index >= make_zero(replicate_index.dtype()));
    PrimExpr upper_bound =
        analyzer->Simplify(replicate_index < replicate_extent);
    guard = And(guard, And(lower_bound, upper_bound));
  }
  {
    // Lower generic execution-multiplicity markers against this loop's
    // replicate index. REP exists only when the inverse layout carries a
    // replicate component; otherwise every physical execution is a distinct
    // logical iteration and the markers are simply stripped.
    Optional<PrimExpr> replica_guard;
    if (indices.size() > static_cast<size_t>(old_loop_depth)) {
      PrimExpr is_replica_zero = analyzer->Simplify(EQ(
          indices[old_loop_depth], make_zero(indices[old_loop_depth].dtype())));
      if (!analyzer->CanProve(is_replica_zero)) {
        replica_guard = is_replica_zero;
      }
    }
    body = MultiplicityMarkerLowerer::Rewrite(std::move(body), replica_guard);
  }
  PrimExpr simplified_guard = analyzer->Simplify(guard);
  if (!analyzer->CanProve(simplified_guard)) {
    body = IfThenElse(simplified_guard, body, Stmt(), op_span);
  }

  for (int i = new_loop_depth - 1; i >= 0; i--) {
    body = For(vars[i], make_zero(vars[i]->dtype), inv_loop->InputShape()[i],
               ForKind::kSerial, body, std::nullopt, {}, std::nullopt, op_span);
    analyzer->Bind(vars[i], Range::FromMinExtent(make_zero(vars[i]->dtype),
                                                 inv_loop->InputShape()[i]));
  }

  body = BufferIndiceSimplify(analyzer)(body);

  return Downcast<For>(body);
}

class LoopPramaUnroller : public StmtExprMutator {
public:
  LoopPramaUnroller() = default;

private:
  Stmt VisitStmt_(const ForNode *node) final {
    if (node->kind == ForKind::kSerial) {
      auto analyzer = std::make_shared<arith::Analyzer>();
      if (as_const_int(analyzer->Simplify(node->extent)) == nullptr) {
        return StmtExprMutator::VisitStmt_(node);
      }
      For new_for = GetRef<For>(node);
      auto for_ptr = new_for.CopyOnWrite();
      for_ptr->kind = ForKind::kUnrolled;
      return new_for;
    }
    return StmtExprMutator::VisitStmt_(node);
  }
};

class LoopPartitioner : public StmtExprVisitor {
public:
  LoopPartitioner() = default;

  Fragment Partition(const For &op, int num_thread, int vectorize_size) {
    this->VisitStmt(op);
    DataType dtype = DataType::Int(32);
    if (!loop_vars_.empty()) {
      dtype = loop_vars_.back()->var.dtype();
    }
    PrimExpr flattened = make_const(dtype, 0);
    PrimExpr vector_extent = make_const(dtype, vectorize_size);
    PrimExpr thread_extent_const = make_const(dtype, num_thread);
    for (size_t i = 0; i < loop_vars_.size(); i++) {
      PrimExpr extent = loop_vars_[i]->dom->extent;
      flattened = flattened * extent + loop_vars_[i]->var;
    }
    PrimExpr access_idx = FloorDiv(flattened, vector_extent);
    PrimExpr thd = FloorMod(access_idx, thread_extent_const);
    PrimExpr idx = FloorDiv(access_idx, thread_extent_const) * vector_extent +
                   FloorMod(flattened, vector_extent);

    auto fragment = Fragment(loop_vars_, {idx}, {thd}, {});
    if (has_fragment_) {
      // for fragment buffer, we don't need to replicate the loop layout
      auto thread_extent = *as_const_int(fragment->ThreadExtent());
      auto num_thread_fragment = num_thread / thread_extent;
      fragment = fragment->Replicate(num_thread_fragment);
    }
    return fragment;
  }

private:
  void VisitExpr_(const BufferLoadNode *op) final {
    if (IsFragmentBuffer(op->buffer)) {
      has_fragment_ = true;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    if (IsFragmentBuffer(op->buffer)) {
      has_fragment_ = true;
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode *node) final {
    if (node->kind == ForKind::kParallel) {
      body_ = node->body;
      loop_vars_.push_back(
          IterVar(Range::FromMinExtent(node->min, node->extent), node->loop_var,
                  IterVarType::kDataPar));
    }
    StmtExprVisitor::VisitStmt_(node);
  }

  Stmt body_;
  PrimExpr flattened = 0;
  bool has_fragment_ = false;
  Array<IterVar> loop_vars_;
};

Fragment PlanLoopPartition(const For &op, size_t num_thread,
                           int vectorize_size) {
  LoopPartitioner partitioner;
  return partitioner.Partition(op, num_thread, vectorize_size);
}

Fragment PlanLoopPartition(const For &op, int vectorize_size,
                           const Range &thread_range) {
  size_t num_thread = *as_const_int(thread_range->extent);
  LoopPartitioner partitioner;
  Fragment fragment = partitioner.Partition(op, num_thread, vectorize_size);
  return fragment->BindThreadRange(thread_range);
}

For PragmaUnrollLoop(For stmt) {
  LoopPramaUnroller unroller;
  For unrolled = Downcast<For>(unroller(std::move(stmt)));
  return unrolled;
}

Stmt LowerParallelLoop(For loop, const Fragment &loop_layout,
                       PrimExpr thread_index, const arith::Analyzer *analyzer,
                       const LayoutMap &layout_map,
                       Optional<PrimExpr> predicate, bool parallel_loop,
                       bool require_padding_guard) {
  For result_loop = loop;
  // Strip parallel-loop layout/predicate annotations on the original loop.
  // After partitioning/vectorization, keeping them can confuse later passes.
  // Also, annotations may contain complex expressions; mutators do not visit
  // inside annotation payloads, so explicit removal here prevents stale state
  // from leaking into subsequent transforms.
  // Note: Map::erase(key) is a no-op if key doesn't exist.
  result_loop.CopyOnWrite()->annotations.erase(attr::kParallelLoopLayout);
  result_loop.CopyOnWrite()->annotations.erase(attr::kParallelLoopPredicate);
  result_loop.CopyOnWrite()->annotations.erase(
      attr::kParallelLoopRequiresPaddingGuard);

  // Step 1: Partition the loop based on the layout (if this is a parallel loop)
  if (parallel_loop) {
    // Do not carry partitioning's local bindings into vectorization or back to
    // the caller. Both stages start from the same enclosing analysis context.
    auto partition_analyzer = analyzer->Clone();
    result_loop =
        PartitionLoop(result_loop, thread_index, partition_analyzer.get(),
                      loop_layout, require_padding_guard);
  }

  // Step 2: Vectorize the loop; the planner picks the size per loop
  // (1 = scalar) from its access analysis.
  result_loop = VectorizeLoop(result_loop, analyzer, layout_map);

  result_loop = PragmaUnrollLoop(result_loop);

  // Step 3: Wrap with predicate if provided and this is a parallel loop
  if (predicate.defined() && parallel_loop) {
    return IfThenElse(predicate.value(), result_loop, Stmt(), loop->span);
  }

  return result_loop;
}

} // namespace tl
} // namespace tvm
