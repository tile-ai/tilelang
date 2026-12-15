/*!
 * \file pipeline_utils.h
 * \brief Shared utilities for software-pipeline and warp-specialization passes.
 *
 * Provides:
 *  - Pipeline annotation attribute keys
 *  - GetPipelineNumStages()  — extract num_stages from loop annotations
 *  - IsPipelineDeclarationStmt() — identify non-stage tensor declarations
 *  - ComputeThreadBounds()  — derive thread bounds from an analyzer + thread
 * Var
 */
#ifndef TVM_TL_TRANSFORM_COMMON_PIPELINE_UTILS_H_
#define TVM_TL_TRANSFORM_COMMON_PIPELINE_UTILS_H_

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/optional.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/int_set.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

// ---------------------------------------------------------------------------
// Pipeline annotation attribute keys
// ---------------------------------------------------------------------------

/*! Per-statement TMA copy flag (1 = TMA eligible, 0 = not). */
static constexpr const char *kPipelineTmaCopies =
    "software_pipeline_tma_copies";
/*! Per-statement async producer flag (1 = async copy producer, 0 = not). */
static constexpr const char *kPipelineAsyncProducers =
    "software_pipeline_async_producers";
/*! Per-statement async producer group id (-1 = not an async producer). */
static constexpr const char *kPipelineAsyncProducerGroups =
    "software_pipeline_async_producer_groups";
/*! Per-original-statement replayable scalar Bind flag (1 = replayable). */
static constexpr const char *kPipelineReplayableScalarBinds =
    "software_pipeline_replayable_scalar_binds";
/*! Per-statement software pipeline stage assignment. */
static constexpr const char *kSoftwarePipelineStage = "software_pipeline_stage";
/*! Per-statement software pipeline ordering assignment. */
static constexpr const char *kSoftwarePipelineOrder = "software_pipeline_order";
/*! Software pipeline async stages annotation key. */
static constexpr const char *kSoftwarePipelineAsyncStages =
    "software_pipeline_async_stages";

/*! \brief Whether a flat TIRx statement declares pipeline-local tensor storage.
 *
 * Flat TIRx represents tensor allocations/declarations as standalone Bind
 * statements calling `tirx.alloc_tensor` or `tirx.decl_tensor`. They must stay
 * in the loop body so later rewrites can preserve storage, but they are
 * declarations rather than executable pipeline stages.
 */
inline bool IsPipelineDeclarationStmt(const Stmt &stmt) {
  if (const auto *bind = stmt.as<BindObj>()) {
    if (const auto *call = bind->value.as<CallObj>()) {
      return call->op.same_as(tirx::alloc_tensor_op()) ||
             call->op.same_as(tirx::decl_tensor_op());
    }
  }
  return false;
}

/*! \brief Return the top-level statement stream for a pipeline loop body.
 *
 * IfStmtBinding may preserve an if-body that starts with Bind as a single
 * If statement, so a valid pipeline body is not necessarily a SeqStmt. Keep
 * downstream planning code Array-based and only reconstruct SeqStmt when there
 * are multiple children.
 */
inline ffi::Array<Stmt> NormalizePipelineBody(const Stmt &body) {
  if (const auto *seq = body.as<SeqStmtObj>()) {
    return seq->seq;
  }
  return ffi::Array<Stmt>{body};
}

/*! \brief Build a valid TIRx statement from a pipeline statement stream. */
inline Stmt MakePipelineBody(const ffi::Array<Stmt> &stmts) {
  ICHECK(!stmts.empty());
  return stmts.size() == 1 ? stmts[0] : SeqStmt(stmts);
}

/*! \brief Collect the domains of materialized thread indices.
 *
 * Union repeated bindings of the same Var so a narrower sibling scope cannot
 * hide accesses from a wider scope. Unmaterialized launch placeholders have no
 * domain here and remain conservative in the region conflict check.
 */
inline ffi::Map<Var, sym::IntSet>
CollectPipelineThreadDomains(const Stmt &body) {
  ffi::Map<Var, sym::IntSet> domains;
  auto record_domain = [&](const Var &var, const Range &range) {
    sym::IntSet domain = sym::IntSet::FromRange(range);
    if (auto previous = domains.Get(var)) {
      domain = sym::Union({previous.value(), domain});
    }
    domains.Set(var, domain);
  };
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      body, [&](const RegionStmtObj *region) -> ffi::Expected<ffi::WalkResult> {
        if (region->op.same_as(tirx::launch_thread_op()) &&
            region->args.size() >= 2 && !region->body_params.empty()) {
          PrimExpr extent = region->args[1].as_or_throw<PrimExpr>();
          record_domain(region->body_params[0],
                        Range::FromMinExtent(MakeZero(extent.ty()), extent));
        }
        return ffi::WalkResult::Advance();
      });
  return domains;
}

/*! \brief Conservatively compare pipeline accesses across threads.
 *
 * Expand each access independently over the thread domains before comparing
 * it with the other access. A shared thread Var must not cancel between two
 * regions, since the accesses can execute in different threads. Bounds that
 * remain symbolic and distinct views of one allocation stay conservative.
 */
inline bool
PipelineRegionsMayConflict(const TensorRegion &lhs, const TensorRegion &rhs,
                           const ffi::Map<Var, sym::IntSet> &thread_domains) {
  if (!lhs->source.same_as(rhs->source)) {
    return false;
  }
  if (lhs->region.size() != rhs->region.size()) {
    return true;
  }
  sym::Analyzer analyzer;
  auto provably_disjoint = [&](const sym::IntSet &a, const sym::IntSet &b) {
    if (a.IsNothing() || b.IsNothing()) {
      return true;
    }
    return a.HasLowerBound() && a.HasUpperBound() && b.HasLowerBound() &&
           b.HasUpperBound() &&
           AsConstInt(analyzer->Simplify(a.min())).has_value() &&
           AsConstInt(analyzer->Simplify(a.max())).has_value() &&
           AsConstInt(analyzer->Simplify(b.min())).has_value() &&
           AsConstInt(analyzer->Simplify(b.max())).has_value() &&
           sym::Intersect({a, b}).IsNothing();
  };
  if (auto tv = lhs->source.as<tirx::TensorVar>()) {
    TensorType tensor_ty = tv.value().ty();
    if (!tensor_ty->HasDefaultLayout(analyzer)) {
      // Logical coordinates need not be injective for a tensor with a custom
      // layout. Compare physical offsets after expanding the thread domains.
      auto physical_region =
          [&](const TensorRegion &region) -> ffi::Optional<sym::IntSet> {
        ffi::Map<Var, sym::IntSet> domains = thread_domains;
        ffi::Array<PrimExpr> indices;
        ffi::Array<sym::IntSet> bounds =
            sym::EvalSet(region->region, thread_domains);
        for (size_t i = 0; i < region->region.size(); ++i) {
          const Range &range = region->region[i];
          PrimVar index("region_index", range->begin.ty());
          domains.Set(index, bounds[i]);
          indices.push_back(index);
        }
        ffi::Array<PrimExpr> offsets = tensor_ty->ElemOffset(indices);
        if (offsets.size() != 1) {
          return std::nullopt;
        }
        return sym::EvalSet(offsets[0], domains);
      };
      auto lhs_phys = physical_region(lhs);
      auto rhs_phys = physical_region(rhs);
      if (!lhs_phys.has_value() || !rhs_phys.has_value()) {
        return true;
      }
      return !provably_disjoint(lhs_phys.value(), rhs_phys.value());
    }
  }
  ffi::Array<sym::IntSet> lhs_bounds =
      sym::EvalSet(lhs->region, thread_domains);
  ffi::Array<sym::IntSet> rhs_bounds =
      sym::EvalSet(rhs->region, thread_domains);
  for (size_t i = 0; i < lhs->region.size(); ++i) {
    if (provably_disjoint(lhs_bounds[i], rhs_bounds[i])) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// GetPipelineNumStages
// ---------------------------------------------------------------------------

/*!
 * \brief Extract the pipeline stage count from a For loop's annotations.
 *
 * Checks (in order):
 *   1. "num_stages" — user-provided stage count
 *   2. "tl_pipelined_num_stages" — set by InjectSoftwarePipeline
 *   3. kSoftwarePipelineStage ("software_pipeline_stage") — max(stage) + 1
 *
 * \return The stage count, or nullopt if the loop is not pipelined.
 */
inline std::optional<int64_t> GetPipelineNumStages(const ForObj *loop) {
  auto try_extract_int = [](const ffi::Any &val) -> std::optional<int64_t> {
    if (const auto *imm = val.as<IntImmObj>()) {
      return IntImmVal(imm);
    }
    if (auto i = val.try_cast<int64_t>()) {
      return *i;
    }
    return std::nullopt;
  };
  if (auto num_stages = loop->annotations.Get("num_stages")) {
    if (auto val = try_extract_int(num_stages.value())) {
      return val;
    }
  }
  if (auto num_stages = loop->annotations.Get("tl_pipelined_num_stages")) {
    if (auto val = try_extract_int(num_stages.value())) {
      return val;
    }
  }
  if (auto stages_anno = loop->annotations.Get(kSoftwarePipelineStage)) {
    if (const auto *stages = stages_anno.value().as<ffi::ArrayObj>()) {
      int64_t max_stage = -1;
      for (const ffi::Any &elem : *stages) {
        if (auto stage = try_extract_int(elem)) {
          max_stage = std::max(max_stage, *stage);
        }
      }
      if (max_stage >= 0) {
        return max_stage + 1;
      }
    }
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// ComputeThreadBounds
// ---------------------------------------------------------------------------

/*!
 * \brief Compute the thread index bounds from a thread PrimVar and an analyzer.
 *
 * \return Range covering the thread index, or [0, 1) if no finite bound is
 * known.
 */
inline Range ComputeThreadBounds(const ffi::Optional<PrimVar> &thread_var,
                                 const sym::Analyzer &analyzer) {
  if (thread_var.has_value() &&
      analyzer->const_int_bound.IsBound(thread_var.value())) {
    sym::ConstIntBound bound = analyzer->const_int_bound(thread_var.value());
    if (bound->min_value != sym::ConstIntBound::kNegInf &&
        bound->max_value != sym::ConstIntBound::kPosInf) {
      int64_t min_value = bound->min_value;
      int64_t max_value = bound->max_value;
      int64_t extent = max_value - min_value + 1;
      PrimType dtype = thread_var.value().ty();
      return Range::FromMinExtent(IntImm(dtype, min_value),
                                  IntImm(dtype, extent));
    }
  }
  return Range::FromMinExtent(IntImm::Int32(0), IntImm::Int32(1));
}

inline Range ComputeThreadBounds(const ffi::Optional<PrimVar> &thread_var,
                                 AnalyzerContext &analyzer) {
  return ComputeThreadBounds(thread_var, analyzer.RawAnalyzer());
}

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_COMMON_PIPELINE_UTILS_H_
