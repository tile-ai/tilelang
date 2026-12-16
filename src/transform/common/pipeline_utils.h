/*!
 * \file pipeline_utils.h
 * \brief Shared utilities for software-pipeline and warp-specialization passes.
 *
 * Provides:
 *  - Pipeline annotation attribute keys
 *  - GetPipelineNumStages()  — extract num_stages from loop annotations
 *  - IsPipelineDeclarationStmt() — identify non-stage buffer declarations
 *  - ComputeThreadBounds()  — derive thread bounds from an analyzer + IterVar
 */
#ifndef TVM_TL_TRANSFORM_COMMON_PIPELINE_UTILS_H_
#define TVM_TL_TRANSFORM_COMMON_PIPELINE_UTILS_H_

#include "support/check.h"
#include <limits>
#include <tvm/arith/analyzer.h>
#include <tvm/ir/cast.h>
#include <tvm/s_tir/stmt.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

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

/*! \brief Whether a flat TIRX statement declares pipeline-local buffer storage.
 *
 * Flat TIRX represents buffer allocations/declarations as standalone
 * statements. They must stay in the loop body so later rewrites can preserve
 * storage, but they are declarations rather than executable pipeline stages.
 */
inline bool IsPipelineDeclarationStmt(const Stmt &stmt) {
  return stmt.as<AllocBufferNode>() != nullptr ||
         stmt.as<DeclBufferNode>() != nullptr;
}

/*! \brief Return the top-level statement stream for a pipeline loop body.
 *
 * IfStmtBinding may preserve an if-body that starts with Bind as a single
 * IfThenElse, so a valid pipeline body is not necessarily a SeqStmt. Keep the
 * downstream planning code Array-based and only reconstruct SeqStmt when there
 * are multiple children.
 */
inline ffi::Array<Stmt> NormalizePipelineBody(const Stmt &body) {
  if (const auto *seq = body.as<SeqStmtNode>()) {
    return seq->seq;
  }
  return ffi::Array<Stmt>{body};
}

/*! \brief Build a valid TIRX statement from a pipeline statement stream. */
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
inline ffi::Map<Var, arith::IntSet>
CollectPipelineThreadDomains(const Stmt &body) {
  ffi::Map<Var, arith::IntSet> domains;
  auto record_domain = [&](const Var &var, const Range &range) {
    arith::IntSet domain = arith::IntSet::FromRange(range);
    if (auto previous = domains.Get(var)) {
      domain = arith::Union({previous.value(), domain});
    }
    domains.Set(var, domain);
  };
  PostOrderVisit(body, [&](const ffi::ObjectRef &node) {
    if (const auto *loop = node.as<ForNode>()) {
      if (loop->thread_binding.defined()) {
        record_domain(loop->loop_var,
                      Range::FromMinExtent(loop->min, loop->extent));
      }
    } else if (const auto *attr = node.as<AttrStmtNode>()) {
      if (attr->attr_key == tirx::attr::thread_extent ||
          attr->attr_key == s_tir::attr::virtual_thread) {
        IterVar thread = Downcast<IterVar>(attr->node);
        record_domain(
            thread->var,
            Range::FromMinExtent(make_zero(attr->value.dtype()), attr->value));
      }
    }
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
PipelineRegionsMayConflict(const BufferRegion &lhs, const BufferRegion &rhs,
                           const ffi::Map<Var, arith::IntSet> &thread_domains) {
  if (!lhs->buffer->data.same_as(rhs->buffer->data)) {
    return false;
  }
  if (!lhs->buffer.same_as(rhs->buffer) ||
      lhs->region.size() != rhs->region.size()) {
    return true;
  }
  arith::Analyzer analyzer;
  auto provably_disjoint = [&](const arith::IntSet &a, const arith::IntSet &b) {
    if (a.IsNothing() || b.IsNothing()) {
      return true;
    }
    return a.HasLowerBound() && a.HasUpperBound() && b.HasLowerBound() &&
           b.HasUpperBound() && as_const_int(analyzer.Simplify(a.min())) &&
           as_const_int(analyzer.Simplify(a.max())) &&
           as_const_int(analyzer.Simplify(b.min())) &&
           as_const_int(analyzer.Simplify(b.max())) &&
           arith::Intersect({a, b}).IsNothing();
  };
  if (!lhs->buffer->strides.empty()) {
    // Logical coordinates need not be injective for an explicitly strided
    // buffer. Compare physical offsets after expanding the thread domains.
    if (!lhs->buffer->axis_separators.empty()) {
      return true;
    }
    auto physical_region = [&](const BufferRegion &region) {
      ffi::Map<Var, arith::IntSet> domains = thread_domains;
      ffi::Array<PrimExpr> indices;
      ffi::Array<arith::IntSet> bounds =
          arith::EvalSet(region->region, thread_domains);
      for (size_t i = 0; i < region->region.size(); ++i) {
        const Range &range = region->region[i];
        Var index("region_index", range->min.dtype());
        domains.Set(index, bounds[i]);
        indices.push_back(index);
      }
      return arith::EvalSet(region->buffer->ElemOffset(indices)[0], domains);
    };
    return !provably_disjoint(physical_region(lhs), physical_region(rhs));
  }
  ffi::Array<arith::IntSet> lhs_bounds =
      arith::EvalSet(lhs->region, thread_domains);
  ffi::Array<arith::IntSet> rhs_bounds =
      arith::EvalSet(rhs->region, thread_domains);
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
 * \brief Parse a pipeline stage-count annotation value.
 *
 * The frontend emits an IntImm for T.Pipelined, but a hand-written
 * T.serial(annotations={"num_stages": 2}) carries a POD int64 instead.
 * Every reader must accept both forms through this helper: readers that
 * only recognized IntImm used to skip buffer versioning while the WS
 * pass built stage barriers from the same annotation (a silent race),
 * and PipelinePlanning dereferenced a null IntImmNode for any other
 * form (string/bool/list/...), segfaulting instead of reporting the
 * invalid annotation.
 *
 * \return The stage count (>= 1); ICHECK-fails on any other form.
 */
inline int64_t ParsePipelineNumStages(const ffi::Any &value, const char *key) {
  int64_t num_stages = 0;
  if (const auto *imm = value.as<IntImmNode>()) {
    num_stages = imm->value;
  } else if (!value.as<bool>() && value.as<int64_t>()) {
    num_stages = value.as<int64_t>().value();
  } else {
    ICHECK(false) << "Pipeline annotation '" << key
                  << "' must be an integer stage count, got: " << value;
  }
  ICHECK_GE(num_stages, 1) << "Pipeline annotation '" << key
                           << "' must be a stage count >= 1, got: "
                           << num_stages;
  ICHECK_LE(num_stages, std::numeric_limits<int>::max())
      << "Pipeline annotation '" << key << "' is too large: " << num_stages;
  return num_stages;
}

/*!
 * \brief Parse a per-statement pipeline annotation array (order/stage
 * and the internal software_pipeline_* arrays), ICHECK-failing with a
 * clear message instead of an unchecked Downcast on malformed input.
 */
inline ffi::Array<Integer> ParsePipelineAnnotationArray(const ffi::Any &value,
                                                        const char *key) {
  auto array = value.try_cast<ffi::Array<Integer>>();
  ICHECK(array.has_value()) << "Pipeline annotation '" << key
                            << "' must be an array of integers, got: " << value;
  return array.value();
}

/*!
 * \brief Extract the pipeline stage count from a For loop's annotations.
 *
 * Checks (in order):
 *   1. "num_stages" — user-provided stage count
 *   2. "tl_pipelined_num_stages" — set by PipelinePlanning /
 *      InjectSoftwarePipeline
 *   3. s_tir::attr::software_pipeline_stage — max(stage) + 1
 *
 * \return The stage count, or nullopt if the loop is not pipelined.
 * A present but malformed annotation ICHECK-fails (see
 * ParsePipelineNumStages) rather than being silently ignored, so no
 * reader can disagree with another about the same loop's depth.
 */
inline ffi::Optional<Integer> GetPipelineNumStages(const ForNode *loop) {
  if (auto num_stages = loop->annotations.Get("num_stages")) {
    return Integer(static_cast<int>(
        ParsePipelineNumStages(num_stages.value(), "num_stages")));
  }
  if (auto num_stages = loop->annotations.Get("tl_pipelined_num_stages")) {
    return Integer(static_cast<int>(
        ParsePipelineNumStages(num_stages.value(), "tl_pipelined_num_stages")));
  }
  if (auto stages_anno =
          loop->annotations.Get(s_tir::attr::software_pipeline_stage)) {
    auto stages = ParsePipelineAnnotationArray(
        stages_anno.value(), s_tir::attr::software_pipeline_stage);
    int64_t max_stage = -1;
    for (const auto &stage : stages) {
      ICHECK_GE(stage->value, 0)
          << "Pipeline annotation '" << s_tir::attr::software_pipeline_stage
          << "' entries must be >= 0, got: " << stage->value;
      max_stage = std::max(max_stage, stage->value);
    }
    if (max_stage >= 0) {
      return Integer(static_cast<int>(max_stage + 1));
    }
  }
  return ffi::Optional<Integer>();
}

// ---------------------------------------------------------------------------
// ComputeThreadBounds
// ---------------------------------------------------------------------------

/*!
 * \brief Compute the thread index bounds from an IterVar and an analyzer.
 *
 * \return Range covering the thread index, or [0, 1) if no bound is known.
 */
inline Range ComputeThreadBounds(const IterVar &thread_var,
                                 const arith::Analyzer &analyzer) {
  if (thread_var.defined() &&
      analyzer.const_int_bound.IsBound(thread_var->var)) {
    auto const_int_bound = analyzer.const_int_bound(thread_var);
    auto min_value = const_int_bound->min_value;
    auto max_value = const_int_bound->max_value;
    auto extent = max_value - min_value + 1;
    auto dtype = thread_var->var.dtype();
    return Range::FromMinExtent(IntImm(dtype, min_value),
                                IntImm(dtype, extent));
  }
  return Range::FromMinExtent(0, 1);
}

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_COMMON_PIPELINE_UTILS_H_
