/*!
 * \file transform/layout_inference/layout_inference.h
 * \brief Shared TileLang layout inference pass entrypoint and backend hooks.
 */
#ifndef TVM_TL_TRANSFORM_LAYOUT_INFERENCE_LAYOUT_INFERENCE_H_
#define TVM_TL_TRANSFORM_LAYOUT_INFERENCE_LAYOUT_INFERENCE_H_

#include <tvm/ffi/optional.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>

#include <functional>
#include <optional>
#include <string>
#include <utility>

#include "layout/layout.h"
#include "op/operator.h"
#include "support/analyzer_context.h"

namespace tvm {
namespace tl {

struct LayoutInferenceHooks {
  // When true (default), memory layouts propagate across storage-root aliases
  // and Step 4 completes unannotated aliases. When false (Ascend), memory
  // layouts stay per-view and only Fragment layouts propagate across aliases.
  bool propagate_memory_aliases{true};

  // Optional parallel-loop fuser overriding ParallelLoopFuser::Fuse.
  std::function<Stmt(const Stmt &)> fuse_parallel_loops;

  // Called once at the start of BufferUseDefCollector::Collect(f, target).
  std::function<void(const tirx::Function &, const Target &)> on_collect_start;

  // Called for each parsed TileOperator during collection.
  std::function<void(const TileOperator &, AnalyzerContext *)> validate_tile_op;

  // Returns true if `op` is a backend-opaque region whose body is visited
  // without generic block bookkeeping (e.g., Ascend SIMD_VF / SIMT_VF).
  std::function<bool(const RegionStmtObj *)> is_opaque_region;

  // Returns an optional region-local (thread_var, thread_bounds) scope when
  // entering an opaque region.
  std::function<std::optional<std::pair<PrimVar, Range>>(const RegionStmtObj *)>
      get_region_thread_scope;

  // Optional custom lane-layout region hooks (e.g., PTO SIMD_VF).
  std::function<bool(const RegionStmtObj *)> enter_custom_lane_region;
  std::function<void()> exit_custom_lane_region;
  std::function<ffi::Optional<Range>()> current_custom_lane_bounds;

  // Returns true if a ForKind::kParallel inside a custom lane region should be
  // solved outside the generic layout worklist.
  std::function<bool(const ForObj *)> should_capture_custom_parallel;

  // Solves one captured custom parallel root into a Fragment layout.
  std::function<Fragment(const For &, const Range &)>
      solve_custom_parallel_unit;

  // Annotation key written onto custom parallel roots during writeback.
  std::string custom_parallel_layout_attr;

  // Writeback hooks for regions that skip kLayoutMap writeback (e.g., SIMD_VF).
  std::function<bool(const RegionStmtObj *)> is_skip_writeback_region;
  std::function<bool(const ForObj *)> should_skip_writeback_for;

  // Optional post-inference validator overriding ParallelLoopLayoutValidator.
  std::function<void(const Stmt &)> validate_result;
};

tirx::Function RunLayoutInference(tirx::Function f,
                                  const LayoutInferenceHooks &hooks = {});

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_LAYOUT_INFERENCE_LAYOUT_INFERENCE_H_
