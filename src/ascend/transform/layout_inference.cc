/*!
 * \file ascend/transform/layout_inference.cc
 * \brief Ascend adapter for the shared TileLang LayoutInference pass.
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/module.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/transform.h>

#include <memory>
#include <vector>

#include "ascend/layout/pto_parallel_layout.h"
#include "ascend/op/utils.h"
#include "ascend/target_utils.h"
#include "ascend/transform/parallel_to_pto_utils.h"
#include "ascend/transform/vf_regions.h"
#include "op/builtin.h"
#include "op/gemm_blockscaled.h"
#include "op/reducer.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"
#include "transform/common/loop_fusion_utils.h"
#include "transform/layout_inference/layout_inference.h"
#include "transform/layout_inference/parallel_loop_layout_validator.h"

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;
using namespace ffi;

namespace {

// Ascend variant of the parallel-loop fuser. SIMD_VF bodies are opaque scalar
// CCE code, so fusion never descends into them; inside SIMT_VF a loop nest
// feeding reducer_update keeps its shape so ReducerPlanAndMaterialize can
// still recognize the per-axis reduction structure.
class ParallelLoopFuserSkipSimdVF : public ParallelLoopFuser {
public:
  using ParallelLoopFuser::Mutate;
  using ParallelLoopFuser::Mutate_;

  explicit ParallelLoopFuserSkipSimdVF(AnalyzerContext *analyzer = nullptr)
      : ParallelLoopFuser(analyzer) {}

  static Stmt Fuse(const Stmt &stmt) {
    AnalyzerContext analyzer;
    auto substituter = ffi::make_object<ParallelLoopFuserSkipSimdVF>(&analyzer);
    return substituter->Mutate(stmt).ValueOrUnchanged(stmt);
  }

private:
  bool PreserveParallelLoopNest(const ForObj *op) const final {
    if (!inside_simt_vf_) {
      return false;
    }
    bool has_reducer_update = false;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        op->body, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
          if (call->op.same_as(reducer_update())) {
            has_reducer_update = true;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Advance();
        });
    return has_reducer_update;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    if (IsSimdVFRegion(op)) {
      return ffi::Unchanged();
    }
    bool previous_inside_simt_vf = inside_simt_vf_;
    if (IsSimtVFRegion(op)) {
      inside_simt_vf_ = true;
    }
    auto result = ParallelLoopFuser::Mutate_(op, mode);
    inside_simt_vf_ = previous_inside_simt_vf;
    return result;
  }

  bool inside_simt_vf_{false};
};

class AscendParallelLoopLayoutValidator : public ParallelLoopLayoutValidator {
public:
  using ParallelLoopLayoutValidator::Visit;

  static void Validate(const Stmt &stmt) {
    auto validator = ffi::make_object<AscendParallelLoopLayoutValidator>();
    validator->Visit(stmt);
  }

private:
  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (IsSimdVFRegion(op)) {
      return std::nullopt;
    }
    return tirx::StmtExprVisitor::Visit_(op);
  }
};

struct AscendLayoutInferenceState {
  L0SFBindings l0_sf_bindings;
  bool target_is_pto{false};
  std::vector<Range> pto_lane_bounds_stack;

  bool PushPtoSimdVFContext(const RegionStmtObj *op) {
    if (!target_is_pto || !IsSimdVFRegion(op) ||
        !pto::ScanPtoRegion(op->body).has_any_parallel) {
      return false;
    }
    Optional<Any> lanes_anno;
    if (op->attrs.defined()) {
      lanes_anno = op->attrs->dict.Get("tl.simdvf_lanes");
    }
    ICHECK(lanes_anno.has_value())
        << "[PTO layout inference] SIMD_VF block containing T.Parallel must "
           "carry the tl.simdvf_lanes annotation (written by "
           "T.SimdVF(lanes=...))";
    int64_t lanes = 0;
    if (const auto *lanes_imm = lanes_anno.value().as<IntImmObj>()) {
      ICHECK(lanes_imm->ty == PrimType::Int(64))
          << "[PTO layout inference] tl.simdvf_lanes must be an Int64 "
             "constant, got "
          << lanes_anno.value();
      lanes = IntImmVal(lanes_imm);
    } else if (auto raw = lanes_anno.value().try_cast<int64_t>()) {
      lanes = raw.value();
    } else {
      LOG(FATAL) << "[PTO layout inference] tl.simdvf_lanes must be an Int64 "
                    "constant, got "
                 << lanes_anno.value();
    }
    ICHECK(lanes == 64 || lanes == 128 || lanes == 256)
        << "[PTO layout inference] T.SimdVF lanes must be one of {64, 128, "
           "256}, got "
        << lanes;
    pto_lane_bounds_stack.push_back(
        Range::FromMinExtent(IntImm::Int32(0), IntImm::Int32(lanes)));
    return true;
  }
};

LayoutInferenceHooks MakeAscendLayoutInferenceHooks() {
  auto state = std::make_shared<AscendLayoutInferenceState>();
  LayoutInferenceHooks hooks;
  hooks.propagate_memory_aliases = false;
  hooks.fuse_parallel_loops = [](const Stmt &stmt) {
    return ParallelLoopFuserSkipSimdVF::Fuse(stmt);
  };
  hooks.on_collect_start = [state](const tirx::Function &f,
                                   const Target &target) {
    state->l0_sf_bindings = CollectL0SFBindings(f->body);
    state->target_is_pto = TargetIsPTO(target);
    state->pto_lane_bounds_stack.clear();
  };
  hooks.validate_tile_op = [state](const TileOperator &p,
                                   AnalyzerContext *analyzer) {
    if (auto gbs = p.as<GemmBlockScaled>()) {
      ValidateL0SFGemm(gbs.value(), state->l0_sf_bindings, analyzer);
    }
  };
  hooks.is_opaque_region = [](const RegionStmtObj *op) {
    return IsVFRegion(op);
  };
  hooks.get_region_thread_scope = [](const RegionStmtObj *op) {
    return VFRegionScope(op);
  };
  hooks.enter_custom_lane_region = [state](const RegionStmtObj *op) {
    return state->PushPtoSimdVFContext(op);
  };
  hooks.exit_custom_lane_region = [state]() {
    ICHECK(!state->pto_lane_bounds_stack.empty());
    state->pto_lane_bounds_stack.pop_back();
  };
  hooks.current_custom_lane_bounds = [state]() -> Optional<Range> {
    if (state->pto_lane_bounds_stack.empty()) {
      return std::nullopt;
    }
    return state->pto_lane_bounds_stack.back();
  };
  hooks.should_capture_custom_parallel = [](const ForObj *op) {
    return !pto::UsesExplicitSIMD(op->body);
  };
  hooks.solve_custom_parallel_unit = [](const For &root,
                                        const Range &lane_bounds) {
    return pto::InferPtoParallelLayout(root, lane_bounds);
  };
  hooks.custom_parallel_layout_attr = attr::kPtoParallelLoopLayout;
  hooks.is_skip_writeback_region = [](const RegionStmtObj *op) {
    return IsSimdVFRegion(op);
  };
  hooks.should_skip_writeback_for = [](const ForObj *op) {
    return pto::UsesExplicitSIMD(op->body);
  };
  hooks.validate_result = [](const Stmt &body) {
    AscendParallelLoopLayoutValidator::Validate(body);
  };
  return hooks;
}

} // namespace

tvm::transform::Pass AscendLayoutInference() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, const IRModule &m,
                      const PassContext &ctx) {
    (void)m;
    (void)ctx;
    return RunLayoutInference(std::move(f), MakeAscendLayoutInferenceHooks());
  };
  return CreateFunctionPass(pass_func, 0, "tl.AscendLayoutInference");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.AscendLayoutInference",
                        AscendLayoutInference);
}

} // namespace ascend
} // namespace tl
} // namespace tvm
