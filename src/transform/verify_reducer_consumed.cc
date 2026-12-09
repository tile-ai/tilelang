/*!
 * \file verify_reducer_consumed.cc
 * \brief Assert that no reducer v2 construct survives past materialization.
 *
 * Runs after LowerTileOp. If any `local.reducer` allocation, first-class
 * reducer op, unconsumed multiplicity marker, or reducer_info_v2 annotation
 * is still present, some pass failed to consume it — that must be a compile
 * error, never silently-wrong generated code.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "../op/reducer.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

class ReducerConsumedChecker : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (auto tv = op->var.as<TensorVar>()) {
      ICHECK(!IsReducerV2Buffer(tv.value()))
          << "internal error: reducer `" << tv.value()
          << "` (scope local.reducer) survived past "
             "ReducerPlanAndMaterialize; it was never materialized.";
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    ICHECK(op->op->name != attr::kParallelMultiplicity &&
           !op->attrs->dict.count(attr::kParallelMultiplicity))
        << "internal error: unconsumed tl.parallel_multiplicity marker "
           "survived past PartitionLoop; the marked statement's execution "
           "count is undefined.";

    ICHECK(!op->attrs->dict.count(attr::kReducerInfoV2))
        << "internal error: reducer_info_v2 annotation survived past "
           "ReducerPlanAndMaterialize.";

    // The inferred PartialFragment entries are keyed by local.reducer
    // buffers and must be consumed (and erased) by the materializer:
    // downstream layout consumers know only value-replication semantics.
    if (auto layout_anno = op->attrs->dict.Get(tl::attr::kLayoutMap)) {
      if (auto as_map = layout_anno.value().as<Map<TensorVar, Layout>>()) {
        for (const auto &[buffer, layout] : as_map.value()) {
          (void)layout;
          ICHECK(!IsReducerV2Buffer(buffer))
              << "internal error: the partial layout of reducer `" << buffer
              << "` survived past ReducerPlanAndMaterialize in a block's "
                 "layout_map annotation.";
        }
      } else if (auto as_var_map = layout_anno.value().as<Map<Var, Layout>>()) {
        for (const auto &[var, layout] : as_var_map.value()) {
          (void)layout;
          if (auto tv = var.as<TensorVar>()) {
            ICHECK(!IsReducerV2Buffer(tv.value()))
                << "internal error: the partial layout of reducer `"
                << tv.value()
                << "` survived past ReducerPlanAndMaterialize in a block's "
                   "layout_map annotation.";
          }
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    ICHECK(!op->op.same_as(ReducerInitOp::Get()) &&
           !op->op.same_as(reducer_update()) &&
           !op->op.same_as(FinalizeReducerV2Op::Get()))
        << "internal error: first-class reducer op `" << op->op
        << "` survived past ReducerPlanAndMaterialize.";
    return StmtExprVisitor::Visit_(op);
  }
};

void CheckFunc(const tirx::Function &f) {
  auto checker = ffi::make_object<ReducerConsumedChecker>();
  checker->Visit(f->body);
}

}  // namespace

using namespace tirx::transform;

tvm::transform::Pass VerifyReducerConsumed() {
  auto pass_func = [=](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    CheckFunc(f);
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.VerifyReducerConsumed");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.VerifyReducerConsumed",
                        VerifyReducerConsumed);
}

}  // namespace tl
}  // namespace tvm
