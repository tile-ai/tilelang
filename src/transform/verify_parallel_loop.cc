/*!
 * \file verify_parallel_loop.cc
 * \brief Verify that parallel loops do not exhibit data races on shared/global
 *        buffers.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/location.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/reducer.h"
#include "../op/utils.h"
#include "common/constr_visitor.h"
#include "span_utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"

namespace tvm::tl {

using namespace tirx;
using namespace ffi;

namespace {

using tvm::tl::ConstrSet;
using tvm::tl::ConstrVisitor;

struct ParallelLoopVerifier : public ConstrVisitor {
  using ConstrVisitor::Visit;
  using ConstrVisitor::Visit_;

  /*! \brief One suspected data race, reported together at the end. */
  struct RaceReport {
    TensorVar buffer;
    Array<PrimExpr> indices;
    Array<Var> failed_vars;
    String model;
    Location loc;
    // Location of the innermost enclosing parallel loop; fallback location when
    // the store itself carries no location.
    Location loop_loc;
  };

  std::vector<Var> parallel_loop_vars_;
  std::vector<Location> parallel_loop_locs_;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> reducers;
  std::vector<RaceReport> reports_;

  Optional<VisitInterrupt> Visit_(const ForObj *op) override {
    if (op->kind == ForKind::kParallel) {
      parallel_loop_vars_.push_back(op->var);
      parallel_loop_locs_.push_back(op->loc);
      auto intr = ConstrVisitor::Visit_(op);
      parallel_loop_vars_.pop_back();
      parallel_loop_locs_.pop_back();
      return intr;
    }
    return ConstrVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) override {
    auto tv_opt = op->dest.as<TensorVar>();
    if (!tv_opt.has_value()) {
      return StmtExprVisitor::Visit_(op);
    }
    const TensorVar &buffer = tv_opt.value();
    if (reducers.count(buffer) || IsLocalBuffer(buffer, /*allow_var=*/true)) {
      return StmtExprVisitor::Visit_(op);
    }
    if (parallel_loop_vars_.empty()) {
      return StmtExprVisitor::Visit_(op);
    }

    ConstrSet cset{constr_stack_};
    // Model a second logical iteration. Renaming starts at the outermost
    // parallel loop variable: binds before it are outside all parallelism and
    // stay shared, while the loop variables and anything inside the region are
    // private per iteration. Merge, so a shared bind is not populated twice.
    Map<Var, PrimExpr> subs;
    cset = cset.Merge(
        cset.RenameFrom("<OTHER>", subs, parallel_loop_vars_.front()));
    for (const auto &idx : op->indices) {
      cset.AddConstr(idx == SubstituteMap(idx, subs));
    }
    AnalyzerContext analyzer;
    cset.Populate(analyzer);

    Array<Var> parallel_var_pairs;
    PrimExpr same_iteration = IntImm::Bool(true);
    for (const auto &var : parallel_loop_vars_) {
      auto it = subs.find(var);
      if (it != subs.end()) {
        same_iteration =
            prim::And(same_iteration,
                      prim::EQ(var.as_or_throw<PrimExpr>(), (*it).second));
        parallel_var_pairs.push_back(var);
      }
    }
    PrimExpr same_value = op->value == SubstituteMap(op->value, subs);
    PrimExpr race_free = prim::Or(same_iteration, same_value);
    if (analyzer.CanProve(race_free)) {
      return StmtExprVisitor::Visit_(op);
    }

    Array<Var> failed_vars;
    for (const auto &var : parallel_var_pairs) {
      if (!analyzer.CanProve(
              prim::EQ(var.as_or_throw<PrimExpr>(), subs.at(var)))) {
        failed_vars.push_back(var);
      }
    }
    if (!failed_vars.empty()) {
      reports_.push_back(
          {buffer, op->indices, failed_vars,
           analyzer.Sync()->z3_prover.GetModel(race_free), op->loc,
           parallel_loop_locs_.empty() ? UnknownLoc()
                                       : parallel_loop_locs_.back()});
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) override {
    if (auto anno = op->attrs->dict.Get(attr::kReducerInfo)) {
      if (auto map = anno.value().as<Map<Var, Map<String, String>>>()) {
        for (const auto &[var, info] : map.value()) {
          (void)info;
          reducers.insert(var);
        }
      } else {
        ICHECK(false) << "reducer_replication map is not defined";
      }
    }
    return ConstrVisitor::Visit_(op);
  }

  /*! \brief Emit all collected races as one aggregated warning. */
  void EmitReport() const {
    if (reports_.empty()) {
      return;
    }
    std::ostringstream os;
    os << "Data race detected: " << reports_.size() << " potential race(s)\n";
    for (size_t k = 0; k < reports_.size(); ++k) {
      const RaceReport &report = reports_[k];
      os << "  [" << k + 1 << "] `" << report.buffer << report.indices
         << "` is written by multiple threads in loop " << report.failed_vars
         << SpanHintSuffix({report.loc, report.loop_loc}) << "\n"
         << "  Example:\n"
         << report.model;
      if (report.model.empty()) {
        os << "\n";
      }
    }
    os << "If you believe this is a false positive, disable the check by "
          "setting `PassKey.TL_DISABLE_DATA_RACE_CHECK` in the pass config, "
          "or by unsetting the `TILELANG_ENABLE_DATA_RACE_CHECK` environment "
          "variable (the check is disabled by default).";
    LOG(WARNING) << os.str();
  }
};

using namespace tirx::transform;

tvm::transform::Pass VerifyParallelLoop() {
  auto pass_func = [=](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    auto verifier = ffi::make_object<ParallelLoopVerifier>();
    verifier->Visit(f->body);
    verifier->EmitReport();
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.VerifyParallelLoop");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.VerifyParallelLoop", VerifyParallelLoop);
}

} // namespace

} // namespace tvm::tl
