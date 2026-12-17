/*!
 * \file auto_schedule.cc
 * \brief Generic entrypoint for automatic warp-specialization schedulers.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/target/target.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <map>
#include <string>
#include <utility>

#include "./auto_schedule/preprocess_ir.h"
#include "./auto_schedule/role_based_scheduler.h"
#include "./ws_analysis.h"
#include "cuda/op/builtin.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"
#include "transform/common/warp_specialize.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tirx::transform;
using namespace cuda;

namespace {

const std::map<std::string, SchedulerFn> &SchedulerRegistry() {
  static const std::map<std::string, SchedulerFn> registry = {
      {"role_based", RoleBasedSchedule},
  };
  return registry;
}

SchedulerFn FindScheduler(const ffi::String &name) {
  const auto &registry = SchedulerRegistry();
  auto it = registry.find(std::string(name));
  if (it == registry.end()) {
    std::string known;
    for (const auto &[known_name, fn] : registry) {
      known += (known.empty() ? "" : ", ") + known_name;
    }
    LOG(FATAL) << "unknown auto-warp-specialization scheduler '" << name
               << "'; available: " << known;
  }
  return it->second;
}

class AutoWarpSpecializationRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  AutoWarpSpecializationRewriter(SchedulerFn scheduler, Target target)
      : scheduler_(scheduler), target_(std::move(target)) {}

private:
  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U) {
      if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
        if (tag_imm->value == "threadIdx.x") {
          int old_threads = original_threads_;
          original_threads_ = 0;
          if (auto val = AsConstInt(op->args[1].as_or_throw<PrimExpr>())) {
            original_threads_ = static_cast<int>(*val);
          }
          auto result = StmtExprMutator::Mutate_(op, inplace_mode);
          original_threads_ = old_threads;
          return result;
        }
      }
    }

    if (!IsDeviceMainBlock(op) || original_threads_ == 0 ||
        (op->attrs.defined() && op->attrs->dict.count(kWSScheduleKey)) ||
        HasManualWarpSpecialization(op->body)) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    ffi::Optional<SeqStmt> body = PreprocessIR(op->body, target_);
    if (!body.has_value()) {
      return ffi::Unchanged();
    }
    ffi::Optional<WSSchedule> schedule = scheduler_(
        ffi::GetRef<RegionStmt>(op), body.value(), original_threads_, target_);
    if (!schedule.has_value()) {
      return ffi::Unchanged();
    }

    ffi::Map<ffi::String, ffi::Any> annotations =
        op->attrs.defined() ? op->attrs->dict
                            : ffi::Map<ffi::String, ffi::Any>();
    annotations.Set(kWSScheduleKey, schedule.value());
    return RegionStmt(op->op, op->args, op->body_params,
                      DictAttrs(std::move(annotations)),
                      std::move(body).value(), op->result_vars, op->loc);
  }

  SchedulerFn scheduler_;
  Target target_;
  int original_threads_{0};
};

tirx::Function AutoWarpSpecializationImpl(tirx::Function func,
                                          SchedulerFn scheduler) {
  auto target = func->GetAttr<Target>(tvm::attr::kTarget);
  ICHECK(target.has_value())
      << "AutoWarpSpecialization: Function has no bound target "
         "(BindTarget must run before AutoWarpSpecialization)";

  auto rewriter = ffi::make_object<AutoWarpSpecializationRewriter>(
      scheduler, target.value());
  auto new_body =
      rewriter->Mutate(func->body, func.unique() ? ffi::InplaceMode::kAllow
                                                 : ffi::InplaceMode::kDisallow);
  if (!new_body.UnchangedOrSameAs(func->body)) {
    func.CopyOnWrite()->body = std::move(new_body).ValueUnchecked();
  }
  return func;
}

} // namespace

tvm::transform::Pass AutoWarpSpecialization() {
  auto pass_func = [](tirx::Function func, IRModule, const PassContext &ctx) {
    auto scheduler_name =
        ctx->GetConfig<ffi::String>(kEnableAutoWarpSpecialization);
    if (!scheduler_name.has_value()) {
      return func;
    }
    return AutoWarpSpecializationImpl(std::move(func),
                                      FindScheduler(scheduler_name.value()));
  };
  return CreateFunctionPass(pass_func, 0, "tl.AutoWarpSpecialization");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.cuda.transform.AutoWarpSpecialization",
                        AutoWarpSpecialization);
}

} // namespace tl
} // namespace tvm
