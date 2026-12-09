/*!
 * \file annotate_device_regions.cc
 * \brief Annotate device-side regions with their target for host/device splitting.
 */
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/function.h>
#include <tvm/ir/op.h>
#include <tvm/ir/transform.h>
#include <tvm/target/target.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>

#include "common/attr.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

const Op& DeviceScopeOp() {
  static const Op op = Op::Get("tirx.device_scope");
  return op;
}

class DeviceRegionAnnotater : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit DeviceRegionAnnotater(Target device_target)
      : device_target_(std::move(device_target)) {}

  ffi::UnchangedOr<ffi::Any> Mutate(ffi::AnyView input, ffi::InplaceMode inplace_mode) override {
    if (input.as<ExprObj>()) return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj* op, ffi::InplaceMode inplace_mode) final {
    const Op& device_scope = DeviceScopeOp();
    if (op->op.same_as(device_scope)) {
      if (op->attrs->dict.count(tvm::attr::kTarget.name)) {
        // If a target attribute already exists, use it as-is.
        return ffi::Unchanged();
      }
      auto attrs = op->attrs->dict;
      attrs.Set(tvm::attr::kTarget.name, device_target_);
      return RegionStmt(op->op, op->args, op->body_params, DictAttrs(attrs), op->body,
                        op->result_vars, op->loc);
    }
    if (op->op.same_as(tirx::launch_thread_op()) || op->op.same_as(tirx::device_entry_op()) ||
        op->op.same_as(tl::region_op::pipeline_exec_scope()) ||
        op->op.same_as(tl::region_op::grid_launch())) {
      // These regions are only allowed in device-side code, so wrap them in a
      // tirx.device_scope annotated with the function's default device target.
      return RegionStmt(device_scope, {}, {},
                        DictAttrs({{tvm::attr::kTarget.name, device_target_}}),
                        SeqStmt(ffi::GetRef<Stmt>(op)), {}, op->loc);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

 private:
  Target device_target_;
};

}  // namespace

tvm::transform::Pass AnnotateDeviceRegions() {
  using namespace tirx::transform;
  auto pass_func = [](Function func, IRModule mod, PassContext ctx) -> Function {
    (void)mod;
    (void)ctx;
    auto opt_target = func->GetAttr(tvm::attr::kTarget);
    ICHECK(opt_target.has_value()) << "AnnotateDeviceRegions: Require the target attribute";
    Target target = opt_target.value();
    Target device_target = target.WithoutHost();

    if (target->GetHost().has_value()) {
      if (device_target->kind->name == "c") {
        // Annotate the entire function body with the C device target.
        SeqStmt func_body = func->body;
        func.CopyOnWrite()->body = SeqStmt(
            RegionStmt(DeviceScopeOp(), {}, {},
                       DictAttrs({{tvm::attr::kTarget.name, device_target}}), func_body));
      }

      auto mutator = ffi::make_object<DeviceRegionAnnotater>(device_target);
      auto body_result = mutator->Mutate(
          func->body, func.unique() ? ffi::InplaceMode::kAllow : ffi::InplaceMode::kDisallow);
      if (!body_result.UnchangedOrSameAs(func->body)) {
        func.CopyOnWrite()->body = std::move(body_result).ValueUnchecked();
      }
    }
    return func;
  };

  return CreateFunctionPass(pass_func, 0, "tl.AnnotateDeviceRegions");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.AnnotateDeviceRegions", AnnotateDeviceRegions);
}

}  // namespace tl
}  // namespace tvm
