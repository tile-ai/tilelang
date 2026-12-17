/*!
 * \file annotate_device_bound_tma_copies.cc
 * \brief Mark copies whose TensorMap base pointer is defined in the body.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_set>
#include <utility>

#include "cuda/op/builtin.h"
#include "op/copy.h"
#include "op/operator.h"
#include "op/utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

class BodyBoundHandleCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static VarSet Collect(const Stmt &stmt) {
    auto collector = ffi::make_object<BodyBoundHandleCollector>();
    collector->Visit(stmt);
    return std::move(collector->vars_);
  }

private:
  bool IsDerivedFromBodyBound(const Expr &expr) const {
    if (auto var = expr.as<Var>()) {
      return vars_.count(var.value()) > 0;
    }
    if (const auto *call = expr.as<CallObj>()) {
      if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
           call->op.same_as(tirx::decl_tensor_op()) ||
           call->op.same_as(tirx::reinterpret_op()) ||
           call->op.same_as(tirx::ptr_byte_offset_op()) ||
           call->op.same_as(tirx::handle_add_byte_offset_op())) &&
          !call->args.empty()) {
        return IsDerivedFromBodyBound(call->args[0]);
      }
      // Pointer arithmetic / loads / device calls producing a handle are
      // device-bound.
      return true;
    }
    return true;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::decl_tensor_op()) && !call->args.empty()) {
        if (IsDerivedFromBodyBound(call->args[0])) {
          vars_.insert(op->var);
        }
        return StmtExprVisitor::Visit_(op);
      }
    }
    if (IsHandleType(op->var->ty) ||
        op->var->ty.as<TensorTypeObj>() != nullptr) {
      vars_.insert(op->var);
    }
    return StmtExprVisitor::Visit_(op);
  }

  VarSet vars_;
};

class DeviceBoundTmaCopyAnnotator : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit DeviceBoundTmaCopyAnnotator(const VarSet &body_bound_handles)
      : body_bound_handles_(body_bound_handles) {}

  static tirx::Function Rewrite(tirx::Function f) {
    VarSet body_bound_handles = BodyBoundHandleCollector::Collect(f->body);
    if (body_bound_handles.empty()) {
      return f;
    }
    auto annotator =
        ffi::make_object<DeviceBoundTmaCopyAnnotator>(body_bound_handles);
    auto new_body = annotator->Mutate(
        f->body, f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
    if (!new_body.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(new_body).ValueUnchecked();
    }
    return f;
  }

private:
  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    Expr expr = std::move(mutated).ValueOrUnchanged(GetRef<Expr>(op));
    Call call = expr.as_or_throw<Call>();

    static const Op &copy_op = Op::Get("tl.tileop.copy");
    static const Op &async_copy_op = Op::Get("tl.tileop.async_copy");
    static const Op &tma_copy_op = Op::Get("tl.tileop.tma_copy");
    if (!call->op.same_as(copy_op) && !call->op.same_as(async_copy_op) &&
        !call->op.same_as(tma_copy_op)) {
      return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                          : UnchangedOr<Expr>(std::move(expr));
    }

    TileOperator tile_op = ParseOperator(call);
    const auto *copy = tile_op.as<CopyNode>();
    ICHECK(copy != nullptr);
    bool device_bound_global_base =
        (IsGlobalBuffer(copy->src) && body_bound_handles_.count(copy->src)) ||
        (IsGlobalBuffer(copy->dst) && body_bound_handles_.count(copy->dst));
    Map<String, Any> annotations = GetCallAnnotations(call.get());
    if (!device_bound_global_base ||
        annotations.count(attr::kTmaDescriptorBaseIsDeviceBound)) {
      return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                          : UnchangedOr<Expr>(std::move(expr));
    }

    annotations.Set(attr::kTmaDescriptorBaseIsDeviceBound, IntImm::Int32(1));
    return Call(call->ty, call->op, call->args, MakeCallAttrs(annotations),
                call->ty_args, call->loc);
  }

  const VarSet &body_bound_handles_;
};

} // namespace

tvm::transform::Pass AnnotateDeviceBoundTmaCopies() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return DeviceBoundTmaCopyAnnotator::Rewrite(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.AnnotateDeviceBoundTmaCopies");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.AnnotateDeviceBoundTmaCopies",
                        AnnotateDeviceBoundTmaCopies);
}

} // namespace tl
} // namespace tvm
