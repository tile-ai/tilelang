/*!
 * \file lower_access_ptr.cc
 * \brief Lower TileLang frontend `tl.access_ptr` to `tl.tvm_access_ptr`.
 */

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>

#include "../op/builtin.h"
#include "common/access_ptr_utils.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

PrimExpr BaseIndexForOffset(const PrimExpr& index) {
  if (const auto* ramp = index.as<prim::RampObj>()) {
    return ramp->base;
  }
  if (const auto* broadcast = index.as<prim::BroadcastObj>()) {
    return broadcast->value;
  }
  return index;
}

PrimExpr LinearOffsetFromLoad(const TensorLoad& load) {
  TensorVar tensor = load->source.as_or_throw<TensorVar>();
  ICHECK(tensor.defined());
  const TensorType tensor_ty = tensor.ty();
  const size_t ndim = tensor_ty->shape.size();
  ICHECK_EQ(load->indices.size(), ndim)
      << "tl.access_ptr expects a TensorLoad with indices matching tensor ndim";

  Array<PrimExpr> base_indices;
  base_indices.reserve(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    base_indices.push_back(BaseIndexForOffset(load->indices[i]));
  }

  Array<PrimExpr> offsets = tensor_ty->ElemOffset(std::move(base_indices));
  ICHECK_EQ(offsets.size(), 1U) << "tl.access_ptr expects a single linear element offset";
  return offsets[0];
}

class AccessPtrLowerer : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Apply(tirx::Function f) {
    if (!f.defined() || !f->body.defined()) {
      return f;
    }
    auto lowerer = ffi::make_object<AccessPtrLowerer>();
    auto body_res = lowerer->Mutate(f->body, ffi::InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return f;
  }

 private:
  ffi::UnchangedOr<Expr> Mutate_(const CallObj* op, ffi::InplaceMode inplace_mode) final {
    if (!op->op.same_as(tl::access_ptr())) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    ICHECK_EQ(op->args.size(), 3U)
        << "tl.access_ptr expects 3 args: (TensorLoad, extent, rw_mask)";

    auto visit_expr = [this, inplace_mode](const PrimExpr& expr) -> PrimExpr {
      return this->Mutate(expr, inplace_mode).ValueOrUnchanged(expr);
    };
    TensorLoad base_load = detail::VisitAccessPtrBase(op->args[0], visit_expr);
    TensorVar tensor = base_load->source.as_or_throw<TensorVar>();
    ICHECK(tensor.defined());

    PrimExpr orig_extent = op->args[1].as_or_throw<PrimExpr>();
    PrimExpr orig_rw_mask = op->args[2].as_or_throw<PrimExpr>();
    PrimExpr extent = Mutate(orig_extent, inplace_mode).ValueOrUnchanged(orig_extent);
    PrimExpr rw_mask = Mutate(orig_rw_mask, inplace_mode).ValueOrUnchanged(orig_rw_mask);

    PrimExpr ptype = tl::TypeAnnotation(tensor.dtype(), op->loc);
    Expr data = tensor.data();
    PrimExpr offset = LinearOffsetFromLoad(base_load);

    Array<Expr> args{std::move(ptype), std::move(data), std::move(offset), std::move(extent),
                     std::move(rw_mask)};
    return Call(tensor.ty()->DataPtrType(), tl::tvm_access_ptr(), std::move(args), std::nullopt,
                {}, op->loc);
  }
};

}  // namespace

namespace transform {

tvm::transform::Pass LowerAccessPtr() {
  auto pass_func = [](tirx::Function f, IRModule m, tvm::transform::PassContext ctx) {
    (void)m;
    (void)ctx;
    return AccessPtrLowerer::Apply(std::move(f));
  };
  return tvm::tirx::transform::CreateFunctionPass(pass_func, 0, "tl.LowerAccessPtr");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LowerAccessPtr", LowerAccessPtr);
}

}  // namespace transform

}  // namespace tl
}  // namespace tvm
