/*!
 * \file lower_access_ptr.cc
 * \brief Lower TileLang mid-end `tl.access_ptr` descriptors to native TIRx
 *        pointer ops (`tirx.address_of`, `tirx.ptr_byte_offset`,
 *        `tirx.tensor_data_ptr`).
 */

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>

#include "../op/builtin.h"
#include "common/access_ptr_utils.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

PrimExpr BaseIndexForOffset(const PrimExpr &index) {
  if (const auto *ramp = index.as<prim::RampObj>()) {
    return ramp->base;
  }
  if (const auto *broadcast = index.as<prim::BroadcastObj>()) {
    return broadcast->value;
  }
  return index;
}

TensorLoad ScalarBaseLoad(const TensorLoad &load) {
  Array<PrimExpr> scalar_indices;
  scalar_indices.reserve(load->indices.size());
  bool changed = false;
  for (const PrimExpr &idx : load->indices) {
    PrimExpr base = BaseIndexForOffset(idx);
    changed = changed || !base.same_as(idx);
    scalar_indices.push_back(std::move(base));
  }
  if (!changed) {
    return load;
  }
  return TensorLoad(load->source, std::move(scalar_indices), load->loc);
}

PrimExpr LinearOffsetFromLoad(const TensorLoad &load) {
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
  ICHECK_EQ(offsets.size(), 1U)
      << "tl.access_ptr expects a single linear element offset";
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
  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (!op->op.same_as(tl::access_ptr())) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    ICHECK_EQ(op->args.size(), 3U)
        << "tl.access_ptr expects 3 args: (base, extent, rw_mask)";

    // Form 1: tl.access_ptr(TensorLoad(tensor, indices), extent, rw_mask)
    if (op->args[0].as<TensorLoadObj>() != nullptr) {
      auto visit_expr = [this, inplace_mode](const PrimExpr &expr) -> PrimExpr {
        return this->Mutate(expr, inplace_mode).ValueOrUnchanged(expr);
      };
      TensorLoad base_load =
          ScalarBaseLoad(detail::VisitAccessPtrBase(op->args[0], visit_expr));
      TensorVar tensor = base_load->source.as_or_throw<TensorVar>();
      ICHECK(tensor.defined());

      Type data_ptr_ty = tensor.ty()->DataPtrType();
      Type ret_ty = op->ty.as<PtrTypeObj>() != nullptr ? op->ty : data_ptr_ty;
      if (ffi::StructuralEqual()(ret_ty, data_ptr_ty)) {
        return Call(std::move(data_ptr_ty), tirx::address_of_op(),
                    {std::move(base_load)}, std::nullopt, {}, op->loc);
      }

      PrimExpr elem_off = LinearOffsetFromLoad(base_load);
      PrimExpr byte_off = ElemOffsetToByteOffset(elem_off, tensor.dtype());
      return MakePtrByteOffset(ret_ty, tensor.data(), std::move(byte_off),
                               op->loc);
    }

    // Form 2: tl.access_ptr(native_ptr_expr, extent, rw_mask)
    Expr base = this->Mutate(op->args[0], inplace_mode)
                    .ValueOrUnchanged(op->args[0]);
    Type ret_ty = op->ty.as<PtrTypeObj>() != nullptr ? op->ty : base->ty;
    return MakePtrByteOffset(ret_ty, std::move(base), IntImm::Int64(0),
                             op->loc);
  }
};

} // namespace

namespace transform {

tvm::transform::Pass LowerAccessPtr() {
  auto pass_func = [](tirx::Function f, IRModule m,
                      tvm::transform::PassContext ctx) {
    (void)m;
    (void)ctx;
    return AccessPtrLowerer::Apply(std::move(f));
  };
  return tvm::tirx::transform::CreateFunctionPass(pass_func, 0,
                                                  "tl.LowerAccessPtr");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LowerAccessPtr", LowerAccessPtr);
}

} // namespace transform

} // namespace tl
} // namespace tvm
