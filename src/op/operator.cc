/*!
 * \file tl/op/operator.cc
 *
 * Define operators used in tile library.
 */

#include "operator.h"

#include <tvm/runtime/logging.h>
#include <tvm/tirx/op/memory.h>

#include "builtin.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;

TileOperator ParseOperator(const Call &call,
                           const BlockAnnotations &block_annotations) {
  if (!Op::HasAttrMap("TLOpBuilder")) {
    return TileOperator();
  }
  auto op_map = Op::GetAttrMap<OpBuilderFunc>("TLOpBuilder");
  auto opt_op = call->op.as<Op>();
  if (!opt_op.has_value()) {
    return TileOperator();
  }
  Op op = opt_op.value();
  if (op_map.count(op)) {
    auto tile_op = op_map[op](call->args, GetCallAnnotations(call.get()));
    ICHECK(tile_op.defined());
    if (Op::HasAttrMap(kTLOpBlockAnnotationHandler)) {
      auto block_annotation_handler_map =
          Op::GetAttrMap<OpBlockAnnotationHandlerFunc>(
              kTLOpBlockAnnotationHandler);
      if (block_annotation_handler_map.count(op)) {
        tile_op = block_annotation_handler_map[op](tile_op, block_annotations);
        ICHECK(tile_op.defined());
      }
    }
    return tile_op;
  }
  return TileOperator();
}

TileOperator ParseOperator(const Stmt &stmt,
                           const BlockAnnotations &block_annotations) {
  if (const auto *eval = stmt.as<EvaluateObj>()) {
    if (const auto *call = eval->value.as<CallObj>()) {
      return ParseOperator(ffi::GetRef<Call>(call), block_annotations);
    }
  }
  return TileOperator();
}

Var GetVarFromAccessPtr(const Expr &expr) {
  const auto *call = expr.as<CallObj>();
  ICHECK(call != nullptr) << "GetVarFromAccessPtr expects a Call, got: "
                          << expr;
  if (call->op.same_as(tl::tvm_access_ptr())) {
    ICHECK_GE(call->args.size(), 2U);
    if (const auto *var = call->args[1].as<VarObj>()) {
      return ffi::GetRef<Var>(var);
    }
    if (const auto *ptr_call = call->args[1].as<CallObj>();
        ptr_call && ptr_call->op.same_as(tirx::tensor_data_ptr_op()) &&
        ptr_call->args.size() == 1U) {
      const auto *var = ptr_call->args[0].as<VarObj>();
      ICHECK(var != nullptr);
      return ffi::GetRef<Var>(var);
    }
    LOG(FATAL) << "tl.tvm_access_ptr args[1] must be a Var or "
                  "tirx.tensor_data_ptr(Var), got: "
               << call->args[1];
  }
  if (call->op.same_as(tl::access_ptr())) {
    ICHECK_EQ(call->args.size(), 3U);
    const auto *load = call->args[0].as<TensorLoadObj>();
    ICHECK(load != nullptr);
    const auto *var = load->source.as<VarObj>();
    ICHECK(var != nullptr);
    return ffi::GetRef<Var>(var);
  }
  if (call->op.same_as(tirx::tensor_data_ptr_op())) {
    ICHECK_EQ(call->args.size(), 1U);
    const auto *var = call->args[0].as<VarObj>();
    ICHECK(var != nullptr);
    return ffi::GetRef<Var>(var);
  }
  LOG(FATAL)
      << "GetVarFromAccessPtr expects a tl.tvm_access_ptr, tl.access_ptr, or "
         "tirx.tensor_data_ptr call, but got: "
      << ffi::GetRef<Call>(call);
  throw;
}

} // namespace tl
} // namespace tvm
