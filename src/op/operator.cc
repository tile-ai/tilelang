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
  Expr cur = expr;
  while (const auto *call = cur.as<CallObj>()) {
    if (call->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(call->args.size(), 3U);
      cur = call->args[0];
      continue;
    }
    if (call->op.same_as(tirx::address_of_op()) ||
        call->op.same_as(tirx::tensor_data_ptr_op()) ||
        call->op.same_as(tirx::reinterpret_op())) {
      ICHECK_EQ(call->args.size(), 1U);
      cur = call->args[0];
      continue;
    }
    if (call->op.same_as(tirx::ptr_byte_offset_op()) ||
        call->op.same_as(tirx::handle_add_byte_offset_op())) {
      ICHECK_EQ(call->args.size(), 2U);
      cur = call->args[0];
      continue;
    }
    break;
  }
  if (const auto *load = cur.as<TensorLoadObj>()) {
    const auto *var = load->source.as<VarObj>();
    ICHECK(var != nullptr);
    return ffi::GetRef<Var>(var);
  }
  if (const auto *var = cur.as<VarObj>()) {
    return ffi::GetRef<Var>(var);
  }
  LOG(FATAL)
      << "GetVarFromAccessPtr expects a tl.access_ptr or native pointer call "
         "(address_of/tensor_data_ptr/ptr_byte_offset), but got: "
      << expr;
  throw;
}

} // namespace tl
} // namespace tvm
