/*!
 * \file tl/op/operator.cc
 *
 * Define operators used in tile library.
 */

#include "operator.h"

#include <tvm/runtime/logging.h>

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

} // namespace tl
} // namespace tvm
