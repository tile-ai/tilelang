/*!
 * \file tl/op/logical.cc
 * \brief Logical operations.
 *
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>

#include "support/check.h"

namespace tvm {
namespace tl {
using namespace tirx;

PrimExpr any_of_op(PrimExpr args, Target) {
  const CallObj *call = args.as<CallObj>();
  ICHECK(call != nullptr);
  const ffi::Array<Expr> &arg = call->args;
  ICHECK_EQ(arg.size(), 2);
  Expr buffer_address = arg[0];
  Expr elems = arg[1];
  return Call(PrimType::Bool(), tirx::call_extern_op(),
              {StringImm("tl::Any"), buffer_address, elems}, std::nullopt, {},
              call->loc)
      .as_or_throw<PrimExpr>();
}

PrimExpr all_of_op(PrimExpr args, Target) {
  const CallObj *call = args.as<CallObj>();
  ICHECK(call != nullptr);
  const ffi::Array<Expr> &arg = call->args;
  ICHECK_EQ(arg.size(), 2);
  Expr buffer_address = arg[0];
  Expr elems = arg[1];
  return Call(PrimType::Bool(), tirx::call_extern_op(),
              {StringImm("tl::All"), buffer_address, elems}, std::nullopt, {},
              call->loc)
      .as_or_throw<PrimExpr>();
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tl.any_of")
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kReadState,
                /*override=*/true)
      .set_attr<FLowerIntrinsic>("cuda.FLowerIntrinsic", any_of_op,
                                 /*override=*/true)
      .set_attr<FLowerIntrinsic>("tl.hip.FLowerIntrinsic", any_of_op,
                                 /*override=*/true)
      .expose();

  OpDef("tl.all_of")
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kReadState,
                /*override=*/true)
      .set_attr<FLowerIntrinsic>("cuda.FLowerIntrinsic", all_of_op,
                                 /*override=*/true)
      .set_attr<FLowerIntrinsic>("tl.hip.FLowerIntrinsic", all_of_op,
                                 /*override=*/true)
      .expose();
}

} // namespace tl
} // namespace tvm
