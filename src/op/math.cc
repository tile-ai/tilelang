/*!
 * \file tl/op/math.cc
 * \brief Math operations.
 *
 */

#include <limits>
#include <string>

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>

#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {
using namespace tirx;

PrimExpr pow_of_int_op(PrimExpr args, Target) {
  const CallObj *call = args.as<CallObj>();
  ICHECK(call != nullptr);
  const ffi::Array<Expr> &arg = call->args;
  ICHECK_EQ(arg.size(), 2);
  PrimExpr base = arg[0].as_or_throw<PrimExpr>();
  PrimExpr exp = arg[1].as_or_throw<PrimExpr>();
  auto exp_val = AsConstInt(exp);
  ICHECK(exp_val.has_value()) << "pow_of_int requires a constant integer exp";
  ffi::String pow_of_int_name =
      "tl::pow_of_int<" + std::to_string(*exp_val) + ">";
  return Call(base.ty(), tirx::call_extern_op(),
              {StringImm(pow_of_int_name), base}, std::nullopt, {}, call->loc)
      .as_or_throw<PrimExpr>();
}

PrimExpr infinity_op(PrimExpr args, Target) {
  const CallObj *call = args.as<CallObj>();
  ICHECK(call != nullptr);
  PrimType dtype = args.ty();
  ICHECK_EQ(dtype.lanes(), 1);

  // NOTE(wt): Codegen for PrintConst:Inf will handle this based on dtype.
  // In TileLang, tfloat32 is lowered as float32 with a dtype tag, which is
  // handled by the kDLFloat / 32-bit branch below.
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat)) {
    if (dtype.bits() == 64 || dtype.bits() == 32 || dtype.bits() == 16) {
      return FloatImm(dtype, std::numeric_limits<double>::infinity(),
                      call->loc);
    }
  } else if (dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) {
    return FloatImm(dtype, std::numeric_limits<double>::infinity(), call->loc);
  } else if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2)) {
    // e5m2 is the only fp8 format with a representable inf; the rest keep
    // the fatal below.
    return FloatImm(dtype, std::numeric_limits<double>::infinity(), call->loc);
  }
  LOG(FATAL) << "Cannot decide infinity for type " << dtype;
  throw; // Unreachable, keeps compiler happy
}

PrimExpr round_ties_away_from_zero_op(PrimExpr args, Target) {
  const CallObj *call = args.as<CallObj>();
  ICHECK(call != nullptr);
  ICHECK_EQ(call->args.size(), 1);
  PrimType dtype = args.ty();
  if (IsIntType(dtype) || IsUIntType(dtype) || IsBoolType(dtype)) {
    return call->args[0].as_or_throw<PrimExpr>();
  }
  return Call(dtype, tirx::call_pure_extern_op(),
              {StringImm("tl::RoundTiesAwayFromZero"), call->args[0]},
              call->attrs, {}, call->loc)
      .as_or_throw<PrimExpr>();
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tl.pow_of_int")
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kPure,
                /*override=*/true)
      .set_attr<FLowerIntrinsic>("tl.hip.FLowerIntrinsic", pow_of_int_op,
                                 /*override=*/true)
      .set_attr<FLowerIntrinsic>("cuda.FLowerIntrinsic", pow_of_int_op,
                                 /*override=*/true)
      .expose();

  OpDef("tl.infinity")
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kPure,
                /*override=*/true)
      .set_attr<FLowerIntrinsic>("cuda.FLowerIntrinsic", infinity_op,
                                 /*override=*/true)
      .set_attr<FLowerIntrinsic>("tl.hip.FLowerIntrinsic", infinity_op,
                                 /*override=*/true)
      .set_attr<FLowerIntrinsic>("default.FLowerIntrinsic", infinity_op,
                                 /*override=*/true)
      .expose();

  OpDef("tl.round_ties_away_from_zero")
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kPure,
                /*override=*/true)
      .set_attr(tirx::op_attr::kVectorizable, true, /*override=*/true)
      .set_attr<FLowerIntrinsic>("cuda.FLowerIntrinsic",
                                 round_ties_away_from_zero_op,
                                 /*override=*/true)
      .set_attr<FLowerIntrinsic>("tl.hip.FLowerIntrinsic",
                                 round_ties_away_from_zero_op,
                                 /*override=*/true)
      .expose();
}

} // namespace tl
} // namespace tvm
