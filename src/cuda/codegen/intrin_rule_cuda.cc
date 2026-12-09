/*!
 * \file intrin_rule_cuda.cc
 * \brief TileLang CUDA intrinsic lowering rules on external apache/tvm-tirx.
 */
#include <tvm/codegen/intrin_rule.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/op/gpu.h>

#include <string>

#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace codegen {
namespace intrin {

using tirx::FLowerIntrinsic;
using namespace ffi;

struct CUDAMath {
  std::string operator()(const PrimType& t, std::string name) const {
    if (t.MatchesCode(DLDataTypeCode::kDLFloat)) {
      switch (t.bits()) {
        case 64:
          return name;
        case 32:
          return name + 'f';
        case 16: {
          if (name == "fabs") {
            return "__habs";
          } else if (name == "round") {
            return "hrint";
          } else {
            return "h" + name;
          }
        }
        default:
          return "";
      }
    } else if (t.MatchesCode(DLDataTypeCode::kDLBfloat) && t.bits() == 16) {
      if (name == "fabs") {
        return "__habs";
      } else if (name == "round") {
        return "hrint";
      } else {
        return "h" + name;
      }
    } else if (t.MatchesCode(DLDataTypeCode::kDLInt) || t.MatchesCode(DLDataTypeCode::kDLUInt)) {
      switch (t.bits()) {
        case 32:
          return "__" + name;
        case 64:
          return "__" + name + "ll";
        default:
          return "";
      }
    }
    return "";
  }
};

static PrimExpr DispatchCUDAPopcount(const PrimExpr& e, const Target& target) {
  (void)target;
  const auto* call = e.as<CallObj>();
  ICHECK(call != nullptr);
  ICHECK_EQ(call->args.size(), 1U);
  PrimExpr orig_arg = call->args[0].as_or_throw<PrimExpr>();
  PrimType dtype = orig_arg.ty();
  const int bits = dtype.bits();
  if ((!dtype.MatchesCode(DLDataTypeCode::kDLInt) && !dtype.MatchesCode(DLDataTypeCode::kDLUInt)) ||
      (bits != 8 && bits != 16 && bits != 32 && bits != 64)) {
    return e;
  }

  // Preserve the original bit width before widening: int8(-1) has 8 set bits.
  PrimExpr arg = prim::cast(orig_arg, PrimType::UInt(bits, dtype.lanes()));
  if (bits < 32) {
    arg = prim::cast(arg, PrimType::UInt(32, dtype.lanes()));
  }
  PrimExpr count =
      Call(PrimType::Int(32, dtype.lanes()), tirx::call_pure_extern_op(),
           {StringImm(bits == 64 ? "__popcll" : "__popc"), arg}, call->attrs)
          .as_or_throw<PrimExpr>();
  return prim::cast(count, e.ty());
}

static PrimExpr DispatchCUDAIsFinite(const PrimExpr& e, const Target& target) {
  (void)target;
  const CallObj* call = e.as<CallObj>();
  ICHECK(call != nullptr);
  ICHECK_EQ(call->args.size(), 1U);

  PrimExpr arg = call->args[0].as_or_throw<PrimExpr>();
  PrimType arg_dtype = arg.ty();
  if (arg_dtype.MatchesCode(DLDataTypeCode::kDLFloat) &&
      (arg_dtype.bits() == 32 || arg_dtype.bits() == 64)) {
    Array<Expr> new_args = {StringImm("isfinite"), arg};
    return Call(e.ty(), tirx::call_pure_extern_op(), new_args, call->attrs).as_or_throw<PrimExpr>();
  }

  return e;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("prim.popcount")
      .set_attr<FLowerIntrinsic>("cuda.FLowerIntrinsic", DispatchCUDAPopcount, /*override=*/true);

  const char* kMathOps[] = {
      "prim.rsqrt",     "prim.asin",   "prim.acos",  "prim.asinh",  "prim.acosh",
      "prim.atanh",     "prim.log1p",  "prim.atan2", "prim.hypot",  "prim.copysign",
      "prim.ldexp",     "prim.nextafter",
  };
  for (const char* op_name : kMathOps) {
    OpDef(op_name).set_attr<FLowerIntrinsic>(
        "cuda.FLowerIntrinsic", DispatchPureExtern<CUDAMath>, /*override=*/true);
  }

  OpDef("tl.isfinite")
      .set_attr<FLowerIntrinsic>("cuda.FLowerIntrinsic", DispatchCUDAIsFinite, /*override=*/true);
}

}  // namespace intrin
}  // namespace codegen
}  // namespace tvm
