/*!
 * \file intrin_rule_hip.cc
 * \brief TileLang HIP intrinsic lowering rules on external apache/tvm-tirx.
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

template <typename T, bool dtype_from_arg = false>
inline PrimExpr DispatchPureExternScalarized(const PrimExpr& e, const Target& target) {
  const CallObj* call = e.as<CallObj>();
  ICHECK(call != nullptr);
  PrimType dtype = dtype_from_arg ? call->args[0].as_or_throw<PrimExpr>().ty() : e.ty();
  if (dtype.IsScalar()) {
    return DispatchPureExtern<T, dtype_from_arg>(e, target);
  }
  const OpObj* op = call->op.as<OpObj>();
  ICHECK(op != nullptr);
  std::string op_name = op->name;
  ICHECK_GE(op_name.size(), 5U);
  std::string name = T()(tl::ElementOf(dtype), op_name.substr(5));
  if (name.empty()) {
    return e;
  }
  Array<Expr> new_args = {StringImm(name)};
  for (const auto& arg : call->args) {
    new_args.push_back(arg);
  }
  return Call(e.ty(), tirx::call_pure_extern_op(), new_args, call->attrs).as_or_throw<PrimExpr>();
}

template <typename T>
inline PrimExpr DispatchFastMath(const PrimExpr& e, const Target& target) {
  (void)target;
  const CallObj* call = e.as<CallObj>();
  ICHECK(call != nullptr);
  const OpObj* op = call->op.as<OpObj>();
  ICHECK(op != nullptr);
  std::string op_name = op->name;
  ICHECK_EQ(op_name.substr(0, 5), "tl.__");
  std::string name = T()(tl::ElementOf(e.ty()), op_name.substr(5));
  if (name.empty()) {
    return e;
  }
  Array<Expr> new_args = {StringImm(name)};
  for (const auto& arg : call->args) {
    new_args.push_back(arg);
  }
  return Call(e.ty(), tirx::call_pure_extern_op(), new_args, call->attrs).as_or_throw<PrimExpr>();
}

struct HIPMath {
  std::string operator()(const PrimType& t, std::string name) const {
    if (t.MatchesCode(DLDataTypeCode::kDLFloat)) {
      // Match TIR's ties-to-even constant folding, not C99 round's ties-away.
      if (name == "round" && (t.bits() == 32 || t.bits() == 64)) {
        name = "nearbyint";
      }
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

struct HIPFastMath : public HIPMath {
  std::string operator()(const PrimType& t, std::string name) const {
    if (t.MatchesCode(DLDataTypeCode::kDLFloat) && t.bits() == 32) {
      return "__" + name + 'f';
    }
    return HIPMath::operator()(t, name);
  }
};

struct HIPFastMathTan : public HIPMath {
  std::string operator()(const PrimType& t, std::string name) const {
    if (t.MatchesCode(DLDataTypeCode::kDLFloat)) {
      switch (t.bits()) {
        case 64:
          return name;
        case 32:
          return name + 'f';
        case 16:
          return std::string("h") + name;
        default:
          return "";
      }
    }
    return "";
  }
};

struct HIPPopcount {
  std::string operator()(const PrimType& t, std::string name) const {
    (void)name;
    if (t.MatchesCode(DLDataTypeCode::kDLUInt)) {
      switch (t.bits()) {
        case 32:
          return "__popc";
        case 64:
          return "__popcll";
        default:
          return "";
      }
    }
    return "";
  }
};

struct HIPWarpIntrinsic {
  Op operator()(const PrimType& t, const Op& orig_op) const {
    (void)t;
    if (orig_op.same_as(tirx::gpu_warp_shuffle_op())) {
      return Op::Get("tirx.hip.__shfl_sync");
    } else if (orig_op.same_as(tirx::gpu_warp_shuffle_up_op())) {
      return Op::Get("tirx.hip.__shfl_up_sync");
    } else {
      ICHECK(orig_op.same_as(tirx::gpu_warp_shuffle_down_op()));
      return Op::Get("tirx.hip.__shfl_down_sync");
    }
  }
};

static PrimExpr DispatchHIPWarpActiveMask(const PrimExpr& e, const Target& target) {
  (void)target;
  const CallObj* call = e.as<CallObj>();
  ICHECK(call != nullptr);
  return Call(e.ty(), Op::Get("tirx.hip.__activemask"), {}).as_or_throw<PrimExpr>();
}

template <typename T>
static PrimExpr DispatchHIPShuffle(const PrimExpr& e, const Target& target) {
  (void)target;
  const CallObj* call = e.as<CallObj>();
  ICHECK(call != nullptr);
  ICHECK_EQ(call->args.size(), 5U);  // mask, value, warp_id, width, warp_size
  Array<Expr> hip_args{call->args[0], call->args[1], call->args[2], call->args[3]};
  return Call(e.ty(), T()(e.ty(), call->op.as_or_throw<Op>()), hip_args).as_or_throw<PrimExpr>();
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("prim.clz")
      .set_attr<FLowerIntrinsic>("hip.FLowerIntrinsic",
                                 DispatchPureExtern<HIPMath, /*dtype_from_arg=*/true>,
                                 /*override=*/true);

  const char* kScalarizedMathOps[] = {
      "prim.floor", "prim.ceil",  "prim.trunc", "prim.fabs", "prim.round", "prim.nearbyint",
      "prim.exp",   "prim.exp2",  "prim.exp10", "prim.erf",  "prim.log",   "prim.log2",
      "prim.log10", "prim.cos",   "prim.cosh",  "prim.sin",  "prim.sinh",  "prim.atan",
      "prim.tanh",  "prim.sqrt",  "prim.pow",   "prim.fmod",
  };
  for (const char* op_name : kScalarizedMathOps) {
    OpDef(op_name).set_attr<FLowerIntrinsic>(
        "hip.FLowerIntrinsic", DispatchPureExternScalarized<HIPMath>, /*override=*/true);
  }

  OpDef("prim.tan")
      .set_attr<FLowerIntrinsic>("hip.FLowerIntrinsic",
                                 DispatchPureExternScalarized<HIPFastMathTan>, /*override=*/true);

  const char* kFastMathOps[] = {
      "tl.__exp", "tl.__exp10", "tl.__log", "tl.__log2",
      "tl.__log10", "tl.__tan", "tl.__cos", "tl.__sin",
  };
  for (const char* op_name : kFastMathOps) {
    OpDef(op_name).set_attr<FLowerIntrinsic>(
        "hip.FLowerIntrinsic", DispatchFastMath<HIPFastMath>, /*override=*/true);
  }

  OpDef("prim.popcount")
      .set_attr<FLowerIntrinsic>("hip.FLowerIntrinsic", DispatchPureExtern<HIPPopcount>,
                                 /*override=*/true);

  OpDef("tirx.gpu_warp_shuffle")
      .set_attr<FLowerIntrinsic>("hip.FLowerIntrinsic", DispatchHIPShuffle<HIPWarpIntrinsic>,
                                 /*override=*/true);
  OpDef("tirx.gpu_warp_shuffle_up")
      .set_attr<FLowerIntrinsic>("hip.FLowerIntrinsic", DispatchHIPShuffle<HIPWarpIntrinsic>,
                                 /*override=*/true);
  OpDef("tirx.gpu_warp_shuffle_down")
      .set_attr<FLowerIntrinsic>("hip.FLowerIntrinsic", DispatchHIPShuffle<HIPWarpIntrinsic>,
                                 /*override=*/true);
  OpDef("tirx.gpu_warp_activemask")
      .set_attr<FLowerIntrinsic>("hip.FLowerIntrinsic", DispatchHIPWarpActiveMask,
                                 /*override=*/true);

  OpDef("tirx.hip.__shfl_sync")
      .set_attr(tirx::op_attr::kGlobalSymbol, ffi::String("__shfl_sync"), /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque, /*override=*/true)
      .set_attr<bool>("hip.need_warp_shuffle", true, /*override=*/true);

  OpDef("tirx.hip.__shfl_up_sync")
      .set_attr(tirx::op_attr::kGlobalSymbol, ffi::String("__shfl_up_sync"), /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque, /*override=*/true)
      .set_attr<bool>("hip.need_warp_shuffle", true, /*override=*/true);

  OpDef("tirx.hip.__shfl_down_sync")
      .set_attr(tirx::op_attr::kGlobalSymbol, ffi::String("__shfl_down_sync"), /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque, /*override=*/true)
      .set_attr<bool>("hip.need_warp_shuffle", true, /*override=*/true);

  OpDef("tirx.hip.__activemask")
      .set_attr(tirx::op_attr::kGlobalSymbol, ffi::String("__activemask"), /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kPure, /*override=*/true)
      .set_attr<bool>("hip.need_warp_shuffle", true, /*override=*/true);
}

}  // namespace intrin
}  // namespace codegen
}  // namespace tvm
