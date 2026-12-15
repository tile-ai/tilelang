/*!
 * \file intrin_rule_ascend.cc
 * \brief Ascend intrinsic rules for math functions.
 *
 * The default FloatSuffix lowering uses exact dtype matching
 * (t == PrimType::Float(32)) which fails for vectorized types.
 * AscendMath uses t.MatchesCode(DLDataTypeCode::kDLFloat) like CUDAMath to
 * support any lane count.
 *
 * Registered with "ascend.FLowerIntrinsic" for the split Ascend backend.
 */
#include <tvm/codegen/intrin_rule.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>

#include <string>

namespace tvm {
namespace codegen {
namespace intrin {

using tirx::FLowerIntrinsic;

struct AscendMath {
  std::string operator()(const PrimType &t, std::string name) const {
    if (t.MatchesCode(DLDataTypeCode::kDLFloat)) {
      switch (t.bits()) {
      case 64:
        return name;
      case 32:
        return name + 'f';
      case 16:
        return "h" + name;
      default:
        return "";
      }
    }
    return "";
  }
};

TVM_FFI_STATIC_INIT_BLOCK() {
  const char *kAscendMathOps[] = {
      "prim.sqrt",  "prim.rsqrt", "prim.exp",   "prim.exp2",  "prim.exp10",
      "prim.log",   "prim.log2",  "prim.log10", "prim.log1p", "prim.tanh",
      "prim.tan",   "prim.sin",   "prim.cos",   "prim.atan",  "prim.atan2",
      "prim.erf",   "prim.floor", "prim.ceil",  "prim.fabs",  "prim.round",
      "prim.trunc",
  };
  for (const char *op_name : kAscendMathOps) {
    OpDef(op_name).set_attr<FLowerIntrinsic>("ascend.FLowerIntrinsic",
                                             DispatchPureExtern<AscendMath>,
                                             /*override=*/true);
  }
}

} // namespace intrin
} // namespace codegen
} // namespace tvm
