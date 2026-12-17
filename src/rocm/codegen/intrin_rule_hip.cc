/*!
 * \file intrin_rule_hip.cc
 * \brief TileLang HIP intrinsic lowering rules on external apache/tvm-tirx.
 */
#include <tvm/codegen/intrin_rule.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/module.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/transform.h>
#include <tvm/target/target.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string>

#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace codegen {
namespace intrin {

using tirx::FLowerIntrinsic;
using namespace ffi;

template <typename T>
inline PrimExpr DispatchFastMath(const PrimExpr &e, const Target &target) {
  (void)target;
  const CallObj *call = e.as<CallObj>();
  ICHECK(call != nullptr);
  const OpObj *op = call->op.as<OpObj>();
  ICHECK(op != nullptr);
  std::string op_name = op->name;
  ICHECK_EQ(op_name.substr(0, 5), "tl.__");
  std::string name = T()(tl::ElementOf(e.ty()), op_name.substr(5));
  if (name.empty()) {
    return e;
  }
  Array<Expr> new_args = {StringImm(name)};
  for (const auto &arg : call->args) {
    new_args.push_back(arg);
  }
  return Call(e.ty(), tirx::call_pure_extern_op(), new_args, call->attrs)
      .as_or_throw<PrimExpr>();
}

struct HIPMath {
  std::string operator()(const PrimType &t, std::string name) const {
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
    } else if (t.MatchesCode(DLDataTypeCode::kDLInt) ||
               t.MatchesCode(DLDataTypeCode::kDLUInt)) {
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
  std::string operator()(const PrimType &t, std::string name) const {
    if (t.MatchesCode(DLDataTypeCode::kDLFloat) && t.bits() == 32) {
      return "__" + name + 'f';
    }
    return HIPMath::operator()(t, name);
  }
};

struct HIPFastMathTan : public HIPMath {
  std::string operator()(const PrimType &t, std::string name) const {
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
  std::string operator()(const PrimType &t, std::string name) const {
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

// Register TileLang HIP C++ intrinsic rules under "tl.hip.FLowerIntrinsic"
// rather than "rocm.FLowerIntrinsic" so they never collide with upstream
// tvm-tirx's LLVM AMDGPU rules (which lower prim.fma / gpu_warp_shuffle* to
// LLVM intrinsics that CodeGenTileLangHIP cannot emit).
constexpr const char *kHIPIntrinAttr = "tl.hip.FLowerIntrinsic";

class HIPIntrinRewriter : public tirx::StmtExprMutator {
public:
  using tirx::StmtExprMutator::Mutate;
  using tirx::StmtExprMutator::Mutate_;

  explicit HIPIntrinRewriter(Target target) : target_(std::move(target)) {
    if (Op::HasAttrMap(kHIPIntrinAttr)) {
      attr_maps_.push_back(Op::GetAttrMap<FLowerIntrinsic>(kHIPIntrinAttr));
    }
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    if (!attr_maps_.empty()) {
      if (const auto *ptr_op = op->op.as<OpObj>()) {
        Op op_ref = GetRef<Op>(ptr_op);
        Expr e = GetRef<Call>(op);
        if (auto prim_e = e.as<PrimExpr>()) {
          for (const auto &attr_map : attr_maps_) {
            FLowerIntrinsic f = attr_map.get(op_ref, nullptr);
            if (f != nullptr) {
              PrimExpr r = f(prim_e.value(), target_);
              ICHECK(r.defined())
                  << "HIP intrinsic rule must always return a valid Expr";
              if (!r.same_as(prim_e.value())) {
                return this->Mutate(r, inplace_mode).ValueOrUnchanged(r);
              }
            }
          }
        }
      }
    }
    return tirx::StmtExprMutator::Mutate_(op, inplace_mode);
  }

private:
  Target target_;
  std::vector<OpAttrMap<FLowerIntrinsic>> attr_maps_;
};

static tirx::Function ApplyHIPIntrinRules(tirx::Function f,
                                          const Target &target) {
  auto *n = f.CopyOnWrite();
  n->body = ffi::make_object<HIPIntrinRewriter>(target)
                ->Mutate(n->body, InplaceMode::kAllow)
                .as_or_throw<UnchangedOr<SeqStmt>>()
                .ValueOrUnchanged(n->body);
  return f;
}

tvm::transform::Pass LowerHIPIntrin() {
  auto pass_func = [](tirx::Function f, const IRModule &m,
                      const tvm::transform::PassContext &ctx) {
    (void)m;
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    ICHECK(target.has_value())
        << "LowerHIPIntrin: Require the target attribute";
    // Apply TileLang HIP rules first so they take precedence over
    // default.FLowerIntrinsic, then run upstream tirx::transform::LowerIntrin
    // with Target("c") (which has no target-specific FLowerIntrinsic rules) to
    // lower FloorDiv/FloorMod and default.FLowerIntrinsic/default.FLegalize
    // without invoking upstream's LLVM AMDGPU "rocm.FLowerIntrinsic" rules,
    // and re-apply TileLang HIP rules for any math ops emitted by default
    // rules (e.g., prim.sigmoid -> prim.exp).
    f = ApplyHIPIntrinRules(std::move(f), target.value());
    static const Target kNeutralTarget("c");
    tirx::Function tmp_f = WithAttr(f, tvm::attr::kTarget, kNeutralTarget);
    GlobalVar gv("main");
    IRModule tmp_mod({{gv, tmp_f}});
    tmp_mod = tirx::transform::LowerIntrin()(std::move(tmp_mod), ctx);
    tirx::Function lowered = tmp_mod->Lookup(gv).as_or_throw<tirx::Function>();
    lowered = ApplyHIPIntrinRules(std::move(lowered), target.value());
    return WithAttr(std::move(lowered), tvm::attr::kTarget, target.value());
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0, "tl.LowerHIPIntrin");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = ffi::reflection;
  refl::GlobalDef().def("tl.transform.LowerHIPIntrin", LowerHIPIntrin);

  OpDef("prim.clz")
      .set_attr<FLowerIntrinsic>(
          kHIPIntrinAttr, DispatchPureExtern<HIPMath, /*dtype_from_arg=*/true>,
          /*override=*/true);

  const char *kScalarizedMathOps[] = {
      "prim.floor",     "prim.ceil", "prim.trunc", "prim.fabs",  "prim.round",
      "prim.nearbyint", "prim.exp",  "prim.exp2",  "prim.exp10", "prim.erf",
      "prim.log",       "prim.log2", "prim.log10", "prim.cos",   "prim.cosh",
      "prim.sin",       "prim.sinh", "prim.atan",  "prim.tanh",  "prim.sqrt",
      "prim.pow",       "prim.fmod",
  };
  for (const char *op_name : kScalarizedMathOps) {
    OpDef(op_name).set_attr<FLowerIntrinsic>(
        kHIPIntrinAttr, DispatchPureExtern<HIPMath>, /*override=*/true);
  }

  OpDef("prim.tan")
      .set_attr<FLowerIntrinsic>(kHIPIntrinAttr,
                                 DispatchPureExtern<HIPFastMathTan>,
                                 /*override=*/true);

  const char *kFastMathOps[] = {
      "tl.__exp",   "tl.__exp10", "tl.__log", "tl.__log2",
      "tl.__log10", "tl.__tan",   "tl.__cos", "tl.__sin",
  };
  for (const char *op_name : kFastMathOps) {
    OpDef(op_name).set_attr<FLowerIntrinsic>(
        kHIPIntrinAttr, DispatchFastMath<HIPFastMath>, /*override=*/true);
  }

  OpDef("prim.popcount")
      .set_attr<FLowerIntrinsic>(kHIPIntrinAttr,
                                 DispatchPureExtern<HIPPopcount>,
                                 /*override=*/true);
}

} // namespace intrin
} // namespace codegen
} // namespace tvm
