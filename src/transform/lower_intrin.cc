/*!
 * \file lower_intrin.cc
 * \brief Lower intrinsic calls and ops to device-specific IR when possible.
 */
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/function.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/pattern_match.h>
#include <tvm/runtime/logging.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>

#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

class IntrinInjecter : public StmtExprMutatorWithConstraintContext {
 public:
  using StmtExprMutatorWithConstraintContext::Mutate;
  using StmtExprMutatorWithConstraintContext::Mutate_;
  using FLowerGeneral = tirx::FLowerIntrinsic;

  IntrinInjecter(const sym::ConstraintContext& context, Target tgt, bool enable_fast_math)
      : StmtExprMutatorWithConstraintContext(context), target_(std::move(tgt)) {
    std::string target_name = target_->kind->name;
    ffi::String mtriple = target_->GetAttr<ffi::String>("mtriple").value_or("");

    std::vector<std::string> patterns;
    if (enable_fast_math) {
      patterns.push_back(target_name + ".fastmath.FLowerIntrinsic");
      patterns.push_back(target_name + ".fastmath.FLegalize");
    }
    patterns.push_back(target_name + ".FLowerIntrinsic");
    patterns.push_back(target_name + ".FLegalize");

    bool is_llvm_aarch64 = (std::string(mtriple).find("aarch64") != std::string::npos);
    if (is_llvm_aarch64) {
      patterns.push_back(target_name + ".aarch64.FLowerIntrinsic");
      patterns.push_back(target_name + ".aarch64.FLegalize");
    }
    patterns.push_back("default.FLowerIntrinsic");
    patterns.push_back("default.FLegalize");

    for (const std::string& pattern : patterns) {
      if (Op::HasAttrMap(pattern)) {
        attr_maps_.push_back(Op::GetAttrMap<FLowerGeneral>(pattern));
        if (fma_ == nullptr) {
          fma_ = attr_maps_.back().get(prim::fma_op(), nullptr);
        }
      }
    }
  }

  UnchangedOr<Expr> Mutate_(const CallObj* op, InplaceMode inplace_mode) final {
    if (const auto* ptr_op = op->op.as<OpObj>()) {
      Op op_ref = GetRef<Op>(ptr_op);
      Expr e = GetRef<Call>(op);
      if (auto prim_e = e.as<PrimExpr>()) {
        for (const auto& f_attr_map : attr_maps_) {
          FLowerGeneral f = f_attr_map.get(op_ref, nullptr);
          if (f != nullptr) {
            PrimExpr r = f(prim_e.value(), target_);
            ICHECK(r.defined()) << "intrinsic rule must always return valid Expr";
            if (!r.same_as(prim_e.value())) {
              r = this->Mutate(r, inplace_mode).ValueOrUnchanged(r);
              if (r.defined()) {
                return r;
              }
            }
          }
        }
      }
    }
    // Preserve tl.cast / tl.isfinite (when not rewritten above) and recursively
    // lower their operands.
    return StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::AddObj* op, InplaceMode inplace_mode) final {
    if (const auto* mb = op->b.as<prim::MulObj>()) {
      return MakeFMA(mb->a, mb->b, op->a, op, inplace_mode);
    } else if (const auto* ma = op->a.as<prim::MulObj>()) {
      return MakeFMA(ma->a, ma->b, op->b, op, inplace_mode);
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode);
  }

  // We use floordiv for integer analysis,
  // but lower it to native truncdiv instructions.
  UnchangedOr<PrimExpr> Mutate_(const prim::FloorDivObj* op, InplaceMode inplace_mode) final {
    PrimExpr e = GetRef<PrimExpr>(op);
    PrimExpr ret =
        StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode).ValueOrUnchanged(e);
    op = ret.as<prim::FloorDivObj>();
    if (op == nullptr) return ret;

    int shift = 0;
    PrimType dtype = op->ty.as_or_throw<PrimType>();
    ICHECK(dtype.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt));

    // lower (a + 31) // 512 to (a + 31) >> 5
    if (support_bitwise_op_ && prim::IsPowerOfTwoInt(op->b, &shift)) {
      return op->a >> prim::MakeConst(dtype, shift);
    }

    sym::AnalyzerObj* ana = GetSyncedAnalyzer();
    if (ana->CanProveGreaterEqual(op->b, 0)) {
      // Common path, positive divisor.
      if (ana->CanProveGreaterEqual(op->a, 0) || ana->CanProveGreaterEqual(e, 0)) {
        return truncdiv(op->a, op->b);
      }

      // NOTE: Avoid `floordiv(a, b) -> truncdiv(a + b*c, b) - c` without
      // strict overflow proofs; fall back directly to branchless truncdiv/mod.
      DLOG(INFO) << "LowerFloorDiv: Cannot decide the sign of dividend";
      PrimExpr rdiv = truncdiv(op->a, op->b);
      PrimExpr rmod = truncmod(op->a, op->b);
      if ((dtype == PrimType::Int(32) || dtype == PrimType::Int(64)) && support_bitwise_op_) {
        // equivalent to rdiv + (rmod >= 0 ? 0 : -1)
        return rdiv + (rmod >> prim::MakeConst(dtype, dtype.bits() - 1));
      } else {
        return prim::Select(rmod >= 0, rdiv, rdiv - prim::MakeConst(dtype, 1));
      }
    } else {
      if (IsFloatType(dtype)) {
        PrimExpr lowered = prim::floor(div(op->a, op->b));
        return Mutate(lowered, inplace_mode).ValueOrUnchanged(lowered);
      } else {
        DLOG(INFO) << "LowerFloorDiv: Cannot decide the sign of divisor";
        PrimVar rmod("rmod", dtype);
        PrimVar rdiv("rdiv", dtype);
        PrimExpr let_rdiv =
            prim::Let(rdiv, truncdiv(op->a, op->b),
                      prim::Select((op->b >= 0 && rmod >= 0) || (op->b < 0 && rmod <= 0), rdiv,
                                   rdiv - prim::MakeConst(dtype, 1)));
        return prim::Let(rmod, truncmod(op->a, op->b), let_rdiv);
      }
    }
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::FloorModObj* op, InplaceMode inplace_mode) final {
    PrimExpr e = GetRef<PrimExpr>(op);
    PrimExpr ret =
        StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode).ValueOrUnchanged(e);
    op = ret.as<prim::FloorModObj>();
    if (op == nullptr) return ret;

    int shift = 0;
    PrimType dtype = op->ty.as_or_throw<PrimType>();
    ICHECK(dtype.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt));

    if (support_bitwise_op_ && prim::IsPowerOfTwoInt(op->b, &shift)) {
      ffi::BigInt mask = (ffi::BigInt(1) << shift) - 1;
      return op->a & prim::MakeConst(dtype, mask);
    }

    sym::AnalyzerObj* ana = GetSyncedAnalyzer();
    if (ana->CanProveGreaterEqual(op->b, 0)) {
      if (ana->CanProveGreaterEqual(op->a, 0)) {
        return truncmod(op->a, op->b);
      }

      DLOG(INFO) << "LowerFloorMod: Cannot decide the sign of dividend";
      PrimExpr rmod = truncmod(op->a, op->b);
      if ((dtype == PrimType::Int(32) || dtype == PrimType::Int(64)) && support_bitwise_op_) {
        return rmod + (op->b & (rmod >> prim::MakeConst(dtype, dtype.bits() - 1)));
      } else {
        return prim::Select(rmod >= 0, rmod, rmod + op->b);
      }
    } else {
      if (IsFloatType(dtype)) {
        PrimExpr lowered = prim::floor(div(op->a, op->b));
        return op->a - (Mutate(lowered, inplace_mode).ValueOrUnchanged(lowered) * op->b);
      } else {
        DLOG(INFO) << "LowerFloorMod: Cannot decide the sign of divisor and dividend";
        PrimVar rmod("rmod", dtype);
        return prim::Let(rmod, truncmod(op->a, op->b),
                         prim::Select((op->b >= 0 && rmod >= 0) || (op->b < 0 && rmod <= 0), rmod,
                                      rmod + op->b));
      }
    }
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::MaxObj* op, InplaceMode inplace_mode) final {
    PVar<PrimExpr> x, y;
    PVar<IntImm> c;
    PrimExpr e = GetRef<PrimExpr>(op);
    if (max(floordiv(x, y), c).Match(e) && c.Eval()->value >= 0 &&
        GetSyncedAnalyzer()->CanProveGreaterEqual(y.Eval(), 0)) {
      PrimExpr input = truncdiv(x, y).Eval();
      return max(Mutate(input, inplace_mode).ValueOrUnchanged(input), c.Eval());
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::EQObj* op, InplaceMode inplace_mode) final {
    PVar<PrimExpr> x, y;
    PrimExpr e = GetRef<PrimExpr>(op);
    if ((floormod(x, y) == 0).Match(e)) {
      PrimExpr input = (truncmod(x, y) == 0).Eval();
      return Mutate(input, inplace_mode).ValueOrUnchanged(input);
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::NEObj* op, InplaceMode inplace_mode) final {
    PVar<PrimExpr> x, y;
    PrimExpr e = GetRef<PrimExpr>(op);
    if ((floormod(x, y) != 0).Match(e)) {
      PrimExpr input = (truncmod(x, y) != 0).Eval();
      return Mutate(input, inplace_mode).ValueOrUnchanged(input);
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode);
  }

 private:
  PrimExpr SwapBroadcastCast(const PrimExpr& e) {
    // Try to change broadcast(cast(x)) to cast(broadcast(x)).
    if (const auto* bcast = e.as<prim::BroadcastObj>()) {
      if (const auto* cast_node = bcast->value.as<prim::CastObj>()) {
        auto should_swap = [&]() {
          PrimType cast_ty = cast_node->ty.as_or_throw<PrimType>();
          PrimType value_ty = cast_node->value.ty();
          if (cast_ty.bits() == value_ty.bits() * 2) {
            return true;
          }
          if (!IsIntType(cast_ty) && !IsUIntType(cast_ty)) {
            return false;
          }
          if (!IsIntType(value_ty) && !IsUIntType(value_ty)) {
            return false;
          }
          return cast_ty.bits() > value_ty.bits();
        };

        if (should_swap()) {
          PrimExpr new_bcast = prim::Broadcast(cast_node->value, bcast->lanes);
          return prim::Cast(bcast->ty.as_or_throw<PrimType>(), new_bcast);
        }
      }
    }
    return e;
  }

  UnchangedOr<PrimExpr> MakeFMA(const PrimExpr& a, const PrimExpr& b, const PrimExpr& c,
                                const prim::AddObj* op, InplaceMode inplace_mode) {
    // Emit FMA instruction: a * b + c
    PrimExpr lhs = SwapBroadcastCast(a);
    PrimExpr rhs = SwapBroadcastCast(b);
    PrimType op_ty = op->ty.as_or_throw<PrimType>();

    if (fma_ != nullptr && op_ty.MatchesCode(DLDataTypeCode::kDLFloat)) {
      PrimExpr fma_call =
          Call(op_ty, prim::fma_op(), {lhs, rhs, c}).as_or_throw<PrimExpr>();
      PrimExpr r = fma_(fma_call, target_);
      if (r.defined()) {
        return this->Mutate(r, InplaceMode::kDisallow).ValueOrUnchanged(r);
      }
    } else if (!lhs.same_as(a) || !rhs.same_as(b)) {
      PrimExpr mul_expr = prim::Mul(lhs, rhs);
      PrimExpr mul = this->Mutate(mul_expr, InplaceMode::kDisallow).ValueOrUnchanged(mul_expr);
      PrimExpr c_mut = this->Mutate(c, InplaceMode::kDisallow).ValueOrUnchanged(c);
      return prim::Add(mul, c_mut);
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode);
  }

  std::vector<OpAttrMap<FLowerGeneral>> attr_maps_;
  Target target_;
  FLowerGeneral fma_{nullptr};
  bool support_bitwise_op_{true};
};

}  // namespace

Stmt LowerIntrinStmt(Stmt stmt, const Target& target, bool enable_fast_math = false) {
  return ffi::make_object<IntrinInjecter>(sym::ConstraintContext(), target, enable_fast_math)
      ->Mutate(stmt, InplaceMode::kAllow)
      .ValueOrUnchanged(stmt);
}

Stmt LowerIntrinStmt(Stmt stmt, const std::string& target) {
  bool enable_fast_math =
      tvm::transform::PassContext::Current()->GetConfig<bool>("tl.enable_fast_math").value_or(false) ||
      tvm::transform::PassContext::Current()->GetConfig<bool>("tirx.enable_fast_math").value_or(false);
  return LowerIntrinStmt(std::move(stmt), Target(ffi::String(target)), enable_fast_math);
}

namespace transform {

tvm::transform::Pass LowerIntrin() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    auto target = f->GetAttr(tvm::attr::kTarget);
    ICHECK(target.has_value()) << "LowerIntrin: Require the target attribute";
    bool enable_fast_math = ctx->GetConfig<bool>("tl.enable_fast_math").value_or(false) ||
                            ctx->GetConfig<bool>("tirx.enable_fast_math").value_or(false);
    auto mutator = ffi::make_object<IntrinInjecter>(sym::ConstraintContext(), target.value(),
                                                    enable_fast_math);
    auto body_res = mutator->Mutate(
        f->body, f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.LowerIntrin");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LowerIntrin", LowerIntrin);
}

}  // namespace transform
}  // namespace tl
}  // namespace tvm
