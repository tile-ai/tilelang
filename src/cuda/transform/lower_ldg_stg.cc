/*!
 * \file lower_ldg_stg.cc
 * \brief Lower Ramp-based global memory load/store to ldg/stg intrinsics
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/target/target.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "cuda/op/builtin.h"
#include "cuda/target_utils.h"
#include "op/utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

class LowerLDGSTGRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit LowerLDGSTGRewriter(bool enable_non_predicated,
                               bool enable_predicated)
      : enable_non_predicated_(enable_non_predicated),
        enable_predicated_(enable_predicated) {}

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *store,
                            InplaceMode inplace_mode) final {
    if (!enable_non_predicated_) {
      return StmtExprMutator::Mutate_(store, inplace_mode);
    }

    auto tv = store->dest.as<TensorVar>();
    if (!tv.has_value() || !IsGlobalBuffer(tv.value())) {
      return StmtExprMutator::Mutate_(store, inplace_mode);
    }

    ICHECK(store->indices.size() == 1U)
        << "Expected flattened tensor with single index, but got "
        << store->indices.size() << " indices for tensor " << tv.value()->name;

    if (const auto *ramp = store->indices[0].as<prim::RampObj>()) {
      if (IsConstInt(ramp->stride, 1)) {
        int lanes = store->indices[0].ty().lanes();
        int total_bits = lanes * tv.value().dtype().bits();
        if (total_bits == 32 || total_bits == 64 || total_bits == 128 ||
            total_bits == 256) {
          return LowerToSTG(tv.value(), store->value, ramp->base, total_bits);
        }
      }
    } else {
      int bits = tv.value().dtype().bits();
      if (bits == 32 || bits == 64 || bits == 128 || bits == 256) {
        return LowerToSTG(tv.value(), store->value, store->indices[0], bits);
      }
    }

    return StmtExprMutator::Mutate_(store, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const IfObj *if_stmt,
                            InplaceMode inplace_mode) final {
    if (!enable_predicated_) {
      return StmtExprMutator::Mutate_(if_stmt, inplace_mode);
    }

    if (!if_stmt->else_case.has_value() && if_stmt->then_case->size() == 1U) {
      if (const auto *store = if_stmt->then_case[0].as<TensorStoreObj>()) {
        if (auto tv = store->dest.as<TensorVar>()) {
          if (IsGlobalBuffer(tv.value())) {
            if (!CanEvaluateStoreValueOutsidePredicate(store->value)) {
              return StmtExprMutator::Mutate_(if_stmt, inplace_mode);
            }

            ICHECK(store->indices.size() == 1U)
                << "Expected flattened tensor with single index, but got "
                << store->indices.size() << " indices for tensor "
                << tv.value()->name;

            if (const auto *ramp = store->indices[0].as<prim::RampObj>()) {
              if (IsConstInt(ramp->stride, 1)) {
                int lanes = store->indices[0].ty().lanes();
                int total_bits = lanes * tv.value().dtype().bits();
                if (total_bits == 32 || total_bits == 64 || total_bits == 128 ||
                    total_bits == 256) {
                  return LowerToSTGPredicated(tv.value(), store->value,
                                              ramp->base, total_bits,
                                              if_stmt->condition);
                }
              }
            } else {
              int bits = tv.value().dtype().bits();
              if (bits == 32 || bits == 64 || bits == 128 || bits == 256) {
                return LowerToSTGPredicated(tv.value(), store->value,
                                            store->indices[0], bits,
                                            if_stmt->condition);
              }
            }
          }
        }
      }
    }

    return StmtExprMutator::Mutate_(if_stmt, inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *load,
                                InplaceMode inplace_mode) final {
    auto tv = load->source.as<TensorVar>();
    if (!tv.has_value() || !IsGlobalBuffer(tv.value())) {
      return StmtExprMutator::Mutate_(load, inplace_mode);
    }

    bool use_predicated = current_predicate_.has_value();
    if (!enable_non_predicated_ && !use_predicated) {
      return StmtExprMutator::Mutate_(load, inplace_mode);
    }

    ICHECK(load->indices.size() == 1U)
        << "Expected flattened tensor with single index, but got "
        << load->indices.size() << " indices for tensor " << tv.value()->name;

    PrimType load_ty = load->ty.as_or_throw<PrimType>();
    if (const auto *ramp = load->indices[0].as<prim::RampObj>()) {
      if (IsConstInt(ramp->stride, 1)) {
        int lanes = load->indices[0].ty().lanes();
        int total_bits = lanes * tv.value().dtype().bits();
        if (total_bits == 32 || total_bits == 64 || total_bits == 128 ||
            total_bits == 256) {
          if (use_predicated) {
            return LowerToLDGPredicated(tv.value(), load_ty, ramp->base,
                                        total_bits, current_predicate_.value());
          }
          return LowerToLDG(tv.value(), load_ty, ramp->base, total_bits);
        }
      }
    } else {
      int bits = tv.value().dtype().bits();
      if (bits == 32 || bits == 64 || bits == 128 || bits == 256) {
        if (use_predicated) {
          return LowerToLDGPredicated(tv.value(), load_ty, load->indices[0],
                                      bits, current_predicate_.value());
        }
        return LowerToLDG(tv.value(), load_ty, load->indices[0], bits);
      }
    }

    return StmtExprMutator::Mutate_(load, inplace_mode);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *call,
                            InplaceMode inplace_mode) final {
    if (!enable_predicated_) {
      return StmtExprMutator::Mutate_(call, inplace_mode);
    }

    if (call->op.same_as(prim::if_then_else_op()) && call->args.size() == 3U) {
      PrimExpr condition = call->args[0].as_or_throw<PrimExpr>();
      if (current_predicate_.has_value()) {
        condition = prim::And(current_predicate_.value(), condition);
      }
      Expr then_value = call->args[1];
      Expr else_value = call->args[2];

      bool else_is_zero = false;
      if (const auto *bcast = else_value.as<prim::BroadcastObj>()) {
        if (const auto *f = bcast->value.as<FloatImmObj>()) {
          else_is_zero = (f->value == 0.0);
        } else if (const auto *i = bcast->value.as<IntImmObj>()) {
          else_is_zero = (i->value == 0);
        }
      } else if (const auto *f = else_value.as<FloatImmObj>()) {
        else_is_zero = (f->value == 0.0);
      } else if (const auto *i = else_value.as<IntImmObj>()) {
        else_is_zero = (i->value == 0);
      }

      if (else_is_zero) {
        if (const auto *load = then_value.as<TensorLoadObj>()) {
          if (auto tv = load->source.as<TensorVar>()) {
            if (IsGlobalBuffer(tv.value())) {
              ICHECK(load->indices.size() == 1U)
                  << "Expected flattened tensor with single index, but got "
                  << load->indices.size() << " indices for tensor "
                  << tv.value()->name;

              PrimType load_ty = load->ty.as_or_throw<PrimType>();
              if (const auto *ramp = load->indices[0].as<prim::RampObj>()) {
                if (IsConstInt(ramp->stride, 1)) {
                  int lanes = load->indices[0].ty().lanes();
                  int total_bits = lanes * tv.value().dtype().bits();
                  if (total_bits == 32 || total_bits == 64 ||
                      total_bits == 128 || total_bits == 256) {
                    return LowerToLDGPredicated(tv.value(), load_ty, ramp->base,
                                                total_bits, condition);
                  }
                }
              } else {
                int bits = tv.value().dtype().bits();
                if (bits == 32 || bits == 64 || bits == 128 || bits == 256) {
                  return LowerToLDGPredicated(
                      tv.value(), load_ty, load->indices[0], bits, condition);
                }
              }
            }
          }
        }
      }
    }

    return StmtExprMutator::Mutate_(call, inplace_mode);
  }

private:
  bool enable_non_predicated_{false};
  bool enable_predicated_{true};
  Optional<PrimExpr> current_predicate_;

  static bool IsPredicatedLDGLowerable(const TensorLoadObj *load) {
    auto tv = load->source.as<TensorVar>();
    if (!tv.has_value() || !IsGlobalBuffer(tv.value()) ||
        load->indices.size() != 1U) {
      return false;
    }
    int total_bits = 0;
    if (const auto *ramp = load->indices[0].as<prim::RampObj>()) {
      if (!IsConstInt(ramp->stride, 1)) {
        return false;
      }
      total_bits = load->indices[0].ty().lanes() * tv.value().dtype().bits();
    } else {
      total_bits = tv.value().dtype().bits();
    }
    return total_bits == 32 || total_bits == 64 || total_bits == 128 ||
           total_bits == 256;
  }

  static bool CanEvaluateStoreValueOutsidePredicate(const PrimExpr &value) {
    bool safe = true;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        value,
        [&](const TensorLoadObj *load) -> ffi::Expected<ffi::WalkResult> {
          if (!safe) {
            return ffi::WalkResult::Interrupt();
          }
          // Every load inside the hoisted store RHS must be rewritten into a
          // predicated ldg by Mutate_(TensorLoadObj); unrewritten loads
          // (non-global, 8/16-bit, or strided) would execute unconditionally.
          if (!IsPredicatedLDGLowerable(load)) {
            safe = false;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Advance();
        },
        [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
          if (!safe) {
            return ffi::WalkResult::Interrupt();
          }
          if (call->op.same_as(prim::if_then_else_op())) {
            return ffi::WalkResult::Advance();
          }
          if (SideEffect(ffi::GetRef<Call>(call)) > CallEffectKind::kPure) {
            safe = false;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Advance();
        });
    return safe;
  }

  Expr CreateAccessPtr(const TensorVar &buffer, const PrimExpr &base,
                       int access_mask) {
    PrimExpr visited_base =
        this->Mutate(base, InplaceMode::kDisallow).ValueOrUnchanged(base);
    return Call(buffer.ty()->DataPtrType(), tl::access_ptr(),
                {TensorLoad(buffer, {visited_base}), IntImm::Int32(1),
                 IntImm::Int32(access_mask)});
  }

  PrimExpr LowerToLDG(const TensorVar &buffer, const PrimType &load_ty,
                      const PrimExpr &base, int bits) {
    Expr ptr = CreateAccessPtr(buffer, base, 1);

    PrimType ret_dtype = PrimType::UInt(32);
    const Op *ldg_op = nullptr;
    if (bits == 32) {
      ret_dtype = PrimType::UInt(32);
      ldg_op = &ldg32();
    } else if (bits == 64) {
      ret_dtype = PrimType::UInt(32, 2);
      ldg_op = &ldg64();
    } else if (bits == 128) {
      ret_dtype = PrimType::UInt(32, 4);
      ldg_op = &ldg128();
    } else if (bits == 256) {
      ret_dtype = PrimType::UInt(32, 8);
      ldg_op = &ldg256();
    } else {
      LOG(FATAL) << "Unsupported bit width for ldg: " << bits;
    }

    PrimExpr ldg_result =
        Call(ret_dtype, *ldg_op, {ptr}).as_or_throw<PrimExpr>();
    if (load_ty != ret_dtype) {
      return tirx::reinterpret(load_ty, ldg_result);
    }
    return ldg_result;
  }

  PrimExpr LowerToLDGPredicated(const TensorVar &buffer,
                                const PrimType &load_ty, const PrimExpr &base,
                                int bits, const PrimExpr &predicate) {
    Expr ptr = CreateAccessPtr(buffer, base, 1);
    PrimExpr visited_pred = this->Mutate(predicate, InplaceMode::kDisallow)
                                .ValueOrUnchanged(predicate);

    PrimType ret_dtype = PrimType::UInt(32);
    const Op *ldg_op = nullptr;
    if (bits == 32) {
      ret_dtype = PrimType::UInt(32);
      ldg_op = &ldg32();
    } else if (bits == 64) {
      ret_dtype = PrimType::UInt(32, 2);
      ldg_op = &ldg64();
    } else if (bits == 128) {
      ret_dtype = PrimType::UInt(32, 4);
      ldg_op = &ldg128();
    } else if (bits == 256) {
      ret_dtype = PrimType::UInt(32, 8);
      ldg_op = &ldg256();
    } else {
      LOG(FATAL) << "Unsupported bit width for ldg: " << bits;
    }

    PrimExpr ldg_result =
        Call(ret_dtype, *ldg_op, {ptr, visited_pred}).as_or_throw<PrimExpr>();
    if (load_ty != ret_dtype) {
      return tirx::reinterpret(load_ty, ldg_result);
    }
    return ldg_result;
  }

  Stmt LowerToSTG(const TensorVar &buffer, const PrimExpr &raw_value,
                  const PrimExpr &base, int bits) {
    Expr ptr = CreateAccessPtr(buffer, base, 2);
    PrimExpr value = this->Mutate(raw_value, InplaceMode::kDisallow)
                         .ValueOrUnchanged(raw_value);

    PrimType store_dtype = PrimType::UInt(32);
    const Op *stg_op = nullptr;
    switch (bits) {
    case 32:
      store_dtype = PrimType::UInt(32);
      stg_op = &stg32();
      break;
    case 64:
      store_dtype = PrimType::UInt(32, 2);
      stg_op = &stg64();
      break;
    case 128:
      store_dtype = PrimType::UInt(32, 4);
      stg_op = &stg128();
      break;
    case 256:
      store_dtype = PrimType::UInt(32, 8);
      stg_op = &stg256();
      break;
    default:
      LOG(FATAL) << "Unsupported bit width for stg: " << bits;
    }

    if (value.ty() != store_dtype) {
      value = tirx::reinterpret(store_dtype, value);
    }
    return Evaluate(Call(PrimType::Void(), *stg_op, {ptr, value}));
  }

  Stmt LowerToSTGPredicated(const TensorVar &buffer, const PrimExpr &raw_value,
                            const PrimExpr &base, int bits,
                            const PrimExpr &predicate) {
    Expr ptr = CreateAccessPtr(buffer, base, 2);
    PrimExpr visited_pred = this->Mutate(predicate, InplaceMode::kDisallow)
                                .ValueOrUnchanged(predicate);

    Optional<PrimExpr> old_predicate = current_predicate_;
    current_predicate_ = visited_pred;
    PrimExpr value = this->Mutate(raw_value, InplaceMode::kDisallow)
                         .ValueOrUnchanged(raw_value);
    current_predicate_ = std::move(old_predicate);

    PrimType store_dtype = PrimType::UInt(32);
    const Op *stg_op = nullptr;
    switch (bits) {
    case 32:
      store_dtype = PrimType::UInt(32);
      stg_op = &stg32();
      break;
    case 64:
      store_dtype = PrimType::UInt(32, 2);
      stg_op = &stg64();
      break;
    case 128:
      store_dtype = PrimType::UInt(32, 4);
      stg_op = &stg128();
      break;
    case 256:
      store_dtype = PrimType::UInt(32, 8);
      stg_op = &stg256();
      break;
    default:
      LOG(FATAL) << "Unsupported bit width for stg: " << bits;
    }

    if (value.ty() != store_dtype) {
      value = tirx::reinterpret(store_dtype, value);
    }
    return Evaluate(
        Call(PrimType::Void(), *stg_op, {ptr, value, visited_pred}));
  }
};

using namespace tirx::transform;

tvm::transform::Pass LowerLDGSTG() {
  auto pass_func = [](tirx::Function f, IRModule m, const PassContext &ctx) {
    (void)m;
    auto target_opt = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target_opt.has_value()) {
      return f;
    }
    Target target = target_opt.value();
    if (target->kind->name != "cuda") {
      return f;
    }
    if (tl::TargetIsCuTeDSL(target)) {
      return f;
    }

    bool enable_non_predicated =
        ctx->GetConfig<bool>(kEnableLowerLDGSTG).value_or(false);
    bool enable_predicated =
        ctx->GetConfig<bool>(kEnableLowerLDGSTGPredicated).value_or(false);
    if (!enable_non_predicated && !enable_predicated) {
      return f;
    }

    auto rewriter = ffi::make_object<LowerLDGSTGRewriter>(enable_non_predicated,
                                                          enable_predicated);
    auto new_body = rewriter->Mutate(
        f->body, f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
    if (!new_body.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(new_body).ValueUnchecked();
    }
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.LowerLDGSTG");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.cuda.transform.LowerLDGSTG", LowerLDGSTG);
}

} // namespace tl
} // namespace tvm
