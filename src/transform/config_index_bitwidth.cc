/*!
 * \file config_index_bitwidth.cc
 * \brief Configure index bitwidth and legalize overflowing integer indices to
 * int64.
 */

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <cstdint>
#include <utility>

#include "../op/builtin.h"
#include "common/int64_promoter.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

class ConfigIndexBitwidthRewriter : public DataTypeLegalizerBase {
public:
  using Parent = DataTypeLegalizerBase;
  using Parent::Mutate;
  using Parent::Mutate_;

  explicit ConfigIndexBitwidthRewriter(int index_bitwidth)
      : target_dtype_(PrimType::Int(index_bitwidth)),
        index_bitwidth_(index_bitwidth) {}

  static SeqStmt Rewrite(const tirx::Function &func, int index_bitwidth) {
    auto rewriter =
        ffi::make_object<ConfigIndexBitwidthRewriter>(index_bitwidth);
    return rewriter->Mutate(func->body, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(func->body);
  }

protected:
  PrimExpr RewriteIndexExpr(const PrimExpr &expr) {
    bool prev = is_enabled_;
    is_enabled_ = true;
    PrimExpr res = Mutate(expr).ValueOrUnchanged(expr);
    is_enabled_ = prev;
    if (IsIntType(res.ty()) && res.ty().IsScalar() && res.ty().bits() < 64 &&
        res.ty() != target_dtype_) {
      res = prim::cast(std::move(res), target_dtype_, res->loc);
    }
    return res;
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     ffi::InplaceMode mode) final {
    ffi::Array<PrimExpr> new_indices;
    bool changed = false;
    for (const PrimExpr &idx : op->indices) {
      PrimExpr rewritten = RewriteIndexExpr(idx);
      if (!rewritten.same_as(idx))
        changed = true;
      new_indices.push_back(std::move(rewritten));
    }
    if (!changed) {
      return Parent::Mutate_(op, mode);
    }
    return TensorLoad(op->source, std::move(new_indices), op->loc);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode mode) final {
    ffi::Array<PrimExpr> new_indices;
    bool changed = false;
    for (const PrimExpr &idx : op->indices) {
      PrimExpr rewritten = RewriteIndexExpr(idx);
      if (!rewritten.same_as(idx))
        changed = true;
      new_indices.push_back(std::move(rewritten));
    }
    PrimExpr new_val = Mutate(op->value, mode).ValueOrUnchanged(op->value);
    if (!changed && new_val.same_as(op->value)) {
      return ffi::Unchanged();
    }
    return TensorStore(op->dest, std::move(new_indices), std::move(new_val),
                       op->loc);
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode mode) final {
    if ((op->op.same_as(tirx::ptr_byte_offset_op()) ||
         op->op.same_as(tirx::handle_add_byte_offset_op())) &&
        op->args.size() == 2U) {
      Expr new_base = Mutate(op->args[0], mode).ValueOrUnchanged(op->args[0]);
      PrimExpr new_off = RewriteIndexExpr(op->args[1].as_or_throw<PrimExpr>());
      if (new_base.same_as(op->args[0]) && new_off.same_as(op->args[1])) {
        return ffi::Unchanged();
      }
      return Call(op->ty, op->op, {std::move(new_base), std::move(new_off)},
                  op->attrs, op->ty_args, op->loc);
    }
    return Parent::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                 ffi::InplaceMode mode) final {
    if (is_enabled_ && def_region_kind() == kTVMFFIDefRegionKindNone) {
      if (auto ty = op->ty.as<PrimType>()) {
        if (IsIntType(ty.value()) && ty.value().IsScalar() &&
            ty.value().bits() < 64 && ty.value().bits() != index_bitwidth_) {
          return prim::cast(ffi::GetRef<Var>(op).as_or_throw<PrimExpr>(),
                            target_dtype_, op->loc);
        }
      }
    }
    return Parent::Mutate_(op, mode);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const IntImmObj *op,
                                     ffi::InplaceMode mode) final {
    PrimType ty = op->ty.as_or_throw<PrimType>();
    if (is_enabled_ && IsIntType(ty) && ty.bits() < 64 &&
        ty.bits() != index_bitwidth_) {
      return IntImm(target_dtype_, op->value, op->loc);
    }
    return Parent::Mutate_(op, mode);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::CastObj *op,
                                     ffi::InplaceMode mode) final {
    PrimType ty = op->ty.as_or_throw<PrimType>();
    if (is_enabled_ && IsIntType(ty) && ty.bits() < 64) {
      PrimExpr value = Mutate(op->value, mode).ValueOrUnchanged(op->value);
      return prim::cast(std::move(value), target_dtype_, op->loc);
    }
    return Parent::Mutate_(op, mode);
  }

  PrimType target_dtype_;
  int index_bitwidth_;
  bool is_enabled_{false};
};

class IndexLegalizer : public StmtExprMutatorWithConstraintContext {
public:
  using Parent = StmtExprMutatorWithConstraintContext;
  using Parent::Mutate;
  using Parent::Mutate_;

  static SeqStmt Rewrite(const tirx::Function &func) {
    auto pass = ffi::make_object<IndexLegalizer>();
    pass->AddParamConstraints(func);
    return pass->Mutate(func->body, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(func->body);
  }

private:
  Array<PrimExpr> PromoteIndices(const Array<PrimExpr> &indices,
                                 bool *changed) {
    Array<PrimExpr> new_indices;
    new_indices.reserve(indices.size());
    for (const PrimExpr &index : indices) {
      if (NeedsInt64Promotion(index, GetSyncedAnalyzer())) {
        Int64Promoter promoter;
        new_indices.push_back(promoter(index));
        *changed = true;
      } else {
        new_indices.push_back(index);
      }
    }
    return new_indices;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode mode) final {
    auto res = Parent::Mutate_(op, mode);
    TensorStore store = std::move(res)
                            .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                            .as_or_throw<TensorStore>();
    bool changed = false;
    Array<PrimExpr> new_indices = PromoteIndices(store->indices, &changed);
    if (!changed) {
      if (store.get() == op)
        return ffi::Unchanged();
      return store;
    }
    store.CopyOnWrite()->indices = std::move(new_indices);
    return store;
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     ffi::InplaceMode mode) final {
    auto res = Parent::Mutate_(op, mode);
    TensorLoad load = std::move(res)
                          .ValueOrUnchanged(ffi::GetRef<PrimExpr>(op))
                          .as_or_throw<TensorLoad>();
    bool changed = false;
    Array<PrimExpr> new_indices = PromoteIndices(load->indices, &changed);
    if (!changed) {
      if (load.get() == op)
        return ffi::Unchanged();
      return load;
    }
    return TensorLoad(load->source, std::move(new_indices), load->loc);
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode mode) final {
    auto res = Parent::Mutate_(op, mode);
    Call call = std::move(res)
                    .ValueOrUnchanged(ffi::GetRef<Expr>(op))
                    .as_or_throw<Call>();
    if ((call->op.same_as(tirx::ptr_byte_offset_op()) ||
         call->op.same_as(tirx::handle_add_byte_offset_op())) &&
        call->args.size() == 2U) {
      PrimExpr byte_off = call->args[1].as_or_throw<PrimExpr>();
      if (NeedsInt64Promotion(byte_off, GetSyncedAnalyzer())) {
        Int64Promoter promoter;
        call.CopyOnWrite()->args.Set(1, promoter(byte_off));
      }
    }
    if (call.get() == op) {
      return ffi::Unchanged();
    }
    return call;
  }
};

} // namespace

tvm::transform::Pass ConfigIndexBitwidth() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, IRModule m,
                      tvm::transform::PassContext ctx) {
    (void)m;
    ffi::Optional<int64_t> opt_config_index_bitwidth =
        ctx->GetConfig<int64_t>(kConfigIndexBitwidth);
    if (opt_config_index_bitwidth.has_value()) {
      int config_index_bitwidth =
          static_cast<int>(opt_config_index_bitwidth.value());
      SeqStmt rewritten =
          ConfigIndexBitwidthRewriter::Rewrite(f, config_index_bitwidth);
      if (!rewritten.same_as(f->body)) {
        f.CopyOnWrite()->body = std::move(rewritten);
      }
    }
    SeqStmt legalized = IndexLegalizer::Rewrite(f);
    if (!legalized.same_as(f->body)) {
      f.CopyOnWrite()->body = std::move(legalized);
    }
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.ConfigIndexBitwidth");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.ConfigIndexBitwidth",
                        ConfigIndexBitwidth);
}

} // namespace tl
} // namespace tvm
