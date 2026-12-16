/*!
 * \file vectorize_loop.cc
 * \brief Loop vectorizer as in Halide pipeline, built on tl::Vectorizer and
 *        common/loop_vectorization_utils.h with TileLang atomic/access_ptr/
 *        cp.async vectorization extensions.
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/utils.h"
#include "backend/common/target_utils.h"
#include "common/access_ptr_utils.h"
#include "common/loop_vectorization_utils.h"
#include "loop_vectorize.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

inline Op GetVectorizedAtomicOp(int vector_size) {
  switch (vector_size) {
  case 4:
    return atomic_addx4_elem_op();
  case 2:
    return atomic_addx2_elem_op();
  default:
    return atomic_add_elem_op();
  }
}

bool ContainsVScaleCall(const PrimExpr &expr) {
  bool found = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      expr, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (call->op.same_as(prim::vscale_op())) {
          found = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  return found;
}

bool TargetHasSVE(const Optional<Target> &target) {
  if (!target.has_value()) {
    return false;
  }
  return target.value()->GetAttr<bool>("has_sve").value_or(false);
}

// Check if a vectorized loop body contains TileLang-specific intrinsics that
// need custom vectorization rules beyond the shared tl::Vectorizer.
bool HasTileLangSpecialVectorizeOps(const Stmt &body) {
  bool found = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      body, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (call->op.same_as(atomic_add_elem_op()) ||
            call->op.same_as(tirx::address_of_op()) ||
            call->op.same_as(tl::access_ptr()) ||
            call->op.same_as(tl::ptx_cp_async())) {
          found = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  return found;
}

/*!
 * \brief TileLang loop vectorizer extending the shared vectorization helpers
 *        in common/loop_vectorization_utils.h with atomic_add, address_of,
 *        access_ptr, and ptx_cp_async widening plus whole-body
 *        scalarization fallback.
 */
class TLVectorizer : public VectorizerBase {
public:
  using VectorizerBase::Mutate;
  using VectorizerBase::Mutate_;

  static Stmt Vectorize(const PrimVar &var, const PrimExpr &var_lanes,
                        const SeqStmt &body, const Optional<Target> &target) {
    if (!HasTileLangSpecialVectorizeOps(body)) {
      tl::Vectorizer shared_vec(var, var_lanes);
      return shared_vec(body);
    }
    auto vec = ffi::make_object<TLVectorizer>(var, var_lanes, target);
    Stmt vec_stmt =
        vec->Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);
    if (vec->NeedScalarize()) {
      return vec->Scalarize(body);
    }
    return vec_stmt;
  }

  TLVectorizer(PrimVar var, PrimExpr var_lanes, Optional<Target> target)
      : VectorizerBase(std::move(var), std::move(var_lanes),
                       /*scalarize_whole_body=*/true),
        target_(std::move(target)) {}

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode m) final {
    if (op->op.same_as(atomic_add_elem_op())) {
      return MutateAtomicAddExpr_(op, m);
    }
    if (op->op.same_as(tirx::address_of_op())) {
      return MutateAddressOfCall_(op);
    }
    if (op->op.same_as(tl::access_ptr())) {
      return MutateTLAccessPtrCall_(op);
    }
    if (op->op.same_as(tl::ptx_cp_async())) {
      return MutatePTXCPAsyncExpr_(op, m);
    }
    return VectorizerBase::Mutate_(op, m);
  }

private:
  // address_of(buf[base + vec]) -> address_of(buf[base])
  UnchangedOr<Expr> MutateAddressOfCall_(const CallObj *op) {
    ICHECK_EQ(op->args.size(), 1U);
    const auto *load = op->args[0].as<TensorLoadObj>();
    if (!load) {
      return ffi::Unchanged();
    }
    Array<PrimExpr> new_indices;
    bool changed = false;
    Map<Var, PrimExpr> zero_sub{{Var(var_), MakeZero(var_.ty())}};
    for (const PrimExpr &index : load->indices) {
      PrimExpr new_index = analyzer_->Simplify(SubstituteMap(index, zero_sub));
      if (!new_index.same_as(index))
        changed = true;
      new_indices.push_back(std::move(new_index));
    }
    if (!changed)
      return ffi::Unchanged();
    TensorLoad new_load(load->source, std::move(new_indices), load->loc);
    return Call(op->ty, op->op, {std::move(new_load)}, op->attrs, op->ty_args,
                op->loc);
  }

  Expr SubZeroInPtrExpr_(const Expr &expr, const Map<Var, PrimExpr> &zero_sub) {
    const auto *call = expr.as<CallObj>();
    if (!call) {
      return expr;
    }
    if ((call->op.same_as(tirx::ptr_byte_offset_op()) ||
         call->op.same_as(tirx::handle_add_byte_offset_op())) &&
        call->args.size() == 2U) {
      Expr new_base = SubZeroInPtrExpr_(call->args[0], zero_sub);
      PrimExpr off = call->args[1].as_or_throw<PrimExpr>();
      PrimExpr new_off = analyzer_->Simplify(SubstituteMap(off, zero_sub));
      if (new_base.same_as(call->args[0]) && new_off.same_as(off)) {
        return expr;
      }
      return MakePtrByteOffset(call->ty, std::move(new_base),
                               std::move(new_off), call->loc);
    }
    if (call->op.same_as(tirx::reinterpret_op()) && call->args.size() == 1U) {
      Expr new_inner = SubZeroInPtrExpr_(call->args[0], zero_sub);
      if (new_inner.same_as(call->args[0])) {
        return expr;
      }
      return Call(call->ty, call->op, {std::move(new_inner)}, call->attrs,
                  call->ty_args, call->loc);
    }
    return expr;
  }

  // tl.access_ptr(base, extent, rw_mask) - supports Form 1 (TensorLoad) and
  // Form 2 (native pointer expr with byte offset).
  UnchangedOr<Expr> MutateTLAccessPtrCall_(const CallObj *op) {
    ICHECK_GE(op->args.size(), 3U);
    Map<Var, PrimExpr> zero_sub{{Var(var_), MakeZero(var_.ty())}};
    if (const auto *load = op->args[0].as<TensorLoadObj>()) {
      Array<PrimExpr> new_indices;
      bool changed = false;
      for (const PrimExpr &index : load->indices) {
        PrimExpr new_index =
            analyzer_->Simplify(SubstituteMap(index, zero_sub));
        if (!new_index.same_as(index))
          changed = true;
        new_indices.push_back(std::move(new_index));
      }
      if (!changed)
        return ffi::Unchanged();
      TensorLoad new_load(load->source, std::move(new_indices), load->loc);
      Array<Expr> new_args = op->args;
      new_args.Set(0, std::move(new_load));
      return Call(op->ty, op->op, std::move(new_args), op->attrs, op->ty_args,
                  op->loc);
    }
    Expr new_base = SubZeroInPtrExpr_(op->args[0], zero_sub);
    if (new_base.same_as(op->args[0])) {
      return ffi::Unchanged();
    }
    Array<Expr> new_args = op->args;
    new_args.Set(0, std::move(new_base));
    return Call(op->ty, op->op, std::move(new_args), op->attrs, op->ty_args,
                op->loc);
  }

  // Atomic add vectorization.
  UnchangedOr<Expr> MutateAtomicAddExpr_(const CallObj *op, InplaceMode m) {
    ICHECK_GE(op->args.size(), 2U)
        << "atomic_add_elem_op requires at least 2 args (dst and src)";
    auto lanes_opt = AsConstInt(var_lanes_);
    if (!lanes_opt.has_value() || *lanes_opt <= 1) {
      return ffi::Unchanged();
    }
    int vector_size = static_cast<int>(*lanes_opt);
    Expr dst = Mutate(op->args[0], m).ValueOrUnchanged(op->args[0]);
    PrimExpr orig_src = op->args[1].as_or_throw<PrimExpr>();
    PrimExpr src = Mutate(orig_src, m).ValueOrUnchanged(orig_src);
    if (src.same_as(orig_src)) {
      bool is_scalable = src.ty().IsScalableVector();
      src = BroadcastTo(std::move(src), vector_size, is_scalable);
    }

    int max_vec_size = 1;
    if (target_.has_value()) {
      if (auto load = ExtractBufferLoadForAtomic(dst); load.has_value()) {
        TensorVar tv = load.value()->source.as_or_throw<TensorVar>();
        max_vec_size = GetMaxAtomicVectorSize(tv.dtype(), tv.scope().name(),
                                              target_.value());
      } else if (auto ptr = dst.as<Call>();
                 ptr.has_value() && ptr.value()->op.same_as(tl::access_ptr())) {
        ICHECK_EQ(ptr.value()->args.size(), 3U)
            << "tl.access_ptr expects (base, extent, rw_mask)";
        Optional<PrimType> elem_dtype = GetPtrElementPrimType(ptr.value()->ty);
        String scope = "global";
        if (const auto *ptr_ty = ptr.value()->ty.as<PtrTypeObj>()) {
          scope = ptr_ty->scope.name();
        }
        if (!elem_dtype.has_value() || elem_dtype.value().IsVoid()) {
          if (auto root = ExtractPointerRootVar(ptr.value()->args[0])) {
            if (auto tv = root.value().as<TensorVar>()) {
              elem_dtype = tv.value().dtype();
              if (ptr.value()->ty.as<PtrTypeObj>() == nullptr) {
                scope = tv.value().scope().name();
              }
            }
          }
        }
        ICHECK(elem_dtype.has_value() && !elem_dtype.value().IsVoid())
            << "Cannot determine element dtype for atomic destination: " << dst;
        max_vec_size =
            GetMaxAtomicVectorSize(elem_dtype.value(), scope, target_.value());
      } else {
        LOG(FATAL) << "Unsupported atomic destination: " << dst;
      }
    }
    if (vector_size > max_vec_size) {
      need_scalarize_ = true;
      return ffi::Unchanged();
    }

    Array<Expr> new_args{std::move(dst), std::move(src)};
    for (size_t i = 2; i < op->args.size(); ++i) {
      new_args.push_back(op->args[i]);
    }
    return Call(op->ty, GetVectorizedAtomicOp(vector_size), std::move(new_args),
                op->attrs, op->ty_args, op->loc);
  }

  static std::optional<int> GetAccessPtrElementBits(const Expr &expr) {
    const auto *ptr_call = expr.as<CallObj>();
    if (ptr_call == nullptr) {
      return std::nullopt;
    }
    if (ptr_call->op.same_as(tl::access_ptr())) {
      ICHECK_GE(ptr_call->args.size(), 3U);
      if (auto elem_ty = GetPtrElementPrimType(ptr_call->ty);
          elem_ty.has_value() && !elem_ty.value().IsVoid()) {
        return elem_ty.value().bits() * elem_ty.value().lanes();
      }
      if (const auto *load = ptr_call->args[0].as<TensorLoadObj>()) {
        PrimType dtype = load->source.as_or_throw<TensorVar>().dtype();
        return dtype.bits() * dtype.lanes();
      }
      if (auto root = ExtractPointerRootVar(ptr_call->args[0])) {
        if (auto tv = root.value().as<TensorVar>()) {
          PrimType dtype = tv.value().dtype();
          return dtype.bits() * dtype.lanes();
        }
      }
    }
    return std::nullopt;
  }

  static std::optional<int> GetCPAsyncBitsPerCall(const CallObj *op,
                                                  const PrimExpr &count) {
    auto scalar_count = AsConstInt(count);
    if (!scalar_count.has_value() || *scalar_count <= 0) {
      return std::nullopt;
    }
    auto dst_elem_bits = GetAccessPtrElementBits(op->args[0]);
    auto src_elem_bits = GetAccessPtrElementBits(op->args[1]);
    if (!dst_elem_bits.has_value() || !src_elem_bits.has_value()) {
      return std::nullopt;
    }
    int dst_total_bits =
        static_cast<int>(*scalar_count) * dst_elem_bits.value();
    int src_total_bits =
        static_cast<int>(*scalar_count) * src_elem_bits.value();
    ICHECK_EQ(dst_total_bits, src_total_bits)
        << "tl.ptx_cp_async requires src/dst transfer widths to match, but got "
        << dst_total_bits << " vs " << src_total_bits << " bits";
    return dst_total_bits;
  }

  UnchangedOr<Expr> MutatePTXCPAsyncExpr_(const CallObj *op, InplaceMode m) {
    if (op->args.size() != 3 && op->args.size() != 4) {
      return ffi::Unchanged();
    }
    Expr dst = Mutate(op->args[0], m).ValueOrUnchanged(op->args[0]);
    Expr src = Mutate(op->args[1], m).ValueOrUnchanged(op->args[1]);
    PrimExpr orig_count = op->args[2].as_or_throw<PrimExpr>();
    PrimExpr count = Mutate(orig_count, m).ValueOrUnchanged(orig_count);
    Optional<PrimExpr> predicate = std::nullopt;
    if (op->args.size() == 4) {
      PrimExpr orig_pred = op->args[3].as_or_throw<PrimExpr>();
      PrimExpr pred = Mutate(orig_pred, m).ValueOrUnchanged(orig_pred);
      if (IsVectorType(pred.ty())) {
        need_scalarize_ = true;
        return ffi::Unchanged();
      }
      predicate = pred;
    }

    auto lanes_opt = AsConstInt(var_lanes_);
    if (!lanes_opt.has_value() || *lanes_opt <= 1) {
      Array<Expr> new_args{dst, src, count};
      if (predicate.has_value())
        new_args.push_back(predicate.value());
      return Call(op->ty, op->op, std::move(new_args), op->attrs, op->ty_args,
                  op->loc);
    }

    auto bits_per_call = GetCPAsyncBitsPerCall(op, count);
    if (!bits_per_call.has_value()) {
      need_scalarize_ = true;
      return ffi::Unchanged();
    }
    int vector_size = static_cast<int>(*lanes_opt);
    int total_bits = bits_per_call.value() * vector_size;
    if (total_bits % 8 != 0 || !IsValidCPAsyncTransferBytes(total_bits / 8)) {
      need_scalarize_ = true;
      return ffi::Unchanged();
    }

    int64_t total_count = *AsConstInt(count) * vector_size;
    Array<Expr> new_args{dst, src, IntImm(count.ty(), total_count)};
    if (predicate.has_value()) {
      new_args.push_back(predicate.value());
    }
    return Call(op->ty, op->op, std::move(new_args), op->attrs, op->ty_args,
                op->loc);
  }

  Optional<Target> target_;
};

class LoopVectorizer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit LoopVectorizer(Optional<Target> target)
      : target_(std::move(target)) {}

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) override {
    if (input.as<ExprObj>())
      return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    if (op->kind == ForKind::kVectorized) {
      PrimExpr extent = Range::GetExtentFromBeginEnd(op->begin, op->end);
      auto extent_val = AsConstInt(extent);
      if (!extent_val.has_value() || *extent_val < 1) {
        bool is_scalable_expr = ContainsVScaleCall(extent);
        ICHECK(is_scalable_expr && TargetHasSVE(target_))
            << "Failed to vectorize loop with extent " << extent
            << " for target " << target_;
      }
      ICHECK(prim::IsZero(op->begin));
      ICHECK(prim::IsOne(op->step))
          << "VectorizeLoop does not support a vectorized loop with a non-unit "
             "step, got step="
          << op->step;
      return TLVectorizer::Vectorize(op->var, extent, op->body, target_);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

private:
  Optional<Target> target_;
};

class VectorizeSkipper : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) override {
    if (input.as<ExprObj>())
      return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    if (op->kind == ForKind::kVectorized) {
      For loop =
          std::move(res).ValueOrUnchanged(GetRef<Stmt>(op)).as_or_throw<For>();
      loop.CopyOnWrite()->kind = ForKind::kDefault;
      return loop;
    }
    return res;
  }
};

} // namespace

Stmt SkipVectorize(Stmt stmt) {
  auto skipper = ffi::make_object<VectorizeSkipper>();
  return skipper->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
}

tvm::transform::Pass VectorizeLoop(bool enable_vectorize = true) {
  using namespace tirx::transform;
  auto pass_func = [=](tirx::Function f, const IRModule &m,
                       const PassContext &ctx) {
    (void)m;
    (void)ctx;
    if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
      return f;
    }
    Optional<Target> target = f->GetAttr(tvm::attr::kTarget);
    Stmt new_body = [&]() -> Stmt {
      if (enable_vectorize) {
        auto vec = ffi::make_object<LoopVectorizer>(target);
        return vec->Mutate(f->body, InplaceMode::kDisallow)
            .ValueOrUnchanged(f->body);
      }
      return SkipVectorize(f->body);
    }();
    if (!new_body.same_as(f->body)) {
      f.CopyOnWrite()->body = SeqStmt(std::move(new_body));
    }
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.VectorizeLoop");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def(
      "tl.transform.VectorizeLoop",
      [](bool enable_vectorize) { return VectorizeLoop(enable_vectorize); });
}

} // namespace tl
} // namespace tvm
