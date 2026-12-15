/*!
 * \file lower_cpu_atomics.cc
 * \brief Lower `tl.atomic_*_elem_op` intrinsics to plain serial
 *        read-modify-write for CPU targets.
 *
 * CPU execution is serial, so an atomic update degenerates to a plain
 * read-modify-write: `dst = dst <op> value`, with `return_prev` yielding the
 * value stored before the update. `memory_order` arguments are accepted and
 * ignored (there is no memory ordering semantics without concurrency); when
 * CPU gains thread-level parallelism this pass (together with
 * src/cpu/op/atomic_rmw.h for the tile-region path) is the single place to
 * switch to `__atomic_*` / `std::atomic_ref`.
 *
 * The pass runs on the CPU pipeline right after LowerTileOp (tile-region
 * atomics are already lowered to plain RMW loops by src/cpu/op/atomic_add.cc
 * and atomic_reduce.cc) and before LegalizeVectorizedLoop /
 * LegalizeSafeMemoryAccess / LowerAccessPtr, so every downstream pass and
 * both CPU codegens only ever see plain TensorLoad/TensorStore.
 */

#include "op/builtin.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

/// Kind of an atomic read-modify-write elem op.
enum class AtomicRMWKind { kAdd, kMax, kMin, kOr, kStore, kAddVec };

struct AtomicRMWOp {
  AtomicRMWKind kind;
  int lanes;         ///< 1 for scalar ops, 2/4 for kAddVec
  bool returns_prev; ///< `_ret` variants return the pre-update value
};

/// Match all 12 side-effect atomic elem ops (everything but atomic_load).
std::optional<AtomicRMWOp> MatchAtomicRMWOp(const Expr &op) {
  if (op.same_as(atomic_add_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kAdd, 1, false};
  if (op.same_as(atomic_add_ret_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kAdd, 1, true};
  if (op.same_as(atomic_max_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kMax, 1, false};
  if (op.same_as(atomic_max_ret_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kMax, 1, true};
  if (op.same_as(atomic_min_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kMin, 1, false};
  if (op.same_as(atomic_min_ret_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kMin, 1, true};
  if (op.same_as(atomic_or_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kOr, 1, false};
  if (op.same_as(atomic_store_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kStore, 1, false};
  if (op.same_as(atomic_addx2_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kAddVec, 2, false};
  if (op.same_as(atomic_addx4_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kAddVec, 4, false};
  if (op.same_as(atomic_addx2_ret_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kAddVec, 2, true};
  if (op.same_as(atomic_addx4_ret_elem_op()))
    return AtomicRMWOp{AtomicRMWKind::kAddVec, 4, true};
  return std::nullopt;
}

/// Tensor and element indices recovered from a `tl.access_ptr` argument.
struct AtomicAccess {
  tirx::TensorVar buffer{ffi::UnsafeInit{}};
  Array<PrimExpr> indices;
};

PrimExpr MakeRMWCombine(AtomicRMWKind kind, const PrimExpr &old,
                        const PrimExpr &value) {
  switch (kind) {
  case AtomicRMWKind::kAdd:
  case AtomicRMWKind::kAddVec:
    return old + value;
  case AtomicRMWKind::kMax:
    return prim::Max(old, value);
  case AtomicRMWKind::kMin:
    return prim::Min(old, value);
  case AtomicRMWKind::kOr:
    return tvm::bitwise_or(old, value);
  case AtomicRMWKind::kStore:
    return value;
  }
  LOG(FATAL) << "Unreachable atomic RMW kind";
  return old;
}

PrimExpr CastIfNeeded(PrimType dtype, const PrimExpr &value) {
  return value.ty() == dtype ? value : prim::cast(value, dtype);
}

void AppendFlattened(const Stmt &stmt, Array<Stmt> *out) {
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const Stmt &s : seq->seq) {
      AppendFlattened(s, out);
    }
  } else {
    out->push_back(stmt);
  }
}

class CPUAtomicRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Rewrite(tirx::Function func) {
    if (!func.defined() || !func->body.defined()) {
      return func;
    }
    auto rewriter = ffi::make_object<CPUAtomicRewriter>();
    auto body_res = rewriter->Mutate(
        func->body,
        func.unique() ? ffi::InplaceMode::kAllow : ffi::InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return func;
  }

  // A `return_prev` rewrite records (Bind of the old value, RMW store) pairs
  // while visiting expressions; each statement is wrapped so that the pairs
  // execute before the original statement:
  //   SeqStmt(Bind(old, TensorLoad(dst, idx)),
  //           TensorStore(dst, idx, old <op> v),
  //           <stmt using old>)
  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) final {
    if (input.as<StmtObj>() != nullptr && input.as<SeqStmtObj>() == nullptr) {
      std::vector<Stmt> outer_prefix = std::move(pending_prefix_);
      pending_prefix_.clear();

      UnchangedOr<Any> result = StmtExprMutator::Mutate(input, inplace_mode);
      if (!pending_prefix_.empty()) {
        Stmt stmt = result.IsUnchanged()
                        ? input.cast<Stmt>()
                        : std::move(result).ValueUnchecked().cast<Stmt>();
        Array<Stmt> flat;
        flat.reserve(pending_prefix_.size() + 1);
        for (const Stmt &s : pending_prefix_) {
          AppendFlattened(s, &flat);
        }
        AppendFlattened(stmt, &flat);
        pending_prefix_ = std::move(outer_prefix);
        return Any(Stmt(SeqStmt(std::move(flat))));
      }

      pending_prefix_ = std::move(outer_prefix);
      return result;
    }
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    Array<Stmt> new_seq;
    new_seq.reserve(op->seq.size());
    bool changed = false;
    for (const Stmt &elem : op->seq) {
      auto res = Mutate(elem, inplace_mode);
      if (!res.UnchangedOrSameAs(elem)) {
        changed = true;
        AppendFlattened(std::move(res).ValueUnchecked(), &new_seq);
      } else {
        new_seq.push_back(elem);
      }
    }
    if (!changed) {
      return ffi::Unchanged();
    }
    return SeqStmt(std::move(new_seq), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    // Statement position: the result (if any) is discarded, so `_ret`
    // variants lower to the same plain RMW as their base op.
    if (const auto *call = op->value.as<CallObj>()) {
      if (std::optional<AtomicRMWOp> rmw = MatchAtomicRMWOp(call->op)) {
        return LowerStmtAtomic(*call, *rmw);
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    if (op->op.same_as(atomic_load_elem_op())) {
      // Pure read on a serial target.
      AtomicAccess access = ParseAtomicAccessPtr(op->args[0], "atomic_load");
      return Expr(TensorLoad(access.buffer, MutateIndices(access.indices)));
    }
    if (std::optional<AtomicRMWOp> rmw = MatchAtomicRMWOp(op->op)) {
      ICHECK(rmw->returns_prev)
          << "CPU atomic lowering: " << op->op
          << " has no return value and cannot appear in expression position; "
             "use it as a standalone statement.";
      ICHECK(rmw->lanes == 1)
          << "CPU atomic lowering: atomic_addx" << rmw->lanes
          << " with return_prev=True is not supported on CPU (the previous "
             "vector value cannot be represented without TIR vector "
             "construction); drop return_prev or use scalar atomic_add.";
      return Expr(RewriteRetAtomic(*op, *rmw));
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

private:
  AtomicAccess ParseAtomicAccessPtr(const Expr &ptr, const char *role) {
    const auto *call = ptr.as<CallObj>();
    ICHECK(call != nullptr && call->op.same_as(tl::access_ptr()))
        << "CPU atomic lowering expects the " << role
        << " argument to be a tl.access_ptr call, but got: " << ptr;
    const auto *load = call->args[0].as<TensorLoadObj>();
    ICHECK(load != nullptr)
        << "CPU atomic lowering expects the tl.access_ptr base of " << role
        << " to be a TensorLoad, but got: " << call->args[0];
    return {load->source.as_or_throw<tirx::TensorVar>(), load->indices};
  }

  Array<PrimExpr> MutateIndices(const Array<PrimExpr> &indices) {
    Array<PrimExpr> mutated;
    mutated.reserve(indices.size());
    for (const PrimExpr &index : indices) {
      mutated.push_back(Mutate(index).ValueOrUnchanged(index));
    }
    return mutated;
  }

  // Indices of the k-th element of a vectorized (x2/x4) access: the vector
  // occupies consecutive elements along the last index (a slice `b[i, j:j+2]`
  // reaches here as its scalar minimum `j`, so plain `+ k` is the expansion).
  Array<PrimExpr> ElemIndices(Array<PrimExpr> indices, int k) {
    if (k == 0) {
      return indices;
    }
    PrimExpr last = indices.back();
    if (const auto *ramp = last.as<prim::RampObj>()) {
      indices.Set(indices.size() - 1,
                  ramp->base + MakeConst(ramp->base.ty(), k) * ramp->stride);
    } else {
      indices.Set(indices.size() - 1, last + MakeConst(last.ty(), k));
    }
    return indices;
  }

  // Expression position `_ret`: bind the pre-update value to a fresh var
  // (executed first), perform the RMW store, and evaluate to the old value.
  PrimExpr RewriteRetAtomic(const CallObj &call, const AtomicRMWOp &rmw) {
    AtomicAccess dst = ParseAtomicAccessPtr(call.args[0], "atomic dst");
    Array<PrimExpr> indices = MutateIndices(dst.indices);
    PrimExpr orig_val = call.args[1].as_or_throw<PrimExpr>();
    PrimExpr value = CastIfNeeded(dst.buffer.dtype(),
                                  Mutate(orig_val).ValueOrUnchanged(orig_val));

    TensorLoad old_load(dst.buffer, indices);
    PrimVar old_var("atomic_old_" + std::to_string(atomic_old_counter_++),
                    old_load.ty());
    pending_prefix_.push_back(Bind(old_var, old_load));
    pending_prefix_.push_back(TensorStore(
        dst.buffer, indices, MakeRMWCombine(rmw.kind, old_var, value)));
    return old_var;
  }

  Stmt LowerStmtAtomic(const CallObj &call, const AtomicRMWOp &rmw) {
    AtomicAccess dst = ParseAtomicAccessPtr(call.args[0], "atomic dst");

    if (rmw.kind == AtomicRMWKind::kAddVec) {
      // args = (dst access_ptr, value access_ptr): expand to per-element RMW.
      AtomicAccess src = ParseAtomicAccessPtr(call.args[1], "atomic_addx");
      Array<Stmt> stores;
      stores.reserve(rmw.lanes);
      for (int k = 0; k < rmw.lanes; ++k) {
        Array<PrimExpr> dst_indices =
            MutateIndices(ElemIndices(dst.indices, k));
        Array<PrimExpr> src_indices =
            MutateIndices(ElemIndices(src.indices, k));
        PrimExpr elem = CastIfNeeded(dst.buffer.dtype(),
                                     TensorLoad(src.buffer, src_indices));
        stores.push_back(
            TensorStore(dst.buffer, dst_indices,
                        TensorLoad(dst.buffer, dst_indices) + elem));
      }
      if (stores.size() == 1) {
        return stores[0];
      }
      return SeqStmt(std::move(stores));
    }

    // Scalar forms: args = (ptr, value[, memory_order]); the optional
    // trailing memory_order id is intentionally ignored on a serial target.
    Array<PrimExpr> indices = MutateIndices(dst.indices);
    PrimExpr orig_val = call.args[1].as_or_throw<PrimExpr>();
    PrimExpr value = CastIfNeeded(dst.buffer.dtype(),
                                  Mutate(orig_val).ValueOrUnchanged(orig_val));
    return TensorStore(
        dst.buffer, indices,
        MakeRMWCombine(rmw.kind, TensorLoad(dst.buffer, indices), value));
  }

  int atomic_old_counter_ = 0;
  // Bind/Store prefix statements recorded by `return_prev` rewrites, spliced
  // before the enclosing statement by Mutate.
  std::vector<Stmt> pending_prefix_;
};

} // namespace

namespace transform {

tvm::transform::Pass LowerCPUAtomics() {
  auto pass_func = [](tirx::Function f, IRModule m,
                      tvm::transform::PassContext ctx) -> tirx::Function {
    (void)m;
    (void)ctx;
    return CPUAtomicRewriter::Rewrite(std::move(f));
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0,
                                             "tl.LowerCPUAtomics");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cpu.transform.LowerCPUAtomics", LowerCPUAtomics);
}

} // namespace transform

} // namespace tl
} // namespace tvm
