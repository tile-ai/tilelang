/*!
 * \file lower_cpu_atomics.cc
 * \brief Lower CPU atomic intrinsics to LLVM atomic add or serial RMW.
 */

#include "support/check.h"
#include <tvm/ir/cast.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cpu/op/atomic_rmw.h"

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
std::optional<AtomicRMWOp> MatchAtomicRMWOp(const ObjectRef &op) {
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

PrimExpr MakeRMWCombine(AtomicRMWKind kind, const PrimExpr &old,
                        const PrimExpr &value) {
  switch (kind) {
  case AtomicRMWKind::kAdd:
  case AtomicRMWKind::kAddVec:
    return old + value;
  case AtomicRMWKind::kMax:
    return Max(old, value);
  case AtomicRMWKind::kMin:
    return Min(old, value);
  case AtomicRMWKind::kOr:
    return old | value;
  case AtomicRMWKind::kStore:
    return value;
  }
  LOG(FATAL) << "Unreachable atomic RMW kind";
  return PrimExpr();
}

PrimExpr CastIfNeeded(DataType dtype, const PrimExpr &value) {
  return value->dtype == dtype ? value : Cast(dtype, value);
}

class CPUAtomicRewriter : public StmtExprMutator {
public:
  CPUAtomicRewriter(bool supports_llvm_add, bool defer_llvm_add)
      : supports_llvm_add_(supports_llvm_add), defer_llvm_add_(defer_llvm_add) {
  }

  static PrimFunc Rewrite(PrimFunc func, bool defer_llvm_add) {
    if (!func.defined() || !func->body.defined()) {
      return func;
    }
    auto target = func->GetAttr<Target>(tvm::attr::kTarget);
    CPUAtomicRewriter rewriter(
        target && cpu::TargetSupportsLLVMAtomicAdd(target.value()),
        defer_llvm_add);
    PrimFuncNode *n = func.CopyOnWrite();
    n->body = rewriter(std::move(n->body));
    return func;
  }

  // A `return_prev` rewrite records (Bind of the old value, RMW store) pairs
  // while visiting expressions; each statement is wrapped so that the pairs
  // execute before the original statement:
  //   SeqStmt(Bind(old, BufferLoad(dst, idx)),
  //           BufferStore(dst, old <op> v, idx),
  //           <stmt using old>)
  // Bind has no body: the variable is visible in the subsequent statements
  // of the enclosing SeqStmt, so the old value is read before the store.
  Stmt VisitStmt(const Stmt &stmt) final {
    std::vector<Stmt> outer_prefix = std::move(pending_prefix_);
    pending_prefix_.clear();

    Stmt result = StmtExprMutator::VisitStmt(stmt);

    if (!pending_prefix_.empty()) {
      pending_prefix_.push_back(result);
      result = SeqStmt::Flatten(pending_prefix_);
    }

    pending_prefix_ = std::move(outer_prefix);
    return result;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    // Statement position: the result (if any) is discarded, so `_ret`
    // variants lower to the same plain RMW as their base op.
    if (const auto *call = op->value.as<CallNode>()) {
      if (std::optional<AtomicRMWOp> rmw = MatchAtomicRMWOp(call->op)) {
        if (auto add = TryLLVMAtomicAdd(*call, true)) {
          return Evaluate(*add);
        }
        return LowerStmtAtomic(*call, *rmw);
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(atomic_load_elem_op())) {
      // Pure read on a serial target.
      BufferLoad access = ParseAtomicAccessPtr(op->args[0], "atomic_load");
      return VisitExpr(access);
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
      if (auto add = TryLLVMAtomicAdd(*op, false)) {
        return *add;
      }
      return RewriteRetAtomic(*op, *rmw);
    }
    return StmtExprMutator::VisitExpr_(op);
  }

private:
  std::optional<PrimExpr> TryLLVMAtomicAdd(const CallNode &call,
                                           bool statement) {
    if (!supports_llvm_add_) {
      return std::nullopt;
    }
    auto dst = cpu::MatchLLVMAtomicAdd(call);
    if (!dst) {
      return std::nullopt;
    }
    BufferLoad load = dst.value();
    if (defer_llvm_add_) {
      // Keep operand loads separate from the destination bounds guard. For
      // expression calls, keep bindings inside their evaluation context.
      std::vector<Bind> bindings;
      auto visit_operand = [&](const PrimExpr &operand) {
        size_t prefix_start = pending_prefix_.size();
        PrimExpr value = VisitExpr(operand);
        if (!bindings.empty() && pending_prefix_.size() != prefix_start) {
          // A serial fallback emitted statements for this operand. Evaluate
          // earlier operands before those statements instead of in a later Let.
          pending_prefix_.insert(pending_prefix_.begin() + prefix_start,
                                 bindings.begin(), bindings.end());
          bindings.clear();
        }
        return value;
      };
      auto bind = [&](const char *name, PrimExpr value) {
        Var var(name, value.dtype());
        Bind binding(var, value);
        if (statement) {
          pending_prefix_.push_back(binding);
        } else {
          bindings.push_back(binding);
        }
        return var;
      };
      auto indices = load->indices.Map([&](const PrimExpr &index) -> PrimExpr {
        PrimExpr value = visit_operand(index);
        if (SideEffect(value) > CallEffectKind::kPure) {
          return bind("atomic_index", value);
        }
        return value;
      });
      load.CopyOnWrite()->indices = std::move(indices);
      Call ptr = Downcast<Call>(call.args[0]);
      ptr.CopyOnWrite()->args.Set(0, load);
      Array<PrimExpr> args = call.args;
      args.Set(0, ptr);
      args.Set(1, bind("atomic_value", visit_operand(args[1])));
      PrimExpr result =
          Call(call.dtype, call.op, args, call.annotations, call.span);
      for (auto it = bindings.rbegin(); it != bindings.rend(); ++it) {
        result = Let((*it)->var, (*it)->value, result);
      }
      return result;
    }
    load.CopyOnWrite()->indices = BindRMWIndices(load->indices);
    auto address = Call(DataType::Handle(), builtin::address_of(), {load});
    auto delta = CastIfNeeded(load.dtype(), VisitExpr(call.args[1]));
    return Call(load.dtype(), builtin::atomic_add(), {address, delta});
  }

  BufferLoad ParseAtomicAccessPtr(const PrimExpr &ptr, const char *role) {
    const auto *call = ptr.as<CallNode>();
    ICHECK(call != nullptr && call->op.same_as(tl::access_ptr()))
        << "CPU atomic lowering expects the " << role
        << " argument to be a tl.access_ptr call, but got: " << ptr;
    const auto *load = call->args[0].as<BufferLoadNode>();
    ICHECK(load != nullptr)
        << "CPU atomic lowering expects the tl.access_ptr base of " << role
        << " to be a BufferLoad, but got: " << call->args[0];
    return GetRef<BufferLoad>(load);
  }

  Array<PrimExpr> BindRMWIndices(const Array<PrimExpr> &indices) {
    Array<PrimExpr> mutated;
    mutated.reserve(indices.size());
    for (const PrimExpr &index : indices) {
      PrimExpr value = VisitExpr(index);
      if (SideEffect(value) > CallEffectKind::kPure) {
        Var var("atomic_index", value.dtype());
        pending_prefix_.push_back(Bind(var, value));
        value = var;
      }
      mutated.push_back(value);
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
    if (const auto *ramp = last.as<RampNode>()) {
      indices.Set(indices.size() - 1,
                  ramp->base + make_const(ramp->base->dtype, k) * ramp->stride);
    } else {
      indices.Set(indices.size() - 1, last + make_const(last->dtype, k));
    }
    return indices;
  }

  PrimExpr VisitRMWValue(const PrimExpr &operand, DataType dtype) {
    PrimExpr value = CastIfNeeded(dtype, VisitExpr(operand));
    if (SideEffect(value) > CallEffectKind::kReadState) {
      // A nested update can change the destination before this RMW reads it.
      Var var("atomic_value", dtype);
      pending_prefix_.push_back(Bind(var, value));
      return var;
    }
    return value;
  }

  // Expression position `_ret`: bind the pre-update value to a fresh var
  // (executed first), perform the RMW store, and evaluate to the old value.
  PrimExpr RewriteRetAtomic(const CallNode &call, const AtomicRMWOp &rmw) {
    BufferLoad dst = ParseAtomicAccessPtr(call.args[0], "atomic dst");
    Array<PrimExpr> indices = BindRMWIndices(dst->indices);
    PrimExpr value = VisitRMWValue(call.args[1], dst->buffer->dtype);

    BufferLoad old_load(dst->buffer, indices);
    Var old_var("atomic_old_" + std::to_string(atomic_old_counter_++),
                old_load->dtype);
    pending_prefix_.push_back(Bind(old_var, old_load));
    pending_prefix_.push_back(BufferStore(
        dst->buffer, MakeRMWCombine(rmw.kind, old_var, value), indices));
    return old_var;
  }

  Stmt LowerStmtAtomic(const CallNode &call, const AtomicRMWOp &rmw) {
    BufferLoad dst = ParseAtomicAccessPtr(call.args[0], "atomic dst");

    if (rmw.kind == AtomicRMWKind::kAddVec) {
      // args = (dst access_ptr, value access_ptr): expand to per-element RMW.
      BufferLoad src = ParseAtomicAccessPtr(call.args[1], "atomic_addx");
      Array<PrimExpr> dst_base = BindRMWIndices(dst->indices);
      Array<PrimExpr> src_base = BindRMWIndices(src->indices);
      std::vector<Stmt> stores;
      for (int k = 0; k < rmw.lanes; ++k) {
        Array<PrimExpr> dst_indices = ElemIndices(dst_base, k);
        Array<PrimExpr> src_indices = ElemIndices(src_base, k);
        PrimExpr elem = CastIfNeeded(dst->buffer->dtype,
                                     BufferLoad(src->buffer, src_indices));
        stores.push_back(BufferStore(
            dst->buffer, BufferLoad(dst->buffer, dst_indices) + elem,
            dst_indices));
      }
      return SeqStmt::Flatten(stores);
    }

    // Scalar forms: args = (ptr, value[, memory_order]); the optional
    // trailing memory_order id is intentionally ignored on a serial target.
    Array<PrimExpr> indices = BindRMWIndices(dst->indices);
    PrimExpr value = VisitRMWValue(call.args[1], dst->buffer->dtype);
    return BufferStore(
        dst->buffer,
        MakeRMWCombine(rmw.kind, BufferLoad(dst->buffer, indices), value),
        indices);
  }

  bool supports_llvm_add_;
  bool defer_llvm_add_;
  int atomic_old_counter_ = 0;
  // Bind/Store prefix statements recorded by `return_prev` rewrites, spliced
  // before the enclosing statement by VisitStmt.
  std::vector<Stmt> pending_prefix_;
};

} // namespace

namespace transform {

tvm::transform::Pass LowerCPUAtomics(bool defer_llvm_add) {
  auto pass_func = [defer_llvm_add](PrimFunc f, const IRModule &m,
                                    const tvm::transform::PassContext &ctx) {
    return CPUAtomicRewriter::Rewrite(std::move(f), defer_llvm_add);
  };
  return tvm::tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                                  "tl.LowerCPUAtomics", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cpu.transform.LowerCPUAtomics", LowerCPUAtomics);
}

} // namespace transform

} // namespace tl
} // namespace tvm
