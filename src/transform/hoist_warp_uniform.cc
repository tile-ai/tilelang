/*!
 * \file hoist_warp_uniform.cc
 * \brief Simple Constant folding and LICM for make_warp_uniform.
 */

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "op/builtin.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

// Hoisting `make_warp_uniform(arg)` out of a loop is safe if:
//   1. `arg` is loop-invariant (all referenced vars are free outside the loop),
//   2. `arg` is safe to execute speculatively: pure (no side effects) and
//   cannot trap (no buffer loads or potentially trapping integer div/mod).
//   **Note that** this is consistent with LLVM's
//   `isSafeToSpeculativelyExecute`.
bool IsLoopInvariant(const PrimExpr &arg, const VarSet &free_vars) {
  auto IsSafeDivisor = [](DataType dtype, const PrimExpr &expr) {
    const auto *imm = expr.as<IntImmNode>();
    if (imm == nullptr)
      return false;

    const int64_t value = imm->value;
    // Division by zero may trap.
    if (value == 0)
      return false;
    // Signed INT_MIN / -1 may trap.
    if (dtype.is_int() && value == -1)
      return false;

    return true;
  };

  if (SideEffect(arg) > CallEffectKind::kPure)
    return false;

  if (UsesVar(arg, [&](const VarNode *v) {
        return !free_vars.count(GetRef<Var>(v));
      }))
    return false;

  bool safe = true;
  PostOrderVisit(arg, [&](const ObjectRef &node) {
    if (node.as<BufferLoadNode>()) {
      // Buffer accesses may be out of bounds and trap.
      safe = false;
    } else if (const auto *op = node.as<DivNode>()) {
      if ((op->dtype.is_int() || op->dtype.is_uint()) &&
          !IsSafeDivisor(op->dtype, op->b))
        safe = false;
    } else if (const auto *op = node.as<ModNode>()) {
      if (!IsSafeDivisor(op->dtype, op->b))
        safe = false;
    } else if (const auto *op = node.as<FloorDivNode>()) {
      if (!IsSafeDivisor(op->dtype, op->b))
        safe = false;
    } else if (const auto *op = node.as<FloorModNode>()) {
      if (!IsSafeDivisor(op->dtype, op->b))
        safe = false;
    }
  });
  return safe;
}

class WarpUniformHoister : public StmtExprMutator {
public:
  static PrimFunc Rewrite(PrimFunc func) {
    WarpUniformHoister hoister;
    PrimFuncNode *fptr = func.CopyOnWrite();
    fptr->body = hoister(std::move(fptr->body));
    return func;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    PrimExpr expr = StmtExprMutator::VisitExpr_(op);
    const auto *call = expr.as<CallNode>();
    if (!call || !call->op.same_as(tl::make_warp_uniform()) ||
        call->args.size() != 1)
      return expr;

    const PrimExpr &arg = call->args[0];
    if (arg->IsInstance<IntImmNode>() || arg->IsInstance<FloatImmNode>())
      return arg;

    for (LoopScope &scope : loop_stack_) {
      if (!IsLoopInvariant(arg, scope.free_vars))
        continue;
      auto [it, inserted] = scope.hoisted.emplace(arg, Var());
      if (inserted) {
        it->second = Var("warp_uniform", call->dtype);
        scope.binds.push_back(Bind(it->second, GetRef<Call>(call)));
      }
      return it->second;
    }

    return expr;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    LoopScope scope;
    for (const Var &v : UndefinedVars(GetRef<Stmt>(op), Array<Var>{}))
      scope.free_vars.insert(v);

    loop_stack_.push_back(std::move(scope));
    Stmt stmt = StmtExprMutator::VisitStmt_(op);
    Array<Stmt> binds = std::move(loop_stack_.back().binds);
    loop_stack_.pop_back();

    binds.push_back(stmt);
    return SeqStmt::Flatten(binds);
  }

private:
  struct LoopScope {
    VarSet free_vars;
    std::unordered_map<PrimExpr, Var, StructuralHash, StructuralEqual> hoisted;
    Array<Stmt> binds;
  };

  std::vector<LoopScope> loop_stack_;
};

} // namespace

PrimFunc HoistWarpUniform(PrimFunc func) {
  return WarpUniformHoister::Rewrite(std::move(func));
}

namespace transform {

using namespace tirx::transform;

Pass HoistWarpUniform() {
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    return ::tvm::tl::HoistWarpUniform(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.HoistWarpUniform", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.HoistWarpUniform", HoistWarpUniform);
}

} // namespace transform

} // namespace tl
} // namespace tvm
