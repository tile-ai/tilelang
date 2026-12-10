/*!
 * \file normalize_control_flow_for_schedule.cc
 * \brief Normalize control flow ahead of AutoSchedule.
 *
 * Three rewrites, applied in this order:
 *   1. while-rewrite: `while cond: BODY` becomes a bounded serial for loop
 *      `for w in range(0, 3): if (not cond): T.loop_break(); BODY`, tagged with
 * a `synthetic_while` annotation. This lets AutoSchedule's For->ControlNode
 *      machinery software-pipeline / multi-buffer the while body.
 * RestoreWhileLoops turns the tagged for back into `while(true)` after
 * scheduling.
 *   2. if-condition-extract: hoist any complex `if` condition (including the
 *      `not cond` guard introduced above) into a temporary Bind variable so
 *      AutoSchedule sees a flat scalar, while keeping the if-then-else as a
 * single node (both branches preserved).
 *   3. loop-bound-extract: hoist serial/unrolled loop min, extent, and step
 *      expressions that access buffers into preceding Bind statements. This
 *      preserves their evaluate-on-entry semantics and gives dependency and
 *      lifetime analysis an ordinary Task endpoint for each access.
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <string>
#include <utility>

#include "ascend/transform/auto_schedule/kernel_rewriter.h"
#include "ascend/transform/auto_schedule/scheduled_tir.h"
#include "ascend/transform/auto_schedule/task_analysis.h"
#include "op/builtin.h"
#include "support/check.h"
#include "support/tirx_compat.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ascend;
using namespace ffi;

namespace {

inline SeqStmt FlattenStmts(ffi::Array<Stmt> statements) {
  ffi::Array<Stmt> flat;
  flat.reserve(statements.size());
  for (const Stmt &stmt : statements) {
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const Stmt &sub : seq->seq) {
        flat.push_back(sub);
      }
    } else {
      flat.push_back(stmt);
    }
  }
  return SeqStmt(std::move(flat));
}

}  // namespace

class ControlFlowNormalizer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static SeqStmt Rewrite(const SeqStmt &body) {
    auto rewriter = ffi::make_object<ControlFlowNormalizer>();
    Stmt out = rewriter->Mutate(body, ffi::InplaceMode::kDisallow)
                   .ValueOrUnchanged(Stmt(body));
    if (auto seq = out.as<SeqStmt>()) {
      return seq.value();
    }
    return SeqStmt({std::move(out)});
  }

  ControlFlowNormalizer() = default;

private:
  // counter to generate unique name for each IfStmt
  int counter_ = 0;
  // counter to generate unique loop var for each rewritten while
  int while_counter_ = 0;
  // counter to generate unique snapshots for buffer-dependent loop bounds
  int loop_bound_counter_ = 0;

  //! \brief Check if the expression is a simple variable.
  bool IsSimpleVar(const PrimExpr &expr) {
    return expr.as<VarObj>() != nullptr;
  }

  static int64_t Gcd(int64_t a, int64_t b) {
    while (b != 0) {
      int64_t t = a % b;
      a = b;
      b = t;
    }
    return a;
  }

  // Largest `num_stages` annotation among For loops inside `stmt` (default 1).
  static int64_t MaxNumStages(const Stmt &stmt) {
    int64_t max_stages = 1;
    ffi::StructuralWalk<ffi::WalkOrder::kPostOrder>(
        stmt, [&](const ForObj *for_node) -> ffi::Expected<ffi::WalkResult> {
          if (auto ns = tl::TryGetIntAnnotation(for_node->annotations,
                                                "num_stages")) {
            max_stages = std::max<int64_t>(max_stages, *ns);
          }
          return ffi::WalkResult::Advance();
        });
    return max_stages;
  }

  // while cond: BODY  ->  for w in range(0, W): { if (not cond) loop_break();
  // BODY } The guard is routed back through Mutate so the If visitor
  // below hoists `not cond` into a Bind variable.
  //
  // Extent W = max(2, lcm(1..max_num_stages_in_body)):
  //  - W never enters a buffer's version/flag subscript directly (the outermost
  //    loop var's extent is a discarded final multiplier in
  //    CalculateIterationCount). It does become the coefficient stride for any
  //    loop enclosing this while. Choosing W = lcm(1..max_num_stages) makes the
  //    stride M_inner * W divisible by every possible num_versions
  //    (num_versions
  //    <= num_stages <= max_num_stages), so an *enclosing* real for's loop var
  //    vanishes from the while-body version subscripts after Simplify. This
  //    keeps the while body's indices self-contained, so RestoreWhileLoops can
  //    safely substitute w:=0.
  //  - W >= 2 guarantees the cross-iteration dependency analysis sees a
  //  distinct
  //    producer/consumer iteration (w_c > w_p) for while-level dependencies.
  // num_stages is left unset (=1) so the synthetic for is not itself pipelined.
  ffi::UnchangedOr<Stmt> Mutate_(const WhileObj *op,
                                 ffi::InplaceMode mode) final {
    PrimVar loop_var("__while_w_" + std::to_string(while_counter_++),
                     PrimType::Int(32));
    SeqStmt visited_body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
    int64_t max_stages = MaxNumStages(visited_body);
    int64_t extent = 1;
    for (int64_t m = 1; m <= max_stages; ++m) {
      extent = extent / Gcd(extent, m) * m;
    }
    extent = std::max<int64_t>(extent, 2);
    SeqStmt body{ffi::UnsafeInit{}};
    if (prim::IsOne(op->condition)) {
      body = visited_body;
    } else {
      Stmt raw_guard = If(
          prim::Not(op->condition),
          SeqStmt({Evaluate(Call(PrimType::Void(), tl::loop_break(), {}))}),
          std::nullopt);
      Stmt guard = Mutate(raw_guard, mode).ValueOrUnchanged(raw_guard);
      body = FlattenStmts({guard, visited_body});
    }
    ffi::Map<ffi::String, ffi::Any> annotations;
    annotations.Set("synthetic_while", IntImm::Int64(1));
    return Stmt(For(loop_var, IntImm::Int32(0), IntImm::Int32(extent),
                    IntImm::Int32(1), ForKind::kDefault, std::move(body),
                    std::move(annotations), op->loc));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const IfObj *op,
                                 ffi::InplaceMode mode) final {
    PrimExpr condition =
        Mutate(op->condition, mode).ValueOrUnchanged(op->condition);
    SeqStmt then_case =
        Mutate(op->then_case, mode).ValueOrUnchanged(op->then_case);
    ffi::Optional<SeqStmt> else_case =
        Mutate(op->else_case, mode).ValueOrUnchanged(op->else_case);

    if (IsSimpleVar(condition) ||
        (!HasTaskBufferAccess(Evaluate(condition)) &&
         SideEffect(Expr(condition)) <= CallEffectKind::kPure)) {
      // The condition is already a simple variable or a pure scalar
      // expression; keep the if as-is.
      if (condition.same_as(op->condition) &&
          then_case.same_as(op->then_case) &&
          else_case.same_as(op->else_case)) {
        return ffi::Unchanged();
      }
      return Stmt(If(std::move(condition), std::move(then_case),
                     std::move(else_case), op->loc));
    }

    // Extract the complex condition into a temporary bind variable so its
    // value is computed once and consumers see a flat var, but keep the
    // if-then-else as a single node. The initial scheduled-TIR builder handles
    // both branches natively.
    std::string var_name = "__cond_" + std::to_string(counter_++);
    PrimVar cond_var(var_name, PrimType::Bool());
    Stmt new_if = If(cond_var, std::move(then_case), std::move(else_case),
                     op->loc);
    return Stmt(SeqStmt({Bind(cond_var, std::move(condition)), std::move(new_if)},
                        op->loc));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                                 ffi::InplaceMode mode) final {
    ffi::Array<Stmt> seq;
    seq.reserve(op->seq.size());
    for (const Stmt &stmt : op->seq) {
      Stmt new_stmt = Mutate(stmt, mode).ValueOrUnchanged(stmt);
      if (const auto *seq_node = new_stmt.as<SeqStmtObj>()) {
        seq.insert(seq.end(), seq_node->seq.begin(), seq_node->seq.end());
      } else {
        seq.push_back(std::move(new_stmt));
      }
    }
    return Stmt(SeqStmt(std::move(seq), op->loc));
  }

  // Only descend through the same spine AutoSchedule's IRStructure tree walks:
  // default/unrolled ControlNode loops. The callback runs this visitor on
  // tilelang_root's body. Everything else (Parallel / Vectorized loops,
  // SIMT_VF / SIMD_VF / user blocks) becomes an opaque TaskNode leaf that is
  // never scheduled, so a
  // `while` nested inside it must NOT be rewritten (codegen emits it verbatim)
  // and its conditions need no extraction. This mirrors the TaskNode leaf
  // boundaries.
  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    if (op->kind != ForKind::kDefault && op->kind != ForKind::kUnrolled) {
      return ffi::Unchanged();
    }

    PrimExpr begin = Mutate(op->begin, mode).ValueOrUnchanged(op->begin);
    PrimExpr end = Mutate(op->end, mode).ValueOrUnchanged(op->end);
    PrimExpr step = Mutate(op->step, mode).ValueOrUnchanged(op->step);
    SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);

    ffi::Array<Stmt> sequence;
    auto snapshot_buffer_access = [&](PrimExpr expr) {
      if (!HasTaskBufferAccess(Evaluate(expr))) {
        return expr;
      }
      PrimVar snapshot("__loop_bound_" + std::to_string(loop_bound_counter_++),
                       expr.ty().as_or_throw<PrimType>());
      sequence.push_back(Bind(snapshot, std::move(expr)));
      return PrimExpr(snapshot);
    };
    begin = snapshot_buffer_access(std::move(begin));
    end = snapshot_buffer_access(std::move(end));
    step = snapshot_buffer_access(std::move(step));

    if (sequence.empty() && begin.same_as(op->begin) &&
        end.same_as(op->end) && step.same_as(op->step) &&
        body.same_as(op->body)) {
      return ffi::Unchanged();
    }
    For loop(op->var, std::move(begin), std::move(end), std::move(step),
             op->kind, std::move(body), op->annotations, op->loc);
    if (sequence.empty()) {
      return Stmt(std::move(loop));
    }
    sequence.push_back(std::move(loop));
    return Stmt(FlattenStmts(std::move(sequence)));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    if (op->op.same_as(tl::region_op::code_block()) &&
        !op->attrs->dict.Get(tl::kBlockNameAttr).has_value()) {
      return StmtExprMutator::Mutate_(op, mode);
    }
    if (IsScheduleGuardRegion(op)) {
      return StmtExprMutator::Mutate_(op, mode);
    }
    return ffi::Unchanged();
  }
};

using namespace tirx::transform;
tvm::transform::Pass NormalizeControlFlowForSchedule() {
  auto pass_func = [=](tirx::Function f, const IRModule &m,
                       const PassContext &ctx) {
    (void)m;
    (void)ctx;
    return RewriteTilelangKernels(
        std::move(f), "NormalizeControlFlowForSchedule",
        [](const TilelangKernelContext &context) {
          RegionStmt root = context.root;
          root.CopyOnWrite()->body =
              ControlFlowNormalizer::Rewrite(root->body);
          return root;
        },
        /*require_kernel=*/false);
  };
  return CreateFunctionPass(pass_func, 0,
                            "tl.NormalizeControlFlowForSchedule");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.NormalizeControlFlowForSchedule",
                        NormalizeControlFlowForSchedule);
}

} // namespace tl
} // namespace tvm
