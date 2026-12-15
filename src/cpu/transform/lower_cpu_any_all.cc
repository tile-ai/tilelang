/*!
 * \file tl/cpu/transform/lower_cpu_any_all.cc
 * \brief Lower logical any_of/all_of intrinsics to serial CPU loops.
 */

#include "op/builtin.h"
#include "op/utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/access_ptr_utils.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/memory_scope.h>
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

enum class LogicalKind { kAny, kAll };

std::optional<LogicalKind> MatchLogicalOp(const Expr &op) {
  if (op.same_as(Op::Get("tl.any_of"))) {
    return LogicalKind::kAny;
  }
  if (op.same_as(Op::Get("tl.all_of"))) {
    return LogicalKind::kAll;
  }
  return std::nullopt;
}

PrimExpr MakeTruthValue(const PrimExpr &value) {
  if (IsBoolType(value.ty())) {
    return value;
  }
  PrimExpr nonzero = value != MakeZero(value.ty());
  if (IsFloatType(value.ty())) {
    return prim::Or(nonzero, prim::isnan(value));
  }
  return nonzero;
}

bool IsDenseTensor(const tirx::TensorVar &tensor) {
  return tensor.ty()->HasDefaultLayout();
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

class CPUAnyAllRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Rewrite(tirx::Function func) {
    if (!func.defined() || !func->body.defined()) {
      return func;
    }
    auto rewriter = ffi::make_object<CPUAnyAllRewriter>();
    auto body_res = rewriter->Mutate(
        func->body,
        func.unique() ? ffi::InplaceMode::kAllow : ffi::InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return func;
  }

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

  UnchangedOr<Stmt> Mutate_(const WhileObj *op,
                            InplaceMode inplace_mode) final {
    in_while_condition_ = true;
    auto cond_res = Mutate(op->condition, inplace_mode);
    bool cond_unchanged = cond_res.UnchangedOrSameAs(op->condition);
    PrimExpr condition = std::move(cond_res).ValueOrUnchanged(op->condition);
    in_while_condition_ = false;

    std::vector<Stmt> condition_prefix = std::move(pending_condition_prefix_);
    pending_condition_prefix_.clear();
    auto body_res = Mutate(op->body, inplace_mode);
    bool body_unchanged = body_res.UnchangedOrSameAs(op->body);
    SeqStmt body = std::move(body_res).ValueOrUnchanged(op->body);
    if (condition_prefix.empty()) {
      if (cond_unchanged && body_unchanged) {
        return ffi::Unchanged();
      }
      return While(condition, body, op->loc);
    }

    Array<Stmt> new_body;
    new_body.reserve(condition_prefix.size() + 1 + body->seq.size());
    for (const Stmt &s : condition_prefix) {
      AppendFlattened(s, &new_body);
    }
    new_body.push_back(If(prim::Not(condition), SeqStmt({Break(op->loc)}),
                          std::nullopt, op->loc));
    for (const Stmt &s : body->seq) {
      new_body.push_back(s);
    }
    return While(IntImm::Bool(true), SeqStmt(std::move(new_body), op->loc),
                 op->loc);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    std::optional<LogicalKind> kind = MatchLogicalOp(op->op);
    if (!kind) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    ICHECK_EQ(op->args.size(), 2U)
        << "CPU any_of/all_of expects (access_ptr, extent)";
    const auto *access = op->args[0].as<CallObj>();
    ICHECK(access != nullptr && access->op.same_as(tl::access_ptr()))
        << "CPU any_of/all_of expects a tl.access_ptr source, got "
        << op->args[0];
    ICHECK_EQ(access->args.size(), 3U)
        << "tl.access_ptr expects (TensorLoad, extent, rw_mask)";

    auto visit_expr = [this](const PrimExpr &expr) {
      return this->Mutate(expr).ValueOrUnchanged(expr);
    };
    TensorLoad base_load =
        detail::VisitAccessPtrBase(access->args[0], visit_expr);
    tirx::TensorVar buffer = base_load->source.as_or_throw<tirx::TensorVar>();
    int ndim = static_cast<int>(buffer.shape().size());
    ICHECK_GT(ndim, 0) << "CPU any_of/all_of requires a non-scalar buffer";
    ICHECK_EQ(ndim, static_cast<int>(base_load->indices.size()))
        << "CPU any_of/all_of source indices must match buffer rank";
    ICHECK(IsDenseTensor(buffer))
        << "CPU any_of/all_of currently requires a densely packed buffer";
    ICHECK_EQ(buffer.dtype().lanes(), 1)
        << "CPU any_of/all_of requires scalar elements";

    PrimExpr orig_elems = op->args[1].as_or_throw<PrimExpr>();
    PrimExpr elems =
        Mutate(orig_elems, inplace_mode).ValueOrUnchanged(orig_elems);
    ICHECK(IsIntType(elems.ty()) || IsUIntType(elems.ty()))
        << "CPU any_of/all_of extent must be an integer, got " << elems.ty();

    bool is_any = kind.value() == LogicalKind::kAny;
    if (prim::IsZero(elems)) {
      return Expr(IntImm::Bool(!is_any));
    }

    int result_id = result_counter_++;
    runtime::MemoryScope local_scope = runtime::MemoryScope::Get("local");
    tirx::TensorVar result(
        "logical_result_" + std::to_string(result_id),
        TensorType({IntImm::Int32(1)}, PrimType::Bool(), local_scope));
    tirx::TensorVar index(
        "logical_index_" + std::to_string(result_id),
        TensorType({IntImm::Int32(1)}, elems.ty(), local_scope));
    PrimExpr zero_idx = IntImm::Int32(0);

    pending_prefix_.push_back(MakeAllocTensorStmt(result));
    pending_prefix_.push_back(
        TensorStore(result, {zero_idx}, IntImm::Bool(!is_any)));
    pending_prefix_.push_back(MakeAllocTensorStmt(index));
    pending_prefix_.push_back(
        TensorStore(index, {zero_idx}, MakeZero(elems.ty())));

    Array<PrimExpr> indices = base_load->indices;
    for (int d = ndim - 1; d >= 0; --d) {
      PrimExpr axis_index = TensorLoad(index, {zero_idx});
      for (int inner = d + 1; inner < ndim; ++inner) {
        PrimExpr dim_ext = buffer.shape()[inner];
        if (dim_ext.ty() != axis_index.ty()) {
          dim_ext = prim::cast(dim_ext, axis_index.ty());
        }
        axis_index = prim::FloorDiv(axis_index, dim_ext);
      }
      PrimExpr dim_d = buffer.shape()[d];
      if (dim_d.ty() != axis_index.ty()) {
        dim_d = prim::cast(dim_d, axis_index.ty());
      }
      axis_index = prim::FloorMod(axis_index, dim_d);
      PrimExpr base_idx = base_load->indices[d];
      if (axis_index.ty() != base_idx.ty()) {
        axis_index = prim::cast(axis_index, base_idx.ty());
      }
      indices.Set(d, base_idx + axis_index);
    }

    PrimExpr value = MakeTruthValue(TensorLoad(buffer, indices));
    PrimExpr stop_condition = is_any ? value : PrimExpr(prim::Not(value));
    PrimExpr continue_condition = TensorLoad(result, {zero_idx});
    if (is_any) {
      continue_condition = prim::Not(continue_condition);
    }
    auto make_scan = [&]() {
      Stmt stop = TensorStore(result, {zero_idx}, IntImm::Bool(is_any));
      Stmt advance =
          TensorStore(index, {zero_idx},
                      TensorLoad(index, {zero_idx}) + MakeOne(elems.ty()));
      return While(
          prim::And(TensorLoad(index, {zero_idx}) < elems, continue_condition),
          SeqStmt({If(stop_condition, SeqStmt({stop})), advance}));
    };
    if (in_while_condition_) {
      pending_condition_prefix_.push_back(
          TensorStore(result, {zero_idx}, IntImm::Bool(!is_any)));
      pending_condition_prefix_.push_back(
          TensorStore(index, {zero_idx}, MakeZero(elems.ty())));
      pending_condition_prefix_.push_back(make_scan());
    } else {
      pending_prefix_.push_back(make_scan());
    }
    return Expr(TensorLoad(result, {zero_idx}));
  }

private:
  int result_counter_ = 0;
  bool in_while_condition_ = false;
  std::vector<Stmt> pending_prefix_;
  std::vector<Stmt> pending_condition_prefix_;
};

} // namespace

namespace transform {

tvm::transform::Pass LowerCPUAnyAll() {
  auto pass_func = [](tirx::Function func, IRModule mod,
                      tvm::transform::PassContext ctx) -> tirx::Function {
    (void)mod;
    (void)ctx;
    return CPUAnyAllRewriter::Rewrite(std::move(func));
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0, "tl.LowerCPUAnyAll");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cpu.transform.LowerCPUAnyAll", LowerCPUAnyAll);
}

} // namespace transform

} // namespace tl
} // namespace tvm
