/*!
 * \file tl/ascend/op/finalize_reducer.cc
 * \brief Ascend implementation for tl.finalize_reducer AllReduce lowering.
 */

#include "ascend/op/reduce.h"
#include "backend/common/op/reduce.h"
#include "backend/common/target_utils.h"
#include "op/reducer.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>

#include <array>
#include <cstdint>
#include <sstream>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

namespace ascend {

Stmt LowerFinalizeReducer(const FinalizeReducerOpNode &op,
                          const LowerArgs &lower_args, AnalyzerContext *) {
  ICHECK(op.op == ReducerV2OpType::kSum || op.op == ReducerV2OpType::kMax ||
         op.op == ReducerV2OpType::kMin)
      << "Ascend Reducer v2 currently supports sum, max, and min only; "
         "bitand, bitor, and bitxor are not supported by the Ascend "
         "collective backend.";

  tirx::TensorVar buffer = lower_args.buffer_remap[op.reducer];
  auto opt_layout = lower_args.layout_map.Get(op.reducer);
  ICHECK(opt_layout.has_value());
  auto frag_opt = opt_layout.value().as<Fragment>();
  ICHECK(frag_opt.has_value());
  Fragment layout = frag_opt.value();
  Array<PrimVar> loop_vars;
  Array<PrimExpr> indices_0;
  loop_vars.reserve(layout->OutputDim());
  indices_0.reserve(layout->OutputDim());
  for (size_t i = 0; i < layout->OutputDim(); ++i) {
    PrimVar v("__finred_" + std::to_string(i), PrimType::Int(32));
    loop_vars.push_back(v);
    indices_0.push_back(v);
  }

  std::vector<std::pair<int, int>> steps;
  if (op.explicit_plan) {
    for (size_t i = 0; i + 1 < op.plan_steps.size(); i += 2) {
      steps.emplace_back(static_cast<int>(op.plan_steps[i]),
                         static_cast<int>(op.plan_steps[i + 1]));
    }
  } else {
    auto p_extent = AsConstInt(layout->ReplicateExtent());
    ICHECK(p_extent.has_value());
    int extent = static_cast<int>(*p_extent);
    auto tb_extent = AsConstInt(lower_args.thread_bounds->extent);
    ICHECK(tb_extent.has_value());
    ICHECK(extent == 1 || extent == static_cast<int>(*tb_extent))
        << "Illegal finalize_reducer: extent=" << extent
        << "; T.thread_bounds=" << lower_args.thread_bounds;
    if (extent > 1) {
      steps.emplace_back(extent, 1);
    }
  }

  std::array op_names{"tl::SumOp", "tl::MaxOp", "tl::MinOp"};
  auto op_str = op_names[static_cast<int>(op.op)];

  int64_t layout_batch_size = 1;
  for (size_t i = 0; i < layout->OutputDim(); ++i) {
    auto p = AsConstInt(layout->OutputShape()[i]);
    if (!p.has_value()) {
      layout_batch_size = -1;
      break;
    }
    layout_batch_size *= *p;
  }

  int64_t effective_batch = static_cast<int64_t>(op.batch);
  if (effective_batch > 1 && layout_batch_size > 0) {
    ICHECK_LE(effective_batch, layout_batch_size)
        << "finalize_reducer: batch (" << effective_batch
        << ") exceeds total output elements (" << layout_batch_size << ")";
    ICHECK_EQ(layout_batch_size % effective_batch, 0)
        << "finalize_reducer: batch (" << effective_batch
        << ") must evenly divide total output elements (" << layout_batch_size
        << ")";
  }

  auto thread_offset = lower_args.thread_bounds->begin;
  Array<Stmt> step_stmts;
  for (const auto &[reducing_threads, scale] : steps) {
    // Same policy as ascend::Reduce::CheckAllReduceWidth: AscendAllReduce gates
    // its butterfly and hardware-reduce paths on a power-of-two thread count,
    // so the XOR-butterfly rule is vacuous and only the universal checks apply.
    ascend::CheckAllReduceWidth(reducing_threads, scale, "tl.finalize_reducer");

    std::stringstream ss;
    ss << "tl::AscendAllReduce<" << op_str << ", " << reducing_threads << ", "
       << scale << ", " << thread_offset << ">::run";

    Array<Expr> thread_reduce_args = {StringImm(ss.str()),
                                      TensorLoad(buffer, indices_0)};
    // With a validated scale, only power-of-two widths <= 32 need no workspace.
    if (reducing_threads > 32 ||
        (reducing_threads & (reducing_threads - 1)) != 0) {
      auto tb_extent = AsConstInt(lower_args.thread_bounds->extent);
      ICHECK(tb_extent.has_value());
      Expr workspace = lower_args.add_workspace(static_cast<int>(*tb_extent),
                                                buffer.dtype());
      thread_reduce_args.push_back(workspace);
    }
    PrimExpr call =
        Call(buffer.dtype(), tirx::call_extern_op(), thread_reduce_args)
            .as_or_throw<PrimExpr>();
    Stmt body = TensorStore(buffer, indices_0, call);
    for (int i = layout->OutputDim() - 1; i >= 0; --i) {
      body = For(loop_vars[i], IntImm::Int32(0), layout->OutputShape()[i],
                 IntImm::Int32(1), ForKind::kParallel, SeqStmt({body}));
    }
    step_stmts.push_back(body);
  }

  if (op.seed.has_value()) {
    Stmt body =
        TensorStore(buffer, indices_0,
                    ReducerV2Combine(op.op, TensorLoad(buffer, indices_0),
                                     op.seed.value()));
    for (int i = layout->OutputDim() - 1; i >= 0; --i) {
      body = For(loop_vars[i], IntImm::Int32(0), layout->OutputShape()[i],
                 IntImm::Int32(1), ForKind::kParallel, SeqStmt({body}));
    }
    step_stmts.push_back(body);
  }

  if (step_stmts.empty()) {
    return Evaluate(IntImm::Int32(0));
  }
  return step_stmts.size() == 1 ? step_stmts[0] : SeqStmt(step_stmts);
}

} // namespace ascend

namespace {

bool MatchAscendFinalizeReducerTarget(Target target) {
  return TargetIsAscend(target);
}

bool RegisterAscendFinalizeReducer() {
  RegisterFinalizeReducerImpl(FinalizeReducerImpl{
      "ascend.FinalizeReducer",
      MatchAscendFinalizeReducerTarget,
      ascend::LowerFinalizeReducer,
  });
  return true;
}

const bool ascend_finalize_reducer_registered = RegisterAscendFinalizeReducer();

} // namespace

} // namespace tl
} // namespace tvm
