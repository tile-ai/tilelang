/*!
 * \file tl/backend/common/op/finalize_reducer.h
 * \brief Shared tl.finalize_reducer lowering for GPU backends.
 */

#ifndef TVM_TL_BACKEND_COMMON_OP_FINALIZE_REDUCER_H_
#define TVM_TL_BACKEND_COMMON_OP_FINALIZE_REDUCER_H_

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>

#include "backend/common/op/reduce.h"
#include "op/reducer.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {
namespace backend {

using namespace tirx;
using namespace ffi;

template <typename Impl> struct FinalizeReducerLowerer {
  static Stmt Lower(const FinalizeReducerOpNode &op,
                    const LowerArgs &lower_args, AnalyzerContext *) {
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

    // Collective steps: explicit narrow plan when present, otherwise the
    // legacy wide plan.
    std::vector<std::pair<int, int>> steps;
    if (op.explicit_plan) {
      for (size_t i = 0; i + 1 < op.plan_steps.size(); i += 2) {
        steps.emplace_back(static_cast<int>(op.plan_steps[i]),
                           static_cast<int>(op.plan_steps[i + 1]));
      }
    } else {
      auto extent_opt = AsConstInt(layout->ReplicateExtent());
      ICHECK(extent_opt.has_value());
      int extent = static_cast<int>(*extent_opt);
      ICHECK(extent == 1 ||
             extent == *AsConstInt(lower_args.thread_bounds->extent))
          << "Illegal finalize_reducer: extent=" << extent
          << "; T.thread_bounds=" << lower_args.thread_bounds;

      if (extent > 1) {
        steps.emplace_back(extent, 1);
      }
    }

    std::array op_names{"tl::SumOp",    "tl::MaxOp",   "tl::MinOp",
                        "tl::BitAndOp", "tl::BitOrOp", "tl::BitXorOp"};
    auto op_str = op_names[static_cast<int>(op.op)];
    PrimExpr thread_offset = lower_args.thread_bounds->begin;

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

    // Precompute row-major strides of `buffer` for multi-dim chunk indexing.
    Array<PrimExpr> buf_shape = buffer.shape();
    int buf_ndim = static_cast<int>(buf_shape.size());
    std::vector<int64_t> buf_shape_vals;
    std::vector<int64_t> buf_strides(buf_ndim, 1);
    bool has_const_buf_shape = true;
    for (const auto &s : buf_shape) {
      auto v = AsConstInt(s);
      if (!v.has_value()) {
        has_const_buf_shape = false;
        break;
      }
      buf_shape_vals.push_back(*v);
    }
    if (has_const_buf_shape && buf_ndim > 0) {
      for (int d = buf_ndim - 2; d >= 0; --d) {
        buf_strides[d] = buf_strides[d + 1] * buf_shape_vals[d + 1];
      }
    }

    Array<Stmt> step_stmts;
    for (const auto &[reducing_threads, scale] : steps) {
      reduce::CheckAllReduceWidth(reducing_threads, scale,
                                  "tl.finalize_reducer");

      bool use_batch = effective_batch > 1 && layout_batch_size > 0 &&
                       has_const_buf_shape &&
                       reducing_threads > Impl::WarpSize(lower_args.target);

      if (use_batch) {
        int workspace_stride =
            static_cast<int>(*AsConstInt(lower_args.thread_bounds->extent));
        std::string allreduce = Impl::MakeBatchAllReduce(
            op_str, reducing_threads, scale, thread_offset,
            lower_args.thread_bounds->extent, static_cast<int>(effective_batch),
            workspace_stride, lower_args.target);
        int ws_size = workspace_stride * static_cast<int>(effective_batch);
        Expr workspace = lower_args.add_workspace(ws_size, buffer.dtype());

        for (int64_t offset = 0; offset < layout_batch_size;
             offset += effective_batch) {
          Array<PrimExpr> chunk_indices;
          chunk_indices.reserve(buf_ndim);
          for (int d = 0; d < buf_ndim; ++d) {
            int64_t idx = (offset / buf_strides[d]) % buf_shape_vals[d];
            chunk_indices.push_back(IntImm::Int32(idx));
          }
          Expr ptr = Call(buffer.ty()->DataPtrType(), tirx::address_of_op(),
                          {TensorLoad(buffer, chunk_indices)});
          Array<Expr> args = {StringImm(allreduce), ptr, workspace};
          step_stmts.push_back(
              Evaluate(Call(PrimType::Void(), tirx::call_extern_op(), args)));
        }
        continue;
      }

      std::string allreduce = Impl::MakeScalarAllReduce(
          op_str, reducing_threads, scale, thread_offset,
          lower_args.thread_bounds->extent, lower_args.target);
      Array<Expr> thread_reduce_args = {StringImm(allreduce),
                                        TensorLoad(buffer, indices_0)};
      if (reducing_threads > Impl::WarpSize(lower_args.target)) {
        Expr workspace = lower_args.add_workspace(
            static_cast<int>(*AsConstInt(lower_args.thread_bounds->extent)),
            buffer.dtype());
        thread_reduce_args.push_back(workspace);
      }
      PrimExpr call =
          Call(buffer.dtype(), tirx::call_extern_op(), thread_reduce_args)
              .as_or_throw<PrimExpr>();
      Stmt body = TensorStore(buffer, indices_0, call);

      for (int i = static_cast<int>(layout->OutputDim()) - 1; i >= 0; i--) {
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
      for (int i = static_cast<int>(layout->OutputDim()) - 1; i >= 0; i--) {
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
};

} // namespace backend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_BACKEND_COMMON_OP_FINALIZE_REDUCER_H_
