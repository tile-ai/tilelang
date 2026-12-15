/*!
 * \file tl/backend/common/op/fill.h
 * \brief Shared tl.fill lowering for GPU backends.
 */

#ifndef TVM_TL_BACKEND_COMMON_OP_FILL_H_
#define TVM_TL_BACKEND_COMMON_OP_FILL_H_

#include <tvm/runtime/logging.h>

#include "op/fill.h"
#include "op/utils.h"

namespace tvm {
namespace tl {

// Forward declarations for transform/ helpers (declared without default
// arguments to remain compatible with src/transform/loop_partition.h and
// src/transform/loop_vectorize.h).
For PartitionLoop(For op, PrimExpr thread_index, AnalyzerContext *analyzer,
                  const Fragment &loop_layout, bool require_padding_guard);
For VectorizeLoop(const For &loop, const AnalyzerContext *analyzer,
                  const LayoutMap &layout_map, int vectorize_hint,
                  ffi::Optional<Target> target);
For PragmaUnrollLoop(For stmt);

namespace backend {

using namespace tirx;

struct Fill {
  static Stmt Lower(const FillNode &op, const LowerArgs &lower_args,
                    AnalyzerContext *analyzer) {
    if (IsFragmentBuffer(op.dst)) {
      auto par_op = ParallelOp(op.MakeSIMTLoop(analyzer));
      par_op->InferLayout({lower_args.target,
                           lower_args.thread_bounds,
                           lower_args.layout_map,
                           analyzer,
                           lower_args.buffer_remap,
                           {}},
                          InferLevel::kFree);
      For thread_loop = PartitionLoop(
          par_op->GetRoot(), lower_args.thread_index, analyzer,
          par_op->GetLoopLayout(), /*require_padding_guard=*/false);
      For vectorized_loop =
          VectorizeLoop(thread_loop, analyzer, lower_args.layout_map,
                        /*vectorize_hint=*/-1, lower_args.target);
      For unrolled_loop = PragmaUnrollLoop(vectorized_loop);

      if (auto pred = par_op->GetPredicate(lower_args.thread_index)) {
        return If(pred.value(), SeqStmt({unrolled_loop}));
      }
      return unrolled_loop;
    }

    if (IsLocalBuffer(op.dst) || IsLocalVarBuffer(op.dst)) {
      For init_loop = op.MakeSIMTLoop(analyzer);
      For vectorized_loop =
          VectorizeLoop(init_loop, analyzer, lower_args.layout_map,
                        /*vectorize_hint=*/-1, lower_args.target);
      return PragmaUnrollLoop(vectorized_loop);
    }

    if (IsSharedBuffer(op.dst) || IsGlobalBuffer(op.dst)) {
      auto par_op = ParallelOp(op.MakeSIMTLoop(analyzer));
      par_op->InferLayout({lower_args.target,
                           lower_args.thread_bounds,
                           lower_args.layout_map,
                           analyzer,
                           lower_args.buffer_remap,
                           {}},
                          InferLevel::kFree);
      For thread_loop = PartitionLoop(
          par_op->GetRoot(), lower_args.thread_index, analyzer,
          par_op->GetLoopLayout(), /*require_padding_guard=*/false);
      For vectorized_loop =
          VectorizeLoop(thread_loop, analyzer, lower_args.layout_map,
                        /*vectorize_hint=*/-1, lower_args.target);
      For unrolled_loop = PragmaUnrollLoop(vectorized_loop);
      if (auto pred = par_op->GetPredicate(lower_args.thread_index)) {
        return If(pred.value(), SeqStmt({unrolled_loop}));
      }
      return unrolled_loop;
    }

    LOG(FATAL) << "Unsupported scope " << op.dst.scope();
    return SeqStmt({});
  }
};

} // namespace backend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_BACKEND_COMMON_OP_FILL_H_
