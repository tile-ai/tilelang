/*!
 * \file tl/backend/common/op/transpose.h
 * \brief Shared tl.transpose lowering for GPU backends.
 */

#ifndef TVM_TL_BACKEND_COMMON_OP_TRANSPOSE_H_
#define TVM_TL_BACKEND_COMMON_OP_TRANSPOSE_H_

#include <vector>

#include <dlpack/dlpack.h>

#include "op/parallel.h"
#include "op/transpose.h"
#include "op/utils.h"

namespace tvm {
namespace tl {

// Forward declarations for transform/ helpers (declared without default
// arguments to remain compatible with src/transform/loop_partition.h and
// src/transform/loop_vectorize.h).
For VectorizeLoop(const For &loop, const LayoutMap &layout_map,
                  int vectorize_hint, ffi::Optional<Target> target);
Stmt LowerParallelLoop(For loop, const Fragment &loop_layout,
                       PrimExpr thread_index, const AnalyzerContext *analyzer,
                       const LayoutMap &layout_map,
                       ffi::Optional<PrimExpr> predicate, bool parallel_loop,
                       bool require_padding_guard,
                       ffi::Optional<Target> target);

namespace backend {

using namespace tirx;

struct Transpose {
  static Stmt Lower(const TransposeNode &op, const LowerArgs &lower_args,
                    AnalyzerContext *analyzer) {
    bool is_cpu_target = lower_args.target->GetTargetDeviceType() == kDLCPU;
    For simt_loop = op.MakeSIMTLoop(analyzer);
    For fused_loop = FuseParallelLoops(simt_loop).as_or_throw<For>();

    if (is_cpu_target || IsLocalBuffer(op.src) || IsLocalBuffer(op.dst)) {
      return VectorizeLoop(fused_loop, lower_args.layout_map,
                           /*vectorize_hint=*/-1, lower_args.target);
    }

    auto par_op = ParallelOp(fused_loop);
    std::vector<InferLevel> levels = {InferLevel::kCommon, InferLevel::kStrict,
                                      InferLevel::kFree};
    for (auto level : levels) {
      par_op->InferLayout({lower_args.target,
                           lower_args.thread_bounds,
                           lower_args.layout_map,
                           analyzer,
                           lower_args.buffer_remap,
                           {}},
                          level);
    }
    auto loop_layout = par_op->GetLoopLayout();
    return LowerParallelLoop(
        par_op->GetRoot(), loop_layout, lower_args.thread_index, analyzer,
        lower_args.layout_map, par_op->GetPredicate(lower_args.thread_index),
        /*parallel_loop=*/true, par_op->LoopLayoutRequiresPaddingGuard(),
        lower_args.target);
  }
};

} // namespace backend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_BACKEND_COMMON_OP_TRANSPOSE_H_
