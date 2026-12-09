/*!
 * \file tl/backend/common/op/atomic_reduce.h
 * \brief Shared tl.atomicmax/tl.atomicmin lowering for GPU backends.
 */

#ifndef TVM_TL_BACKEND_COMMON_OP_ATOMIC_REDUCE_H_
#define TVM_TL_BACKEND_COMMON_OP_ATOMIC_REDUCE_H_

#include <optional>
#include <vector>

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ir/prim/op.h>

#include "backend/common/op/atomic_simt.h"
#include "layout/layout.h"
#include "op/atomic_reduce.h"
#include "op/builtin.h"
#include "op/parallel.h"
#include "op/utils.h"
#include "support/check.h"

namespace tvm {
namespace tl {

// Forward declaration for transform/ helper (declared without default
// arguments to remain compatible with src/transform/loop_partition.h).
Stmt LowerParallelLoop(For loop, const Fragment &loop_layout,
                       PrimExpr thread_index, const AnalyzerContext *analyzer,
                       const LayoutMap &layout_map,
                       ffi::Optional<PrimExpr> predicate, bool parallel_loop,
                       bool require_padding_guard,
                       ffi::Optional<Target> target);

namespace backend {

using namespace tirx;
using namespace ffi;

namespace atomic_reduce {

inline For MakeSIMTLoop(const AtomicOpBaseNode &op, AnalyzerContext *analyzer) {
  Optional<TensorRegion> src_region;
  if (!op.src_value.has_value()) {
    ICHECK(op.src.has_value());
    src_region =
        TensorRegion(op.src.value(), op.src_range, TensorRegionType());
  }
  backend::AtomicSIMTIndexMap index_map = backend::MakeAtomicSIMTIndexMap(
      op.GetElemOp(), TensorRegion(op.dst, op.dst_range, TensorRegionType()),
      src_region, analyzer);
  const LoopVarRanges &loop_vars = index_map.loop_vars;
  for (const auto &[var, dom] : loop_vars) {
    analyzer->Bind(var, dom);
  }

  const Array<PrimExpr> &dst_indices = index_map.dst_indices;
  PrimExpr src_value_arg =
      op.src_value.has_value()
          ? op.src_value.value()
          : PrimExpr(TensorLoad(op.src.value(), index_map.src_indices));

  if (src_value_arg.ty() != op.dst.dtype()) {
    src_value_arg = prim::cast(src_value_arg, op.dst.dtype());
  }

  PrimType idx_dtype =
      dst_indices.empty() ? PrimType::Int(32) : dst_indices[0].ty();
  Expr dst_ptr = Call(op.dst.ty()->DataPtrType(), tl::access_ptr(),
                      {TensorLoad(op.dst, dst_indices), MakeConst(idx_dtype, 1),
                       IntImm::Int32(3)});

  Array<Expr> new_args = {dst_ptr, src_value_arg,
                          IntImm::Int32(op.GetMemoryOrder())};

  Call atomic_call = MakePrimCall(op.dst.dtype(), op.GetElemOp(), new_args,
                                  op.annotations);

  Stmt body = Evaluate(atomic_call);

  for (int i = static_cast<int>(loop_vars.size()) - 1; i >= 0; i--) {
    Map<String, Any> loop_annotations;
    if (i == 0) {
      if (op.annotations.count(attr::kCoalescedWidth)) {
        loop_annotations.Set(attr::kCoalescedWidth,
                             op.annotations.Get(attr::kCoalescedWidth).value());
      }
    }

    const PrimVar &var = loop_vars[i].first;
    const Range &dom = loop_vars[i].second;
    body = For(var, MakeZero(var.ty()), dom->extent, MakeOne(var.ty()),
               ForKind::kParallel, SeqStmt({body}), loop_annotations);
  }
  return body.as_or_throw<For>();
}

inline LayoutMap InferSIMTLayout(const AtomicOpBaseNode &op,
                                 const LayoutInferArgs &layout_args,
                                 InferLevel) {
  if (op.src.has_value() && IsFragmentBuffer(op.src.value()) &&
      IsFragmentBuffer(op.dst)) {
    const tirx::TensorVar &src_buf = op.src.value();
    if (layout_args.layout_map.count(src_buf) &&
        layout_args.layout_map.count(op.dst)) {
      Layout src_layout = layout_args.layout_map.at(src_buf);
      Layout dst_layout = layout_args.layout_map.at(op.dst);
      ICHECK(StructuralEqual()(src_layout, dst_layout))
          << "Atomic reduce requires src and dst to have the same layout, but "
             "got "
          << "src layout: " << src_layout << ", dst layout: " << dst_layout
          << " for src buffer: " << src_buf->name
          << ", dst buffer: " << op.dst->name;
    }
  }
  return {};
}

} // namespace atomic_reduce

struct AtomicReduce {
  static LayoutMap InferLayout(const AtomicOpBaseNode &op,
                               const LayoutInferArgs &layout_args,
                               InferLevel level) {
    return atomic_reduce::InferSIMTLayout(op, layout_args, level);
  }

  static Stmt Lower(const AtomicOpBaseNode &op, const LowerArgs &lower_args,
                    AnalyzerContext *analyzer) {
    For simt_loop = atomic_reduce::MakeSIMTLoop(op, analyzer);
    For fused_loop = FuseParallelLoops(simt_loop).as_or_throw<For>();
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
        fused_loop, loop_layout, lower_args.thread_index, analyzer,
        lower_args.layout_map, par_op->GetPredicate(lower_args.thread_index),
        /*parallel_loop=*/true, par_op->LoopLayoutRequiresPaddingGuard(),
        lower_args.target);
  }
};

} // namespace backend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_BACKEND_COMMON_OP_ATOMIC_REDUCE_H_
