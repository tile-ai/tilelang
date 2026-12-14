/*!
 * \file tl/rocm/op/atomic_add.cc
 * \brief ROCm implementation for tl.atomic_add lowering.
 */

#include "op/atomic_add.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/stmt.h>

#include "backend/common/op/atomic_simt.h"
#include "backend/common/target_utils.h"
#include "layout/layout.h"
#include "op/utils.h"
#include "rocm/op/builtin.h"
#include "rocm/target_utils.h"
#include "span_utils.h"
#include "transform/common/loop_fusion_utils.h"
#include "transform/loop_partition.h"

#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace rocm {

namespace {

bool UseTMA(const AtomicAddNode &op) {
  if (auto val = TryGetIntAnnotation(op.annotations, "use_tma")) {
    if (*val != 0) {
      ICHECK(!op.src_value.has_value())
          << "TMA is not supported when using TiledAtomicAdd with PrimExpr "
             "as value.";
      return true;
    }
  }
  return false;
}

For MakeSIMTLoop(const AtomicAddNode &op, AnalyzerContext *analyzer) {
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

  auto annotations = op.annotations;
  annotations.erase("use_tma");
  Call atomicadd_call =
      MakePrimCall(op.dst.dtype(), op.GetElemOp(), new_args, annotations);

  Stmt body = Evaluate(atomicadd_call);

  for (int i = static_cast<int>(loop_vars.size()) - 1; i >= 0; i--) {
    Map<String, Any> loop_annotations;
    if (i == 0) {
      if (annotations.count(attr::kCoalescedWidth)) {
        loop_annotations.Set(attr::kCoalescedWidth,
                             annotations.Get(attr::kCoalescedWidth).value());
      }
    }

    const PrimVar &var = loop_vars[i].first;
    const Range &dom = loop_vars[i].second;
    body = For(var, MakeZero(var.ty()), dom->extent, MakeOne(var.ty()),
               ForKind::kParallel, SeqStmt({body}), loop_annotations);
  }
  return body.as_or_throw<For>();
}

LayoutMap InferSIMTLayout(const AtomicAddNode &op,
                          const LayoutInferArgs &layout_args, InferLevel) {
  if (op.src.has_value() && IsFragmentBuffer(op.src.value()) &&
      IsFragmentBuffer(op.dst)) {
    const TensorVar &src_buf = op.src.value();
    if (layout_args.layout_map.count(src_buf) &&
        layout_args.layout_map.count(op.dst)) {
      Layout src_layout = layout_args.layout_map.at(src_buf);
      Layout dst_layout = layout_args.layout_map.at(op.dst);
      ICHECK(StructuralEqual()(src_layout, dst_layout))
          << "AtomicAdd requires src and dst to have the same layout, but got "
          << "src layout: " << src_layout << ", dst layout: " << dst_layout
          << " for src buffer: " << src_buf->name
          << ", dst buffer: " << op.dst->name
          << SpanHintSuffix({op.dst->loc, src_buf->loc});
    }
  }
  return {};
}

} // namespace

struct AtomicAdd {
  static Stmt LowerSIMT(const AtomicAddNode &op, const LowerArgs &lower_args,
                        AnalyzerContext *analyzer) {
    For simt_loop = MakeSIMTLoop(op, analyzer);
    For fused_loop = ParallelLoopFuser::Fuse(simt_loop).as_or_throw<For>();
    auto par_op = ParallelOp(fused_loop);
    std::vector<InferLevel> levels = {InferLevel::kCommon, InferLevel::kStrict,
                                      InferLevel::kFree};
    for (auto level : levels) {
      par_op->InferLayout({lower_args.target,
                           lower_args.thread_bounds,
                           lower_args.layout_map,
                           analyzer,
                           lower_args.buffer_remap,
                           {},
                           false,
                           {},
                           0,
                           lower_args.dtype_tags},
                          level);
    }
    auto loop_layout = par_op->GetLoopLayout();
    return LowerParallelLoop(
        fused_loop, loop_layout, lower_args.thread_index, analyzer,
        lower_args.layout_map, par_op->GetPredicate(lower_args.thread_index),
        /*parallel_loop=*/true, par_op->LoopLayoutRequiresPaddingGuard(),
        lower_args.target);
  }

  static LayoutMap InferLayout(const AtomicAddNode &op,
                               const LayoutInferArgs &layout_args,
                               InferLevel level) {
    ICHECK(!UseTMA(op))
        << "TMA atomic_add is only supported by the CUDA backend";
    return InferSIMTLayout(op, layout_args, level);
  }

  static Stmt Lower(const AtomicAddNode &op, const LowerArgs &lower_args,
                    AnalyzerContext *analyzer) {
    ICHECK(!UseTMA(op))
        << "TMA atomic_add is only supported by the CUDA backend";
    return LowerSIMT(op, lower_args, analyzer);
  }
};

} // namespace rocm

namespace {

bool MatchROCmAtomicAddTarget(Target target) { return TargetIsRocm(target); }

bool RegisterROCmAtomicAdd() {
  RegisterAtomicAddImpl(AtomicAddImpl{
      "rocm.AtomicAdd",
      MatchROCmAtomicAddTarget,
      rocm::AtomicAdd::InferLayout,
      rocm::AtomicAdd::Lower,
  });
  return true;
}

const bool rocm_atomic_add_registered = RegisterROCmAtomicAdd();

} // namespace

} // namespace tl
} // namespace tvm
