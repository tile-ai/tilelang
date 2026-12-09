/*!
 * \file tl/cuda/op/atomic_add.cc
 * \brief CUDA implementation for tl.atomic_add lowering.
 */

#include "op/atomic_add.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/tirx_compat.h"
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>

#include "backend/common/op/atomic_simt.h"
#include "backend/common/target_utils.h"
#include "cuda/op/builtin.h"
#include "cuda/op/copy.h"
#include "cuda/op/tma_layout.h"
#include "layout/layout.h"
#include "op/utils.h"
#include "span_utils.h"
#include "transform/common/loop_fusion_utils.h"
#include "transform/loop_partition.h"

#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace cuda {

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

bool IsValidTMAReduceAddDtype(const PrimType &dtype,
                              const Optional<String> &dtype_tag) {
  if (IsTFloat32Tag(dtype_tag) || IsFloat4E2M1UnpackedTag(dtype_tag)) {
    return false;
  }
  if (!dtype.IsScalar()) {
    return false;
  }
  if (dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) {
    return true;
  }
  if (dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
      dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 32)) {
    return true;
  }
  if (dtype.MatchesElementType(DLDataTypeCode::kDLInt, 32)) {
    return true;
  }
  return dtype.MatchesElementType(DLDataTypeCode::kDLUInt, 32) ||
         dtype.MatchesElementType(DLDataTypeCode::kDLUInt, 64);
}

Expr MakeTvmAccessPtr(const TensorVar &tensor, int rw_mask, PrimExpr offset,
                      PrimExpr extent) {
  return Call(tensor.ty()->DataPtrType(), tl::tvm_access_ptr(),
              {TypeAnnotation(tensor.dtype()), tensor.data(), std::move(offset),
               std::move(extent), IntImm::Int32(rw_mask)});
}

struct TMAAtomicAddPlan {
  int tensor_map_dtype;
};

struct TMAAtomicAddAnalysis {
  std::optional<TMAAtomicAddPlan> plan;
  std::string reason;
};

TMAAtomicAddAnalysis UnsupportedTMAAtomicAdd(std::string reason) {
  return {std::nullopt, std::move(reason)};
}

TMAAtomicAddAnalysis AnalyzeTMAAtomicAdd(const AtomicAddNode &op,
                                         const LowerArgs &lower_args,
                                         const Layout &shared_layout) {
  ICHECK(op.src.has_value());
  const TensorVar &src_buf = op.src.value();
  Target target = lower_args.target;
  if (!target.defined() || !TargetHasBulkCopy(target)) {
    std::ostringstream reason;
    reason << "TMA atomic add requires a CUDA target with TMA support (SM90+), "
              "but got target "
           << (target.defined() ? target->str() : String("<undefined>"));
    return UnsupportedTMAAtomicAdd(reason.str());
  }

  Optional<String> src_tag = GetTensorDtypeTag(lower_args.dtype_tags, src_buf);
  Optional<String> dst_tag = GetTensorDtypeTag(lower_args.dtype_tags, op.dst);
  if (src_buf.dtype() != op.dst.dtype() || src_tag != dst_tag) {
    std::ostringstream reason;
    reason << "TMA atomic add between buffer " << src_buf->name << " and "
           << op.dst->name << " requires matching dtypes, but got "
           << src_buf.dtype() << " and " << op.dst.dtype();
    return UnsupportedTMAAtomicAdd(reason.str());
  }

  PrimType dtype = op.dst.dtype();
  if (!IsValidTMAReduceAddDtype(dtype, dst_tag)) {
    std::ostringstream reason;
    reason << "TMA atomic add does not support dtype " << dtype
           << "; supported scalar dtypes are float16, bfloat16, float32, "
              "int32, uint32, and uint64";
    return UnsupportedTMAAtomicAdd(reason.str());
  }

  TMASharedLayoutAnalysis layout_analysis =
      AnalyzeTMASharedLayout(shared_layout, dtype);
  if (!layout_analysis.encoding.has_value()) {
    std::ostringstream reason;
    reason << "TMA atomic add cannot encode the shared layout for buffer "
           << src_buf->name << ": " << layout_analysis.reason;
    return UnsupportedTMAAtomicAdd(reason.str());
  }

  TMAAtomicAddPlan plan{to_CUtensorMapDataType(dtype, dst_tag)};
  return {std::move(plan), ""};
}

Layout MakeTMAAtomicAddSharedLayout(const TensorVar &shared_tensor,
                                    const Array<Range> &region) {
  const Array<PrimExpr> &shape = shared_tensor.shape();
  ICHECK_GE(shape.size(), 2U)
      << "TMA atomic add layout inference requires a rank-2+ shared buffer";
  int ndim = static_cast<int>(shape.size());
  auto mat_stride = AsConstInt(shape[ndim - 2]);
  auto mat_continuous = AsConstInt(shape[ndim - 1]);
  ICHECK(mat_stride.has_value() && mat_continuous.has_value())
      << "TMA atomic add requires constant innermost shared-buffer shapes, "
         "but got "
      << shape;

  Layout inferred_layout = MakeTmaLinearLayout(shape, region);
  int element_bits = shared_tensor.dtype().bits();
  if ((element_bits == 16 || element_bits == 32) && *mat_stride % 8 == 0) {
    int vector_size = 128 / element_bits;
    if (*mat_continuous % (vector_size * 8) == 0) {
      inferred_layout = MakeFullBankSwizzleLayout(shared_tensor);
    } else if (*mat_continuous % (vector_size * 4) == 0) {
      inferred_layout = MakeHalfBankSwizzleLayout(shared_tensor);
    } else if (*mat_continuous % (vector_size * 2) == 0) {
      inferred_layout = MakeQuarterBankSwizzleLayout(shared_tensor);
    }
  }

  TMASharedLayoutAnalysis layout_analysis =
      AnalyzeTMASharedLayout(inferred_layout, shared_tensor.dtype());
  ICHECK(layout_analysis.encoding.has_value())
      << "Internal error: inferred TMA atomic-add layout is not encodable: "
      << layout_analysis.reason;
  return inferred_layout;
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
    if (!UseTMA(op)) {
      return InferSIMTLayout(op, layout_args, level);
    }

    LayoutMap result_map;
    ICHECK(op.src.has_value());
    TensorVar shared_tensor = op.src.value();
    Array<Range> shared_range = op.src_range;
    bool is_tma_1d = shared_range.size() == 1;
    if (is_tma_1d) {
      return result_map;
    }

    if (level == InferLevel::kFree &&
        !layout_args.layout_map.count(shared_tensor)) {
      result_map.Set(shared_tensor,
                     MakeTMAAtomicAddSharedLayout(shared_tensor, shared_range));
    }

    return result_map;
  }

  static Stmt Lower(const AtomicAddNode &op, const LowerArgs &lower_args,
                    AnalyzerContext *analyzer) {
    if (!UseTMA(op)) {
      return LowerSIMT(op, lower_args, analyzer);
    }

    // For AtomicAdd with TMA: src is shared memory, dst is global memory.
    ICHECK(op.src.has_value());
    TensorVar shared_tensor = op.src.value();
    TensorVar global_tensor = op.dst;
    Array<Range> shared_range = op.src_range;
    Array<Range> global_range = op.dst_range;

    // The reduce dtype whitelist is stricter than plain TMA copies.
    Layout shared_layout = MakeLinearLayout(shared_tensor.shape());
    if (lower_args.layout_map.count(shared_tensor)) {
      shared_layout = lower_args.layout_map.at(shared_tensor);
    }
    TMAAtomicAddAnalysis analysis =
        AnalyzeTMAAtomicAdd(op, lower_args, shared_layout);
    ICHECK(analysis.plan.has_value())
        << analysis.reason
        << SpanHintSuffix({op.dst->loc, shared_tensor->loc});

    TMABulkCopyAnalysis bulk_analysis = AnalyzeTMABulkCopy(
        lower_args, global_tensor, shared_tensor, global_range, shared_range);
    ICHECK(bulk_analysis.plan.has_value())
        << "TMA atomic add cannot lower the copy: " << bulk_analysis.reason
        << SpanHintSuffix({op.dst->loc, shared_tensor->loc});
    const TMABulkCopyPlan &plan = bulk_analysis.plan.value();

    TMADesc desc = plan.desc;
    desc.data_type = analysis.plan.value().tensor_map_dtype;
    desc.l2_promotion = static_cast<int>(CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    desc.oob_fill = static_cast<int>(CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    desc.interleave = static_cast<int>(CU_TENSOR_MAP_INTERLEAVE_NONE);
    shared_tensor = plan.shared_tensor;

    RegisterTileLangMemoryScopes();
    Call create_descriptor(
        PtrType(CuTensorMapType(), runtime::MemoryScope::Get("grid_constant")),
        create_tma_descriptor(), desc.EncodeCallArgs());

    PrimExpr total_elements = IntImm::Int32(plan.box_size);

    auto op_annotations = op.annotations;
    op_annotations.erase("use_tma");

    auto make_copy = [&](std::optional<PrimExpr> rest_idx) -> Stmt {
      Array<Expr> args;
      args.reserve(desc.rank + 4);
      args.push_back(create_descriptor);
      args.push_back(MakeTvmAccessPtr(shared_tensor, /*rw_mask=read*/ 1,
                                      plan.SharedOffset(rest_idx),
                                      total_elements));
      for (const auto &coord : plan.TmaCoords(rest_idx))
        args.push_back(coord);
      args.push_back(IntImm::Int32(1)); // reduce (add)
      args.push_back(IntImm::Int32(0)); // eviction policy
      return Evaluate(
          MakePrimCall(PrimType::Void(), tma_store(), args, op_annotations));
    };

    Stmt tma_reduce = plan.EmitInstructions(make_copy);

    Array<Stmt> seq;
    seq.reserve(3);
    seq.push_back(tma_reduce);
    seq.push_back(Evaluate(Call(PrimType::Void(), tma_store_arrive(), {})));
    seq.push_back(Evaluate(Call(PrimType::Void(), tma_store_wait(),
                                {IntImm::Int32(0), IntImm::Bool(true)})));
    return If(prim::EQ(lower_args.thread_index, lower_args.thread_bounds->begin),
              SeqStmt(std::move(seq)));
  }
};

} // namespace cuda

namespace {

bool MatchCudaAtomicAddTarget(Target target) {
  return TargetIsCuda(target) || TargetIsCuTeDSL(target);
}

bool RegisterCudaAtomicAdd() {
  RegisterAtomicAddImpl(AtomicAddImpl{
      "cuda.AtomicAdd",
      MatchCudaAtomicAddTarget,
      cuda::AtomicAdd::InferLayout,
      cuda::AtomicAdd::Lower,
  });
  return true;
}

const bool cuda_atomic_add_registered = RegisterCudaAtomicAdd();

} // namespace

} // namespace tl
} // namespace tvm
