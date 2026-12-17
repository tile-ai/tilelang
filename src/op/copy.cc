/*!
 * \file tl/op/copy.cc
 * \brief Define the copy operator, backend dispatch, and shared normal-copy
 *        lowering helpers.
 */

#include "copy.h"

#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include <dlpack/dlpack.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>

#include "../transform/common/loop_fusion_utils.h"
#include "../transform/loop_partition.h"
#include "../transform/loop_vectorize.h"
#include "builtin.h"
#include "op/tl_ops.h"
#include "span_utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "support/printer_utils.h"
#include "utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

Stmt LowerNormalCopy(const CopyNode &op, const LowerArgs &lower_args,
                     AnalyzerContext *analyzer) {
  bool is_cpu_target = lower_args.target->GetTargetDeviceType() == kDLCPU;
  For simt_loop = op.MakeSIMTLoop(analyzer, lower_args.dtype_tags);
  For fused_loop = ParallelLoopFuser::Fuse(simt_loop).as_or_throw<For>();

  auto par_op = ParallelOp(fused_loop);

  if (is_cpu_target || IsLocalBuffer(op.src) || IsLocalBuffer(op.dst)) {
    if (IsLocalBuffer(op.src) && !IsLocalBuffer(op.dst)) {
      std::unordered_set<const VarObj *> thread_index_vars;
      for (const Var &v : tvm::UndefinedVars(lower_args.thread_index)) {
        thread_index_vars.insert(v.get());
      }
      bool dst_depends_on_thread = false;
      for (const auto &range : op.dst_range) {
        if (UsesVar(range->begin, [&](const VarObj *v) {
              return thread_index_vars.count(v) != 0;
            })) {
          dst_depends_on_thread = true;
          break;
        }
      }
      if (!dst_depends_on_thread) {
        DLOG(WARNING) << "Copy from local buffer `" << op.src->name << "` to "
                      << op.dst.scope() << " buffer `" << op.dst->name
                      << "` may cause conflicted write.";
      }
    }
    return VectorizeLoop(fused_loop, lower_args.layout_map,
                         /*vectorize_hint=*/-1, lower_args.target);
  }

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

namespace {

TileOperator ApplyCopyBlockAnnotations(TileOperator tile_op,
                                       BlockAnnotations block_annotations) {
  Copy copy = tile_op.as_or_throw<Copy>();

  // Safe because this handler is invoked immediately after TLOpBuilder creates
  // a fresh CopyNode, before the node escapes ParseOperator.
  auto *node = const_cast<CopyNode *>(copy.operator->());
  ICHECK(node != nullptr);

  node->src_oob_safe_value = std::nullopt;
  if (auto safe_value_map_obj = block_annotations.Get(attr::kSafeValueMap)) {
    auto safe_value_map = safe_value_map_obj.value().cast<Map<Var, PrimExpr>>();
    auto it = safe_value_map.find(node->src);
    if (it != safe_value_map.end()) {
      node->src_oob_safe_value = (*it).second;
    }
  }

  if (auto tags_obj = block_annotations.Get(kDtypeTagsAttr)) {
    if (auto tags_map = tags_obj.value().try_cast<Map<Var, String>>()) {
      node->src_dtype_tag = GetTensorDtypeTag(tags_map.value(), node->src);
      node->dst_dtype_tag = GetTensorDtypeTag(tags_map.value(), node->dst);
    }
  }
  return copy;
}

std::vector<CopyImpl> &CopyImplRegistry() {
  static std::vector<CopyImpl> registry;
  return registry;
}

const CopyImpl &ResolveCopyImpl(Target target) {
  const auto &registry = CopyImplRegistry();
  const CopyImpl *best_impl = nullptr;
  int best_priority = std::numeric_limits<int>::min();
  for (const CopyImpl &impl : registry) {
    if (impl.match_target(target) && impl.priority >= best_priority) {
      best_impl = &impl;
      best_priority = impl.priority;
    }
  }
  ICHECK(best_impl != nullptr)
      << "tl.copy requires a target-specific implementation, but no copy "
         "implementation is registered for "
      << target->str();
  return *best_impl;
}

LayoutMap InferCopyLayout(const CopyNode &op,
                          const LayoutInferArgs &layout_args,
                          InferLevel level) {
  return ResolveCopyImpl(layout_args.target)
      .infer_layout(op, layout_args, level);
}

Stmt LowerCopyForTarget(const CopyNode &op, const LowerArgs &lower_args,
                        AnalyzerContext *analyzer) {
  return ResolveCopyImpl(lower_args.target).lower(op, lower_args, analyzer);
}

std::vector<Im2ColImpl> &Im2ColImplRegistry() {
  static std::vector<Im2ColImpl> registry;
  return registry;
}

const Im2ColImpl &ResolveIm2ColImpl(Target target) {
  const auto &registry = Im2ColImplRegistry();
  const Im2ColImpl *best_impl = nullptr;
  int best_priority = std::numeric_limits<int>::min();
  for (const Im2ColImpl &impl : registry) {
    if (impl.match_target(target) && impl.priority >= best_priority) {
      best_impl = &impl;
      best_priority = impl.priority;
    }
  }
  ICHECK(best_impl != nullptr)
      << "Im2Col requires a target-specific implementation, but no "
         "implementation is registered for "
      << target->str();
  return *best_impl;
}

Stmt LowerIm2ColForTarget(const Im2ColOpNode &op, const LowerArgs &lower_args,
                          AnalyzerContext *analyzer) {
  return ResolveIm2ColImpl(lower_args.target).lower(op, lower_args, analyzer);
}

bool MatchAnyIm2ColTarget(Target /*target*/) { return true; }

Stmt LowerIm2ColSIMT(const Im2ColOpNode &op, const LowerArgs &lower_args,
                     AnalyzerContext *analyzer) {
  const tirx::TensorVar &src = op.src_;
  const tirx::TensorVar &dst = op.dst_;
  const TensorRegion &dst_region = op.dstRegion_;

  Array<PrimExpr> src_shape = src.shape();
  ICHECK(src_shape.size() == 4);
  ICHECK(src.dtype() == dst.dtype());

  size_t ndim = dst_region->region.size();
  ICHECK(ndim >= 2) << "im2col dstRegion must have at least 2 dims";

  PrimExpr block_m = dst_region->region[ndim - 2]->extent;
  PrimExpr block_k = dst_region->region[ndim - 1]->extent;
  PrimVar i("i", block_m.ty());
  PrimVar j("j", block_k.ty());
  analyzer->Bind(i, Range::FromMinExtent(MakeZero(i.ty()), block_m));
  analyzer->Bind(j, Range::FromMinExtent(MakeZero(j.ty()), block_k));

  PrimExpr h_dim = src_shape[1];
  PrimExpr w_dim = src_shape[2];
  PrimExpr c_dim = src_shape[3];
  PrimExpr out_h =
      prim::FloorDiv(h_dim + IntImm::Int32(2 * op.padding_) -
                         IntImm::Int32((op.kernel_ - 1) * op.dilation_) -
                         IntImm::Int32(1),
                     IntImm::Int32(op.stride_)) +
      IntImm::Int32(1);
  PrimExpr out_w =
      prim::FloorDiv(w_dim + IntImm::Int32(2 * op.padding_) -
                         IntImm::Int32((op.kernel_ - 1) * op.dilation_) -
                         IntImm::Int32(1),
                     IntImm::Int32(op.stride_)) +
      IntImm::Int32(1);
  PrimExpr out_hw = out_h * out_w;

  PrimExpr k = op.c_step_ * block_k + j;
  PrimExpr m = op.nhw_step_ * block_m + i;
  PrimExpr access_h = prim::FloorDiv(prim::FloorMod(m, out_hw), out_w) *
                          IntImm::Int32(op.stride_) +
                      prim::FloorDiv(k, IntImm::Int32(op.kernel_) * c_dim) *
                          IntImm::Int32(op.dilation_) -
                      IntImm::Int32(op.padding_);
  PrimExpr access_w =
      prim::FloorMod(m, out_w) * IntImm::Int32(op.stride_) +
      prim::FloorMod(prim::FloorDiv(k, c_dim), IntImm::Int32(op.kernel_)) *
          IntImm::Int32(op.dilation_) -
      IntImm::Int32(op.padding_);

  PrimExpr in_bound = prim::And(prim::And(access_h >= MakeZero(access_h.ty()),
                                          access_w >= MakeZero(access_w.ty())),
                                prim::And(access_h < h_dim, access_w < w_dim));

  PrimExpr value = TensorLoad(src, {prim::FloorDiv(m, out_hw), access_h,
                                    access_w, prim::FloorMod(k, c_dim)});
  value = tvm::if_then_else(in_bound, value, MakeZero(dst.dtype()));

  Array<PrimExpr> dst_indices;
  dst_indices.reserve(ndim);
  for (size_t dim = 0; dim < ndim; ++dim) {
    const Range &range = dst_region->region[dim];
    if (dim == ndim - 2) {
      dst_indices.push_back(range->begin + i);
    } else if (dim == ndim - 1) {
      dst_indices.push_back(range->begin + j);
    } else {
      dst_indices.push_back(range->begin);
    }
  }

  Stmt body = TensorStore(dst, dst_indices, value);
  body = For(j, MakeZero(j.ty()), block_k, MakeOne(j.ty()), ForKind::kParallel,
             SeqStmt({body}));
  body = For(i, MakeZero(i.ty()), block_m, MakeOne(i.ty()), ForKind::kParallel,
             SeqStmt({body}));

  For fused_loop = ParallelLoopFuser::Fuse(body).as_or_throw<For>();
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

bool RegisterDefaultIm2Col() {
  RegisterIm2ColImpl(Im2ColImpl{
      "default.Im2Col",
      MatchAnyIm2ColTarget,
      0,
      LowerIm2ColSIMT,
  });
  return true;
}

const bool default_im2col_registered = RegisterDefaultIm2Col();

} // namespace

void RegisterCopyImpl(CopyImpl impl) {
  ICHECK(impl.name != nullptr);
  ICHECK(impl.match_target != nullptr);
  ICHECK(impl.infer_layout != nullptr);
  ICHECK(impl.lower != nullptr);
  CopyImplRegistry().push_back(impl);
}

void RegisterIm2ColImpl(Im2ColImpl impl) {
  ICHECK(impl.name != nullptr);
  ICHECK(impl.match_target != nullptr);
  ICHECK(impl.lower != nullptr);
  Im2ColImplRegistry().push_back(impl);
}

Copy::Copy(Array<Expr> args, OpAnnotations annotations) {
  ObjectPtr<CopyNode> node = make_object<CopyNode>();
  auto src_access = NormalizeToAccessRegion(args[0], kAccessRead);
  auto dst_access = NormalizeToAccessRegion(args[1], kAccessWrite);
  node->src = src_access.region->source.as_or_throw<tirx::TensorVar>();
  node->dst = dst_access.region->source.as_or_throw<tirx::TensorVar>();
  node->src_range = src_access.region->region;
  node->dst_range = dst_access.region->region;
  node->SetAccessRegions({src_access, dst_access});
  node->annotations = std::move(annotations);
  // Positional ABI: (src, dst[, barrier[, mbar_phase]]).
  // `barrier` is always a TensorLoad when present; IntImm(0) is an explicit
  // absent sentinel used when `mbar_phase` is provided without a barrier.
  if (args.size() >= 3U) {
    PrimExpr barrier = args[2].as_or_throw<PrimExpr>();
    if (!IsConstInt(barrier, 0)) {
      node->barrier = std::move(barrier);
    }
  }
  if (args.size() >= 4U) {
    node->mbar_phase = args[3].as_or_throw<PrimExpr>();
  }
  data_ = std::move(node);
}

TileOperator CopyNode::Clone() const {
  auto op = make_object<CopyNode>(*this);
  if (par_op_.defined()) {
    op->par_op_ = par_op_->Clone().as_or_throw<ParallelOp>();
  }
  return Copy(op);
}

LoopVarRanges CopyNode::MakeIterVars() const {
  auto scope_level = [](const tirx::TensorVar &b) -> int {
    const runtime::MemoryScope &s = b.scope();
    if (s == memory_scope::LocalFragment() || s == memory_scope::Local())
      return 2;
    if (s == memory_scope::Shared() || s == memory_scope::SharedDyn() ||
        s == memory_scope::Tmem())
      return 1;
    return 0;
  };

  int src_level = scope_level(src);
  int dst_level = scope_level(dst);
  bool base_is_src = (src_level >= dst_level);
  const Array<Range> &base_ranges = base_is_src ? src_range : dst_range;

  AnalyzerContext analyzer;

  size_t base_dim = 0, src_dim = 0;
  while (base_dim < base_ranges.size() && src_dim < src_range.size()) {
    while (base_dim < base_ranges.size() &&
           prim::IsOne(base_ranges[base_dim]->extent)) {
      ++base_dim;
    }
    while (src_dim < src_range.size() &&
           prim::IsOne(src_range[src_dim]->extent)) {
      ++src_dim;
    }
    if (base_dim < base_ranges.size() && src_dim < src_range.size()) {
      PrimExpr base_ext = base_ranges[base_dim]->extent;
      PrimExpr src_ext = src_range[src_dim]->extent;
      if (analyzer.CanProve(base_ext < src_ext)) {
        std::ostringstream oss;
        oss << "Selected loop range is smaller than original src range at "
               "matched non-1 dimension: "
            << "base(extent=" << base_ext
            << ", scope=" << (base_is_src ? src.scope() : dst.scope())
            << ", min=" << base_ranges[base_dim]->begin
            << ", base_dim=" << base_dim << ") < src(extent=" << src_ext
            << ", min=" << src_range[src_dim]->begin << ", src_dim=" << src_dim
            << ", scope=" << src.scope() << ") for src=" << src->name
            << ", dst=" << dst->name << "\n";
        oss << "src buffer: " << src->name << ", scope=" << src.scope() << "\n";
        oss << "dst buffer: " << dst->name << ", scope=" << dst.scope() << "\n";
        oss << "base_ranges[" << base_dim
            << "]: min=" << base_ranges[base_dim]->begin
            << ", extent=" << base_ext << "\n";
        oss << "src_ranges[" << src_dim
            << "]: min=" << src_range[src_dim]->begin << ", extent=" << src_ext
            << "\n";
        LOG(FATAL) << oss.str() << SpanHintSuffix({dst->loc, src->loc});
      }
      ++base_dim;
      ++src_dim;
    }
  }

  while (base_dim < base_ranges.size()) {
    ICHECK(prim::IsOne(base_ranges[base_dim]->extent))
        << "base_ranges has extra non-1 extent at dim " << base_dim;
    ++base_dim;
  }
  while (src_dim < src_range.size()) {
    ICHECK(prim::IsOne(src_range[src_dim]->extent))
        << "src_range has extra non-1 extent at dim " << src_dim;
    ++src_dim;
  }

  LoopVarRanges loop_vars;
  size_t idx = 0;
  for (size_t i = 0; i < base_ranges.size(); i++) {
    if (prim::IsOne(base_ranges[i]->extent))
      continue;
    PrimVar var(std::string{static_cast<char>('i' + idx)},
                base_ranges[i]->extent.ty());
    idx++;
    loop_vars.emplace_back(
        var, Range::FromMinExtent(MakeZero(var.ty()), base_ranges[i]->extent));
  }
  return loop_vars;
}

Array<PrimExpr> CopyNode::MakeIndices(const LoopVarRanges &ivs,
                                      int src_dst) const {
  Array<PrimExpr> indices;
  Array<Range> ranges = src_dst == 0 ? src_range : dst_range;
  size_t idx = 0;
  for (size_t i = 0; i < ranges.size(); i++) {
    if (prim::IsOne(ranges[i]->extent))
      indices.push_back(ranges[i]->begin);
    else {
      indices.push_back(ranges[i]->begin + ivs[idx].first);
      idx++;
    }
  }
  ICHECK(idx == ivs.size())
      << "idx = " << idx << ", ivs.size() = " << ivs.size()
      << "src name = " << src->name << ", dst name = " << dst->name;
  return indices;
}

Optional<PrimExpr> CopyNode::MakePredicate(AnalyzerContext *analyzer,
                                           const LoopVarRanges &ivs,
                                           Array<PrimExpr> extents,
                                           int src_dst) const {
  Array<Range> ranges = src_dst == 0 ? src_range : dst_range;

  Array<PrimExpr> cond_list;
  ICHECK(extents.size() == ranges.size()) << extents << " " << ranges;
  size_t idx = 0;
  for (size_t i = 0; i < ranges.size(); i++) {
    if (prim::IsOne(ranges[i]->extent))
      continue;
    PrimExpr idx_expr = ranges[i]->begin + ivs[idx].first;
    PrimExpr cond = idx_expr < extents[i];
    if (!analyzer->CanProve(cond, sym::ProofStrength::kSymbolicBound)) {
      cond_list.push_back(cond);
    }
    cond = idx_expr >= MakeZero(idx_expr.ty());
    if (!analyzer->CanProve(cond, sym::ProofStrength::kSymbolicBound)) {
      cond_list.push_back(cond);
    }
    idx++;
  }
  if (cond_list.empty())
    return std::nullopt;
  PrimExpr cond = cond_list[0];
  for (size_t i = 1; i < cond_list.size(); i++)
    cond = prim::And(cond, cond_list[i]);
  return cond;
}

For CopyNode::MakeSIMTLoop(AnalyzerContext *analyzer,
                           const Map<Var, String> &dtype_tags) const {
  Optional<String> effective_dst_tag = dst_dtype_tag.has_value()
                                           ? dst_dtype_tag
                                           : GetTensorDtypeTag(dtype_tags, dst);
  if (IsFP4UnpackLoad(src, dst, effective_dst_tag)) {
    LOG(FATAL) << "SIMT copy from packed global float4_e2m1fn to unpacked "
               << "shared float4_e2m1_unpacked is not supported; use "
               << "T.tma_copy() for FP4 unpack loads (src=" << src->name
               << ", dst=" << dst->name << ").";
  }

  LoopVarRanges loop_vars = MakeIterVars();
  bool is_scalar = loop_vars.empty();

  for (const auto &[var, dom] : loop_vars)
    analyzer->Bind(var, dom);
  ICHECK(loop_vars.size() <= src_range.size())
      << "loop_vars.size() = " << loop_vars.size()
      << ", src_range.size() = " << src_range.size() << ", src = " << src->name
      << ", dst = " << dst->name;

  ICHECK(loop_vars.size() <= dst_range.size())
      << "loop_vars.size() = " << loop_vars.size()
      << ", dst_range.size() = " << dst_range.size() << ", src = " << src->name
      << ", dst = " << dst->name;

  Array<PrimExpr> src_indices = MakeIndices(loop_vars, 0);
  Array<PrimExpr> dst_indices = MakeIndices(loop_vars, 1);

  Optional<PrimExpr> src_predicate =
      MakePredicate(analyzer, loop_vars, src.shape(), 0);
  Optional<PrimExpr> dst_predicate =
      MakePredicate(analyzer, loop_vars, dst.shape(), 1);

  PrimExpr value = TensorLoad(src, src_indices);
  if (src.dtype() != dst.dtype())
    value = prim::cast(value, dst.dtype());
  if (src_predicate.has_value()) {
    PrimExpr safe_value = MakeZero(src.dtype());
    if (src_oob_safe_value.has_value()) {
      safe_value = src_oob_safe_value.value();
    }
    if (safe_value.ty() != dst.dtype())
      safe_value = prim::cast(safe_value, dst.dtype());
    value = tvm::if_then_else(src_predicate.value(), value,
                              analyzer->Simplify(safe_value));
  }

  Stmt body = TensorStore(dst, dst_indices, value);
  if (dst_predicate.has_value())
    body = If(dst_predicate.value(), SeqStmt({body}));
  if (is_scalar) {
    PrimVar i_var("i", PrimType::Int(32));
    return For(i_var, IntImm::Int32(0), IntImm::Int32(1), IntImm::Int32(1),
               ForKind::kDefault, SeqStmt({body}));
  }

  for (int i = static_cast<int>(loop_vars.size()) - 1; i >= 0; i--) {
    Map<String, Any> loop_annotations;

    // Only attach the parallel related annotations on the outermost loop (i ==
    // 0)
    if (i == 0) {
      if (annotations.count(attr::kCoalescedWidth)) {
        loop_annotations.Set(attr::kCoalescedWidth,
                             annotations.Get(attr::kCoalescedWidth).value());
      }
      if (annotations.count(attr::kParallelLoopLayout)) {
        loop_annotations.Set(
            attr::kParallelLoopLayout,
            annotations.Get(attr::kParallelLoopLayout).value());
      }
    }

    const PrimVar &var = loop_vars[i].first;
    const Range &dom = loop_vars[i].second;
    body = For(var, MakeZero(var.ty()), dom->extent, MakeOne(var.ty()),
               ForKind::kParallel, SeqStmt({body}), loop_annotations);
  }
  return body.as_or_throw<For>();
}

LayoutMap CopyNode::InferLayout(const LayoutInferArgs &layout_args,
                                InferLevel level) const {
  return InferCopyLayout(*this, layout_args, level);
}

LayoutMap CopyNode::InferSIMTLayout(const LayoutInferArgs &layout_args,
                                    InferLevel level) const {
  if (!par_op_.defined()) {
    AnalyzerContext analyzer;
    par_op_ = ParallelOp(MakeSIMTLoop(&analyzer, layout_args.dtype_tags));
  }
  return par_op_->InferLayout(layout_args, level);
}

Stmt CopyNode::Lower(const LowerArgs &lower_args,
                     AnalyzerContext *analyzer) const {
  return LowerCopyForTarget(*this, lower_args, analyzer);
}

Im2ColOp::Im2ColOp(Array<Expr> args, OpAnnotations annotations) {
  ObjectPtr<Im2ColOpNode> node = make_object<Im2ColOpNode>();
  auto src_access = NormalizeToAccessRegion(args[0], kAccessRead);
  auto dst_access = NormalizeToAccessRegion(args[1], kAccessWrite);
  node->srcRegion_ = src_access.region;
  node->dstRegion_ = dst_access.region;
  node->SetAccessRegions({src_access, dst_access});
  node->src_ = node->srcRegion_->source.as_or_throw<tirx::TensorVar>();
  node->dst_ = node->dstRegion_->source.as_or_throw<tirx::TensorVar>();
  node->nhw_step_ = args[2].as_or_throw<PrimExpr>();
  node->c_step_ = args[3].as_or_throw<PrimExpr>();
  node->kernel_ = static_cast<int>(IntImmVal(args[4].as_or_throw<IntImm>()));
  node->stride_ = static_cast<int>(IntImmVal(args[5].as_or_throw<IntImm>()));
  node->dilation_ = static_cast<int>(IntImmVal(args[6].as_or_throw<IntImm>()));
  node->padding_ = static_cast<int>(IntImmVal(args[7].as_or_throw<IntImm>()));
  if (args.size() >= 9U) {
    PrimExpr barrier = args[8].as_or_throw<PrimExpr>();
    if (!IsConstInt(barrier, 0)) {
      node->barrier_ = std::move(barrier);
    }
  }
  if (args.size() >= 10U) {
    node->mbar_phase_ = args[9].as_or_throw<PrimExpr>();
  }
  if (auto val = TryGetIntAnnotation(annotations, "eviction_policy")) {
    node->eviction_policy_ = static_cast<int>(*val);
  } else {
    ICHECK(!annotations.count("eviction_policy"))
        << "eviction_policy annotation must be an integer";
  }
  node->annotations_ = std::move(annotations);
  data_ = std::move(node);
}

TileOperator Im2ColOpNode::Clone() const {
  auto op = make_object<Im2ColOpNode>(*this);
  return Im2ColOp(op);
}

Stmt Im2ColOpNode::Lower(const LowerArgs &lower_args,
                         AnalyzerContext *analyzer) const {
  return LowerIm2ColForTarget(*this, lower_args, analyzer);
}

LayoutMap Im2ColOpNode::InferLayout(const LayoutInferArgs &layout_args,
                                    InferLevel level) const {
  return {};
}

Call WithTileOpBarrier(const Call &call, PrimExpr barrier,
                       Optional<Op> override_op,
                       Optional<Attrs> override_attrs) {
  static const Op &copy_op = Op::Get("tl.tileop.copy");
  static const Op &async_copy_op = Op::Get("tl.tileop.async_copy");
  static const Op &tma_copy_op = Op::Get("tl.tileop.tma_copy");
  static const Op &copy_cluster_op = Op::Get("tl.tileop.copy_cluster");
  static const Op &im2col_op = Op::Get("tl.tileop.im2col");
  static const Op &c2d_im2col_op = Op::Get("tl.tileop.c2d_im2col");

  size_t barrier_slot = 0;
  if (call->op.same_as(copy_op) || call->op.same_as(async_copy_op) ||
      call->op.same_as(tma_copy_op)) {
    barrier_slot = 2;
  } else if (call->op.same_as(copy_cluster_op)) {
    barrier_slot = 3;
  } else if (call->op.same_as(im2col_op) || call->op.same_as(c2d_im2col_op)) {
    barrier_slot = 8;
  } else {
    LOG(FATAL) << "WithTileOpBarrier called on unsupported op: " << call->op;
  }
  Array<Expr> new_args = call->args;
  ICHECK_GE(new_args.size(), barrier_slot);
  if (new_args.size() == barrier_slot) {
    new_args.push_back(std::move(barrier));
  } else {
    new_args.Set(barrier_slot, std::move(barrier));
  }
  return Call(call->ty, override_op.value_or(call->op.as_or_throw<Op>()),
              std::move(new_args),
              override_attrs.has_value() ? override_attrs : call->attrs,
              call->ty_args, call->loc);
}

Optional<Call> WithTileOpMbarPhase(const Call &call, PrimExpr phase_expr) {
  static const Op &copy_op = Op::Get("tl.tileop.copy");
  static const Op &async_copy_op = Op::Get("tl.tileop.async_copy");
  static const Op &tma_copy_op = Op::Get("tl.tileop.tma_copy");
  static const Op &copy_cluster_op = Op::Get("tl.tileop.copy_cluster");
  static const Op &im2col_op = Op::Get("tl.tileop.im2col");
  static const Op &c2d_im2col_op = Op::Get("tl.tileop.c2d_im2col");
  static const Op &gemm_op = Op::Get("tl.tileop.gemm");
  static const Op &wgmma_gemm_op = Op::Get("tl.tileop.wgmma_gemm");
  static const Op &tcgen05_gemm_op = Op::Get("tl.tileop.tcgen05_gemm");
  static const Op &gemm_bs_op = Op::Get("tl.tileop.gemm_blockscaled");
  // tl.tileop.tcgen05_gemm_blockscaled is registered in src/cuda/ and absent
  // in USE_CUDA=OFF builds (e.g. ROCm-only or Ascend-only builds).
  const auto *op_obj = call->op.as<OpObj>();
  const bool is_tcgen05_gemm_bs =
      op_obj != nullptr && op_obj->name == "tl.tileop.tcgen05_gemm_blockscaled";

  Array<Expr> new_args = call->args;
  if (call->op.same_as(copy_op) || call->op.same_as(async_copy_op) ||
      call->op.same_as(tma_copy_op)) {
    if (new_args.size() >= 4U) {
      return std::nullopt;
    }
    if (new_args.size() == 2U) {
      new_args.push_back(IntImm::Int32(0));
    }
    new_args.push_back(std::move(phase_expr));
  } else if (call->op.same_as(copy_cluster_op)) {
    if (new_args.size() >= 5U) {
      return std::nullopt;
    }
    if (new_args.size() == 3U) {
      new_args.push_back(IntImm::Int32(0));
    }
    new_args.push_back(std::move(phase_expr));
  } else if (call->op.same_as(im2col_op) || call->op.same_as(c2d_im2col_op)) {
    if (new_args.size() >= 10U) {
      return std::nullopt;
    }
    if (new_args.size() == 8U) {
      new_args.push_back(IntImm::Int32(0));
    }
    new_args.push_back(std::move(phase_expr));
  } else if (call->op.same_as(gemm_op) || call->op.same_as(wgmma_gemm_op) ||
             call->op.same_as(tcgen05_gemm_op)) {
    if (new_args.size() >= 14U) {
      return std::nullopt;
    }
    ICHECK_EQ(new_args.size(), 13U);
    new_args.push_back(std::move(phase_expr));
  } else if (call->op.same_as(gemm_bs_op) || is_tcgen05_gemm_bs) {
    if (new_args.size() >= 17U) {
      return std::nullopt;
    }
    ICHECK_EQ(new_args.size(), 16U);
    new_args.push_back(std::move(phase_expr));
  } else {
    return std::nullopt;
  }
  return Call(call->ty, call->op, std::move(new_args), call->attrs,
              call->ty_args, call->loc);
}

TIR_REGISTER_TL_TILE_OP(Copy, copy)

TIR_REGISTER_TL_TILE_OP(Im2ColOp, im2col)

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tl.tileop.copy")
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyCopyBlockAnnotations,
                                              /*override=*/true);

  OpDef("tl.tileop.copy_cluster")
      .set_attr<OpBuilderFunc>(
          "TLOpBuilder",
          [](Array<Expr> args, OpAnnotations annotations) -> TileOperator {
            ICHECK_GE(args.size(), 3U)
                << "tl.tileop.copy_cluster expects (src, dst, dst_block[, "
                   "barrier[, mbar_phase]])";
            Copy copy({args[0], args[1]}, std::move(annotations));
            auto *node = const_cast<CopyNode *>(copy.get());
            node->dst_block = args[2].as_or_throw<PrimExpr>();
            if (args.size() >= 4U) {
              PrimExpr barrier = args[3].as_or_throw<PrimExpr>();
              if (!IsConstInt(barrier, 0)) {
                node->barrier = std::move(barrier);
              }
            }
            if (args.size() >= 5U) {
              node->mbar_phase = args[4].as_or_throw<PrimExpr>();
            }
            return copy;
          },
          /*override=*/true)
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyCopyBlockAnnotations,
                                              /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque,
                /*override=*/true)
      .expose();

  OpDef("tl.tileop.tma_gather4")
      .set_attr<OpBuilderFunc>(
          "TLOpBuilder",
          [](Array<Expr> args, OpAnnotations annotations) -> TileOperator {
            ICHECK_EQ(args.size(), 8U)
                << "tl.tileop.tma_gather4 expects (src, dst, barrier, col, "
                   "row0, row1, row2, row3)";
            OpAnnotations ann = std::move(annotations);
            ann.Set("is_gather4", IntImm::Int32(1));
            Copy copy({args[0], args[1]}, std::move(ann));
            auto *node = const_cast<CopyNode *>(copy.get());
            node->barrier = args[2].as_or_throw<PrimExpr>();
            node->gather4_col = args[3].as_or_throw<PrimExpr>();
            node->gather4_rows = {args[4].as_or_throw<PrimExpr>(),
                                  args[5].as_or_throw<PrimExpr>(),
                                  args[6].as_or_throw<PrimExpr>(),
                                  args[7].as_or_throw<PrimExpr>()};
            return copy;
          },
          /*override=*/true)
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyCopyBlockAnnotations,
                                              /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque,
                /*override=*/true)
      .expose();

  OpDef("tl.tileop.tma_scatter4")
      .set_attr<OpBuilderFunc>(
          "TLOpBuilder",
          [](Array<Expr> args, OpAnnotations annotations) -> TileOperator {
            ICHECK_EQ(args.size(), 7U)
                << "tl.tileop.tma_scatter4 expects (src, dst, col, "
                   "row0, row1, row2, row3)";
            OpAnnotations ann = std::move(annotations);
            ann.Set("is_scatter4", IntImm::Int32(1));
            Copy copy({args[0], args[1]}, std::move(ann));
            auto *node = const_cast<CopyNode *>(copy.get());
            node->gather4_col = args[2].as_or_throw<PrimExpr>();
            node->gather4_rows = {args[3].as_or_throw<PrimExpr>(),
                                  args[4].as_or_throw<PrimExpr>(),
                                  args[5].as_or_throw<PrimExpr>(),
                                  args[6].as_or_throw<PrimExpr>()};
            return copy;
          },
          /*override=*/true)
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyCopyBlockAnnotations,
                                              /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque,
                /*override=*/true)
      .expose();

  OpDef("tl.tileop.async_copy")
      .set_attr<OpBuilderFunc>(
          "TLOpBuilder",
          [](Array<Expr> args, OpAnnotations annotations) -> TileOperator {
            OpAnnotations ann = annotations;
            ann.Set("is_async_copy", IntImm::Int32(1));
            return Copy(std::move(args), std::move(ann));
          },
          /*override=*/true)
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyCopyBlockAnnotations,
                                              /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque,
                /*override=*/true)
      .expose();

  OpDef("tl.tileop.tma_copy")
      .set_attr<OpBuilderFunc>(
          "TLOpBuilder",
          [](Array<Expr> args, OpAnnotations annotations) -> TileOperator {
            OpAnnotations ann = annotations;
            ann.Set("is_tma_copy", IntImm::Int32(1));
            return Copy(std::move(args), std::move(ann));
          },
          /*override=*/true)
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyCopyBlockAnnotations,
                                              /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque,
                /*override=*/true)
      .expose();

  // Deprecated compatibility alias. Prefer tl.tileop.im2col.
  OpDef("tl.tileop.c2d_im2col")
      .set_attr<OpBuilderFunc>(
          "TLOpBuilder",
          [](Array<Expr> args, OpAnnotations annotations) -> TileOperator {
            return Im2ColOp(std::move(args), std::move(annotations));
          },
          /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque,
                /*override=*/true)
      .expose();

  CopyNode::RegisterReflection();
  Im2ColOpNode::RegisterReflection();
  RegisterMetadataDocTranslate<CopyNode>();
  RegisterMetadataDocTranslate<Im2ColOpNode>();
}

} // namespace tl
} // namespace tvm
