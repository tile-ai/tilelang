/*!
 * \file tl/op/copy.cc
 * \brief Define the copy operator, backend dispatch, and shared normal-copy
 *        lowering helpers.
 */

#include "copy.h"
#include "../transform/common/loop_fusion_utils.h"
#include "../transform/loop_partition.h"
#include "../transform/loop_vectorize.h"
#include "span_utils.h"
#include "support/check.h"
#include "utils.h"
#include <tvm/ir/cast.h>
#include <tvm/runtime/logging.h>

#include "builtin.h"
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/op_attr_types.h>

#include <limits>
#include <sstream>
#include <unordered_set>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

bool IsRelayoutEligibleFragmentCopy(const CopyNode &op, const Target &target) {
  return target.defined() && target->GetTargetDeviceType() != kDLCPU &&
         IsFragmentBuffer(op.src) && IsFragmentBuffer(op.dst) &&
         !op.annotations.count(attr::kParallelLoopLayout);
}

bool FragmentThreadsContainedIn(const Fragment &frag,
                                const Range &thread_bounds,
                                arith::Analyzer *analyzer) {
  Range frag_range = frag->ThreadRange();
  PrimExpr frag_min = frag_range.defined()
                          ? frag_range->min
                          : make_zero(thread_bounds->min.dtype());
  PrimExpr frag_ext =
      frag_range.defined() ? frag_range->extent : frag->ThreadExtent();
  return analyzer->CanProve(frag_min >= thread_bounds->min &&
                            frag_min + frag_ext <=
                                thread_bounds->min + thread_bounds->extent);
}

bool CanRelayoutFragmentCopy(const CopyNode &op, const LowerArgs &lower_args,
                             arith::Analyzer *analyzer) {
  if (!IsRelayoutEligibleFragmentCopy(op, lower_args.target) ||
      lower_args.alloc_shared_workspace == nullptr ||
      lower_args.has_multi_dim_thread_block) {
    return false;
  }
  if (auto pass_ctx = tvm::transform::PassContext::Current();
      pass_ctx->GetConfig<Bool>(kDisableThreadStorageSync, Bool(false))
          .value()
          ->value) {
    return false;
  }
  auto src_it = lower_args.layout_map.find(op.src);
  auto dst_it = lower_args.layout_map.find(op.dst);
  if (src_it == lower_args.layout_map.end() ||
      dst_it == lower_args.layout_map.end()) {
    return false;
  }
  auto src_frag = (*src_it).second.as<Fragment>();
  auto dst_frag = (*dst_it).second.as<Fragment>();
  if (!src_frag.has_value() || !dst_frag.has_value()) {
    return false;
  }
  // Reject slices whose offsets or extents may vary per thread (referencing
  // threadIdx, a BufferLoad, a Call, or a Bind var backed by a BufferLoad):
  // evaluating src_range on the source-owning thread and dst_range on the
  // destination-owning thread would silently disagree on which slice is copied.
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> thread_index_vars;
  PostOrderVisit(lower_args.thread_index, [&](const ObjectRef &node) {
    if (const auto *v = node.as<VarNode>()) {
      thread_index_vars.insert(GetRef<Var>(v));
    }
  });
  auto range_may_be_thread_varying = [&](const Array<Range> &ranges) {
    for (const Range &r : ranges) {
      bool varying = false;
      auto check = [&](const PrimExpr &e) {
        PostOrderVisit(e, [&](const ObjectRef &node) {
          if (node->IsInstance<BufferLoadNode>() ||
              node->IsInstance<CallNode>()) {
            varying = true;
          } else if (const auto *v = node.as<VarNode>()) {
            Var var = GetRef<Var>(v);
            if (thread_index_vars.count(var) ||
                lower_args.bind_var_to_expr.count(var)) {
              varying = true;
            }
          }
        });
      };
      check(r->min);
      check(r->extent);
      if (varying) {
        return true;
      }
    }
    return false;
  };
  if (range_may_be_thread_varying(op.src_range) ||
      range_may_be_thread_varying(op.dst_range)) {
    return false;
  }
  // Every source element in op.src_range (including extent-1 sliced dims) must
  // be provably in-bounds of op.src: an out-of-bounds fragment coordinate has
  // no owning thread in src_frag to write a fill value into the staging buffer.
  if (op.src_range.size() != op.src->shape.size()) {
    return false;
  }
  for (size_t i = 0; i < op.src_range.size(); ++i) {
    const Range &r = op.src_range[i];
    if (!analyzer->CanProve(r->min >= 0 &&
                            r->min + r->extent <= op.src->shape[i])) {
      return false;
    }
  }
  // Every source- and destination-owning thread must participate in the
  // staging exchange; otherwise a partial-thread branch (e.g. if tx < 32 on
  // 64-thread fragments) would leave staging slots uninitialized.
  return FragmentThreadsContainedIn(src_frag.value(), lower_args.thread_bounds,
                                    analyzer) &&
         FragmentThreadsContainedIn(dst_frag.value(), lower_args.thread_bounds,
                                    analyzer);
}

// Choose a byte-addressable (>= 8-bit) staging dtype that preserves vector
// lanes and avoids sub-byte non-atomic read-modify-write races.
DataType SelectStagingDType(DataType src_dtype, DataType dst_dtype) {
  DataType result = dst_dtype;
  if (dst_dtype.bits() < 8) {
    if (dst_dtype.is_int()) {
      result = DataType::Int(8, dst_dtype.lanes());
    } else if (dst_dtype.is_uint() || dst_dtype.is_bool()) {
      result = DataType::UInt(8, dst_dtype.lanes());
    } else if (src_dtype.bits() >= 8 && !src_dtype.is_int() &&
               !src_dtype.is_uint() && !src_dtype.is_bool() &&
               src_dtype.lanes() == dst_dtype.lanes()) {
      // Sub-byte float target (e.g. fp32 -> float4_e2m1fn): keep src_dtype so
      // rounding happens once on shared->frag without double rounding via fp16.
      result = src_dtype;
    } else {
      result = DataType::Float(16, dst_dtype.lanes());
    }
  }
  ICHECK_GE(result.bits(), 8)
      << "Staging buffer dtype must be at least 8-bit, got " << result;
  ICHECK_EQ(result.lanes(), dst_dtype.lanes())
      << "Staging buffer dtype must preserve vector lanes: " << result << " vs "
      << dst_dtype;
  return result;
}

// Lower a fragment->fragment copy whose endpoints hold incompatible thread
// mappings by bouncing through a dynamic shared-memory staging buffer.
// Downstream MergeSharedMemoryAllocations reuses this buffer with other
// shared.dyn allocations, and ThreadSync inserts the barrier between the two
// halves. Future intra-warp shuffle planners (#5275) can plug in ahead of
// this shared-bounce fallback without changing LayoutInference or LowerTileOp.
Stmt LowerFragmentRelayout(const CopyNode &op, const LowerArgs &lower_args,
                           arith::Analyzer *analyzer) {
  ICHECK(lower_args.alloc_shared_workspace != nullptr)
      << "Cannot stage fragment->fragment copy without alloc_shared_workspace";
  // The original fragment->fragment copy iterates over op.src_range
  // (src_level == dst_level -> base_is_src == true). Size the staging buffer
  // to op.src_range and clamp each non-1 destination extent to the matching
  // source extent so both halves share the exact same iteration domain while
  // preserving each endpoint's starting offset and bounds predicate.
  Array<PrimExpr> staging_shape;
  Array<Range> staging_range;
  staging_shape.reserve(op.src_range.size());
  staging_range.reserve(op.src_range.size());
  for (const Range &r : op.src_range) {
    staging_shape.push_back(r->extent);
    staging_range.push_back(
        Range::FromMinExtent(make_zero(r->extent.dtype()), r->extent));
  }

  Array<Range> aligned_dst_range;
  aligned_dst_range.reserve(op.dst_range.size());
  size_t src_dim = 0;
  for (const Range &r : op.dst_range) {
    if (is_one(r->extent)) {
      aligned_dst_range.push_back(r);
      continue;
    }
    while (src_dim < op.src_range.size() &&
           is_one(op.src_range[src_dim]->extent)) {
      ++src_dim;
    }
    ICHECK_LT(src_dim, op.src_range.size())
        << "Destination range has more non-1 dimensions than source range";
    aligned_dst_range.push_back(
        Range::FromMinExtent(r->min, op.src_range[src_dim]->extent));
    ++src_dim;
  }

  DataType staging_dtype = SelectStagingDType(op.src->dtype, op.dst->dtype);
  Buffer staging = lower_args.alloc_shared_workspace(
      staging_shape, staging_dtype, "copy_staging");

  auto make_half = [](const Buffer &src, const Array<Range> &src_range,
                      const Buffer &dst, const Array<Range> &dst_range) {
    auto node = make_object<CopyNode>();
    node->src = src;
    node->dst = dst;
    node->src_range = src_range;
    node->dst_range = dst_range;
    node->SetAccessRegions({{BufferRegion(src, src_range), kAccessRead},
                            {BufferRegion(dst, dst_range), kAccessWrite}});
    return Copy(node);
  };

  Copy to_shared = make_half(op.src, op.src_range, staging, staging_range);
  Copy from_shared =
      make_half(staging, staging_range, op.dst, aligned_dst_range);
  Stmt stmt_to_shared = LowerNormalCopy(*to_shared.get(), lower_args, analyzer);
  Stmt stmt_from_shared =
      LowerNormalCopy(*from_shared.get(), lower_args, analyzer);
  return SeqStmt({stmt_to_shared, stmt_from_shared});
}

} // namespace

Stmt LowerNormalCopy(const CopyNode &op, const LowerArgs &lower_args,
                     arith::Analyzer *analyzer) {
  bool is_cpu_target = lower_args.target->GetTargetDeviceType() == kDLCPU;
  auto simt_loop = op.MakeSIMTLoop(analyzer);
  auto fused_loop = Downcast<For>(ParallelLoopFuser::Fuse(simt_loop));

  For vectorized_thread_loop;
  auto par_op = ParallelOp(fused_loop);

  if (is_cpu_target || IsLocalBuffer(op.src) || IsLocalBuffer(op.dst)) {
    if (IsLocalBuffer(op.src) && !IsLocalBuffer(op.dst)) {
      // A conflict write only occurs when multiple threads write to the same
      // global address. If any dst_range dimension's min depends on the thread
      // index, each thread targets a distinct location and there is no
      // conflict. The thread index is an expression: collect the variables it
      // uses by identity (the real threadIdx.x Var on GPU; none when it is a
      // constant, e.g. 0 on CPU).
      std::unordered_set<const VarNode *> thread_index_vars;
      tirx::UsesVar(lower_args.thread_index, [&](const VarNode *v) {
        thread_index_vars.insert(v);
        return false;
      });
      bool dst_depends_on_thread = false;
      for (const auto &range : op.dst_range) {
        if (tirx::UsesVar(range->min, [&](const VarNode *v) {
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
    vectorized_thread_loop = VectorizeLoop(fused_loop, lower_args.layout_map);
    return vectorized_thread_loop;
  }

  bool can_relayout = CanRelayoutFragmentCopy(op, lower_args, analyzer);
  std::vector<InferLevel> levels = {InferLevel::kCommon, InferLevel::kStrict,
                                    InferLevel::kFree};
  try {
    for (auto level : levels) {
      par_op->InferLayout({lower_args.target,
                           lower_args.thread_bounds,
                           lower_args.layout_map,
                           analyzer,
                           lower_args.buffer_remap,
                           {}},
                          level);
    }
  } catch (const LayoutConflictException &) {
    if (!can_relayout) {
      throw;
    }
    return LowerFragmentRelayout(op, lower_args, analyzer);
  }
  auto loop_layout = par_op->GetLoopLayout();
  return LowerParallelLoop(
      par_op->GetRoot(), loop_layout, lower_args.thread_index, analyzer,
      lower_args.layout_map, par_op->GetPredicate(lower_args.thread_index),
      /*parallel_loop=*/true, par_op->LoopLayoutRequiresPaddingGuard());
}

namespace {

TileOperator ApplyCopyBlockAnnotations(TileOperator tile_op,
                                       BlockAnnotations block_annotations) {
  Copy copy = Downcast<Copy>(tile_op);

  // Safe because this handler is invoked immediately after TLOpBuilder creates
  // a fresh CopyNode, before the node escapes ParseOperator.
  auto *node = const_cast<CopyNode *>(copy.operator->());
  ICHECK(node != nullptr);

  node->src_oob_safe_value = PrimExpr();
  auto safe_value_map_obj = block_annotations.Get(attr::kSafeValueMap);
  if (!safe_value_map_obj) {
    return copy;
  }

  auto safe_value_map =
      Downcast<Map<Var, PrimExpr>>(safe_value_map_obj.value());
  auto it = safe_value_map.find(node->src->data);
  if (it != safe_value_map.end()) {
    node->src_oob_safe_value = (*it).second;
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
                        arith::Analyzer *analyzer) {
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
                          arith::Analyzer *analyzer) {
  return ResolveIm2ColImpl(lower_args.target).lower(op, lower_args, analyzer);
}

bool MatchAnyIm2ColTarget(Target /*target*/) { return true; }

Stmt LowerIm2ColSIMT(const Im2ColOpNode &op, const LowerArgs &lower_args,
                     arith::Analyzer *analyzer) {
  const Buffer &src = op.src_;
  const Buffer &dst = op.dst_;
  const BufferRegion &dst_region = op.dstRegion_;

  ICHECK(src->shape.size() == 4);
  ICHECK(src->dtype == dst->dtype);

  size_t ndim = dst_region->region.size();
  ICHECK(ndim >= 2) << "im2col dstRegion must have at least 2 dims";

  PrimExpr block_m = dst_region->region[ndim - 2]->extent;
  PrimExpr block_k = dst_region->region[ndim - 1]->extent;
  Var i("i", block_m.dtype());
  Var j("j", block_k.dtype());
  analyzer->Bind(i, Range::FromMinExtent(make_zero(i.dtype()), block_m));
  analyzer->Bind(j, Range::FromMinExtent(make_zero(j.dtype()), block_k));

  PrimExpr h_dim = src->shape[1];
  PrimExpr w_dim = src->shape[2];
  PrimExpr c_dim = src->shape[3];
  PrimExpr out_h =
      FloorDiv(h_dim + 2 * op.padding_ - (op.kernel_ - 1) * op.dilation_ - 1,
               op.stride_) +
      1;
  PrimExpr out_w =
      FloorDiv(w_dim + 2 * op.padding_ - (op.kernel_ - 1) * op.dilation_ - 1,
               op.stride_) +
      1;
  PrimExpr out_hw = out_h * out_w;

  PrimExpr k = op.c_step_ * block_k + j;
  PrimExpr m = op.nhw_step_ * block_m + i;
  PrimExpr access_h = FloorDiv(FloorMod(m, out_hw), out_w) * op.stride_ +
                      FloorDiv(k, op.kernel_ * c_dim) * op.dilation_ -
                      op.padding_;
  PrimExpr access_w = FloorMod(m, out_w) * op.stride_ +
                      FloorMod(FloorDiv(k, c_dim), op.kernel_) * op.dilation_ -
                      op.padding_;

  PrimExpr in_bound = And(And(access_h >= make_zero(access_h.dtype()),
                              access_w >= make_zero(access_w.dtype())),
                          And(access_h < h_dim, access_w < w_dim));

  PrimExpr value = BufferLoad(
      src, {FloorDiv(m, out_hw), access_h, access_w, FloorMod(k, c_dim)});
  value = if_then_else(in_bound, value, make_zero(dst->dtype));

  Array<PrimExpr> dst_indices;
  dst_indices.reserve(ndim);
  for (size_t dim = 0; dim < ndim; ++dim) {
    const Range &range = dst_region->region[dim];
    if (dim == ndim - 2) {
      dst_indices.push_back(range->min + i);
    } else if (dim == ndim - 1) {
      dst_indices.push_back(range->min + j);
    } else {
      dst_indices.push_back(range->min);
    }
  }

  Stmt body = BufferStore(dst, value, dst_indices);
  body = For(j, make_zero(j.dtype()), block_k, ForKind::kParallel, body);
  body = For(i, make_zero(i.dtype()), block_m, ForKind::kParallel, body);

  auto fused_loop = Downcast<For>(ParallelLoopFuser::Fuse(Downcast<For>(body)));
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
      /*parallel_loop=*/true, par_op->LoopLayoutRequiresPaddingGuard());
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

// Constructs a Copy operator node from call arguments and annotations.
// args[0]: source region, args[1]: destination region
// annotations: Map containing common SIMT hints and backend-specific metadata.
Copy::Copy(Array<PrimExpr> args, Map<String, ObjectRef> annotations) {
  ObjectPtr<CopyNode> node = make_object<CopyNode>();
  auto src_access = NormalizeToAccessRegion(args[0], kAccessRead);
  auto dst_access = NormalizeToAccessRegion(args[1], kAccessWrite);
  node->src = src_access.region->buffer;
  node->dst = dst_access.region->buffer;
  node->src_range = src_access.region->region;
  node->dst_range = dst_access.region->region;
  node->SetAccessRegions({src_access, dst_access});
  // Copy annotations from the Call node
  node->annotations = annotations;
  if (auto dst_block = node->annotations.Get("dst_block")) {
    if (auto int_imm = dst_block->as<IntImmNode>()) {
      if (int_imm->value != -1) {
        node->dst_block = Integer(int_imm->value);
      }
    } else {
      node->dst_block = Downcast<PrimExpr>(dst_block.value());
    }
  }
  data_ = std::move(node);
}

// Creates a shallow clone of this CopyNode.
TileOperator CopyNode::Clone() const {
  auto op = make_object<CopyNode>(*this);
  if (par_op_.defined()) {
    op->par_op_ = Downcast<ParallelOp>(par_op_->Clone());
  }
  return Copy(op);
}

// Creates iterator variables for dimensions with extent > 1.
Array<IterVar> CopyNode::MakeIterVars() const {
  // Choose the range set from the lowest-level memory scope between src and
  // dst. Scope levels: global < shared/shared.dyn/shared.tmem < local.fragment
  // (fragment)
  auto scope_level = [](const Buffer &b) -> int {
    String s = b.scope();
    if (s == "local.fragment" || s == "local")
      return 2;
    if (s == "shared" || s == "shared.dyn" || s == "shared.tmem")
      return 1;
    // default to global level for unknown scopes
    return 0;
  };

  int src_level = scope_level(src);
  int dst_level = scope_level(dst);
  bool base_is_src = (src_level >= dst_level);
  const Array<Range> &base_ranges = base_is_src ? src_range : dst_range;

  // Sanity check: when switching away from the original (src_range),
  // ensure the chosen base ranges are not provably smaller than the original
  // per dimension. This guards against generating undersized loop domains.
  // Improved logic: use two pointers to traverse both base_ranges and
  // src_range, skipping dimensions with extent == 1. The number of non-1
  // extents must match.
  arith::Analyzer analyzer;

  size_t base_dim = 0, src_dim = 0;
  while (base_dim < base_ranges.size() && src_dim < src_range.size()) {
    // Skip base extents that are 1
    while (base_dim < base_ranges.size() &&
           is_one(base_ranges[base_dim]->extent)) {
      ++base_dim;
    }
    // Skip src extents that are 1
    while (src_dim < src_range.size() && is_one(src_range[src_dim]->extent)) {
      ++src_dim;
    }
    // Both indices now at non-1, or at end
    if (base_dim < base_ranges.size() && src_dim < src_range.size()) {
      PrimExpr base_ext = base_ranges[base_dim]->extent;
      PrimExpr src_ext = src_range[src_dim]->extent;
      // Only fail if base extent is provably smaller than src extent
      if (analyzer.CanProve(base_ext < src_ext)) {
        std::ostringstream oss;
        oss << "Selected loop range is smaller than original src range at "
               "matched non-1 dimension: "
            << "base(extent=" << base_ext
            << ", scope=" << (base_is_src ? src.scope() : dst.scope())
            << ", min=" << base_ranges[base_dim]->min
            << ", base_dim=" << base_dim << ") < src(extent=" << src_ext
            << ", min=" << src_range[src_dim]->min << ", src_dim=" << src_dim
            << ", scope=" << src.scope() << ") for src=" << src->name
            << ", dst=" << dst->name << "\n";
        oss << "src buffer: " << src->name << ", scope=" << src.scope() << "\n";
        oss << "dst buffer: " << dst->name << ", scope=" << dst.scope() << "\n";
        oss << "base_ranges[" << base_dim
            << "]: min=" << base_ranges[base_dim]->min
            << ", extent=" << base_ext << "\n";
        oss << "src_ranges[" << src_dim << "]: min=" << src_range[src_dim]->min
            << ", extent=" << src_ext << "\n";
        LOG(FATAL) << oss.str() << SpanHintSuffix({dst->span, src->span});
      }
      ++base_dim;
      ++src_dim;
    }
  }

  // Any remaining unmatched dimensions in either range must all have extent ==
  // 1
  while (base_dim < base_ranges.size()) {
    ICHECK(is_one(base_ranges[base_dim]->extent))
        << "base_ranges has extra non-1 extent at dim " << base_dim;
    ++base_dim;
  }
  while (src_dim < src_range.size()) {
    ICHECK(is_one(src_range[src_dim]->extent))
        << "src_range has extra non-1 extent at dim " << src_dim;
    ++src_dim;
  }

  Array<IterVar> loop_vars;
  size_t idx = 0;
  for (size_t i = 0; i < base_ranges.size(); i++) {
    if (is_one(base_ranges[i]->extent))
      continue;
    Var var = Var(std::string{char('i' + idx)}, base_ranges[i]->extent->dtype);
    idx++;
    loop_vars.push_back(
        {Range(0, base_ranges[i]->extent), var, IterVarType::kDataPar});
  }
  return loop_vars;
}

// Generates index expressions for accessing src (src_dst=0) or dst (src_dst=1)
// buffers.
Array<PrimExpr> CopyNode::MakeIndices(const Array<IterVar> &ivs,
                                      int src_dst) const {
  Array<PrimExpr> indices;
  Array<Range> ranges = src_dst == 0 ? src_range : dst_range;
  size_t idx = 0;
  for (size_t i = 0; i < ranges.size(); i++) {
    if (is_one(ranges[i]->extent))
      indices.push_back(ranges[i]->min);
    else {
      indices.push_back(ranges[i]->min + ivs[idx]->var);
      idx++;
    }
  }
  ICHECK(idx == ivs.size())
      << "idx = " << idx << ", ivs.size() = " << ivs.size()
      << "src name = " << src->name << ", dst name = " << dst->name;
  return indices;
}

// Builds a boundary predicate for memory accesses.
// Returns a conjunction of bounds checks, or empty PrimExpr if all checks pass.
PrimExpr CopyNode::MakePredicate(arith::Analyzer *analyzer,
                                 const Array<IterVar> &ivs,
                                 Array<PrimExpr> extents, int src_dst) const {
  Array<Range> ranges = src_dst == 0 ? src_range : dst_range;

  Array<PrimExpr> cond_list;
  ICHECK(extents.size() == ranges.size()) << extents << " " << ranges;
  size_t idx = 0;
  for (size_t i = 0; i < ranges.size(); i++) {
    if (is_one(ranges[i]->extent))
      continue;
    PrimExpr cond = ranges[i]->min + ivs[idx]->var < extents[i];
    if (!analyzer->CanProve(cond, arith::ProofStrength::kSymbolicBound)) {
      cond_list.push_back(cond);
    }
    cond = ranges[i]->min + ivs[idx]->var >= 0;
    if (!analyzer->CanProve(cond, arith::ProofStrength::kSymbolicBound)) {
      cond_list.push_back(cond);
    }
    idx++;
  }
  if (cond_list.empty())
    return {};
  else {
    PrimExpr cond = cond_list[0];
    for (size_t i = 1; i < cond_list.size(); i++)
      cond = And(cond, cond_list[i]);
    return cond;
  }
}

// Constructs a SIMT-style nested loop that implements the copy.
For CopyNode::MakeSIMTLoop(arith::Analyzer *analyzer) const {
  if (IsFP4UnpackLoad(src, dst)) {
    LOG(FATAL) << "SIMT copy from packed global float4_e2m1fn to unpacked "
               << "shared float4_e2m1_unpacked is not supported; use "
               << "T.tma_copy() for FP4 unpack loads (src=" << src->name
               << ", dst=" << dst->name << ").";
  }

  Array<IterVar> loop_vars = MakeIterVars();
  bool is_scalar = loop_vars.empty();

  for (const auto &iv : loop_vars)
    analyzer->Bind(iv->var, iv->dom);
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

  PrimExpr src_predicate = MakePredicate(analyzer, loop_vars, src->shape, 0);
  PrimExpr dst_predicate = MakePredicate(analyzer, loop_vars, dst->shape, 1);

  PrimExpr value = BufferLoad(src, src_indices);
  if (src->dtype != dst->dtype)
    value = Cast(dst->dtype, value);
  if (src_predicate.defined()) {
    PrimExpr safe_value = make_zero(src->dtype);
    if (src_oob_safe_value.defined()) {
      safe_value = src_oob_safe_value.value();
    }
    if (safe_value.dtype() != dst->dtype)
      safe_value = Cast(dst->dtype, safe_value);
    value = if_then_else(src_predicate, value, analyzer->Simplify(safe_value));
  }

  Stmt body = BufferStore(dst, value, dst_indices);
  if (dst_predicate.defined())
    body = IfThenElse(dst_predicate, body);
  if (is_scalar) {
    return For(Var("i"), 0, 1, ForKind::kSerial, body);
  }

  for (int i = loop_vars.size() - 1; i >= 0; i--) {
    Map<String, ObjectRef> loop_annotations;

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

    body = For(loop_vars[i]->var, 0, loop_vars[i]->dom->extent,
               ForKind::kParallel, body, std::nullopt, loop_annotations);
  }
  return Downcast<For>(body);
}

LayoutMap CopyNode::InferLayout(const LayoutInferArgs &layout_args,
                                InferLevel level) const {
  return InferCopyLayout(*this, layout_args, level);
}

LayoutMap CopyNode::InferSIMTLayout(const LayoutInferArgs &layout_args,
                                    InferLevel level) const {
  if (IsRelayoutEligibleFragmentCopy(*this, layout_args.target)) {
    if (level == InferLevel::kCommon) {
      // Defer fragment->fragment propagation until strict-anchored T.gemm /
      // T.Parallel / T.reduce chains settle so propagation order cannot
      // trigger spurious downstream conflicts.
      if (layout_args.layout_map.count(src) &&
          layout_args.layout_map.count(dst)) {
        deferred_common_both_mapped_ = true;
      }
      return {};
    }
    if (level == InferLevel::kFree && deferred_common_both_mapped_) {
      // Both endpoints were already anchored by strict/common inference; do
      // not fail if they disagree. LowerNormalCopy keeps the direct register
      // copy when compatible and falls back to LowerFragmentRelayout otherwise.
      // When at least one endpoint was unanchored after kCommon, fall through
      // so kFree still aligns them to avoid unnecessary staging (and to keep
      // targets where staging is disabled, e.g. 2D blocks, compiling).
      return {};
    }
  }
  if (!par_op_.defined()) {
    arith::Analyzer analyzer;
    par_op_ = ParallelOp(MakeSIMTLoop(&analyzer));
  }
  return par_op_->InferLayout(layout_args, level);
}
// Lowers the copy operation by dispatching to the selected target
// implementation.
Stmt CopyNode::Lower(const LowerArgs &lower_args,
                     arith::Analyzer *analyzer) const {
  return LowerCopyForTarget(*this, lower_args, analyzer);
}

// Constructs an Im2ColOp node from call arguments.
// args: src, dst, nhw_step, c_step, kernel, stride, dilation, padding.
// The CUDA-only eviction_policy hint rides in the annotations map.
Im2ColOp::Im2ColOp(Array<PrimExpr> args, Map<String, ObjectRef> annotations) {
  ObjectPtr<Im2ColOpNode> node = make_object<Im2ColOpNode>();
  auto src_access = NormalizeToAccessRegion(args[0], kAccessRead);
  auto dst_access = NormalizeToAccessRegion(args[1], kAccessWrite);
  node->srcRegion_ = src_access.region;
  node->dstRegion_ = dst_access.region;
  node->SetAccessRegions({src_access, dst_access});
  node->src_ = node->srcRegion_->buffer;
  node->dst_ = node->dstRegion_->buffer;
  node->nhw_step_ = args[2];
  node->c_step_ = args[3];
  node->kernel_ = args[4].as<IntImm>().value()->value;
  node->stride_ = args[5].as<IntImm>().value()->value;
  node->dilation_ = args[6].as<IntImm>().value()->value;
  node->padding_ = args[7].as<IntImm>().value()->value;
  if (auto val = annotations.Get("eviction_policy")) {
    const auto *int_val = val->as<IntImmNode>();
    ICHECK(int_val) << "eviction_policy annotation must be IntImmNode";
    node->eviction_policy_ = int_val->value;
  }
  node->annotations_ = annotations;
  data_ = std::move(node);
}

// Creates a shallow copy of this Im2ColOpNode.
TileOperator Im2ColOpNode::Clone() const {
  auto op = make_object<Im2ColOpNode>(*this);
  return Im2ColOp(op);
}

Stmt Im2ColOpNode::Lower(const LowerArgs &lower_args,
                         arith::Analyzer *analyzer) const {
  return LowerIm2ColForTarget(*this, lower_args, analyzer);
}

// Register the Copy operation with TVM's TIR system
// This makes the copy operation available for use in TVM programs
// - Takes 2 inputs (src_buffer, dst_buffer); options ride in annotations.
// - Marked as opaque since it has side effects (memory writes)
TIR_REGISTER_TL_TILE_OP(Copy, copy)
    .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                            ApplyCopyBlockAnnotations)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_REGISTER_OP("tl.tileop.async_copy")
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "async_copy")
    .set_attr<OpBuilderFunc>("TLOpBuilder",
                             [](Array<PrimExpr> args,
                                Map<String, ObjectRef> annotations) {
                               Map<String, ObjectRef> ann = annotations;
                               ann.Set("is_async_copy",
                                       IntImm(DataType::Int(32), 1));
                               return Copy(args, ann);
                             })
    .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                            ApplyCopyBlockAnnotations)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

// Register the tma_copy operation — same as copy but forces TMA path
// and emits only expect_tx + tma_load (no wait).
TVM_REGISTER_OP("tl.tileop.tma_copy")
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "tma_copy")
    .set_attr<OpBuilderFunc>("TLOpBuilder",
                             [](Array<PrimExpr> args,
                                Map<String, ObjectRef> annotations) {
                               Map<String, ObjectRef> ann = annotations;
                               ann.Set("is_tma_copy",
                                       IntImm(DataType::Int(32), 1));
                               return Copy(args, ann);
                             })
    .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                            ApplyCopyBlockAnnotations)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

// Layout inference hook - returns empty map (no layout suggestions).
LayoutMap Im2ColOpNode::InferLayout(const LayoutInferArgs &layout_args,
                                    InferLevel level) const {
  return {};
}

// Register the Im2Col operation with TVM's TIR system
// This operation performs im2col transformation for 2D convolutions using a
// target-specific lowering.
// - Takes 8 inputs: src_buffer, dst_buffer, nhw_step, c_step, kernel, stride,
// dilation, padding; the CUDA eviction_policy hint rides in annotations
// - Marked as opaque since it has side effects (memory writes)
TIR_REGISTER_TL_TILE_OP(Im2ColOp, im2col)
    .set_num_inputs(8)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

// Deprecated compatibility alias. Prefer tl.tileop.im2col; this alias is
// scheduled for removal in TileLang 0.14.0.
TVM_REGISTER_OP("tl.tileop.c2d_im2col")
    .set_attr<TScriptPrinterName>("TScriptPrinterName", "c2d_im2col")
    .set_attr<OpBuilderFunc>("TLOpBuilder",
                             [](Array<PrimExpr> args,
                                Map<String, ObjectRef> annotations) {
                               return Im2ColOp(args, annotations);
                             })
    .set_num_inputs(8)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_FFI_STATIC_INIT_BLOCK() {
  CopyNode::RegisterReflection();
  Im2ColOpNode::RegisterReflection();
}
} // namespace tl
} // namespace tvm
