/*!
 * \file inject_pipeline.cc
 * \brief Transform annotated loops into pipelined one that parallelize
 * producers and consumers.
 */
#include <tvm/ffi/cast.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/module.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/int_set.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/layout.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "backend/common/target_utils.h"
#include "common/access_ptr_utils.h"
#include "common/attr.h"
#include "common/bind_utils.h"
#include "common/mbarrier.h"
#include "common/pipeline_utils.h"
#include "common/stmt_attr_utils.h"
#include "layout/layout.h"
#include "op/builtin.h"
#include "op/copy.h"
#include "op/gemm.h"
#include "op/operator.h"
#include "op/tl_ops.h"
#include "op/utils.h"
#include "span_utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace software_pipeline {

using namespace tirx;
using namespace ffi;

using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;
using TensorVarMap =
    std::unordered_map<TensorVar, TensorVar, ObjectPtrHash, ObjectPtrEqual>;
using TensorShapeMap =
    std::unordered_map<TensorVar, PrimExpr, ObjectPtrHash, ObjectPtrEqual>;
using TensorCommitGroupMap =
    std::unordered_map<TensorVar, int, ObjectPtrHash, ObjectPtrEqual>;
using BlockDependencyGraph = std::unordered_map<size_t, std::vector<size_t>>;

// Internal async scope attribute keys attached to pipeline_exec_scope
// RegionStmts while building/relaxing async pipelines, then lowered to
// tl.ptx_commit_group / tl.ptx_wait_group before returning from the pass.
constexpr const char *kAsyncCommitQueueScope = "async_commit_queue_scope";
constexpr const char *kAsyncWaitQueueScope = "async_wait_queue_scope";
constexpr const char *kAsyncWaitInflightCount = "async_wait_inflight_count";

/*! Internal representation of one schedulable statement in a pipeline body. */
struct PipelineBlock {
  Stmt body{UnsafeInit{}};
  Array<TensorRegion> reads;
  Array<TensorRegion> writes;
  String name_hint;
  Location loc = UnknownLoc();
};

/*! Structure that represents the provided annotation per pipeline statement. */
struct PipelineAnnotation {
  int stage{0};
  int order{0};
  bool async{false};
  int async_group_id{-1};
};

struct ScheduledStage {
  PipelineBlock block;
  PipelineAnnotation anno;
};

struct BufferAccessInfo {
  int def = -1; // the defining stage of the tensor
  int use = -1; // the last using stage of the tensor
};

struct PipelineRewriteResult {
  Stmt pipeline{UnsafeInit{}};
  Map<TensorVar, TensorVar> buffer_remap;
};

namespace {

bool IsBarrierBuffer(const TensorVar &tv) {
  if (!tv.defined()) {
    return false;
  }
  String scope = tv.scope().name();
  return scope == "shared.barrier" || scope == "shared.cluster_barrier";
}

bool GetBoolAnnotation(const CopyNode &op, const char *key) {
  return TryGetBoolAnnotation(op.annotations, key).value_or(false);
}

bool GetIsTmaCopy(const CopyNode &op) {
  return GetBoolAnnotation(op, "is_tma_copy");
}

bool GetIsAsyncCopy(const CopyNode &op) {
  if (GetBoolAnnotation(op, "is_async_copy")) {
    return true;
  }
  return GetBoolAnnotation(op, "force_cp_async");
}

bool CheckTargetIndependentAsyncCopyPreconditions(const CopyNode &op) {
  if (!IsGlobalBuffer(op.src) || !IsSharedBuffer(op.dst)) {
    return false;
  }
  if (op.src.dtype() != op.dst.dtype()) {
    return false;
  }
  return true;
}

bool CheckPipelineManagedCPAsyncCopy(const CopyNode &op,
                                     Optional<Target> target) {
  if (GetIsTmaCopy(op) || GetIsAsyncCopy(op) ||
      !CheckTargetIndependentAsyncCopyPreconditions(op)) {
    return false;
  }
  return !target.has_value() || TargetHasAsyncCopy(target.value());
}

std::optional<int64_t> TryExtractInt(const Any &val) {
  if (const auto *imm = val.as<IntImmObj>()) {
    return IntImmVal(imm);
  }
  if (auto i = val.try_cast<int64_t>()) {
    return *i;
  }
  if (auto b = val.try_cast<bool>()) {
    return *b ? 1 : 0;
  }
  return std::nullopt;
}

std::vector<int64_t> ExtractIntArray(const Any &val) {
  std::vector<int64_t> result;
  const auto *arr = val.as<ArrayObj>();
  ICHECK(arr != nullptr) << "Expected an Array of integers, got "
                         << val.GetTypeKey();
  result.reserve(arr->size());
  for (const Any &elem : *arr) {
    auto v = TryExtractInt(elem);
    ICHECK(v.has_value()) << "Expected integer element in array, got "
                          << elem.GetTypeKey();
    result.push_back(*v);
  }
  return result;
}

Optional<TensorVar> ExtractTensorVarFromDataArg(const Expr &arg) {
  if (auto var = UnpackPointerExpr(arg).var) {
    return var.value().as<TensorVar>();
  }
  return std::nullopt;
}

bool ShapesEqual(const Array<PrimExpr> &lhs, const Array<PrimExpr> &rhs,
                 sym::AnalyzerObj *analyzer) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (!analyzer->CanProveEqual(lhs[i], rhs[i])) {
      return false;
    }
  }
  return true;
}

tl::Layout
ExpandAnnotatedLayoutForMultiVersionedBuffer(const tl::Layout &layout,
                                             const TensorVar &old_tensor,
                                             const TensorVar &new_tensor) {
  if (!layout.defined() ||
      new_tensor.shape().size() <= old_tensor.shape().size()) {
    return tl::Layout();
  }

  sym::Analyzer analyzer;
  if (!ShapesEqual(layout->InputShape(), old_tensor.shape(), analyzer.get())) {
    return tl::Layout();
  }

  size_t leading_ndim = new_tensor.shape().size() - old_tensor.shape().size();
  Array<PrimExpr> trailing_shape;
  Array<PrimExpr> leading_shape;
  for (size_t i = 0; i < leading_ndim; ++i) {
    leading_shape.push_back(new_tensor.shape()[i]);
  }
  for (size_t i = 0; i < old_tensor.shape().size(); ++i) {
    trailing_shape.push_back(new_tensor.shape()[leading_ndim + i]);
  }
  if (!ShapesEqual(trailing_shape, old_tensor.shape(), analyzer.get())) {
    return tl::Layout();
  }

  return layout->Expand(leading_shape);
}

// Re-key and expand annotated layouts for remapped TensorVars.
// Handles both Map<TensorVar, tl::Layout> and Map<Var, tl::Layout>.
bool UpdateExpandedLayoutMapForRemappedAllocs(
    const std::vector<std::pair<TensorVar, TensorVar>> &remapped_allocs,
    Map<String, Any> *annotations) {
  if (remapped_allocs.empty() || !annotations->count(attr::kLayoutMap)) {
    return false;
  }

  auto layout_map_ref = annotations->Get(attr::kLayoutMap);
  if (!layout_map_ref.has_value()) {
    return false;
  }

  sym::Analyzer analyzer;
  auto update_map = [&](auto updated_map) -> bool {
    using KeyType = typename decltype(updated_map)::key_type;
    VarSet visited;
    bool changed = false;
    for (const auto &[old_tensor, new_tensor] : remapped_allocs) {
      if (!visited.insert(old_tensor).second) {
        continue;
      }
      KeyType old_key = old_tensor;
      KeyType new_key = new_tensor;
      auto it = updated_map.find(old_key);
      if (it == updated_map.end()) {
        continue;
      }
      tl::Layout layout = (*it).second;
      tl::Layout expanded = ExpandAnnotatedLayoutForMultiVersionedBuffer(
          layout, old_tensor, new_tensor);
      if (expanded.defined()) {
        updated_map.erase(old_key);
        updated_map.Set(new_key, expanded);
        changed = true;
      } else if (layout.defined() &&
                 ShapesEqual(layout->InputShape(), new_tensor.shape(),
                             analyzer.get())) {
        updated_map.erase(old_key);
        updated_map.Set(new_key, layout);
        changed = true;
      }
    }
    if (changed) {
      annotations->Set(attr::kLayoutMap, updated_map);
    }
    return changed;
  };

  if (auto tv_map = layout_map_ref.value().as<Map<TensorVar, tl::Layout>>()) {
    return update_map(tv_map.value());
  }
  if (auto var_map = layout_map_ref.value().as<Map<Var, tl::Layout>>()) {
    return update_map(var_map.value());
  }
  return false;
}

// Re-key and replicate barrier_init entries for expanded barrier TensorVars.
bool UpdateBarrierInitForRemappedAllocs(
    const std::vector<std::pair<TensorVar, TensorVar>> &remapped_allocs,
    Map<String, Any> *annotations) {
  if (remapped_allocs.empty() || !annotations->count("barrier_init")) {
    return false;
  }
  auto init_ref = annotations->Get("barrier_init");
  if (!init_ref.has_value()) {
    return false;
  }
  auto init_map_opt = init_ref.value().as<Map<Var, Array<PrimExpr>>>();
  if (!init_map_opt.has_value()) {
    return false;
  }

  std::unordered_map<const VarObj *, TensorVar> remap_by_ptr;
  for (const auto &[old_tv, new_tv] : remapped_allocs) {
    remap_by_ptr.emplace(old_tv.get(), new_tv);
  }

  Map<Var, Array<PrimExpr>> new_init;
  bool changed = false;
  for (const auto &[var, counts] : init_map_opt.value()) {
    auto it = remap_by_ptr.find(var.get());
    if (it == remap_by_ptr.end()) {
      new_init.Set(var, counts);
      continue;
    }
    const TensorVar &new_tv = it->second;
    Array<PrimExpr> new_counts = counts;
    if (!new_tv.shape().empty()) {
      if (auto buf_size_opt = AsConstInt(new_tv.shape()[0])) {
        int64_t buf_size = *buf_size_opt;
        int64_t orig_size = static_cast<int64_t>(counts.size());
        if (buf_size > orig_size && orig_size > 0 &&
            buf_size % orig_size == 0) {
          Array<PrimExpr> replicated;
          replicated.reserve(static_cast<size_t>(buf_size));
          for (int64_t v = 0; v < buf_size; v += orig_size) {
            for (const PrimExpr &c : counts) {
              replicated.push_back(c);
            }
          }
          new_counts = std::move(replicated);
        }
      }
    }
    new_init.Set(new_tv, std::move(new_counts));
    changed = true;
  }

  if (changed) {
    annotations->Set("barrier_init", std::move(new_init));
  }
  return changed;
}

// Re-key a Map<Var, V> annotation (such as kDtypeTagsAttr or kSafeValueMap).
template <typename ValType>
bool UpdateVarMapAnnotationForRemappedAllocs(
    const char *key,
    const std::vector<std::pair<TensorVar, TensorVar>> &remapped_allocs,
    Map<String, Any> *annotations) {
  if (remapped_allocs.empty() || !annotations->count(key)) {
    return false;
  }
  auto map_ref = annotations->Get(key);
  if (!map_ref.has_value()) {
    return false;
  }
  auto typed_map_opt = map_ref.value().as<Map<Var, ValType>>();
  if (!typed_map_opt.has_value()) {
    return false;
  }
  Map<Var, ValType> updated = typed_map_opt.value();
  bool changed = false;
  for (const auto &[old_tv, new_tv] : remapped_allocs) {
    auto it = updated.find(old_tv);
    if (it != updated.end()) {
      ValType val = (*it).second;
      updated.erase(old_tv);
      updated.Set(new_tv, std::move(val));
      changed = true;
    }
  }
  if (changed) {
    annotations->Set(key, std::move(updated));
  }
  return changed;
}

bool UpdateAllRegionAttrsForRemappedAllocs(
    const std::vector<std::pair<TensorVar, TensorVar>> &remapped_allocs,
    Map<String, Any> *annotations) {
  bool changed = false;
  changed =
      UpdateExpandedLayoutMapForRemappedAllocs(remapped_allocs, annotations) ||
      changed;
  changed = UpdateBarrierInitForRemappedAllocs(remapped_allocs, annotations) ||
            changed;
  changed = UpdateVarMapAnnotationForRemappedAllocs<String>(
                kDtypeTagsAttr, remapped_allocs, annotations) ||
            changed;
  changed = UpdateVarMapAnnotationForRemappedAllocs<PrimExpr>(
                attr::kSafeValueMap, remapped_allocs, annotations) ||
            changed;
  return changed;
}

// Rebuild a Bind(tv, alloc_tensor(...)) preserving original alloc_tensor
// operands, attributes, and location when available.
Stmt MakeRemappedAllocStmt(const TensorVar &new_tv,
                           const Optional<Bind> &orig_bind = std::nullopt) {
  TensorType new_ty = new_tv.ty();
  if (orig_bind.has_value()) {
    const Bind &b = orig_bind.value();
    if (const auto *call = b->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        Call new_call(new_ty, tirx::alloc_tensor_op(), call->args, call->attrs,
                      {new_ty}, call->loc);
        return Bind(new_tv, std::move(new_call), b->loc);
      }
    }
  }
  return MakeAllocTensorStmt(new_tv, {}, new_tv->loc);
}

TensorRegion SubstituteTensorRegion(const TensorRegion &reg,
                                    const Map<Var, PrimExpr> &vmap) {
  bool changed = false;
  Array<Range> new_ranges;
  new_ranges.reserve(reg->region.size());
  for (const Range &r : reg->region) {
    PrimExpr nb = SubstituteMap(r->begin, vmap);
    PrimExpr ne = SubstituteMap(r->extent, vmap);
    if (!nb.same_as(r->begin) || !ne.same_as(r->extent)) {
      changed = true;
      new_ranges.push_back(Range::FromMinExtent(nb, ne, r->loc));
    } else {
      new_ranges.push_back(r);
    }
  }
  if (!changed) {
    return reg;
  }
  return TensorRegion(reg->source, std::move(new_ranges), reg->ty, reg->loc);
}

// ---------------------------------------------------------------------------
// Tensor Usage & Access Region Collection (replacing GetSBlockReadWriteRegion)
// ---------------------------------------------------------------------------

class BufferUsageCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  explicit BufferUsageCollector(const BufferSet &allocated_buffers)
      : allocated_buffers_(allocated_buffers) {}

  static Array<TensorVar> Collect(const Stmt &stmt,
                                  const BufferSet &allocated_buffers) {
    auto collector = make_object<BufferUsageCollector>(allocated_buffers);
    collector->Visit(stmt);
    return collector->ordered_buffers_;
  }

private:
  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    AddExpr(op->dest);
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    AddExpr(op->source);
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorRegionObj *op) final {
    AddExpr(op->source);
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    // Also collect tensors allocated in nested scopes within the pipeline body.
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        if (auto tv = op->var.as<TensorVar>()) {
          if (used_buffers_.insert(tv.value()).second) {
            ordered_buffers_.push_back(tv.value());
          }
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (auto tile_op = ParseOperator(GetRef<Call>(op)); tile_op.defined()) {
      AccessRegions access = tile_op->GetAccessRegions();
      for (const TensorRegion &region : access.reads) {
        AddExpr(region->source);
      }
      for (const TensorRegion &region : access.writes) {
        AddExpr(region->source);
      }
      return StmtExprVisitor::Visit_(op);
    }
    if (op->op.same_as(tl::access_ptr()) && !op->args.empty()) {
      if (auto tv = ExtractTensorVarFromDataArg(op->args[0])) {
        AddBuffer(tv.value());
      }
    } else if (op->op.same_as(tirx::tensor_data_ptr_op()) &&
               !op->args.empty()) {
      AddExpr(op->args[0]);
    } else if ((op->op.same_as(tirx::masked_load_op()) ||
                op->op.same_as(tirx::masked_store_op())) &&
               !op->args.empty()) {
      AddExpr(op->args[0]);
    }
    return StmtExprVisitor::Visit_(op);
  }

  void AddExpr(const Expr &expr) {
    if (auto tv = expr.as<TensorVar>()) {
      AddBuffer(tv.value());
    }
  }

  void AddBuffer(const TensorVar &buffer) {
    // Only add buffers that are allocated (not function input/output buffers).
    if (allocated_buffers_.count(buffer)) {
      if (used_buffers_.insert(buffer).second) {
        ordered_buffers_.push_back(buffer);
      }
    }
  }

  const BufferSet &allocated_buffers_;
  BufferSet used_buffers_;
  Array<TensorVar> ordered_buffers_;
};

/*!
 * \brief Collect read and write TensorRegions for a Stmt, relaxing indices
 *        over inner loop/bind/thread domains and merging per-TensorVar regions.
 */
class StmtAccessCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static std::pair<Array<TensorRegion>, Array<TensorRegion>>
  Collect(const Stmt &stmt) {
    auto collector = make_object<StmtAccessCollector>();
    collector->Visit(stmt);
    return {collector->BuildMergedRegions(collector->read_order_,
                                          collector->read_map_),
            collector->BuildMergedRegions(collector->write_order_,
                                          collector->write_map_)};
  }

private:
  struct AxisAccum {
    std::vector<sym::IntSet> axes;
    bool full_fallback{false};
  };

  using RegionAccumMap =
      std::unordered_map<TensorVar, AxisAccum, ObjectPtrHash, ObjectPtrEqual>;

  static sym::IntSet RelaxRange(const Range &range,
                                const Map<Var, sym::IntSet> &dom_map) {
    return sym::EvalSet(range, dom_map);
  }

  sym::IntSet RelaxIndex(const PrimExpr &index) const {
    if (const auto *ramp = index.as<prim::RampObj>()) {
      auto lanes = AsConstInt(ramp->lanes);
      auto stride = AsConstInt(ramp->stride);
      if (lanes.has_value() && *lanes > 0 && stride.has_value()) {
        PrimExpr last =
            ramp->base + MakeConst(ramp->base.ty(), (*lanes - 1) * (*stride));
        sym::IntSet s0 = sym::EvalSet(ramp->base, dom_map_);
        sym::IntSet s1 = sym::EvalSet(last, dom_map_);
        return sym::Union({s0, s1});
      }
      return sym::IntSet::Everything();
    }
    return sym::EvalSet(index, dom_map_);
  }

  void RecordAccess(const TensorVar &tv, const std::vector<sym::IntSet> &axes,
                    bool is_write) {
    RegionAccumMap &target_map = is_write ? write_map_ : read_map_;
    std::vector<TensorVar> &order = is_write ? write_order_ : read_order_;
    auto it = target_map.find(tv);
    if (it == target_map.end()) {
      order.push_back(tv);
      AxisAccum acc;
      if (axes.size() != tv.shape().size()) {
        acc.full_fallback = true;
      } else {
        acc.axes = axes;
      }
      target_map.emplace(tv, std::move(acc));
      return;
    }
    AxisAccum &acc = it->second;
    if (acc.full_fallback || axes.size() != acc.axes.size()) {
      acc.full_fallback = true;
      return;
    }
    for (size_t i = 0; i < axes.size(); ++i) {
      acc.axes[i] = sym::Union({acc.axes[i], axes[i]});
    }
  }

  void RecordFullAccess(const TensorVar &tv, bool is_read, bool is_write) {
    std::vector<sym::IntSet> full_axes;
    full_axes.reserve(tv.shape().size());
    for (const PrimExpr &ext : tv.shape()) {
      full_axes.push_back(sym::IntSet::FromRange(
          Range::FromMinExtent(MakeZero(ext.ty()), ext)));
    }
    if (is_read) {
      RecordAccess(tv, full_axes, /*is_write=*/false);
    }
    if (is_write) {
      RecordAccess(tv, full_axes, /*is_write=*/true);
    }
  }

  void RecordTensorRegion(const TensorRegion &reg, bool is_write) {
    auto tv_opt = reg->source.as<TensorVar>();
    if (!tv_opt.has_value()) {
      return;
    }
    const TensorVar &tv = tv_opt.value();
    std::vector<sym::IntSet> axes;
    axes.reserve(reg->region.size());
    for (const Range &r : reg->region) {
      axes.push_back(RelaxRange(r, dom_map_));
    }
    RecordAccess(tv, axes, is_write);
  }

  void RecordIndicesAccess(const Expr &source, const Array<PrimExpr> &indices,
                           bool is_write) {
    auto tv_opt = source.as<TensorVar>();
    if (!tv_opt.has_value()) {
      return;
    }
    std::vector<sym::IntSet> axes;
    axes.reserve(indices.size());
    for (const PrimExpr &idx : indices) {
      axes.push_back(RelaxIndex(idx));
    }
    RecordAccess(tv_opt.value(), axes, is_write);
  }

  Array<TensorRegion> BuildMergedRegions(const std::vector<TensorVar> &order,
                                         const RegionAccumMap &map) const {
    sym::Analyzer analyzer;
    Array<TensorRegion> result;
    result.reserve(order.size());
    for (const TensorVar &tv : order) {
      const AxisAccum &acc = map.at(tv);
      if (acc.full_fallback) {
        result.push_back(FullTensorRegion(tv));
        continue;
      }
      Array<Range> ranges;
      ranges.reserve(acc.axes.size());
      for (size_t i = 0; i < acc.axes.size(); ++i) {
        const sym::IntSet &iset = acc.axes[i];
        const PrimExpr &dim_extent = tv.shape()[i];
        if (iset.IsNothing()) {
          ranges.push_back(Range::FromMinExtent(MakeZero(dim_extent.ty()),
                                                MakeZero(dim_extent.ty())));
        } else if (!iset.HasLowerBound() || !iset.HasUpperBound()) {
          ranges.push_back(
              Range::FromMinExtent(MakeZero(dim_extent.ty()), dim_extent));
        } else {
          PrimExpr lo = analyzer->Simplify(iset.min());
          PrimExpr hi = analyzer->Simplify(iset.max());
          PrimExpr ext = analyzer->Simplify(hi - lo + MakeOne(lo.ty()));
          ranges.push_back(Range::FromMinExtent(std::move(lo), std::move(ext)));
        }
      }
      result.push_back(
          TensorRegion(tv, std::move(ranges), TensorRegionType(), tv->loc));
    }
    return result;
  }

  Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    if (auto intr = Visit(op->begin)) {
      return intr;
    }
    if (auto intr = Visit(op->end)) {
      return intr;
    }
    if (auto intr = Visit(op->step)) {
      return intr;
    }
    sym::IntSet loop_dom = sym::IntSet::Everything();
    if (auto step_val = AsConstInt(op->step); step_val.has_value()) {
      if (*step_val > 0) {
        loop_dom = sym::IntSet::FromRange(Range(op->begin, op->end));
      } else if (*step_val < 0) {
        loop_dom =
            sym::IntSet::Interval(op->end + MakeOne(op->end.ty()), op->begin);
      }
    }
    Optional<sym::IntSet> prev = dom_map_.Get(op->var);
    dom_map_.Set(op->var, loop_dom);
    auto intr = Visit(op->body);
    if (prev.has_value()) {
      dom_map_.Set(op->var, prev.value());
    } else {
      dom_map_.erase(op->var);
    }
    return intr;
  }

  Optional<VisitInterrupt> Visit_(const SeqStmtObj *op) final {
    std::vector<std::pair<Var, Optional<sym::IntSet>>> saved;
    for (const Stmt &stmt : op->seq) {
      if (auto intr = Visit(stmt)) {
        for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
          if (it->second.has_value()) {
            dom_map_.Set(it->first, it->second.value());
          } else {
            dom_map_.erase(it->first);
          }
        }
        return intr;
      }
      if (const auto *bind = stmt.as<BindObj>()) {
        if (auto pval = bind->value.as<PrimExpr>()) {
          if (IsIntType(pval.value().ty()) || IsUIntType(pval.value().ty())) {
            saved.emplace_back(bind->var, dom_map_.Get(bind->var));
            dom_map_.Set(bind->var, sym::EvalSet(pval.value(), dom_map_));
          }
        }
      }
    }
    for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
      if (it->second.has_value()) {
        dom_map_.Set(it->first, it->second.value());
      } else {
        dom_map_.erase(it->first);
      }
    }
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    for (const Expr &arg : op->args) {
      if (auto intr = Visit(arg)) {
        return intr;
      }
    }
    Optional<Var> bound_thread;
    Optional<sym::IntSet> prev_dom;
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2 &&
        !op->body_params.empty()) {
      PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
      bound_thread = op->body_params[0];
      prev_dom = dom_map_.Get(bound_thread.value());
      dom_map_.Set(bound_thread.value(),
                   sym::IntSet::FromRange(
                       Range::FromMinExtent(MakeZero(extent.ty()), extent)));
    }
    auto intr = Visit(op->body);
    if (bound_thread.has_value()) {
      if (prev_dom.has_value()) {
        dom_map_.Set(bound_thread.value(), prev_dom.value());
      } else {
        dom_map_.erase(bound_thread.value());
      }
    }
    return intr;
  }

  Optional<VisitInterrupt> Visit_(const prim::LetObj *op) final {
    if (auto intr = Visit(op->value)) {
      return intr;
    }
    bool track = IsIntType(op->value.ty()) || IsUIntType(op->value.ty());
    Optional<sym::IntSet> prev;
    if (track) {
      prev = dom_map_.Get(op->var);
      dom_map_.Set(op->var, sym::EvalSet(op->value, dom_map_));
    }
    auto intr = Visit(op->body);
    if (track) {
      if (prev.has_value()) {
        dom_map_.Set(op->var, prev.value());
      } else {
        dom_map_.erase(op->var);
      }
    }
    return intr;
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    RecordIndicesAccess(op->dest, op->indices, /*is_write=*/true);
    for (const PrimExpr &idx : op->indices) {
      if (auto intr = Visit(idx)) {
        return intr;
      }
    }
    return Visit(op->value);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    RecordIndicesAccess(op->source, op->indices, /*is_write=*/false);
    for (const PrimExpr &idx : op->indices) {
      if (auto intr = Visit(idx)) {
        return intr;
      }
    }
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (auto tile_op = ParseOperator(GetRef<Call>(op)); tile_op.defined()) {
      AccessRegions access = tile_op->GetAccessRegions();
      for (const TensorRegion &r : access.reads) {
        RecordTensorRegion(r, /*is_write=*/false);
      }
      for (const TensorRegion &w : access.writes) {
        RecordTensorRegion(w, /*is_write=*/true);
      }
      // Visit indirect index/extent expressions inside region/load operands
      // and any non-buffer arguments, without treating write-only buffer
      // operands as spurious reads.
      for (const Expr &arg : op->args) {
        if (const auto *reg = arg.as<TensorRegionObj>()) {
          for (const Range &r : reg->region) {
            if (auto intr = Visit(r->begin)) {
              return intr;
            }
            if (auto intr = Visit(r->extent)) {
              return intr;
            }
          }
        } else if (const auto *load = arg.as<TensorLoadObj>()) {
          for (const PrimExpr &idx : load->indices) {
            if (auto intr = Visit(idx)) {
              return intr;
            }
          }
        } else if (const auto *rcall = arg.as<CallObj>();
                   rcall != nullptr && rcall->op.same_as(tl::region()) &&
                   rcall->args.size() >= 2) {
          if (const auto *load = rcall->args[0].as<TensorLoadObj>()) {
            for (const PrimExpr &idx : load->indices) {
              if (auto intr = Visit(idx)) {
                return intr;
              }
            }
          }
          for (size_t i = 2; i < rcall->args.size(); ++i) {
            if (auto intr = Visit(rcall->args[i])) {
              return intr;
            }
          }
        } else {
          if (auto intr = Visit(arg)) {
            return intr;
          }
        }
      }
      return std::nullopt;
    }

    if (op->op.same_as(tl::region()) && op->args.size() >= 2) {
      AccessRegion access = NormalizeToAccessRegion(GetRef<Call>(op));
      if (access.access_mask & kAccessRead) {
        RecordTensorRegion(access.region, /*is_write=*/false);
      }
      if (access.access_mask & kAccessWrite) {
        RecordTensorRegion(access.region, /*is_write=*/true);
      }
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        for (const PrimExpr &idx : load->indices) {
          if (auto intr = Visit(idx)) {
            return intr;
          }
        }
      }
      for (size_t i = 2; i < op->args.size(); ++i) {
        if (auto intr = Visit(op->args[i])) {
          return intr;
        }
      }
      return std::nullopt;
    }

    if (op->op.same_as(tl::access_ptr()) && op->args.size() == 3) {
      int mask = GetConservativeAccessMask(op->args[2].as_or_throw<PrimExpr>());
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          RecordFullAccess(tv.value(), (mask & kAccessRead) != 0,
                           (mask & kAccessWrite) != 0);
        }
        for (const PrimExpr &idx : load->indices) {
          if (auto intr = Visit(idx)) {
            return intr;
          }
        }
      } else {
        UnpackedPointerExpr unpacked = UnpackPointerExpr(op->args[0]);
        if (unpacked.var.has_value()) {
          if (auto tv = unpacked.var.value().as<TensorVar>()) {
            RecordFullAccess(tv.value(), (mask & kAccessRead) != 0,
                             (mask & kAccessWrite) != 0);
          }
          if (unpacked.has_byte_offset) {
            if (auto intr = Visit(unpacked.byte_offset)) {
              return intr;
            }
          }
        } else {
          if (auto intr = Visit(op->args[0])) {
            return intr;
          }
        }
      }
      if (auto intr = Visit(op->args[1])) {
        return intr;
      }
      return Visit(op->args[2]);
    }

    if (op->op.same_as(tirx::address_of_op()) && !op->args.empty()) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          RecordFullAccess(tv.value(), /*is_read=*/true, /*is_write=*/false);
        }
        for (const PrimExpr &idx : load->indices) {
          if (auto intr = Visit(idx)) {
            return intr;
          }
        }
        return std::nullopt;
      }
      if (auto tv = op->args[0].as<TensorVar>()) {
        RecordFullAccess(tv.value(), /*is_read=*/true, /*is_write=*/false);
        return std::nullopt;
      }
    }

    if (op->op.same_as(tirx::masked_load_op()) && op->args.size() >= 3) {
      Array<PrimExpr> indices;
      for (size_t i = 1; i + 1 < op->args.size(); ++i) {
        indices.push_back(op->args[i].as_or_throw<PrimExpr>());
      }
      RecordIndicesAccess(op->args[0], indices, /*is_write=*/false);
      for (size_t i = 1; i < op->args.size(); ++i) {
        if (auto intr = Visit(op->args[i])) {
          return intr;
        }
      }
      return std::nullopt;
    }

    if (op->op.same_as(tirx::masked_store_op()) && op->args.size() >= 4) {
      Array<PrimExpr> indices;
      for (size_t i = 2; i + 1 < op->args.size(); ++i) {
        indices.push_back(op->args[i].as_or_throw<PrimExpr>());
      }
      RecordIndicesAccess(op->args[0], indices, /*is_write=*/true);
      for (size_t i = 1; i < op->args.size(); ++i) {
        if (auto intr = Visit(op->args[i])) {
          return intr;
        }
      }
      return std::nullopt;
    }

    if (op->op.same_as(tirx::tensor_data_ptr_op()) && !op->args.empty()) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        RecordFullAccess(tv.value(), /*is_read=*/true, /*is_write=*/true);
      }
      return std::nullopt;
    }

    return StmtExprVisitor::Visit_(op);
  }

  Map<Var, sym::IntSet> dom_map_;
  std::vector<TensorVar> read_order_;
  std::vector<TensorVar> write_order_;
  RegionAccumMap read_map_;
  RegionAccumMap write_map_;
};

class SimtProducerAnnotator : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Annotate(const Stmt &stmt,
                       Optional<Target> target = std::nullopt) {
    auto annotator = make_object<SimtProducerAnnotator>(std::move(target));
    return annotator->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

  explicit SimtProducerAnnotator(Optional<Target> target)
      : target_(std::move(target)) {}

private:
  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode mode) final {
    SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
    auto annotations = op->annotations;
    // Keep SIMT copy lowering under the outer pipeline-managed commit/wait
    // semantics as well.
    annotations.Set(attr::kParallelAsyncWithoutAsyncCommitWait,
                    IntImm::Bool(true));
    return For(op->var, op->begin, op->end, op->step, op->kind, std::move(body),
               std::move(annotations), op->loc);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    static const Op &copy_op = Op::Get("tl.tileop.copy");
    Call call = StmtExprMutator::Mutate_(op, mode)
                    .ValueOrUnchanged(GetRef<Expr>(op))
                    .as_or_throw<Call>();
    if (!call->op.same_as(copy_op) || !CanUsePipelineManagedCPAsyncCopy(call)) {
      return call.same_as(GetRef<Expr>(op)) ? UnchangedOr<Expr>(Unchanged())
                                            : UnchangedOr<Expr>(call);
    }
    // Tile-op copies lower through copy.cc, so they need an explicit
    // per-copy marker to suppress their own implicit commit/wait.
    auto annotations = GetCallAnnotations(call.get());
    annotations.Set(attr::kAsyncCopyNoImplicitCommitWait, IntImm::Int32(1));
    return Call(call->ty, call->op, call->args, MakeCallAttrs(annotations),
                call->ty_args, call->loc);
  }

  bool CanUsePipelineManagedCPAsyncCopy(const Call &call) const {
    auto tile_op = ParseOperator(call);
    const auto *copy = tile_op.as<CopyNode>();
    if (copy == nullptr) {
      return false;
    }
    return CheckPipelineManagedCPAsyncCopy(*copy, target_);
  }

  Optional<Target> target_;
};

class TileOpMbarPhaseAnnotator : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Annotate(const Stmt &stmt, PrimExpr phase_expr) {
    auto annotator =
        make_object<TileOpMbarPhaseAnnotator>(std::move(phase_expr));
    return annotator->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

  explicit TileOpMbarPhaseAnnotator(PrimExpr phase_expr)
      : phase_expr_(std::move(phase_expr)) {}

private:
  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    Call call = StmtExprMutator::Mutate_(op, mode)
                    .ValueOrUnchanged(GetRef<Expr>(op))
                    .as_or_throw<Call>();
    if (!IsMbarPhaseConsumer(call)) {
      return call.same_as(GetRef<Expr>(op)) ? UnchangedOr<Expr>(Unchanged())
                                            : UnchangedOr<Expr>(call);
    }
    auto annotations = GetCallAnnotations(call.get());
    if (annotations.count(attr::kPipelineMbarPhaseExpr)) {
      return call.same_as(GetRef<Expr>(op)) ? UnchangedOr<Expr>(Unchanged())
                                            : UnchangedOr<Expr>(call);
    }
    annotations.Set(attr::kPipelineMbarPhaseExpr, phase_expr_);
    return Call(call->ty, call->op, call->args, MakeCallAttrs(annotations),
                call->ty_args, call->loc);
  }

  // Ops that auto-emit a paired arrive+wait on an explicit (user-allocated)
  // mbarrier: sync gemm with an mbar (isTcgen05_ marks the explicit-async
  // T.tcgen05_gemm op, which never waits) and copies with an explicit
  // "barrier". The paired wait assumes the slot flips once per op invocation,
  // so the parity is the op's logical iteration parity. Pipeline-managed TMA
  // copies (is_tma_copy) carry their ring parity in explicit waits, and
  // compiler-generated copy/im2col barriers are allocated per emitted site,
  // so LowerTileOp derives their phase from that site's enclosing loop.
  bool IsMbarPhaseConsumer(const Call &call) const {
    auto tile_op = ParseOperator(call);
    if (const auto *gemm = tile_op.as<GemmNode>()) {
      return gemm->mbar_.has_value() && !gemm->isTcgen05_;
    }
    if (const auto *copy = tile_op.as<CopyNode>()) {
      return !GetIsTmaCopy(*copy) &&
             copy->annotations.Get("barrier").has_value();
    }
    return false;
  }

  PrimExpr phase_expr_;
};

class AsyncCommitWaitAttrLowerer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Lower(const Stmt &stmt) {
    auto lowerer = make_object<AsyncCommitWaitAttrLowerer>();
    return lowerer->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
  }

private:
  static bool IsEffectiveNoOp(const Stmt &stmt) {
    if (IsNoOp(stmt)) {
      return true;
    }
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const Stmt &s : seq->seq) {
        if (!IsEffectiveNoOp(s)) {
          return false;
        }
      }
      return true;
    }
    return false;
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    const auto &dict = op->attrs->dict;
    if (dict.count(kAsyncCommitQueueScope)) {
      SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
      Stmt commit =
          Evaluate(Call(PrimType::Void(), tl::ptx_commit_group(), {}));
      if (IsEffectiveNoOp(body)) {
        return commit;
      }
      Array<Stmt> stmts = body->seq;
      stmts.push_back(std::move(commit));
      return SeqStmt(std::move(stmts), op->loc);
    }
    if (dict.count(kAsyncWaitQueueScope)) {
      Optional<PrimExpr> wait_count;
      if (auto wc = dict.Get(kAsyncWaitInflightCount)) {
        wait_count = wc.value().as_or_throw<PrimExpr>();
      }
      SeqStmt inner_body = op->body;
      if (!wait_count.has_value() && inner_body->size() == 1) {
        if (const auto *inner = inner_body[0].as<RegionStmtObj>()) {
          if (auto wc = inner->attrs->dict.Get(kAsyncWaitInflightCount)) {
            wait_count = wc.value().as_or_throw<PrimExpr>();
            inner_body = inner->body;
          }
        }
      }
      ICHECK(wait_count.has_value())
          << "async_wait_queue_scope missing async_wait_inflight_count";
      SeqStmt body = Mutate(inner_body, mode).ValueOrUnchanged(inner_body);
      Stmt wait = Evaluate(
          Call(PrimType::Void(), tl::ptx_wait_group(), {wait_count.value()}));
      if (IsEffectiveNoOp(body)) {
        return wait;
      }
      Array<Stmt> stmts;
      stmts.reserve(body->size() + 1);
      stmts.push_back(std::move(wait));
      for (const Stmt &s : body->seq) {
        stmts.push_back(s);
      }
      return SeqStmt(std::move(stmts), op->loc);
    }
    if (dict.count(kAsyncWaitInflightCount)) {
      return Mutate(op->body, mode).ValueOrUnchanged(op->body);
    }
    return StmtExprMutator::Mutate_(op, mode);
  }
};

} // namespace

bool IsReplayableScalarBindBlock(const PipelineBlock &block,
                                 const BufferSet &pipeline_write_buffers) {
  return tl::IsReplayableScalarBind(block.body, block.reads,
                                    pipeline_write_buffers);
}

BufferSet
CollectPipelineWriteBuffers(const std::vector<PipelineBlock> &blocks) {
  BufferSet write_buffers;
  for (const PipelineBlock &block : blocks) {
    for (const TensorRegion &write : block.writes) {
      if (auto tv = write->source.as<TensorVar>()) {
        write_buffers.insert(tv.value());
      }
    }
  }
  return write_buffers;
}

Array<TensorVar>
CollectUsedPipelineBuffers(const Stmt &stmt,
                           const BufferSet &allocated_buffers) {
  return BufferUsageCollector::Collect(stmt, allocated_buffers);
}

PipelineBlock MakePipelineBlock(const Stmt &body) {
  PipelineBlock block;
  block.body = body;
  block.loc = body->loc;
  auto [reads, writes] = StmtAccessCollector::Collect(body);
  block.reads = std::move(reads);
  block.writes = std::move(writes);
  return block;
}

bool ContainsPipelineAsyncControlAttrs(const Stmt &stmt) {
  bool found = false;
  StructuralWalk<WalkOrder::kPreOrder>(
      stmt, [&](const RegionStmtObj *region) -> Expected<WalkResult> {
        if (found) {
          return WalkResult::Interrupt();
        }
        const auto &dict = region->attrs->dict;
        if (dict.count(kAsyncCommitQueueScope) ||
            dict.count(kAsyncWaitQueueScope) ||
            dict.count(kAsyncWaitInflightCount)) {
          found = true;
          return WalkResult::Interrupt();
        }
        return WalkResult::Advance();
      });
  return found;
}

Stmt AnnotateSimtProducer(const Stmt &stmt, Optional<Target> target) {
  return SimtProducerAnnotator::Annotate(stmt, std::move(target));
}

Stmt AnnotateTileOpMbarPhase(const Stmt &stmt, PrimExpr phase_expr) {
  return TileOpMbarPhaseAnnotator::Annotate(stmt, std::move(phase_expr));
}

Stmt LowerAsyncCommitWaitAttrs(const Stmt &stmt) {
  return AsyncCommitWaitAttrLowerer::Lower(stmt);
}

/*!
 * \brief Build the dependency graph among pipeline blocks.
 * \param[in] blocks The vector of pipeline blocks.
 * \param[out] dep_src2dst Optional, edges from producer index to consumer
 *             indices.
 * \param[out] dep_dst2src Optional, edges from consumer index to producer
 *             indices.
 * \param[in] thread_domains Domains used to compare accesses across threads.
 */
void BuildDependencyGraph(const std::vector<PipelineBlock> &blocks,
                          BlockDependencyGraph *dep_src2dst,
                          BlockDependencyGraph *dep_dst2src,
                          const Map<Var, sym::IntSet> &thread_domains) {
  using Writer = std::pair<size_t, TensorRegion>;
  std::unordered_map<Var, std::vector<Writer>, ObjectPtrHash, ObjectPtrEqual>
      buffer_writers;

  for (size_t idx = 0; idx < blocks.size(); ++idx) {
    const PipelineBlock &block = blocks[idx];
    for (const TensorRegion &read : block.reads) {
      auto tv_opt = read->source.as<Var>();
      if (!tv_opt.has_value()) {
        continue;
      }
      auto it = buffer_writers.find(tv_opt.value());
      if (it != buffer_writers.end()) {
        for (const auto &[writer_idx, write] : it->second) {
          if (!PipelineRegionsMayConflict(write, read, thread_domains)) {
            continue;
          }
          if (dep_src2dst != nullptr) {
            (*dep_src2dst)[writer_idx].push_back(idx);
          }
          if (dep_dst2src != nullptr) {
            (*dep_dst2src)[idx].push_back(writer_idx);
          }
        }
      }
    }
    for (const TensorRegion &write : block.writes) {
      if (auto tv_opt = write->source.as<Var>()) {
        buffer_writers[tv_opt.value()].emplace_back(idx, write);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Helpers for pipeline-level TMA barrier management
// ---------------------------------------------------------------------------

/*!
 * \brief Rewrite a block's body, converting tl.tileop.copy calls to
 *        tl.tileop.tma_copy with barrier and emit_arrive annotations.
 */
class CopyToTmaCopyRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  CopyToTmaCopyRewriter(TensorVar barrier_buf, PrimExpr barrier_id,
                        bool emit_arrive = true)
      : barrier_buf_(std::move(barrier_buf)),
        barrier_id_(std::move(barrier_id)), emit_arrive_(emit_arrive) {}

  static Stmt Rewrite(const Stmt &stmt, const TensorVar &barrier_buf,
                      PrimExpr barrier_id, bool emit_arrive) {
    auto rewriter = make_object<CopyToTmaCopyRewriter>(
        barrier_buf, std::move(barrier_id), emit_arrive);
    return rewriter->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    static const Op &copy_op = Op::Get("tl.tileop.copy");
    static const Op &tma_copy_op = Op::Get("tl.tileop.tma_copy");
    static const Op &im2col_op = Op::Get("tl.tileop.im2col");
    static const Op &deprecated_c2d_im2col_op = Op::Get("tl.tileop.c2d_im2col");
    Call call = StmtExprMutator::Mutate_(op, mode)
                    .ValueOrUnchanged(GetRef<Expr>(op))
                    .as_or_throw<Call>();
    if (call->op.same_as(copy_op)) {
      auto new_annotations = GetCallAnnotations(call.get());
      new_annotations.Set("barrier", MakeBarrierRef(barrier_buf_, barrier_id_));
      new_annotations.Set("is_tma_copy", IntImm::Int32(1));
      new_annotations.Set("emit_arrive", IntImm::Int32(emit_arrive_ ? 1 : 0));
      return Call(call->ty, tma_copy_op, call->args,
                  MakeCallAttrs(new_annotations), call->ty_args, call->loc);
    }
    // Annotate im2col with pipeline barrier so its Lower() uses it
    // instead of allocating a separate internal barrier.
    if (call->op.same_as(im2col_op) ||
        call->op.same_as(deprecated_c2d_im2col_op)) {
      auto new_annotations = GetCallAnnotations(call.get());
      new_annotations.Set("barrier", MakeBarrierRef(barrier_buf_, barrier_id_));
      new_annotations.Set("emit_arrive", IntImm::Int32(emit_arrive_ ? 1 : 0));
      return Call(call->ty, call->op, call->args,
                  MakeCallAttrs(new_annotations), call->ty_args, call->loc);
    }
    return call.same_as(GetRef<Expr>(op)) ? UnchangedOr<Expr>(Unchanged())
                                          : UnchangedOr<Expr>(call);
  }

  TensorVar barrier_buf_;
  PrimExpr barrier_id_;
  bool emit_arrive_;
};

// ---------------------------------------------------------------------------
// ExpandPipelineBarriers - multi-version all barrier tensors for pipelining
// ---------------------------------------------------------------------------

/// Collect all shared.barrier TensorVar objects referenced in pipeline blocks.
class BarrierBufferCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static std::vector<TensorVar>
  Collect(const std::vector<PipelineBlock> &blocks) {
    auto c = make_object<BarrierBufferCollector>();
    for (const auto &block : blocks) {
      c->Visit(block.body);
    }
    return c->barriers_;
  }

private:
  void RecordIfBarrier(const Expr &expr) {
    if (auto tv = expr.as<TensorVar>()) {
      if (IsBarrierBuffer(tv.value()) && seen_.insert(tv.value()).second) {
        barriers_.push_back(tv.value());
      }
    }
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    RecordIfBarrier(op->source);
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    RecordIfBarrier(op->dest);
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorRegionObj *op) final {
    RecordIfBarrier(op->source);
    return StmtExprVisitor::Visit_(op);
  }

  // Also check barrier refs inside Call annotations (e.g., tma_copy barrier).
  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    auto annos = GetCallAnnotations(op);
    for (const auto &[key, val] : annos) {
      (void)key;
      if (const auto *load = val.as<TensorLoadObj>()) {
        RecordIfBarrier(load->source);
      } else if (auto tv = val.as<TensorVar>()) {
        RecordIfBarrier(tv.value());
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  BufferSet seen_;
  std::vector<TensorVar> barriers_;
};

/// Rewrite barrier references: expand indices and rewrite parity.
class BarrierIndexRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  BarrierIndexRewriter(const TensorVarMap &old_to_new,
                       const TensorShapeMap &old_shapes, PrimExpr stage_expr,
                       PrimExpr parity_cycle, PrimVar loop_var,
                       PrimExpr loop_min)
      : old_to_new_(old_to_new), old_shapes_(old_shapes),
        stage_expr_(std::move(stage_expr)),
        parity_cycle_(std::move(parity_cycle)), loop_var_(std::move(loop_var)),
        loop_min_(std::move(loop_min)) {}

  static Stmt Rewrite(const Stmt &stmt, const TensorVarMap &old_to_new,
                      const TensorShapeMap &old_shapes, PrimExpr stage_expr,
                      PrimExpr parity_cycle, PrimVar loop_var,
                      PrimExpr loop_min) {
    auto rewriter = make_object<BarrierIndexRewriter>(
        old_to_new, old_shapes, std::move(stage_expr), std::move(parity_cycle),
        std::move(loop_var), std::move(loop_min));
    return rewriter->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  PrimExpr ExpandSlotIndex(const PrimExpr &old_size,
                           const PrimExpr &slot_idx) const {
    PrimType idx_ty = slot_idx.ty();
    PrimExpr stage = stage_expr_.ty() == idx_ty
                         ? stage_expr_
                         : prim::Cast(idx_ty, stage_expr_);
    PrimExpr sz =
        old_size.ty() == idx_ty ? old_size : prim::Cast(idx_ty, old_size);
    return stage * sz + slot_idx;
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode mode) final {
    TensorLoad load = StmtExprMutator::Mutate_(op, mode)
                          .ValueOrUnchanged(GetRef<PrimExpr>(op))
                          .as_or_throw<TensorLoad>();
    if (auto tv = load->source.as<TensorVar>()) {
      auto it = old_to_new_.find(tv.value());
      if (it != old_to_new_.end()) {
        Array<PrimExpr> new_indices = load->indices;
        PrimExpr old_size = old_shapes_.at(tv.value());
        new_indices.Set(0, ExpandSlotIndex(old_size, new_indices[0]));
        return TensorLoad(it->second, std::move(new_indices), load->loc);
      }
    }
    return load.same_as(GetRef<PrimExpr>(op))
               ? UnchangedOr<PrimExpr>(Unchanged())
               : UnchangedOr<PrimExpr>(load);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op, InplaceMode mode) final {
    TensorStore store = StmtExprMutator::Mutate_(op, mode)
                            .ValueOrUnchanged(GetRef<Stmt>(op))
                            .as_or_throw<TensorStore>();
    if (auto tv = store->dest.as<TensorVar>()) {
      auto it = old_to_new_.find(tv.value());
      if (it != old_to_new_.end()) {
        Array<PrimExpr> new_indices = store->indices;
        PrimExpr old_size = old_shapes_.at(tv.value());
        new_indices.Set(0, ExpandSlotIndex(old_size, new_indices[0]));
        return TensorStore(it->second, std::move(new_indices), store->value,
                           store->loc);
      }
    }
    return store.same_as(GetRef<Stmt>(op)) ? UnchangedOr<Stmt>(Unchanged())
                                           : UnchangedOr<Stmt>(store);
  }

  UnchangedOr<Expr> Mutate_(const TensorRegionObj *op, InplaceMode mode) final {
    TensorRegion reg = StmtExprMutator::Mutate_(op, mode)
                           .ValueOrUnchanged(GetRef<Expr>(op))
                           .as_or_throw<TensorRegion>();
    if (auto tv = reg->source.as<TensorVar>()) {
      auto it = old_to_new_.find(tv.value());
      if (it != old_to_new_.end()) {
        Array<Range> new_region = reg->region;
        PrimExpr old_size = old_shapes_.at(tv.value());
        if (!new_region.empty()) {
          const Range &r0 = new_region[0];
          new_region.Set(
              0, Range::FromMinExtent(ExpandSlotIndex(old_size, r0->begin),
                                      r0->extent, r0->loc));
        }
        return TensorRegion(it->second, std::move(new_region), reg->ty,
                            reg->loc);
      }
    }
    return reg.same_as(GetRef<Expr>(op)) ? UnchangedOr<Expr>(Unchanged())
                                         : UnchangedOr<Expr>(reg);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    Call call = StmtExprMutator::Mutate_(op, mode)
                    .ValueOrUnchanged(GetRef<Expr>(op))
                    .as_or_throw<Call>();

    // Rewrite barrier refs inside annotations (e.g., tma_copy "barrier").
    // Idempotent even if default Call traversal already mutated DictAttrs.
    bool anno_changed = false;
    Map<String, Any> annos = GetCallAnnotations(call.get());
    Map<String, Any> new_annos = annos;
    for (const auto &[key, val] : annos) {
      if (const auto *load = val.as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          auto it = old_to_new_.find(tv.value());
          if (it != old_to_new_.end()) {
            PrimExpr old_size = old_shapes_.at(tv.value());
            auto new_load = TensorLoad(
                it->second, {ExpandSlotIndex(old_size, load->indices[0])},
                load->loc);
            new_annos.Set(key, std::move(new_load));
            anno_changed = true;
          }
        }
      }
    }
    if (anno_changed) {
      call = Call(call->ty, call->op, call->args, MakeCallAttrs(new_annos),
                  call->ty_args, call->loc);
    }

    // Rewrite mbarrier_wait_parity parity argument.
    if (call->op.same_as(tl::mbarrier_wait_parity()) &&
        call->args.size() >= 2) {
      if (const auto *load = call->args[0].as<TensorLoadObj>()) {
        // Check if the barrier ref (possibly already rewritten above)
        // targets one of our expanded barriers.
        bool is_expanded = false;
        for (const auto &kv : old_to_new_) {
          if (load->source.same_as(kv.second)) {
            is_expanded = true;
            break;
          }
        }
        if (is_expanded) {
          // Compute initial-phase offset from the user's original parity.
          sym::Analyzer analyzer;
          PrimExpr user_parity = call->args[1].as_or_throw<PrimExpr>();
          PrimExpr user_parity_at_min = analyzer->Simplify(
              SubstituteMap(user_parity, {{loop_var_, loop_min_}}));
          // New parity = (iteration_block + offset) % 2
          int64_t offset_val = 0;
          if (auto imm = AsConstInt(user_parity_at_min)) {
            offset_val = ((*imm % 2) + 2) % 2;
          }
          PrimExpr offset = MakeConst(parity_cycle_.ty(), offset_val);
          PrimExpr new_parity = floormod(parity_cycle_ + offset,
                                         MakeConst(parity_cycle_.ty(), 2));
          if (new_parity.ty() != user_parity.ty()) {
            new_parity = prim::Cast(user_parity.ty(), new_parity);
          }
          Array<Expr> new_args = call->args;
          new_args.Set(1, std::move(new_parity));
          return Call(call->ty, call->op, std::move(new_args), call->attrs,
                      call->ty_args, call->loc);
        }
      }
    }
    return call.same_as(GetRef<Expr>(op)) ? UnchangedOr<Expr>(Unchanged())
                                          : UnchangedOr<Expr>(call);
  }

  const TensorVarMap &old_to_new_;
  const TensorShapeMap &old_shapes_;
  PrimExpr stage_expr_;
  PrimExpr parity_cycle_;
  PrimVar loop_var_;
  PrimExpr loop_min_;
};

class ArriveBarrierDetector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  BufferSet arrived_;

private:
  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::ptx_arrive_barrier()) && !op->args.empty()) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          arrived_.insert(tv.value());
        }
      } else if (auto tv = op->args[0].as<TensorVar>()) {
        arrived_.insert(tv.value());
      }
    }
    return StmtExprVisitor::Visit_(op);
  }
};

/// Expand all shared.barrier tensors in the pipeline body from [N] to
/// [N * num_stages], rewrite barrier indices to include stage offset, and
/// rewrite mbarrier_wait_parity parity expressions.
///
/// Returns a map of old-to-new barrier TensorVars for outer allocation update.
Map<TensorVar, TensorVar> ExpandPipelineBarriers(
    std::vector<PipelineBlock> &original_order, BufferSet &allocated_buffers,
    Array<TensorVar> &block_local_allocs, Array<TensorVar> &pipeline_allocs,
    Map<TensorVar, Bind> &local_alloc_binds, PrimVar loop_var,
    PrimExpr loop_min, int num_stages) {
  if (num_stages <= 1) {
    return {};
  }

  // Only expand barriers that have explicit ptx_arrive_barrier calls in the
  // loop body. This distinguishes pipeline synchronization barriers (where
  // arrive/wait are user-managed and need per-stage slots) from barriers
  // whose arrival is managed internally by tile-ops (e.g., tcgen05 MMA
  // arrive barriers) - those should NOT be pipeline-expanded.
  // ISP-created pipeline_mbar is handled specially: it's always in
  // block_local_allocs and was just created, so include it too.
  BufferSet local_barrier_set;
  for (const TensorVar &buf : block_local_allocs) {
    if (IsBarrierBuffer(buf)) {
      local_barrier_set.insert(buf);
    }
  }

  auto arrive_det = make_object<ArriveBarrierDetector>();
  for (const auto &block : original_order) {
    arrive_det->Visit(block.body);
  }

  std::vector<TensorVar> all_referenced =
      BarrierBufferCollector::Collect(original_order);
  std::vector<TensorVar> barriers;
  for (const TensorVar &buf : all_referenced) {
    if (local_barrier_set.count(buf) || arrive_det->arrived_.count(buf)) {
      barriers.push_back(buf);
    }
  }
  if (barriers.empty()) {
    return {};
  }

  PrimExpr ns = MakeConst(loop_var.ty(), num_stages);
  PrimExpr stage_expr = floormod(loop_var - loop_min, ns);
  PrimExpr parity_cycle =
      floormod(floordiv(loop_var - loop_min, ns), MakeConst(loop_var.ty(), 2));

  auto replace_in_array = [](Array<TensorVar> &arr, const TensorVar &old_buf,
                             const TensorVar &new_buf) {
    for (size_t i = 0; i < arr.size(); ++i) {
      if (arr[i].same_as(old_buf)) {
        arr.Set(i, new_buf);
      }
    }
  };

  // Create expanded TensorVar for each barrier.
  TensorVarMap old_to_new;
  TensorShapeMap old_shapes;
  for (const TensorVar &buf : barriers) {
    TensorType old_ty = buf.ty();
    ICHECK(!old_ty->shape.empty());
    PrimExpr old_n = old_ty->shape[0];
    old_shapes.emplace(buf, old_n);
    PrimExpr new_n = MakeConst(old_n.ty(), num_stages) * old_n;
    TensorType new_ty({new_n}, old_ty->dtype, old_ty->scope,
                      old_ty->data_alignment, std::nullopt, old_ty->loc);
    TensorVar new_buf(buf->name, std::move(new_ty), buf->loc);
    old_to_new.emplace(buf, new_buf);

    // Only update allocated_buffers for loop-local barriers; outer barriers
    // stay registered under their original TensorVar until the enclosing
    // allocation scope finishes visiting all sibling loops.
    if (local_barrier_set.count(buf)) {
      allocated_buffers.erase(buf);
      allocated_buffers.insert(new_buf);
    }
    replace_in_array(block_local_allocs, buf, new_buf);
    replace_in_array(pipeline_allocs, buf, new_buf);
    if (auto bind_opt = local_alloc_binds.Get(buf)) {
      local_alloc_binds.erase(buf);
      local_alloc_binds.Set(new_buf, bind_opt.value());
    }
  }

  // Rewrite all blocks.
  for (size_t i = 0; i < original_order.size(); ++i) {
    Stmt old_body = original_order[i].body;
    Stmt new_body = BarrierIndexRewriter::Rewrite(
        old_body, old_to_new, old_shapes, stage_expr, parity_cycle, loop_var,
        loop_min);
    if (!new_body.same_as(old_body)) {
      original_order[i] = MakePipelineBlock(new_body);
    }
  }

  // Return the old-to-new mapping for outer allocation update.
  Map<TensorVar, TensorVar> result;
  for (const auto &[old_buf, new_buf] : old_to_new) {
    result.Set(old_buf, new_buf);
  }
  return result;
}

/*!
 * \brief Rewrite TMA-eligible copy blocks in the pipeline body for
 *        pipeline-level barrier management.
 */
Optional<TensorVar> RewritePipelineTmaBarriers(
    std::vector<PipelineBlock> &original_order,
    const std::vector<PipelineAnnotation> &pipeline_info,
    const std::vector<int64_t> &tma_copies, BufferSet &allocated_buffers,
    Array<TensorVar> &block_local_allocs, PrimVar loop_var, PrimExpr loop_min,
    int num_stages) {
  if (!std::any_of(tma_copies.begin(), tma_copies.end(),
                   [](int64_t tc) { return tc != 0; })) {
    return std::nullopt;
  }

  // Create pipeline barrier buffer with a single slot. The generic
  // ExpandPipelineBarriers pass (called later) will expand it to
  // num_stages slots along with all other barrier buffers.
  TensorVar barrier_buf = CreateMBarrierBuffer("pipeline_mbar", 1);
  allocated_buffers.insert(barrier_buf);
  block_local_allocs.push_back(barrier_buf);

  // Find the index of the last TMA copy for arrive emission.
  int last_tma_idx = -1;
  for (size_t i = 0; i < original_order.size(); ++i) {
    if (tma_copies[i] != 0) {
      last_tma_idx = static_cast<int>(i);
    }
  }

  // Phase 1: Rewrite TMA copy blocks - all share barrier slot 0.
  // ExpandPipelineBarriers (called later) will rewrite indices to be
  // stage-dependent. Only the last TMA copy emits arrive.
  for (size_t i = 0; i < original_order.size(); ++i) {
    if (tma_copies[i] == 0) {
      continue;
    }

    bool is_last = (static_cast<int>(i) == last_tma_idx);
    Stmt new_body = CopyToTmaCopyRewriter::Rewrite(
        original_order[i].body, barrier_buf, /*barrier_id=*/IntImm::Int32(0),
        /*emit_arrive=*/is_last);
    original_order[i].body = std::move(new_body);
  }

  // Phase 2: Insert waits in consumer blocks (blocks that depend on TMA data).
  // For simplicity, we insert waits before the first block whose stage > 0.
  for (size_t i = 0; i < original_order.size(); ++i) {
    int stage = pipeline_info[i].stage;
    if (stage == 0) {
      continue; // still in producer stage
    }

    // Wait on barrier slot 0 with single-slot parity.
    // ExpandPipelineBarriers will rewrite index and parity for versioning.
    Array<Stmt> wait_stmts;
    {
      PrimExpr barrier_ref = MakeBarrierRef(barrier_buf, IntImm::Int32(0));
      PrimExpr ns = MakeConst(loop_var.ty(), num_stages);
      PrimExpr parity = floormod(floordiv(loop_var - loop_min, ns),
                                 MakeConst(loop_var.ty(), 2));
      wait_stmts.push_back(
          Evaluate(Call(PtrType::VoidPtrType(), tl::mbarrier_wait_parity(),
                        {barrier_ref, parity})));
    }
    wait_stmts.push_back(original_order[i].body);
    original_order[i].body = SeqStmt(std::move(wait_stmts));
    break;
  }

  return barrier_buf;
}

// ---------------------------------------------------------------------------
// PipelineBodyRewriter - insert version index for multi-versioned tensors
// ---------------------------------------------------------------------------

class PipelineBodyRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  PipelineBodyRewriter(const Map<TensorVar, TensorVar> &buffer_remap,
                       For pipeline_loop)
      : buffer_remap_(buffer_remap), pipeline_loop_(std::move(pipeline_loop)) {}

  static Stmt Rewrite(const Stmt &stmt,
                      const Map<TensorVar, TensorVar> &buffer_remap,
                      const For &pipeline_loop) {
    if (buffer_remap.empty()) {
      return stmt;
    }
    auto rewriter =
        make_object<PipelineBodyRewriter>(buffer_remap, pipeline_loop);
    return rewriter->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  PrimExpr MakeVersionIndex(const TensorVar &new_tensor) const {
    PrimExpr diff = pipeline_loop_->var - pipeline_loop_->begin;
    PrimExpr num_versions = new_tensor.shape()[0];
    if (num_versions.ty() != diff.ty()) {
      num_versions = prim::Cast(diff.ty(), num_versions);
    }
    return floormod(diff, num_versions);
  }

  static PrimExpr ComputeOuterSliceOffset(const TensorVar &old_tensor,
                                          const TensorVar &new_tensor,
                                          const PrimType &index_ty) {
    if (auto pattern = MatchShapeStridePattern(new_tensor.ty())) {
      const auto &strides = pattern.value().get<1>();
      if (!strides.empty()) {
        PrimExpr s0 = strides[0];
        return s0.ty() == index_ty ? s0 : prim::Cast(index_ty, s0);
      }
    }
    PrimExpr offset = MakeOne(index_ty);
    for (const PrimExpr &dim : old_tensor.shape()) {
      PrimExpr d = dim.ty() == index_ty ? dim : prim::Cast(index_ty, dim);
      offset = offset * d;
    }
    return offset;
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op, InplaceMode mode) final {
    TensorStore store = StmtExprMutator::Mutate_(op, mode)
                            .ValueOrUnchanged(GetRef<Stmt>(op))
                            .as_or_throw<TensorStore>();
    auto tv_opt = store->dest.as<TensorVar>();
    if (!tv_opt.has_value()) {
      return store.same_as(GetRef<Stmt>(op)) ? UnchangedOr<Stmt>(Unchanged())
                                             : UnchangedOr<Stmt>(store);
    }
    auto it = buffer_remap_.find(tv_opt.value());
    if (it == buffer_remap_.end()) {
      return store.same_as(GetRef<Stmt>(op)) ? UnchangedOr<Stmt>(Unchanged())
                                             : UnchangedOr<Stmt>(store);
    }
    const TensorVar &new_tensor = (*it).second;
    Array<PrimExpr> new_indices;
    new_indices.reserve(store->indices.size() + 1);
    new_indices.push_back(MakeVersionIndex(new_tensor));
    for (const PrimExpr &idx : store->indices) {
      new_indices.push_back(idx);
    }
    return TensorStore(new_tensor, std::move(new_indices), store->value,
                       store->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode mode) final {
    TensorLoad load = StmtExprMutator::Mutate_(op, mode)
                          .ValueOrUnchanged(GetRef<PrimExpr>(op))
                          .as_or_throw<TensorLoad>();
    auto tv_opt = load->source.as<TensorVar>();
    if (!tv_opt.has_value()) {
      return load.same_as(GetRef<PrimExpr>(op))
                 ? UnchangedOr<PrimExpr>(Unchanged())
                 : UnchangedOr<PrimExpr>(load);
    }
    auto it = buffer_remap_.find(tv_opt.value());
    if (it == buffer_remap_.end()) {
      return load.same_as(GetRef<PrimExpr>(op))
                 ? UnchangedOr<PrimExpr>(Unchanged())
                 : UnchangedOr<PrimExpr>(load);
    }
    const TensorVar &new_tensor = (*it).second;
    Array<PrimExpr> new_indices;
    new_indices.reserve(load->indices.size() + 1);
    new_indices.push_back(MakeVersionIndex(new_tensor));
    for (const PrimExpr &idx : load->indices) {
      new_indices.push_back(idx);
    }
    return TensorLoad(new_tensor, std::move(new_indices), load->loc);
  }

  UnchangedOr<Expr> Mutate_(const TensorRegionObj *op, InplaceMode mode) final {
    TensorRegion reg = StmtExprMutator::Mutate_(op, mode)
                           .ValueOrUnchanged(GetRef<Expr>(op))
                           .as_or_throw<TensorRegion>();
    auto tv_opt = reg->source.as<TensorVar>();
    if (!tv_opt.has_value()) {
      return reg.same_as(GetRef<Expr>(op)) ? UnchangedOr<Expr>(Unchanged())
                                           : UnchangedOr<Expr>(reg);
    }
    auto it = buffer_remap_.find(tv_opt.value());
    if (it == buffer_remap_.end()) {
      return reg.same_as(GetRef<Expr>(op)) ? UnchangedOr<Expr>(Unchanged())
                                           : UnchangedOr<Expr>(reg);
    }
    const TensorVar &new_tensor = (*it).second;
    PrimExpr version = MakeVersionIndex(new_tensor);
    Array<Range> new_region;
    new_region.reserve(reg->region.size() + 1);
    new_region.push_back(Range::FromMinExtent(version, MakeOne(version.ty())));
    for (const Range &r : reg->region) {
      new_region.push_back(r);
    }
    return TensorRegion(new_tensor, std::move(new_region), reg->ty, reg->loc);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    // Intercept Form 2 tl.access_ptr BEFORE recursing into args[0] so we can
    // see the original TensorVar and add version * slice_bytes to its byte
    // offset. Form 1 tl.access_ptr(TensorLoad(...)) is handled via
    // Mutate_(TensorLoadObj).
    if (op->op.same_as(tl::access_ptr()) && op->args.size() == 3U &&
        op->args[0].as<TensorLoadObj>() == nullptr) {
      UnpackedPointerExpr unpacked = UnpackPointerExpr(op->args[0]);
      if (unpacked.var.has_value()) {
        if (auto tv_opt = unpacked.var.value().as<TensorVar>()) {
          auto it = buffer_remap_.find(tv_opt.value());
          if (it != buffer_remap_.end()) {
            const TensorVar &old_tensor = tv_opt.value();
            const TensorVar &new_tensor = (*it).second;
            PrimExpr old_byte_off =
                unpacked.has_byte_offset
                    ? Mutate(unpacked.byte_offset, mode)
                          .ValueOrUnchanged(unpacked.byte_offset)
                          .as_or_throw<PrimExpr>()
                    : MakeZero(new_tensor.ty()->DefaultIndexType());
            PrimExpr slice_elems = ComputeOuterSliceOffset(
                old_tensor, new_tensor, old_byte_off.ty());
            PrimExpr slice_bytes =
                ElemOffsetToByteOffset(slice_elems, old_tensor.dtype());
            PrimExpr version = MakeVersionIndex(new_tensor);
            if (version.ty() != slice_bytes.ty()) {
              version = prim::Cast(slice_bytes.ty(), version);
            }
            PrimExpr total_byte_off =
                AddByteOffsets(old_byte_off, version * slice_bytes);
            Type ptr_ty = op->args[0]->ty.as<PtrTypeObj>() != nullptr
                              ? op->args[0]->ty
                              : Type(new_tensor.ty()->DataPtrType());
            Expr new_base =
                MakePtrByteOffset(ptr_ty, new_tensor.data(),
                                  std::move(total_byte_off), op->args[0]->loc);
            Expr new_extent =
                Mutate(op->args[1], mode).ValueOrUnchanged(op->args[1]);
            Expr new_rw_mask =
                Mutate(op->args[2], mode).ValueOrUnchanged(op->args[2]);
            return Call(op->ty, op->op,
                        {std::move(new_base), std::move(new_extent),
                         std::move(new_rw_mask)},
                        op->attrs, op->ty_args, op->loc);
          }
        }
      }
    }

    if ((op->op.same_as(tirx::masked_load_op()) && op->args.size() >= 3) ||
        (op->op.same_as(tirx::masked_store_op()) && op->args.size() >= 4)) {
      if (auto tv_opt = op->args[0].as<TensorVar>()) {
        auto it = buffer_remap_.find(tv_opt.value());
        if (it != buffer_remap_.end()) {
          const TensorVar &new_tensor = (*it).second;
          bool is_store = op->op.same_as(tirx::masked_store_op());
          size_t idx_start = is_store ? 2 : 1;
          Array<Expr> new_args;
          new_args.reserve(op->args.size() + 1);
          new_args.push_back(new_tensor);
          if (is_store) {
            new_args.push_back(
                Mutate(op->args[1], mode).ValueOrUnchanged(op->args[1]));
          }
          new_args.push_back(MakeVersionIndex(new_tensor));
          for (size_t i = idx_start; i < op->args.size(); ++i) {
            new_args.push_back(
                Mutate(op->args[i], mode).ValueOrUnchanged(op->args[i]));
          }
          return Call(op->ty, op->op, std::move(new_args), op->attrs,
                      op->ty_args, op->loc);
        }
      }
    }

    Call call = StmtExprMutator::Mutate_(op, mode)
                    .ValueOrUnchanged(GetRef<Expr>(op))
                    .as_or_throw<Call>();
    if (call->op.same_as(tl::region()) && call->args.size() >= 2) {
      if (const auto *load = call->args[0].as<TensorLoadObj>()) {
        size_t num_extents = call->args.size() - 2;
        if (load->indices.size() == num_extents + 1) {
          Array<Expr> new_args;
          new_args.reserve(call->args.size() + 1);
          new_args.push_back(call->args[0]);
          new_args.push_back(call->args[1]);
          new_args.push_back(IntImm::Int32(1));
          for (size_t i = 2; i < call->args.size(); ++i) {
            new_args.push_back(call->args[i]);
          }
          return Call(call->ty, call->op, std::move(new_args), call->attrs,
                      call->ty_args, call->loc);
        }
      }
    }
    return call.same_as(GetRef<Expr>(op)) ? UnchangedOr<Expr>(Unchanged())
                                          : UnchangedOr<Expr>(call);
  }

  const Map<TensorVar, TensorVar> &buffer_remap_;
  For pipeline_loop_;
};

// Rewrite a TensorRegion for stage reads/writes analysis.
TensorRegion
RewritePipelineBlockRegion(const TensorRegion &region,
                           const Map<TensorVar, TensorVar> &buffer_remap,
                           const For &pipeline_loop, bool access_all_versions) {
  auto tv_opt = region->source.as<TensorVar>();
  if (!tv_opt.has_value()) {
    return region;
  }
  auto it = buffer_remap.find(tv_opt.value());
  if (it == buffer_remap.end()) {
    return region;
  }
  const TensorVar &new_tensor = (*it).second;
  PrimExpr num_versions = new_tensor.shape()[0];
  Range accessed_version{UnsafeInit{}};
  if (access_all_versions) {
    accessed_version =
        Range::FromMinExtent(MakeZero(num_versions.ty()), num_versions);
  } else {
    PrimExpr diff = pipeline_loop->var - pipeline_loop->begin;
    PrimExpr nv = num_versions.ty() == diff.ty()
                      ? num_versions
                      : prim::Cast(diff.ty(), num_versions);
    accessed_version =
        Range::FromMinExtent(floormod(diff, nv), MakeOne(diff.ty()));
  }
  Array<Range> new_ranges;
  new_ranges.reserve(region->region.size() + 1);
  new_ranges.push_back(std::move(accessed_version));
  for (const Range &r : region->region) {
    new_ranges.push_back(r);
  }
  return TensorRegion(new_tensor, std::move(new_ranges), region->ty,
                      region->loc);
}

// ---------------------------------------------------------------------------
// PipelineRewriter - transform a single annotated loop into a software pipeline
// ---------------------------------------------------------------------------

Stmt ReconcilePipelineBuffers(const Stmt &stmt,
                              const Map<TensorVar, TensorVar> &replacements);

class PipelineRewriter {
public:
  PipelineRewriter(const Array<TensorVar> &pipeline_allocs,
                   const Array<TensorVar> &local_allocs,
                   const Map<TensorVar, Bind> &local_alloc_binds,
                   const Array<Stmt> &local_decl_stmts,
                   const For &pipeline_loop,
                   const std::vector<PipelineBlock> &scheduled_order,
                   const std::vector<PipelineAnnotation> &pipeline_info,
                   const std::vector<PipelineBlock> &scalar_binding_blocks,
                   Optional<Target> target,
                   Map<Var, sym::IntSet> thread_domains)
      : pipeline_allocs_(pipeline_allocs), local_allocs_(local_allocs),
        local_alloc_binds_(local_alloc_binds),
        local_decl_stmts_(local_decl_stmts), pipeline_loop_(pipeline_loop),
        scheduled_order_(scheduled_order), pipeline_info_(pipeline_info),
        scalar_binding_blocks_(scalar_binding_blocks),
        target_(std::move(target)), thread_domains_(std::move(thread_domains)) {
    ICHECK_EQ(scheduled_order_.size(), pipeline_info_.size());
  }

  Stmt BuildPipeline() {
    // Step 1: Analyze accesses to the buffers in the pipeline and compute the
    // number of versions needed for each buffer.
    std::unordered_map<TensorVar, BufferAccessInfo, ObjectPtrHash,
                       ObjectPtrEqual>
        infos = GetBufferAccessInfo();
    for (const TensorVar &buffer : pipeline_allocs_) {
      auto it = infos.find(buffer);
      if (it == infos.end()) {
        // Buffer is not accessed in the pipeline blocks, skip it.
        continue;
      }
      int num_versions = ComputeBufferVersions(buffer, it->second);
      if (num_versions > 1) {
        buffer_remap_.Set(buffer, RewriteAllocTensor(buffer, num_versions));
      }
    }

    ordered_stmts_.clear();
    ordered_stmts_.reserve(scheduled_order_.size());
    for (size_t i = 0; i < scheduled_order_.size(); ++i) {
      ordered_stmts_.push_back({scheduled_order_[i], pipeline_info_[i]});
    }
    std::sort(ordered_stmts_.begin(), ordered_stmts_.end(),
              [](const ScheduledStage &lhs, const ScheduledStage &rhs) {
                return lhs.anno.order < rhs.anno.order;
              });
    CollectScalarBindings();

    // Step 2: Emit the pipeline prologue, body, and epilogue.
    std::optional<int64_t> pipeline_num_stages =
        GetPipelineNumStages(pipeline_loop_.get());
    PrimExpr max_stage_begin =
        MakeConst(pipeline_loop_->begin.ty(), max_stage_);
    PrimExpr max_stage_end = MakeConst(pipeline_loop_->end.ty(), max_stage_);
    Stmt prologue =
        EmitImpl(pipeline_loop_->begin, pipeline_loop_->begin + max_stage_begin,
                 true, true);
    Stmt body = EmitImpl(pipeline_loop_->begin + max_stage_begin,
                         pipeline_loop_->end, false, false);
    Stmt epilogue = EmitImpl(pipeline_loop_->end,
                             pipeline_loop_->end + max_stage_end, true, true);

    Array<Stmt> pipeline_parts;
    for (const Stmt &part : {prologue, body, epilogue}) {
      for (const Stmt &stmt : FlattenTopLevelSeq(part)) {
        pipeline_parts.push_back(stmt);
      }
    }

    Stmt stmt = pipeline_parts.size() == 1 ? pipeline_parts[0]
                                           : SeqStmt(pipeline_parts);
    stmt = AsyncPipelineLoopWaitRelaxer::Relax(this, stmt);
    Array<Stmt> relaxed_pipeline_parts = FlattenTopLevelSeq(stmt);
    relaxed_pipeline_parts =
        RelaxTrailingConsumerWaits(std::move(relaxed_pipeline_parts),
                                   PipelinedRetainGroups(pipeline_num_stages));
    stmt = relaxed_pipeline_parts.size() == 1 ? relaxed_pipeline_parts[0]
                                              : SeqStmt(relaxed_pipeline_parts);

    // Step 3: Wrap in a lexical_alloc_scope RegionStmt only when the rewritten
    // pipeline owns local allocations (e.g., loop-local alloc_tensor or
    // ISP-created pipeline_mbar).
    if (local_allocs_.empty() && local_decl_stmts_.empty()) {
      return stmt;
    }

    Array<Stmt> scope_stmts;
    for (const TensorVar &alloc : local_allocs_) {
      TensorVar final_alloc = buffer_remap_.Get(alloc).value_or(alloc);
      scope_stmts.push_back(
          MakeRemappedAllocStmt(final_alloc, local_alloc_binds_.Get(alloc)));
    }
    for (const Stmt &decl_stmt : local_decl_stmts_) {
      scope_stmts.push_back(ReconcilePipelineBuffers(decl_stmt, buffer_remap_));
    }
    for (const Stmt &s : FlattenTopLevelSeq(stmt)) {
      scope_stmts.push_back(s);
    }
    return RegionStmt(tl::region_op::lexical_alloc_scope(), {}, {}, DictAttrs(),
                      SeqStmt(std::move(scope_stmts)), {}, pipeline_loop_->loc);
  }

  const Map<TensorVar, TensorVar> &GetBufferRemap() const {
    return buffer_remap_;
  }

private:
  struct ScalarBinding {
    Var var{UnsafeInit{}};
    PrimExpr value{UnsafeInit{}};
    Location loc = UnknownLoc();
  };

  using ScalarBindingMap =
      std::unordered_map<Var, size_t, ObjectPtrHash, ObjectPtrEqual>;

  void CollectScalarBindings() {
    scalar_bindings_.clear();
    scalar_binding_map_.clear();
    for (const PipelineBlock &block : scalar_binding_blocks_) {
      if (const auto *bind = block.body.as<BindObj>()) {
        if (auto pval = bind->value.as<PrimExpr>()) {
          if (!scalar_binding_map_.count(bind->var)) {
            scalar_binding_map_.emplace(bind->var, scalar_bindings_.size());
            scalar_bindings_.push_back({bind->var, pval.value(), bind->loc});
          }
        }
      }
    }
  }

  VarSet FindScalarBindingUses(const Array<Var> &undefined_vars) const {
    VarSet uses;
    for (const Var &var : undefined_vars) {
      if (scalar_binding_map_.count(var)) {
        uses.insert(var);
      }
    }
    return uses;
  }

  VarSet FindScalarBindingUses(const Stmt &stmt) const {
    return FindScalarBindingUses(UndefinedVars(stmt, Array<Var>{}));
  }

  VarSet FindScalarBindingUses(const PrimExpr &expr) const {
    return FindScalarBindingUses(UndefinedVars(expr, Array<Var>{}));
  }

  void AppendScalarBinding(size_t binding_index, VarSet *emitted,
                           VarSet *visiting,
                           std::vector<size_t> *binding_indices) const {
    const ScalarBinding &binding = scalar_bindings_[binding_index];
    if (emitted->count(binding.var)) {
      return;
    }
    ICHECK(!visiting->count(binding.var))
        << "InjectSoftwarePipeline: cyclic scalar Bind dependency involving "
        << binding.var;

    visiting->insert(binding.var);
    VarSet deps = FindScalarBindingUses(binding.value);
    for (const ScalarBinding &candidate : scalar_bindings_) {
      if (!deps.count(candidate.var)) {
        continue;
      }
      auto it = scalar_binding_map_.find(candidate.var);
      ICHECK(it != scalar_binding_map_.end());
      AppendScalarBinding(it->second, emitted, visiting, binding_indices);
    }
    visiting->erase(binding.var);

    emitted->insert(binding.var);
    binding_indices->push_back(binding_index);
  }

  std::vector<size_t> RequiredScalarBindings(const Stmt &stmt) const {
    std::vector<size_t> binding_indices;
    if (scalar_bindings_.empty()) {
      return binding_indices;
    }

    VarSet uses = FindScalarBindingUses(stmt);
    if (uses.empty()) {
      return binding_indices;
    }

    VarSet emitted;
    VarSet visiting;
    for (const ScalarBinding &binding : scalar_bindings_) {
      if (!uses.count(binding.var)) {
        continue;
      }
      auto it = scalar_binding_map_.find(binding.var);
      ICHECK(it != scalar_binding_map_.end());
      AppendScalarBinding(it->second, &emitted, &visiting, &binding_indices);
    }
    return binding_indices;
  }

  // Replay all required scalar Bind statements before `body`, giving every
  // replayed scalar Var a fresh SSA identity and updating uses in `body`
  // (leaving any scheduled Bind's own target Var untouched).
  void ReplayScalarBindings(Stmt *body, Array<TensorRegion> *reads,
                            Array<TensorRegion> *writes,
                            const PrimExpr &access_index) {
    std::vector<size_t> binding_indices = RequiredScalarBindings(*body);
    if (binding_indices.empty()) {
      return;
    }

    Array<Stmt> seq;
    Map<Var, PrimExpr> replay_remap;
    for (size_t binding_index : binding_indices) {
      const ScalarBinding &binding = scalar_bindings_[binding_index];
      PrimExpr val = binding.value;
      if (!replay_remap.empty()) {
        val = SubstituteMap(val, replay_remap);
      }
      Stmt bind_stmt = Bind(binding.var, val, binding.loc);
      bind_stmt = PipelineBodyRewriter::Rewrite(bind_stmt, buffer_remap_,
                                                pipeline_loop_);
      bind_stmt = SubstituteStmtWithCallAttrs(
          bind_stmt, {{pipeline_loop_->var, access_index}});
      Bind rewritten = bind_stmt.as_or_throw<Bind>();
      Var fresh_var = binding.var.CopyWithSuffix("");
      replay_remap.Set(binding.var, fresh_var.as_or_throw<PrimExpr>());
      seq.push_back(Bind(fresh_var, rewritten->value, rewritten->loc));
    }

    Stmt updated_body = SubstituteStmtWithCallAttrs(*body, replay_remap);
    for (const Stmt &s : FlattenTopLevelSeq(updated_body)) {
      seq.push_back(s);
    }
    *body = seq.size() == 1 ? seq[0] : SeqStmt(std::move(seq));
    // Recompute reads/writes to include any reads performed by replayed binds.
    auto [re_reads, re_writes] = StmtAccessCollector::Collect(*body);
    *reads = std::move(re_reads);
    *writes = std::move(re_writes);
  }

  std::unordered_map<TensorVar, BufferAccessInfo, ObjectPtrHash, ObjectPtrEqual>
  GetBufferAccessInfo() {
    std::unordered_map<TensorVar, BufferAccessInfo, ObjectPtrHash,
                       ObjectPtrEqual>
        infos;
    for (size_t idx = 0; idx < scheduled_order_.size(); ++idx) {
      const PipelineBlock &block = scheduled_order_[idx];
      int stage = pipeline_info_[idx].stage;
      max_stage_ = std::max(max_stage_, stage);

      for (const TensorRegion &write : block.writes) {
        auto tv_opt = write->source.as<TensorVar>();
        if (!tv_opt.has_value()) {
          continue;
        }
        auto &info = infos[tv_opt.value()];
        if (info.def == -1) {
          info.def = stage;
        } else {
          info.def = std::min(info.def, stage);
        }
      }

      for (const TensorRegion &read : block.reads) {
        auto tv_opt = read->source.as<TensorVar>();
        if (!tv_opt.has_value()) {
          continue;
        }
        auto &info = infos[tv_opt.value()];
        info.use = std::max(info.use, stage);
      }
    }
    return infos;
  }

  int ComputeBufferVersions(const TensorVar &buffer,
                            const BufferAccessInfo &buffer_info) {
    if (IsBarrierBuffer(buffer) || buffer_info.def == -1) {
      // Keep the original number of versions for barriers (expanded
      // separately) and buffers defined outside the software pipeline.
      return 1;
    }

    // `use - def + 1` is an upper bound on the needed versions.
    int num_versions = buffer_info.use - buffer_info.def + 1;
    if (num_versions >= 2) {
      bool need_multi_version = false;
      for (size_t i = 0; i < scheduled_order_.size() && !need_multi_version;
           ++i) {
        const PipelineBlock &writer_block = scheduled_order_[i];
        const PipelineAnnotation &writer_info = pipeline_info_[i];
        for (const TensorRegion &write_reg : writer_block.writes) {
          if (!write_reg->source.same_as(buffer)) {
            continue;
          }
          for (size_t j = 0; j < scheduled_order_.size() && !need_multi_version;
               ++j) {
            const PipelineBlock &reader_block = scheduled_order_[j];
            const PipelineAnnotation &reader_info = pipeline_info_[j];
            if (!(writer_info.order < reader_info.order &&
                  writer_info.stage < reader_info.stage)) {
              continue;
            }
            for (const TensorRegion &read_reg : reader_block.reads) {
              if (!read_reg->source.same_as(buffer)) {
                continue;
              }
              if (PipelineRegionsMayConflict(write_reg, read_reg,
                                             thread_domains_)) {
                need_multi_version = true;
                break;
              }
            }
          }
        }
      }
      if (!need_multi_version) {
        num_versions--;
      }
    }
    return num_versions;
  }

  TensorVar RewriteAllocTensor(const TensorVar &buffer, int num_versions) {
    TensorType old_ty = buffer.ty();
    PrimType idx_ty = old_ty->DefaultIndexType();
    PrimExpr versions_expr = MakeConst(idx_ty, num_versions);
    Array<PrimExpr> new_shape;
    new_shape.reserve(old_ty->shape.size() + 1);
    new_shape.push_back(versions_expr);
    for (const PrimExpr &dim : old_ty->shape) {
      new_shape.push_back(dim);
    }

    Optional<tirx::Layout> new_layout = std::nullopt;
    if (old_ty->layout.has_value()) {
      if (const auto *tile = old_ty->layout.as<tirx::TileLayoutObj>()) {
        if (tile->replica.empty() &&
            tile->shard.size() == old_ty->shape.size()) {
          PrimExpr stride_0 = MakeOne(idx_ty);
          if (!tile->shard.empty()) {
            stride_0 = tile->shard[0]->stride * tile->shard[0]->extent;
          }
          Array<tirx::Iter> new_shard;
          new_shard.reserve(tile->shard.size() + 1);
          new_shard.push_back(
              tirx::Iter(versions_expr, stride_0, tirx::Axis::Get("m")));
          for (const tirx::Iter &it : tile->shard) {
            new_shard.push_back(it);
          }
          new_layout = tirx::TileLayout(std::move(new_shard), tile->replica,
                                        tile->offset);
        }
      }
    }

    TensorType new_ty(std::move(new_shape), old_ty->dtype, old_ty->scope,
                      old_ty->data_alignment, std::move(new_layout),
                      old_ty->loc);
    return TensorVar(buffer->name, std::move(new_ty), buffer->loc);
  }

  struct AsyncStateGlobal {
    BufferSet dst_buffers;
    TensorCommitGroupMap buffer_to_commit_group;
    int commit_group_count{0};
    Optional<PrimExpr> producer_head{PrimExpr(-1)};

    bool writes(const TensorVar &buffer) const {
      return dst_buffers.count(buffer) > 0;
    }
  };

  struct AsyncStateLocal {
    struct PendingWait {
      int insert_before{-1};
      Optional<PrimExpr> wait_count{std::nullopt};

      bool valid() const { return wait_count.has_value(); }
    };

    BufferSet seen;
    Optional<PrimExpr> producer_head;
    Optional<PrimExpr> predicate;
    std::vector<std::vector<size_t>> commit_groups;
    std::map<int, PendingWait> pending_waits;
    std::unordered_map<int, int> annotated_group_to_commit_group;
    bool consumed{false};
  };

  struct RewrittenStmtInfo {
    int stage;
    PrimExpr predicate;
    Array<TensorRegion> reads;
    Array<TensorRegion> writes;
    PrimExpr access_index;
    bool is_async;
    Stmt stmt;
  };

  struct FinalStmtInfo {
    int stage;
    PrimExpr access_index;
    PrimExpr predicate;
    Stmt stmt;
  };

  enum class AsyncSyncStmtKind { kOther, kCommit, kWaitStatic, kWaitDynamic };

  struct ClassifiedAsyncSyncStmt {
    AsyncSyncStmtKind kind{AsyncSyncStmtKind::kOther};
    int wait_n{0};
  };

  struct AsyncSyncSummary {
    int commit{0};
    int wait{0};
  };

  enum class HeadAsyncSyncKind {
    kNone,
    kCommit,
    kWaitStatic,
    kWaitDynamic,
    kBlocked,
  };

  struct HeadAsyncSyncInfo {
    HeadAsyncSyncKind kind{HeadAsyncSyncKind::kNone};
    int wait_n{0};

    bool IsBoundary() const {
      return kind == HeadAsyncSyncKind::kCommit ||
             kind == HeadAsyncSyncKind::kWaitDynamic ||
             kind == HeadAsyncSyncKind::kBlocked;
    }
  };

  enum class HeadSeqMode {
    kSingletonOnly,
    kTakeFirstElement,
  };

  struct DeterministicNoWaitCommitEffect {
    bool deterministic{true};
    bool has_wait{false};
    int commit_groups{0};

    static DeterministicNoWaitCommitEffect Unknown() {
      DeterministicNoWaitCommitEffect effect;
      effect.deterministic = false;
      return effect;
    }

    static DeterministicNoWaitCommitEffect Wait() {
      DeterministicNoWaitCommitEffect effect;
      effect.has_wait = true;
      return effect;
    }
  };

  static bool IsAsyncCommitQueueScope(const RegionStmtObj *region) {
    return region != nullptr &&
           region->attrs->dict.count(kAsyncCommitQueueScope);
  }

  static bool IsAsyncWaitQueueScope(const RegionStmtObj *region) {
    return region != nullptr && region->attrs->dict.count(kAsyncWaitQueueScope);
  }

  static bool IsAsyncWaitInflightCount(const RegionStmtObj *region) {
    return region != nullptr &&
           region->attrs->dict.count(kAsyncWaitInflightCount);
  }

  // Analyze a stmt for wait relaxation: can we prove that it contributes a
  // deterministic number of commit groups without crossing a wait boundary?
  class DeterministicNoWaitCommitAnalyzer {
  public:
    explicit DeterministicNoWaitCommitAnalyzer(const PipelineRewriter *rewriter)
        : rewriter_(rewriter) {}

    DeterministicNoWaitCommitEffect Analyze(const Stmt &stmt) const {
      if (stmt.as<BindObj>()) {
        return DeterministicNoWaitCommitEffect{};
      }
      if (const auto *region = stmt.as<RegionStmtObj>()) {
        return AnalyzeRegion(region);
      }
      if (const auto *seq = stmt.as<SeqStmtObj>()) {
        DeterministicNoWaitCommitEffect effect;
        for (const Stmt &s : seq->seq) {
          effect = Combine(effect, Analyze(s));
          if (!effect.deterministic) {
            return effect;
          }
        }
        return effect;
      }
      if (const auto *for_node = stmt.as<ForObj>()) {
        return AnalyzeFor(for_node);
      }
      if (stmt.as<IfObj>() || stmt.as<WhileObj>()) {
        return DeterministicNoWaitCommitEffect::Unknown();
      }
      if (rewriter_->ContainsAsyncSyncScopes(stmt)) {
        return DeterministicNoWaitCommitEffect::Unknown();
      }
      return {};
    }

  private:
    DeterministicNoWaitCommitEffect
    AnalyzeRegion(const RegionStmtObj *region) const {
      if (region->op.same_as(tirx::launch_thread_op())) {
        return DeterministicNoWaitCommitEffect::Unknown();
      }
      if (PipelineRewriter::IsAsyncWaitQueueScope(region) ||
          PipelineRewriter::IsAsyncWaitInflightCount(region)) {
        return DeterministicNoWaitCommitEffect::Wait();
      }
      if (PipelineRewriter::IsAsyncCommitQueueScope(region)) {
        auto effect = Analyze(region->body);
        if (!effect.deterministic) {
          return effect;
        }
        ++effect.commit_groups;
        return effect;
      }
      return Analyze(region->body);
    }

    DeterministicNoWaitCommitEffect AnalyzeFor(const ForObj *for_node) const {
      if (!for_node->HasTrivialStep()) {
        return DeterministicNoWaitCommitEffect::Unknown();
      }
      PrimExpr extent =
          Range::GetExtentFromBeginEnd(for_node->begin, for_node->end);
      auto extent_imm = AsConstInt(extent);
      if (!extent_imm.has_value() || *extent_imm < 0) {
        return DeterministicNoWaitCommitEffect::Unknown();
      }
      auto effect = Analyze(for_node->body);
      if (!effect.deterministic) {
        return effect;
      }
      effect.commit_groups *= static_cast<int>(*extent_imm);
      return effect;
    }

    static DeterministicNoWaitCommitEffect
    Combine(const DeterministicNoWaitCommitEffect &lhs,
            const DeterministicNoWaitCommitEffect &rhs) {
      if (!lhs.deterministic || !rhs.deterministic) {
        return DeterministicNoWaitCommitEffect::Unknown();
      }
      DeterministicNoWaitCommitEffect effect;
      effect.has_wait = lhs.has_wait || rhs.has_wait;
      effect.commit_groups = lhs.commit_groups + rhs.commit_groups;
      return effect;
    }

    const PipelineRewriter *rewriter_;
  };

  static int
  PipelinedRetainGroups(const std::optional<int64_t> &pipeline_num_stages) {
    int retain = 1;
    if (pipeline_num_stages.has_value()) {
      retain = std::max(0, static_cast<int>(*pipeline_num_stages) - 1);
    }
    return retain;
  }

  Array<Stmt> FlattenTopLevelSeq(const Stmt &stmt) const {
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      return seq->seq;
    }
    return {stmt};
  }

  std::optional<int>
  TryGetStaticAsyncWaitCount(const RegionStmtObj *region) const {
    if (!IsAsyncWaitQueueScope(region)) {
      return std::nullopt;
    }
    Optional<PrimExpr> count_expr;
    if (auto wc = region->attrs->dict.Get(kAsyncWaitInflightCount)) {
      count_expr = wc.value().as<PrimExpr>();
    } else if (region->body->size() == 1) {
      if (const auto *inner = region->body[0].as<RegionStmtObj>()) {
        if (auto wc = inner->attrs->dict.Get(kAsyncWaitInflightCount)) {
          count_expr = wc.value().as<PrimExpr>();
        }
      }
    }
    if (!count_expr.has_value()) {
      return std::nullopt;
    }
    auto imm = AsConstInt(count_expr.value());
    if (!imm.has_value()) {
      return std::nullopt;
    }
    return static_cast<int>(*imm);
  }

  Stmt MakeStaticAsyncWaitStmtLike(const RegionStmtObj *region,
                                   int new_wait_n) const {
    if (auto wc = region->attrs->dict.Get(kAsyncWaitInflightCount)) {
      PrimExpr old_wait = wc.value().as_or_throw<PrimExpr>();
      Map<String, Any> new_dict = region->attrs->dict;
      new_dict.Set(kAsyncWaitInflightCount,
                   MakeConst(old_wait.ty(), new_wait_n));
      return RegionStmt(region->op, region->args, region->body_params,
                        DictAttrs(std::move(new_dict)), region->body,
                        region->result_vars, region->loc);
    }
    if (region->body->size() == 1) {
      if (const auto *inner = region->body[0].as<RegionStmtObj>()) {
        if (auto wc = inner->attrs->dict.Get(kAsyncWaitInflightCount)) {
          PrimExpr old_wait = wc.value().as_or_throw<PrimExpr>();
          Map<String, Any> inner_dict = inner->attrs->dict;
          inner_dict.Set(kAsyncWaitInflightCount,
                         MakeConst(old_wait.ty(), new_wait_n));
          Stmt new_inner =
              RegionStmt(inner->op, inner->args, inner->body_params,
                         DictAttrs(std::move(inner_dict)), inner->body,
                         inner->result_vars, inner->loc);
          return RegionStmt(region->op, region->args, region->body_params,
                            region->attrs, SeqStmt({std::move(new_inner)}),
                            region->result_vars, region->loc);
        }
      }
    }
    return GetRef<Stmt>(region);
  }

  class HeadAsyncSyncAnalyzer
      : public StmtFunctor<HeadAsyncSyncInfo(const Stmt &)> {
  public:
    static HeadAsyncSyncInfo Analyze(const PipelineRewriter *rewriter,
                                     const Stmt &stmt, HeadSeqMode seq_mode) {
      HeadAsyncSyncAnalyzer analyzer(rewriter, seq_mode);
      return analyzer(stmt);
    }

    HeadAsyncSyncAnalyzer(const PipelineRewriter *rewriter,
                          HeadSeqMode seq_mode)
        : rewriter_(rewriter), seq_mode_(seq_mode) {}

    HeadAsyncSyncInfo Dispatch_(const RegionStmtObj *op) final {
      if (IsAsyncWaitQueueScope(op)) {
        if (auto wait_n = rewriter_->TryGetStaticAsyncWaitCount(op)) {
          return {HeadAsyncSyncKind::kWaitStatic, *wait_n};
        }
        return {HeadAsyncSyncKind::kWaitDynamic, 0};
      }
      if (IsAsyncCommitQueueScope(op)) {
        return {HeadAsyncSyncKind::kCommit, 0};
      }
      if (IsAsyncWaitInflightCount(op)) {
        return {HeadAsyncSyncKind::kBlocked, 0};
      }
      return Dispatch(op->body);
    }

    HeadAsyncSyncInfo Dispatch_(const SeqStmtObj *op) final {
      if (op->seq.empty()) {
        return {};
      }
      if (seq_mode_ == HeadSeqMode::kSingletonOnly && op->seq.size() != 1) {
        return {HeadAsyncSyncKind::kBlocked, 0};
      }
      return Dispatch(op->seq[0]);
    }

    HeadAsyncSyncInfo DispatchDefault_(const Object *) final { return {}; }

  private:
    const PipelineRewriter *rewriter_;
    HeadSeqMode seq_mode_;
  };

  HeadAsyncSyncInfo AnalyzeHeadAsyncSync(const Stmt &stmt,
                                         HeadSeqMode seq_mode) const {
    return HeadAsyncSyncAnalyzer::Analyze(this, stmt, seq_mode);
  }

  ClassifiedAsyncSyncStmt ClassifySimpleAsyncSyncStmt(const Stmt &stmt) const {
    HeadAsyncSyncInfo info =
        AnalyzeHeadAsyncSync(stmt, HeadSeqMode::kSingletonOnly);
    switch (info.kind) {
    case HeadAsyncSyncKind::kCommit:
      return {AsyncSyncStmtKind::kCommit, 0};
    case HeadAsyncSyncKind::kWaitStatic:
      return {AsyncSyncStmtKind::kWaitStatic, info.wait_n};
    case HeadAsyncSyncKind::kWaitDynamic:
      return {AsyncSyncStmtKind::kWaitDynamic, 0};
    default:
      return {};
    }
  }

  bool ContainsAsyncSyncScopes(const Stmt &stmt) const {
    bool found = false;
    StructuralWalk<WalkOrder::kPreOrder>(
        stmt, [&](const RegionStmtObj *region) -> Expected<WalkResult> {
          if (found) {
            return WalkResult::Interrupt();
          }
          if (IsAsyncCommitQueueScope(region) ||
              IsAsyncWaitQueueScope(region)) {
            found = true;
            return WalkResult::Interrupt();
          }
          return WalkResult::Advance();
        });
    return found;
  }

  bool ContainsAsyncCommitScopes(const Stmt &stmt) const {
    bool found = false;
    StructuralWalk<WalkOrder::kPreOrder>(
        stmt, [&](const RegionStmtObj *region) -> Expected<WalkResult> {
          if (found) {
            return WalkResult::Interrupt();
          }
          if (IsAsyncCommitQueueScope(region)) {
            found = true;
            return WalkResult::Interrupt();
          }
          return WalkResult::Advance();
        });
    return found;
  }

  AsyncSyncSummary SummarizeAsyncSyncScopes(const Stmt &stmt) const {
    AsyncSyncSummary summary;
    StructuralWalk<WalkOrder::kPreOrder>(
        stmt, [&](const RegionStmtObj *region) -> Expected<WalkResult> {
          if (IsAsyncCommitQueueScope(region)) {
            ++summary.commit;
          } else if (IsAsyncWaitQueueScope(region)) {
            ++summary.wait;
          }
          return WalkResult::Advance();
        });
    return summary;
  }

  std::optional<int>
  TryGetDeterministicNoWaitCommitGroups(const Stmt &stmt) const {
    auto effect = DeterministicNoWaitCommitAnalyzer(this).Analyze(stmt);
    if (!effect.deterministic || effect.has_wait) {
      return std::nullopt;
    }
    return effect.commit_groups;
  }

  int GuaranteedNewGroupsBeforeNextWait(const Array<Stmt> &body,
                                        int start_idx) const {
    int guaranteed_groups = 0;
    for (int i = start_idx, n = static_cast<int>(body.size()); i < n; ++i) {
      AsyncSyncSummary summary = SummarizeAsyncSyncScopes(body[i]);
      if (summary.wait > 0) {
        break;
      }
      if (summary.commit == 0) {
        continue;
      }
      if (auto commits = TryGetDeterministicNoWaitCommitGroups(body[i])) {
        guaranteed_groups += *commits;
        continue;
      }
      break;
    }
    return guaranteed_groups;
  }

  class WaitStaticInSimpleWrapperRewriter
      : public StmtFunctor<Optional<Stmt>(const Stmt &)> {
  public:
    static Optional<Stmt> Rewrite(const PipelineRewriter *rewriter,
                                  const Stmt &stmt, int new_wait_n) {
      if (rewriter->ClassifySimpleAsyncSyncStmt(stmt).kind !=
          AsyncSyncStmtKind::kWaitStatic) {
        return std::nullopt;
      }
      WaitStaticInSimpleWrapperRewriter rewrite(rewriter, new_wait_n);
      return rewrite(stmt);
    }

    WaitStaticInSimpleWrapperRewriter(const PipelineRewriter *rewriter,
                                      int new_wait_n)
        : rewriter_(rewriter), new_wait_n_(new_wait_n) {}

    Optional<Stmt> Dispatch_(const RegionStmtObj *op) final {
      if (IsAsyncWaitQueueScope(op)) {
        return rewriter_->MakeStaticAsyncWaitStmtLike(op, new_wait_n_);
      }
      Optional<Stmt> body = Dispatch(op->body);
      if (!body.has_value()) {
        return std::nullopt;
      }
      return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                        SeqStmt(body.value()), op->result_vars, op->loc);
    }

    Optional<Stmt> Dispatch_(const SeqStmtObj *op) final {
      if (op->seq.size() != 1) {
        return std::nullopt;
      }
      Optional<Stmt> inner = Dispatch(op->seq[0]);
      if (!inner.has_value()) {
        return std::nullopt;
      }
      return SeqStmt({inner.value()}, op->loc);
    }

    Optional<Stmt> DispatchDefault_(const Object *) final {
      return std::nullopt;
    }

  private:
    const PipelineRewriter *rewriter_;
    int new_wait_n_;
  };

  Optional<Stmt> RewriteWaitStaticInSimpleWrapper(const Stmt &stmt,
                                                  int new_wait_n) const {
    return WaitStaticInSimpleWrapperRewriter::Rewrite(this, stmt, new_wait_n);
  }

  class FirstStaticWaitCounter
      : public StmtFunctor<std::optional<int>(const Stmt &)> {
  public:
    static std::optional<int> Find(const PipelineRewriter *rewriter,
                                   const Stmt &stmt) {
      FirstStaticWaitCounter finder(rewriter);
      return finder(stmt);
    }

    explicit FirstStaticWaitCounter(const PipelineRewriter *rewriter)
        : rewriter_(rewriter) {}

    std::optional<int> Dispatch_(const RegionStmtObj *op) final {
      HeadAsyncSyncInfo info = rewriter_->AnalyzeHeadAsyncSync(
          GetRef<Stmt>(op), HeadSeqMode::kTakeFirstElement);
      if (info.kind == HeadAsyncSyncKind::kWaitStatic) {
        return info.wait_n;
      }
      if (info.IsBoundary()) {
        return std::nullopt;
      }
      return Dispatch(op->body);
    }

    std::optional<int> Dispatch_(const SeqStmtObj *op) final {
      for (const Stmt &elem : op->seq) {
        HeadAsyncSyncInfo info = rewriter_->AnalyzeHeadAsyncSync(
            elem, HeadSeqMode::kTakeFirstElement);
        if (info.kind == HeadAsyncSyncKind::kWaitStatic) {
          return info.wait_n;
        }
        if (info.IsBoundary() || rewriter_->ContainsAsyncSyncScopes(elem)) {
          return std::nullopt;
        }
      }
      return std::nullopt;
    }

    std::optional<int> DispatchDefault_(const Object *) final {
      return std::nullopt;
    }

  private:
    const PipelineRewriter *rewriter_;
  };

  std::optional<int> TryGetFirstStaticWaitCount(const Stmt &stmt) const {
    return FirstStaticWaitCounter::Find(this, stmt);
  }

  class FirstStaticWaitInWrapperRewriter
      : public StmtFunctor<Optional<Stmt>(const Stmt &)> {
  public:
    static Optional<Stmt> Rewrite(const PipelineRewriter *rewriter,
                                  const Stmt &stmt, int new_wait_n) {
      FirstStaticWaitInWrapperRewriter rewrite(rewriter, new_wait_n);
      return rewrite(stmt);
    }

    FirstStaticWaitInWrapperRewriter(const PipelineRewriter *rewriter,
                                     int new_wait_n)
        : rewriter_(rewriter), new_wait_n_(new_wait_n) {}

    Optional<Stmt> Dispatch_(const RegionStmtObj *op) final {
      if (IsAsyncWaitQueueScope(op)) {
        return rewriter_->MakeStaticAsyncWaitStmtLike(op, new_wait_n_);
      }
      if (IsAsyncCommitQueueScope(op) || IsAsyncWaitInflightCount(op)) {
        return std::nullopt;
      }
      Optional<Stmt> body = Dispatch(op->body);
      if (!body.has_value()) {
        return std::nullopt;
      }
      return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                        SeqStmt(body.value()), op->result_vars, op->loc);
    }

    Optional<Stmt> Dispatch_(const SeqStmtObj *op) final {
      Array<Stmt> new_seq = op->seq;
      for (int i = 0, n = static_cast<int>(new_seq.size()); i < n; ++i) {
        Optional<Stmt> updated = Dispatch(new_seq[i]);
        if (updated.has_value()) {
          new_seq.Set(i, updated.value());
          return SeqStmt(std::move(new_seq), op->loc);
        }
        if (rewriter_->ContainsAsyncSyncScopes(new_seq[i])) {
          return std::nullopt;
        }
      }
      return std::nullopt;
    }

    Optional<Stmt> DispatchDefault_(const Object *) final {
      return std::nullopt;
    }

  private:
    const PipelineRewriter *rewriter_;
    int new_wait_n_;
  };

  Optional<Stmt> RewriteFirstStaticWaitInWrapper(const Stmt &stmt,
                                                 int new_wait_n) const {
    return FirstStaticWaitInWrapperRewriter::Rewrite(this, stmt, new_wait_n);
  }

  Stmt MaybeRelaxLoopWaits(const For &loop, int pre_outstanding_lb) const {
    int retain = PipelinedRetainGroups(GetPipelineNumStages(loop.get()));
    if (retain <= 0 || !loop.defined() || loop->body->seq.empty()) {
      return loop;
    }

    Array<Stmt> body = loop->body->seq;
    bool changed = false;
    int outstanding_lb = std::max(0, pre_outstanding_lb);
    int groups_since_wait_lb = 0;
    bool seen_wait_boundary = false;

    for (int i = 0, n = static_cast<int>(body.size()); i < n; ++i) {
      ClassifiedAsyncSyncStmt cls = ClassifySimpleAsyncSyncStmt(body[i]);
      if (cls.kind == AsyncSyncStmtKind::kCommit) {
        ++outstanding_lb;
        ++groups_since_wait_lb;
        continue;
      }
      if (cls.kind == AsyncSyncStmtKind::kWaitDynamic) {
        seen_wait_boundary = true;
        outstanding_lb = 0;
        groups_since_wait_lb = 0;
        continue;
      }
      if (cls.kind == AsyncSyncStmtKind::kWaitStatic) {
        int effective_wait_n = cls.wait_n;
        if (cls.wait_n == 0) {
          int groups_after_wait_lb =
              GuaranteedNewGroupsBeforeNextWait(body, i + 1);
          int per_sync_groups = groups_since_wait_lb;
          bool uses_head_fallback =
              (per_sync_groups == 0 && !seen_wait_boundary);
          if (uses_head_fallback) {
            per_sync_groups = 1;
          }
          int candidate_wait_n = std::max(0, retain * per_sync_groups);
          bool enough_pre_outstanding =
              !uses_head_fallback || outstanding_lb >= (candidate_wait_n + 1);
          if (candidate_wait_n > 0 && enough_pre_outstanding &&
              (!uses_head_fallback || groups_after_wait_lb > 0)) {
            Optional<Stmt> rewritten_wait =
                RewriteWaitStaticInSimpleWrapper(body[i], candidate_wait_n);
            if (rewritten_wait.has_value()) {
              body.Set(i, rewritten_wait.value());
              changed = true;
              effective_wait_n = candidate_wait_n;
            }
          }
        }
        seen_wait_boundary = true;
        outstanding_lb = std::min(outstanding_lb, effective_wait_n);
        groups_since_wait_lb = 0;
        continue;
      }

      AsyncSyncSummary summary = SummarizeAsyncSyncScopes(body[i]);
      if (summary.wait == 0) {
        if (auto commits = TryGetDeterministicNoWaitCommitGroups(body[i])) {
          outstanding_lb += *commits;
          groups_since_wait_lb += *commits;
          continue;
        }
      }
      if (summary.wait > 0) {
        seen_wait_boundary = true;
      }
      outstanding_lb = 0;
      groups_since_wait_lb = 0;
    }

    if (!changed) {
      return loop;
    }
    return For(loop->var, loop->begin, loop->end, loop->step, loop->kind,
               SeqStmt(std::move(body), loop->body->loc), loop->annotations,
               loop->loc);
  }

  class LoopWaitsInSimpleWrapperRelaxer
      : public StmtFunctor<Optional<Stmt>(const Stmt &)> {
  public:
    static Optional<Stmt> Rewrite(const PipelineRewriter *rewriter,
                                  const Stmt &stmt, int pre_outstanding_lb) {
      LoopWaitsInSimpleWrapperRelaxer relaxer(rewriter, pre_outstanding_lb);
      return relaxer(stmt);
    }

    LoopWaitsInSimpleWrapperRelaxer(const PipelineRewriter *rewriter,
                                    int pre_outstanding_lb)
        : rewriter_(rewriter), pre_outstanding_lb_(pre_outstanding_lb) {}

    Optional<Stmt> Dispatch_(const ForObj *op) final {
      For loop = GetRef<For>(op);
      Stmt relaxed = rewriter_->MaybeRelaxLoopWaits(loop, pre_outstanding_lb_);
      if (relaxed.same_as(loop)) {
        return std::nullopt;
      }
      return relaxed;
    }

    Optional<Stmt> Dispatch_(const RegionStmtObj *op) final {
      Optional<Stmt> body = Dispatch(op->body);
      if (!body.has_value()) {
        return std::nullopt;
      }
      return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                        SeqStmt(body.value()), op->result_vars, op->loc);
    }

    Optional<Stmt> Dispatch_(const SeqStmtObj *op) final {
      if (op->seq.size() != 1) {
        return std::nullopt;
      }
      Optional<Stmt> inner = Dispatch(op->seq[0]);
      if (!inner.has_value()) {
        return std::nullopt;
      }
      return SeqStmt({inner.value()}, op->loc);
    }

    Optional<Stmt> DispatchDefault_(const Object *) final {
      return std::nullopt;
    }

  private:
    const PipelineRewriter *rewriter_;
    int pre_outstanding_lb_;
  };

  Optional<Stmt> RelaxLoopWaitsInSimpleWrapper(const Stmt &stmt,
                                               int pre_outstanding_lb) const {
    return LoopWaitsInSimpleWrapperRelaxer::Rewrite(this, stmt,
                                                    pre_outstanding_lb);
  }

  class AsyncPipelineLoopWaitRelaxer : public StmtExprMutator {
  public:
    using StmtExprMutator::Mutate;
    using StmtExprMutator::Mutate_;

    explicit AsyncPipelineLoopWaitRelaxer(const PipelineRewriter *rewriter)
        : rewriter_(rewriter) {}

    static Stmt Relax(const PipelineRewriter *rewriter, const Stmt &stmt) {
      auto relaxer = make_object<AsyncPipelineLoopWaitRelaxer>(rewriter);
      return relaxer->Mutate(stmt, InplaceMode::kDisallow)
          .ValueOrUnchanged(stmt);
    }

  private:
    UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op, InplaceMode mode) final {
      Array<Stmt> visited;
      visited.reserve(op->seq.size());
      bool changed = false;
      for (const Stmt &stmt : op->seq) {
        Stmt v = Mutate(stmt, mode).ValueOrUnchanged(stmt);
        changed = changed || !v.same_as(stmt);
        visited.push_back(std::move(v));
      }

      int outstanding_lb = 0;
      for (int i = 0, n = static_cast<int>(visited.size()); i < n; ++i) {
        Stmt current = visited[i];
        Optional<Stmt> relaxed =
            rewriter_->RelaxLoopWaitsInSimpleWrapper(current, outstanding_lb);
        if (relaxed.has_value()) {
          current = relaxed.value();
          visited.Set(i, current);
          changed = true;
        }
        ClassifiedAsyncSyncStmt cls =
            rewriter_->ClassifySimpleAsyncSyncStmt(current);
        if (cls.kind == AsyncSyncStmtKind::kCommit) {
          ++outstanding_lb;
          continue;
        }
        if (cls.kind == AsyncSyncStmtKind::kWaitStatic) {
          outstanding_lb = std::min(outstanding_lb, cls.wait_n);
          continue;
        }
        if (cls.kind == AsyncSyncStmtKind::kWaitDynamic) {
          outstanding_lb = 0;
          continue;
        }
        AsyncSyncSummary summary = rewriter_->SummarizeAsyncSyncScopes(current);
        if (summary.wait == 0) {
          if (auto commits =
                  rewriter_->TryGetDeterministicNoWaitCommitGroups(current)) {
            outstanding_lb += *commits;
            continue;
          }
        }
        if (summary.wait > 0) {
          outstanding_lb = 0;
        }
      }

      if (!changed) {
        return Unchanged();
      }
      return SeqStmt(std::move(visited), op->loc);
    }

    const PipelineRewriter *rewriter_;
  };

  Array<Stmt> RelaxTrailingConsumerWaits(Array<Stmt> seq, int retain) const {
    if (retain <= 0 || seq.size() <= 1) {
      return seq;
    }
    std::vector<int> suffix_wait_indices;
    for (int i = static_cast<int>(seq.size()) - 1; i >= 0; --i) {
      if (ContainsAsyncCommitScopes(seq[i])) {
        break;
      }
      auto first_wait = TryGetFirstStaticWaitCount(seq[i]);
      if (!first_wait.has_value() || *first_wait != 0) {
        break;
      }
      suffix_wait_indices.push_back(i);
    }
    if (suffix_wait_indices.size() <= 1) {
      return seq;
    }
    for (size_t pos = 1; pos < suffix_wait_indices.size(); ++pos) {
      int idx = suffix_wait_indices[pos];
      // Tail consumers drain the final committed groups with no new commits in
      // between. Relax them progressively from the end so the suffix becomes
      // ..., wait<2>, wait<1>, wait<0> instead of rewriting every drain wait to
      // the same retain count.
      int new_wait_n = std::min(retain, static_cast<int>(pos));
      Optional<Stmt> rewritten =
          RewriteFirstStaticWaitInWrapper(seq[idx], new_wait_n);
      if (rewritten.has_value()) {
        seq.Set(idx, rewritten.value());
      }
    }
    return seq;
  }

  void PopulateWaitCounts(const std::vector<RewrittenStmtInfo> &new_stmts,
                          AnalyzerContext *ana_normalized,
                          const TensorCommitGroupMap &buffer_to_commit_group,
                          std::map<int, AsyncStateLocal> *async_states_local) {
    std::vector<int> stmt_to_commit_group(new_stmts.size(), -1);
    std::map<int, std::vector<int>> commit_group_last_stmt;
    for (const auto &[stage_id, state] : *async_states_local) {
      auto &last_stmt = commit_group_last_stmt[stage_id];
      last_stmt.assign(state.commit_groups.size(), -1);
      for (size_t group_id = 0; group_id < state.commit_groups.size();
           ++group_id) {
        for (size_t stmt_idx : state.commit_groups[group_id]) {
          ICHECK_LT(stmt_idx, new_stmts.size());
          ICHECK_EQ(stmt_to_commit_group[stmt_idx], -1);
          stmt_to_commit_group[stmt_idx] = static_cast<int>(group_id);
          last_stmt[group_id] =
              std::max(last_stmt[group_id], static_cast<int>(stmt_idx));
        }
      }
    }

    std::map<int, int> last_committed_group;
    auto record_pending_wait = [&](AsyncStateLocal *state, int commit_group_id,
                                   int insert_before, PrimExpr wait_count) {
      auto &pending_wait = state->pending_waits[commit_group_id];
      if (!pending_wait.valid()) {
        pending_wait = {insert_before, wait_count};
      } else if (analyzer_.CanProve(wait_count <
                                    pending_wait.wait_count.value())) {
        pending_wait = {pending_wait.insert_before, wait_count};
      }
    };

    for (size_t i = 0; i < new_stmts.size(); ++i) {
      if (new_stmts[i].is_async) {
        auto &local_state = (*async_states_local)[new_stmts[i].stage];
        for (const TensorRegion &write_region : new_stmts[i].writes) {
          if (auto tv = write_region->source.as<TensorVar>()) {
            local_state.seen.insert(tv.value());
          }
        }
        int commit_group_id = stmt_to_commit_group[i];
        if (commit_group_id >= 0) {
          const auto &last_stmt = commit_group_last_stmt.at(new_stmts[i].stage);
          ICHECK_LT(commit_group_id, static_cast<int>(last_stmt.size()));
          if (last_stmt[commit_group_id] == static_cast<int>(i)) {
            last_committed_group[new_stmts[i].stage] = commit_group_id;
          }
        }
        continue;
      }

      int producer_stage_idx = -1;
      for (const TensorRegion &read_region : new_stmts[i].reads) {
        auto tv_opt = read_region->source.as<TensorVar>();
        if (!tv_opt.has_value()) {
          continue;
        }
        for (const auto &kv : async_states_) {
          if (kv.first <= new_stmts[i].stage &&
              kv.second.writes(tv_opt.value())) {
            ICHECK(producer_stage_idx == -1 || producer_stage_idx == kv.first)
                << "A dependency on multiple async stages is not supported";
            producer_stage_idx = kv.first;
          }
        }
      }

      if (producer_stage_idx == -1) {
        continue;
      }

      auto &dep_local_state = (*async_states_local)[producer_stage_idx];
      int num_commit_group =
          static_cast<int>(dep_local_state.commit_groups.size());

      if (num_commit_group == 0) {
        ICHECK(!dep_local_state.producer_head.has_value());
        const auto &global_state = async_states_[producer_stage_idx];
        PrimExpr tail_start =
            analyzer_.Simplify(pipeline_loop_->end -
                               MakeConst(pipeline_loop_->end.ty(), max_stage_));
        bool is_tail_consumer =
            ana_normalized->CanProve(new_stmts[i].access_index >= tail_start);
        if (is_tail_consumer && global_state.commit_group_count > 0) {
          int latest_group_id = global_state.commit_group_count - 1;
          PrimExpr latest_producer_head = analyzer_.Simplify(
              pipeline_loop_->end - MakeOne(pipeline_loop_->end.ty()));
          std::vector<bool> need_wait_count(global_state.commit_group_count,
                                            true);
          bool handled = false;
          for (const TensorRegion &read_region : new_stmts[i].reads) {
            auto tv_opt = read_region->source.as<TensorVar>();
            if (!tv_opt.has_value() || !global_state.writes(tv_opt.value())) {
              continue;
            }
            auto it = global_state.buffer_to_commit_group.find(tv_opt.value());
            if (it == global_state.buffer_to_commit_group.end()) {
              handled = false;
              break;
            }
            int commit_group_id = it->second;
            ICHECK_GE(commit_group_id, 0);
            ICHECK_LT(commit_group_id, global_state.commit_group_count);
            if (!need_wait_count[commit_group_id]) {
              continue;
            }
            PrimExpr diff = latest_producer_head - new_stmts[i].access_index;
            PrimExpr wait_count = analyzer_.Simplify(
                diff * MakeConst(diff.ty(), global_state.commit_group_count) +
                MakeConst(diff.ty(), latest_group_id - commit_group_id));
            if (!ana_normalized->CanProve(wait_count >=
                                          MakeZero(wait_count.ty()))) {
              wait_count = MakeZero(wait_count.ty());
            }
            record_pending_wait(&dep_local_state, commit_group_id,
                                static_cast<int>(i), wait_count);
            need_wait_count[commit_group_id] = false;
            handled = true;
          }
          if (handled) {
            continue;
          }
        }

        PrimExpr wait_count = MakeZero(new_stmts[i].access_index.ty());
        Optional<PrimExpr> producer_head =
            async_states_[producer_stage_idx].producer_head;
        if (producer_head.has_value() &&
            ana_normalized->CanProve(producer_head.value() >=
                                     MakeZero(producer_head.value().ty()))) {
          wait_count = analyzer_.Simplify(producer_head.value() -
                                          new_stmts[i].access_index);
        }
        record_pending_wait(&dep_local_state, -1, static_cast<int>(i),
                            wait_count);
        continue;
      }

      ICHECK(dep_local_state.producer_head.has_value());
      int latest_group_id = -1;
      Optional<PrimExpr> latest_producer_head;
      if (auto it = last_committed_group.find(producer_stage_idx);
          it != last_committed_group.end()) {
        latest_group_id = it->second;
        latest_producer_head = dep_local_state.producer_head.value();
      } else {
        latest_group_id = num_commit_group - 1;
        PrimExpr ph = dep_local_state.producer_head.value();
        latest_producer_head = ph - MakeOne(ph.ty());
      }

      std::vector<bool> need_wait_count(num_commit_group, true);
      for (const TensorRegion &read_region : new_stmts[i].reads) {
        auto tv_opt = read_region->source.as<TensorVar>();
        if (!tv_opt.has_value() ||
            !async_states_[producer_stage_idx].writes(tv_opt.value())) {
          continue;
        }
        int commit_group_id = buffer_to_commit_group.at(tv_opt.value());
        ICHECK_GE(commit_group_id, 0);
        ICHECK_LT(commit_group_id, num_commit_group);
        if (!need_wait_count[commit_group_id]) {
          continue;
        }

        PrimExpr wait_count = MakeZero(new_stmts[i].access_index.ty());
        if (latest_producer_head.has_value() &&
            ana_normalized->CanProve(
                latest_producer_head.value() >=
                MakeZero(latest_producer_head.value().ty()))) {
          PrimExpr diff =
              latest_producer_head.value() - new_stmts[i].access_index;
          wait_count = analyzer_.Simplify(
              diff * MakeConst(diff.ty(), num_commit_group) +
              MakeConst(diff.ty(), latest_group_id - commit_group_id));
          if (!ana_normalized->CanProve(wait_count >=
                                        MakeZero(wait_count.ty()))) {
            wait_count = MakeZero(wait_count.ty());
          }
        }

        record_pending_wait(&dep_local_state, commit_group_id,
                            static_cast<int>(i), wait_count);
        need_wait_count[commit_group_id] = false;
      }
    }
  }

  std::vector<FinalStmtInfo> CompletePipelineLoopStatements(
      const std::vector<RewrittenStmtInfo> &stmts,
      const std::map<int, AsyncStateLocal> &async_states_local,
      AnalyzerContext *ana_normalized) const {
    std::vector<FinalStmtInfo> new_stmts;
    new_stmts.reserve(stmts.size());
    for (const auto &stmt : stmts) {
      new_stmts.push_back(
          {stmt.stage, stmt.access_index, stmt.predicate, stmt.stmt});
    }

    std::vector<int> commit_group_tags(new_stmts.size(), -1);
    std::unordered_map<int, int> commit_group_tag_to_stage;
    int next_commit_group_tag = 0;
    std::map<int, std::map<int, PrimExpr>> waits_before_stmt;
    auto make_wait_stmt = [](int stage_id, PrimExpr wait_count, Stmt body) {
      Map<String, Any> wait_attrs;
      wait_attrs.Set(kAsyncWaitQueueScope, IntImm::Int32(stage_id));
      wait_attrs.Set(kAsyncWaitInflightCount, std::move(wait_count));
      return RegionStmt(tl::region_op::pipeline_exec_scope(), {}, {},
                        DictAttrs(std::move(wait_attrs)), SeqStmt(body));
    };
    auto merge_wait_before_stmt = [&](int insert_before, int stage_id,
                                      PrimExpr wait_count) {
      auto &waits_at_stmt = waits_before_stmt[insert_before];
      auto it = waits_at_stmt.find(stage_id);
      if (it == waits_at_stmt.end()) {
        waits_at_stmt.emplace(stage_id, ana_normalized->Simplify(wait_count));
      } else if (ana_normalized->CanProve(wait_count < it->second)) {
        it->second = ana_normalized->Simplify(wait_count);
      }
    };

    for (const auto &[stage_id, state] : async_states_local) {
      if (!state.commit_groups.empty()) {
        for (const auto &group_stmt_indices : state.commit_groups) {
          int commit_group_tag = next_commit_group_tag++;
          commit_group_tag_to_stage.emplace(commit_group_tag, stage_id);
          for (size_t stmt_idx : group_stmt_indices) {
            ICHECK_LT(stmt_idx, new_stmts.size());
            commit_group_tags[stmt_idx] = commit_group_tag;
          }
        }
      }

      for (const auto &[commit_group_id, pending_wait] : state.pending_waits) {
        (void)commit_group_id;
        if (!pending_wait.valid()) {
          continue;
        }
        PrimExpr wait_count =
            ana_normalized->Simplify(pending_wait.wait_count.value());
        if (state.predicate.has_value() &&
            !ana_normalized->CanProve(state.predicate.value())) {
          PrimExpr predicate =
              ana_normalized->Simplify(state.predicate.value());
          if (prim::IsZero(predicate)) {
            continue;
          }
          merge_wait_before_stmt(pending_wait.insert_before, stage_id,
                                 wait_count);
          continue;
        }

        merge_wait_before_stmt(pending_wait.insert_before, stage_id,
                               wait_count);
      }
    }

    std::vector<FinalStmtInfo> result;
    for (size_t i = 0; i < new_stmts.size();) {
      if (auto it = waits_before_stmt.find(static_cast<int>(i));
          it != waits_before_stmt.end()) {
        for (const auto &[stage_id, wait_count] : it->second) {
          Stmt wait_stmt = make_wait_stmt(stage_id, wait_count, Evaluate(0));
          if (auto state_it = async_states_local.find(stage_id);
              state_it != async_states_local.end() &&
              state_it->second.predicate.has_value() &&
              !ana_normalized->CanProve(state_it->second.predicate.value())) {
            PrimExpr predicate =
                ana_normalized->Simplify(state_it->second.predicate.value());
            if (prim::IsZero(predicate)) {
              continue;
            }
            wait_stmt = If(predicate, SeqStmt(wait_stmt));
          }
          result.push_back({new_stmts[i].stage, new_stmts[i].access_index,
                            new_stmts[i].predicate, wait_stmt});
        }
      }

      if (commit_group_tags[i] == -1) {
        result.push_back(new_stmts[i]);
        ++i;
        continue;
      }

      int commit_group_tag = commit_group_tags[i];
      int stage_id = commit_group_tag_to_stage.at(commit_group_tag);
      Array<Stmt> group_stmts;
      PrimExpr access_index = new_stmts[i].access_index;
      PrimExpr predicate = new_stmts[i].predicate;
      for (; i < new_stmts.size() && commit_group_tags[i] == commit_group_tag;
           ++i) {
        group_stmts.push_back(new_stmts[i].stmt);
      }
      Map<String, Any> commit_attrs;
      commit_attrs.Set(kAsyncCommitQueueScope, IntImm::Int32(stage_id));
      Stmt commit_queue_scope = RegionStmt(
          tl::region_op::pipeline_exec_scope(), {}, {},
          DictAttrs(std::move(commit_attrs)), SeqStmt(std::move(group_stmts)));
      if (!prim::IsOne(predicate) && !ana_normalized->CanProve(predicate)) {
        PrimExpr simplified_predicate = ana_normalized->Simplify(predicate);
        if (!prim::IsZero(simplified_predicate)) {
          commit_queue_scope =
              If(simplified_predicate, SeqStmt(commit_queue_scope));
        }
      }
      result.push_back({stage_id, access_index, predicate, commit_queue_scope});
    }
    return result;
  }

  /*!
   * \brief Emit the pipeline loop in the given range [start, end).
   */
  Stmt EmitImpl(const PrimExpr &start, const PrimExpr &end, bool unroll_loop,
                bool need_bound_check) {
    PrimExpr extent = Range::GetExtentFromBeginEnd(start, end);
    std::optional<int64_t> pipeline_num_stages =
        GetPipelineNumStages(pipeline_loop_.get());
    // Written against the original loop var; the per-block Substitute below
    // specializes it into each op's logical iteration parity.
    PrimExpr mbar_phase =
        analyzer_.Simplify(floormod(pipeline_loop_->var - pipeline_loop_->begin,
                                    MakeConst(pipeline_loop_->var.ty(), 2)));
    auto make_nop = []() -> Stmt { return Evaluate(0); };

    if (unroll_loop) {
      // A runtime trip count n leaves the epilogue spanning (n + s) - n: fold
      // it, or the epilogue stays a loop and its wait counts keep the loop var,
      // which ptx_wait_group cannot take.
      PrimExpr folded_extent = analyzer_.Simplify(extent);
      if (auto extent_imm = AsConstInt(folded_extent)) {
        if (*extent_imm > 1) {
          Array<Stmt> expanded;
          expanded.reserve(static_cast<size_t>(*extent_imm));
          for (int64_t iter = 0; iter < *extent_imm; ++iter) {
            PrimExpr unit_start =
                analyzer_.Simplify(start + MakeConst(start.ty(), iter));
            PrimExpr unit_end =
                analyzer_.Simplify(start + MakeConst(start.ty(), iter + 1));
            Stmt unit_stmt =
                EmitImpl(unit_start, unit_end, false, need_bound_check);
            expanded.push_back(std::move(unit_stmt));
          }
          return expanded.size() == 1 ? expanded[0]
                                      : SeqStmt(std::move(expanded));
        }
      }
    }

    auto analyzer_scope = analyzer_.WithScope();
    bool is_unit_loop = analyzer_.CanProveEqual(extent, MakeOne(extent.ty()));
    PrimExpr new_loop_var{UnsafeInit{}};
    Optional<PrimVar> loop_iter_opt;
    if (is_unit_loop) {
      new_loop_var = start; // use constants as the loop var for unit loops
    } else {
      PrimVar loop_iter = pipeline_loop_->var.CopyWithSuffix("");
      loop_iter_opt = loop_iter;
      new_loop_var = loop_iter;
      // Bind the iteration domain [start, end) to strengthen analyzer facts.
      analyzer_.Bind(loop_iter, Range::FromMinExtent(start, extent));
      analyzer_.EnterConstraint(loop_iter >= start);
      analyzer_.EnterConstraint(loop_iter < end);
    }

    AnalyzerContext ana_normalized;
    if (!is_unit_loop) {
      ana_normalized.Bind(loop_iter_opt.value(),
                          Range::FromMinExtent(pipeline_loop_->begin, extent));
    }

    std::vector<RewrittenStmtInfo> new_stmts;
    std::map<int, AsyncStateLocal> async_states_local;
    TensorCommitGroupMap buffer_to_commit_group;

    for (const ScheduledStage &entry : ordered_stmts_) {
      const PipelineBlock &block = entry.block;
      const PipelineAnnotation &pipeline_anno = entry.anno;
      int stage = pipeline_anno.stage;
      PrimExpr inbound = IntImm::Bool(true);
      PrimExpr skewed_loop_var =
          new_loop_var - MakeConst(new_loop_var.ty(), stage);
      if (need_bound_check) {
        inbound = (pipeline_loop_->begin <= skewed_loop_var) &&
                  (skewed_loop_var < pipeline_loop_->end);
      }

      Stmt annotated_body = AnnotateTileOpMbarPhase(block.body, mbar_phase);
      Stmt new_body = PipelineBodyRewriter::Rewrite(
          annotated_body, buffer_remap_, pipeline_loop_);

      Array<TensorRegion> new_reads;
      new_reads.reserve(block.reads.size());
      for (const TensorRegion &r : block.reads) {
        new_reads.push_back(RewritePipelineBlockRegion(
            r, buffer_remap_, pipeline_loop_, max_stage_ != 1));
      }
      Array<TensorRegion> new_writes;
      new_writes.reserve(block.writes.size());
      for (const TensorRegion &w : block.writes) {
        new_writes.push_back(RewritePipelineBlockRegion(
            w, buffer_remap_, pipeline_loop_, max_stage_ != 1));
      }

      PrimExpr delta = start - pipeline_loop_->begin;
      PrimExpr normalized_access_index =
          is_unit_loop ? skewed_loop_var : skewed_loop_var + delta;
      normalized_access_index = analyzer_.Simplify(normalized_access_index);

      // Adjust the block predicate and body according to the final loop bound
      // [pipeline_loop_->begin, pipeline_loop_->begin + extent).
      if (!is_unit_loop) {
        PrimVar loop_iter = loop_iter_opt.value();
        inbound = SubstituteMap(inbound, {{loop_iter, loop_iter + delta}});
      }
      inbound = ana_normalized.Simplify(inbound);
      if (prim::IsZero(inbound)) {
        continue;
      }

      Map<Var, PrimExpr> loop_var_sub{
          {pipeline_loop_->var, normalized_access_index}};
      new_body = SubstituteStmtWithCallAttrs(new_body, loop_var_sub);
      for (size_t ri = 0; ri < new_reads.size(); ++ri) {
        new_reads.Set(ri, SubstituteTensorRegion(new_reads[ri], loop_var_sub));
      }
      for (size_t wi = 0; wi < new_writes.size(); ++wi) {
        new_writes.Set(wi,
                       SubstituteTensorRegion(new_writes[wi], loop_var_sub));
      }

      bool scheduled_bind = new_body.as<BindObj>() != nullptr;
      ReplayScalarBindings(&new_body, &new_reads, &new_writes,
                           normalized_access_index);

      Stmt rewritten_stmt{UnsafeInit{}};
      if (scheduled_bind) {
        // Replay can prepend Bind statements. Keep the whole chain in the
        // consumer's lexical scope so each iteration's value stays bound.
        Array<Stmt> bindings;
        for (const Stmt &stmt : FlattenTopLevelSeq(new_body)) {
          Bind bind = stmt.as_or_throw<Bind>();
          Expr val = bind->value;
          if (!prim::IsOne(inbound)) {
            PrimExpr pval = val.as_or_throw<PrimExpr>();
            val = if_then_else(inbound, pval, MakeZero(pval.ty()));
          }
          bindings.push_back(Bind(bind->var, std::move(val), bind->loc));
        }
        rewritten_stmt = MakePipelineBody(bindings);
      } else {
        if (prim::IsOne(inbound)) {
          rewritten_stmt = new_body;
        } else {
          rewritten_stmt =
              If(inbound, SeqStmt(new_body), std::nullopt, block.loc);
        }
      }

      bool is_async = pipeline_anno.async;
      if (is_async) {
        auto &local_state = async_states_local[stage];
        int commit_group_id = -1;
        if (pipeline_anno.async_group_id >= 0) {
          auto it = local_state.annotated_group_to_commit_group.find(
              pipeline_anno.async_group_id);
          if (it == local_state.annotated_group_to_commit_group.end()) {
            commit_group_id =
                static_cast<int>(local_state.commit_groups.size());
            local_state.commit_groups.push_back({new_stmts.size()});
            local_state.annotated_group_to_commit_group.emplace(
                pipeline_anno.async_group_id, commit_group_id);
          } else {
            commit_group_id = it->second;
            local_state.commit_groups[commit_group_id].push_back(
                new_stmts.size());
          }
        } else if (local_state.commit_groups.empty() || local_state.consumed) {
          commit_group_id = static_cast<int>(local_state.commit_groups.size());
          local_state.commit_groups.push_back({new_stmts.size()});
        } else {
          commit_group_id =
              static_cast<int>(local_state.commit_groups.size()) - 1;
          local_state.commit_groups.back().push_back(new_stmts.size());
        }

        for (const TensorRegion &write_region : new_writes) {
          auto tv_opt = write_region->source.as<TensorVar>();
          if (!tv_opt.has_value()) {
            continue;
          }
          auto &global_state = async_states_[stage];
          global_state.dst_buffers.insert(tv_opt.value());
          global_state.buffer_to_commit_group[tv_opt.value()] = commit_group_id;
          global_state.commit_group_count =
              std::max(global_state.commit_group_count,
                       static_cast<int>(local_state.commit_groups.size()));
          buffer_to_commit_group[tv_opt.value()] = commit_group_id;
        }
        async_states_[stage].producer_head = normalized_access_index;
        local_state.producer_head = normalized_access_index;
        if (!local_state.predicate.has_value() ||
            ana_normalized.CanProve(local_state.predicate.value())) {
          local_state.predicate = inbound;
        } else {
          local_state.predicate =
              ana_normalized.Simplify(local_state.predicate.value() && inbound);
        }
        rewritten_stmt = AnnotateSimtProducer(rewritten_stmt, target_);
      }
      new_stmts.push_back({stage, inbound, std::move(new_reads),
                           std::move(new_writes), normalized_access_index,
                           is_async, rewritten_stmt});

      for (const TensorRegion &read_region : new_stmts.back().reads) {
        auto tv_opt = read_region->source.as<TensorVar>();
        if (!tv_opt.has_value()) {
          continue;
        }
        for (const auto &kv : async_states_) {
          if (kv.first <= stage && kv.second.writes(tv_opt.value())) {
            async_states_local[kv.first].consumed = true;
          }
        }
      }
    }

    PopulateWaitCounts(new_stmts, &ana_normalized, buffer_to_commit_group,
                       &async_states_local);
    std::vector<FinalStmtInfo> final_stmts = CompletePipelineLoopStatements(
        new_stmts, async_states_local, &ana_normalized);

    Array<Stmt> stmts;
    stmts.reserve(final_stmts.size());
    for (const auto &stmt_info : final_stmts) {
      for (const Stmt &flat_s : FlattenTopLevelSeq(stmt_info.stmt)) {
        stmts.push_back(flat_s);
      }
    }

    if (stmts.empty()) {
      return make_nop();
    }

    Stmt result{UnsafeInit{}};
    if (!is_unit_loop) {
      Map<String, Any> preserved_annotations;
      for (const auto &kv : pipeline_loop_->annotations) {
        const String &key = kv.first;
        if (key != kSoftwarePipelineStage && key != kSoftwarePipelineOrder &&
            key != kSoftwarePipelineAsyncStages &&
            key != kPipelineAsyncProducers &&
            key != kPipelineAsyncProducerGroups && key != kPipelineTmaCopies &&
            key != kPipelineReplayableScalarBinds && key != "num_stages") {
          preserved_annotations.Set(key, kv.second);
        }
      }
      if (pipeline_num_stages.has_value() &&
          !preserved_annotations.count("tl_pipelined_num_stages")) {
        preserved_annotations.Set("tl_pipelined_num_stages",
                                  IntImm::Int32(*pipeline_num_stages));
      }
      PrimExpr new_end = analyzer_.Simplify(pipeline_loop_->begin + extent);
      PrimVar loop_iter = loop_iter_opt.value();
      result = For(loop_iter, pipeline_loop_->begin, std::move(new_end),
                   MakeOne(loop_iter.ty()),
                   unroll_loop ? ForKind::kUnrolled : pipeline_loop_->kind,
                   SeqStmt(std::move(stmts)), std::move(preserved_annotations),
                   pipeline_loop_->loc);
    } else {
      result = stmts.size() == 1 ? stmts[0] : SeqStmt(std::move(stmts));
    }

    // Renew all locally-defined Vars inside this emitted pipeline unit so
    // duplicated prologue/body/epilogue copies obey strict SSA.
    return RenewStmtDefs(result);
  }

  AnalyzerContext analyzer_;
  Array<TensorVar> pipeline_allocs_;
  Array<TensorVar> local_allocs_;
  Map<TensorVar, Bind> local_alloc_binds_;
  Array<Stmt> local_decl_stmts_;
  For pipeline_loop_;
  std::vector<PipelineBlock> scheduled_order_;
  std::vector<PipelineAnnotation> pipeline_info_;
  std::vector<PipelineBlock> scalar_binding_blocks_;
  int max_stage_ = -1;
  Map<TensorVar, TensorVar> buffer_remap_;
  Optional<Target> target_;
  Map<Var, sym::IntSet> thread_domains_;
  std::vector<ScheduledStage> ordered_stmts_;
  std::vector<ScalarBinding> scalar_bindings_;
  ScalarBindingMap scalar_binding_map_;
  std::map<int, AsyncStateGlobal> async_states_;
};

PipelineRewriteResult
RewritePipeline(const Array<TensorVar> &pipeline_allocs,
                const Array<TensorVar> &local_allocs,
                const Map<TensorVar, Bind> &local_alloc_binds,
                const Array<Stmt> &local_decl_stmts, const For &pipeline_loop,
                const std::vector<PipelineBlock> &scheduled_order,
                const std::vector<PipelineAnnotation> &pipeline_info,
                const std::vector<PipelineBlock> &scalar_binding_blocks,
                Optional<Target> target, Map<Var, sym::IntSet> thread_domains) {
  PipelineRewriter rewriter(pipeline_allocs, local_allocs, local_alloc_binds,
                            local_decl_stmts, pipeline_loop, scheduled_order,
                            pipeline_info, scalar_binding_blocks,
                            std::move(target), std::move(thread_domains));
  PipelineRewriteResult result;
  result.pipeline = rewriter.BuildPipeline();
  result.buffer_remap = rewriter.GetBufferRemap();
  return result;
}

// ---------------------------------------------------------------------------
// PipelineBufferReconciler - reconcile unexpanded & multi-loop views
// ---------------------------------------------------------------------------

/*!
 * \brief Reconcile pipeline tensor views with their final allocation.
 * Preserve loop-local version indices and use slot zero for unexpanded
 * accesses. Update tensor regions and annotated layouts/barriers to match the
 * allocation.
 */
class PipelineBufferReconciler : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit PipelineBufferReconciler(
      const Map<TensorVar, TensorVar> &replacements)
      : replacements_(replacements) {
    for (const auto &[old_buffer, new_buffer] : replacements_) {
      remapped_allocs_.emplace_back(old_buffer, new_buffer);
    }
  }

  static Stmt Reconcile(const Stmt &stmt,
                        const Map<TensorVar, TensorVar> &replacements) {
    if (replacements.empty()) {
      return stmt;
    }
    auto reconciler = make_object<PipelineBufferReconciler>(replacements);
    return reconciler->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode mode) final {
    TensorLoad node = StmtExprMutator::Mutate_(op, mode)
                          .ValueOrUnchanged(GetRef<PrimExpr>(op))
                          .as_or_throw<TensorLoad>();
    if (auto tv_opt = node->source.as<TensorVar>()) {
      if (auto new_buf = replacements_.Get(tv_opt.value())) {
        const TensorVar &dst = new_buf.value();
        Array<PrimExpr> new_indices = node->indices;
        if (new_indices.size() < dst.shape().size()) {
          ICHECK_EQ(new_indices.size() + 1, dst.shape().size());
          new_indices.insert(new_indices.begin(), IntImm::Int32(0));
        }
        return TensorLoad(dst, std::move(new_indices), node->loc);
      }
    }
    return node.same_as(GetRef<PrimExpr>(op))
               ? UnchangedOr<PrimExpr>(Unchanged())
               : UnchangedOr<PrimExpr>(node);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op, InplaceMode mode) final {
    TensorStore node = StmtExprMutator::Mutate_(op, mode)
                           .ValueOrUnchanged(GetRef<Stmt>(op))
                           .as_or_throw<TensorStore>();
    if (auto tv_opt = node->dest.as<TensorVar>()) {
      if (auto new_buf = replacements_.Get(tv_opt.value())) {
        const TensorVar &dst = new_buf.value();
        Array<PrimExpr> new_indices = node->indices;
        if (new_indices.size() < dst.shape().size()) {
          ICHECK_EQ(new_indices.size() + 1, dst.shape().size());
          new_indices.insert(new_indices.begin(), IntImm::Int32(0));
        }
        return TensorStore(dst, std::move(new_indices), node->value, node->loc);
      }
    }
    return node.same_as(GetRef<Stmt>(op)) ? UnchangedOr<Stmt>(Unchanged())
                                          : UnchangedOr<Stmt>(node);
  }

  UnchangedOr<Expr> Mutate_(const TensorRegionObj *op, InplaceMode mode) final {
    TensorRegion node = StmtExprMutator::Mutate_(op, mode)
                            .ValueOrUnchanged(GetRef<Expr>(op))
                            .as_or_throw<TensorRegion>();
    if (auto tv_opt = node->source.as<TensorVar>()) {
      if (auto new_buf = replacements_.Get(tv_opt.value())) {
        const TensorVar &dst = new_buf.value();
        Array<Range> bounds = node->region;
        if (bounds.size() < dst.shape().size()) {
          ICHECK_EQ(bounds.size() + 1, dst.shape().size());
          bounds.insert(bounds.begin(), Range::FromMinExtent(IntImm::Int32(0),
                                                             IntImm::Int32(1)));
        }
        return TensorRegion(dst, std::move(bounds), node->ty, node->loc);
      }
    }
    return node.same_as(GetRef<Expr>(op)) ? UnchangedOr<Expr>(Unchanged())
                                          : UnchangedOr<Expr>(node);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    if (op->op.same_as(tirx::tensor_data_ptr_op()) && !op->args.empty()) {
      if (auto tv_opt = op->args[0].as<TensorVar>()) {
        if (auto new_buf = replacements_.Get(tv_opt.value())) {
          return new_buf.value().data();
        }
      }
    }

    if ((op->op.same_as(tirx::masked_load_op()) && op->args.size() >= 3) ||
        (op->op.same_as(tirx::masked_store_op()) && op->args.size() >= 4)) {
      if (auto tv_opt = op->args[0].as<TensorVar>()) {
        if (auto new_buf = replacements_.Get(tv_opt.value())) {
          const TensorVar &dst = new_buf.value();
          bool is_store = op->op.same_as(tirx::masked_store_op());
          size_t idx_start = is_store ? 2 : 1;
          size_t num_idx = op->args.size() - idx_start - 1;
          Array<Expr> new_args;
          new_args.reserve(op->args.size() + 1);
          new_args.push_back(dst);
          if (is_store) {
            new_args.push_back(
                Mutate(op->args[1], mode).ValueOrUnchanged(op->args[1]));
          }
          if (num_idx < dst.shape().size()) {
            ICHECK_EQ(num_idx + 1, dst.shape().size());
            new_args.push_back(IntImm::Int32(0));
          }
          for (size_t i = idx_start; i < op->args.size(); ++i) {
            new_args.push_back(
                Mutate(op->args[i], mode).ValueOrUnchanged(op->args[i]));
          }
          return Call(op->ty, op->op, std::move(new_args), op->attrs,
                      op->ty_args, op->loc);
        }
      }
    }

    Call call = StmtExprMutator::Mutate_(op, mode)
                    .ValueOrUnchanged(GetRef<Expr>(op))
                    .as_or_throw<Call>();

    // Reconcile barrier/tensor refs inside Call DictAttrs (idempotent).
    if (call->attrs.has_value()) {
      Map<String, Any> annos = GetCallAnnotations(call.get());
      bool anno_changed = false;
      Map<String, Any> new_annos = annos;
      for (const auto &[k, v] : annos) {
        if (const auto *load = v.as<TensorLoadObj>()) {
          if (auto tv_opt = load->source.as<TensorVar>()) {
            if (auto new_buf = replacements_.Get(tv_opt.value())) {
              const TensorVar &dst = new_buf.value();
              Array<PrimExpr> new_indices = load->indices;
              if (new_indices.size() < dst.shape().size()) {
                ICHECK_EQ(new_indices.size() + 1, dst.shape().size());
                new_indices.insert(new_indices.begin(), IntImm::Int32(0));
              }
              new_annos.Set(k,
                            TensorLoad(dst, std::move(new_indices), load->loc));
              anno_changed = true;
            }
          }
        } else if (auto tv_opt = v.as<TensorVar>()) {
          if (auto new_buf = replacements_.Get(tv_opt.value())) {
            new_annos.Set(k, new_buf.value());
            anno_changed = true;
          }
        }
      }
      if (anno_changed) {
        call = Call(call->ty, call->op, call->args, MakeCallAttrs(new_annos),
                    call->ty_args, call->loc);
      }
    }

    if (call->op.same_as(tl::region()) && call->args.size() >= 2) {
      if (const auto *load = call->args[0].as<TensorLoadObj>()) {
        size_t num_extents = call->args.size() - 2;
        if (load->indices.size() == num_extents + 1) {
          Array<Expr> args = call->args;
          args.insert(args.begin() + 2, IntImm::Int32(1));
          return Call(call->ty, call->op, std::move(args), call->attrs,
                      call->ty_args, call->loc);
        }
      }
    }
    return call.same_as(GetRef<Expr>(op)) ? UnchangedOr<Expr>(Unchanged())
                                          : UnchangedOr<Expr>(call);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        if (auto tv_opt = op->var.as<TensorVar>()) {
          if (auto new_buf = replacements_.Get(tv_opt.value())) {
            return MakeRemappedAllocStmt(new_buf.value(), GetRef<Bind>(op));
          }
        }
        return Unchanged();
      }
      if (call->op.same_as(tirx::decl_tensor_op())) {
        Expr new_val = Mutate(op->value, mode).ValueOrUnchanged(op->value);
        if (auto tv_opt = op->var.as<TensorVar>()) {
          if (auto new_buf = replacements_.Get(tv_opt.value())) {
            const auto *nc = new_val.as<CallObj>();
            ICHECK(nc != nullptr);
            TensorType new_ty = new_buf.value().ty();
            Call updated_call(new_ty, tirx::decl_tensor_op(), nc->args,
                              nc->attrs, {new_ty}, nc->loc);
            return Bind(new_buf.value(), std::move(updated_call), op->loc);
          }
        }
        if (new_val.same_as(op->value)) {
          return Unchanged();
        }
        return Bind(op->var, std::move(new_val), op->loc);
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    RegionStmt region = StmtExprMutator::Mutate_(op, mode)
                            .ValueOrUnchanged(GetRef<Stmt>(op))
                            .as_or_throw<RegionStmt>();
    Map<String, Any> attrs_dict = region->attrs->dict;
    if (UpdateAllRegionAttrsForRemappedAllocs(remapped_allocs_, &attrs_dict)) {
      return RegionStmt(region->op, region->args, region->body_params,
                        DictAttrs(std::move(attrs_dict)), region->body,
                        region->result_vars, region->loc);
    }
    return region.same_as(GetRef<Stmt>(op)) ? UnchangedOr<Stmt>(Unchanged())
                                            : UnchangedOr<Stmt>(region);
  }

  const Map<TensorVar, TensorVar> &replacements_;
  std::vector<std::pair<TensorVar, TensorVar>> remapped_allocs_;
};

Stmt ReconcilePipelineBuffers(const Stmt &stmt,
                              const Map<TensorVar, TensorVar> &replacements) {
  return PipelineBufferReconciler::Reconcile(stmt, replacements);
}

// ---------------------------------------------------------------------------
// PipelineInjector - top-level Function mutator
// ---------------------------------------------------------------------------

class PipelineInjector : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Inject(tirx::Function func, bool *out_modified) {
    auto global_symbol = func->GetAttr(tvm::attr::kGlobalSymbol);
    auto target = func->GetAttr(tvm::attr::kTarget);
    auto injector = make_object<PipelineInjector>(global_symbol, target);
    injector->thread_domains_ = CollectPipelineThreadDomains(func->body);

    auto body_res = injector->Mutate(func->body, InplaceMode::kDisallow);
    bool modified = injector->any_pipeline_injected_ ||
                    !body_res.UnchangedOrSameAs(func->body);
    if (!body_res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }

    // Update function-level dtype tags if any remapped TensorVar appeared
    // there.
    if (!injector->all_remapped_allocs_.empty()) {
      Map<String, Any> func_attrs = func->attrs->dict;
      if (UpdateVarMapAnnotationForRemappedAllocs<String>(
              kDtypeTagsAttr, injector->all_remapped_allocs_, &func_attrs)) {
        func.CopyOnWrite()->attrs = DictAttrs(std::move(func_attrs));
        modified = true;
      }
    }

    if (out_modified != nullptr) {
      *out_modified = modified;
    }
    return func;
  }

  PipelineInjector(Optional<String> global_symbol, Optional<Target> target)
      : target_(std::move(target)), global_symbol_(std::move(global_symbol)) {}

private:
  /*!
   * \brief Check the pipeline satisfies:
   * 1. No conflicting order: The order of each statement must be unique.
   * 2. Reordering of statements doesn't break buffer access dependencies.
   *    For a dependency from A to B:
   *      stage(A) < stage(B), OR (stage(A) == stage(B) && order(A) < order(B)).
   */
  void
  ValidatePipelineBody(const std::vector<PipelineAnnotation> &pipeline_info,
                       const std::vector<PipelineBlock> &original_order) {
    std::unordered_set<int> used_orders;
    for (size_t i = 0; i < original_order.size(); ++i) {
      const PipelineBlock &block = original_order[i];
      int order = pipeline_info[i].order;
      ICHECK(!used_orders.count(order))
          << "ValueError: Two statements in the software pipeline cannot have "
             "the same order"
          << SpanHintSuffix({block.body->loc, block.loc});
      used_orders.insert(order);
    }

    BlockDependencyGraph dep_src2dst;
    BuildDependencyGraph(original_order, &dep_src2dst, nullptr,
                         thread_domains_);

    for (const auto &[src_idx, dst_indices] : dep_src2dst) {
      const PipelineBlock &src = original_order[src_idx];
      const PipelineAnnotation &src_info = pipeline_info[src_idx];
      for (size_t dst_idx : dst_indices) {
        const PipelineBlock &dst = original_order[dst_idx];
        const PipelineAnnotation &dst_info = pipeline_info[dst_idx];
        ICHECK_LE(src_info.stage, dst_info.stage)
            << "ValueError: statement " << dst.body << " in stage "
            << dst_info.stage << " cannot depend on statement " << src.body
            << " in a later stage " << src_info.stage
            << SpanHintSuffix({dst.body->loc, src.body->loc});
        if (src_info.stage == dst_info.stage) {
          ICHECK_LT(src_info.order, dst_info.order)
              << "ValueError: two statements with buffer "
                 "access dependency in the same stage of the "
                 "software pipeline cannot be reordered"
              << SpanHintSuffix({dst.body->loc, src.body->loc});
        }
      }
    }
  }

  void ValidateScheduledBindDependencies(
      const std::vector<PipelineAnnotation> &pipeline_info,
      const std::vector<PipelineBlock> &scheduled_order) {
    std::unordered_map<Var, size_t, ObjectPtrHash, ObjectPtrEqual>
        bind_producers;
    for (size_t i = 0; i < scheduled_order.size(); ++i) {
      if (const auto *bind = scheduled_order[i].body.as<BindObj>()) {
        bind_producers.emplace(bind->var, i);
      }
    }
    if (bind_producers.empty()) {
      return;
    }

    for (size_t i = 0; i < scheduled_order.size(); ++i) {
      const PipelineBlock &consumer = scheduled_order[i];
      Array<Var> undefined_vars = UndefinedVars(consumer.body, Array<Var>{});
      for (const Var &var : undefined_vars) {
        auto it = bind_producers.find(var);
        if (it == bind_producers.end() || it->second == i) {
          continue;
        }

        const PipelineAnnotation &producer_info = pipeline_info[it->second];
        const PipelineAnnotation &consumer_info = pipeline_info[i];
        ICHECK_EQ(producer_info.stage, consumer_info.stage)
            << "ValueError: scheduled scalar Bind '" << var
            << "' is used from a different pipeline stage. Scalar Bind "
               "statements that cannot be replayed must be scheduled in the "
               "same stage as their consumers."
            << SpanHintSuffix(consumer.body->loc);
        ICHECK_LT(producer_info.order, consumer_info.order)
            << "ValueError: scheduled scalar Bind '" << var
            << "' must be ordered before every consumer in the same pipeline "
               "stage."
            << SpanHintSuffix(consumer.body->loc);
      }
    }
  }

  bool HasOverlappableStages(
      const std::vector<PipelineAnnotation> &pipeline_info) const {
    std::optional<int> first_stage;
    for (const auto &anno : pipeline_info) {
      if (!first_stage.has_value()) {
        first_stage = anno.stage;
      } else if (anno.stage != first_stage.value()) {
        return true;
      }
    }
    return false;
  }

  std::vector<PipelineBlock>
  BuildPipelineSchedule(const Array<Stmt> &stmts) const {
    std::vector<PipelineBlock> schedule;
    schedule.reserve(stmts.size());
    for (const Stmt &stmt : stmts) {
      schedule.push_back(MakePipelineBlock(stmt));
    }
    return schedule;
  }

  Array<Stmt> StripPipelineDeclarationStmts(
      const Array<Stmt> &pipeline_body, Array<TensorVar> *block_local_allocs,
      Array<TensorVar> *flat_local_allocs,
      Map<TensorVar, Bind> *local_alloc_binds, Array<Stmt> *local_decl_stmts) {
    ICHECK(block_local_allocs != nullptr);
    ICHECK(flat_local_allocs != nullptr);
    ICHECK(local_alloc_binds != nullptr);
    ICHECK(local_decl_stmts != nullptr);
    Array<Stmt> stage_stmts;
    bool filtered = false;
    for (const Stmt &child : pipeline_body) {
      if (IsPipelineDeclarationStmt(child)) {
        const auto *bind = child.as<BindObj>();
        ICHECK(bind != nullptr);
        const auto *call = bind->value.as<CallObj>();
        ICHECK(call != nullptr);
        if (call->op.same_as(tirx::alloc_tensor_op())) {
          TensorVar buffer = bind->var.as_or_throw<TensorVar>();
          allocated_buffers_.insert(buffer);
          block_local_allocs->push_back(buffer);
          flat_local_allocs->push_back(buffer);
          local_alloc_binds->Set(buffer, GetRef<Bind>(bind));
        } else {
          ICHECK(call->op.same_as(tirx::decl_tensor_op()));
          local_decl_stmts->push_back(child);
        }
        filtered = true;
        continue;
      }
      stage_stmts.push_back(child);
    }
    if (!filtered) {
      return pipeline_body;
    }
    ICHECK(!stage_stmts.empty())
        << "ValueError: The body of the software pipeline has no stages "
           "after removing buffer declarations";
    return stage_stmts;
  }

  Map<String, Any>
  StripPipelineAnnotations(const Map<String, Any> &annotations) const {
    Map<String, Any> preserved_annotations;
    for (const auto &kv : annotations) {
      const String &key = kv.first;
      if (key != kSoftwarePipelineStage && key != kSoftwarePipelineOrder &&
          key != kSoftwarePipelineAsyncStages &&
          key != kPipelineAsyncProducers &&
          key != kPipelineAsyncProducerGroups && key != kPipelineTmaCopies &&
          key != kPipelineReplayableScalarBinds && key != "num_stages" &&
          key != "tl_pipelined_num_stages") {
        preserved_annotations.Set(key, kv.second);
      }
    }
    return preserved_annotations;
  }

  void RecordPendingRemap(const TensorVar &old_buffer,
                          const TensorVar &expanded) {
    Array<TensorVar> expansions =
        buffer_expansions_.Get(old_buffer).value_or(Array<TensorVar>{});
    expansions.push_back(expanded);
    buffer_expansions_.Set(old_buffer, std::move(expansions));

    TensorVar allocation =
        pending_buffer_remap_.Get(old_buffer).value_or(expanded);
    auto exp_dim0 = expanded.shape().empty() ? std::nullopt
                                             : AsConstInt(expanded.shape()[0]);
    auto alloc_dim0 = allocation.shape().empty()
                          ? std::nullopt
                          : AsConstInt(allocation.shape()[0]);
    if (exp_dim0.has_value() && alloc_dim0.has_value() &&
        *exp_dim0 > *alloc_dim0) {
      allocation = expanded;
    }
    pending_buffer_remap_.Set(old_buffer, std::move(allocation));
  }

  void CollectBufferReplacements(const TensorVar &buffer,
                                 const TensorVar &allocation,
                                 Map<TensorVar, TensorVar> *replacements) {
    // Include the original buffer for single-version and non-pipelined uses.
    replacements->Set(buffer, allocation);
    if (auto expansions = buffer_expansions_.Get(buffer)) {
      for (const TensorVar &expanded : expansions.value()) {
        if (!expanded.same_as(allocation)) {
          replacements->Set(expanded, allocation);
        }
      }
      buffer_expansions_.erase(buffer);
    }
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op, InplaceMode mode) final {
    struct ScopedAllocation {
      TensorVar buffer{UnsafeInit{}};
      bool existed{false};
      Bind orig_bind{UnsafeInit{}};
    };

    Array<Stmt> seq;
    seq.reserve(op->seq.size());
    bool changed = false;
    std::vector<ScopedAllocation> old_allocated;
    std::vector<std::pair<size_t, size_t>> flat_alloc_indices;
    Map<TensorVar, TensorVar> replacements;

    auto register_alloc = [&](const Bind &bind) -> size_t {
      TensorVar buffer = bind->var.as_or_throw<TensorVar>();
      old_allocated.push_back(
          {buffer, allocated_buffers_.count(buffer) > 0, bind});
      allocated_buffers_.insert(buffer);
      return old_allocated.size() - 1;
    };

    auto apply_pending_flat_alloc_remaps = [&]() {
      for (auto &[stmt_index, alloc_state_index] : flat_alloc_indices) {
        TensorVar old_buffer = old_allocated[alloc_state_index].buffer;
        if (auto remapped = pending_buffer_remap_.Get(old_buffer)) {
          TensorVar new_buffer = remapped.value();
          CollectBufferReplacements(old_buffer, new_buffer, &replacements);
          seq.Set(stmt_index,
                  MakeRemappedAllocStmt(
                      new_buffer, old_allocated[alloc_state_index].orig_bind));
          if (!old_allocated[alloc_state_index].existed) {
            allocated_buffers_.erase(old_buffer);
            allocated_buffers_.insert(new_buffer);
          }
          all_remapped_allocs_.emplace_back(old_buffer, new_buffer);
          old_allocated[alloc_state_index].buffer = new_buffer;
          pending_buffer_remap_.erase(old_buffer);
          changed = true;
        }
      }
    };

    for (const Stmt &child : op->seq) {
      Stmt new_child = Mutate(child, mode).ValueOrUnchanged(child);
      changed = changed || !new_child.same_as(child);
      seq.push_back(new_child);

      if (const auto *bind = new_child.as<BindObj>()) {
        if (const auto *call = bind->value.as<CallObj>()) {
          if (call->op.same_as(tirx::alloc_tensor_op())) {
            size_t alloc_state_index = register_alloc(GetRef<Bind>(bind));
            flat_alloc_indices.emplace_back(seq.size() - 1, alloc_state_index);
          }
        }
      }
    }

    // Keep the original buffer registered while visiting sibling loops. Each
    // loop computes its own version requirement; resize the allocation only
    // after all uses in this scope have been visited.
    apply_pending_flat_alloc_remaps();

    for (auto it = old_allocated.rbegin(); it != old_allocated.rend(); ++it) {
      if (!it->existed) {
        allocated_buffers_.erase(it->buffer);
      }
    }

    if (!changed) {
      return Unchanged();
    }
    Stmt result = SeqStmt(std::move(seq), op->loc);
    if (!replacements.empty()) {
      result = PipelineBufferReconciler::Reconcile(result, replacements);
    }
    return result;
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    size_t remap_mark = all_remapped_allocs_.size();
    RegionStmt region = StmtExprMutator::Mutate_(op, mode)
                            .ValueOrUnchanged(GetRef<Stmt>(op))
                            .as_or_throw<RegionStmt>();
    if (all_remapped_allocs_.size() > remap_mark) {
      std::vector<std::pair<TensorVar, TensorVar>> scope_remaps(
          all_remapped_allocs_.begin() + static_cast<ptrdiff_t>(remap_mark),
          all_remapped_allocs_.end());
      Map<String, Any> attrs_dict = region->attrs->dict;
      if (UpdateAllRegionAttrsForRemappedAllocs(scope_remaps, &attrs_dict)) {
        return RegionStmt(region->op, region->args, region->body_params,
                          DictAttrs(std::move(attrs_dict)), region->body,
                          region->result_vars, region->loc);
      }
    }
    return region.same_as(GetRef<Stmt>(op)) ? UnchangedOr<Stmt>(Unchanged())
                                            : UnchangedOr<Stmt>(region);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode mode) final {
    // Step 1: Recursively rewrite children first.
    For for_node = StmtExprMutator::Mutate_(op, mode)
                       .ValueOrUnchanged(GetRef<Stmt>(op))
                       .as_or_throw<For>();
    if (!HasPipelineAnnotation(op)) {
      return for_node.same_as(GetRef<Stmt>(op)) ? UnchangedOr<Stmt>(Unchanged())
                                                : UnchangedOr<Stmt>(for_node);
    }

    // Step 2: Find the body and local tensor declarations of the pipeline.
    Array<TensorVar> pipeline_allocs;
    Array<TensorVar> block_local_allocs;
    Array<TensorVar> flat_local_allocs;
    Map<TensorVar, Bind> local_alloc_binds;
    Array<Stmt> local_decl_stmts;

    Array<Stmt> pipeline_body_stmts = NormalizePipelineBody(for_node->body);

    // PipelinePlanning emits stage/order annotations only for executable
    // pipeline statements. Flat TIRx keeps loop-local alloc_tensor/decl_tensor
    // as standalone Bind statements in the loop body, so strip them from the
    // stage stream before consuming annotations.
    pipeline_body_stmts = StripPipelineDeclarationStmts(
        pipeline_body_stmts, &block_local_allocs, &flat_local_allocs,
        &local_alloc_binds, &local_decl_stmts);

    std::vector<PipelineBlock> original_order =
        BuildPipelineSchedule(pipeline_body_stmts);

    // Collect all allocated buffers that are actually used in the pipeline body
    // (including outer-allocated buffers such as shared memory tiles).
    pipeline_allocs = CollectUsedPipelineBuffers(
        MakePipelineBody(pipeline_body_stmts), allocated_buffers_);

    std::optional<std::vector<int64_t>> replayable_bind_mask;
    if (auto replayable_bind_anno =
            op->annotations.Get(kPipelineReplayableScalarBinds)) {
      std::vector<int64_t> mask = ExtractIntArray(replayable_bind_anno.value());
      if (mask.size() == original_order.size()) {
        bool valid_mask = true;
        for (size_t i = 0; i < original_order.size(); ++i) {
          if (mask[i] != 0 && original_order[i].body.as<BindObj>() == nullptr) {
            valid_mask = false;
            break;
          }
        }
        if (valid_mask) {
          replayable_bind_mask = std::move(mask);
        }
      }
    }

    BufferSet pipeline_write_buffers =
        CollectPipelineWriteBuffers(original_order);
    std::vector<PipelineBlock> scalar_binding_blocks;
    std::vector<PipelineBlock> scheduled_order;
    std::vector<char> is_replayable_bind;
    is_replayable_bind.reserve(original_order.size());
    for (size_t i = 0; i < original_order.size(); ++i) {
      const PipelineBlock &block = original_order[i];
      const bool semantically_replayable =
          IsReplayableScalarBindBlock(block, pipeline_write_buffers);
      bool replayable = semantically_replayable;
      if (replayable_bind_mask.has_value()) {
        replayable = (*replayable_bind_mask)[i] != 0;
        if (replayable && !semantically_replayable) {
          const auto *bind = block.body.as<BindObj>();
          ICHECK(bind != nullptr);
          LOG(FATAL) << "Function " << global_symbol_.value_or("")
                     << " marks scalar Bind '" << bind->var
                     << "' as replayable via " << kPipelineReplayableScalarBinds
                     << ", but the Bind has an unsupported type, has side "
                        "effects, or reads a buffer written by the pipeline "
                        "and cannot be replayed safely";
        }
      }
      is_replayable_bind.push_back(replayable ? 1 : 0);
      if (replayable) {
        scalar_binding_blocks.push_back(block);
      } else {
        scheduled_order.push_back(block);
      }
    }
    ICHECK(!scheduled_order.empty())
        << "ValueError: The body of the software pipeline has no schedulable "
           "statements after removing replayable scalar Bind statements";

    std::vector<int64_t> pipeline_stages =
        ExtractIntArray(op->annotations.at(kSoftwarePipelineStage));
    std::vector<int64_t> pipeline_orders =
        ExtractIntArray(op->annotations.at(kSoftwarePipelineOrder));
    ICHECK_EQ(pipeline_stages.size(), pipeline_orders.size())
        << "Function " << global_symbol_.value_or("")
        << " has software_pipeline_stage and software_pipeline_order "
           "annotations with different sizes ("
        << pipeline_stages.size() << " vs " << pipeline_orders.size() << ")";

    bool annotations_include_replayable_binds = false;
    if (pipeline_stages.size() == scheduled_order.size()) {
      annotations_include_replayable_binds = false;
    } else if (pipeline_stages.size() == original_order.size()) {
      annotations_include_replayable_binds = true;
    } else {
      LOG(FATAL) << "Function " << global_symbol_.value_or("") << " has "
                 << scheduled_order.size() << " schedulable statements and "
                 << original_order.size()
                 << " original statements, but software_pipeline_stage has "
                 << pipeline_stages.size() << " entries";
    }

    std::vector<size_t> scheduled_annotation_indices;
    scheduled_annotation_indices.reserve(scheduled_order.size());
    if (annotations_include_replayable_binds) {
      size_t scheduled_index = 0;
      for (size_t i = 0; i < original_order.size(); ++i) {
        if (is_replayable_bind[i]) {
          continue;
        }
        ICHECK_LT(scheduled_index, scheduled_order.size());
        scheduled_annotation_indices.push_back(i);
        ++scheduled_index;
      }
    } else {
      for (size_t i = 0; i < scheduled_order.size(); ++i) {
        scheduled_annotation_indices.push_back(i);
      }
    }

    size_t expected_annotation_size = annotations_include_replayable_binds
                                          ? original_order.size()
                                          : scheduled_order.size();

    std::unordered_set<int> pipeline_async_stages;
    if (auto async_annot = op->annotations.Get(kSoftwarePipelineAsyncStages)) {
      for (int64_t stage : ExtractIntArray(async_annot.value())) {
        pipeline_async_stages.insert(static_cast<int>(stage));
      }
    }
    std::optional<std::vector<int64_t>> pipeline_async_producers;
    if (auto async_producers_anno =
            op->annotations.Get(kPipelineAsyncProducers)) {
      auto async_flags = ExtractIntArray(async_producers_anno.value());
      ICHECK_EQ(async_flags.size(), expected_annotation_size)
          << "Function " << global_symbol_.value_or("")
          << " has async producer annotation size " << async_flags.size()
          << ", expected " << expected_annotation_size;
      pipeline_async_producers = std::move(async_flags);
    }
    std::optional<std::vector<int64_t>> pipeline_async_producer_groups;
    if (auto async_groups_anno =
            op->annotations.Get(kPipelineAsyncProducerGroups)) {
      auto async_group_ids = ExtractIntArray(async_groups_anno.value());
      ICHECK_EQ(async_group_ids.size(), expected_annotation_size)
          << "Function " << global_symbol_.value_or("")
          << " has async producer group annotation size "
          << async_group_ids.size() << ", expected "
          << expected_annotation_size;
      pipeline_async_producer_groups = std::move(async_group_ids);
    }

    std::vector<PipelineAnnotation> pipeline_info;
    pipeline_info.reserve(scheduled_order.size());
    for (size_t i = 0; i < scheduled_order.size(); ++i) {
      size_t annotation_index = scheduled_annotation_indices[i];
      int stage = static_cast<int>(pipeline_stages[annotation_index]);
      bool is_async_candidate =
          pipeline_async_producers.has_value()
              ? ((*pipeline_async_producers)[annotation_index] != 0)
              : (pipeline_async_stages.count(stage) > 0);
      // Stages that already carry pipeline async control attrs keep that
      // ownership; the injector only annotates plain producer stages.
      bool is_async = is_async_candidate && !ContainsPipelineAsyncControlAttrs(
                                                scheduled_order[i].body);
      PipelineAnnotation stage_order{
          stage,
          /*order=*/static_cast<int>(pipeline_orders[annotation_index]),
          /*async=*/is_async,
          /*async_group_id=*/
          pipeline_async_producer_groups.has_value()
              ? static_cast<int>(
                    (*pipeline_async_producer_groups)[annotation_index])
              : -1};
      pipeline_info.push_back(stage_order);
    }

    if (annotations_include_replayable_binds) {
      for (const PipelineBlock &binding_block : scalar_binding_blocks) {
        const auto *bind = binding_block.body.as<BindObj>();
        ICHECK(bind != nullptr);
        bool seen_consumer = false;
        bool multiple_consumers = false;
        PipelineAnnotation first_consumer;
        for (size_t ci = 0; ci < scheduled_order.size(); ++ci) {
          Array<Var> undefined_vars =
              UndefinedVars(scheduled_order[ci].body, Array<Var>{});
          bool uses_binding = false;
          for (const Var &var : undefined_vars) {
            if (var.same_as(bind->var)) {
              uses_binding = true;
              break;
            }
          }
          if (!uses_binding) {
            continue;
          }
          const PipelineAnnotation &anno = pipeline_info[ci];
          if (!seen_consumer) {
            first_consumer = anno;
            seen_consumer = true;
          } else if (first_consumer.stage != anno.stage ||
                     first_consumer.order != anno.order) {
            multiple_consumers = true;
            break;
          }
        }
        if (multiple_consumers) {
          LOG(WARNING)
              << "Scalar Bind '" << bind->var
              << "' is used by multiple pipeline stages; its annotation is "
                 "ignored and the bind is replayed at each use.";
        }
      }
    }

    ValidateScheduledBindDependencies(pipeline_info, scheduled_order);
    ValidatePipelineBody(pipeline_info, scheduled_order);

    if (!HasOverlappableStages(pipeline_info)) {
      for (const TensorVar &buffer : flat_local_allocs) {
        allocated_buffers_.erase(buffer);
      }
      return For(for_node->var, for_node->begin, for_node->end, for_node->step,
                 for_node->kind, for_node->body,
                 StripPipelineAnnotations(for_node->annotations),
                 for_node->loc);
    }

    // Step 3.5: Pipeline-level TMA barrier management.
    Optional<TensorVar> pipeline_barrier_buf;
    {
      int max_stage = 0;
      for (const auto &anno : pipeline_info) {
        max_stage = std::max(max_stage, anno.stage);
      }
      std::optional<int64_t> pipelined_num_stages = GetPipelineNumStages(op);
      int pipeline_depth = pipelined_num_stages.has_value()
                               ? static_cast<int>(*pipelined_num_stages)
                               : max_stage + 1;
      pipeline_depth = std::max(pipeline_depth, 1);
      if (max_stage > 0) {
        if (auto tma_copies_anno = op->annotations.Get(kPipelineTmaCopies)) {
          std::vector<int64_t> raw_tma_copies =
              ExtractIntArray(tma_copies_anno.value());
          std::vector<int64_t> tma_copies;
          if (raw_tma_copies.size() == scheduled_order.size()) {
            tma_copies = std::move(raw_tma_copies);
          } else if (raw_tma_copies.size() == original_order.size()) {
            tma_copies.reserve(scheduled_annotation_indices.size());
            for (size_t annotation_index : scheduled_annotation_indices) {
              tma_copies.push_back(raw_tma_copies[annotation_index]);
            }
          }
          if (tma_copies.size() == scheduled_order.size()) {
            bool has_tma_copy =
                std::any_of(tma_copies.begin(), tma_copies.end(),
                            [](int64_t tc) { return tc != 0; });
            if (has_tma_copy) {
              pipeline_barrier_buf = RewritePipelineTmaBarriers(
                  scheduled_order, pipeline_info, tma_copies,
                  allocated_buffers_, block_local_allocs, for_node->var,
                  for_node->begin, pipeline_depth);
            }
          }
        }
      }
    }

    // Track locally allocated tensors (before barrier expansion) so we know
    // which remaps belong to outer scopes vs this pipeline scope.
    BufferSet local_alloc_set;
    for (const TensorVar &buf : block_local_allocs) {
      local_alloc_set.insert(buf);
    }

    // Step 4.5: Expand all barrier buffers for pipelining.
    {
      std::optional<int64_t> pipelined_ns = GetPipelineNumStages(op);
      int barrier_depth = 1;
      if (pipelined_ns.has_value()) {
        barrier_depth = static_cast<int>(*pipelined_ns);
      } else if (auto ns_anno = op->annotations.Get("num_stages")) {
        if (auto v = TryExtractInt(ns_anno.value())) {
          barrier_depth = static_cast<int>(*v);
        }
      }
      Map<TensorVar, TensorVar> barrier_remap = ExpandPipelineBarriers(
          scheduled_order, allocated_buffers_, block_local_allocs,
          pipeline_allocs, local_alloc_binds, for_node->var, for_node->begin,
          barrier_depth);
      if (pipeline_barrier_buf.has_value()) {
        if (auto exp = barrier_remap.Get(pipeline_barrier_buf.value())) {
          pipeline_barrier_buf = exp.value();
        }
      }
      // Register expanded outer barriers for outer allocation & barrier_init
      // updates, and record loop-local barrier expansions so enclosing
      // RegionStmt annotations (e.g. kernel_root barrier_init) stay updated.
      for (const auto &[old_buf, new_buf] : barrier_remap) {
        if (!local_alloc_set.count(old_buf)) {
          RecordPendingRemap(old_buf, new_buf);
        } else {
          all_remapped_allocs_.emplace_back(old_buf, new_buf);
        }
      }
    }

    // Refresh local_alloc_set after barrier expansion.
    local_alloc_set.clear();
    for (const TensorVar &buf : block_local_allocs) {
      local_alloc_set.insert(buf);
    }

    // Step 4: Rewrite the pipeline body.
    PipelineRewriteResult rewrite_result = RewritePipeline(
        pipeline_allocs, block_local_allocs, local_alloc_binds,
        local_decl_stmts, for_node, scheduled_order, pipeline_info,
        scalar_binding_blocks, target_, thread_domains_);
    Stmt pipeline = rewrite_result.pipeline;
    any_pipeline_injected_ = true;

    // Attach barrier_init annotation on the pipeline's lexical_alloc_scope
    // RegionStmt for ISP-created pipeline_mbar.
    if (pipeline_barrier_buf.has_value()) {
      const auto *region = pipeline.as<RegionStmtObj>();
      ICHECK(region != nullptr &&
             region->op.same_as(tl::region_op::lexical_alloc_scope()))
          << "Pipeline barrier initialization requires a pipeline scope region";
      TensorVar final_barrier =
          rewrite_result.buffer_remap.Get(pipeline_barrier_buf.value())
              .value_or(pipeline_barrier_buf.value());
      auto slots_opt = AsConstInt(final_barrier.shape()[0]);
      ICHECK(slots_opt.has_value() && *slots_opt > 0);
      Array<PrimExpr> counts;
      counts.reserve(static_cast<size_t>(*slots_opt));
      for (int64_t s = 0; s < *slots_opt; ++s) {
        counts.push_back(IntImm::Int32(1));
      }
      Map<String, Any> attrs_dict = region->attrs->dict;
      Map<Var, Array<PrimExpr>> barrier_init_map;
      if (auto existing = attrs_dict.Get("barrier_init")) {
        if (auto m = existing.value().as<Map<Var, Array<PrimExpr>>>()) {
          barrier_init_map = m.value();
        }
      }
      barrier_init_map.Set(final_barrier, std::move(counts));
      attrs_dict.Set("barrier_init", std::move(barrier_init_map));
      pipeline = RegionStmt(region->op, region->args, region->body_params,
                            DictAttrs(std::move(attrs_dict)), region->body,
                            region->result_vars, region->loc);
    }

    // Reserve enough space for every pipeline using an outer allocation. Keep
    // all loop-local views until the allocation scope reconciles them. Also
    // record remapped loop-local allocations so enclosing kernel_root
    // annotations (layout_map, tl.dtype_tags, safe_value_map) stay updated.
    for (const auto &[buffer, expanded] : rewrite_result.buffer_remap) {
      if (!local_alloc_set.count(buffer)) {
        RecordPendingRemap(buffer, expanded);
      } else {
        all_remapped_allocs_.emplace_back(buffer, expanded);
      }
    }

    // Clean up loop-local allocations from allocated_buffers_.
    for (const TensorVar &buffer : block_local_allocs) {
      allocated_buffers_.erase(buffer);
    }

    pipeline = LowerAsyncCommitWaitAttrs(pipeline);
    return pipeline;
  }

  bool HasPipelineAnnotation(const ForObj *op) const {
    bool has_stage = op->annotations.count(kSoftwarePipelineStage) > 0;
    bool has_order = op->annotations.count(kSoftwarePipelineOrder) > 0;
    if (has_stage && has_order) {
      return true;
    }
    if (has_stage) {
      LOG(FATAL)
          << "ValueError: Order of the software pipeline is not defined.";
    }
    if (has_order) {
      LOG(FATAL)
          << "ValueError: Stage of the software pipeline is not defined.";
    }
    return false;
  }

  BufferSet allocated_buffers_;
  Map<TensorVar, TensorVar> pending_buffer_remap_;
  // All loop-local expanded views, keyed by their original outer allocation.
  Map<TensorVar, Array<TensorVar>> buffer_expansions_;
  std::vector<std::pair<TensorVar, TensorVar>> all_remapped_allocs_;
  Optional<Target> target_;
  Optional<String> global_symbol_;
  Map<Var, sym::IntSet> thread_domains_;
  bool any_pipeline_injected_{false};
};

tirx::Function InjectPipeline(tirx::Function func,
                              bool *out_modified = nullptr) {
  return PipelineInjector::Inject(std::move(func), out_modified);
}

} // namespace software_pipeline

/*!
 * \brief Transform annotated loops into pipelined one that parallelize
 * producers and consumers.
 * \return The IR transform pass.
 */
tvm::transform::Pass InjectSoftwarePipeline() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    bool modified = false;
    f = software_pipeline::InjectPipeline(std::move(f), &modified);
    if (modified) {
      GlobalVar tmp_gvar("main");
      IRModule tmp_mod(
          ffi::Map<GlobalVar, BaseFunc>({{tmp_gvar, std::move(f)}}));
      tmp_mod = tirx::transform::ConvertSSA()(std::move(tmp_mod));
      tmp_mod = tirx::transform::MakeStmtUnique()(std::move(tmp_mod));
      f = tmp_mod->Lookup(tmp_gvar).as_or_throw<tirx::Function>();
    }
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.InjectSoftwarePipeline");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = ffi::reflection;
  refl::GlobalDef().def("tl.transform.InjectSoftwarePipeline",
                        InjectSoftwarePipeline);
}

} // namespace tl
} // namespace tvm
