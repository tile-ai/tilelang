/*!
 * \file op/parallel.cc
 * \brief Define Parallel for operator
 */

#include "parallel.h"

#include <algorithm>
#include <functional>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/iter_affine_map.h>
#include <tvm/tirx/analysis.h>

#include "../layout/layout.h"
#include "../layout/utils.h"
#include "backend/common/target_utils.h"
#include "builtin.h"
#include "reducer.h"
#include "span_utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "support/printer_utils.h"
#include "utils.h"

namespace tvm {
namespace tl {

// Forward declarations for transform/ helpers (declared without default
// arguments to remain compatible with their definitions in
// src/transform/loop_partition.h and src/transform/loop_vectorize.h).
int GetVectorizeSize(const For &loop, const AnalyzerContext *analyzer,
                     const LayoutMap &layout_map, bool defer_cast_constraints,
                     ffi::Optional<Target> target);
Fragment PlanLoopPartition(const For &op, int vectorize_size,
                           const Range &thread_range);

using namespace tirx;
using namespace ffi;

namespace {

std::pair<Array<PrimExpr>, Array<PrimVar>>
SplitLoopVars(const LoopVarRanges &loop_vars) {
  Array<PrimExpr> shapes;
  Array<PrimVar> vars;
  shapes.reserve(loop_vars.size());
  vars.reserve(loop_vars.size());
  for (const auto &[var, dom] : loop_vars) {
    shapes.push_back(dom->extent);
    vars.push_back(var);
  }
  return {std::move(shapes), std::move(vars)};
}

Array<PrimExpr> LoopVarExprs(const LoopVarRanges &loop_vars) {
  Array<PrimExpr> result;
  result.reserve(loop_vars.size());
  for (const auto &[var, _] : loop_vars) {
    result.push_back(var);
  }
  return result;
}

class IfBufferRemapLoopGenerator : public StmtExprMutator {
public:
  static For run(const For &stmt, Map<tirx::TensorVar, tirx::TensorVar> remap,
                 LayoutMap layout_map) {
    auto generator = ffi::make_object<IfBufferRemapLoopGenerator>(
        std::move(remap), std::move(layout_map));
    Stmt res = generator->Mutate(Stmt(stmt)).ValueOrUnchanged(stmt);
    return res.as_or_throw<For>();
  }

  IfBufferRemapLoopGenerator(Map<tirx::TensorVar, tirx::TensorVar> remap,
                             LayoutMap layout_map)
      : buffer_remap_(std::move(remap)), layout_map_(std::move(layout_map)) {}

private:
  using StmtExprMutator::Mutate_;

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode inplace_mode) final {
    PrimExpr base =
        StmtExprMutator::Mutate_(op, inplace_mode)
            .ValueOrUnchanged(GetRef<PrimExpr>(op));
    if (auto load_opt = base.as<TensorLoad>()) {
      const TensorLoad &load = load_opt.value();
      if (auto tv = load->source.as<tirx::TensorVar>()) {
        if (auto remap_it = buffer_remap_.find(tv.value());
            remap_it != buffer_remap_.end()) {
          Array<PrimExpr> new_indices = load->indices;
          if (auto layout_it = layout_map_.find(tv.value());
              layout_it != layout_map_.end()) {
            new_indices = (*layout_it).second->Forward(load->indices);
          }
          tirx::TensorVar new_buffer = (*remap_it).second;
          return TensorLoad(new_buffer, new_indices, load->loc);
        }
      }
    }
    if (base.get() == op) {
      return ffi::Unchanged();
    }
    return base;
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                            InplaceMode inplace_mode) final {
    Stmt base =
        StmtExprMutator::Mutate_(op, inplace_mode)
            .ValueOrUnchanged(GetRef<Stmt>(op));
    if (auto store_opt = base.as<TensorStore>()) {
      const TensorStore &store = store_opt.value();
      if (auto tv = store->dest.as<tirx::TensorVar>()) {
        if (auto remap_it = buffer_remap_.find(tv.value());
            remap_it != buffer_remap_.end()) {
          Array<PrimExpr> new_indices = store->indices;
          if (auto layout_it = layout_map_.find(tv.value());
              layout_it != layout_map_.end()) {
            new_indices = (*layout_it).second->Forward(store->indices);
          }
          tirx::TensorVar new_buffer = (*remap_it).second;
          return TensorStore(new_buffer, new_indices, store->value, store->loc);
        }
      }
    }
    if (base.get() == op) {
      return ffi::Unchanged();
    }
    return base;
  }

  Map<tirx::TensorVar, tirx::TensorVar> buffer_remap_;
  LayoutMap layout_map_;
};

class FragmentAccessDetector : public StmtExprVisitor {
public:
  bool HasFragmentAccess() const { return has_fragment_access_; }

private:
  using StmtExprVisitor::Visit_;

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto tv = op->source.as<tirx::TensorVar>()) {
      if (IsFragmentBuffer(tv.value())) {
        has_fragment_access_ = true;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<tirx::TensorVar>()) {
      if (IsFragmentBuffer(tv.value())) {
        has_fragment_access_ = true;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool has_fragment_access_{false};
};

class ParallelLoopFuserImpl : public StmtExprMutator {
public:
  ParallelLoopFuserImpl() = default;

private:
  using StmtExprMutator::Mutate_;

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    auto detector = ffi::make_object<FragmentAccessDetector>();
    detector->Visit(op->body);
    if (detector->HasFragmentAccess()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    std::vector<const ForObj *> loop_chain;
    const ForObj *current = op;
    while (true) {
      if (current->kind != ForKind::kParallel)
        break;
      if (!prim::IsZero(current->begin) || !prim::IsOne(current->step))
        break;
      loop_chain.push_back(current);

      Optional<For> inner_for = UnwrapSingleFor(current->body);
      if (!inner_for.has_value()) {
        break;
      }
      current = inner_for.value().get();
    }

    if (loop_chain.size() <= 1) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    std::vector<PrimExpr> extents;
    extents.reserve(loop_chain.size());
    for (const ForObj *l : loop_chain) {
      PrimExpr extent = analyzer_.Simplify(l->end - l->begin);
      auto val = AsConstInt(extent);
      if (!val.has_value() || *val <= 0 || ((*val) & (*val - 1)) != 0) {
        return StmtExprMutator::Mutate_(op, inplace_mode);
      }
      extents.push_back(extent);
    }

    PrimExpr fused_extent = IntImm::Int32(1);
    for (auto it = extents.rbegin(); it != extents.rend(); ++it) {
      fused_extent = analyzer_.Simplify(fused_extent * (*it));
    }

    std::string fused_name;
    for (const ForObj *l : loop_chain) {
      fused_name += std::string(l->var->name) + "_";
    }
    fused_name += "fused";

    PrimVar fused_var(fused_name, PrimType::Int(32));

    std::vector<PrimExpr> strides(loop_chain.size(), IntImm::Int32(1));
    for (int i = static_cast<int>(loop_chain.size()) - 2; i >= 0; --i) {
      strides[i] = analyzer_.Simplify(strides[i + 1] * extents[i + 1]);
    }

    Map<Var, PrimExpr> var_map;
    for (size_t i = 0; i < loop_chain.size(); ++i) {
      const ForObj *loop = loop_chain[i];
      PrimExpr idx_expr =
          prim::FloorMod(prim::FloorDiv(fused_var, strides[i]), extents[i]);
      idx_expr = analyzer_.Simplify(idx_expr);
      if (idx_expr.ty() != loop->var.ty()) {
        idx_expr = prim::cast(idx_expr, loop->var.ty());
      }
      var_map.Set(loop->var, idx_expr);
    }

    const ForObj *innermost_loop = loop_chain.back();
    Stmt sub_body = SubstituteMap(innermost_loop->body, var_map);
    SeqStmt new_body = sub_body.as<SeqStmt>().value_or(SeqStmt({sub_body}));

    Map<String, Any> new_annos = op->annotations;
    if (new_annos.count(attr::kParallelLoopLayout)) {
      Fragment old_layout =
          new_annos.Get(attr::kParallelLoopLayout).value().cast<Fragment>();
      if (old_layout->InputDim() == loop_chain.size()) {
        Array<PrimExpr> new_shape = {fused_extent};
        Fragment fused_layout =
            old_layout->Reshape(new_shape, &analyzer_).as_or_throw<Fragment>();
        new_annos.Set(attr::kParallelLoopLayout, fused_layout);
      } else {
        new_annos.erase(attr::kParallelLoopLayout);
      }
    }

    return For(fused_var, IntImm::Int32(0), fused_extent, IntImm::Int32(1),
               ForKind::kParallel, new_body, new_annos, op->loc);
  }

  AnalyzerContext analyzer_;
};

// Choose a vector width for non-fragment SIMT loops while keeping the full
// thread extent active.
int SelectMinPaddingVectorSize(int max_vector_size, PrimExpr loop_total_size,
                               PrimExpr thread_extent,
                               AnalyzerContext *analyzer) {
  ICHECK_GT(max_vector_size, 0);
  auto total = AsConstInt(analyzer->Simplify(loop_total_size));
  auto threads = AsConstInt(analyzer->Simplify(thread_extent));
  if (!total.has_value() || !threads.has_value() || *threads <= 0) {
    return max_vector_size;
  }

  int best_vector_size = max_vector_size;
  int64_t best_padding = 0;
  bool has_best = false;
  PrimExpr total_i64 = prim::cast(loop_total_size, PrimType::Int(64));
  for (int candidate = max_vector_size; candidate >= 1; candidate /= 2) {
    PrimExpr partition_width =
        IntImm::Int64((*threads) * static_cast<int64_t>(candidate));
    PrimExpr covered_expr = analyzer->Simplify(
        tvm::ceildiv(total_i64, partition_width) * partition_width);
    auto covered = AsConstInt(covered_expr);
    if (!covered.has_value()) {
      return max_vector_size;
    }
    int64_t padding = *covered - *total;
    if (!has_best || padding < best_padding ||
        (padding == best_padding && candidate > best_vector_size)) {
      has_best = true;
      best_padding = padding;
      best_vector_size = candidate;
    }
    if (candidate == 1) {
      break;
    }
  }
  return best_vector_size;
}

class CrossThreadAccessCollector : public StmtExprVisitor {
public:
  CrossThreadAccessCollector(
      bool *has_cross_thread,
      std::vector<tirx::TensorVar> *store_shared_global,
      std::vector<tirx::TensorVar> *store_fragment)
      : has_cross_thread_(has_cross_thread),
        store_shared_global_(store_shared_global),
        store_fragment_(store_fragment) {}

private:
  using StmtExprVisitor::Visit_;

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<tirx::TensorVar>()) {
      const tirx::TensorVar &buffer = tv.value();
      if (IsSharedBuffer(buffer) || IsGlobalBuffer(buffer)) {
        *has_cross_thread_ = true;
        store_shared_global_->emplace_back(buffer);
      } else if (IsFragmentBuffer(buffer)) {
        store_fragment_->emplace_back(buffer);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto tv = op->source.as<tirx::TensorVar>()) {
      if (IsSharedBuffer(tv.value()) || IsGlobalBuffer(tv.value())) {
        *has_cross_thread_ = true;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool *has_cross_thread_;
  std::vector<tirx::TensorVar> *store_shared_global_;
  std::vector<tirx::TensorVar> *store_fragment_;
};

} // anonymous namespace

Stmt FuseParallelLoops(const Stmt &stmt) {
  auto fuser = ffi::make_object<ParallelLoopFuserImpl>();
  return fuser->Mutate(stmt).ValueOrUnchanged(stmt);
}

Optional<VisitInterrupt> ParallelLoopNestVisitor::Visit_(const ForObj *op) {
  Range dom = Range::FromMinExtent(op->begin, p->analyzer_.Simplify(op->end - op->begin));
  if (op->kind == ForKind::kParallel)
    p->loop_vars_.emplace_back(op->var, dom);
  else
    p->inner_vars_.Set(op->var, dom);
  p->analyzer_.Bind(op->var, dom);
  return StmtExprVisitor::Visit_(op);
}

Optional<VisitInterrupt>
ParallelLoopNestVisitor::Visit_(const TensorStoreObj *op) {
  if (auto tv = op->dest.as<tirx::TensorVar>()) {
    if (IsFragmentBuffer(tv.value())) {
      p->RecordBufferAccess(tv.value(), op->indices, /*is_write=*/true);
    }
  }
  return StmtExprVisitor::Visit_(op);
}

Optional<VisitInterrupt>
ParallelLoopNestVisitor::Visit_(const TensorLoadObj *op) {
  if (auto tv = op->source.as<tirx::TensorVar>()) {
    if (IsFragmentBuffer(tv.value())) {
      p->RecordBufferAccess(tv.value(), op->indices, /*is_write=*/false);
    }
  }
  return StmtExprVisitor::Visit_(op);
}

Optional<VisitInterrupt> ParallelLoopNestVisitor::Visit_(const CallObj *op) {
  if (op->op.same_as(reducer_update())) {
    ReducerUpdateArgs update = ParseReducerUpdate(op);
    p->reducer_updates_.push_back(ParallelOpNode::ReducerUpdateRecord{
        update.reducer, update.indices, update.value});
  }
  // Recurse into the args: the contribution's fragment loads must still be
  // recorded (the reducer's own TensorLoad descriptor is scope-filtered out).
  return StmtExprVisitor::Visit_(op);
}

ParallelOpNode::ParallelOpNode(For root) : root_(std::move(root)) {
  auto visitor = ffi::make_object<ParallelLoopNestVisitor>(this);
  visitor->Visit(root_);
  // Cache any annotated layout/predicate on the outermost loop.
  using namespace attr;
  if (root_->annotations.count(kParallelLoopLayout)) {
    annotated_layout_unbound_ =
        root_->annotations.Get(kParallelLoopLayout).value().cast<Fragment>();
  }
  if (root_->annotations.count(kParallelLoopPredicate)) {
    annotated_predicate_ =
        root_->annotations.Get(kParallelLoopPredicate).value().cast<PrimExpr>();
  }
  if (auto padding_guard_anno =
          root_->annotations.Get(kParallelLoopRequiresPaddingGuard)) {
    if (auto b = TryGetBoolAnnotation(root_->annotations,
                                      kParallelLoopRequiresPaddingGuard)) {
      annotated_requires_padding_guard_ = *b;
    } else {
      LOG(WARNING) << "Loop annotation `" << kParallelLoopRequiresPaddingGuard
                   << "` expects Bool value (True/False), but got "
                   << padding_guard_anno.value().GetTypeKey()
                   << ". Ignore override.";
    }
  }
  // Collect cross-thread access info and buffer store info.
  auto collector = ffi::make_object<CrossThreadAccessCollector>(
      &has_cross_thread_access_, &store_shared_global_buffers_,
      &store_fragment_buffers_);
  collector->Visit(root_);
}

TileOperator ParallelOpNode::Clone() const {
  auto op = make_object<ParallelOpNode>(*this);
  return ParallelOp(op);
}

void ParallelOpNode::ExpandBindValues(
    const Map<Var, PrimExpr> &bind_var_to_expr) {
  if (bind_var_to_expr.empty())
    return;

  // Helper function to recursively find TensorLoads through Bind values.
  std::function<void(const PrimExpr &)> expand = [&](const PrimExpr &expr) {
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        expr,
        [&](const TensorLoadObj *bl) -> ffi::Expected<ffi::WalkResult> {
          if (auto tv = bl->source.as<tirx::TensorVar>()) {
            if (IsFragmentBuffer(tv.value())) {
              RecordBufferAccess(tv.value(), bl->indices, /*is_write=*/false);
            }
          }
          return ffi::WalkResult::Advance();
        },
        [&](const VarObj *var_node,
            TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
          if (kind == kTVMFFIDefRegionKindNone) {
            Var var = GetRef<Var>(var_node);
            if (bind_var_to_expr.count(var)) {
              expand(bind_var_to_expr[var]);
            }
            return ffi::WalkResult::Skip();
          }
          return ffi::WalkResult::Advance();
        });
  };

  // Only expand Bind values that are used in root_.
  std::unordered_set<const VarObj *> used_vars;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      root_,
      [&](const VarObj *var_node,
          TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
        if (kind == kTVMFFIDefRegionKindNone) {
          used_vars.insert(var_node);
          return ffi::WalkResult::Skip();
        }
        return ffi::WalkResult::Advance();
      });

  for (const auto &[var, expr] : bind_var_to_expr) {
    if (used_vars.count(var.get())) {
      expand(expr);
    }
  }
}

void ParallelOpNode::RecordBufferAccess(const tirx::TensorVar &buffer,
                                        const Array<PrimExpr> &indices,
                                        bool is_write) {
  auto it = indice_map_.find(buffer);
  if (it != indice_map_.end()) {
    ICHECK(StructuralEqual()(it->second.indices, indices))
        << buffer << ": " << indices << " and " << it->second.indices
        << SpanHintSuffix(buffer->loc);
  } else {
    BufferAccessInfo info;
    info.indices = indices;
    it = indice_map_.emplace(buffer, std::move(info)).first;
    access_order_.push_back(buffer);
  }
  if (is_write) {
    it->second.is_write = true;
  } else {
    it->second.is_read = true;
  }
}

const ParallelOpNode::BufferAccessInfo &
ParallelOpNode::GetAccessInfo(const tirx::TensorVar &buffer) const {
  auto it = indice_map_.find(buffer);
  ICHECK(it != indice_map_.end())
      << "Missing access info for buffer " << buffer;
  return it->second;
}

bool ParallelOpNode::IsBufferCompletelyReplicated(
    const tirx::TensorVar &buffer, const LayoutMap &layout_map) const {
  if (!IsFragmentBuffer(buffer))
    return false;
  auto frag = layout_map[buffer].as<Fragment>().value();
  for (const auto &index : GetAccessInfo(buffer).indices) {
    auto val = AsConstInt(index);
    if (!val.has_value()) {
      return false;
    } else if (*val != 0) {
      LOG(FATAL) << "buffer " << buffer << " is not completed replicated";
    }
  }
  return frag->IsCompletedReplicated();
}

Stmt ParallelOpNode::Lower(const LowerArgs &lower_args,
                           AnalyzerContext *analyzer) const {
  return root_;
}

bool ParallelOpNode::IsCommonAccessIndice(const tirx::TensorVar &buffer) const {
  Array<PrimExpr> common_indice = LoopVarExprs(loop_vars_);
  return StructuralEqual()(GetAccessInfo(buffer).indices, common_indice);
}

LayoutMap ParallelOpNode::InferLayout(const LayoutInferArgs &layout_args,
                                      InferLevel level) const {
  if (loop_layout_inferred_) {
    if (level == InferLevel::kFree && loop_layout_.defined()) {
      ValidateCandidateAgainstFragments(loop_layout_, layout_args,
                                        /*throw_on_error=*/true,
                                        /*check_forward_index=*/false);
    }
    return {};
  }
  loop_layout_requires_padding_guard_ = false;

  // Expand Bind values to find fragment buffer accesses
  if (!layout_args.bind_var_to_expr.empty()) {
    const_cast<ParallelOpNode *>(this)->ExpandBindValues(
        layout_args.bind_var_to_expr);
  }

  if (level == InferLevel::kStrict) {
    LayoutMap results;
    for (const auto &buffer : access_order_) {
      const auto &access = GetAccessInfo(buffer);
      if (layout_args.layout_map.count(buffer)) {
        continue;
      }
      if (!IsFragmentBuffer(buffer))
        continue;

      // Check if all indices are zero
      bool all_indices_zero = true;
      for (const auto &index : access.indices) {
        if (auto val = AsConstInt(index)) {
          if (*val != 0) {
            all_indices_zero = false;
            LOG(FATAL)
                << "Fragment buffer access with non-zero index [" << *val
                << "] is not supported. "
                << "Only fragment[0] access is allowed within T.Parallel loop."
                << SpanHintSuffix(buffer->loc);
          }
        } else {
          all_indices_zero = false;
        }
      }

      // Only set layout if all indices are zero
      if (all_indices_zero) {
        Array<PrimExpr> shape = buffer.shape();
        Array<PrimVar> forward_vars = MakeLayoutVars(shape.size());
        PrimVar rep = MakeReplicateVar();
        auto frag = Fragment(shape, forward_vars, /*forward_index=*/{}, rep,
                             layout_args.thread_bounds->extent, rep)
                        ->BindThreadRange(layout_args.thread_bounds);
        results.Set(buffer, frag);
      }
    }
    return results;
  }

  // Collect fragment buffers with const index and all fragment_buffers
  std::vector<tirx::TensorVar> const_index_fragment_buffer, fragment_buffers;
  for (const auto &buffer : access_order_) {
    const auto &access = GetAccessInfo(buffer);
    if (!IsFragmentBuffer(buffer))
      continue;
    fragment_buffers.push_back(buffer);

    bool is_const_index = true;
    for (const auto &index : access.indices) {
      if (!prim::IsConstInt(index)) {
        is_const_index = false;
        break;
      }
    }
    if (is_const_index) {
      const_index_fragment_buffer.push_back(buffer);
    }
  }

  bool allow_layout_propgate =
      const_index_fragment_buffer.empty() ||
      (fragment_buffers.size() > const_index_fragment_buffer.size());

  // Step 1: try to infer loop's partition from a source fragment
  Optional<tirx::TensorVar> source_buffer, read_source_buffer;
  bool source_buffer_is_write = false;

  for (const auto &buffer : access_order_) {
    const auto &access = GetAccessInfo(buffer);
    if (layout_args.layout_map.count(buffer)) {
      (void)IsBufferCompletelyReplicated(buffer, layout_args.layout_map);

      if (access.is_write) {
        source_buffer = buffer;
        source_buffer_is_write = true;
      } else {
        if ((!read_source_buffer.has_value() ||
             access.indices.size() >
                 GetAccessInfo(read_source_buffer.value()).indices.size())) {
          read_source_buffer = buffer;
        }
        auto frag = layout_args.layout_map[buffer].as<Fragment>();
        if (frag.has_value() && prim::IsOne(frag.value()->ReplicateExtent()) &&
            !source_buffer.has_value()) {
          source_buffer = buffer;
          source_buffer_is_write = false;
        }
      }
    }
  }

  Fragment pinned_reducer_candidate;
  if (!loop_layout_.defined() && level == InferLevel::kFree &&
      !reducer_updates_.empty()) {
    pinned_reducer_candidate = ComputeReducerPinnedCandidate(layout_args);
  }

  if (!loop_layout_.defined() && annotated_layout_unbound_.has_value()) {
    loop_layout_ = annotated_layout_unbound_.value()->BindThreadRange(
        layout_args.thread_bounds);
    loop_layout_requires_padding_guard_ = annotated_requires_padding_guard_;
    if (annotated_predicate_.has_value()) {
      predicate_ = annotated_predicate_.value();
    }
  } else if (!loop_layout_.defined() && pinned_reducer_candidate.defined()) {
    loop_layout_ = pinned_reducer_candidate;
  } else if (!loop_layout_.defined() && source_buffer.has_value() &&
             (allow_layout_propgate || source_buffer_is_write)) {
    loop_layout_ =
        ComputeLoopLayoutFromBuffer(source_buffer.value(), layout_args);
  } else if (!loop_layout_.defined() && level == InferLevel::kFree) {
    Fragment candidate_from_buffer;
    Fragment candidate_from_plan;
    bool selected_plan_candidate = false;

    if (read_source_buffer.has_value() && allow_layout_propgate) {
      candidate_from_buffer =
          ComputeLoopLayoutFromBuffer(read_source_buffer.value(), layout_args);
    }
    candidate_from_plan = ComputePlanCandidate(layout_args);

    if (candidate_from_buffer.defined() && candidate_from_plan.defined()) {
      loop_layout_ = ChooseBestCandidate(candidate_from_buffer,
                                         candidate_from_plan, layout_args);
      selected_plan_candidate = loop_layout_.same_as(candidate_from_plan);
    } else if (candidate_from_plan.defined()) {
      loop_layout_ = candidate_from_plan;
      selected_plan_candidate = true;
      DLOG(INFO) << "[FreeInfer] only PlanLoopPartition available, choose it.";
    } else if (candidate_from_buffer.defined()) {
      loop_layout_ = candidate_from_buffer;
      DLOG(INFO)
          << "[FreeInfer] only compute_from_buffer available, choose it.";
    }
    loop_layout_requires_padding_guard_ =
        selected_plan_candidate && indice_map_.empty();
  } else if (!loop_layout_.defined()) {
    return {};
  }

  auto injective_res =
      loop_layout_->DetectInjective(loop_layout_requires_padding_guard_);
  if (!injective_res->errors.empty()) {
    std::ostringstream oss;
    oss << "Loop layout is not injective: " << loop_layout_->DebugOutput()
        << '\n'
        << "  errors: " << injective_res->errors << '\n'
        << "  loop AST: " << root_;
    throw LoopLayoutInjectiveException(oss.str());
  }

  PrimExpr loop_thread_extent = loop_layout_->ThreadExtent();

  auto block_size = layout_args.thread_bounds->extent;
  if (loop_layout_.defined()) {
    if (auto thread_range_opt = loop_layout_->ThreadRange()) {
      Range thread_range = thread_range_opt.value();
      block_size = thread_range->extent;
      AddPredicate(prim::GE(predicate_thread_var_, thread_range->begin));
      AddPredicate(prim::LT(predicate_thread_var_,
                            thread_range->begin + thread_range->extent));
    }
  }

  if (!analyzer_.CanProveEqual(loop_thread_extent, block_size)) {
    AddPredicate(prim::LT(predicate_thread_var_,
                          loop_thread_extent +
                              layout_args.thread_bounds->begin));
  }

  // Step 2: Check that the loop's partition can correctly align with all source
  // fragments.
  ValidateCandidateAgainstFragments(
      loop_layout_, layout_args, /*throw_on_error=*/true,
      /*check_forward_index=*/false, source_buffer);

  // Step 3: Build replication guards
  BuildReplicationGuardsIfNeeded(
      layout_args, store_shared_global_buffers_, store_fragment_buffers_,
      has_cross_thread_access_, const_index_fragment_buffer);

  // Step 4: Collect buffer fragments
  LayoutMap results;
  for (const auto &buffer : access_order_) {
    if (!layout_args.layout_map.count(buffer)) {
      auto dst_layout = CompleteBufferFragment(buffer)->BindThreadRange(
          layout_args.thread_bounds);
      results.Set(buffer, dst_layout);
    }
  }

  // Step 5: propose the partial layout of every reducer this nest updates.
  for (const auto &update : reducer_updates_) {
    results.Set(update.buffer, ProposeReducerPartial(update, layout_args));
  }

  loop_layout_inferred_ = true;
  return results;
}

PartialFragment ParallelOpNode::ProposeReducerPartial(
    const ReducerUpdateRecord &update,
    const LayoutInferArgs &layout_args) const {
  const Range &thread_bounds = layout_args.thread_bounds;
  auto wide = [&]() {
    return PartialFragment::FullyReplicated(
        update.buffer.shape(), thread_bounds->extent, thread_bounds);
  };
  PartialFragment proposal;
  std::string narrow_reject;
  auto extent_opt = AsConstInt(thread_bounds->extent);
  auto min_opt = AsConstInt(thread_bounds->begin);
  if (!extent_opt.has_value() || !min_opt.has_value()) {
    narrow_reject = "non-constant thread bounds";
    proposal = wide();
  } else if (tvm::transform::PassContext::Current()
                 ->GetConfig<bool>(kReducerForceBaseline)
                 .value_or(false)) {
    narrow_reject = "forced baseline (tl.reducer_force_baseline)";
    proposal = wide();
  } else {
    ReducerUpdateSiteHint hint;
    hint.loop_layout = loop_layout_;
    hint.loop_vars.reserve(loop_vars_.size());
    for (const auto &[var, _] : loop_vars_) {
      hint.loop_vars.push_back(var);
    }
    hint.indices = update.indices;
    hint.value = update.value;
    ReducerSiteAnalysis analysis = AnalyzeReducerUpdateSite(
        hint, update.buffer.shape(), *extent_opt, *min_opt, &analyzer_);
    if (analysis.narrow_eligible) {
      proposal = PartialFragment::FromInduced(
          analysis.induced, IntImm::Int32(analysis.combine_size));
    } else {
      narrow_reject = analysis.reason;
      proposal = wide();
    }
  }
  if (layout_args.strict_layout_map.count(update.buffer)) {
    const auto *pinned =
        layout_args.strict_layout_map[update.buffer].as<PartialFragmentNode>();
    if (pinned != nullptr && !proposal->IsEqual(pinned)) {
      std::ostringstream oss;
      oss << "Layout infer conflict for reducer `" << update.buffer->name
          << "`: this update site cannot realize the annotated "
          << "PartialFragment.\n  annotated: " << pinned->DebugOutput()
          << "\n  site's verdict: " << proposal->DebugOutput();
      if (!narrow_reject.empty()) {
        oss << "\n  narrow plan rejected because: " << narrow_reject;
      }
      oss << "\nAdjust the T.annotate_layout PartialFragment or the update "
          << "loop structure so they agree.";
      throw LayoutConflictException(oss.str());
    }
  }
  return proposal;
}

Fragment ParallelOpNode::ComputeReducerPinnedCandidate(
    const LayoutInferArgs &layout_args) const {
  for (const auto &update : reducer_updates_) {
    if (!layout_args.strict_layout_map.count(update.buffer)) {
      continue;
    }
    auto pinned =
        layout_args.strict_layout_map[update.buffer].as<PartialFragmentNode>();
    if (pinned == nullptr) {
      continue;
    }
    std::vector<bool> is_output_dim(loop_vars_.size(), false);
    Array<PrimExpr> acc_args;
    bool mappable = true;
    for (const PrimExpr &index : update.indices) {
      if (const auto *var = index.as<VarObj>()) {
        int pos = -1;
        for (size_t i = 0; i < loop_vars_.size(); ++i) {
          if (loop_vars_[i].first.get() == var) {
            pos = static_cast<int>(i);
            break;
          }
        }
        if (pos < 0 || is_output_dim[pos]) {
          mappable = false;
          break;
        }
        is_output_dim[pos] = true;
        acc_args.push_back(loop_vars_[pos].first);
      } else if (prim::IsZero(index)) {
        acc_args.push_back(IntImm::Int32(0));
      } else {
        mappable = false;
        break;
      }
    }
    if (!mappable || acc_args.size() != pinned->InputShape().size()) {
      continue;
    }
    PrimType dtype =
        loop_vars_.empty() ? PrimType::Int(32) : loop_vars_[0].first.ty();
    PrimExpr flat = MakeZero(dtype);
    int64_t flat_extent = 1;
    for (size_t i = 0; i < loop_vars_.size(); ++i) {
      if (is_output_dim[i]) {
        continue;
      }
      auto ext = AsConstInt(loop_vars_[i].second->extent);
      if (!ext.has_value()) {
        mappable = false;
        break;
      }
      flat = flat * loop_vars_[i].second->extent + loop_vars_[i].first;
      flat_extent *= *ext;
    }
    auto lanes_opt = AsConstInt(pinned->CombineSize());
    auto rep_opt = AsConstInt(pinned->ReplicateExtent());
    if (!mappable || !lanes_opt.has_value() || !rep_opt.has_value()) {
      continue;
    }
    int64_t lanes = *lanes_opt;
    int64_t copies = *rep_opt / lanes;
    PrimExpr lane_expr = MakeZero(dtype);
    if (lanes <= 1) {
      lane_expr = MakeZero(dtype);
    } else if (flat_extent % lanes != 0) {
      continue;
    } else {
      lane_expr = prim::FloorDiv(flat, MakeConst(dtype, flat_extent / lanes));
    }
    PrimExpr rep_size = MakeOne(dtype);
    Optional<PrimVar> loop_rep = std::nullopt;
    PrimExpr rep_expr = lane_expr;
    if (copies > 1) {
      rep_size = MakeConst(dtype, copies);
      PrimVar rv("rep", dtype);
      loop_rep = rv;
      rep_expr = lane_expr + MakeConst(dtype, lanes) * rv;
    }
    PrimExpr loop_var_to_thread =
        analyzer_.Simplify(pinned->ForwardThread(acc_args, rep_expr));
    auto [input_size, forward_vars] = SplitLoopVars(loop_vars_);
    try {
      return Fragment(input_size, forward_vars, {}, loop_var_to_thread,
                      rep_size, loop_rep)
          ->BindThreadRange(layout_args.thread_bounds);
    } catch (const Error &) {
      continue;
    }
  }
  return Fragment();
}

Optional<PrimExpr> ParallelOpNode::GetPredicate(PrimExpr thread_index) const {
  if (predicate_.has_value()) {
    Map<Var, PrimExpr> vmap;
    vmap.Set(predicate_thread_var_, std::move(thread_index));
    return SubstituteMap(predicate_.value(), vmap);
  } else {
    return std::nullopt;
  }
}

Fragment
ParallelOpNode::CompleteBufferFragment(const tirx::TensorVar &buffer) const {
  ICHECK(loop_layout_.defined());
  if (IsCommonAccessIndice(buffer)) {
    return loop_layout_;
  }
  auto [input_size, forward_vars] = SplitLoopVars(loop_vars_);
  // Prefer a simple path: if original indices form a bijective map, invert
  // them directly and avoid introducing a synthetic replicate dimension.
  {
    auto res2d = sym::DetectIterMap(GetAccessInfo(buffer).indices,
                                    ToVMap(loop_vars_), IntImm::Bool(true),
                                    sym::IterMapLevel::Bijective,
                                    analyzer_.RawAnalyzer());
    if (res2d->errors.empty()) {
      Layout ind_inv2d =
          Layout(input_size, forward_vars, GetAccessInfo(buffer).indices)
              ->Inverse();
      PrimExpr indice_rep_extent = IntImm::Int32(1);
      PrimExpr loop_rep_extent = loop_layout_->ReplicateExtent();
      PrimExpr dest_buffer_rep_extent = indice_rep_extent * loop_rep_extent;
      Array<PrimVar> vars2 = MakeLayoutVars(buffer.shape().size());
      PrimVar rep2 = MakeReplicateVar();
      Array<PrimExpr> fwd2;
      fwd2.reserve(vars2.size());
      for (const PrimVar &v : vars2) {
        fwd2.push_back(v);
      }
      PrimExpr thd_b2 =
          loop_layout_->ForwardThread(ind_inv2d->Forward(fwd2), rep2);
      return Fragment(buffer.shape(), vars2, {}, thd_b2, dest_buffer_rep_extent,
                      rep2)
          ->CondenseReplicateVar();
    }
  }
  // Otherwise, infer an extra flattened iterator that captures truly-unused
  // pieces of the loop space (if any), then try inversion with it.
  PrimExpr rep_b = MakeFlattenedExpression(DivideUnusedIterators(
      GetAccessInfo(buffer).indices, loop_vars_, &analyzer_));
  auto bijective_indice = GetAccessInfo(buffer).indices;
  bijective_indice.push_back(rep_b);
  Layout ind_inv =
      Layout(input_size, forward_vars, bijective_indice)->Inverse();

  PrimExpr indice_rep_extent = ind_inv->InputShape().back();
  PrimExpr loop_rep_extent = loop_layout_->ReplicateExtent();
  PrimExpr dest_buffer_rep_extent = indice_rep_extent * loop_rep_extent;
  Array<PrimVar> vars = MakeLayoutVars(buffer.shape().size());
  PrimVar rep = MakeReplicateVar();
  Array<PrimExpr> fwd;
  fwd.reserve(vars.size() + 1);
  for (const PrimVar &v : vars) {
    fwd.push_back(v);
  }
  fwd.push_back(prim::FloorMod(rep, indice_rep_extent));
  PrimExpr thd_b = loop_layout_->ForwardThread(
      ind_inv->Forward(fwd), prim::FloorDiv(rep, indice_rep_extent));
  Fragment completed =
      Fragment(buffer.shape(), vars, {}, thd_b, dest_buffer_rep_extent, rep)
          ->CondenseReplicateVar();
  if (!GetAccessInfo(buffer).is_write &&
      !completed->DetectInjective()->errors.empty()) {
    PrimExpr thread_extent = loop_layout_->ThreadExtent();
    auto extent_opt = AsConstInt(thread_extent);
    if (extent_opt.has_value()) {
      Fragment replicated = Fragment::FullyReplicated(
          buffer.shape(), IntImm::Int32(*extent_opt));
      if (auto tr = loop_layout_->ThreadRange()) {
        replicated = replicated->BindThreadRange(tr);
      }
      return replicated;
    }
  }
  return completed;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  ParallelOpNode::RegisterReflection();
  RegisterMetadataDocTranslate<ParallelOpNode>();
}

bool ParallelOpNode::ValidateCandidateAgainstFragments(
    const Fragment &candidate, const LayoutInferArgs &layout_args,
    bool throw_on_error, bool check_forward_index,
    const Optional<tirx::TensorVar> &source_buffer) const {
  Array<PrimExpr> vars = LoopVarExprs(loop_vars_);
  auto source_name = [&]() -> std::string {
    if (source_buffer.has_value()) {
      return std::string(source_buffer.value()->name);
    }
    return "<none>";
  };
  for (const auto &buffer : access_order_) {
    const auto &access = GetAccessInfo(buffer);
    if (!layout_args.layout_map.count(buffer))
      continue;
    auto fragment = layout_args.layout_map[buffer].as<Fragment>().value();
    std::ostringstream oss;
    bool success = true;
    if (access.is_read &&
        !ProveFragmentContains(candidate, fragment, vars, access.indices,
                               analyzer_, check_forward_index)) {
      if (throw_on_error) {
        oss << "Layout infer conflict between " << buffer << " and "
            << source_name() << " in T.Parallel loop:" << '\n'
            << "    loop " << candidate->DebugOutput() << '\n'
            << "    fragment " << fragment->DebugOutput() << '\n'
            << "    Loop threads read elements that " << buffer
            << " holds on other threads, and fragments cannot exchange data "
               "between threads. This happens, for example, when a T.gemm "
               "output that is split among wavefronts by columns feeds the A "
               "operand of the next T.gemm. "
               "Write the data to T.alloc_shared memory instead.\n";
      }
      success = false;
    }
    if (access.is_write &&
        (!ProveFragmentContains(fragment, candidate, access.indices, vars,
                                analyzer_, check_forward_index) ||
         !ProveFragmentContains(candidate, fragment, vars, access.indices,
                                analyzer_, check_forward_index))) {
      if (throw_on_error) {
        oss << "Layout infer conflict between " << buffer << " and "
            << source_name() << " in T.Parallel loop:" << '\n'
            << "    loop " << candidate->DebugOutput() << '\n'
            << "    fragment " << fragment->DebugOutput() << '\n';
      }
      success = false;
    }
    if (!success) {
      if (throw_on_error) {
        throw LayoutConflictException(oss.str());
      }
      return false;
    }
  }
  return true;
}

Fragment ParallelOpNode::ComputeLoopLayoutFromBuffer(
    const tirx::TensorVar &buffer, const LayoutInferArgs &layout_args) const {
  Fragment src_layout = layout_args.layout_map[buffer].as<Fragment>().value();
  DLOG(INFO) << "[compute_loop_layout_from_buffer] infer from buffer `"
             << buffer << "` of layout " << src_layout->DebugOutput() << '\n';

  Fragment result;

  if (IsCommonAccessIndice(buffer)) {
    result = src_layout;
  } else {
    PrimVar rep("_rep", PrimType::Int(32));
    PrimExpr loop_var_to_thread =
        src_layout->ForwardThread(GetAccessInfo(buffer).indices, rep);
    loop_var_to_thread = analyzer_.Simplify(loop_var_to_thread);
    std::optional<std::string> conflict_msg;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        loop_var_to_thread,
        [&](const VarObj *var_node,
            TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
          if (kind == kTVMFFIDefRegionKindNone) {
            if (auto pv = GetRef<Var>(var_node).as<PrimVar>();
                pv.has_value() && inner_vars_.count(pv.value())) {
              std::ostringstream oss;
              oss << "Cannot lower access to thread-distributed fragment `"
                  << buffer->name
                  << "`: its elements are spread across CUDA threads, so the "
                     "non-parallel loop variable `"
                  << pv.value()
                  << "` cannot be used to address them safely (thread map: "
                  << loop_var_to_thread
                  << "). Use T.reduce_sum for reductions, T.Parallel for "
                     "elementwise access, or stage through shared memory to "
                     "change the layout.";
              conflict_msg = oss.str();
              return ffi::WalkResult::Interrupt();
            }
            return ffi::WalkResult::Skip();
          }
          return ffi::WalkResult::Advance();
        });
    if (conflict_msg.has_value()) {
      throw LayoutConflictException(*conflict_msg);
    }

    auto [input_size, forward_vars] = SplitLoopVars(loop_vars_);
    try {
      result = Fragment(input_size, forward_vars, {}, loop_var_to_thread,
                        src_layout->ReplicateExtent(), rep)
                   ->BindThreadRange(layout_args.thread_bounds);
    } catch (const Error &err) {
      std::ostringstream msg;
      msg << "Layout inference for buffer `" << buffer->name
          << "` failed inside `T.parallel` loop.";

      msg << "\nUnderlying TVM error: " << err.what();
      msg << "\nProblematic loop AST:\n " << root_;
      msg << "\nHint: ensure the loop extent divides the thread binding or "
             "adjust the fragment mapping.";
      LOG(FATAL) << msg.str() << SpanHintSuffix(buffer->loc);
    }
  }
  DLOG(INFO) << "[compute_loop_layout_from_buffer] ... and get "
             << result->DebugOutput() << '\n';
  return result;
}

Fragment
ParallelOpNode::ComputePlanCandidate(const LayoutInferArgs &layout_args) const {
  auto maybe_remapped_root_ = IfBufferRemapLoopGenerator::run(
      root_, layout_args.buffer_remap, layout_args.layout_map);
  int vector_size =
      GetVectorizeSize(maybe_remapped_root_, layout_args.analyzer,
                       layout_args.layout_map, /*defer_cast_constraints=*/true,
                       layout_args.target);
  if (layout_args.candidate_vector_size_limit > 0) {
    vector_size =
        std::min(vector_size, layout_args.candidate_vector_size_limit);
  }
  DLOG(INFO) << "[PlanLoopPartition] vector_size = " << vector_size << '\n';

  PrimExpr loop_total_size = IntImm::Int32(1);
  for (Optional<For> cur = root_; cur.has_value();
       cur = UnwrapSingleFor(cur.value()->body)) {
    loop_total_size =
        loop_total_size * (cur.value()->end - cur.value()->begin);
  }
  DLOG(INFO) << "[PlanLoopPartition] loop_total_size = " << loop_total_size
             << '\n';
  bool has_fragment_access = !indice_map_.empty();
  if (has_fragment_access) {
    while (!analyzer_.CanProve(
               tvm::floormod(loop_total_size,
                             layout_args.thread_bounds->extent *
                                 IntImm::Int32(vector_size)) ==
               IntImm::Int32(0)) &&
           vector_size > 1) {
      vector_size /= 2;
    }
  } else if (!root_->annotations.count(attr::kCoalescedWidth)) {
    vector_size = SelectMinPaddingVectorSize(vector_size, loop_total_size,
                                             layout_args.thread_bounds->extent,
                                             &analyzer_);
  }
  DLOG(INFO) << "[PlanLoopPartition] after adjust: vector_size = "
             << vector_size << '\n';

  // Check if coalesced_width is defined
  if (root_->annotations.count(attr::kCoalescedWidth)) {
    auto expected_opt =
        TryGetIntAnnotation(root_->annotations, attr::kCoalescedWidth);
    if (expected_opt.has_value()) {
      int64_t expected = *expected_opt;
      if (expected <= 0) {
        LOG(FATAL) << "coalesced_width must be a positive integer, but got "
                   << expected;
      }
      int64_t effective = std::min<int64_t>(expected, vector_size);
      while (vector_size % effective != 0)
        --effective;
      if (effective != expected) {
        LOG(WARNING)
            << "Requested coalesced_width=" << expected
            << " is incompatible with the geometry-supported vector width "
            << vector_size << "; using " << effective << " instead.";
      }
      vector_size = static_cast<int>(effective);
    } else {
      LOG(FATAL) << "coalesced_width should be an integer.";
    }
  }
  DLOG(INFO) << "[PlanLoopPartition] root_ = " << root_
             << " ############# vector_size = " << vector_size
             << ", thread_bounds = " << layout_args.thread_bounds << '\n';
  auto plan = PlanLoopPartition(root_, vector_size, layout_args.thread_bounds);
  DLOG(INFO) << "[PlanLoopPartition] candidate = " << plan->DebugOutput()
             << '\n';
  return plan;
}

void ParallelOpNode::BuildReplicationGuardsIfNeeded(
    const LayoutInferArgs &layout_args,
    const std::vector<tirx::TensorVar> &store_shared_global_buffers,
    const std::vector<tirx::TensorVar> &store_fragment_buffers,
    bool has_cross_thread_access,
    const std::vector<tirx::TensorVar> &const_index_fragment_buffer) const {
  if (prim::IsOne(loop_layout_->ReplicateExtent()))
    return;
  if (!has_cross_thread_access)
    return;

  if (!store_fragment_buffers.empty()) {
    bool replicate_is_from_dynamic_index_fragment = false;
    for (const auto &fragment : store_fragment_buffers) {
      if (!layout_args.layout_map.count(fragment)) {
        continue;
      }

      auto fragment_layout =
          layout_args.layout_map[fragment].as<Fragment>().value();
      if (prim::IsOne(fragment_layout->ReplicateExtent()))
        continue;

      if (analyzer_.CanProveEqual(fragment_layout->ReplicateExtent(),
                                  loop_layout_->ReplicateExtent()))
        continue;
      if (std::find(const_index_fragment_buffer.begin(),
                    const_index_fragment_buffer.end(),
                    fragment) == const_index_fragment_buffer.end()) {
        replicate_is_from_dynamic_index_fragment = true;
      }
    }

    if (!replicate_is_from_dynamic_index_fragment)
      return;

    ICHECK(store_shared_global_buffers.empty())
        << "Invalid layout: cannot have both fragment and shared store buffers "
           "in replicated loop layout.";
    return;
  } else {
    auto inv = loop_layout_->Inverse();
    Array<PrimExpr> fwd;
    for (size_t i = 0; i < loop_layout_->OutputDim(); i++)
      fwd.push_back(IntImm::Int32(0));
    fwd.push_back(predicate_thread_var_ - layout_args.thread_bounds->begin);
    auto rep = inv->Forward(fwd).back();
    AddPredicate(prim::EQ(rep, MakeZero(rep.ty())));
  }
}

Fragment
ParallelOpNode::ChooseBestCandidate(const Fragment &candidate_from_buffer,
                                    const Fragment &candidate_from_plan,
                                    const LayoutInferArgs &layout_args) const {
  Array<PrimExpr> vars = LoopVarExprs(loop_vars_);
  auto contains = [&](const Fragment &big, const Fragment &small) {
    return ProveFragmentContains(small, big, vars, vars, analyzer_);
  };

  bool buf_ok =
      ValidateCandidateAgainstFragments(candidate_from_buffer, layout_args);
  bool plan_ok =
      ValidateCandidateAgainstFragments(candidate_from_plan, layout_args);

  if (buf_ok && !plan_ok) {
    DLOG(INFO)
        << "[FreeInfer] prefer compute_from_buffer (only valid candidate).";
    return candidate_from_buffer;
  }
  if (plan_ok && !buf_ok) {
    DLOG(INFO)
        << "[FreeInfer] prefer PlanLoopPartition (only valid candidate).";
    return candidate_from_plan;
  }
  if (!(buf_ok && plan_ok)) {
    return candidate_from_buffer;
  }

  {
    bool buf_thread_index =
        HasThreadDependentFragmentIndex(candidate_from_buffer, layout_args);
    bool plan_thread_index =
        HasThreadDependentFragmentIndex(candidate_from_plan, layout_args);
    if (buf_thread_index != plan_thread_index) {
      return buf_thread_index ? candidate_from_plan : candidate_from_buffer;
    }
  }

  bool buf_contains_plan = contains(candidate_from_buffer, candidate_from_plan);
  bool plan_contains_buf = contains(candidate_from_plan, candidate_from_buffer);

  auto rep_buf = candidate_from_buffer->ReplicateExtent();
  auto rep_plan = candidate_from_plan->ReplicateExtent();

  if (buf_contains_plan && !plan_contains_buf) {
    return candidate_from_plan;
  }
  if (plan_contains_buf && !buf_contains_plan) {
    return candidate_from_buffer;
  }
  if (analyzer_.CanProve(rep_plan <= rep_buf)) {
    return candidate_from_plan;
  }
  return candidate_from_buffer;
}

FragmentThreadIndexProbe::FragmentThreadIndexProbe(
    const Fragment &loop_layout, const LoopVarRanges &loop_vars,
    AnalyzerContext *analyzer)
    : thread_var_("__tl_candidate_thread", PrimType::Int(32)),
      analyzer_(analyzer) {
  if (!loop_layout.defined() || loop_layout->InputDim() != loop_vars.size()) {
    return;
  }
  Array<PrimExpr> partition_vars;
  for (size_t i = 0; i < loop_layout->OutputDim(); ++i) {
    PrimVar coord("__tl_candidate_i" + std::to_string(i), PrimType::Int(32));
    analyzer->Bind(coord, Range::FromMinExtent(IntImm::Int32(0),
                                               loop_layout->OutputShape()[i]));
    partition_vars.push_back(coord);
  }
  partition_vars.push_back(thread_var_);
  if (auto tr = loop_layout->ThreadRange()) {
    analyzer->Bind(thread_var_,
                   Range::FromMinExtent(tr.value()->begin, tr.value()->extent));
  } else {
    analyzer->Bind(
        thread_var_,
        Range::FromMinExtent(IntImm::Int32(0), loop_layout->ThreadExtent()));
  }

  Array<PrimExpr> recovered_indices;
  try {
    auto inv_loop = loop_layout->InverseWithLevel().first;
    recovered_indices = inv_loop->Forward(partition_vars);
  } catch (const std::exception &) {
    return;
  }

  for (size_t i = 0; i < loop_vars.size(); ++i) {
    loop_var_map_.Set(loop_vars[i].first, recovered_indices[i]);
  }
  if (auto tr = loop_layout->ThreadRange()) {
    thread_offset_map_.Set(thread_var_, thread_var_ - tr.value()->begin);
    has_thread_offset_ = true;
  }
  valid_ = true;
}

bool FragmentThreadIndexProbe::AccessUsesThread(
    const Array<PrimExpr> &access_indices,
    const Fragment &fragment_layout) const {
  if (!valid_ || !fragment_layout.defined()) {
    return false;
  }
  Array<PrimExpr> indices;
  indices.reserve(access_indices.size());
  for (const PrimExpr &index : access_indices) {
    PrimExpr sub = SubstituteMap(index, loop_var_map_);
    if (has_thread_offset_) {
      sub = SubstituteMap(sub, thread_offset_map_);
    }
    indices.push_back(std::move(sub));
  }
  Array<PrimExpr> physical_indices = fragment_layout->Forward(indices);
  for (const auto &index : physical_indices) {
    PrimExpr simplified = analyzer_->Simplify(index);
    if (UsesVar(simplified, [&](const VarObj *var_node) {
          return var_node == thread_var_.get();
        })) {
      return true;
    }
  }
  return false;
}

bool ParallelOpNode::HasThreadDependentFragmentIndex(
    const Fragment &candidate, const LayoutInferArgs &layout_args) const {
  FragmentThreadIndexProbe probe(candidate, loop_vars_, &analyzer_);
  if (!probe.valid()) {
    return false;
  }
  for (const auto &buffer : access_order_) {
    if (!IsFragmentBuffer(buffer) || !layout_args.layout_map.count(buffer)) {
      continue;
    }
    auto fragment_layout = layout_args.layout_map[buffer].as<Fragment>();
    if (!fragment_layout.has_value()) {
      continue;
    }
    if (probe.AccessUsesThread(GetAccessInfo(buffer).indices,
                               fragment_layout.value())) {
      return true;
    }
  }
  return false;
}

} // namespace tl
} // namespace tvm
