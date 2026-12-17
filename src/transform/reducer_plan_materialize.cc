/*!
 * \file reducer_plan_materialize.cc
 * \brief Plan physical storage/communication for reducer v2 epochs and
 *        materialize the first-class reducer ops into ordinary TIRx IR.
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/iter_affine_map.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../config.h"
#include "../layout/layout.h"
#include "../layout/utils.h"
#include "../op/builtin.h"
#include "../op/copy.h"
#include "../op/fill.h"
#include "../op/reducer.h"
#include "../op/utils.h"
#include "backend/common/op/reduce.h"
#include "op/tl_ops.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/memory_scope.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

Array<Var> EmptyMultiplicityBodyParams(const CallObj *) { return {}; }

void ValidateMultiplicityRegion(const RegionStmtObj *region) {
  TVM_FFI_CHECK(region->result_vars.empty(), ValueError)
      << region->op->name << " expects no result variables";
}

const Op &ParallelMultiplicityOp() {
  static const Op op = Op::Get(attr::kParallelMultiplicity);
  return op;
}

/*! \brief Build a tl.region(...) call over the full extent of `buffer`. */
Expr MakeFullRegionCall(const TensorVar &buffer, int access_mask) {
  Array<PrimExpr> zeros;
  zeros.reserve(buffer.shape().size());
  for (size_t i = 0; i < buffer.shape().size(); ++i) {
    zeros.push_back(IntImm::Int32(0));
  }
  Array<Expr> args;
  args.push_back(TensorLoad(buffer, zeros));
  args.push_back(IntImm::Int32(access_mask));
  for (const auto &extent : buffer.shape()) {
    args.push_back(extent);
  }
  return Call(PtrType::VoidPtrType(), region(), std::move(args));
}

Optional<TensorVar> TryExtractRegionTensor(const Expr &arg) {
  if (const auto *reg = arg.as<TensorRegionObj>()) {
    return reg->source.as<TensorVar>();
  }
  if (const auto *call = arg.as<CallObj>()) {
    if (call->op.same_as(region()) && !call->args.empty()) {
      if (const auto *load = call->args[0].as<TensorLoadObj>()) {
        return load->source.as<TensorVar>();
      }
    }
  }
  if (const auto *load = arg.as<TensorLoadObj>()) {
    return load->source.as<TensorVar>();
  }
  return std::nullopt;
}

TensorVar ExtractRegionTensor(const Expr &arg) {
  auto tv = TryExtractRegionTensor(arg);
  ICHECK(tv.has_value())
      << "expected a tl.region / TensorRegion argument wrapping a tensor, got "
      << arg;
  return tv.value();
}

// ---------------------------------------------------------------------------
// Phase A: epoch collection
// ---------------------------------------------------------------------------

struct UpdateSite {
  Fragment loop_layout;
  Array<PrimVar> loop_vars;
  Array<PrimExpr> indices;
  PrimExpr value{ffi::UnsafeInit{}};
  Array<PrimVar> serial_vars;
  Array<PrimExpr> serial_extents;
};

struct EpochInfo {
  Optional<TensorVar> buffer;
  ReducerV2OpType op{ReducerV2OpType::kSum};
  Optional<PrimExpr> seed;
  int64_t thread_extent{-1};
  int64_t thread_min{0};
  std::vector<UpdateSite> updates;
  Optional<TensorVar> dst;
  int64_t batch{1};
  bool analyzable{true};
};

class ReducerEpochCollector : public StmtExprVisitorWithConstraintContext {
public:
  using StmtExprVisitorWithConstraintContext::Visit;
  using StmtExprVisitorWithConstraintContext::Visit_;

  std::unordered_map<const VarObj *, EpochInfo> epochs_;

  void Collect(const tirx::Function &f) { Visit(f->body); }

private:
  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (auto anno = op->attrs->dict.Get(attr::kReducerInfoV2)) {
      auto map = anno.value().as<Map<Var, Map<String, Any>>>();
      ICHECK(map) << "malformed reducer_info_v2 annotation";
      for (const auto &[var, info] : map.value()) {
        EpochInfo &epoch = epochs_[var.get()];
        epoch.op = ParseReducerV2OpType(info.Get("op").value().cast<String>());
      }
    }
    auto prev_thread_var = thread_var_;
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2 &&
        !op->body_params.empty()) {
      if (const auto *tag = op->args[0].as<StringImmObj>()) {
        if (tag->value == "threadIdx.x") {
          if (auto pv = op->body_params[0].as<PrimVar>()) {
            thread_var_ = pv.value();
          }
        }
      }
    }
    auto intr = StmtExprVisitorWithConstraintContext::Visit_(op);
    thread_var_ = prev_thread_var;
    return intr;
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (auto tv = op->var.as<TensorVar>()) {
      if (IsReducerV2Buffer(tv.value())) {
        epochs_[tv.value().get()].buffer = tv.value();
      }
    }
    return StmtExprVisitorWithConstraintContext::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    if (op->kind == ForKind::kParallel &&
        op->annotations.count(tl::attr::kParallelLoopLayout)) {
      auto prev_layout = cur_loop_layout_;
      auto prev_vars = cur_loop_vars_;
      cur_loop_layout_ = op->annotations.Get(tl::attr::kParallelLoopLayout)
                             .value()
                             .as_or_throw<Fragment>();
      // Gather the consecutive parallel nest the annotation covers.
      Array<PrimVar> vars;
      const ForObj *cur = op;
      while (true) {
        vars.push_back(cur->var);
        if (cur->body->size() == 1) {
          if (const auto *inner = cur->body[0].as<ForObj>();
              inner != nullptr && inner->kind == ForKind::kParallel) {
            cur = inner;
            continue;
          }
        }
        break;
      }
      cur_loop_vars_ = std::move(vars);
      auto prev_serial_vars = cur_serial_vars_;
      auto prev_serial_extents = cur_serial_extents_;
      cur_serial_vars_.clear();
      cur_serial_extents_.clear();
      auto intr = StmtExprVisitorWithConstraintContext::Visit_(op);
      cur_loop_layout_ = prev_layout;
      cur_loop_vars_ = prev_vars;
      cur_serial_vars_ = prev_serial_vars;
      cur_serial_extents_ = prev_serial_extents;
      return intr;
    }
    if (op->kind == ForKind::kDefault && cur_loop_layout_.has_value()) {
      cur_serial_vars_.push_back(op->var);
      cur_serial_extents_.push_back(
          Range::GetExtentFromBeginEnd(op->begin, op->end));
      auto intr = StmtExprVisitorWithConstraintContext::Visit_(op);
      cur_serial_vars_.pop_back();
      cur_serial_extents_.pop_back();
      return intr;
    }
    return StmtExprVisitorWithConstraintContext::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(ReducerInitOp::Get())) {
      if (EpochInfo *epoch = FindEpoch(op->args[0])) {
        if (op->args.size() >= 2) {
          epoch->seed = op->args[1].as_or_throw<PrimExpr>();
        }
        analyzer_->SyncConstraintContext(this->constraints);
        if (thread_var_.has_value() &&
            analyzer_->const_int_bound.IsBound(thread_var_.value())) {
          auto bound = analyzer_->const_int_bound(thread_var_.value());
          if (bound->min_value != sym::ConstIntBoundObj::kNegInf &&
              bound->max_value != sym::ConstIntBoundObj::kPosInf) {
            epoch->thread_min = bound->min_value;
            epoch->thread_extent = bound->max_value - bound->min_value + 1;
          } else {
            epoch->analyzable = false;
          }
        } else {
          epoch->analyzable = false;
        }
      }
      return std::nullopt;
    }
    if (op->op.same_as(reducer_update())) {
      const auto *load = op->args[0].as<TensorLoadObj>();
      const VarObj *var = load != nullptr ? load->source.as<VarObj>() : nullptr;
      auto it = var != nullptr ? epochs_.find(var) : epochs_.end();
      if (it != epochs_.end()) {
        EpochInfo *epoch = &it->second;
        if (cur_loop_layout_.has_value()) {
          ReducerUpdateArgs update = ParseReducerUpdate(op);
          epoch->updates.push_back(UpdateSite{
              cur_loop_layout_.value(), cur_loop_vars_, update.indices,
              update.value, cur_serial_vars_, cur_serial_extents_});
        } else {
          epoch->analyzable = false;
        }
      }
      return std::nullopt;
    }
    if (op->op.same_as(FinalizeReducerV2Op::Get())) {
      if (EpochInfo *epoch = FindEpoch(op->args[0])) {
        if (auto dst_tv = TryExtractRegionTensor(op->args[1])) {
          epoch->dst = dst_tv.value();
        }
        auto annos = GetCallAnnotations(op);
        if (auto batch = TryGetIntAnnotation(annos, "batch")) {
          epoch->batch = *batch;
        }
      }
      return std::nullopt;
    }
    return StmtExprVisitorWithConstraintContext::Visit_(op);
  }

  EpochInfo *FindEpoch(const Expr &region_arg) {
    if (auto tv = TryExtractRegionTensor(region_arg)) {
      auto it = epochs_.find(tv.value().get());
      if (it != epochs_.end()) {
        return &it->second;
      }
    }
    return nullptr;
  }

  sym::Analyzer analyzer_;
  Optional<PrimVar> thread_var_;
  Optional<Fragment> cur_loop_layout_;
  Array<PrimVar> cur_loop_vars_;
  Array<PrimVar> cur_serial_vars_;
  Array<PrimExpr> cur_serial_extents_;
};

// ---------------------------------------------------------------------------
// Phase B: narrow-plan analysis
// ---------------------------------------------------------------------------

struct NarrowDecision {
  Fragment storage_layout;
  std::vector<std::pair<int, int>> steps;
  bool override_dst_layout{false};
  std::vector<TensorVar> override_chain;
  bool packed{false};
  Optional<PrimVar> pack_lane_var;
  Fragment packed_layout;
};

struct BufferUseCensus {
  int64_t loads{0};
  int64_t stores{0};
  int64_t finalize_dst{0};
  int64_t copy_src{0};
  int64_t copy_dst{0};
};

struct CopyEdge {
  const VarObj *src{nullptr};
  const VarObj *dst{nullptr};
  bool dst_global{false};
  bool dst_fragment{false};
  Optional<TensorVar> dst_buffer;
};

struct UseGraph {
  std::unordered_map<const VarObj *, BufferUseCensus> census;
  std::vector<CopyEdge> copies;
};

bool CollectOverrideChain(const VarObj *root, const UseGraph &graph,
                          std::vector<TensorVar> *chain) {
  std::unordered_set<const VarObj *> visited;
  std::function<bool(const VarObj *)> visit = [&](const VarObj *var) -> bool {
    if (!visited.insert(var).second) {
      return false;
    }
    auto it = graph.census.find(var);
    BufferUseCensus c =
        it == graph.census.end() ? BufferUseCensus{} : it->second;
    bool is_root = (var == root);
    if (c.stores != 0) {
      return false;
    }
    if (is_root ? (c.finalize_dst != 1 || c.copy_dst != 0)
                : (c.finalize_dst != 0 || c.copy_dst != 1)) {
      return false;
    }
    if (c.loads != c.copy_src + c.copy_dst + (is_root ? c.finalize_dst : 0)) {
      return false;
    }
    for (const CopyEdge &edge : graph.copies) {
      if (edge.src != var) {
        continue;
      }
      if (edge.dst_global) {
        continue;
      }
      if (!edge.dst_fragment || !edge.dst_buffer.has_value()) {
        return false;
      }
      if (!visit(edge.dst)) {
        return false;
      }
      chain->push_back(edge.dst_buffer.value());
    }
    return true;
  };
  return visit(root);
}

std::optional<std::vector<std::pair<TensorVar, Fragment>>>
TryWideFinalizeDstOverride(const EpochInfo &epoch,
                           const LayoutMap &known_layouts,
                           const UseGraph &use_graph) {
  if (!epoch.dst.has_value() || !IsFragmentBuffer(epoch.dst.value()) ||
      epoch.thread_extent <= 0) {
    return std::nullopt;
  }
  const TensorVar &dst = epoch.dst.value();
  if (!known_layouts.count(dst)) {
    return std::nullopt;
  }
  std::vector<TensorVar> chain;
  if (!CollectOverrideChain(dst.get(), use_graph, &chain)) {
    return std::nullopt;
  }
  std::vector<std::pair<TensorVar, Fragment>> entries;
  auto add_entry = [&](const TensorVar &buffer) -> bool {
    for (const auto &dim : buffer.shape()) {
      if (!AsConstInt(dim).has_value()) {
        return false;
      }
    }
    Fragment layout = Fragment::FullyReplicated(
        buffer.shape(), IntImm::Int32(epoch.thread_extent));
    if (epoch.thread_min != 0) {
      layout = layout->BindThreadRange(Range::FromMinExtent(
          IntImm::Int32(epoch.thread_min), IntImm::Int32(epoch.thread_extent)));
    }
    entries.emplace_back(buffer, layout);
    return true;
  };
  if (!add_entry(dst)) {
    return std::nullopt;
  }
  for (const TensorVar &staged : chain) {
    if (!add_entry(staged)) {
      return std::nullopt;
    }
  }
  return entries;
}

std::optional<NarrowDecision>
DeriveNarrowLowering(const EpochInfo &epoch, const PartialFragment &partial,
                     const LayoutMap &known_layouts, const UseGraph &use_graph,
                     AnalyzerContext *analyzer, std::string *reason) {
  auto fail = [&](const std::string &why) -> std::optional<NarrowDecision> {
    *reason = why;
    return std::nullopt;
  };
  const TensorVar &buffer = epoch.buffer.value();

  NarrowDecision decision;
  decision.storage_layout = partial.AsPostCollective();
  decision.steps = partial->CombineSteps();

  const Fragment &storage = decision.storage_layout;
  PrimType dtype = buffer.dtype();
  if (epoch.updates.size() == 1 && epoch.analyzable &&
      (dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
       dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) &&
      storage->OutputDim() == 1) {
    const UpdateSite &site = epoch.updates.front();
    size_t ndim = site.loop_vars.size();
    Optional<PrimVar> lane_var;
    if (!site.serial_vars.empty()) {
      auto extent =
          AsConstInt(site.serial_extents[site.serial_extents.size() - 1]);
      if (extent.has_value() && *extent >= 2 && *extent % 2 == 0) {
        lane_var = site.serial_vars[site.serial_vars.size() - 1];
      }
    }
    if (!lane_var.has_value() && ndim > 0) {
      ReducerUpdateSiteHint hint{site.loop_layout, site.loop_vars, site.indices,
                                 site.value};
      ReducerSiteAnalysis analysis =
          AnalyzeReducerUpdateSite(hint, buffer.shape(), epoch.thread_extent,
                                   epoch.thread_min, analyzer);
      if (analysis.narrow_eligible && !analysis.is_output_dim[ndim - 1] &&
          analysis.iter_sum.has_value()) {
        auto extent = AsConstInt(site.loop_layout->InputShape()[ndim - 1]);
        if (extent.has_value()) {
          int64_t thread_multiplicity = 1;
          bool bit0_serial = true;
          auto inner_steps = backend::reduce::CollectThreadReduceSteps(
              analysis.iter_sum.value(), site.loop_layout->InputVar(ndim - 1));
          for (const auto &step : inner_steps) {
            thread_multiplicity *= step.extent;
            if (step.lower_factor % 2 != 0) {
              bit0_serial = false;
            }
          }
          int64_t run = *extent / thread_multiplicity;
          if (bit0_serial && run >= 2 && run % 2 == 0) {
            lane_var = site.loop_vars[ndim - 1];
          }
        }
      }
    }
    if (lane_var.has_value()) {
      Array<PrimVar> packed_vars = MakeLayoutVars(buffer.shape().size() + 1);
      PrimVar packed_rep = MakeReplicateVar();
      Array<PrimExpr> slot_args;
      slot_args.reserve(buffer.shape().size());
      for (size_t d = 0; d < buffer.shape().size(); ++d) {
        slot_args.push_back(packed_vars[d]);
      }
      Array<PrimExpr> fwd_index = storage->Forward(slot_args);
      PrimExpr fwd_thread = storage->ForwardThread(slot_args, packed_rep);
      PrimExpr lane = packed_vars[buffer.shape().size()];
      Array<PrimExpr> packed_shape = buffer.shape();
      packed_shape.push_back(IntImm::Int32(2));
      Fragment packed_frag(packed_shape, packed_vars,
                           {fwd_index[0] * IntImm::Int32(2) + lane}, fwd_thread,
                           storage->ReplicateExtent(), packed_rep);
      if (auto tr = storage->ThreadRange()) {
        packed_frag = packed_frag->BindThreadRange(tr.value());
      }
      decision.packed_layout = std::move(packed_frag);
      decision.packed = true;
      decision.pack_lane_var = lane_var.value();
    }
  }

  if (epoch.dst.has_value()) {
    const TensorVar &dst = epoch.dst.value();
    if (auto dst_layout = known_layouts.Get(dst)) {
      auto dst_frag = dst_layout.value().as<Fragment>();
      if (!dst_frag.has_value()) {
        return fail("destination has a non-fragment layout");
      }
      auto guard = analyzer->WithScope();
      Array<PrimVar> idx_vars = MakeLayoutVars(buffer.shape().size());
      Array<PrimExpr> element_indices;
      element_indices.reserve(idx_vars.size());
      for (size_t d = 0; d < buffer.shape().size(); ++d) {
        PrimVar placeholder = idx_vars[d];
        analyzer->Bind(
            placeholder,
            Range::FromMinExtent(IntImm::Int32(0), buffer.shape()[d]),
            /*allow_override=*/true);
        element_indices.push_back(placeholder);
      }
      if (!ProveFragmentContains(dst_frag.value(), decision.storage_layout,
                                 element_indices, element_indices, *analyzer)) {
        std::vector<TensorVar> chain;
        if (CollectOverrideChain(dst.get(), use_graph, &chain)) {
          decision.override_dst_layout = true;
          decision.override_chain = std::move(chain);
        } else {
          return fail(
              "destination layout is not covered by the induced layout");
        }
      }
    }
  }

  return decision;
}

// ---------------------------------------------------------------------------
// Phase C: materialization
// ---------------------------------------------------------------------------

struct Plan {
  TensorVar old_buffer{ffi::UnsafeInit{}};
  TensorVar new_buffer{ffi::UnsafeInit{}};
  Fragment layout;
  ReducerV2OpType op{ReducerV2OpType::kSum};
  Optional<PrimExpr> seed;
  Optional<TensorVar> seed_buffer;
  bool narrow{false};
  std::vector<std::pair<int, int>> steps;
  bool packed{false};
  Optional<TensorVar> packed_buffer;
  Fragment packed_layout;
  Optional<PrimVar> pack_lane_var;
};

class ReducerPlanAndMaterializeRewriter
    : public StmtExprMutatorWithConstraintContext {
public:
  using StmtExprMutatorWithConstraintContext::Mutate;
  using StmtExprMutatorWithConstraintContext::Mutate_;

  static tirx::Function Substitute(tirx::Function f) {
    // Phase A: collect epochs.
    auto collector = ffi::make_object<ReducerEpochCollector>();
    collector->Collect(f);
    if (collector->epochs_.empty()) {
      return f;
    }

    // Collect known layout maps and per-buffer use census.
    LayoutMap known_layouts;
    UseGraph use_graph;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        f->body,
        [&](const RegionStmtObj *region_stmt)
            -> ffi::Expected<ffi::WalkResult> {
          if (auto anno = region_stmt->attrs->dict.Get(tl::attr::kLayoutMap)) {
            if (auto as_map = anno.value().as<LayoutMap>()) {
              for (const auto &[buffer, layout] : as_map.value()) {
                known_layouts.Set(buffer, layout);
              }
            }
          }
          return ffi::WalkResult::Advance();
        },
        [&](const TensorLoadObj *load) -> ffi::Expected<ffi::WalkResult> {
          if (const auto *v = load->source.as<VarObj>()) {
            use_graph.census[v].loads++;
          }
          return ffi::WalkResult::Advance();
        },
        [&](const TensorStoreObj *store) -> ffi::Expected<ffi::WalkResult> {
          if (const auto *v = store->dest.as<VarObj>()) {
            use_graph.census[v].stores++;
          }
          return ffi::WalkResult::Advance();
        },
        [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
          auto is_tile_copy = [](const CallObj *c) {
            if (c->op.same_as(Copy::Get())) {
              return true;
            }
            if (!c->op.as<OpObj>()) {
              return false;
            }
            TileOperator tile_op = ParseOperator(GetRef<Call>(c));
            const CopyNode *copy = tile_op.as<CopyNode>();
            return copy != nullptr &&
                   copy->type_index() != CopyNode::RuntimeTypeIndex();
          };
          if (is_tile_copy(call) && call->args.size() >= 2) {
            auto src = TryExtractRegionTensor(call->args[0]);
            auto dst = TryExtractRegionTensor(call->args[1]);
            if (src.has_value() && dst.has_value()) {
              use_graph.census[src.value().get()].copy_src++;
              use_graph.census[dst.value().get()].copy_dst++;
              use_graph.copies.push_back(
                  CopyEdge{src.value().get(), dst.value().get(),
                           IsGlobalBuffer(dst.value()),
                           IsFragmentBuffer(dst.value()), dst.value()});
            }
          } else if (call->op.same_as(FinalizeReducerV2Op::Get()) &&
                     call->args.size() >= 2) {
            if (auto dst = TryExtractRegionTensor(call->args[1])) {
              use_graph.census[dst.value().get()].finalize_dst++;
            }
          }
          return ffi::WalkResult::Advance();
        });

    // Phase B: decide a physical plan per epoch and build Plan objects up front
    // so flat Bind(old_tv, alloc_tensor(...)) statements can be rewritten on
    // arrival in Phase C.
    AnalyzerContext analyzer;
    auto rewriter = ffi::make_object<ReducerPlanAndMaterializeRewriter>();
    rewriter->known_layouts_ = known_layouts;

    for (const auto &[var, epoch] : collector->epochs_) {
      if (!epoch.buffer.has_value()) {
        continue;
      }
      const TensorVar &old_buffer = epoch.buffer.value();
      std::string reason;
      std::optional<NarrowDecision> decision;
      const PartialFragmentNode *partial = nullptr;
      Optional<PartialFragment> partial_ref;
      if (auto partial_entry = known_layouts.Get(old_buffer)) {
        partial_ref = partial_entry.value().as<PartialFragment>();
        ICHECK(partial_ref.has_value()) << "reducer `" << old_buffer->name
                                        << "` carries a non-partial layout: "
                                        << partial_entry.value()->DebugOutput();
        partial = partial_ref.value().get();
      }
      bool node_narrow = false;
      if (partial == nullptr) {
        reason = "no solved partial layout for this epoch";
      } else {
        auto combine = AsConstInt(partial->CombineSize());
        auto rep = AsConstInt(partial->ReplicateExtent());
        ICHECK(combine.has_value() && rep.has_value())
            << "reducer `" << old_buffer->name
            << "` carries a non-constant partial decomposition: "
            << partial->DebugOutput();
        bool full_participant = (*combine == *rep) &&
                                (*rep == epoch.thread_extent) &&
                                partial->IsCompletedReplicated();
        node_narrow = !full_participant;
        if (!node_narrow) {
          reason = "FullParticipant partial (wide fallback)";
        }
      }
      if (node_narrow) {
        decision =
            DeriveNarrowLowering(epoch, partial_ref.value(), known_layouts,
                                 use_graph, &analyzer, &reason);
        if (!decision.has_value()) {
          DLOG(INFO) << "[ReducerPlan] narrow partial of `" << old_buffer->name
                     << "` demoted to the wide plan: " << reason;
        }
      }

      bool verbose = tl_config::ReducerPlanVerboseEnabled();
      Plan plan;
      plan.old_buffer = old_buffer;
      plan.op = epoch.op;

      if (epoch.seed.has_value()) {
        TensorType seed_ty({IntImm::Int32(1)}, old_buffer.dtype(),
                           memory_scope::Local(),
                           old_buffer.ty()->data_alignment);
        TensorVar seed_tv(std::string(old_buffer->name) + "_seed", seed_ty,
                          old_buffer->loc);
        plan.seed_buffer = seed_tv;
        plan.seed = TensorLoad(seed_tv, {IntImm::Int32(0)});
      }

      if (decision.has_value()) {
        std::string msg = "[ReducerPlan] `" + std::string(old_buffer->name) +
                          "`: narrow plan, ";
        if (decision->steps.empty()) {
          msg += "no collective";
        } else {
          for (const auto &[rt, s] : decision->steps) {
            msg += "AllReduce<" + std::to_string(rt) + "," + std::to_string(s) +
                   "> ";
          }
        }
        if (decision->packed) {
          msg += ", packed lanes";
        }
        if (verbose) {
          LOG(INFO) << msg;
        } else {
          DLOG(INFO) << msg;
        }

        plan.narrow = true;
        plan.layout = decision->storage_layout;
        plan.steps = decision->steps;
        plan.packed = decision->packed;
        plan.packed_layout = decision->packed_layout;
        plan.pack_lane_var = decision->pack_lane_var;

        if (decision->override_dst_layout && epoch.dst.has_value()) {
          DLOG(INFO) << "[ReducerOverride] narrow dst chain of `"
                     << old_buffer->name << "` re-layouted ("
                     << decision->override_chain.size() + 1 << " buffer(s))";
          rewriter->extra_layout_entries_.Set(epoch.dst.value(),
                                              decision->storage_layout);
          for (const TensorVar &staged : decision->override_chain) {
            rewriter->extra_layout_entries_.Set(staged,
                                                decision->storage_layout);
          }
        }
      } else {
        auto wide_override =
            TryWideFinalizeDstOverride(epoch, known_layouts, use_graph);
        if (wide_override.has_value()) {
          for (const auto &[buffer, layout] : *wide_override) {
            auto existing = known_layouts.Get(buffer);
            if (!existing.has_value() ||
                !layout->IsEqual(existing.value().get())) {
              DLOG(INFO) << "[ReducerOverride] wide dst chain member `"
                         << buffer->name << "` re-layouted to "
                         << layout->DebugOutput();
            }
            rewriter->extra_layout_entries_.Set(buffer, layout);
          }
        }
        std::string msg =
            "[ReducerPlan] `" + std::string(old_buffer->name) +
            "`: wide plan (FullParticipant); narrow rejected: " + reason;
        if (wide_override.has_value()) {
          msg += "; unconstrained finalize destination re-layouted to "
                 "participant-wide replication";
        }
        if (verbose) {
          LOG(INFO) << msg;
        } else {
          DLOG(INFO) << msg;
        }

        ICHECK_GT(epoch.thread_extent, 0)
            << "reducer_init: threadIdx.x bounds are unknown for `"
            << old_buffer->name << "`";
        static constexpr int64_t kMaxWidePlanSlots = 256;
        int64_t slots = 1;
        for (const PrimExpr &extent : old_buffer.shape()) {
          auto p = AsConstInt(extent);
          ICHECK(p.has_value())
              << "reducer shape must be compile-time constant, got "
              << old_buffer.shape();
          slots *= *p;
        }
        ICHECK_LE(slots, kMaxWidePlanSlots)
            << "reducer `" << old_buffer << "` needs " << slots
            << " per-thread partial slots under the FullParticipant baseline, "
               "exceeding the current policy limit of "
            << kMaxWidePlanSlots
            << "; split the reduction into tiles or use T.reduce_* per tile.";
        Fragment wide_layout = Fragment::FullyReplicated(
            old_buffer.shape(), IntImm::Int32(epoch.thread_extent));
        if (epoch.thread_min != 0) {
          wide_layout = wide_layout->BindThreadRange(
              Range::FromMinExtent(IntImm::Int32(epoch.thread_min),
                                   IntImm::Int32(epoch.thread_extent)));
        }
        plan.layout = std::move(wide_layout);
      }

      TensorType frag_ty(old_buffer.shape(), old_buffer.dtype(),
                         memory_scope::LocalFragment(),
                         old_buffer.ty()->data_alignment,
                         old_buffer.ty()->layout, old_buffer.ty()->loc);
      plan.new_buffer = TensorVar(old_buffer->name, frag_ty, old_buffer->loc);
      if (plan.packed) {
        Array<PrimExpr> packed_shape = old_buffer.shape();
        packed_shape.push_back(IntImm::Int32(2));
        TensorType packed_ty(packed_shape, old_buffer.dtype(),
                             memory_scope::LocalFragment(),
                             old_buffer.ty()->data_alignment);
        plan.packed_buffer = TensorVar(std::string(old_buffer->name) + "_pk",
                                       packed_ty, old_buffer->loc);
      }
      rewriter->plans_.emplace(var, std::move(plan));
    }

    // Phase C: materialize.
    auto new_body = rewriter->Mutate(f->body, InplaceMode::kDisallow)
                        .ValueOrUnchanged(f->body);
    if (!new_body.same_as(f->body)) {
      f.CopyOnWrite()->body = SeqStmt(std::move(new_body));
    }
    return f;
  }

private:
  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    Array<Stmt> new_seq;
    bool changed = false;
    for (const Stmt &stmt : op->seq) {
      // Rewrite Bind(old_reducer_tv, alloc_tensor(...)) into the materialized
      // fragment (and optional packed/seed) allocations.
      if (const auto *bind = stmt.as<BindObj>()) {
        auto it = plans_.find(bind->var.get());
        if (it != plans_.end()) {
          const Plan &plan = it->second;
          new_seq.push_back(
              MakeAllocTensorStmt(plan.new_buffer, {}, bind->loc));
          region_added_layouts_.back().emplace_back(plan.new_buffer,
                                                    plan.layout);
          if (plan.packed && plan.packed_buffer.has_value()) {
            new_seq.push_back(
                MakeAllocTensorStmt(plan.packed_buffer.value(), {}, bind->loc));
            region_added_layouts_.back().emplace_back(
                plan.packed_buffer.value(), plan.packed_layout);
          }
          if (plan.seed_buffer.has_value()) {
            new_seq.push_back(
                MakeAllocTensorStmt(plan.seed_buffer.value(), {}, bind->loc));
          }
          changed = true;
          continue;
        }
      }
      auto res = Mutate(stmt, InplaceMode::kDisallow);
      if (!res.UnchangedOrSameAs(stmt)) {
        changed = true;
      }
      Stmt mutated = std::move(res).ValueOrUnchanged(stmt);
      if (const auto *nested = mutated.as<SeqStmtObj>()) {
        for (const Stmt &s : nested->seq) {
          new_seq.push_back(s);
        }
      } else {
        new_seq.push_back(std::move(mutated));
      }
    }
    if (!changed) {
      return ffi::Unchanged();
    }
    return SeqStmt(std::move(new_seq), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    region_added_layouts_.emplace_back();

    SeqStmt new_body =
        Mutate(op->body, InplaceMode::kDisallow).ValueOrUnchanged(op->body);
    auto added = std::move(region_added_layouts_.back());
    region_added_layouts_.pop_back();

    Map<String, Any> new_dict = op->attrs->dict;
    bool attrs_changed = false;

    bool has_layout_map = new_dict.count(tl::attr::kLayoutMap) > 0;
    LayoutMap layout_map;
    if (auto layout_anno = new_dict.Get(tl::attr::kLayoutMap)) {
      auto as_map = layout_anno.value().as<LayoutMap>();
      ICHECK(as_map.has_value())
          << "kLayoutMap must be TensorVar-keyed after LayoutInference";
      layout_map = as_map.value();
    }

    bool layout_changed = false;
    for (const auto &[buf, frag] : added) {
      layout_map.Set(buf, frag);
      layout_changed = true;
    }

    // Apply destination overrides and planner-assigned layouts on EVERY block
    // that carries kLayoutMap (or owns the allocation).
    if (has_layout_map || !added.empty()) {
      for (const auto &[buffer, layout] : extra_layout_entries_) {
        if (layout_map.count(buffer)) {
          if (!layout_map[buffer].same_as(layout)) {
            layout_map.Set(buffer, layout);
            layout_changed = true;
          }
        } else if (op->op.same_as(tl::region_op::kernel_root())) {
          layout_map.Set(buffer, layout);
          layout_changed = true;
        }
      }
      Array<TensorVar> consumed;
      for (const auto &[buffer, layout] : layout_map) {
        (void)layout;
        if (IsReducerV2Buffer(buffer)) {
          consumed.push_back(buffer);
        }
      }
      for (const TensorVar &buffer : consumed) {
        layout_map.erase(buffer);
        layout_changed = true;
      }
    }

    if (layout_changed) {
      new_dict.Set(tl::attr::kLayoutMap, std::move(layout_map));
      attrs_changed = true;
    }
    if (new_dict.count(attr::kReducerInfoV2)) {
      new_dict.erase(attr::kReducerInfoV2);
      attrs_changed = true;
    }

    if (!attrs_changed && new_body.same_as(op->body)) {
      return ffi::Unchanged();
    }
    return RegionStmt(op->op, op->args, op->body_params,
                      attrs_changed ? DictAttrs(std::move(new_dict))
                                    : op->attrs,
                      std::move(new_body), op->result_vars, op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    const auto *call = op->value.as<CallObj>();
    if (call == nullptr) {
      return StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode);
    }
    if (call->op.same_as(ReducerInitOp::Get())) {
      return MaterializeInit(call);
    }
    if (call->op.same_as(reducer_update())) {
      return MaterializeUpdate(call);
    }
    if (call->op.same_as(FinalizeReducerV2Op::Get())) {
      return MaterializeFinalize(call);
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(op, inplace_mode);
  }

  Stmt MaterializeInit(const CallObj *call) {
    TensorVar old_buffer = ExtractRegionTensor(call->args[0]);
    auto it = plans_.find(old_buffer.get());
    ICHECK(it != plans_.end())
        << "reducer_init on unknown reducer `" << old_buffer << "`";
    const Plan &stored = it->second;

    const TensorVar &init_target =
        stored.packed ? stored.packed_buffer.value() : stored.new_buffer;
    PrimExpr identity = ReducerV2Identity(stored.op, init_target.dtype());
    Stmt fill = Evaluate(
        Call(PrimType::Void(), Fill::Get(),
             {MakeFullRegionCall(init_target, kAccessWrite), identity}));
    if (stored.seed_buffer.has_value()) {
      ICHECK_GE(call->args.size(), 2U)
          << "reducer_init on `" << stored.old_buffer
          << "`: duplicated epoch sites disagree about the seed";
      PrimExpr orig_seed = call->args[1].as_or_throw<PrimExpr>();
      PrimExpr seed_val =
          Mutate(orig_seed, InplaceMode::kDisallow).ValueOrUnchanged(orig_seed);
      Stmt capture = TensorStore(stored.seed_buffer.value(), {IntImm::Int32(0)},
                                 std::move(seed_val));
      return SeqStmt({capture, fill});
    }
    return fill;
  }

  Stmt MaterializeUpdate(const CallObj *call) {
    ReducerUpdateArgs update = ParseReducerUpdate(call);
    auto it = plans_.find(update.reducer.get());
    ICHECK(it != plans_.end())
        << "reducer_update on `" << update.reducer
        << "` before reducer_init (should have been rejected by "
           "VerifyReducerEpoch)";
    const Plan &plan = it->second;

    PrimExpr value = Mutate(update.value, InplaceMode::kDisallow)
                         .ValueOrUnchanged(update.value);
    Array<PrimExpr> indices = update.indices;
    TensorVar target = plan.new_buffer;
    if (plan.packed && plan.packed_buffer.has_value()) {
      target = plan.packed_buffer.value();
      indices.push_back(
          prim::FloorMod(plan.pack_lane_var.value(), IntImm::Int32(2)));
    }
    PrimExpr current = TensorLoad(target, indices);
    Stmt store =
        TensorStore(target, indices, ReducerV2Combine(plan.op, current, value));
    if (plan.narrow) {
      return store;
    }
    return RegionStmt(
        ParallelMultiplicityOp(), {plan.new_buffer}, {},
        DictAttrs({{attr::kParallelMultiplicity, IntImm::Int32(1)}}),
        SeqStmt({store}));
  }

  Stmt MaterializeFinalize(const CallObj *call) {
    TensorVar old_buffer = ExtractRegionTensor(call->args[0]);
    TensorVar dst = ExtractRegionTensor(call->args[1]);
    auto it = plans_.find(old_buffer.get());
    ICHECK(it != plans_.end())
        << "finalize_reducer on `" << old_buffer
        << "` before reducer_init (should have been rejected by "
           "VerifyReducerEpoch)";
    const Plan &plan = it->second;

    bool planner_assigned_dst_layout = false;
    if (IsFragmentBuffer(dst) && !known_layouts_.count(dst) &&
        !extra_layout_entries_.count(dst)) {
      Fragment dst_layout =
          plan.narrow ? plan.layout
                      : Fragment::FullyReplicated(
                            dst.shape(), plan.layout->ReplicateExtent());
      extra_layout_entries_.Set(dst, dst_layout);
      planner_assigned_dst_layout = true;
    }

    Array<Stmt> seq;
    Map<String, Any> call_annos = GetCallAnnotations(call);

    if (plan.narrow) {
      if (plan.packed && plan.packed_buffer.has_value()) {
        Array<PrimVar> fold_vars;
        Array<PrimExpr> fold_indices;
        for (size_t d = 0; d < plan.new_buffer.shape().size(); ++d) {
          PrimVar v("__red_fold_" + std::to_string(d), PrimType::Int(32));
          fold_vars.push_back(v);
          fold_indices.push_back(v);
        }
        Array<PrimExpr> lane0 = fold_indices;
        lane0.push_back(IntImm::Int32(0));
        Array<PrimExpr> lane1 = fold_indices;
        lane1.push_back(IntImm::Int32(1));
        Stmt fold = TensorStore(
            plan.new_buffer, fold_indices,
            ReducerV2Combine(plan.op,
                             TensorLoad(plan.packed_buffer.value(), lane0),
                             TensorLoad(plan.packed_buffer.value(), lane1)));
        for (int d = static_cast<int>(fold_vars.size()) - 1; d >= 0; --d) {
          Map<String, Any> annotations;
          if (d == 0) {
            annotations.Set(tl::attr::kParallelLoopLayout, plan.layout);
          }
          fold = For(fold_vars[d], IntImm::Int32(0), plan.new_buffer.shape()[d],
                     IntImm::Int32(1), ForKind::kParallel, SeqStmt({fold}),
                     std::move(annotations));
        }
        seq.push_back(fold);
      }

      if (!plan.steps.empty() || plan.seed.has_value()) {
        Array<Expr> args = {
            MakeFullRegionCall(plan.new_buffer, kAccessReadWrite),
            IntImm::Int32(static_cast<int>(plan.op))};
        for (const auto &[reducing_threads, scale] : plan.steps) {
          args.push_back(IntImm::Int32(reducing_threads));
          args.push_back(IntImm::Int32(scale));
        }
        Map<String, Any> annotations = call_annos;
        annotations.Set("plan", IntImm::Int32(1));
        if (plan.seed.has_value()) {
          annotations.Set("has_seed", IntImm::Int32(1));
          args.push_back(plan.seed.value());
        }
        seq.push_back(
            Evaluate(MakePrimCall(PrimType::Void(), FinalizeReducerOp::Get(),
                                  std::move(args), annotations)));
      }
      seq.push_back(
          Evaluate(Call(PrimType::Void(), Copy::Get(),
                        {MakeFullRegionCall(plan.new_buffer, kAccessRead),
                         MakeFullRegionCall(dst, kAccessWrite)})));
      return seq.size() == 1 ? seq[0] : SeqStmt(std::move(seq));
    }

    // Wide plan
    {
      Array<Expr> args = {MakeFullRegionCall(plan.new_buffer, kAccessReadWrite),
                          IntImm::Int32(static_cast<int>(plan.op))};
      Map<String, Any> annotations = call_annos;
      if (plan.seed.has_value()) {
        annotations.Set("has_seed", IntImm::Int32(1));
        args.push_back(plan.seed.value());
      }
      seq.push_back(
          Evaluate(MakePrimCall(PrimType::Void(), FinalizeReducerOp::Get(),
                                std::move(args), annotations)));
    }

    if (planner_assigned_dst_layout) {
      Array<PrimExpr> indices;
      Array<PrimVar> loop_vars;
      for (size_t i = 0; i < dst.shape().size(); ++i) {
        PrimVar v("__finred_cp_" + std::to_string(i), PrimType::Int(32));
        loop_vars.push_back(v);
        indices.push_back(v);
      }
      Stmt body =
          TensorStore(dst, indices, TensorLoad(plan.new_buffer, indices));
      for (int i = static_cast<int>(loop_vars.size()) - 1; i >= 0; --i) {
        body = For(loop_vars[i], IntImm::Int32(0), dst.shape()[i],
                   IntImm::Int32(1), ForKind::kDefault, SeqStmt({body}));
      }
      seq.push_back(body);
    } else {
      seq.push_back(
          Evaluate(Call(PrimType::Void(), Copy::Get(),
                        {MakeFullRegionCall(plan.new_buffer, kAccessRead),
                         MakeFullRegionCall(dst, kAccessWrite)})));
    }
    return seq.size() == 1 ? seq[0] : SeqStmt(std::move(seq));
  }

  std::unordered_map<const VarObj *, Plan> plans_;
  LayoutMap known_layouts_;
  LayoutMap extra_layout_entries_;
  // Stack of (TensorVar, Fragment) layouts added by rewritten Bind statements
  // inside each enclosing RegionStmt. Initialized with a root frame so
  // top-level SeqStmt works even outside any RegionStmt.
  std::vector<std::vector<std::pair<TensorVar, Fragment>>>
      region_added_layouts_{1};
};

} // namespace

using namespace tirx::transform;

tvm::transform::Pass ReducerPlanAndMaterialize() {
  auto pass_func = [=](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return ReducerPlanAndMaterializeRewriter::Substitute(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.ReducerPlanAndMaterialize");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef(attr::kParallelMultiplicity,
        "Mark a statement inside a T.Parallel loop that must execute once per "
        "logical iteration.")
      .signature(sig::var_args("args"), sig::call_attrs<DictAttrsObj>())
      .set_attr(tvm::op_attr::kRegionIsSequentialScope, true, /*override=*/true)
      .set_native_fn_attr<&EmptyMultiplicityBodyParams>(
          tvm::op_attr::kRegionGetBodyParams, /*override=*/true)
      .set_native_fn_attr<&ValidateMultiplicityRegion>(
          tvm::op_attr::kRegionValidate, /*override=*/true)
      .expose();

  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.ReducerPlanAndMaterialize",
                        ReducerPlanAndMaterialize);
}

} // namespace tl
} // namespace tvm
