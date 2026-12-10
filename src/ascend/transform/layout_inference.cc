/*!
 * \file layout_inference.cc
 * \brief infer the fragment/shared memory layout
 */

#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/iter_affine_map.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/index_map.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ascend/layout/pto_parallel_layout.h"
#include "ascend/op/utils.h"
#include "ascend/target_utils.h"
#include "ascend/transform/parallel_to_pto_utils.h"
#include "ascend/transform/vf_regions.h"
#include "backend/common/target_utils.h"
#include "config.h"
#include "layout/layout.h"
#include "layout/utils.h"
#include "op/builtin.h"
#include "op/copy.h"
#include "op/gemm_blockscaled.h"
#include "op/parallel.h"
#include "op/reducer.h"
#include "op/utils.h"
#include "span_utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/tirx_compat.h"
#include "transform/common/attr.h"
#include "transform/common/loop_fusion_utils.h"
#include "transform/common/pipeline_utils.h"
#include "transform/common/union_find.h"
#include "transform/layout_inference/layout_cost_model.h"
#include "transform/layout_inference/parallel_loop_layout_validator.h"

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;
using namespace ffi;

namespace {

static SeqStmt AsSeqStmt(const Stmt &stmt) {
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    return GetRef<SeqStmt>(seq);
  }
  return SeqStmt({stmt});
}

int64_t GetElementStorageBits(PrimType dtype) {
  // Layout aliasing must be reasoned about in logical storage bits per element,
  // not in bytes.  For sub-byte dtypes such as fp4, `dtype.bytes()` rounds up
  // to 1 and loses the "two fp4 values share one byte" relationship that
  // reinterpreting views rely on.
  return static_cast<int64_t>(dtype.bits()) * dtype.lanes();
}

bool ShapesEqual(const Array<PrimExpr> &lhs, const Array<PrimExpr> &rhs,
                 AnalyzerContext *analyzer) {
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

// A fragment layout published into the global layout map must be a closed
// function of its own bound variables (input indices + replication). Loop
// completion can legitimately produce layouts referencing an enclosing serial
// loop var (CompleteBufferFragment on `src[i, k]` bakes in `i`); such a
// layout is meaningful only inside that loop's scope and would misdirect
// every other consumer of the buffer. Each Fragment owns its bound Vars, so
// identity membership against InputVars()/ReplicateVar() is exact.
bool FragmentReferencesForeignVars(const Fragment &fragment) {
  std::unordered_set<const VarObj *> allowed;
  allowed.insert(fragment->ReplicateVar().get());
  for (const PrimVar &v : fragment->InputVars()) {
    allowed.insert(v.get());
  }
  auto has_foreign = [&](const PrimExpr &expr) {
    return UsesVar(expr, [&](const VarObj *var) { return !allowed.count(var); });
  };
  for (const auto &expr : fragment->GetForwardIndex()) {
    if (has_foreign(expr)) {
      return true;
    }
  }
  return has_foreign(fragment->GetForwardThread());
}

// Commit-point form of the closed-layout invariant: open completions are
// still valid inside their own op's scope (LowerTileOp's local re-inference
// serves genuinely loop-local buffers), so such an entry is dropped rather
// than rejected — a later proposer in program order supplies the closed form.
bool IsOpenFragmentLayout(const TensorVar &buffer, const Layout &layout) {
  if (!IsFragmentBuffer(buffer)) {
    return false;
  }
  auto fragment = layout.as<Fragment>();
  return fragment.has_value() && FragmentReferencesForeignVars(fragment.value());
}

// ---------------------------------------------------------------------------
// Free-mode attempt scoring (layout RFC, design B)
// ---------------------------------------------------------------------------

} // namespace

struct LayoutInferenceResult {
  LayoutMap layout_map;
  Map<For, Fragment> for_map;
  Map<For, PrimExpr> predicate_map;
  Map<For, bool> padding_guard_map;
  // Parallel loops that live inside a PTO SIMD_VF block. Their for_map entry
  // is a lane Fragment that must be written back under the PTO-specific
  // annotation key instead of the SIMT parallel_loop_layout.
  std::unordered_set<const ForObj *> pto_simd_parallel_roots;
};

/*! \brief Everything the inference engine knows about reducer dst-steering,
 *  behind one interface: which finalize op owns which unconstrained
 *  destination (reservation), whether a commit into the global layout map
 *  respects that ownership, which finalizes to wake when an update-site nest
 *  solves (the reducer edge), and the seed layouts for the last-resort wide
 *  fallback attempt. The generic engine calls these entry points and stays
 *  otherwise reducer-blind; the structural gates live in
 *  FinalizeReducerV2OpNode (CanSteerDst / FallbackDstLayout), so reservation
 *  and the proposal can never drift apart.
 *
 *  Rationale: an unowned finalize dst must take its first layout only from
 *  its finalize — the proposal is the planner verdict computed early, and a
 *  consumer completing the buffer first is exactly how that verdict used to
 *  get bypassed (then billed after inference as a thread-indexed publish
 *  copy). Buffers whose finalize fails the structural gates are never
 *  reserved and keep the legacy first-completer behavior; annotated
 *  destinations are seeded into the layout map before any level runs and
 *  never reach the ownership check. */
class ReducerDstSteering {
public:
  /*! \brief Register every finalize that is a capable proposer
   *  (FinalizeReducerV2OpNode::CanSteerDst). The reducer edge needs no wake
   *  table anymore: the reducer buffer carries a PartialFragment in
   *  use_list_, so an update nest's commit re-enqueues the finalize like any
   *  buffer edge, and zero-update reducers are pre-seeded wide by the
   *  engine — finalize always finds a solved partial to read. */
  void Reserve(const std::vector<TileOperator> &infer_list,
               const std::vector<Range> &thread_bounds_vec,
               const std::vector<std::unique_ptr<AnalyzerContext>> &analyzer_vec,
               const LayoutMap &annotated_layouts) {
    for (int i = 0; i < static_cast<int>(infer_list.size()); ++i) {
      const auto *finalize = infer_list[i].as<FinalizeReducerV2OpNode>();
      if (finalize == nullptr) {
        continue;
      }
      const TensorVar &dst = finalize->dst;
      if (annotated_layouts.count(dst) ||
          !FinalizeReducerV2OpNode::CanSteerDst(finalize->reducer, dst,
                                                thread_bounds_vec[i],
                                                analyzer_vec[i].get())) {
        continue;
      }
      owners_[dst].insert(i);
      finalize_ops_.insert(i);
      DLOG(INFO) << "[ReducerDstSteering] buffer " << dst
                 << " reserved for finalize op " << i;
    }
  }

  /*! \brief First-assignment ownership check for the commit point. Strict
   *  deductions stay authoritative (e.g. constant indexing inside a parallel
   *  loop genuinely forces replication); common/free proposals must come
   *  from the owning finalize. Consumers frozen before the owner's proposal
   *  lands re-validate when the engine re-enqueues them. */
  bool AllowsCommit(const TensorVar &buffer, int proposer,
                    InferLevel level) const {
    if (level == InferLevel::kStrict) {
      return true;
    }
    auto it = owners_.find(buffer);
    return it == owners_.end() || it->second.count(proposer);
  }

  /*! \brief Seeds for the wide fallback attempt: every reserved dst of the
   *  component pinned to the universally readable replicated layout. Empty
   *  for components without reservations, which therefore fall through to
   *  the ordinary "no available layout" failure unchanged. */
  std::vector<std::pair<TensorVar, Fragment>>
  FallbackSeeds(const std::vector<int> &members,
                const std::vector<TileOperator> &infer_list,
                const std::vector<Range> &thread_bounds_vec) const {
    std::vector<std::pair<TensorVar, Fragment>> seeds;
    for (int member : members) {
      if (finalize_ops_.count(member) == 0) {
        continue;
      }
      const auto *finalize = infer_list[member].as<FinalizeReducerV2OpNode>();
      ICHECK(finalize);
      seeds.emplace_back(finalize->dst,
                         FinalizeReducerV2OpNode::FallbackDstLayout(
                             finalize->dst, thread_bounds_vec[member]));
    }
    return seeds;
  }

private:
  std::unordered_map<TensorVar, std::unordered_set<int>, ObjectPtrHash,
                     ObjectPtrEqual>
      owners_;
  std::unordered_set<int> finalize_ops_;
};

class BufferUseDefCollector : public tirx::StmtExprVisitorWithConstraintContext {
public:
  using Parent = tirx::StmtExprVisitorWithConstraintContext;
  using Parent::Visit;
  using Parent::Visit_;

  BufferUseDefCollector() = default;

  void RunInferStep(int cur_infer_id, InferLevel level, bool update_queue,
                    LayoutMap &layout_map, const LayoutMap &strict_layout_map,
                    std::deque<int> &q, std::vector<bool> &in_queue,
                    int candidate_vector_size_limit = 0) {
    auto num_infer = static_cast<int>(infer_list_.size());

    // Range check for cur_infer_id
    ICHECK_GE(cur_infer_id, 0) << "cur_infer_id is negative, which is invalid.";
    ICHECK_LT(cur_infer_id, num_infer)
        << "cur_infer_id " << cur_infer_id << " is out of range, must be < "
        << num_infer << ".";

    // Make sure we can safely access infer_list_[cur_infer_id] and
    // thread_index_vec_[cur_infer_id]
    auto &next = infer_list_[cur_infer_id];
    auto thread_index = thread_index_vec_[cur_infer_id];
    auto thread_bounds = thread_bounds_vec_[cur_infer_id];
    AnalyzerContext *cur_analyzer = analyzer_vec_[cur_infer_id].get();
    // Double-check that 'next' is valid
    ICHECK(next.defined()) << "infer_list_[" << cur_infer_id
                           << "] is null inside run_infer_step.";

    // Check the logical thread index and the thread bounds extent.
    ICHECK(thread_index.defined())
        << "thread_index_vec_[" << cur_infer_id << "] is not defined.";
    ICHECK(thread_bounds.defined())
        << "thread_bounds_vec_[" << cur_infer_id << "] is not defined.";

    // Ops collected inside a PTO SIMD_VF block infer against the [0, L) lane
    // range from tl.simdvf_lanes; the enclosing SIMT thread bounds stay
    // irrelevant for lane distribution.
    bool in_pto_simd_vf = in_pto_simd_vf_vec_[cur_infer_id];
    if (in_pto_simd_vf) {
      thread_bounds = pto_lane_bounds_[cur_infer_id].value();
    }

    auto extent_opt = AsConstInt(thread_bounds->extent);
    ICHECK(extent_opt.has_value())
        << "thread_bounds->extent is not a constant integer, which is "
           "required for layout inference.";

    // Run InferLayout
    LayoutMap updates;
    try {
      updates = next->InferLayout(
          LayoutInferArgs{target_.value(),
                          thread_bounds,
                          layout_map,
                          cur_analyzer,
                          {},
                          bind_var_to_expr_,
                          false,
                          strict_layout_map,
                          candidate_vector_size_limit,
                          dtype_tags_},
          level);
    } catch (const std::bad_optional_access &) {
      LOG(FATAL) << "bad_optional_access while inferring layout for op "
                 << cur_infer_id << " (" << next->GetTypeKey() << ") at level "
                 << InferLevelToString(level)
                 << "\nthread_bounds=" << thread_bounds
                 << "\nstmt=" << infer_list_stmt_[cur_infer_id];
    }

    // Process the returned updates
    for (const auto &[buffer, layout] : updates) {
      // Basic validity checks
      ICHECK(buffer.defined()) << "InferLayout returned an undefined buffer.";
      ICHECK(layout.defined()) << "InferLayout returned an undefined layout.";

      // Gate 1 of the global map: only closed layouts may enter (see
      // IsOpenFragmentLayout).
      if (IsOpenFragmentLayout(buffer, layout)) {
        DLOG(INFO) << "[RunInferStep] dropping open layout for buffer "
                   << buffer << " from op " << cur_infer_id;
        continue;
      }

      // Helper: propagate inferred layout to alias buffers (same storage root)
      auto propagate_alias = [&](const TensorVar &src_buffer,
                                 const Layout &src_layout) {
        // Fragment aliases participate in the thread-ownership solver.
        // Memory layouts belong to individual views and never propagate.
        if (!src_layout.as<Fragment>().has_value())
          return;
        Var root = GetStorageRoot(src_buffer);
        if (!storage_root_to_tensors_.count(root))
          return;
        const auto &siblings = storage_root_to_tensors_[root];
        for (const auto &sib : siblings) {
          if (sib.same_as(src_buffer))
            continue;
          bool shapes_equal =
              ShapesEqual(src_layout->InputShape(), sib.shape(), &analyzer_);
          Layout target_layout =
              shapes_equal
                  ? src_layout
                  // Alias buffers may reinterpret the same storage with a
                  // different element width.  Reshape the inferred layout using
                  // the old/new storage bit ratio so that layout inference
                  // keeps the physical storage footprint unchanged while
                  // allowing the logical element count to change.
                  : src_layout->Reshape(
                        sib.shape(), &analyzer_,
                        IntImm::Int32(GetElementStorageBits(src_buffer.dtype())),
                        IntImm::Int32(GetElementStorageBits(sib.dtype())));
          if (layout_map.count(sib)) {
            ICHECK(target_layout->IsEqual(layout_map[sib].get()))
                << "Get different layout for alias buffer " << sib
                << " (data-shared with " << src_buffer
                << ")\n current: " << target_layout->DebugOutput()
                << "\n previous: " << layout_map[sib]->DebugOutput();
          } else {
            layout_map.Set(sib, target_layout);
            if (update_queue && use_list_.count(sib)) {
              for (int idx : use_list_[sib]) {
                EnqueueWithPriority(idx, q, in_queue, cur_infer_id, layout_map);
              }
            }
          }
        }
      };

      if (layout_map.count(buffer)) {
        // Reducer partials: monotone widen-on-conflict lattice
        // (unset -> narrow -> wide). Equal proposals are absorbed;
        // disagreeing update sites widen to the participant-wide plan,
        // which every already-committed loop layout is compatible with, so
        // late widening never rolls back a decision. Fatal conflicts and
        // ProveFragmentContains (whose fully-replicated shortcut assumes
        // equal copies, not addends) do not apply here.
        if (IsReducerV2Buffer(buffer)) {
          const auto *existing = layout_map[buffer].as<PartialFragmentNode>();
          const auto *incoming = layout.as<PartialFragmentNode>();
          ICHECK(existing != nullptr && incoming != nullptr)
              << "reducer " << buffer << " must carry a PartialFragment, got "
              << layout->GetTypeKey()
              << " (mapped: " << layout_map[buffer]->GetTypeKey() << ")";
          if (incoming->IsEqual(existing)) {
            continue;
          }
          // A strict partial is a user annotation (annotated layouts seed
          // the strict snapshot; nothing else pins a reducer at kStrict):
          // never widen the user's plan away — surface the conflict. Thrown,
          // not fatal: free-mode attempts catch it and may find an ordering
          // (update nest first, deriving its loop from the pinned partial)
          // that satisfies the annotation.
          if (strict_layout_map.count(buffer)) {
            std::ostringstream oss;
            oss << "Layout infer conflict for reducer `" << buffer->name
                << "`: an update site induces a partial layout different "
                << "from the annotated one.\n  annotated: "
                << existing->DebugOutput()
                << "\n  induced:   " << incoming->DebugOutput()
                << "\nAdjust the T.annotate_layout PartialFragment or the "
                << "update loop structure so they agree.";
            throw LayoutConflictException(oss.str());
          }
          Layout widened = PartialFragment::FullyReplicated(
              buffer.shape(), thread_bounds->extent, thread_bounds);
          if (widened->IsEqual(existing)) {
            continue; // already at the lattice top
          }
          DLOG(INFO) << "[RunInferStep] update sites disagree on reducer "
                     << buffer << "; widening to the participant-wide plan";
          layout_map.Set(buffer, widened);
          if (update_queue && use_list_.count(buffer)) {
            for (int idx : use_list_[buffer]) {
              EnqueueWithPriority(idx, q, in_queue, cur_infer_id, layout_map);
            }
          }
          continue;
        }
        // If new layout contains the old one, update map
        if (IsFragmentBuffer(buffer) && level != InferLevel::kStrict &&
            !strict_layout_map.count(buffer)) {
          // Actually this test has been done in ParallelOp::InferLayout
          // already. Just do it again to avoid missing implementations in other
          // `TileOperator`s.

          auto dst_layout_opt = layout.as<Fragment>();
          ICHECK(dst_layout_opt.has_value())
              << "Failed to cast layout to Fragment for buffer " << buffer
              << ", layout type is " << layout->GetTypeKey();
          const auto &dst_layout = dst_layout_opt.value();
          auto src_layout_opt = layout_map[buffer].as<Fragment>();
          ICHECK(src_layout_opt.has_value())
              << "Failed to cast layout_map[buffer] to Fragment for buffer "
              << buffer << ", layout type is "
              << layout_map[buffer]->GetTypeKey();
          const auto &src_layout = src_layout_opt.value();
          ICHECK(dst_layout->InputDim() == src_layout->InputDim());
          Array<PrimVar> idx_vars = MakeLayoutVars(dst_layout->InputDim());
          Array<PrimExpr> indices;
          indices.reserve(dst_layout->InputDim());
          AnalyzerContext inner_analyzer;
          for (size_t i = 0; i < dst_layout->InputDim(); ++i) {
            PrimVar x = idx_vars[i];
            indices.push_back(x);
            // should be literal - literal = 0, any analyzer will work
            ICHECK(prim::IsZero(inner_analyzer.Simplify(
                dst_layout->InputShape()[i] - src_layout->InputShape()[i])));
            PrimExpr dim_extent = dst_layout->InputShape()[i];
            inner_analyzer.Bind(
                x, Range::FromMinExtent(MakeZero(dim_extent.ty()), dim_extent));
          }
          if (ProveFragmentContains(src_layout, dst_layout, indices, indices,
                                    inner_analyzer)) {
            layout_map.Set(buffer, layout);
            // Propagate to alias buffers as well
            propagate_alias(buffer, layout);
            continue;
          }
        }

        // If already in map, check if they are structurally equal
        if (!layout->IsEqual(layout_map[buffer].get())) {
          // Try to merge swizzle layouts if both are swizzle layouts
          const Layout &existing = layout_map[buffer];
          if (!layout.as<Fragment>().has_value() &&
              !existing.as<Fragment>().has_value()) {
            if (auto merged = MergeSwizzleLayouts(existing, layout, buffer)) {
              DLOG(WARNING) << "Swizzle layout conflict for buffer " << buffer
                            << ", merging to smaller granularity";
              layout_map.Set(buffer, merged.value());
              propagate_alias(buffer, merged.value());
              continue;
            }
          }
          // If not swizzle layouts or merge failed, raise error
          LOG(FATAL) << "Get different layout for " << buffer
                     << "\n current layout: " << layout->DebugOutput()
                     << "\n previous layout: "
                     << layout_map[buffer]->DebugOutput()
                     << SpanHintSuffix(buffer->loc);
        }
        // Ensure aliases are consistent too
        propagate_alias(buffer, layout);
      } else {
        // Gate 2 of the global map: a reserved finalize destination takes
        // its first layout only from its owning finalize (see
        // ReducerDstSteering::AllowsCommit).
        if (!steering_.AllowsCommit(buffer, cur_infer_id, level)) {
          DLOG(INFO) << "[RunInferStep] dropping layout for reserved "
                     << "finalize dst " << buffer << " from op "
                     << cur_infer_id;
          continue;
        }
        // First commit for a reducer must already be the partial kind.
        if (IsReducerV2Buffer(buffer)) {
          ICHECK(layout.as<PartialFragmentNode>())
              << "reducer " << buffer << " must carry a PartialFragment, got "
              << layout->GetTypeKey();
        }
        // Otherwise, update map
        layout_map.Set(buffer, layout);
        // Propagate to alias buffers (may enqueue their users)
        propagate_alias(buffer, layout);
        if (!update_queue)
          continue;

        // Check if buffer exists in use_list_
        if (!use_list_.count(buffer) && IsFragmentBuffer(buffer)) {
          LOG(WARNING) << "Layout inference failed for buffer " << buffer
                       << ". "
                       << "The buffer cannot be inferred with current layout "
                          "inference rules.";
          continue;
        }

        // Push back into BFS queue
        for (int idx : use_list_[buffer]) {
          ICHECK_GE(idx, 0)
              << "Index in use_list_ for buffer " << buffer << " is negative.";
          ICHECK_LT(idx, num_infer)
              << "Index in use_list_ for buffer " << buffer
              << " out of range: " << idx << " >= " << num_infer << ".";

          EnqueueWithPriority(idx, q, in_queue, cur_infer_id, layout_map);
        }
      }
    }

    // (The former reducer-edge wake table is gone: an update nest's
    // PartialFragment commit re-enqueues the finalize through use_list_.)
  };

  void FinishInferQueue(InferLevel level, LayoutMap &layout_map,
                        const LayoutMap &strict_layout_map, std::deque<int> &q,
                        std::vector<bool> &in_queue) {
    auto num_infer = static_cast<int>(infer_list_.size());

    while (!q.empty()) {
      int cur_infer_id = q.front();
      q.pop_front();
      // Range check again, just to be safe
      ICHECK_GE(cur_infer_id, 0);
      ICHECK_LT(cur_infer_id, num_infer);

      in_queue[cur_infer_id] = false;
      RunInferStep(cur_infer_id, level, true, layout_map, strict_layout_map, q,
                   in_queue);
    }
  };

  LayoutInferenceResult Run() {
    // Basic consistency check: infer_list_ and thread_index_vec_ should have
    // the same size
    ICHECK_EQ(infer_list_.size(), thread_index_vec_.size())
        << "Size mismatch: infer_list_ and thread_index_vec_ must match in "
           "length.";
    ICHECK_EQ(thread_bounds_vec_.size(), infer_list_.size())
        << "Size mismatch: thread_bounds_vec_ and infer_list_ must match in "
           "length.";
    ICHECK_EQ(analyzer_vec_.size(), infer_list_.size())
        << "Size mismatch: analyzer_vec_ and infer_list_ must match in "
           "length.";
    DLOG(INFO) << "[InferLayout] all participating operators:" << '\n';
    for (size_t i = 0; i < infer_list_stmt_.size(); ++i) {
      DLOG(INFO) << "    op " << i << ":" << infer_list_stmt_[i] << '\n';
    }

    // Unlike memory layouts, Fragment layouts define thread ownership for the
    // shared storage. Seed every alias before inference can choose a different
    // ownership for an unannotated view. Collection is complete here, including
    // aliases visited after the annotation's block.
    const LayoutMap annotations = annotated_layout_map_;
    for (const auto &[buffer, layout] : annotations) {
      if (!layout.as<Fragment>().has_value())
        continue;
      Var root = GetStorageRoot(buffer);
      if (!storage_root_to_tensors_.count(root))
        continue;
      for (const auto &alias : storage_root_to_tensors_[root]) {
        if (alias.same_as(buffer))
          continue;
        Fragment inherited =
            (ShapesEqual(layout->InputShape(), alias.shape(), &analyzer_)
                 ? layout
                 : layout->Reshape(
                       alias.shape(), &analyzer_,
                       IntImm::Int32(GetElementStorageBits(buffer.dtype())),
                       IntImm::Int32(GetElementStorageBits(alias.dtype()))))
                .as_or_throw<Fragment>();
        if (auto existing = annotated_layout_map_.Get(alias)) {
          auto existing_fragment = existing.value().as<Fragment>();
          // The Layout overload alone does not compare Fragment threads;
          // retain its kind check as well for reducer partials.
          ICHECK(existing_fragment.has_value() &&
                 inherited->IsEqual(existing_fragment.value().get()) &&
                 inherited->IsEqual(existing.value().get()))
              << "Conflicting fragment layouts for aliases " << buffer->name
              << " and " << alias->name << ":\n"
              << inherited->DebugOutput() << "\n"
              << existing.value()->DebugOutput();
        } else {
          annotated_layout_map_.Set(alias, inherited);
        }
      }
    }

    steering_.Reserve(infer_list_, thread_bounds_vec_, analyzer_vec_,
                      annotated_layout_map_);

    // Copy the annotated layout map to local variable
    LayoutMap layout_map = annotated_layout_map_;

    for (const auto &unit : pto_parallel_units_) {
      ICHECK(!pto_loop_layouts_.count(unit.root));
      Fragment layout =
          pto::InferPtoParallelLayout(unit.root, unit.lane_bounds);
      pto_loop_layouts_.Set(unit.root, layout);
    }

    LayoutMap strict_layout_map;
    int num_infer = static_cast<int>(infer_list_.size());

    // Prepare BFS queue for iterative inference
    std::deque<int> q;
    std::vector<bool> in_queue(num_infer, true);
    for (int i = 0; i < num_infer; i++) {
      // Check that each infer_list_ entry is valid
      ICHECK(infer_list_[i].defined())
          << "infer_list_[" << i
          << "] is null. The inference object is not allocated properly.";
      q.push_back(i);
    }

    // step 0: set fully replicated layout for floating fragment buffers
    // Floating buffers are accessed outside TileOps (e.g., in if conditions),
    // so they must be replicated across all threads.
    for (const auto &[buffer, thread_bounds] : floating_fragment_buffers_) {
      if (layout_map.count(buffer))
        continue;
      auto frag =
          Fragment::FullyReplicated(buffer.shape(), thread_bounds->extent)
              ->BindThreadRange(thread_bounds);
      layout_map.Set(buffer, frag);
    }

    // step 0.5: seed the wide-plan floor for zero-update reducers. Reducers
    // with update sites get their partial layout proposed by the update
    // nests; an epoch with no update at all (seed/init-only) has no proposer,
    // so pin it to the participant-wide plan here — deterministically, before
    // any level runs, so finalize can always read a solved partial.
    for (const auto &[buffer, users] : use_list_) {
      if (!IsReducerV2Buffer(buffer) || layout_map.count(buffer) ||
          reducer_update_sites_.count(GetStorageRoot(buffer).get())) {
        continue;
      }
      ICHECK(!users.empty());
      const Range &thread_bounds = thread_bounds_vec_[users.front()];
      layout_map.Set(buffer,
                     PartialFragment::FullyReplicated(
                         buffer.shape(), thread_bounds->extent, thread_bounds));
    }

    // step 1: infer strict layout
    for (int i = 0; i < num_infer; i++) {
      RunInferStep(i, InferLevel::kStrict, false, layout_map, strict_layout_map,
                   q, in_queue);
    }

    for (const auto &[buffer, layout] : layout_map) {
      strict_layout_map.Set(buffer, layout);
    }

    // step 2: infer common layout with BFS
    FinishInferQueue(InferLevel::kCommon, layout_map, strict_layout_map, q,
                     in_queue);
    // step 3: relax constraints to free and re-run
    InferInFreeMode(layout_map, strict_layout_map);
    // Check that all local.fragment buffers have inferred layouts
    for (const auto &[buffer, _] : use_list_) {
      if (IsFragmentBuffer(buffer)) {
        ICHECK_NE(layout_map.count(buffer), 0)
            << "The layout for fragment " << buffer
            << " can not be inferred correctly."
            << SpanHintSuffix(buffer->loc);
      } else if (IsReducerV2Buffer(buffer)) {
        // Every reducer must end up with a partial layout: update nests
        // propose it, and zero-update epochs were seeded wide in step 0.5.
        ICHECK_NE(layout_map.count(buffer), 0)
            << "The partial layout for reducer " << buffer
            << " can not be inferred correctly."
            << SpanHintSuffix(buffer->loc);
      }
    }

    // Collect layout info for For nodes
    Map<For, Fragment> for_map;
    Map<For, PrimExpr> predicate_map;
    Map<For, bool> padding_guard_map;
    std::unordered_set<const ForObj *> pto_simd_parallel_roots;
    ICHECK(infer_list_.size() == thread_index_vec_.size())
        << "infer_list_ and thread_index_vec_ size mismatch";
    for (size_t i = 0; i < infer_list_.size(); i++) {
      TileOperator base_infer = std::move(infer_list_[i]);
      auto thread_index = thread_index_vec_[i];

      // Check if base_infer is valid
      ICHECK(base_infer.defined()) << "Null pointer encountered in "
                                      "infer_list_ while collecting for_map.";
      if (auto for_infer = base_infer.as<ParallelOpNode>()) {
        // Check that the loop layout is defined
        ICHECK(for_infer->GetLoopLayout().defined())
            << "The Layout for Parallel for cannot be inferred correctly:\n"
            << for_infer->GetRoot();
        for_map.Set(for_infer->GetRoot(), for_infer->GetLoopLayout());
        if (for_infer->LoopLayoutRequiresPaddingGuard()) {
          padding_guard_map.Set(for_infer->GetRoot(), true);
        }
        // thread_index should be defined if we rely on it
        ICHECK(thread_index.defined())
            << "thread_index is not defined. Cannot retrieve predicate.";

        if (auto predicate = for_infer->GetPredicate(thread_index)) {
          predicate_map.Set(for_infer->GetRoot(), predicate.value());
        }
      }
    }

    // PTO lane layouts were solved from the deferred unit list before generic
    // inference. Merge them here so this result collection also runs when the
    // worklist is empty.
    for (const auto &[root, layout] : pto_loop_layouts_) {
      ICHECK(layout.defined());
      ICHECK(!for_map.count(root))
          << "PTO and generic layout inference produced duplicate results for "
          << root;
      for_map.Set(root, layout);
      pto_simd_parallel_roots.insert(root.get());
    }

    return {layout_map, for_map, predicate_map, padding_guard_map,
            pto_simd_parallel_roots};
  }

  void Collect(const tirx::Function &f) {
    l0_sf_bindings_ = CollectL0SFBindings(f->body);
    for (const Var &param : f->params) {
      if (auto tv = param.as<TensorVar>()) {
        RegisterTensorVar(tv.value());
        for (const PrimExpr &dim : tv.value().shape()) {
          AppendConstraint(sym::PredicateConstraint(dim >= MakeZero(dim.ty())));
        }
      }
    }
    if (auto tags_opt = f->GetAttr<Map<Var, String>>(kDtypeTagsAttr)) {
      for (const auto &[var, tag] : tags_opt.value()) {
        dtype_tags_.Set(var, tag);
      }
      if (!dtype_tags_.empty()) {
        current_block_annotations_.Set(kDtypeTagsAttr, dtype_tags_);
      }
    }
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    ICHECK(target.has_value())
        << "Layout_Inference: Require the target attribute";
    target_ = target.value();
    // Shared C++ decision point: "pto" in keys selects the PTO codegen and
    // the SIMD_VF lane layout path (see tilelang/ascend/target.py).
    target_is_pto_ = TargetIsPTO(target_.value());
    Visit(f->body);
    // Compute floating fragment buffers after collection
    ComputeFloatingFragmentBuffers(f);
  }

private:
  // PTO SIMD_VF lane context: parallel loops inside the block distribute
  // logical points over [0, L) lanes from tl.simdvf_lanes instead of SIMT
  // threads. Only the lane bounds are carried: the lane placeholder Var
  // comes from the loop layout's own inverse fragment, and the vectorize
  // pass recovers real addresses from that same fragment.
  // Returns true when the lane context was pushed. A PTO SIMD_VF block
  // without a Parallel requiring lane conversion needs no lanes annotation
  // and gets no lane context, including explicit SIMD nests.
  bool PushPtoSimdVFContext(const RegionStmtObj *op) {
    if (!pto::ScanPtoRegion(op->body).has_any_parallel) {
      return false;
    }
    Optional<Any> lanes_anno;
    if (op->attrs.defined()) {
      lanes_anno = op->attrs->dict.Get("tl.simdvf_lanes");
    }
    ICHECK(lanes_anno.has_value())
        << "[PTO layout inference] SIMD_VF block containing T.Parallel must "
           "carry the tl.simdvf_lanes annotation (written by "
           "T.SimdVF(lanes=...))";
    int64_t lanes = 0;
    if (const auto *lanes_imm = lanes_anno.value().as<IntImmObj>()) {
      ICHECK(lanes_imm->ty == PrimType::Int(64))
          << "[PTO layout inference] tl.simdvf_lanes must be an Int64 "
             "constant, got "
          << lanes_anno.value();
      lanes = IntImmVal(lanes_imm);
    } else if (auto raw = lanes_anno.value().try_cast<int64_t>()) {
      lanes = raw.value();
    } else {
      LOG(FATAL) << "[PTO layout inference] tl.simdvf_lanes must be an Int64 "
                    "constant, got "
                 << lanes_anno.value();
    }
    // Validate here, not just in the Python frontend: hand-written TIR,
    // serialized IR or other upstream passes can also write the annotation.
    // VerifyParallelToPTO re-checks this as the final input contract.
    ICHECK(lanes == 64 || lanes == 128 || lanes == 256)
        << "[PTO layout inference] T.SimdVF lanes must be one of {64, 128, "
           "256}, got "
        << lanes;
    Range lane_bounds =
        Range::FromMinExtent(IntImm::Int32(0), IntImm::Int32(lanes));
    pto_simd_ctx_stack_.push_back({lane_bounds});
    return true;
  }

  void PopPtoSimdVFContext() {
    ICHECK(!pto_simd_ctx_stack_.empty());
    pto_simd_ctx_stack_.pop_back();
  }

  bool InsidePtoSimdVF() const { return !pto_simd_ctx_stack_.empty(); }

  const Range &CurrentPtoLaneBounds() const {
    ICHECK(!pto_simd_ctx_stack_.empty());
    return pto_simd_ctx_stack_.back().lane_bounds;
  }

  Optional<Var> ResolveStorageRoot(const Expr &expr) const {
    if (const auto *var = expr.as<VarObj>()) {
      auto it = var_to_storage_root_.find(var);
      if (it != var_to_storage_root_.end()) {
        return it->second;
      }
      return GetRef<Var>(var);
    }
    if (const auto *call = expr.as<CallObj>()) {
      if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
           call->op.same_as(tirx::decl_tensor_op()) ||
           call->op.same_as(tirx::reinterpret_op())) &&
          !call->args.empty()) {
        return ResolveStorageRoot(call->args[0]);
      }
    }
    return std::nullopt;
  }

  Var GetStorageRoot(const TensorVar &tv) const {
    auto it = var_to_storage_root_.find(tv.get());
    return it != var_to_storage_root_.end() ? it->second : Var(tv);
  }

  void RegisterTensorVar(const TensorVar &tv,
                         Optional<Var> explicit_root = std::nullopt) {
    Var root = tv;
    if (explicit_root.has_value()) {
      root = explicit_root.value();
    } else if (auto it = var_to_storage_root_.find(tv.get());
               it != var_to_storage_root_.end()) {
      root = it->second;
    }
    var_to_storage_root_.insert_or_assign(tv.get(), root);
    if (storage_root_to_tensors_.count(root)) {
      auto buffers = storage_root_to_tensors_[root];
      bool found = false;
      for (const auto &buf : buffers) {
        if (buf.same_as(tv)) {
          found = true;
          break;
        }
      }
      if (!found) {
        buffers.push_back(tv);
        storage_root_to_tensors_.Set(root, std::move(buffers));
      }
    } else {
      storage_root_to_tensors_.Set(root, {tv});
    }
  }

  void RecordBindAlias(const BindObj *op) {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        if (auto tv = op->var.as<TensorVar>()) {
          RegisterTensorVar(tv.value());
        }
        return;
      }
      if (call->op.same_as(tirx::decl_tensor_op()) && !call->args.empty()) {
        Optional<Var> root = ResolveStorageRoot(call->args[0]);
        if (auto tv = op->var.as<TensorVar>()) {
          if (root.has_value()) {
            if (auto root_tv = root.value().as<TensorVar>()) {
              RegisterTensorVar(root_tv.value());
            }
            RegisterTensorVar(tv.value(), root.value());
          } else {
            RegisterTensorVar(tv.value());
          }
        } else if (root.has_value()) {
          var_to_storage_root_.insert_or_assign(op->var.get(), root.value());
        }
        return;
      }
      if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
           call->op.same_as(tirx::reinterpret_op())) &&
          !call->args.empty()) {
        if (Optional<Var> root = ResolveStorageRoot(call->args[0])) {
          var_to_storage_root_.insert_or_assign(op->var.get(), root.value());
        }
      }
    }
  }

  // Return true if any buffer that this op (idx) touches already has
  // an inferred layout in layout_map. Used to prioritize enqueue order.
  bool HasKnownLayoutAnchor(int idx, const LayoutMap &layout_map) const {
    auto it = op_touched_buffers_.find(idx);
    if (it == op_touched_buffers_.end() || it->second.empty())
      return false;
    for (const auto &buf : it->second) {
      if (layout_map.count(buf))
        return true;
    }
    return false;
  }

  // Enqueue idx to q with priority if all its buffers already
  // have layouts. Also guards against duplicates and self-enqueue.
  void EnqueueWithPriority(int idx, std::deque<int> &q,
                           std::vector<bool> &in_queue, int cur_infer_id,
                           const LayoutMap &layout_map) const {
    if (idx == cur_infer_id)
      return;
    if (idx < 0 || idx >= static_cast<int>(in_queue.size()))
      return;
    if (in_queue[idx])
      return;
    in_queue[idx] = true;
    if (HasKnownLayoutAnchor(idx, layout_map)) {
      q.push_front(idx);
    } else {
      q.push_back(idx);
    }
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (auto intr = Parent::Visit_(op)) {
      return intr;
    }
    // Do not analyze calls to global functions.
    if (op->op.as<GlobalVarObj>())
      return std::nullopt;

    TileOperator p;
    try {
      p = ParseOperator(GetRef<Call>(op), current_block_annotations_);
    } catch (const std::bad_optional_access &) {
      LOG(FATAL) << "bad_optional_access while parsing tile op call: "
                 << GetRef<Call>(op);
    }
    if (p.defined()) {
      if (auto gbs = p.as<GemmBlockScaled>()) {
        ValidateL0SFGemm(gbs.value(), l0_sf_bindings_,
                         SnapshotAnalyzer().get());
      }
      for (const auto &arg : op->args) {
        if (auto buffer = getBufferFromAccessPtr(arg)) {
          RegisterTensorVar(buffer.value());
          addToUseList(buffer.value());
        } else if (auto buffer = getBufferFromRegion(arg)) {
          RegisterTensorVar(buffer.value());
          addToUseList(buffer.value());
        }
        // Check if the argument uses any Bind variables that reference
        // fragment buffers. If so, add those buffers to the use list.
        // This handles cases like: a = block_mask_f[i]; T.copy(A[a, 0], ...)
        CollectFragmentBuffersFromExpr(arg);
      }
      // Compute thread_index and thread_bounds (region-local if present).
      thread_index_vec_.push_back(CurrentThreadIndex());
      thread_bounds_vec_.push_back(CurrentThreadBounds());
      analyzer_vec_.push_back(SnapshotAnalyzer());
      bool in_pto_simd = InsidePtoSimdVF();
      in_pto_simd_vf_vec_.push_back(in_pto_simd);
      pto_lane_bounds_.push_back(in_pto_simd ? Optional<Range>(CurrentPtoLaneBounds())
                                             : std::nullopt);

      // Add the tile operator to infer_list_
      infer_list_stmt_.push_back(GetRef<ObjectRef>(op));
      infer_list_.push_back(std::move(p));
    }
    return std::nullopt;
  }

  Optional<TensorVar> getBufferFromAccessPtr(const Expr &expr) {
    if (auto tv = expr.as<TensorVar>()) {
      return tv;
    }
    if (const auto *bl = expr.as<TensorLoadObj>()) {
      return bl->source.as<TensorVar>();
    }
    const auto *call = expr.as<CallObj>();
    if (!call) {
      return std::nullopt;
    }
    if (call->op.same_as(tl::tvm_access_ptr()) && call->args.size() >= 2U) {
      if (auto tv = call->args[1].as<TensorVar>()) {
        return tv;
      }
      if (const auto *ptr_call = call->args[1].as<CallObj>();
          ptr_call && ptr_call->op.same_as(tirx::tensor_data_ptr_op()) &&
          !ptr_call->args.empty()) {
        return ptr_call->args[0].as<TensorVar>();
      }
      if (auto var_opt = call->args[1].as<Var>()) {
        Var root = ResolveStorageRoot(var_opt.value()).value_or(var_opt.value());
        if (storage_root_to_tensors_.count(root)) {
          const auto &buffers = storage_root_to_tensors_[root];
          if (!buffers.empty()) {
            return buffers[0];
          }
        }
        return std::nullopt;
      }
      LOG(WARNING) << "[getBufferFromAccessPtr] args[1] is not a Var, type: "
                   << call->args[1]->GetTypeKey();
      return std::nullopt;
    }
    if (call->op.same_as(tl::access_ptr()) && !call->args.empty()) {
      if (const auto *bl = call->args[0].as<TensorLoadObj>()) {
        return bl->source.as<TensorVar>();
      }
      return call->args[0].as<TensorVar>();
    }
    if (call->op.same_as(tirx::tensor_data_ptr_op()) && !call->args.empty()) {
      return call->args[0].as<TensorVar>();
    }
    return std::nullopt;
  }

  Optional<TensorVar> getBufferFromRegion(const Expr &expr) {
    if (const auto *tr = expr.as<TensorRegionObj>()) {
      return tr->source.as<TensorVar>();
    }
    if (const auto *call = expr.as<CallObj>()) {
      if (call->op.same_as(region()) && !call->args.empty()) {
        if (const auto *bl = call->args[0].as<TensorLoadObj>()) {
          return bl->source.as<TensorVar>();
        }
        if (const auto *tr = call->args[0].as<TensorRegionObj>()) {
          return tr->source.as<TensorVar>();
        }
        return call->args[0].as<TensorVar>();
      }
    }
    return std::nullopt;
  }

  void addToUseList(const TensorVar &buffer) {
    // Fragment buffers and reducers (whose PartialFragment travels the same
    // use_list_ edges: commits notify users, shared buffers union free-mode
    // components) both register; anything else has no layout to solve.
    if (!IsFragmentBuffer(buffer) && !IsReducerV2Buffer(buffer)) {
      return;
    }
    int infer_idx = static_cast<int>(infer_list_.size());
    if (use_list_.find(buffer) == use_list_.end()) {
      use_list_[buffer] = {};
    }
    use_list_[buffer].push_back(infer_idx);

    // Track which buffers this op (infer_idx) touches for prioritization.
    // Avoid duplicates.
    auto &vec = op_touched_buffers_[infer_idx];
    if (std::none_of(vec.begin(), vec.end(),
                     [&](const TensorVar &b) { return b.same_as(buffer); })) {
      vec.push_back(buffer);
    }
  }

  Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    if (op->kind == ForKind::kParallel) {
      ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
          op->body,
          [this](const BindObj *bind) -> ffi::Expected<ffi::WalkResult> {
            RecordBindAlias(bind);
            return ffi::WalkResult::Advance();
          },
          [this](const TensorLoadObj *load) -> ffi::Expected<ffi::WalkResult> {
            if (auto tv = load->source.as<TensorVar>()) {
              RegisterTensorVar(tv.value());
            }
            return ffi::WalkResult::Advance();
          },
          [this](const TensorStoreObj *store) -> ffi::Expected<ffi::WalkResult> {
            if (auto tv = store->dest.as<TensorVar>()) {
              RegisterTensorVar(tv.value());
            }
            return ffi::WalkResult::Advance();
          },
          [this](const TensorRegionObj *tr) -> ffi::Expected<ffi::WalkResult> {
            if (auto tv = tr->source.as<TensorVar>()) {
              RegisterTensorVar(tv.value());
            }
            return ffi::WalkResult::Advance();
          });

      if (InsidePtoSimdVF() && !pto::UsesExplicitSIMD(op->body)) {
        // PTO lane layouts are built from the original nest and stay outside
        // the generic layout worklist. Only the outermost Parallel root of a
        // unit is recorded; nested Parallel layers are part of this unit.
        // Defer inference until collection has finished so later constraint
        // producers (e.g. Fragment buffers) can be collected first.
        pto_parallel_units_.push_back(
            {GetRef<For>(op), CurrentPtoLaneBounds()});
        return std::nullopt;
      }

      // Explicit SIMD block loops keep the generic layout path used before
      // PTO lane inference, including mixed explicit/scalar loop bodies.
      auto infer = ParallelOp(GetRef<For>(op));
      for (const auto &buffer : infer->GetAccessOrder()) {
        RegisterTensorVar(buffer);
        addToUseList(buffer);
      }

      // This nest becomes infer_list_[op_idx] (pushed below).
      int op_idx = static_cast<int>(infer_list_.size());
      ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
          op->body,
          [this, op_idx](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
            if (call->op.same_as(reducer_update())) {
              // Record the update site for finalize's dst-steering hints, and
              // register this nest as a use_list_ user of the reducer (at this
              // point infer_list_.size() == op_idx: the nest is pushed below).
              ReducerUpdateArgs update = ParseReducerUpdate(call);
              RegisterTensorVar(update.reducer);
              reducer_update_sites_[GetStorageRoot(update.reducer).get()]
                  .push_back(ReducerUpdateSiteRecord{op_idx, update.indices,
                                                     update.value});
              addToUseList(update.reducer);
            }
            return ffi::WalkResult::Advance();
          });
      infer_list_stmt_.push_back(GetRef<ObjectRef>(op));
      infer_list_.push_back(std::move(infer));
      thread_index_vec_.push_back(CurrentThreadIndex());
      thread_bounds_vec_.push_back(CurrentThreadBounds());
      analyzer_vec_.push_back(SnapshotAnalyzer());
      bool in_pto_simd = InsidePtoSimdVF() && !pto::UsesExplicitSIMD(op->body);
      in_pto_simd_vf_vec_.push_back(in_pto_simd);
      pto_lane_bounds_.push_back(in_pto_simd ? Optional<Range>(CurrentPtoLaneBounds())
                                             : std::nullopt);
      return std::nullopt;
    }
    return Parent::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U &&
        !op->body_params.empty()) {
      if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
        if (tag_imm->value == "threadIdx.x") {
          PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
          ICHECK(extent.as<IntImmObj>() != nullptr)
              << "threadIdx.x extent must be a constant IntImm, got " << extent;
          Optional<PrimVar> prev_thread = thread_binding_;
          PrimVar bound_var = op->body_params[0].as_or_throw<PrimVar>();
          thread_binding_ = bound_var;
          PrimVar prev_scope_var{ffi::UnsafeInit{}};
          Range prev_scope_bounds{ffi::UnsafeInit{}};
          bool updated_region_scope = !region_thread_scope_stack_.empty();
          if (updated_region_scope) {
            prev_scope_var = region_thread_scope_stack_.back().thread_var;
            prev_scope_bounds = region_thread_scope_stack_.back().thread_bounds;
            region_thread_scope_stack_.back().thread_var = bound_var;
            region_thread_scope_stack_.back().thread_bounds =
                Range::FromMinExtent(MakeZero(extent.ty()), extent);
          }
          auto intr = Parent::Visit_(op);
          if (updated_region_scope) {
            region_thread_scope_stack_.back().thread_var = prev_scope_var;
            region_thread_scope_stack_.back().thread_bounds = prev_scope_bounds;
          }
          thread_binding_ = prev_thread;
          return intr;
        }
      }
      return Parent::Visit_(op);
    }

    if (IsVFRegion(op)) {
      // A VF region is opaque to the worklist itself: visit the body first
      // (under the region's lane scope for SIMT_VF) so nested TileOps
      // (e.g. Parallel) are still collected normally.
      bool pushed_region_scope = false;
      if (auto scope = VFRegionScope(op)) {
        region_thread_scope_stack_.push_back({scope->first, scope->second});
        pushed_region_scope = true;
      }
      // PTO SIMD_VF: push the lane context before visiting the body so
      // nested ParallelOps are collected with [0, L) lane bounds; the region
      // itself still contributes nothing to the worklist.
      bool pushed_pto_ctx = false;
      if (target_is_pto_ && IsSimdVFRegion(op)) {
        pushed_pto_ctx = PushPtoSimdVFContext(op);
      }
      auto intr = Visit(op->body);
      if (pushed_pto_ctx) {
        PopPtoSimdVFContext();
      }
      if (!intr.has_value()) {
        // Post-load kLayoutMap from the region block annotation so explicitly
        // annotated layouts are available during InferLayout.
        // Must happen after visiting body so storage_root_to_tensors_ is
        // populated.
        RecordLayoutAnnotations(op);
      }
      // Regions contribute nothing to the inference worklist themselves:
      // nested tile operators were already collected while visiting the
      // body, and the region block is consumed by codegen as-is.
      if (pushed_region_scope) {
        region_thread_scope_stack_.pop_back();
      }
      return intr;
    }

    if (IsKernelRootRegion(op)) {
      BlockAnnotations prev_block_annotations = current_block_annotations_;
      if (op->attrs.defined()) {
        for (const auto &[k, v] : op->attrs->dict) {
          current_block_annotations_.Set(k, v);
        }
        if (auto tags_opt = op->attrs->dict.Get(kDtypeTagsAttr)) {
          if (auto tags_map = tags_opt.value().try_cast<Map<Var, String>>()) {
            for (const auto &[var, tag] : tags_map.value()) {
              dtype_tags_.Set(var, tag);
            }
          }
        }
      }
      if (!dtype_tags_.empty()) {
        current_block_annotations_.Set(kDtypeTagsAttr, dtype_tags_);
      }

      auto intr = Visit(op->body);
      current_block_annotations_ = std::move(prev_block_annotations);
      if (intr.has_value()) {
        return intr;
      }
      RecordLayoutAnnotations(op);
      return std::nullopt;
    }

    return Parent::Visit_(op);
  }

  void RecordLayoutAnnotations(const RegionStmtObj *op) {
    if (!op->attrs.defined()) {
      return;
    }
    auto layout_map_opt = op->attrs->dict.Get(attr::kLayoutMap);
    if (!layout_map_opt.has_value()) {
      return;
    }
    Map<TensorVar, Layout> map;
    if (auto map_tv = layout_map_opt.value().try_cast<Map<TensorVar, Layout>>()) {
      map = map_tv.value();
    } else if (auto map_var =
                   layout_map_opt.value().try_cast<Map<Var, Layout>>()) {
      for (const auto &[var, layout] : map_var.value()) {
        auto tv = var.as<TensorVar>();
        ICHECK(tv.has_value())
            << "Expected TensorVar key in kLayoutMap, got " << var->GetTypeKey();
        map.Set(tv.value(), layout);
      }
    } else {
      LOG(FATAL)
          << "Expected layout_map annotation to be Map<TensorVar, Layout>, got "
          << layout_map_opt.value().GetTypeKey();
    }

    for (const auto &[buffer, layout] : map) {
      Var root = ResolveStorageRoot(buffer).value_or(buffer);
      ICHECK(storage_root_to_tensors_.count(root))
          << "buffer " << buffer << " is not found in the block";
      ICHECK(ShapesEqual(layout->InputShape(), buffer.shape(), &analyzer_))
          << "Layout input shape must match buffer view " << buffer->name
          << ": " << layout->InputShape() << " versus " << buffer.shape();
      if (layout.as<Fragment>().has_value()) {
        // Even an annotation-only Fragment view constrains the threads
        // owning the shared register storage.
        RegisterTensorVar(buffer, root);
      }
      if (IsReducerV2Buffer(buffer)) {
        const auto *partial = layout.as<PartialFragmentNode>();
        if (partial == nullptr) {
          TVM_FFI_THROW(ValueError)
              << "Invalid layout for reducer `" << buffer->name
              << "`: T.annotate_layout on a T.alloc_reducer buffer requires "
                 "a PartialFragment (its replicas are addends awaiting the "
                 "finalize collective, not equal copies), got "
              << layout->GetTypeKey() << ".";
        }
        sym::IterMapResult injectivity = partial->DetectInjective();
        if (!injectivity->errors.empty()) {
          TVM_FFI_THROW(ValueError)
              << "Invalid layout for reducer `" << buffer->name
              << "`: the partial map must be injective over "
                 "(thread, index). Details: "
              << injectivity->errors << ". Layout: " << partial->DebugOutput()
              << ". Check the layout passed to T.annotate_layout.";
        }
      }
      if (IsSharedBuffer(buffer)) {
        sym::IterMapResult injectivity = layout->DetectInjective();
        if (!injectivity->errors.empty()) {
          TVM_FFI_THROW(ValueError)
              << "Invalid layout for shared buffer `" << buffer->name
              << "`: the forward map must be injective. Details: "
              << injectivity->errors << ". Layout: " << layout->DebugOutput()
              << ". Check the layout passed to T.annotate_layout.";
        }
      }
      annotated_layout_map_.Set(buffer, layout);
    }
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    RecordBindAlias(op);
    // Record scalar Bind variable to its bound expression.
    // This enables tracking fragment buffer accesses through Bind values.
    if (auto prim_val = op->value.as<PrimExpr>()) {
      bind_var_to_expr_.Set(op->var, prim_val.value());
    }
    return Parent::Visit_(op);
  }

  // Helper: recursively collect fragment buffers from an expression,
  // following Bind value chains.
  void CollectFragmentBuffersFromExpr(const Expr &expr) {
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        expr,
        [this](const TensorLoadObj *bl) -> ffi::Expected<ffi::WalkResult> {
          if (auto tv = bl->source.as<TensorVar>()) {
            if (IsFragmentBuffer(tv.value())) {
              addToUseList(tv.value());
            }
          }
          return ffi::WalkResult::Advance();
        },
        [this](const VarObj *var_node,
               TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
          if (kind == kTVMFFIDefRegionKindNone) {
            Var var = GetRef<Var>(var_node);
            if (bind_var_to_expr_.count(var)) {
              CollectFragmentBuffersFromExpr(bind_var_to_expr_[var]);
            }
            return ffi::WalkResult::Skip();
          }
          return ffi::WalkResult::Advance();
        });
  }

  std::unique_ptr<AnalyzerContext> SnapshotAnalyzer() const {
    return std::make_unique<AnalyzerContext>(constraints);
  }

  Range CurrentThreadBounds() const {
    if (!region_thread_scope_stack_.empty()) {
      return region_thread_scope_stack_.back().thread_bounds;
    }
    live_analyzer_->SyncConstraintContext(constraints);
    return ComputeThreadBounds(thread_binding_, live_analyzer_);
  }

  // Logical thread index for the current collection point: the real
  // threadIdx.x Var when a launch_thread binding exists, otherwise constant
  // 0 (e.g. CPU serial launch). Never an unbound synthetic Var.
  PrimExpr CurrentThreadIndex() const {
    // Inside a SIMT_VF region the active thread var comes from that region's
    // own thread_extent binding rather than the enclosing kernel's.
    if (!region_thread_scope_stack_.empty()) {
      return region_thread_scope_stack_.back().thread_var;
    }
    if (thread_binding_.has_value()) {
      return thread_binding_.value();
    }
    return IntImm::Int32(0);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto tv = op->source.as<TensorVar>()) {
      RegisterTensorVar(tv.value());
    }
    return Parent::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      RegisterTensorVar(tv.value());
    }
    return Parent::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorRegionObj *op) final {
    if (auto tv = op->source.as<TensorVar>()) {
      RegisterTensorVar(tv.value());
    }
    return Parent::Visit_(op);
  }

  // Compute floating fragment buffers after collection is done.
  //
  // A "floating" fragment buffer is one that has accesses outside of any
  // TileOp (Copy, Gemm, Reduce, Parallel, etc.). For example:
  //
  //   T.copy(BlockMask[by, :], block_mask_f)  // block_mask_f accessed IN
  //   TileOp for i in T.Pipelined(N_S):
  //       if block_mask_f[i] >= 0:           // block_mask_f accessed OUTSIDE
  //       TileOp (floating!)
  //           T.copy(A[...], A_shared)
  //
  // In this example, `block_mask_f[i]` in the if-condition is a "floating"
  // access because it's not inside any TileOp. Such buffers need special
  // handling: they must be fully replicated across all threads since the
  // access pattern cannot be inferred from TileOp semantics.
  //
  // This function identifies these buffers by:
  // 1. Collecting all IR nodes that are inside TileOps (from infer_list_stmt_)
  // 2. Scanning the entire function body for fragment buffer accesses
  // 3. Any access not inside a TileOp means the buffer is "floating"
  // 4. Recording the thread_bounds at the point of each floating access
  void ComputeFloatingFragmentBuffers(const tirx::Function &func) {
    // Step 1: Collect all load/store nodes that are inside TileOps
    std::unordered_set<const Object *> nodes_in_tileops;
    auto collect_tileop_nodes = [&](const ObjectRef &root) {
      ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
          root,
          [&](const TensorLoadObj *op) -> ffi::Expected<ffi::WalkResult> {
            nodes_in_tileops.insert(op);
            return ffi::WalkResult::Advance();
          },
          [&](const TensorStoreObj *op) -> ffi::Expected<ffi::WalkResult> {
            nodes_in_tileops.insert(op);
            return ffi::WalkResult::Advance();
          });
    };
    for (const auto &stmt : infer_list_stmt_) {
      collect_tileop_nodes(stmt);
    }
    // PTO lane units are not in infer_list_stmt_ but their accesses are still
    // inside a TileOp-equivalent unit, not floating accesses.
    for (const auto &unit : pto_parallel_units_) {
      collect_tileop_nodes(unit.root);
    }

    // Step 2: Use a visitor to scan for floating accesses while tracking thread
    // context
    class FloatingBufferCollector
        : public tirx::StmtExprVisitorWithConstraintContext {
    public:
      using Base = tirx::StmtExprVisitorWithConstraintContext;
      using Base::Visit;
      using Base::Visit_;

      FloatingBufferCollector(
          const std::unordered_set<const Object *> &nodes_in_tileops,
          std::unordered_map<TensorVar, Range, ObjectPtrHash, ObjectPtrEqual>
              &floating_buffers)
          : nodes_in_tileops_(nodes_in_tileops),
            floating_buffers_(floating_buffers) {}

      void Run(const tirx::Function &f) {
        for (const Var &param : f->params) {
          if (auto tv = param.as<TensorVar>()) {
            for (const PrimExpr &dim : tv.value().shape()) {
              AppendConstraint(
                  sym::PredicateConstraint(dim >= MakeZero(dim.ty())));
            }
          }
        }
        Visit(f->body);
      }

      Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
        if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U &&
            !op->body_params.empty()) {
          if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
            if (tag_imm->value == "threadIdx.x") {
              Optional<PrimVar> prev_thread = thread_var_;
              thread_var_ = op->body_params[0].as_or_throw<PrimVar>();
              auto intr = Base::Visit_(op);
              thread_var_ = prev_thread;
              return intr;
            }
          }
        }
        return Base::Visit_(op);
      }

      Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
        if (auto tv = op->source.as<TensorVar>()) {
          CheckFloatingAccess(tv.value(), op);
        }
        return Base::Visit_(op);
      }

      Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
        if (auto tv = op->dest.as<TensorVar>()) {
          CheckFloatingAccess(tv.value(), op);
        }
        return Base::Visit_(op);
      }

    private:
      void CheckFloatingAccess(const TensorVar &buffer, const Object *node) {
        if (!IsFragmentBuffer(buffer))
          return;
        if (nodes_in_tileops_.find(node) != nodes_in_tileops_.end())
          return;
        // This is a floating access - record buffer with current thread_bounds
        if (floating_buffers_.find(buffer) != floating_buffers_.end())
          return; // Already recorded
        floating_buffers_.emplace(buffer, CurrentThreadBounds());
      }

      Range CurrentThreadBounds() const {
        live_analyzer_->SyncConstraintContext(constraints);
        return ComputeThreadBounds(thread_var_, live_analyzer_);
      }

      const std::unordered_set<const Object *> &nodes_in_tileops_;
      std::unordered_map<TensorVar, Range, ObjectPtrHash, ObjectPtrEqual>
          &floating_buffers_;
      Optional<PrimVar> thread_var_;
      mutable sym::Analyzer live_analyzer_;
    };

    auto collector = ffi::make_object<FloatingBufferCollector>(
        nodes_in_tileops, floating_fragment_buffers_);
    collector->Run(func);

    // Debug log floating fragment buffers
    if (!floating_fragment_buffers_.empty()) {
      DLOG(INFO)
          << "Floating fragment buffers (have accesses outside TileOps):";
      for (const auto &[buffer, thread_bounds] : floating_fragment_buffers_) {
        DLOG(INFO) << "    " << buffer
                   << " with thread_bounds: " << thread_bounds;
      }
    }
  }

  std::unordered_map<const VarObj *, Var> var_to_storage_root_;
  Map<Var, Array<TensorVar>> storage_root_to_tensors_;
  // Map from Bind variable to its bound expression
  Map<Var, PrimExpr> bind_var_to_expr_;
  // Scheme A dtype tags merged from Function attrs and kernel_root RegionStmt
  Map<Var, String> dtype_tags_;
  // Enclosing kernel_root annotations passed to ParseOperator
  BlockAnnotations current_block_annotations_;
  std::vector<ObjectRef> infer_list_stmt_;
  std::vector<TileOperator> infer_list_;
  // Fragment buffers that have accesses outside of TileOps.
  // These "floating" buffers need fully replicated layouts since their
  // access patterns cannot be inferred from TileOp semantics.
  // Maps buffer -> thread_bounds at the point of floating access.
  // See ComputeFloatingFragmentBuffers() for detailed explanation.
  std::unordered_map<TensorVar, Range, ObjectPtrHash, ObjectPtrEqual>
      floating_fragment_buffers_;
  std::unordered_map<TensorVar, std::vector<int>, ObjectPtrHash, ObjectPtrEqual>
      use_list_;
  // One reducer_update site inside a parallel nest: the infer_list_ index of
  // the enclosing ParallelOp plus the update's logical indices and
  // contribution expression. Assembled into ReducerUpdateSiteHints — reading
  // the CURRENT op object's loop layout through infer_list_ — every time a
  // FinalizeReducerV2Op runs InferLayout, so finalize can steer an
  // unconstrained dst toward the reduction's natural placement.
  struct ReducerUpdateSiteRecord {
    int infer_idx;
    Array<PrimExpr> indices;
    PrimExpr value;
  };
  // reducer storage root Var -> its update sites, in program order.
  std::unordered_map<const VarObj *, std::vector<ReducerUpdateSiteRecord>>
      reducer_update_sites_;
  // All reducer dst-steering knowledge, behind one interface (see the class
  // comment). Populated once in Run(), consulted at the commit point and by
  // the free-mode attempt runner.
  ReducerDstSteering steering_;
  // Per-op list of buffers it touches (fragment scope), used for prioritization
  std::unordered_map<int, std::vector<TensorVar>> op_touched_buffers_;
  // Real threadIdx.x binding of the enclosing launch_thread scope, when one
  // exists. Stays empty for targets without thread bindings (e.g. CPU),
  // where the logical thread index is the constant 0 and thread bounds are
  // [0, 1) — no synthetic fallback Var is ever created.
  Optional<PrimVar> thread_binding_;
  std::vector<RegionThreadScope> region_thread_scope_stack_;
  struct PtoParallelUnit {
    For root;
    Range lane_bounds;
  };
  // PTO SIMD_VF nesting stack. Only non-empty on the PTO target: entering a
  // SIMD_VF block under a non-PTO target keeps the stack empty so the
  // AscendC SIMD path is untouched.
  struct PtoSimdVFContext {
    Range lane_bounds;
  };
  std::vector<PtoSimdVFContext> pto_simd_ctx_stack_;
  // Whether the whole function targets PTO (keys contain "pto").
  bool target_is_pto_ = false;
  // PTO units captured during traversal. Each retains the original outermost
  // For and the lane bounds of the region it was collected from. Inference is
  // deferred until collection completes.
  std::vector<PtoParallelUnit> pto_parallel_units_;
  // PTO lane layouts keyed by the original outermost For node. These roots
  // are solved directly from the nest and never enter infer_list_ or the
  // generic layout worklist.
  Map<For, Fragment> pto_loop_layouts_;
  // Per-infer-list flag: this op was collected inside a PTO SIMD_VF block.
  std::vector<bool> in_pto_simd_vf_vec_;
  // Lane bounds [0, L) captured when the op was collected (valid only when
  // the matching in_pto_simd_vf_vec_ entry is true).
  std::vector<Optional<Range>> pto_lane_bounds_;
  std::vector<PrimExpr> thread_index_vec_;
  std::vector<Range> thread_bounds_vec_;
  std::vector<std::unique_ptr<AnalyzerContext>> analyzer_vec_;
  AnalyzerContext analyzer_;
  mutable sym::Analyzer live_analyzer_;
  L0SFBindings l0_sf_bindings_;
  Optional<Target> target_;
  LayoutMap annotated_layout_map_;

  std::vector<TileOperator> BackupInferList() {
    std::vector<TileOperator> back_infer_list;
    back_infer_list.reserve(infer_list_.size());
    for (auto &&p : infer_list_) {
      back_infer_list.push_back(p->Clone());
    }
    return back_infer_list;
  }

  // One complete free-mode attempt over `members`: seed pre-owned layouts
  // (used by the wide fallback), solve `attempt_root` first, propagate
  // breadth-first, then run the remaining members in program order. A
  // finalize that runs before its update nests are solved stays silent; the
  // reducer-edge wake in RunInferStep re-enqueues it the moment a site nest
  // solves (see ReducerDstSteering::FinalizesAwaitingSite), so every
  // completed attempt carries the verdict layout on its reserved dsts.
  // Returns the scored snapshot, or nullopt when the attempt dies on a
  // layout conflict. infer_list_ is restored to its entry state either way.
  struct AttemptOutcome {
    std::vector<TileOperator> infer_list;
    LayoutMap layout_map;
    AttemptCost cost;
  };
  std::optional<AttemptOutcome> RunOneAttempt(
      int attempt_root, const std::vector<int> &members,
      const LayoutMap &base_layout_map, const LayoutMap &strict_layout_map,
      const std::vector<std::pair<TensorVar, Fragment>> &seed_layouts,
      const LayoutCostModel &cost_model, int candidate_vector_size_limit = 0) {
    auto back_infer_list = BackupInferList();
    LayoutMap tmp_layout_map = base_layout_map;
    // A failed attempt can leave pending propagation work. Keep both the
    // queue and its membership flags local so no later attempt inherits it.
    std::deque<int> q;
    std::vector<bool> in_queue(infer_list_.size(), false);
    for (const auto &[buffer, fragment] : seed_layouts) {
      if (!tmp_layout_map.count(buffer)) {
        tmp_layout_map.Set(buffer, fragment);
      }
    }
    bool ok = true;
    std::string failure;
    try {
      // Only the root's first inference receives the candidate cap. Its
      // solved layout is frozen; propagation and later visits use normal args.
      RunInferStep(attempt_root, InferLevel::kFree, true, tmp_layout_map,
                   strict_layout_map, q, in_queue, candidate_vector_size_limit);
      FinishInferQueue(InferLevel::kFree, tmp_layout_map, strict_layout_map, q,
                       in_queue);
      for (int other : members) {
        if (other != attempt_root) {
          RunInferStep(other, InferLevel::kFree, true, tmp_layout_map,
                       strict_layout_map, q, in_queue);
          FinishInferQueue(InferLevel::kFree, tmp_layout_map, strict_layout_map,
                           q, in_queue);
        }
      }
    } catch (const LayoutConflictException &e) {
      ok = false;
      failure = e.what();
    } catch (const NormalizeIterException &e) {
      ok = false;
      failure = e.what();
    } catch (const LoopLayoutInjectiveException &e) {
      ok = false;
      failure = e.what();
    }
    std::optional<AttemptOutcome> outcome;
    if (ok) {
      AttemptCost cost = cost_model.Score(members, infer_list_, tmp_layout_map);
      outcome =
          AttemptOutcome{BackupInferList(), std::move(tmp_layout_map), cost};
    } else {
      DLOG(INFO) << "[InferInFreeMode] attempt root " << attempt_root
                 << " discarded: " << failure;
    }
    infer_list_ = std::move(back_infer_list);
    return outcome;
  }

  void InferInFreeMode(LayoutMap &layout_map,
                       const LayoutMap &strict_layout_map) {

    DLOG(INFO) << "Enforced layout maps:" << '\n';
    for (auto &&[k, v] : layout_map) {
      DLOG(INFO) << "    " << k << ": " << v->DebugOutput() << '\n';
    }
    DLOG(INFO) << '\n';

    // Group operators into connected components
    UnionFind<int> uf;
    for (size_t i = 0; i < infer_list_.size(); i++) {
      uf.MakeSet(static_cast<int>(i));
    }
    for (const auto &[buffer, infer_indices] : use_list_) {
      if (infer_indices.empty())
        continue;

      // Union all infer_list_ indices that share the same TensorVar object
      int first_idx = infer_indices[0];
      for (size_t i = 1; i < infer_indices.size(); i++) {
        uf.Union(first_idx, infer_indices[i]);
      }
    }
    // Additionally, union across buffers that share the same underlying
    // storage root (Var). This handles cases like reshape where multiple
    // TensorVar objects alias the same storage.
    for (const auto &[var, buffers] : storage_root_to_tensors_) {
      (void)var;
      std::vector<int> merged;
      for (const auto &buf : buffers) {
        auto it = use_list_.find(buf);
        if (it != use_list_.end()) {
          const auto &vec = it->second;
          merged.insert(merged.end(), vec.begin(), vec.end());
        }
      }
      if (merged.size() > 1) {
        std::sort(merged.begin(), merged.end());
        merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
        int first = merged[0];
        for (size_t i = 1; i < merged.size(); ++i) {
          uf.Union(first, merged[i]);
        }
      }
    }
    // (An epoch's update nests and its init/finalize ops now share the
    // reducer buffer in use_list_, so the union above already links them.)

    std::unordered_map<int, std::vector<int>> components;
    for (size_t i = 0; i < infer_list_.size(); i++) {
      int root = uf.Find(static_cast<int>(i));
      components[root].push_back(static_cast<int>(i));
    }
    // Create a map from root to buffers
    std::unordered_map<int, std::vector<TensorVar>> components_buffers;
    for (const auto &[buffer, infer_indices] : use_list_) {
      int root = uf.Find(infer_indices[0]);
      components_buffers[root].push_back(buffer);
    }
    // Keep components_buffers for debug purpose
    (void)components_buffers;

    // For each component, try each op as root, and determine the least
    // replicated one
    std::unique_ptr<LayoutCostModel> cost_model = LayoutCostModel::Create(
        tl_config::LayoutCostModelName(), target_.value());
    DLOG(INFO) << "[InferInFreeMode] cost model: " << cost_model->Name();
    for (auto &&[root, members] : components) {
      DLOG(INFO) << "======================= processing component " << root
                 << '\n';
      std::vector<TileOperator> best_infer_list;
      LayoutMap best_layout_map;
      AttemptCost best_cost;
      bool has_best = false;
      int best_infer_root = -1;

      auto adopt = [&](AttemptOutcome &&outcome, int attempt_root) {
        best_infer_list = std::move(outcome.infer_list);
        best_layout_map = std::move(outcome.layout_map);
        best_cost = outcome.cost;
        has_best = true;
        best_infer_root = attempt_root;
      };

      // Try the native plan first, then a scalar alternative at eligible
      // reducer roots. Scalar ownership can avoid replicated accumulator
      // slots; the existing cost model decides whether that is worthwhile.
      for (int attempt_infer_root : members) {
        const auto *loop = infer_list_[attempt_infer_root].as<ParallelOpNode>();
        bool try_scalar =
            cost_model->ExploreReducerScalarLayouts() && loop &&
            loop->HasReducerUpdates() && !loop->GetLoopLayout().defined() &&
            !loop->annotated_layout_unbound_.has_value() &&
            !loop->GetRoot()->annotations.count(attr::kCoalescedWidth);
        for (int candidate_vector_size_limit : {0, 1}) {
          if (candidate_vector_size_limit != 0 && !try_scalar) {
            continue;
          }
          DLOG(INFO) << "----------------------- try root "
                     << attempt_infer_root << " members " << members.size()
                     << " candidate_vector_size_limit="
                     << candidate_vector_size_limit << '\n';
          auto outcome = RunOneAttempt(
              attempt_infer_root, members, layout_map, strict_layout_map,
              /*seed_layouts=*/{}, *cost_model, candidate_vector_size_limit);
          if (!outcome) {
            continue;
          }
          DLOG(INFO) << "[InferInFreeMode] attempt root " << attempt_infer_root
                     << " cost model " << cost_model->Name()
                     << " output: mem=" << outcome->cost.mem
                     << " regs=" << outcome->cost.regs;
          // Ties keep the earliest root and its native plan. The scalar
          // alternative must improve the score to replace the same root.
          if (!has_best || outcome->cost.BetterThan(best_cost) ||
              (!best_cost.BetterThan(outcome->cost) &&
               attempt_infer_root < best_infer_root)) {
            adopt(std::move(*outcome), attempt_infer_root);
          }
        }
      }
      if (!has_best) {
        // Reducer-only rescue (dst-steering): the verdict can be an induced
        // narrow layout no consumer ordering can live with (e.g. a consumer
        // also reads a strict-pinned conflicting source), killing every
        // attempt. Retry once with the reserved dsts pre-seeded to the
        // universally readable wide layout — finalize stays silent (dst
        // owned) and consumers adapt, trading the narrow plan for a
        // compiling wide one. Components without reservations get no seeds
        // and fall through unchanged; a component that fails even this is a
        // genuine inference failure.
        auto seeds =
            steering_.FallbackSeeds(members, infer_list_, thread_bounds_vec_);
        if (!seeds.empty()) {
          DLOG(INFO) << "[InferInFreeMode] all attempts failed; retrying with "
                     << "wide fallback dst layouts";
          auto outcome = RunOneAttempt(members.front(), members, layout_map,
                                       strict_layout_map, seeds, *cost_model);
          if (outcome) {
            adopt(std::move(*outcome), members.front());
          }
        }
      }
      ICHECK(has_best) << "no available layout found" << '\n';
      // Apply the best plan for this component
      infer_list_ = std::move(best_infer_list);
      layout_map = best_layout_map;
      DLOG(INFO) << "[InferInFreeMode] final selection: attempt root "
                 << best_infer_root << " cost model " << cost_model->Name()
                 << " output: mem=" << best_cost.mem
                 << " regs=" << best_cost.regs;
    }
  }
};

// Ascend variant of the parallel-loop fuser. SIMD_VF bodies are opaque scalar
// CCE code, so fusion never descends into them; inside SIMT_VF a loop nest
// feeding reducer_update keeps its shape so ReducerPlanAndMaterialize can
// still recognize the per-axis reduction structure.
class ParallelLoopFuserSkipSimdVF : public ParallelLoopFuser {
public:
  using ParallelLoopFuser::Mutate;
  using ParallelLoopFuser::Mutate_;

  explicit ParallelLoopFuserSkipSimdVF(AnalyzerContext *analyzer = nullptr)
      : ParallelLoopFuser(analyzer) {}

  static Stmt Fuse(const Stmt &stmt) {
    AnalyzerContext analyzer;
    auto substituter =
        ffi::make_object<ParallelLoopFuserSkipSimdVF>(&analyzer);
    return substituter->Mutate(stmt).ValueOrUnchanged(stmt);
  }

private:
  bool PreserveParallelLoopNest(const ForObj *op) const final {
    if (!inside_simt_vf_) {
      return false;
    }
    bool has_reducer_update = false;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        op->body,
        [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
          if (call->op.same_as(reducer_update())) {
            has_reducer_update = true;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Advance();
        });
    return has_reducer_update;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    if (IsSimdVFRegion(op)) {
      return ffi::Unchanged();
    }
    bool previous_inside_simt_vf = inside_simt_vf_;
    if (IsSimtVFRegion(op)) {
      inside_simt_vf_ = true;
    }
    auto result = ParallelLoopFuser::Mutate_(op, mode);
    inside_simt_vf_ = previous_inside_simt_vf;
    return result;
  }

  bool inside_simt_vf_{false};
};

// Ascend variant of the post-inference validator. SIMD_VF bodies are opaque
// scalar CCE regions whose T.Parallel loops are lowered later by
// AscendSimdVFLowerParallel and never carry loop-layout annotations, so the
// "every parallel loop is annotated" invariant must not be checked inside
// them.
class AscendParallelLoopLayoutValidator : public ParallelLoopLayoutValidator {
public:
  using ParallelLoopLayoutValidator::Visit;

  static void Validate(const Stmt &stmt) {
    auto validator = ffi::make_object<AscendParallelLoopLayoutValidator>();
    validator->Visit(stmt);
  }

private:
  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (IsSimdVFRegion(op)) {
      return std::nullopt;
    }
    return tirx::StmtExprVisitor::Visit_(op);
  }
};

class LayoutInferencer : public tirx::StmtExprMutatorWithConstraintContext {
public:
  using Parent = tirx::StmtExprMutatorWithConstraintContext;
  using Parent::Mutate;
  using Parent::Mutate_;

  explicit LayoutInferencer(LayoutInferenceResult result)
      : result_(std::move(result)) {}

  static tirx::Function Substitute(tirx::Function f) {
    auto *fptr = f.CopyOnWrite();
    fptr->body = AsSeqStmt(ParallelLoopFuserSkipSimdVF::Fuse(f->body));
    auto collector = ffi::make_object<BufferUseDefCollector>();
    collector->Collect(f);
    auto result = collector->Run();
    auto substituter = ffi::make_object<LayoutInferencer>(std::move(result));
    return substituter->Apply(std::move(f));
  }

private:
  tirx::Function Apply(tirx::Function f) {
    AddParamConstraints(f);
    auto body_res = Mutate(f->body, ffi::InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = AsSeqStmt(std::move(body_res).ValueUnchecked());
    }
    return f;
  }

  /**
   * @brief Visit and mutate a kernel_root / VF RegionStmt to attach inferred
   *        layout information.
   */
  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    if (IsSimdVFRegion(op)) {
      // Gate on this block, not on the function: only a SIMD_VF block that
      // actually holds lane-annotated T.Parallel roots needs the descent (to
      // write the lane fragment onto those loops). Every other block — a
      // non-PTO target, or a hand-written VMI region without T.Parallel —
      // keeps the baseline early return, so the AscendC SIMT path sees the
      // same IR it saw before this feature and one region never decides for
      // another.
      if (!ContainsPtoSimdRoot(op->body)) {
        return ffi::Unchanged();
      }
      // Descend for the lane annotations; only the kLayoutMap writeback is
      // skipped for the block itself.
      bool saved_inside_pto_simd_vf = inside_pto_simd_vf_;
      inside_pto_simd_vf_ = true;
      auto body_res = Mutate(op->body, mode);
      inside_pto_simd_vf_ = saved_inside_pto_simd_vf;
      if (body_res.UnchangedOrSameAs(op->body)) {
        return ffi::Unchanged();
      }
      RegionStmt region = GetRef<RegionStmt>(op);
      region.CopyOnWrite()->body =
          AsSeqStmt(std::move(body_res).ValueUnchecked());
      return region;
    }
    if (!IsKernelRootRegion(op)) {
      return Parent::Mutate_(op, mode);
    }
    auto body_res = Mutate(op->body, mode);
    RegionStmt region = GetRef<RegionStmt>(op);
    auto *region_ptr = region.CopyOnWrite();
    if (!body_res.UnchangedOrSameAs(op->body)) {
      region_ptr->body = AsSeqStmt(std::move(body_res).ValueUnchecked());
    }
    auto *dict_ptr = region_ptr->attrs.CopyOnWrite();
    dict_ptr->dict.Set(attr::kLayoutMap, result_.layout_map);
    return region;
  }

  /*! Whether this SIMD_VF body holds a Parallel loop that the PTO lane
   * path annotated (the roots collected from the PTO lane context). */
  bool ContainsPtoSimdRoot(const Stmt &body) const {
    if (result_.pto_simd_parallel_roots.empty()) {
      return false;
    }
    bool found = false;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        body, [&](const ForObj *for_node) -> ffi::Expected<ffi::WalkResult> {
          if (result_.pto_simd_parallel_roots.count(for_node) != 0) {
            found = true;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Advance();
        });
    return found;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    if (inside_pto_simd_vf_ && op->kind == ForKind::kParallel &&
        pto::UsesExplicitSIMD(op->body)) {
      // Explicit SIMD loops already iterate vector blocks. Generic layout
      // annotations would flatten and unroll them as scalar lane loops.
      return ffi::Unchanged();
    }
    For root = GetRef<For>(op);
    if (!result_.for_map.count(root)) {
      return Parent::Mutate_(op, mode);
    }

    auto mutated = Parent::Mutate_(op, mode);
    For for_node =
        std::move(mutated).ValueOrUnchanged(Stmt(root)).as_or_throw<For>();

    auto loop_layout = result_.for_map[root];

    // Store the loop layout as an annotation on the For node (outermost)
    auto *for_ptr = for_node.CopyOnWrite();
    if (result_.pto_simd_parallel_roots.count(op)) {
      // PTO SIMD lane fragment: separate key so SIMT lowering (LowerTileOp,
      // AscendSimdVFLowerParallel) never consumes it as a thread layout.
      for_ptr->annotations.Set(attr::kPtoParallelLoopLayout, loop_layout);
      return for_node;
    }
    for_ptr->annotations.Set(attr::kParallelLoopLayout, loop_layout);
    if (result_.padding_guard_map.count(root)) {
      for_ptr->annotations.Set(attr::kParallelLoopRequiresPaddingGuard,
                               result_.padding_guard_map[root]);
    }

    // Store the predicate as an annotation if it exists and is not trivially
    // true
    if (result_.predicate_map.count(root)) {
      PrimExpr predicate =
          GetSyncedAnalyzer()->Simplify(result_.predicate_map[root]);
      // Only store predicate if it's not trivially true
      if (!IsConstInt(predicate, 1)) {
        for_ptr->annotations.Set(attr::kParallelLoopPredicate, predicate);
      }
    }

    return for_node;
  }

private:
  const LayoutInferenceResult result_;
  bool inside_pto_simd_vf_ = false;
};

tvm::transform::Pass AscendLayoutInference() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, const IRModule &m,
                      const PassContext &ctx) {
    (void)m;
    (void)ctx;
    f = LayoutInferencer::Substitute(std::move(f));
    // Validate parallel loop layout annotations
    AscendParallelLoopLayoutValidator::Validate(f->body);
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.AscendLayoutInference");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.AscendLayoutInference",
                        AscendLayoutInference);
}

} // namespace ascend
} // namespace tl
} // namespace tvm
