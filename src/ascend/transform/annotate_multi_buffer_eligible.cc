/*!
 * \file annotate_multi_buffer_eligible.cc
 * \brief Scheduled-TIR analysis: for each For loop, decide which on-chip
 *        buffers can be multi-buffered and record the set on the For's
 *        annotations under "multi_buffer_eligible".
 *
 *  Runs after NormalizeControlFlowForSchedule and MaterializeScheduleUnits,
 *  then decodes the shared IRStructure. Buffer-dependent loop bounds are
 *  therefore explicit tasks, while manual T.Stage requests are available when
 *  recovering the logical write-before-read order. Materialization flattens
 *  IfThenElse into guarded sibling nodes, so write-first analysis reasons
 *  about guard equivalence and implication instead of relying on nested
 *  statement shape.
 *
 *  Automatic claims form the deepest disjoint loop frontier that completely
 *  covers a storage's ordinary accesses; owner-external fills may initialize
 *  every physical version in ordinary modes. Ordinary owners must write the
 *  storage before any read; write-counter owners may retain an earlier value,
 *  but their updates must still be write-first. If descendant loops cover
 *  only part of an epoch (for example, a row-writing loop followed by a
 *  whole-buffer consumer), the claim is
 *  promoted to a write-first ancestor. Independent sibling loops may
 *  therefore become multiple owners of one storage.
 *
 *  Frontend may pre-set the annotation. A storage named by any explicit claim
 *  is excluded from automatic owner inference across the whole kernel; the
 *  explicit claim is preserved unless the storage is already manually
 *  versioned or pinned to one version without an explicit mode. Other buffers
 *  proven eligible are added automatically.
 *  T.annotate_buffer_versions({buf: 1}) removes the storage from eligibility;
 *  (1, mode) retains eligibility.
 */
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ascend/transform/auto_schedule/ir_structure.h"
#include "ascend/transform/auto_schedule/kernel_rewriter.h"
#include "ascend/transform/auto_schedule/memory_detector.h"
#include "ascend/transform/auto_schedule/multi_buffer.h"
#include "ascend/transform/auto_schedule/scheduled_tir.h"
#include "ascend/transform/buffer_version.h"
#include "op/builtin.h"
#include "op/utils.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ascend;
using namespace ffi;

namespace {

using StorageSet =
    std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;
using ControlStorageClaims =
    std::unordered_map<ControlNode *, std::vector<Var>>;

Array<Var> NormalizeEligibleStorages(const Any &annotation) {
  Array<Var> result;
  StorageSet seen;
  for (const Any &item : annotation.as_or_throw<Array<Any>>()) {
    Var storage{ffi::UnsafeInit{}};
    if (auto tv = item.try_cast<tirx::TensorVar>()) {
      storage = tv.value();
    } else if (auto var = item.try_cast<Var>()) {
      storage = var.value();
    } else {
      LOG(FATAL) << "'" << kMultiBufferEligible
                 << "' entries must be TensorVar or Var objects, got " << item;
    }
    if (seen.insert(storage).second)
      result.push_back(storage);
  }
  return result;
}

// ---------------------------------------------------------------------------
// WriteFirstClassifier: program-order classification of a storage's access
// pattern inside a Stmt. All Buffer aliases sharing buffer->data participate.
//
// Four-state lattice:
//   kUntouched         — subtree provably never accesses the buffer
//   kMaybeWriteFirst   — either kUntouched or kWriteFirst (write not certain
//                        but no read-before-write risk)
//   kWriteFirst        — first access is a guaranteed write
//   kReadFirst         — a read may happen before any guaranteed write
//                        (absorbing/unsafe state)
//
// Both kUntouched and kMaybeWriteFirst and kWriteFirst are "safe" for
// multi-buffering (prior content is irrelevant). kReadFirst is not. This is
// deliberately a storage-granular heuristic: a write to any region is treated
// as making the storage write-first; it does not prove that every later-read
// region was overwritten. Kernels carrying untouched regions across iterations
// must opt out via T.annotate_buffer_versions({buf: 1}) or explicitly choose an
// owner whose epoch overwrites the complete read footprint.
// ---------------------------------------------------------------------------
enum class AccessOrder {
  kUntouched,
  kMaybeWriteFirst,
  kWriteFirst,
  kReadFirst,
};

// Terminal states determine the answer; further sub-events cannot change it.
bool IsTerminal(AccessOrder order) {
  return order == AccessOrder::kReadFirst || order == AccessOrder::kWriteFirst;
}

// Sequential composition of two sub-events in program order. Terminal states
// absorb the suffix; a conditional write followed by a read remains read-first
// because the write may have been skipped.
AccessOrder SeqCompose(AccessOrder first, AccessOrder second) {
  if (IsTerminal(first))
    return first;
  if (first == AccessOrder::kUntouched)
    return second;
  if (second == AccessOrder::kUntouched)
    return AccessOrder::kMaybeWriteFirst;
  return second;
}

// Merge mutually exclusive then/else branch classifications.
AccessOrder MergeIfThenElse(AccessOrder then_order, AccessOrder else_order) {
  if (then_order == AccessOrder::kReadFirst ||
      else_order == AccessOrder::kReadFirst) {
    return AccessOrder::kReadFirst;
  }
  if (then_order == AccessOrder::kUntouched &&
      else_order == AccessOrder::kUntouched) {
    return AccessOrder::kUntouched;
  }
  if (then_order == AccessOrder::kWriteFirst &&
      else_order == AccessOrder::kWriteFirst) {
    return AccessOrder::kWriteFirst;
  }
  return AccessOrder::kMaybeWriteFirst;
}

// Merge a single then branch with an implicit untouched else branch.
AccessOrder MergeIfThenOnly(AccessOrder then_order) {
  if (then_order == AccessOrder::kReadFirst)
    return AccessOrder::kReadFirst;
  if (then_order == AccessOrder::kUntouched)
    return AccessOrder::kUntouched;
  return AccessOrder::kMaybeWriteFirst;
}

// A possibly skipped scope cannot provide a guaranteed first write.
AccessOrder DemoteIfNotMustExecute(AccessOrder order, bool must_execute) {
  if (!must_execute && order == AccessOrder::kWriteFirst)
    return AccessOrder::kMaybeWriteFirst;
  return order;
}

AccessOrder AssumeForExecutes(AccessOrder body) {
  // NOTE: intentionally aggressive. Treat every For as executing at least
  // once, and assume a maybe-write-first body takes a writing path in some
  // iteration. A zero-trip or fully skipped loop may therefore make a later
  // read appear to have a preceding write.
  return body == AccessOrder::kMaybeWriteFirst ? AccessOrder::kWriteFirst
                                               : body;
}

class WriteFirstClassifier {
public:
  explicit WriteFirstClassifier(bool physical_reads = false,
                                TensorStorageRootMap storage_roots = {})
      : impl_(ffi::make_object<Impl>(physical_reads,
                                     std::move(storage_roots))) {}

  AccessOrder Classify(const Stmt &s, const Var &storage) {
    return impl_->Classify(s, storage);
  }

  AccessOrder Classify(const PrimExpr &e, const Var &storage) {
    return impl_->Classify(e, storage);
  }

private:
  class Impl : public StmtExprVisitor {
   public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;

    Impl(bool physical_reads, TensorStorageRootMap storage_roots)
        : physical_reads_(physical_reads),
          storage_roots_(std::move(storage_roots)) {}

    AccessOrder Classify(const Stmt &s, const Var &storage) {
      target_storage_ = storage;
      result_ = AccessOrder::kUntouched;
      Visit(s);
      return result_;
    }

    AccessOrder Classify(const PrimExpr &e, const Var &storage) {
      target_storage_ = storage;
      result_ = AccessOrder::kUntouched;
      Visit(e);
      return result_;
    }

   private:
    bool physical_reads_;
    TensorStorageRootMap storage_roots_;
    Var target_storage_{ffi::UnsafeInit{}};
    AccessOrder result_ = AccessOrder::kUntouched;

    bool MatchesTarget(const Expr &source) const {
      if (auto v = source.as<Var>()) {
        return ResolveTensorStorageRoot(v.value(), storage_roots_)
            .same_as(target_storage_);
      }
      return false;
    }

    template <typename F> AccessOrder ClassifyLocal(F f) {
      AccessOrder saved = result_;
      result_ = AccessOrder::kUntouched;
      f();
      AccessOrder local = result_;
      result_ = saved;
      return local;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit(ffi::AnyView value) final {
      if (IsTerminal(result_))
        return ffi::VisitInterrupt{};
      return StmtExprVisitor::Visit(value);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
      for (const auto &idx : op->indices) {
        Visit(idx);
        if (IsTerminal(result_))
          return ffi::VisitInterrupt{};
      }
      if (MatchesTarget(op->source))
        result_ = AccessOrder::kReadFirst;
      return IsTerminal(result_) ? ffi::Optional<ffi::VisitInterrupt>(
                                       ffi::VisitInterrupt{})
                                 : std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
      // value first, then indices, then the store itself.
      Visit(op->value);
      if (IsTerminal(result_))
        return ffi::VisitInterrupt{};
      for (const auto &idx : op->indices) {
        Visit(idx);
        if (IsTerminal(result_))
          return ffi::VisitInterrupt{};
      }
      if (MatchesTarget(op->dest))
        result_ = AccessOrder::kWriteFirst;
      return IsTerminal(result_) ? ffi::Optional<ffi::VisitInterrupt>(
                                       ffi::VisitInterrupt{})
                                 : std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorRegionObj *op) final {
      for (const Range &r : op->region) {
        Visit(r->begin);
        if (IsTerminal(result_))
          return ffi::VisitInterrupt{};
        Visit(r->extent);
        if (IsTerminal(result_))
          return ffi::VisitInterrupt{};
      }
      if (MatchesTarget(op->source))
        result_ = AccessOrder::kReadFirst;
      return IsTerminal(result_) ? ffi::Optional<ffi::VisitInterrupt>(
                                       ffi::VisitInterrupt{})
                                 : std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const SeqStmtObj *op) final {
      for (const auto &s : op->seq) {
        Visit(s);
        if (IsTerminal(result_))
          return ffi::VisitInterrupt{};
      }
      return std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const EvaluateObj *op) final {
      return Visit(op->value);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
      Visit(op->begin);
      if (IsTerminal(result_))
        return ffi::VisitInterrupt{};
      Visit(op->end);
      if (IsTerminal(result_))
        return ffi::VisitInterrupt{};
      Visit(op->step);
      if (IsTerminal(result_))
        return ffi::VisitInterrupt{};
      tl::VisitAnnotationsMapWith(
          op->annotations,
          [this](const Expr &e) {
            if (!IsTerminal(result_))
              Visit(e);
          },
          [this](const Var &v) {
            if (!IsTerminal(result_))
              Visit(v);
          });
      if (IsTerminal(result_))
        return ffi::VisitInterrupt{};
      auto body = ClassifyLocal([&] { Visit(op->body); });
      result_ = SeqCompose(result_, AssumeForExecutes(body));
      return IsTerminal(result_) ? ffi::Optional<ffi::VisitInterrupt>(
                                       ffi::VisitInterrupt{})
                                 : std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj *op) final {
      Visit(op->condition);
      if (IsTerminal(result_))
        return ffi::VisitInterrupt{};
      auto t = ClassifyLocal([&] { Visit(op->then_case); });
      AccessOrder branch;
      if (op->else_case.has_value()) {
        auto e = ClassifyLocal([&] { Visit(op->else_case.value()); });
        branch = MergeIfThenElse(t, e);
      } else {
        branch = MergeIfThenOnly(t);
      }
      result_ = SeqCompose(result_, branch);
      return IsTerminal(result_) ? ffi::Optional<ffi::VisitInterrupt>(
                                       ffi::VisitInterrupt{})
                                 : std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
      return Visit(op->value);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
      for (const Expr &arg : op->args) {
        Visit(arg);
        if (IsTerminal(result_))
          return ffi::VisitInterrupt{};
      }
      if (op->attrs.defined()) {
        tl::VisitAnnotationsMapWith(
            op->attrs->dict,
            [this](const Expr &e) {
              if (!IsTerminal(result_))
                Visit(e);
            },
            [this](const Var &v) {
              if (!IsTerminal(result_))
                Visit(v);
            });
        if (IsTerminal(result_))
          return ffi::VisitInterrupt{};
      }
      return Visit(op->body);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const WhileObj *op) final {
      Visit(op->condition);
      if (IsTerminal(result_))
        return ffi::VisitInterrupt{};
      auto body = ClassifyLocal([&] { Visit(op->body); });
      result_ = SeqCompose(
          result_, DemoteIfNotMustExecute(body, /*must_execute=*/false));
      return IsTerminal(result_) ? ffi::Optional<ffi::VisitInterrupt>(
                                       ffi::VisitInterrupt{})
                                 : std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
      if (physical_reads_) {
        // Some TileOps encode a destination as `w` even when they accumulate
        // onto it (for example reduce(clear=false)). Reuse physical access
        // accounting for the input side; this does not require dense writes.
        MemoryAccessDetector accesses(
            MemoryAccessDetector::AccessMode::kPhysical, {}, storage_roots_);
        accesses.Analyze(Evaluate(ffi::GetRef<Call>(op)));
        for (const TensorRegion &read : accesses.GetReadRegions()) {
          if (MatchesTarget(read->source)) {
            result_ = AccessOrder::kReadFirst;
            return ffi::VisitInterrupt{};
          }
        }
      }
      static const Op &region_op = tl::region();
      static const Op &access_ptr_op = tl::access_ptr();

      if (op->op.same_as(region_op)) {
        HandleRegionCall(op);
        return IsTerminal(result_) ? ffi::Optional<ffi::VisitInterrupt>(
                                         ffi::VisitInterrupt{})
                                   : std::nullopt;
      }
      if (op->op.same_as(access_ptr_op)) {
        HandleAccessPtrCall(op);
        return IsTerminal(result_) ? ffi::Optional<ffi::VisitInterrupt>(
                                         ffi::VisitInterrupt{})
                                   : std::nullopt;
      }

      bool has_tensor_region_arg = false;
      for (const auto &arg : op->args) {
        if (arg.as<TensorRegionObj>() != nullptr) {
          has_tensor_region_arg = true;
          break;
        }
      }
      if (has_tensor_region_arg) {
        for (const auto &arg : op->args) {
          if (const auto *tr = arg.as<TensorRegionObj>()) {
            for (const Range &r : tr->region) {
              Visit(r->begin);
              if (IsTerminal(result_))
                return ffi::VisitInterrupt{};
              Visit(r->extent);
              if (IsTerminal(result_))
                return ffi::VisitInterrupt{};
            }
          } else {
            Visit(arg);
            if (IsTerminal(result_))
              return ffi::VisitInterrupt{};
          }
        }
        tl::VisitCallAttrsWith(
            op->attrs,
            [this](const Expr &e) {
              if (!IsTerminal(result_))
                Visit(e);
            },
            [this](const Var &v) {
              if (!IsTerminal(result_))
                Visit(v);
            });
        if (IsTerminal(result_))
          return ffi::VisitInterrupt{};
        MemoryAccessDetector accesses(
            MemoryAccessDetector::AccessMode::kLogical, {}, storage_roots_);
        accesses.Analyze(Evaluate(ffi::GetRef<Call>(op)));
        for (const TensorRegion &read : accesses.GetReadRegions()) {
          if (MatchesTarget(read->source)) {
            result_ = AccessOrder::kReadFirst;
            return ffi::VisitInterrupt{};
          }
        }
        for (const Var &opaque : accesses.GetOpaqueAccessVars()) {
          if (MatchesTarget(opaque)) {
            result_ = AccessOrder::kReadFirst;
            return ffi::VisitInterrupt{};
          }
        }
        for (const TensorRegion &write : accesses.GetWriteRegions()) {
          if (MatchesTarget(write->source)) {
            result_ = AccessOrder::kWriteFirst;
            return ffi::VisitInterrupt{};
          }
        }
        return std::nullopt;
      }

      for (const auto &arg : op->args) {
        Visit(arg);
        if (IsTerminal(result_))
          return ffi::VisitInterrupt{};
      }
      tl::VisitCallAttrsWith(
          op->attrs,
          [this](const Expr &e) {
            if (!IsTerminal(result_))
              Visit(e);
          },
          [this](const Var &v) {
            if (!IsTerminal(result_))
              Visit(v);
          });
      return IsTerminal(result_) ? ffi::Optional<ffi::VisitInterrupt>(
                                       ffi::VisitInterrupt{})
                                 : std::nullopt;
    }

    // tl.region(TensorLoad|TensorRegion, access_type, extents...)
    //   access_type: bit 0 = read, bit 1 = write.
    void HandleRegionCall(const CallObj *op) {
      if (op->args.size() < 2) {
        for (const auto &arg : op->args) {
          Visit(arg);
          if (IsTerminal(result_))
            return;
        }
        return;
      }
      const auto *mode = op->args[1].as<IntImmObj>();
      if (!mode) {
        for (const auto &arg : op->args) {
          Visit(arg);
          if (IsTerminal(result_))
            return;
        }
        return;
      }
      Expr source{ffi::UnsafeInit{}};
      bool decoded = false;
      if (const auto *bl = op->args[0].as<TensorLoadObj>()) {
        for (const auto &idx : bl->indices) {
          Visit(idx);
          if (IsTerminal(result_))
            return;
        }
        source = bl->source;
        decoded = true;
      } else if (const auto *tr = op->args[0].as<TensorRegionObj>()) {
        for (const Range &r : tr->region) {
          Visit(r->begin);
          if (IsTerminal(result_))
            return;
          Visit(r->extent);
          if (IsTerminal(result_))
            return;
        }
        source = tr->source;
        decoded = true;
      }
      if (!decoded) {
        for (const auto &arg : op->args) {
          Visit(arg);
          if (IsTerminal(result_))
            return;
        }
        return;
      }
      for (size_t i = 2; i < op->args.size(); ++i) {
        Visit(op->args[i]);
        if (IsTerminal(result_))
          return;
      }
      if (MatchesTarget(source)) {
        int m = static_cast<int>(tl::IntImmVal(mode));
        if (m & 1)
          result_ = AccessOrder::kReadFirst;
        else if (m & 2)
          result_ = AccessOrder::kWriteFirst;
      }
    }

    // tl.access_ptr(TensorLoad|TensorRegion, extent, rw_mask)
    //   rw_mask: bit 0 = read, bit 1 = write.
    void HandleAccessPtrCall(const CallObj *op) {
      if (op->args.size() < 3) {
        for (const auto &arg : op->args) {
          Visit(arg);
          if (IsTerminal(result_))
            return;
        }
        return;
      }
      const auto *mask = op->args[2].as<IntImmObj>();
      if (!mask) {
        for (const auto &arg : op->args) {
          Visit(arg);
          if (IsTerminal(result_))
            return;
        }
        return;
      }
      Expr source{ffi::UnsafeInit{}};
      bool decoded = false;
      if (const auto *bl = op->args[0].as<TensorLoadObj>()) {
        for (const auto &idx : bl->indices) {
          Visit(idx);
          if (IsTerminal(result_))
            return;
        }
        source = bl->source;
        decoded = true;
      } else if (const auto *tr = op->args[0].as<TensorRegionObj>()) {
        for (const Range &r : tr->region) {
          Visit(r->begin);
          if (IsTerminal(result_))
            return;
          Visit(r->extent);
          if (IsTerminal(result_))
            return;
        }
        source = tr->source;
        decoded = true;
      }
      if (!decoded) {
        for (const auto &arg : op->args) {
          Visit(arg);
          if (IsTerminal(result_))
            return;
        }
        return;
      }
      Visit(op->args[1]);
      if (IsTerminal(result_))
        return;
      if (MatchesTarget(source)) {
        int rw = static_cast<int>(tl::IntImmVal(mask));
        if (rw & 1)
          result_ = AccessOrder::kReadFirst;
        else if (rw & 2)
          result_ = AccessOrder::kWriteFirst;
      }
    }
  };

  ffi::ObjectPtr<Impl> impl_;
};

int RequestedStage(const IRStructure *node) {
  int stage = node->GetStage();
  return stage == kUnscheduledStage ? 0 : stage;
}

std::vector<const IRStructure *>
GetWriteFirstOrder(const std::vector<std::shared_ptr<IRStructure>> &nodes) {
  std::vector<const IRStructure *> result;
  result.reserve(nodes.size());
  bool has_requested_stage = false;
  for (const auto &node : nodes) {
    result.push_back(node.get());
    has_requested_stage |= node->GetStage() != kUnscheduledStage;
  }
  if (has_requested_stage) {
    std::stable_sort(result.begin(), result.end(),
                     [](const IRStructure *lhs, const IRStructure *rhs) {
                       return RequestedStage(lhs) < RequestedStage(rhs);
                     });
  }
  return result;
}

// MaterializeScheduleUnits turns structured branches into guarded siblings.
// Track the condition under which an earlier guaranteed write has occurred,
// and prove that every later read executes only inside that condition. This
// recovers both equal guards and exhaustive opposite guards without rebuilding
// an IfThenElse tree.
// `writes_only` checks how an update starts, allowing read-only Tasks to retain
// the preceding value. It includes implicit reads of writing Tasks, but keeps
// the same storage-level and For-execution assumptions as ordinary eligibility.
class IRWriteFirstClassifier {
public:
  static AccessOrder
  Classify(const std::vector<std::shared_ptr<IRStructure>> &nodes,
           const Var &storage, const ConstrSet &outer_ctx,
           const TensorStorageRootMap &storage_roots = {},
           bool writes_only = false) {
    State state;
    for (const IRStructure *node : GetWriteFirstOrder(nodes)) {
      if (!writes_only || node->WritesStorage(storage))
        ProcessNode(node, storage, outer_ctx, storage_roots, &state,
                    writes_only);
      if (state.unsafe)
        return AccessOrder::kReadFirst;
    }
    if (!state.touched)
      return AccessOrder::kUntouched;
    return IsCovered(IntImm::Bool(true), state.written_guard, outer_ctx)
               ? AccessOrder::kWriteFirst
               : AccessOrder::kMaybeWriteFirst;
  }

private:
  struct State {
    bool touched{false};
    bool unsafe{false};
    PrimExpr written_guard{IntImm::Bool(false)};
  };

  static bool IsCovered(const PrimExpr &access_guard,
                        const PrimExpr &written_guard,
                        const ConstrSet &outer_ctx) {
    return GuardsEquivalent(access_guard, written_guard, outer_ctx) ||
           GuardImplies(access_guard, written_guard, outer_ctx);
  }

  static PrimExpr MergeWriteGuard(const PrimExpr &known, const PrimExpr &added,
                                  const ConstrSet &outer_ctx) {
    if (prim::IsZero(known))
      return added;
    if (prim::IsZero(added) || GuardsEquivalent(known, added, outer_ctx) ||
        GuardImplies(added, known, outer_ctx)) {
      return known;
    }
    if (GuardImplies(known, added, outer_ctx))
      return added;
    return known || added;
  }

  static void ProcessAccess(AccessOrder order, const PrimExpr &active_guard,
                            const ConstrSet &outer_ctx, State *state) {
    ICHECK(state != nullptr);
    if (order == AccessOrder::kUntouched || state->unsafe)
      return;
    state->touched = true;
    if (order == AccessOrder::kReadFirst) {
      state->unsafe = !IsCovered(active_guard, state->written_guard, outer_ctx);
      return;
    }
    if (order == AccessOrder::kWriteFirst) {
      state->written_guard =
          MergeWriteGuard(state->written_guard, active_guard, outer_ctx);
    }
  }

  static AccessOrder ClassifyPayload(const IRStructure *node,
                                     const Var &storage,
                                     const TensorStorageRootMap &storage_roots,
                                     bool writes_only) {
    WriteFirstClassifier classifier(/*physical_reads=*/writes_only,
                                    storage_roots);
    if (node->IsTask()) {
      return classifier.Classify(static_cast<const TaskNode *>(node)->stmt,
                                 storage);
    }

    const auto *control = static_cast<const ControlNode *>(node);
    AccessOrder header = classifier.Classify(control->task->stmt, storage);
    if (header == AccessOrder::kReadFirst ||
        header == AccessOrder::kWriteFirst) {
      return header;
    }

    // Keep the legacy loop summary, including its conservative loss of
    // incoming conditional writes and earlier-trip writes before an RMW.
    // This only guides owner inference; explicit write-counter owners can
    // express updates that the four-state heuristic does not recognize.
    AccessOrder body =
        Classify(control->children, storage, control->GetLoopBodyContext(),
                 storage_roots, writes_only);
    return SeqCompose(header, AssumeForExecutes(body));
  }

  static void ProcessNode(const IRStructure *node, const Var &storage,
                          const ConstrSet &outer_ctx,
                          const TensorStorageRootMap &storage_roots,
                          State *state, bool writes_only) {
    PrimExpr active_guard = IntImm::Bool(true);
    WriteFirstClassifier classifier(/*physical_reads=*/false, storage_roots);
    for (const auto &guard : node->GetGuards()) {
      if (guard->IsCondition()) {
        const PrimExpr &condition =
            static_cast<const ConditionGuard *>(guard.get())->condition;
        ProcessAccess(classifier.Classify(condition, storage), active_guard,
                      outer_ctx, state);
        active_guard =
            prim::IsOne(active_guard) ? condition : active_guard && condition;
        continue;
      }

      const auto *attribute = static_cast<const AttributeGuard *>(guard.get());
      if (auto node_expr = attribute->node.try_cast<PrimExpr>()) {
        ProcessAccess(classifier.Classify(node_expr.value(), storage),
                      active_guard, outer_ctx, state);
      }
    }
    ProcessAccess(
        ClassifyPayload(node, storage, storage_roots, writes_only),
        active_guard, outer_ctx, state);
  }
};

// ---------------------------------------------------------------------------
// MultiBufferOwnerPlanner: for each storage, choose the deepest set of
// disjoint structural loops that covers every ordinary access. Independently
// rewritable fills may remain outside the frontier in ordinary modes. A loop
// is selected only when its descendants do not already provide complete
// coverage and its stage-ordered body satisfies the mode's write-first rule.
// ---------------------------------------------------------------------------
class MultiBufferOwnerPlanner {
public:
  static ControlStorageClaims
  Plan(const std::vector<std::shared_ptr<IRStructure>> &root,
       const StorageSet &excluded_storages, const StorageSet &write_counters,
       const L0StorageGroups &groups,
       const TensorStorageRootMap &storage_roots) {
    MultiBufferOwnerPlanner planner(storage_roots);
    StorageSet seen;
    for (const auto &node : root) {
      for (const Var &storage : node->GetOnChipStorages()) {
        Var representative = groups.Representative(storage);
        if (!seen.insert(representative).second ||
            excluded_storages.count(representative))
          continue;
        Array<Var> members = groups.Members(storage);
        bool write_counter = write_counters.count(representative);
        CoveragePlan plan = planner.PlanList(root, members, write_counter);
        ICHECK(!write_counter || (plan.IsComplete() && !plan.owners.empty()))
            << "Cannot infer complete loop owners for write_counter storage "
            << storage->name
            << "; put every access, including fills, inside a loop and write "
               "each new value before updating it, or select the update "
               "scope explicitly with multi_buffer_eligible";
        if (!plan.IsComplete())
          continue;
        for (ControlNode *owner : plan.owners)
          for (const Var &member : members)
            planner.claims_[owner].push_back(member);
      }
    }
    for (const Var &storage : write_counters)
      ICHECK(excluded_storages.count(storage) ||
             seen.count(groups.Representative(storage)))
          << "write_counter storage " << storage->name
          << " has no accesses from which to infer an owner loop";
    return std::move(planner.claims_);
  }

private:
  explicit MultiBufferOwnerPlanner(TensorStorageRootMap storage_roots)
      : storage_roots_(std::move(storage_roots)) {}

  // Ordered from least to most restrictive; sibling composition takes max.
  enum class Coverage {
    kUntouched,
    kCovered,
    kNeedsOwner,
  };

  struct CoveragePlan {
    Coverage coverage{Coverage::kUntouched};
    std::vector<ControlNode *> owners;

    bool IsComplete() const {
      return coverage == Coverage::kUntouched || coverage == Coverage::kCovered;
    }

    bool CanClaimHere() const {
      // An ownerless covered subtree contains only independently broadcastable
      // fills. Keep those fills outside the owner frontier so they initialize
      // every physical version instead of advancing one version per loop
      // iteration.
      return coverage == Coverage::kNeedsOwner;
    }

    void AddUncoveredAccess() { coverage = Coverage::kNeedsOwner; }

    void Merge(const CoveragePlan &other) {
      coverage = std::max(coverage, other.coverage);
      owners.insert(owners.end(), other.owners.begin(), other.owners.end());
    }
  };

  ControlStorageClaims claims_;
  TensorStorageRootMap storage_roots_;

  CoveragePlan PlanLeaf(const TaskNode *task, const Array<Var> &members,
                        bool write_counter) const {
    CoveragePlan result;
    for (const Var &storage : members) {
      if (!task->TouchesStorage(storage))
        continue;
      // A write-counter fill creates a value and must belong to an owner;
      // it cannot initialize every slot outside the generation protocol.
      bool broadcast_fill =
          !write_counter && members.size() == 1 &&
          !task->GuardsTouchStorage(storage) &&
          CanBroadcastFillToStorage(task->stmt, storage, storage_roots_);
      if (!broadcast_fill)
        result.AddUncoveredAccess();
      else if (result.coverage == Coverage::kUntouched)
        result.coverage = Coverage::kCovered;
    }
    return result;
  }

  CoveragePlan PlanList(const std::vector<std::shared_ptr<IRStructure>> &nodes,
                        const Array<Var> &members, bool write_counter) {
    CoveragePlan result;
    for (const auto &node : nodes)
      result.Merge(PlanNode(node.get(), members, write_counter));
    return result;
  }

  CoveragePlan PlanNode(IRStructure *node, const Array<Var> &members,
                        bool write_counter) {
    if (node->IsTask())
      return PlanLeaf(static_cast<const TaskNode *>(node), members,
                      write_counter);

    auto *control = static_cast<ControlNode *>(node);
    CoveragePlan result = PlanList(control->children, members, write_counter);
    if (result.CanClaimHere()) {
      // Write clocks allow read-only owners and retained-value reads, but an
      // update cannot start with RMW. A rejected inner loop can still belong
      // to an outer owner that defines the new value before that loop.
      // Check every bound plane independently with the same mode policy.
      bool write_first = true;
      for (const Var &storage : members) {
        AccessOrder order = IRWriteFirstClassifier::Classify(
            control->children, storage, control->GetLoopBodyContext(),
            storage_roots_, /*writes_only=*/write_counter);
        write_first &= order != AccessOrder::kReadFirst;
      }
      // A write owner cannot exit before publishing its update. An enclosing
      // loop may still own a complete update containing this inner break.
      if (write_first && !(write_counter && control->BodyHasLoopBreak())) {
        result.coverage = Coverage::kCovered;
        result.owners = {control};
      }
    }
    for (const Var &storage : members) {
      if (control->task->TouchesStorage(storage))
        result.AddUncoveredAccess();
    }
    return result;
  }
};

// Normalize explicit claims and add the automatic owner frontier directly to
// the decoded ControlNodes. Encoding preserves schedule-unit stages and guards.
class MultiBufferAnnotator {
public:
  static void Rewrite(ScheduledTIR *scheduled_tir, StorageSet manual_buffers,
                      const L0StorageGroups &groups) {
    ICHECK(scheduled_tir != nullptr);
    // This pass precedes AutoSchedule: these counts are frontend overrides,
    // not solver-selected versions. Only a bare frontend 1 means opt-out.
    StorageSet single_version_buffers;
    StorageSet excluded_storages = manual_buffers;
    for (const auto &[storage, versions] :
         scheduled_tir->metadata.buffer_versions) {
      if (versions == 1 &&
          !scheduled_tir->metadata.buffer_version_modes.count(storage)) {
        single_version_buffers.insert(storage);
        excluded_storages.insert(storage);
      }
    }
    CollectExplicitStorages(scheduled_tir->tree, &excluded_storages);
    StorageSet write_counters;
    for (const auto &[storage, mode] :
         scheduled_tir->metadata.buffer_version_modes) {
      if (mode != "write_counter")
        continue;
      ICHECK(scheduled_tir->metadata.buffer_versions.count(storage))
          << "write_counter requires an explicit version count for "
          << storage->name << "; use (num_versions, \"write_counter\")";
      ICHECK(!manual_buffers.count(storage))
          << "write_counter cannot be combined with manual physical versions "
             "for "
          << storage->name;
      write_counters.insert(storage);
    }
    StorageSet expanded;
    for (const Var &storage : excluded_storages)
      for (const Var &member : groups.Members(storage))
        expanded.insert(member);
    excluded_storages = std::move(expanded);
    TensorStorageRootMap storage_roots =
        CollectTensorStorageRoots(scheduled_tir->metadata.kernel_root);
    ControlStorageClaims claims = MultiBufferOwnerPlanner::Plan(
        scheduled_tir->tree, excluded_storages, write_counters, groups,
        storage_roots);
    MultiBufferAnnotator annotator(std::move(claims), std::move(manual_buffers),
                                   std::move(single_version_buffers), groups);
    annotator.RewriteNodes(scheduled_tir->tree);
  }

private:
  MultiBufferAnnotator(ControlStorageClaims claims, StorageSet manual_buffers,
                       StorageSet single_version_buffers,
                       L0StorageGroups groups)
      : claims_(std::move(claims)), groups_(std::move(groups)),
        manual_buffers_(std::move(manual_buffers)),
        single_version_buffers_(std::move(single_version_buffers)) {}

  ControlStorageClaims claims_;
  L0StorageGroups groups_;
  StorageSet manual_buffers_;
  StorageSet single_version_buffers_;
  StorageSet warned_excluded_storages_;

  static void CollectExplicitStorages(
      const std::vector<std::shared_ptr<IRStructure>> &nodes,
      StorageSet *storages) {
    ICHECK(storages != nullptr);
    for (const auto &node : nodes) {
      if (!node->IsControl())
        continue;
      const auto *control = static_cast<const ControlNode *>(node.get());
      if (auto annotation =
              control->control->annotations.Get(kMultiBufferEligible)) {
        for (const Var &storage :
             NormalizeEligibleStorages(annotation.value())) {
          storages->insert(storage);
        }
      }
      CollectExplicitStorages(control->children, storages);
    }
  }

  void RewriteNodes(std::vector<std::shared_ptr<IRStructure>> &nodes) {
    for (const auto &node : nodes) {
      if (!node->IsControl())
        continue;
      auto *control = static_cast<ControlNode *>(node.get());
      RewriteNodes(control->children);
      RewriteControl(control);
    }
  }

  void RewriteControl(ControlNode *control) {
    For loop = control->control;
    Array<Var> eligible;
    StorageSet already;
    if (auto annotation = loop->annotations.Get(kMultiBufferEligible)) {
      for (const Var &storage : NormalizeEligibleStorages(annotation.value())) {
        if (manual_buffers_.count(storage)) {
          if (warned_excluded_storages_.insert(storage).second) {
            LOG(WARNING) << "Ignoring explicit '" << kMultiBufferEligible
                         << "' claim for storage " << storage->name
                         << " because it is already manually multi-buffered";
          }
          continue;
        }
        if (single_version_buffers_.count(storage)) {
          if (warned_excluded_storages_.insert(storage).second) {
            LOG(WARNING) << "Ignoring explicit '" << kMultiBufferEligible
                         << "' claim for storage " << storage->name
                         << " because T.annotate_buffer_versions({buf: 1}) "
                            "disables multi-buffer eligibility; use "
                            "{buf: (1, \"auto\")} to retain eligibility with "
                            "one version";
          }
          continue;
        }
        for (const Var &member : groups_.Members(storage))
          if (already.insert(member).second)
            eligible.push_back(member);
      }
    }

    auto planned = claims_.find(control);
    if (planned != claims_.end()) {
      for (const Var &storage : planned->second) {
        for (const Var &member : groups_.Members(storage))
          if (already.insert(member).second)
            eligible.push_back(member);
      }
    }

    loop.CopyOnWrite()->annotations.Set(kMultiBufferEligible, eligible);
    control->control = std::move(loop);
  }
};

} // namespace

using namespace tirx::transform;

tvm::transform::Pass AnnotateMultiBufferEligible() {
  auto pass_func = [=](tirx::Function f, const IRModule &,
                       const PassContext &) {
    return RewriteTilelangKernels(
        std::move(f), "AnnotateMultiBufferEligible",
        [](const TilelangKernelContext &context) {
          ScheduledTIR scheduled_tir =
              DecodeScheduledTIR(context.root, context.outer_ctx);
          L0StorageGroups groups(CollectL0SFBindings(context.root));
          auto &metadata = scheduled_tir.metadata;
          metadata.buffer_versions = ExpandL0StorageGroupValues(
              metadata.buffer_versions, groups, "version counts");
          metadata.manual_buffer_versions = ExpandL0StorageGroupValues(
              metadata.manual_buffer_versions, groups, "manual version counts");
          metadata.buffer_version_modes = ExpandL0StorageGroupValues(
              metadata.buffer_version_modes, groups, "version modes");
          StorageSet manual_buffers;
          for (const auto &[storage, _] :
               scheduled_tir.metadata.manual_buffer_versions) {
            (void)_;
            manual_buffers.insert(storage);
          }
          MultiBufferAnnotator::Rewrite(&scheduled_tir,
                                        std::move(manual_buffers), groups);
          return EncodeScheduledTIR(std::move(scheduled_tir));
        },
        /*require_kernel=*/false);
  };
  return CreateFunctionPass(pass_func, 0, "tl.AnnotateMultiBufferEligible");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.AnnotateMultiBufferEligible",
                        AnnotateMultiBufferEligible);
}

} // namespace tl
} // namespace tvm
