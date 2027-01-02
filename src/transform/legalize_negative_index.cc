/*!
 * \file legalize_negative_index.cc
 * \brief Legalize negative indices in buffer load/store expressions.
 */

#include "support/check.h"
#include <tvm/ir/cast.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <limits>
#include <optional>
#include <unordered_map>
#include <variant>
#include <vector>

#include "arith/ir_mutator_with_analyzer.h"
#include "arith/ir_visitor_with_analyzer.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
using arith::IRVisitorWithAnalyzer;

enum class IndexSignState { kNonNegative, kNegative, kUnknown };

using BufferAccessVariant =
    std::variant<const BufferLoadNode *, const BufferStoreNode *>;
using LoadStore2StateMap =
    std::unordered_map<BufferAccessVariant, std::vector<IndexSignState>>;

class NegativeIndexAnalyzer : public IRVisitorWithAnalyzer {
public:
  explicit NegativeIndexAnalyzer(LoadStore2StateMap *result)
      : result_(result) {}

private:
  std::vector<IndexSignState> ProcessIdx(const Array<PrimExpr> &indices,
                                         String buffer_name) {
    std::vector<IndexSignState> states;
    states.reserve(indices.size());

    for (size_t i = 0; i < indices.size(); ++i) {
      PrimExpr simplified = analyzer_.Simplify(indices[i]);
      IndexSignState state = IndexSignState::kUnknown;

      // Handle scalar indices with the standard analyzer
      if (simplified.dtype().lanes() == 1) {
        if (analyzer_.CanProve(simplified >= 0))
          state = IndexSignState::kNonNegative;
        else if (analyzer_.CanProve(simplified < 0))
          state = IndexSignState::kNegative;
        else
          DLOG(WARNING)
              << "LegalizeNegativeIndex: cannot prove non-negative index "
              << simplified << " for buffer " << buffer_name << " (axis " << i
              << ", index " + indices[i]->Script() + ").";
      }
      // Vector indices: try to reason about non-negativity/negativity
      // Common patterns are Ramp(base, stride, lanes) and Broadcast(value,
      // lanes).
      else if (const auto *ramp = simplified.as<RampNode>()) {
        // Compute overflow-safe lower/upper bounds across all vector lanes:
        // lower_bound = base_min + min(0, stride_min) * (lanes - 1)
        // upper_bound = base_max + max(0, stride_max) * (lanes - 1)
        // ConstIntBound represents +/-inf with +/-INT64_MAX sentinels, so
        // signed multiplication and addition must saturate instead of
        // overflowing.
        if (ramp->base.dtype().lanes() != 1 ||
            ramp->stride.dtype().lanes() != 1) {
          states.push_back(IndexSignState::kUnknown);
          continue;
        }
        const int64_t *lanes_ptr = as_const_int(ramp->lanes);
        if (lanes_ptr == nullptr || *lanes_ptr <= 0) {
          states.push_back(IndexSignState::kUnknown);
          continue;
        }
        int64_t lanes = *lanes_ptr;

        auto base_bound = analyzer_.const_int_bound(ramp->base);
        auto stride_bound = analyzer_.const_int_bound(ramp->stride);

        constexpr int64_t kMinVal = std::numeric_limits<int64_t>::min();
        constexpr int64_t kMaxVal = std::numeric_limits<int64_t>::max();

        int64_t base_min = base_bound->min_value;
        int64_t base_max = base_bound->max_value;
        int64_t s_min = stride_bound->min_value;
        int64_t s_max = stride_bound->max_value;

        int64_t lower = base_min;
        if (s_min < 0 && lanes > 1) {
          int64_t span = lanes - 1;
          if (s_min < kMinVal / span) {
            lower = kMinVal;
          } else {
            int64_t delta = s_min * span;
            lower = (base_min < kMinVal - delta) ? kMinVal : base_min + delta;
          }
        }

        int64_t upper = base_max;
        if (s_max > 0 && lanes > 1) {
          int64_t span = lanes - 1;
          if (s_max > kMaxVal / span) {
            upper = kMaxVal;
          } else {
            int64_t delta = s_max * span;
            upper = (base_max > kMaxVal - delta) ? kMaxVal : base_max + delta;
          }
        }

        if (lower >= 0)
          state = IndexSignState::kNonNegative;
        else if (upper < 0)
          state = IndexSignState::kNegative;
        else
          DLOG(WARNING)
              << "LegalizeNegativeIndex: cannot prove non-negative index "
              << simplified << " for buffer " << buffer_name << " (axis " << i
              << ", index " + indices[i]->Script() + ").";
      } else if (const auto *broadcast = simplified.as<BroadcastNode>()) {
        auto v = analyzer_.Simplify(broadcast->value);
        if (analyzer_.CanProve(v >= 0))
          state = IndexSignState::kNonNegative;
        else if (analyzer_.CanProve(v < 0))
          state = IndexSignState::kNegative;
        else {
          // Try const bound if proof unavailable
          auto vb = analyzer_.const_int_bound(v);
          if (vb->min_value >= 0)
            state = IndexSignState::kNonNegative;
          else if (vb->max_value < 0)
            state = IndexSignState::kNegative;
          else
            DLOG(WARNING)
                << "LegalizeNegativeIndex: cannot prove non-negative index "
                << simplified << " for buffer " << buffer_name << " (axis " << i
                << ", index " + indices[i]->Script() + ").";
        }
      }
      states.push_back(state);
    }

    return std::move(states);
  }

  bool NeedRecord(const std::vector<IndexSignState> &states) {
    return std::any_of(states.begin(), states.end(),
                       [](const IndexSignState &state) {
                         return state == IndexSignState::kUnknown ||
                                state == IndexSignState::kNegative;
                       });
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    std::vector<IndexSignState> states =
        ProcessIdx(op->indices, op->buffer->name);

    if (NeedRecord(states))
      (*result_)[op] = std::move(states);

    IRVisitorWithAnalyzer::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    std::vector<IndexSignState> states =
        ProcessIdx(op->indices, op->buffer->name);

    if (NeedRecord(states))
      (*result_)[op] = std::move(states);

    IRVisitorWithAnalyzer::VisitStmt_(op);
  }

private:
  LoadStore2StateMap *result_;
};

PrimExpr CastToDtype(const PrimExpr &expr, DataType dtype) {
  DataType target = dtype.with_lanes(expr.dtype().lanes());
  return expr.dtype() == target ? expr : Cast(target, expr);
}

class NegativeIndexRewriter : public arith::IRMutatorWithAnalyzer {
public:
  static PrimFunc Apply(PrimFunc func, const LoadStore2StateMap &states) {
    arith::Analyzer analyzer;
    NegativeIndexRewriter rewriter(&analyzer, states);
    PrimFuncNode *func_node = func.CopyOnWrite();
    func_node->body = rewriter.VisitStmt(func_node->body);
    return func;
  }

private:
  NegativeIndexRewriter(arith::Analyzer *analyzer,
                        const LoadStore2StateMap &states)
      : arith::IRMutatorWithAnalyzer(analyzer), states_(states) {}

  Optional<Bool> ProveCondition_(const PrimExpr &condition) const {
    // Memory reads still need index validation, and effectful conditions must
    // retain their evaluation even if their result is known.
    if (SideEffect(condition) > CallEffectKind::kPure)
      return std::nullopt;
    if (analyzer_->CanProve(condition))
      return Bool(true);
    if (analyzer_->CanProve(Not(condition)))
      return Bool(false);
    return std::nullopt;
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    // The base mutator visits both branches before folding the condition. Prune
    // first so an unreachable access cannot trigger the negative-index check.
    if (Optional<Bool> condition = ProveCondition_(op->condition)) {
      return constraint_scope_.WithNewScope([&]() -> Stmt {
        if (condition.value()->value)
          return VisitStmt(op->then_case);
        if (op->else_case)
          return VisitStmt(op->else_case.value());
        return Evaluate(0);
      });
    }
    return arith::IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::if_then_else())) {
      if (Optional<Bool> condition = ProveCondition_(op->args[0])) {
        return constraint_scope_.WithNewScope([&]() -> PrimExpr {
          return VisitExpr(op->args[condition.value()->value ? 1 : 2]);
        });
      }
    }
    return arith::IRMutatorWithAnalyzer::VisitExpr_(op);
  }

  PrimExpr TryRewriteMixedRamp(const PrimExpr &index,
                               const PrimExpr &buffer_extent) {
    PrimExpr value = analyzer_->Simplify(index);
    const auto *ramp = value.as<RampNode>();
    if (ramp == nullptr)
      return PrimExpr();

    int lanes = *as_const_int(ramp->lanes);
    ffi::Array<PrimExpr> values;
    ffi::Array<PrimExpr> shuffle_indices;
    DataType dtype = buffer_extent.dtype().bits() >= ramp->base.dtype().bits()
                         ? buffer_extent.dtype().element_of()
                         : ramp->base.dtype().element_of();
    PrimExpr aligned_extent = CastToDtype(buffer_extent, dtype);
    for (int lane_id = 0; lane_id < lanes; ++lane_id) {
      PrimExpr lane = analyzer_->Simplify(
          ramp->base +
          ramp->stride * IntImm(ramp->stride.dtype().element_of(), lane_id));
      if (analyzer_->CanProve(lane < 0))
        lane = analyzer_->Simplify(aligned_extent + CastToDtype(lane, dtype));
      else if (!analyzer_->CanProve(lane >= 0)) {
        PrimExpr original = CastToDtype(lane, dtype);
        PrimExpr wrapped = analyzer_->Simplify(aligned_extent + original);
        wrapped = CastToDtype(wrapped, dtype);
        lane = analyzer_->Simplify(Select(lane < 0, wrapped, original));
      } else {
        lane = CastToDtype(lane, dtype);
      }
      values.push_back(CastToDtype(lane, dtype));
      shuffle_indices.push_back(IntImm(DataType::Int(32), lane_id));
    }
    return analyzer_->Simplify(Shuffle(values, shuffle_indices, value->span));
  }

  BufferRegion UpdateRegion(BufferRegion region) {
    for (const Range &range : region->region) {
      if (analyzer_->CanProve(analyzer_->Simplify(range->min) < 0))
        return BufferRegion::FullRegion(region->buffer);
    }
    return region;
  }

  ffi::Array<PrimExpr> UpdateIdx(const ffi::Array<PrimExpr> &indices,
                                 const ffi::Array<PrimExpr> &buffer_shape,
                                 const std::vector<IndexSignState> &state_vec) {
    ICHECK_EQ(state_vec.size(), indices.size())
        << "State vector size mismatch for buffer load/store indices ("
        << indices << ")";
    Array<PrimExpr> new_indices = indices;
    for (size_t i = 0; i < indices.size(); ++i) {
      if (state_vec[i] == IndexSignState::kNegative) {
        DataType dtype =
            buffer_shape[i].dtype().bits() >= indices[i].dtype().bits()
                ? buffer_shape[i].dtype().element_of()
                : indices[i].dtype().element_of();
        PrimExpr aligned_extent = CastToDtype(buffer_shape[i], dtype);
        PrimExpr aligned_index = CastToDtype(indices[i], dtype);
        PrimExpr wrapped = analyzer_->Simplify(aligned_extent + aligned_index);
        // One wrap only legalizes an index that is in range. An index more
        // negative than the extent lands before the start of the buffer, and
        // emitting it would read or write outside the allocation; NumPy and
        // PyTorch reject the same index instead. The index comes from the
        // TileLang program under compilation, so this is a frontend validation
        // failure rather than an internal invariant.
        CHECK(!analyzer_->CanProve(wrapped < 0), ValueError)
            << "LegalizeNegativeIndex: negative index " << indices[i]
            << " is out of range for extent " << buffer_shape[i]
            << " (a single wrap gives " << wrapped << ")";
        new_indices.Set(i, wrapped);
      } else if (state_vec[i] == IndexSignState::kUnknown) {
        PrimExpr rewritten = TryRewriteMixedRamp(indices[i], buffer_shape[i]);
        if (rewritten.defined())
          new_indices.Set(i, rewritten);
      }
    }
    return new_indices;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    BufferLoad load =
        Downcast<BufferLoad>(arith::IRMutatorWithAnalyzer::VisitExpr_(op));

    auto it = states_.find(op);
    if (it == states_.end())
      return load;

    auto indices = UpdateIdx(load->indices, load->buffer->shape, it->second);
    return BufferLoad(load->buffer, indices, load->predicate);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    BufferStore store =
        Downcast<BufferStore>(arith::IRMutatorWithAnalyzer::VisitStmt_(op));

    auto it = states_.find(op);
    if (it == states_.end())
      return store;

    auto indices = UpdateIdx(store->indices, store->buffer->shape, it->second);
    return BufferStore(store->buffer, store->value, indices, store->predicate);
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    SBlock block =
        Downcast<SBlock>(arith::IRMutatorWithAnalyzer::VisitStmt_(op));
    SBlockNode *n = block.CopyOnWrite();
    n->reads.MutateByApply(
        [this](BufferRegion region) { return UpdateRegion(region); });
    n->writes.MutateByApply(
        [this](BufferRegion region) { return UpdateRegion(region); });
    return block;
  }

private:
  const LoadStore2StateMap &states_;
};

PrimFunc LegalizeNegativeIndex(PrimFunc func) {
  if (!func->body.defined()) {
    return func;
  }

  LoadStore2StateMap states;
  NegativeIndexAnalyzer analyzer(&states);
  analyzer(func->body);
  if (states.empty()) {
    return func;
  }

  return NegativeIndexRewriter::Apply(std::move(func), states);
}

tvm::transform::Pass LegalizeNegativeIndexPass() {
  using namespace tirx::transform;
  auto pass_func = [](PrimFunc f, const IRModule &, PassContext) {
    return LegalizeNegativeIndex(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.LegalizeNegativeIndex", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LegalizeNegativeIndex",
                        LegalizeNegativeIndexPass);
}

} // namespace tl
} // namespace tvm
