/*!
 * \file legalize_negative_index.cc
 * \brief Legalize negative indices in tensor load/store expressions.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

enum class IndexSignState { kNonNegative, kNegative, kUnknown };

using TensorAccessVariant =
    std::variant<const TensorLoadObj *, const TensorStoreObj *,
                 const CallObj *>;
using LoadStore2StateMap =
    std::unordered_map<TensorAccessVariant, std::vector<IndexSignState>>;
using BranchNodeSet = std::unordered_set<const Object *>;

class NegativeIndexAnalyzer : public StmtExprVisitorWithConstraintContext {
public:
  using StmtExprVisitorWithConstraintContext::Visit;
  using StmtExprVisitorWithConstraintContext::Visit_;

  explicit NegativeIndexAnalyzer(LoadStore2StateMap *result,
                                 BranchNodeSet *branches_with_recorded)
      : result_(result), branches_with_recorded_(branches_with_recorded) {}

  void Run(const tirx::Function &func) {
    for (const Var &param : func->params) {
      if (auto tv = param.as<TensorVar>()) {
        for (const PrimExpr &dim : tv.value().shape()) {
          AppendConstraint(sym::PredicateConstraint(dim >= MakeZero(dim.ty())));
        }
      }
    }
    Visit(func->body);
  }

private:
  sym::AnalyzerObj *GetSyncedAnalyzer() {
    analyzer_->SyncConstraintContext(constraints);
    return analyzer_.get();
  }

  std::vector<IndexSignState> ProcessIdx(const Array<PrimExpr> &indices,
                                         const String &tensor_name) {
    std::vector<IndexSignState> states;
    states.reserve(indices.size());
    sym::AnalyzerObj *ana = GetSyncedAnalyzer();

    for (size_t i = 0; i < indices.size(); ++i) {
      PrimExpr simplified = ana->Simplify(indices[i]);
      IndexSignState state = IndexSignState::kUnknown;

      // Handle scalar indices with the standard analyzer.
      if (simplified.ty().IsScalar()) {
        if (ana->CanProve(simplified >= 0)) {
          state = IndexSignState::kNonNegative;
        } else if (ana->CanProve(simplified < 0)) {
          state = IndexSignState::kNegative;
        } else {
          DLOG(WARNING)
              << "LegalizeNegativeIndex: cannot prove non-negative index "
              << simplified << " for tensor " << tensor_name << " (axis " << i
              << ", index " << indices[i] << ").";
        }
      } else if (const auto *ramp = simplified.as<prim::RampObj>()) {
        // Compute a safe lower/upper bound for the vector lanes:
        // lower = base_min + min(0, stride_min) * (lanes - 1)
        // upper = base_max + max(0, stride_max) * (lanes - 1)
        auto lanes_opt = AsConstInt(ramp->lanes);
        if (lanes_opt.has_value() && *lanes_opt > 0) {
          int64_t lanes = *lanes_opt;
          auto base_bound = ana->const_int_bound(ramp->base);
          auto stride_bound = ana->const_int_bound(ramp->stride);

          int64_t base_min = base_bound->min_value;
          int64_t base_max = base_bound->max_value;
          int64_t s_min = stride_bound->min_value;
          int64_t s_max = stride_bound->max_value;

          int64_t lower = base_min;
          if (s_min < 0) {
            if (base_min == sym::ConstIntBound::kNegInf ||
                s_min == sym::ConstIntBound::kNegInf ||
                (lanes > 1 &&
                 s_min < sym::ConstIntBound::kNegInf / (lanes - 1))) {
              lower = sym::ConstIntBound::kNegInf;
            } else {
              int64_t delta = s_min * (lanes - 1);
              if (base_min < sym::ConstIntBound::kNegInf - delta) {
                lower = sym::ConstIntBound::kNegInf;
              } else {
                lower = base_min + delta;
              }
            }
          }
          int64_t upper = base_max;
          if (s_max > 0) {
            if (base_max == sym::ConstIntBound::kPosInf ||
                s_max == sym::ConstIntBound::kPosInf ||
                (lanes > 1 &&
                 s_max > sym::ConstIntBound::kPosInf / (lanes - 1))) {
              upper = sym::ConstIntBound::kPosInf;
            } else {
              int64_t delta = s_max * (lanes - 1);
              if (base_max > sym::ConstIntBound::kPosInf - delta) {
                upper = sym::ConstIntBound::kPosInf;
              } else {
                upper = base_max + delta;
              }
            }
          }

          if (lower >= 0) {
            state = IndexSignState::kNonNegative;
          } else if (upper < 0) {
            state = IndexSignState::kNegative;
          } else {
            DLOG(WARNING)
                << "LegalizeNegativeIndex: cannot prove non-negative index "
                << simplified << " for tensor " << tensor_name << " (axis " << i
                << ", index " << indices[i] << ").";
          }
        }
      } else if (const auto *broadcast = simplified.as<prim::BroadcastObj>()) {
        PrimExpr v = ana->Simplify(broadcast->value);
        if (ana->CanProve(v >= 0)) {
          state = IndexSignState::kNonNegative;
        } else if (ana->CanProve(v < 0)) {
          state = IndexSignState::kNegative;
        } else {
          auto vb = ana->const_int_bound(v);
          if (vb->min_value >= 0) {
            state = IndexSignState::kNonNegative;
          } else if (vb->max_value < 0) {
            state = IndexSignState::kNegative;
          } else {
            DLOG(WARNING)
                << "LegalizeNegativeIndex: cannot prove non-negative index "
                << simplified << " for tensor " << tensor_name << " (axis " << i
                << ", index " << indices[i] << ").";
          }
        }
      }
      states.push_back(state);
    }

    return states;
  }

  static bool NeedRecord(const std::vector<IndexSignState> &states) {
    return std::any_of(states.begin(), states.end(),
                       [](const IndexSignState &state) {
                         return state == IndexSignState::kUnknown ||
                                state == IndexSignState::kNegative;
                       });
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj *op) final {
    size_t before = recorded_hits_;
    auto res = StmtExprVisitorWithConstraintContext::Visit_(op);
    if (recorded_hits_ > before) {
      branches_with_recorded_->insert(op);
    }
    return res;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto tv = op->source.as<TensorVar>()) {
      std::vector<IndexSignState> states =
          ProcessIdx(op->indices, tv.value()->name);
      if (NeedRecord(states)) {
        (*result_)[op] = std::move(states);
        ++recorded_hits_;
      }
    }
    return StmtExprVisitorWithConstraintContext::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      std::vector<IndexSignState> states =
          ProcessIdx(op->indices, tv.value()->name);
      if (NeedRecord(states)) {
        (*result_)[op] = std::move(states);
        ++recorded_hits_;
      }
    }
    return StmtExprVisitorWithConstraintContext::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(prim::if_then_else_op()) && op->args.size() == 3U) {
      size_t before = recorded_hits_;
      auto res = StmtExprVisitorWithConstraintContext::Visit_(op);
      if (recorded_hits_ > before) {
        branches_with_recorded_->insert(op);
      }
      return res;
    }
    if (op->op.same_as(tirx::masked_load_op()) && op->args.size() >= 3U) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        Array<PrimExpr> indices;
        for (size_t i = 1; i + 1 < op->args.size(); ++i) {
          indices.push_back(op->args[i].as_or_throw<PrimExpr>());
        }
        std::vector<IndexSignState> states =
            ProcessIdx(indices, tv.value()->name);
        if (NeedRecord(states)) {
          (*result_)[op] = std::move(states);
          ++recorded_hits_;
        }
      }
    } else if (op->op.same_as(tirx::masked_store_op()) &&
               op->args.size() >= 4U) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        Array<PrimExpr> indices;
        for (size_t i = 2; i + 1 < op->args.size(); ++i) {
          indices.push_back(op->args[i].as_or_throw<PrimExpr>());
        }
        std::vector<IndexSignState> states =
            ProcessIdx(indices, tv.value()->name);
        if (NeedRecord(states)) {
          (*result_)[op] = std::move(states);
          ++recorded_hits_;
        }
      }
    }
    return StmtExprVisitorWithConstraintContext::Visit_(op);
  }

  sym::Analyzer analyzer_;
  LoadStore2StateMap *result_;
  BranchNodeSet *branches_with_recorded_;
  size_t recorded_hits_{0};
};

class NegativeIndexRewriter : public StmtExprMutatorWithConstraintContext {
public:
  using StmtExprMutatorWithConstraintContext::Mutate;
  using StmtExprMutatorWithConstraintContext::Mutate_;

  static tirx::Function Apply(tirx::Function func,
                              const LoadStore2StateMap &states,
                              const BranchNodeSet &branches_with_recorded) {
    auto rewriter =
        ffi::make_object<NegativeIndexRewriter>(states, branches_with_recorded);
    rewriter->AddParamConstraints(func);
    // Disallow in-place mutation so pointer keys in `states_` and
    // `branches_with_recorded_` remain valid during traversal.
    auto body_res = rewriter->Mutate(func->body, ffi::InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return func;
  }

  explicit NegativeIndexRewriter(const LoadStore2StateMap &states,
                                 const BranchNodeSet &branches_with_recorded)
      : states_(states), branches_with_recorded_(branches_with_recorded) {}

private:
  std::optional<bool> ProveCondition_(const PrimExpr &condition) {
    // Memory reads still need index validation, and effectful conditions must
    // retain their evaluation even if their result is known.
    if (SideEffect(condition) > CallEffectKind::kPure)
      return std::nullopt;
    sym::AnalyzerObj *ana = GetSyncedAnalyzer();
    if (ana->CanProve(condition))
      return true;
    if (ana->CanProve(prim::Not(condition)))
      return false;
    return std::nullopt;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const IfObj *op, ffi::InplaceMode mode) final {
    // Prune unreachable branches only when the subtree contains a recorded
    // negative/unknown access that could trigger an out-of-range check.
    if (branches_with_recorded_.count(op) > 0) {
      if (auto cond = ProveCondition_(op->condition)) {
        if (*cond) {
          return Mutate(op->then_case, mode).ValueOrUnchanged(op->then_case);
        }
        if (op->else_case.has_value()) {
          return Mutate(op->else_case.value(), mode)
              .ValueOrUnchanged(op->else_case.value());
        }
        return Evaluate(0);
      }
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode mode) final {
    if (op->op.same_as(prim::if_then_else_op()) && op->args.size() == 3U &&
        branches_with_recorded_.count(op) > 0) {
      if (auto cond_expr = op->args[0].as<PrimExpr>()) {
        if (auto cond = ProveCondition_(cond_expr.value())) {
          const Expr &branch = op->args[*cond ? 1 : 2];
          return Mutate(branch, mode).ValueOrUnchanged(branch);
        }
      }
    }

    auto it = states_.find(op);
    Call call = StmtExprMutatorWithConstraintContext::Mutate_(op, mode)
                    .ValueOrUnchanged(ffi::GetRef<Expr>(op))
                    .as_or_throw<Call>();
    if (it == states_.end()) {
      return call.same_as(ffi::GetRef<Expr>(op))
                 ? ffi::UnchangedOr<Expr>(ffi::Unchanged())
                 : ffi::UnchangedOr<Expr>(call);
    }

    if (call->op.same_as(tirx::masked_load_op()) && call->args.size() >= 3U) {
      if (auto tv = call->args[0].as<TensorVar>()) {
        Array<PrimExpr> indices;
        for (size_t i = 1; i + 1 < call->args.size(); ++i) {
          indices.push_back(call->args[i].as_or_throw<PrimExpr>());
        }
        Array<PrimExpr> new_indices =
            UpdateIdx(indices, tv.value().shape(), it->second);
        Array<Expr> new_args = call->args;
        for (size_t i = 0; i < new_indices.size(); ++i) {
          new_args.Set(i + 1, new_indices[i]);
        }
        return Call(call->ty, call->op, std::move(new_args), call->attrs,
                    call->ty_args, call->loc);
      }
    } else if (call->op.same_as(tirx::masked_store_op()) &&
               call->args.size() >= 4U) {
      if (auto tv = call->args[0].as<TensorVar>()) {
        Array<PrimExpr> indices;
        for (size_t i = 2; i + 1 < call->args.size(); ++i) {
          indices.push_back(call->args[i].as_or_throw<PrimExpr>());
        }
        Array<PrimExpr> new_indices =
            UpdateIdx(indices, tv.value().shape(), it->second);
        Array<Expr> new_args = call->args;
        for (size_t i = 0; i < new_indices.size(); ++i) {
          new_args.Set(i + 2, new_indices[i]);
        }
        return Call(call->ty, call->op, std::move(new_args), call->attrs,
                    call->ty_args, call->loc);
      }
    }
    return call;
  }

  ffi::Optional<PrimExpr> TryRewriteMixedRamp(const PrimExpr &index,
                                              const PrimExpr &tensor_extent) {
    sym::AnalyzerObj *ana = GetSyncedAnalyzer();
    PrimExpr value = ana->Simplify(index);
    const auto *ramp = value.as<prim::RampObj>();
    if (ramp == nullptr)
      return std::nullopt;

    auto lanes_opt = AsConstInt(ramp->lanes);
    if (!lanes_opt.has_value())
      return std::nullopt;
    int lanes = static_cast<int>(*lanes_opt);

    Array<PrimExpr> values;
    Array<PrimExpr> shuffle_indices;
    PrimType dtype = ElementOf(ana->Simplify(tensor_extent + ramp->base).ty());
    for (int lane_id = 0; lane_id < lanes; ++lane_id) {
      PrimExpr lane = ana->Simplify(
          ramp->base + ramp->stride * IntImm(ramp->stride.ty(), lane_id));
      if (ana->CanProve(lane < 0)) {
        lane = ana->Simplify(tensor_extent + lane);
      } else if (!ana->CanProve(lane >= 0)) {
        PrimExpr original = lane;
        PrimExpr wrapped = ana->Simplify(tensor_extent + lane);
        wrapped = wrapped.ty() == dtype ? wrapped : prim::Cast(dtype, wrapped);
        original =
            original.ty() == dtype ? original : prim::Cast(dtype, original);
        lane = ana->Simplify(prim::Select(lane < 0, wrapped, original));
      }
      values.push_back(lane.ty() == dtype ? lane : prim::Cast(dtype, lane));
      shuffle_indices.push_back(IntImm::Int32(lane_id));
    }
    return ana->Simplify(prim::Shuffle(values, shuffle_indices, value->loc));
  }

  Array<PrimExpr> UpdateIdx(const Array<PrimExpr> &indices,
                            const Array<PrimExpr> &tensor_shape,
                            const std::vector<IndexSignState> &state_vec) {
    ICHECK_EQ(state_vec.size(), indices.size())
        << "State vector size mismatch for tensor load/store indices ("
        << indices << ")";
    sym::AnalyzerObj *ana = GetSyncedAnalyzer();
    Array<PrimExpr> new_indices = indices;
    for (size_t i = 0; i < indices.size(); ++i) {
      if (state_vec[i] == IndexSignState::kNegative) {
        PrimExpr wrapped = ana->Simplify(tensor_shape[i] + indices[i]);
        // One wrap only legalizes an index that is in range. An index more
        // negative than the extent lands before the start of the tensor.
        CHECK(!ana->CanProve(wrapped < 0), ValueError)
            << "LegalizeNegativeIndex: negative index " << indices[i]
            << " is out of range for extent " << tensor_shape[i]
            << " (a single wrap gives " << wrapped << ")";
        new_indices.Set(i, wrapped);
      } else if (state_vec[i] == IndexSignState::kUnknown) {
        if (auto rewritten = TryRewriteMixedRamp(indices[i], tensor_shape[i])) {
          new_indices.Set(i, rewritten.value());
        }
      }
    }
    return new_indices;
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     ffi::InplaceMode mode) final {
    auto it = states_.find(op);
    TensorLoad load = StmtExprMutatorWithConstraintContext::Mutate_(op, mode)
                          .ValueOrUnchanged(ffi::GetRef<PrimExpr>(op))
                          .as_or_throw<TensorLoad>();
    if (it == states_.end()) {
      return load.same_as(ffi::GetRef<PrimExpr>(op))
                 ? ffi::UnchangedOr<PrimExpr>(ffi::Unchanged())
                 : ffi::UnchangedOr<PrimExpr>(load);
    }
    if (auto tv = load->source.as<TensorVar>()) {
      Array<PrimExpr> indices =
          UpdateIdx(load->indices, tv.value().shape(), it->second);
      return TensorLoad(load->source, std::move(indices), load->loc);
    }
    return load;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode mode) final {
    auto it = states_.find(op);
    TensorStore store = StmtExprMutatorWithConstraintContext::Mutate_(op, mode)
                            .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                            .as_or_throw<TensorStore>();
    if (it == states_.end()) {
      return store.same_as(ffi::GetRef<Stmt>(op))
                 ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                 : ffi::UnchangedOr<Stmt>(store);
    }
    if (auto tv = store->dest.as<TensorVar>()) {
      Array<PrimExpr> indices =
          UpdateIdx(store->indices, tv.value().shape(), it->second);
      return TensorStore(store->dest, std::move(indices), store->value,
                         store->loc);
    }
    return store;
  }

  ffi::UnchangedOr<Expr> Mutate_(const TensorRegionObj *op,
                                 ffi::InplaceMode mode) final {
    TensorRegion region =
        StmtExprMutatorWithConstraintContext::Mutate_(op, mode)
            .ValueOrUnchanged(ffi::GetRef<Expr>(op))
            .as_or_throw<TensorRegion>();
    if (auto tv = region->source.as<TensorVar>()) {
      sym::AnalyzerObj *ana = GetSyncedAnalyzer();
      bool has_negative = false;
      for (const Range &r : region->region) {
        if (ana->CanProve(ana->Simplify(r->begin) < 0)) {
          has_negative = true;
          break;
        }
      }
      if (has_negative) {
        Array<Range> full_ranges;
        for (const PrimExpr &extent : tv.value().shape()) {
          full_ranges.push_back(
              Range::FromMinExtent(MakeZero(extent.ty()), extent));
        }
        return TensorRegion(region->source, std::move(full_ranges), region->ty,
                            region->loc);
      }
    }
    return region.same_as(ffi::GetRef<Expr>(op))
               ? ffi::UnchangedOr<Expr>(ffi::Unchanged())
               : ffi::UnchangedOr<Expr>(region);
  }

  const LoadStore2StateMap &states_;
  const BranchNodeSet &branches_with_recorded_;
};

tirx::Function LegalizeNegativeIndex(tirx::Function func) {
  if (func->body->seq.empty()) {
    return func;
  }

  LoadStore2StateMap states;
  BranchNodeSet branches_with_recorded;
  auto analyzer =
      ffi::make_object<NegativeIndexAnalyzer>(&states, &branches_with_recorded);
  analyzer->Run(func);
  if (states.empty()) {
    return func;
  }

  return NegativeIndexRewriter::Apply(std::move(func), states,
                                      branches_with_recorded);
}

} // namespace

tvm::transform::Pass LegalizeNegativeIndexPass() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return LegalizeNegativeIndex(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.LegalizeNegativeIndex");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LegalizeNegativeIndex",
                        LegalizeNegativeIndexPass);
}

} // namespace tl
} // namespace tvm
