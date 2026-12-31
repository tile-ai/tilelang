/*!
 * \file cuda/transform/reconcile_ws_async_barriers.cc
 * \brief Reconcile warp-specialized producer mbarrier arrivals and SM90+
 *        cross-proxy fences against actual lowered cp.async / generic shared
 *        memory stores after LowerTileOp.
 */

#include <tvm/ir/transform.h>
#include <tvm/target/target.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>
#include <vector>

#include "cuda/op/builtin.h"
#include "cuda/target_utils.h"
#include "cuda/transform/shared_memory_proxy_utils.h"
#include "tir/transforms/ir_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

// Forward may-state tracked per thread within a warp-specialized producer arm.
struct ProducerTransferState {
  bool may_have_cp_async{false};
  bool may_have_unreleased_sync_write{false};
  bool may_have_unfenced_sync_write{false};

  static ProducerTransferState Empty() { return {}; }

  ProducerTransferState Union(const ProducerTransferState &other) const {
    return {
        may_have_cp_async || other.may_have_cp_async,
        may_have_unreleased_sync_write || other.may_have_unreleased_sync_write,
        may_have_unfenced_sync_write || other.may_have_unfenced_sync_write,
    };
  }

  bool operator==(const ProducerTransferState &other) const {
    return may_have_cp_async == other.may_have_cp_async &&
           may_have_unreleased_sync_write ==
               other.may_have_unreleased_sync_write &&
           may_have_unfenced_sync_write == other.may_have_unfenced_sync_write;
  }
};

const CallNode *AsEvaluateCall(const Stmt &stmt) {
  const auto *eval = stmt.as<EvaluateNode>();
  return eval != nullptr ? eval->value.as<CallNode>() : nullptr;
}

bool IsNoOpStmt(const Stmt &stmt) {
  if (!stmt.defined()) {
    return true;
  }
  if (const auto *eval = stmt.as<EvaluateNode>()) {
    return is_const_int(eval->value);
  }
  return false;
}

bool IsCommitGroupCall(const CallNode *call) {
  return call != nullptr && call->op.same_as(builtin::ptx_commit_group());
}

bool IsFenceProxyAsyncCall(const CallNode *call) {
  return call != nullptr && call->op.same_as(fence_proxy_async());
}

bool IsCpAsyncBarrierNoincCall(const CallNode *call) {
  return call != nullptr && call->op.same_as(tl::ptx_cp_async_barrier_noinc());
}

bool IsCpAsyncBarrierCall(const CallNode *call) {
  return call != nullptr && call->op.same_as(builtin::ptx_cp_async_barrier());
}

bool IsArriveBarrierCall(const CallNode *call) {
  return call != nullptr && call->op.same_as(builtin::ptx_arrive_barrier());
}

bool IsCpAsyncArrivalCall(const CallNode *call) {
  return IsCpAsyncBarrierNoincCall(call) || IsCpAsyncBarrierCall(call);
}

bool IsForwardArrivalCall(const CallNode *call) {
  return IsCpAsyncArrivalCall(call) || IsArriveBarrierCall(call);
}

// TMA guards select an elected lane or the bound x lane at zero in 1D WS.
// Only descends through conjunctions (`&&`) so disjunctive guards (e.g.
// `threadIdx.x == 0 || enable`), negations, and modulo predicates (e.g.
// `threadIdx.x % 2 == 0`) are treated conservatively as all-lane predicates.
// Does NOT match whole-warp/role predicates such as `threadIdx.x < 32`.
bool IsLeaderOnlyCondition(const PrimExpr &cond,
                           const Optional<Var> &thread_idx) {
  if (const auto *and_op = cond.as<AndNode>()) {
    return IsLeaderOnlyCondition(and_op->a, thread_idx) ||
           IsLeaderOnlyCondition(and_op->b, thread_idx);
  }
  if (const auto *call = cond.as<CallNode>()) {
    return call->op.same_as(tl_shuffle_elect());
  }
  if (const auto *eq = cond.as<EQNode>();
      eq != nullptr && thread_idx.defined()) {
    return (eq->a.same_as(thread_idx.value()) && is_zero(eq->b)) ||
           (is_zero(eq->a) && eq->b.same_as(thread_idx.value()));
  }
  return false;
}

bool HasSideEffect(const PrimExpr &expr) {
  return SideEffect(expr) > CallEffectKind::kReadState;
}

// When dropping a dead control leaf inside `if (g0) { if (g1) { ... leaf; } }`,
// elide pure/read-only trailing guards, but preserve evaluation of any guard
// with side effects under its outer short-circuiting guards.
Optional<Stmt> PreserveEffectfulGuards(const std::vector<PrimExpr> &guards) {
  int last_effect = -1;
  for (int i = 0; i < static_cast<int>(guards.size()); ++i) {
    if (HasSideEffect(guards[i])) {
      last_effect = i;
    }
  }
  if (last_effect < 0) {
    return Optional<Stmt>();
  }
  Stmt body = Evaluate(guards[last_effect]);
  for (int i = last_effect - 1; i >= 0; --i) {
    body = IfThenElse(guards[i], std::move(body));
  }
  return body;
}

bool SameBarrierArg(const CallNode *ca, const CallNode *cb) {
  return ca != nullptr && cb != nullptr && !ca->args.empty() &&
         !cb->args.empty() && ExprDeepEqual()(ca->args[0], cb->args[0]);
}

bool SameGuards(const std::vector<PrimExpr> &ga,
                const std::vector<PrimExpr> &gb) {
  if (ga.size() != gb.size()) {
    return false;
  }
  ExprDeepEqual eq;
  for (size_t i = 0; i < ga.size(); ++i) {
    if (!eq(ga[i], gb[i])) {
      return false;
    }
  }
  return true;
}

struct GuardedEvalCall {
  std::vector<PrimExpr> guards;
  const CallNode *call{nullptr};
};

// Unwrap nested else-less non-leader IfThenElse wrappers around a single
// Evaluate(Call(...)) leaf (e.g. produced by IfStmtBinding on guarded
// T.Pipelined loops or dynamic stage-shifted WSSchedule prologues).
GuardedEvalCall UnwrapGuardedEvalCall(const Stmt &stmt,
                                      const Optional<Var> &thread_idx) {
  GuardedEvalCall res;
  Stmt cur = stmt;
  while (const auto *ite = cur.as<IfThenElseNode>()) {
    if (ite->else_case.defined() ||
        IsLeaderOnlyCondition(ite->condition, thread_idx)) {
      return {};
    }
    res.guards.push_back(ite->condition);
    cur = ite->then_case;
  }
  res.call = AsEvaluateCall(cur);
  if (res.call == nullptr) {
    return {};
  }
  return res;
}

Stmt ToStmt(const Array<Stmt> &stmts, Span span = Span()) {
  if (stmts.empty()) {
    return Evaluate(0);
  }
  if (stmts.size() == 1) {
    return stmts[0];
  }
  return SeqStmt(stmts, span);
}

Stmt RewrapGuards(Stmt body, const std::vector<PrimExpr> &guards) {
  for (auto it = guards.rbegin(); it != guards.rend(); ++it) {
    body = IfThenElse(*it, std::move(body));
  }
  return body;
}

Stmt AppendStmt(const Stmt &head, const Stmt &tail) {
  if (const auto *seq = head.as<SeqStmtNode>()) {
    Array<Stmt> out(seq->seq.begin(), seq->seq.end());
    out.push_back(tail);
    return SeqStmt(std::move(out), seq->span);
  }
  return SeqStmt({head, tail});
}

bool ExprMayWriteGenericShared(const PrimExpr &expr) {
  bool may_write = false;
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    if (!may_write) {
      if (const auto *call = node.as<CallNode>()) {
        if (CallMayWriteGenericShared(call)) {
          may_write = true;
        }
      }
    }
  });
  return may_write;
}

// Append `tail` inside nested else-less non-leader IfThenElse guards whose
// conditions do not themselves write generic shared memory. When a guard
// condition may write shared memory, keep `tail` outside that guard so the
// fall-through path is fenced too.
Stmt AppendInsideGuards(const Stmt &stmt, const Stmt &tail,
                        const Optional<Var> &thread_idx,
                        bool *was_guarded = nullptr) {
  if (const auto *ite = stmt.as<IfThenElseNode>()) {
    if (!ite->else_case.defined() &&
        !IsLeaderOnlyCondition(ite->condition, thread_idx) &&
        !ExprMayWriteGenericShared(ite->condition)) {
      if (was_guarded != nullptr) {
        *was_guarded = true;
      }
      return IfThenElse(ite->condition,
                        AppendInsideGuards(ite->then_case, tail, thread_idx),
                        Optional<Stmt>(), ite->span);
    }
  }
  if (was_guarded != nullptr) {
    *was_guarded = false;
  }
  return AppendStmt(stmt, tail);
}

Stmt MakeArriveBarrierStmt(const PrimExpr &mbar) {
  return Evaluate(
      Call(DataType::Handle(), builtin::ptx_arrive_barrier(), {mbar}));
}

Stmt MakeCpAsyncBarrierStmt(const PrimExpr &mbar) {
  return Evaluate(
      Call(DataType::Handle(), builtin::ptx_cp_async_barrier(), {mbar}));
}

Stmt MakeFenceProxyAsyncStmt() {
  return Evaluate(Call(DataType::Handle(), fence_proxy_async(), {}));
}

void FlattenDirectSeq(const Stmt &stmt, std::vector<Stmt> *out) {
  if (const auto *seq = stmt.as<SeqStmtNode>()) {
    for (const Stmt &s : seq->seq) {
      FlattenDirectSeq(s, out);
    }
    return;
  }
  out->push_back(stmt);
}

bool CanRegisterBeforeLeaderTma(const Stmt &stmt, const PrimExpr &barrier,
                                const Optional<Var> &thread_idx) {
  const auto *ref = barrier.as<BufferLoadNode>();
  if (ref == nullptr) {
    return false;
  }
  for (const PrimExpr &index : ref->indices) {
    if (SideEffect(index) > CallEffectKind::kPure) {
      return false;
    }
  }
  if (ref->predicate.defined() &&
      SideEffect(ref->predicate.value()) > CallEffectKind::kPure) {
    return false;
  }
  const auto *ite = stmt.as<IfThenElseNode>();
  if (ite == nullptr || ite->else_case.defined() ||
      !IsLeaderOnlyCondition(ite->condition, thread_idx) ||
      ite->condition.as<AndNode>()) {
    return false;
  }
  std::vector<Stmt> body;
  FlattenDirectSeq(ite->then_case, &body);
  bool has_tma_load = false;
  for (const Stmt &s : body) {
    const auto *call = AsEvaluateCall(s);
    if (call == nullptr) {
      return false;
    }
    if (call->op.same_as(tma_load()) || call->op.same_as(tma_load_im2col()) ||
        call->op.same_as(tma_load_multicast()) ||
        call->op.same_as(tma_load_gather4())) {
      has_tma_load = true;
    } else if (!call->op.same_as(mbarrier_expect_tx()) &&
               !IsFenceProxyAsyncCall(call)) {
      return false;
    }
    for (const PrimExpr &arg : call->args) {
      const auto *ptr = arg.as<CallNode>();
      if (ptr != nullptr && (ptr->op.same_as(builtin::tvm_access_ptr()) ||
                             ptr->op.same_as(tl::access_ptr()) ||
                             ptr->op.same_as(builtin::address_of()))) {
        // Access pointers construct addresses; their operands must be safe.
        for (const PrimExpr &operand : ptr->args) {
          if (HasSideEffect(operand)) {
            return false;
          }
        }
      } else if (HasSideEffect(arg)) {
        return false;
      }
    }
  }
  return has_tma_load;
}

bool ContainsAsyncProxySharedReader(const Stmt &stmt) {
  bool found = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (!found && IsAsyncProxySharedReaderOp(node.as<CallNode>())) {
      found = true;
    }
  });
  return found;
}

bool StmtMayWriteGenericShared(const Stmt &stmt) {
  bool found = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (found) {
      return;
    }
    if (const auto *store = node.as<BufferStoreNode>()) {
      if (IsSharedDataStorageScope(GetPtrStorageScope(store->buffer->data))) {
        found = true;
      }
    } else if (const auto *call = node.as<CallNode>()) {
      if (CallMayWriteGenericShared(call)) {
        found = true;
      }
    }
  });
  return found;
}

bool ContainsNonLeaderArrival(const Stmt &stmt, bool cp_async_only,
                              const Optional<Var> &thread_idx) {
  class ArrivalFinder : public StmtExprVisitor {
  public:
    ArrivalFinder(bool cp_async_only, Optional<Var> thread_idx)
        : cp_async_only_(cp_async_only), thread_idx_(std::move(thread_idx)) {}

    bool Find(const Stmt &s) {
      found_ = false;
      VisitStmt(s);
      return found_;
    }

  private:
    void VisitStmt_(const IfThenElseNode *op) final {
      if (found_) {
        return;
      }
      if (!IsLeaderOnlyCondition(op->condition, thread_idx_)) {
        VisitStmt(op->then_case);
      }
      if (op->else_case.defined()) {
        VisitStmt(op->else_case.value());
      }
    }

    void VisitStmt_(const EvaluateNode *op) final {
      if (found_) {
        return;
      }
      const auto *call = op->value.as<CallNode>();
      if (cp_async_only_ ? IsCpAsyncArrivalCall(call)
                         : IsForwardArrivalCall(call)) {
        found_ = true;
      }
    }

    bool cp_async_only_;
    Optional<Var> thread_idx_;
    bool found_{false};
  };

  return ArrivalFinder(cp_async_only, thread_idx).Find(stmt);
}

bool HasWarpSpecializationAttr(const Stmt &stmt) {
  bool found = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (found) {
      return;
    }
    if (const auto *attr = node.as<AttrStmtNode>()) {
      if (attr->attr_key == attr::kWarpSpecializationScope ||
          attr->attr_key == attr::kCustomWarpSpecialization) {
        found = true;
      }
    }
  });
  return found;
}

class WSAsyncBarrierReconciler : public StmtMutator {
public:
  explicit WSAsyncBarrierReconciler(Target target)
      : target_(std::move(target)) {}

private:
  struct RewriteResult {
    Stmt stmt;
    ProducerTransferState out_state;
  };

  RewriteResult RewriteWithState(const Stmt &stmt,
                                 ProducerTransferState in_state) {
    ProducerTransferState saved = state_;
    state_ = in_state;
    Stmt mutated = VisitStmt(stmt);
    ProducerTransferState out_state = state_;
    state_ = saved;
    return {std::move(mutated), out_state};
  }

  RewriteResult RewriteLoopBodyFixpoint(const Stmt &body,
                                        ProducerTransferState entry) {
    // ProducerTransferState has 3 boolean lattice bits (height 3), so monotone
    // fixpoint iteration converges in at most 4 iterations.
    ProducerTransferState header = entry;
    RewriteResult body_res{body, entry};
    for (int iter = 0; iter < 8; ++iter) {
      body_res = RewriteWithState(body, header);
      ProducerTransferState next_header = entry.Union(body_res.out_state);
      if (next_header == header) {
        break;
      }
      header = next_header;
    }
    return body_res;
  }

  void RecordPreWsCpAsync(const PrimExpr &expr) {
    if (pre_ws_may_have_cp_async_) {
      return;
    }
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      if (const auto *call = node.as<CallNode>()) {
        if (IsPtxCpAsyncCall(call)) {
          pre_ws_may_have_cp_async_ = true;
        }
      }
    });
  }

  void RecordExprEffects(const PrimExpr &expr) {
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      const auto *call = node.as<CallNode>();
      if (call == nullptr) {
        return;
      }
      if (IsPtxCpAsyncCall(call)) {
        state_.may_have_cp_async = true;
      } else if (CallMayWriteGenericShared(call)) {
        state_.may_have_unreleased_sync_write = true;
        state_.may_have_unfenced_sync_write = true;
      }
    });
  }

  // Scan a leader-only subtree (e.g. `if (tl_shuffle_elect<N>()) { ... }`) for
  // data-transfer effects without rewriting leader-only TMA arrivals or letting
  // a leader-only fence clear all-thread unfenced state.
  void CollectLeaderSubtreeEffects(const Stmt &stmt) {
    PostOrderVisit(stmt, [&](const ObjectRef &node) {
      if (const auto *store = node.as<BufferStoreNode>()) {
        if (IsSharedDataStorageScope(GetPtrStorageScope(store->buffer->data))) {
          state_.may_have_unreleased_sync_write = true;
          state_.may_have_unfenced_sync_write = true;
        }
      } else if (const auto *call = node.as<CallNode>()) {
        if (IsPtxCpAsyncCall(call)) {
          state_.may_have_cp_async = true;
        } else if (CallMayWriteGenericShared(call)) {
          state_.may_have_unreleased_sync_write = true;
          state_.may_have_unfenced_sync_write = true;
        }
      }
    });
  }

  // Decide whether an unfenced generic shared write at `flat[idx]` should get
  // an eager `fence_proxy_async()` right after it (before subsequent TMA loads
  // / arrivals) so InjectFenceProxy sees ProxyStateSet::None() and avoids
  // emitting a redundant leader-only fence inside `tl_shuffle_elect`.
  bool ShouldEagerlyFenceAfterStmt(const std::vector<Stmt> &flat,
                                   size_t idx) const {
    if (!consumer_uses_async_proxy_) {
      return false;
    }
    for (size_t j = idx + 1; j < flat.size(); ++j) {
      if (IsFenceProxyAsyncCall(AsEvaluateCall(flat[j]))) {
        return false;
      }
      if (StmtMayWriteGenericShared(flat[j])) {
        return false;
      }
      if (ContainsNonLeaderArrival(flat[j], /*cp_async_only=*/!in_auto_ws_,
                                   thread_idx_)) {
        return true;
      }
    }
    return false;
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      const auto *iv = op->node.as<IterVarNode>();
      if (iv != nullptr && iv->thread_tag == "threadIdx.x") {
        Optional<Var> saved = thread_idx_;
        thread_idx_ = iv->var;
        Stmt stmt = StmtMutator::VisitStmt_(op);
        thread_idx_ = saved;
        return stmt;
      }
    }
    if (op->attr_key == attr::kWarpSpecializationScope) {
      if (const auto *ite = op->body.as<IfThenElseNode>();
          ite != nullptr && ite->else_case.defined()) {
        bool saved_in_ws = in_ws_producer_;
        bool saved_in_auto_ws = in_auto_ws_;
        bool saved_consumer_async = consumer_uses_async_proxy_;
        ProducerTransferState saved_state = state_;

        bool consumer_async =
            TargetHasBulkCopy(target_) &&
            ContainsAsyncProxySharedReader(ite->else_case.value());
        ProducerTransferState role_entry = ProducerTransferState::Empty();
        role_entry.may_have_cp_async =
            saved_state.may_have_cp_async || pre_ws_may_have_cp_async_;
        in_ws_producer_ = true;
        in_auto_ws_ = true;
        consumer_uses_async_proxy_ = consumer_async;
        state_ = role_entry;
        Stmt new_producer = VisitStmt(ite->then_case);

        in_ws_producer_ = saved_in_ws;
        in_auto_ws_ = saved_in_auto_ws;
        consumer_uses_async_proxy_ = saved_consumer_async;
        state_ = saved_state;
        Stmt new_consumer = VisitStmt(ite->else_case.value());

        if (new_producer.same_as(ite->then_case) &&
            new_consumer.same_as(ite->else_case.value())) {
          return GetRef<Stmt>(op);
        }
        return AttrStmt(op->node, op->attr_key, op->value,
                        IfThenElse(ite->condition, new_producer, new_consumer),
                        op->span);
      }
    }

    if (op->attr_key == attr::kCustomWarpSpecialization) {
      bool saved_in_ws = in_ws_producer_;
      bool saved_in_auto_ws = in_auto_ws_;
      bool saved_consumer_async = consumer_uses_async_proxy_;
      ProducerTransferState saved_state = state_;

      bool has_async_reader = TargetHasBulkCopy(target_) &&
                              ContainsAsyncProxySharedReader(op->body);
      ProducerTransferState role_entry = ProducerTransferState::Empty();
      role_entry.may_have_cp_async =
          saved_state.may_have_cp_async || pre_ws_may_have_cp_async_;
      Stmt new_body =
          ReconcileCustomRoleBranches(op->body, has_async_reader, role_entry);

      in_ws_producer_ = saved_in_ws;
      in_auto_ws_ = saved_in_auto_ws;
      consumer_uses_async_proxy_ = saved_consumer_async;
      state_ = saved_state;

      if (new_body.same_as(op->body)) {
        return GetRef<Stmt>(op);
      }
      return AttrStmt(op->node, op->attr_key, op->value, new_body, op->span);
    }

    return StmtMutator::VisitStmt_(op);
  }

  // MaterializeWSSchedule structures roles as a chain of top-level IfThenElse
  // arms under kCustomWarpSpecialization. Seed each role arm from `role_entry`
  // so independent roles never pollute each other while still preserving any
  // thread-local cp.async issued before entering the WS split.
  Stmt ReconcileCustomRoleBranches(const Stmt &stmt, bool has_async_reader,
                                   ProducerTransferState role_entry) {
    if (const auto *ite = stmt.as<IfThenElseNode>()) {
      in_ws_producer_ = true;
      in_auto_ws_ = false;
      consumer_uses_async_proxy_ = has_async_reader;
      state_ = role_entry;
      Stmt new_then = VisitStmt(ite->then_case);

      Optional<Stmt> new_else;
      if (ite->else_case.defined()) {
        new_else = ReconcileCustomRoleBranches(ite->else_case.value(),
                                               has_async_reader, role_entry);
      }
      if (new_then.same_as(ite->then_case) &&
          (!new_else.defined() ||
           new_else.value().same_as(ite->else_case.value()))) {
        return stmt;
      }
      return IfThenElse(ite->condition, new_then, new_else, ite->span);
    }
    in_ws_producer_ = true;
    in_auto_ws_ = false;
    consumer_uses_async_proxy_ = has_async_reader;
    state_ = role_entry;
    return VisitStmt(stmt);
  }

  Stmt RewriteControlLeaf(const GuardedEvalCall &cur, const Stmt &orig_stmt,
                          const GuardedEvalCall *next_opt, bool *dropped_out) {
    *dropped_out = false;
    const CallNode *call = cur.call;
    const bool unguarded = cur.guards.empty();

    if (IsCommitGroupCall(call)) {
      if (!state_.may_have_cp_async) {
        if (Optional<Stmt> kept = PreserveEffectfulGuards(cur.guards)) {
          return kept.value();
        }
        *dropped_out = true;
        return Evaluate(0);
      }
      return orig_stmt;
    }

    if (IsFenceProxyAsyncCall(call)) {
      if (unguarded) {
        state_.may_have_unfenced_sync_write = false;
      }
      return orig_stmt;
    }

    bool followed_by_arrive = next_opt != nullptr &&
                              IsArriveBarrierCall(next_opt->call) &&
                              SameBarrierArg(call, next_opt->call) &&
                              SameGuards(cur.guards, next_opt->guards);

    if (IsCpAsyncBarrierNoincCall(call)) {
      bool need_fence =
          consumer_uses_async_proxy_ && state_.may_have_unfenced_sync_write;
      bool replace_with_arrive = !state_.may_have_cp_async;
      bool upgrade_to_paired = !replace_with_arrive &&
                               state_.may_have_unreleased_sync_write &&
                               !followed_by_arrive;
      if (!need_fence && !replace_with_arrive && !upgrade_to_paired) {
        return orig_stmt;
      }
      Array<Stmt> body;
      if (need_fence) {
        body.push_back(MakeFenceProxyAsyncStmt());
        if (unguarded) {
          state_.may_have_unfenced_sync_write = false;
        }
      }
      if (replace_with_arrive) {
        body.push_back(MakeArriveBarrierStmt(call->args[0]));
      } else if (upgrade_to_paired) {
        body.push_back(MakeCpAsyncBarrierStmt(call->args[0]));
        body.push_back(MakeArriveBarrierStmt(call->args[0]));
      } else {
        body.push_back(Evaluate(GetRef<Call>(call)));
      }
      return RewrapGuards(ToStmt(body), cur.guards);
    }

    if (IsCpAsyncBarrierCall(call)) {
      bool need_fence =
          consumer_uses_async_proxy_ && state_.may_have_unfenced_sync_write;
      bool drop_redundant = !state_.may_have_cp_async && followed_by_arrive;
      if (!need_fence && !drop_redundant) {
        return orig_stmt;
      }
      Array<Stmt> body;
      if (need_fence) {
        body.push_back(MakeFenceProxyAsyncStmt());
        if (unguarded) {
          state_.may_have_unfenced_sync_write = false;
        }
      }
      if (!drop_redundant) {
        body.push_back(Evaluate(GetRef<Call>(call)));
      }
      if (body.empty()) {
        if (Optional<Stmt> kept = PreserveEffectfulGuards(cur.guards)) {
          return kept.value();
        }
        *dropped_out = true;
        return Evaluate(0);
      }
      return RewrapGuards(ToStmt(body), cur.guards);
    }

    if (IsArriveBarrierCall(call)) {
      bool need_fence =
          consumer_uses_async_proxy_ && state_.may_have_unfenced_sync_write;
      if (!need_fence) {
        return orig_stmt;
      }
      if (unguarded) {
        state_.may_have_unfenced_sync_write = false;
      }
      Array<Stmt> body{MakeFenceProxyAsyncStmt(), Evaluate(GetRef<Call>(call))};
      return RewrapGuards(ToStmt(body), cur.guards);
    }

    return orig_stmt;
  }

  static bool IsReconciledControlCall(const CallNode *call) {
    return IsCommitGroupCall(call) || IsFenceProxyAsyncCall(call) ||
           IsForwardArrivalCall(call);
  }

  Stmt VisitStmt_(const SeqStmtNode *op) final {
    if (!in_ws_producer_) {
      return StmtMutator::VisitStmt_(op);
    }

    std::vector<Stmt> flat;
    flat.reserve(op->seq.size());
    for (const Stmt &s : op->seq) {
      FlattenDirectSeq(s, &flat);
    }

    Array<Stmt> out;
    out.reserve(flat.size() + 2);
    bool changed = (flat.size() != op->seq.size());

    for (size_t i = 0; i < flat.size(); ++i) {
      GuardedEvalCall cur = UnwrapGuardedEvalCall(flat[i], thread_idx_);
      if (IsReconciledControlCall(cur.call)) {
        for (const PrimExpr &g : cur.guards) {
          RecordExprEffects(g);
        }
        GuardedEvalCall next;
        const GuardedEvalCall *next_ptr = nullptr;
        if (i + 1 < flat.size()) {
          next = UnwrapGuardedEvalCall(flat[i + 1], thread_idx_);
          if (next.call != nullptr) {
            next_ptr = &next;
          }
        }
        bool dropped = false;
        Stmt rewritten = RewriteControlLeaf(cur, flat[i], next_ptr, &dropped);
        if (dropped) {
          changed = true;
          continue;
        }
        if (!rewritten.same_as(flat[i])) {
          changed = true;
        }
        std::vector<Stmt> controls;
        FlattenDirectSeq(rewritten, &controls);
        for (const Stmt &control : controls) {
          if (in_auto_ws_ && out.size() >= 2 &&
              IsArriveBarrierCall(AsEvaluateCall(control)) &&
              IsCpAsyncBarrierCall(AsEvaluateCall(out.back())) &&
              SameBarrierArg(AsEvaluateCall(control),
                             AsEvaluateCall(out.back())) &&
              CanRegisterBeforeLeaderTma(out[out.size() - 2],
                                         AsEvaluateCall(out.back())->args[0],
                                         thread_idx_)) {
            // Avoid predicate-sensitive racecheck reports after TMA divergence.
            // The paired regular arrival holds the phase open through TMA issue
            // and publishes generic writes; an unpaired noinc cannot move here.
            Stmt tma = out[out.size() - 2];
            Stmt cp_async = out.back();
            out.Set(out.size() - 2, cp_async);
            out.Set(out.size() - 1, tma);
            changed = true;
          }
          out.push_back(control);
        }
        continue;
      }

      ProducerTransferState entry_state = state_;
      Stmt visited = VisitStmt(flat[i]);
      if (!visited.same_as(flat[i])) {
        changed = true;
      }
      if (IsNoOpStmt(visited) && !IsNoOpStmt(flat[i])) {
        changed = true;
        continue;
      }

      if (state_.may_have_unfenced_sync_write &&
          StmtMayWriteGenericShared(visited) &&
          ShouldEagerlyFenceAfterStmt(flat, i)) {
        bool was_guarded = false;
        visited = AppendInsideGuards(visited, MakeFenceProxyAsyncStmt(),
                                     thread_idx_, &was_guarded);
        changed = true;
        // If `visited` was unguarded, the fence clears all prior unfenced
        // writes too; if guarded, it fences the taken path while preserving
        // any prior unfenced write from `entry_state` on the fall-through path.
        state_.may_have_unfenced_sync_write =
            was_guarded ? entry_state.may_have_unfenced_sync_write : false;
      }

      out.push_back(std::move(visited));
    }

    if (!changed) {
      return GetRef<Stmt>(op);
    }
    return ToStmt(out, op->span);
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    if (!in_ws_producer_) {
      RecordPreWsCpAsync(op->value);
      return StmtMutator::VisitStmt_(op);
    }
    const CallNode *call = op->value.as<CallNode>();
    if (IsReconciledControlCall(call)) {
      GuardedEvalCall leaf{{}, call};
      bool dropped = false;
      Stmt rewritten =
          RewriteControlLeaf(leaf, GetRef<Stmt>(op), nullptr, &dropped);
      return dropped ? Evaluate(0) : rewritten;
    }
    RecordExprEffects(op->value);
    return GetRef<Stmt>(op);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    if (!in_ws_producer_) {
      RecordPreWsCpAsync(op->value);
      return StmtMutator::VisitStmt_(op);
    }
    if (IsSharedDataStorageScope(GetPtrStorageScope(op->buffer->data))) {
      state_.may_have_unreleased_sync_write = true;
      state_.may_have_unfenced_sync_write = true;
    }
    RecordExprEffects(op->value);
    for (const PrimExpr &idx : op->indices) {
      RecordExprEffects(idx);
    }
    if (op->predicate.defined()) {
      RecordExprEffects(op->predicate.value());
    }
    return GetRef<Stmt>(op);
  }

  Stmt VisitStmt_(const BindNode *op) final {
    if (!in_ws_producer_) {
      RecordPreWsCpAsync(op->value);
      return StmtMutator::VisitStmt_(op);
    }
    RecordExprEffects(op->value);
    return GetRef<Stmt>(op);
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    if (!in_ws_producer_) {
      RecordPreWsCpAsync(op->condition);
      return StmtMutator::VisitStmt_(op);
    }
    RecordExprEffects(op->condition);

    if (IsLeaderOnlyCondition(op->condition, thread_idx_)) {
      ProducerTransferState entry = state_;
      bool saved_unfenced = entry.may_have_unfenced_sync_write;
      CollectLeaderSubtreeEffects(op->then_case);
      state_.may_have_unfenced_sync_write |= saved_unfenced;
      ProducerTransferState then_out = state_;

      Optional<Stmt> new_else = op->else_case;
      ProducerTransferState else_out = entry;
      if (op->else_case.defined()) {
        auto else_res = RewriteWithState(op->else_case.value(), entry);
        new_else = else_res.stmt;
        else_out = else_res.out_state;
      }
      state_ = then_out.Union(else_out);
      if (!new_else.defined() ||
          (op->else_case.defined() &&
           new_else.value().same_as(op->else_case.value()))) {
        return GetRef<Stmt>(op);
      }
      return IfThenElse(op->condition, op->then_case, new_else, op->span);
    }

    ProducerTransferState entry = state_;
    auto then_res = RewriteWithState(op->then_case, entry);
    Optional<Stmt> new_else;
    ProducerTransferState else_out = entry;
    if (op->else_case.defined()) {
      auto else_res = RewriteWithState(op->else_case.value(), entry);
      new_else = else_res.stmt;
      else_out = else_res.out_state;
    }
    state_ = then_res.out_state.Union(else_out);

    if (!op->else_case.defined() && IsNoOpStmt(then_res.stmt) &&
        !IsNoOpStmt(op->then_case)) {
      return HasSideEffect(op->condition) ? Evaluate(op->condition)
                                          : Evaluate(0);
    }
    if (then_res.stmt.same_as(op->then_case) &&
        (!new_else.defined() ||
         new_else.value().same_as(op->else_case.value()))) {
      return GetRef<Stmt>(op);
    }
    return IfThenElse(op->condition, then_res.stmt, new_else, op->span);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    Optional<Var> saved = thread_idx_;
    if (op->thread_binding.defined() &&
        op->thread_binding.value()->thread_tag == "threadIdx.x") {
      thread_idx_ = op->loop_var;
    }
    if (!in_ws_producer_) {
      Stmt stmt = StmtMutator::VisitStmt_(op);
      thread_idx_ = saved;
      return stmt;
    }
    RecordExprEffects(op->min);
    RecordExprEffects(op->extent);

    ProducerTransferState entry = state_;
    bool may_be_zero = true;
    if (const auto *imm = op->extent.as<IntImmNode>()) {
      may_be_zero = imm->value <= 0;
    }
    RewriteResult body_res = RewriteLoopBodyFixpoint(op->body, entry);
    thread_idx_ = saved;
    state_ = may_be_zero ? entry.Union(body_res.out_state) : body_res.out_state;

    if (body_res.stmt.same_as(op->body)) {
      return GetRef<Stmt>(op);
    }
    return For(op->loop_var, op->min, op->extent, op->kind, body_res.stmt,
               op->thread_binding, op->annotations, op->step, op->span);
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    if (!in_ws_producer_) {
      return StmtMutator::VisitStmt_(op);
    }
    RecordExprEffects(op->condition);
    ProducerTransferState entry = state_;
    RewriteResult body_res = RewriteLoopBodyFixpoint(op->body, entry);
    state_ = entry.Union(body_res.out_state);
    if (body_res.stmt.same_as(op->body)) {
      return GetRef<Stmt>(op);
    }
    return While(op->condition, body_res.stmt, op->span);
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    if (!in_ws_producer_) {
      return StmtMutator::VisitStmt_(op);
    }
    Optional<Stmt> new_init = op->init;
    if (op->init.defined()) {
      new_init = VisitStmt(op->init.value());
    }
    Stmt new_body = VisitStmt(op->body);
    if ((!new_init.defined() || new_init.value().same_as(op->init.value())) &&
        new_body.same_as(op->body)) {
      return GetRef<Stmt>(op);
    }
    SBlock block = GetRef<SBlock>(op);
    auto *n = block.CopyOnWrite();
    n->init = new_init;
    n->body = new_body;
    return block;
  }

  Stmt VisitStmt_(const SBlockRealizeNode *op) final {
    if (!in_ws_producer_) {
      return StmtMutator::VisitStmt_(op);
    }
    RecordExprEffects(op->predicate);
    ProducerTransferState entry = state_;
    auto block_res = RewriteWithState(op->block, entry);
    state_ = block_res.out_state;
    if (!is_one(op->predicate)) {
      state_ = state_.Union(entry);
    }
    if (block_res.stmt.same_as(op->block)) {
      return GetRef<Stmt>(op);
    }
    return SBlockRealize(op->iter_values, op->predicate,
                         Downcast<SBlock>(block_res.stmt), op->span);
  }

  Target target_;
  Optional<Var> thread_idx_;
  bool in_ws_producer_{false};
  bool in_auto_ws_{false};
  bool consumer_uses_async_proxy_{false};
  bool pre_ws_may_have_cp_async_{false};
  ProducerTransferState state_{ProducerTransferState::Empty()};
};

} // namespace

tvm::transform::Pass ReconcileWSAsyncBarriers() {
  auto pass_func = [](PrimFunc f, const IRModule &,
                      const tvm::transform::PassContext &) {
    auto target_opt = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target_opt.defined() || !TargetCudaHasAsyncCopy(target_opt.value()) ||
        !HasWarpSpecializationAttr(f->body)) {
      return f;
    }
    WSAsyncBarrierReconciler reconciler(target_opt.value());
    Stmt new_body = reconciler(f->body);
    if (!new_body.same_as(f->body)) {
      f.CopyOnWrite()->body = std::move(new_body);
    }
    return f;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.ReconcileWSAsyncBarriers", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.ReconcileWSAsyncBarriers",
                        ReconcileWSAsyncBarriers);
}

} // namespace tl
} // namespace tvm
