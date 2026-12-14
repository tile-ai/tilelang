/*!
 * \file inject_fence_proxy.cc
 * \brief Inject proxy fences between generic and async proxies (sm90+)
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <cstdint>
#include <string>
#include <utility>

#include "cuda/op/builtin.h"
#include "cuda/target_utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
using tvm::transform::PassContext;

namespace {

class ProxyStateSet {
public:
  static ProxyStateSet None() { return ProxyStateSet(kNone); }
  static ProxyStateSet Generic() { return ProxyStateSet(kGeneric); }
  static ProxyStateSet Async() { return ProxyStateSet(kAsync); }

  bool MayBeNone() const { return bits_ & kNone; }
  bool MayBeGeneric() const { return bits_ & kGeneric; }
  bool MayBeAsync() const { return bits_ & kAsync; }

  ProxyStateSet Union(ProxyStateSet other) const {
    return ProxyStateSet(bits_ | other.bits_);
  }
  ProxyStateSet &UnionInplace(ProxyStateSet other) {
    bits_ |= other.bits_;
    return *this;
  }

  bool operator==(const ProxyStateSet &other) const {
    return bits_ == other.bits_;
  }
  bool operator!=(const ProxyStateSet &other) const {
    return bits_ != other.bits_;
  }

private:
  explicit ProxyStateSet(uint8_t bits) : bits_(bits) {}

  static constexpr uint8_t kNone = 1 << 0;
  static constexpr uint8_t kGeneric = 1 << 1;
  static constexpr uint8_t kAsync = 1 << 2;
  uint8_t bits_{kNone};
};

enum class ProxyEvent : uint8_t {
  kNone,    // does not affect proxy state
  kGeneric, // generic proxy activity
  kAsync,   // async proxy activity
  kNeutral, // barrier/reset (e.g., fence.proxy.async)
};

inline bool IsSharedMemoryScope(const runtime::MemoryScope &scope) {
  const std::string name(scope.name());
  return name == "shared" || name.rfind("shared.", 0) == 0;
}

inline bool IsSharedVar(const VarObj *var) {
  if (var == nullptr) {
    return false;
  }
  if (const auto *tensor_ty = var->ty.as<TensorTypeObj>()) {
    return IsSharedMemoryScope(tensor_ty->scope);
  }
  if (const auto *ptr_ty = var->ty.as<PtrTypeObj>()) {
    return IsSharedMemoryScope(ptr_ty->scope);
  }
  return false;
}

inline bool IsSharedExpr(const Expr &expr) {
  if (const auto *var = expr.as<VarObj>()) {
    return IsSharedVar(var);
  }
  if (const auto *load = expr.as<TensorLoadObj>()) {
    return IsSharedExpr(load->source);
  }
  if (const auto *call = expr.as<CallObj>()) {
    if (call->op.same_as(tirx::tensor_data_ptr_op()) && !call->args.empty()) {
      return IsSharedExpr(call->args[0]);
    }
  }
  return false;
}

inline bool ExprContainsSharedPointerVar(const Expr &expr) {
  bool has_shared = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      expr, [&](const VarObj *var) -> ffi::Expected<ffi::WalkResult> {
        if (has_shared) {
          return ffi::WalkResult::Interrupt();
        }
        if (IsSharedVar(var)) {
          has_shared = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  return has_shared;
}

inline bool IsFenceProxyAsyncCall(const CallObj *call) {
  return call && call->op.same_as(fence_proxy_async());
}

bool IsAsyncIntrinsic(const CallObj *call) {
  if (call == nullptr) {
    return false;
  }

  if (call->op.same_as(tma_load()) || call->op.same_as(tma_load_im2col()) ||
      call->op.same_as(tma_load_multicast()) || call->op.same_as(tma_store()) ||
      call->op.same_as(tma_load_gather4()) ||
      call->op.same_as(tma_store_scatter4()) ||
      call->op.same_as(ptx_wgmma_ss()) || call->op.same_as(ptx_wgmma_rs()) ||
      call->op.same_as(ptx_wgmma_sp_ss()) ||
      call->op.same_as(ptx_wgmma_sp_rs()) ||
      call->op.same_as(ptx_tcgen05_mma_ss()) ||
      call->op.same_as(ptx_tcgen05_mma_blockscaled_ss()) ||
      call->op.same_as(ptx_tcgen05_mma_ts())) {
    return true;
  }

  if (call->op.same_as(tl::ptx_cp_async_bulk())) {
    return true;
  }

  return false;
}

bool CallMayWriteSharedMemory(const CallObj *call) {
  if (call == nullptr) {
    return false;
  }

  bool writes_shared = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      GetRef<Call>(call),
      [&](const CallObj *c) -> ffi::Expected<ffi::WalkResult> {
        if (writes_shared) {
          return ffi::WalkResult::Interrupt();
        }
        if (c->op.same_as(tl::tvm_access_ptr())) {
          // tvm_access_ptr(dtype, base_ptr, offset, extent, rw_mask)
          if (c->args.size() != 5U) {
            if (c->args.size() >= 2U &&
                ExprContainsSharedPointerVar(c->args[1])) {
              writes_shared = true;
              return ffi::WalkResult::Interrupt();
            }
            return ffi::WalkResult::Advance();
          }
          if (!ExprContainsSharedPointerVar(c->args[1])) {
            return ffi::WalkResult::Advance();
          }
          auto mask_opt = AsConstInt(c->args[4].as_or_throw<PrimExpr>());
          if (!mask_opt.has_value() || (*mask_opt & 2)) {
            writes_shared = true;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Advance();
        }

        if (c->op.same_as(tl::access_ptr()) && c->args.size() >= 3U) {
          if (IsSharedExpr(c->args[0])) {
            auto mask_opt = AsConstInt(c->args[2].as_or_throw<PrimExpr>());
            if (!mask_opt.has_value() || (*mask_opt & 2)) {
              writes_shared = true;
              return ffi::WalkResult::Interrupt();
            }
          }
          return ffi::WalkResult::Advance();
        }

        if (c->op.same_as(tirx::address_of_op()) && c->args.size() == 1U) {
          if (const auto *load = c->args[0].as<TensorLoadObj>()) {
            if (IsSharedExpr(load->source)) {
              writes_shared = true;
              return ffi::WalkResult::Interrupt();
            }
          }
          return ffi::WalkResult::Advance();
        }
        return ffi::WalkResult::Advance();
      });

  return writes_shared;
}

ProxyEvent ClassifyCallProxyEvent(const CallObj *call) {
  if (IsFenceProxyAsyncCall(call)) {
    return ProxyEvent::kNeutral;
  }
  if (IsAsyncIntrinsic(call)) {
    return ProxyEvent::kAsync;
  }
  if (CallMayWriteSharedMemory(call)) {
    return ProxyEvent::kGeneric;
  }
  return ProxyEvent::kNone;
}

struct ProxyEventSummary {
  bool has_async{false};
  bool has_generic{false};
};

ProxyEventSummary SummarizeProxyEvents(const Stmt &stmt) {
  ProxyEventSummary summary;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt, [&](const StmtObj *node) -> ffi::Expected<ffi::WalkResult> {
        if (summary.has_async && summary.has_generic) {
          return ffi::WalkResult::Interrupt();
        }
        Stmt s = GetRef<Stmt>(node);
        if (const auto *store = s.as<TensorStoreObj>()) {
          if (IsSharedExpr(store->dest)) {
            summary.has_generic = true;
          }
          return ffi::WalkResult::Advance();
        }
        if (const auto *eval = s.as<EvaluateObj>()) {
          const auto *call = eval->value.as<CallObj>();
          ProxyEvent event = ClassifyCallProxyEvent(call);
          if (event == ProxyEvent::kAsync) {
            summary.has_async = true;
          } else if (event == ProxyEvent::kGeneric) {
            summary.has_generic = true;
          }
          return ffi::WalkResult::Advance();
        }
        return ffi::WalkResult::Advance();
      });
  return summary;
}

inline void AppendFlattened(Array<Stmt> *out, const Stmt &stmt) {
  if (!stmt.defined()) {
    return;
  }
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const Stmt &s : seq->seq) {
      out->push_back(s);
    }
    return;
  }
  out->push_back(stmt);
}

inline Stmt MakeFenceProxyAsyncStmt() {
  return Evaluate(Call(PrimType::Void(), fence_proxy_async(), {}));
}

class ProxyFenceRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Apply(tirx::Function f) {
    auto rewriter = ffi::make_object<ProxyFenceRewriter>();
    auto res = rewriter->RewriteWithState(f->body, ProxyStateSet::None());
    if (!res.stmt.same_as(f->body)) {
      f.CopyOnWrite()->body = SeqStmt(std::move(res.stmt));
    }
    return f;
  }

private:
  struct RewriteResult {
    Stmt stmt;
    ProxyStateSet out_state;
  };

  RewriteResult RewriteWithState(const Stmt &stmt, ProxyStateSet in_state) {
    ProxyStateSet saved = current_state_;
    current_state_ = in_state;
    Stmt mutated =
        this->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
    ProxyStateSet out_state = current_state_;
    current_state_ = saved;
    return {std::move(mutated), out_state};
  }

  RewriteResult RewriteLoopBodyFixpoint(const SeqStmt &body,
                                        ProxyStateSet entry) {
    ProxyStateSet header = entry;
    RewriteResult body_res{body, entry};

    for (int iter = 0; iter < 8; ++iter) {
      body_res = RewriteWithState(body, header);
      ProxyStateSet next_header = entry.Union(body_res.out_state);
      if (next_header == header) {
        break;
      }
      header = next_header;
    }

    return body_res;
  }

  Stmt InjectFenceIfNeededAndUpdateState(const Stmt &async_stmt) {
    if (current_state_.MayBeGeneric()) {
      Array<Stmt> seq{MakeFenceProxyAsyncStmt(), async_stmt};
      current_state_ = ProxyStateSet::Async();
      return SeqStmt(std::move(seq));
    }
    current_state_ = ProxyStateSet::Async();
    return async_stmt;
  }

  Stmt ApplyProxyEvent(const Stmt &stmt, ProxyEvent event) {
    switch (event) {
    case ProxyEvent::kNone:
      return stmt;
    case ProxyEvent::kNeutral:
      current_state_ = ProxyStateSet::None();
      return stmt;
    case ProxyEvent::kGeneric:
      current_state_ = ProxyStateSet::Generic();
      return stmt;
    case ProxyEvent::kAsync:
      return InjectFenceIfNeededAndUpdateState(stmt);
    }
    return stmt;
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    Array<Stmt> seq;
    seq.reserve(op->seq.size());

    for (const Stmt &original : op->seq) {
      Stmt mutated =
          this->Mutate(original, inplace_mode).ValueOrUnchanged(original);
      AppendFlattened(&seq, mutated);
    }
    return SeqStmt(std::move(seq), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    Stmt stmt = StmtExprMutator::Mutate_(op, inplace_mode)
                    .ValueOrUnchanged(GetRef<Stmt>(op));
    const auto *eval = stmt.as<EvaluateObj>();
    const auto *call = eval->value.as<CallObj>();
    ProxyEvent event = ClassifyCallProxyEvent(call);
    return ApplyProxyEvent(stmt, event);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                            InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    if (IsSharedExpr(op->dest)) {
      current_state_ = ProxyStateSet::Generic();
    }
    return mutated;
  }

  UnchangedOr<Stmt> Mutate_(const IfObj *op, InplaceMode inplace_mode) final {
    PrimExpr cond =
        this->Mutate(op->condition, inplace_mode).ValueOrUnchanged(op->condition);
    ProxyStateSet entry = current_state_;

    if (entry.MayBeGeneric() && op->else_case.has_value()) {
      ProxyEventSummary then_summary = SummarizeProxyEvents(op->then_case);
      ProxyEventSummary else_summary =
          SummarizeProxyEvents(op->else_case.value());
      if (then_summary.has_async && !then_summary.has_generic &&
          else_summary.has_async && !else_summary.has_generic) {
        Stmt pre_fence = MakeFenceProxyAsyncStmt();
        ProxyStateSet if_entry = ProxyStateSet::None();

        auto then_res = RewriteWithState(op->then_case, if_entry);
        auto else_res = RewriteWithState(op->else_case.value(), if_entry);

        current_state_ = then_res.out_state.Union(else_res.out_state);
        return SeqStmt(Array<Stmt>{
            pre_fence,
            If(cond, SeqStmt(std::move(then_res.stmt)),
               SeqStmt(std::move(else_res.stmt)), op->loc),
        });
      }
    }

    auto then_res = RewriteWithState(op->then_case, entry);

    Optional<SeqStmt> else_stmt;
    ProxyStateSet else_out = entry;
    if (op->else_case.has_value()) {
      auto else_res = RewriteWithState(op->else_case.value(), entry);
      else_stmt = SeqStmt(std::move(else_res.stmt));
      else_out = else_res.out_state;
    }

    current_state_ = then_res.out_state.Union(else_out);
    return If(cond, SeqStmt(std::move(then_res.stmt)), else_stmt, op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    PrimExpr begin =
        this->Mutate(op->begin, inplace_mode).ValueOrUnchanged(op->begin);
    PrimExpr end =
        this->Mutate(op->end, inplace_mode).ValueOrUnchanged(op->end);
    PrimExpr step =
        this->Mutate(op->step, inplace_mode).ValueOrUnchanged(op->step);

    ProxyStateSet entry = current_state_;

    PrimExpr extent = Range::GetExtentFromBeginEnd(begin, end);
    bool may_be_zero = true;
    if (auto imm = AsConstInt(extent)) {
      may_be_zero = (*imm == 0);
    }

    ProxyEventSummary body_summary = SummarizeProxyEvents(op->body);

    if (entry.MayBeGeneric() && body_summary.has_async &&
        !body_summary.has_generic) {
      Stmt pre_fence = MakeFenceProxyAsyncStmt();
      ProxyStateSet loop_entry = ProxyStateSet::None();
      RewriteResult body_res = RewriteLoopBodyFixpoint(op->body, loop_entry);

      current_state_ = may_be_zero ? loop_entry.Union(body_res.out_state)
                                   : body_res.out_state;

      Stmt loop = For(op->var, begin, end, step, op->kind,
                      SeqStmt(std::move(body_res.stmt)), op->annotations,
                      op->loc);
      return SeqStmt(Array<Stmt>{pre_fence, loop});
    }

    RewriteResult body_res = RewriteLoopBodyFixpoint(op->body, entry);
    current_state_ =
        may_be_zero ? entry.Union(body_res.out_state) : body_res.out_state;

    return For(op->var, begin, end, step, op->kind,
               SeqStmt(std::move(body_res.stmt)), op->annotations, op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const WhileObj *op,
                            InplaceMode inplace_mode) final {
    PrimExpr cond =
        this->Mutate(op->condition, inplace_mode).ValueOrUnchanged(op->condition);
    ProxyStateSet entry = current_state_;

    ProxyEventSummary body_summary = SummarizeProxyEvents(op->body);
    if (entry.MayBeGeneric() && body_summary.has_async &&
        !body_summary.has_generic) {
      Stmt pre_fence = MakeFenceProxyAsyncStmt();
      ProxyStateSet loop_entry = ProxyStateSet::None();
      RewriteResult body_res = RewriteLoopBodyFixpoint(op->body, loop_entry);

      current_state_ = loop_entry.Union(body_res.out_state);
      return SeqStmt(Array<Stmt>{
          pre_fence,
          While(cond, SeqStmt(std::move(body_res.stmt)), op->loc),
      });
    }

    RewriteResult body_res = RewriteLoopBodyFixpoint(op->body, entry);
    current_state_ = entry.Union(body_res.out_state);
    return While(cond, SeqStmt(std::move(body_res.stmt)), op->loc);
  }

  ProxyStateSet current_state_{ProxyStateSet::None()};
};

} // namespace

tvm::transform::Pass InjectFenceProxy() {
  auto pass_func = [](tirx::Function f, IRModule, const PassContext &) {
    auto target_opt = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target_opt.has_value() || !TargetHasBulkCopy(target_opt.value())) {
      return f;
    }
    return ProxyFenceRewriter::Apply(std::move(f));
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0,
                                             "tl.InjectFenceProxy");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.InjectFenceProxy", InjectFenceProxy);
}

} // namespace tl
} // namespace tvm
