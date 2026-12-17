/*!
 * \file annotate_warp_group_reg_alloc.cc
 * \brief Annotate warp group reg alloc for warp specialization
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <functional>
#include <utility>

#include "cuda/op/builtin.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/memory_scope.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

template <typename F>
Stmt RewriteWarpSpecializationBody(const Stmt &stmt, F &&rewrite_if,
                                   bool *rewrote) {
  if (*rewrote) {
    return stmt;
  }

  if (const auto *if_node = stmt.as<IfObj>()) {
    *rewrote = true;
    return rewrite_if(GetRef<If>(if_node));
  }

  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    Array<Stmt> new_seq;
    bool changed = false;
    for (const auto &sub_stmt : seq->seq) {
      Stmt rewritten =
          RewriteWarpSpecializationBody(sub_stmt, rewrite_if, rewrote);
      changed = changed || !rewritten.same_as(sub_stmt);
      new_seq.push_back(rewritten);
    }
    if (!changed) {
      return stmt;
    }
    return SeqStmt(std::move(new_seq), seq->loc);
  }

  if (const auto *region = stmt.as<RegionStmtObj>()) {
    Stmt new_body =
        RewriteWarpSpecializationBody(region->body, rewrite_if, rewrote);
    if (new_body.same_as(region->body)) {
      return stmt;
    }
    return RegionStmt(region->op, region->args, region->body_params,
                      region->attrs, SeqStmt(std::move(new_body)),
                      region->result_vars, region->loc);
  }

  if (stmt.as<BindObj>()) {
    return stmt;
  }

  return stmt;
}

} // namespace

class SetMaxNRegCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  struct Result {
    Array<IntImm> nreg;
    bool preserve_explicit_set_max_nreg{false};
  };

  static Result Collect(const tirx::Function &f) {
    auto collector = ffi::make_object<SetMaxNRegCollector>();
    collector->Visit(f->body);
    if (collector->warp_specialized_) {
      return {Array<IntImm>({}), true};
    }
    Array<IntImm> nreg =
        collector->has_no_set_max_nreg_
            ? Array<IntImm>({IntImm::Int32(-1), IntImm::Int32(-1)})
            : collector->nreg_;
    return {nreg, false};
  }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const EvaluateObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(set_max_nreg())) {
        return std::nullopt;
      } else if (call->op.same_as(annotate_producer_reg_dealloc())) {
        auto reg_hint = AsConstInt(call->args[0].as_or_throw<PrimExpr>());
        ICHECK(reg_hint.has_value() && *reg_hint <= 240 && *reg_hint >= 24)
            << "Invalid reg hint: " << call->args[0];
        nreg_.Set(0, IntImm::Int32(static_cast<int>(*reg_hint)));
      } else if (call->op.same_as(annotate_consumer_reg_alloc())) {
        auto reg_hint = AsConstInt(call->args[0].as_or_throw<PrimExpr>());
        ICHECK(reg_hint.has_value() && *reg_hint <= 240 && *reg_hint >= 24)
            << "Invalid reg hint: " << call->args[0];
        nreg_.Set(1, IntImm::Int32(static_cast<int>(*reg_hint)));
      } else if (call->op.same_as(no_set_max_nreg())) {
        has_no_set_max_nreg_ = true;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(region_op::warp_specialize()) && op->attrs.defined() &&
        op->attrs->dict.count(attr::kCustomWarpSpecialization)) {
      warp_specialized_ = true;
    }
    return StmtExprVisitor::Visit_(op);
  }

  Array<IntImm> nreg_{IntImm::Int32(0), IntImm::Int32(0)};
  bool has_no_set_max_nreg_ = false;
  bool warp_specialized_ = false;
};

class SimtCopyDetector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static bool Detect(const Stmt &stmt) {
    auto detector = ffi::make_object<SimtCopyDetector>();
    detector->Visit(stmt);
    return detector->has_simt_copy_;
  }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const EvaluateObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tl::ptx_cp_async())) {
        has_simt_copy_ = true;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      if (tv.value().scope() != memory_scope::Global()) {
        has_simt_copy_ = true;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool has_simt_copy_{false};
};

class SetMaxNRegInjector : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Inject(tirx::Function f) {
    SetMaxNRegCollector::Result result = SetMaxNRegCollector::Collect(f);
    if (result.nreg.empty()) {
      return f;
    }
    auto injector = ffi::make_object<SetMaxNRegInjector>();
    injector->nreg_ = std::move(result.nreg);
    injector->preserve_explicit_set_max_nreg_ =
        result.preserve_explicit_set_max_nreg;
    auto new_body = injector->Mutate(
        f->body, f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
    if (!new_body.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(new_body).ValueUnchecked();
    }
    return f;
  }

private:
  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (!preserve_explicit_set_max_nreg_ &&
          call->op.same_as(set_max_nreg())) {
        return StmtExprMutator::Mutate_(op, inplace_mode);
      }
      if (call->op.same_as(annotate_producer_reg_dealloc()) ||
          call->op.same_as(annotate_consumer_reg_alloc()) ||
          call->op.same_as(no_set_max_nreg())) {
        // Remove annotations after they have been consumed by this pass.
        return Evaluate(0);
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U) {
      if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
        if (tag_imm->value == "threadIdx.x") {
          Optional<PrimExpr> prev_extent = thread_extent_;
          thread_extent_ = op->args[1].as<PrimExpr>();
          auto res = StmtExprMutator::Mutate_(op, inplace_mode);
          thread_extent_ = std::move(prev_extent);
          return res;
        }
      }
    }
    if (op->op.same_as(region_op::warp_specialize()) && op->attrs.defined() &&
        op->attrs->dict.count(attr::kWarpSpecializationScope)) {
      bool rewrote_ws_body = false;
      auto rewrite_if = [&](const If &if_then_else) -> Stmt {
        SeqStmt producer_body = if_then_else->then_case;
        Optional<SeqStmt> consumer_body = if_then_else->else_case;

        int64_t dec_reg = IntImmVal(nreg_[0]);
        int64_t inc_reg = IntImmVal(nreg_[1]);

        Stmt inc_reg_stmt = Evaluate(0);
        Stmt dec_reg_stmt = Evaluate(0);

        bool has_simt_copy = SimtCopyDetector::Detect(producer_body);
        bool has_explicit_hints = dec_reg != 0 || inc_reg != 0;

        if (dec_reg != -1 && inc_reg != -1 &&
            (has_explicit_hints || !has_simt_copy)) {
          int final_dec_reg =
              has_explicit_hints ? static_cast<int>(dec_reg) : 24;
          int final_inc_reg =
              has_explicit_hints ? static_cast<int>(inc_reg) : 240;
          bool inject_set_max_nreg = true;

          if (!has_explicit_hints) {
            int producer_threads = -1;
            int total_threads = -1;
            if (const auto *lt = if_then_else->condition.as<prim::LTObj>()) {
              if (auto imm = AsConstInt(lt->b)) {
                producer_threads = static_cast<int>(*imm);
              }
            }
            if (thread_extent_.has_value()) {
              if (auto imm = AsConstInt(thread_extent_.value())) {
                total_threads = static_cast<int>(*imm);
              }
            }
            int producer_wg =
                producer_threads > 0 ? producer_threads / 128 : -1;
            int consumer_wg = (total_threads > producer_threads)
                                  ? (total_threads - producer_threads) / 128
                                  : -1;
            if (producer_wg == 1 && consumer_wg <= 2) {
              // Original 24/240 pair fits within 64512 regs/SM.
            } else if (producer_wg == 2 && consumer_wg == 2) {
              final_inc_reg = 224;
              LOG(WARNING)
                  << "AnnotateWarpGroupRegAlloc: 2-producer + 2-consumer "
                     "warp-specialized layout (512 threads) cannot use the "
                     "default consumer register allocation of 240; lowering "
                     "to 24/224 to fit the 64512 max regs/SM. This may reduce "
                     "occupancy/performance — consider an explicit "
                     "T.annotate_consumer_reg_alloc() hint or a different "
                     "warpgroup layout.";
            } else if (producer_wg == 1 && consumer_wg == 3) {
              final_inc_reg = 160;
              LOG(WARNING)
                  << "AnnotateWarpGroupRegAlloc: 1-producer + 3-consumer "
                     "warp-specialized layout (512 threads) cannot use the "
                     "default consumer register allocation of 240; lowering "
                     "to 24/160 to fit the 64512 max regs/SM. This may reduce "
                     "occupancy/performance — consider an explicit "
                     "T.annotate_consumer_reg_alloc() hint or a different "
                     "warpgroup layout.";
            } else {
              inject_set_max_nreg = false;
              LOG(WARNING)
                  << "AnnotateWarpGroupRegAlloc: unsupported warp-specialized "
                     "warpgroup layout (producer="
                  << producer_threads << ", total=" << total_threads
                  << " threads); skipping setmaxnreg register reallocation to "
                     "avoid register-file over-subscription. This may reduce "
                     "occupancy/performance — consider an explicit "
                     "T.annotate_producer_reg_dealloc()/"
                     "T.annotate_consumer_reg_alloc() hint.";
            }
          }
          if (inject_set_max_nreg) {
            dec_reg_stmt = Evaluate(
                Call(PrimType::Void(), set_max_nreg(),
                     {IntImm::Int32(final_dec_reg), IntImm::Int32(0)}));
            inc_reg_stmt = Evaluate(
                Call(PrimType::Void(), set_max_nreg(),
                     {IntImm::Int32(final_inc_reg), IntImm::Int32(1)}));
          }
        }

        Array<Stmt> producer_stmts;
        producer_stmts.push_back(dec_reg_stmt);
        for (const Stmt &s : producer_body->seq) {
          producer_stmts.push_back(s);
        }
        SeqStmt new_producer_body(std::move(producer_stmts),
                                  producer_body->loc);

        if (consumer_body.has_value()) {
          Array<Stmt> consumer_stmts;
          consumer_stmts.push_back(inc_reg_stmt);
          for (const Stmt &s : consumer_body.value()->seq) {
            consumer_stmts.push_back(s);
          }
          SeqStmt new_consumer_body(std::move(consumer_stmts),
                                    consumer_body.value()->loc);
          return If(if_then_else->condition, std::move(new_producer_body),
                    std::move(new_consumer_body), if_then_else->loc);
        }

        return If(if_then_else->condition, std::move(new_producer_body),
                  std::nullopt, if_then_else->loc);
      };

      Stmt new_body =
          RewriteWarpSpecializationBody(op->body, rewrite_if, &rewrote_ws_body);
      if (!rewrote_ws_body) {
        return StmtExprMutator::Mutate_(op, inplace_mode);
      }
      return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                        SeqStmt(std::move(new_body)), op->result_vars, op->loc);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  Array<IntImm> nreg_;
  bool preserve_explicit_set_max_nreg_{false};
  Optional<PrimExpr> thread_extent_;
};

using namespace tirx::transform;

tvm::transform::Pass AnnotateWarpGroupRegAlloc() {
  auto pass_func = [](tirx::Function f, IRModule m,
                      const PassContext &ctx) -> tirx::Function {
    (void)m;
    (void)ctx;
    return SetMaxNRegInjector::Inject(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.AnnotateWarpGroupRegAlloc");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.AnnotateWarpGroupRegAlloc",
                        AnnotateWarpGroupRegAlloc);
}

} // namespace tl
} // namespace tvm
