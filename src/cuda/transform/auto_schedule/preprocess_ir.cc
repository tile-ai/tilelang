/*!
 * \file preprocess_ir.cc
 * \brief Give every schedulable statement a stable "tl.ws_op_id" marker.
 */

#include "./preprocess_ir.h"

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <utility>

#include "cuda/op/builtin.h"
#include "cuda/transform/ws_analysis.h"
#include "op/builtin.h"
#include "op/copy.h"
#include "op/operator.h"
#include "op/utils.h"
#include "support/tirx_compat.h"
#include "transform/common/pipeline_utils.h"
#include "transform/common/warp_specialize.h"

namespace tvm {
namespace tl {
namespace cuda {

using namespace tirx;
using namespace ffi;

namespace {

std::string CallKind(const CallObj *call) {
  if (const auto *op = call->op.as<OpObj>()) {
    std::string name(op->name);
    std::replace(name.begin(), name.end(), '.', '_');
    return name;
  }
  return "op";
}

bool CheckCalls(const Stmt &body) {
  bool ok = true;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      body, [&](const StmtObj *stmt_node) -> ffi::Expected<ffi::WalkResult> {
        if (!ok) {
          return ffi::WalkResult::Interrupt();
        }
        Stmt s = GetRef<Stmt>(stmt_node);
        if (s.as<BreakObj>() != nullptr) {
          LOG(WARNING) << "AutoWarpSpecialization skipped: cannot schedule "
                          "loop exit 'break'";
          ok = false;
          return ffi::WalkResult::Interrupt();
        }
        if (s.as<ContinueObj>() != nullptr) {
          LOG(WARNING) << "AutoWarpSpecialization skipped: cannot schedule "
                          "loop exit 'continue'";
          ok = false;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  if (!ok) {
    return false;
  }

  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      body, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (!ok) {
          return ffi::WalkResult::Interrupt();
        }
        if (call->op.same_as(tl::loop_break())) {
          LOG(WARNING)
              << "AutoWarpSpecialization skipped: cannot schedule loop exit '"
              << call->op.as_or_throw<Op>()->name << "'";
          ok = false;
          return ffi::WalkResult::Interrupt();
        }
        if (IsBarrierOrTmaControlCall(call)) {
          LOG(WARNING)
              << "AutoWarpSpecialization skipped: cannot schedule hand-written "
                 "synchronization or TMA control ('"
              << call->op << "'): block-wide syncs cannot be duplicated "
              << "into roles, and hand-managed barrier protocols are "
              << "invisible to the schedule";
          ok = false;
          return ffi::WalkResult::Interrupt();
        }
        if (const auto *op = call->op.as<OpObj>()) {
          if (std::string(op->name).find("atomic") != std::string::npos) {
            LOG(WARNING)
                << "AutoWarpSpecialization skipped: cannot schedule atomic op '"
                << op->name << "'";
            ok = false;
            return ffi::WalkResult::Interrupt();
          }
        }
        return ffi::WalkResult::Advance();
      });
  return ok;
}

bool CheckHostsNoAsync(const Stmt &stmt, const Target &target) {
  bool ok = true;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (!ok) {
          return ffi::WalkResult::Interrupt();
        }
        TileOperator tile_op = ParseOperator(GetRef<Call>(call));
        if (!tile_op.defined()) {
          return ffi::WalkResult::Advance();
        }
        if (const auto *copy = tile_op.as<CopyNode>()) {
          if (ClassifyCopy(copy, target) == TileStmtKind::kTmaProducer) {
            LOG(WARNING) << "AutoWarpSpecialization skipped: an asynchronous "
                            "global->shared copy is nested inside a compound "
                            "statement; write it as its own statement so its "
                            "completion barrier can be wired";
            ok = false;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Advance();
        }
        if (auto gemm = GetGemmInfo(tile_op)) {
          if (IsTmemBuffer(gemm->accumulator) || gemm->wg_wait != 0) {
            LOG(WARNING)
                << "AutoWarpSpecialization skipped: an asynchronous gemm is "
                   "nested inside a compound statement; write it as "
                   "its own statement";
            ok = false;
            return ffi::WalkResult::Interrupt();
          }
        }
        return ffi::WalkResult::Advance();
      });
  return ok;
}

class OpIdNormalizer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit OpIdNormalizer(Target target) : target_(std::move(target)) {}

  static Optional<SeqStmt> Rewrite(SeqStmt body, const Target &target) {
    auto normalizer = ffi::make_object<OpIdNormalizer>(target);
    normalizer->CollectIds(body);
    SeqStmt result =
        normalizer->Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);
    if (!normalizer->ok_) {
      return std::nullopt;
    }
    return result;
  }

private:
  void CheckOpaqueOp(const Stmt &stmt) {
    ok_ = ok_ && CheckHostsNoAsync(stmt, target_);
  }

  void CollectIds(const Stmt &stmt) {
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        stmt, [&](const StmtObj *node) -> ffi::Expected<ffi::WalkResult> {
          Stmt s = GetRef<Stmt>(node);
          if (const auto *region = s.as<RegionStmtObj>()) {
            if (IsWSOpRegion(region)) {
              used_ids_.insert(GetWSOpId(region));
            }
          } else if (const auto *loop = s.as<ForObj>()) {
            if (auto value = loop->annotations.Get(kWSOpIdKey)) {
              used_ids_.insert(ExtractOpId(value.value()));
            }
          }
          return ffi::WalkResult::Advance();
        });
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        stmt, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
          auto annos = GetCallAnnotations(call);
          if (auto value = annos.Get(kWSOpIdKey)) {
            used_ids_.insert(ExtractOpId(value.value()));
          }
          return ffi::WalkResult::Advance();
        });
  }

  String FreshId(const std::string &kind) {
    while (true) {
      String id(kind + "_" + std::to_string(next_id_[kind]++));
      if (used_ids_.insert(id).second) {
        return id;
      }
    }
  }

  Stmt WrapWithId(const Stmt &stmt, const std::string &kind) {
    return RegionStmt(region_op::warp_specialize(), {}, {},
                      DictAttrs({{kWSOpIdKey, FreshId(kind)}}), SeqStmt(stmt),
                      {}, stmt->loc);
  }

  static bool IsTransparentRegion(const RegionStmtObj *op) {
    if (op->op.same_as(region_op::pipeline_exec_scope()) ||
        op->op.same_as(region_op::volatile_scope())) {
      return true;
    }
    if (op->attrs.defined() &&
        (op->attrs->dict.count(kWSPipelineDepthKey) ||
         op->attrs->dict.count(attr::kMinBlocksPerSM))) {
      return true;
    }
    return false;
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (IsWSOpRegion(op)) {
      if (auto wl_opt = MatchSingleWhile(op->body)) {
        While wl = wl_opt.value();
        SeqStmt new_body =
            this->Mutate(wl->body, inplace_mode).ValueOrUnchanged(wl->body);
        if (new_body.same_as(wl->body)) {
          return ffi::Unchanged();
        }
        While new_wl(wl->condition, std::move(new_body), wl->loc);
        return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                          SeqStmt(std::move(new_wl)), op->result_vars, op->loc);
      }
      Stmt stmt = GetRef<Stmt>(op);
      CheckOpaqueOp(stmt);
      return ffi::Unchanged();
    }
    if (IsTransparentRegion(op)) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    Stmt stmt = GetRef<Stmt>(op);
    CheckOpaqueOp(stmt);
    return WrapWithId(stmt, "block");
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    const auto *call = op->value.as<CallObj>();
    if (call == nullptr) {
      return WrapWithId(GetRef<Stmt>(op), "op");
    }
    Map<String, Any> annotations = GetCallAnnotations(call);
    if (annotations.count(kWSOpIdKey)) {
      return ffi::Unchanged();
    }
    annotations.Set(kWSOpIdKey, StringImm(FreshId(CallKind(call))));
    return Evaluate(Call(call->ty, call->op, call->args,
                         MakeCallAttrs(annotations), call->ty_args, call->loc),
                    op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const WhileObj *op,
                            InplaceMode inplace_mode) final {
    SeqStmt new_body =
        this->Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
    While loop(op->condition, std::move(new_body), op->loc);
    return WrapWithId(loop, "while");
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    std::string kind = "store";
    if (auto tv = op->dest.as<TensorVar>()) {
      kind = std::string(tv.value()->name);
    }
    return WrapWithId(GetRef<Stmt>(op), kind);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode inplace_mode) final {
    (void)inplace_mode;
    Stmt stmt = GetRef<Stmt>(op);
    // Flat TIRx tensor allocation declarations stay unwrapped at scope level.
    if (IsPipelineDeclarationStmt(stmt)) {
      return ffi::Unchanged();
    }
    return WrapWithId(stmt, std::string(op->var->name));
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    // Sequential loops (kDefault, kUnrolled) are scopes; parallel and
    // vectorized loops are single opaque ops.
    if (op->kind != ForKind::kDefault && op->kind != ForKind::kUnrolled) {
      CheckOpaqueOp(GetRef<For>(op));
      if (op->annotations.count(kWSOpIdKey)) {
        return ffi::Unchanged();
      }
      const char *kind = op->kind == ForKind::kParallel     ? "parallel"
                         : op->kind == ForKind::kVectorized ? "vectorize"
                                                            : "loop";
      Map<String, Any> ann = op->annotations;
      ann.Set(kWSOpIdKey, FreshId(kind));
      return For(op->var, op->begin, op->end, op->step, op->kind, op->body,
                 std::move(ann), op->loc);
    }
    Stmt mutated = StmtExprMutator::Mutate_(op, inplace_mode)
                       .ValueOrUnchanged(GetRef<Stmt>(op));
    For loop = mutated.as_or_throw<For>();
    if (!loop->annotations.count(kWSOpIdKey)) {
      Map<String, Any> ann = loop->annotations;
      ann.Set(kWSOpIdKey,
              FreshId(op->kind == ForKind::kUnrolled ? "unroll" : "loop"));
      return For(loop->var, loop->begin, loop->end, loop->step, loop->kind,
                 loop->body, std::move(ann), loop->loc);
    }
    return loop;
  }

  Target target_;
  bool ok_ = true;
  std::set<String> used_ids_;
  std::map<std::string, int> next_id_;
};

} // namespace

ffi::Optional<SeqStmt> PreprocessIR(SeqStmt body, const Target &target) {
  if (!CheckCalls(body)) {
    return std::nullopt;
  }
  return OpIdNormalizer::Rewrite(std::move(body), target);
}

} // namespace cuda
} // namespace tl
} // namespace tvm
