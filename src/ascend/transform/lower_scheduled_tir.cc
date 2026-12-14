/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file lower_scheduled_tir.cc
 * \brief Lower scheduled TIR into final Ascend core TIR.
 */

#include "./auto_schedule/kernel_rewriter.h"
#include "./auto_schedule/scheduled_tir.h"
#include "buffer_addresses.h"
#include "buffer_alias.h"

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ascend/transform/attr.h"
#include "op/builtin.h"
#include "op/utils.h"
#include "support/check.h"
#include "support/tirx_compat.h"
#include "transform/common/attr.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ascend;
using ffi::Array;
using ffi::GetRef;
using ffi::Map;
using ffi::ObjectPtrEqual;
using ffi::ObjectPtrHash;
using ffi::Optional;
using ffi::String;

namespace {

SeqStmt AsSeqStmt(Stmt stmt) {
  if (auto seq = stmt.as<SeqStmt>()) {
    return seq.value();
  }
  return SeqStmt({std::move(stmt)});
}

SeqStmt FlattenSeq(const Array<Stmt> &statements) {
  Array<Stmt> flat;
  flat.reserve(statements.size());
  for (const Stmt &stmt : statements) {
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const Stmt &sub : seq->seq) {
        flat.push_back(sub);
      }
    } else {
      flat.push_back(stmt);
    }
  }
  return SeqStmt(std::move(flat));
}

Stmt UnwrapSingleSeq(Stmt stmt) {
  while (const auto *seq = stmt.as<SeqStmtObj>()) {
    if (seq->size() != 1U)
      break;
    stmt = seq->seq[0];
  }
  return stmt;
}

bool StmtUsesVar(const Stmt &stmt, const Var &target) {
  class VarUseFinder : public StmtExprVisitor {
   public:
    explicit VarUseFinder(const Var &target_var) : target_(target_var) {}

    bool found{false};

    ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *op) final {
      if (op == target_.get()) {
        found = true;
        return ffi::VisitInterrupt{};
      }
      return std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
      tl::VisitCallAttrsWith(
          op->attrs,
          [this](const Expr &e) {
            if (!found) {
              Visit(e);
            }
          },
          [this](const Var &v) {
            if (!found && v.get() == target_.get()) {
              found = true;
            }
          });
      if (found) {
        return ffi::VisitInterrupt{};
      }
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
      tl::VisitAnnotationsMapWith(
          op->annotations,
          [this](const Expr &e) {
            if (!found) {
              Visit(e);
            }
          },
          [this](const Var &v) {
            if (!found && v.get() == target_.get()) {
              found = true;
            }
          });
      if (found) {
        return ffi::VisitInterrupt{};
      }
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
      if (op->attrs.defined()) {
        tl::VisitAnnotationsMapWith(
            op->attrs->dict,
            [this](const Expr &e) {
              if (!found) {
                Visit(e);
              }
            },
            [this](const Var &v) {
              if (!found && v.get() == target_.get()) {
                found = true;
              }
            });
      }
      if (found) {
        return ffi::VisitInterrupt{};
      }
      return StmtExprVisitor::Visit_(op);
    }

   private:
    Var target_;
  };
  auto finder = ffi::make_object<VarUseFinder>(target);
  finder->Visit(stmt);
  return finder->found;
}

class LetVarSubstituter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Apply(const Stmt &stmt, const Map<Var, Expr> &vmap) {
    if (vmap.empty())
      return stmt;
    auto sub = ffi::make_object<LetVarSubstituter>(vmap);
    return sub->Mutate(stmt, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

  static PrimExpr ApplyExpr(const PrimExpr &expr, const Map<Var, Expr> &vmap) {
    if (vmap.empty())
      return expr;
    auto sub = ffi::make_object<LetVarSubstituter>(vmap);
    return sub->Mutate(expr, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(expr);
  }

  explicit LetVarSubstituter(const Map<Var, Expr> &vmap) : vmap_(vmap) {}

private:
  Optional<Var> LookupAttrVar(const Var &v) const {
    if (auto rep = vmap_.Get(v)) {
      if (auto var_rep = rep.value().as<Var>()) {
        return var_rep;
      }
    }
    return std::nullopt;
  }

  Expr MutateAttrExpr(const Expr &e) {
    return Mutate(e, ffi::InplaceMode::kDisallow).ValueOrUnchanged(e);
  }

  ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                 ffi::InplaceMode mode) final {
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      return StmtExprMutator::Mutate_(op, mode);
    }
    auto it = vmap_.find(GetRef<Var>(op));
    if (it != vmap_.end()) {
      return (*it).second;
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode mode) final {
    return tl::MutateCallWithAttrs(
        StmtExprMutator::Mutate_(op, mode), op,
        [this](const Expr &e) { return MutateAttrExpr(e); },
        [this](const Var &v) { return LookupAttrVar(v); });
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    return tl::MutateForWithAnnotations(
        StmtExprMutator::Mutate_(op, mode), op,
        [this](const Expr &e) { return MutateAttrExpr(e); },
        [this](const Var &v) { return LookupAttrVar(v); });
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    RegionStmt reg = std::move(base)
                         .ValueOrUnchanged(GetRef<Stmt>(op))
                         .as_or_throw<RegionStmt>();
    if (!reg->attrs.defined()) {
      return base.IsUnchanged() ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                                : ffi::UnchangedOr<Stmt>(Stmt(std::move(reg)));
    }
    bool ann_changed = false;
    Map<String, ffi::Any> new_dict = tl::MutateAnnotationsMapWith(
        reg->attrs->dict,
        [this](const Expr &e) { return MutateAttrExpr(e); },
        [this](const Var &v) { return LookupAttrVar(v); }, &ann_changed);
    if (!ann_changed) {
      return base.IsUnchanged() ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                                : ffi::UnchangedOr<Stmt>(Stmt(std::move(reg)));
    }
    return Stmt(RegionStmt(reg->op, reg->args, reg->body_params,
                           DictAttrs(std::move(new_dict)), reg->body,
                           reg->result_vars, reg->loc));
  }

  const Map<Var, Expr> &vmap_;
};

Stmt SubstituteLetVars(Stmt stmt, const Map<Var, Expr> &vmap) {
  return LetVarSubstituter::Apply(std::move(stmt), vmap);
}

CoreMask GetUnitCoreMask(const RegionStmtObj *op) {
  return RequireScheduledCoreMask(op);
}

int GetMarkerStage(const RegionStmtObj *op) { return GetScheduleUnitStage(op); }

Stmt StripTaskMarker(const Stmt &stmt) {
  Stmt unwrapped = UnwrapSingleSeq(stmt);
  if (const auto *reg = unwrapped.as<RegionStmtObj>()) {
    if (reg->op.same_as(tl::region_op::code_block()) &&
        reg->attrs->dict.Get(attr::kAscendTask).has_value()) {
      return reg->body;
    }
  }
  return stmt;
}

Optional<Bind> FindTaskBind(const Stmt &task_body) {
  Stmt current = task_body;
  while (true) {
    if (const auto *seq = current.as<SeqStmtObj>()) {
      if (seq->size() == 1U) {
        current = seq->seq[0];
        continue;
      }
      if (seq->size() >= 2U &&
          (tl::IsAssumeAlwaysStmt(seq->seq[0]) ||
           tl::IsAssumeInEvaluateForm(seq->seq[0]))) {
        Array<Stmt> rest;
        rest.reserve(seq->size() - 1);
        for (size_t i = 1; i < seq->size(); ++i)
          rest.push_back(seq->seq[i]);
        current = rest.size() == 1U ? rest[0] : SeqStmt(std::move(rest), seq->loc);
        continue;
      }
    }
    if (const auto *bind = current.as<BindObj>())
      return GetRef<Bind>(bind);
    if (const auto *conditional = current.as<IfObj>()) {
      if (conditional->else_case.has_value())
        return std::nullopt;
      current = conditional->then_case;
      continue;
    }
    if (const auto *reg = current.as<RegionStmtObj>()) {
      if (IsScheduleGuardRegion(reg) ||
          (reg->op.same_as(tl::region_op::code_block()) &&
           (reg->attrs->dict.Get(attr::kAscendTask).has_value() ||
            reg->attrs->dict.Get(attr::kScheduleUnit).has_value()))) {
        current = reg->body;
        continue;
      }
    }
    return std::nullopt;
  }
}

Stmt ReplaceTaskBind(const Stmt &task_body, const Stmt &replacement) {
  if (const auto *seq = task_body.as<SeqStmtObj>()) {
    if (seq->size() == 1U) {
      return SeqStmt({ReplaceTaskBind(seq->seq[0], replacement)}, seq->loc);
    }
    if (seq->size() >= 2U &&
        (tl::IsAssumeAlwaysStmt(seq->seq[0]) ||
         tl::IsAssumeInEvaluateForm(seq->seq[0]))) {
      Array<Stmt> rest;
      rest.reserve(seq->size() - 1);
      for (size_t i = 1; i < seq->size(); ++i)
        rest.push_back(seq->seq[i]);
      Stmt tail = rest.size() == 1U ? rest[0] : SeqStmt(std::move(rest), seq->loc);
      Stmt replaced_tail = ReplaceTaskBind(tail, replacement);
      return FlattenSeq({seq->seq[0], std::move(replaced_tail)});
    }
  }
  if (task_body.as<BindObj>())
    return replacement;
  if (const auto *conditional = task_body.as<IfObj>()) {
    ICHECK(!conditional->else_case.has_value());
    return If(conditional->condition,
              AsSeqStmt(ReplaceTaskBind(conditional->then_case, replacement)),
              std::nullopt, conditional->loc);
  }
  const auto *reg = task_body.as<RegionStmtObj>();
  ICHECK(reg != nullptr)
      << "Expected a native guard chain around Bind, got " << task_body;
  return RegionStmt(reg->op, reg->args, reg->body_params, reg->attrs,
                    AsSeqStmt(ReplaceTaskBind(reg->body, replacement)),
                    reg->result_vars, reg->loc);
}

bool IsGuardedTaskBind(const RegionStmtObj *marker) {
  Stmt task_body = UnwrapSingleSeq(StripTaskMarker(marker->body));
  return FindTaskBind(task_body).has_value() &&
         task_body.as<BindObj>() == nullptr;
}

class CoreExtractor : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Optional<Stmt>
  Extract(const Stmt &stmt, CoreMask target_core,
          bool allow_shared_scalar_stream = false,
          Optional<Var> sid = std::nullopt,
          std::vector<std::pair<Var, Var>> *out_var_remaps = nullptr) {
    ICHECK(IsCoreLocalMask(target_core));
    auto extractor = ffi::make_object<CoreExtractor>(
        target_core, allow_shared_scalar_stream, std::move(sid),
        out_var_remaps);
    Stmt result = extractor->Mutate(stmt, ffi::InplaceMode::kDisallow)
                      .ValueOrUnchanged(stmt);
    if (!extractor->found_core_ || extractor->IsDropped(result))
      return std::nullopt;
    return result;
  }

  CoreExtractor(CoreMask target_core, bool allow_shared_scalar_stream,
                Optional<Var> sid,
                std::vector<std::pair<Var, Var>> *out_var_remaps)
      : target_core_(target_core),
        allow_shared_scalar_stream_(allow_shared_scalar_stream),
        sid_(std::move(sid)),
        out_var_remaps_(out_var_remaps) {}

private:
  CoreMask VectorMask(const Stmt &stmt) const {
    CoreMask result = kCoreUnassigned;
    ffi::StructuralWalk<ffi::WalkOrder::kPostOrder>(
        stmt,
        [&](const RegionStmtObj *reg) -> ffi::Expected<ffi::WalkResult> {
          if (IsScheduleUnit(reg)) {
            if (auto mask = GetScheduledCoreMask(reg)) {
              result |= *mask & kCoreVector;
            }
          }
          return ffi::WalkResult::Advance();
        });
    return result;
  }

  Stmt GuardSubcore(Stmt stmt, CoreMask mask) const {
    if (target_core_ == kCoreVector && IsVectorCore(mask)) {
      ICHECK(sid_.has_value()) << "An AIV-specific task requires a sid";
      PrimExpr sid_expr = sid_.value().as_or_throw<PrimExpr>();
      PrimType sid_ty = sid_expr.ty().as_or_throw<PrimType>();
      return If(sid_expr == tl::MakeConst(sid_ty, VectorSid(mask)),
                AsSeqStmt(std::move(stmt)));
    }
    return stmt;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                                 ffi::InplaceMode mode) final {
    Array<Stmt> statements;
    statements.reserve(op->seq.size());
    bool has_non_assume = false;
    for (const Stmt &stmt : op->seq) {
      Stmt rewritten = Mutate(stmt, mode).ValueOrUnchanged(stmt);
      if (!IsDropped(rewritten)) {
        if (!tl::IsAssumeAlwaysStmt(rewritten) &&
            !tl::IsAssumeInEvaluateForm(rewritten)) {
          has_non_assume = true;
        }
        statements.push_back(std::move(rewritten));
      }
    }
    if (statements.empty() || !has_non_assume) {
      return MakeDropped();
    }
    return Stmt(FlattenSeq(statements));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                                 ffi::InplaceMode mode) final {
    (void)mode;
    return SubstituteLetVars(GetRef<Stmt>(op), var_remap_);
  }

  // Track empty/dropped statements explicitly instead of null Stmt handles,
  // since Stmt in tvm-tirx is non-nullable.
  bool IsDropped(const Stmt &stmt) const {
    if (stmt.same_as(dropped_sentinel_))
      return true;
    if (const auto *seq = stmt.as<SeqStmtObj>())
      return seq->seq.empty();
    return false;
  }

  Stmt MakeDropped() const { return dropped_sentinel_; }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    Map<Var, Expr> outer_remap = var_remap_;
    PrimExpr begin = LetVarSubstituter::ApplyExpr(op->begin, var_remap_);
    PrimExpr end = LetVarSubstituter::ApplyExpr(op->end, var_remap_);
    PrimExpr step = LetVarSubstituter::ApplyExpr(op->step, var_remap_);
    PrimVar loop_var = op->var.CopyWithSuffix("");
    var_remap_.Set(op->var, loop_var);
    Stmt raw_body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
    bool body_dropped = IsDropped(raw_body);
    ffi::Map<ffi::String, ffi::Any> new_annos = op->annotations;
    if (!var_remap_.empty()) {
      auto sub = ffi::make_object<LetVarSubstituter>(var_remap_);
      bool ann_changed = false;
      new_annos = tl::MutateAnnotationsMapWith(
          op->annotations,
          [&sub](const Expr &e) {
            return sub->Mutate(e, ffi::InplaceMode::kDisallow)
                .ValueOrUnchanged(e);
          },
          [this](const Var &v) -> Optional<Var> {
            if (auto rep = var_remap_.Get(v)) {
              if (auto vr = rep.value().as<Var>())
                return vr;
            }
            return std::nullopt;
          },
          &ann_changed);
    }
    var_remap_ = std::move(outer_remap);
    if (body_dropped)
      return MakeDropped();
    Stmt loop = For(loop_var, begin, end, step, op->kind, AsSeqStmt(raw_body),
                    std::move(new_annos), op->loc);
    return target_core_ == kCoreVector
               ? GuardSubcore(std::move(loop), VectorMask(GetRef<Stmt>(op)))
               : loop;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const IfObj *op,
                                 ffi::InplaceMode mode) final {
    PrimExpr condition =
        LetVarSubstituter::ApplyExpr(op->condition, var_remap_);
    Stmt then_case = Mutate(op->then_case, mode).ValueOrUnchanged(op->then_case);
    bool then_dropped = IsDropped(then_case);
    Optional<SeqStmt> else_case;
    if (op->else_case.has_value()) {
      Stmt rewritten_else =
          Mutate(op->else_case.value(), mode)
              .ValueOrUnchanged(Stmt(op->else_case.value()));
      if (!IsDropped(rewritten_else)) {
        else_case = AsSeqStmt(std::move(rewritten_else));
      }
    }
    if (then_dropped) {
      if (!else_case.has_value())
        return MakeDropped();
      return Stmt(If(prim::Not(condition), else_case.value(), std::nullopt,
                     op->loc));
    }
    return Stmt(If(condition, AsSeqStmt(std::move(then_case)),
                   std::move(else_case), op->loc));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    if (IsScheduleUnit(op)) {
      if (GetScheduledCoreMask(op).has_value())
        return ExtractCoreOwnedUnit(op);
      Stmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
      if (IsDropped(body))
        return MakeDropped();
      return Stmt(RegionStmt(op->op, op->args, op->body_params, op->attrs,
                             AsSeqStmt(std::move(body)), op->result_vars,
                             op->loc));
    }
    Stmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
    if (IsDropped(body))
      return MakeDropped();
    return SubstituteLetVars(
        RegionStmt(op->op, op->args, op->body_params, op->attrs,
                   AsSeqStmt(std::move(body)), op->result_vars, op->loc),
        var_remap_);
  }

  Stmt ExtractCoreOwnedUnit(const RegionStmtObj *op) {
    CoreMask task_core_mask = GetUnitCoreMask(op);
    CoreMask selected = task_core_mask & target_core_;
    if (selected == kCoreUnassigned)
      return MakeDropped();
    // Scalars shared across core types follow their consumers. An all-scalar
    // kernel can establish a Vector stream when no consumer selects a core.
    found_core_ |=
        IsCoreLocalMask(task_core_mask) || allow_shared_scalar_stream_;

    Optional<Bind> orig_bind = FindTaskBind(op->body);
    Stmt body = SubstituteLetVars(op->body, var_remap_);
    Optional<Bind> bind = FindTaskBind(body);
    if (bind.has_value()) {
      Var orig_var =
          orig_bind.has_value() ? orig_bind.value()->var : bind.value()->var;
      Var current_var = bind.value()->var;
      if (!IsCoreLocalMask(task_core_mask)) {
        Var output_var = current_var.CopyWithSuffix("");
        body = ReplaceTaskBind(
            body, Bind(output_var, bind.value()->value, bind.value()->loc));
        var_remap_.Set(orig_var, output_var);
        if (out_var_remaps_ != nullptr) {
          out_var_remaps_->emplace_back(orig_var, output_var);
        }
      } else if (!current_var.same_as(orig_var)) {
        var_remap_.Set(orig_var, current_var);
        if (out_var_remaps_ != nullptr) {
          out_var_remaps_->emplace_back(orig_var, current_var);
        }
      }
    }
    body = GuardSubcore(std::move(body), selected);
    return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                      AsSeqStmt(std::move(body)), op->result_vars, op->loc);
  }

  CoreMask target_core_;
  bool allow_shared_scalar_stream_{false};
  bool found_core_{false};
  Optional<Var> sid_;
  Map<Var, Expr> var_remap_;
  std::vector<std::pair<Var, Var>> *out_var_remaps_{nullptr};
  Stmt dropped_sentinel_{Evaluate(IntImm::Int32(0))};
};

class ConditionalLetCollector : public StmtExprVisitor {
public:
  static Map<Var, TensorVar> Collect(const Stmt &stmt) {
    tl::RegisterTileLangMemoryScopes();
    auto collector = ffi::make_object<ConditionalLetCollector>();
    collector->Visit(stmt);
    return std::move(collector->buffers_);
  }

  ConditionalLetCollector() = default;

private:
  ffi::Optional<ffi::VisitInterrupt>
  Visit_(const RegionStmtObj *op) final {
    if (!IsScheduleUnit(op) || !GetScheduledCoreMask(op).has_value()) {
      return StmtExprVisitor::Visit_(op);
    }
    Optional<Bind> bind = FindTaskBind(op->body);
    if (!bind.has_value() || !IsGuardedTaskBind(op))
      return std::nullopt;
    auto prim_ty = bind.value()->var->ty.as<PrimType>();
    if (!prim_ty.has_value())
      return std::nullopt;
    Var var = bind.value()->var;
    if (!buffers_.count(var)) {
      TensorType tt({IntImm::Int32(1)}, prim_ty.value(),
                    runtime::MemoryScope("local.var"));
      buffers_.Set(var, TensorVar(var->name, std::move(tt), var->loc));
    }
    return std::nullopt;
  }

  Map<Var, TensorVar> buffers_;
};

int GetUnitStage(const Stmt &stmt) {
  Stmt current = stmt;
  while (true) {
    if (const auto *seq = current.as<SeqStmtObj>();
        seq != nullptr && seq->size() == 1U) {
      current = seq->seq[0];
      continue;
    }
    if (const auto *reg = current.as<RegionStmtObj>()) {
      if (IsScheduleUnit(reg))
        return GetMarkerStage(reg);
      current = reg->body;
      continue;
    }
    if (const auto *conditional = current.as<IfObj>()) {
      ICHECK(!conditional->else_case.has_value())
          << "A scheduled control guard may not contain an else branch";
      current = conditional->then_case;
      continue;
    }
    LOG(FATAL) << "Expected a `tl.schedule_unit` RegionStmt, got " << current;
    return 0;
  }
}

bool IsScheduledLetUnit(const Stmt &stmt) {
  Stmt unwrapped = UnwrapSingleSeq(stmt);
  const auto *reg = unwrapped.as<RegionStmtObj>();
  return reg != nullptr && IsScheduleUnit(reg) &&
         GetScheduledCoreMask(reg).has_value() &&
         FindTaskBind(reg->body).has_value();
}

Map<String, ffi::Any>
FilterSchedulingAnnotations(const Map<String, ffi::Any> &annotations) {
  Map<String, ffi::Any> result = annotations;
  result.erase("num_stages");
  result.erase(kMultiBufferEligible);
  result.erase("conflict_hint");
  return result;
}

class PipelineLowerer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Lower(const Stmt &stmt) {
    Map<Var, TensorVar> conditional_lets =
        ConditionalLetCollector::Collect(stmt);
    Map<Var, Expr> substitutions;
    for (const auto &[var, tv] : conditional_lets) {
      substitutions.Set(var, TensorLoad(tv, {IntImm::Int32(0)}));
    }
    Stmt rewritten = SubstituteLetVars(stmt, substitutions);
    auto lowerer =
        ffi::make_object<PipelineLowerer>(std::move(conditional_lets));
    return lowerer->Mutate(rewritten, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(rewritten);
  }

  explicit PipelineLowerer(Map<Var, TensorVar> conditional_lets)
      : conditional_lets_(std::move(conditional_lets)) {}

private:
  ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                                 ffi::InplaceMode mode) final {
    Array<Stmt> statements;
    statements.reserve(op->seq.size());
    for (const Stmt &stmt : op->seq) {
      Stmt lowered = Mutate(stmt, mode).ValueOrUnchanged(stmt);
      if (lowered.defined())
        statements.push_back(std::move(lowered));
    }
    if (statements.empty())
      return Stmt(Evaluate(IntImm::Int32(0)));
    return Stmt(FlattenSeq(statements));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    if (!IsScheduleUnit(op))
      return StmtExprMutator::Mutate_(op, mode);
    if (!GetScheduledCoreMask(op).has_value())
      return Stmt(Mutate(op->body, mode).ValueOrUnchanged(op->body));
    return LowerCoreOwnedUnit(op);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    Array<Stmt> children = op->body->seq;
    ICHECK(!children.empty()) << "Scheduled control may not have an empty body";
    int min_stage = std::numeric_limits<int>::max();
    int max_stage = std::numeric_limits<int>::min();
    for (const Stmt &child : children) {
      int stage = GetUnitStage(child);
      min_stage = std::min(min_stage, stage);
      max_stage = std::max(max_stage, stage);
    }

    PrimExpr loop_step = op->step;
    PrimType loop_ty = op->var->ty.as_or_throw<PrimType>();
    Array<Stmt> body;
    for (const Stmt &child : children) {
      int stage = GetUnitStage(child);
      bool is_let = IsScheduledLetUnit(child);
      Stmt lowered = Mutate(child, mode).ValueOrUnchanged(child);
      ICHECK(lowered.defined());
      if (min_stage == max_stage) {
        body.push_back(std::move(lowered));
        continue;
      }

      PrimExpr shift =
          loop_step * tl::MakeConst(loop_ty, static_cast<int>(stage) - min_stage);
      Map<Var, PrimExpr> substitution;
      substitution.Set(op->var, op->var - shift);
      if (is_let) {
        Map<Var, PrimExpr> clamped_substitution;
        clamped_substitution.Set(
            op->var,
            tvm::max(op->begin,
                     tvm::min(op->end - loop_step, op->var - shift)));
        body.push_back(tl::SubstituteStmtWithCallAttrs(std::move(lowered),
                                                       clamped_substitution));
        continue;
      }

      PrimExpr condition =
          prim::And(op->var < op->end, op->var >= op->begin);
      if (stage == min_stage)
        condition = op->var < op->end;
      if (stage == max_stage)
        condition = op->var >= op->begin;
      body.push_back(tl::SubstituteStmtWithCallAttrs(
          If(condition, AsSeqStmt(std::move(lowered)), std::nullopt),
          substitution));
    }

    PrimExpr new_end = op->end;
    if (min_stage != max_stage)
      new_end = new_end +
                loop_step * tl::MakeConst(loop_ty, max_stage - min_stage);
    return Stmt(For(op->var, op->begin, new_end, op->step, op->kind,
                    FlattenSeq(body),
                    FilterSchedulingAnnotations(op->annotations), op->loc));
  }

  Stmt LowerCoreOwnedUnit(const RegionStmtObj *op) {
    Optional<Bind> bind = FindTaskBind(op->body);
    if (!bind.has_value())
      return op->body;

    Var var = bind.value()->var;
    if (IsGuardedTaskBind(op) && var->ty.as<PrimTypeObj>() != nullptr) {
      auto tv = conditional_lets_.Get(var);
      ICHECK(tv.has_value())
          << "Missing local.var buffer for guarded scalar Bind " << var;
      Map<String, ffi::Any> annotations;
      annotations.Set(attr::kLocalVarInit, tl::MakeZero(tv.value().dtype()));
      Stmt allocation = tl::MakeAllocTensorStmt(tv.value(), std::move(annotations));
      Stmt store = ReplaceTaskBind(
          op->body, TensorStore(tv.value(), {IntImm::Int32(0)},
                                bind.value()->value.as_or_throw<PrimExpr>()));
      return FlattenSeq(Array<Stmt>{allocation, std::move(store)});
    }

    // Guarded handle bindings must remain unconditional so that their pointer
    // is in scope for later buffer uses. Unguarded bindings are already native.
    return Bind(var, bind.value()->value, bind.value()->loc);
  }

  Map<Var, TensorVar> conditional_lets_;
};

class TaskMarkerStripper : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Strip(const Stmt &stmt) {
    auto stripper = ffi::make_object<TaskMarkerStripper>();
    return stripper->Mutate(stmt, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    if (op->op.same_as(tl::region_op::code_block()) &&
        (op->attrs->dict.Get(attr::kAscendTask).has_value() ||
         op->attrs->dict.Get(attr::kAscendPerCoreTask).has_value())) {
      return Stmt(Mutate(op->body, mode).ValueOrUnchanged(op->body));
    }
    return StmtExprMutator::Mutate_(op, mode);
  }
};

Optional<Stmt>
LowerCore(const Stmt &scheduled_body, CoreMask target_core,
          bool allow_shared_scalar_stream = false,
          Optional<Var> sid = std::nullopt,
          std::vector<std::pair<Var, Var>> *out_var_remaps = nullptr) {
  Optional<Stmt> extracted =
      CoreExtractor::Extract(scheduled_body, target_core,
                             allow_shared_scalar_stream, sid, out_var_remaps);
  if (!extracted.has_value())
    return std::nullopt;
  Stmt lowered = PipelineLowerer::Lower(extracted.value());
  return TaskMarkerStripper::Strip(std::move(lowered));
}

// Recursively flatten all nested SeqStmt nodes in a single pass.
class SeqStmtFlattener : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Flatten(const Stmt &stmt) {
    auto flattener = ffi::make_object<SeqStmtFlattener>();
    return flattener->Mutate(stmt, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                                 ffi::InplaceMode mode) final {
    Array<Stmt> flattened;
    std::function<void(const Stmt &)> append_flat = [&](const Stmt &statement) {
      if (const auto *sequence = statement.as<SeqStmtObj>()) {
        for (const Stmt &inner : sequence->seq)
          append_flat(inner);
      } else {
        flattened.push_back(statement);
      }
    };
    for (const Stmt &statement : op->seq) {
      Stmt visited = Mutate(statement, mode).ValueOrUnchanged(statement);
      append_flat(visited);
    }
    return Stmt(SeqStmt(std::move(flattened), op->loc));
  }
};

Stmt ReNestAttrStmts(const Stmt &stmt) {
  return SeqStmtFlattener::Flatten(stmt);
}

class MixedKernelSidRelocator : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Relocate(
      const Stmt &stmt,
      std::vector<std::pair<Var, Var>> *out_var_remaps = nullptr) {
    auto relocator = ffi::make_object<MixedKernelSidRelocator>();
    Stmt result = relocator->Mutate(stmt, ffi::InplaceMode::kDisallow)
                      .ValueOrUnchanged(stmt);
    if (out_var_remaps != nullptr && !relocator->var_remaps_.empty()) {
      out_var_remaps->insert(out_var_remaps->end(),
                             relocator->var_remaps_.begin(),
                             relocator->var_remaps_.end());
    }
    return result;
  }

private:
  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    if (op->op.same_as(tirx::launch_thread_op()) && inside_vector_ == 0 &&
        !op->args.empty() && !op->body_params.empty()) {
      if (const auto *tag = op->args[0].as<StringImmObj>();
          tag != nullptr && tag->value == "cthread") {
        cthread_stack_.push_back(GetRef<RegionStmt>(op));
        cthread_relocated_.push_back(false);
        Stmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
        cthread_relocated_.pop_back();
        cthread_stack_.pop_back();
        return body;
      }
    }
    bool is_vector = false;
    if (op->op.same_as(tl::region_op::code_block()) && op->attrs.defined()) {
      if (auto name = op->attrs->dict.Get(tl::kBlockNameAttr)) {
        if (auto s = name.value().try_cast<ffi::String>()) {
          is_vector = (*s == "VECTOR");
        }
      }
    }
    size_t remap_mark = var_remaps_.size();
    if (is_vector)
      ++inside_vector_;
    auto base = StmtExprMutator::Mutate_(op, mode);
    if (is_vector)
      --inside_vector_;
    if (!is_vector || cthread_stack_.empty()) {
      if (var_remaps_.size() > remap_mark) {
        RegionStmt block = std::move(base)
                               .ValueOrUnchanged(GetRef<Stmt>(op))
                               .as_or_throw<RegionStmt>();
        if (block->attrs.defined() && !block->attrs->dict.empty()) {
          std::vector<std::pair<Var, Var>> scope_remaps(
              var_remaps_.begin() + static_cast<ptrdiff_t>(remap_mark),
              var_remaps_.end());
          Map<String, ffi::Any> updated_attrs = block->attrs->dict;
          if (tl::PropagateRenewedVarAnnotations(scope_remaps,
                                                 &updated_attrs)) {
            return Stmt(RegionStmt(block->op, block->args, block->body_params,
                                   DictAttrs(std::move(updated_attrs)),
                                   block->body, block->result_vars,
                                   block->loc));
          }
        }
        return block.same_as(GetRef<Stmt>(op))
                   ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                   : ffi::UnchangedOr<Stmt>(Stmt(std::move(block)));
      }
      return base;
    }

    RegionStmt block = std::move(base)
                           .ValueOrUnchanged(GetRef<Stmt>(op))
                           .as_or_throw<RegionStmt>();
    RegionStmt outer_cthread = cthread_stack_.back();
    bool already_relocated = cthread_relocated_.back();
    cthread_relocated_.back() = true;
    Stmt inner_cthread(RegionStmt(
        outer_cthread->op, outer_cthread->args, outer_cthread->body_params,
        outer_cthread->attrs, block->body, outer_cthread->result_vars,
        outer_cthread->loc));
    if (already_relocated) {
      inner_cthread = tl::RenewStmtDefs(std::move(inner_cthread), &var_remaps_);
    }
    return Stmt(RegionStmt(block->op, block->args, block->body_params,
                           block->attrs, AsSeqStmt(std::move(inner_cthread)),
                           block->result_vars, block->loc));
  }

  int inside_vector_{0};
  std::vector<RegionStmt> cthread_stack_;
  std::vector<bool> cthread_relocated_;
  std::vector<std::pair<Var, Var>> var_remaps_;
};

Stmt CloneFreshStmts(const Stmt &stmt) {
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    Array<Stmt> cloned;
    cloned.reserve(seq->seq.size());
    for (const Stmt &sub : seq->seq) {
      cloned.push_back(CloneFreshStmts(sub));
    }
    return SeqStmt(std::move(cloned), seq->loc);
  }
  if (const auto *reg = stmt.as<RegionStmtObj>()) {
    SeqStmt body = CloneFreshStmts(reg->body).as_or_throw<SeqStmt>();
    return RegionStmt(reg->op, reg->args, reg->body_params, reg->attrs,
                      std::move(body), reg->result_vars, reg->loc);
  }
  if (const auto *loop = stmt.as<ForObj>()) {
    SeqStmt body = CloneFreshStmts(loop->body).as_or_throw<SeqStmt>();
    return For(loop->var, loop->begin, loop->end, loop->step, loop->kind,
               std::move(body), loop->annotations, loop->loc);
  }
  if (const auto *cond = stmt.as<IfObj>()) {
    SeqStmt then_case =
        CloneFreshStmts(cond->then_case).as_or_throw<SeqStmt>();
    Optional<SeqStmt> else_case;
    if (cond->else_case.has_value()) {
      else_case =
          CloneFreshStmts(cond->else_case.value()).as_or_throw<SeqStmt>();
    }
    return If(cond->condition, std::move(then_case), std::move(else_case),
              cond->loc);
  }
  if (const auto *loop = stmt.as<WhileObj>()) {
    SeqStmt body = CloneFreshStmts(loop->body).as_or_throw<SeqStmt>();
    return While(loop->condition, std::move(body), loop->loc);
  }
  if (const auto *bind = stmt.as<BindObj>()) {
    return Bind(bind->var, bind->value, bind->loc);
  }
  if (const auto *eval = stmt.as<EvaluateObj>()) {
    return Evaluate(eval->value, eval->loc);
  }
  if (const auto *store = stmt.as<TensorStoreObj>()) {
    return TensorStore(store->dest, store->indices, store->value, store->loc);
  }
  if (const auto *assert_stmt = stmt.as<AssertStmtObj>()) {
    return AssertStmt(assert_stmt->condition, assert_stmt->error_kind,
                      assert_stmt->message_parts, assert_stmt->loc);
  }
  if (const auto *ret = stmt.as<ReturnObj>()) {
    return Return(ret->value, ret->loc);
  }
  if (stmt.as<BreakObj>() != nullptr) {
    return Break(stmt->loc);
  }
  if (stmt.as<ContinueObj>() != nullptr) {
    return Continue(stmt->loc);
  }
  LOG(FATAL) << "Unsupported Stmt node in CloneFreshStmts: "
             << stmt->GetTypeKey();
  return stmt;
}

Stmt MakeCodeBlock(const char *name, Map<String, ffi::Any> annotations,
                   Stmt body) {
  annotations.Set(tl::kBlockNameAttr, String(name));
  return RegionStmt(tl::region_op::code_block(), {}, {},
                    DictAttrs(std::move(annotations)), AsSeqStmt(std::move(body)),
                    {});
}

Stmt LowerScheduledKernel(
    const Stmt &scheduled_body, Optional<Var> external_sid, int vector_count,
    std::vector<std::pair<Var, Var>> *out_var_remaps = nullptr) {
  CoreMask vector_mask = VectorCoreMask(vector_count);
  Var sid = external_sid.has_value()
                ? external_sid.value()
                : Var(PrimVar("sid", PrimType::Int(32)));
  Optional<Stmt> vector_body =
      LowerCore(scheduled_body, vector_mask, false, sid, out_var_remaps);
  Optional<Stmt> cube_body =
      LowerCore(scheduled_body, kCoreCube, false, std::nullopt, out_var_remaps);
  bool allow_shared_scalar_stream = false;
  if (!vector_body.has_value() && !cube_body.has_value()) {
    allow_shared_scalar_stream = true;
    vector_body = LowerCore(scheduled_body, vector_mask,
                            /*allow_shared_scalar_stream=*/true, sid,
                            out_var_remaps);
  }
  bool needs_sid = vector_body.has_value() &&
                   StmtUsesVar(vector_body.value(), sid);
  if (needs_sid && vector_count == 2) {
    // Select the subcore once, before entering its pipeline. Interleaving
    // guarded AIV tasks would otherwise test sid throughout the issue stream.
    // Extract each stream independently to retain its own scalar bindings and
    // loop variables, then specialize the remaining shared sid expressions.
    PrimExpr sid_expr = sid.as_or_throw<PrimExpr>();
    PrimType sid_ty = sid_expr.ty().as_or_throw<PrimType>();
    auto project = [&](CoreMask core) -> Optional<Stmt> {
      Optional<Stmt> body = LowerCore(scheduled_body, core,
                                      allow_shared_scalar_stream, sid,
                                      out_var_remaps);
      if (body.has_value()) {
        return tl::SubstituteStmtWithCallAttrs(
            body.value(), {{sid, tl::MakeConst(sid_ty, VectorSid(core))}});
      }
      return std::nullopt;
    };
    Optional<Stmt> aiv0 = project(kCoreVector0);
    Optional<Stmt> aiv1 = project(kCoreVector1);
    ICHECK(aiv0.has_value() || aiv1.has_value());
    if (aiv0.has_value()) {
      Optional<SeqStmt> else_seq;
      if (aiv1.has_value()) {
        else_seq = AsSeqStmt(CloneFreshStmts(aiv1.value()));
      }
      vector_body = If(sid_expr == tl::MakeZero(sid_ty),
                       AsSeqStmt(aiv0.value()), std::move(else_seq));
    } else {
      vector_body = If(sid_expr == tl::MakeOne(sid_ty),
                       AsSeqStmt(aiv1.value()), std::nullopt);
    }
    // Shared tasks can contain nested Bind/For/alloc_tensor definitions too.
    vector_body = tl::RenewStmtDefs(vector_body.value(), out_var_remaps);
  }
  if (vector_body.has_value() && !external_sid.has_value() &&
      (cube_body.has_value() || needs_sid)) {
    vector_body = RegionStmt(
        tirx::launch_thread_op(),
        {StringImm("cthread"), IntImm::Int32(vector_count)}, {sid},
        DictAttrs(), AsSeqStmt(vector_body.value()), {});
  }
  if (vector_body.has_value() && cube_body.has_value()) {
    // Renew local defs and clone all Stmt nodes on the Cube stream so CUBE
    // and VECTOR never share local Var defs or identical StmtObj* pointers
    // (including leaf Evaluate/TensorStore/If nodes referencing only free Vars).
    cube_body =
        CloneFreshStmts(tl::RenewStmtDefs(cube_body.value(), out_var_remaps));
    Array<Stmt> blocks;
    blocks.push_back(MakeCodeBlock("CUBE", {}, cube_body.value()));
    Map<String, ffi::Any> vector_annotations;
    vector_annotations.Set("vector_count", IntImm::Int32(vector_count));
    blocks.push_back(MakeCodeBlock("VECTOR", std::move(vector_annotations),
                                   vector_body.value()));
    return SeqStmt(blocks);
  }
  if (vector_body.has_value()) {
    Map<String, ffi::Any> annotations;
    if (external_sid.has_value() || needs_sid)
      annotations.Set("vector_count", IntImm::Int32(vector_count));
    return MakeCodeBlock("VECTOR", std::move(annotations), vector_body.value());
  }
  if (cube_body.has_value()) {
    return MakeCodeBlock("CUBE", {}, cube_body.value());
  }
  return Evaluate(IntImm::Int32(0));
}

} // namespace

tvm::transform::Pass LowerScheduledTIR() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function func, const IRModule &,
                      const tvm::transform::PassContext &) -> tirx::Function {
    std::vector<std::pair<Var, Var>> all_func_remaps;
    func = RewriteTilelangKernels(
        std::move(func), "LowerScheduledTIR",
        [&all_func_remaps](const TilelangKernelContext &context) {
          RegionStmt root = context.root;
          ScheduledTIR scheduled_tir =
              DecodeScheduledTIR(root, context.outer_ctx);
          int vector_count =
              scheduled_tir.metadata.num_aiv_subcores.value_or(2);
          Optional<BufferAliasMap> aliases;
          if (auto value = root->attrs->dict.Get(kBufferAliasMap)) {
            aliases = value.value().cast<BufferAliasMap>();
            ValidateBufferAliasMap(aliases.value());
          }
          Array<Stmt> alloc_stmts;
          Array<Stmt> scheduled_stmts;
          for (const Stmt &s : root->body->seq) {
            const auto *bind = s.as<BindObj>();
            const auto *call = bind ? bind->value.as<CallObj>() : nullptr;
            if (call != nullptr && (call->op.same_as(tirx::alloc_tensor_op()) ||
                                    call->op.same_as(tirx::decl_tensor_op()))) {
              alloc_stmts.push_back(s);
            } else {
              scheduled_stmts.push_back(s);
            }
          }
          Stmt scheduled_body = SeqStmt(std::move(scheduled_stmts));
          std::vector<std::pair<Var, Var>> kernel_remaps;
          Stmt body = LowerScheduledKernel(scheduled_body, context.outer_sid,
                                           vector_count, &kernel_remaps);
          Map<String, ffi::Any> root_attrs = root->attrs->dict;
          tl::PropagateRenewedVarAnnotations(kernel_remaps, &root_attrs);
          all_func_remaps.insert(all_func_remaps.end(), kernel_remaps.begin(),
                                 kernel_remaps.end());
          Map<String, ffi::Any> scope_attrs;
          if (aliases.has_value()) {
            root_attrs.erase(kBufferAliasMap);
            scope_attrs.Set(kBufferAliasMap, aliases.value());
          }
          if (auto aiv_storages = root_attrs.Get(kAivStorageMap)) {
            scope_attrs.Set(kAivStorageMap, aiv_storages.value());
            root_attrs.erase(kAivStorageMap);
          }
          if (auto addresses = root_attrs.Get(kBufferAddresses)) {
            scope_attrs.Set(kBufferAddresses,
                            ParseBufferAddresses(addresses.value()));
            root_attrs.erase(kBufferAddresses);
          }
          root_attrs.erase(kSplitSubcores);
          if (!scope_attrs.empty()) {
            body = RegionStmt(tl::region_op::code_block(), {}, {},
                              DictAttrs(std::move(scope_attrs)),
                              AsSeqStmt(std::move(body)), {});
          }
          Array<Stmt> final_seq = std::move(alloc_stmts);
          final_seq.push_back(std::move(body));
          RegionStmtObj *writer = root.CopyOnWrite();
          writer->attrs = DictAttrs(std::move(root_attrs));
          writer->body = FlattenSeq(final_seq);
          return root;
        });
    Stmt body = ReNestAttrStmts(func->body);
    Stmt relocated = MixedKernelSidRelocator::Relocate(body, &all_func_remaps);
    func.CopyOnWrite()->body = AsSeqStmt(std::move(relocated));
    if (!all_func_remaps.empty() && func->attrs.defined() &&
        !func->attrs->dict.empty()) {
      Map<String, ffi::Any> func_attrs = func->attrs->dict;
      if (tl::PropagateRenewedVarAnnotations(all_func_remaps, &func_attrs)) {
        func.CopyOnWrite()->attrs = DictAttrs(std::move(func_attrs));
      }
    }
    return func;
  };
  return CreateFunctionPass(pass_func, 0, "tl.LowerScheduledTIR");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.LowerScheduledTIR", LowerScheduledTIR);
}

} // namespace tl
} // namespace tvm

