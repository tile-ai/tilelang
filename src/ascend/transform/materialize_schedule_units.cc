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
 * \file materialize_schedule_units.cc
 * \brief Normalize task boundaries and materialize trivial schedule units.
 */

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ascend/op/builtin.h"
#include "ascend/transform/attr.h"
#include "ascend/transform/auto_schedule/kernel_rewriter.h"
#include "ascend/transform/auto_schedule/scheduled_tir.h"
#include "ascend/transform/auto_schedule/task_analysis.h"
#include "ascend/transform/auto_schedule/task_annotations.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/assume.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tirx::transform;
using namespace ascend;
using ffi::Array;
using ffi::GetRef;

namespace {

bool IsAllocTensorBind(const Stmt &stmt) {
  const auto *bind = stmt.as<BindObj>();
  if (bind == nullptr)
    return false;
  const auto *call = bind->value.as<CallObj>();
  return call != nullptr && call->op.same_as(tirx::alloc_tensor_op());
}

bool IsDeclTensorBind(const Stmt &stmt) {
  const auto *bind = stmt.as<BindObj>();
  if (bind == nullptr)
    return false;
  const auto *call = bind->value.as<CallObj>();
  return call != nullptr && call->op.same_as(tirx::decl_tensor_op());
}

void CollectDefinedVars(const Stmt &stmt,
                        std::unordered_set<const VarObj *> *defs) {
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt,
      [&](const VarObj *var,
          TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
        if (kind != kTVMFFIDefRegionKindNone) {
          defs->insert(var);
        }
        return ffi::WalkResult::Advance();
      });
}

bool CanHoistTensorBind(
    const Stmt &stmt,
    const std::unordered_set<const VarObj *> &non_hoisted_defs) {
  bool is_alloc = IsAllocTensorBind(stmt);
  bool is_decl = !is_alloc && IsDeclTensorBind(stmt);
  if (!is_alloc && !is_decl)
    return false;
  if (is_decl && HasTaskBufferAccess(stmt))
    return false;
  if (!non_hoisted_defs.empty()) {
    for (const Var &free_var : tvm::UndefinedVars(stmt)) {
      if (non_hoisted_defs.count(free_var.get()))
        return false;
    }
  }
  return true;
}

Stmt UnwrapSingleSeq(Stmt stmt) {
  while (const auto *seq = stmt.as<SeqStmtObj>()) {
    if (seq->size() != 1U)
      break;
    stmt = seq->seq[0];
  }
  return stmt;
}

SeqStmt FlattenSeq(const std::vector<Stmt> &statements) {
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

bool IsTaskMarkerRegion(const RegionStmtObj *op) {
  return op != nullptr && op->op.same_as(tl::region_op::code_block()) &&
         (op->attrs->dict.Get(tl::attr::kAscendTask).has_value() ||
          op->attrs->dict.Get(tl::attr::kAscendPerCoreTask).has_value() ||
          op->attrs->dict.Get(tl::attr::kAscendStage).has_value() ||
          op->attrs->dict.Get(tl::attr::kScheduleUnit).has_value());
}

bool IsTaskBoundary(const Stmt &stmt) {
  if (const auto *loop = stmt.as<ForObj>())
    return loop->kind != ForKind::kDefault && loop->kind != ForKind::kUnrolled;
  if (stmt.as<EvaluateObj>()) {
    return !tl::IsAssumeAlwaysStmt(stmt) && !tl::IsAssumeInEvaluateForm(stmt);
  }
  if (const auto *reg = stmt.as<RegionStmtObj>()) {
    return !IsScheduleGuardRegion(reg) && !IsTaskMarkerRegion(reg);
  }
  return stmt.as<TensorStoreObj>() || stmt.as<BindObj>() ||
         stmt.as<WhileObj>() || stmt.as<BreakObj>();
}

Stmt MakeWrappedTask(const Stmt &stmt) {
  TaskMetadata metadata;
  ffi::Map<ffi::String, ffi::Any> attrs;
  attrs.Set(tl::attr::kAscendTask,
            MergeTaskMetadata(metadata, IntImm::Int32(0)));
  return RegionStmt(tl::region_op::code_block(), {}, {},
                    DictAttrs(std::move(attrs)), SeqStmt(stmt), {}, stmt->loc);
}

class TaskNormalizer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static SeqStmt Rewrite(const SeqStmt &root_body) {
    auto normalizer = ffi::make_object<TaskNormalizer>();
    std::unordered_set<const VarObj *> non_hoisted_defs;
    ffi::Array<Stmt> out;
    out.reserve(root_body->seq.size());
    for (const Stmt &child : root_body->seq) {
      if (CanHoistTensorBind(child, non_hoisted_defs)) {
        out.push_back(child);
      } else {
        CollectDefinedVars(child, &non_hoisted_defs);
        out.push_back(normalizer->Mutate(child, ffi::InplaceMode::kDisallow)
                          .ValueOrUnchanged(child));
      }
    }
    return SeqStmt(std::move(out), root_body->loc);
  }

  TaskNormalizer() = default;

private:
  ffi::UnchangedOr<Stmt> WrapOrPassBoundary(const Stmt &stmt) const {
    if (task_marker_depth_ > 0 || !IsTaskBoundary(stmt)) {
      return ffi::Unchanged();
    }
    if (per_core_task_depth_ > 0 && stmt.as<BindObj>()) {
      ICHECK(!HasTaskBufferAccess(stmt))
          << "An unmarked scalar Bind inside T.PerCoreTask may not access "
             "buffers: synchronization with statements outside the "
             "PerCoreTask is emitted only at T.Task candidate sites, so an "
             "external buffer dependency could not be synchronized at this "
             "Bind. Dependency-free scalar Bind control is allowed. Move the "
             "buffer access into a supported same-pipe T.Task candidate. Bind="
          << stmt;
    }
    return MakeWrappedTask(stmt);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    if (op->op.same_as(tl::region_op::code_block())) {
      if (op->attrs->dict.Get(tl::attr::kAscendStage).has_value()) {
        ICHECK_EQ(task_marker_depth_, 0)
            << "T.Stage must wrap a complete scheduler task; it cannot appear "
               "inside T.Task";
        ICHECK_EQ(per_core_task_depth_, 0)
            << "T.Stage must wrap a complete scheduler task; it cannot appear "
               "inside T.PerCoreTask";
        return StmtExprMutator::Mutate_(op, mode);
      }
      if (op->attrs->dict.Get(tl::attr::kAscendTask).has_value()) {
        ++task_marker_depth_;
        auto res = StmtExprMutator::Mutate_(op, mode);
        --task_marker_depth_;
        RegionStmt normalized = std::move(res)
                                    .ValueOrUnchanged(GetRef<Stmt>(op))
                                    .as_or_throw<RegionStmt>();
        TaskMetadata metadata;
        ffi::Map<ffi::String, ffi::Any> attrs = normalized->attrs->dict;
        attrs.Set(tl::attr::kAscendTask,
                  MergeTaskMetadata(metadata,
                                    attrs.Get(tl::attr::kAscendTask).value()));
        return Stmt(RegionStmt(normalized->op, normalized->args,
                               normalized->body_params,
                               DictAttrs(std::move(attrs)), normalized->body,
                               normalized->result_vars, normalized->loc));
      }
      if (op->attrs->dict.Get(tl::attr::kAscendPerCoreTask).has_value()) {
        ICHECK_EQ(task_marker_depth_, 0)
            << "T.PerCoreTask cannot be nested inside T.Task. Place T.Task "
               "candidate regions inside T.PerCoreTask instead.";
        ++per_core_task_depth_;
        auto res = StmtExprMutator::Mutate_(op, mode);
        --per_core_task_depth_;
        RegionStmt normalized = std::move(res)
                                    .ValueOrUnchanged(GetRef<Stmt>(op))
                                    .as_or_throw<RegionStmt>();
        TaskMetadata metadata;
        ffi::Map<ffi::String, ffi::Any> attrs = normalized->attrs->dict;
        attrs.Set(
            tl::attr::kAscendPerCoreTask,
            MergeTaskMetadata(metadata,
                              attrs.Get(tl::attr::kAscendPerCoreTask).value()));
        return Stmt(RegionStmt(normalized->op, normalized->args,
                               normalized->body_params,
                               DictAttrs(std::move(attrs)), normalized->body,
                               normalized->result_vars, normalized->loc));
      }
    }
    if (IsScheduleGuardRegion(op)) {
      return StmtExprMutator::Mutate_(op, mode);
    }
    if (task_marker_depth_ > 0) {
      return ffi::Unchanged();
    }
    return WrapOrPassBoundary(GetRef<Stmt>(op));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    if (task_marker_depth_ == 0 && op->kind != ForKind::kDefault &&
        op->kind != ForKind::kUnrolled) {
      return WrapOrPassBoundary(GetRef<Stmt>(op));
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                                 ffi::InplaceMode mode) final {
    (void)mode;
    return WrapOrPassBoundary(GetRef<Stmt>(op));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode mode) final {
    (void)mode;
    return WrapOrPassBoundary(GetRef<Stmt>(op));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode mode) final {
    (void)mode;
    return WrapOrPassBoundary(GetRef<Stmt>(op));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const WhileObj *op,
                                 ffi::InplaceMode mode) final {
    (void)mode;
    return WrapOrPassBoundary(GetRef<Stmt>(op));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BreakObj *op,
                                 ffi::InplaceMode mode) final {
    (void)mode;
    return WrapOrPassBoundary(GetRef<Stmt>(op));
  }

  int task_marker_depth_{0};
  int per_core_task_depth_{0};
};

ScheduleUnitMetadata MakeInitialScheduleMetadata() {
  ScheduleUnitMetadata metadata;
  metadata.Set(kScheduleUnitStage, IntImm::Int64(kUnscheduledStage));
  return metadata;
}

Stmt MakeInitialScheduleUnit(Stmt body) {
  Location loc = body->loc;
  ffi::Map<ffi::String, ffi::Any> attrs;
  attrs.Set(attr::kScheduleUnit, MakeInitialScheduleMetadata());
  return RegionStmt(tl::region_op::code_block(), {}, {},
                    DictAttrs(std::move(attrs)), SeqStmt(std::move(body)), {},
                    loc);
}

Stmt MakeNoOpTask() {
  TaskMetadata metadata;
  Stmt body = Evaluate(IntImm::Int32(0));
  ffi::Map<ffi::String, ffi::Any> attrs;
  attrs.Set(tl::attr::kAscendTask,
            MergeTaskMetadata(metadata, IntImm::Int32(0)));
  return RegionStmt(tl::region_op::code_block(), {}, {},
                    DictAttrs(std::move(attrs)), SeqStmt(std::move(body)));
}

RegionStmt RequireScheduleUnit(const Stmt &stmt) {
  const auto *unit = stmt.as<RegionStmtObj>();
  ICHECK(unit != nullptr && IsScheduleUnit(unit))
      << "MaterializeScheduleUnits expected a schedule unit, got " << stmt;
  return GetRef<RegionStmt>(unit);
}

Stmt RebuildWithPrependedGuard(const RegionStmt &unit, Stmt guarded_body) {
  return RegionStmt(unit->op, unit->args, unit->body_params, unit->attrs,
                    SeqStmt(std::move(guarded_body)), unit->result_vars,
                    unit->loc);
}

Stmt AssignStage(const Stmt &stmt, int stage) {
  RegionStmt unit = RequireScheduleUnit(stmt);
  ICHECK_EQ(GetScheduleUnitStage(unit.get()), kUnscheduledStage)
      << "Nested T.Stage scopes are not supported";
  ScheduleUnitMetadata metadata = unit->attrs->dict.Get(attr::kScheduleUnit)
                                      .value()
                                      .cast<ScheduleUnitMetadata>();
  metadata.Set(kScheduleUnitStage, IntImm::Int64(stage));
  ffi::Map<ffi::String, ffi::Any> attrs = unit->attrs->dict;
  attrs.Set(attr::kScheduleUnit, std::move(metadata));
  return RegionStmt(unit->op, unit->args, unit->body_params,
                    DictAttrs(std::move(attrs)), unit->body, unit->result_vars,
                    unit->loc);
}

Stmt PrependConditionGuard(const Stmt &stmt, const PrimExpr &condition) {
  RegionStmt unit = RequireScheduleUnit(stmt);
  return RebuildWithPrependedGuard(unit,
                                   If(condition, unit->body, std::nullopt));
}

Stmt PrependRegionGuard(const Stmt &stmt, const RegionStmtObj *guard) {
  RegionStmt unit = RequireScheduleUnit(stmt);
  return RebuildWithPrependedGuard(
      unit, RegionStmt(guard->op, guard->args, guard->body_params, guard->attrs,
                       unit->body, guard->result_vars, guard->loc));
}

Stmt PrependAssumeGuard(const Stmt &stmt, const Stmt &assume_stmt) {
  RegionStmt unit = RequireScheduleUnit(stmt);
  Stmt fresh_assume = assume_stmt;
  if (const auto *eval = assume_stmt.as<EvaluateObj>()) {
    if (const auto *call = eval->value.as<CallObj>()) {
      if (call->op.same_as(tirx::assume_always_op()) && !call->args.empty()) {
        fresh_assume = tl::MakeAssumeAlwaysStmt(
            call->args[0].as_or_throw<PrimExpr>(),
            tl::AssumeRequiresRuntimeCheck(call), tl::GetAssumeMessage(call),
            assume_stmt->loc);
      } else {
        fresh_assume = Evaluate(eval->value, eval->loc);
      }
    } else {
      fresh_assume = Evaluate(eval->value, eval->loc);
    }
  }
  SeqStmt seq = FlattenSeq({std::move(fresh_assume), unit->body});
  return RegionStmt(unit->op, unit->args, unit->body_params, unit->attrs,
                    std::move(seq), unit->result_vars, unit->loc);
}

class PerCoreTaskControlValidator : public StmtExprVisitor {
public:
  explicit PerCoreTaskControlValidator(uint16_t pipe_mask)
      : expected_pipe_("PIPE_" + GetResourcePipeName(pipe_mask)) {}

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::ascend_cross_core_set_flag()) ||
        op->op.same_as(tl::ascend_cross_core_wait_flag())) {
      ICHECK_EQ(op->args.size(), 3);
      const auto *mode = op->args[0].as<IntImmObj>();
      ICHECK(mode) << "Cross-core synchronization mode must be a constant "
                      "integer, got "
                   << op->args[0];
      const auto *pipe = op->args[1].as<StringImmObj>();
      ICHECK(pipe) << "Inter-core synchronization pipe must be a constant "
                      "string, got "
                   << op->args[1];
      ICHECK_EQ(pipe->value, expected_pipe_)
          << "Inter-core synchronization inside T.PerCoreTask must use its "
             "inferred pipe "
          << expected_pipe_ << ", got " << pipe->value;
    }
    return StmtExprVisitor::Visit_(op);
  }

  std::string expected_pipe_;
};

class TaskMarkerControlValidator : public StmtExprVisitor {
public:
  explicit TaskMarkerControlValidator(bool allow_cross_core_sync)
      : allow_cross_core_sync_(allow_cross_core_sync) {}

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tl::region_op::code_block())) {
      ICHECK(!op->attrs->dict.Get(tl::attr::kAscendTask).has_value())
          << "Nested T.Task regions are not supported";
      ICHECK(!op->attrs->dict.Get(tl::attr::kAscendStage).has_value())
          << "T.Stage must wrap a complete scheduler task. Place T.Stage "
             "outside "
             "T.Task, T.SimtVF, T.SimdVF, SBlock, and parallel-loop task "
             "boundaries.";
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    ICHECK(allow_cross_core_sync_ ||
           (!op->op.same_as(tl::ascend_cross_core_set_flag()) &&
            !op->op.same_as(tl::ascend_cross_core_wait_flag())))
        << "Inter-core synchronization inside T.Task must be the task's only "
           "statement";
    return StmtExprVisitor::Visit_(op);
  }

  bool allow_cross_core_sync_;
};

bool IsStandaloneCrossCoreSync(const Stmt &stmt) {
  Stmt unwrapped = UnwrapSingleSeq(stmt);
  const auto *evaluate = unwrapped.as<EvaluateObj>();
  if (!evaluate)
    return false;
  const auto *call = evaluate->value.as<CallObj>();
  return call && (call->op.same_as(tl::ascend_cross_core_set_flag()) ||
                  call->op.same_as(tl::ascend_cross_core_wait_flag()));
}

struct ValidatedTask {
  uint16_t pipe_mask{0};
  bool has_buffer_access{false};
};

ValidatedTask ValidateTask(const RegionStmt &task) {
  ICHECK(task->op.same_as(tl::region_op::code_block()) &&
         task->attrs->dict.Get(tl::attr::kAscendTask).has_value());

  // Internal conditions stay within the candidate's synchronization boundary.
  // All branches still contribute to the task's resource constraints below.
  Stmt task_body = task->body;
  auto control_validator = ffi::make_object<TaskMarkerControlValidator>(
      IsStandaloneCrossCoreSync(task_body));
  control_validator->Visit(task_body);

  TaskResourceUsage resource_usage = AnalyzeTaskResourceUsage(task);
  uint16_t issue_pipe_mask = resource_usage.pipe_mask;
  if (AnalyzeSpecialRegisterWrites(task) != 0)
    issue_pipe_mask |= static_cast<uint16_t>(ResourcePipe::kScalar);
  ICHECK((issue_pipe_mask & (issue_pipe_mask - 1)) == 0)
      << "T.Task supports exactly one Ascend hardware pipe, but its body uses "
         "multiple pipes (mask="
      << issue_pipe_mask
      << "). Split the statements into separate T.Task regions. Body=" << task;
  uint16_t hbm_core_affinity = resource_usage.hbm_mask & kHbmCoreAffinityMask;
  ICHECK((hbm_core_affinity & (hbm_core_affinity - 1)) == 0)
      << "T.Task requires one Ascend core affinity, but its body uses both AIC "
         "and AIV HBM paths. Split GM-to-L1 and GM-to-UB operations into "
         "separate T.Task regions. Body="
      << task;
  return {resource_usage.pipe_mask, HasTaskBufferAccess(task)};
}

bool IsPerCoreTaskScalarControl(const RegionStmtObj *task) {
  ICHECK(task->op.same_as(tl::region_op::code_block()) &&
         task->attrs->dict.Get(tl::attr::kAscendTask).has_value());
  Stmt body = UnwrapSingleSeq(task->body);
  if (body.as<BindObj>())
    return true;
  const auto *evaluate = body.as<EvaluateObj>();
  if (!evaluate)
    return false;
  if (const auto *imm = evaluate->value.as<IntImmObj>()) {
    if (tl::IntImmVal(imm) == 0)
      return true;
  }
  const auto *call = evaluate->value.as<CallObj>();
  return call && (call->op.same_as(tl::ascend_cross_core_set_flag()) ||
                  call->op.same_as(tl::ascend_cross_core_wait_flag()));
}

class PerCoreTaskBodyValidator : public StmtExprVisitor {
public:
  static void Validate(const Stmt &body, uint16_t expected_pipe_mask) {
    auto validator =
        ffi::make_object<PerCoreTaskBodyValidator>(expected_pipe_mask);
    validator->Visit(body);
    ICHECK(validator->has_dependency_task_)
        << "T.PerCoreTask must contain at least one dependency-bearing task "
           "after task normalization";
  }

  explicit PerCoreTaskBodyValidator(uint16_t expected_pipe_mask)
      : expected_pipe_mask_(expected_pipe_mask) {}

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tl::region_op::code_block())) {
      if (op->attrs->dict.Get(tl::attr::kAscendTask).has_value()) {
        ValidatedTask task = ValidateTask(GetRef<RegionStmt>(op));
        if (!task.has_buffer_access) {
          ICHECK(IsPerCoreTaskScalarControl(op))
              << "T.PerCoreTask only permits scalar Bind/condition/loop "
                 "control "
                 "and inter-core synchronization in addition to operations on "
                 "its inferred pipe; got "
              << GetRef<Stmt>(op);
          return std::nullopt;
        }
        ICHECK_NE(task.pipe_mask, 0)
            << "Cannot infer an Ascend pipe for T.PerCoreTask candidate "
            << GetRef<Stmt>(op);
        ICHECK_EQ(task.pipe_mask & (task.pipe_mask - 1), 0)
            << "Each dependency-bearing statement in T.PerCoreTask must use "
               "exactly one hardware pipe, but statement mask="
            << task.pipe_mask << ", statement=" << GetRef<Stmt>(op);
        ICHECK_EQ(task.pipe_mask, expected_pipe_mask_)
            << "T.PerCoreTask candidate pipe does not match its inferred pipe. "
               "Inferred mask="
            << expected_pipe_mask_ << ", statement mask=" << task.pipe_mask
            << ", statement=" << GetRef<Stmt>(op);
        has_dependency_task_ = true;
        return std::nullopt;
      }
      ICHECK(!op->attrs->dict.Get(tl::attr::kAscendPerCoreTask).has_value())
          << "Nested T.PerCoreTask regions are not supported";
      ICHECK(!op->attrs->dict.Get(attr::kScheduleUnit).has_value())
          << "T.PerCoreTask contains an already-materialized schedule unit";
      FatalUnmarkedTask("MaterializeScheduleUnits", "block");
    }
    if (IsScheduleGuardRegion(op)) {
      return StmtExprVisitor::Visit_(op);
    }
    FatalUnmarkedTask("MaterializeScheduleUnits", "region");
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
    if (op->kind != ForKind::kDefault && op->kind != ForKind::kUnrolled)
      FatalUnmarkedTask("MaterializeScheduleUnits", "parallel loop");
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const EvaluateObj *op) final {
    Stmt stmt = GetRef<Stmt>(op);
    if (tl::IsAssumeAlwaysStmt(stmt) || tl::IsAssumeInEvaluateForm(stmt)) {
      return std::nullopt;
    }
    FatalUnmarkedTask("MaterializeScheduleUnits", "Evaluate");
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *) final {
    FatalUnmarkedTask("MaterializeScheduleUnits", "TensorStore");
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *) final {
    FatalUnmarkedTask("MaterializeScheduleUnits", "Bind");
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const WhileObj *) final {
    FatalUnmarkedTask("MaterializeScheduleUnits", "While");
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BreakObj *) final {
    FatalUnmarkedTask("MaterializeScheduleUnits", "Break");
  }

  uint16_t expected_pipe_mask_{0};
  bool has_dependency_task_{false};
};

void ValidatePerCoreTask(const RegionStmtObj *op) {
  ICHECK(op->op.same_as(tl::region_op::code_block()) &&
         op->attrs->dict.Get(tl::attr::kAscendPerCoreTask).has_value());
  TaskResourceUsage resource_usage = AnalyzeTaskResourceUsage(op->body);
  uint16_t pipe_mask = resource_usage.pipe_mask;
  ICHECK_NE(pipe_mask, 0) << "Cannot infer an Ascend pipe for T.PerCoreTask";
  ICHECK_EQ(pipe_mask & (pipe_mask - 1), 0)
      << "T.PerCoreTask requires exactly one inferred hardware pipe, but its "
         "mask is "
      << pipe_mask;
  PerCoreTaskBodyValidator::Validate(op->body, pipe_mask);
  auto control_validator =
      ffi::make_object<PerCoreTaskControlValidator>(pipe_mask);
  control_validator->Visit(op->body);
}

// Lower normalized Task TIR into the canonical scheduled-TIR grammar without
// making scheduling decisions. A child list without T.Stage uses stage -1
// throughout. If any child has a requested non-negative stage, unannotated
// siblings are normalized to stage 0 so AutoSchedule can identify manual mode
// from a uniform per-list invariant.
class ScheduleUnitMaterializer {
public:
  static SeqStmt Rewrite(const SeqStmt &root_body) {
    ScheduleUnitMaterializer materializer;
    std::unordered_set<const VarObj *> non_hoisted_defs;
    std::vector<Stmt> result;
    std::vector<Stmt> units;
    std::vector<Stmt> pending_assumes;
    for (const Stmt &child : root_body->seq) {
      if (CanHoistTensorBind(child, non_hoisted_defs)) {
        result.push_back(child);
        continue;
      }
      if (tl::IsAssumeAlwaysStmt(child)) {
        pending_assumes.push_back(child);
        continue;
      }
      if (auto eval_assume = tl::GetAssumeExprInEvaluateForm(child)) {
        pending_assumes.push_back(tl::MakeAssumeAlwaysStmt(
            eval_assume.value(), false, std::nullopt, child->loc));
        continue;
      }
      CollectDefinedVars(child, &non_hoisted_defs);
      std::vector<Stmt> child_units = materializer.MaterializeList(child);
      for (Stmt &unit : child_units) {
        for (auto it = pending_assumes.rbegin(); it != pending_assumes.rend();
             ++it) {
          unit = PrependAssumeGuard(unit, *it);
        }
        units.push_back(std::move(unit));
      }
    }
    materializer.EnsureNonEmpty(&units);
    materializer.NormalizeRequestedStages(&units);
    for (Stmt &unit : units) {
      result.push_back(std::move(unit));
    }
    return FlattenSeq(result);
  }

private:
  // Only kernel roots and loop bodies define child-list boundaries. Conditions
  // and attributes flatten into their enclosing list and are normalized there.
  std::vector<Stmt> MaterializeChildList(const Stmt &stmt) {
    std::vector<Stmt> units = MaterializeList(stmt);
    EnsureNonEmpty(&units);
    NormalizeRequestedStages(&units);
    return units;
  }

  std::vector<Stmt> MaterializeList(const Stmt &stmt) {
    if (!stmt.defined())
      return {};
    if (tl::IsAssumeAlwaysStmt(stmt) || tl::IsAssumeInEvaluateForm(stmt)) {
      return {};
    }
    if (const auto *sequence = stmt.as<SeqStmtObj>()) {
      std::vector<Stmt> result;
      std::vector<Stmt> pending_assumes;
      for (const Stmt &child : sequence->seq) {
        if (tl::IsAssumeAlwaysStmt(child)) {
          pending_assumes.push_back(child);
          continue;
        }
        if (auto eval_assume = tl::GetAssumeExprInEvaluateForm(child)) {
          pending_assumes.push_back(tl::MakeAssumeAlwaysStmt(
              eval_assume.value(), false, std::nullopt, child->loc));
          continue;
        }
        std::vector<Stmt> child_units = MaterializeList(child);
        for (Stmt &unit : child_units) {
          for (auto it = pending_assumes.rbegin(); it != pending_assumes.rend();
               ++it) {
            unit = PrependAssumeGuard(unit, *it);
          }
          result.push_back(std::move(unit));
        }
      }
      return result;
    }
    if (const auto *loop = stmt.as<ForObj>())
      return MaterializeLoop(loop);
    if (const auto *condition = stmt.as<IfObj>())
      return MaterializeCondition(condition);
    if (const auto *region = stmt.as<RegionStmtObj>())
      return MaterializeRegion(region);
    if (stmt.as<EvaluateObj>())
      FatalUnmarkedTask("MaterializeScheduleUnits", "Evaluate");
    if (stmt.as<TensorStoreObj>())
      FatalUnmarkedTask("MaterializeScheduleUnits", "TensorStore");
    if (stmt.as<BindObj>())
      FatalUnmarkedTask("MaterializeScheduleUnits", "Bind");
    if (stmt.as<WhileObj>())
      FatalUnmarkedTask("MaterializeScheduleUnits", "While");
    if (stmt.as<BreakObj>())
      FatalUnmarkedTask("MaterializeScheduleUnits", "Break");
    LOG(FATAL) << "MaterializeScheduleUnits found an unsupported statement: "
               << stmt;
    return {};
  }

  std::vector<Stmt> MaterializeLoop(const ForObj *op) {
    if (op->kind != ForKind::kDefault && op->kind != ForKind::kUnrolled)
      FatalUnmarkedTask("MaterializeScheduleUnits", "parallel loop");
    std::vector<Stmt> body = MaterializeChildList(op->body);
    For loop = GetRef<For>(op);
    loop.CopyOnWrite()->body = FlattenSeq(body);
    return {MakeInitialScheduleUnit(std::move(loop))};
  }

  std::vector<Stmt> MaterializeCondition(const IfObj *op) {
    std::vector<Stmt> result = MaterializeList(op->then_case);
    for (Stmt &unit : result)
      unit = PrependConditionGuard(unit, op->condition);
    if (!op->else_case.has_value())
      return result;

    std::vector<Stmt> else_units = MaterializeList(op->else_case.value());
    PrimExpr else_condition = prim::Not(op->condition);
    for (Stmt &unit : else_units)
      unit = PrependConditionGuard(unit, else_condition);
    result.insert(result.end(), else_units.begin(), else_units.end());
    return result;
  }

  std::vector<Stmt> MaterializeRegion(const RegionStmtObj *op) {
    if (op->op.same_as(tl::region_op::code_block())) {
      ICHECK(!op->attrs->dict.Get(attr::kScheduleUnit).has_value())
          << "MaterializeScheduleUnits cannot run on an already-materialized "
             "schedule";
      if (op->attrs->dict.Get(tl::attr::kAscendTask).has_value()) {
        ValidateTask(GetRef<RegionStmt>(op));
        return {MakeInitialScheduleUnit(GetRef<Stmt>(op))};
      }
      if (op->attrs->dict.Get(tl::attr::kAscendPerCoreTask).has_value()) {
        ValidatePerCoreTask(op);
        return {MakeInitialScheduleUnit(GetRef<Stmt>(op))};
      }
      if (op->attrs->dict.Get(tl::attr::kAscendStage).has_value()) {
        auto stage =
            tl::TryGetIntAnnotation(op->attrs->dict, tl::attr::kAscendStage);
        ICHECK(stage.has_value() && *stage >= 0 &&
               *stage <= std::numeric_limits<int>::max())
            << "T.Stage requires a non-negative constant integer";
        std::vector<Stmt> body = MaterializeList(op->body);
        EnsureNonEmpty(&body);
        for (Stmt &unit : body)
          unit = AssignStage(unit, static_cast<int>(*stage));
        return body;
      }
      FatalUnmarkedTask("MaterializeScheduleUnits", "block");
    }
    if (IsScheduleGuardRegion(op)) {
      std::vector<Stmt> body = MaterializeList(op->body);
      EnsureNonEmpty(&body);
      for (Stmt &unit : body)
        unit = PrependRegionGuard(unit, op);
      return body;
    }
    FatalUnmarkedTask("MaterializeScheduleUnits", "region");
  }

  void EnsureNonEmpty(std::vector<Stmt> *units) {
    ICHECK(units != nullptr);
    if (units->empty())
      units->push_back(MakeInitialScheduleUnit(MakeNoOpTask()));
  }

  void NormalizeRequestedStages(std::vector<Stmt> *units) {
    ICHECK(units != nullptr);
    bool manual_schedule =
        std::any_of(units->begin(), units->end(), [](const Stmt &unit) {
          return GetScheduleUnitStage(RequireScheduleUnit(unit).get()) !=
                 kUnscheduledStage;
        });
    if (!manual_schedule)
      return;
    for (Stmt &unit : *units) {
      if (GetScheduleUnitStage(RequireScheduleUnit(unit).get()) ==
          kUnscheduledStage) {
        unit = AssignStage(unit, 0);
      }
    }
  }
};

} // namespace

/*! \brief Normalize task boundaries and materialize unscheduled units. */
tvm::transform::Pass MaterializeScheduleUnits() {
  auto pass_func = [](tirx::Function func, const IRModule &,
                      const PassContext &) {
    return RewriteTilelangKernels(
        std::move(func), "MaterializeScheduleUnits",
        [](const TilelangKernelContext &context) {
          RegionStmt root = context.root;
          SeqStmt normalized = TaskNormalizer::Rewrite(root->body);
          root.CopyOnWrite()->body =
              ScheduleUnitMaterializer::Rewrite(normalized);
          return root;
        },
        /*require_kernel=*/false);
  };
  return CreateFunctionPass(pass_func, 0, "tl.MaterializeScheduleUnits");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.MaterializeScheduleUnits",
                        MaterializeScheduleUnits);
}

} // namespace tl
} // namespace tvm
