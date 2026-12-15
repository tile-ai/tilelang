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

#include "./scheduled_tir.h"

#include <tvm/ffi/container/array.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>

#include <utility>

#include "./task_analysis.h"
#include "./task_annotations.h"
#include "ascend/transform/attr.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"
#include "transform/common/assume.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;
using ffi::GetRef;

namespace {

bool IsTensorAllocBind(const Stmt &stmt) {
  const auto *bind = stmt.as<BindObj>();
  if (bind == nullptr)
    return false;
  const auto *call = bind->value.as<CallObj>();
  return call != nullptr && (call->op.same_as(tirx::alloc_tensor_op()) ||
                             call->op.same_as(tirx::decl_tensor_op()));
}

Stmt UnwrapSingleSeq(Stmt stmt) {
  while (const auto *seq = stmt.as<SeqStmtObj>()) {
    if (seq->size() != 1U)
      break;
    stmt = seq->seq[0];
  }
  return stmt;
}

Stmt TailAfterFirst(const SeqStmtObj *seq) {
  ICHECK_GE(seq->size(), 2U);
  if (seq->size() == 2U)
    return seq->seq[1];
  ffi::Array<Stmt> rest;
  rest.reserve(seq->size() - 1);
  for (size_t i = 1; i < seq->size(); ++i)
    rest.push_back(seq->seq[i]);
  return SeqStmt(std::move(rest), seq->loc);
}

bool IsSemanticTaskMarker(const RegionStmtObj *op) {
  return op != nullptr && op->op.same_as(tl::region_op::code_block()) &&
         (op->attrs->dict.Get(attr::kAscendTask).has_value() ||
          op->attrs->dict.Get(attr::kAscendPerCoreTask).has_value());
}

RegionStmt RequireSemanticTaskMarker(const Stmt &stmt, const char *context) {
  Stmt unwrapped = UnwrapSingleSeq(stmt);
  const auto *task = unwrapped.as<RegionStmtObj>();
  ICHECK(task != nullptr && IsSemanticTaskMarker(task))
      << context
      << " expected exactly one outer T.Task/T.PerCoreTask marker, got "
      << stmt;
  return GetRef<RegionStmt>(task);
}

Stmt AnnotateSemanticTaskCoreMask(const RegionStmt &task, CoreMask core_mask) {
  TaskMetadata metadata;
  metadata.core_mask = core_mask;
  ffi::String key = task->attrs->dict.Get(attr::kAscendTask).has_value()
                        ? attr::kAscendTask
                        : attr::kAscendPerCoreTask;
  ffi::Map<ffi::String, ffi::Any> attrs = task->attrs->dict;
  attrs.Set(key, MergeTaskMetadata(metadata, GetTaskMarkerPayload(task.get())));
  return RegionStmt(task->op, task->args, task->body_params,
                    DictAttrs(std::move(attrs)), task->body, task->result_vars,
                    task->loc);
}

Stmt StripScheduledGuards(Stmt body) {
  while (true) {
    if (const auto *seq = body.as<SeqStmtObj>()) {
      if (seq->size() == 1U) {
        body = seq->seq[0];
        continue;
      }
      if (seq->size() >= 2U &&
          tl::GetAssumeAlwaysExpr(seq->seq[0]).has_value()) {
        body = TailAfterFirst(seq);
        continue;
      }
      break;
    }
    if (const auto *condition = body.as<IfObj>()) {
      ICHECK(!condition->else_case.has_value())
          << "Scheduled condition guard must not have an else branch";
      body = condition->then_case;
      continue;
    }
    if (const auto *region = body.as<RegionStmtObj>()) {
      if (!IsScheduleGuardRegion(region))
        break;
      body = region->body;
      continue;
    }
    break;
  }
  return body;
}

ScheduleUnitMetadata MakeScheduleUnitMetadata(const IRStructure *node) {
  ScheduleUnitMetadata metadata;
  metadata.Set(kScheduleUnitStage, IntImm::Int64(node->GetStage()));
  return metadata;
}

class ScheduledTIREncoder {
public:
  Stmt Encode(const std::vector<std::shared_ptr<IRStructure>> &root) {
    return EncodeList(root);
  }

private:
  Stmt EncodeList(const std::vector<std::shared_ptr<IRStructure>> &nodes) {
    ffi::Array<Stmt> statements;
    statements.reserve(nodes.size());
    for (const auto &node : nodes) {
      Stmt encoded = EncodeNode(node.get());
      if (const auto *seq = encoded.as<SeqStmtObj>()) {
        for (const Stmt &sub : seq->seq)
          statements.push_back(sub);
      } else {
        statements.push_back(std::move(encoded));
      }
    }
    if (statements.size() == 1)
      return statements[0];
    return SeqStmt(std::move(statements));
  }

  Stmt EncodeScheduleUnit(const IRStructure *node, Stmt body, Location loc) {
    body = WrapScheduledGuards(std::move(body), node->GetGuards());
    ffi::Map<ffi::String, ffi::Any> attrs;
    attrs.Set(attr::kScheduleUnit, MakeScheduleUnitMetadata(node));
    return RegionStmt(tl::region_op::code_block(), {}, {},
                      DictAttrs(std::move(attrs)), SeqStmt(std::move(body)), {},
                      std::move(loc));
  }

  Stmt EncodeNode(const IRStructure *node) {
    ICHECK(node != nullptr);
    if (node->IsTask())
      return EncodeTask(static_cast<const TaskNode *>(node));

    const auto *control = static_cast<const ControlNode *>(node);
    For loop = control->control;
    loop.CopyOnWrite()->body = SeqStmt(EncodeList(control->children));
    return EncodeControl(control, std::move(loop));
  }

  Stmt EncodeTask(const TaskNode *task) {
    Stmt body = task->stmt;
    RegionStmt semantic_task =
        RequireSemanticTaskMarker(body, "EncodeScheduledTIR TaskNode");
    if (task->GetCoreMask() != kCoreUnassigned) {
      body = AnnotateSemanticTaskCoreMask(semantic_task, task->GetCoreMask());
    }
    return EncodeScheduleUnit(task, std::move(body), task->stmt->loc);
  }

  Stmt EncodeControl(const ControlNode *control, For loop) {
    return EncodeScheduleUnit(control, std::move(loop), control->control->loc);
  }
};

std::shared_ptr<TaskNode> MakePlainTaskNode() {
  return std::make_shared<TaskNode>();
}

std::shared_ptr<ControlNode> MakePlainControlNode() {
  auto control = std::make_shared<ControlNode>();
  control->task = MakePlainTaskNode();
  return control;
}

class ScheduledTIRDecoder : public TaskAwareConstrVisitor {
public:
  using TaskAwareConstrVisitor::Visit;
  using TaskAwareConstrVisitor::Visit_;

  ScheduledTIRDecoder(const ConstrSet &outer_ctx,
                      ScheduledExtraInfoFactory make_extra_info,
                      LayoutMap layouts,
                      std::shared_ptr<const TensorStorageRootMap> storage_roots)
      : make_extra_info_(make_extra_info), layouts_(std::move(layouts)),
        storage_roots_(std::move(storage_roots)) {
    constr_stack_ = outer_ctx.constrs_;
  }

  std::vector<std::shared_ptr<IRStructure>>
  DecodeRoot(const SeqStmt &root_body, std::vector<Bind> *tensor_allocs) {
    ffi::Array<Stmt> scheduled_stmts;
    for (const Stmt &stmt : root_body->seq) {
      if (IsTensorAllocBind(stmt)) {
        tensor_allocs->push_back(stmt.as_or_throw<Bind>());
      } else {
        scheduled_stmts.push_back(stmt);
      }
    }
    return DecodeList(SeqStmt(std::move(scheduled_stmts)), nullptr);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    ICHECK(IsScheduleUnit(op))
        << "DecodeScheduledTIR expected a `tl.schedule_unit` RegionStmt, got "
        << op->op << ". Run tl.transform.MaterializeScheduleUnits before "
        << "AutoSchedule.";
    GuardList guards;
    result_.push_back(DecodeGuardedNode(op, op->body, &guards));
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *) final {
    LOG(FATAL) << "DecodeScheduledTIR found an unmarked serial loop in "
                  "scheduled TIR";
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const EvaluateObj *) final {
    LOG(FATAL)
        << "DecodeScheduledTIR found an unmarked Evaluate in scheduled TIR";
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *) final {
    LOG(FATAL) << "DecodeScheduledTIR found an unmarked TensorStore in "
                  "scheduled TIR";
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *) final {
    LOG(FATAL) << "DecodeScheduledTIR found an unmarked Bind in scheduled TIR";
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const WhileObj *) final {
    LOG(FATAL) << "DecodeScheduledTIR found an unmarked While in scheduled TIR";
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BreakObj *) final {
    LOG(FATAL) << "DecodeScheduledTIR found an unmarked Break in scheduled TIR";
    return std::nullopt;
  }

private:
  std::vector<std::shared_ptr<IRStructure>> DecodeList(const Stmt &stmt,
                                                       IRStructure *parent) {
    std::vector<std::shared_ptr<IRStructure>> saved;
    saved.swap(result_);
    Visit(stmt);
    std::vector<std::shared_ptr<IRStructure>> decoded;
    decoded.swap(result_);
    result_.swap(saved);
    for (size_t i = 0; i < decoded.size(); ++i) {
      decoded[i]->SetIndex(i);
      decoded[i]->SetParent(parent);
    }
    return decoded;
  }

  std::shared_ptr<IRStructure> DecodeGuardedNode(const RegionStmtObj *marker,
                                                 const Stmt &body,
                                                 GuardList *guards) {
    if (const auto *seq = body.as<SeqStmtObj>()) {
      if (seq->size() == 1U) {
        return DecodeGuardedNode(marker, seq->seq[0], guards);
      }
      if (seq->size() >= 2U) {
        if (auto cond = tl::GetAssumeAlwaysExpr(seq->seq[0])) {
          const auto *eval = seq->seq[0].as<EvaluateObj>();
          const CallObj *call = eval ? eval->value.as<CallObj>() : nullptr;
          bool req_check = call && tl::AssumeRequiresRuntimeCheck(call);
          ffi::String key = req_check ? tl::attr::kAssumeRequiresRuntimeCheck
                                      : tirx::assume_always_op()->name;
          guards->push_back(std::make_unique<AttributeGuard>(
              cond.value(), key, IntImm::Int32(1), seq->seq[0]->loc));
          auto scope = MakeGuard(cond.value(), /*is_assume=*/true);
          return DecodeGuardedNode(marker, TailAfterFirst(seq), guards);
        }
      }
    }
    if (const auto *condition = body.as<IfObj>()) {
      ICHECK(!condition->else_case.has_value())
          << "Scheduled condition guard must not have an else branch";
      guards->push_back(std::make_unique<ConditionGuard>(condition->condition));
      auto scope = MakeGuard(condition->condition);
      return DecodeGuardedNode(marker, condition->then_case, guards);
    }
    if (const auto *region = body.as<RegionStmtObj>()) {
      if (IsSemanticTaskMarker(region)) {
        return DecodeNode(marker, body, std::move(*guards));
      }
      ICHECK(IsScheduleGuardRegion(region))
          << "DecodeScheduledTIR found an unsupported guard RegionStmt "
          << region->op;
      guards->push_back(std::make_unique<AttributeGuard>(
          ffi::Any(), region->op->name, IntImm::Int32(1), region->loc,
          region->op, region->args, region->attrs));
      return DecodeGuardedNode(marker, region->body, guards);
    }
    return DecodeNode(marker, body, std::move(*guards));
  }

  std::shared_ptr<IRStructure> DecodeNode(const RegionStmtObj *marker,
                                          const Stmt &body, GuardList guards) {
    Stmt unwrapped = UnwrapSingleSeq(body);
    const auto *loop_node = unwrapped.as<ForObj>();
    if (loop_node == nullptr)
      return DecodeTask(marker, unwrapped, std::move(guards));

    ICHECK(loop_node->kind == ForKind::kDefault ||
           loop_node->kind == ForKind::kUnrolled)
        << "Scheduled control marker contains a non-serial/unrolled loop";

    auto control = MakeControlNode();
    control->SetStorageRoots(storage_roots_);
    control->task->SetStorageRoots(storage_roots_);
    control->SetStage(GetScheduleUnitStage(marker));
    control->SetGuards(std::move(guards));
    control->control = GetRef<For>(loop_node);
    control->task->stmt =
        For(loop_node->var, loop_node->begin, loop_node->end, loop_node->step,
            loop_node->kind, SeqStmt({Evaluate(IntImm::Int32(0))}),
            loop_node->annotations, loop_node->loc);
    control->task->outer_ctx = GetConstrSet();
    const TensorStorageRootMap &roots = *storage_roots_;
    ApplyTaskAccesses(
        AnalyzeTaskAccesses(Evaluate(loop_node->begin), {}, roots),
        control->task.get());
    ApplyTaskAccesses(AnalyzeTaskAccesses(Evaluate(loop_node->end), {}, roots),
                      control->task.get());
    ApplyTaskAccesses(AnalyzeTaskAccesses(Evaluate(loop_node->step), {}, roots),
                      control->task.get());
    ApplyGuardAccesses(control.get(), control->task.get());

    {
      PrimExpr extent =
          Range::GetExtentFromBeginEnd(loop_node->begin, loop_node->end);
      auto loop_scope = MakeGuard(
          Var(loop_node->var), Range::FromMinExtent(loop_node->begin, extent));
      auto non_empty_scope = MakeGuard(extent > MakeZero(extent.ty()));
      control->children = DecodeList(loop_node->body, control.get());
    }
    control->InitializeLoopBodyContext();
    return control;
  }

  std::shared_ptr<IRStructure> DecodeTask(const RegionStmtObj *marker,
                                          const Stmt &body, GuardList guards) {
    RegionStmt semantic_task = RequireSemanticTaskMarker(
        body, "DecodeScheduledTIR leaf schedule unit");
    auto task = MakeTaskNode();
    task->SetStorageRoots(storage_roots_);
    task->stmt = semantic_task;
    task->SetStage(GetScheduleUnitStage(marker));
    TaskMetadata metadata =
        ParseTaskMetadata(GetTaskMarkerPayload(semantic_task.get()));
    if (metadata.core_mask.has_value())
      task->SetCoreMask(metadata.core_mask.value());
    task->SetGuards(std::move(guards));
    task->outer_ctx = GetConstrSet();
    ApplyTaskResourceUsage(AnalyzeTaskResourceUsage(semantic_task), task.get());
    ApplyTaskAccesses(
        AnalyzeTaskAccesses(semantic_task, layouts_, *storage_roots_),
        task.get());
    uint16_t pipe_mask = task->GetPipeMask();
    if (semantic_task->attrs->dict.Get(attr::kAscendPerCoreTask).has_value()) {
      ICHECK_NE(pipe_mask, 0)
          << "Cannot recover the pipe of a scheduled T.PerCoreTask";
      task->MarkPerCoreTask();
    } else {
      task->SetSpecialWriteMask(AnalyzeSpecialRegisterWrites(semantic_task));
    }
    if (metadata.latency.has_value())
      task->SetLatency(metadata.latency.value());
    if (metadata.ii.has_value())
      task->SetII(metadata.ii.value());
    ApplyGuardAccesses(task.get(), task.get());
    return task;
  }

  std::shared_ptr<TaskNode> MakeTaskNode() const {
    if (make_extra_info_)
      return std::make_shared<TaskNode>(make_extra_info_());
    return MakePlainTaskNode();
  }

  std::shared_ptr<ControlNode> MakeControlNode() const {
    std::shared_ptr<ControlNode> control =
        make_extra_info_ ? std::make_shared<ControlNode>(make_extra_info_())
                         : MakePlainControlNode();
    if (make_extra_info_)
      control->task = MakeTaskNode();
    control->task->SetParent(control.get());
    return control;
  }

  void ApplyGuardAccesses(const IRStructure *node, TaskNode *task) {
    for (const auto &guard : node->GetGuards()) {
      if (guard->IsCondition()) {
        const auto *condition =
            static_cast<const ConditionGuard *>(guard.get());
        ApplyTaskAccesses(AnalyzeTaskAccesses(Evaluate(condition->condition),
                                              {}, *storage_roots_),
                          task);
        continue;
      }
      const auto *attribute = static_cast<const AttributeGuard *>(guard.get());
      if (auto expr = attribute->node.as<PrimExpr>()) {
        ApplyTaskAccesses(
            AnalyzeTaskAccesses(Evaluate(expr.value()), {}, *storage_roots_),
            task);
      }
    }
  }

  std::vector<std::shared_ptr<IRStructure>> result_;
  ScheduledExtraInfoFactory make_extra_info_;
  LayoutMap layouts_;
  std::shared_ptr<const TensorStorageRootMap> storage_roots_;
};

void ValidateBufferVersions(const BufferVersionMap &buffer_versions,
                            const char *metadata_name) {
  for (const auto &[data, num_versions] : buffer_versions) {
    ICHECK_GT(num_versions, 0) << metadata_name << " version count for " << data
                               << " must be positive";
  }
}

void ValidateBufferVersionModes(const BufferVersionModeMap &buffer_modes) {
  for (const auto &[data, mode] : buffer_modes) {
    ICHECK(mode == "auto" || mode == "iteration" || mode == "counter" ||
           mode == "write_counter")
        << "Buffer version mode for " << data
        << " must be auto, iteration, counter, or write_counter, got " << mode;
  }
}

} // namespace

std::optional<CoreMask>
GetScheduledCoreMask(const RegionStmtObj *schedule_unit) {
  ICHECK(IsScheduleUnit(schedule_unit))
      << "Expected a `tl.schedule_unit` RegionStmt";
  Stmt payload = UnwrapSingleSeq(StripScheduledGuards(schedule_unit->body));
  if (const auto *loop = payload.as<ForObj>()) {
    ICHECK(loop->kind == ForKind::kDefault || loop->kind == ForKind::kUnrolled)
        << "Scheduled control marker contains a non-serial/unrolled loop";
    return std::nullopt;
  }
  RegionStmt semantic_task =
      RequireSemanticTaskMarker(payload, "Scheduled leaf unit");
  return ParseTaskMetadata(GetTaskMarkerPayload(semantic_task.get())).core_mask;
}

CoreMask RequireScheduledCoreMask(const RegionStmtObj *schedule_unit) {
  std::optional<CoreMask> core_mask = GetScheduledCoreMask(schedule_unit);
  ICHECK(core_mask.has_value())
      << "Scheduled unit has no core_mask-bearing T.Task";
  return core_mask.value();
}

RegionStmt EncodeScheduledTIR(ScheduledTIR scheduled_tir) {
  ValidateBufferVersions(scheduled_tir.metadata.buffer_versions,
                         "Scheduled buffer");
  ValidateBufferVersions(scheduled_tir.metadata.manual_buffer_versions,
                         "Manual buffer");
  ValidateBufferVersionModes(scheduled_tir.metadata.buffer_version_modes);
  ICHECK(scheduled_tir.metadata.kernel_root.defined())
      << "Scheduled TIR metadata is missing its kernel root shell";

  ffi::Array<Stmt> body_stmts;
  body_stmts.reserve(scheduled_tir.metadata.tensor_allocs.size() + 1);
  for (const Bind &alloc : scheduled_tir.metadata.tensor_allocs) {
    body_stmts.push_back(alloc);
  }
  Stmt encoded_tree = ScheduledTIREncoder().Encode(scheduled_tir.tree);
  if (const auto *seq = encoded_tree.as<SeqStmtObj>()) {
    for (const Stmt &s : seq->seq)
      body_stmts.push_back(s);
  } else {
    body_stmts.push_back(encoded_tree);
  }

  RegionStmt rewritten = scheduled_tir.metadata.kernel_root;
  RegionStmtObj *node = rewritten.CopyOnWrite();
  node->body = SeqStmt(std::move(body_stmts));

  ffi::Map<ffi::String, ffi::Any> annotations = node->attrs->dict;
  annotations.erase(kBufferVersionsMap);
  annotations.erase(kManualMultiBuffer);
  annotations.erase(kBufferVersionMode);
  annotations.erase(kUnlimitMemoryScopes);
  annotations.erase(kBufferAliasMap);
  annotations.erase(kVectorCount);
  annotations.erase(kRootConflictHints);
  if (!scheduled_tir.metadata.buffer_versions.empty()) {
    annotations.Set(kBufferVersionsMap,
                    std::move(scheduled_tir.metadata.buffer_versions));
  }
  if (!scheduled_tir.metadata.manual_buffer_versions.empty()) {
    annotations.Set(kManualMultiBuffer,
                    std::move(scheduled_tir.metadata.manual_buffer_versions));
  }
  if (!scheduled_tir.metadata.buffer_version_modes.empty()) {
    annotations.Set(kBufferVersionMode,
                    std::move(scheduled_tir.metadata.buffer_version_modes));
  }
  if (!scheduled_tir.metadata.unlimit_memory_scopes.empty()) {
    annotations.Set(kUnlimitMemoryScopes,
                    std::move(scheduled_tir.metadata.unlimit_memory_scopes));
  }
  if (scheduled_tir.metadata.has_buffer_aliases) {
    ValidateBufferAliasMap(scheduled_tir.metadata.buffer_aliases);
    annotations.Set(kBufferAliasMap,
                    std::move(scheduled_tir.metadata.buffer_aliases));
  }
  if (scheduled_tir.metadata.num_aiv_subcores.has_value()) {
    annotations.Set(
        kVectorCount,
        IntImm::Int32(scheduled_tir.metadata.num_aiv_subcores.value()));
  }
  if (!scheduled_tir.metadata.root_conflict_hints.empty()) {
    annotations.Set(kRootConflictHints,
                    std::move(scheduled_tir.metadata.root_conflict_hints));
  }
  node->attrs = DictAttrs(std::move(annotations));
  return rewritten;
}

ScheduledTIR DecodeScheduledTIR(const RegionStmt &root,
                                const ConstrSet &outer_ctx,
                                ScheduledExtraInfoFactory make_extra_info) {
  ScheduledTIR scheduled_tir;
  LayoutMap layouts;
  if (auto value = root->attrs->dict.Get("layout_map"))
    layouts = value.value().cast<LayoutMap>();
  auto storage_roots = std::make_shared<TensorStorageRootMap>(
      CollectTensorStorageRoots(root->body));
  auto decoder = ffi::make_object<ScheduledTIRDecoder>(
      outer_ctx, make_extra_info, std::move(layouts), storage_roots);
  scheduled_tir.tree =
      decoder->DecodeRoot(root->body, &scheduled_tir.metadata.tensor_allocs);
  scheduled_tir.metadata.kernel_root = root;
  if (auto value = root->attrs->dict.Get(kBufferVersionsMap)) {
    scheduled_tir.metadata.buffer_versions =
        value.value().cast<BufferVersionMap>();
    ValidateBufferVersions(scheduled_tir.metadata.buffer_versions,
                           "Scheduled buffer");
  }
  if (auto value = root->attrs->dict.Get(kManualMultiBuffer)) {
    scheduled_tir.metadata.manual_buffer_versions =
        value.value().cast<BufferVersionMap>();
    ValidateBufferVersions(scheduled_tir.metadata.manual_buffer_versions,
                           "Manual buffer");
  }
  if (auto value = root->attrs->dict.Get(kBufferVersionMode)) {
    scheduled_tir.metadata.buffer_version_modes =
        value.value().cast<BufferVersionModeMap>();
    ValidateBufferVersionModes(scheduled_tir.metadata.buffer_version_modes);
  }
  if (auto value = root->attrs->dict.Get(kUnlimitMemoryScopes)) {
    scheduled_tir.metadata.unlimit_memory_scopes =
        value.value().cast<ffi::Array<ffi::String>>();
  }
  if (auto value = root->attrs->dict.Get(kBufferAliasMap)) {
    scheduled_tir.metadata.buffer_aliases =
        value.value().cast<BufferAliasMap>();
    ValidateBufferAliasMap(scheduled_tir.metadata.buffer_aliases);
    scheduled_tir.metadata.has_buffer_aliases = true;
  }
  if (auto value = root->attrs->dict.Get(kVectorCount)) {
    auto count = tl::TryGetIntAnnotation(root->attrs->dict, kVectorCount);
    ICHECK(count.has_value() && (*count == 1 || *count == 2))
        << "Mixed-kernel vector_count must be the constant integer 1 or 2, got "
        << value.value();
    scheduled_tir.metadata.num_aiv_subcores = static_cast<int>(*count);
  }
  if (auto value = root->attrs->dict.Get(kRootConflictHints)) {
    scheduled_tir.metadata.root_conflict_hints =
        value.value().cast<ffi::Array<ffi::Any>>();
  }
  return scheduled_tir;
}

} // namespace ascend
} // namespace tl
} // namespace tvm
