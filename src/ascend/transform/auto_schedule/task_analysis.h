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

#pragma once

#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "./ir_structure.h"
#include "./memory_detector.h"
#include "ascend/op/builtin.h"
#include "ascend/op/copy.h"
#include "ascend/op/utils.h"
#include "ascend/transform/attr.h"
#include "op/copy.h"
#include "op/fill.h"
#include "op/tl_ops.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/assume.h"
#include "transform/common/attr.h"
#include "transform/common/constr_visitor.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;

inline ffi::Optional<Bind> GetFlatTaskBind(const Stmt &stmt) {
  if (const auto *bind = stmt.as<BindObj>())
    return ffi::GetRef<Bind>(bind);
  if (const auto *seq = stmt.as<SeqStmtObj>();
      seq != nullptr && seq->size() == 1U)
    return GetFlatTaskBind(seq->seq[0]);
  const auto *reg = stmt.as<RegionStmtObj>();
  if (reg != nullptr && reg->op.same_as(tl::region_op::code_block()) &&
      (reg->attrs->dict.Get(tl::attr::kAscendTask).has_value() ||
       reg->attrs->dict.Get(tl::attr::kScheduleUnit).has_value()))
    return GetFlatTaskBind(reg->body);
  return std::nullopt;
}

inline Stmt ReplaceFlatTaskBind(const Stmt &stmt, const Bind &replacement) {
  if (stmt.as<BindObj>())
    return replacement;
  if (const auto *seq = stmt.as<SeqStmtObj>();
      seq != nullptr && seq->size() == 1U)
    return SeqStmt({ReplaceFlatTaskBind(seq->seq[0], replacement)}, seq->loc);
  const auto *reg = stmt.as<RegionStmtObj>();
  ICHECK(reg != nullptr && reg->op.same_as(tl::region_op::code_block()) &&
         (reg->attrs->dict.Get(tl::attr::kAscendTask).has_value() ||
          reg->attrs->dict.Get(tl::attr::kScheduleUnit).has_value()))
      << "Expected a flat Task/schedule-unit wrapper around Bind, got " << stmt;
  return RegionStmt(reg->op, reg->args, reg->body_params, reg->attrs,
                    SeqStmt(ReplaceFlatTaskBind(reg->body, replacement)),
                    reg->result_vars, reg->loc);
}

class TaskAwareConstrVisitor : public ConstrVisitor {
public:
  using ConstrVisitor::Visit;
  using ConstrVisitor::Visit_;

protected:
  static ffi::Optional<Bind> GetFlatBind(const Stmt &stmt) {
    return GetFlatTaskBind(stmt);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const SeqStmtObj *op) final {
    size_t old_size = constr_stack_.size();
    for (const Stmt &stmt : op->seq) {
      if (auto intr = Visit(stmt)) {
        constr_stack_.resize(old_size);
        return intr;
      }
      if (ffi::Optional<Bind> bind = GetFlatBind(stmt); bind.has_value()) {
        if (bind.value()->var->ty.as<PrimTypeObj>() != nullptr) {
          if (auto prim_val = bind.value()->value.as<PrimExpr>()) {
            constr_stack_.emplace_back(bind.value()->var, prim_val.value());
          }
        }
      } else if (const auto *assert_stmt = stmt.as<AssertStmtObj>()) {
        if (SideEffect(assert_stmt->condition) <= CallEffectKind::kPure) {
          constr_stack_.emplace_back(assert_stmt->condition);
        }
      } else if (auto assume_expr = tl::GetAssumeAlwaysExpr(stmt)) {
        constr_stack_.emplace_back(assume_expr.value(), /*is_assume=*/true);
      } else if (auto eval_assume = tl::GetAssumeExprInEvaluateForm(stmt)) {
        constr_stack_.emplace_back(eval_assume.value(), /*is_assume=*/true);
      }
    }
    constr_stack_.resize(old_size);
    return std::nullopt;
  }
};

struct RegionElementUpperBound {
  int64_t elements{1};
  // False only for the last-resort extent=1 heuristic. Constant, analyzer, and
  // static-buffer-shape bounds are all usable for tightening an equal copy
  // region from the other side.
  bool reliable{true};
};

// Estimate a region's maximum element count under the current task context.
// A symbolic extent first uses Analyzer bounds, then the corresponding static
// buffer dimension, and finally the legacy extent=1 heuristic. Static buffer
// dimensions also cap weak dtype-wide Analyzer bounds.
inline RegionElementUpperBound
EstimateRegionElementUpperBound(const tirx::TensorVar &buffer,
                                const ffi::Array<Range> &ranges,
                                AnalyzerContext *analyzer) {
  RegionElementUpperBound result;
  for (size_t i = 0; i < ranges.size(); ++i) {
    const PrimExpr &extent_expr = ranges[i]->extent;
    int64_t extent = 1;
    bool extent_reliable = true;

    if (auto extent_int = tl::AsConstInt(extent_expr)) {
      extent = *extent_int;
    } else {
      auto shape_extent = i < buffer.shape().size()
                              ? tl::AsConstInt(buffer.shape()[i])
                              : std::nullopt;
      sym::ConstIntBound bound = analyzer->ConstIntBound(extent_expr);

      AnalyzerContext unconstrained_analyzer;
      PrimVar unconstrained_extent("unconstrained_extent",
                                   extent_expr.ty().as_or_throw<PrimType>());
      int64_t unconstrained_max =
          unconstrained_analyzer.ConstIntBound(unconstrained_extent)->max_value;
      bool has_finite_bound = bound->max_value >= 0 &&
                              bound->max_value != sym::ConstIntBound::kPosInf;
      bool has_useful_bound =
          has_finite_bound && bound->max_value < unconstrained_max;

      if (shape_extent.has_value()) {
        extent = has_finite_bound ? std::min(bound->max_value, *shape_extent)
                                  : *shape_extent;
      } else if (has_useful_bound) {
        extent = bound->max_value;
      } else {
        extent_reliable = false;
      }
    }

    result.elements *= extent;
    result.reliable = result.reliable && extent_reliable;
  }
  return result;
}

inline PrimExpr RegionElementCountExpr(const ffi::Array<Range> &ranges) {
  PrimExpr elements = IntImm::Int64(1);
  for (const Range &range : ranges)
    elements = elements * prim::cast(range->extent, PrimType::Int(64));
  return elements;
}

inline int64_t ElementsToBytes(int64_t elements, PrimType dtype) {
  int64_t elem_bits = dtype.bits() * dtype.lanes();
  return (elements * elem_bits + 7) / 8;
}

// Hardware resource properties derived from one task body.
struct TaskResourceUsage {
  uint16_t pipe_mask{0};
  uint16_t hbm_mask{0};
  bool reads_pad_value{false};
  bool reads_atomic{false};
};

// Direct buffer and scalar-variable accesses made by one statement. Accesses
// remain separate from hardware resource classification because AutoSchedule
// also adds accesses from surrounding guards and loop expressions to a task.
struct TaskAccessInfo {
  std::vector<TensorRegion> read_regions;
  std::vector<TensorRegion> write_regions;
  ffi::Map<Var, ffi::Optional<PrimExpr>> l0_pitches;
  std::vector<Var> read_vars;
  std::vector<Var> write_vars;
  TensorStorageRootMap storage_roots;
};

namespace task_analysis_detail {

inline bool IsCrossCoreSyncCall(const CallObj *op) {
  return op->op.same_as(tl::ascend_cross_core_set_flag()) ||
         op->op.same_as(tl::ascend_cross_core_wait_flag());
}

inline constexpr uint16_t kSpecializedPipes =
    static_cast<uint16_t>(ResourcePipe::kMTE1) |
    static_cast<uint16_t>(ResourcePipe::kMTE2) |
    static_cast<uint16_t>(ResourcePipe::kMTE3) |
    static_cast<uint16_t>(ResourcePipe::kCube) |
    static_cast<uint16_t>(ResourcePipe::kVector) |
    static_cast<uint16_t>(ResourcePipe::kFixpipe);

inline uint16_t ResolvePipe(uint16_t mask) {
  if ((mask & kSpecializedPipes) == 0)
    return mask | static_cast<uint16_t>(ResourcePipe::kScalar);
  return mask;
}

inline uint16_t GetHbmResourceMask(const tirx::TensorVar &src,
                                   const tirx::TensorVar &dst) {
  if (IsGlobalBuffer(src) && IsSharedBuffer(dst))
    return static_cast<uint16_t>(HbmPort::kAiv);
  if (IsSharedBuffer(src) && IsGlobalBuffer(dst))
    return static_cast<uint16_t>(HbmPort::kAiv) |
           static_cast<uint16_t>(HbmPort::kStore);
  if (IsGlobalBuffer(src) && IsL1Buffer(dst))
    return static_cast<uint16_t>(HbmPort::kAic);
  if (IsL0CBuffer(src) && IsGlobalBuffer(dst))
    return static_cast<uint16_t>(HbmPort::kAic) |
           static_cast<uint16_t>(HbmPort::kStore);
  return 0;
}

inline SpecialRegister SpecialRegisterForCrossCorePipe(const Expr &pipe_arg) {
  const auto *pipe = pipe_arg.as<StringImmObj>();
  ICHECK(pipe != nullptr)
      << "Cross-core synchronization pipe must be a constant string, got "
      << pipe_arg;
  switch (ParseAscendPipe(pipe->value)) {
  case ResourcePipe::kScalar:
    return SpecialRegister::kPipeScalar;
  case ResourcePipe::kVector:
    return SpecialRegister::kPipeVector;
  case ResourcePipe::kCube:
    return SpecialRegister::kPipeCube;
  case ResourcePipe::kMTE1:
    return SpecialRegister::kPipeMTE1;
  case ResourcePipe::kMTE2:
    return SpecialRegister::kPipeMTE2;
  case ResourcePipe::kMTE3:
    return SpecialRegister::kPipeMTE3;
  case ResourcePipe::kFixpipe:
    return SpecialRegister::kPipeFixpipe;
  case ResourcePipe::kNone:
  case ResourcePipe::kAll:
    break;
  }
  LOG(FATAL) << "Unsupported cross-core synchronization pipe " << pipe->value;
  return SpecialRegister::kNone;
}

class SpecialRegisterWriteAnalyzer : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static uint16_t Analyze(const Stmt &stmt) {
    auto analyzer = ffi::make_object<SpecialRegisterWriteAnalyzer>();
    analyzer->Visit(stmt);
    return analyzer->mask_;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BreakObj *) final {
    Add(SpecialRegister::kLoopControl);
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::ascend_set_hf32_mode())) {
      Add(SpecialRegister::kHf32Mode);
    } else if (op->op.same_as(tl::ascend_set_mmad_direction())) {
      Add(SpecialRegister::kMmadDirection);
    } else if (op->op.same_as(tl::ascend_set_copy_pad_value())) {
      Add(SpecialRegister::kPadValue);
    } else if (op->op.same_as(tl::ascend_set_atomic()) ||
               op->op.same_as(tl::ascend_set_atomic_none())) {
      Add(SpecialRegister::kAtomicMode);
    } else if (IsCrossCoreSyncCall(op)) {
      ICHECK_EQ(op->args.size(), 3U)
          << "ascend_cross_core_set_flag/wait_flag expects 3 arguments";
      Add(SpecialRegisterForCrossCorePipe(op->args[1]));
    }
    return StmtExprVisitor::Visit_(op);
  }

private:
  void Add(SpecialRegister reg) { mask_ |= static_cast<uint16_t>(reg); }

  uint16_t mask_{0};
};

class ResourceAnalyzer : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static TaskResourceUsage Analyze(const Stmt &stmt) {
    auto analyzer = ffi::make_object<ResourceAnalyzer>();
    analyzer->Visit(stmt);
    analyzer->usage_.pipe_mask = ResolvePipe(analyzer->usage_.pipe_mask);
    return analyzer->usage_;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BreakObj *) final {
    usage_.pipe_mask |= PipeMask(ResourcePipe::kScalar);
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    usage_.pipe_mask |= GetAscendTaskPipeMask(ffi::GetRef<Call>(op));
    if (IsAscendCopyCall(op)) {
      AscendCopy copy_obj(op->args, tl::GetCallAnnotations(op));
      const AscendCopyNode *copy = copy_obj.get();
      usage_.hbm_mask |= GetHbmResourceMask(copy->src, copy->dst);
      if (copy->data_select != 0)
        usage_.reads_pad_value = true;
      if (IsGlobalBuffer(copy->dst))
        usage_.reads_atomic = true;
    }

    return StmtExprVisitor::Visit_(op);
  }

  // Task-level named blocks (SIMT_VF/SIMD_VF/VECTOR/CUBE) are atomic to task
  // analyses; code_block wrappers without tl.block_name (kAscendTask,
  // kScheduleUnit) descend normally.
  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tl::region_op::code_block())) {
      if (auto bname = op->attrs->dict.Get(tl::kBlockNameAttr)) {
        if (auto s = bname.value().try_cast<ffi::String>()) {
          usage_.pipe_mask |= PipeMask(GetAscendBlockPipe(s.value()));
          return std::nullopt;
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

private:
  TaskResourceUsage usage_;
};

// Collect expressions evaluated by scalar control rather than by a task's
// hardware data path. Buffer-region indices are handled separately because a
// tile operation may legally transfer data between memories owned by different
// cores while its address expressions must still be available on the issuing
// core.
class ScalarControlExpressionCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static std::vector<PrimExpr> Collect(const Stmt &stmt) {
    auto collector = ffi::make_object<ScalarControlExpressionCollector>();
    collector->Visit(stmt);
    return std::move(collector->expressions_);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (auto pe = op->value.as<PrimExpr>()) {
      expressions_.push_back(pe.value());
    }
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    bool is_task_marker =
        op->op.same_as(tl::region_op::code_block()) &&
        (op->attrs->dict.Get(tl::attr::kAscendTask).has_value() ||
         op->attrs->dict.Get(tl::attr::kAscendPerCoreTask).has_value() ||
         op->attrs->dict.Get(tl::attr::kScheduleUnit).has_value());
    if (!is_task_marker) {
      for (const Expr &arg : op->args) {
        if (auto pe = arg.as<PrimExpr>()) {
          expressions_.push_back(pe.value());
        }
      }
    }
    return Visit(op->body);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj *op) final {
    expressions_.push_back(op->condition);
    if (auto intr = Visit(op->then_case))
      return intr;
    if (op->else_case.has_value())
      return Visit(op->else_case.value());
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
    expressions_.push_back(op->begin);
    expressions_.push_back(op->end);
    expressions_.push_back(op->step);
    return Visit(op->body);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const WhileObj *op) final {
    expressions_.push_back(op->condition);
    return Visit(op->body);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const AssertStmtObj *op) final {
    expressions_.push_back(op->condition);
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const EvaluateObj *op) final {
    if (auto cond = tl::GetAssumeAlwaysExpr(ffi::GetRef<Stmt>(op))) {
      expressions_.push_back(cond.value());
      return std::nullopt;
    }
    const auto *call = op->value.as<CallObj>();
    if (call != nullptr && IsCrossCoreSyncCall(call)) {
      ICHECK_EQ(call->args.size(), 3U)
          << "ascend_cross_core_set_flag/wait_flag expects 3 arguments";
      expressions_.push_back(call->args[2].as_or_throw<PrimExpr>());
    }
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *) final {
    return std::nullopt;
  }

private:
  std::vector<PrimExpr> expressions_;
};

} // namespace task_analysis_detail

inline TaskResourceUsage AnalyzeTaskResourceUsage(const Stmt &stmt) {
  return task_analysis_detail::ResourceAnalyzer::Analyze(stmt);
}

inline uint16_t AnalyzeSpecialRegisterWrites(const Stmt &stmt) {
  return task_analysis_detail::SpecialRegisterWriteAnalyzer::Analyze(stmt);
}

inline TaskAccessInfo
AnalyzeTaskAccesses(const Stmt &stmt, const LayoutMap &layouts = {},
                    const TensorStorageRootMap &storage_roots = {}) {
  MemoryAccessDetector memory_detector(
      MemoryAccessDetector::AccessMode::kLogical, layouts, storage_roots);
  memory_detector.Analyze(stmt);
  TaskAccessInfo result;
  result.read_regions = memory_detector.GetReadRegions();
  result.write_regions = memory_detector.GetWriteRegions();
  result.l0_pitches = memory_detector.GetL0Pitches();
  result.read_vars = memory_detector.GetReadVars();
  result.write_vars = memory_detector.GetWriteVars();
  result.storage_roots = memory_detector.GetStorageRoots();
  return result;
}

inline bool TaskAccessesStorage(const TaskAccessInfo &accesses,
                                const Var &storage) {
  auto regions_access = [&](const std::vector<TensorRegion> &regions) {
    return std::any_of(
        regions.begin(), regions.end(), [&](const TensorRegion &region) {
          Var root = ResolveTensorStorageRoot(region->source.as_or_throw<Var>(),
                                              accesses.storage_roots);
          return root.same_as(storage);
        });
  };
  if (regions_access(accesses.read_regions) ||
      regions_access(accesses.write_regions)) {
    return true;
  }
  auto vars_access = [&](const std::vector<Var> &vars) {
    return std::any_of(vars.begin(), vars.end(),
                       [&](const Var &var) { return var.same_as(storage); });
  };
  return vars_access(accesses.read_vars) || vars_access(accesses.write_vars);
}

inline bool HasCrossCoreSync(const Stmt &stmt) {
  class Detector : public StmtExprVisitor {
  public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;

    bool found{false};

    ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
      if (task_analysis_detail::IsCrossCoreSyncCall(op)) {
        found = true;
        return ffi::VisitInterrupt();
      }
      return StmtExprVisitor::Visit_(op);
    }
  };
  auto detector = ffi::make_object<Detector>();
  detector->Visit(stmt);
  return detector->found;
}

// Queries where scalar values and control expressions can be evaluated from
// the candidate core masks already attached to their defining tasks. This is
// intentionally stateless with respect to final placement: AssignCore and
// ResolveCore update candidates to a fixed point, while ResolveCore separately
// propagates actual execution demand.
class CoreMaskAvailability {
public:
  CoreMaskAvailability() = default;

  explicit CoreMaskAvailability(const std::vector<TaskNode *> &tasks) {
    AddTasks(tasks);
  }

  void AddTasks(const std::vector<TaskNode *> &tasks) {
    for (const TaskNode *task : tasks) {
      for (const Var &var : task->GetWriteVars())
        writers_[var].push_back(task);
      for (const TensorRegion &region : task->GetWriteRegions()) {
        if (IsRegisterRegion(region))
          writers_[task->StorageRoot(region->source)].push_back(task);
      }
    }
  }

  void SetExternalVarCoreMask(const Var &var, CoreMask core_mask) {
    ICHECK(IsValidCoreMask(core_mask));
    external_vars_[var] = core_mask;
  }

  CoreMask GetValueCoreMask(const Var &value,
                            const TaskNode *reader = nullptr) const {
    auto external = external_vars_.find(value);
    if (external != external_vars_.end())
      return external->second;

    auto writers = writers_.find(value);
    if (writers == writers_.end())
      return kCoreAll;
    CoreMask result = kCoreAll;
    bool found = false;
    for (const TaskNode *writer : writers->second) {
      if (writer == reader)
        continue;
      found = true;
      result &= writer->GetCoreMask();
    }
    return found ? result : kCoreAll;
  }

  CoreMask GetExpressionCoreMask(const PrimExpr &expr,
                                 const TaskNode *reader = nullptr) const {
    if (!expr.defined())
      return kCoreAll;
    const TensorStorageRootMap *roots = reader && reader->GetStorageRoots()
                                            ? reader->GetStorageRoots().get()
                                            : nullptr;
    return GetAccessCoreMask(
        AnalyzeTaskAccesses(Evaluate(expr), {},
                            roots ? *roots : TensorStorageRootMap()),
        reader);
  }

  CoreMask GetAccessCoreMask(const TaskAccessInfo &accesses,
                             const TaskNode *reader = nullptr) const {
    CoreMask result = kCoreAll;
    for (const Var &var : accesses.read_vars)
      result &= GetValueCoreMask(var, reader);
    for (const TensorRegion &region : accesses.read_regions) {
      auto tv = region->source.as<tirx::TensorVar>();
      if (!tv.has_value())
        continue;
      if (IsSharedBuffer(tv.value())) {
        result &= kCoreVector;
      } else if (IsL1Buffer(tv.value()) || IsL0ABuffer(tv.value()) ||
                 IsL0BBuffer(tv.value()) || IsL0CBuffer(tv.value())) {
        result &= kCoreCube;
      } else if (IsRegisterRegion(region)) {
        Var root = ResolveTensorStorageRoot(tv.value(), accesses.storage_roots);
        result &= GetValueCoreMask(root, reader);
      }
    }
    return result;
  }

  CoreMask GetTaskReadCoreMask(const TaskNode *task) const {
    ICHECK(task != nullptr);
    TaskAccessInfo accesses;
    accesses.read_regions = task->GetReadRegions();
    accesses.read_vars = task->GetReadVars();
    if (task->GetStorageRoots())
      accesses.storage_roots = *task->GetStorageRoots();
    return GetAccessCoreMask(accesses, task);
  }

  CoreMask GetTaskInputCoreMask(const TaskNode *task) const {
    ICHECK(task != nullptr);
    CoreMask result = GetValueInputCoreMask(task);

    for (const TensorRegion &region : task->GetReadRegions())
      result &= GetRegionIndexCoreMask(region, task);
    for (const TensorRegion &region : task->GetWriteRegions())
      result &= GetRegionIndexCoreMask(region, task);

    for (const PrimExpr &expr :
         task_analysis_detail::ScalarControlExpressionCollector::Collect(
             task->stmt)) {
      result &= GetExpressionCoreMask(expr, task);
    }
    for (const auto &guard : task->GetGuards()) {
      if (guard->IsCondition()) {
        const auto *condition =
            static_cast<const ConditionGuard *>(guard.get());
        result &= GetExpressionCoreMask(condition->condition, task);
        continue;
      }
      const auto *attribute = static_cast<const AttributeGuard *>(guard.get());
      if (auto expr = attribute->node.as<PrimExpr>())
        result &= GetExpressionCoreMask(expr.value(), task);
      if (attribute->value.defined())
        result &= GetExpressionCoreMask(attribute->value, task);
    }

    uint16_t scalar_pipe = static_cast<uint16_t>(ResourcePipe::kScalar);
    if (task->GetPipeMask() == scalar_pipe)
      result &= GetTaskReadCoreMask(task);
    return result;
  }

private:
  using WriterMap = std::unordered_map<Var, std::vector<const TaskNode *>,
                                       ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;
  using CoreMap = std::unordered_map<Var, CoreMask, ffi::ObjectPtrHash,
                                     ffi::ObjectPtrEqual>;
  CoreMask GetValueInputCoreMask(const TaskNode *task) const {
    CoreMask result = kCoreAll;
    for (const Var &var : task->GetReadVars())
      result &= GetValueCoreMask(var, task);
    for (const TensorRegion &region : task->GetReadRegions()) {
      if (IsRegisterRegion(region))
        result &= GetValueCoreMask(task->StorageRoot(region->source), task);
    }
    return result;
  }

  CoreMask GetRegionIndexCoreMask(const TensorRegion &region,
                                  const TaskNode *reader) const {
    CoreMask result = kCoreAll;
    for (const Range &range : region->region) {
      result &= GetExpressionCoreMask(range->begin, reader);
      result &= GetExpressionCoreMask(range->extent, reader);
    }
    return result;
  }

  WriterMap writers_;
  CoreMap external_vars_;
};

inline bool HasTaskBufferAccess(const Stmt &stmt) {
  TaskAccessInfo accesses = AnalyzeTaskAccesses(stmt);
  return !accesses.read_regions.empty() || !accesses.write_regions.empty();
}

inline bool HasTaskBufferAccess(const TaskNode *task) {
  ICHECK(task != nullptr);
  return !task->GetReadRegions().empty() || !task->GetWriteRegions().empty();
}

[[noreturn]] inline void FatalUnmarkedTask(const char *consumer,
                                           const char *node_kind,
                                           const char *prerequisite = nullptr) {
  if (prerequisite != nullptr) {
    LOG(FATAL) << consumer << " found an unmarked " << node_kind
               << ". Run tl.transform." << prerequisite << " before "
               << consumer << ".";
  }
  LOG(FATAL) << consumer << " found an unmarked " << node_kind
             << " after internal task normalization";
}

inline void ApplyTaskResourceUsage(const TaskResourceUsage &usage,
                                   TaskNode *task) {
  ICHECK(task != nullptr);
  task->SetPipeMask(usage.pipe_mask);
  task->SetHbmMask(usage.hbm_mask);
  if (usage.reads_pad_value)
    task->SetReadsPadValue(true);
  if (usage.reads_atomic)
    task->SetReadsAtomic(true);
}

inline void ApplyTaskAccesses(const TaskAccessInfo &accesses, TaskNode *task) {
  ICHECK(task != nullptr);
  for (const TensorRegion &region : accesses.read_regions)
    task->AddReadRegion(region);
  for (const TensorRegion &region : accesses.write_regions)
    task->AddWriteRegion(region);
  auto pitches = task->GetL0Pitches();
  for (const auto &[storage, pitch] : accesses.l0_pitches)
    MergeL0Pitch(&pitches, storage, pitch);
  task->SetL0Pitches(pitches);
  for (const Var &var : accesses.read_vars)
    task->AddReadVar(var);
  for (const Var &var : accesses.write_vars)
    task->AddWriteVar(var);
}

} // namespace ascend
} // namespace tl
} // namespace tvm
