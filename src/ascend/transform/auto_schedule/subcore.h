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

#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/layout.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <array>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ascend/transform/buffer_addresses.h"
#include "layout/layout.h"
#include "scheduled_tir.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/tirx_compat.h"
#include "task_analysis.h"
#include "task_annotations.h"
#include "transform/common/assume.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {
namespace ascend {

namespace subcore_detail {

inline bool IsNoOpStmt(const Stmt &stmt) {
  if (const auto *eval = stmt.as<EvaluateObj>()) {
    if (const auto *call = eval->value.as<CallObj>()) {
      if (call->op.same_as(tirx::assume_always_op())) {
        return false;
      }
    }
    return eval->value.as<IntImmObj>() != nullptr ||
           SideEffect(eval->value) <= CallEffectKind::kPure;
  }
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    return std::all_of(seq->seq.begin(), seq->seq.end(), IsNoOpStmt);
  }
  return false;
}

inline bool IsAssumeStmt(const Stmt &stmt) {
  return tl::IsAssumeAlwaysStmt(stmt) || tl::IsAssumeInEvaluateForm(stmt);
}

inline bool IsEffectivelyEmptyStmt(const Stmt &stmt) {
  if (IsNoOpStmt(stmt) || IsAssumeStmt(stmt)) {
    return true;
  }
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    return std::all_of(seq->seq.begin(), seq->seq.end(),
                       IsEffectivelyEmptyStmt);
  }
  return false;
}

inline Stmt FlattenStmts(ffi::Array<Stmt> statements) {
  ffi::Array<Stmt> flat;
  flat.reserve(statements.size());
  for (const Stmt &stmt : statements) {
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const Stmt &sub : seq->seq)
        flat.push_back(sub);
    } else {
      flat.push_back(stmt);
    }
  }
  if (flat.size() == 1)
    return flat[0];
  return SeqStmt(std::move(flat));
}

inline Expr RewriteTensorProducerCallType(Expr mapped_val,
                                          const TensorVar &mapped_tv) {
  if (const auto *call_obj = mapped_val.as<CallObj>()) {
    if (call_obj->op.same_as(tirx::alloc_tensor_op()) ||
        call_obj->op.same_as(tirx::decl_tensor_op())) {
      TensorType mapped_ty = mapped_tv.ty();
      if (!ffi::StructuralEqual()(call_obj->ty, mapped_ty) ||
          call_obj->ty_args.size() != 1 ||
          !ffi::StructuralEqual()(call_obj->ty_args[0], mapped_ty)) {
        return Expr(Call(mapped_ty, call_obj->op, call_obj->args,
                         call_obj->attrs, {mapped_ty}, call_obj->loc));
      }
    }
  }
  return mapped_val;
}

} // namespace subcore_detail

// Project only sid-dependent task entries. Common control nodes and Cube
// tasks remain shared. Origin metadata retains the correspondence between
// siblings through scheduling and synchronization insertion.
// Distinct UB/scalar identities let the existing ownership, dependence and
// counter algorithms operate on each subcore without counter-specific rules.
class SubcoreProjector {
public:
  static RegionStmt Rewrite(const RegionStmt &root, const ConstrSet &outer_ctx,
                            const Var &sid) {
    ICHECK(!root->attrs->dict.count(kSplitSubcores));
    ScheduledTIR scheduled = DecodeScheduledTIR(root, outer_ctx);
    SubcoreProjector projector(sid,
                               scheduled.metadata.num_aiv_subcores.value_or(2));
    projector.storage_roots_ = CollectTensorStorageRoots(root);
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        root, [&](const BindObj *bind) -> ffi::Expected<ffi::WalkResult> {
          if (const auto *call = bind->value.as<CallObj>()) {
            if (call->op.same_as(tirx::decl_tensor_op())) {
              projector.decl_calls_.emplace(bind->var,
                                            ffi::GetRef<Call>(call));
            }
          }
          return ffi::WalkResult::Advance();
        });
    projector.FindVaryingValues(scheduled.tree);
    if (!projector.NeedsProjection(scheduled.tree))
      return root;
    Stmt body = projector.RewriteList(scheduled.tree, -1);
    projector.VerifyProjectedFixpipeTasks(body);

    VarSet used;
    auto collect_used = [&](const Stmt &stmt) {
      class UsedVarCollector : public StmtExprVisitor {
      public:
        explicit UsedVarCollector(VarSet *used_out) : used_(used_out) {}

        ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *op) final {
          used_->insert(ffi::GetRef<Var>(op));
          return std::nullopt;
        }

        ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
          tl::VisitCallAttrsWith(
              op->attrs,
              [this](const Expr &e) { Visit(e); },
              [this](const Var &v) { used_->insert(v); });
          return StmtExprVisitor::Visit_(op);
        }

        ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
          tl::VisitAnnotationsMapWith(
              op->annotations,
              [this](const Expr &e) { Visit(e); },
              [this](const Var &v) { used_->insert(v); });
          return StmtExprVisitor::Visit_(op);
        }

        ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
          if (op->attrs.defined()) {
            tl::VisitAnnotationsMapWith(
                op->attrs->dict,
                [this](const Expr &e) { Visit(e); },
                [this](const Var &v) { used_->insert(v); });
          }
          return StmtExprVisitor::Visit_(op);
        }

      private:
        VarSet *used_;
      };
      auto collector = ffi::make_object<UsedVarCollector>(&used);
      collector->Visit(stmt);
    };
    collect_used(body);

    auto active = [&](const Var &storage, int p) {
      auto it = projector.vars_[p].find(storage);
      return it != projector.vars_[p].end() && used.count(it->second);
    };

    // Walk tensor_allocs from back to front so a surviving decl_tensor view
    // keeps its backing alloc_tensor storage marked active/used.
    std::vector<Stmt> alloc_stmts_rev;
    alloc_stmts_rev.reserve(scheduled.metadata.tensor_allocs.size());
    for (auto it = scheduled.metadata.tensor_allocs.rbegin();
         it != scheduled.metadata.tensor_allocs.rend(); ++it) {
      const Bind &alloc_bind = *it;
      TensorVar tv = alloc_bind->var.as_or_throw<TensorVar>();
      if (projector.Varies(tv)) {
        for (int p = projector.count_ - 1; p >= 0; --p) {
          TensorVar mapped_tv = projector.TensorVarFor(tv, p);
          if (used.count(mapped_tv)) {
            Expr mapped_val = Rewriter(&projector, p)(alloc_bind->value);
            mapped_val = subcore_detail::RewriteTensorProducerCallType(
                std::move(mapped_val), mapped_tv);
            Bind mapped_bind(mapped_tv, mapped_val, alloc_bind->loc);
            collect_used(mapped_bind);
            alloc_stmts_rev.push_back(std::move(mapped_bind));
          }
        }
      } else {
        collect_used(alloc_bind);
        alloc_stmts_rev.push_back(alloc_bind);
      }
    }

    ffi::Array<Stmt> combined_body;
    combined_body.reserve(alloc_stmts_rev.size() + 1);
    for (auto it = alloc_stmts_rev.rbegin(); it != alloc_stmts_rev.rend();
         ++it) {
      combined_body.push_back(*it);
    }
    if (const auto *seq = body.as<SeqStmtObj>()) {
      for (const Stmt &sub : seq->seq)
        combined_body.push_back(sub);
    } else if (!subcore_detail::IsEffectivelyEmptyStmt(body)) {
      combined_body.push_back(std::move(body));
    }

    RegionStmt result = root;
    RegionStmtObj *writer = result.CopyOnWrite();
    writer->body = SeqStmt(std::move(combined_body));

    ffi::Map<ffi::String, ffi::Any> annotations;
    for (const auto &[key, value] : root->attrs->dict) {
      if (key == kBufferAddresses) {
        BufferAddresses mapped;
        for (const auto &[storage, address] : ParseBufferAddresses(value)) {
          if (projector.varying_.count(storage)) {
            for (int p = 0; p < projector.count_; ++p)
              if (active(storage, p))
                mapped.Set(projector.VarFor(storage, p), address);
          } else {
            mapped.Set(storage, address);
          }
        }
        if (!mapped.empty())
          annotations.Set(key, mapped);
      } else if (auto versions = value.try_cast<BufferVersionMap>()) {
        BufferVersionMap mapped;
        for (const auto &[storage, versions_count] : versions.value()) {
          if (projector.varying_.count(storage)) {
            for (int p = 0; p < projector.count_; ++p)
              if (active(storage, p))
                mapped.Set(projector.VarFor(storage, p), versions_count);
          } else {
            mapped.Set(storage, versions_count);
          }
        }
        annotations.Set(key, mapped);
      } else if (auto layouts = value.try_cast<LayoutMap>()) {
        LayoutMap mapped;
        for (const auto &[buffer, layout] : layouts.value()) {
          if (projector.Varies(buffer)) {
            for (int p = 0; p < projector.count_; ++p)
              if (used.count(projector.TensorVarFor(buffer, p)) ||
                  (!projector.varying_.count(projector.StorageRoot(buffer)) &&
                   projector.buffers_[p].count(buffer)))
                mapped.Set(projector.TensorVarFor(buffer, p), layout);
          } else {
            mapped.Set(buffer, layout);
          }
        }
        annotations.Set(key, mapped);
      } else {
        annotations.Set(key, projector.ExpandAnnotation(key, value));
      }
    }
    AivStorageMap ub_sids;
    for (const auto &[storage, p] : projector.ub_sids_)
      if (used.count(storage))
        ub_sids.Set(storage, p);
    annotations.Set(kAivStorageMap, ub_sids);
    annotations.Set(kSplitSubcores, IntImm::Bool(true));
    writer->attrs = DictAttrs(std::move(annotations));
    return result;
  }

private:
  using VarSet =
      std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;
  using VarMap =
      std::unordered_map<Var, Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;
  using TensorVarMap =
      std::unordered_map<TensorVar, TensorVar, ffi::ObjectPtrHash,
                         ffi::ObjectPtrEqual>;
  using DeclCallMap =
      std::unordered_map<Var, Call, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;

  SubcoreProjector(Var sid, int count) : sid_(std::move(sid)), count_(count) {
    ICHECK(count == 1 || count == 2);
    varying_.insert(sid_);
  }

  Var StorageRoot(const Var &var) const {
    return ResolveTensorStorageRoot(var, storage_roots_);
  }

  bool Varies(const TaskNode *task) const {
    for (const Var &var : task->GetReadVars()) {
      if (varying_.count(var))
        return true;
      if (auto tv = var.as<TensorVar>(); tv && Varies(*tv))
        return true;
    }
    for (const Var &var : task->GetWriteVars()) {
      if (varying_.count(var))
        return true;
      if (auto tv = var.as<TensorVar>(); tv && Varies(*tv))
        return true;
    }
    for (const auto &regions :
         {task->GetReadRegions(), task->GetWriteRegions()})
      for (const TensorRegion &region : regions) {
        if (auto tv = region->source.as<TensorVar>()) {
          if (Varies(*tv) || (IsSharedBuffer(*tv) &&
                              !task->UsesPipe(ResourcePipe::kFixpipe)))
            return true;
        }
      }
    return task->UsesPipe(ResourcePipe::kVector) ||
           task->UsesPipe(ResourcePipe::kMTE3);
  }

  bool VariesExpr(const Expr &expr) const {
    class ExprVaryingDetector : public StmtExprVisitor {
    public:
      explicit ExprVaryingDetector(const SubcoreProjector *owner)
          : owner_(owner) {}

      bool varying{false};

      ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *op) final {
        Var var = ffi::GetRef<Var>(op);
        if (owner_->varying_.count(var) ||
            owner_->varying_.count(owner_->StorageRoot(var))) {
          varying = true;
          return ffi::VisitInterrupt{};
        }
        if (auto tv = var.as<TensorVar>()) {
          if (owner_->Varies(*tv)) {
            varying = true;
            return ffi::VisitInterrupt{};
          }
        }
        return std::nullopt;
      }

      ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
        tl::VisitCallAttrsWith(
            op->attrs,
            [this](const Expr &e) {
              if (!varying)
                Visit(e);
            },
            [this](const Var &v) {
              if (varying)
                return;
              if (owner_->varying_.count(v) ||
                  owner_->varying_.count(owner_->StorageRoot(v))) {
                varying = true;
              } else if (auto tv = v.as<TensorVar>()) {
                if (owner_->Varies(*tv))
                  varying = true;
              }
            });
        if (varying)
          return ffi::VisitInterrupt{};
        return StmtExprVisitor::Visit_(op);
      }

    private:
      const SubcoreProjector *owner_;
    };

    auto detector = ffi::make_object<ExprVaryingDetector>(this);
    detector->Visit(expr);
    return detector->varying;
  }

  bool Varies(const PrimExpr &expr) const { return VariesExpr(expr); }

  bool Varies(const TensorVar &tv) const {
    if (varying_.count(tv) || varying_.count(StorageRoot(tv)))
      return true;
    if (varies_true_cache_.count(tv.get()))
      return true;
    if (!active_varies_.insert(tv.get()).second)
      return false;
    struct ActiveGuard {
      std::unordered_set<const VarObj *> *set;
      const VarObj *key;
      ~ActiveGuard() { set->erase(key); }
    } active_guard{&active_varies_, tv.get()};

    auto record_true = [&]() {
      varies_true_cache_.insert(tv.get());
      return true;
    };

    if (auto it = decl_calls_.find(tv); it != decl_calls_.end()) {
      for (const Expr &arg : it->second->args) {
        if (auto dep_tv = arg.as<TensorVar>()) {
          if (Varies(*dep_tv))
            return record_true();
        } else if (VariesExpr(arg)) {
          return record_true();
        }
      }
      bool attr_varies = false;
      tl::VisitCallAttrsWith(
          it->second->attrs,
          [&](const Expr &e) {
            if (!attr_varies && VariesExpr(e))
              attr_varies = true;
          },
          [&](const Var &v) {
            if (attr_varies)
              return;
            if (varying_.count(v) || varying_.count(StorageRoot(v))) {
              attr_varies = true;
            } else if (auto dep_tv = v.as<TensorVar>()) {
              if (Varies(*dep_tv))
                attr_varies = true;
            }
          });
      if (attr_varies)
        return record_true();
    }
    if (const auto *tt = tv->ty.as<TensorTypeObj>()) {
      for (const PrimExpr &expr : tt->shape) {
        if (Varies(expr))
          return record_true();
      }
      if (tt->layout.has_value()) {
        if (auto tile = tt->layout.value().as<tirx::TileLayout>()) {
          for (const tirx::Iter &iter : tile.value()->shard) {
            if (Varies(iter->extent) || Varies(iter->stride))
              return record_true();
          }
          for (const tirx::Iter &iter : tile.value()->replica) {
            if (Varies(iter->extent) || Varies(iter->stride))
              return record_true();
          }
          for (const auto &[axis, offset_expr] : tile.value()->offset) {
            (void)axis;
            if (Varies(offset_expr))
              return record_true();
          }
        } else if (auto pattern = tirx::MatchShapeStridePattern(
                       ffi::GetRef<TensorType>(tt))) {
          for (const PrimExpr &expr : pattern.value().get<1>()) {
            if (Varies(expr))
              return record_true();
          }
          if (Varies(pattern.value().get<2>()))
            return record_true();
        }
      }
    }
    return false;
  }

  bool NeedsProjection(
      const std::vector<std::shared_ptr<IRStructure>> &nodes) const {
    // Uniform vector work can keep one shared body, including sid-dependent
    // addresses in software dual copies. Split when participation differs or
    // Cube needs a subcore-local value or UB destination. SS accesses also
    // need concrete subcore indices to distinguish independent shared words.
    class ControlVaryingDetector : public StmtExprVisitor {
    public:
      explicit ControlVaryingDetector(const SubcoreProjector *owner)
          : owner_(owner) {}

      bool varying_control{false};

      ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj *op) final {
        if (owner_->Varies(op->condition)) {
          varying_control = true;
          return ffi::VisitInterrupt{};
        }
        return StmtExprVisitor::Visit_(op);
      }

      ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
        if (owner_->Varies(op->begin) || owner_->Varies(op->end) ||
            owner_->Varies(op->step)) {
          varying_control = true;
          return ffi::VisitInterrupt{};
        }
        return StmtExprVisitor::Visit_(op);
      }

    private:
      const SubcoreProjector *owner_;
    };

    for (const auto &node : nodes) {
      const TaskNode *task =
          node->IsTask()
              ? static_cast<const TaskNode *>(node.get())
              : static_cast<const ControlNode *>(node.get())->task.get();
      auto detector = ffi::make_object<ControlVaryingDetector>(this);
      detector->Visit(WrapScheduledGuards(task->stmt, node->GetGuards()));
      if (detector->varying_control)
        return true;
      if (Varies(task) && !task->UsesPipe(ResourcePipe::kVector) &&
          !task->UsesPipe(ResourcePipe::kMTE3)) {
        if (task->UsesPipe(ResourcePipe::kCube) ||
            task->UsesPipe(ResourcePipe::kMTE1) ||
            task->UsesPipe(ResourcePipe::kFixpipe))
          return true;
        for (const auto &regions :
             {task->GetReadRegions(), task->GetWriteRegions()})
          for (const TensorRegion &region : regions)
            if (auto tv = region->source.as<TensorVar>())
              if (IsSSBuffer(*tv) || IsL1Buffer(*tv) || IsL0ABuffer(*tv) ||
                  IsL0BBuffer(*tv) || IsL0CBuffer(*tv))
                return true;
      }
      if (node->IsControl() &&
          NeedsProjection(
              static_cast<const ControlNode *>(node.get())->children))
        return true;
    }
    return false;
  }

  void
  FindVaryingValues(const std::vector<std::shared_ptr<IRStructure>> &tree) {
    class CopyDetector : public StmtExprVisitor {
    public:
      explicit CopyDetector(SubcoreProjector *owner, TaskNode *task)
          : owner_(owner), task_(task) {}

      ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
        if (IsAscendCopyCall(op)) {
          AscendCopy copy(op->args, tl::GetCallAnnotations(op));
          if (IsL0CBuffer(copy->src) && IsSharedBuffer(copy->dst) &&
              copy->dual_dst_ctl != 0) {
            // Hardware dual destinations share an offset and a generation.
            // Keep this UB allocation common to both address spaces and keep
            // the Fixpipe instruction intact (including partial fractals).
            owner_->dual_storages_.insert(owner_->StorageRoot(copy->dst));
            owner_->dual_tasks_.insert(task_);
          }
        }
        return StmtExprVisitor::Visit_(op);
      }

    private:
      SubcoreProjector *owner_;
      TaskNode *task_;
    };

    std::vector<TaskNode *> tasks;
    CollectAllTaskNodes(tree, tasks);
    for (TaskNode *task : tasks) {
      auto detector = ffi::make_object<CopyDetector>(this, task);
      detector->Visit(task->stmt);
    }
    for (TaskNode *task : tasks) {
      for (const auto &regions :
           {task->GetReadRegions(), task->GetWriteRegions()})
        for (const TensorRegion &region : regions) {
          if (auto tv = region->source.as<TensorVar>()) {
            Var root = StorageRoot(*tv);
            if (IsSharedBuffer(*tv) && !dual_storages_.count(root))
              varying_.insert(root);
          }
        }
    }
    bool changed = true;
    while (changed) {
      changed = false;
      for (TaskNode *task : tasks) {
        bool varying = Varies(task);
        for (const IRStructure *parent = task->GetParent(); parent;
             parent = parent->GetParent())
          varying |=
              Varies(static_cast<const ControlNode *>(parent)->task.get());
        if (!varying)
          continue;
        for (const Var &var : task->GetWriteVars())
          changed |= varying_.insert(var).second;
        for (const TensorRegion &region : task->GetWriteRegions())
          if (IsRegisterRegion(region))
            changed |=
                varying_.insert(StorageRoot(region->source.as_or_throw<Var>()))
                    .second;
      }
    }
  }

  Var VarFor(const Var &var, int p) {
    if (auto tv = var.as<TensorVar>())
      return TensorVarFor(*tv, p);
    if (!varying_.count(var))
      return var;
    auto it = vars_[p].find(var);
    if (it != vars_[p].end())
      return it->second;
    Var result = var.CopyWithSuffix("_aiv" + std::to_string(p));
    vars_[p].emplace(var, result);
    // Enclosing controls revisit projected children. Keep the same identity
    // when their loop binders are encountered again on this subcore.
    vars_[p].emplace(result, result);
    return result;
  }

  TensorVar TensorVarFor(const TensorVar &tv, int p) {
    auto it = buffers_[p].find(tv);
    if (it != buffers_[p].end())
      return it->second;
    if (!Varies(tv))
      return tv;
    // Views can depend on sid even when their underlying storage is common.
    // Use the same projection for definitions, accesses, and metadata keys.
    Rewriter rewriter(this, p);
    AnalyzerContext analyzer;
    auto rewrite = [&](const PrimExpr &expr) {
      return analyzer.Simplify(rewriter(expr));
    };
    TensorType tt = tv.ty();
    ffi::Array<PrimExpr> new_shape = tt->shape.Map(rewrite);
    ffi::Optional<tirx::Layout> new_layout = tt->layout;
    if (tt->layout.has_value()) {
      if (auto tile = tt->layout.value().as<tirx::TileLayout>()) {
        ffi::Array<tirx::Iter> new_shard;
        new_shard.reserve(tile.value()->shard.size());
        for (const tirx::Iter &iter : tile.value()->shard) {
          new_shard.push_back(tirx::Iter(rewrite(iter->extent),
                                         rewrite(iter->stride), iter->axis));
        }
        ffi::Array<tirx::Iter> new_replica;
        new_replica.reserve(tile.value()->replica.size());
        for (const tirx::Iter &iter : tile.value()->replica) {
          new_replica.push_back(tirx::Iter(rewrite(iter->extent),
                                           rewrite(iter->stride), iter->axis));
        }
        ffi::Map<tirx::Axis, PrimExpr> new_offset;
        for (const auto &[axis, offset_expr] : tile.value()->offset)
          new_offset.Set(axis, rewrite(offset_expr));
        new_layout = tirx::TileLayout(std::move(new_shard),
                                      std::move(new_replica),
                                      std::move(new_offset));
      }
    }
    TensorType new_ty(std::move(new_shape), tt->dtype, tt->scope,
                      tt->data_alignment, std::move(new_layout), tt->loc);
    TensorVar result(tv->name + "_aiv" + std::to_string(p), std::move(new_ty),
                     tv->loc);
    buffers_[p].emplace(tv, result);
    // A projected view may still depend on a projected loop binder.
    buffers_[p].emplace(result, result);
    vars_[p].emplace(tv, result);
    vars_[p].emplace(result, result);
    if (auto sr_it = storage_roots_.find(tv); sr_it != storage_roots_.end()) {
      Var mapped_root =
          sr_it->second.same_as(tv) ? Var(result) : VarFor(sr_it->second, p);
      storage_roots_.emplace(result, std::move(mapped_root));
    }
    if (IsSharedBuffer(tv) && varying_.count(StorageRoot(tv)))
      ub_sids_.Set(result, IntImm(PrimType::Int(32), p));
    return result;
  }

  static void VerifyReplayableFixpipeTask(const Stmt &body) {
    class EffectDetector : public StmtExprVisitor {
    public:
      bool external_effect{false};

      ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
        if (!IsRegisterRegion(
                TensorRegion(op->dest, {}, TensorRegionType()))) {
          external_effect = true;
          return ffi::VisitInterrupt{};
        }
        return StmtExprVisitor::Visit_(op);
      }

      ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
        if (IsAscendCopyCall(op)) {
          AscendCopy copy(op->args, tl::GetCallAnnotations(op));
          if (!IsL0CBuffer(copy->src) || !IsSharedBuffer(copy->dst)) {
            external_effect = true;
            return ffi::VisitInterrupt{};
          }
        } else if (SideEffect(ffi::GetRef<Call>(op)) >
                   CallEffectKind::kReadState) {
          external_effect = true;
          return ffi::VisitInterrupt{};
        }
        return StmtExprVisitor::Visit_(op);
      }
    };

    auto detector = ffi::make_object<EffectDetector>();
    detector->Visit(body);
    ICHECK(!detector->external_effect)
        << "Fixpipe routing in a projected T.Task with external side effects "
           "is not supported: projection may repeat those effects. Move the "
           "side effects into a separate T.Task and snapshot any dynamic "
           "route before the Fixpipe task";
  }

  void VerifyProjectedFixpipeTasks(const Stmt &body) const {
    std::unordered_map<int, std::vector<RegionStmt>> projections;
    class TaskCollector : public StmtExprVisitor {
    public:
      TaskCollector(
          const std::unordered_set<int> &replay_origins,
          std::unordered_map<int, std::vector<RegionStmt>> *projections_out)
          : replay_origins_(replay_origins), projections_(projections_out) {}

      ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
        ffi::Any payload = GetTaskMarkerPayload(op);
        if (payload.type_index() != ffi::TypeIndex::kTVMFFINone) {
          auto metadata = task_metadata_detail::CopyTaskMetadata(payload);
          if (auto origin = metadata.Get("subcore_origin")) {
            int origin_id = static_cast<int>(
                task_metadata_detail::RequireConstantTaskMetadataInt(
                    origin.value(), "subcore_origin"));
            if (replay_origins_.count(origin_id)) {
              (*projections_)[origin_id].push_back(
                  ffi::GetRef<RegionStmt>(op));
            }
          }
        }
        return StmtExprVisitor::Visit_(op);
      }

    private:
      const std::unordered_set<int> &replay_origins_;
      std::unordered_map<int, std::vector<RegionStmt>> *projections_;
    };

    auto collector =
        ffi::make_object<TaskCollector>(replay_check_origins_, &projections);
    collector->Visit(body);
    // An enclosing projected loop may rewrite a task once per recursive call.
    // Count surviving copies across the complete tree, after outer guards have
    // removed inactive branches, rather than within one RewriteList call.
    for (const auto &[origin, tasks] : projections) {
      (void)origin;
      if (tasks.size() > 1)
        for (const RegionStmt &task : tasks)
          VerifyReplayableFixpipeTask(task);
    }
  }

  class Rewriter {
  public:
    Rewriter(SubcoreProjector *owner, int p, bool allow_constants = true)
        : impl_(ffi::make_object<Impl>(owner, p, allow_constants)) {}

    Stmt operator()(const Stmt &stmt) {
      return impl_->Mutate(stmt, ffi::InplaceMode::kDisallow)
          .ValueOrUnchanged(stmt);
    }

    Expr operator()(const Expr &expr) {
      return impl_->Mutate(expr, ffi::InplaceMode::kDisallow)
          .ValueOrUnchanged(expr);
    }

    PrimExpr operator()(const PrimExpr &expr) {
      return impl_->Mutate(expr, ffi::InplaceMode::kDisallow)
          .ValueOrUnchanged(expr);
    }

    bool HasLocalCopyGuard() const { return impl_->HasLocalCopyGuard(); }
    bool CanReplayFixpipe() const { return impl_->CanReplayFixpipe(); }
    PrimExpr ActiveGuard() const { return impl_->active_; }
    bool HasCopyTarget() const { return impl_->HasCopyTarget(); }
    void SeedLocalVars(const VarSet &vars) { impl_->SeedLocalVars(vars); }
    const VarSet &LocalVars() const { return impl_->LocalVars(); }

    ffi::Any RewriteMetadata(const ffi::Any &value) {
      return impl_->RewriteMetadata(value);
    }

  private:
    class Impl : public StmtExprMutator {
    public:
      using StmtExprMutator::Mutate;
      using StmtExprMutator::Mutate_;

      Impl(SubcoreProjector *owner, int p, bool allow_constants)
          : owner_(owner), p_(p), conditional_depth_(allow_constants ? 0 : 1) {}

      bool HasLocalCopyGuard() const { return has_local_copy_guard_; }

      bool CanReplayFixpipe() const {
        return has_varying_copy_route_ || has_local_copy_guard_;
      }

      bool HasCopyTarget() const { return copy_target_.has_value(); }

      void SeedLocalVars(const VarSet &vars) {
        local_vars_.insert(vars.begin(), vars.end());
      }

      const VarSet &LocalVars() const { return local_vars_; }

      ffi::Any RewriteMetadata(const ffi::Any &value) {
        if (auto tv = value.try_cast<TensorVar>())
          return owner_->TensorVarFor(tv.value(), p_);
        if (auto region = value.try_cast<TensorRegion>()) {
          Expr src = region.value()->source;
          if (auto tv = src.as<TensorVar>()) {
            src = owner_->TensorVarFor(*tv, p_);
          } else if (auto v = src.as<Var>()) {
            src = owner_->VarFor(*v, p_);
          }
          ffi::Array<Range> ranges;
          ranges.reserve(region.value()->region.size());
          for (const Range &r : region.value()->region) {
            ranges.push_back(Range::FromMinExtent(MutatePrim(r->begin),
                                                  MutatePrim(r->extent)));
          }
          return TensorRegion(std::move(src), std::move(ranges),
                              region.value()->ty, region.value()->loc);
        }
        if (auto expr = value.try_cast<PrimExpr>())
          return MutatePrim(expr.value());
        if (auto var = value.try_cast<Var>())
          return owner_->VarFor(var.value(), p_);
        if (auto array = value.try_cast<ffi::Array<ffi::Any>>()) {
          ffi::Array<ffi::Any> result;
          for (const ffi::Any &entry : array.value())
            result.push_back(RewriteMetadata(entry));
          return result;
        }
        if (auto map = value.try_cast<ffi::Map<ffi::Any, ffi::Any>>()) {
          ffi::Map<ffi::Any, ffi::Any> result;
          for (const auto &[key, entry] : map.value())
            result.Set(RewriteMetadata(key), RewriteMetadata(entry));
          return result;
        }
        return value;
      }

      PrimExpr active_{IntImm::Bool(true)};

    private:
      struct PerCoreRouting {
        PrimExpr path{IntImm::Bool(true)};
        PrimExpr active{IntImm::Bool(false)};
        bool routed{false};
        bool replays_fixpipe{false};
      };

      PrimExpr MutatePrim(const PrimExpr &expr) {
        return Mutate(expr, ffi::InplaceMode::kDisallow)
            .ValueOrUnchanged(expr);
      }

      Stmt MutateStmtRec(const Stmt &stmt, ffi::InplaceMode inplace_mode) {
        return Mutate(stmt, inplace_mode).ValueOrUnchanged(stmt);
      }

      PrimExpr GetPerCoreActiveGuard(const RegionStmt &task, PrimExpr active) {
        ffi::Map<Var, PrimExpr> bindings;
        VarSet locals;

        class ActiveGuardScanner : public StmtExprVisitor {
        public:
          ActiveGuardScanner(ffi::Map<Var, PrimExpr> *bindings_out,
                             VarSet *locals_out)
              : bindings_(bindings_out), locals_(locals_out) {}

          ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
            locals_->insert(op->var);
            return StmtExprVisitor::Visit_(op);
          }

          ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
            locals_->insert(op->var);
            if (auto pe = op->value.as<PrimExpr>()) {
              PrimExpr value = tl::SubstituteMap(pe.value(), *bindings_);
              bool immutable = SideEffect(Expr(value)) <=
                               CallEffectKind::kReadState;
              class LoadChecker : public StmtExprVisitor {
              public:
                bool has_load{false};
                ffi::Optional<ffi::VisitInterrupt>
                Visit_(const TensorLoadObj *) final {
                  has_load = true;
                  return ffi::VisitInterrupt{};
                }
              };
              auto checker = ffi::make_object<LoadChecker>();
              checker->Visit(value);
              if (immutable && !checker->has_load)
                bindings_->Set(op->var, value);
            }
            return StmtExprVisitor::Visit_(op);
          }

        private:
          ffi::Map<Var, PrimExpr> *bindings_;
          VarSet *locals_;
        };

        auto scanner = ffi::make_object<ActiveGuardScanner>(&bindings, &locals);
        scanner->Visit(task->body);
        // Condition snapshots belong inside PerCoreTask. Expand only immutable
        // bindings when exposing the selected candidates to outer
        // synchronization.
        active = analyzer_.Simplify(tl::SubstituteMap(active, bindings));
        bool available =
            SideEffect(Expr(active)) <= CallEffectKind::kReadState;
        class AvailabilityChecker : public StmtExprVisitor {
        public:
          explicit AvailabilityChecker(const VarSet &locals)
              : locals_(locals) {}
          bool available{true};

          ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *op) final {
            if (locals_.count(ffi::GetRef<Var>(op))) {
              available = false;
              return ffi::VisitInterrupt{};
            }
            return std::nullopt;
          }

          ffi::Optional<ffi::VisitInterrupt>
          Visit_(const TensorLoadObj *) final {
            available = false;
            return ffi::VisitInterrupt{};
          }

        private:
          const VarSet &locals_;
        };
        auto avail_checker = ffi::make_object<AvailabilityChecker>(locals);
        avail_checker->Visit(active);
        available &= avail_checker->available;
        ICHECK(available)
            << "Cannot project PerCoreTask Fixpipe routing: candidate dispatch "
               "must use immutable values available before PerCoreTask. Move "
               "the dispatch and route computation outside PerCoreTask";
        return active;
      }

      Stmt RewritePerCoreCandidate(const RegionStmt &task) {
        ffi::Any payload = GetTaskMarkerPayload(task.get());
        auto metadata = task_metadata_detail::CopyTaskMetadata(payload);
        auto origin = metadata.Get("subcore_origin");
        int origin_id;
        if (origin) {
          origin_id = static_cast<int>(
              task_metadata_detail::RequireConstantTaskMetadataInt(
                  origin.value(), "subcore_origin"));
        } else {
          auto [it, inserted] =
              owner_->candidate_origins_.emplace(task, owner_->next_origin_);
          if (inserted)
            ++owner_->next_origin_;
          origin_id = it->second;
          metadata.Set("subcore_origin", IntImm(PrimType::Int(32), origin_id));
        }
        RegionStmt marked = task;
        ffi::Map<ffi::String, ffi::Any> new_dict = marked->attrs->dict;
        new_dict.Set(tl::attr::kAscendTask, std::move(metadata));
        marked.CopyOnWrite()->attrs = DictAttrs(std::move(new_dict));
        // Each candidate is its own atomic task. Neither the routing target nor
        // its guard may leak into a sibling candidate's rewrite.
        Rewriter rewriter(owner_, p_, conditional_depth_ == 0);
        rewriter.SeedLocalVars(local_vars_);
        Stmt body = rewriter(Stmt(marked));
        local_vars_.insert(rewriter.LocalVars().begin(),
                           rewriter.LocalVars().end());
        PrimExpr active = analyzer_.Simplify(rewriter.ActiveGuard());
        bool has_access = HasTaskBufferAccess(task->body);
        if (has_access) {
          per_core_->active = per_core_->active || (per_core_->path && active);
          per_core_->routed |= !prim::IsOne(active);
        }
        has_local_copy_guard_ |= rewriter.HasLocalCopyGuard();
        per_core_->replays_fixpipe |= rewriter.CanReplayFixpipe();
        // An enclosing loop can revisit an already projected candidate. Its
        // explicit route now names p_, while the original guard is outside it.
        // Ordinary AIV candidates execute on distinct physical subcores; only
        // Fixpipe candidates can replay their effects on the same AIC.
        if (rewriter.CanReplayFixpipe() ||
            (!origin && rewriter.HasCopyTarget() && prim::IsOne(active)))
          owner_->replay_check_origins_.insert(origin_id);
        if (prim::IsZero(active))
          return Evaluate(0);
        return prim::IsOne(active) ? body : If(active, SeqStmt(body));
      }

      ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                     ffi::InplaceMode inplace_mode) final {
        // Each projected loop needs its own binder, even with uniform bounds.
        owner_->varying_.insert(op->var);
        PrimVar loop_var = owner_->VarFor(op->var, p_).as_or_throw<PrimVar>();
        local_vars_.insert(loop_var);
        For loop = StmtExprMutator::Mutate_(op, inplace_mode)
                       .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                       .as_or_throw<For>();
        if (subcore_detail::IsEffectivelyEmptyStmt(loop->body))
          return Stmt(Evaluate(0));
        ForObj *cow = loop.CopyOnWrite();
        cow->var = loop_var;
        cow->annotations = RewriteMetadata(op->annotations)
                               .cast<ffi::Map<ffi::String, ffi::Any>>();
        return Stmt(std::move(loop));
      }

      ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                     ffi::InplaceMode inplace_mode) final {
        if (op->op.same_as(tl::region_op::code_block())) {
          if (per_core_ && op->attrs->dict.count(tl::attr::kAscendTask))
            return RewritePerCoreCandidate(ffi::GetRef<RegionStmt>(op));
          bool is_per_core =
              op->attrs->dict.count(tl::attr::kAscendPerCoreTask) > 0;
          bool is_task = op->attrs->dict.count(tl::attr::kAscendTask) > 0;
          RegionStmt region{ffi::UnsafeInit{}};
          if (is_per_core) {
            ICHECK(per_core_ == nullptr);
            PerCoreRouting routing;
            per_core_ = &routing;
            region = StmtExprMutator::Mutate_(op, inplace_mode)
                         .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                         .as_or_throw<RegionStmt>();
            per_core_ = nullptr;
            // Subcore-dependent and task-local routes can execute the group
            // more than once on AIC. Its explicit synchronization is a single
            // protocol whose participation and execution counts must not follow
            // that replay.
            ICHECK(owner_->count_ == 1 || !routing.replays_fixpipe ||
                   !HasCrossCoreSync(region->body))
                << "Subcore projection of T.PerCoreTask with explicit "
                   "synchronization and subcore-dependent or task-local "
                   "Fixpipe routing is not supported: projection may change "
                   "the synchronization participation or execution counts. "
                   "Move it outside T.PerCoreTask, or compute each explicit "
                   "sub_blockid before T.PerCoreTask using subcore-uniform "
                   "values";
            if (routing.routed)
              active_ = active_ && GetPerCoreActiveGuard(region, routing.active);
          } else {
            region = StmtExprMutator::Mutate_(op, inplace_mode)
                         .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                         .as_or_throw<RegionStmt>();
          }
          // Projection can remove a condition inside an assumption/attribute
          // guard. Do not leave a schedule unit whose guarded payload is empty.
          if (subcore_detail::IsEffectivelyEmptyStmt(region->body))
            return Stmt(Evaluate(0));
          ffi::Map<ffi::String, ffi::Any> new_attrs =
              RewriteMetadata(op->attrs->dict)
                  .cast<ffi::Map<ffi::String, ffi::Any>>();
          if (is_task || is_per_core) {
            ffi::String attr_key = is_per_core ? tl::attr::kAscendPerCoreTask
                                               : tl::attr::kAscendTask;
            auto metadata = task_metadata_detail::CopyTaskMetadata(
                new_attrs.Get(attr_key).value_or(ffi::Any()));
            metadata.Set("subcore", IntImm(PrimType::Int(32), p_));
            new_attrs.Set(attr_key, std::move(metadata));
          }
          region.CopyOnWrite()->attrs = DictAttrs(std::move(new_attrs));
          return Stmt(std::move(region));
        }

        RegionStmt region = StmtExprMutator::Mutate_(op, inplace_mode)
                                .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                                .as_or_throw<RegionStmt>();
        if (subcore_detail::IsEffectivelyEmptyStmt(region->body))
          return Stmt(Evaluate(0));
        ffi::Map<ffi::String, ffi::Any> new_attrs =
            RewriteMetadata(op->attrs->dict)
                .cast<ffi::Map<ffi::String, ffi::Any>>();
        region.CopyOnWrite()->attrs = DictAttrs(std::move(new_attrs));
        return Stmt(std::move(region));
      }

      ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                     ffi::InplaceMode inplace_mode) final {
        (void)inplace_mode;
        Var var = ffi::GetRef<Var>(op);
        if (auto tv = var.as<TensorVar>())
          return Expr(owner_->TensorVarFor(*tv, p_));
        if (def_region_kind() != kTVMFFIDefRegionKindNone)
          return Expr(owner_->VarFor(var, p_));
        if (var.same_as(owner_->sid_))
          return Expr(IntImm(var->ty.as_or_throw<PrimType>(), p_));
        Var mapped = owner_->VarFor(var, p_);
        if (auto constant = owner_->constants_.Get(mapped))
          return Expr(constant.value());
        return Expr(mapped);
      }

      ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                     ffi::InplaceMode inplace_mode) final {
        if (auto tv = op->var.as<TensorVar>()) {
          TensorVar mapped_tv = owner_->TensorVarFor(*tv, p_);
          Expr mapped_val =
              Mutate(op->value, inplace_mode).ValueOrUnchanged(op->value);
          mapped_val = subcore_detail::RewriteTensorProducerCallType(
              std::move(mapped_val), mapped_tv);
          return Stmt(Bind(mapped_tv, mapped_val, op->loc));
        }
        Var var = owner_->VarFor(op->var, p_);
        local_vars_.insert(var);
        Expr mapped_val =
            Mutate(op->value, inplace_mode).ValueOrUnchanged(op->value);
        if (auto pe = mapped_val.as<PrimExpr>()) {
          PrimExpr value = analyzer_.Simplify(pe.value());
          if (conditional_depth_ == 0 && value.as<IntImmObj>())
            owner_->constants_.Set(var, value);
          return Stmt(Bind(var, value, op->loc));
        }
        return Stmt(Bind(var, mapped_val, op->loc));
      }

      ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                                     ffi::InplaceMode inplace_mode) final {
        ffi::Array<Stmt> statements;
        for (const Stmt &statement : op->seq) {
          Stmt rewritten = MutateStmtRec(statement, inplace_mode);
          if (!subcore_detail::IsNoOpStmt(rewritten))
            statements.push_back(std::move(rewritten));
        }
        if (std::all_of(statements.begin(), statements.end(),
                        subcore_detail::IsEffectivelyEmptyStmt)) {
          return Stmt(Evaluate(0));
        }
        return subcore_detail::FlattenStmts(std::move(statements));
      }

      ffi::UnchangedOr<Stmt> Mutate_(const IfObj *op,
                                     ffi::InplaceMode inplace_mode) final {
        PrimExpr condition = analyzer_.Simplify(MutatePrim(op->condition));
        if (prim::IsOne(condition))
          return MutateStmtRec(op->then_case, inplace_mode);
        if (prim::IsZero(condition))
          return op->else_case.has_value()
                     ? MutateStmtRec(op->else_case.value(), inplace_mode)
                     : Stmt(Evaluate(0));
        PrimExpr path = per_core_ ? per_core_->path : IntImm::Bool(true);
        if (per_core_)
          per_core_->path = path && condition;
        ++conditional_depth_;
        Stmt then_case = MutateStmtRec(op->then_case, inplace_mode);
        if (per_core_)
          per_core_->path = path && !condition;
        ffi::Optional<Stmt> else_case =
            op->else_case.has_value()
                ? ffi::Optional<Stmt>(
                      MutateStmtRec(op->else_case.value(), inplace_mode))
                : std::nullopt;
        --conditional_depth_;
        if (per_core_)
          per_core_->path = path;
        if (subcore_detail::IsEffectivelyEmptyStmt(then_case) &&
            (!else_case.has_value() ||
             subcore_detail::IsEffectivelyEmptyStmt(else_case.value())))
          return Stmt(Evaluate(0));
        if (subcore_detail::IsEffectivelyEmptyStmt(then_case))
          return Stmt(
              If(!condition, SeqStmt(else_case.value()), std::nullopt, op->loc));
        if (else_case.has_value() &&
            subcore_detail::IsEffectivelyEmptyStmt(else_case.value()))
          else_case = std::nullopt;
        return Stmt(If(
            condition, SeqStmt(then_case),
            else_case.has_value() ? ffi::Optional<SeqStmt>(SeqStmt(*else_case))
                                  : std::nullopt,
            op->loc));
      }

      ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                     ffi::InplaceMode inplace_mode) final {
        auto base = StmtExprMutator::Mutate_(op, inplace_mode);
        return tl::MutateCallWithAttrs(
            std::move(base), op,
            [this, inplace_mode](const Expr &e) {
              return Mutate(e, inplace_mode).ValueOrUnchanged(e);
            },
            [this](const Var &v) -> ffi::Optional<Var> {
              return owner_->VarFor(v, p_);
            });
      }

      ffi::UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                                     ffi::InplaceMode inplace_mode) final {
        Expr source_value = op->value;
        Evaluate statement = StmtExprMutator::Mutate_(op, inplace_mode)
                                 .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                                 .as_or_throw<Evaluate>();
        const auto *call_node = statement->value.as<CallObj>();
        if (!call_node || !IsAscendCopyCall(call_node))
          return Stmt(std::move(statement));
        Call call = ffi::GetRef<Call>(call_node);
        AscendCopy copy(call->args, tl::GetCallAnnotations(call.get()));
        if (!IsL0CBuffer(copy->src) || !IsSharedBuffer(copy->dst))
          return Stmt(std::move(statement));
        // AIC executes this task, while its UB destination is owned by p.
        ICHECK_EQ(copy->dual_dst_ctl, 0);
        ffi::Map<ffi::String, ffi::Any> annotations =
            tl::GetCallAnnotations(call.get());
        PrimExpr target = IntImm(PrimType::Int(32), p_);
        if (auto explicit_sid = annotations.Get("sub_blockid"))
          target = explicit_sid.value().cast<PrimExpr>();
        // Keep a single routing target for each projected atomic task.
        if (copy_target_.has_value()) {
          ICHECK(analyzer_.CanProveEqual(target, copy_target_.value()))
              << "Projected Fixpipe copies in one T.Task must use the same "
                 "sub_blockid; put copies with different destinations in "
                 "separate T.Task scopes";
        }
        copy_target_ = target;
        annotations.Set("sub_blockid", IntImm(PrimType::Int(32), p_));
        call.CopyOnWrite()->attrs = DictAttrs(std::move(annotations));
        statement.CopyOnWrite()->value = call;
        Call source = source_value.as_or_throw<Call>();
        if (auto origin = owner_->copy_origins_.find(source);
            origin != owner_->copy_origins_.end())
          source = origin->second;
        // Classify the original route: projection can turn sid and its aliases
        // into constants even though multiple copies execute on the same AIC.
        auto source_anns = tl::GetCallAnnotations(source.get());
        auto source_route = source_anns.Get("sub_blockid");
        has_varying_copy_route_ |=
            !source_route ||
            owner_->Varies(source_route.value().cast<PrimExpr>());
        owner_->copy_origins_.emplace(call, std::move(source));

        PrimExpr condition = analyzer_.Simplify(target == p_);
        bool task_local =
            SideEffect(Expr(condition)) > CallEffectKind::kReadState;
        class LocalOrLoadDetector : public StmtExprVisitor {
        public:
          explicit LocalOrLoadDetector(const VarSet &locals)
              : locals_(locals) {}
          bool task_local{false};

          ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *v) final {
            if (locals_.count(ffi::GetRef<Var>(v))) {
              task_local = true;
              return ffi::VisitInterrupt{};
            }
            return std::nullopt;
          }

          ffi::Optional<ffi::VisitInterrupt>
          Visit_(const TensorLoadObj *) final {
            task_local = true;
            return ffi::VisitInterrupt{};
          }

        private:
          const VarSet &locals_;
        };
        auto detector = ffi::make_object<LocalOrLoadDetector>(local_vars_);
        detector->Visit(condition);
        task_local |= detector->task_local;
        // Task-local definitions must dominate the route test. Mutable loads
        // also stay at the copy site so earlier task writes remain visible.
        if (task_local) {
          has_local_copy_guard_ = true;
          return Stmt(
              If(condition, SeqStmt(statement), std::nullopt, op->loc));
        }
        active_ = active_ && condition;
        return Stmt(std::move(statement));
      }

      SubcoreProjector *owner_;
      int p_;
      int conditional_depth_;
      PerCoreRouting *per_core_{nullptr};
      VarSet local_vars_;
      ffi::Optional<PrimExpr> copy_target_;
      bool has_varying_copy_route_{false};
      bool has_local_copy_guard_{false};
      AnalyzerContext analyzer_;
    };

    ffi::ObjectPtr<Impl> impl_;
  };

  bool Varies(const ffi::Any &value) const {
    if (auto tv = value.try_cast<TensorVar>())
      return Varies(tv.value());
    if (auto var = value.try_cast<Var>())
      return varying_.count(var.value()) ||
             varying_.count(StorageRoot(var.value()));
    if (auto reg = value.try_cast<TensorRegion>()) {
      if (auto tv = reg.value()->source.as<TensorVar>())
        return Varies(tv.value());
    }
    return false;
  }

  ffi::Any ExpandAnnotation(const ffi::String &key, const ffi::Any &value) {
    if (key == "multi_buffer_eligible") {
      ffi::Array<ffi::Any> result;
      for (const ffi::Any &entry : value.cast<ffi::Array<ffi::Any>>()) {
        if (!Varies(entry)) {
          result.push_back(entry);
          continue;
        }
        for (int p = 0; p < count_; ++p)
          result.push_back(Rewriter(this, p).RewriteMetadata(entry));
      }
      return result;
    }
    if (key == "conflict_hint" || key == kRootConflictHints) {
      ffi::Array<ffi::Any> result;
      for (const ffi::Any &entry : value.cast<ffi::Array<ffi::Any>>())
        for (int p = 0; p < count_; ++p)
          result.push_back(Rewriter(this, p).RewriteMetadata(entry));
      return result;
    }
    if (auto map = value.try_cast<ffi::Map<ffi::Any, ffi::Any>>()) {
      ffi::Map<ffi::Any, ffi::Any> result;
      for (const auto &[storage, entry] : map.value()) {
        if (!Varies(storage)) {
          result.Set(storage, entry);
          continue;
        }
        for (int p = 0; p < count_; ++p) {
          Rewriter rewriter(this, p);
          result.Set(rewriter.RewriteMetadata(storage),
                     rewriter.RewriteMetadata(entry));
        }
      }
      return result;
    }
    return value;
  }

  Stmt RewriteList(const std::vector<std::shared_ptr<IRStructure>> &nodes,
                   int forced_sid, bool conditional_parent = false) {
    ffi::Array<Stmt> result;
    for (const auto &node : nodes) {
      const TaskNode *task =
          node->IsTask()
              ? static_cast<const TaskNode *>(node.get())
              : static_cast<const ControlNode *>(node.get())->task.get();
      bool project = forced_sid >= 0 || Varies(task);
      ICHECK(!project || !dual_tasks_.count(task))
          << "Hardware L0C dual_copy requires a subcore-uniform control path; "
             "use T.copy under if cond(sid) for independently selected AIV "
             "destinations";
      int begin = forced_sid >= 0 ? forced_sid : 0;
      int end = forced_sid >= 0 ? forced_sid + 1 : (project ? count_ : 1);
      auto [origin_it, inserted] = origins_.emplace(node.get(), next_origin_);
      if (inserted)
        ++next_origin_;
      int origin = origin_it->second;
      for (int p = begin; p < end; ++p) {
        Stmt body{ffi::UnsafeInit{}};
        if (node->IsTask()) {
          RegionStmt marker = task->stmt.as_or_throw<RegionStmt>();
          ffi::String attr_key =
              marker->attrs->dict.count(tl::attr::kAscendPerCoreTask)
                  ? tl::attr::kAscendPerCoreTask
                  : tl::attr::kAscendTask;
          ffi::Any payload = GetTaskMarkerPayload(marker.get());
          auto metadata = task_metadata_detail::CopyTaskMetadata(payload);
          if (project) {
            metadata.Set("subcore", IntImm(PrimType::Int(32), p));
            metadata.Set("subcore_origin", IntImm(PrimType::Int(32), origin));
          }
          ffi::Map<ffi::String, ffi::Any> new_dict = marker->attrs->dict;
          new_dict.Set(attr_key, std::move(metadata));
          RegionStmt updated = marker;
          updated.CopyOnWrite()->attrs = DictAttrs(std::move(new_dict));
          body = std::move(updated);
        } else {
          const auto *control = static_cast<const ControlNode *>(node.get());
          For loop = control->control;
          if (project)
            varying_.insert(loop->var);
          Stmt child_body = RewriteList(
              control->children, project ? p : -1,
              conditional_parent || node->HasConditions());
          loop.CopyOnWrite()->body = SeqStmt(std::move(child_body));
          if (!project) {
            ffi::Map<ffi::String, ffi::Any> annotations;
            for (const auto &[key, value] : loop->annotations)
              annotations.Set(key, ExpandAnnotation(key, value));
            loop.CopyOnWrite()->annotations = std::move(annotations);
          }
          body = std::move(loop);
        }
        body = WrapScheduledGuards(std::move(body), node->GetGuards());
        if (project) {
          Rewriter rewriter(this, p, !conditional_parent);
          body = rewriter(body);
          AnalyzerContext analyzer;
          PrimExpr active = analyzer.Simplify(rewriter.ActiveGuard());
          if (prim::IsZero(active))
            continue;
          if (node->IsTask() && rewriter.CanReplayFixpipe())
            replay_check_origins_.insert(origin);
          if (!prim::IsOne(active))
            body = If(active, SeqStmt(std::move(body)));
        }
        if (subcore_detail::IsEffectivelyEmptyStmt(body))
          continue;
        ffi::Map<ffi::String, ffi::Any> unit_attrs;
        unit_attrs.Set(
            attr::kScheduleUnit,
            ScheduleUnitMetadata{
                {kScheduleUnitStage,
                 IntImm(PrimType::Int(32), node->GetStage())}});
        result.push_back(RegionStmt(tl::region_op::code_block(), {}, {},
                                    DictAttrs(std::move(unit_attrs)),
                                    SeqStmt(std::move(body))));
      }
    }
    return subcore_detail::FlattenStmts(std::move(result));
  }

  Var sid_;
  int count_;
  int next_origin_{0};
  TensorStorageRootMap storage_roots_;
  DeclCallMap decl_calls_;
  std::unordered_map<const IRStructure *, int> origins_;
  std::unordered_map<RegionStmt, int, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      candidate_origins_;
  std::unordered_set<int> replay_check_origins_;
  std::unordered_map<Call, Call, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      copy_origins_;
  VarSet varying_;
  mutable std::unordered_set<const VarObj *> active_varies_;
  mutable std::unordered_set<const VarObj *> varies_true_cache_;
  VarSet dual_storages_;
  std::unordered_set<const TaskNode *> dual_tasks_;
  std::array<VarMap, 2> vars_;
  std::array<TensorVarMap, 2> buffers_;
  ffi::Map<Var, PrimExpr> constants_;
  AivStorageMap ub_sids_;
};

} // namespace ascend
} // namespace tl
} // namespace tvm
