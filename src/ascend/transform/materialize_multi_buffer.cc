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

/*! \file materialize_multi_buffer.cc
 *  \brief Lower prepared logical multi-buffer clocks to physical buffer
 *         versions after synchronization insertion.
 */

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/layout.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "./auto_schedule/ir_structure.h"
#include "./auto_schedule/kernel_rewriter.h"
#include "./auto_schedule/multi_buffer.h"
#include "./auto_schedule/scheduled_tir.h"
#include "ascend/transform/buffer_addresses.h"
#include "ascend/transform/buffer_alias.h"
#include "layout/layout.h"
#include "op/builtin.h"
#include "op/tl_ops.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ascend;
using ffi::GetRef;
using ffi::Map;

namespace {

PrimExpr BufferStoragePitch(const TensorVar &buffer) {
  TensorType tt = buffer.ty();
  if (auto pattern = tirx::MatchShapeStridePattern(tt)) {
    const auto &shape = pattern.value().get<0>();
    const auto &strides = pattern.value().get<1>();
    if (!strides.empty()) {
      return strides[0] * shape[0];
    }
  }
  PrimType index_dtype = tt->DefaultIndexType();
  PrimExpr pitch = tl::MakeConst(index_dtype, 1);
  for (const PrimExpr &extent : tt->shape) {
    pitch = pitch * extent;
  }
  return pitch;
}

PrimExpr BufferStoragePitchBits(const TensorVar &buffer) {
  PrimExpr pitch = BufferStoragePitch(buffer);
  int element_bits = buffer.dtype().bits() * buffer.dtype().lanes();
  return pitch *
         tl::MakeConst(pitch.ty().as_or_throw<PrimType>(), element_bits);
}

PrimExpr StoragePitchInElements(const PrimExpr &storage_pitch_bits,
                                const TensorVar &buffer) {
  int element_bits = buffer.dtype().bits() * buffer.dtype().lanes();
  PrimType pitch_ty = storage_pitch_bits.ty().as_or_throw<PrimType>();
  PrimExpr divisor = tl::MakeConst(pitch_ty, element_bits);
  AnalyzerContext analyzer;
  ICHECK(analyzer.CanProveEqual(tvm::indexmod(storage_pitch_bits, divisor),
                                tl::MakeZero(pitch_ty)))
      << "Automatic multi-buffer storage pitch " << storage_pitch_bits
      << " bits is not divisible by alias element width " << element_bits
      << " for buffer " << buffer->name;
  return analyzer.Simplify(tvm::indexdiv(storage_pitch_bits, divisor));
}

TensorVar CreateMultiVersionBuffer(const TensorVar &buffer, int num_versions,
                                   const PrimExpr &storage_pitch_bits) {
  TensorType tt = buffer.ty();
  auto pattern = tirx::MatchShapeStridePattern(tt);
  ICHECK(pattern.has_value())
      << "Automatic multi-buffer materialization requires strided layout for "
      << buffer->name;
  const ffi::Array<PrimExpr> &old_shape = pattern.value().get<0>();
  const ffi::Array<PrimExpr> &old_strides = pattern.value().get<1>();
  const PrimExpr &old_offset = pattern.value().get<2>();

  PrimType index_ty = tt->DefaultIndexType();
  PrimExpr ver_extent = tl::MakeConst(index_ty, num_versions);
  ffi::Array<PrimExpr> new_shape;
  new_shape.reserve(old_shape.size() + 1);
  new_shape.push_back(ver_extent);
  for (const PrimExpr &extent : old_shape) {
    new_shape.push_back(extent);
  }

  static const tirx::Axis memory_axis = tirx::Axis::Get("m");
  ffi::Array<tirx::Iter> shard;
  shard.reserve(old_shape.size() + 1);
  shard.push_back(tirx::Iter(ver_extent,
                             StoragePitchInElements(storage_pitch_bits, buffer),
                             memory_axis));
  for (size_t i = 0; i < old_shape.size(); ++i) {
    shard.push_back(tirx::Iter(old_shape[i], old_strides[i], memory_axis));
  }
  ffi::Map<tirx::Axis, PrimExpr> offset_map;
  if (!tl::IsConstInt(old_offset, 0)) {
    offset_map.Set(memory_axis, old_offset);
  }
  tirx::TileLayout new_layout(std::move(shard), {}, std::move(offset_map));
  TensorType new_ty(std::move(new_shape), tt->dtype, tt->scope,
                    tt->data_alignment, std::move(new_layout), tt->loc);
  return TensorVar(buffer->name, std::move(new_ty), buffer->loc);
}

class VersionedBufferRegistry {
public:
  VersionedBufferRegistry(const MultiBufferPlan &plan,
                          const RegionStmt &kernel_root) {
    for (const MultiBufferInfo &info : plan.Infos()) {
      if (info.NeedsVersionDimension())
        storage_versions_.emplace(info.storage, info.num_versions);
    }
    storage_roots_ = CollectTensorStorageRoots(kernel_root);
    CollectAllocationPitches(kernel_root);
    for (const MultiBufferInfo &info : plan.Infos()) {
      if (!info.NeedsVersionDimension())
        continue;
      ICHECK(storage_pitch_bits_.count(info.storage))
          << "Cannot find the physical allocation for automatic multi-buffer "
             "storage "
          << info.storage->name;
    }
  }

  const TensorStorageRootMap &StorageRoots() const { return storage_roots_; }

  Var RootOf(const TensorVar &buffer) const {
    return ResolveTensorStorageRoot(buffer, storage_roots_);
  }

  bool IsExpanded(const TensorVar &buffer) const {
    return expanded_buffers_.count(buffer) != 0;
  }

  TensorVar Resolve(const TensorVar &buffer) {
    if (expanded_buffers_.count(buffer))
      return buffer;
    auto exact = buffer_remap_.find(buffer);
    if (exact != buffer_remap_.end())
      return exact->second;
    Var root = RootOf(buffer);
    auto storage = storage_versions_.find(root);
    if (storage == storage_versions_.end())
      return buffer;
    TensorVar expanded = CreateMultiVersionBuffer(buffer, storage->second,
                                                  storage_pitch_bits_.at(root));
    buffer_remap_.emplace(buffer, expanded);
    expanded_buffers_.insert(expanded);
    storage_roots_.emplace(expanded, root);
    return expanded;
  }

private:
  void RegisterAllocation(const TensorVar &buffer) {
    Var root = RootOf(buffer);
    if (!storage_versions_.count(root))
      return;
    PrimExpr pitch_bits = BufferStoragePitchBits(buffer);
    auto [it, inserted] = storage_pitch_bits_.emplace(root, pitch_bits);
    ICHECK(inserted || ffi::StructuralEqual()(it->second, pitch_bits))
        << "Automatic multi-buffer storage " << root->name
        << " has inconsistent physical allocation pitches";
  }

  void CollectAllocationPitches(const RegionStmt &kernel_root) {
    class Collector : public StmtExprVisitor {
    public:
      explicit Collector(VersionedBufferRegistry *registry)
          : registry_(registry) {}

      Map<Var, PrimExpr> layout_pitch_bits;

    private:
      ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
        if (op->attrs.defined()) {
          if (auto value = op->attrs->dict.Get(attr::kLayoutMap)) {
            auto record = [&](const TensorVar &buffer, const Layout &layout) {
              Var root = registry_->RootOf(buffer);
              if (!registry_->storage_versions_.count(root) ||
                  layout.as<FragmentNode>())
                return;
              PrimExpr bits =
                  tl::MakeConst(buffer.ty()->DefaultIndexType(),
                                buffer.dtype().bits() * buffer.dtype().lanes());
              for (const PrimExpr &extent : layout->OutputShape())
                bits = bits * extent;
              AnalyzerContext analyzer;
              bits = analyzer.Simplify(bits);
              if (auto previous = layout_pitch_bits.Get(root)) {
                ICHECK(analyzer.CanProveEqual(previous.value(), bits))
                    << "Automatic multi-buffer storage " << root->name
                    << " has inconsistent layout storage pitches";
              }
              layout_pitch_bits.Set(root, bits);
            };
            if (auto lmap = value.value().try_cast<Map<TensorVar, Layout>>()) {
              for (const auto &[buffer, layout] : lmap.value())
                record(buffer, layout);
            } else if (auto vmap = value.value().try_cast<Map<Var, Layout>>()) {
              for (const auto &[var, layout] : vmap.value()) {
                if (auto tv = var.as<TensorVar>())
                  record(*tv, layout);
              }
            }
          }
        }
        return StmtExprVisitor::Visit_(op);
      }

      ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
        if (const auto *call = op->value.as<CallObj>()) {
          if (call->op.same_as(tirx::alloc_tensor_op())) {
            if (auto tv = op->var.as<TensorVar>()) {
              registry_->RegisterAllocation(*tv);
            }
          }
        }
        return StmtExprVisitor::Visit_(op);
      }

      VersionedBufferRegistry *registry_;
    };
    auto collector = ffi::make_object<Collector>(this);
    collector->Visit(kernel_root);
    // Layout lowering sizes the allocation from its physical output shape.
    // Ordinary views must use the same version pitch without inheriting the
    // annotated view's within-version index mapping.
    for (const auto &[storage, bits] : collector->layout_pitch_bits) {
      auto allocation = storage_pitch_bits_.find(storage);
      if (allocation != storage_pitch_bits_.end())
        allocation->second = bits;
    }
  }

  std::unordered_map<Var, int, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      storage_versions_;
  std::unordered_map<Var, PrimExpr, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      storage_pitch_bits_;
  TensorStorageRootMap storage_roots_;
  std::unordered_map<TensorVar, TensorVar, ffi::ObjectPtrHash,
                     ffi::ObjectPtrEqual>
      buffer_remap_;
  std::unordered_set<TensorVar, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      expanded_buffers_;
};

Expr RewriteDeclTensorPtrExpr(const Expr &expr,
                              VersionedBufferRegistry *buffers) {
  if (auto tv = expr.as<TensorVar>()) {
    TensorVar resolved = buffers->Resolve(*tv);
    return resolved.same_as(*tv) ? expr : Expr(resolved);
  }
  if (const auto *load = expr.as<TensorLoadObj>()) {
    if (auto tv = load->source.as<TensorVar>()) {
      TensorVar expanded = buffers->Resolve(*tv);
      if (!expanded.same_as(*tv)) {
        ffi::Array<PrimExpr> new_indices;
        new_indices.reserve(load->indices.size() + 1);
        new_indices.push_back(
            tl::MakeZero(expanded.shape()[0].ty().as_or_throw<PrimType>()));
        for (const PrimExpr &idx : load->indices) {
          new_indices.push_back(idx);
        }
        return PrimExpr(
            TensorLoad(expanded, std::move(new_indices), load->loc));
      }
    }
    return expr;
  }
  if (const auto *call = expr.as<CallObj>()) {
    if (call->op.same_as(tirx::tensor_data_ptr_op()) && !call->args.empty()) {
      Expr new_arg = RewriteDeclTensorPtrExpr(call->args[0], buffers);
      if (new_arg.same_as(call->args[0]))
        return expr;
      ffi::Array<Expr> new_args = call->args;
      new_args.Set(0, new_arg);
      Type new_ty = call->ty;
      if (auto tv = new_arg.as<TensorVar>()) {
        new_ty = tv.value().ty()->DataPtrType();
      } else if (const auto *load = new_arg.as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          new_ty = tv.value().ty()->DataPtrType();
        }
      }
      return Call(new_ty, call->op, std::move(new_args), call->attrs,
                  call->ty_args, call->loc);
    }
    if ((call->op.same_as(tirx::reinterpret_op()) ||
         call->op.same_as(tirx::ptr_byte_offset_op()) ||
         call->op.same_as(tirx::handle_add_byte_offset_op()) ||
         call->op.same_as(tl::access_ptr()) ||
         call->op.same_as(tirx::address_of_op())) &&
        !call->args.empty()) {
      Expr new_arg = RewriteDeclTensorPtrExpr(call->args[0], buffers);
      if (new_arg.same_as(call->args[0]))
        return expr;
      ffi::Array<Expr> new_args = call->args;
      new_args.Set(0, new_arg);
      Type new_ty = call->ty;
      if (call->op.same_as(tirx::address_of_op())) {
        if (const auto *load = new_arg.as<TensorLoadObj>()) {
          if (auto tv = load->source.as<TensorVar>()) {
            new_ty = tv.value().ty()->DataPtrType();
          }
        }
      }
      return Call(new_ty, call->op, std::move(new_args), call->attrs,
                  call->ty_args, call->loc);
    }
  }
  return expr;
}

class MultiBufferAccessRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  MultiBufferAccessRewriter(const MultiBufferPlan &plan,
                            VersionedBufferRegistry *buffers,
                            const MultiBufferBroadcastFill &broadcast_storages)
      : plan_(plan), buffers_(buffers) {
    for (const Var &storage : broadcast_storages) {
      const MultiBufferInfo *info = plan_.Find(storage);
      ICHECK(info != nullptr)
          << "Broadcast initialization refers to storage outside the prepared "
             "multi-buffer plan: "
          << storage;
      if (info->NeedsVersionDimension())
        broadcast_storages_.insert(storage);
    }
  }

  Stmt RewriteStmt(const Stmt &stmt) {
    return Mutate(stmt, ffi::InplaceMode::kDisallow).ValueOrUnchanged(stmt);
  }

  ffi::Any RewriteAttributeNode(const ffi::String &attr_key,
                                const ffi::Any &node) {
    if (!CanRewriteMultiBufferAttrNode(attr_key, node))
      return node;
    PrimExpr expr = node.as_or_throw<PrimExpr>();
    return Mutate(expr, ffi::InplaceMode::kDisallow).ValueOrUnchanged(expr);
  }

  PrimExpr RewriteGuardExpression(const PrimExpr &expression) {
    return Mutate(expression, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(expression);
  }

private:
  const MultiBufferInfo *FindPlanInfo(const TensorVar &buffer) const {
    if (const MultiBufferInfo *direct = plan_.Find(buffer)) {
      return direct;
    }
    return plan_.Find(buffers_->RootOf(buffer));
  }

  bool IsBroadcastFill(const TensorVar &buffer) const {
    return broadcast_storages_.count(buffers_->RootOf(buffer)) != 0;
  }

  PrimExpr VersionIndex(const MultiBufferInfo &info,
                        const TensorVar &versioned) const {
    PrimType index_dtype = versioned.shape()[0].ty().as_or_throw<PrimType>();
    if (broadcast_storages_.count(info.storage))
      return tl::MakeZero(index_dtype);
    PrimExpr iteration =
        info.UsesCounter()
            ? PrimExpr(TensorLoad(info.counter.value(), {IntImm::Int32(0)}))
            : CalculateIterationCount(info.owners.front().loop);
    PrimType iter_ty = iteration.ty().as_or_throw<PrimType>();
    PrimExpr version =
        tvm::indexmod(iteration, tl::MakeConst(iter_ty, info.num_versions));
    return version.ty().same_as(index_dtype) ? version
                                             : prim::cast(version, index_dtype);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    TensorLoad load = std::move(base)
                          .ValueOrUnchanged(GetRef<PrimExpr>(op))
                          .as_or_throw<TensorLoad>();
    auto tv = load->source.as<TensorVar>();
    if (!tv.has_value()) {
      return base.IsUnchanged()
                 ? ffi::UnchangedOr<PrimExpr>(ffi::Unchanged())
                 : ffi::UnchangedOr<PrimExpr>(PrimExpr(std::move(load)));
    }
    const MultiBufferInfo *info = FindPlanInfo(*tv);
    if (!info || !info->NeedsVersionDimension()) {
      return base.IsUnchanged()
                 ? ffi::UnchangedOr<PrimExpr>(ffi::Unchanged())
                 : ffi::UnchangedOr<PrimExpr>(PrimExpr(std::move(load)));
    }
    TensorVar versioned = buffers_->Resolve(*tv);
    ffi::Array<PrimExpr> indices;
    indices.reserve(load->indices.size() + 1);
    indices.push_back(VersionIndex(*info, versioned));
    for (const PrimExpr &idx : load->indices)
      indices.push_back(idx);
    return PrimExpr(TensorLoad(versioned, std::move(indices), load->loc));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    TensorStore store = std::move(base)
                            .ValueOrUnchanged(GetRef<Stmt>(op))
                            .as_or_throw<TensorStore>();
    auto tv = store->dest.as<TensorVar>();
    if (!tv.has_value()) {
      return base.IsUnchanged()
                 ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                 : ffi::UnchangedOr<Stmt>(Stmt(std::move(store)));
    }
    const MultiBufferInfo *info = FindPlanInfo(*tv);
    if (!info || !info->NeedsVersionDimension()) {
      return base.IsUnchanged()
                 ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                 : ffi::UnchangedOr<Stmt>(Stmt(std::move(store)));
    }
    TensorVar versioned = buffers_->Resolve(*tv);
    ffi::Array<PrimExpr> indices;
    indices.reserve(store->indices.size() + 1);
    indices.push_back(VersionIndex(*info, versioned));
    for (const PrimExpr &idx : store->indices)
      indices.push_back(idx);
    return Stmt(
        TensorStore(versioned, std::move(indices), store->value, store->loc));
  }

  ffi::UnchangedOr<Expr> Mutate_(const TensorRegionObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    TensorRegion reg = std::move(base)
                           .ValueOrUnchanged(GetRef<Expr>(op))
                           .as_or_throw<TensorRegion>();
    auto tv = reg->source.as<TensorVar>();
    if (!tv.has_value()) {
      return base.IsUnchanged() ? ffi::UnchangedOr<Expr>(ffi::Unchanged())
                                : ffi::UnchangedOr<Expr>(Expr(std::move(reg)));
    }
    const MultiBufferInfo *info = FindPlanInfo(*tv);
    if (!info || !info->NeedsVersionDimension()) {
      return base.IsUnchanged() ? ffi::UnchangedOr<Expr>(ffi::Unchanged())
                                : ffi::UnchangedOr<Expr>(Expr(std::move(reg)));
    }
    TensorVar versioned = buffers_->Resolve(*tv);
    bool broadcast = IsBroadcastFill(*tv);
    PrimType ver_ty = versioned.shape()[0].ty().as_or_throw<PrimType>();
    PrimExpr ver_begin =
        broadcast ? tl::MakeZero(ver_ty) : VersionIndex(*info, versioned);
    PrimExpr ver_extent =
        broadcast ? versioned.shape()[0] : tl::MakeOne(ver_ty);
    ffi::Array<Range> ranges;
    ranges.reserve(reg->region.size() + 1);
    ranges.push_back(Range::FromMinExtent(ver_begin, ver_extent, reg->loc));
    for (const Range &r : reg->region)
      ranges.push_back(r);
    return Expr(TensorRegion(versioned, std::move(ranges), reg->ty, reg->loc));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::decl_tensor_op()) && !call->args.empty()) {
        if (auto tv = op->var.as<TensorVar>()) {
          TensorVar rewritten_tv = buffers_->Resolve(*tv);
          if (!rewritten_tv.same_as(*tv)) {
            Expr new_ptr = RewriteDeclTensorPtrExpr(call->args[0], buffers_);
            ffi::Array<Expr> new_args = call->args;
            new_args.Set(0, new_ptr);
            TensorType new_tt = rewritten_tv.ty();
            Call new_call(new_tt, call->op, std::move(new_args), call->attrs,
                          {new_tt}, call->loc);
            return Stmt(Bind(rewritten_tv, std::move(new_call), op->loc));
          }
        }
      }
    }
    auto base = StmtExprMutator::Mutate_(op, mode);
    const bool base_unchanged = base.IsUnchanged();
    Bind bind =
        std::move(base).ValueOrUnchanged(GetRef<Stmt>(op)).as_or_throw<Bind>();
    if (const auto *call = bind->value.as<CallObj>()) {
      if (call->op.same_as(tirx::decl_tensor_op()) && !call->args.empty()) {
        if (auto tv = bind->var.as<TensorVar>()) {
          TensorVar rewritten_tv = buffers_->Resolve(*tv);
          Expr new_ptr = RewriteDeclTensorPtrExpr(call->args[0], buffers_);
          if (!rewritten_tv.same_as(*tv) || !new_ptr.same_as(call->args[0])) {
            ffi::Array<Expr> new_args = call->args;
            new_args.Set(0, new_ptr);
            TensorType new_tt = rewritten_tv.ty();
            Call new_call(new_tt, call->op, std::move(new_args), call->attrs,
                          {new_tt}, call->loc);
            return Stmt(Bind(rewritten_tv, std::move(new_call), bind->loc));
          }
        }
      }
    }
    return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                          : ffi::UnchangedOr<Stmt>(Stmt(std::move(bind)));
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
    ffi::Map<ffi::String, ffi::Any> new_dict = tl::MutateAnnotationsMapWith(
        reg->attrs->dict,
        [this, mode](const Expr &e) {
          return Mutate(e, mode).ValueOrUnchanged(e);
        },
        [](const Var &) -> ffi::Optional<Var> { return std::nullopt; },
        &ann_changed);
    if (!ann_changed) {
      return base.IsUnchanged() ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                                : ffi::UnchangedOr<Stmt>(Stmt(std::move(reg)));
    }
    return Stmt(RegionStmt(reg->op, reg->args, reg->body_params,
                           DictAttrs(std::move(new_dict)), reg->body,
                           reg->result_vars, reg->loc));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    return tl::MutateForWithAnnotations(
        std::move(base), op,
        [this, mode](const Expr &e) {
          return Mutate(e, mode).ValueOrUnchanged(e);
        },
        [](const Var &) -> ffi::Optional<Var> { return std::nullopt; });
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode mode) final {
    static const Op &region_op = tl::region();
    if (op->op.same_as(region_op) && op->args.size() >= 2) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          const MultiBufferInfo *info = FindPlanInfo(*tv);
          if (info != nullptr && info->NeedsVersionDimension()) {
            bool broadcast = IsBroadcastFill(*tv);
            TensorVar versioned = buffers_->Resolve(*tv);
            ffi::Array<Expr> args;
            args.push_back(
                Mutate(op->args[0], mode).ValueOrUnchanged(op->args[0]));
            args.push_back(
                Mutate(op->args[1], mode).ValueOrUnchanged(op->args[1]));
            args.push_back(
                broadcast
                    ? versioned.shape()[0]
                    : tl::MakeOne(
                          versioned.shape()[0].ty().as_or_throw<PrimType>()));
            for (size_t i = 2; i < op->args.size(); ++i) {
              args.push_back(
                  Mutate(op->args[i], mode).ValueOrUnchanged(op->args[i]));
            }
            bool ann_changed = false;
            ffi::Optional<Attrs> new_attrs = tl::MutateCallAttrsWith(
                op->attrs,
                [this, mode](const Expr &e) {
                  return Mutate(e, mode).ValueOrUnchanged(e);
                },
                [](const Var &) -> ffi::Optional<Var> { return std::nullopt; },
                &ann_changed);
            return Expr(Call(op->ty, op->op, std::move(args),
                             std::move(new_attrs), op->ty_args, op->loc));
          }
        }
      }
    }
    auto base = StmtExprMutator::Mutate_(op, mode);
    return tl::MutateCallWithAttrs(
        std::move(base), op,
        [this, mode](const Expr &e) {
          return Mutate(e, mode).ValueOrUnchanged(e);
        },
        [](const Var &) -> ffi::Optional<Var> { return std::nullopt; });
  }

  const MultiBufferPlan &plan_;
  VersionedBufferRegistry *buffers_;
  std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      broadcast_storages_;
};

void RewriteGuards(IRStructure *node, MultiBufferAccessRewriter *rewriter) {
  GuardList guards;
  guards.reserve(node->GetGuards().size());
  for (const auto &guard : node->GetGuards()) {
    if (guard->IsCondition()) {
      const auto *condition = static_cast<const ConditionGuard *>(guard.get());
      guards.push_back(std::make_unique<ConditionGuard>(
          rewriter->RewriteGuardExpression(condition->condition)));
      continue;
    }
    const auto *attribute = static_cast<const AttributeGuard *>(guard.get());
    guards.push_back(std::make_unique<AttributeGuard>(
        rewriter->RewriteAttributeNode(attribute->key, attribute->node),
        attribute->key, attribute->value, attribute->loc, attribute->region_op,
        attribute->region_args, attribute->region_attrs));
  }
  node->SetGuards(std::move(guards));
}

void RewriteScheduledTree(std::vector<std::shared_ptr<IRStructure>> *nodes,
                          const MultiBufferPlan &plan,
                          VersionedBufferRegistry *buffers) {
  for (const auto &node : *nodes) {
    MultiBufferBroadcastFill broadcast_storages;
    if (node->IsTask()) {
      auto *task = static_cast<TaskNode *>(node.get());
      broadcast_storages = GetMultiBufferBroadcastFills(task);
      auto rewriter = ffi::make_object<MultiBufferAccessRewriter>(
          plan, buffers, broadcast_storages);
      RewriteGuards(task, rewriter.get());
      task->stmt = rewriter->RewriteStmt(task->stmt);
      if (!broadcast_storages.empty())
        ClearMultiBufferBroadcastFills(task);
      continue;
    }
    auto *control = static_cast<ControlNode *>(node.get());
    auto rewriter = ffi::make_object<MultiBufferAccessRewriter>(
        plan, buffers, broadcast_storages);
    RewriteGuards(control, rewriter.get());
    RewriteScheduledTree(&control->children, plan, buffers);
    For loop = control->control;
    auto *for_node = loop.CopyOnWrite();
    for_node->annotations.erase(kMultiBufferCounterMap);
    for_node->annotations.erase(kStorageEpochGuardMap);
    for_node->annotations.erase(kWriteCounterUpdateGuardMap);
    control->control = std::move(loop);
  }
}

Layout ExpandLayoutToBuffer(const TensorVar &layout_buffer,
                            const TensorVar &target_buffer,
                            const Layout &layout) {
  if (!layout.defined() ||
      target_buffer.shape().size() < layout_buffer.shape().size()) {
    return Layout();
  }
  size_t leading_ndim =
      target_buffer.shape().size() - layout_buffer.shape().size();
  if (leading_ndim == 0)
    return layout;
  ffi::Array<PrimExpr> leading_shape;
  for (size_t i = 0; i < leading_ndim; ++i)
    leading_shape.push_back(target_buffer.shape()[i]);
  return layout->Expand(leading_shape);
}

class AllocationRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Rewrite(const Stmt &stmt, VersionedBufferRegistry *buffers) {
    auto rewriter = ffi::make_object<AllocationRewriter>(buffers);
    return rewriter->Mutate(stmt, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

  explicit AllocationRewriter(VersionedBufferRegistry *buffers)
      : buffers_(buffers) {}

private:
  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode mode) final {
    const auto *call = op->value.as<CallObj>();
    auto tv = op->var.as<TensorVar>();
    if (call != nullptr && tv.has_value()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        TensorVar rewritten = buffers_->Resolve(*tv);
        if (!rewritten.same_as(*tv)) {
          ffi::Map<ffi::String, ffi::Any> annos;
          if (call->attrs.has_value()) {
            if (const auto *dict = call->attrs.value().as<DictAttrsObj>()) {
              annos = dict->dict;
            }
          }
          return tl::MakeAllocTensorStmt(rewritten, std::move(annos), op->loc);
        }
      } else if (call->op.same_as(tirx::decl_tensor_op()) &&
                 !call->args.empty()) {
        TensorVar rewritten_tv = buffers_->Resolve(*tv);
        Expr new_ptr = RewriteDeclTensorPtrExpr(call->args[0], buffers_);
        if (!rewritten_tv.same_as(*tv) || !new_ptr.same_as(call->args[0])) {
          ffi::Array<Expr> new_args = call->args;
          new_args.Set(0, new_ptr);
          TensorType new_tt = rewritten_tv.ty();
          Call new_call(new_tt, call->op, std::move(new_args), call->attrs,
                        {new_tt}, call->loc);
          return Stmt(Bind(rewritten_tv, std::move(new_call), op->loc));
        }
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  Var RemapVar(const Var &var) const {
    if (auto tv = var.as<TensorVar>()) {
      return buffers_->Resolve(*tv);
    }
    return var;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    const bool base_unchanged = base.IsUnchanged();
    For loop =
        std::move(base).ValueOrUnchanged(GetRef<Stmt>(op)).as_or_throw<For>();
    if (auto value = loop->annotations.Get(kMultiBufferEligible)) {
      if (auto eligible = value.value().try_cast<ffi::Array<Var>>()) {
        ffi::Array<Var> rewritten_eligible;
        rewritten_eligible.reserve(eligible.value().size());
        bool sub_changed = false;
        for (const Var &var : eligible.value()) {
          Var remapped = RemapVar(var);
          if (!remapped.same_as(var)) {
            sub_changed = true;
          }
          rewritten_eligible.push_back(std::move(remapped));
        }
        if (sub_changed) {
          loop.CopyOnWrite()->annotations.Set(kMultiBufferEligible,
                                              std::move(rewritten_eligible));
          return Stmt(std::move(loop));
        }
      }
    }
    return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                          : ffi::UnchangedOr<Stmt>(Stmt(std::move(loop)));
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
    ffi::Map<ffi::String, ffi::Any> attrs = reg->attrs->dict;
    bool changed = false;

    if (auto value = attrs.Get(attr::kLayoutMap)) {
      if (auto layout_map = value.value().try_cast<Map<TensorVar, Layout>>()) {
        Map<TensorVar, Layout> rewritten_layouts;
        bool layout_changed = false;
        // Expand each view from its own layout. Data-Var lookup is ambiguous
        // when several canonical matrix views share a versioned allocation.
        for (const auto &[buffer, layout] : layout_map.value()) {
          TensorVar expanded = buffers_->Resolve(buffer);
          if (!expanded.same_as(buffer)) {
            rewritten_layouts.Set(
                expanded, ExpandLayoutToBuffer(buffer, expanded, layout));
            layout_changed = true;
          } else {
            rewritten_layouts.Set(buffer, layout);
          }
        }
        if (layout_changed) {
          attrs.Set(attr::kLayoutMap, std::move(rewritten_layouts));
          changed = true;
        }
      } else if (auto vmap = value.value().try_cast<Map<Var, Layout>>()) {
        Map<Var, Layout> rewritten_layouts;
        bool layout_changed = false;
        for (const auto &[var, layout] : vmap.value()) {
          if (auto buffer = var.as<TensorVar>()) {
            TensorVar expanded = buffers_->Resolve(*buffer);
            if (!expanded.same_as(*buffer)) {
              rewritten_layouts.Set(
                  expanded, ExpandLayoutToBuffer(*buffer, expanded, layout));
              layout_changed = true;
            } else {
              rewritten_layouts.Set(var, layout);
            }
          } else {
            rewritten_layouts.Set(var, layout);
          }
        }
        if (layout_changed) {
          attrs.Set(attr::kLayoutMap, std::move(rewritten_layouts));
          changed = true;
        }
      }
    }

    if (auto value = attrs.Get(kManualMultiBuffer)) {
      BufferVersionMap rewritten_versions;
      bool sub_changed = false;
      for (const auto &[storage, versions] :
           value.value().cast<BufferVersionMap>()) {
        Var remapped = RemapVar(storage);
        if (!remapped.same_as(storage)) {
          sub_changed = true;
        }
        if (auto existing = rewritten_versions.Get(remapped)) {
          ICHECK_EQ(existing.value(), versions)
              << "Conflicting physical buffer version counts for " << remapped;
        } else {
          rewritten_versions.Set(std::move(remapped), versions);
        }
      }
      if (sub_changed) {
        attrs.Set(kManualMultiBuffer, std::move(rewritten_versions));
        changed = true;
      }
    }

    if (auto value = attrs.Get(kBufferAliasMap)) {
      BufferAliasMap aliases = value.value().cast<BufferAliasMap>();
      ffi::Map<Var, Var> storage_remap;
      bool sub_changed = false;
      for (const auto &kv : aliases) {
        const Var &storage = kv.first;
        Var remapped = RemapVar(storage);
        if (!remapped.same_as(storage)) {
          storage_remap.Set(storage, remapped);
          sub_changed = true;
        }
      }
      if (sub_changed) {
        attrs.Set(kBufferAliasMap, RemapBufferAliasMap(aliases, storage_remap));
        changed = true;
      }
    }

    if (auto value = attrs.Get(kBufferAddresses)) {
      BufferAddresses addresses = ParseBufferAddresses(value.value());
      ffi::Map<Var, Var> storage_remap;
      bool sub_changed = false;
      for (const auto &kv : addresses) {
        const Var &storage = kv.first;
        Var remapped = RemapVar(storage);
        if (!remapped.same_as(storage)) {
          storage_remap.Set(storage, remapped);
          sub_changed = true;
        }
      }
      if (sub_changed) {
        attrs.Set(kBufferAddresses,
                  RemapBufferAddresses(addresses, storage_remap));
        changed = true;
      }
    }

    if (auto value = attrs.Get(kAivStorageMap)) {
      AivStorageMap rewritten_aiv;
      bool sub_changed = false;
      for (const auto &[storage, sid] : value.value().cast<AivStorageMap>()) {
        Var remapped = RemapVar(storage);
        if (!remapped.same_as(storage)) {
          sub_changed = true;
        }
        rewritten_aiv.Set(std::move(remapped), sid);
      }
      if (sub_changed) {
        attrs.Set(kAivStorageMap, std::move(rewritten_aiv));
        changed = true;
      }
    }

    if (auto value = attrs.Get(kL0SFBindings)) {
      L0SFBindings rewritten_bindings;
      bool sub_changed = false;
      for (const auto &[sf, data] : value.value().cast<L0SFBindings>()) {
        Var remapped_sf = RemapVar(sf);
        Var remapped_data = RemapVar(data);
        if (!remapped_sf.same_as(sf) || !remapped_data.same_as(data)) {
          sub_changed = true;
        }
        rewritten_bindings.Set(std::move(remapped_sf),
                               std::move(remapped_data));
      }
      if (sub_changed) {
        attrs.Set(kL0SFBindings, std::move(rewritten_bindings));
        changed = true;
      }
    }

    if (auto value = attrs.Get(kDtypeTagsAttr)) {
      Map<Var, ffi::String> rewritten_tags;
      bool sub_changed = false;
      for (const auto &[var, tag] :
           value.value().cast<Map<Var, ffi::String>>()) {
        Var remapped = RemapVar(var);
        if (!remapped.same_as(var)) {
          sub_changed = true;
        }
        rewritten_tags.Set(std::move(remapped), tag);
      }
      if (sub_changed) {
        attrs.Set(kDtypeTagsAttr, std::move(rewritten_tags));
        changed = true;
      }
    }

    if (auto value = attrs.Get(attr::kSafeValueMap)) {
      Map<Var, PrimExpr> rewritten_safe;
      bool sub_changed = false;
      for (const auto &[var, expr] : value.value().cast<Map<Var, PrimExpr>>()) {
        Var remapped = RemapVar(var);
        if (!remapped.same_as(var)) {
          sub_changed = true;
        }
        rewritten_safe.Set(std::move(remapped), expr);
      }
      if (sub_changed) {
        attrs.Set(attr::kSafeValueMap, std::move(rewritten_safe));
        changed = true;
      }
    }

    if (auto value = attrs.Get(attr::kNonRestrictParams)) {
      ffi::Array<Var> rewritten_params;
      bool sub_changed = false;
      auto params = value.value().cast<ffi::Array<Var>>();
      rewritten_params.reserve(params.size());
      for (const Var &var : params) {
        Var remapped = RemapVar(var);
        if (!remapped.same_as(var)) {
          sub_changed = true;
        }
        rewritten_params.push_back(std::move(remapped));
      }
      if (sub_changed) {
        attrs.Set(attr::kNonRestrictParams, std::move(rewritten_params));
        changed = true;
      }
    }

    if (changed) {
      return Stmt(RegionStmt(reg->op, reg->args, reg->body_params,
                             DictAttrs(std::move(attrs)), reg->body,
                             reg->result_vars, reg->loc));
    }
    return base.IsUnchanged() ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                              : ffi::UnchangedOr<Stmt>(Stmt(std::move(reg)));
  }

  VersionedBufferRegistry *buffers_;
};

void AddBufferVersion(BufferVersionMap *versions, const Var &storage,
                      int num_versions) {
  if (num_versions <= 1)
    return;
  if (auto existing = versions->Get(storage)) {
    ICHECK_EQ(existing.value(), num_versions)
        << "Conflicting physical buffer version counts for " << storage;
  } else {
    versions->Set(storage, num_versions);
  }
}

void RemoveCounterTasks(
    std::vector<std::shared_ptr<IRStructure>> *nodes, ControlNode *parent,
    const std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
        &counter_storages) {
  std::vector<std::shared_ptr<IRStructure>> retained;
  retained.reserve(nodes->size());
  for (const std::shared_ptr<IRStructure> &node : *nodes) {
    if (node->IsTask()) {
      auto *task = static_cast<TaskNode *>(node.get());
      auto counter = std::find_if(
          counter_storages.begin(), counter_storages.end(),
          [&](const Var &storage) { return task->TouchesStorage(storage); });
      if (counter != counter_storages.end()) {
        // Only the generated initialization/advance store may disappear.
        // A reader or a compound task can carry work that must survive.
        Stmt body = task->stmt;
        if (const auto *marker = body.as<RegionStmtObj>();
            marker && marker->op.same_as(tl::region_op::code_block()) &&
            marker->attrs->dict.Get(attr::kAscendTask).has_value()) {
          body = marker->body;
        }
        while (true) {
          if (const auto *seq = body.as<SeqStmtObj>();
              seq != nullptr && seq->size() == 1U) {
            body = seq->seq[0];
            continue;
          }
          if (const auto *guard = body.as<IfObj>()) {
            if (guard->else_case.has_value())
              break;
            body = guard->then_case;
            continue;
          }
          break;
        }
        const auto *store = body.as<TensorStoreObj>();
        ICHECK(store && store->dest.same_as(*counter))
            << "Cannot elide single-version counter " << (*counter)->name
            << ": expected a task that only stores to this counter";
        continue;
      }
    } else {
      auto *control = static_cast<ControlNode *>(node.get());
      for (const Var &storage : counter_storages) {
        ICHECK(!control->task->TouchesStorage(storage))
            << "Cannot elide single-version counter " << storage->name
            << ": its value is used by loop control";
      }
      RemoveCounterTasks(&control->children, control, counter_storages);
    }
    node->SetIndex(retained.size());
    node->SetParent(parent);
    retained.push_back(node);
  }
  *nodes = std::move(retained);
}

void ElideUnitVersionCounterGroups(ScheduledTIR *scheduled_tir,
                                   const MultiBufferPlan &plan) {
  std::unordered_set<int> versioned_counter_groups;
  for (const MultiBufferInfo &info : plan.Infos()) {
    if (info.UsesCounter() &&
        (info.NeedsVersionDimension() || info.write_counter))
      versioned_counter_groups.insert(info.counter_group_id);
  }

  std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      counter_storages;
  for (const MultiBufferInfo &info : plan.Infos()) {
    if (info.UsesCounter() &&
        !versioned_counter_groups.count(info.counter_group_id))
      counter_storages.insert(info.counter.value());
  }
  if (counter_storages.empty())
    return;

  RemoveCounterTasks(&scheduled_tir->tree, nullptr, counter_storages);
  std::vector<Bind> kept_allocs;
  kept_allocs.reserve(scheduled_tir->metadata.tensor_allocs.size());
  for (const Bind &alloc : scheduled_tir->metadata.tensor_allocs) {
    if (!counter_storages.count(alloc->var))
      kept_allocs.push_back(alloc);
  }
  scheduled_tir->metadata.tensor_allocs = std::move(kept_allocs);
}

RegionStmt MaterializeKernel(ScheduledTIR scheduled_tir) {
  MultiBufferPlan plan = ReadMultiBufferPlan(
      scheduled_tir.tree, scheduled_tir.metadata.buffer_versions,
      L0StorageGroups(CollectL0SFBindings(scheduled_tir.metadata.kernel_root)));
  ElideUnitVersionCounterGroups(&scheduled_tir, plan);
  VersionedBufferRegistry buffers(plan, scheduled_tir.metadata.kernel_root);
  RewriteScheduledTree(&scheduled_tir.tree, plan, &buffers);

  auto resolve_storage = [&](const Var &storage) -> Var {
    if (auto tv = storage.as<TensorVar>()) {
      return buffers.Resolve(*tv);
    }
    return storage;
  };
  BufferVersionMap physical_versions;
  for (const auto &[storage, num_versions] :
       scheduled_tir.metadata.manual_buffer_versions) {
    AddBufferVersion(&physical_versions, resolve_storage(storage),
                     num_versions);
  }
  for (const MultiBufferInfo &info : plan.Infos())
    AddBufferVersion(&physical_versions, resolve_storage(info.storage),
                     info.num_versions);
  scheduled_tir.metadata.buffer_versions = {};
  scheduled_tir.metadata.manual_buffer_versions = std::move(physical_versions);

  Stmt serialized = EncodeScheduledTIR(std::move(scheduled_tir));
  serialized = AllocationRewriter::Rewrite(std::move(serialized), &buffers);
  const auto *root = serialized.as<RegionStmtObj>();
  ICHECK(root) << "Multi-buffer materialization must preserve tilelang_root";
  return GetRef<RegionStmt>(root);
}

} // namespace

tvm::transform::Pass MaterializeMultiBuffer() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function func, const IRModule &,
                      const tvm::transform::PassContext &) -> tirx::Function {
    return RewriteTilelangKernels(
        std::move(func), "MaterializeMultiBuffer",
        [](const TilelangKernelContext &context) {
          ScheduledTIR scheduled_tir =
              DecodeScheduledTIR(context.root, context.outer_ctx);
          return MaterializeKernel(std::move(scheduled_tir));
        });
  };
  return CreateFunctionPass(pass_func, 0, "tl.MaterializeMultiBuffer");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.MaterializeMultiBuffer",
                        MaterializeMultiBuffer);
}

} // namespace tl
} // namespace tvm
