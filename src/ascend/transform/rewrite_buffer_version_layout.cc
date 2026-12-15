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
 * \file tl/ascend/transform/rewrite_buffer_version_layout.cc
 * \brief Align each physical version of a multi-buffered UB allocation.
 */

#include "buffer_version.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "buffer_addresses.h"
#include "buffer_alias.h"
#include "op/builtin.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/access_ptr_utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr int kVersionAlignmentBits = 256;

bool IsUnifiedBuffer(const Var &data) {
  ffi::String scope;
  if (const auto *tt = data->ty.as<TensorTypeObj>()) {
    scope = tt->scope.name();
  } else if (const auto *pt = data->ty.as<PtrTypeObj>()) {
    scope = pt->scope.name();
  }
  return scope == "shared" || scope == "shared.dyn";
}

ffi::Optional<Var> ExtractRootTensorVar(
    const Expr &expr,
    const std::unordered_map<const VarObj *, const VarObj *> &alias_parent) {
  if (auto var = expr.as<Var>()) {
    const VarObj *cur = var.value().get();
    std::unordered_set<const VarObj *> visited;
    while (cur != nullptr && visited.insert(cur).second) {
      auto it = alias_parent.find(cur);
      if (it == alias_parent.end()) {
        break;
      }
      cur = it->second;
    }
    return ffi::GetRef<Var>(cur);
  }
  if (const auto *load = expr.as<TensorLoadObj>()) {
    return ExtractRootTensorVar(load->source, alias_parent);
  }
  if (const auto *call = expr.as<CallObj>()) {
    if (call->op.same_as(tirx::tensor_data_ptr_op()) ||
        call->op.same_as(tirx::reinterpret_op()) ||
        call->op.same_as(tirx::ptr_byte_offset_op()) ||
        call->op.same_as(tirx::handle_add_byte_offset_op()) ||
        call->op.same_as(tl::access_ptr()) ||
        call->op.same_as(tirx::address_of_op())) {
      if (!call->args.empty()) {
        return ExtractRootTensorVar(call->args[0], alias_parent);
      }
    }
  }
  return std::nullopt;
}

class BufferVersionCollector : public StmtExprVisitor {
public:
  static BufferVersionMap Collect(const tirx::Function &func) {
    auto collector = ffi::make_object<BufferVersionCollector>();
    if (func->attrs.defined()) {
      if (auto val = func->attrs->dict.Get(tl::attr::kBufferVersion)) {
        collector->MergeMap(val.value());
      }
    }
    collector->Visit(func->body);
    return std::move(collector->versions_);
  }

private:
  using StmtExprVisitor::Visit_;

  void MergeMap(const ffi::Any &val) {
    auto versions = val.try_cast<BufferVersionMap>();
    ICHECK(versions.has_value()) << "'" << tl::attr::kBufferVersion
                                 << "' attribute must be a buffer version map";
    for (const auto &[data, version] : versions.value()) {
      ICHECK_GT(version, 0) << "'" << tl::attr::kBufferVersion
                            << "' values must be positive version counts";
      auto existing = versions_.find(data);
      ICHECK(existing == versions_.end() || (*existing).second == version)
          << "Conflicting buffer version counts for storage " << data;
      versions_.Set(data, version);
    }
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->attrs.defined()) {
      if (auto val = op->attrs->dict.Get(tl::attr::kBufferVersion)) {
        MergeMap(val.value());
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  BufferVersionMap versions_;
};

struct StorageAllocationInfo {
  bool has_allocation{false};
  ffi::Optional<TensorVar> version_carrier;
};

using StorageAllocationTable =
    std::unordered_map<Var, StorageAllocationInfo, ffi::ObjectPtrHash,
                       ffi::ObjectPtrEqual>;

class VersionedStorageAllocationCollector : public StmtExprVisitor {
public:
  explicit VersionedStorageAllocationCollector(BufferVersionMap versions)
      : versions_(std::move(versions)) {}

  StorageAllocationTable allocations_;
  std::unordered_map<const VarObj *, const VarObj *> alias_parent_;

private:
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        if (auto tv_opt = op->var.as<TensorVar>()) {
          const TensorVar &buffer = tv_opt.value();
          auto version = versions_.find(buffer);
          if (version != versions_.end()) {
            StorageAllocationInfo &info = allocations_[buffer];
            info.has_allocation = true;
            if (!info.version_carrier.has_value() && !buffer.shape().empty()) {
              sym::Analyzer analyzer;
              if (analyzer->CanProveEqual(
                      buffer.shape()[0],
                      MakeConst(buffer.shape()[0].ty(), (*version).second))) {
                info.version_carrier = buffer;
              }
            }
          }
        }
      } else if (call->op.same_as(tirx::decl_tensor_op()) &&
                 !call->args.empty()) {
        if (auto tv_opt = op->var.as<TensorVar>()) {
          if (auto root = ExtractRootTensorVar(call->args[0], alias_parent_)) {
            alias_parent_[tv_opt.value().get()] = root.value().get();
            const TensorVar &buffer = tv_opt.value();
            auto version = versions_.find(root.value());
            if (version != versions_.end()) {
              StorageAllocationInfo &info = allocations_[root.value()];
              if (!info.version_carrier.has_value() &&
                  !buffer.shape().empty()) {
                sym::Analyzer analyzer;
                if (analyzer->CanProveEqual(
                        buffer.shape()[0],
                        MakeConst(buffer.shape()[0].ty(), (*version).second))) {
                  info.version_carrier = buffer;
                }
              }
            }
          }
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  BufferVersionMap versions_;
};

// Physical layout of one versioned storage, kept in *bit* units so aliases
// with a different element dtype (e.g. a uint16 allocation viewed as uint8)
// can be rewritten against the same shared storage. Per-access quantities are
// converted back to the accessing buffer's element count in
// RewriteCompactOffset.
struct StorageLayout {
  PrimExpr storage_base_bits;
  PrimExpr compact_slot_bits;
  PrimExpr aligned_slot_bits;
  PrimExpr physical_extent_bits;
};

using StorageLayoutTable =
    std::unordered_map<Var, StorageLayout, ffi::ObjectPtrHash,
                       ffi::ObjectPtrEqual>;

// Rewrite to a physical one-dimensional view before the generic FlattenBuffer
// pass. Merely changing a leading-axis stride would handle [versions, ...],
// but not manually versioned flat buffers or aliases that hide that axis.
class BufferVersionLayoutRewriter
    : public StmtExprMutatorWithConstraintContext {
public:
  using Parent = StmtExprMutatorWithConstraintContext;
  using Parent::Mutate;
  using Parent::Mutate_;

  BufferVersionLayoutRewriter(
      StorageLayoutTable layouts,
      std::unordered_map<const VarObj *, const VarObj *> alias_parent)
      : Parent(), layouts_(std::move(layouts)),
        alias_parent_(std::move(alias_parent)) {}

  static tirx::Function Rewrite(tirx::Function func) {
    BufferVersionMap versions = BufferVersionCollector::Collect(func);
    if (versions.empty()) {
      return func;
    }
    auto allocation_collector =
        ffi::make_object<VersionedStorageAllocationCollector>(versions);
    allocation_collector->Visit(func->body);

    sym::Analyzer layout_analyzer;
    StorageLayoutTable layouts;
    for (const auto &[data, num_versions] : versions) {
      if (num_versions == 1 || !IsUnifiedBuffer(data)) {
        continue;
      }

      auto allocation = allocation_collector->allocations_.find(data);
      ICHECK(allocation != allocation_collector->allocations_.end() &&
             allocation->second.has_allocation)
          << "No allocation owner found for versioned storage " << data;

      ffi::Optional<TensorVar> version_alias =
          allocation->second.version_carrier;
      if (!version_alias.has_value()) {
        continue;
      }
      const TensorVar &owner = version_alias.value();

      PrimType index_dtype = owner.ty()->DefaultIndexType();
      ICHECK(IsIntType(index_dtype) || IsUIntType(index_dtype))
          << "Versioned buffer " << owner->name
          << " must use an integer index dtype";
      int elem_bits = owner.dtype().bits() * owner.dtype().lanes();
      ICHECK_EQ(kVersionAlignmentBits % elem_bits, 0)
          << "32-byte version alignment cannot be represented in "
          << owner.dtype() << " elements";
      PrimExpr slot_elems = MakeConst(index_dtype, 1);
      for (size_t i = 1; i < owner.shape().size(); ++i) {
        PrimExpr axis = owner.shape()[i];
        if (axis.ty() != index_dtype) {
          axis = prim::cast(axis, index_dtype);
        }
        slot_elems = slot_elems * axis;
      }
      slot_elems = layout_analyzer->Simplify(slot_elems);
      PrimExpr compact_slot_bits =
          slot_elems * MakeConst(index_dtype, elem_bits);
      PrimExpr aligned_slot_bits = layout_analyzer->Simplify(
          tvm::indexdiv(compact_slot_bits +
                            MakeConst(index_dtype, kVersionAlignmentBits - 1),
                        MakeConst(index_dtype, kVersionAlignmentBits)) *
          MakeConst(index_dtype, kVersionAlignmentBits));
      if (layout_analyzer->CanProveEqual(aligned_slot_bits,
                                         compact_slot_bits)) {
        continue;
      }
      PrimExpr physical_extent_bits = layout_analyzer->Simplify(
          aligned_slot_bits * MakeConst(index_dtype, num_versions));
      PrimExpr storage_base = MakeConst(index_dtype, 0);
      if (auto matched = tirx::MatchShapeStridePattern(owner.ty())) {
        auto [_, __, offset] = matched.value();
        (void)_;
        (void)__;
        storage_base = offset;
      }
      if (storage_base.ty() != index_dtype) {
        storage_base = prim::cast(storage_base, index_dtype);
      }
      PrimExpr storage_base_bits = layout_analyzer->Simplify(
          storage_base * MakeConst(index_dtype, elem_bits));

      layouts.emplace(
          data, StorageLayout{storage_base_bits,
                              layout_analyzer->Simplify(compact_slot_bits),
                              aligned_slot_bits, physical_extent_bits});
    }

    auto rewriter = ffi::make_object<BufferVersionLayoutRewriter>(
        std::move(layouts), std::move(allocation_collector->alias_parent_));
    rewriter->AddParamConstraints(func);
    auto res = rewriter->Mutate(func->body, ffi::InplaceMode::kDisallow);
    if (!res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(res).ValueUnchecked();
    }
    if (func->attrs.defined() &&
        func->attrs->dict.count(tl::attr::kBufferVersion)) {
      func = WithoutAttr(std::move(func), tl::attr::kBufferVersion);
    }
    if (!rewriter->var_remap_.empty() && func->attrs.defined()) {
      func = rewriter->RemapFunctionAttrs(std::move(func));
    }
    return func;
  }

private:
  tirx::Function RemapFunctionAttrs(tirx::Function func) const {
    ffi::Map<Var, Var> vmap;
    for (const auto &[old_tv, new_tv] : tensor_remap_) {
      vmap.Set(old_tv, new_tv);
    }
    if (func->attrs->dict.count(kBufferAddresses)) {
      auto addrs = func->GetAttr<BufferAddresses>(kBufferAddresses).value();
      func = WithAttr(std::move(func), kBufferAddresses,
                      RemapBufferAddresses(addrs, vmap));
    }
    if (func->attrs->dict.count(kBufferAliasMap)) {
      auto aliases = func->GetAttr<BufferAliasMap>(kBufferAliasMap).value();
      func = WithAttr(std::move(func), kBufferAliasMap,
                      RemapBufferAliasMap(aliases, vmap));
    }
    if (func->attrs->dict.count(kAivStorageMap)) {
      auto aiv_map = func->GetAttr<AivStorageMap>(kAivStorageMap).value();
      AivStorageMap new_aiv;
      for (const auto &[k, v] : aiv_map) {
        new_aiv.Set(vmap.Get(k).value_or(k), v);
      }
      func = WithAttr(std::move(func), kAivStorageMap, std::move(new_aiv));
    }
    if (func->attrs->dict.count(kDtypeTagsAttr)) {
      auto tags =
          func->GetAttr<ffi::Map<Var, ffi::String>>(kDtypeTagsAttr).value();
      ffi::Map<Var, ffi::String> new_tags;
      for (const auto &[k, v] : tags) {
        new_tags.Set(vmap.Get(k).value_or(k), v);
      }
      func = WithAttr(std::move(func), kDtypeTagsAttr, std::move(new_tags));
    }
    return func;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = Parent::Mutate_(op, mode);
    RegionStmt region = std::move(base)
                            .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                            .as_or_throw<RegionStmt>();
    if (region->attrs.defined() &&
        region->attrs->dict.count(tl::attr::kBufferVersion)) {
      ffi::Map<ffi::String, ffi::Any> dict = region->attrs->dict;
      dict.erase(tl::attr::kBufferVersion);
      region.CopyOnWrite()->attrs = DictAttrs(std::move(dict));
      return Stmt(std::move(region));
    }
    return base.IsUnchanged() ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                              : ffi::UnchangedOr<Stmt>(std::move(region));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op()) ||
          call->op.same_as(tirx::decl_tensor_op())) {
        if (auto tv_opt = op->var.as<TensorVar>()) {
          TensorVar old_tv = tv_opt.value();
          TensorVar new_tv = GetPhysicalTensorVar(old_tv);
          if (!new_tv.same_as(old_tv)) {
            ffi::Array<Expr> new_args;
            new_args.reserve(call->args.size());
            for (const Expr &arg : call->args) {
              new_args.push_back(Mutate(arg, mode).ValueOrUnchanged(arg));
            }
            return Stmt(Bind(new_tv,
                             Call(new_tv.ty(), call->op, std::move(new_args),
                                  call->attrs, {new_tv.ty()}, call->loc),
                             op->loc));
          }
        }
      }
    }
    return Parent::Mutate_(op, mode);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     ffi::InplaceMode mode) final {
    auto base = Parent::Mutate_(op, mode);
    TensorLoad load = std::move(base)
                          .ValueOrUnchanged(ffi::GetRef<PrimExpr>(op))
                          .as_or_throw<TensorLoad>();
    if (auto tv = load->source.as<TensorVar>()) {
      if (auto orig_tv = ResolveOrigTensorVar(tv.value())) {
        if (auto root = ResolveLayoutRoot(orig_tv.value())) {
          ffi::Array<PrimExpr> compact_offsets =
              orig_tv.value().ty()->ElemOffset(load->indices);
          ICHECK_EQ(compact_offsets.size(), 1U)
              << "Versioned UB aliases must have one compact storage offset, "
                 "but "
              << orig_tv.value() << " produced " << compact_offsets;
          int elem_bits = ElementBits(orig_tv.value().dtype());
          PrimExpr new_offset =
              RewriteCompactOffset(root.value(), compact_offsets[0], elem_bits);
          TensorVar phys = GetPhysicalTensorVar(orig_tv.value());
          return TensorLoad(phys, {std::move(new_offset)}, load->loc);
        }
      }
    }
    return base.IsUnchanged() ? ffi::UnchangedOr<PrimExpr>(ffi::Unchanged())
                              : ffi::UnchangedOr<PrimExpr>(std::move(load));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = Parent::Mutate_(op, mode);
    TensorStore store = std::move(base)
                            .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                            .as_or_throw<TensorStore>();
    if (auto tv = store->dest.as<TensorVar>()) {
      if (auto orig_tv = ResolveOrigTensorVar(tv.value())) {
        if (auto root = ResolveLayoutRoot(orig_tv.value())) {
          ffi::Array<PrimExpr> compact_offsets =
              orig_tv.value().ty()->ElemOffset(store->indices);
          ICHECK_EQ(compact_offsets.size(), 1U)
              << "Versioned UB aliases must have one compact storage offset, "
                 "but "
              << orig_tv.value() << " produced " << compact_offsets;
          int elem_bits = ElementBits(orig_tv.value().dtype());
          PrimExpr new_offset =
              RewriteCompactOffset(root.value(), compact_offsets[0], elem_bits);
          TensorVar phys = GetPhysicalTensorVar(orig_tv.value());
          return Stmt(TensorStore(phys, {std::move(new_offset)}, store->value,
                                  store->loc));
        }
      }
    }
    return base.IsUnchanged() ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                              : ffi::UnchangedOr<Stmt>(std::move(store));
  }

  ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                 ffi::InplaceMode mode) final {
    (void)mode;
    auto it = var_remap_.find(op);
    if (it != var_remap_.end()) {
      return Expr(it->second);
    }
    return ffi::Unchanged();
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode mode) final {
    if (op->op.same_as(tl::access_ptr()) && op->args.size() == 3U) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          if (auto root = ResolveLayoutRoot(tv.value())) {
            ffi::Array<PrimExpr> compact_offsets =
                tv.value().ty()->ElemOffset(load->indices);
            ICHECK_EQ(compact_offsets.size(), 1U);
            int elem_bits = ElementBits(tv.value().dtype());
            PrimExpr old_offset = Mutate(compact_offsets[0], mode)
                                      .ValueOrUnchanged(compact_offsets[0]);
            PrimExpr extent =
                Mutate(op->args[1].as_or_throw<PrimExpr>(), mode)
                    .ValueOrUnchanged(op->args[1].as_or_throw<PrimExpr>());
            PrimExpr new_offset =
                RewriteCompactOffset(root.value(), old_offset, elem_bits);
            ValidatePointerSpan(root.value(), old_offset, extent, elem_bits,
                                elem_bits);
            TensorVar phys = GetPhysicalTensorVar(tv.value());
            return Expr(
                Call(phys.ty()->DataPtrType(), op->op,
                     {TensorLoad(phys, {std::move(new_offset)}, load->loc),
                      std::move(extent),
                      Mutate(op->args[2], mode).ValueOrUnchanged(op->args[2])},
                     op->attrs, op->ty_args, op->loc));
          }
        }
      } else {
        // Form 2: tl.access_ptr(ptr_byte_offset / tensor_data_ptr, extent,
        // rw_mask)
        UnpackedPointerExpr unpacked = UnpackPointerExpr(op->args[0]);
        if (unpacked.var.has_value()) {
          if (auto root =
                  ExtractRootTensorVar(unpacked.var.value(), alias_parent_);
              root.has_value() && layouts_.count(root.value())) {
            PrimExpr old_byte_off =
                unpacked.has_byte_offset
                    ? Mutate(unpacked.byte_offset, mode)
                          .ValueOrUnchanged(unpacked.byte_offset)
                    : MakeConst(PrimType::Int(32), 0);
            PrimExpr extent =
                Mutate(op->args[1].as_or_throw<PrimExpr>(), mode)
                    .ValueOrUnchanged(op->args[1].as_or_throw<PrimExpr>());
            PrimExpr new_byte_off =
                RewriteCompactOffset(root.value(), old_byte_off, 8);
            PrimType elem_ty = GetPtrElementPrimType(op->ty).value_or(
                unpacked.var.value().as<TensorVar>().has_value()
                    ? unpacked.var.value().as_or_throw<TensorVar>().dtype()
                    : PrimType::Int(8));
            ValidatePointerSpan(root.value(), old_byte_off, extent, 8,
                                ElementBits(elem_ty));
            Expr phys_base = op->args[0];
            if (auto tv = unpacked.var.value().as<TensorVar>()) {
              TensorVar phys = GetPhysicalTensorVar(tv.value());
              phys_base = phys.data();
            } else {
              Expr orig_var = unpacked.var.value();
              Expr mutated_var =
                  Mutate(orig_var, mode).ValueOrUnchanged(orig_var);
              if (auto tv = mutated_var.as<TensorVar>()) {
                phys_base = tv.value().data();
              } else {
                phys_base = std::move(mutated_var);
              }
            }
            Expr new_base =
                MakePtrByteOffset(op->ty, std::move(phys_base),
                                  std::move(new_byte_off), op->args[0]->loc);
            return Expr(
                Call(op->ty, op->op,
                     {std::move(new_base), std::move(extent),
                      Mutate(op->args[2], mode).ValueOrUnchanged(op->args[2])},
                     op->attrs, op->ty_args, op->loc));
          }
        }
      }
    }
    return Parent::Mutate_(op, mode);
  }

  ffi::Optional<Var> ResolveLayoutRoot(const TensorVar &tv) const {
    const VarObj *cur = tv.get();
    std::unordered_set<const VarObj *> visited;
    while (cur != nullptr && visited.insert(cur).second) {
      if (layouts_.count(ffi::GetRef<Var>(cur))) {
        return ffi::GetRef<Var>(cur);
      }
      auto it = alias_parent_.find(cur);
      if (it == alias_parent_.end()) {
        break;
      }
      cur = it->second;
    }
    return std::nullopt;
  }

  ffi::Optional<TensorVar> ResolveOrigTensorVar(const TensorVar &tv) const {
    auto it = phys_to_orig_.find(tv.get());
    if (it != phys_to_orig_.end()) {
      return it->second;
    }
    return tv;
  }

  PrimExpr RewriteCompactOffset(const Var &data, PrimExpr compact_offset,
                                int elem_bits) {
    auto layout = layouts_.find(data);
    ICHECK(layout != layouts_.end());
    const StorageLayout &info = layout->second;
    PrimType dtype = compact_offset.ty();
    PrimExpr elem_bits_c = MakeConst(dtype, elem_bits);
    PrimExpr storage_base = CastIndex(info.storage_base_bits, dtype);
    PrimExpr compact_slot = CastIndex(info.compact_slot_bits, dtype);
    PrimExpr aligned_slot = CastIndex(info.aligned_slot_bits, dtype);
    PrimExpr relative = compact_offset * elem_bits_c - storage_base;
    PrimExpr version = tvm::indexdiv(relative, compact_slot);
    PrimExpr inner = tvm::indexmod(relative, compact_slot);
    PrimExpr new_bits = storage_base + version * aligned_slot + inner;
    return GetSyncedAnalyzer()->Simplify(tvm::indexdiv(new_bits, elem_bits_c));
  }

  void ValidatePointerSpan(const Var &data, PrimExpr compact_offset,
                           PrimExpr extent, int offset_elem_bits,
                           int extent_elem_bits) {
    auto layout = layouts_.find(data);
    ICHECK(layout != layouts_.end());
    PrimType dtype = compact_offset.ty();
    PrimExpr offset_bits_c = MakeConst(dtype, offset_elem_bits);
    PrimExpr extent_bits_c = MakeConst(dtype, extent_elem_bits);
    PrimExpr storage_base = CastIndex(layout->second.storage_base_bits, dtype);
    PrimExpr compact_slot = CastIndex(layout->second.compact_slot_bits, dtype);
    if (extent.ty() != dtype) {
      extent = prim::cast(extent, dtype);
    }
    PrimExpr inner = tvm::indexmod(
        compact_offset * offset_bits_c - storage_base, compact_slot);
    if (GetSyncedAnalyzer()->CanProve(inner + extent * extent_bits_c >
                                      compact_slot)) {
      LOG(FATAL) << "tl.access_ptr for versioned buffer " << data->name
                 << " crosses a 32-byte-aligned version slot: offset="
                 << compact_offset << ", extent=" << extent
                 << ", compact_slot_bits=" << compact_slot;
    }
  }

  static int ElementBits(const PrimType &dtype) {
    return dtype.bits() * dtype.lanes();
  }

  PrimExpr CastIndex(PrimExpr value, const PrimType &dtype) const {
    if (value.ty() != dtype) {
      value = prim::cast(value, dtype);
    }
    return value;
  }

  TensorVar GetPhysicalTensorVar(const TensorVar &tv) {
    auto cached = var_remap_.find(tv.get());
    if (cached != var_remap_.end()) {
      return cached->second;
    }
    auto root_opt = ResolveLayoutRoot(tv);
    if (!root_opt.has_value()) {
      return tv;
    }
    const StorageLayout &info = layouts_.at(root_opt.value());
    int elem_bits = ElementBits(tv.dtype());
    PrimType extent_dtype = info.physical_extent_bits.ty();
    PrimExpr extent_elems = GetSyncedAnalyzer()->Simplify(tvm::indexdiv(
        info.physical_extent_bits, MakeConst(extent_dtype, elem_bits)));
    TensorType phys_ty({extent_elems}, tv.dtype(), tv.scope(),
                       tv.ty()->data_alignment, std::nullopt, tv->loc);
    TensorVar phys(tv->name, std::move(phys_ty), tv->loc);
    var_remap_.emplace(tv.get(), phys);
    phys_to_orig_.emplace(phys.get(), tv);
    tensor_remap_.emplace_back(tv, phys);
    return phys;
  }

  StorageLayoutTable layouts_;
  std::unordered_map<const VarObj *, const VarObj *> alias_parent_;
  std::unordered_map<const VarObj *, TensorVar> var_remap_;
  std::unordered_map<const VarObj *, TensorVar> phys_to_orig_;
  std::vector<std::pair<TensorVar, TensorVar>> tensor_remap_;
};

tirx::Function RewriteBufferVersionLayout(tirx::Function func) {
  return BufferVersionLayoutRewriter::Rewrite(std::move(func));
}

} // namespace

namespace transform {

tirx::transform::Pass RewriteAscendBufferVersionLayout() {
  auto pass_func = [](tirx::Function func, const IRModule &mod,
                      const tirx::transform::PassContext &ctx) {
    (void)mod;
    (void)ctx;
    return RewriteBufferVersionLayout(std::move(func));
  };
  return tirx::transform::CreateFunctionPass(
      pass_func, 0, "tl.RewriteAscendBufferVersionLayout");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.RewriteAscendBufferVersionLayout",
                        RewriteAscendBufferVersionLayout);
}

} // namespace transform
} // namespace tl
} // namespace tvm
