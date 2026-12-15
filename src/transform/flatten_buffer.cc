/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership. The ASF licenses this file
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
 * \file flatten_buffer.cc
 * \brief Flatten multi-dimensional TensorVar accesses to 1-D storage views.
 */

#include <tvm/ffi/cast.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/layout.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "../op/builtin.h"
#include "common/access_ptr_utils.h"
#include "common/attr.h"
#include "common/int64_promoter.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

/*!
 * \brief Compute a 1-D physical TensorType covering the tensor's layout
 * footprint.
 */
TensorType MakeFlattenedTensorType(const TensorVar &tensor,
                                   sym::AnalyzerObj *analyzer,
                                   bool fold_origin = true) {
  TensorType old_ty = tensor.ty();
  PrimType idx_ty = old_ty->DefaultIndexType();
  PrimExpr flat_extent = MakeOne(idx_ty);

  const auto *tile = old_ty->layout.as<TileLayoutObj>();
  bool explicit_strides =
      tile != nullptr && MatchShapeStridePattern(old_ty).has_value();
  if (explicit_strides) {
    PrimExpr span = MakeOne(idx_ty);
    for (const auto &iter : tile->shard) {
      span = span + (iter->extent - MakeOne(iter->extent.ty())) * iter->stride;
    }
    sym::Analyzer ana_ref = ffi::GetRef<sym::Analyzer>(analyzer);
    if (ffi::GetRef<TileLayout>(tile).IsContiguous(ana_ref)) {
      for (const PrimExpr &extent : old_ty->shape) {
        flat_extent = flat_extent * extent;
      }
    } else if (!tile->shard.empty() && !old_ty->shape.empty()) {
      flat_extent = tvm::max(tile->shard[0]->stride * old_ty->shape[0], span);
    } else {
      flat_extent = span;
    }
    if (fold_origin) {
      static const Axis memory_axis = Axis::Get("m");
      if (auto origin = tile->offset.Get(memory_axis)) {
        flat_extent = flat_extent + origin.value();
      }
    }
  } else if (tile != nullptr) {
    flat_extent =
        analyzer->Simplify(old_ty->layout.value().GetSpan(ffi::String("m")));
  } else if (const auto *compose = old_ty->layout.as<ComposeLayoutObj>()) {
    PrimExpr span = compose->tile_layout.GetSpan(ffi::String("m"));
    if (compose->tile_layout.IsTrivial()) {
      span = MakeOne(idx_ty);
      for (const PrimExpr &extent : old_ty->shape) {
        span = span * extent;
      }
    }
    if (compose->swizzle_len != 0) {
      int changed_bits = compose->per_element + compose->swizzle_len;
      if (!compose->swizzle_inner) {
        changed_bits += compose->atom_len;
      }
      PrimExpr block = IntImm(span.ty(), int64_t{1} << changed_bits);
      span = floordiv(span + block - MakeOne(span.ty()), block) * block;
    }
    flat_extent = analyzer->Simplify(span);
  } else {
    for (const PrimExpr &extent : old_ty->shape) {
      flat_extent = flat_extent * extent;
    }
  }

  flat_extent = analyzer->canonical_simplify(flat_extent);

  // Back scalar boolean tensors with int8 storage (matches legacy TileLang
  // FlattenBuffer).
  PrimType storage_dtype = old_ty->dtype;
  if (IsBoolType(storage_dtype) && storage_dtype.IsScalar()) {
    storage_dtype = PrimType::Int(8);
  }

  return TensorType({std::move(flat_extent)}, storage_dtype, old_ty->scope,
                    old_ty->data_alignment, std::nullopt, old_ty->loc);
}

bool RemapAttrDict(
    Map<String, ffi::Any> *dict, const Map<Var, Var> &var_remap,
    const std::unordered_set<TensorVar, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
        &extern_tensors) {
  if (var_remap.empty()) {
    return false;
  }
  bool changed = false;

  if (auto val = dict->Get(tl::attr::kAscendBufferAddresses)) {
    if (auto addrs = val.value().try_cast<Map<Var, IntImm>>()) {
      Map<Var, IntImm> new_addrs;
      bool map_changed = false;
      for (const auto &[k, v] : addrs.value()) {
        Var nk = var_remap.Get(k).value_or(k);
        if (!nk.same_as(k)) {
          map_changed = true;
        }
        auto existing = new_addrs.Get(nk);
        ICHECK(!existing.has_value() ||
               IntImmVal(existing.value()) == IntImmVal(v))
            << "Conflicting " << tl::attr::kAscendBufferAddresses
            << " after remapping " << nk;
        new_addrs.Set(nk, v);
      }
      if (map_changed) {
        dict->Set(tl::attr::kAscendBufferAddresses, std::move(new_addrs));
        changed = true;
      }
    }
  }

  if (auto val = dict->Get(tl::attr::kAivStorageMap)) {
    if (auto aiv_map = val.value().try_cast<Map<Var, IntImm>>()) {
      Map<Var, IntImm> new_aiv;
      bool map_changed = false;
      for (const auto &[k, v] : aiv_map.value()) {
        Var nk = var_remap.Get(k).value_or(k);
        if (!nk.same_as(k)) {
          map_changed = true;
        }
        auto existing = new_aiv.Get(nk);
        ICHECK(!existing.has_value() ||
               IntImmVal(existing.value()) == IntImmVal(v))
            << "Conflicting " << tl::attr::kAivStorageMap << " after remapping "
            << nk;
        new_aiv.Set(nk, v);
      }
      if (map_changed) {
        dict->Set(tl::attr::kAivStorageMap, std::move(new_aiv));
        changed = true;
      }
    }
  }

  if (auto val = dict->Get(tl::attr::kBufferAliasMap)) {
    if (auto aliases = val.value().try_cast<Map<Var, Array<Var>>>()) {
      Map<Var, Array<Var>> new_aliases;
      bool map_changed = false;
      for (const auto &[k, arr] : aliases.value()) {
        Var nk = var_remap.Get(k).value_or(k);
        if (!nk.same_as(k)) {
          map_changed = true;
        }
        Array<Var> new_arr;
        std::unordered_set<const VarObj *> seen;
        for (const Var &e : arr) {
          Var ne = var_remap.Get(e).value_or(e);
          if (!ne.same_as(e)) {
            map_changed = true;
          }
          if (ne.same_as(nk)) {
            map_changed = true;
            continue;
          }
          if (seen.insert(ne.get()).second) {
            new_arr.push_back(ne);
          } else {
            map_changed = true;
          }
        }
        if (auto existing = new_aliases.Get(nk)) {
          Array<Var> merged = existing.value();
          std::unordered_set<const VarObj *> merged_seen;
          for (const Var &v : merged) {
            merged_seen.insert(v.get());
          }
          for (const Var &v : new_arr) {
            if (!v.same_as(nk) && merged_seen.insert(v.get()).second) {
              merged.push_back(v);
            }
          }
          new_aliases.Set(nk, std::move(merged));
          map_changed = true;
        } else {
          new_aliases.Set(nk, std::move(new_arr));
        }
      }
      if (map_changed) {
        dict->Set(tl::attr::kBufferAliasMap, std::move(new_aliases));
        changed = true;
      }
    }
  }

  if (auto val = dict->Get(tl::kDtypeTagsAttr)) {
    if (auto tags = val.value().try_cast<Map<Var, String>>()) {
      Map<Var, String> new_tags;
      bool map_changed = false;
      for (const auto &[k, tag] : tags.value()) {
        auto tv_opt = k.as<TensorVar>();
        if (tv_opt.has_value() && extern_tensors.count(tv_opt.value()) > 0) {
          new_tags.Set(k, tag);
          if (auto repl = var_remap.Get(k)) {
            new_tags.Set(repl.value(), tag);
            if (!tags.value().Get(repl.value()).has_value()) {
              map_changed = true;
            }
          }
        } else {
          Var nk = var_remap.Get(k).value_or(k);
          if (!nk.same_as(k)) {
            map_changed = true;
          }
          new_tags.Set(nk, tag);
        }
      }
      if (map_changed) {
        dict->Set(tl::kDtypeTagsAttr, std::move(new_tags));
        changed = true;
      }
    }
  }

  if (auto val = dict->Get(tl::attr::kLocalVarInit)) {
    if (auto init_map = val.value().try_cast<Map<Var, PrimExpr>>()) {
      Map<Var, PrimExpr> new_init;
      bool map_changed = false;
      for (const auto &[k, v] : init_map.value()) {
        Var nk = var_remap.Get(k).value_or(k);
        if (!nk.same_as(k)) {
          map_changed = true;
        }
        new_init.Set(nk, v);
      }
      if (map_changed) {
        dict->Set(tl::attr::kLocalVarInit, std::move(new_init));
        changed = true;
      }
    }
  }

  if (auto val = dict->Get(tl::attr::kBufferVersion)) {
    if (auto versions = val.value().try_cast<Map<Var, int>>()) {
      Map<Var, int> new_versions;
      bool map_changed = false;
      for (const auto &[k, v] : versions.value()) {
        Var nk = var_remap.Get(k).value_or(k);
        if (!nk.same_as(k)) {
          map_changed = true;
        }
        auto existing = new_versions.Get(nk);
        ICHECK(!existing.has_value() || existing.value() == v)
            << "Conflicting " << tl::attr::kBufferVersion << " after remapping "
            << nk;
        new_versions.Set(nk, v);
      }
      if (map_changed) {
        dict->Set(tl::attr::kBufferVersion, std::move(new_versions));
        changed = true;
      }
    }
  }

  return changed;
}

bool HasTrackedAttr(const DictAttrs &attrs) {
  if (!attrs.defined()) {
    return false;
  }
  const auto &d = attrs->dict;
  return d.count(tl::attr::kAscendBufferAddresses) > 0 ||
         d.count(tl::attr::kAivStorageMap) > 0 ||
         d.count(tl::attr::kBufferAliasMap) > 0 ||
         d.count(tl::kDtypeTagsAttr) > 0 ||
         d.count(tl::attr::kLocalVarInit) > 0 ||
         d.count(tl::attr::kBufferVersion) > 0;
}

/*!
 * \brief Transform multi-dimension TensorLoad/TensorStore into 1-D accesses.
 */
class BufferFlattener : public StmtExprMutatorWithConstraintContext {
public:
  using Parent = StmtExprMutatorWithConstraintContext;
  using Parent::Mutate;
  using Parent::Mutate_;

  static tirx::Function Flatten(tirx::Function func) {
    if (!func.defined() ||
        func->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
      return func;
    }
    auto pass = ffi::make_object<BufferFlattener>(sym::ConstraintContext());
    if (auto init_map =
            func->attrs.GetAttr<Map<Var, PrimExpr>>(tl::attr::kLocalVarInit)) {
      pass->local_var_init_map_ = init_map.value();
    }
    pass->AddParamConstraints(func);
    for (const Var &param : func->params) {
      if (auto tensor = param.as<TensorVar>()) {
        pass->extern_tensors_.insert(tensor.value());
        pass->Define(tensor.value());
      }
    }

    auto body_result = pass->Mutate(func->body, ffi::InplaceMode::kDisallow);
    bool body_unchanged = body_result.UnchangedOrSameAs(func->body);
    SeqStmt body = std::move(body_result).ValueOrUnchanged(func->body);

    // Tensor parameters are deliberately left unflattened for ABI validation.
    // Alias flattened body views onto the argument tensors via decl_tensor.
    for (size_t i = func->params.size(); i > 0; --i) {
      if (auto old_buf = func->params[i - 1].as<TensorVar>()) {
        if (pass->tensors_used_.count(old_buf.value())) {
          const FlatInfo &info = pass->Lookup(old_buf.value());
          if (!old_buf.value().same_as(info.flattened)) {
            Expr data_ptr = old_buf.value().data();
            if (old_buf.value().dtype() != info.flattened.dtype()) {
              data_ptr =
                  tirx::reinterpret(info.flattened.ty()->DataPtrType(),
                                    std::move(data_ptr), old_buf.value()->loc);
            }
            Stmt decl_stmt =
                Bind(info.flattened,
                     Call(info.flattened.ty(), tirx::decl_tensor_op(),
                          {std::move(data_ptr)}, std::nullopt,
                          {info.flattened.ty()}, old_buf.value()->loc),
                     old_buf.value()->loc);
            Location body_loc = body->loc;
            body = SeqStmt({std::move(decl_stmt), std::move(body)},
                           std::move(body_loc));
            body_unchanged = false;
          }
        }
      }
    }

    if (!body_unchanged) {
      func.CopyOnWrite()->body = std::move(body);
    }
    if (func->attrs.defined() && !pass->flat_map_.empty()) {
      Map<Var, Var> var_remap = pass->BuildVarRemap();
      if (!var_remap.empty()) {
        Map<String, ffi::Any> dict = func->attrs->dict;
        if (RemapAttrDict(&dict, var_remap, pass->extern_tensors_)) {
          func.CopyOnWrite()->attrs = DictAttrs(std::move(dict));
        }
      }
    }
    return func;
  }

  explicit BufferFlattener(const sym::ConstraintContext &context)
      : Parent(context) {}

private:
  struct FlatInfo {
    TensorVar fold_view;
    TensorVar flattened;
    bool orig_is_bool{false};
  };

  const FlatInfo &Define(const TensorVar &buf) {
    if (auto it = flat_map_.find(buf); it != flat_map_.end()) {
      return it->second;
    }

    auto view_type = ffi::make_object<TensorTypeObj>(*buf.ty().get());
    auto mutate_expr = [this](const PrimExpr &expr) {
      return Mutate(expr, ffi::InplaceMode::kDisallow).ValueOrUnchanged(expr);
    };
    view_type->shape = view_type->shape.Map(mutate_expr);
    if (view_type->layout.has_value()) {
      view_type->layout =
          Mutate(ffi::AnyView(view_type->layout), ffi::InplaceMode::kDisallow)
              .ValueOrUnchanged(view_type->layout)
              .cast<ffi::Optional<tirx::Layout>>();
    }
    TensorVar fold_view(buf->name, TensorType(std::move(view_type)), buf->loc);

    TensorType flat_ty = MakeFlattenedTensorType(fold_view, GetSyncedAnalyzer(),
                                                 /*fold_origin=*/true);
    bool orig_is_bool = IsBoolType(buf.dtype()) && buf.dtype().IsScalar();

    TensorVar flattened =
        (!extern_tensors_.count(buf) &&
         ffi::StructuralEqual()(flat_ty, buf.ty()))
            ? buf
            : TensorVar(buf->name, std::move(flat_ty), buf->loc);

    VarRemapSetExpected(buf, flattened).value();
    auto [it, _] =
        flat_map_.emplace(buf, FlatInfo{std::move(fold_view),
                                        std::move(flattened), orig_is_bool});
    return it->second;
  }

  const FlatInfo &Lookup(const TensorVar &buf) {
    auto it = flat_map_.find(buf);
    if (it != flat_map_.end()) {
      return it->second;
    }
    // Fallback for tensors not yet seen in a definition statement.
    return Define(buf);
  }

  bool NeedsInt64Promotion(const PrimExpr &index) {
    PrimType dtype = index.ty();
    if (!IsIntType(dtype) || dtype.bits() >= 64) {
      return false;
    }
    sym::ConstIntBound int_bound = GetSyncedAnalyzer()->const_int_bound(index);
    const int64_t type_max = int64_t{1} << (dtype.bits() - 1);
    const int64_t type_min = -(int64_t{1} << (dtype.bits() - 1));
    return int_bound->max_value >= (type_max - 1) ||
           int_bound->min_value < type_min;
  }

  Array<PrimExpr> GetSimplifiedElemOffset(const FlatInfo &info,
                                          const Array<PrimExpr> &indices) {
    Array<PrimExpr> flattened_indices =
        info.fold_view.ty()->ElemOffset(indices);
    Array<PrimExpr> safe_indices;
    safe_indices.reserve(flattened_indices.size());
    Int64Promoter promoter;
    for (const PrimExpr &index : flattened_indices) {
      if (NeedsInt64Promotion(index)) {
        safe_indices.push_back(promoter(index));
      } else {
        safe_indices.push_back(index);
      }
    }
    return this->IterMapSimplifyWithContext(safe_indices, false);
  }

  Map<Var, Var> BuildVarRemap() const {
    Map<Var, Var> var_remap;
    for (const auto &[orig_var, info] : flat_map_) {
      if (!info.flattened.same_as(orig_var)) {
        var_remap.Set(orig_var, info.flattened);
      }
    }
    return var_remap;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    auto base = Parent::Mutate_(op, inplace_mode);
    const bool base_unchanged = base.IsUnchanged();
    RegionStmt region = std::move(base)
                            .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                            .as_or_throw<RegionStmt>();
    if (!flat_map_.empty() && HasTrackedAttr(region->attrs)) {
      Map<Var, Var> var_remap = BuildVarRemap();
      if (!var_remap.empty()) {
        Map<String, ffi::Any> dict = region->attrs->dict;
        if (RemapAttrDict(&dict, var_remap, extern_tensors_)) {
          region.CopyOnWrite()->attrs = DictAttrs(std::move(dict));
          return Stmt(std::move(region));
        }
      }
    }
    return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                          : ffi::UnchangedOr<Stmt>(std::move(region));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        return MutateAllocTensor(op, call, inplace_mode);
      }
      if (call->op.same_as(tirx::decl_tensor_op())) {
        return MutateDeclTensor(op, call, inplace_mode);
      }
    }
    return Parent::Mutate_(op, inplace_mode);
  }

  ffi::UnchangedOr<Stmt> MutateAllocTensor(const BindObj *op,
                                           const CallObj *tensor_call,
                                           ffi::InplaceMode inplace_mode) {
    TensorVar orig_var = op->var.as_or_throw<TensorVar>();
    const FlatInfo &info = Define(orig_var);

    Array<Expr> args = tensor_call->args;
    if (!args.empty()) {
      args.Set(0, Mutate(args[0], inplace_mode).ValueOrUnchanged(args[0]));
    }

    ffi::Optional<Attrs> attrs = tensor_call->attrs;
    bool attrs_changed = false;
    if (!local_var_init_map_.empty()) {
      auto init_it = local_var_init_map_.find(orig_var);
      if (init_it != local_var_init_map_.end()) {
        Map<String, ffi::Any> dict;
        if (attrs.has_value()) {
          if (const auto *d = attrs.value().as<DictAttrsObj>()) {
            dict = d->dict;
          }
        }
        dict.Set(tl::attr::kLocalVarInit, (*init_it).second);
        attrs = DictAttrs(std::move(dict));
        attrs_changed = true;
      }
    }

    if (info.flattened.same_as(orig_var) && args.same_as(tensor_call->args) &&
        !attrs_changed) {
      return ffi::Unchanged();
    }
    return Bind(info.flattened,
                Call(info.flattened.ty(), tirx::alloc_tensor_op(),
                     std::move(args), std::move(attrs), {info.flattened.ty()},
                     tensor_call->loc),
                op->loc);
  }

  ffi::UnchangedOr<Stmt> MutateDeclTensor(const BindObj *op,
                                          const CallObj *tensor_call,
                                          ffi::InplaceMode inplace_mode) {
    TensorVar orig_var = op->var.as_or_throw<TensorVar>();
    Expr data = tensor_call->args[0];
    bool is_extern_tensor_source = false;
    if (const auto *call = data.as<CallObj>();
        call && call->op.same_as(tirx::tensor_data_ptr_op()) &&
        call->args.size() == 1) {
      if (const auto *var = call->args[0].as<VarObj>();
          var && var->ty.as<TensorTypeObj>()) {
        is_extern_tensor_source =
            extern_tensors_.count(
                ffi::GetRef<Var>(var).as_or_throw<TensorVar>()) > 0;
      }
    }
    if (!is_extern_tensor_source) {
      data = Mutate(data, inplace_mode).ValueOrUnchanged(data);
    }
    const FlatInfo &info = Define(orig_var);
    if (info.orig_is_bool && data->ty != info.flattened.ty()->DataPtrType()) {
      data = tirx::reinterpret(info.flattened.ty()->DataPtrType(),
                               std::move(data), tensor_call->loc);
    }
    if (info.flattened.same_as(orig_var) &&
        data.same_as(tensor_call->args[0])) {
      return ffi::Unchanged();
    }
    return Bind(info.flattened,
                Call(info.flattened.ty(), tirx::decl_tensor_op(),
                     {std::move(data)}, tensor_call->attrs,
                     {info.flattened.ty()}, tensor_call->loc),
                op->loc);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    TensorVar orig_tensor = op->dest.as_or_throw<TensorVar>();
    PrimExpr value =
        Mutate(op->value, inplace_mode).ValueOrUnchanged(op->value);
    Array<PrimExpr> indices =
        Mutate(op->indices, inplace_mode)
            .as_or_throw<ffi::UnchangedOr<Array<PrimExpr>>>()
            .ValueOrUnchanged(op->indices);

    tensors_used_.insert(orig_tensor);
    const FlatInfo &info = Lookup(orig_tensor);
    Array<PrimExpr> flattened_indices = GetSimplifiedElemOffset(info, indices);

    if (info.orig_is_bool ||
        (!IsBoolType(info.flattened.dtype()) && IsBoolType(value.ty()))) {
      PrimType target_ty = PrimType::Int(8).WithLanes(value.ty().lanes());
      if (value.ty() != target_ty) {
        value = prim::cast(std::move(value), target_ty, op->loc);
      }
    }
    return TensorStore(info.flattened, std::move(flattened_indices),
                       std::move(value), op->loc);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     ffi::InplaceMode inplace_mode) final {
    TensorVar orig_tensor = op->source.as_or_throw<TensorVar>();
    PrimType orig_load_ty = op->ty.as_or_throw<PrimType>();

    Array<PrimExpr> indices =
        Mutate(op->indices, inplace_mode)
            .as_or_throw<ffi::UnchangedOr<Array<PrimExpr>>>()
            .ValueOrUnchanged(op->indices);

    tensors_used_.insert(orig_tensor);
    const FlatInfo &info = Lookup(orig_tensor);
    bool load_returns_bool =
        IsBoolType(orig_load_ty) && !IsBoolType(info.flattened.dtype());
    Array<PrimExpr> flattened_indices = GetSimplifiedElemOffset(info, indices);

    TensorLoad load(info.flattened, std::move(flattened_indices), op->loc);
    if (load_returns_bool && !under_address_of_) {
      PrimType target_bool_ty = PrimType::Bool().WithLanes(load.ty().lanes());
      return prim::cast(std::move(load), target_bool_ty, op->loc);
    }
    return load;
  }

  ffi::UnchangedOr<Expr> Mutate_(const TensorRegionObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    auto orig_opt = op->source.as<TensorVar>();
    if (!orig_opt.has_value()) {
      return Parent::Mutate_(op, inplace_mode);
    }
    TensorVar orig_buf = orig_opt.value();
    tensors_used_.insert(orig_buf);
    const FlatInfo &info = Lookup(orig_buf);
    if (info.flattened.same_as(orig_buf)) {
      return Parent::Mutate_(op, inplace_mode);
    }

    Array<PrimExpr> min_values;
    Array<PrimExpr> max_values;
    min_values.reserve(op->region.size());
    max_values.reserve(op->region.size());
    for (const Range &range : op->region) {
      PrimExpr begin =
          Mutate(range->begin, inplace_mode).ValueOrUnchanged(range->begin);
      PrimExpr extent =
          Mutate(range->extent, inplace_mode).ValueOrUnchanged(range->extent);
      min_values.push_back(begin);
      max_values.push_back(begin + extent - MakeOne(extent.ty()));
    }

    Array<PrimExpr> flattened_min = GetSimplifiedElemOffset(info, min_values);
    Array<PrimExpr> flattened_max = GetSimplifiedElemOffset(info, max_values);

    Array<Range> flattened_ranges;
    ICHECK_EQ(flattened_min.size(), flattened_max.size());
    for (size_t i = 0; i < flattened_min.size(); ++i) {
      flattened_ranges.push_back(
          Range(flattened_min[i],
                flattened_max[i] + MakeOne(flattened_max[i].ty()), op->loc));
    }
    return TensorRegion(info.flattened, std::move(flattened_ranges), op->ty,
                        op->loc);
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (op->op.same_as(tirx::address_of_op()) ||
        op->op.same_as(tl::access_ptr())) {
      bool prev = under_address_of_;
      under_address_of_ = true;
      auto res = Parent::Mutate_(op, inplace_mode);
      under_address_of_ = prev;
      if (op->op.same_as(tl::access_ptr()) && !op->args.empty()) {
        Call call = std::move(res)
                        .ValueOrUnchanged(ffi::GetRef<Expr>(op))
                        .as_or_throw<Call>();
        if (auto orig_var = ExtractPointerRootVar(op->args[0])) {
          if (auto orig_tv = orig_var.value().as<TensorVar>()) {
            if (auto it = flat_map_.find(orig_tv.value());
                it != flat_map_.end()) {
              const FlatInfo &info = it->second;
              if (info.orig_is_bool &&
                  ffi::StructuralEqual()(op->ty,
                                         orig_tv.value().ty()->DataPtrType())) {
                Type new_ptr_ty = info.flattened.ty()->DataPtrType();
                if (!ffi::StructuralEqual()(call->ty, new_ptr_ty)) {
                  call.CopyOnWrite()->ty = std::move(new_ptr_ty);
                }
              }
            }
          }
        }
        if (call.get() == op) {
          return ffi::Unchanged();
        }
        return call;
      }
      return res;
    }

    if (op->op.same_as(tirx::masked_load_op()) ||
        op->op.same_as(tirx::masked_store_op())) {
      bool is_load = op->op.same_as(tirx::masked_load_op());
      TensorVar orig_tensor = op->args[0].as_or_throw<TensorVar>();
      Array<PrimExpr> indices;
      for (size_t i = is_load ? 1 : 2; i + 1 < op->args.size(); ++i) {
        indices.push_back(Mutate(op->args[i], inplace_mode)
                              .ValueOrUnchanged(op->args[i])
                              .as_or_throw<PrimExpr>());
      }
      tensors_used_.insert(orig_tensor);
      const FlatInfo &info = Lookup(orig_tensor);
      Array<Expr> args{info.flattened};
      if (!is_load) {
        PrimExpr val = Mutate(op->args[1], inplace_mode)
                           .ValueOrUnchanged(op->args[1])
                           .as_or_throw<PrimExpr>();
        if (info.orig_is_bool ||
            (!IsBoolType(info.flattened.dtype()) && IsBoolType(val.ty()))) {
          val =
              prim::cast(std::move(val),
                         PrimType::Int(8).WithLanes(val.ty().lanes()), op->loc);
        }
        args.push_back(std::move(val));
      }
      for (const PrimExpr &index : GetSimplifiedElemOffset(info, indices)) {
        args.push_back(index);
      }
      args.push_back(Mutate(op->args[op->args.size() - 1], inplace_mode)
                         .ValueOrUnchanged(op->args[op->args.size() - 1]));

      Type call_ty = op->ty;
      bool load_returns_bool = false;
      if (is_load) {
        if (auto pty = op->ty.as<PrimType>();
            pty.has_value() && IsBoolType(pty.value()) &&
            !IsBoolType(info.flattened.dtype())) {
          load_returns_bool = true;
          call_ty = PrimType::Int(8).WithLanes(pty.value().lanes());
        }
      }
      Call new_call(call_ty, op->op, std::move(args), op->attrs, op->ty_args,
                    op->loc);
      if (load_returns_bool) {
        return prim::cast(new_call.as_or_throw<PrimExpr>(),
                          op->ty.as_or_throw<PrimType>(), op->loc);
      }
      return new_call;
    }

    if (op->op.same_as(tirx::tensor_data_ptr_op()) && op->args.size() == 1) {
      if (auto var = op->args[0].as<Var>();
          var.has_value() && var.value()->ty.as<TensorTypeObj>()) {
        TensorVar original = var.value().as_or_throw<TensorVar>();
        tensors_used_.insert(original);
        return Lookup(original).flattened.data();
      }
    }

    auto res = Parent::Mutate_(op, inplace_mode);
    Call call = std::move(res)
                    .ValueOrUnchanged(ffi::GetRef<Expr>(op))
                    .as_or_throw<Call>();
    if (call->op.same_as(tirx::ptr_byte_offset_op()) &&
        call->args.size() == 2U) {
      PrimExpr byte_offset = call->args[1].as_or_throw<PrimExpr>();
      if (NeedsInt64Promotion(byte_offset)) {
        Int64Promoter promoter;
        call.CopyOnWrite()->args.Set(1, promoter(byte_offset));
      }
      if (auto orig_var = ExtractPointerRootVar(op->args[0])) {
        if (auto orig_tv = orig_var.value().as<TensorVar>()) {
          if (auto it = flat_map_.find(orig_tv.value());
              it != flat_map_.end()) {
            const FlatInfo &info = it->second;
            if (info.orig_is_bool &&
                ffi::StructuralEqual()(op->ty,
                                       orig_tv.value().ty()->DataPtrType())) {
              Type new_ptr_ty = info.flattened.ty()->DataPtrType();
              if (!ffi::StructuralEqual()(call->ty, new_ptr_ty)) {
                call.CopyOnWrite()->ty = std::move(new_ptr_ty);
              }
            }
          }
        }
      }
    }
    if (call.get() == op) {
      return ffi::Unchanged();
    }
    return call;
  }

  bool under_address_of_{false};
  std::unordered_set<TensorVar, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      extern_tensors_;
  std::unordered_set<TensorVar, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      tensors_used_;
  std::unordered_map<TensorVar, FlatInfo, ffi::ObjectPtrHash,
                     ffi::ObjectPtrEqual>
      flat_map_;
  Map<Var, PrimExpr> local_var_init_map_;
};

} // namespace

tirx::Function FlattenBufferRewriter(tirx::Function f) {
  return BufferFlattener::Flatten(std::move(f));
}

using namespace tirx::transform;
tvm::transform::Pass FlattenBuffer() {
  auto pass_func = [](tirx::Function f, IRModule m,
                      tvm::transform::PassContext ctx) {
    (void)m;
    (void)ctx;
    return FlattenBufferRewriter(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.FlattenBuffer");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.FlattenBuffer", FlattenBuffer);
}

} // namespace tl
} // namespace tvm
