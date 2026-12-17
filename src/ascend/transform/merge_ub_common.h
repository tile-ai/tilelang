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
 * \file merge_ub_common.h
 * \brief Allocation planning and rewriting shared by Ascend MergeUB passes.
 */

#pragma once

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onchip_memory_limits.h"
#include "op/builtin.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/access_ptr_utils.h"

namespace tvm {
namespace tl {
namespace merge_ub {

using AllocationMap = std::unordered_map<const VarObj *, tirx::TensorVar>;
using AllocationOrder = std::vector<const VarObj *>;
using BufferByteOffsetMap = std::unordered_map<const VarObj *, PrimExpr>;

struct MemoryPlan {
  BufferByteOffsetMap byte_offsets;
  PrimExpr total_size{IntImm::Int32(0)};
  /*!
   * \brief Aligned byte size of all constant-sized allocations in this plan.
   * Dynamic extents are placed after this prefix. Both alias and sequential
   * plans keep this equal to the planned constant arena (including alignment
   * padding); a merged UB plan is the aligned common arena plus the larger
   * private AIV arena.
   */
  int64_t constant_arena_bytes{0};
};

inline bool IsDynamicSharedMemory(const VarObj *var) {
  auto scope_opt = GetVarMemoryScope(var);
  if (!scope_opt.has_value()) {
    return false;
  }
  const ffi::String scope = scope_opt.value().name();
  std::string_view sv(scope.data(), scope.size());
  if (sv == "shared.dyn") {
    return true;
  }
  return sv.rfind("shared.", 0) == 0 && sv.size() >= 4 &&
         sv.compare(sv.size() - 4, 4, ".dyn") == 0;
}

inline bool IsDynamicSharedMemory(const Var &buffer_var) {
  return IsDynamicSharedMemory(buffer_var.get());
}

inline bool IsScopeMemory(const VarObj *var, const std::string &target_scope) {
  auto scope_opt = GetVarMemoryScope(var);
  if (!scope_opt.has_value()) {
    return false;
  }
  const ffi::String scope = scope_opt.value().name();
  return std::string_view(scope.data(), scope.size()) == target_scope;
}

inline bool IsScopeMemory(const Var &buffer_var,
                          const std::string &target_scope) {
  return IsScopeMemory(buffer_var.get(), target_scope);
}

inline int AscendScopeAlignBytes(const std::string &scope) {
  if (auto spec = ascend::GetOnChipMemoryPoolSpec(scope)) {
    return spec->alignment;
  }
  return 0;
}

inline int AscendScopeAlignBytes(const tirx::TensorVar &tv) {
  if (!tv.defined())
    return 0;
  const ffi::String scope = tv.scope().name();
  return AscendScopeAlignBytes(std::string(scope.data(), scope.size()));
}

inline int64_t SaturatingAddBytes(int64_t lhs, int64_t rhs) {
  constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
  if (lhs > kMaxI64 - rhs)
    return kMaxI64;
  return lhs + rhs;
}

inline int64_t AlignUpBytes(int64_t value, int alignment) {
  if (alignment <= 1)
    return value;
  int64_t align = static_cast<int64_t>(alignment);
  int64_t remainder = value % align;
  if (remainder == 0)
    return value;
  return SaturatingAddBytes(value, align - remainder);
}

inline int64_t PackedBytesFromElems(int64_t elements, int elem_bits) {
  return (elem_bits % 8 == 0) ? elements * (elem_bits / 8)
                              : (elements * elem_bits + 7) / 8;
}

inline PrimExpr PackedBytesFromElems(PrimExpr elements, int elem_bits) {
  if (elem_bits % 8 == 0)
    return elements * MakeConst(elements.ty(), elem_bits / 8);
  return tvm::floordiv(elements * MakeConst(elements.ty(), elem_bits) +
                           MakeConst(elements.ty(), 7),
                       MakeConst(elements.ty(), 8));
}

inline PrimExpr AlignPrimExpr(const PrimExpr &value, int alignment) {
  if (alignment <= 1)
    return value;
  PrimType dtype = value.ty();
  ICHECK(IsIntType(dtype) || IsUIntType(dtype))
      << "Expected integer dtype for alignment, but got " << dtype;
  PrimExpr align_expr = MakeConst(dtype, alignment);
  PrimExpr adjust = MakeConst(dtype, alignment - 1);
  return tvm::indexdiv(value + adjust, align_expr) * align_expr;
}

/*!
 * \brief Exact packed byte size for a statically shaped allocation.
 *
 * Returns `std::nullopt` if any extent is symbolic. Saturates at `INT64_MAX`
 * on 64-bit overflow so oversized allocations never wrap below capacity.
 */
inline std::optional<int64_t>
GetStaticBufferSizeBytes(const tirx::TensorVar &tv) {
  int64_t elem_bits =
      static_cast<int64_t>(tv.dtype().bits()) * tv.dtype().lanes();
  if (elem_bits <= 0)
    return std::nullopt;
  constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
  int64_t elements = 1;
  for (const PrimExpr &extent : tv.shape()) {
    auto imm = AsConstInt(extent);
    if (!imm.has_value())
      return std::nullopt;
    if (*imm <= 0)
      return int64_t{0};
    if (elements > kMaxI64 / *imm)
      return kMaxI64;
    elements *= *imm;
  }
  if (elem_bits % 8 == 0) {
    int64_t elem_bytes = elem_bits / 8;
    if (elements > kMaxI64 / elem_bytes)
      return kMaxI64;
    return elements * elem_bytes;
  }
  if (elements > (kMaxI64 - 7) / elem_bits)
    return kMaxI64;
  return (elements * elem_bits + 7) / 8;
}

inline PrimExpr GetBufferSizeBytes(const tirx::TensorVar &tv,
                                   const PrimType &result_dtype) {
  if (std::optional<int64_t> static_bytes = GetStaticBufferSizeBytes(tv)) {
    return MakeConst(result_dtype, static_bytes.value());
  }
  PrimType size_dtype = PrimType::Int(32);
  if (!tv.shape().empty())
    size_dtype = tv.shape()[0].ty();
  if (!IsIntType(size_dtype) && !IsUIntType(size_dtype))
    size_dtype = PrimType::Int(32);
  if ((IsIntType(result_dtype) || IsUIntType(result_dtype)) &&
      result_dtype.bits() > size_dtype.bits()) {
    size_dtype = result_dtype;
  }

  PrimExpr total_elems = MakeConst(size_dtype, 1);
  for (const PrimExpr &extent : tv.shape()) {
    PrimExpr normalized_extent = extent;
    if (normalized_extent.ty() != size_dtype)
      normalized_extent = prim::cast(normalized_extent, size_dtype);
    total_elems = total_elems * normalized_extent;
  }
  int elem_bits = tv.dtype().bits() * tv.dtype().lanes();
  PrimExpr size_bytes = PackedBytesFromElems(total_elems, elem_bits);
  if (size_bytes.ty() != result_dtype)
    size_bytes = prim::cast(size_bytes, result_dtype);
  return size_bytes;
}

inline bool IsVirtualThreadLaunch(const RegionStmtObj *op) {
  if (!op->op.same_as(tirx::launch_thread_op()) || op->args.empty()) {
    return false;
  }
  if (const auto *tag = op->args[0].as<StringImmObj>()) {
    std::string_view sv(tag->value.data(), tag->value.size());
    return sv.rfind("vthread", 0) == 0;
  }
  return false;
}

/*!
 * \brief Fail when one Ascend scope's planned footprint exceeds its capacity.
 *
 * A constant footprint is compared directly. A symbolic one fails when the
 * analyzer proves the overflow, or when `constant_arena_bytes` already exceeds
 * the capacity. Non-Ascend or missing targets skip the check.
 */
inline void CheckOnChipCapacity(const std::string &scope,
                                const PrimExpr &footprint,
                                int64_t constant_arena_bytes,
                                const ffi::Optional<Target> &target,
                                bool has_simt_vf) {
  if (!target.has_value() || !TargetIsAscend(target.value()) ||
      !footprint.defined())
    return;
  // SS static total size (3072 B) and MIX 1:2 kernel mode are validated in
  // CodeGenTileLangAscend with a dedicated SS diagnostic.
  if (scope == "shared.ss" || scope == "shared.ss.dyn")
    return;
  auto spec = ascend::GetOnChipMemoryPoolSpec(scope, target, has_simt_vf);
  if (!spec.has_value() || spec->capacity <= 0)
    return;
  const char *name = spec->name;
  const int64_t capacity = spec->capacity;

  sym::Analyzer analyzer;
  PrimExpr required = analyzer->Simplify(footprint);
  auto constant = AsConstInt(required);
  bool overflows =
      constant.has_value()
          ? constant.value() > capacity
          : analyzer->CanProve(required > MakeConst(required.ty(), capacity));
  if (!overflows && !constant.has_value() && constant_arena_bytes > capacity) {
    // A bare extent is not assumed non-negative, so the analyzer may not bound
    // a symbolic footprint. The planned constant arena is a lower bound.
    required = MakeConst(PrimType::Int(64), constant_arena_bytes);
    overflows = true;
  }
  if (!overflows)
    return;
  if (auto imm = AsConstInt(required))
    LOG(FATAL) << name << " memory overflow: " << imm.value()
               << " bytes required (capacity " << capacity << " bytes).";
  LOG(FATAL) << name << " memory overflow: " << required
             << " bytes required (capacity " << capacity << " bytes).";
}

class AllocateCollector : public tirx::StmtExprVisitor {
public:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        if (auto tv_opt = op->var.as<tirx::TensorVar>()) {
          const tirx::TensorVar &tv = tv_opt.value();
          const VarObj *key = tv.get();
          if (IsDynamicSharedMemory(key)) {
            if (dyn_shmem_allocs.emplace(key, tv).second)
              dyn_shmem_order.push_back(key);
          } else {
            const ffi::String scope_str = tv.scope().name();
            std::string scope(scope_str.data(), scope_str.size());
            for (const char *candidate :
                 {"shared.l0a", "shared.l0b", "shared.l0c", "shared.l1",
                  "shared.ss"}) {
              if (scope != candidate)
                continue;
              if (ascend_scope_allocs[candidate].emplace(key, tv).second)
                ascend_scope_order[candidate].push_back(key);
              break;
            }
          }
        }
      }
    }
    return tirx::StmtExprVisitor::Visit_(op);
  }

  AllocationMap dyn_shmem_allocs;
  std::unordered_map<std::string, AllocationMap> ascend_scope_allocs;
  AllocationOrder dyn_shmem_order;
  std::unordered_map<std::string, AllocationOrder> ascend_scope_order;
};

inline MemoryPlan BuildSequentialPlan(const AllocationMap &allocations,
                                      int align_bytes) {
  MemoryPlan plan;
  if (allocations.empty()) {
    plan.total_size = MakeConst(PrimType::Int(32), 0);
    return plan;
  }

  std::vector<const VarObj *> sorted_vars;
  sorted_vars.reserve(allocations.size());
  for (const auto &[var, _] : allocations)
    sorted_vars.push_back(var);
  std::sort(sorted_vars.begin(), sorted_vars.end(),
            [](const VarObj *lhs, const VarObj *rhs) {
              return std::string_view(lhs->name.data(), lhs->name.size()) <
                     std::string_view(rhs->name.data(), rhs->name.size());
            });

  // Lay out constant-sized allocations first in int64 with full alignment so
  // `constant_arena_bytes` is the exact aligned static prefix, matching
  // BuildAliasMemoryPlan's layout invariant.
  std::vector<const VarObj *> dynamic_vars;
  int64_t arena_top = 0;
  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  for (const VarObj *var : sorted_vars) {
    const tirx::TensorVar &tv = allocations.at(var);
    std::optional<int64_t> bytes = GetStaticBufferSizeBytes(tv);
    if (!bytes.has_value()) {
      dynamic_vars.push_back(var);
      continue;
    }
    int alignment = std::max(align_bytes, AscendScopeAlignBytes(tv));
    arena_top = AlignUpBytes(arena_top, alignment);
    PrimType offset_dtype =
        arena_top <= kMaxI32 ? PrimType::Int(32) : PrimType::Int(64);
    plan.byte_offsets.insert_or_assign(var, MakeConst(offset_dtype, arena_top));
    arena_top = SaturatingAddBytes(arena_top, bytes.value());
  }
  arena_top = AlignUpBytes(arena_top, align_bytes);
  plan.constant_arena_bytes = arena_top;

  PrimType offset_dtype = PrimType::Int(64);
  PrimExpr cursor = MakeConst(offset_dtype, arena_top);
  for (const VarObj *var : dynamic_vars) {
    const tirx::TensorVar &tv = allocations.at(var);
    int alignment = std::max(align_bytes, AscendScopeAlignBytes(tv));
    cursor = AlignPrimExpr(cursor, alignment);
    plan.byte_offsets.insert_or_assign(var, cursor);
    cursor = cursor + GetBufferSizeBytes(tv, offset_dtype);
  }
  plan.total_size = AlignPrimExpr(cursor, align_bytes);
  return plan;
}

class SharedMemoryRewriter : public tirx::StmtExprMutator {
public:
  SharedMemoryRewriter(const AllocationMap &allocations, bool verbose = false,
                       int align_bytes = 0,
                       const std::string &merged_name = "buf_dyn_shmem",
                       const std::string &merged_scope = "shared.dyn",
                       const std::string &target_scope = "")
      : allocations_(allocations), verbose_(verbose), align_bytes_(align_bytes),
        merged_name_(merged_name.empty() ? "buf_dyn_shmem" : merged_name),
        merged_scope_(merged_scope.empty() ? "shared.dyn" : merged_scope),
        target_scope_(target_scope) {}

  void SetPlan(MemoryPlan plan) {
    buffer_byte_offsets_ = std::move(plan.byte_offsets);
    merged_alloc_size_ = std::move(plan.total_size);
    var_remap_.clear();
    if (!allocations_.empty()) {
      runtime::MemoryScope scope = runtime::MemoryScope::Get(merged_scope_);
      tirx::TensorType merged_ty({merged_alloc_size_}, PrimType::UInt(8),
                                 scope);
      merged_buf_var_ = tirx::TensorVar(merged_name_, merged_ty);
      for (const auto &[var, orig_tv] : allocations_) {
        if (orig_tv.scope() != scope) {
          tirx::TensorType orig_ty = orig_tv.ty();
          tirx::TensorType new_ty(orig_ty->shape, orig_ty->dtype, scope,
                                  orig_ty->data_alignment, orig_ty->layout,
                                  orig_ty->loc);
          var_remap_.emplace(
              var, tirx::TensorVar(orig_tv->name, new_ty, orig_tv->loc));
        }
      }
    }
  }

  Stmt Rewrite(Stmt stmt) {
    stmt = Mutate(stmt, ffi::InplaceMode::kDisallow)
               .ValueOrUnchanged(std::move(stmt));
    if (!allocated_ && !allocations_.empty() && merged_buf_var_.has_value()) {
      stmt = PrependMergedAllocation(std::move(stmt));
    }
    return stmt;
  }

private:
  using Parent = tirx::StmtExprMutator;

  Stmt PrependMergedAllocation(Stmt body) {
    const tirx::TensorVar &merged_buf = merged_buf_var_.value();
    if (verbose_) {
      LOG(DEBUG) << "Memory Allocation Plan for Ascend UB:";
      LOG(DEBUG) << "  Merged Buffer Name: " << merged_buf->name;
      LOG(DEBUG) << "  Total Merged Size: " << merged_alloc_size_ << " bytes";
      for (const auto &[var, byte_offset] : buffer_byte_offsets_) {
        auto allocation = allocations_.find(var);
        if (allocation == allocations_.end())
          continue;
        const tirx::TensorVar &tv = allocation->second;
        PrimExpr buffer_size_bytes = GetBufferSizeBytes(tv, PrimType::Int(32));
        LOG(DEBUG) << "    Buffer: " << var->name << " (Type: " << tv.dtype()
                   << ")"
                   << ", Start Offset: " << byte_offset
                   << ", Size: " << buffer_size_bytes << " bytes";
      }
      LOG(DEBUG) << "End of Memory Allocation Plan.";
    }
    allocated_ = true;
    ffi::Array<Stmt> sequence;
    sequence.push_back(
        Bind(merged_buf,
             Call(merged_buf.ty(), tirx::alloc_tensor_op(), {}, std::nullopt,
                  {merged_buf.ty()}, merged_buf->loc),
             merged_buf->loc));
    if (const auto *body_seq = body.as<SeqStmtObj>()) {
      for (const Stmt &s : body_seq->seq) {
        sequence.push_back(s);
      }
    } else {
      sequence.push_back(body);
    }
    return SeqStmt(std::move(sequence), body->loc);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    if (op->op.same_as(tirx::launch_thread_op()) &&
        !IsVirtualThreadLaunch(op) && !allocated_ && !allocations_.empty() &&
        merged_buf_var_.has_value()) {
      allocated_ = true;
      Stmt mutated_body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
      Stmt new_body = PrependMergedAllocation(std::move(mutated_body));
      RegionStmt region = ffi::GetRef<RegionStmt>(op);
      region.CopyOnWrite()->body = std::move(new_body);
      return Stmt(std::move(region));
    }
    return Parent::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op()) &&
          IsAppropriateSharedMemory(op->var.get()) &&
          IsManagedAllocation(op->var.get())) {
        auto offset_it = buffer_byte_offsets_.find(op->var.get());
        ICHECK(offset_it != buffer_byte_offsets_.end())
            << "Ascend buffer allocation " << op->var->name
            << " was collected for merging but was not assigned an offset.";
        tirx::TensorVar view_tv =
            GetRemappedTensor(allocations_.at(op->var.get()));
        PrimExpr byte_off = offset_it->second;
        Expr ptr_arg = IsConstInt(byte_off, 0)
                           ? merged_buf_var_.value().data()
                           : MakePtrByteOffset(view_tv.ty()->DataPtrType(),
                                               merged_buf_var_.value().data(),
                                               std::move(byte_off), call->loc);
        return Stmt(Bind(view_tv,
                         Call(view_tv.ty(), tirx::decl_tensor_op(),
                              {std::move(ptr_arg)}, std::nullopt,
                              {view_tv.ty()}, call->loc),
                         op->loc));
      }
      if (call->op.same_as(tirx::decl_tensor_op()) && !call->args.empty()) {
        Expr new_arg =
            Mutate(call->args[0], mode).ValueOrUnchanged(call->args[0]);
        if (auto tv_opt = op->var.as<tirx::TensorVar>();
            tv_opt.has_value() && !var_remap_.empty()) {
          if (auto root = ExtractPointerRootVar(call->args[0]);
              root.has_value() && var_remap_.count(root.value().get())) {
            runtime::MemoryScope scope =
                runtime::MemoryScope::Get(merged_scope_);
            const tirx::TensorVar &orig_tv = tv_opt.value();
            if (orig_tv.scope() != scope) {
              tirx::TensorType orig_ty = orig_tv.ty();
              tirx::TensorType new_ty(orig_ty->shape, orig_ty->dtype, scope,
                                      orig_ty->data_alignment, orig_ty->layout,
                                      orig_ty->loc);
              tirx::TensorVar new_tv(orig_tv->name, new_ty, orig_tv->loc);
              var_remap_.emplace(orig_tv.get(), new_tv);
              return Stmt(Bind(new_tv,
                               Call(new_tv.ty(), tirx::decl_tensor_op(),
                                    {std::move(new_arg)}, call->attrs,
                                    {new_tv.ty()}, call->loc),
                               op->loc));
            }
          }
        }
        if (new_arg.same_as(call->args[0])) {
          return ffi::Unchanged();
        }
        return Stmt(Bind(op->var,
                         Call(call->ty, call->op, {std::move(new_arg)},
                              call->attrs, call->ty_args, call->loc),
                         op->loc));
      }
    }
    if (!var_remap_.empty() && op->var->ty.as<PtrTypeObj>() != nullptr) {
      Expr new_val = Mutate(op->value, mode).ValueOrUnchanged(op->value);
      if (!new_val.same_as(op->value) &&
          new_val->ty.as<PtrTypeObj>() != nullptr &&
          !ffi::StructuralEqual()(new_val->ty, op->var->ty)) {
        Var new_var(op->var->name, new_val->ty, op->var->loc);
        var_remap_.emplace(op->var.get(), new_var);
        return Stmt(Bind(std::move(new_var), std::move(new_val), op->loc));
      }
      if (new_val.same_as(op->value)) {
        return ffi::Unchanged();
      }
      return Stmt(Bind(op->var, std::move(new_val), op->loc));
    }
    return Parent::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                 ffi::InplaceMode mode) final {
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      return Parent::Mutate_(op, mode);
    }
    if (auto it = var_remap_.find(op); it != var_remap_.end()) {
      return Expr(it->second);
    }
    return Parent::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode mode) final {
    if (var_remap_.empty()) {
      return Parent::Mutate_(op, mode);
    }
    bool remapped_ptr_base = false;
    if (op->ty.as<PtrTypeObj>() != nullptr && !op->args.empty()) {
      if (auto root = ExtractPointerRootVar(op->args[0]);
          root.has_value() && var_remap_.count(root.value().get())) {
        remapped_ptr_base = true;
      }
    }
    auto res = Parent::Mutate_(op, mode);
    if (!remapped_ptr_base) {
      return res;
    }
    Expr mutated = res.IsUnchanged() ? Expr(ffi::GetRef<Call>(op))
                                     : std::move(res).ValueUnchecked();
    const auto *call = mutated.as<CallObj>();
    if (!call) {
      return mutated;
    }
    Type new_ty = UpdatePtrScope(call->ty);
    if (ffi::StructuralEqual()(new_ty, call->ty)) {
      return res.IsUnchanged() ? ffi::UnchangedOr<Expr>(ffi::Unchanged())
                               : ffi::UnchangedOr<Expr>(std::move(mutated));
    }
    return Expr(Call(std::move(new_ty), call->op, call->args, call->attrs,
                     call->ty_args, call->loc));
  }

  Type UpdatePtrScope(const Type &ty) const {
    if (const auto *ptr = ty.as<PtrTypeObj>()) {
      runtime::MemoryScope scope = runtime::MemoryScope::Get(merged_scope_);
      if (ptr->scope != scope) {
        return PtrType(ptr->element_type, scope);
      }
    }
    return ty;
  }

  tirx::TensorVar GetRemappedTensor(const tirx::TensorVar &tensor) const {
    if (auto it = var_remap_.find(tensor.get()); it != var_remap_.end()) {
      return it->second.as_or_throw<tirx::TensorVar>();
    }
    return tensor;
  }

  bool IsManagedAllocation(const VarObj *buffer_var) const {
    return allocations_.count(buffer_var);
  }

  bool IsAppropriateSharedMemory(const VarObj *var) const {
    if (!target_scope_.empty())
      return IsScopeMemory(var, target_scope_);
    return IsDynamicSharedMemory(var);
  }

  AllocationMap allocations_;
  bool verbose_{false};
  int align_bytes_{16};
  std::string merged_name_;
  std::string merged_scope_;
  std::string target_scope_;
  ffi::Optional<tirx::TensorVar> merged_buf_var_;
  PrimExpr merged_alloc_size_{IntImm::Int32(0)};
  BufferByteOffsetMap buffer_byte_offsets_;
  std::unordered_map<const VarObj *, Var> var_remap_;
  bool allocated_{false};
};

template <typename Planner>
Stmt MergeAllocations(
    Stmt stmt, int align_bytes, bool verbose, bool rewrite_allocations,
    const Planner &planner, const ffi::Optional<Target> &target,
    bool has_simt_vf,
    const std::unordered_set<std::string> &required_scopes = {}) {
  auto collector = ffi::make_object<AllocateCollector>();
  collector->Visit(stmt);
  const bool check_capacity =
      target.has_value() && TargetIsAscend(target.value());
  auto process_scope =
      [&](const std::string &scope_key, const AllocationMap &allocations,
          const AllocationOrder &allocation_order,
          const std::string &target_scope, const std::string &merged_name,
          const std::string &merged_scope) {
        if (allocations.empty())
          return;
        const bool should_rewrite =
            rewrite_allocations &&
            (allocations.size() > 1 || required_scopes.count(scope_key));
        if (!should_rewrite && !check_capacity)
          return;
        MemoryPlan plan = planner(stmt, allocations, allocation_order,
                                  target_scope, align_bytes, verbose);
        if (check_capacity) {
          CheckOnChipCapacity(scope_key, plan.total_size,
                              plan.constant_arena_bytes, target, has_simt_vf);
        }
        if (!should_rewrite)
          return;
        auto rewriter = ffi::make_object<SharedMemoryRewriter>(
            allocations, verbose, align_bytes, merged_name, merged_scope,
            target_scope);
        rewriter->SetPlan(std::move(plan));
        stmt = rewriter->Rewrite(std::move(stmt));
      };

  process_scope("shared.dyn", collector->dyn_shmem_allocs,
                collector->dyn_shmem_order, "", "", "");

  std::vector<std::string> scopes;
  scopes.reserve(collector->ascend_scope_allocs.size());
  for (const auto &[scope, _] : collector->ascend_scope_allocs)
    scopes.push_back(scope);
  std::sort(scopes.begin(), scopes.end());
  const AllocationOrder empty_order;
  for (const std::string &scope : scopes) {
    const AllocationMap &allocations = collector->ascend_scope_allocs.at(scope);
    auto order = collector->ascend_scope_order.find(scope);
    const AllocationOrder &allocation_order =
        order == collector->ascend_scope_order.end() ? empty_order
                                                     : order->second;
    std::string suffix = scope.substr(7);
    process_scope(scope, allocations, allocation_order, scope,
                  "buf_dyn_" + suffix, scope + ".dyn");
  }
  return stmt;
}

} // namespace merge_ub
} // namespace tl
} // namespace tvm
