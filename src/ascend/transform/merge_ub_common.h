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

inline PrimExpr AddBufferOffset(PrimExpr index, PrimExpr offset) {
  if (offset.ty().IsScalar()) {
    if (const auto *ramp = index.as<prim::RampObj>()) {
      if (ramp->base.ty() == offset.ty()) {
        if (IsConstInt(offset, 0)) {
          return index;
        }
        return prim::Ramp(ramp->base + offset, ramp->stride, ramp->lanes,
                          ramp->loc);
      }
    }
  }
  return std::move(index) + std::move(offset);
}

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

inline PrimExpr PackedElemsFromBytes(PrimExpr bytes, int elem_bits) {
  return tvm::floordiv(bytes * MakeConst(bytes.ty(), 8),
                       MakeConst(bytes.ty(), elem_bits));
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
      } else if (call->op.same_as(tirx::decl_tensor_op()) &&
                 !call->args.empty()) {
        UnpackedPointerExpr unpacked = UnpackPointerExpr(call->args[0]);
        if (unpacked.var.has_value()) {
          const Var &src = unpacked.var.value();
          Var root = tensor_aliases.Get(src).value_or(src);
          tensor_aliases.Set(op->var, root);
          PrimExpr total_alias_off = unpacked.has_byte_offset
                                         ? unpacked.byte_offset
                                         : MakeConst(PrimType::Int(32), 0);
          if (auto it = alias_byte_offsets.find(src.get());
              it != alias_byte_offsets.end()) {
            total_alias_off = AddByteOffsets(it->second, total_alias_off);
          }
          if (!IsConstInt(total_alias_off, 0)) {
            alias_byte_offsets.insert_or_assign(op->var.get(), total_alias_off);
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
  ffi::Map<Var, Var> tensor_aliases;
  BufferByteOffsetMap alias_byte_offsets;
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
  SharedMemoryRewriter(const AllocationMap &allocations,
                       ffi::Map<Var, Var> tensor_aliases = {},
                       bool verbose = false, int align_bytes = 0,
                       const std::string &merged_name = "buf_dyn_shmem",
                       const std::string &merged_scope = "shared.dyn",
                       const std::string &target_scope = "",
                       BufferByteOffsetMap alias_byte_offsets = {})
      : allocations_(allocations), tensor_aliases_(std::move(tensor_aliases)),
        alias_byte_offsets_(std::move(alias_byte_offsets)), verbose_(verbose),
        align_bytes_(align_bytes),
        merged_name_(merged_name.empty() ? "buf_dyn_shmem" : merged_name),
        merged_scope_(merged_scope.empty() ? "shared.dyn" : merged_scope),
        target_scope_(target_scope) {}

  void SetPlan(MemoryPlan plan) {
    buffer_byte_offsets_ = std::move(plan.byte_offsets);
    merged_alloc_size_ = std::move(plan.total_size);
    if (!allocations_.empty()) {
      runtime::MemoryScope scope = runtime::MemoryScope::Get(merged_scope_);
      tirx::TensorType merged_ty({merged_alloc_size_}, PrimType::UInt(8),
                                 scope);
      merged_buf_var_ = tirx::TensorVar(merged_name_, merged_ty);
      PrepareTypedViews(scope);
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

  void PrepareTypedViews(const runtime::MemoryScope &merged_scope) {
    typed_view_map_.clear();
    typed_view_bindings_.clear();
    std::vector<const VarObj *> sorted_vars;
    sorted_vars.reserve(allocations_.size());
    for (const auto &[var, _] : allocations_) {
      sorted_vars.push_back(var);
    }
    std::sort(sorted_vars.begin(), sorted_vars.end(),
              [](const VarObj *lhs, const VarObj *rhs) {
                return std::string_view(lhs->name.data(), lhs->name.size()) <
                       std::string_view(rhs->name.data(), rhs->name.size());
              });
    const tirx::TensorVar &merged_buf = merged_buf_var_.value();
    for (const VarObj *var : sorted_vars) {
      const tirx::TensorVar &orig = allocations_.at(var);
      if (orig.dtype() == PrimType::UInt(8)) {
        typed_view_map_.emplace(var, merged_buf);
        continue;
      }
      PrimExpr view_len = PackedElemsFromBytes(
          merged_alloc_size_, orig.dtype().bits() * orig.dtype().lanes());
      tirx::TensorType view_ty({view_len}, orig.dtype(), merged_scope);
      tirx::TensorVar view_var(orig->name, view_ty, orig->loc);
      typed_view_map_.emplace(var, view_var);
      typed_view_bindings_.push_back(
          Bind(view_var,
               Call(view_var.ty(), tirx::decl_tensor_op(), {merged_buf.data()},
                    std::nullopt, {view_var.ty()}, orig->loc),
               orig->loc));
    }
  }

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
    for (const Stmt &view_binding : typed_view_bindings_) {
      sequence.push_back(view_binding);
    }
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
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        if (IsAppropriateSharedMemory(op->var.get()) &&
            IsManagedAllocation(op->var.get())) {
          return Stmt(Evaluate(MakeConst(PrimType::Int(32), 0), op->loc));
        }
        return Parent::Mutate_(op, mode);
      }
      if (call->op.same_as(tirx::decl_tensor_op()) && !call->args.empty()) {
        if (auto src = ExtractPointerRootVar(call->args[0])) {
          Var root = ResolveRoot(src.value());
          if (IsAppropriateSharedMemory(root.get()) &&
              IsManagedAllocation(root.get())) {
            tirx::TensorVar view_tv = op->var.as_or_throw<tirx::TensorVar>();
            return Stmt(Bind(view_tv,
                             Call(view_tv.ty(), tirx::decl_tensor_op(),
                                  {merged_buf_var_.value().data()},
                                  std::nullopt, {view_tv.ty()}, call->loc),
                             op->loc));
          }
        }
      }
    }
    return Parent::Mutate_(op, mode);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     ffi::InplaceMode mode) final {
    auto indices_res =
        Mutate(op->indices, mode)
            .as_or_throw<ffi::UnchangedOr<ffi::Array<PrimExpr>>>();
    tirx::TensorVar tensor = op->source.as_or_throw<tirx::TensorVar>();
    Var root = ResolveRoot(tensor);
    if (IsAppropriateSharedMemory(root.get()) &&
        IsManagedAllocation(root.get())) {
      ffi::Array<PrimExpr> indices =
          std::move(indices_res).ValueOrUnchanged(op->indices);
      ICHECK_EQ(indices.size(), 1U)
          << "MergeUBAllocations expects flat memory buffers, and is to be run "
             "after FlattenBuffer";
      indices.Set(0, AddBufferOffset(indices[0],
                                     GetBufferOffset(tensor, tensor.dtype())));
      return PrimExpr(
          TensorLoad(GetUpdatedTensor(tensor), std::move(indices), op->loc));
    }
    if (indices_res.UnchangedOrSameAs(op->indices)) {
      return ffi::Unchanged();
    }
    return PrimExpr(
        TensorLoad(tensor, std::move(indices_res).ValueUnchecked(), op->loc));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode mode) final {
    auto value_res = Mutate(op->value, mode);
    auto indices_res =
        Mutate(op->indices, mode)
            .as_or_throw<ffi::UnchangedOr<ffi::Array<PrimExpr>>>();
    tirx::TensorVar tensor = op->dest.as_or_throw<tirx::TensorVar>();
    Var root = ResolveRoot(tensor);
    if (IsAppropriateSharedMemory(root.get()) &&
        IsManagedAllocation(root.get())) {
      ffi::Array<PrimExpr> indices =
          std::move(indices_res).ValueOrUnchanged(op->indices);
      ICHECK_EQ(indices.size(), 1U)
          << "MergeUBAllocations expects flat memory buffers, and is to be run "
             "after FlattenBuffer";
      indices.Set(0, AddBufferOffset(indices[0],
                                     GetBufferOffset(tensor, tensor.dtype())));
      PrimExpr value = std::move(value_res).ValueOrUnchanged(op->value);
      return Stmt(TensorStore(GetUpdatedTensor(tensor), std::move(indices),
                              std::move(value), op->loc));
    }
    if (value_res.UnchangedOrSameAs(op->value) &&
        indices_res.UnchangedOrSameAs(op->indices)) {
      return ffi::Unchanged();
    }
    return Stmt(TensorStore(
        tensor, std::move(indices_res).ValueOrUnchanged(op->indices),
        std::move(value_res).ValueOrUnchanged(op->value), op->loc));
  }

  ffi::UnchangedOr<Expr> Mutate_(const TensorRegionObj *op,
                                 ffi::InplaceMode mode) final {
    if (auto tv_opt = op->source.as<tirx::TensorVar>()) {
      const tirx::TensorVar &tensor = tv_opt.value();
      Var root = ResolveRoot(tensor);
      if (IsAppropriateSharedMemory(root.get()) &&
          IsManagedAllocation(root.get())) {
        ICHECK_EQ(op->region.size(), 1U)
            << "MergeUBAllocations expects flat memory buffers in TensorRegion";
        PrimExpr new_begin = Mutate(op->region[0]->begin, mode)
                                 .ValueOrUnchanged(op->region[0]->begin)
                                 .as_or_throw<PrimExpr>();
        PrimExpr new_extent = Mutate(op->region[0]->extent, mode)
                                  .ValueOrUnchanged(op->region[0]->extent)
                                  .as_or_throw<PrimExpr>();
        new_begin = AddBufferOffset(std::move(new_begin),
                                    GetBufferOffset(tensor, tensor.dtype()));
        ffi::Array<Range> new_region = {Range::FromMinExtent(
            std::move(new_begin), std::move(new_extent), op->region[0]->loc)};
        return Expr(TensorRegion(GetUpdatedTensor(tensor),
                                 std::move(new_region), op->ty, op->loc));
      }
    }
    return Parent::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                 ffi::InplaceMode mode) final {
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      return Parent::Mutate_(op, mode);
    }
    Var var = ffi::GetRef<Var>(op);
    Var root = ResolveRoot(var);
    auto allocation = allocations_.find(root.get());
    if (allocation == allocations_.end() ||
        !IsAppropriateSharedMemory(root.get())) {
      return Parent::Mutate_(op, mode);
    }
    ICHECK(HasBufferOffset(root.get()))
        << "Ascend buffer allocation " << root->name
        << " was collected for merging but was not assigned an offset.";
    if (op->ty.as<PtrTypeObj>() != nullptr) {
      return MakePtrByteOffset(UpdatePtrScope(op->ty),
                               merged_buf_var_.value().data(),
                               GetTotalByteOffset(var), op->loc);
    }
    // A bare TensorVar in non-call contexts must preserve TensorType; raw
    // pointer-escaping calls rewrite their TensorVar arguments in
    // Mutate_(CallObj*).
    const tirx::TensorVar orig =
        var.as<tirx::TensorVar>().value_or(allocation->second);
    return Expr(GetUpdatedTensor(orig));
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode mode) final {
    if (op->op.same_as(tirx::masked_load_op()) && op->args.size() >= 3U) {
      if (auto tv_opt = op->args[0].as<tirx::TensorVar>()) {
        const tirx::TensorVar &tensor = tv_opt.value();
        Var root = ResolveRoot(tensor);
        if (IsAppropriateSharedMemory(root.get()) &&
            IsManagedAllocation(root.get())) {
          ICHECK_EQ(op->args.size(), 3U)
              << "MergeUBAllocations expects flat memory buffers";
          PrimExpr idx = Mutate(op->args[1], mode)
                             .ValueOrUnchanged(op->args[1])
                             .as_or_throw<PrimExpr>();
          Expr mask = Mutate(op->args[2], mode).ValueOrUnchanged(op->args[2]);
          idx = AddBufferOffset(std::move(idx),
                                GetBufferOffset(tensor, tensor.dtype()));
          return Expr(
              Call(op->ty, op->op,
                   {GetUpdatedTensor(tensor), std::move(idx), std::move(mask)},
                   op->attrs, op->ty_args, op->loc));
        }
      }
      return Parent::Mutate_(op, mode);
    }

    if (op->op.same_as(tirx::masked_store_op()) && op->args.size() >= 4U) {
      if (auto tv_opt = op->args[0].as<tirx::TensorVar>()) {
        const tirx::TensorVar &tensor = tv_opt.value();
        Var root = ResolveRoot(tensor);
        if (IsAppropriateSharedMemory(root.get()) &&
            IsManagedAllocation(root.get())) {
          ICHECK_EQ(op->args.size(), 4U)
              << "MergeUBAllocations expects flat memory buffers";
          Expr val = Mutate(op->args[1], mode).ValueOrUnchanged(op->args[1]);
          PrimExpr idx = Mutate(op->args[2], mode)
                             .ValueOrUnchanged(op->args[2])
                             .as_or_throw<PrimExpr>();
          Expr mask = Mutate(op->args[3], mode).ValueOrUnchanged(op->args[3]);
          idx = AddBufferOffset(std::move(idx),
                                GetBufferOffset(tensor, tensor.dtype()));
          return Expr(Call(op->ty, op->op,
                           {GetUpdatedTensor(tensor), std::move(val),
                            std::move(idx), std::move(mask)},
                           op->attrs, op->ty_args, op->loc));
        }
      }
      return Parent::Mutate_(op, mode);
    }

    if (op->op.same_as(tirx::tensor_data_ptr_op()) && op->args.size() == 1U) {
      if (auto var = op->args[0].as<Var>()) {
        Var root = ResolveRoot(var.value());
        if (IsAppropriateSharedMemory(root.get()) &&
            IsManagedAllocation(root.get()) && HasBufferOffset(root.get())) {
          PrimExpr byte_offset = GetTotalByteOffset(var.value());
          if (IsConstInt(byte_offset, 0)) {
            if (var.value().same_as(root)) {
              auto it = typed_view_map_.find(root.get());
              if (it != typed_view_map_.end()) {
                return it->second.data();
              }
            }
            return merged_buf_var_.value().data();
          }
          return MakePtrByteOffset(UpdatePtrScope(op->ty),
                                   merged_buf_var_.value().data(),
                                   std::move(byte_offset), op->loc);
        }
      }
      return Parent::Mutate_(op, mode);
    }

    if ((op->op.same_as(tirx::ptr_byte_offset_op()) ||
         op->op.same_as(tirx::handle_add_byte_offset_op())) &&
        op->args.size() == 2U) {
      UnpackedPointerExpr unpacked = UnpackPointerExpr(op->args[0]);
      if (unpacked.var.has_value()) {
        Var root = ResolveRoot(unpacked.var.value());
        if (IsAppropriateSharedMemory(root.get()) &&
            IsManagedAllocation(root.get())) {
          ICHECK(HasBufferOffset(root.get()))
              << "Ascend buffer allocation " << root->name
              << " was collected for merging but was not assigned an offset.";
          PrimExpr expr_byte_off = Mutate(op->args[1], mode)
                                       .ValueOrUnchanged(op->args[1])
                                       .as_or_throw<PrimExpr>();
          if (unpacked.has_byte_offset) {
            PrimExpr inner_off = Mutate(unpacked.byte_offset, mode)
                                     .ValueOrUnchanged(unpacked.byte_offset);
            expr_byte_off = AddByteOffsets(inner_off, expr_byte_off);
          }
          PrimExpr total_byte_off = AddByteOffsets(
              GetTotalByteOffset(unpacked.var.value()), expr_byte_off);
          Type updated_ptr_ty = UpdatePtrScope(op->ty);
          return MakePtrByteOffset(updated_ptr_ty,
                                   merged_buf_var_.value().data(),
                                   std::move(total_byte_off), op->loc);
        }
      }
      return Parent::Mutate_(op, mode);
    }

    if (op->op.same_as(tl::access_ptr()) && op->args.size() == 3U) {
      // Form 1: tl.access_ptr(TensorLoad(tv, indices), extent, rw_mask)
      if (const auto *orig_load = op->args[0].as<TensorLoadObj>()) {
        auto orig_tv_opt = orig_load->source.as<tirx::TensorVar>();
        Expr new_base = Mutate(op->args[0], mode).ValueOrUnchanged(op->args[0]);
        Expr new_extent =
            Mutate(op->args[1], mode).ValueOrUnchanged(op->args[1]);
        Expr new_rw = Mutate(op->args[2], mode).ValueOrUnchanged(op->args[2]);
        Type new_ty = op->ty;
        if (const auto *new_load = new_base.as<TensorLoadObj>()) {
          if (auto updated_tv = new_load->source.as<tirx::TensorVar>();
              updated_tv.has_value() && orig_tv_opt.has_value()) {
            Var root = ResolveRoot(orig_tv_opt.value());
            if (IsAppropriateSharedMemory(root.get()) &&
                IsManagedAllocation(root.get())) {
              auto orig_elem = GetPtrElementPrimType(op->ty);
              if (!orig_elem.has_value() ||
                  orig_elem.value() == updated_tv.value().dtype()) {
                new_ty = updated_tv.value().ty()->DataPtrType();
              } else {
                new_ty = PtrType(orig_elem.value(), updated_tv.value().scope());
              }
            }
          }
        }
        if (new_base.same_as(op->args[0]) && new_extent.same_as(op->args[1]) &&
            new_rw.same_as(op->args[2]) &&
            ffi::StructuralEqual()(new_ty, op->ty)) {
          return ffi::Unchanged();
        }
        return Expr(Call(
            std::move(new_ty), op->op,
            {std::move(new_base), std::move(new_extent), std::move(new_rw)},
            op->attrs, op->ty_args, op->loc));
      }

      // Form 2: tl.access_ptr(ptr_byte_offset / tensor_data_ptr, extent,
      // rw_mask)
      bool is_managed = false;
      if (auto base_var = ExtractPointerRootVar(op->args[0])) {
        Var root = ResolveRoot(base_var.value());
        is_managed = IsAppropriateSharedMemory(root.get()) &&
                     IsManagedAllocation(root.get());
      }
      Expr new_base = op->args[0];
      if (auto v = op->args[0].as<Var>(); v.has_value() && is_managed) {
        Var root = ResolveRoot(v.value());
        ICHECK(HasBufferOffset(root.get()))
            << "Ascend buffer allocation " << root->name
            << " was collected for merging but was not assigned an offset.";
        new_base = MakePtrByteOffset(
            UpdatePtrScope(op->ty), merged_buf_var_.value().data(),
            GetTotalByteOffset(v.value()), op->args[0]->loc);
      } else {
        new_base = Mutate(op->args[0], mode).ValueOrUnchanged(op->args[0]);
      }
      Expr new_extent = Mutate(op->args[1], mode).ValueOrUnchanged(op->args[1]);
      Expr new_rw = Mutate(op->args[2], mode).ValueOrUnchanged(op->args[2]);
      Type new_ty = is_managed ? UpdatePtrScope(op->ty) : op->ty;
      if (new_base.same_as(op->args[0]) && new_extent.same_as(op->args[1]) &&
          new_rw.same_as(op->args[2]) &&
          ffi::StructuralEqual()(new_ty, op->ty)) {
        return ffi::Unchanged();
      }
      return Expr(
          Call(std::move(new_ty), op->op,
               {std::move(new_base), std::move(new_extent), std::move(new_rw)},
               op->attrs, op->ty_args, op->loc));
    }

    // If a call_extern or opaque builtin passes a merged TensorVar directly as
    // a pointer argument, materialize its offset pointer here rather than
    // corrupting TensorType -> PtrType inside Mutate_(VarObj*).
    bool has_direct_merged_tensor_arg = false;
    for (const Expr &arg : op->args) {
      if (auto tv_opt = arg.as<tirx::TensorVar>()) {
        Var root = ResolveRoot(tv_opt.value());
        if (IsAppropriateSharedMemory(root.get()) &&
            IsManagedAllocation(root.get())) {
          has_direct_merged_tensor_arg = true;
          break;
        }
      }
    }
    if (has_direct_merged_tensor_arg) {
      ffi::Array<Expr> new_args;
      new_args.reserve(op->args.size());
      for (const Expr &arg : op->args) {
        if (auto tv_opt = arg.as<tirx::TensorVar>()) {
          const tirx::TensorVar &orig = tv_opt.value();
          Var root = ResolveRoot(orig);
          if (IsAppropriateSharedMemory(root.get()) &&
              IsManagedAllocation(root.get())) {
            ICHECK(HasBufferOffset(root.get()))
                << "Ascend buffer allocation " << root->name
                << " was collected for merging but was not assigned an offset.";
            PrimExpr extent = MakeConst(PrimType::Int(32), 1);
            for (const PrimExpr &dim : orig.shape()) {
              extent = extent * prim::cast(dim, PrimType::Int(32));
            }
            PrimExpr elem_off = GetBufferOffset(orig, orig.dtype());
            tirx::TensorVar updated = GetUpdatedTensor(orig);
            new_args.push_back(MakeAccessPtrFromElemOffset(
                updated, std::move(elem_off), std::move(extent), 3, orig->loc));
            continue;
          }
        }
        new_args.push_back(Mutate(arg, mode).ValueOrUnchanged(arg));
      }
      return Expr(Call(op->ty, op->op, std::move(new_args), op->attrs,
                       op->ty_args, op->loc));
    }

    return Parent::Mutate_(op, mode);
  }

  Type UpdatePtrScope(const Type &ty) const {
    if (const auto *ptr = ty.as<PtrTypeObj>()) {
      runtime::MemoryScope scope = runtime::MemoryScope::Get(merged_scope_);
      if (ptr->scope.name() != scope.name()) {
        return PtrType(ptr->element_type, scope);
      }
    }
    return ty;
  }

  Var ResolveRoot(const Var &var) const {
    return tensor_aliases_.Get(var).value_or(var);
  }

  tirx::TensorVar GetUpdatedTensor(const tirx::TensorVar &tensor) const {
    Var root = ResolveRoot(tensor);
    if (root.same_as(tensor)) {
      auto it = typed_view_map_.find(root.get());
      if (it != typed_view_map_.end()) {
        return it->second;
      }
    }
    return tensor;
  }

  PrimExpr GetTotalByteOffset(const Var &buffer_var) const {
    Var root = ResolveRoot(buffer_var);
    auto offset = buffer_byte_offsets_.find(root.get());
    ICHECK(offset != buffer_byte_offsets_.end())
        << "buffer_var = " << buffer_var->name;
    PrimExpr total = offset->second;
    auto alias_it = alias_byte_offsets_.find(buffer_var.get());
    if (alias_it != alias_byte_offsets_.end()) {
      total = AddByteOffsets(total, alias_it->second);
    }
    return total;
  }

  PrimExpr GetBufferOffset(const Var &buffer_var, const PrimType &dtype) const {
    return PackedElemsFromBytes(GetTotalByteOffset(buffer_var),
                                dtype.bits() * dtype.lanes());
  }

  bool HasBufferOffset(const VarObj *buffer_var) const {
    return buffer_byte_offsets_.count(buffer_var);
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
  ffi::Map<Var, Var> tensor_aliases_;
  BufferByteOffsetMap alias_byte_offsets_;
  bool verbose_{false};
  int align_bytes_{16};
  std::string merged_name_;
  std::string merged_scope_;
  std::string target_scope_;
  ffi::Optional<tirx::TensorVar> merged_buf_var_;
  PrimExpr merged_alloc_size_{IntImm::Int32(0)};
  BufferByteOffsetMap buffer_byte_offsets_;
  std::unordered_map<const VarObj *, tirx::TensorVar> typed_view_map_;
  std::vector<Stmt> typed_view_bindings_;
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
  auto process_scope = [&](const std::string &scope_key,
                           const AllocationMap &allocations,
                           const AllocationOrder &allocation_order,
                           const std::string &target_scope,
                           const std::string &merged_name,
                           const std::string &merged_scope) {
    if (allocations.empty())
      return;
    const bool should_rewrite =
        rewrite_allocations &&
        (allocations.size() > 1 || required_scopes.count(scope_key));
    if (!should_rewrite && !check_capacity)
      return;
    MemoryPlan plan = planner(stmt, allocations, allocation_order, target_scope,
                              align_bytes, verbose);
    if (check_capacity) {
      CheckOnChipCapacity(scope_key, plan.total_size, plan.constant_arena_bytes,
                          target, has_simt_vf);
    }
    if (!should_rewrite)
      return;
    auto rewriter = ffi::make_object<SharedMemoryRewriter>(
        allocations, collector->tensor_aliases, verbose, align_bytes,
        merged_name, merged_scope, target_scope, collector->alias_byte_offsets);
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
