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
 * \file merge_ub_allocations.cc
 * \brief Merge Ascend on-chip allocations from a buffer-alias contract.
 */

#include "ascend/target_utils.h"
#include "buffer_addresses.h"
#include "buffer_alias.h"
#include "merge_ub_common.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"
#include "transform/common/stmt_attr_utils.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

using namespace merge_ub;

struct CliqueVertex {
  Var storage;
  int64_t size;
  int alignment;
  size_t stable_index;
  int conflict_degree{0};
};

struct AliasClique {
  std::vector<size_t> members;
  int64_t size{0};
  int alignment{1};
  size_t stable_index{std::numeric_limits<size_t>::max()};
};

struct CliqueLayout {
  std::vector<int64_t> byte_offsets;
  int64_t total_size{0};
};

CliqueLayout LayoutCliques(const std::vector<AliasClique> &cliques,
                           int final_alignment) {
  std::vector<size_t> order(cliques.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) {
    const AliasClique &a = cliques[lhs];
    const AliasClique &b = cliques[rhs];
    if (a.alignment != b.alignment)
      return a.alignment > b.alignment;
    if (a.size != b.size)
      return a.size > b.size;
    if (a.stable_index != b.stable_index)
      return a.stable_index < b.stable_index;
    return lhs < rhs;
  });

  CliqueLayout result;
  result.byte_offsets.resize(cliques.size());
  int64_t cursor = 0;
  for (size_t clique_index : order) {
    const AliasClique &clique = cliques[clique_index];
    cursor = AlignUpBytes(cursor, clique.alignment);
    result.byte_offsets[clique_index] = cursor;
    cursor = SaturatingAddBytes(cursor, clique.size);
  }
  result.total_size = AlignUpBytes(cursor, final_alignment);
  return result;
}

struct CliquePartition {
  std::vector<int> assignment;
  std::vector<AliasClique> cliques;
  CliqueLayout layout;
};

class GreedyCliquePartitioner {
public:
  GreedyCliquePartitioner(std::vector<CliqueVertex> vertices,
                          std::vector<std::vector<uint8_t>> conflicts,
                          int final_alignment)
      : vertices_(std::move(vertices)), conflicts_(std::move(conflicts)),
        final_alignment_(final_alignment) {}

  CliquePartition Solve() const { return BuildGreedyPartition(); }

private:
  bool CanJoin(size_t vertex, const AliasClique &clique) const {
    for (size_t member : clique.members) {
      if (conflicts_[vertex][member])
        return false;
    }
    return true;
  }

  static void AddVertex(size_t vertex, const CliqueVertex &item,
                        AliasClique *clique) {
    clique->members.push_back(vertex);
    clique->size = std::max(clique->size, item.size);
    clique->alignment = std::max(clique->alignment, item.alignment);
    clique->stable_index = std::min(clique->stable_index, item.stable_index);
  }

  size_t SelectVertex(const std::vector<int> &assignment,
                      size_t num_cliques) const {
    size_t selected = vertices_.size();
    int best_saturation = -1;
    int best_degree = -1;
    int64_t best_size = 0;
    int best_alignment = 0;
    for (size_t vertex = 0; vertex < vertices_.size(); ++vertex) {
      if (assignment[vertex] >= 0)
        continue;
      std::vector<bool> adjacent_colors(num_cliques, false);
      int saturation = 0;
      for (size_t other = 0; other < vertices_.size(); ++other) {
        int color = assignment[other];
        if (color < 0 || !conflicts_[vertex][other] || adjacent_colors[color]) {
          continue;
        }
        adjacent_colors[color] = true;
        ++saturation;
      }
      const CliqueVertex &item = vertices_[vertex];
      bool better = saturation > best_saturation;
      better |=
          saturation == best_saturation && item.conflict_degree > best_degree;
      better |= saturation == best_saturation &&
                item.conflict_degree == best_degree && item.size > best_size;
      better |= saturation == best_saturation &&
                item.conflict_degree == best_degree && item.size == best_size &&
                item.alignment > best_alignment;
      better |= saturation == best_saturation &&
                item.conflict_degree == best_degree && item.size == best_size &&
                item.alignment == best_alignment &&
                (selected == vertices_.size() ||
                 item.stable_index < vertices_[selected].stable_index);
      if (!better)
        continue;
      selected = vertex;
      best_saturation = saturation;
      best_degree = item.conflict_degree;
      best_size = item.size;
      best_alignment = item.alignment;
    }
    ICHECK_LT(selected, vertices_.size());
    return selected;
  }

  CliquePartition BuildGreedyPartition() const {
    CliquePartition result;
    result.assignment.assign(vertices_.size(), -1);
    size_t assigned = 0;
    while (assigned < vertices_.size()) {
      size_t vertex = SelectVertex(result.assignment, result.cliques.size());
      struct Candidate {
        size_t clique;
        bool is_new;
        int64_t total_size;
      };
      std::vector<Candidate> candidates;
      for (size_t index = 0; index < result.cliques.size(); ++index) {
        if (!CanJoin(vertex, result.cliques[index]))
          continue;
        std::vector<AliasClique> trial = result.cliques;
        AddVertex(vertex, vertices_[vertex], &trial[index]);
        candidates.push_back(
            {index, false, LayoutCliques(trial, final_alignment_).total_size});
      }
      std::vector<AliasClique> trial = result.cliques;
      AliasClique new_clique;
      AddVertex(vertex, vertices_[vertex], &new_clique);
      trial.push_back(std::move(new_clique));
      candidates.push_back({result.cliques.size(), true,
                            LayoutCliques(trial, final_alignment_).total_size});
      std::stable_sort(candidates.begin(), candidates.end(),
                       [](const Candidate &lhs, const Candidate &rhs) {
                         if (lhs.total_size != rhs.total_size)
                           return lhs.total_size < rhs.total_size;
                         if (lhs.is_new != rhs.is_new)
                           return !lhs.is_new;
                         return lhs.clique < rhs.clique;
                       });
      const Candidate &chosen = candidates.front();
      if (chosen.is_new) {
        AliasClique clique;
        AddVertex(vertex, vertices_[vertex], &clique);
        result.cliques.push_back(std::move(clique));
      } else {
        AddVertex(vertex, vertices_[vertex], &result.cliques[chosen.clique]);
      }
      result.assignment[vertex] = static_cast<int>(chosen.clique);
      ++assigned;
    }
    result.layout = LayoutCliques(result.cliques, final_alignment_);
    return result;
  }

  std::vector<CliqueVertex> vertices_;
  std::vector<std::vector<uint8_t>> conflicts_;
  int final_alignment_;
};

CliquePartition BuildAliasCliquePartition(std::vector<CliqueVertex> vertices,
                                          int final_alignment,
                                          const BufferAliasMap &aliases) {
  ValidateBufferAliasMap(aliases);
  std::vector<std::vector<uint8_t>> conflicts(
      vertices.size(), std::vector<uint8_t>(vertices.size(), 0));
  for (CliqueVertex &vertex : vertices)
    vertex.conflict_degree = 0;
  for (size_t lhs = 0; lhs < vertices.size(); ++lhs) {
    for (size_t rhs = lhs + 1; rhs < vertices.size(); ++rhs) {
      bool conflict = !HasBufferAlias(aliases, vertices[lhs].storage,
                                      vertices[rhs].storage);
      conflicts[lhs][rhs] = conflicts[rhs][lhs] = conflict;
      vertices[lhs].conflict_degree += conflict;
      vertices[rhs].conflict_degree += conflict;
    }
  }
  return GreedyCliquePartitioner(std::move(vertices), std::move(conflicts),
                                 final_alignment)
      .Solve();
}

MemoryPlan BuildAliasMemoryPlan(const AllocationMap &allocations,
                                const AllocationOrder &allocation_order,
                                int align_bytes, bool verbose,
                                const BufferAliasMap &aliases) {
  ValidateBufferAliasMap(aliases);

  std::vector<Var> ordered_vars;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> seen;
  for (const VarObj *var_node : allocation_order) {
    Var var = GetRef<Var>(var_node);
    if (allocations.count(var_node) && seen.insert(var).second)
      ordered_vars.push_back(std::move(var));
  }
  std::vector<Var> tail;
  for (const auto &[var_node, _] : allocations) {
    Var var = GetRef<Var>(var_node);
    if (seen.insert(var).second)
      tail.push_back(std::move(var));
  }
  std::sort(tail.begin(), tail.end(), [](const Var &lhs, const Var &rhs) {
    return std::string_view(lhs->name.data(), lhs->name.size()) <
           std::string_view(rhs->name.data(), rhs->name.size());
  });
  ordered_vars.insert(ordered_vars.end(), tail.begin(), tail.end());

  auto can_alias = [&](const Var &lhs, const Var &rhs) {
    return HasBufferAlias(aliases, lhs, rhs);
  };
  std::vector<CliqueVertex> constant;
  std::vector<Var> dynamic;
  for (size_t index = 0; index < ordered_vars.size(); ++index) {
    const Var &var = ordered_vars[index];
    const TensorVar &tv = allocations.at(var.get());
    std::optional<int64_t> bytes = GetStaticBufferSizeBytes(tv);
    if (!bytes.has_value()) {
      dynamic.push_back(var);
      continue;
    }
    constant.push_back({var, bytes.value(),
                        std::max(align_bytes, AscendScopeAlignBytes(tv)),
                        index});
  }

  MemoryPlan plan;
  int64_t arena_top = 0;
  CliquePartition partition;
  if (!constant.empty()) {
    partition = BuildAliasCliquePartition(constant, align_bytes, aliases);
    ICHECK_EQ(partition.assignment.size(), constant.size());
    for (size_t clique_index = 0; clique_index < partition.cliques.size();
         ++clique_index) {
      const AliasClique &clique = partition.cliques[clique_index];
      for (size_t i = 0; i < clique.members.size(); ++i) {
        for (size_t j = i + 1; j < clique.members.size(); ++j) {
          ICHECK(can_alias(constant[clique.members[i]].storage,
                           constant[clique.members[j]].storage))
              << "Buffer-reuse clique contains incompatible storages "
              << constant[clique.members[i]].storage->name << " and "
              << constant[clique.members[j]].storage->name;
        }
      }
    }
    constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
    for (size_t vertex = 0; vertex < constant.size(); ++vertex) {
      int clique = partition.assignment[vertex];
      ICHECK_GE(clique, 0);
      ICHECK_LT(static_cast<size_t>(clique),
                partition.layout.byte_offsets.size());
      int64_t offset = partition.layout.byte_offsets[clique];
      PrimType off_dtype =
          offset <= kMaxI32 ? PrimType::Int(32) : PrimType::Int(64);
      plan.byte_offsets.insert_or_assign(constant[vertex].storage.get(),
                                         MakeConst(off_dtype, offset));
    }
    arena_top = partition.layout.total_size;
  }
  plan.constant_arena_bytes = arena_top;

  PrimType offset_dtype = PrimType::Int(64);
  PrimExpr cursor = MakeConst(offset_dtype, arena_top);
  for (const Var &var : dynamic) {
    const TensorVar &tv = allocations.at(var.get());
    int alignment = std::max(align_bytes, AscendScopeAlignBytes(tv));
    cursor = AlignPrimExpr(cursor, alignment);
    plan.byte_offsets.insert_or_assign(var.get(), cursor);
    cursor = cursor + GetBufferSizeBytes(tv, offset_dtype);
  }
  plan.total_size = AlignPrimExpr(cursor, align_bytes);

  if (verbose) {
    LOG(DEBUG) << "Buffer-alias-contract allocation plan:";
    LOG(DEBUG) << "  Total merged size: " << plan.total_size << " bytes";
    LOG(DEBUG) << "  Constant clique partition: " << partition.cliques.size()
               << " slot(s), deterministic DSATUR greedy";
    for (size_t index = 0; index < partition.cliques.size(); ++index) {
      const AliasClique &clique = partition.cliques[index];
      LOG(DEBUG) << "    slot " << index
                 << " offset=" << partition.layout.byte_offsets[index]
                 << " size=" << clique.size
                 << " alignment=" << clique.alignment;
      for (size_t member : clique.members)
        LOG(DEBUG) << "      " << constant[member].storage->name;
    }
    for (const auto &[var, offset] : plan.byte_offsets)
      LOG(DEBUG) << "    " << var->name << " offset=" << offset;
  }
  return plan;
}

class BufferPlacementValidator : public StmtExprVisitor {
public:
  explicit BufferPlacementValidator(std::unordered_set<std::string> scopes)
      : scopes_(std::move(scopes)) {}

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::alloc_tensor_op())) {
      if (auto tv_opt = op->var.as<TensorVar>()) {
        const TensorVar &tv = tv_opt.value();
        const String scope_str = tv.scope().name();
        std::string scope(scope_str.data(), scope_str.size());
        if (scope.size() > 4 && scope.substr(scope.size() - 4) == ".dyn" &&
            scope != "shared.dyn") {
          ICHECK(!scopes_.count(scope.substr(0, scope.size() - 4)))
              << kBufferAddresses << " cannot coexist with an existing "
              << scope << " arena: " << tv;
        }
        if (scopes_.count(scope)) {
          ICHECK(storages_.insert(tv).second)
              << kBufferAddresses
              << " requires one allocation per storage: " << tv;
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

private:
  std::unordered_set<std::string> scopes_;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> storages_;
};

// Allocations are flattened and include every physical version and padding
// element. Reserve exact intervals first, then first-fit the remaining buffers.
// Placement never establishes permission to reuse storage, even when lifetimes
// are disjoint. Private V0/V1 UB intervals occupy different physical memories.
MemoryPlan BuildPlacedMemoryPlan(const AllocationMap &allocations,
                                 const AllocationOrder &allocation_order,
                                 const BufferAddresses &addresses,
                                 const std::string &scope, int align_bytes,
                                 const Optional<Target> &target,
                                 bool has_simt_vf,
                                 const AivStorageMap &aiv_storages) {
  auto info = GetBufferPlacementInfo(scope, target, has_simt_vf);
  int alignment = std::max(align_bytes, info.alignment);
  int64_t capacity = info.capacity;

  struct Interval {
    Var storage;
    int64_t begin;
    int64_t end;
    int core_mask;
  };
  std::vector<Interval> intervals;
  MemoryPlan plan;
  int64_t peak = 0;
  auto core_mask = [&](const Var &storage) -> int {
    if (scope == "shared.dyn") {
      if (auto sid = aiv_storages.Get(storage))
        return 1 << static_cast<int>(IntImmVal(sid.value()));
    }
    return 3;
  };
  auto size_bytes = [&](const Var &storage) {
    auto allocation = allocations.find(storage.get());
    ICHECK(allocation != allocations.end())
        << kBufferAddresses << " references unknown allocation " << storage;
    const TensorVar &buffer = allocation->second;
    auto pattern = tirx::MatchShapeStridePattern(buffer.ty());
    ICHECK(!buffer.ty()->layout.has_value() && pattern.has_value() &&
           IsConstInt(pattern.value().get<2>(), 0))
        << kBufferAddresses
        << " requires flattened dense allocations: " << buffer;
    int64_t elem_bits =
        static_cast<int64_t>(buffer.dtype().bits()) * buffer.dtype().lanes();
    ICHECK_GT(elem_bits, 0);
    int64_t max_elements = capacity * 8 / elem_bits;
    int64_t elements = 1;
    for (const PrimExpr &extent : buffer.shape()) {
      auto constant = AsConstInt(extent);
      ICHECK(constant.has_value() && *constant > 0)
          << kBufferAddresses << " requires positive constant allocation "
          << "sizes; storage " << storage << " has extent " << extent;
      ICHECK_LE(*constant, max_elements / elements)
          << "Allocation " << storage << " exceeds " << scope << " capacity of "
          << capacity << " bytes";
      elements *= *constant;
    }
    return (elements * elem_bits + 7) / 8;
  };
  auto reserve = [&](const Var &storage, int64_t begin, int64_t bytes) {
    ICHECK_EQ(begin % alignment, 0)
        << "Buffer placement for " << storage << " requires " << alignment
        << "-byte alignment";
    ICHECK(begin >= 0 && begin <= capacity && bytes <= capacity - begin)
        << "Buffer placement for " << storage << " at byte " << begin
        << " with size " << bytes << " exceeds " << scope << " capacity of "
        << capacity << " bytes";
    int64_t end = begin + bytes;
    int mask = core_mask(storage);
    for (const Interval &other : intervals) {
      ICHECK(!(mask & other.core_mask) || end <= other.begin ||
             other.end <= begin)
          << "Buffer placements overlap in " << scope << ": " << other.storage
          << " [" << other.begin << ", " << other.end << ") and " << storage
          << " [" << begin << ", " << end << ")";
    }
    intervals.push_back({storage, begin, end, mask});
    plan.byte_offsets.insert_or_assign(storage.get(),
                                       IntImm(PrimType::Int(32), begin));
    peak = std::max(peak, end);
  };
  for (const auto &[storage, address] : addresses)
    reserve(storage, IntImmVal(address), size_bytes(storage));

  for (const VarObj *node : allocation_order) {
    Var storage = GetRef<Var>(node);
    if (addresses.count(storage))
      continue;
    int64_t bytes = size_bytes(storage);
    int64_t begin = 0;
    int mask = core_mask(storage);
    std::sort(
        intervals.begin(), intervals.end(),
        [](const Interval &a, const Interval &b) { return a.begin < b.begin; });
    for (const Interval &other : intervals) {
      if (!(mask & other.core_mask) || other.end <= begin)
        continue;
      if (bytes <= other.begin - begin)
        break;
      begin = AlignUpBytes(other.end, alignment);
    }
    reserve(storage, begin, bytes);
  }
  ICHECK_EQ(plan.byte_offsets.size(), allocations.size());
  int64_t total = AlignUpBytes(peak, alignment);
  ICHECK_LE(total, capacity)
      << "Buffer placements exceed " << scope << " capacity of " << capacity
      << " bytes after alignment";
  plan.constant_arena_bytes = total;
  plan.total_size = IntImm(PrimType::Int(32), total);
  return plan;
}

class BufferAliasContractExtractor : public StmtExprMutator {
public:
  explicit BufferAliasContractExtractor(Optional<Target> target)
      : target_(std::move(target)) {}

  tirx::Function Extract(tirx::Function func) {
    if (func->attrs.defined()) {
      Map<String, Any> dict = func->attrs->dict;
      bool changed = false;
      if (auto val = dict.Get(kBufferAddresses)) {
        ConsumeAddresses(val.value());
        dict.erase(kBufferAddresses);
        changed = true;
      }
      if (auto val = dict.Get(kAivStorageMap)) {
        ConsumeAivStorageMap(val.value());
        dict.erase(kAivStorageMap);
        changed = true;
      }
      if (auto val = dict.Get(kBufferAliasMap)) {
        ConsumeAliasMap(val.value());
        dict.erase(kBufferAliasMap);
        changed = true;
      }
      if (changed) {
        func.CopyOnWrite()->attrs = DictAttrs(std::move(dict));
      }
    }
    Stmt new_body =
        Mutate(func->body, InplaceMode::kDisallow).ValueOrUnchanged(func->body);
    if (!new_body.same_as(func->body)) {
      func.CopyOnWrite()->body = std::move(new_body);
    }
    return func;
  }

  bool FoundContract() const { return found_contract_; }
  const BufferAliasMap &Aliases() const { return aliases_; }
  const AivStorageMap &AivStorages() const { return aiv_storages_; }
  const Optional<BufferAddresses> &Addresses() const { return addresses_; }

private:
  void ConsumeAddresses(const Any &val) {
    ICHECK(!addresses_.has_value())
        << "A Function must contain one " << kBufferAddresses << " contract";
    addresses_ = ParseBufferAddresses(val, target_);
  }

  void ConsumeAivStorageMap(const Any &val) {
    for (const auto &[storage, sid] : val.cast<AivStorageMap>()) {
      int64_t v = IntImmVal(sid);
      ICHECK(v == 0 || v == 1);
      aiv_storages_.Set(storage, sid);
    }
  }

  void ConsumeAliasMap(const Any &val) {
    BufferAliasMap local = val.cast<BufferAliasMap>();
    ValidateBufferAliasMap(local);
    for (const auto &[storage, compatible] : local) {
      if (auto existing = aliases_.Get(storage)) {
        bool matches = existing.value().size() == compatible.size();
        if (matches) {
          for (const Var &other : compatible) {
            if (!HasBufferAlias(aliases_, storage, other)) {
              matches = false;
              break;
            }
          }
        }
        ICHECK(matches)
            << "A Function contains conflicting buffer-alias contracts for "
               "storage "
            << storage;
      } else {
        AddBufferAliasStorage(&aliases_, storage);
      }
    }
    for (const auto &[storage, compatible] : local) {
      for (const Var &other : compatible) {
        if (!HasBufferAlias(aliases_, storage, other))
          AddBufferAlias(&aliases_, storage, other);
      }
    }
    found_contract_ = true;
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    auto res = StmtExprMutator::Mutate_(op, mode);
    const bool body_unchanged = res.IsUnchanged();
    RegionStmt region = std::move(res)
                            .ValueOrUnchanged(GetRef<Stmt>(op))
                            .as_or_throw<RegionStmt>();
    if (region->attrs.defined()) {
      Map<String, Any> dict = region->attrs->dict;
      bool changed = false;
      if (auto val = dict.Get(kBufferAddresses)) {
        ConsumeAddresses(val.value());
        dict.erase(kBufferAddresses);
        changed = true;
      }
      if (auto val = dict.Get(kAivStorageMap)) {
        ConsumeAivStorageMap(val.value());
        dict.erase(kAivStorageMap);
        changed = true;
      }
      if (auto val = dict.Get(kBufferAliasMap)) {
        ConsumeAliasMap(val.value());
        dict.erase(kBufferAliasMap);
        changed = true;
      }
      if (changed) {
        region.CopyOnWrite()->attrs = DictAttrs(std::move(dict));
        return Stmt(std::move(region));
      }
    }
    if (body_unchanged) {
      return Unchanged();
    }
    return Stmt(std::move(region));
  }

  Optional<Target> target_;
  BufferAliasMap aliases_;
  AivStorageMap aiv_storages_;
  Optional<BufferAddresses> addresses_;
  bool found_contract_{false};
};

tirx::Function MergeUBAllocations(tirx::Function func, int align_bytes,
                                  bool verbose, bool disable_reuse,
                                  Optional<Target> target) {
  auto extractor = make_object<BufferAliasContractExtractor>(target);
  func = extractor->Extract(std::move(func));
  const bool found_contract = extractor->FoundContract();
  if (!found_contract) {
    ICHECK(!extractor->Addresses().has_value())
        << kBufferAddresses << " requires the Ascend scheduled allocation "
        << "pipeline and its buffer-alias contract";
  }
  Stmt stmt = func->body;
  BufferAliasMap aliases = extractor->Aliases();
  if (found_contract) {
    ValidateBufferAliasMap(aliases);
  }

  const bool has_simt_vf = ascend::HasSimtVF(stmt);
  AivStorageMap aiv_storages = extractor->AivStorages();
  std::unordered_map<std::string, MemoryPlan> placed_plans;
  std::unordered_set<std::string> placed_scopes;
  if (extractor->Addresses().has_value()) {
    std::unordered_map<std::string, BufferAddresses> scope_addresses;
    for (const auto &[storage, address] : extractor->Addresses().value()) {
      auto scope_opt = GetVarScope(storage.get());
      ICHECK(scope_opt.has_value()) << "Missing storage scope for " << storage;
      const String scope_str = scope_opt.value();
      std::string scope(scope_str.data(), scope_str.size());
      placed_scopes.insert(scope);
      scope_addresses[scope].Set(storage, address);
    }
    auto validator = make_object<BufferPlacementValidator>(placed_scopes);
    validator->Visit(stmt);
    auto collector = make_object<AllocateCollector>();
    collector->Visit(stmt);
    for (const auto &[scope, addresses] : scope_addresses) {
      const AllocationMap &allocations =
          scope == "shared.dyn" ? collector->dyn_shmem_allocs
                                : collector->ascend_scope_allocs[scope];
      const AllocationOrder &order = scope == "shared.dyn"
                                         ? collector->dyn_shmem_order
                                         : collector->ascend_scope_order[scope];
      placed_plans.emplace(scope,
                           BuildPlacedMemoryPlan(allocations, order, addresses,
                                                 scope, align_bytes, target,
                                                 has_simt_vf, aiv_storages));
    }
  }
  const bool allow_reuse = found_contract && !disable_reuse;
  auto planner = [aliases = std::move(aliases), aiv_storages, allow_reuse,
                  placed_plans](const Stmt &, const AllocationMap &allocations,
                                const AllocationOrder &allocation_order,
                                const std::string &scope, int alignment,
                                bool debug) {
    const std::string scope_key = scope.empty() ? "shared.dyn" : scope;
    auto placed = placed_plans.find(scope_key);
    if (placed != placed_plans.end())
      return placed->second;
    const bool use_alias = allow_reuse && scope_key != "shared.ss";
    auto plan = [&](const AllocationMap &group, const AllocationOrder &order) {
      return use_alias
                 ? BuildAliasMemoryPlan(group, order, alignment, debug, aliases)
                 : BuildSequentialPlan(group, alignment);
    };
    if (!scope.empty() || aiv_storages.empty())
      return plan(allocations, allocation_order);
    // Common allocations reserve a prefix in both UBs. Private allocations
    // independently start after that prefix; equal numeric offsets on V0/V1
    // are different physical memory, including when lifetime reuse is disabled.
    std::array<AllocationMap, 3> groups;
    std::array<AllocationOrder, 3> orders;
    for (const auto &[storage, allocation] : allocations) {
      auto sid = aiv_storages.Get(GetRef<Var>(storage));
      int group =
          sid.has_value() ? static_cast<int>(IntImmVal(sid.value())) : 2;
      groups[group].emplace(storage, allocation);
    }
    for (const auto *storage : allocation_order) {
      for (int group = 0; group < 3; ++group)
        if (groups[group].count(storage))
          orders[group].push_back(storage);
    }
    MemoryPlan result = plan(groups[2], orders[2]);
    std::array<MemoryPlan, 2> locals = {
        plan(groups[0], orders[0]),
        plan(groups[1], orders[1]),
    };
    PrimType combined_dtype = result.total_size.ty();
    for (int sid = 0; sid < 2; ++sid) {
      if (locals[sid].total_size.ty().bits() > combined_dtype.bits()) {
        combined_dtype = locals[sid].total_size.ty();
      }
      for (const auto &[_, offset] : locals[sid].byte_offsets) {
        if (offset.ty().bits() > combined_dtype.bits()) {
          combined_dtype = offset.ty();
        }
      }
    }
    PrimExpr prefix = AlignPrimExpr(result.total_size, alignment);
    if (prefix.ty() != combined_dtype) {
      prefix = prim::cast(prefix, combined_dtype);
    }
    PrimExpr private_size = MakeZero(combined_dtype);
    int64_t private_arena = 0;
    for (int sid = 0; sid < 2; ++sid) {
      for (const auto &[storage, offset] : locals[sid].byte_offsets) {
        PrimExpr cast_off = offset.ty() == combined_dtype
                                ? offset
                                : prim::cast(offset, combined_dtype);
        result.byte_offsets.insert_or_assign(storage, prefix + cast_off);
      }
      PrimExpr local_size =
          locals[sid].total_size.ty() == combined_dtype
              ? locals[sid].total_size
              : prim::cast(locals[sid].total_size, combined_dtype);
      private_size = tvm::max(private_size, local_size);
      private_arena = std::max(private_arena, locals[sid].constant_arena_bytes);
    }
    result.constant_arena_bytes = SaturatingAddBytes(
        AlignUpBytes(result.constant_arena_bytes, alignment), private_arena);
    result.total_size = prefix + private_size;
    return result;
  };
  func.CopyOnWrite()->body = merge_ub::MergeAllocations(
      std::move(stmt), align_bytes, verbose, found_contract, planner, target,
      has_simt_vf, placed_scopes);
  return func;
}

} // namespace

using namespace tirx::transform;

namespace transform {

Pass MergeUBAllocations(int align_bytes = 16, bool disable_reuse = false) {
  auto pass_func = [align_bytes, disable_reuse](tirx::Function func,
                                                const IRModule &,
                                                PassContext context) {
    bool verbose = context->GetConfig<bool>(kDebugMergeSharedMemoryAllocations)
                       .value_or(false);
    // A missing or non-Ascend target disables the capacity check.
    Optional<Target> target = func->GetAttr(tvm::attr::kTarget);
    return tl::MergeUBAllocations(std::move(func), align_bytes, verbose,
                                  disable_reuse, std::move(target));
  };
  return CreateFunctionPass(pass_func, 0, "tl.MergeUBAllocations");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.MergeUBAllocations", MergeUBAllocations);
}

} // namespace transform
} // namespace tl
} // namespace tvm
