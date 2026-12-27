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

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/cast.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <cstdint>
#include <unordered_map>
#include <utility>

#include "arith/ir_mutator_with_analyzer.h"
#include "ascend/op/builtin.h"
#include "op/builtin.h"
#include "support/check.h"
#include "tir/transforms/ir_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr int kVersionAlignmentBits = 256;

bool IsUnifiedBuffer(const Var &data) {
  String scope = GetPtrStorageScope(data);
  return scope == "shared" || scope == "shared.dyn";
}

class BufferVersionCollector : public StmtExprVisitor {
public:
  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tl::attr::kBufferVersion) {
      auto versions = op->node.try_cast<BufferVersionMap>();
      ICHECK(versions.has_value())
          << "'" << tl::attr::kBufferVersion
          << "' AttrStmt node must be a buffer version map";
      for (const auto &[data, version] : versions.value()) {
        ICHECK_GT(version, 0) << "'" << tl::attr::kBufferVersion
                              << "' values must be positive version counts";
        auto existing = versions_.find(data);
        ICHECK(existing == versions_.end() || (*existing).second == version)
            << "Conflicting buffer version counts for storage " << data;
        versions_.Set(data, version);
      }
    } else if (op->attr_key == kManualMultiBufferSlotBits) {
      arith::Analyzer analyzer;
      for (const auto &[data, bits] :
           op->node.cast<ManualBufferSlotBitsMap>()) {
        if (auto existing = manual_slot_bits_.Get(data)) {
          ICHECK(analyzer.CanProveEqual(existing.value(), bits))
              << "Conflicting manual slot sizes for " << data;
        }
        manual_slot_bits_.Set(data, bits);
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  BufferVersionMap versions_;
  ManualBufferSlotBitsMap manual_slot_bits_;
};

struct StorageAllocationInfo {
  Optional<Buffer> allocation;
  Array<Buffer> declared_carriers;
};

using StorageAllocationTable =
    std::unordered_map<Var, StorageAllocationInfo, ObjectPtrHash,
                       ObjectPtrEqual>;

class VersionedStorageAllocationCollector : public StmtExprVisitor {
public:
  explicit VersionedStorageAllocationCollector(BufferVersionMap versions)
      : versions_(std::move(versions)) {}

  void VisitStmt_(const AllocBufferNode *op) final {
    const Buffer &buffer = op->buffer;
    if (versions_.count(buffer->data)) {
      allocations_[buffer->data].allocation = buffer;
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const DeclBufferNode *op) final {
    const Buffer &buffer = op->buffer;
    auto version = versions_.find(buffer->data);
    if (version != versions_.end() &&
        CarriesVersions(buffer, (*version).second)) {
      allocations_[buffer->data].declared_carriers.push_back(buffer);
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  static bool CarriesVersions(const Buffer &buffer, int num_versions) {
    arith::Analyzer analyzer;
    return !buffer->shape.empty() &&
           analyzer.CanProveEqual(
               buffer->shape[0],
               make_const(buffer->shape[0].dtype(), num_versions));
  }

  StorageAllocationTable allocations_;

private:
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
    std::unordered_map<Var, StorageLayout, ObjectPtrHash, ObjectPtrEqual>;

// Rewrite to a physical one-dimensional view before the generic FlattenBuffer
// pass. Merely changing a leading-axis stride would handle [versions, ...],
// but not manually versioned flat buffers or aliases that hide that axis.
class BufferVersionLayoutRewriter : public arith::IRMutatorWithAnalyzer {
public:
  static PrimFunc Rewrite(PrimFunc func) {
    BufferVersionCollector version_collector;
    version_collector(func->body);
    if (version_collector.versions_.empty() &&
        version_collector.manual_slot_bits_.empty()) {
      return func;
    }
    VersionedStorageAllocationCollector allocation_collector(
        version_collector.versions_);
    allocation_collector(func->body);

    arith::Analyzer layout_analyzer;
    StorageLayoutTable layouts;
    for (const auto &[data, num_versions] : version_collector.versions_) {
      // This pass only realigns Unified Buffer versions; L1/L0 versioned
      // storages keep their own layout. Skip before looking up the allocation
      // so that non-UB versioned buffers (which need no UB alloc here) do not
      // trip the owner-present check below.
      if (num_versions == 1 || !IsUnifiedBuffer(data)) {
        continue;
      }

      auto allocation = allocation_collector.allocations_.find(data);
      ICHECK(allocation != allocation_collector.allocations_.end() &&
             allocation->second.allocation.has_value())
          << "No allocation owner found for versioned storage " << data;
      const Buffer &owner = allocation->second.allocation.value();
      DataType index_dtype = owner->DefaultIndexType();
      ICHECK(index_dtype.is_int() || index_dtype.is_uint())
          << "Versioned buffer " << owner->name
          << " must use an integer index dtype";
      int elem_bits = ElementBits(owner->dtype);
      // An explicit zero preserves the manual layout even when the owner's
      // leading dimension happens to match the version count.
      auto manual_bits = version_collector.manual_slot_bits_.Get(data);
      if (manual_bits &&
          layout_analyzer.CanProveEqual(manual_bits.value(), 0)) {
        continue;
      }
      PrimExpr compact_slot_bits;
      if (VersionedStorageAllocationCollector::CarriesVersions(owner,
                                                               num_versions)) {
        // Preserve the physical pitch of existing automatic/explicit owners.
        compact_slot_bits = ShapeBits(owner, 1, index_dtype);
      } else {
        // The frontend preserves the pitch of a bare-buffer view before
        // LowerTileOp/LowerAccessPtr erase its shape.
        if (manual_bits) {
          compact_slot_bits = manual_bits.value();
        } else {
          // Earlier/hand-written TIR may still explicitly declare the view.
          for (const Buffer &alias : allocation->second.declared_carriers) {
            if (IsCompact(alias, &layout_analyzer) &&
                layout_analyzer.CanProveEqual(
                    ShapeBits(owner, 0, index_dtype),
                    ShapeBits(alias, 0, index_dtype))) {
              compact_slot_bits = ShapeBits(alias, 1, index_dtype);
              break;
            }
          }
          if (!compact_slot_bits.defined()) {
            continue;
          }
        }
        if (compact_slot_bits.dtype() != index_dtype) {
          compact_slot_bits = cast(index_dtype, compact_slot_bits);
        }
        // Only reinterpret a whole compact allocation as equal slots. A
        // partial view or a nonzero storage base cannot establish its pitch.
        if (!IsCompact(owner, &layout_analyzer) ||
            !layout_analyzer.CanProveEqual(
                ShapeBits(owner, 0, index_dtype),
                compact_slot_bits * make_const(index_dtype, num_versions))) {
          continue;
        }
      }
      ICHECK_EQ(kVersionAlignmentBits % elem_bits, 0)
          << "32-byte version alignment cannot be represented in "
          << owner->dtype << " elements";
      compact_slot_bits = layout_analyzer.Simplify(compact_slot_bits);
      PrimExpr aligned_slot_bits = layout_analyzer.Simplify(
          indexdiv(compact_slot_bits +
                       make_const(index_dtype, kVersionAlignmentBits - 1),
                   make_const(index_dtype, kVersionAlignmentBits)) *
          make_const(index_dtype, kVersionAlignmentBits));
      if (layout_analyzer.CanProveEqual(aligned_slot_bits, compact_slot_bits)) {
        continue;
      }
      // AutoSchedule accounts for the compact slot size when checking UB
      // capacity. We intentionally do not feed this per-version padding back
      // into that check: unaligned version slots are expected only in small
      // kernels where the extra allocation cannot approach the UB limit.
      PrimExpr physical_extent_bits = layout_analyzer.Simplify(
          aligned_slot_bits * make_const(index_dtype, num_versions));
      PrimExpr storage_base = owner->elem_offset.defined()
                                  ? owner->elem_offset
                                  : make_const(index_dtype, 0);
      if (storage_base.dtype() != index_dtype) {
        storage_base = cast(index_dtype, storage_base);
      }
      PrimExpr storage_base_bits = layout_analyzer.Simplify(
          storage_base * make_const(index_dtype, elem_bits));

      layouts.emplace(data,
                      StorageLayout{storage_base_bits,
                                    layout_analyzer.Simplify(compact_slot_bits),
                                    aligned_slot_bits, physical_extent_bits});
    }

    arith::Analyzer analyzer;
    BufferVersionLayoutRewriter rewriter(&analyzer, std::move(layouts));
    PrimFuncNode *writer = func.CopyOnWrite();
    writer->body = rewriter(std::move(writer->body));
    return func;
  }

private:
  using IRMutatorWithAnalyzer::VisitExpr;
  using IRMutatorWithAnalyzer::VisitExpr_;
  using IRMutatorWithAnalyzer::VisitStmt;
  using IRMutatorWithAnalyzer::VisitStmt_;

  BufferVersionLayoutRewriter(arith::Analyzer *analyzer,
                              StorageLayoutTable layouts)
      : IRMutatorWithAnalyzer(analyzer), layouts_(std::move(layouts)) {}

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tl::attr::kBufferVersion ||
        op->attr_key == kManualMultiBufferSlotBits) {
      return VisitStmt(op->body);
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  Stmt VisitStmt_(const AllocBufferNode *op) final {
    auto node = Downcast<AllocBuffer>(StmtExprMutator::VisitStmt_(op));
    node.CopyOnWrite()->buffer = GetPhysicalBuffer(node->buffer);
    return node;
  }

  Stmt VisitStmt_(const DeclBufferNode *op) final {
    auto node = Downcast<DeclBuffer>(StmtExprMutator::VisitStmt_(op));
    node.CopyOnWrite()->buffer = GetPhysicalBuffer(node->buffer);
    return node;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto node = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    return RewriteBufferAccess(std::move(node));
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto node = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    return RewriteBufferAccess(std::move(node));
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    bool load = op->op.same_as(ascend_copy_gm_to_ubuf());
    if (load || op->op.same_as(ascend_copy_ubuf_to_gm())) {
      size_t ub = load ? 0 : 1;
      auto *ptr = op->args[ub].as<CallNode>();
      if (ptr && ptr->op.same_as(builtin::tvm_access_ptr()) &&
          layouts_.count(Downcast<Var>(ptr->args[1])) &&
          !analyzer_->CanProveEqual(op->args[3], 1)) {
        return RewriteStridedDMA(op, ptr, ub);
      }
    }
    if (op->op.same_as(builtin::tvm_access_ptr()) && op->args.size() == 5U &&
        layouts_.count(Downcast<Var>(op->args[1]))) {
      return RewritePointer(op);
    }
    return IRMutatorWithAnalyzer::VisitExpr_(op);
  }

  // Both MTE descriptors end in GM and UB strides in bytes. Their pointer
  // extent counts payload elements, not the span of the strided rows.
  PrimExpr RewriteStridedDMA(const CallNode *op, const CallNode *ptr,
                             size_t ub) {
    const auto &info = layouts_.at(Downcast<Var>(ptr->args[1]));
    Array<PrimExpr> args = op->args;
    for (size_t i = 0; i < args.size(); ++i) {
      if (i != ub) {
        args.Set(i, VisitExpr(op->args[i]));
      }
    }
    PrimExpr stride = args.back();
    DataType dtype = stride.dtype();
    PrimExpr slot = CastIndex(info.compact_slot_bits, dtype);
    PrimExpr step = stride * 8;
    PrimExpr span = CastIndex(args[4], dtype) * 8;
    if (analyzer_->CanProveEqual(indexmod(step, slot), 0)) {
      // Every row has the same intra-slot offset. Validate one row and
      // advance by the same number of physical slots.
      PrimExpr pitch = CastIndex(info.aligned_slot_bits, dtype);
      args.Set(args.size() - 1,
               analyzer_->Simplify(indexdiv(step, slot) * indexdiv(pitch, 8)));
    } else {
      // An intra-slot stride is unchanged only while all rows fit in one slot.
      span = span + (CastIndex(args[3], dtype) - 1) * step;
    }
    args.Set(ub, RewritePointer(ptr, span));
    return Call(op->dtype, op->op, std::move(args), op->span);
  }

  PrimExpr RewritePointer(const CallNode *op, PrimExpr span_bits = {}) {
    Var data = Downcast<Var>(op->args[1]);
    Array<PrimExpr> args = op->args;
    int elem_bits = ElementBits(op->args[0].dtype());
    PrimExpr old_offset = VisitExpr(op->args[2]);
    PrimExpr extent = VisitExpr(op->args[3]);
    PrimExpr new_offset = RewriteCompactOffset(data, old_offset, elem_bits);
    ValidatePointerSpan(data, old_offset, extent, elem_bits, span_bits);
    args.Set(2, std::move(new_offset));
    args.Set(3, std::move(extent));
    args.Set(4, VisitExpr(op->args[4]));
    return Call(op->dtype, op->op, std::move(args), op->span);
  }

  template <typename Node> Node RewriteBufferAccess(Node node) {
    const Var &data = node->buffer->data;
    if (!layouts_.count(data)) {
      return node;
    }

    Array<PrimExpr> compact_offsets = node->buffer->ElemOffset(node->indices);
    ICHECK_EQ(compact_offsets.size(), 1U)
        << "Versioned UB aliases must have one compact storage offset, but "
        << node->buffer << " produced " << compact_offsets;
    int elem_bits = ElementBits(node->buffer->dtype);
    PrimExpr new_offset =
        RewriteCompactOffset(data, compact_offsets[0], elem_bits);
    auto *writer = node.CopyOnWrite();
    writer->buffer = GetPhysicalBuffer(node->buffer);
    writer->indices = {std::move(new_offset)};
    return node;
  }

  // Remap a compact element offset (in `elem_bits`-wide elements of the
  // accessing buffer) so that version `v` starts at its 32-byte-aligned slot.
  // Check the accessed dtype, since the allocation may only back narrower
  // views.
  PrimExpr RewriteCompactOffset(const Var &data, PrimExpr compact_offset,
                                int elem_bits) {
    auto layout = layouts_.find(data);
    ICHECK(layout != layouts_.end());
    const StorageLayout &info = layout->second;
    DataType dtype = compact_offset.dtype();
    PrimExpr elem_bits_c = make_const(dtype, elem_bits);
    PrimExpr storage_base = CastIndex(info.storage_base_bits, dtype);
    PrimExpr compact_slot = CastIndex(info.compact_slot_bits, dtype);
    PrimExpr aligned_slot = CastIndex(info.aligned_slot_bits, dtype);
    PrimExpr relative = compact_offset * elem_bits_c - storage_base;
    PrimExpr version = indexdiv(relative, compact_slot);
    PrimExpr inner = indexmod(relative, compact_slot);
    PrimExpr new_bits = storage_base + version * aligned_slot + inner;
    // Whole-element slots are safe for any index. Otherwise prove that
    // this element fits before the gap and its new address is representable.
    auto divisible = [&](const PrimExpr &bits) {
      return analyzer_->CanProveEqual(indexmod(bits, elem_bits_c), 0);
    };
    if (!divisible(storage_base) || !divisible(aligned_slot) ||
        (!divisible(compact_slot) &&
         !(analyzer_->CanProve(inner + elem_bits_c <= compact_slot) &&
           divisible(new_bits)))) {
      LOG(FATAL) << "Versioned buffer " << data->name_hint
                 << " cannot represent offset " << compact_offset << " with "
                 << elem_bits
                 << "-bit elements: compact_slot_bits=" << compact_slot;
    }
    return analyzer_->Simplify(indexdiv(new_bits, elem_bits_c));
  }

  void ValidatePointerSpan(const Var &data, PrimExpr compact_offset,
                           PrimExpr extent, int elem_bits,
                           PrimExpr dma_span_bits) {
    auto layout = layouts_.find(data);
    ICHECK(layout != layouts_.end());
    DataType dtype = compact_offset.dtype();
    PrimExpr elem_bits_c = make_const(dtype, elem_bits);
    PrimExpr storage_base = CastIndex(layout->second.storage_base_bits, dtype);
    PrimExpr compact_slot = CastIndex(layout->second.compact_slot_bits, dtype);
    PrimExpr span_bits = dma_span_bits.defined()
                             ? CastIndex(dma_span_bits, dtype)
                             : CastIndex(extent, dtype) * elem_bits_c;
    PrimExpr inner =
        indexmod(compact_offset * elem_bits_c - storage_base, compact_slot);
    PrimExpr end = inner + span_bits;
    if (analyzer_->CanProve(end > compact_slot)) {
      LOG(FATAL) << "tvm_access_ptr for versioned buffer " << data->name_hint
                 << " crosses a 32-byte-aligned version slot: offset="
                 << compact_offset << ", span_bits=" << span_bits
                 << ", compact_slot_bits=" << compact_slot;
    }
    // A single descriptor cannot skip padding at irregular row intervals.
    // Do not silently retain a stride whose footprint is unknown.
    if (dma_span_bits.defined() && !analyzer_->CanProve(end <= compact_slot)) {
      LOG(FATAL) << "Cannot prove strided DMA stays within version slots for "
                 << data->name_hint << ": end_bits=" << end
                 << ", compact_slot_bits=" << compact_slot;
    }
  }

  static bool IsCompact(const Buffer &buffer, arith::Analyzer *analyzer) {
    if (!analyzer->CanProveEqual(buffer->elem_offset, 0)) {
      return false;
    }
    if (buffer->strides.empty()) {
      return true;
    }
    PrimExpr stride = make_const(buffer->DefaultIndexType(), 1);
    for (size_t i = buffer->shape.size(); i > 0; --i) {
      if (!analyzer->CanProveEqual(buffer->shape[i - 1], 1) &&
          !analyzer->CanProveEqual(buffer->strides[i - 1], stride)) {
        return false;
      }
      stride = stride * buffer->shape[i - 1];
    }
    return true;
  }

  static PrimExpr ShapeBits(const Buffer &buffer, size_t begin,
                            DataType index_dtype) {
    PrimExpr bits = make_const(index_dtype, ElementBits(buffer->dtype));
    for (size_t i = begin; i < buffer->shape.size(); ++i) {
      PrimExpr axis = buffer->shape[i];
      if (axis.dtype() != index_dtype) {
        axis = cast(index_dtype, axis);
      }
      bits = bits * axis;
    }
    return bits;
  }

  static int ElementBits(DataType dtype) {
    return dtype.bits() * dtype.lanes();
  }

  PrimExpr CastIndex(PrimExpr value, DataType dtype) const {
    if (value.dtype() != dtype) {
      value = cast(dtype, value);
    }
    return value;
  }

  Buffer GetPhysicalBuffer(Buffer buffer) {
    auto cached = buffer_remap_.find(buffer);
    if (cached != buffer_remap_.end()) {
      return cached->second;
    }
    Buffer original = buffer;
    auto layout = layouts_.find(buffer->data);
    if (layout != layouts_.end()) {
      const StorageLayout &info = layout->second;
      // The physical extent is dtype-agnostic (kept in bits); express it in
      // this alias's own element count so a dtype-changing view resolves
      // against the same shared storage.
      int elem_bits = ElementBits(buffer->dtype);
      DataType extent_dtype = info.physical_extent_bits.dtype();
      PrimExpr extent_elems = analyzer_->Simplify(indexdiv(
          info.physical_extent_bits, make_const(extent_dtype, elem_bits)));
      buffer = Buffer(buffer->data, buffer->dtype, {extent_elems}, {},
                      make_const(extent_dtype, 0), buffer->name,
                      buffer->data_alignment, buffer->offset_factor,
                      buffer->buffer_type, {}, buffer->span);
    }
    buffer_remap_.emplace(std::move(original), buffer);
    return buffer;
  }

  StorageLayoutTable layouts_;
  std::unordered_map<Buffer, Buffer, ObjectPtrHash, ObjectPtrEqual>
      buffer_remap_;
};

PrimFunc RewriteBufferVersionLayout(PrimFunc func) {
  return BufferVersionLayoutRewriter::Rewrite(std::move(func));
}

} // namespace

namespace transform {

tirx::transform::Pass RewriteAscendBufferVersionLayout() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tirx::transform::PassContext &ctx) {
    return RewriteBufferVersionLayout(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.RewriteAscendBufferVersionLayout", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.RewriteAscendBufferVersionLayout",
                        RewriteAscendBufferVersionLayout);
}

} // namespace transform
} // namespace tl
} // namespace tvm
