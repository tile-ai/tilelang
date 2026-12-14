#pragma once
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/int_set.h>
#include <tvm/sym/iter_affine_map.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "./ir_structure.h"
#include "ascend/layout/ascend_layouts.h"
#include "ascend/op/ascend_mte_plan.h"
#include "ascend/op/builtin.h"
#include "ascend/op/copy.h"
#include "ascend/op/oob_padding.h"
#include "ascend/op/utils.h"
#include "op/builtin.h"
#include "op/gemm.h"
#include "op/gemm_blockscaled.h"
#include "op/operator.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"
#include "transform/common/assume.h"
#include "transform/common/attr.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;

inline void MergeL0Pitch(ffi::Map<Var, ffi::Optional<PrimExpr>> *pitches,
                         const Var &storage, ffi::Optional<PrimExpr> pitch) {
  auto it = pitches->find(storage);
  if (it != pitches->end()) {
    AnalyzerContext analyzer;
    if (!(*it).second.has_value() || !pitch.has_value() ||
        !analyzer.CanProveEqual((*it).second.value(), pitch.value()))
      pitch = std::nullopt;
  }
  pitches->Set(storage, pitch);
}

inline ffi::Map<Var, PrimExpr>
GetCallL0Pitches(const Call &call, const LayoutMap &layouts,
                 const TensorStorageRootMap &roots = {}) {
  ffi::Map<Var, PrimExpr> result;
  auto record = [&](const TensorRegion &region, size_t mn_axis,
                    ffi::Optional<PrimExpr> l0_pitch = std::nullopt) {
    PrimExpr pitch =
        l0_pitch.value_or(floordiv(region->region[mn_axis]->extent + 15, 16));
    Var storage =
        ResolveTensorStorageRoot(region->source.as_or_throw<Var>(), roots);
    result.Set(storage, pitch);
  };
  if (IsAscendCopyCall(call.get())) {
    AscendCopy copy(call->args, tl::GetCallAnnotations(call.get()));
    if (IsL1Buffer(copy->src) &&
        (IsL0ABuffer(copy->dst) || IsL0BBuffer(copy->dst))) {
      auto layout = FindLayoutForBuffer(layouts, copy->dst);
      AscendFractalLayoutInfo info;
      if (layout.has_value() &&
          TryExtractAscendFractalLayout(layout.value(), copy->dst, &info) &&
          IsAscendMajorKind(info.kind))
        record(TensorRegion(copy->dst, copy->dst_range, TensorRegionType()),
               copy->dst_range.size() - 2 +
                   (info.row16_axis == LogicalAxis::kCol),
               copy->l0_pitch);
    } else if (IsL0CBuffer(copy->src)) {
      record(TensorRegion(copy->src, copy->src_range, TensorRegionType()),
             copy->src_range.size() - 2, copy->l0_pitch);
    }
  } else if ((call->op.same_as(Gemm::Get()) ||
              call->op.same_as(GemmBlockScaled::Get()))) {
    Gemm gemm = ParseOperator(call).as_or_throw<Gemm>();
    if (IsL0ABuffer(gemm->a_) && IsL0BBuffer(gemm->b_)) {
      record(gemm->aRegion_, gemm->a_.shape().size() - (gemm->transA_ ? 1 : 2));
      record(gemm->bRegion_, gemm->b_.shape().size() - (gemm->transB_ ? 2 : 1));
      record(gemm->cRegion_, gemm->c_.shape().size() - 2);
    }
  }
  return result;
}

// MemoryAccessDetector: detect read/write regions in statements
class MemoryAccessDetector {
public:
  // Lifetime analysis separately requests may/must-write coverage.
  enum class AccessMode { kLogical, kPhysical };

  explicit MemoryAccessDetector(AccessMode mode = AccessMode::kLogical,
                                LayoutMap layouts = {},
                                TensorStorageRootMap storage_roots = {})
      : impl_(ffi::make_object<Impl>(mode, std::move(layouts),
                                     std::move(storage_roots))) {}

  void Analyze(const Stmt &stmt) { impl_->Analyze(stmt); }
  void Analyze(const PrimExpr &expr) { impl_->Analyze(expr); }

  std::vector<TensorRegion> GetReadRegions() const {
    return impl_->GetReadRegions();
  }
  std::vector<TensorRegion> GetWriteRegions() const {
    return impl_->GetWriteRegions();
  }
  const ffi::Map<Var, ffi::Optional<PrimExpr>> &GetL0Pitches() const {
    return impl_->GetL0Pitches();
  }
  std::vector<Var> GetReadVars() const { return impl_->GetReadVars(); }
  std::vector<Var> GetWriteVars() const { return impl_->GetWriteVars(); }
  std::vector<Var> GetOpaqueAccessVars() const {
    return impl_->GetOpaqueAccessVars();
  }
  std::vector<TensorRegion> GetMustWriteRegions() const {
    return impl_->GetMustWriteRegions();
  }
  const TensorStorageRootMap &GetStorageRoots() const {
    return impl_->GetStorageRoots();
  }

private:
  class Impl : public StmtExprVisitor {
  public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;

    explicit Impl(AccessMode mode, LayoutMap layouts,
                  TensorStorageRootMap storage_roots)
        : layouts_(std::move(layouts)),
          initial_storage_roots_(std::move(storage_roots)), mode_(mode) {}

    void Analyze(const Stmt &stmt) {
      Reset();
      Visit(stmt);
    }

    void Analyze(const PrimExpr &expr) {
      Reset();
      Visit(expr);
    }

    std::vector<TensorRegion> GetReadRegions() const {
      return CollectRegions(read_buffers_, read_regions_);
    }

    std::vector<TensorRegion> GetWriteRegions() const {
      return CollectRegions(write_buffers_, write_regions_);
    }

    const ffi::Map<Var, ffi::Optional<PrimExpr>> &GetL0Pitches() const {
      return l0_pitches_;
    }

    std::vector<Var> GetReadVars() const { return read_vars_; }
    std::vector<Var> GetWriteVars() const { return write_vars_; }
    std::vector<Var> GetOpaqueAccessVars() const { return opaque_access_vars_; }

    std::vector<TensorRegion> GetMustWriteRegions() const {
      if (has_loop_break_)
        return {};
      return unconditional_write_regions_;
    }

    const TensorStorageRootMap &GetStorageRoots() const {
      return storage_roots_;
    }

  private:
    LayoutMap layouts_;
    TensorStorageRootMap initial_storage_roots_;
    TensorStorageRootMap storage_roots_;
    ffi::Map<Var, PrimExpr> operation_pitches_;
    ffi::Map<Var, ffi::Optional<PrimExpr>> l0_pitches_;

    /*! \brief Iteration range for loop_vars */
    ffi::Map<Var, sym::IntSet> dom_map_;
    /*! \brief Individual dense writes that execute whenever the task does. */
    std::vector<TensorRegion> unconditional_write_regions_;
    /*! \brief Loop domains active at the current statement. */
    std::vector<std::pair<PrimVar, Range>> loop_domains_;
    /*! \brief Current nesting depth of control flow that may skip its body. */
    size_t conditional_depth_{0};
    /*! \brief Current nesting depth of loops with a non-unit step. */
    size_t non_unit_step_loop_depth_{0};
    /*! \brief Whether this task contains a loop_break intrinsic. */
    bool has_loop_break_{false};
    bool opaque_pointer_context_{false};
    std::vector<tirx::TensorVar> read_buffers_;
    std::vector<tirx::TensorVar> write_buffers_;
    std::vector<std::vector<sym::IntSet>> read_regions_;
    std::vector<std::vector<sym::IntSet>> write_regions_;
    AccessMode mode_;
    AnalyzerContext ana_;
    ffi::Map<Var, PrimExpr> let_bindings_;

    std::vector<Var> read_vars_;
    std::vector<Var> write_vars_;
    std::vector<Var> opaque_access_vars_;

    void Reset() {
      l0_pitches_.clear();
      operation_pitches_.clear();
      storage_roots_ = initial_storage_roots_;
      read_buffers_.clear();
      write_buffers_.clear();
      read_regions_.clear();
      write_regions_.clear();
      dom_map_.clear();
      unconditional_write_regions_.clear();
      loop_domains_.clear();
      conditional_depth_ = 0;
      non_unit_step_loop_depth_ = 0;
      has_loop_break_ = false;
      opaque_pointer_context_ = false;
      let_bindings_.clear();
      read_vars_.clear();
      write_vars_.clear();
      opaque_access_vars_.clear();
    }

    static bool IsHandleLikeType(const Type &ty) {
      return ty.as<PtrTypeObj>() != nullptr ||
             ty.as<tirx::TensorTypeObj>() != nullptr ||
             ty.as<tirx::TensorMapTypeObj>() != nullptr;
    }

    Var StorageKey(const tirx::TensorVar &tv) const {
      return ResolveTensorStorageRoot(tv, storage_roots_);
    }

    void CheckMutableTensorLayout(const tirx::TensorVar &buffer,
                                  const Var &storage) {
      if (mode_ != AccessMode::kPhysical) {
        return;
      }
      auto visit_mutable_layout = [&](const PrimExpr &expr) {
        if (SideEffect(Expr(expr)) > CallEffectKind::kPure) {
          UpdateOpaqueAccessVar(storage);
          Visit(expr);
        }
      };
      if (auto pattern = tirx::MatchShapeStridePattern(buffer.ty())) {
        for (const PrimExpr &extent : pattern.value().get<0>())
          visit_mutable_layout(extent);
        for (const PrimExpr &stride : pattern.value().get<1>())
          visit_mutable_layout(stride);
        visit_mutable_layout(pattern.value().get<2>());
      } else {
        for (const PrimExpr &extent : buffer.shape())
          visit_mutable_layout(extent);
        if (buffer.ty()->layout.has_value()) {
          if (const auto *tile = buffer.ty()->layout.as<TileLayoutObj>()) {
            for (const Iter &it : tile->shard) {
              visit_mutable_layout(it->extent);
              visit_mutable_layout(it->stride);
            }
            for (const auto &[_, off] : tile->offset) {
              (void)_;
              visit_mutable_layout(off);
            }
          }
        }
      }
    }

    ffi::Optional<Var> TryExtractStructuredDeclTensorBase(
        const Expr &ptr,
        const std::function<void(const PrimExpr &)> &visit_offset) const {
      Expr cur = ptr;
      while (true) {
        const auto *call = cur.as<CallObj>();
        if (call == nullptr) {
          return std::nullopt;
        }
        if (call->op.same_as(tirx::tensor_data_ptr_op()) &&
            !call->args.empty()) {
          if (auto v = call->args[0].as<Var>()) {
            return ResolveTensorStorageRoot(v.value(), storage_roots_);
          }
          return std::nullopt;
        }
        if (call->op.same_as(tirx::reinterpret_op()) && !call->args.empty()) {
          cur = call->args[0];
          continue;
        }
        if ((call->op.same_as(tirx::ptr_byte_offset_op()) ||
             call->op.same_as(tirx::handle_add_byte_offset_op())) &&
            call->args.size() >= 2) {
          if (auto off = call->args[1].as<PrimExpr>()) {
            visit_offset(off.value());
          }
          cur = call->args[0];
          continue;
        }
        return std::nullopt;
      }
    }

    void Update(std::vector<tirx::TensorVar> *buffers,
                std::vector<std::vector<sym::IntSet>> *regions,
                tirx::TensorVar buffer, std::vector<sym::IntSet> region) {
      Var storage = StorageKey(buffer);
      UpdateReadVar(storage);
      if (!buffer.same_as(storage)) {
        UpdateReadVar(buffer);
      }
      CheckMutableTensorLayout(buffer, storage);
      if (mode_ == AccessMode::kLogical &&
          (IsL0ABuffer(buffer) || IsL0BBuffer(buffer) || IsL0CBuffer(buffer))) {
        ffi::Optional<PrimExpr> pitch = operation_pitches_.Get(storage);
        if (pitch.has_value()) {
          PrimExpr value = ana_.Simplify(ResolveLets(pitch.value()));
          if (SideEffect(Expr(value)) > CallEffectKind::kPure ||
              UsesVar(value, [&](const VarObj *var) {
                return dom_map_.count(ffi::GetRef<Var>(var)) != 0;
              }))
            pitch = std::nullopt;
          else
            pitch = value;
        }
        MergeL0Pitch(&l0_pitches_, storage, pitch);
      }
      MergeRegion(buffers, regions, buffer, region);
    }

    static void MergeRegion(std::vector<tirx::TensorVar> *buffers,
                            std::vector<std::vector<sym::IntSet>> *regions,
                            const tirx::TensorVar &buffer,
                            const std::vector<sym::IntSet> &region) {
      for (size_t i = 0; i < buffers->size(); ++i) {
        if ((*buffers)[i].same_as(buffer)) {
          ICHECK_EQ((*regions)[i].size(), region.size());
          for (size_t j = 0; j < region.size(); ++j) {
            (*regions)[i][j] = sym::Union({(*regions)[i][j], region[j]});
          }
          return;
        }
      }
      buffers->push_back(buffer);
      regions->push_back(region);
    }

    TensorRegion
    MakeBufferRegion(const tirx::TensorVar &buffer,
                     const std::vector<sym::IntSet> &int_sets) const {
      ffi::Array<Range> region;
      size_t ndim = buffer.shape().size();
      ICHECK_EQ(int_sets.size(), ndim)
          << "Region dimension " << int_sets.size()
          << " must equal buffer dimension " << ndim;
      region.reserve(ndim);
      for (size_t i = 0; i < ndim; ++i) {
        Range max_r =
            Range::FromMinExtent(MakeZero(buffer.shape()[i].ty()), buffer.shape()[i]);
        region.push_back(int_sets[i].CoverRange(max_r).value_or(max_r));
      }
      return TensorRegion(buffer, std::move(region), TensorRegionType());
    }

    void UpdateWrite(tirx::TensorVar buffer, std::vector<sym::IntSet> region,
                     const std::vector<PrimExpr> &mins,
                     const std::vector<PrimExpr> &extents,
                     bool must_execute = true) {
      if (mode_ == AccessMode::kPhysical && conditional_depth_ == 0 &&
          must_execute && IsDenseWriteRegion(mins, extents, region))
        unconditional_write_regions_.push_back(
            MakeBufferRegion(buffer, region));
      Update(&write_buffers_, &write_regions_, std::move(buffer),
             std::move(region));
    }

    bool IsDenseWriteRegion(const std::vector<PrimExpr> &mins,
                            const std::vector<PrimExpr> &extents,
                            const std::vector<sym::IntSet> &region) {
      ICHECK_EQ(mins.size(), extents.size());
      ICHECK_EQ(mins.size(), region.size());
      for (const sym::IntSet &axis : region) {
        if (!axis.HasLowerBound() || !axis.HasUpperBound())
          return false;
      }
      if (non_unit_step_loop_depth_ != 0)
        return false;

      auto uses_active_loop = [&](const PrimExpr &expr) {
        return UsesVar(expr, [&](const VarObj *node) {
          Var var = ffi::GetRef<Var>(node);
          for (const auto &[loop_var, _] : loop_domains_) {
            (void)_;
            if (var.same_as(loop_var))
              return true;
          }
          return false;
        });
      };

      ffi::Map<PrimVar, Range> input_iters;
      for (const auto &[loop_var, loop_domain] : loop_domains_) {
        PrimExpr min = ResolveLets(loop_domain->begin);
        PrimExpr extent = ResolveLets(loop_domain->extent);
        if (uses_active_loop(min) || uses_active_loop(extent) ||
            !ana_.CanProve(extent > MakeZero(extent.ty()))) {
          return false;
        }
        input_iters.Set(loop_var, Range::FromMinExtent(min, extent));
      }

      ffi::Array<PrimExpr> expanded_indices;
      expanded_indices.reserve(mins.size());
      for (size_t i = 0; i < mins.size(); ++i) {
        PrimExpr min = ResolveLets(mins[i]);
        PrimExpr extent = ResolveLets(extents[i]);
        if (uses_active_loop(extent) ||
            !ana_.CanProve(extent > MakeZero(extent.ty())))
          return false;
        PrimType min_ty = min.ty().as_or_throw<PrimType>();
        PrimVar offset("must_write_offset", min_ty);
        input_iters.Set(offset, Range::FromMinExtent(MakeZero(min_ty), extent));
        expanded_indices.push_back(min + offset);
      }

      sym::IterMapResult iter_map = sym::DetectIterMap(
          expanded_indices, input_iters, IntImm::Bool(true),
          sym::IterMapLevel::Surjective, ana_.RawAnalyzer());
      if (iter_map->indices.size() != expanded_indices.size() ||
          !iter_map->padding_predicate.has_value() ||
          !ana_.CanProve(!iter_map->padding_predicate.value())) {
        return false;
      }
      for (size_t i = 0; i < iter_map->indices.size(); ++i) {
        const sym::IterSumExpr &index = iter_map->indices[i];
        PrimExpr min = index->base;
        PrimExpr max = index->base;
        if (!index->args.empty()) {
          if (index->args.size() != 1)
            return false;
          const sym::IterSplitExpr &split = index->args[0];
          PrimExpr one = MakeOne(split->scale.ty().as_or_throw<PrimType>());
          if (ana_.CanProveEqual(split->scale, one)) {
            max = max + split->extent - one;
          } else if (ana_.CanProveEqual(split->scale, -one)) {
            min = min - split->extent + one;
          } else {
            return false;
          }
        }
        if (!ana_.CanProveEqual(region[i].min(), min) ||
            !ana_.CanProveEqual(region[i].max(), max)) {
          return false;
        }
      }
      return true;
    }

    void UpdateReadVar(const Var &var) {
      for (const auto &v : read_vars_) {
        if (v.same_as(var))
          return;
      }
      read_vars_.push_back(var);
    }

    void UpdateWriteVar(const Var &var) {
      for (const auto &v : write_vars_) {
        if (v.same_as(var))
          return;
      }
      write_vars_.push_back(var);
    }

    void UpdateOpaqueAccessVar(const Var &var) {
      if (mode_ == AccessMode::kLogical)
        return;
      for (const Var &existing : opaque_access_vars_) {
        if (existing.same_as(var))
          return;
      }
      opaque_access_vars_.push_back(var);
    }

    void VisitOperandExprs(const Expr &arg) {
      if (const auto *reg = arg.as<TensorRegionObj>()) {
        for (const Range &r : reg->region) {
          Visit(r->begin);
          Visit(r->extent);
        }
      } else if (const auto *load = arg.as<TensorLoadObj>()) {
        for (const PrimExpr &idx : load->indices) {
          Visit(idx);
        }
      } else if (const auto *rcall = arg.as<CallObj>();
                 rcall != nullptr && rcall->op.same_as(tl::region()) &&
                 rcall->args.size() >= 2) {
        if (const auto *load = rcall->args[0].as<TensorLoadObj>()) {
          for (const PrimExpr &idx : load->indices) {
            Visit(idx);
          }
        }
        for (size_t i = 2; i < rcall->args.size(); ++i) {
          Visit(rcall->args[i]);
        }
      } else {
        Visit(arg);
      }
    }

    void RecordBufferRegion(const TensorRegion &buffer_region, bool is_read) {
      tirx::TensorVar buffer = buffer_region->source.as_or_throw<tirx::TensorVar>();
      const ffi::Array<Range> &region = buffer_region->region;
      std::vector<sym::IntSet> int_sets;
      std::vector<PrimExpr> mins;
      std::vector<PrimExpr> extents;
      int_sets.reserve(region.size());
      mins.reserve(region.size());
      extents.reserve(region.size());
      for (const Range &range : region) {
        int_sets.push_back(RelaxAccessIndex(range->begin, range->extent));
        mins.push_back(range->begin);
        extents.push_back(range->extent);
      }
      if (is_read) {
        Update(&read_buffers_, &read_regions_, buffer, int_sets);
      } else {
        UpdateWrite(buffer, std::move(int_sets), mins, extents);
      }
    }

    void RecordL0MayAccess(const TensorRegion &region, bool is_read,
                           bool compact) {
      if (!compact)
        return;
      tirx::TensorVar buffer = region->source.as_or_throw<tirx::TensorVar>();
      UpdateOpaqueAccessVar(StorageKey(buffer));
      std::vector<sym::IntSet> ranges;
      for (size_t i = 0; i < region->region.size(); ++i) {
        const Range &range = region->region[i];
        ranges.push_back(
            i + 2 < region->region.size()
                ? RelaxAccessIndex(range->begin, range->extent)
                : sym::IntSet::FromRange(Range::FromMinExtent(
                      MakeZero(buffer.shape()[i].ty()), buffer.shape()[i])));
      }
      if (is_read)
        Update(&read_buffers_, &read_regions_, buffer, std::move(ranges));
      else
        Update(&write_buffers_, &write_regions_, buffer, std::move(ranges));
    }

    TensorRegion ExpandPaddedCopyWriteRegion(const AscendCopy &copy,
                                             TensorRegion write) {
      if (copy->data_select == 0 || !IsGlobalBuffer(copy->src) ||
          !IsSharedBuffer(copy->dst) || write->region.empty()) {
        return write;
      }

      tirx::TensorVar write_buf =
          write->source.as_or_throw<tirx::TensorVar>();
      AnalyzerContext analyzer;
      auto src_range =
          NormalizeEmptyUnitAxesForMTE(copy->src_range, &analyzer);
      auto dst_range =
          NormalizeEmptyUnitAxesForMTE(copy->dst_range, &analyzer);
      int src_bits = copy->src.dtype().bits() * copy->src.dtype().lanes();
      int elem_bits = write_buf.dtype().bits() * write_buf.dtype().lanes();
      auto src = StridedLayout::FromBufferRange(copy->src, src_range, src_bits)
                     .Coalesce(&analyzer);
      auto dst = StridedLayout::FromBufferRange(copy->dst, dst_range, elem_bits)
                     .Coalesce(&analyzer);
      auto total_elems = [&](const StridedLayout &layout) {
        PrimExpr total = IntImm::Int32(1);
        for (const Mode &mode : layout.modes)
          total = total * prim::cast(mode.size, total.ty().as_or_throw<PrimType>());
        return total;
      };
      if (src_bits != elem_bits || src.modes.empty() || dst.modes.empty() ||
          src.modes.size() > 2 || dst.modes.size() > 2 ||
          !analyzer.CanProveEqual(total_elems(src), total_elems(dst)) ||
          (src.modes.size() == 2 && dst.modes.size() == 2 &&
           (!analyzer.CanProveEqual(src.modes[0].size, dst.modes[0].size) ||
            !analyzer.CanProveEqual(src.modes[1].size, dst.modes[1].size)))) {
        UpdateOpaqueAccessVar(StorageKey(write_buf));
        return write;
      }
      PrimExpr row_elems = analyzer.Simplify(
          src.modes.size() == 2 ? src.modes[0].size : dst.modes[0].size);
      auto row_extent = tl::AsConstInt(row_elems);
      if (!row_extent.has_value()) {
        UpdateOpaqueAccessVar(StorageKey(write_buf));
        return write;
      }

      if (elem_bits <= 0 || 256 % elem_bits != 0 || *row_extent <= 0 ||
          *row_extent >
              (std::numeric_limits<int64_t>::max() - 255) / elem_bits) {
        UpdateOpaqueAccessVar(StorageKey(write_buf));
        return write;
      }
      int64_t row_bits = *row_extent * elem_bits;
      if (row_bits % 8 != 0) {
        UpdateOpaqueAccessVar(StorageKey(write_buf));
        return write;
      }
      int64_t padded_extent = ((row_bits + 255) / 256) * 256 / elem_bits;
      if (padded_extent == *row_extent)
        return write;

      auto pattern = tirx::MatchShapeStridePattern(write_buf.ty());
      if (!pattern.has_value()) {
        UpdateOpaqueAccessVar(StorageKey(write_buf));
        return write;
      }
      ffi::Array<PrimExpr> strides = pattern.value().get<1>();
      ffi::Array<Range> write_region = write->region;
      const Range &row_range = write_region.back();
      PrimExpr last_stride =
          strides.empty() ? PrimExpr(IntImm::Int32(1)) : strides.back();
      if (!analyzer.CanProveEqual(
              last_stride, MakeOne(last_stride.ty().as_or_throw<PrimType>())) ||
          !analyzer.CanProveEqual(row_range->extent, row_elems)) {
        UpdateOpaqueAccessVar(StorageKey(write_buf));
        return write;
      }

      PrimExpr physical_extent =
          IntImm(row_range->extent.ty(), padded_extent);
      if (analyzer.CanProve(row_range->begin + physical_extent >
                            write_buf.shape().back()))
        UpdateOpaqueAccessVar(StorageKey(write_buf));
      write_region.Set(
          write_region.size() - 1,
          Range::FromMinExtent(row_range->begin, physical_extent));
      return TensorRegion(write->source, std::move(write_region), write->ty,
                          write->loc);
    }

    void ProcessBufferRegion(const Expr &arg, bool is_read) {
      if (const auto *buffer_region = arg.as<TensorRegionObj>()) {
        RecordBufferRegion(ffi::GetRef<TensorRegion>(buffer_region), is_read);
        return;
      }

      if (const auto *buffer_load = arg.as<TensorLoadObj>()) {
        tirx::TensorVar buffer =
            buffer_load->source.as_or_throw<tirx::TensorVar>();
        std::vector<sym::IntSet> int_sets;
        int_sets.reserve(buffer_load->indices.size());
        for (const PrimExpr &index : buffer_load->indices) {
          int_sets.push_back(RelaxAccessIndex(index));
        }
        if (is_read) {
          Update(&read_buffers_, &read_regions_, buffer, int_sets);
        } else {
          std::vector<PrimExpr> extents(buffer_load->indices.size(),
                                        IntImm::Int32(1));
          UpdateWrite(buffer, std::move(int_sets),
                      std::vector<PrimExpr>(buffer_load->indices.begin(),
                                            buffer_load->indices.end()),
                      extents);
        }
        return;
      }

      if (const auto *call = arg.as<CallObj>()) {
        if (call->op.same_as(tl::region())) {
          Visit_(call);
          return;
        }
      }

      LOG(WARNING) << "Unsupported argument type in tl.tileop.reduce: "
                   << arg.GetTypeKey();
    }

    std::vector<TensorRegion> CollectRegions(
        const std::vector<tirx::TensorVar> &buffers,
        const std::vector<std::vector<sym::IntSet>> &regions) const {
      std::vector<TensorRegion> result;
      result.reserve(buffers.size());
      for (size_t i = 0; i < buffers.size(); ++i) {
        result.push_back(MakeBufferRegion(buffers[i], regions[i]));
      }
      return result;
    }

    PrimExpr ResolveLets(const PrimExpr &e) {
      if (let_bindings_.empty())
        return e;
      PrimExpr current = e;
      PrimExpr remapped = tl::SubstituteMap(current, let_bindings_);
      while (!remapped.same_as(current)) {
        current = remapped;
        remapped = tl::SubstituteMap(current, let_bindings_);
      }
      return current;
    }

    sym::IntSet RelaxAccessIndex(const PrimExpr &index,
                                 PrimExpr extent = IntImm::Int32(1)) {
      PrimExpr base = ResolveLets(index);
      sym::IntSet lo_set = sym::EvalSet(sym::IntSet::Vector(base), dom_map_);
      auto ext_imm = tl::AsConstInt(extent);
      if (ext_imm.has_value() && *ext_imm <= 1) {
        return lo_set;
      }
      PrimExpr ext_resolved = prim::cast(
          ResolveLets(extent), base.ty().as_or_throw<PrimType>());
      PrimExpr hi =
          base + ext_resolved -
          MakeOne(base.ty().as_or_throw<PrimType>());
      sym::IntSet hi_set = sym::EvalSet(sym::IntSet::Vector(hi), dom_map_);
      return sym::IntSet::Interval(lo_set.min(), hi_set.max());
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) override {
      PrimExpr extent = Range::GetExtentFromBeginEnd(op->begin, op->end);
      Range range = Range::FromMinExtent(op->begin, extent);
      dom_map_.Set(op->var, sym::IntSet::FromRange(range));
      loop_domains_.emplace_back(op->var, range);
      PrimExpr step = ResolveLets(op->step);
      bool has_non_unit_step = !ana_.CanProveEqual(
          step, MakeOne(step.ty().as_or_throw<PrimType>()));
      if (has_non_unit_step)
        ++non_unit_step_loop_depth_;
      auto intr = StmtExprVisitor::Visit_(op);
      if (has_non_unit_step)
        --non_unit_step_loop_depth_;
      loop_domains_.pop_back();
      dom_map_.erase(op->var);
      return intr;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj *op) override {
      Visit(op->condition);
      ++conditional_depth_;
      auto intr = Visit(op->then_case);
      if (!intr && op->else_case.has_value()) {
        intr = Visit(op->else_case.value());
      }
      --conditional_depth_;
      return intr;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const WhileObj *op) override {
      Visit(op->condition);
      ++conditional_depth_;
      auto intr = Visit(op->body);
      --conditional_depth_;
      return intr;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) override {
      if (const auto *call = op->value.as<CallObj>()) {
        if (auto tv = op->var.as<tirx::TensorVar>()) {
          if (call->op.same_as(tirx::alloc_tensor_op())) {
            storage_roots_.insert_or_assign(tv.value(), tv.value());
          } else if (call->op.same_as(tirx::decl_tensor_op()) &&
                     !call->args.empty()) {
            if (auto root = ResolveDeclTensorPointerRoot(call->args[0],
                                                         storage_roots_)) {
              storage_roots_.insert_or_assign(tv.value(), root.value());
            }
          }
        }
      }
      bool previous_context = opaque_pointer_context_;
      if (mode_ == AccessMode::kPhysical) {
        if (const auto *call = op->value.as<CallObj>();
            call != nullptr && call->op.same_as(tirx::alloc_tensor_op())) {
          return std::nullopt;
        }
        if (const auto *call = op->value.as<CallObj>();
            call != nullptr && call->op.same_as(tirx::decl_tensor_op()) &&
            !call->args.empty()) {
          auto visit_offset = [&](const PrimExpr &off) {
            bool saved_context = opaque_pointer_context_;
            opaque_pointer_context_ = previous_context;
            Visit(off);
            opaque_pointer_context_ = saved_context;
          };
          if (TryExtractStructuredDeclTensorBase(call->args[0], visit_offset)
                  .has_value()) {
            if (auto tv = op->var.as<tirx::TensorVar>()) {
              CheckMutableTensorLayout(tv.value(), StorageKey(tv.value()));
            }
            return std::nullopt;
          }
        }
      }
      opaque_pointer_context_ |= IsHandleLikeType(op->var->ty);
      if (const auto *call = op->value.as<CallObj>();
          call != nullptr && (call->op.same_as(tirx::alloc_tensor_op()) ||
                              call->op.same_as(tirx::decl_tensor_op()))) {
        if (call->op.same_as(tirx::decl_tensor_op()) && !call->args.empty()) {
          // Track backing pointer reads without marking the tensor_data_ptr
          // source itself as an opaque access when it is a structured view.
          Visit(call->args[0]);
        }
        if (auto tv = op->var.as<tirx::TensorVar>()) {
          bool saved_context = opaque_pointer_context_;
          opaque_pointer_context_ = previous_context;
          for (const PrimExpr &extent : tv.value().shape()) {
            Visit(extent);
          }
          if (tv.value().ty()->layout.has_value()) {
            if (const auto *tile =
                    tv.value().ty()->layout.as<TileLayoutObj>()) {
              for (const Iter &it : tile->shard) {
                Visit(it->extent);
                Visit(it->stride);
              }
              for (const Iter &it : tile->replica) {
                Visit(it->extent);
                Visit(it->stride);
              }
              for (const auto &[_, off] : tile->offset) {
                (void)_;
                Visit(off);
              }
            }
          }
          opaque_pointer_context_ = saved_context;
        }
      } else {
        Visit(op->value);
      }
      opaque_pointer_context_ = previous_context;
      if (auto pe = op->value.as<PrimExpr>()) {
        let_bindings_.Set(op->var, pe.value());
      }
      UpdateWriteVar(op->var);
      return std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const BreakObj *) final {
      has_loop_break_ = true;
      return std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt>
    Visit_(const EvaluateObj *op) override {
      if (auto cond = tl::GetAssumeAlwaysExpr(ffi::GetRef<Stmt>(op))) {
        Visit(cond.value());
        return std::nullopt;
      }
      if (auto cond = tl::GetAssumeExprInEvaluateForm(ffi::GetRef<Stmt>(op))) {
        Visit(cond.value());
        return std::nullopt;
      }
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt>
    Visit_(const RegionStmtObj *op) override {
      for (const Expr &arg : op->args) {
        Visit(arg);
      }
      tl::VisitCallAttrsWith(
          op->attrs, [&](const Expr &e) { Visit(e); },
          [&](const Var &v) { Visit(v); });
      if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2 &&
          !op->body_params.empty()) {
        PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
        Range r = Range::FromMinExtent(MakeZero(extent.ty()), extent);
        Var param = op->body_params[0];
        bool had = dom_map_.count(param) != 0;
        ffi::Optional<sym::IntSet> prev;
        if (had)
          prev = dom_map_.at(param);
        dom_map_.Set(param, sym::IntSet::FromRange(r));
        auto intr = Visit(op->body);
        if (had)
          dom_map_.Set(param, prev.value());
        else
          dom_map_.erase(param);
        return intr;
      }
      return Visit(op->body);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *op) override {
      if (IsHandleLikeType(op->ty))
        UpdateOpaqueAccessVar(ResolveTensorStorageRoot(ffi::GetRef<Var>(op),
                                                       storage_roots_));
      UpdateReadVar(ffi::GetRef<Var>(op));
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt>
    Visit_(const TensorLoadObj *op) override {
      tirx::TensorVar buffer = op->source.as_or_throw<tirx::TensorVar>();
      std::vector<sym::IntSet> relaxed_region;
      size_t num_indices = op->indices.size();
      size_t buffer_ndim = buffer.shape().size();
      ICHECK_EQ(num_indices, buffer_ndim)
          << "TensorLoad indices count " << num_indices
          << " must equal buffer dimension " << buffer_ndim;
      relaxed_region.reserve(num_indices);
      for (const PrimExpr &index : op->indices) {
        relaxed_region.push_back(RelaxAccessIndex(index));
        Visit(index);
      }
      Update(&read_buffers_, &read_regions_, buffer, std::move(relaxed_region));
      return std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt>
    Visit_(const TensorStoreObj *op) override {
      tirx::TensorVar buffer = op->dest.as_or_throw<tirx::TensorVar>();
      std::vector<sym::IntSet> relaxed_region;
      std::vector<PrimExpr> mins;
      std::vector<PrimExpr> extents;
      size_t num_indices = op->indices.size();
      size_t buffer_ndim = buffer.shape().size();
      ICHECK_EQ(num_indices, buffer_ndim)
          << "TensorStore indices count " << num_indices
          << " must equal buffer dimension " << buffer_ndim;
      relaxed_region.reserve(num_indices);
      mins.reserve(num_indices);
      extents.reserve(num_indices);
      for (const PrimExpr &index : op->indices) {
        relaxed_region.push_back(RelaxAccessIndex(index));
        mins.push_back(index);
        extents.push_back(MakeOne(index.ty().as_or_throw<PrimType>()));
        Visit(index);
      }
      UpdateWrite(buffer, std::move(relaxed_region), mins, extents,
                  /*must_execute=*/true);
      bool previous_context = opaque_pointer_context_;
      opaque_pointer_context_ |= IsHandleLikeType(op->value->ty);
      Visit(op->value);
      opaque_pointer_context_ = previous_context;
      return std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt>
    Visit_(const TensorRegionObj *op) override {
      // Standalone TensorRegion outside a recognized TileOp call: record
      // conservatively as a read and visit its range bounds.
      RecordBufferRegion(ffi::GetRef<TensorRegion>(op), /*is_read=*/true);
      for (const Range &r : op->region) {
        Visit(r->begin);
        Visit(r->extent);
      }
      return std::nullopt;
    }

    static std::optional<int64_t> PhysicalSpan(int64_t repeats, int64_t stride,
                                               int64_t tail) {
      if (repeats < 0 || stride < 0 || tail < 0 ||
          (stride != 0 &&
           repeats > (std::numeric_limits<int64_t>::max() - tail) / stride))
        return std::nullopt;
      return repeats * stride + tail;
    }

    void VisitPhysicalPointer(const Expr &pointer, std::optional<int64_t> bytes,
                              int mask) {
      if (const auto *call = pointer.as<CallObj>();
          call && call->op.same_as(tl::access_ptr()) &&
          call->args.size() >= 3) {
        if (const auto *load = call->args[0].as<TensorLoadObj>()) {
          tirx::TensorVar tv = load->source.as_or_throw<tirx::TensorVar>();
          PrimType dtype = tv.dtype();
          PrimExpr extent =
              ana_.Simplify(ResolveLets(call->args[1].as_or_throw<PrimExpr>()));
          auto declared_extent = tl::AsConstInt(extent);
          auto declared_mask =
              tl::AsConstInt(call->args[2].as_or_throw<PrimExpr>());
          if (bytes && *bytes > 0 && dtype.IsScalar() && dtype.bits() >= 8 &&
              dtype.bits() % 8 == 0 && declared_extent && declared_mask) {
            int64_t elements = (*bytes - 1) / (dtype.bits() / 8) + 1;
            if (elements <= std::numeric_limits<int32_t>::max() &&
                *declared_extent >= elements &&
                (*declared_mask & mask) == mask) {
              Visit(pointer);
              return;
            }
          }
          UpdateOpaqueAccessVar(StorageKey(tv));
        }
      }
      bool previous_context = opaque_pointer_context_;
      opaque_pointer_context_ = true;
      Visit(pointer);
      opaque_pointer_context_ = previous_context;
    }

    bool HasNd2NzLogicalRegion(const CallObj *op, size_t index) const {
      auto annos = tl::GetCallAnnotations(op);
      if (auto mask = tl::TryGetIntAnnotation(annos, "nd2nz_logical_regions")) {
        return (*mask & (1LL << index)) != 0;
      }
      return false;
    }

    void VisitNZPhysicalPointer(const CallObj *op, size_t index,
                                std::optional<int64_t> bytes, int mask) {
      const Expr &pointer = op->args[index];
      const auto *call = pointer.as<CallObj>();
      const auto *load =
          call && call->op.same_as(tl::access_ptr()) && call->args.size() == 3
              ? call->args[0].as<TensorLoadObj>()
              : nullptr;
      if (load != nullptr) {
        tirx::TensorVar buf = load->source.as_or_throw<tirx::TensorVar>();
        if (buf.shape().size() >= 2) {
          size_t ndim = buf.shape().size();
          if (op->args.size() == 7 && bytes && *bytes > 0 &&
              HasNd2NzLogicalRegion(op, index) &&
              load->indices.size() == ndim) {
            std::vector<sym::IntSet> region;
            for (size_t i = 0; i < ndim; ++i) {
              PrimExpr extent =
                  i + 2 == ndim
                      ? op->args[2].as_or_throw<PrimExpr>()
                      : (i + 1 == ndim ? op->args[3].as_or_throw<PrimExpr>()
                                       : PrimExpr(IntImm::Int32(1)));
              region.push_back(RelaxAccessIndex(load->indices[i], extent));
              Visit(load->indices[i]);
            }
            if (mask & 1)
              Update(&read_buffers_, &read_regions_, buf, region);
            if (mask & 2)
              Update(&write_buffers_, &write_regions_, buf, region);
            Visit(call->args[1]);
            return;
          }
          UpdateOpaqueAccessVar(StorageKey(buf));
        }
      }
      VisitPhysicalPointer(pointer, bytes, mask);
    }

    void VisitNd2NzCall(const CallObj *op, bool scatter) {
      std::optional<int64_t> source_bytes;
      std::optional<int64_t> destination_bytes;
      if (op->args.size() == 7) {
        auto rows = tl::AsConstInt(op->args[2].as_or_throw<PrimExpr>());
        auto cols = tl::AsConstInt(op->args[3].as_or_throw<PrimExpr>());
        auto element_bytes = [&](size_t index) -> int64_t {
          const auto *dtype = op->args[index].as<StringImmObj>();
          if (dtype && dtype->value == "float")
            return 4;
          if (dtype &&
              (dtype->value == "half" || dtype->value == "bfloat16_t"))
            return 2;
          return 0;
        };
        if (rows && cols && *rows > 0 && *cols > 0 &&
            *rows < std::numeric_limits<int64_t>::max()) {
          int64_t dst_bytes = element_bytes(6);
          if (scatter) {
            int64_t src_bytes = element_bytes(5);
            auto source_row = PhysicalSpan(*cols, src_bytes, 0);
            auto destination_row = PhysicalSpan(*cols, dst_bytes, 0);
            if (src_bytes && dst_bytes && source_row && destination_row) {
              int64_t vectors = (*source_row - 1) / 256 + 1;
              if (auto last_row = PhysicalSpan(vectors, 256, 0))
                source_bytes =
                    PhysicalSpan(*rows - 1, *source_row, *last_row);
              auto pitch =
                  tl::AsConstInt(op->args[4].as_or_throw<PrimExpr>());
              if (pitch && *cols % (32 / dst_bytes) == 0) {
                int64_t bursts = *cols / (32 / dst_bytes);
                if (auto blocks =
                        PhysicalSpan(bursts - 1, *pitch, *rows))
                  destination_bytes = PhysicalSpan(*blocks, 32, 0);
              }
            }
          } else {
            auto src_pitch =
                tl::AsConstInt(op->args[4].as_or_throw<PrimExpr>());
            auto dst_pitch =
                tl::AsConstInt(op->args[5].as_or_throw<PrimExpr>());
            if (dst_bytes && src_pitch && dst_pitch &&
                *src_pitch >= *rows && *dst_pitch >= *rows &&
                *cols % (32 / dst_bytes) == 0) {
              int64_t bursts = *cols / (32 / dst_bytes);
              if (auto blocks =
                      PhysicalSpan(bursts - 1, *src_pitch, *rows))
                source_bytes = PhysicalSpan(*blocks, 32, 0);
              if (auto blocks =
                      PhysicalSpan(bursts - 1, *dst_pitch, *rows))
                destination_bytes = PhysicalSpan(*blocks, 32, 0);
            }
          }
        }
      }
      for (size_t i = 0; i < op->args.size(); ++i) {
        if (scatter && i == 0)
          VisitPhysicalPointer(op->args[i], source_bytes, 1);
        else if (!scatter && i == 1)
          VisitNZPhysicalPointer(op, i, source_bytes, 1);
        else if (i == (scatter ? 1U : 0U))
          VisitNZPhysicalPointer(op, i, destination_bytes, 2);
        else
          Visit(op->args[i]);
      }
      tl::VisitCallAttrsWith(
          op->attrs, [&](const Expr &e) { Visit(e); },
          [&](const Var &v) { Visit(v); });
    }

    std::vector<sym::IntSet> PointerRegion(const TensorLoad &load,
                                           const PrimExpr &extent) {
      tirx::TensorVar buffer = load->source.as_or_throw<tirx::TensorVar>();
      size_t ndim = buffer.shape().size();
      std::vector<sym::IntSet> region(ndim, sym::IntSet::Everything());

      if (mode_ == AccessMode::kLogical && opaque_pointer_context_) {
        for (size_t k = 0; k < ndim; ++k)
          region[k] = sym::IntSet::FromRange(Range::FromMinExtent(
              MakeZero(buffer.shape()[k].ty()), buffer.shape()[k]));
        return region;
      }

      auto pattern = tirx::MatchShapeStridePattern(buffer.ty());
      if (mode_ == AccessMode::kLogical && ndim == 1 &&
          load->indices.size() == 1 && pattern.has_value()) {
        ffi::Array<PrimExpr> strides = pattern.value().get<1>();
        if (strides.empty() ||
            ana_.CanProve(strides[0] >
                          MakeZero(strides[0].ty().as_or_throw<PrimType>())))
          return {RelaxAccessIndex(load->indices[0], extent)};
      }

      bool reconstructed = false;
      auto ext_imm = tl::AsConstInt(extent);
      bool dense = !buffer.ty()->layout.has_value();
      if (!dense && mode_ == AccessMode::kLogical && pattern.has_value()) {
        ffi::Array<PrimExpr> strides = pattern.value().get<1>();
        if (strides.size() == ndim) {
          dense = true;
          PrimExpr stride = IntImm::Int32(1);
          for (size_t k = ndim; k-- > 0;) {
            if (!ana_.CanProveEqual(
                    strides[k],
                    prim::cast(stride, strides[k].ty().as_or_throw<PrimType>()))) {
              dense = false;
              break;
            }
            stride = prim::cast(stride, buffer.shape()[k].ty().as_or_throw<PrimType>()) *
                     buffer.shape()[k];
          }
        }
      }
      if (ext_imm.has_value() && *ext_imm > 0 &&
          load->indices.size() == ndim && (*ext_imm == 1 || dense)) {
        int64_t remaining = *ext_imm;
        reconstructed = true;
        for (size_t k = ndim; k-- > 0;) {
          PrimExpr base = load->indices[k];
          if (remaining == 1) {
            region[k] = RelaxAccessIndex(base);
            if (!region[k].HasLowerBound() || !region[k].HasUpperBound()) {
              reconstructed = false;
              break;
            }
            continue;
          }

          auto dimension = tl::AsConstInt(buffer.shape()[k]);
          sym::IntSet base_set = RelaxAccessIndex(base);
          auto base_min = tl::AsConstInt(base_set.min());
          auto base_max = tl::AsConstInt(base_set.max());
          if (!dimension || *dimension <= 0 || !base_min || !base_max ||
              *base_min < 0 || *base_max >= *dimension ||
              *base_max > std::numeric_limits<int64_t>::max() - remaining) {
            reconstructed = false;
            break;
          }

          int64_t end_exclusive = *base_max + remaining;
          int64_t span =
              end_exclusive / *dimension + (end_exclusive % *dimension != 0);
          if (span == 1) {
            region[k] =
                RelaxAccessIndex(base, IntImm(base.ty(), remaining));
            remaining = 1;
          } else {
            region[k] = sym::IntSet::FromRange(Range::FromMinExtent(
                MakeZero(buffer.shape()[k].ty()), buffer.shape()[k]));
            remaining = span;
          }
        }
        reconstructed &= remaining == 1;
      }
      if (!reconstructed) {
        UpdateOpaqueAccessVar(StorageKey(buffer));
        for (size_t k = 0; k < ndim; ++k) {
          region[k] = sym::IntSet::FromRange(Range::FromMinExtent(
              MakeZero(buffer.shape()[k].ty()), buffer.shape()[k]));
        }
      }
      return region;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) override {
      static const Op &region_op = tl::region();
      static const Op &reduce_op = Op::Get("tl.tileop.reduce");
      static const Op &tl_access_ptr_op = tl::access_ptr();

      if (mode_ == AccessMode::kLogical && op->args.size() == 7 &&
          (op->op.same_as(tl::ascend_nd2nz_post_copy()) ||
           op->op.same_as(tl::ascend_nd2nz_scatter()))) {
        bool scatter = op->op.same_as(tl::ascend_nd2nz_scatter());
        for (size_t arg = 0; arg < op->args.size(); ++arg) {
          const auto *pointer =
              arg < 2 ? op->args[arg].as<CallObj>() : nullptr;
          const auto *load = pointer && pointer->op.same_as(tl_access_ptr_op) &&
                                     pointer->args.size() == 3
                                 ? pointer->args[0].as<TensorLoadObj>()
                                 : nullptr;
          if (!load) {
            Visit(op->args[arg]);
            continue;
          }
          tirx::TensorVar buf = load->source.as_or_throw<tirx::TensorVar>();
          bool is_read = arg == (scatter ? 0U : 1U);
          bool logical = load->indices.size() >= 2 &&
                         load->indices.size() == buf.shape().size() &&
                         ((is_read && scatter) || HasNd2NzLogicalRegion(op, arg));
          if (!logical) {
            std::vector<sym::IntSet> region;
            for (const PrimExpr &extent : buf.shape())
              region.push_back(sym::IntSet::FromRange(
                  Range::FromMinExtent(MakeZero(extent.ty()), extent)));
            if (is_read)
              Update(&read_buffers_, &read_regions_, buf, region);
            else
              Update(&write_buffers_, &write_regions_, buf, region);
            for (const PrimExpr &index : load->indices)
              Visit(index);
            continue;
          }
          ffi::Array<Range> ranges;
          size_t ndim = load->indices.size();
          for (size_t i = 0; i < ndim; ++i) {
            PrimExpr extent =
                i + 2 == ndim
                    ? op->args[2].as_or_throw<PrimExpr>()
                    : (i + 1 == ndim ? op->args[3].as_or_throw<PrimExpr>()
                                     : PrimExpr(IntImm::Int32(1)));
            ranges.push_back(Range::FromMinExtent(load->indices[i], extent));
            Visit(load->indices[i]);
          }
          RecordBufferRegion(
              TensorRegion(buf, std::move(ranges), TensorRegionType()),
              arg == (scatter ? 0U : 1U));
        }
        tl::VisitCallAttrsWith(
            op->attrs, [&](const Expr &e) { Visit(e); },
            [&](const Var &v) { Visit(v); });
        return std::nullopt;
      }

      if (mode_ == AccessMode::kPhysical &&
          (op->op.same_as(tl::ascend_nd2nz_scatter()) ||
           op->op.same_as(tl::ascend_nd2nz_post_copy()))) {
        VisitNd2NzCall(op, op->op.same_as(tl::ascend_nd2nz_scatter()));
        return std::nullopt;
      }

      if (op->op.as<OpObj>()) {
        if (op->op.same_as(tl::simd_vgatherb()) ||
            op->op.same_as(tl::simd_vgather2()) ||
            op->op.same_as(tl::simd_vscatter()) ||
            op->op.same_as(tl::simd_vsstb()) ||
            (op->op.same_as(tl::simd_vld2()) && op->args.size() >= 3)) {
          bool previous_context = opaque_pointer_context_;
          opaque_pointer_context_ = true;
          auto intr = StmtExprVisitor::Visit_(op);
          tl::VisitCallAttrsWith(
              op->attrs, [&](const Expr &e) { Visit(e); },
              [&](const Var &v) { Visit(v); });
          opaque_pointer_context_ = previous_context;
          return intr;
        }
      }

      if (mode_ == AccessMode::kLogical &&
          (IsAscendCopyCall(op) || op->op.same_as(Gemm::Get()) ||
           op->op.same_as(GemmBlockScaled::Get()))) {
        auto saved_pitches = std::move(operation_pitches_);
        operation_pitches_ =
            GetCallL0Pitches(ffi::GetRef<Call>(op), layouts_, storage_roots_);
        if (auto tile_op = ParseOperator(ffi::GetRef<Call>(op));
            tile_op.defined()) {
          AccessRegions access = tile_op->GetAccessRegions();
          for (const TensorRegion &r : access.reads)
            RecordBufferRegion(r, /*is_read=*/true);
          for (const TensorRegion &w : access.writes)
            RecordBufferRegion(w, /*is_read=*/false);
          for (const Expr &arg : op->args)
            VisitOperandExprs(arg);
          tl::VisitCallAttrsWith(
              op->attrs, [&](const Expr &e) { Visit(e); },
              [&](const Var &v) { Visit(v); });
        } else {
          StmtExprVisitor::Visit_(op);
        }
        operation_pitches_ = std::move(saved_pitches);
        return std::nullopt;
      }

      if (mode_ == AccessMode::kPhysical && IsAscendCopyCall(op)) {
        AscendCopy copy(op->args, tl::GetCallAnnotations(op));
        if (copy->l0_pitch.has_value() ||
            (IsL1Buffer(copy->src) &&
             (IsL0ABuffer(copy->dst) || IsL0BBuffer(copy->dst)))) {
          AccessRegions access = copy->GetAccessRegions();
          for (const TensorRegion &r : access.reads)
            RecordBufferRegion(r, /*is_read=*/true);
          for (const TensorRegion &w : access.writes)
            RecordBufferRegion(w, /*is_read=*/false);
          for (const Expr &arg : op->args)
            VisitOperandExprs(arg);
          tl::VisitCallAttrsWith(
              op->attrs, [&](const Expr &e) { Visit(e); },
              [&](const Var &v) { Visit(v); });
          auto record = [&](const TensorRegion &region, bool is_read) {
            tirx::TensorVar tv =
                region->source.as_or_throw<tirx::TensorVar>();
            bool l0 = IsL0ABuffer(tv) || IsL0BBuffer(tv) || IsL0CBuffer(tv);
            bool compact = copy->l0_pitch.has_value();
            for (size_t i = region->region.size() - 2;
                 i < region->region.size(); ++i)
              compact |= !ana_.CanProveEqual(region->region[i]->extent,
                                             tv.shape()[i]);
            RecordL0MayAccess(region, is_read, l0 && compact);
          };
          record(TensorRegion(copy->src, copy->src_range,
                              TensorRegionType()),
                 true);
          record(TensorRegion(copy->dst, copy->dst_range,
                              TensorRegionType()),
                 false);
          return std::nullopt;
        }
        bool exact = true;
        if (IsGlobalBuffer(copy->src) && IsL1Buffer(copy->dst)) {
          size_t src_rank = copy->src_range.size(),
                 dst_rank = copy->dst_range.size();
          exact = src_rank >= 2 && dst_rank >= 2;
          if (exact) {
            for (size_t i = 0; i + 2 < src_rank; ++i)
              exact &= ana_.CanProveEqual(
                  copy->src_range[i]->extent,
                  MakeOne(copy->src_range[i]->extent.ty().as_or_throw<PrimType>()));
            for (size_t i = 0; i + 2 < dst_rank; ++i)
              exact &= ana_.CanProveEqual(
                  copy->dst_range[i]->extent,
                  MakeOne(copy->dst_range[i]->extent.ty().as_or_throw<PrimType>()));
            for (size_t i = 0; i < 2; ++i)
              exact &= ana_.CanProveEqual(
                  copy->src_range[src_rank - 2 + (copy->transpose ? 1 - i : i)]
                      ->extent,
                  copy->dst_range[dst_rank - 2 + i]->extent);
          }
        }
        size_t must_begin = unconditional_write_regions_.size();
        AccessRegions access = copy->GetAccessRegions();
        for (const TensorRegion &r : access.reads)
          RecordBufferRegion(r, /*is_read=*/true);
        for (const TensorRegion &w : access.writes)
          RecordBufferRegion(ExpandPaddedCopyWriteRegion(copy, w),
                             /*is_read=*/false);
        for (const Expr &arg : op->args)
          VisitOperandExprs(arg);
        tl::VisitCallAttrsWith(
            op->attrs, [&](const Expr &e) { Visit(e); },
            [&](const Var &v) { Visit(v); });
        if (!exact)
          unconditional_write_regions_.erase(
              unconditional_write_regions_.begin() + must_begin,
              unconditional_write_regions_.end());
        return std::nullopt;
      }

      if (mode_ == AccessMode::kPhysical &&
          (op->op.same_as(Gemm::Get()) ||
           op->op.same_as(GemmBlockScaled::Get()))) {
        Gemm gemm = ParseOperator(ffi::GetRef<Call>(op)).as_or_throw<Gemm>();
        if (IsL0ABuffer(gemm->a_) && IsL0BBuffer(gemm->b_)) {
          AccessRegions access = gemm->GetAccessRegions();
          for (const TensorRegion &r : access.reads)
            RecordBufferRegion(r, /*is_read=*/true);
          for (const TensorRegion &w : access.writes)
            RecordBufferRegion(w, /*is_read=*/false);
          for (const Expr &arg : op->args)
            VisitOperandExprs(arg);
          tl::VisitCallAttrsWith(
              op->attrs, [&](const Expr &e) { Visit(e); },
              [&](const Var &v) { Visit(v); });
          auto record = [&](const TensorRegion &region, bool is_read,
                            size_t mn_axis) {
            tirx::TensorVar tv =
                region->source.as_or_throw<tirx::TensorVar>();
            bool compact = !ana_.CanProveEqual(
                floordiv(region->region[mn_axis]->extent + 15, 16),
                floordiv(tv.shape()[mn_axis] + 15, 16));
            RecordL0MayAccess(region, is_read, compact);
          };
          record(gemm->aRegion_, true,
                 gemm->a_.shape().size() - (gemm->transA_ ? 1 : 2));
          record(gemm->bRegion_, true,
                 gemm->b_.shape().size() - (gemm->transB_ ? 2 : 1));
          record(gemm->cRegion_, false, gemm->c_.shape().size() - 2);
          if (!prim::IsOne(gemm->clearAccum_))
            record(gemm->cRegion_, true, gemm->c_.shape().size() - 2);
          return std::nullopt;
        }
      }

      if (op->op.same_as(region_op)) {
        if (op->args.size() >= 2) {
          auto access_int =
              tl::AsConstInt(op->args[1].as_or_throw<PrimExpr>());
          ICHECK(access_int.has_value());
          int access_type = static_cast<int>(*access_int);
          if (const auto *buffer_load = op->args[0].as<TensorLoadObj>()) {
            tirx::TensorVar buffer =
                buffer_load->source.as_or_throw<tirx::TensorVar>();
            std::vector<sym::IntSet> relaxed_region;
            for (size_t i = 0; i < buffer_load->indices.size(); ++i) {
              const PrimExpr &index = buffer_load->indices[i];
              if (index.as<prim::RampObj>()) {
                LOG(FATAL) << "TensorLoad in tl.region should access a "
                              "single element, "
                           << "but found Ramp index at dimension " << i;
              }
            }
            size_t num_indices = buffer_load->indices.size();
            size_t buffer_ndim = buffer.shape().size();
            ICHECK_EQ(num_indices, buffer_ndim)
                << "TensorLoad indices count " << num_indices
                << " must equal buffer dimension " << buffer_ndim;
            if (op->args.size() > 2) {
              size_t num_extents = op->args.size() - 2;
              ICHECK_EQ(num_extents, num_indices)
                  << "Extents count " << num_extents
                  << " must equal indices count " << num_indices;
              relaxed_region.reserve(num_indices);
              for (size_t i = 0; i < num_indices; ++i) {
                PrimExpr min = buffer_load->indices[i];
                PrimExpr extent = op->args[2 + i].as_or_throw<PrimExpr>();
                relaxed_region.push_back(RelaxAccessIndex(min, extent));
              }
            } else {
              for (const PrimExpr &index : buffer_load->indices) {
                relaxed_region.push_back(RelaxAccessIndex(index));
              }
            }
            if (access_type == 1 || access_type == 3) {
              Update(&read_buffers_, &read_regions_, buffer, relaxed_region);
            }
            if (access_type == 2 || access_type == 3) {
              std::vector<PrimExpr> extents;
              extents.reserve(num_indices);
              if (op->args.size() > 2) {
                for (size_t i = 0; i < num_indices; ++i)
                  extents.push_back(op->args[2 + i].as_or_throw<PrimExpr>());
              } else {
                for (const PrimExpr &index : buffer_load->indices)
                  extents.push_back(
                      MakeOne(index.ty().as_or_throw<PrimType>()));
              }
              UpdateWrite(buffer, std::move(relaxed_region),
                          std::vector<PrimExpr>(buffer_load->indices.begin(),
                                                buffer_load->indices.end()),
                          extents);
            }
            for (const auto &index : buffer_load->indices) {
              Visit(index);
            }
            for (size_t i = 2; i < op->args.size(); ++i) {
              Visit(op->args[i]);
            }
          } else {
            LOG(FATAL)
                << "First argument of tl.region should be a TensorLoad";
          }
        }
        return std::nullopt;
      }

      if (op->op.same_as(reduce_op)) {
        if (op->args.size() >= 2) {
          ProcessBufferRegion(op->args[0], true);
          ProcessBufferRegion(op->args[1], false);
          bool reads_destination = true;
          if (op->args.size() >= 5) {
            if (auto pe = op->args[4].as<PrimExpr>()) {
              if (auto clear = tl::AsConstInt(pe.value()))
                reads_destination = (*clear == 0);
            }
          }
          if (mode_ == AccessMode::kPhysical && reads_destination)
            RecordBufferRegion(NormalizeToBufferRegion(op->args[1]), true);
          for (const Expr &arg : op->args)
            VisitOperandExprs(arg);
          tl::VisitCallAttrsWith(
              op->attrs, [&](const Expr &e) { Visit(e); },
              [&](const Var &v) { Visit(v); });
        }
        return std::nullopt;
      }

      if (auto tile_op = ParseOperator(ffi::GetRef<Call>(op));
          tile_op.defined()) {
        AccessRegions access = tile_op->GetAccessRegions();
        for (const TensorRegion &r : access.reads)
          RecordBufferRegion(r, /*is_read=*/true);
        for (const TensorRegion &w : access.writes)
          RecordBufferRegion(w, /*is_read=*/false);
        for (const Expr &arg : op->args)
          VisitOperandExprs(arg);
        tl::VisitCallAttrsWith(
            op->attrs, [&](const Expr &e) { Visit(e); },
            [&](const Var &v) { Visit(v); });
        return std::nullopt;
      }

      if (op->op.same_as(tirx::address_of_op())) {
        if (!op->args.empty()) {
          if (const auto *load = op->args[0].as<TensorLoadObj>()) {
            tirx::TensorVar tv = load->source.as_or_throw<tirx::TensorVar>();
            UpdateOpaqueAccessVar(StorageKey(tv));
            for (const PrimExpr &idx : load->indices)
              Visit(idx);
            return std::nullopt;
          }
        }
        return StmtExprVisitor::Visit_(op);
      }

      if (op->op.same_as(tl::tvm_access_ptr())) {
        if (op->args.size() >= 2) {
          if (auto root = ResolveDeclTensorPointerRoot(op->args[1],
                                                       storage_roots_)) {
            UpdateOpaqueAccessVar(root.value());
          }
          for (size_t i = 2; i < op->args.size(); ++i)
            Visit(op->args[i]);
          return std::nullopt;
        }
        return StmtExprVisitor::Visit_(op);
      }

      if (op->op.same_as(tl_access_ptr_op)) {
        if (op->args.size() >= 3) {
          const auto *buffer_load = op->args[0].as<TensorLoadObj>();
          auto mask_int =
              op->args[2].as<PrimExpr>().has_value()
                  ? tl::AsConstInt(op->args[2].as_or_throw<PrimExpr>())
                  : std::nullopt;
          if (buffer_load && mask_int) {
            tirx::TensorVar buffer =
                buffer_load->source.as_or_throw<tirx::TensorVar>();
            if (opaque_pointer_context_)
              UpdateOpaqueAccessVar(StorageKey(buffer));
            int rw_mask = static_cast<int>(*mask_int);
            TensorLoad load = ffi::GetRef<TensorLoad>(buffer_load);
            std::vector<sym::IntSet> region = PointerRegion(
                load, op->args[1].as_or_throw<PrimExpr>());

            if (rw_mask & 1) {
              Update(&read_buffers_, &read_regions_, buffer, region);
            }
            if (rw_mask & 2) {
              Update(&write_buffers_, &write_regions_, buffer,
                     std::move(region));
            }
            for (const PrimExpr &index : buffer_load->indices) {
              Visit(index);
            }
            Visit(op->args[1]);
            return std::nullopt;
          }
        }
        return StmtExprVisitor::Visit_(op);
      }

      bool previous_context = opaque_pointer_context_;
      opaque_pointer_context_ |=
          IsHandleLikeType(op->ty) ||
          (op->op.same_as(tirx::reinterpret_op()) && !op->args.empty() &&
           IsHandleLikeType(op->args[0]->ty));
      auto intr = StmtExprVisitor::Visit_(op);
      tl::VisitCallAttrsWith(
          op->attrs, [&](const Expr &e) { Visit(e); },
          [&](const Var &v) { Visit(v); });
      opaque_pointer_context_ = previous_context;
      return intr;
    }
  };

  ffi::ObjectPtr<Impl> impl_;
};

} // namespace ascend
} // namespace tl
} // namespace tvm
