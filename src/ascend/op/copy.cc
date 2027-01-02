/*!
 * \file tl/ascend/op/copy.cc
 * \brief Ascend implementation for tl.copy lowering.
 */

#include "op/copy.h"
#include "ascend/op/copy.h"
#include "ascend/op/utils.h"

#include "ascend/layout/ascend_layouts.h"
#include "ascend/op/builtin.h"
#include "ascend_mte_plan.h"
#include "backend/common/target_utils.h"
#include "layout/layout.h"
#include "oob_padding.h"
#include "op/utils.h"
#include "support/check.h"
#include "transform/common/loop_fusion_utils.h"
#include "transform/loop_partition.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/tirx/op_attr_types.h>
#include <tvm/tirx/stmt_functor.h>

#include <string>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

namespace ascend {

namespace {

bool IsDMACopy(const CopyNode &op) {
  return GetDMAPath(op.src, op.dst) != DMAPath::kNone;
}

bool IsInsideSimtVF(const LowerArgs &T) {
  // A SimtVF region binds a real threadIdx Var named "simtvf*"; other contexts
  // pass either a different thread Var or the constant-0 logical index.
  const auto *var = T.thread_index.as<VarNode>();
  if (!var) {
    return false;
  }
  return std::string(var->name_hint).rfind("simtvf", 0) == 0;
}

void CollectFragmentLayouts(const PrimExpr &expr,
                            const Map<Var, PrimExpr> &bind_var_to_expr,
                            const LayoutMap &existing_layouts,
                            PrimExpr thread_extent, Range thread_bounds,
                            Map<Buffer, Layout> &result_map) {
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    if (auto bl = node.as<BufferLoadNode>()) {
      if (IsFragmentBuffer(bl->buffer) && !existing_layouts.count(bl->buffer) &&
          !result_map.count(bl->buffer)) {
        auto f = Fragment::FullyReplicated(bl->buffer->shape, thread_extent);
        result_map.Set(bl->buffer, f->BindThreadRange(thread_bounds));
      }
    } else if (auto var_node = node.as<VarNode>()) {
      auto var = GetRef<Var>(var_node);
      if (bind_var_to_expr.count(var)) {
        CollectFragmentLayouts(bind_var_to_expr[var], bind_var_to_expr,
                               existing_layouts, thread_extent, thread_bounds,
                               result_map);
      }
    }
  });
}

PrimExpr Float4StorageBytes(const PrimExpr &elements, DataType dtype) {
  ICHECK(dtype.is_float4_e2m1fn());
  int element_bits = dtype.bits() * dtype.lanes();
  ICHECK(element_bits % 8 == 0 || 8 % element_bits == 0)
      << "FP4 element width must be byte-packable, got " << dtype;
  return FloorDiv(elements * make_const(elements.dtype(), element_bits),
                  make_const(elements.dtype(), 8));
}

DataType GetBufferStorageDType(const Buffer &buf) {
  const auto *ptr_type = buf->data->type_annotation.as<PointerTypeNode>();
  if (!ptr_type)
    return buf->dtype;
  const auto *prim_type = ptr_type->element_type.as<PrimTypeNode>();
  return prim_type ? prim_type->dtype : buf->dtype;
}

// T.view may give byte-addressable storage a logical FP4 dtype without
// changing its data Var. Genuine FP4 storage is rewritten later by
// RewriteFp4ToFp4x2; normalize byte-backed aliases before issuing the DMA.
PrimExpr NormalizeFloat4ByteViewPtr(const Buffer &buf,
                                    const PrimExpr &fallback_ptr,
                                    const PrimExpr &logical_offset,
                                    const PrimExpr &logical_extent) {
  DataType storage_dtype = GetBufferStorageDType(buf);
  if (!buf->dtype.is_float4_e2m1fn() || storage_dtype.is_float4_e2m1fn()) {
    return fallback_ptr;
  }

  int storage_bits = storage_dtype.bits() * storage_dtype.lanes();
  ICHECK_EQ(storage_bits % 8, 0)
      << "FP4 view requires byte-addressable storage, got " << storage_dtype;
  return Call(DataType::Handle(), builtin::tvm_access_ptr(),
              {TypeAnnotation(DataType::Int(8)), buf->data,
               Float4StorageBytes(logical_offset, buf->dtype),
               Float4StorageBytes(logical_extent, buf->dtype),
               make_const(DataType::Int(32), 1)});
}

// Map float32 source (L0C) + destination dtype → quant_pre hardware mode.
static int GetCCQuantPre(DataType src_dtype, DataType dst_dtype) {
  if (src_dtype.is_float() && src_dtype.bits() == 32) {
    if (dst_dtype.is_bfloat16())
      return 16; // F322BF16
    if (dst_dtype.is_float16())
      return 1; // F322F16
    if (dst_dtype.is_float() && dst_dtype.bits() == 8)
      return 13; // QF322FP8_PRE
    if (dst_dtype.is_int() && dst_dtype.bits() == 8)
      return 9; // REQ8
    if (dst_dtype.is_int() && dst_dtype.bits() == 4)
      return 22; // REQ4
    if (dst_dtype.is_int() && dst_dtype.bits() == 16)
      return 28; // DEQS16
  }
  return 0; // NoQuant
}

static bool IsSupportedL0CToL1DTypePair(DataType src_dtype,
                                        DataType dst_dtype) {
  if (src_dtype.is_float() && src_dtype.bits() == 32) {
    return (dst_dtype.is_float() && dst_dtype.bits() == 32) ||
           dst_dtype.is_float16() || dst_dtype.is_bfloat16();
  }
  if (src_dtype.is_int() && src_dtype.bits() == 32) {
    return dst_dtype.is_int() && dst_dtype.bits() == 32;
  }
  return false;
}

void CheckCompactL0Region(const Buffer &buffer, const Array<Range> &ranges,
                          arith::Analyzer *analyzer,
                          const std::string &description) {
  ICHECK_GE(ranges.size(), 2U)
      << description << " requires a rank >= 2 L0 region for buffer "
      << buffer->name << ", got ranges " << ranges;
  for (size_t i = ranges.size() - 2; i < ranges.size(); ++i) {
    const Range &range = ranges[i];
    PrimExpr zero = make_const(range->min.dtype(), 0);
    ICHECK(analyzer->CanProveEqual(range->min, zero))
        << description
        << " requires zero-origin trailing matrix dimensions; buffer "
        << buffer->name << " has range " << range << " on axis " << i
        << ". Split/non-zero-origin L0 tiles are not supported.";
  }
}

PrimExpr MakeCopyHasDataPredicate(const Array<Range> &src_ranges,
                                  const Array<Range> &dst_ranges,
                                  arith::Analyzer *analyzer) {
  // OOB clamping represents every reason to skip a DMA as a zero semantic
  // extent. This includes both an empty dynamic tile and an out-of-range
  // fixed/singleton-axis index. Reconstruct one execution predicate here so
  // neither condition becomes control flow before AutoSchedule.
  PrimExpr has_data = const_true();
  std::vector<PrimExpr> guarded_predicates;
  auto add_ranges = [&](const Array<Range> &ranges) {
    for (const Range &range : ranges) {
      PrimExpr extent = analyzer->Simplify(range->extent);
      PrimExpr zero = make_zero(extent.dtype());
      PrimExpr predicate = analyzer->Simplify(extent > zero);
      if (analyzer->CanProve(predicate, arith::ProofStrength::kSymbolicBound)) {
        continue;
      }

      bool duplicate = false;
      for (const PrimExpr &guarded_predicate : guarded_predicates) {
        if (analyzer->CanProveEqual(predicate, guarded_predicate)) {
          duplicate = true;
          break;
        }
      }
      if (duplicate) {
        continue;
      }

      guarded_predicates.push_back(predicate);
      has_data = analyzer->Simplify(has_data && predicate);
    }
  };
  add_ranges(src_ranges);
  add_ranges(dst_ranges);
  return analyzer->Simplify(has_data);
}

} // namespace

L0CopyRegions GetL1ToL0CopyRegions(const AscendCopyNode &op,
                                   const LayoutMap &layouts,
                                   arith::Analyzer *analyzer) {
  PrimExpr has_data =
      MakeCopyHasDataPredicate(op.src_range, op.dst_range, analyzer);
  if (analyzer->CanProve(!has_data))
    return {BufferRegion(op.src, op.src_range),
            BufferRegion(op.dst, op.dst_range),
            op.l0_pitch.value_or(Integer(1))};
  Array<Range> src_range = NormalizeEmptyUnitAxesForMTE(op.src_range, analyzer);
  Array<Range> dst_range = NormalizeEmptyUnitAxesForMTE(op.dst_range, analyzer);
  NormalizeTrailingMTE2DLayout(op.src, src_range, analyzer,
                               "Ascend L1->L0 source");
  NormalizeTrailingMTE2DLayout(op.dst, dst_range, analyzer,
                               "Ascend L1->L0 destination");
  AscendFractalLayoutInfo src_info, dst_info;
  Optional<Layout> src_layout = FindLayoutForBuffer(layouts, op.src);
  Optional<Layout> dst_layout = FindLayoutForBuffer(layouts, op.dst);
  ICHECK(src_layout.defined() && dst_layout.defined() &&
         TryExtractAscendFractalLayout(src_layout.value(), op.src, &src_info) &&
         TryExtractAscendFractalLayout(dst_layout.value(), op.dst, &dst_info) &&
         IsAscendMajorKind(src_info.kind) && IsAscendMajorKind(dst_info.kind))
      << "Ascend L1->L0 lowering requires canonical MajorK/MajorMN layouts";
  TVM_FFI_CHECK(op.src->dtype == op.dst->dtype, ValueError)
      << "Ascend L1->L0 copy requires matching source/destination dtypes";

  AscendFractalRegionInfo src_region, dst_region;
  ICHECK(TryExtractAscendFractalRegion(src_layout.value(), src_range,
                                       &src_region));
  ICHECK(TryExtractAscendFractalRegion(dst_layout.value(), dst_range,
                                       &dst_region));
  PrimExpr m_step = src_region.outer1->extent;
  PrimExpr k_step = src_region.outer0->extent;
  PrimExpr dst_stride = op.l0_pitch.value_or(dst_region.outer1->extent);
  PrimExpr written_outer0 = k_step;
  PrimExpr written_outer1 = m_step;
  {
    With<arith::ConstraintContext> nonempty_copy(analyzer, has_data);
    TVM_FFI_CHECK(analyzer->CanProve(dst_stride > 0) &&
                      analyzer->CanProve(dst_stride <= dst_info.outer1,
                                         arith::ProofStrength::kSymbolicBound),
                  ValueError)
        << "Ascend L1->L0 l0_pitch must be positive and fit destination "
           "capacity";
    auto require_multiple = [&](const PrimExpr &value, int multiple,
                                const char *parameter) {
      TVM_FFI_CHECK(
          analyzer->CanProveEqual(
              FloorMod(value, make_const(value.dtype(), multiple)), 0),
          ValueError)
          << "Ascend L1->L0 copy of " << op.src->name << " (" << op.src->dtype
          << ") requires " << parameter << " to be divisible by " << multiple
          << ", got " << value
          << ". Copy complete fractals/transpose groups; restrict GEMM to "
             "the effective M/N/K.";
    };
    bool nonzero_destination = false;
    for (size_t i = dst_range.size() - 2; i < dst_range.size(); ++i)
      nonzero_destination |= !analyzer->CanProveEqual(dst_range[i]->min, 0);
    TVM_FFI_CHECK(!nonzero_destination || op.l0_pitch.defined(), ValueError)
        << "Ascend partial L1->L0 copy with a nonzero destination origin "
           "requires an explicit l0_pitch";
    auto check_region = [&](const Buffer &buffer, const Array<Range> &ranges,
                            const AscendFractalLayoutInfo &info,
                            const AscendFractalRegionInfo &region,
                            bool source) {
      size_t row16_axis =
          ranges.size() - 2 + (info.row16_axis == LogicalAxis::kCol);
      size_t c0_axis = ranges.size() - 2 + (info.c0_axis == LogicalAxis::kCol);
      require_multiple(ranges[row16_axis]->min, 16,
                       source ? "source row16 origin"
                              : "destination row16 origin");
      require_multiple(ranges[c0_axis]->min, AscendC0(buffer->dtype.bits()),
                       source ? "source C0 origin" : "destination C0 origin");
      // Keep existing zero-origin padded loads. Newly supported offset writes
      // explicitly select complete fractals, including their padding lanes.
      if (nonzero_destination) {
        require_multiple(ranges[row16_axis]->extent, 16,
                         source ? "source row16 extent"
                                : "destination row16 extent");
        require_multiple(ranges[c0_axis]->extent,
                         AscendC0(buffer->dtype.bits()),
                         source ? "source C0 extent" : "destination C0 extent");
      }
      for (size_t i = 0; i + 2 < ranges.size(); ++i) {
        TVM_FFI_CHECK(
            analyzer->CanProve(ranges[i]->min >= 0) &&
                analyzer->CanProve(ranges[i]->min + ranges[i]->extent <=
                                   buffer->shape[i]),
            ValueError)
            << "Ascend L1->L0 leading plane is outside buffer " << buffer->name;
      }
      TVM_FFI_CHECK(
          analyzer->CanProve(region.outer0->min >= 0) &&
              analyzer->CanProve(region.outer1->min >= 0) &&
              analyzer->CanProve(region.outer0->min + region.outer0->extent <=
                                     info.outer0,
                                 arith::ProofStrength::kSymbolicBound) &&
              analyzer->CanProve(region.outer1->min + region.outer1->extent <=
                                     info.outer1,
                                 arith::ProofStrength::kSymbolicBound),
          ValueError)
          << "Ascend L1->L0 " << (source ? "source" : "destination")
          << " region exceeds or cannot be proved within the physical "
             "allocation of "
          << buffer->name;
    };
    check_region(op.src, src_range, src_info, src_region, true);
    check_region(op.dst, dst_range, dst_info, dst_region, false);

    // Explicit logical transpose and the layout conversion cancel each other.
    bool needs_transpose =
        (op.transpose != 0) ^ (src_info.c0_axis != dst_info.c0_axis);
    if (needs_transpose) {
      int c0 = AscendC0(op.src->dtype.bits());
      require_multiple(m_step, c0 > 16 ? c0 / 16 : 1, "m_step");
      require_multiple(k_step, c0 < 16 ? 16 / c0 : 1, "k_step");
      written_outer0 = FloorDiv(m_step * 16, c0);
      written_outer1 = FloorDiv(k_step * c0, 16);
    }
    TVM_FFI_CHECK(
        analyzer->CanProve(written_outer0 <= dst_region.outer0->extent) &&
            analyzer->CanProve(written_outer1 <= dst_region.outer1->extent),
        ValueError)
        << "Ascend L1->L0 copy writes " << written_outer0 << "x"
        << written_outer1 << " fractals, but destination region "
        << op.dst->name << " only covers " << dst_region.outer0->extent << "x"
        << dst_region.outer1->extent
        << ". Pad the allocation and copy region; use effective K in T.gemm.";
    TVM_FFI_CHECK(
        analyzer->CanProve(dst_region.outer0->min + written_outer0 <=
                           dst_info.outer0) &&
            analyzer->CanProve(dst_region.outer1->min + written_outer1 <=
                               dst_stride),
        ValueError)
        << "Ascend L1->L0 copy exceeds the physical L0 allocation "
        << "or l0_pitch of " << op.dst->name;
    if (nonzero_destination) {
      TVM_FFI_CHECK(
          analyzer->CanProveEqual(written_outer0, dst_region.outer0->extent) &&
              analyzer->CanProveEqual(written_outer1,
                                      dst_region.outer1->extent),
          ValueError)
          << "Ascend partial L1->L0 copy requires matching physical source and "
             "destination extents";
    }
  }

  // Validate the original operands above, before making the full-block
  // transfers explicit. In particular, rounding must not legalize an invalid
  // offset write or an incomplete transpose group.
  auto transfer_region = [&](const Buffer &buffer, Array<Range> ranges,
                             const AscendFractalLayoutInfo &info,
                             PrimExpr outer0, PrimExpr outer1) {
    for (size_t axis = ranges.size() - 2; axis < ranges.size(); ++axis) {
      bool c0_axis =
          axis == ranges.size() - 2 + (info.c0_axis == LogicalAxis::kCol);
      PrimExpr extent = c0_axis ? outer0 * info.c0 : outer1 * info.row_frac;
      extent = analyzer->Simplify(extent);
      // Keep the original empty-copy predicate even when one operand's
      // nonpositive extent would otherwise be replaced by a positive count.
      if (!analyzer->CanProve(has_data))
        extent = analyzer->Simplify(
            Select(has_data, extent, make_zero(extent.dtype())));
      ranges.Set(axis, Range::FromMinExtent(ranges[axis]->min, extent));
    }
    return BufferRegion(buffer, ranges);
  };
  return {transfer_region(op.src, src_range, src_info, k_step, m_step),
          transfer_region(op.dst, dst_range, dst_info, written_outer0,
                          written_outer1),
          dst_stride};
}

BufferRegion GetL1ToL0SFSourceRegion(const AscendCopyNode &op,
                                     const LayoutMap &layouts,
                                     arith::Analyzer *analyzer) {
  PrimExpr has_data =
      MakeCopyHasDataPredicate(op.src_range, op.dst_range, analyzer);
  if (analyzer->CanProve(!has_data))
    return BufferRegion(op.src, op.src_range);
  AscendFractalLayoutInfo info;
  Optional<Layout> layout = FindLayoutForBuffer(layouts, op.src);
  ICHECK(layout.defined() &&
         TryExtractAscendFractalLayout(layout.value(), op.src, &info) &&
         info.kind == AscendFractalKind::kSF)
      << "L0 SF copy requires the canonical SF_K layout on its L1 source";
  Array<Range> ranges = op.src_range;
  for (size_t axis = ranges.size() - 2; axis < ranges.size(); ++axis) {
    PrimExpr alignment = axis + 1 == ranges.size() ? info.c0 : info.row_frac;
    With<arith::ConstraintContext> nonempty_copy(analyzer, has_data);
    ICHECK(analyzer->CanProveEqual(floormod(ranges[axis]->min, alignment), 0))
        << "L0 SF source origin must align to 16 MN rows and a scale pair";
    PrimExpr extent = analyzer->Simplify(
        floordiv(ranges[axis]->extent + alignment - 1, alignment) * alignment);
    PrimExpr capacity =
        alignment * (axis + 1 == ranges.size() ? info.outer1 : info.outer0);
    ICHECK(analyzer->CanProve(ranges[axis]->min >= 0) &&
           analyzer->CanProve(ranges[axis]->min + extent <= capacity,
                              arith::ProofStrength::kSymbolicBound))
        << "L0 SF source region exceeds its physical allocation";
    ranges.Set(axis, Range::FromMinExtent(ranges[axis]->min, extent));
  }
  if (!analyzer->CanProve(has_data)) {
    for (size_t axis = ranges.size() - 2; axis < ranges.size(); ++axis)
      ranges.Set(axis, Range::FromMinExtent(
                           ranges[axis]->min,
                           analyzer->Simplify(Select(
                               has_data, ranges[axis]->extent,
                               make_zero(ranges[axis]->extent.dtype())))));
  }
  return BufferRegion(op.src, ranges);
}

namespace {

Stmt LowerDMACopy(const AscendCopyNode &op, const LowerArgs &T,
                  arith::Analyzer *analyzer, DMAPath dma_path) {
  auto I = [](int64_t v) { return make_const(DataType::Int(32), v); };
  int elem_bits = op.src->dtype.bits() * op.src->dtype.lanes();

  // AscendInsertOOBPadding has already clamped GM-facing regions while
  // preserving possibly-zero semantic extents. Derive both the empty-tile and
  // fixed-axis in-bounds guards only now, after scheduling and multi-buffer
  // analysis. Once the predicate is captured, normalize a dynamic 0/1 unit
  // axis to one solely for building legal DMA geometry; the final guard
  // preserves the original semantics.
  PrimExpr has_data =
      MakeCopyHasDataPredicate(op.src_range, op.dst_range, analyzer);
  if (is_zero(has_data)) {
    return Evaluate(0);
  }
  Array<Range> src_range = NormalizeEmptyUnitAxesForMTE(op.src_range, analyzer);
  Array<Range> dst_range = NormalizeEmptyUnitAxesForMTE(op.dst_range, analyzer);

  auto make_access_ptr = [&](const Buffer &buf, const Array<Range> &ranges,
                             PrimExpr extent, int rw_mask) -> PrimExpr {
    Array<PrimExpr> indices;
    for (const Range &range : ranges)
      indices.push_back(range->min);
    return Call(DataType::Handle(), tl::access_ptr(),
                {BufferLoad(buf, indices), extent, I(rw_mask)});
  };
  auto region_elements = [&](const Array<Range> &ranges) {
    PrimExpr result = I(1);
    for (const Range &range : ranges) {
      result = result * range->extent;
    }
    return result;
  };
  StridedLayout src_region =
      StridedLayout::FromBufferRange(op.src, src_range, elem_bits);
  StridedLayout dst_region = StridedLayout::FromBufferRange(
      op.dst, dst_range, op.dst->dtype.bits() * op.dst->dtype.lanes());
  PrimExpr src_region_elements = region_elements(src_range);
  PrimExpr dst_region_elements = region_elements(dst_range);
  PrimExpr src_ptr = make_access_ptr(op.src, src_range, src_region_elements, 1);
  PrimExpr dst_ptr = make_access_ptr(op.dst, dst_range, dst_region_elements, 2);

  PrimExpr sid = I(0);
  PrimExpr zero = I(0);
  PrimExpr l2_cache_ctrl = I(op.L2CacheCtrlOr(0));

  PrimExpr call;
  if (dma_path == DMAPath::kGMToUB || dma_path == DMAPath::kUBToGM) {
    MTECopy2D plan = PlanMTECopy(src_region, dst_region, analyzer);

    PrimExpr plan_row_bytes =
        AscendMTEBytesFromElements(plan.row_elems, elem_bits);
    PrimExpr plan_src_stride_bytes =
        AscendMTEBytesFromElements(plan.src_stride_elems, elem_bits);
    PrimExpr plan_dst_stride_bytes =
        AscendMTEBytesFromElements(plan.dst_stride_elems, elem_bits);

    PrimExpr plan_total_elems = plan.row_elems * plan.n_rows;
    PrimExpr plan_src_ptr =
        make_access_ptr(op.src, src_range, plan_total_elems, 1);
    PrimExpr plan_dst_ptr =
        make_access_ptr(op.dst, dst_range, plan_total_elems, 2);
    PrimExpr plan_total_bytes = plan_row_bytes * plan.n_rows;

    // Ascend GM->UB padding (data_select): an unaligned row is right-padded up
    // to the next 32B boundary and the pad lanes are filled from the pad-value
    // register. The register must have been set by a leading
    // ascend_set_copy_pad_value op.
    auto as_int_plan = [](PrimExpr e) -> int64_t {
      if (auto *imm = e.as<IntImmNode>()) {
        return imm->value;
      }
      return -1;
    };
    int64_t rb_plan = as_int_plan(plan_row_bytes);
    bool data_select = dma_path == DMAPath::kGMToUB && op.data_select != 0;
    // Padding right-pads each row up to the next 32B boundary, so it needs a
    // statically-known row byte length to compute the pad count. A symbolic
    // row extent would silently skip padding and read garbage tail lanes.
    ICHECK(!data_select || rb_plan > 0)
        << "Ascend padded GM->UB copy (pad_value / data_select) requires a "
           "statically-known row byte length, got a symbolic row extent.";
    int64_t right_pad_elems = 0;
    if (data_select && rb_plan > 0 && (rb_plan % 32) != 0) {
      int64_t aligned_bytes = (rb_plan + 31) / 32 * 32;
      right_pad_elems = ((aligned_bytes - rb_plan) * 8) / elem_bits;
    }
    bool do_pad = right_pad_elems > 0;

    // Collapse into a single contiguous burst only when the region is truly
    // contiguous on both sides: one row, or each side's inter-row stride equals
    // the row byte length (consecutive rows back-to-back). A small row
    // (row_bytes < 32) is NOT sufficient: strided rows must still be issued as
    // separate bursts, otherwise rows 2+ are silently dropped. The align_v2 MTE
    // intrinsics support byte-granular bursts, so sub-32B rows are valid in the
    // multi-row path.
    bool plan_single_row =
        analyzer->CanProveEqual(plan.n_rows, I(1)) ||
        (analyzer->CanProveEqual(plan_src_stride_bytes, plan_row_bytes) &&
         analyzer->CanProveEqual(plan_dst_stride_bytes, plan_row_bytes));

    if (dma_path == DMAPath::kGMToUB) {
      if (do_pad) {
        // Padded copy: rightPadding fills the row tail from the pad-value
        // register (asc_set_copy_pad_val). The destination stride is the
        // physical UB row stride (plan_dst_stride_bytes), NOT the padded row
        // width: the dst buffer may be over-allocated wider than align32(row),
        // and rows must land at their real stride to avoid clobbering each
        // other.
        call =
            Call(DataType::Void(), ascend_copy_gm_to_ubuf(),
                 {plan_dst_ptr, plan_src_ptr, sid, plan.n_rows, plan_row_bytes,
                  zero, I(right_pad_elems), I(1), l2_cache_ctrl,
                  plan_src_stride_bytes, plan_dst_stride_bytes});
      } else if (plan_single_row) {
        call = Call(DataType::Void(), ascend_copy_gm_to_ubuf(),
                    {plan_dst_ptr, plan_src_ptr, sid, I(1), plan_total_bytes,
                     zero, zero, zero, l2_cache_ctrl, plan_total_bytes,
                     plan_total_bytes});
      } else {
        call = Call(DataType::Void(), ascend_copy_gm_to_ubuf(),
                    {plan_dst_ptr, plan_src_ptr, sid, plan.n_rows,
                     plan_row_bytes, zero, zero, zero, l2_cache_ctrl,
                     plan_src_stride_bytes, plan_dst_stride_bytes});
      }
    } else {
      constexpr int kStoreDefaultL2CacheCtrl = 4;
      PrimExpr store_l2_cache_ctrl =
          I(op.L2CacheCtrlOr(kStoreDefaultL2CacheCtrl));
      if (plan_single_row) {
        call = Call(DataType::Void(), ascend_copy_ubuf_to_gm(),
                    {plan_dst_ptr, plan_src_ptr, sid, I(1), plan_total_bytes,
                     store_l2_cache_ctrl, plan_total_bytes, plan_total_bytes});
      } else {
        call = Call(DataType::Void(), ascend_copy_ubuf_to_gm(),
                    {plan_dst_ptr, plan_src_ptr, sid, plan.n_rows,
                     plan_row_bytes, store_l2_cache_ctrl, plan_dst_stride_bytes,
                     plan_src_stride_bytes});
      }
    }
  } else if (dma_path == DMAPath::kGMToL1) {
    auto [src_layout, dst_region_layout] =
        NormalizeGMToL1Copy(op.src, src_range, op.dst, dst_range, analyzer);
    bool batched = src_layout.modes.size() == 3;
    const Mode &src_inner = src_layout.modes[0];
    const Mode &src_row = src_layout.modes[1];
    PrimExpr src_row_stride_bytes = AscendMTEBytesFromElements(
        cast(DataType::Int(32), src_row.stride), elem_bits);

    AscendFractalLayoutInfo dst_layout;
    bool has_dst_layout = false;
    if (auto layout = FindLayoutForBuffer(T.layout_map, op.dst)) {
      has_dst_layout =
          TryExtractAscendFractalLayout(layout.value(), op.dst, &dst_layout);
      ICHECK(has_dst_layout)
          << "GM->L1 copy expects an Ascend fractal layout on the L1 dst "
          << op.dst->name;
    }
    bool needs_transpose = op.transpose != 0;
    PrimExpr dst_n_value;
    if (has_dst_layout) {
      if (dst_layout.kind == AscendFractalKind::kSF) {
        needs_transpose = !needs_transpose;
        dst_n_value = dst_layout.outer1;
      } else {
        dst_n_value = dst_layout.outer1 * dst_layout.row_frac;
      }
    } else {
      dst_n_value = dst_region_layout.modes[1].size;
    }

    PrimExpr valid_inner_elems = src_inner.size;
    PrimExpr valid_n_rows = src_row.size;
    const Mode &dst_inner = dst_region_layout.modes[0];
    const Mode &dst_row = dst_region_layout.modes[1];
    // The source region defines the DMA transfer geometry, while the
    // destination may be over-allocated to provide a larger NZ pitch. kSF
    // flips the hardware transpose bit for its packed physical layout; logical
    // source/destination axis matching still follows the user request.
    bool geometry_transpose = op.transpose != 0;
    bool source_exceeds_destination =
        geometry_transpose
            ? analyzer->CanProve(src_row.size > dst_inner.size) ||
                  analyzer->CanProve(src_inner.size > dst_row.size)
            : analyzer->CanProve(src_row.size > dst_row.size) ||
                  analyzer->CanProve(src_inner.size > dst_inner.size);
    if (batched)
      source_exceeds_destination |= analyzer->CanProve(
          src_layout.modes[2].size > dst_region_layout.modes[2].size);
    ICHECK(!source_exceeds_destination)
        << "Ascend GM->L1 copy requires the mapped source region to fit "
           "inside the destination (with axes reversed for transpose), got "
           "source "
        << src_row.size << "x" << src_inner.size << " and destination "
        << dst_row.size << "x" << dst_inner.size
        << ", transpose=" << geometry_transpose
        << ", source ranges=" << src_range
        << ", destination ranges=" << dst_range << ".";

    PrimExpr physical_inner_elems = valid_inner_elems;
    std::string physical_dtype;
    if (op.src->dtype.is_float4_e2m1fn() && op.dst->dtype.is_float4_e2m1fn()) {
      // dav-3510 exposes GM->L1 ND2NZ for 8/16/32-bit storage types.  FP4 is
      // physically packed as two values per byte, so issue the DMA as int8
      // and express the inner dimension in packed-byte units.
      physical_inner_elems =
          Float4StorageBytes(valid_inner_elems, op.src->dtype);
      physical_dtype = "int8_t";
      src_ptr = NormalizeFloat4ByteViewPtr(op.src, src_ptr, src_region.offset,
                                           src_region_elements);
    }

    PrimExpr transpose_flag = I(needs_transpose ? 1 : 0);
    // For dn2nz (transpose), SDK expects nValue=width(cols) and
    // dValue=height(rows), which is the reverse of nd2nz.
    PrimExpr n_value = needs_transpose ? physical_inner_elems : valid_n_rows;
    PrimExpr d_value = needs_transpose ? valid_n_rows : physical_inner_elems;
    if (has_dst_layout && dst_layout.kind == AscendFractalKind::kSF &&
        op.src->dtype.bits() == 8 && op.dst->dtype.bits() == 8) {
      physical_dtype = "uint16_t";
      n_value = n_value / I(2);
    }
    PrimExpr src_batch_stride_bytes =
        batched
            ? AscendMTEBytesFromElements(src_layout.modes[2].stride, elem_bits)
            : zero;
    Array<PrimExpr> args{
        dst_ptr,       src_ptr,        sid,         src_row_stride_bytes,
        l2_cache_ctrl, n_value,        d_value,     src_batch_stride_bytes,
        zero,          transpose_flag, dst_n_value, StringImm(physical_dtype)};
    if (batched) {
      ICHECK(has_dst_layout && IsAscendMajorKind(dst_layout.kind))
          << "Batched GM->L1 copy requires a canonical matrix layout.";
      PrimExpr matrix_bytes =
          AscendMTEBytesFromElements(dst_layout.outer0 * dst_layout.outer1 *
                                         dst_layout.row_frac * dst_layout.c0,
                                     elem_bits);
      args.push_back(src_layout.modes[2].size);
      args.push_back(matrix_bytes / I(32));
    }
    call = Call(DataType::Void(), ascend_copy_gm_to_cbuf(), args);
    // OOB clamping and the padding fill for a padded GM->L1 copy are handled
    // before lowering by AscendInsertOOBPadding. The common epilogue below
    // applies the empty-tile guard after constructing this DMA call.

  } else if (dma_path == DMAPath::kL1ToL0A || dma_path == DMAPath::kL1ToL0B) {
    L0CopyRegions regions = GetL1ToL0CopyRegions(op, T.layout_map, analyzer);
    Optional<Layout> src_layout = FindLayoutForBuffer(T.layout_map, op.src);
    Optional<Layout> dst_layout = FindLayoutForBuffer(T.layout_map, op.dst);
    AscendFractalLayoutInfo src_info, dst_info;
    ICHECK(
        TryExtractAscendFractalLayout(src_layout.value(), op.src, &src_info));
    ICHECK(
        TryExtractAscendFractalLayout(dst_layout.value(), op.dst, &dst_info));
    AscendFractalRegionInfo src_region;
    ICHECK(TryExtractAscendFractalRegion(src_layout.value(),
                                         regions.source->region, &src_region));
    PrimExpr src_base_ptr = MakeAscendLeadingDimAccessPtr(regions.source, 1);
    PrimExpr m_start = src_region.outer1->min;
    PrimExpr k_start = src_region.outer0->min;
    PrimExpr m_step = src_region.outer1->extent;
    PrimExpr k_step = src_region.outer0->extent;
    PrimExpr src_stride = src_info.outer1;
    PrimExpr dst_stride = regions.pitch;
    bool needs_transpose =
        (op.transpose != 0) ^ (src_info.c0_axis != dst_info.c0_axis);
    Call ptr = Downcast<Call>(dst_ptr);
    ptr.CopyOnWrite()->annotations.Set(attr::kL0AccessPitch, dst_stride);
    dst_ptr = ptr;
    auto intrinsic = dma_path == DMAPath::kL1ToL0A ? ascend_load_cbuf_to_ca()
                                                   : ascend_load_cbuf_to_cb();
    call = Call(DataType::Void(), intrinsic,
                {dst_ptr, src_base_ptr, m_start, k_start, m_step, k_step,
                 src_stride, dst_stride, I(needs_transpose ? 1 : 0)});
  } else if (dma_path == DMAPath::kL0CToUB) {
    StridedLayout src_layout = NormalizeTrailingMTE2DLayout(
        op.src, src_range, analyzer, "Ascend L0C->UB source");
    Optional<Layout> ub_layout = FindLayoutForBuffer(T.layout_map, op.dst);
    bool nz_output =
        ub_layout.defined() && IsAscendFractalLayout(ub_layout.value());
    StridedLayout dst_layout =
        nz_output
            ? NormalizeTrailingMTE2DLayout(op.dst, dst_range, analyzer,
                                           "Ascend NZ L0C->UB destination")
            : NormalizeMTE2DLayout(op.dst, dst_range, analyzer,
                                   "Ascend L0C->UB destination");
    const Mode &src_inner = src_layout.modes[0];
    const Mode &src_row = src_layout.modes[1];
    const Mode &dst_inner = dst_layout.modes[0];
    const Mode &dst_row = dst_layout.modes[1];
    AscendFractalLayoutInfo info;
    AscendFractalRegionInfo compact_src_region;
    PrimExpr loop_src_stride = src_row.size;
    // The copied N extent may be a runtime tail, while adjacent destination
    // rows still follow the UB buffer's physical row pitch.  These coincide
    // for a full tile but differ for a sliced L0C->UB tail copy.  DUAL_N also
    // has a destination pitch different from the L0C source width.
    PrimExpr dst_row_stride = cast(DataType::Int(32), dst_row.stride);

    CheckCompactL0Region(op.src, src_range, analyzer,
                         "Ascend L0C->UB compact source");
    Optional<Layout> compact_src_layout =
        FindLayoutForBuffer(T.layout_map, op.src);
    ICHECK(compact_src_layout.defined() &&
           TryExtractAscendFractalLayout(compact_src_layout.value(), op.src,
                                         &info))
        << "L0C->UB copy expects a canonical Ascend L0C layout on source "
        << op.src->name;
    ICHECK(TryExtractAscendFractalRegion(compact_src_layout.value(), src_range,
                                         &compact_src_region))
        << "Failed to map L0C->UB source region through layout for buffer "
        << op.src->name;
    loop_src_stride = compact_src_region.outer1->extent * info.row_frac;
    if (op.l0_pitch.defined()) {
      PrimExpr compact_pitch = op.l0_pitch.value();
      With<arith::ConstraintContext> nonempty_copy(analyzer, has_data);
      TVM_FFI_CHECK(
          analyzer->CanProve(compact_src_region.outer1->extent <=
                             compact_pitch) &&
              analyzer->CanProve(compact_pitch <= info.outer1,
                                 arith::ProofStrength::kSymbolicBound),
          ValueError)
          << "Ascend L0C copy l0_pitch must cover the source region and fit "
             "capacity";
      loop_src_stride = compact_pitch * info.row_frac;
    }

    int dual_dst_ctl = op.dual_dst_ctl;
    PrimExpr copy_inner = src_inner.size;
    PrimExpr copy_rows = src_row.size;
    if (dual_dst_ctl == 0) {
      bool destination_exceeds_source =
          analyzer->CanProve(dst_inner.size > src_inner.size) ||
          analyzer->CanProve(dst_row.size > src_row.size);
      ICHECK(!destination_exceeds_source)
          << "Ascend L0C->UB destination region must fit inside the source "
             "tile unless dual-destination mode is enabled, got source "
          << src_row.size << "x" << src_inner.size << " and destination "
          << dst_row.size << "x" << dst_inner.size << ".";
      copy_inner = dst_inner.size;
      copy_rows = dst_row.size;
    }
    if (nz_output) {
      AscendFractalLayoutInfo dst_info;
      ICHECK(
          TryExtractAscendFractalLayout(ub_layout.value(), op.dst, &dst_info));
      TVM_FFI_CHECK(dst_info.c0_axis == LogicalAxis::kCol &&
                        dst_info.row16_axis == LogicalAxis::kRow &&
                        analyzer->CanProveEqual(dst_info.c0, 16),
                    ValueError)
          << "Ascend NZ L0C->UB requires 16-column NZ panels on "
          << op.dst->name << "; use make_ascend_l0c_layout.";
      if (!op.dst->strides.empty()) {
        PrimExpr stride = I(1);
        for (int i = static_cast<int>(op.dst->shape.size()) - 1; i >= 0; --i) {
          TVM_FFI_CHECK(analyzer->CanProveEqual(op.dst->shape[i], 1) ||
                            analyzer->CanProveEqual(op.dst->strides[i], stride),
                        ValueError)
              << "Ascend NZ L0C->UB requires dense logical strides; express "
                 "padding in the UB buffer shape instead of explicit strides.";
          stride = stride * op.dst->shape[i];
        }
      }
      With<arith::ConstraintContext> nonempty_copy(analyzer, has_data);
      TVM_FFI_CHECK(
          analyzer->CanProveEqual(FloorMod(dst_range.back()->min, I(16)), 0) &&
              analyzer->CanProveEqual(FloorMod(dst_inner.size, I(16)), 0) &&
              analyzer->CanProveEqual(FloorMod(copy_inner, I(16)), 0),
          ValueError)
          << "Ascend NZ L0C->UB requires a destination column origin and "
             "copy widths aligned to 16 elements; got "
          << dst_range.back() << " and source width " << copy_inner << ".";
      // NZ pitch advances between 16-column panels, in destination elements.
      // Use the allocation's physical shape, not this copy's row extent.
      Array<PrimExpr> physical_shape = ub_layout.value()->OutputShape();
      dst_row_stride = I(1);
      for (size_t i = physical_shape.size() - 3; i < physical_shape.size(); ++i)
        dst_row_stride = dst_row_stride * physical_shape[i];
    }
    PrimExpr dual_dst_ctl_val = I(dual_dst_ctl);
    PrimExpr unit_flag_ctl_val = cast(DataType::Int(32), op.unit_flag_ctl);
    PrimExpr sub_blockid_val = cast(DataType::Int(32), op.sub_blockid);
    call = Call(DataType::Void(), ascend_copy_matrix_cc_to_ub(),
                {dst_ptr,
                 src_ptr,
                 sid,
                 copy_inner,
                 copy_rows,
                 dst_row_stride,
                 loop_src_stride,
                 dual_dst_ctl_val,
                 sub_blockid_val,   // sub_blockid
                 zero,              // clip_relu_pre
                 unit_flag_ctl_val, // unit_flag_ctl
                 I(GetCCQuantPre(op.src->dtype, op.dst->dtype)), // quant_pre
                 zero,                                           // relu_pre
                 zero,                                           // split_en
                 I(nz_output ? 0 : 1),                           // NZ2ND_en
                 zero,                                           // quant_post
                 zero,                                           // relu_post
                 zero,   // clip_relu_post
                 zero,   // loop_enhance_en
                 zero,   // eltwise_op
                 zero,   // eltwise_antq_en
                 zero,   // loop_enhance_merge_en
                 zero,   // C0_pad_en
                 zero,   // wino_post_en
                 zero,   // broadcast_en
                 zero}); // NZ2DN_en
  } else if (dma_path == DMAPath::kL0CToL1) {
    TVM_FFI_CHECK(op.dual_dst_ctl == 0, ValueError)
        << "Ascend L0C->L1 copy does not support dual_dst_ctl != 0, got "
        << op.dual_dst_ctl << ".";
    TVM_FFI_CHECK(IsSupportedL0CToL1DTypePair(op.src->dtype, op.dst->dtype),
                  ValueError)
        << "Ascend L0C->L1 copy does not support dtype pair " << op.src->dtype
        << " -> " << op.dst->dtype << ".";
    StridedLayout src_layout = NormalizeTrailingMTE2DLayout(
        op.src, src_range, analyzer, "Ascend L0C->L1 source");
    Optional<Layout> l1_layout = FindLayoutForBuffer(T.layout_map, op.dst);
    bool nz_output =
        l1_layout.defined() && IsAscendFractalLayout(l1_layout.value());
    StridedLayout dst_layout =
        nz_output
            ? NormalizeTrailingMTE2DLayout(op.dst, dst_range, analyzer,
                                           "Ascend NZ L0C->L1 destination")
            : NormalizeMTE2DLayout(op.dst, dst_range, analyzer,
                                   "Ascend L0C->L1 destination");
    const Mode &src_inner = src_layout.modes[0];
    const Mode &src_row = src_layout.modes[1];
    const Mode &dst_inner = dst_layout.modes[0];
    const Mode &dst_row = dst_layout.modes[1];
    AscendFractalLayoutInfo info;
    AscendFractalRegionInfo compact_src_region;
    PrimExpr dst_row_stride = cast(DataType::Int(32), dst_row.stride);

    CheckCompactL0Region(op.src, src_range, analyzer,
                         "Ascend L0C->L1 compact source");
    Optional<Layout> compact_src_layout =
        FindLayoutForBuffer(T.layout_map, op.src);
    ICHECK(compact_src_layout.defined() &&
           TryExtractAscendFractalLayout(compact_src_layout.value(), op.src,
                                         &info))
        << "L0C->L1 copy expects a canonical Ascend L0C layout on source "
        << op.src->name;
    ICHECK(TryExtractAscendFractalRegion(compact_src_layout.value(), src_range,
                                         &compact_src_region))
        << "Failed to map L0C->L1 source region through layout for buffer "
        << op.src->name;
    PrimExpr loop_src_stride =
        compact_src_region.outer1->extent * info.row_frac;
    if (op.l0_pitch.defined()) {
      PrimExpr compact_pitch = op.l0_pitch.value();
      With<arith::ConstraintContext> nonempty_copy(analyzer, has_data);
      TVM_FFI_CHECK(
          analyzer->CanProve(compact_src_region.outer1->extent <=
                             compact_pitch) &&
              analyzer->CanProve(compact_pitch <= info.outer1,
                                 arith::ProofStrength::kSymbolicBound),
          ValueError)
          << "Ascend L0C copy l0_pitch must cover the source region and fit "
             "capacity";
      loop_src_stride = compact_pitch * info.row_frac;
    }

    {
      With<arith::ConstraintContext> nonempty_copy(analyzer, has_data);
      bool destination_fits_source =
          analyzer->CanProve(dst_inner.size <= src_inner.size,
                             arith::ProofStrength::kSymbolicBound) &&
          analyzer->CanProve(dst_row.size <= src_row.size,
                             arith::ProofStrength::kSymbolicBound);
      TVM_FFI_CHECK(destination_fits_source, ValueError)
          << "Ascend L0C->L1 destination region must be proven to fit inside "
             "the source tile, got source "
          << src_row.size << "x" << src_inner.size << " and destination "
          << dst_row.size << "x" << dst_inner.size << ".";
    }
    PrimExpr copy_inner = dst_inner.size;
    PrimExpr copy_rows = dst_row.size;

    constexpr int kFixpipeAlignmentBytes = 32;
    int dst_elem_bits = op.dst->dtype.bits() * op.dst->dtype.lanes();
    auto compute_dst_elem_offset = [&]() -> PrimExpr {
      Array<PrimExpr> origin;
      origin.reserve(dst_range.size());
      for (const Range &r : dst_range) {
        origin.push_back(r->min);
      }
      PrimExpr offset = op.dst->elem_offset;
      if (l1_layout.defined()) {
        Array<PrimExpr> phys_indices = l1_layout.value()->Forward(origin);
        Array<PrimExpr> phys_shape = l1_layout.value()->OutputShape();
        PrimExpr stride = make_const(offset.dtype(), 1);
        for (int i = static_cast<int>(phys_shape.size()) - 1; i >= 0; --i) {
          offset = offset + phys_indices[i] * stride;
          stride = stride * phys_shape[i];
        }
        return offset;
      }
      Array<PrimExpr> strides;
      if (!op.dst->strides.empty() &&
          op.dst->strides.size() == op.dst->shape.size()) {
        strides = op.dst->strides;
      } else {
        strides.resize(op.dst->shape.size());
        PrimExpr stride = make_const(offset.dtype(), 1);
        for (int i = static_cast<int>(op.dst->shape.size()) - 1; i >= 0; --i) {
          strides.Set(i, stride);
          stride = stride * op.dst->shape[i];
        }
      }
      for (size_t i = 0; i < origin.size(); ++i) {
        offset = offset + origin[i] * strides[i];
      }
      return offset;
    };

    bool split_en = false;
    if (nz_output) {
      AscendFractalLayoutInfo dst_info;
      ICHECK(
          TryExtractAscendFractalLayout(l1_layout.value(), op.dst, &dst_info));
      bool is_fp32_pair =
          op.src->dtype.is_float() && op.src->dtype.bits() == 32 &&
          op.dst->dtype.is_float() && op.dst->dtype.bits() == 32;
      bool c0_is_16 = analyzer->CanProveEqual(dst_info.c0, 16);
      bool c0_is_8 = is_fp32_pair && analyzer->CanProveEqual(dst_info.c0, 8);
      TVM_FFI_CHECK(dst_info.c0_axis == LogicalAxis::kCol &&
                        dst_info.row16_axis == LogicalAxis::kRow &&
                        (c0_is_16 || c0_is_8),
                    ValueError)
          << "Ascend NZ L0C->L1 requires 16-column NZ panels (or 8-column "
             "channel-split panels for float32 -> float32) on "
          << op.dst->name << ".";
      split_en = c0_is_8;
      if (!op.dst->strides.empty()) {
        PrimExpr stride = I(1);
        for (int i = static_cast<int>(op.dst->shape.size()) - 1; i >= 0; --i) {
          TVM_FFI_CHECK(analyzer->CanProveEqual(op.dst->shape[i], 1) ||
                            analyzer->CanProveEqual(op.dst->strides[i], stride),
                        ValueError)
              << "Ascend NZ L0C->L1 requires dense logical strides; express "
                 "padding in the L1 buffer shape instead of explicit strides.";
          stride = stride * op.dst->shape[i];
        }
      }
      With<arith::ConstraintContext> nonempty_copy(analyzer, has_data);
      TVM_FFI_CHECK(
          analyzer->CanProveEqual(FloorMod(dst_range.back()->min, I(16)), 0) &&
              analyzer->CanProveEqual(FloorMod(dst_inner.size, I(16)), 0) &&
              analyzer->CanProveEqual(FloorMod(copy_inner, I(16)), 0),
          ValueError)
          << "Ascend NZ L0C->L1 requires a destination column origin and "
             "copy widths aligned to 16 elements; got "
          << dst_range.back() << " and source width " << copy_inner << ".";
      // NZ pitch advances between panels, in destination elements.
      // Use the allocation's physical shape, not this copy's row extent.
      Array<PrimExpr> physical_shape = l1_layout.value()->OutputShape();
      dst_row_stride = I(1);
      for (size_t i = physical_shape.size() - 3; i < physical_shape.size(); ++i)
        dst_row_stride = dst_row_stride * physical_shape[i];
    } else {
      PrimExpr copy_width_bytes =
          AscendMTEBytesFromElements(copy_inner, dst_elem_bits);
      PrimExpr row_stride_bytes =
          AscendMTEBytesFromElements(dst_row.stride, dst_elem_bits);
      With<arith::ConstraintContext> nonempty_copy(analyzer, has_data);
      TVM_FFI_CHECK(
          analyzer->CanProveEqual(
              FloorMod(copy_width_bytes, make_const(copy_width_bytes.dtype(),
                                                    kFixpipeAlignmentBytes)),
              0) &&
              analyzer->CanProveEqual(
                  FloorMod(row_stride_bytes,
                           make_const(row_stride_bytes.dtype(),
                                      kFixpipeAlignmentBytes)),
                  0),
          ValueError)
          << "Ascend ND L0C->L1 requires 32-byte aligned destination width "
             "and row stride on "
          << op.dst->name << "; got width " << copy_width_bytes
          << " bytes and row stride " << row_stride_bytes << " bytes.";
    }
    {
      PrimExpr dst_offset_bytes =
          AscendMTEBytesFromElements(compute_dst_elem_offset(), dst_elem_bits);
      With<arith::ConstraintContext> nonempty_copy(analyzer, has_data);
      TVM_FFI_CHECK(
          analyzer->CanProveEqual(
              FloorMod(dst_offset_bytes, make_const(dst_offset_bytes.dtype(),
                                                    kFixpipeAlignmentBytes)),
              0),
          ValueError)
          << "Ascend L0C->L1 requires a 32-byte aligned destination address on "
          << op.dst->name << "; got byte offset " << dst_offset_bytes << ".";
    }
    PrimExpr unit_flag_ctl_val = cast(DataType::Int(32), op.unit_flag_ctl);
    call = Call(DataType::Void(), ascend_copy_matrix_cc_to_cbuf(),
                {dst_ptr, src_ptr, copy_inner, copy_rows, dst_row_stride,
                 loop_src_stride, unit_flag_ctl_val,
                 I(GetCCQuantPre(op.src->dtype, op.dst->dtype)), // quant_pre
                 zero,                                           // relu_pre
                 I(split_en ? 1 : 0),                            // split_en
                 I(nz_output ? 0 : 1),                           // NZ2ND_en
                 zero,                                           // NZ2DN_en
                 zero}); // clip_relu_pre
  } else if (dma_path == DMAPath::kUBToL1) {
    ICHECK(!op.nd2nz)
        << "Ascend nd2nz UB->L1 copy must be emitted directly from the Python "
           "frontend (tilelang/language/copy_op.py); it should never reach "
           "tl.tileop.copy lowering. This indicates the Python bypass was not "
           "taken; check the call site.";
    ICHECK_EQ(op.src->dtype.bits(), op.dst->dtype.bits())
        << "Ascend raw UB->L1 copy cannot convert element widths, got source "
        << op.src->dtype << " and destination " << op.dst->dtype << ".";
    StridedLayout src_layout =
        StridedLayout::FromBufferRange(op.src, src_range, elem_bits)
            .Coalesce(analyzer);
    StridedLayout dst_layout =
        StridedLayout::FromBufferRange(op.dst, dst_range, op.dst->dtype.bits())
            .Coalesce(analyzer);
    ICHECK_EQ(src_layout.modes.size(), 1U)
        << "Ascend raw UB->L1 copy requires a contiguous source region; got "
        << src_layout.modes.size() << " modes after coalescing for buffer "
        << op.src->name << " shape " << op.src->shape << " ranges " << src_range
        << ". Strided UB->L1 copies are not yet supported.";
    ICHECK_EQ(dst_layout.modes.size(), 1U)
        << "Ascend raw UB->L1 copy requires a contiguous destination region; "
        << "got " << dst_layout.modes.size()
        << " modes after coalescing for buffer " << op.dst->name << " shape "
        << op.dst->shape << " ranges " << dst_range
        << ". Strided UB->L1 copies are not yet supported.";
    bool element_count_mismatch = analyzer->CanProve(src_layout.modes[0].size !=
                                                     dst_layout.modes[0].size);
    ICHECK(!element_count_mismatch)
        << "Ascend raw UB->L1 copy requires source and destination regions "
           "with the same element count, got source "
        << src_layout.modes[0].size << " and destination "
        << dst_layout.modes[0].size << ".";
    PrimExpr raw_total_bytes =
        AscendMTEBytesFromElements(src_layout.modes[0].size, elem_bits);
    TVM_FFI_CHECK(
        analyzer->CanProveEqual(FloorMod(raw_total_bytes, I(32)), I(0)),
        ValueError)
        << "Ascend raw UB->L1 copy requires a payload that is a multiple of "
           "32 bytes, but got "
        << raw_total_bytes << " bytes from source buffer " << op.src->name
        << " ranges " << src_range << ".";
    PrimExpr n_burst_val = raw_total_bytes / I(32);
    call = Call(DataType::Void(), ascend_copy_ubuf_to_cbuf(),
                {dst_ptr, src_ptr, zero, n_burst_val, I(1), zero, zero});
  } else if (dma_path == DMAPath::kL0CToGM) {
    StridedLayout src_layout = NormalizeTrailingMTE2DLayout(
        op.src, src_range, analyzer, "Ascend L0C->GM source");
    StridedLayout dst_layout = NormalizeMTE2DLayout(
        op.dst, dst_range, analyzer, "Ascend L0C->GM destination");
    const Mode &src_inner = src_layout.modes[0];
    const Mode &src_row = src_layout.modes[1];
    const Mode &dst_inner = dst_layout.modes[0];
    const Mode &dst_row = dst_layout.modes[1];
    AscendFractalLayoutInfo info;
    AscendFractalRegionInfo compact_src_region;
    PrimExpr loop_src_stride = src_row.size;

    CheckCompactL0Region(op.src, src_range, analyzer,
                         "Ascend L0C->GM compact source");
    Optional<Layout> compact_src_layout =
        FindLayoutForBuffer(T.layout_map, op.src);
    ICHECK(compact_src_layout.defined() &&
           TryExtractAscendFractalLayout(compact_src_layout.value(), op.src,
                                         &info))
        << "L0C->GM copy expects a canonical Ascend L0C layout on source "
        << op.src->name;
    ICHECK(TryExtractAscendFractalRegion(compact_src_layout.value(), src_range,
                                         &compact_src_region))
        << "Failed to map L0C->GM source region through layout for buffer "
        << op.src->name;
    loop_src_stride = compact_src_region.outer1->extent * info.row_frac;
    if (op.l0_pitch.defined()) {
      PrimExpr compact_pitch = op.l0_pitch.value();
      With<arith::ConstraintContext> nonempty_copy(analyzer, has_data);
      TVM_FFI_CHECK(
          analyzer->CanProve(compact_src_region.outer1->extent <=
                             compact_pitch) &&
              analyzer->CanProve(compact_pitch <= info.outer1,
                                 arith::ProofStrength::kSymbolicBound),
          ValueError)
          << "Ascend L0C copy l0_pitch must cover the source region and fit "
             "capacity";
      loop_src_stride = compact_pitch * info.row_frac;
    }
    // L0C->GM needs the physical distance between adjacent destination rows,
    // not the logical last dimension.  They are equal for compact tensors but
    // differ for padded/runtime StridedTensor outputs.
    bool destination_exceeds_source =
        analyzer->CanProve(dst_inner.size > src_inner.size) ||
        analyzer->CanProve(dst_row.size > src_row.size);
    ICHECK(!destination_exceeds_source)
        << "Ascend L0C->GM destination region must fit inside the source tile, "
           "got source "
        << src_row.size << "x" << src_inner.size << " and destination "
        << dst_row.size << "x" << dst_inner.size << ".";
    PrimExpr dst_row_stride = cast(DataType::Int(32), dst_row.stride);
    PrimExpr unit_flag_ctl_val = cast(DataType::Int(32), op.unit_flag_ctl);
    call =
        Call(DataType::Void(), ascend_copy_matrix_cc_to_gm(),
             {dst_ptr,
              src_ptr,
              sid,
              dst_inner.size,
              dst_row.size,
              dst_row_stride,
              loop_src_stride,
              I(op.L2CacheCtrlOr(0)), // [7] l2_cache_ctl
              zero,                   // [8] clip_relu_pre
              unit_flag_ctl_val,      // [9] unit_flag_ctl
              I(GetCCQuantPre(op.src->dtype, op.dst->dtype)), // [10] quant_pre
              zero,                                           // [11] relu_pre
              zero,                                           // [12] split_en
              I(1),                                           // [13] NZ2ND_en
              zero,                                           // [14] quant_post
              zero,                                           // [15] relu_post
              zero,   // [16] clip_relu_post
              zero,   // [17] loop_enhance_en
              zero,   // [18] eltwise_op
              zero,   // [19] eltwise_antq_en
              zero,   // [20] loop_enhance_merge_en
              zero,   // [21] C0_pad_en
              zero,   // [22] wino_post_en
              zero,   // [23] broadcast_en
              zero}); // [24] NZ2DN_en
  } else {
    LOG(FATAL) << "Unknown Ascend DMA path";
  }

  Stmt copy_stmt = Evaluate(call);
  if (!is_one(has_data) && !analyzer->CanProve(has_data)) {
    copy_stmt = IfThenElse(has_data, copy_stmt);
  }
  return copy_stmt;
}

// SF has separate storage but derives its address from the bound L0 tile.
// All leading axes are ordinary tile selectors, including materialized rings.
Stmt LowerMxSfLoad(const AscendCopyNode &op, const LowerArgs &T,
                   arith::Analyzer *analyzer, bool is_l0a) {
  auto I = [](int64_t v) { return make_const(DataType::Int(32), v); };
  const Buffer &sf_buf = op.src;
  const Buffer &handle = op.dst;

  PrimExpr has_data =
      MakeCopyHasDataPredicate(op.src_range, op.dst_range, analyzer);
  if (is_zero(has_data)) {
    return Evaluate(0);
  }

  // Validate the same full-group source contract used by normalization.
  // Keep symbolic operands here; the final DMA guard excludes empty tiles.
  GetL1ToL0SFSourceRegion(op, T.layout_map, analyzer);
  Array<Range> src_range = NormalizeEmptyUnitAxesForMTE(op.src_range, analyzer);
  Array<Range> dst_range = NormalizeEmptyUnitAxesForMTE(op.dst_range, analyzer);
  ICHECK_EQ(sf_buf->dtype.bits(), handle->dtype.bits())
      << "L0 SF copy requires matching source and destination scale widths";
  ICHECK_EQ(sf_buf->dtype.lanes(), 1);
  ICHECK_EQ(handle->dtype.lanes(), 1);
  ICHECK_EQ(op.transpose, 0) << "L0 SF copy does not support transpose";
  size_t ndim = dst_range.size();
  ICHECK_GE(ndim, 2) << "Ascend MX scale-factor copy destination " << handle
                     << " must keep a trailing 2-D SF handle shape.";
  CheckCompactL0Region(handle, dst_range, analyzer,
                       "Ascend MX scale-factor copy");

  ICHECK(op.mx_sf_data.defined())
      << "L0 SF copy destination " << handle->name
      << " has no allocation binding; use alloc_l0a_sf/alloc_l0b_sf";
  const Buffer &data_buf = op.mx_sf_data.value();
  ICHECK_EQ(data_buf->shape.size(), ndim)
      << "L0 SF and bound data allocation must preserve the same leading axes";
  AscendFractalLayoutInfo data_info;
  Optional<Layout> data_layout = FindLayoutForBuffer(T.layout_map, data_buf);
  ICHECK(
      data_layout.defined() &&
      TryExtractAscendFractalLayout(data_layout.value(), data_buf, &data_info))
      << "L0 SF's bound data buffer requires a fractal layout";
  Array<Range> data_ranges;
  for (size_t i = 0; i + 2 < ndim; ++i) {
    ICHECK(analyzer->CanProve(dst_range[i]->extent <= 1))
        << "L0 SF copy must select one tile on each leading axis";
    data_ranges.push_back(dst_range[i]);
  }
  PrimExpr mn = dst_range[ndim - 2]->extent;
  PrimExpr k = dst_range[ndim - 1]->extent * I(4 * handle->dtype.bits());
  data_ranges.push_back(Range::FromMinExtent(
      I(0), data_info.c0_axis == LogicalAxis::kCol ? mn : k));
  data_ranges.push_back(Range::FromMinExtent(
      I(0), data_info.c0_axis == LogicalAxis::kCol ? k : mn));
  PrimExpr dst_ptr =
      MakeAscendLeadingDimAccessPtr(BufferRegion(data_buf, data_ranges), 2);

  NormalizeTrailingMTE2DLayout(sf_buf, src_range, analyzer,
                               "Ascend MX scale-factor source");
  PrimExpr sf_ptr =
      MakeAscendLeadingDimAccessPtr(BufferRegion(sf_buf, src_range), 1);

  AscendFractalLayoutInfo sf_info;
  Optional<Layout> sf_layout = FindLayoutForBuffer(T.layout_map, sf_buf);
  bool have_sf_layout =
      sf_layout.defined() &&
      TryExtractAscendFractalLayout(sf_layout.value(), sf_buf, &sf_info) &&
      sf_info.kind == AscendFractalKind::kSF;

  ICHECK(have_sf_layout)
      << "L0 SF copy requires the canonical SF_K layout on its L1 source";
  AscendFractalRegionInfo sf_region;
  ICHECK(
      TryExtractAscendFractalRegion(sf_layout.value(), src_range, &sf_region))
      << "Failed to map MX scale-factor source region for " << sf_buf->name;
  // Source pitch belongs to the L1 allocation; destination pitch belongs to
  // this compact tile. SF_K packs pairs of E8M0 bytes on its C0 axis.
  PrimExpr sf_m_start = sf_region.outer0->min;
  PrimExpr sf_k_start = sf_region.outer1->min;
  PrimExpr sf_m_step = sf_region.outer0->extent;
  PrimExpr sf_k_step = sf_region.outer1->extent;
  PrimExpr sf_src_stride = sf_info.outer1;
  PrimExpr sf_dst_stride =
      FloorDiv(dst_range[ndim - 1]->extent + sf_info.c0 - 1, sf_info.c0);
  {
    With<arith::ConstraintContext> nonempty_copy(analyzer, has_data);
    size_t src_ndim = src_range.size();
    ICHECK(analyzer->CanProveEqual(
               FloorMod(src_range[src_ndim - 2]->min, I(16)), 0) &&
           analyzer->CanProveEqual(
               FloorMod(src_range[src_ndim - 1]->min, sf_info.c0), 0))
        << "L0 SF source origin must align to 16 MN rows and a scale pair";
    ICHECK(analyzer->CanProveEqual(sf_m_step, FloorDiv(mn + 15, 16)) &&
           analyzer->CanProveEqual(sf_k_step, sf_dst_stride))
        << "L0 SF source and compact destination region must cover the same "
           "physical scale groups";
    for (size_t i = ndim - 2; i < ndim; ++i) {
      ICHECK(analyzer->CanProve(data_ranges[i]->extent <= data_buf->shape[i]))
          << "L0 SF copy must fit its bound data allocation " << data_buf->name;
    }
  }

  Stmt stmt = Evaluate(Call(DataType::Void(),
                            is_l0a ? ascend_load_ca_sf() : ascend_load_cb_sf(),
                            {dst_ptr, sf_ptr, sf_m_start, sf_k_start, sf_m_step,
                             sf_k_step, sf_src_stride, sf_dst_stride}));
  if (!is_one(has_data) && !analyzer->CanProve(has_data)) {
    stmt = IfThenElse(has_data, stmt);
  }
  return stmt;
}

Stmt LowerAscendNormalCopy(const CopyNode &op, const LowerArgs &T,
                           arith::Analyzer *analyzer) {
  if (!IsInsideSimtVF(T)) {
    return LowerNormalCopy(op, T, analyzer);
  }

  auto simt_loop = op.MakeSIMTLoop(analyzer);
  auto fused_loop = Downcast<For>(ParallelLoopFuser::Fuse(simt_loop));
  auto par_op = ParallelOp(fused_loop);

  std::vector<InferLevel> levels = {InferLevel::kCommon, InferLevel::kStrict,
                                    InferLevel::kFree};
  for (auto level : levels) {
    par_op->InferLayout({T.target, T.thread_bounds, T.layout_map, analyzer,
                         T.buffer_remap, T.bind_var_to_expr},
                        level);
  }

  auto loop_layout = par_op->GetLoopLayout();
  return LowerParallelLoop(
      par_op->GetRoot(), loop_layout, T.thread_index, analyzer, T.layout_map,
      par_op->GetPredicate(T.thread_index),
      /*parallel_loop=*/true, par_op->LoopLayoutRequiresPaddingGuard());
}

} // namespace

// Implementation of the AscendCopyNode behavior. Shared between the virtual
// methods (typed nodes parsed from tl.tileop.ascend_copy) and the CopyImpl
// bridge below (base nodes parsed from plain tl.tileop.copy).
struct AscendCopyImpl {
  static LayoutMap InferLayout(const AscendCopyNode &op,
                               const LayoutInferArgs &T, InferLevel level) {
    if (IsDMACopy(op)) {
      Map<Buffer, Layout> result_map;
      PrimExpr thread_extent = T.thread_bounds->extent;
      for (const auto &range : op.src_range) {
        CollectFragmentLayouts(range->min, T.bind_var_to_expr, T.layout_map,
                               thread_extent, T.thread_bounds, result_map);
        CollectFragmentLayouts(range->extent, T.bind_var_to_expr, T.layout_map,
                               thread_extent, T.thread_bounds, result_map);
      }
      for (const auto &range : op.dst_range) {
        CollectFragmentLayouts(range->min, T.bind_var_to_expr, T.layout_map,
                               thread_extent, T.thread_bounds, result_map);
        CollectFragmentLayouts(range->extent, T.bind_var_to_expr, T.layout_map,
                               thread_extent, T.thread_bounds, result_map);
      }

      if (IsL0SFBuffer(op.dst)) {
        // The L1 source carries the SF_K fractal layout. The SF handle
        // destination never gets a layout: its addressing is fixed by the
        // ISA to the bound data tile's address.
        result_map.Set(op.src, MakeAscendSFLayout(op.src));
        return result_map;
      }

      DMAPath dma_path = GetDMAPath(op.src, op.dst);
      if (dma_path == DMAPath::kGMToL1 && level == InferLevel::kFree &&
          !FindLayoutForBuffer(T.layout_map, op.dst).defined()) {
        // A standalone GM->L1 copy has no downstream L0/GEMM consumer to
        // anchor its layout. Preserve the canonical legacy K-col NZ layout as
        // a free-mode fallback.
        result_map.Set(op.dst, MakeAscendMajorKLayout(op.dst));
      } else if (dma_path == DMAPath::kL1ToL0A ||
                 dma_path == DMAPath::kL1ToL0B) {
        Optional<Layout> existing_src_layout =
            FindLayoutForBuffer(T.layout_map, op.src);
        if (!existing_src_layout.defined() && level == InferLevel::kFree) {
          // Give this endpoint's operation requirements priority over the
          // standalone-copy default.
          existing_src_layout = MakeAscendMajorKLayout(op.src);
          result_map.Set(op.src, existing_src_layout.value());
        }
        if (existing_src_layout.defined()) {
          AscendFractalLayoutInfo src_info;
          ICHECK(TryExtractAscendFractalLayout(existing_src_layout.value(),
                                               op.src, &src_info))
              << "Ascend L1->L0 copy expects a fractal layout on source L1 "
              << op.src->name;
        }

        Optional<Layout> dst_layout = FindLayoutForBuffer(T.layout_map, op.dst);
        if (!dst_layout.defined() && level == InferLevel::kFree) {
          // A standalone L1->L0 copy has no GEMM consumer to anchor the L0
          // major. Preserve the legacy default by assigning MajorK only after
          // stricter inference levels have had a chance to contribute it.
          result_map.Set(op.dst, MakeAscendMajorKLayout(op.dst));
        }
      }

      // Layout constraints for Ascend Cube-side data buffers are attached at
      // explicit annotation or consuming-operation sites (e.g. alloc_l1(...,
      // major=...) and GemmMAD). Copy inference does not overwrite them; it
      // only supplies free-mode MajorK defaults for standalone copy endpoints,
      // fragment layouts discovered in index expressions, and SF_K layouts
      // for the sources of standalone MX scale-factor loads.
      return result_map;
    }

    return op.InferSIMTLayout(T, level);
  }

  static Stmt Lower(const AscendCopyNode &op, const LowerArgs &T,
                    arith::Analyzer *analyzer) {
    ICHECK(!IsL0SFBuffer(op.src))
        << "L0 SF handles can only be read by gemm_blockscaled";
    if (IsL0SFBuffer(op.dst)) {
      DMAPath dma_path = GetDMAPath(op.src, op.dst);
      ICHECK(dma_path == DMAPath::kL1ToL0ASF || dma_path == DMAPath::kL1ToL0BSF)
          << "Ascend MX scale-factor copy expects an L1 source and an "
             "L0A/L0B SF handle destination, got "
          << op.src.scope() << " -> " << op.dst.scope();
      return LowerMxSfLoad(op, T, analyzer, dma_path == DMAPath::kL1ToL0ASF);
    }
    if (!IsInsideSimtVF(T) && !IsLocalBuffer(op.src) &&
        !IsLocalBuffer(op.dst)) {
      DMAPath dma_path = GetDMAPath(op.src, op.dst);
      if (dma_path != DMAPath::kNone) {
        return LowerDMACopy(op, T, analyzer, dma_path);
      }
    }

    return LowerAscendNormalCopy(op, T, analyzer);
  }
};

} // namespace ascend

namespace {

// Decode the Ascend copy hint annotations into the typed AscendCopyNode
// fields. The annotations map on the Call stays the durable encoding; both
// AscendCopy constructors funnel through here so the two parse paths cannot
// diverge.
void DecodeAscendCopyAnnotations(AscendCopyNode *node) {
  auto int_or = [node](const char *key, int default_value) {
    if (auto val = node->annotations.Get(key)) {
      if (const auto *int_val = val->as<IntImmNode>()) {
        return static_cast<int>(int_val->value);
      }
    }
    return default_value;
  };
  node->nd2nz = int_or("nd2nz", 0);
  node->dual_dst_ctl = int_or("dual_dst_ctl", 0);
  node->transpose = int_or("transpose", 0);
  node->data_select = int_or("data_select", 0);
  node->mx_sf_data = std::nullopt;
  node->l2_cache_ctrl = std::nullopt;
  if (auto val = node->annotations.Get("l2_cache_ctrl")) {
    if (const auto *int_val = val->as<IntImmNode>()) {
      node->l2_cache_ctrl = Integer(int_val->value);
    }
  }
  node->unit_flag_ctl = IntImm(DataType::Int(32), 0);
  if (auto val = node->annotations.Get("unit_flag_ctrl")) {
    node->unit_flag_ctl = Downcast<PrimExpr>(val.value());
  }
  node->sub_blockid = IntImm(DataType::Int(32), 0);
  if (auto val = node->annotations.Get("sub_blockid")) {
    node->sub_blockid = Downcast<PrimExpr>(val.value());
  }
  node->l0_pitch = std::nullopt;
  if (auto val = node->annotations.Get("l0_pitch")) {
    node->l0_pitch = Downcast<PrimExpr>(val.value());
    TVM_FFI_CHECK(node->l0_pitch.value().dtype().is_scalar() &&
                      (node->l0_pitch.value().dtype().is_int() ||
                       node->l0_pitch.value().dtype().is_uint()),
                  ValueError)
        << "Ascend copy l0_pitch must be a scalar integer";
    auto path = ascend::GetDMAPath(node->src, node->dst);
    TVM_FFI_CHECK(path == ascend::DMAPath::kL1ToL0A ||
                      path == ascend::DMAPath::kL1ToL0B ||
                      path == ascend::DMAPath::kL0CToUB ||
                      path == ascend::DMAPath::kL0CToL1 ||
                      path == ascend::DMAPath::kL0CToGM,
                  ValueError)
        << "Ascend copy l0_pitch is supported only for L1->L0A/L0B and "
           "L0C->UB/L1/GM";
  }
  node->pad_value = std::nullopt;
  if (auto val = node->annotations.Get("pad_value")) {
    node->pad_value = Downcast<PrimExpr>(val.value());
  }
}

// Mirrors ApplyCopyBlockAnnotations in src/op/copy.cc: resolve the annotated
// source OOB fallback value from the enclosing block.
TileOperator
ApplyAscendCopyBlockAnnotations(TileOperator tile_op,
                                BlockAnnotations block_annotations) {
  AscendCopy copy = Downcast<AscendCopy>(tile_op);

  // Safe because this handler is invoked immediately after TLOpBuilder creates
  // a fresh AscendCopyNode, before the node escapes ParseOperator.
  auto *node = const_cast<AscendCopyNode *>(copy.get());
  ICHECK(node != nullptr);

  node->src_oob_safe_value = PrimExpr();
  auto safe_value_map_obj = block_annotations.Get(attr::kSafeValueMap);
  if (!safe_value_map_obj) {
    return copy;
  }

  auto safe_value_map =
      Downcast<Map<Var, PrimExpr>>(safe_value_map_obj.value());
  auto it = safe_value_map.find(node->src->data);
  if (it != safe_value_map.end()) {
    node->src_oob_safe_value = (*it).second;
  }
  return copy;
}

bool MatchAscendCopyTarget(Target target) { return TargetIsAscend(target); }

// Plain tl.tileop.copy calls (e.g. copies synthesized by shared passes such
// as ReducerPlanAndMaterialize) parse into the base CopyNode and reach the
// target-dispatched CopyImpl registry; upgrade them so both spellings
// converge on the AscendCopyImpl implementation.
LayoutMap BridgeAscendCopyInferLayout(const CopyNode &op,
                                      const LayoutInferArgs &layout_args,
                                      InferLevel level) {
  if (op.IsInstance<AscendCopyNode>()) {
    return ascend::AscendCopyImpl::InferLayout(
        static_cast<const AscendCopyNode &>(op), layout_args, level);
  }
  AscendCopy upgraded(op);
  return ascend::AscendCopyImpl::InferLayout(*upgraded.get(), layout_args,
                                             level);
}

Stmt BridgeAscendCopyLower(const CopyNode &op, const LowerArgs &lower_args,
                           arith::Analyzer *analyzer) {
  if (op.IsInstance<AscendCopyNode>()) {
    return ascend::AscendCopyImpl::Lower(
        static_cast<const AscendCopyNode &>(op), lower_args, analyzer);
  }
  AscendCopy upgraded(op);
  return ascend::AscendCopyImpl::Lower(*upgraded.get(), lower_args, analyzer);
}

bool RegisterAscendCopy() {
  RegisterCopyImpl(CopyImpl{
      "ascend.Copy",
      MatchAscendCopyTarget,
      200,
      BridgeAscendCopyInferLayout,
      BridgeAscendCopyLower,
  });
  return true;
}

const bool ascend_copy_registered = RegisterAscendCopy();

} // namespace

// Constructs an AscendCopy operator node from tl.tileop.ascend_copy call
// arguments and annotations.
// args[0]: source region, args[1]: destination region.
AscendCopy::AscendCopy(Array<PrimExpr> args,
                       Map<String, ObjectRef> annotations) {
  ObjectPtr<AscendCopyNode> node = make_object<AscendCopyNode>();
  auto src_access = NormalizeToAccessRegion(args[0], kAccessRead);
  auto dst_access = NormalizeToAccessRegion(args[1], kAccessWrite);
  node->src = src_access.region->buffer;
  node->dst = dst_access.region->buffer;
  node->src_range = src_access.region->region;
  node->dst_range = dst_access.region->region;
  node->SetAccessRegions({src_access, dst_access});
  node->annotations = annotations;
  if (auto dst_block = node->annotations.Get("dst_block")) {
    if (auto int_imm = dst_block->as<IntImmNode>()) {
      if (int_imm->value != -1) {
        node->dst_block = Integer(int_imm->value);
      }
    } else {
      node->dst_block = Downcast<PrimExpr>(dst_block.value());
    }
  }
  DecodeAscendCopyAnnotations(node.get());
  data_ = std::move(node);
}

// Upgrades a base copy parsed from a plain tl.tileop.copy call. The base
// state (regions, access regions, block-annotation results) transfers as-is.
// MX scale-factor loads also arrive base-spelled (the dialect needs no
// special emission for them); their dedicated destination scope classifies
// them, and AscendLowerTileOp resolves the allocation binding before lowering.
AscendCopy::AscendCopy(const CopyNode &base) {
  ObjectPtr<AscendCopyNode> node = make_object<AscendCopyNode>(base);
  DecodeAscendCopyAnnotations(node.get());
  data_ = std::move(node);
}

// Creates a shallow clone of this AscendCopyNode.
TileOperator AscendCopyNode::Clone() const {
  auto op = make_object<AscendCopyNode>(*this);
  if (par_op_.defined()) {
    op->par_op_ = Downcast<ParallelOp>(par_op_->Clone());
  }
  return AscendCopy(op);
}

LayoutMap AscendCopyNode::InferLayout(const LayoutInferArgs &layout_args,
                                      InferLevel level) const {
  return ascend::AscendCopyImpl::InferLayout(*this, layout_args, level);
}

Stmt AscendCopyNode::Lower(const LowerArgs &lower_args,
                           arith::Analyzer *analyzer) const {
  return ascend::AscendCopyImpl::Lower(*this, lower_args, analyzer);
}

L0SFBindings CollectL0SFBindings(const Stmt &body) {
  L0SFBindings bindings, data_to_sf;
  PostOrderVisit(body, [&](const ObjectRef &obj) {
    const auto *block = obj.as<SBlockNode>();
    if (!block)
      return;
    if (auto annotation = block->annotations.Get(kL0SFBindings)) {
      for (const auto &[sf, data] : annotation.value().cast<L0SFBindings>()) {
        if (auto existing = bindings.Get(sf)) {
          ICHECK(existing.value().same_as(data))
              << "Conflicting allocation bindings for L0 SF " << sf->name_hint;
        }
        ICHECK(!sf.same_as(data))
            << "L0 SF and data must have distinct storage";
        if (auto existing = data_to_sf.Get(data)) {
          ICHECK(existing.value().same_as(sf))
              << "L0 data " << data->name_hint
              << " has multiple SF handles; reuse the handle returned by "
                 "alloc_l0a_sf/alloc_l0b_sf";
        }
        bindings.Set(sf, data);
        data_to_sf.Set(data, sf);
      }
    }
  });
  return bindings;
}

bool IsAscendCopyCall(const CallNode *call) {
  if (call == nullptr) {
    return false;
  }
  return call->op.same_as(AscendCopy::Get()) || call->op.same_as(Copy::Get());
}

// Register the Ascend dialect copy operation. Same contract as
// tl.tileop.copy; the Ascend lowering hints ride in annotations and are
// decoded into typed AscendCopyNode fields at parse time.
// - Marked as opaque since it has side effects (memory writes)
TIR_REGISTER_TL_TILE_OP(AscendCopy, ascend_copy)
    .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                            ApplyAscendCopyBlockAnnotations)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_FFI_STATIC_INIT_BLOCK() { AscendCopyNode::RegisterReflection(); }

} // namespace tl
} // namespace tvm
