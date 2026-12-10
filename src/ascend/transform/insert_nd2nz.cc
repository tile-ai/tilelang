/*!
 * \file ascend/transform/insert_nd2nz.cc
 * \brief Rewrite layout-driven Ascend ND-to-NZ copies before AutoSchedule.
 */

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
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ascend/layout/ascend_layouts.h"
#include "ascend/op/builtin.h"
#include "ascend/op/nd2nz.h"
#include "ascend/op/oob_padding.h"
#include "ascend/op/utils.h"
#include "op/copy.h"
#include "op/operator.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/tirx_compat.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tirx::transform;

namespace {

std::string Nd2NzDTypeName(const PrimType &dtype) {
  if (dtype.MatchesCode(DLDataTypeCode::kDLBfloat) && dtype.bits() == 16)
    return "bfloat16_t";
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat) && dtype.bits() == 16)
    return "half";
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat) && dtype.bits() == 32)
    return "float";
  TVM_FFI_THROW(ValueError)
      << "Unsupported nd2nz dtype: " << dtype
      << ". The UB scatter supports only float16/bfloat16/float32; add a "
         "template specialization in src/tl_templates/ascend/nd2nz_copy.h "
         "to extend it.";
  return "";
}

int64_t RequireStaticInt(const PrimExpr &expr, const std::string &what) {
  auto value = AsConstInt(expr);
  if (!value.has_value()) {
    TVM_FFI_THROW(ValueError) << what << " must be static, got " << expr;
  }
  return *value;
}

ffi::Array<PrimExpr> RegionExtents(const ffi::Array<Range> &ranges) {
  ffi::Array<PrimExpr> extents;
  extents.reserve(ranges.size());
  for (const Range &range : ranges)
    extents.push_back(range->extent);
  return extents;
}

PrimExpr ExtentProduct(const ffi::Array<PrimExpr> &extents) {
  PrimType ty = extents.empty() ? PrimType::Int(32) : extents[0].ty();
  PrimExpr result = MakeConst(ty, 1);
  for (const PrimExpr &extent : extents) {
    result = result * (extent.ty() == ty ? extent : prim::cast(extent, ty));
  }
  return result;
}

Expr MakeTLAccessPtr(const TensorVar &buffer, const ffi::Array<Range> &ranges,
                     const ffi::Array<PrimExpr> &pointer_extents,
                     int rw_mask) {
  ICHECK_EQ(ranges.size(), buffer.shape().size());
  ICHECK_EQ(pointer_extents.size(), ranges.size());
  ffi::Array<PrimExpr> mins;
  mins.reserve(ranges.size());
  for (const Range &range : ranges)
    mins.push_back(range->begin);
  return Call(buffer.ty()->DataPtrType(), tl::access_ptr(),
              {TensorLoad(buffer, mins), ExtentProduct(pointer_extents),
               IntImm(PrimType::Int(32), rw_mask)});
}

Expr MakeTLAccessPtr(const TensorVar &buffer, const ffi::Array<Range> &ranges,
                     int rw_mask) {
  return MakeTLAccessPtr(buffer, ranges, RegionExtents(ranges), rw_mask);
}

bool IsCanonicalNZLayout(const Layout &layout, const TensorVar &buffer) {
  if (!layout.defined() || !buffer.defined() || buffer.shape().size() < 2)
    return false;
  int bits = buffer.dtype().bits();
  if (bits <= 0 || 256 % bits != 0)
    return false;
  if (!IsAscendFractalLayout(layout))
    return false;
  AscendFractalLayoutInfo info;
  return TryExtractAscendFractalLayout(layout, buffer, &info) &&
         info.kind == AscendFractalKind::kMajorK;
}

Stmt MakeAllocTensorStmt(const TensorVar &tv) {
  return Bind(tv, Call(tv.ty(), tirx::alloc_tensor_op(), {}, std::nullopt,
                       {tv.ty()}, tv->loc),
              tv->loc);
}

class Nd2NzInserter : public StmtExprMutatorWithConstraintContext {
public:
  using Parent = StmtExprMutatorWithConstraintContext;
  using Parent::Mutate;
  using Parent::Mutate_;

  static tirx::Function Rewrite(tirx::Function func) {
    auto inserter = ffi::make_object<Nd2NzInserter>();
    inserter->GetSyncedAnalyzer()->z3_prover.SetRLimit(50000);
    inserter->AddParamConstraints(func);
    inserter->pending_allocs_.emplace_back();
    auto res = inserter->Mutate(func->body, ffi::InplaceMode::kDisallow);
    std::vector<TensorVar> top_pending =
        std::move(inserter->pending_allocs_.back());
    inserter->pending_allocs_.pop_back();
    if (!res.UnchangedOrSameAs(func->body) || !top_pending.empty()) {
      SeqStmt body = std::move(res).ValueOrUnchanged(func->body);
      if (!top_pending.empty()) {
        ffi::Array<Stmt> stmts;
        stmts.reserve(top_pending.size() + body->seq.size());
        for (const TensorVar &tv : top_pending) {
          stmts.push_back(MakeAllocTensorStmt(tv));
        }
        for (const Stmt &s : body->seq) {
          stmts.push_back(s);
        }
        body = SeqStmt(std::move(stmts), body->loc);
      }
      func.CopyOnWrite()->body = std::move(body);
    }
    return func;
  }

  Nd2NzInserter() = default;

private:
  ffi::Optional<Layout> LayoutFor(const TensorVar &buffer) const {
    return ascend::FindLayoutForBuffer(layout_map_, buffer);
  }

  bool IsNZBuffer(const TensorVar &buffer) const {
    ffi::Optional<Layout> layout = LayoutFor(buffer);
    return layout.has_value() &&
           (IsCanonicalNZLayout(layout.value(), buffer) ||
            IsAscendCompactNZLayout(layout.value(), buffer));
  }

  bool HasPhysicalLayout(const TensorVar &buffer) const {
    ffi::Optional<Layout> layout = LayoutFor(buffer);
    return layout.has_value() && !layout.value().as<FragmentNode>();
  }

  bool HasCompactTrailingMatrix(const TensorVar &buffer) {
    if (!buffer.ty()->layout.has_value())
      return true;
    auto matched = tirx::MatchShapeStridePattern(buffer.ty());
    if (!matched.has_value()) {
      return false;
    }
    auto [shape, strides, _] = matched.value();
    (void)_;
    if (strides.size() != shape.size() || shape.size() < 2) {
      return false;
    }
    size_t col_axis = shape.size() - 1;
    size_t row_axis = col_axis - 1;
    PrimExpr unit_stride = MakeConst(strides[col_axis].ty(), 1);
    return GetSyncedAnalyzer()->CanProveEqual(strides[col_axis], unit_stride) &&
           GetSyncedAnalyzer()->CanProveEqual(strides[row_axis],
                                              shape[col_axis]);
  }

  bool HasAlignedScatterBase(const TensorVar &buffer,
                             const ffi::Array<Range> &ranges) {
    auto matched = tirx::MatchShapeStridePattern(buffer.ty());
    if (!matched.has_value()) {
      return false;
    }
    auto [shape, strides, elem_offset] = matched.value();
    PrimType index_dtype = PrimType::Int(64);
    PrimExpr offset = prim::cast(elem_offset, index_dtype);
    for (size_t axis = shape.size(); axis-- > 0;) {
      PrimExpr stride = prim::cast(strides[axis], index_dtype);
      offset = offset + prim::cast(ranges[axis]->begin, index_dtype) * stride;
    }
    PrimExpr element_bytes =
        MakeConst(index_dtype, (buffer.dtype().bits() + 7) / 8);
    PrimExpr alignment = MakeConst(index_dtype, 32);
    return GetSyncedAnalyzer()->CanProveEqual(
        tvm::floormod(offset * element_bytes, alignment),
        MakeConst(index_dtype, 0));
  }

  void ValidateRegionInBounds(const TensorVar &buffer,
                              const ffi::Array<Range> &ranges,
                              const std::string &role) {
    ICHECK_EQ(ranges.size(), buffer.shape().size());
    for (size_t axis = 0; axis < ranges.size(); ++axis) {
      const Range &range = ranges[axis];
      bool lower_in_bounds = GetSyncedAnalyzer()->CanProve(
          range->begin >= MakeZero(range->begin.ty()));
      bool non_negative_extent = GetSyncedAnalyzer()->CanProve(
          range->extent >= MakeZero(range->extent.ty()));
      bool upper_in_bounds = GetSyncedAnalyzer()->CanProve(
          range->begin + range->extent <= buffer.shape()[axis]);
      if (!lower_in_bounds || !non_negative_extent || !upper_in_bounds) {
        TVM_FFI_THROW(ValueError)
            << "UB ND->NZ " << role
            << " region must be provably in bounds on axis " << axis
            << ": min=" << range->begin << ", extent=" << range->extent
            << ", buffer extent=" << buffer.shape()[axis] << ".";
      }
    }
  }

  std::pair<std::string, std::string>
  ValidateScatterTemplate(const TensorVar &src, const TensorVar &dst,
                          int64_t rows, int64_t cols) const {
    std::string src_dtype = Nd2NzDTypeName(src.dtype());
    std::string dst_dtype = Nd2NzDTypeName(dst.dtype());
    if (rows % 16 != 0) {
      TVM_FFI_THROW(ValueError)
          << "UB ND->NZ scatter requires rows divisible by 16, got " << rows
          << ".";
    }
    if (src_dtype == dst_dtype) {
      int element_bytes = (src.dtype().bits() + 7) / 8;
      if (cols * element_bytes % 32 != 0) {
        TVM_FFI_THROW(ValueError)
            << "UB ND->NZ same-dtype scatter requires a 32-byte-aligned row, "
               "got cols="
            << cols << ", dtype=" << src.dtype() << ".";
      }
    } else if (src_dtype == "float" && dst_dtype == "bfloat16_t") {
      if (cols % 64 != 0) {
        TVM_FFI_THROW(ValueError)
            << "UB ND->NZ float32-to-bfloat16 scatter requires cols divisible "
               "by 64, got "
            << cols << "; partial-VL conversion is not implemented.";
      }
    } else if (src_dtype == "bfloat16_t" && dst_dtype == "float") {
      if (cols % 128 != 0) {
        TVM_FFI_THROW(ValueError)
            << "UB ND->NZ bfloat16-to-float32 scatter requires cols divisible "
               "by 128, got "
            << cols << "; partial-VL conversion is not implemented.";
      }
    } else {
      TVM_FFI_THROW(ValueError)
          << "UB ND->NZ scatter does not support dtype conversion "
          << src.dtype() << " -> " << dst.dtype()
          << "; supported conversions are float32 <-> bfloat16.";
    }
    return {std::move(src_dtype), std::move(dst_dtype)};
  }

  PrimExpr NZPitch(const TensorVar &buffer,
                   const ffi::Array<Range> &ranges) {
    auto layout = LayoutFor(buffer);
    if (!layout.has_value() || !IsNZBuffer(buffer))
      TVM_FFI_THROW(ValueError)
          << "NZ copy requires a compact NZ or MajorK layout: "
          << buffer->name;
    ValidateRegionInBounds(buffer, ranges, "NZ");
    for (size_t i = 0; i + 2 < ranges.size(); ++i)
      if (!GetSyncedAnalyzer()->CanProveEqual(
              ranges[i]->extent, MakeOne(ranges[i]->extent.ty())))
        TVM_FFI_THROW(ValueError)
            << "NZ copy leading region extents must all be 1";
    int c0 = AscendC0(buffer.dtype().bits());
    PrimExpr c0_last_min = MakeConst(ranges.back()->begin.ty(), c0);
    PrimExpr c0_last_ext = MakeConst(ranges.back()->extent.ty(), c0);
    PrimExpr elem_offset = MakeConst(PrimType::Int(64), 0);
    if (auto matched = tirx::MatchShapeStridePattern(buffer.ty())) {
      elem_offset = matched.value().get<2>();
    }
    PrimExpr c0_off = MakeConst(elem_offset.ty(), c0);
    if (!GetSyncedAnalyzer()->CanProveEqual(
            tvm::floormod(ranges.back()->begin, c0_last_min),
            MakeZero(ranges.back()->begin.ty())) ||
        !GetSyncedAnalyzer()->CanProveEqual(
            tvm::floormod(ranges.back()->extent, c0_last_ext),
            MakeZero(ranges.back()->extent.ty())) ||
        !GetSyncedAnalyzer()->CanProveEqual(
            tvm::floormod(elem_offset, c0_off),
            MakeZero(elem_offset.ty())))
      TVM_FFI_THROW(ValueError) << "NZ copy requires C0-aligned column starts, "
                                   "widths, and base offsets";
    PrimExpr pitch = buffer.shape()[buffer.shape().size() - 2];
    if (IsCanonicalNZLayout(layout.value(), buffer)) {
      const auto physical_shape = layout.value()->OutputShape();
      pitch = GetSyncedAnalyzer()->Simplify(
          physical_shape[physical_shape.size() - 3] *
          physical_shape[physical_shape.size() - 2]);
    }
    RequireStaticInt(pitch, "NZ storage pitch");
    return pitch;
  }

  Expr NZPointer(const TensorVar &buffer, const ffi::Array<Range> &ranges,
                 PrimExpr pitch, int mask) {
    PrimExpr rows = ranges[ranges.size() - 2]->extent;
    PrimExpr cols = ranges.back()->extent;
    int c0 = AscendC0(buffer.dtype().bits());
    PrimType idx_ty = cols.ty();
    if (pitch.ty() != idx_ty) {
      pitch = prim::cast(pitch, idx_ty);
    }
    if (rows.ty() != idx_ty) {
      rows = prim::cast(rows, idx_ty);
    }
    ffi::Array<PrimExpr> extents(ranges.size(), MakeOne(idx_ty));
    extents.Set(extents.size() - 1,
                GetSyncedAnalyzer()->Simplify(
                    ((tvm::floordiv(cols, MakeConst(idx_ty, c0)) -
                      MakeOne(idx_ty)) *
                         pitch +
                     rows) *
                    MakeConst(idx_ty, c0)));
    return MakeTLAccessPtr(buffer, ranges, extents, mask);
  }

  Stmt Intrinsic(const Op &op, ffi::Array<Expr> args, bool scatter) const {
    ffi::Map<ffi::String, ffi::Any> annos;
    annos.Set("nd2nz_logical_regions", IntImm(PrimType::Int(32), 3));
    Call call(PrimType::Void(), op, std::move(args), MakeCallAttrs(annos));
    auto geometry = ParseNd2NzGeometry(call.get(), scatter);
    return geometry.Empty() ? Stmt(Evaluate(0)) : Stmt(Evaluate(call));
  }

  std::optional<Stmt> RewriteUBToUB(const CopyNode &copy) {
    if (!IsSharedBuffer(copy.src) || !IsSharedBuffer(copy.dst))
      return std::nullopt;
    ffi::Optional<Layout> dst_layout = LayoutFor(copy.dst);
    if (!dst_layout.has_value() ||
        !IsAscendCompactNZLayout(dst_layout.value(), copy.dst)) {
      return std::nullopt;
    }
    if (IsNZBuffer(copy.src))
      return std::nullopt;
    if (HasPhysicalLayout(copy.src)) {
      TVM_FFI_THROW(ValueError)
          << "UB ND->NZ scatter requires an unannotated dense ND source, but "
          << copy.src->name << " has a physical layout.";
    }
    if (!HasCompactTrailingMatrix(copy.src)) {
      TVM_FFI_THROW(ValueError)
          << "UB ND->NZ scatter requires a compact trailing source matrix, but "
          << copy.src->name << " has non-compact strides.";
    }
    if (copy.annotations.Get("dual_dst_ctl")) {
      TVM_FFI_THROW(ValueError)
          << "UB ND->NZ scatter does not support dual_copy; use one T.copy "
             "per AIV partition.";
    }
    if (copy.src_range.size() < 2 || copy.dst_range.size() < 2) {
      TVM_FFI_THROW(ValueError)
          << "UB ND->NZ scatter requires source and destination regions with "
             "rank >= 2.";
    }
    if (copy.src_range.size() != copy.src.shape().size() ||
        copy.dst_range.size() != copy.dst.shape().size()) {
      TVM_FFI_THROW(ValueError)
          << "UB ND->NZ scatter requires each region rank to match its buffer "
             "rank.";
    }
    ValidateRegionInBounds(copy.src, copy.src_range, "source");
    ValidateRegionInBounds(copy.dst, copy.dst_range, "destination");
    if (!HasAlignedScatterBase(copy.src, copy.src_range)) {
      TVM_FFI_THROW(ValueError)
          << "UB ND->NZ scatter requires a 32-byte-aligned source address, "
             "got buffer "
          << copy.src->name << " with ranges " << copy.src_range << ".";
    }
    for (size_t i = 0; i + 2 < copy.src_range.size(); ++i) {
      if (!GetSyncedAnalyzer()->CanProveEqual(
              copy.src_range[i]->extent,
              MakeOne(copy.src_range[i]->extent.ty()))) {
        TVM_FFI_THROW(ValueError)
            << "UB ND->NZ source leading region extents must all be 1, got "
            << copy.src_range;
      }
    }
    for (size_t i = 0; i + 2 < copy.dst_range.size(); ++i) {
      if (!GetSyncedAnalyzer()->CanProveEqual(
              copy.dst_range[i]->extent,
              MakeOne(copy.dst_range[i]->extent.ty()))) {
        TVM_FFI_THROW(ValueError)
            << "UB ND->NZ destination leading region extents must all be 1, "
               "got "
            << copy.dst_range;
      }
    }

    size_t src_ndim = copy.src_range.size();
    size_t dst_ndim = copy.dst_range.size();
    PrimExpr rows = copy.src_range[src_ndim - 2]->extent;
    PrimExpr cols = copy.src_range[src_ndim - 1]->extent;
    if (!GetSyncedAnalyzer()->CanProveEqual(copy.dst_range[dst_ndim - 2]->extent,
                                            rows) ||
        !GetSyncedAnalyzer()->CanProveEqual(copy.dst_range[dst_ndim - 1]->extent,
                                            cols)) {
      TVM_FFI_THROW(ValueError)
          << "UB ND->NZ source/destination logical regions must match.";
    }
    if (prim::IsZero(GetSyncedAnalyzer()->Simplify(rows)) ||
        prim::IsZero(GetSyncedAnalyzer()->Simplify(cols)))
      return Stmt(Evaluate(0));
    int64_t rows_i = RequireStaticInt(rows, "UB ND->NZ scatter rows");
    int64_t cols_i = RequireStaticInt(cols, "UB ND->NZ scatter cols");
    auto [src_dtype, dst_dtype] =
        ValidateScatterTemplate(copy.src, copy.dst, rows_i, cols_i);

    if (!GetSyncedAnalyzer()->CanProveEqual(
            copy.src_range[src_ndim - 1]->begin,
            MakeZero(copy.src_range[src_ndim - 1]->begin.ty())) ||
        !GetSyncedAnalyzer()->CanProveEqual(copy.src.shape()[src_ndim - 1],
                                            cols)) {
      TVM_FFI_THROW(ValueError) << "UB ND->NZ source " << copy.src->name
                                << " must cover a full contiguous row.";
    }
    PrimExpr dst_pitch = NZPitch(copy.dst, copy.dst_range);
    Expr src_ptr = MakeTLAccessPtr(copy.src, copy.src_range, kAccessRead);
    Expr dst_ptr =
        NZPointer(copy.dst, copy.dst_range, dst_pitch, kAccessWrite);
    return Intrinsic(ascend_nd2nz_scatter(),
                     {src_ptr, dst_ptr, rows, cols, dst_pitch,
                      StringImm(src_dtype), StringImm(dst_dtype)},
                     true);
  }

  std::optional<Stmt> RewriteUBToL1(const CopyNode &copy) {
    if (!IsSharedBuffer(copy.src) || !IsL1Buffer(copy.dst) ||
        copy.dst_range.size() < 2 || !LayoutFor(copy.dst).has_value()) {
      return std::nullopt;
    }
    if (!IsCanonicalNZLayout(LayoutFor(copy.dst).value(), copy.dst))
      TVM_FFI_THROW(ValueError)
          << "UB-to-L1 NZ post-copy requires a MajorK destination layout";
    if (copy.src_range.size() < 2)
      TVM_FFI_THROW(ValueError)
          << "UB-to-L1 NZ copy requires rank >= 2 regions";
    size_t dst_ndim = copy.dst_range.size();
    size_t src_ndim = copy.src_range.size();
    PrimExpr rows = copy.dst_range[dst_ndim - 2]->extent;
    PrimExpr cols = copy.dst_range[dst_ndim - 1]->extent;
    if (!GetSyncedAnalyzer()->CanProveEqual(copy.src_range[src_ndim - 2]->extent,
                                            rows) ||
        !GetSyncedAnalyzer()->CanProveEqual(copy.src_range.back()->extent,
                                            cols))
      TVM_FFI_THROW(ValueError)
          << "NZ copy source/destination logical regions must match";
    if (prim::IsZero(GetSyncedAnalyzer()->Simplify(rows)) ||
        prim::IsZero(GetSyncedAnalyzer()->Simplify(cols)))
      return Stmt(Evaluate(0));
    PrimExpr dst_pitch = NZPitch(copy.dst, copy.dst_range);
    Expr dst_ptr =
        NZPointer(copy.dst, copy.dst_range, dst_pitch, kAccessWrite);
    std::string dst_dtype = Nd2NzDTypeName(copy.dst.dtype());
    auto make_post_copy = [&](Expr source_ptr, PrimExpr src_pitch) {
      return Intrinsic(ascend_nd2nz_post_copy(),
                       {dst_ptr, std::move(source_ptr), rows, cols, src_pitch,
                        dst_pitch, StringImm(dst_dtype)},
                       false);
    };
    bool same_dtype = copy.src.dtype() == copy.dst.dtype();
    if (IsNZBuffer(copy.src)) {
      if (!same_dtype)
        TVM_FFI_THROW(ValueError)
            << "NZ post-copy cannot perform a dtype conversion";
      PrimExpr src_pitch = NZPitch(copy.src, copy.src_range);
      return make_post_copy(
          NZPointer(copy.src, copy.src_range, src_pitch, kAccessRead),
          src_pitch);
    }
    if (HasPhysicalLayout(copy.src) || !HasCompactTrailingMatrix(copy.src))
      TVM_FFI_THROW(ValueError)
          << "ND->NZ requires an unannotated dense ND source";
    ValidateRegionInBounds(copy.src, copy.src_range, "source");
    for (size_t i = 0; i + 2 < src_ndim; ++i)
      if (!GetSyncedAnalyzer()->CanProveEqual(
              copy.src_range[i]->extent,
              MakeOne(copy.src_range[i]->extent.ty())))
        TVM_FFI_THROW(ValueError)
            << "ND->NZ source leading region extents must all be 1";
    if (!HasAlignedScatterBase(copy.src, copy.src_range) ||
        !GetSyncedAnalyzer()->CanProveEqual(
            copy.src_range.back()->begin,
            MakeZero(copy.src_range.back()->begin.ty())) ||
        !GetSyncedAnalyzer()->CanProveEqual(copy.src.shape().back(), cols))
      TVM_FFI_THROW(ValueError) << "ND->NZ source must cover full contiguous "
                                   "rows at a 32-byte-aligned address";
    Expr src_ptr = MakeTLAccessPtr(copy.src, copy.src_range, kAccessRead);
    int64_t rows_i = RequireStaticInt(rows, "ND->NZ rows");
    int64_t cols_i = RequireStaticInt(cols, "ND->NZ cols");
    if (cols_i == AscendC0(copy.dst.dtype().bits()) && same_dtype)
      return make_post_copy(src_ptr, rows);
    auto [src_dtype, checked_dst_dtype] =
        ValidateScatterTemplate(copy.src, copy.dst, rows_i, cols_i);
    PrimExpr scratch_pitch = rows + MakeOne(rows.ty());
    PrimExpr scratch_extent = GetSyncedAnalyzer()->Simplify(
        scratch_pitch * (cols.ty() == scratch_pitch.ty()
                             ? cols
                             : prim::cast(cols, scratch_pitch.ty())));
    TensorType scratch_ty({scratch_extent}, copy.dst.dtype(),
                          runtime::MemoryScope::Get("shared.dyn"));
    TensorVar scratch("nz_scratch", std::move(scratch_ty));
    ICHECK(!pending_allocs_.empty());
    pending_allocs_.back().push_back(scratch);
    ffi::Array<Range> scratch_ranges{
        Range::FromMinExtent(MakeZero(scratch_extent.ty()), scratch_extent)};
    Expr scratch_write =
        MakeTLAccessPtr(scratch, scratch_ranges, kAccessWrite);
    Expr scratch_read =
        MakeTLAccessPtr(scratch, scratch_ranges, kAccessRead);
    Stmt scatter = Intrinsic(
        ascend_nd2nz_scatter(),
        {src_ptr, scratch_write, rows, cols,
         GetSyncedAnalyzer()->Simplify(scratch_pitch), StringImm(src_dtype),
         StringImm(checked_dst_dtype)},
        true);
    return Stmt(SeqStmt(
        {scatter,
         make_post_copy(scratch_read,
                        GetSyncedAnalyzer()->Simplify(scratch_pitch))}));
  }

  void ValidatePostCopyPointer(const Expr &pointer, int64_t span_bytes,
                               int64_t element_bytes, bool source) {
    const auto *access = pointer.as<CallObj>();
    if (!access || !access->op.same_as(tl::access_ptr()))
      return;
    const auto *load = access->args[0].as<TensorLoadObj>();
    if (!load)
      return;
    auto tv_opt = load->source.as<TensorVar>();
    if (!tv_opt.has_value())
      return;
    const TensorVar &buffer = tv_opt.value();
    if ((source ? !IsSharedBuffer(buffer) : !IsL1Buffer(buffer)) ||
        static_cast<int64_t>(buffer.dtype().StorageBytes()) != element_bytes)
      TVM_FFI_THROW(ValueError)
          << "NZ post-copy requires matching UB/L1 pointer element widths";
    ffi::Array<PrimExpr> indices = load->indices;
    ffi::Array<PrimExpr> shape = buffer.shape();
    ffi::Array<PrimExpr> strides;
    PrimExpr elem_offset = MakeConst(PrimType::Int(64), 0);
    if (auto matched = tirx::MatchShapeStridePattern(buffer.ty())) {
      auto [_, s, off] = matched.value();
      (void)_;
      strides = std::move(s);
      elem_offset = std::move(off);
    }
    if (auto layout = LayoutFor(buffer)) {
      indices = layout.value()->Forward(indices);
      shape = layout.value()->OutputShape();
      strides = {};
    }
    PrimType i64 = PrimType::Int(64);
    PrimExpr offset = MakeConst(i64, 0);
    PrimExpr capacity = MakeConst(i64, 1);
    PrimExpr stride = MakeConst(i64, 1);
    for (size_t i = shape.size(); i-- > 0;) {
      PrimExpr step =
          strides.empty() ? stride : prim::cast(strides[i], i64);
      offset = offset + prim::cast(indices[i], i64) * step;
      capacity =
          capacity + (prim::cast(shape[i], i64) - MakeConst(i64, 1)) * step;
      stride = stride * prim::cast(shape[i], i64);
    }
    PrimExpr base_byte_off = MakeConst(i64, 0);
    if (auto it = decl_byte_offsets_.find(buffer.get());
        it != decl_byte_offsets_.end()) {
      base_byte_off = prim::cast(it->second, i64);
    }
    PrimExpr address = offset + prim::cast(elem_offset, i64);
    PrimExpr address_bytes =
        address * MakeConst(i64, element_bytes) + base_byte_off;
    if (!GetSyncedAnalyzer()->CanProveEqual(
            tvm::floormod(address_bytes, MakeConst(i64, 32)),
            MakeConst(i64, 0)))
      TVM_FFI_THROW(ValueError)
          << "NZ post-copy requires a 32-byte-aligned pointer: "
          << buffer->name;
    if (!GetSyncedAnalyzer()->CanProve(
            address_bytes >= MakeConst(i64, 0) &&
            offset >= MakeConst(i64, 0) &&
            offset + MakeConst(i64, span_bytes / element_bytes) <= capacity))
      TVM_FFI_THROW(ValueError)
          << "NZ post-copy physical span exceeds pointer buffer capacity: "
          << buffer->name;
  }

  bool HasLogicalPostCopyDestination(const Expr &pointer,
                                     const Nd2NzGeometry &geometry) {
    const auto *access = pointer.as<CallObj>();
    const auto *load = access && access->op.same_as(tl::access_ptr())
                           ? access->args[0].as<TensorLoadObj>()
                           : nullptr;
    if (!load)
      return false;
    auto tv_opt = load->source.as<TensorVar>();
    if (!tv_opt.has_value() || !IsNZBuffer(tv_opt.value()))
      return false;
    const TensorVar &buffer = tv_opt.value();
    size_t ndim = buffer.shape().size();
    ffi::Array<Range> ranges;
    for (size_t i = 0; i < ndim; ++i) {
      PrimExpr idx = load->indices[i];
      PrimExpr extent = MakeConst(
          idx.ty(), i + 2 == ndim ? geometry.rows
                    : i + 1 == ndim ? geometry.cols
                                    : 1);
      if (!GetSyncedAnalyzer()->CanProve(
              idx >= MakeZero(idx.ty()) &&
              idx + extent <=
                  (buffer.shape()[i].ty() == idx.ty()
                       ? buffer.shape()[i]
                       : prim::cast(buffer.shape()[i], idx.ty()))))
        return false;
      ranges.push_back(Range::FromMinExtent(idx, extent));
    }
    int c0 = AscendC0(buffer.dtype().bits());
    PrimExpr elem_offset = MakeConst(PrimType::Int(64), 0);
    if (auto matched = tirx::MatchShapeStridePattern(buffer.ty())) {
      elem_offset = matched.value().get<2>();
    }
    if (!GetSyncedAnalyzer()->CanProveEqual(
            tvm::floormod(load->indices.back(),
                          MakeConst(load->indices.back().ty(), c0)),
            MakeZero(load->indices.back().ty())) ||
        !GetSyncedAnalyzer()->CanProveEqual(
            tvm::floormod(elem_offset, MakeConst(elem_offset.ty(), c0)),
            MakeZero(elem_offset.ty())))
      return false;
    PrimExpr pitch = NZPitch(buffer, ranges);
    return GetSyncedAnalyzer()->CanProveEqual(
        pitch, MakeConst(pitch.ty(), geometry.dst_pitch));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::decl_tensor_op()) && !call->args.empty()) {
        if (const auto *ptr_off = call->args[0].as<CallObj>()) {
          if (ptr_off->op.same_as(tirx::ptr_byte_offset_op()) &&
              ptr_off->args.size() == 2U) {
            if (auto off = ptr_off->args[1].as<PrimExpr>()) {
              decl_byte_offsets_.insert_or_assign(op->var.get(), off.value());
            }
          }
        }
      }
    }
    return Parent::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                                 ffi::InplaceMode mode) final {
    if (inside_simt_vf_)
      return Parent::Mutate_(op, mode);
    const auto *call = op->value.as<CallObj>();
    if (call && call->op.same_as(ascend_nd2nz_post_copy())) {
      auto geometry = ParseNd2NzGeometry(call, false);
      if (geometry.Empty())
        return Stmt(Evaluate(0, op->loc));
      ValidatePostCopyPointer(call->args[0],
                              geometry.SpanBytes(geometry.dst_pitch),
                              geometry.dst_bytes, false);
      ValidatePostCopyPointer(call->args[1],
                              geometry.SpanBytes(geometry.src_pitch),
                              geometry.src_bytes, true);
      ffi::Map<ffi::String, ffi::Any> annos = GetCallAnnotations(call);
      annos.Set("nd2nz_logical_regions",
                IntImm(PrimType::Int(32),
                       HasLogicalPostCopyDestination(call->args[0], geometry)
                           ? 1
                           : 0));
      return Stmt(Evaluate(Call(call->ty, call->op, call->args,
                                MakeCallAttrs(annos), call->ty_args, call->loc),
                           op->loc));
    }
    if (call == nullptr || !IsAscendCopyCall(call))
      return Parent::Mutate_(op, mode);
    AscendCopy copy(call->args, GetCallAnnotations(call));
    if (std::optional<Stmt> rewritten = RewriteUBToUB(*copy.get()))
      return rewritten.value();
    if (std::optional<Stmt> rewritten = RewriteUBToL1(*copy.get()))
      return rewritten.value();
    return Parent::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    LayoutMap saved_layout_map = layout_map_;
    bool saved_inside_simt_vf = inside_simt_vf_;
    if (op->attrs.defined()) {
      if (auto layout_map_ref = op->attrs->dict.Get(attr::kLayoutMap)) {
        if (auto map = layout_map_ref.value().try_cast<LayoutMap>())
          layout_map_ = map.value();
      }
      if (op->op.same_as(region_op::code_block())) {
        if (auto name_any = op->attrs->dict.Get(kBlockNameAttr)) {
          if (auto name = name_any.value().try_cast<ffi::String>()) {
            if (name.value() == "SIMT_VF") {
              inside_simt_vf_ = true;
            }
          }
        }
      }
    }
    pending_allocs_.emplace_back();
    auto res = Parent::Mutate_(op, mode);
    std::vector<TensorVar> pending = std::move(pending_allocs_.back());
    pending_allocs_.pop_back();
    inside_simt_vf_ = saved_inside_simt_vf;
    layout_map_ = std::move(saved_layout_map);
    if (pending.empty()) {
      return res;
    }
    RegionStmt region = std::move(res)
                            .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                            .as_or_throw<RegionStmt>();
    ffi::Array<Stmt> new_seq;
    new_seq.reserve(pending.size() + region->body->seq.size());
    for (const TensorVar &tv : pending) {
      new_seq.push_back(MakeAllocTensorStmt(tv));
    }
    for (const Stmt &s : region->body->seq) {
      new_seq.push_back(s);
    }
    region.CopyOnWrite()->body =
        SeqStmt(std::move(new_seq), region->body->loc);
    return Stmt(std::move(region));
  }

  LayoutMap layout_map_;
  std::vector<std::vector<TensorVar>> pending_allocs_;
  std::unordered_map<const VarObj *, PrimExpr> decl_byte_offsets_;
  bool inside_simt_vf_{false};
};

} // namespace

tvm::transform::Pass InsertNd2Nz() {
  auto pass_func = [](tirx::Function func, const IRModule &mod,
                      const PassContext &ctx) {
    (void)mod;
    (void)ctx;
    return Nd2NzInserter::Rewrite(std::move(func));
  };
  return CreateFunctionPass(pass_func, 0, "tl.InsertNd2Nz");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.InsertNd2Nz", InsertNd2Nz);
}

} // namespace tl
} // namespace tvm
