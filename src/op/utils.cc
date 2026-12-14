/*!
 * \file tl/op/utils.cc
 * \brief Common utilities implementation for TL ops.
 */

#include "utils.h"

#include <cmath>
#include <vector>

#include <tvm/ir/prim/vector_expr.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/expr.h>

#include "builtin.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

// Decoded form of a tl.region(...) bridge call.
struct DecodedRegionCall {
  TensorVar buffer{ffi::UnsafeInit{}};
  ffi::Array<Range> ranges;
  int access_mask;
};

// Decode a tl.region call's args:
//   args[0]: TensorLoad whose indices are per-axis minima.
//   args[1]: constant int access mask (1=read, 2=write, 3=read-write).
//   args[2 + i]: extent of axis i (supports dynamic PrimExpr).
// A min encoded as a stride-1 Ramp carries its extent in the Ramp lanes; the
// lanes must agree with the provided extent when both are constant.
DecodedRegionCall DecodeRegionCall(const ffi::Array<Expr> &args) {
  size_t n = args.size();
  ICHECK_GE(n, 2U);
  size_t ndim = n - 2;
  const auto *load = args[0].as<TensorLoadObj>();
  ICHECK(load != nullptr);
  ICHECK(load->indices.size() == ndim)
      << "load->indices.size() = " << load->indices << " ndim = " << ndim;
  TensorVar buf = load->source.as_or_throw<TensorVar>();
  ffi::Array<Range> ranges;
  for (size_t i = 0; i < ndim; i++) {
    PrimExpr index = load->indices[i];
    PrimExpr extent = args[2 + i].as_or_throw<PrimExpr>();
    if (const auto *ramp = index.as<prim::RampObj>()) {
      auto stride_val = AsConstInt(ramp->stride);
      ICHECK(stride_val.has_value() && *stride_val == 1)
          << "tl.region expects stride-1 Ramp for index";
      if (auto lanes_val = AsConstInt(ramp->lanes)) {
        if (auto ext_val = AsConstInt(extent)) {
          ICHECK_EQ(*lanes_val, *ext_val)
              << "Ramp lanes and provided extent must match";
        }
      }
      ranges.push_back(Range::FromMinExtent(ramp->base, ramp->lanes));
    } else {
      ranges.push_back(Range::FromMinExtent(index, extent));
    }
  }
  auto mask = AsConstInt(args[1].as_or_throw<PrimExpr>());
  ICHECK(mask.has_value())
      << "tl.region access mask must be a constant int, but got " << args[1];
  return {std::move(buf), std::move(ranges), static_cast<int>(*mask)};
}

} // namespace

bool IsZeroBitPattern(const PrimExpr &expr) {
  if (const auto *broadcast = expr.as<prim::BroadcastObj>()) {
    return IsZeroBitPattern(broadcast->value);
  }
  if (const auto *imm = expr.as<IntImmObj>()) {
    return imm->value == 0;
  }
  if (const auto *imm = expr.as<FloatImmObj>()) {
    return imm->value == 0.0 && !std::signbit(imm->value);
  }
  return false;
}

bool IsBufferLikeExpr(const Expr &expr) {
  if (expr.as<TensorLoadObj>() || expr.as<TensorRegionObj>()) {
    return true;
  }
  if (const auto *call = expr.as<CallObj>()) {
    return call->op.same_as(region());
  }
  return false;
}

TensorRegion NormalizeToBufferRegion(const Expr &arg) {
  // Case 1: Already a TensorRegion
  if (auto reg = arg.as<TensorRegion>()) {
    return reg.value();
  }

  // Case 2: TensorLoad — convert indices to ranges (Ramp -> lanes, else
  // extent=1)
  if (const auto *load = arg.as<TensorLoadObj>()) {
    TensorVar buf = load->source.as_or_throw<TensorVar>();
    ffi::Array<Range> ranges;
    for (const PrimExpr &index : load->indices) {
      if (const auto *ramp = index.as<prim::RampObj>()) {
        auto stride_val = AsConstInt(ramp->stride);
        ICHECK(stride_val.has_value()) << "Ramp stride must be IntImm";
        ICHECK_EQ(*stride_val, 1)
            << "Only stride-1 Ramp is supported in region conversion";
        ICHECK(AsConstInt(ramp->lanes).has_value())
            << "Scalable vector lanes not supported in region conversion";
        ranges.push_back(Range::FromMinExtent(ramp->base, ramp->lanes));
      } else {
        ranges.push_back(Range::FromMinExtent(index, MakeOne(index.ty())));
      }
    }
    return TensorRegion(buf, std::move(ranges), TensorRegionType(), load->loc);
  }

  // Case 3: tl.region(...) — decode the transport bridge
  if (const auto *call = arg.as<CallObj>()) {
    if (call->op.same_as(region())) {
      DecodedRegionCall decoded = DecodeRegionCall(call->args);
      return TensorRegion(decoded.buffer, std::move(decoded.ranges),
                          TensorRegionType(), call->loc);
    }
    LOG(FATAL) << "Unsupported argument for TensorRegion (expect "
                  "TensorLoad/TensorRegion/tl.region): "
               << arg;
  }

  LOG(FATAL) << "Unsupported argument for TensorRegion: " << arg;
  throw; // Unreachable
}

AccessRegion NormalizeToAccessRegion(const Expr &arg, int default_access_mask) {
  if (const auto *call = arg.as<CallObj>()) {
    if (call->op.same_as(region())) {
      DecodedRegionCall decoded = DecodeRegionCall(call->args);
      return AccessRegion(TensorRegion(decoded.buffer,
                                       std::move(decoded.ranges),
                                       TensorRegionType(), call->loc),
                          decoded.access_mask);
    }
  }
  return AccessRegion(NormalizeToBufferRegion(arg), default_access_mask);
}

Expr MakeAccessPtrFromRegion(const TensorRegion &region, int rw_mask,
                             bool require_2d) {
  TensorVar buf = region->source.as_or_throw<TensorVar>();
  int ndim = static_cast<int>(buf.shape().size());
  if (require_2d) {
    ICHECK(ndim >= 2) << "Expect buffers with at least 2 dims";
  }

  PrimExpr offset{ffi::UnsafeInit{}};
  PrimExpr extent{ffi::UnsafeInit{}};
  if (ndim == 1) {
    auto axis = region->region[0];
    offset = axis->begin;
    extent = axis->extent;
  } else {
    // Compute row-major strides
    std::vector<PrimExpr> strides(ndim, PrimExpr(ffi::UnsafeInit{}));
    PrimType idx_ty = buf.shape()[0].ty();
    PrimExpr cur = MakeOne(idx_ty);
    for (int i = ndim - 1; i >= 0; --i) {
      strides[i] = cur;
      cur = cur * buf.shape()[i];
    }
    // Offset: sum_{i in [0..ndim-1]} begin_i * stride_i
    offset = MakeZero(idx_ty);
    for (int i = 0; i < ndim; ++i) {
      offset = offset + region->region[i]->begin * strides[i];
    }
    // Extent: last two extents product (elements)
    extent =
        region->region[ndim - 2]->extent * region->region[ndim - 1]->extent;
  }

  PrimExpr ptype = TypeAnnotation(buf.dtype());
  ffi::Array<Expr> acc_args{ptype, buf.data(), offset, extent,
                            IntImm::Int32(rw_mask)};
  return Call(buf.ty()->DataPtrType(), tl::tvm_access_ptr(),
              std::move(acc_args));
}

Expr MakeAccessPtrFromBufferLoad(const TensorLoad &load, int rw_mask) {
  TensorVar buf = load->source.as_or_throw<TensorVar>();
  int ndim = static_cast<int>(buf.shape().size());

  // Compute offset using row-major layout (iterate in reverse)
  PrimType idx_ty = buf.ty()->DefaultIndexType();
  PrimExpr offset = MakeZero(idx_ty);
  PrimExpr stride = MakeOne(idx_ty);

  for (int i = ndim - 1; i >= 0; --i) {
    const PrimExpr &index = load->indices[i];
    if (const auto *ramp = index.as<prim::RampObj>()) {
      offset = offset + ramp->base * stride;
    } else {
      offset = offset + index * stride;
    }
    stride = stride * buf.shape()[i];
  }

  PrimExpr extent = IntImm::Int32(1);
  PrimExpr ptype = TypeAnnotation(buf.dtype());
  ffi::Array<Expr> acc_args{ptype, buf.data(), offset, extent,
                            IntImm::Int32(rw_mask)};
  return Call(buf.ty()->DataPtrType(), tl::tvm_access_ptr(),
              std::move(acc_args));
}

// Maps TVM PrimType (plus optional logical dtype tag) to CUDA's
// CUtensorMapDataType enum value.
int to_CUtensorMapDataType(PrimType dtype,
                           const ffi::Optional<ffi::String> &dtype_tag) {
  // CUDA 13 adds packed U4 TensorMap formats. The vendored CUDA stub may lag
  // the installed toolkit, so keep the enum value by CUDA's documented order.
  constexpr int kTensorMapDataType16U4Align8B = 13;
  constexpr int kTensorMapDataType16U4Align16B = 14;
  if (IsFloat4E2M1UnpackedTag(dtype_tag)) {
    return kTensorMapDataType16U4Align16B;
  }
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn)) {
    return kTensorMapDataType16U4Align8B;
  }

  CUtensorMapDataType tp;
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat)) {
    switch (dtype.bits()) {
    case 64:
      tp = CU_TENSOR_MAP_DATA_TYPE_FLOAT64;
      break;
    case 32:
      // Includes tfloat32 (logical dtype tag on float32), which shares float32
      // memory layout.
      tp = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
      break;
    case 16:
      tp = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
      break;
    case 8:
      tp = CU_TENSOR_MAP_DATA_TYPE_UINT8;
      break;
    default:
      ICHECK(0) << dtype;
    }
  } else if (dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) {
    tp = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  } else if (dtype.MatchesCode(
                 DLDataTypeCode::kDLFloat8_e3m4, DLDataTypeCode::kDLFloat8_e4m3,
                 DLDataTypeCode::kDLFloat8_e4m3b11fnuz,
                 DLDataTypeCode::kDLFloat8_e4m3fn,
                 DLDataTypeCode::kDLFloat8_e4m3fnuz,
                 DLDataTypeCode::kDLFloat8_e5m2,
                 DLDataTypeCode::kDLFloat8_e5m2fnuz,
                 DLDataTypeCode::kDLFloat8_e8m0fnu)) {
    tp = CU_TENSOR_MAP_DATA_TYPE_UINT8;
  } else if (dtype.MatchesCode(DLDataTypeCode::kDLInt)) {
    switch (dtype.bits()) {
    case 64:
      tp = CU_TENSOR_MAP_DATA_TYPE_INT64;
      break;
    case 32:
      tp = CU_TENSOR_MAP_DATA_TYPE_INT32;
      break;
    case 16:
      tp = CU_TENSOR_MAP_DATA_TYPE_UINT16;
      break;
    case 8:
      tp = CU_TENSOR_MAP_DATA_TYPE_UINT8;
      break;
    default:
      ICHECK(0) << dtype;
    }
  } else if (dtype.MatchesCode(DLDataTypeCode::kDLUInt)) {
    switch (dtype.bits()) {
    case 64:
      tp = CU_TENSOR_MAP_DATA_TYPE_UINT64;
      break;
    case 32:
      tp = CU_TENSOR_MAP_DATA_TYPE_UINT32;
      break;
    case 16:
      tp = CU_TENSOR_MAP_DATA_TYPE_UINT16;
      break;
    case 8:
      tp = CU_TENSOR_MAP_DATA_TYPE_UINT8;
      break;
    default:
      ICHECK(0) << dtype;
    }
  } else {
    ICHECK(0) << dtype;
  }
  return static_cast<int>(tp);
}

} // namespace tl
} // namespace tvm
