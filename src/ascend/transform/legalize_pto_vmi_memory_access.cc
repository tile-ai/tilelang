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
 * \file legalize_pto_vmi_memory_access.cc
 * \brief LegalizePTOVMIMemoryAccess: build and verify the explicit VMI memory
 * descriptor before scheduling.
 *
 * Ordinary (automatic) VMI accesses carry a scalar-origin BufferLoad address
 * and an instruction scalar offset.  This pass replaces the address with the
 * formal ``tl.access_ptr(BufferLoad, extent, rw_mask)`` descriptor, proving in
 * one shared acceptance exit that the descriptor preserves the source address
 * and contains the complete physical access envelope.  Indexed gather/scatter
 * accesses, whether automatic or caller-written through one direct handle
 * Bind/Let, are rebuilt at the unique active allocation owner origin after the
 * owner identity, layout, capacity and bound-address snapshot checks.  A
 * dtype-changing view uses an internal typed owner Buffer with capacity
 * converted in bit units; it shares the allocation data Var and never creates
 * another allocation.  An ordinary caller-written explicit descriptor is never
 * rewritten: only its extent and access-envelope containment are verified, and
 * the instruction offset is kept.  There is no whole-allocation fallback for
 * an ordinary access.
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/location.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/constraint.h>
#include <tvm/sym/int_set.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ascend/target_utils.h"
#include "op/builtin.h"
#include "op/tl_ops.h"
#include "span_utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr const char *kContext = "LegalizePTOVMIMemoryAccess";

[[noreturn]] void Fail(const std::string &message, const Location &loc) {
  LOG(FATAL) << kContext << ": " << message << SpanHintSuffix(loc);
  __builtin_unreachable();
}

bool IsNonTensorVar(const Expr &expr) {
  const auto *v = expr.as<VarObj>();
  return v != nullptr && v->ty.as<TensorTypeObj>() == nullptr;
}

const Op &VloadOp() {
  static const Op &op = Op::Get("tl.vmi.vload");
  return op;
}

const Op &VstoreOp() {
  static const Op &op = Op::Get("tl.vmi.vstore");
  return op;
}

const Op &VgatherOp() {
  static const Op &op = Op::Get("tl.vmi.vgather");
  return op;
}

const Op &VscatterOp() {
  static const Op &op = Op::Get("tl.vmi.vscatter");
  return op;
}

const Op &AccessPtrOp() { return tl::access_ptr(); }

bool IsVmiMemoryAccess(const CallObj *call) {
  return call->op.same_as(VloadOp()) || call->op.same_as(VstoreOp()) ||
         call->op.same_as(VgatherOp()) || call->op.same_as(VscatterOp());
}

bool IsHandleExprOrType(const Type &ty) {
  if (IsHandleType(ty)) {
    return true;
  }
  if (const auto *pt = ty.as<PrimTypeObj>()) {
    return GetRef<PrimType>(pt).MatchesCode(DLDataTypeCode::kDLOpaqueHandle);
  }
  return false;
}

std::optional<int64_t> ConstInt(const PrimExpr &expr) {
  if (expr.as<IntImmObj>() != nullptr) {
    if (!IsBoolType(expr.ty())) {
      return AsConstInt(expr);
    }
  }
  return std::nullopt;
}

PrimExpr IntConst(int64_t value) {
  if (value >= std::numeric_limits<int32_t>::min() &&
      value <= std::numeric_limits<int32_t>::max()) {
    return IntImm::Int32(value);
  }
  return IntImm::Int64(value);
}

// A value can be widened to signed 64-bit without changing its value for every
// signed integer and for unsigned integers narrower than 64 bits.  An unsigned
// 64-bit value is safe only when its range is proven finite; otherwise the
// widening cast could reinterpret values above INT64_MAX.
bool RepresentableInInt64(AnalyzerContext *analyzer, const PrimExpr &value) {
  const PrimType dtype = value.ty();
  if (!IsUIntType(dtype) || dtype.bits() < 64) {
    return true;
  }
  return analyzer->ConstIntBound(value)->max_value !=
         sym::ConstIntBoundObj::kPosInf;
}

PrimExpr WidenToInt64(const PrimExpr &value) {
  if (IsIntType(value.ty()) && value.ty().bits() == 64) {
    return value;
  }
  return prim::cast(value, PrimType::Int(64));
}

bool IsIntegerScalar(const PrimExpr &expr) {
  PrimType dtype = expr.ty();
  return dtype.IsScalar() && (IsIntType(dtype) || IsUIntType(dtype));
}

int64_t CheckedAdd(int64_t lhs, int64_t rhs, const std::string &op_name,
                   const Location &loc) {
  __int128 result = static_cast<__int128>(lhs) + rhs;
  if (result < std::numeric_limits<int64_t>::min() ||
      result > std::numeric_limits<int64_t>::max()) {
    Fail(op_name + " integer arithmetic overflows int64 while sizing the "
                   "access envelope",
         loc);
  }
  return static_cast<int64_t>(result);
}

int64_t CheckedMul(int64_t lhs, int64_t rhs, const std::string &op_name,
                   const Location &loc) {
  __int128 result = static_cast<__int128>(lhs) * rhs;
  if (result < std::numeric_limits<int64_t>::min() ||
      result > std::numeric_limits<int64_t>::max()) {
    Fail(op_name + " integer arithmetic overflows int64 while sizing the "
                   "access envelope",
         loc);
  }
  return static_cast<int64_t>(result);
}

int64_t CheckedNeg(int64_t value, const std::string &op_name,
                   const Location &loc) {
  __int128 result = -static_cast<__int128>(value);
  if (result > std::numeric_limits<int64_t>::max()) {
    Fail(op_name + " integer arithmetic overflows int64 while sizing the "
                   "access envelope",
         loc);
  }
  return static_cast<int64_t>(result);
}

int64_t CeilDiv(int64_t value, int64_t divisor, const std::string &op_name,
                const Location &loc) {
  TVM_FFI_ICHECK_GT(divisor, 0);
  __int128 numerator = static_cast<__int128>(value) + divisor - 1;
  if (numerator > std::numeric_limits<int64_t>::max()) {
    Fail(op_name + " integer arithmetic overflows int64 while sizing the "
                   "access envelope",
         loc);
  }
  return static_cast<int64_t>(numerator) / divisor;
}

std::optional<Any> FindAnnotation(const CallObj *call, const char *key) {
  if (!call->attrs.has_value()) {
    return std::nullopt;
  }
  if (const auto *dict = call->attrs.as<DictAttrsObj>()) {
    auto val = dict->dict.Get(String(key));
    if (val.has_value()) {
      return val;
    }
  }
  return std::nullopt;
}

// vload/vstore have no dist_mode parameter: their access shape is described
// only by stride, block_stride and group.  Reject the annotation before parsing
// operands, computing an envelope or constructing a descriptor, so it can never
// be interpreted as a supported layout or silently dropped.
void RejectDistModeAnnotation(const CallObj *call, const std::string &op_name,
                              const Location &loc) {
  if (FindAnnotation(call, "dist_mode").has_value()) {
    Fail(op_name + " does not accept a dist_mode annotation; remove it and "
                   "regenerate the VMI memory access",
         loc);
  }
}

std::optional<PrimExpr> AnnotationExpr(const CallObj *call, const char *key,
                                       const std::string &op_name,
                                       const Location &loc) {
  std::optional<Any> value = FindAnnotation(call, key);
  if (!value.has_value()) {
    return std::nullopt;
  }
  if (auto expr = value.value().try_cast<PrimExpr>()) {
    return expr.value();
  }
  if (auto raw_int = value.value().try_cast<int64_t>()) {
    return IntConst(raw_int.value());
  }
  Fail(op_name + " annotation `" + key + "` must be a scalar expression", loc);
}

std::optional<int64_t> AnnotationInt(const CallObj *call, const char *key,
                                     const std::string &op_name,
                                     const Location &loc) {
  std::optional<PrimExpr> expr = AnnotationExpr(call, key, op_name, loc);
  if (!expr.has_value()) {
    return std::nullopt;
  }
  return ConstInt(expr.value());
}

// ---------------------------------------------------------------------------
// Buffer and index helpers
// ---------------------------------------------------------------------------
bool IsUbScope(const String &scope) {
  // These are TileLang TIR TensorVar scopes; PTO's ``ub`` pointer address
  // space is emitted later and is not a valid TensorVar scope.
  return scope == "shared" || scope == "shared.dyn";
}

void ValidateUbBuffer(const TensorVar &buffer, const std::string &op_name,
                      const Location &loc) {
  String scope = buffer.scope().name();
  if (!IsUbScope(scope)) {
    Fail(op_name + " requires a UB pointer, got buffer scope '" +
             std::string(scope.c_str(), scope.size()) + "'",
         loc);
  }
  if (buffer.ty()->layout.has_value() &&
      !MatchShapeStridePattern(buffer.ty()).has_value()) {
    Fail(op_name +
             " requires a single scalar linear buffer address, but buffer '" +
             std::string(buffer->name.c_str(), buffer->name.size()) +
             "' declares a non-strided layout",
         loc);
  }
}

Array<PrimExpr> BufferZeros(const TensorVar &buffer) {
  Array<PrimExpr> shape = buffer.shape();
  PrimType dtype = shape.empty() ? PrimType::Int(32) : shape[0].ty();
  Array<PrimExpr> starts;
  starts.reserve(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    starts.push_back(MakeZero(dtype));
  }
  return starts;
}

Array<PrimExpr> LoadStarts(const TensorLoadObj *load, const TensorVar &buffer,
                           bool allow_ramp, const std::string &op_name,
                           const Location &loc) {
  Array<PrimExpr> shape = buffer.shape();
  if (load->indices.size() != shape.size()) {
    Fail(op_name + " requires a full-rank buffer address, got " +
             std::to_string(load->indices.size()) + " indices for rank " +
             std::to_string(shape.size()),
         loc);
  }
  Array<PrimExpr> starts;
  for (PrimExpr index : load->indices) {
    if (allow_ramp) {
      if (const auto *ramp = index.as<prim::RampObj>()) {
        index = ramp->base;
      }
    }
    if (!IsIntegerScalar(index)) {
      Fail(op_name +
               " requires scalar integer buffer indices; vector indices cannot "
               "be reduced to one address start",
           loc);
    }
    starts.push_back(index);
  }
  return starts;
}

void ValidateLinearAddress(const TensorVar &buffer,
                           const Array<PrimExpr> &starts,
                           const std::string &op_name, const Location &loc) {
  Array<PrimExpr> offsets = buffer.ty()->ElemOffset(starts);
  Array<PrimExpr> origin = buffer.ty()->ElemOffset(BufferZeros(buffer));
  if (offsets.size() != 1 || origin.size() != 1) {
    Fail(op_name +
             " requires a single scalar linear buffer address; axis separators "
             "and multiple address spaces are not supported",
         loc);
  }
}

std::optional<PrimExpr> RelativeOffset(const TensorVar &buffer,
                                       const Array<PrimExpr> &starts) {
  Array<PrimExpr> shape = buffer.shape();
  if (shape.empty() || starts.size() != shape.size()) {
    return std::nullopt;
  }
  Array<PrimExpr> offsets = buffer.ty()->ElemOffset(starts);
  Array<PrimExpr> origin = buffer.ty()->ElemOffset(BufferZeros(buffer));
  if (offsets.size() != 1 || origin.size() != 1) {
    return std::nullopt;
  }
  return offsets[0] - origin[0];
}

bool IsTightBuffer(const TensorVar &buffer) {
  Array<PrimExpr> shape = buffer.shape();
  size_t ndim = shape.size();
  if (ndim == 0) {
    return false;
  }
  if (buffer.ty()->HasDefaultLayout()) {
    return true;
  }
  auto pattern = MatchShapeStridePattern(buffer.ty());
  if (!pattern.has_value()) {
    return false;
  }
  auto [pat_shape, strides, elem_offset] = pattern.value();
  (void)pat_shape;
  (void)elem_offset;
  if (strides.size() != ndim) {
    return false;
  }
  int64_t expected = 1;
  for (size_t dim = ndim; dim-- > 0;) {
    std::optional<int64_t> stride = ConstInt(strides[dim]);
    if (!stride.has_value() || stride.value() != expected) {
      return false;
    }
    if (dim > 0) {
      std::optional<int64_t> length = ConstInt(shape[dim]);
      if (!length.has_value() || length.value() <= 0) {
        return false;
      }
      __int128 next = static_cast<__int128>(expected) * length.value();
      if (next > std::numeric_limits<int64_t>::max()) {
        return false;
      }
      expected = static_cast<int64_t>(next);
    }
  }
  return true;
}

bool IsUnitStride1d(const TensorVar &buffer) {
  if (buffer.shape().size() != 1) {
    return false;
  }
  if (buffer.ty()->HasDefaultLayout()) {
    return true;
  }
  auto pattern = MatchShapeStridePattern(buffer.ty());
  if (!pattern.has_value()) {
    return false;
  }
  auto [pat_shape, strides, elem_offset] = pattern.value();
  (void)pat_shape;
  (void)elem_offset;
  if (strides.size() != 1) {
    return false;
  }
  std::optional<int64_t> stride = ConstInt(strides[0]);
  return stride.has_value() && stride.value() == 1;
}

bool PaddedRowMajor(AnalyzerContext *analyzer, const TensorVar &buffer) {
  Array<PrimExpr> shape = buffer.shape();
  size_t ndim = shape.size();
  if (ndim == 0 || !buffer.ty()->layout.has_value()) {
    return false;
  }
  auto pattern = MatchShapeStridePattern(buffer.ty());
  if (!pattern.has_value()) {
    return false;
  }
  auto [pat_shape, strides, elem_offset] = pattern.value();
  (void)pat_shape;
  (void)elem_offset;
  if (strides.size() != ndim) {
    return false;
  }
  int64_t dense_stride = 1;
  for (size_t dim = ndim; dim-- > 0;) {
    if (!analyzer->CanProve(strides[dim] >= IntConst(dense_stride))) {
      return false;
    }
    if (dim > 0) {
      std::optional<int64_t> length = ConstInt(shape[dim]);
      if (!length.has_value() || length.value() <= 0) {
        return false;
      }
      __int128 next = static_cast<__int128>(dense_stride) * length.value();
      if (next > std::numeric_limits<int64_t>::max()) {
        return false;
      }
      dense_stride = static_cast<int64_t>(next);
    }
  }
  return true;
}

std::optional<PrimExpr> WholeBufferSpan(AnalyzerContext *analyzer,
                                        const TensorVar &buffer) {
  if (!IsTightBuffer(buffer)) {
    return std::nullopt;
  }
  Array<PrimExpr> shape = buffer.shape();
  if (shape.size() == 1) {
    std::optional<int64_t> length = ConstInt(shape[0]);
    if (length.has_value()) {
      if (length.value() <= 0) {
        return std::nullopt;
      }
      return IntConst(length.value());
    }
    if (analyzer->CanProve(shape[0] > 0)) {
      return shape[0];
    }
    return std::nullopt;
  }
  int64_t span = 1;
  for (const PrimExpr &dim : shape) {
    std::optional<int64_t> length = ConstInt(dim);
    if (!length.has_value() || length.value() <= 0) {
      return std::nullopt;
    }
    __int128 next = static_cast<__int128>(span) * length.value();
    if (next > std::numeric_limits<int64_t>::max()) {
      return std::nullopt;
    }
    span = static_cast<int64_t>(next);
  }
  return IntConst(span);
}

// ---------------------------------------------------------------------------
// Access envelope
// ---------------------------------------------------------------------------
struct VmiModes {
  std::optional<PrimExpr> stride;
  std::optional<PrimExpr> block_stride;
  std::optional<PrimExpr> group;
};

VmiModes ParseModes(const CallObj *call, const std::string &op_name,
                    const Location &loc) {
  VmiModes modes;
  modes.stride = AnnotationExpr(call, "stride", op_name, loc);
  modes.block_stride = AnnotationExpr(call, "block_stride", op_name, loc);
  modes.group = AnnotationExpr(call, "group", op_name, loc);

  if (modes.group.has_value()) {
    if (modes.block_stride.has_value()) {
      Fail(op_name + " does not allow block_stride together with group", loc);
    }
    if (!modes.stride.has_value()) {
      Fail(op_name + " with group=... requires stride", loc);
    }
    return modes;
  }

  if (modes.block_stride.has_value()) {
    if (modes.stride.has_value()) {
      Fail(op_name + " does not allow stride together with block_stride", loc);
    }
    return modes;
  }

  if (modes.stride.has_value()) {
    Fail(op_name + " accepts stride only when group is provided", loc);
  }
  return modes;
}

int64_t GroupConstant(const std::optional<PrimExpr> &group,
                      const std::string &op_name, const Location &loc) {
  std::optional<int64_t> value = ConstInt(group.value());
  if (!value.has_value()) {
    Fail(op_name + " group has no proven bounds for this buffer view", loc);
  }
  if (value.value() <= 0) {
    Fail(op_name + " requires group to be a positive integer, got " +
             std::to_string(value.value()),
         loc);
  }
  return value.value();
}

std::pair<int64_t, int64_t> GroupEnvelope(const VmiModes &modes, int64_t lanes,
                                          PrimType elem_dtype, bool is_load,
                                          const std::string &op_name,
                                          const Location &loc) {
  int64_t group = GroupConstant(modes.group, op_name, loc);
  int64_t per_group;
  if (lanes <= group) {
    per_group = 1;
  } else {
    per_group = CeilDiv(lanes, group, op_name, loc);
    if (is_load) {
      int bits = elem_dtype.bits();
      if (bits <= 0) {
        Fail(op_name +
                 " the physical element width is unknown, so the complete "
                 "physical vector width cannot be computed",
             loc);
      }
      int64_t vector_elements = std::max<int64_t>(1, 2048 / bits);
      per_group = CheckedMul(CeilDiv(per_group, vector_elements, op_name, loc),
                             vector_elements, op_name, loc);
    }
  }
  std::optional<int64_t> stride = ConstInt(modes.stride.value());
  if (!stride.has_value()) {
    if (group == 1) {
      return {0, per_group};
    }
    Fail(op_name + " group stride has no proven bounds for this buffer view",
         loc);
  }
  int64_t displacement = CheckedMul(group - 1, stride.value(), op_name, loc);
  int64_t low = std::min<int64_t>(0, displacement);
  int64_t high =
      CheckedAdd(std::max<int64_t>(0, displacement), per_group, op_name, loc);
  return {low, high};
}

std::pair<int64_t, int64_t> BlockEnvelope(const std::optional<PrimExpr> &block,
                                          int64_t lanes, PrimType elem_dtype,
                                          const std::string &op_name,
                                          const Location &loc) {
  int bits = elem_dtype.bits();
  if (bits <= 0) {
    Fail(op_name + " the physical element width is unknown, so the complete "
                   "block-stride footprint cannot be computed",
         loc);
  }
  int64_t elements_per_block = std::max<int64_t>(1, 256 / bits);
  int64_t vector_elements = std::max<int64_t>(1, 2048 / bits);
  int64_t chunks = CeilDiv(lanes, vector_elements, op_name, loc);
  int64_t blocks_per_chunk =
      std::max<int64_t>(1, vector_elements / elements_per_block);
  int64_t blocks = CheckedMul(chunks, blocks_per_chunk, op_name, loc);
  std::optional<int64_t> block_const = ConstInt(block.value());
  if (!block_const.has_value()) {
    Fail(op_name + " block stride has no proven bounds for this buffer view",
         loc);
  }
  if (block_const.value() < 0) {
    Fail(op_name +
             " negative block-stride control words have no proven physical "
             "bounds",
         loc);
  }
  int64_t high =
      CheckedAdd(CheckedMul(CheckedMul(CheckedAdd(blocks, -1, op_name, loc),
                                       block_const.value(), op_name, loc),
                            elements_per_block, op_name, loc),
                 elements_per_block, op_name, loc);
  return {0, high};
}

bool SupportsScalarBroadcastLoad(PrimType dtype) {
  if (!dtype.IsScalar()) {
    return false;
  }
  if (IsIntType(dtype) || IsUIntType(dtype)) {
    return dtype.bits() == 8 || dtype.bits() == 16 || dtype.bits() == 32;
  }
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3fn) ||
      dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2)) {
    return true;
  }
  if (dtype.MatchesCode(DLDataTypeCode::kDLBfloat)) {
    return true;
  }
  return dtype.MatchesCode(DLDataTypeCode::kDLFloat) &&
         (dtype.bits() == 16 || dtype.bits() == 32);
}

std::pair<int64_t, int64_t> AccessEnvelope(const VmiModes &modes, int64_t lanes,
                                           PrimType elem_dtype, bool is_load,
                                           const std::string &op_name,
                                           const Location &loc) {
  if (modes.group.has_value()) {
    return GroupEnvelope(modes, lanes, elem_dtype, is_load, op_name, loc);
  }
  if (modes.block_stride.has_value()) {
    return BlockEnvelope(modes.block_stride, lanes, elem_dtype, op_name, loc);
  }
  if (elem_dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn)) {
    // Genuine FP4 descriptors stay in logical element units; the later
    // RewriteFp4ToFp4x2 performs the single physical packing.
    return {0, lanes};
  }
  if (is_load && lanes == 1 && SupportsScalarBroadcastLoad(elem_dtype)) {
    return {0, 1};
  }
  if (is_load) {
    int bits = elem_dtype.bits();
    if (bits <= 0) {
      Fail(op_name + " the physical element width is unknown, so the complete "
                     "physical vector width cannot be computed",
           loc);
    }
    int64_t vector_elements = std::max<int64_t>(1, 2048 / bits);
    return {0, CheckedMul(CeilDiv(lanes, vector_elements, op_name, loc),
                          vector_elements, op_name, loc)};
  }
  return {0, lanes};
}

// ---------------------------------------------------------------------------
// Address parsing
// ---------------------------------------------------------------------------
struct AccessAddress {
  bool explicit_address{false};
  // True when the source operand is a handle Var resolved through a direct
  // Bind/Let to tl.access_ptr.  Indexed descriptors copied from such a binding
  // must not re-read memory or execute calls at the use point.
  bool from_binding{false};
  Expr source_operand{ffi::UnsafeInit{}};
  TensorVar buffer{ffi::UnsafeInit{}};
  Array<PrimExpr> starts;
  Optional<PrimExpr> extent;
  int rw_mask{0};
};

bool IsStableExtentExpr(const PrimExpr &extent) {
  class StabilityChecker : public StmtExprVisitor {
  public:
    using StmtExprVisitor::Visit;
    bool stable{true};
    Optional<VisitInterrupt> Visit(AnyView value) final {
      if (!stable) {
        return VisitInterrupt();
      }
      if (auto expr_opt = value.try_cast<PrimExpr>()) {
        const PrimExpr &node = expr_opt.value();
        if (!(node.as<VarObj>() || node.as<IntImmObj>() ||
              node.as<prim::CastObj>() || node.as<prim::AddObj>() ||
              node.as<prim::SubObj>() || node.as<prim::MulObj>() ||
              node.as<prim::FloorDivObj>() || node.as<prim::FloorModObj>() ||
              node.as<prim::MinObj>() || node.as<prim::MaxObj>())) {
          stable = false;
          return VisitInterrupt();
        }
      }
      return StmtExprVisitor::Visit(value);
    }
  };
  auto checker = ffi::make_object<StabilityChecker>();
  checker->Visit(extent);
  return checker->stable;
}

AccessAddress ParseAccessPtrCall(const CallObj *call,
                                 const Expr &source_operand, bool is_load,
                                 const std::string &op_name,
                                 const Location &loc) {
  if (call->args.size() != 3) {
    Fail(op_name + " requires a three-argument tl.access_ptr descriptor, got " +
             std::to_string(call->args.size()),
         loc);
  }
  Expr base = call->args[0];
  PrimExpr extent = call->args[1].as_or_throw<PrimExpr>();
  PrimExpr mask = call->args[2].as_or_throw<PrimExpr>();
  const auto *base_load = base.as<TensorLoadObj>();
  if (base_load == nullptr) {
    Fail(op_name +
             " requires tl.access_ptr to be constructed from a TensorLoad base",
         loc);
  }
  const auto *mask_imm = mask.as<IntImmObj>();
  if (mask_imm == nullptr || IsBoolType(mask.ty())) {
    Fail(op_name +
             " requires a valid tl.access_ptr rw_mask (1, 2, or 3), got wrong "
             "operand",
         loc);
  }
  int64_t mask_val = IntImmVal(mask_imm);
  if (mask_val != 1 && mask_val != 2 && mask_val != 3) {
    Fail(op_name +
             " requires a valid tl.access_ptr rw_mask (1, 2, or 3), got wrong "
             "operand",
         loc);
  }
  int rw_mask = static_cast<int>(mask_val);
  if (is_load && (rw_mask & 1) == 0) {
    Fail(op_name +
             " requires the explicit descriptor to declare read access, got "
             "rw_mask=" +
             std::to_string(rw_mask),
         loc);
  }
  if (!is_load && (rw_mask & 2) == 0) {
    Fail(op_name +
             " requires the explicit descriptor to declare write access, got "
             "rw_mask=" +
             std::to_string(rw_mask),
         loc);
  }
  if (!IsIntegerScalar(extent) || !IsStableExtentExpr(extent)) {
    Fail(op_name +
             " requires a stable scalar integer tl.access_ptr extent, got a "
             "non-stable expression",
         loc);
  }
  TensorVar buffer = base_load->source.as_or_throw<TensorVar>();
  ValidateUbBuffer(buffer, op_name, loc);
  Array<PrimExpr> starts =
      LoadStarts(base_load, buffer, /*allow_ramp=*/false, op_name, loc);
  ValidateLinearAddress(buffer, starts, op_name, loc);
  AccessAddress address;
  address.explicit_address = true;
  address.source_operand = source_operand;
  address.buffer = buffer;
  address.starts = starts;
  address.extent = extent;
  address.rw_mask = rw_mask;
  return address;
}

AccessAddress ParseAutoAddress(const Expr &operand, const std::string &op_name,
                               const Location &loc) {
  if (const auto *load = operand.as<TensorLoadObj>()) {
    TensorVar buffer = load->source.as_or_throw<TensorVar>();
    ValidateUbBuffer(buffer, op_name, loc);
    Array<PrimExpr> starts =
        LoadStarts(load, buffer, /*allow_ramp=*/true, op_name, loc);
    ValidateLinearAddress(buffer, starts, op_name, loc);
    AccessAddress address;
    address.explicit_address = false;
    address.source_operand = TensorLoad(buffer, starts);
    address.buffer = buffer;
    address.starts = starts;
    return address;
  }
  if (std::optional<TensorVar> buffer = operand.as<TensorVar>()) {
    ValidateUbBuffer(buffer.value(), op_name, loc);
    Array<PrimExpr> starts = BufferZeros(buffer.value());
    ValidateLinearAddress(buffer.value(), starts, op_name, loc);
    AccessAddress address;
    address.explicit_address = false;
    address.source_operand = TensorLoad(buffer.value(), starts);
    address.buffer = buffer.value();
    address.starts = starts;
    return address;
  }
  Fail(op_name +
           " requires a TensorVar address or an explicit tl.access_ptr; got an "
           "unsupported operand",
       loc);
}

std::optional<Expr>
LookupBind(const std::vector<std::pair<Var, Expr>> &bindings, const Var &var) {
  for (auto it = bindings.rbegin(); it != bindings.rend(); ++it) {
    if (it->first.same_as(var)) {
      return it->second;
    }
  }
  return std::nullopt;
}

AccessAddress ParseAddress(const Expr &operand, bool is_load,
                           const std::string &op_name, const Location &loc,
                           const std::vector<std::pair<Var, Expr>> &bindings) {
  if (IsNonTensorVar(operand)) {
    Var handle = operand.as_or_throw<Var>();
    if (!IsHandleExprOrType(handle->ty)) {
      Fail(op_name +
               " requires a TensorVar address or an explicit tl.access_ptr; "
               "got a scalar variable instead of a handle",
           loc);
    }
    std::optional<Expr> bound = LookupBind(bindings, handle);
    if (!bound.has_value()) {
      Fail(op_name +
               " requires a TensorVar address or an explicit tl.access_ptr; "
               "got a handle with no recoverable definition",
           loc);
    }
    if (IsNonTensorVar(*bound)) {
      Fail(op_name + " does not support multi-level pointer aliases; bind the "
                     "tl.access_ptr result directly",
           loc);
    }
    const auto *bound_call = bound->as<CallObj>();
    if (bound_call != nullptr && bound_call->op.same_as(AccessPtrOp())) {
      if (!IsHandleExprOrType(bound_call->ty)) {
        Fail(op_name + " requires a bound tl.access_ptr to produce a handle",
             loc);
      }
      AccessAddress address =
          ParseAccessPtrCall(bound_call, operand, is_load, op_name, loc);
      address.from_binding = true;
      return address;
    }
    if (bound->as<TensorLoadObj>() != nullptr ||
        bound->as<TensorVar>().has_value() ||
        bound->as<TensorRegion>().has_value()) {
      Fail(op_name +
               " requires a pointer-producing tl.access_ptr; got a value alias "
               "of a buffer address",
           loc);
    }
    Fail(op_name +
             " requires a TensorVar address or an explicit tl.access_ptr; got "
             "an unsupported handle definition",
         loc);
  }
  if (const auto *call = operand.as<CallObj>()) {
    if (!call->op.same_as(AccessPtrOp()) || !IsHandleExprOrType(call->ty)) {
      Fail(op_name +
               " requires a TensorVar address or an explicit tl.access_ptr",
           loc);
    }
    return ParseAccessPtrCall(call, operand, is_load, op_name, loc);
  }
  return ParseAutoAddress(operand, op_name, loc);
}

// ---------------------------------------------------------------------------
// Descriptor plans and the shared acceptance exit
// ---------------------------------------------------------------------------
enum class RejectionKind { kNone, kExtent, kAddress, kLow, kHigh };

struct Rejection {
  RejectionKind kind{RejectionKind::kNone};
  std::string message;
};

bool Accepted(const Rejection &rejection) {
  return rejection.kind == RejectionKind::kNone;
}

struct DescriptorPlan {
  Array<PrimExpr> starts;
  PrimExpr extent{ffi::UnsafeInit{}};
  PrimExpr offset{ffi::UnsafeInit{}};
  std::optional<PrimExpr> relative;
};

Rejection AcceptPlan(AnalyzerContext *analyzer, const AccessAddress &address,
                     const DescriptorPlan &plan, int64_t low, int64_t high) {
  std::optional<int64_t> constant = ConstInt(plan.extent);
  if (constant.has_value()) {
    if (constant.value() <= 0) {
      return {RejectionKind::kExtent,
              "the descriptor extent must be positive, got " +
                  std::to_string(constant.value())};
    }
  } else if (!analyzer->CanProve(plan.extent > 0)) {
    return {RejectionKind::kExtent,
            "cannot prove the descriptor extent is positive"};
  }

  if (plan.relative.has_value()) {
    std::optional<PrimExpr> source_relative =
        RelativeOffset(address.buffer, address.starts);
    if (!source_relative.has_value() ||
        !analyzer->CanProveEqual(plan.relative.value() + plan.offset,
                                 source_relative.value())) {
      return {RejectionKind::kAddress,
              "the descriptor construction does not preserve the original "
              "access address"};
    }
  }

  if (!analyzer->CanProve(plan.offset + IntConst(low) >= 0)) {
    return {RejectionKind::kLow,
            "the complete physical access envelope starts below the "
            "descriptor: 0 <= instruction_offset + envelope_low cannot be "
            "proven"};
  }
  if (!analyzer->CanProve(plan.offset + IntConst(high) <= plan.extent)) {
    return {RejectionKind::kHigh,
            "the complete physical access envelope exceeds the descriptor: "
            "instruction_offset + envelope_high <= descriptor_extent cannot be "
            "proven"};
  }

  return {};
}

bool ProvablyNonNegativeStarts(AnalyzerContext *analyzer,
                               const AccessAddress &address) {
  for (const PrimExpr &start : address.starts) {
    if (!IsIntegerScalar(start) || !analyzer->CanProve(start >= 0)) {
      return false;
    }
  }
  return true;
}

std::string BufferContext(const TensorVar &buffer) {
  std::ostringstream oss;
  Array<PrimExpr> shape = buffer.shape();
  oss << "buffer '" << buffer->name << "': shape=[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) {
      oss << ", ";
    }
    oss << shape[i];
  }
  oss << "]";
  if (auto pattern = MatchShapeStridePattern(buffer.ty())) {
    auto [pat_shape, strides, elem_offset] = pattern.value();
    (void)pat_shape;
    if (buffer.ty()->layout.has_value() && !strides.empty()) {
      oss << ", strides=[";
      for (size_t i = 0; i < strides.size(); ++i) {
        if (i != 0) {
          oss << ", ";
        }
        oss << strides[i];
      }
      oss << "]";
    }
    oss << ", elem_offset=" << elem_offset;
  } else if (buffer.ty()->layout.has_value()) {
    oss << ", layout=" << buffer.ty()->layout.value();
  }
  return oss.str();
}

[[noreturn]] void FailDescriptor(const std::string &op_name,
                                 const std::string &reason,
                                 const TensorVar &buffer, const Location &loc) {
  Fail(op_name +
           " cannot construct a descriptor covering the complete physical "
           "access: " +
           reason + " (" + BufferContext(buffer) +
           "). No conservative range was generated; use an actual root buffer "
           "with a known finite range, or an explicit pointer whose declared "
           "extent covers this access.",
       loc);
}

DescriptorPlan LocalPlan(const AccessAddress &address, int64_t high) {
  DescriptorPlan plan;
  plan.starts = address.starts;
  plan.extent = IntConst(high);
  plan.offset = IntConst(0);
  return plan;
}

DescriptorPlan ChooseNegativePlan(AnalyzerContext *analyzer,
                                  const AccessAddress &address, int64_t low,
                                  int64_t high, bool /*is_load*/,
                                  const std::string &op_name,
                                  const Location &loc) {
  int64_t neg_low = CheckedNeg(low, op_name, loc);
  int64_t width = CheckedAdd(high, neg_low, op_name, loc);

  // Candidate 1: one-dimensional unit-stride lowest-address relocation.
  const auto *load = address.source_operand.as<TensorLoadObj>();
  if (load != nullptr && load->indices.size() == 1 &&
      IsUnitStride1d(address.buffer)) {
    PrimExpr shifted = load->indices[0] + IntConst(low);
    if (analyzer->CanProve(shifted >= 0)) {
      DescriptorPlan plan;
      plan.starts = {shifted};
      plan.extent = IntConst(width);
      plan.offset = IntConst(neg_low);
      plan.relative = RelativeOffset(address.buffer, plan.starts);
      if (plan.relative.has_value() &&
          Accepted(AcceptPlan(analyzer, address, plan, low, high))) {
        return plan;
      }
    }
  }

  // Candidate 2: padded origin prefix.
  std::optional<PrimExpr> source_relative =
      RelativeOffset(address.buffer, address.starts);
  if (source_relative.has_value() &&
      ProvablyNonNegativeStarts(analyzer, address) &&
      PaddedRowMajor(analyzer, address.buffer)) {
    DescriptorPlan plan;
    plan.starts = BufferZeros(address.buffer);
    plan.extent = analyzer->Simplify(source_relative.value() + IntConst(high));
    plan.offset = source_relative.value();
    plan.relative = IntConst(0);
    if (Accepted(AcceptPlan(analyzer, address, plan, low, high))) {
      return plan;
    }
  }

  // Candidate 3: whole tight-buffer origin.
  if (ProvablyNonNegativeStarts(analyzer, address)) {
    std::optional<PrimExpr> span = WholeBufferSpan(analyzer, address.buffer);
    if (span.has_value() && source_relative.has_value()) {
      DescriptorPlan plan;
      plan.starts = BufferZeros(address.buffer);
      plan.extent = span.value();
      plan.offset = source_relative.value();
      plan.relative = IntConst(0);
      if (Accepted(AcceptPlan(analyzer, address, plan, low, high))) {
        return plan;
      }
    }
  }

  std::string reason;
  if (!source_relative.has_value()) {
    reason = "the access address cannot be reduced to a single linear element "
             "offset";
  } else if (!ProvablyNonNegativeStarts(analyzer, address)) {
    reason =
        "the source index is negative or has no proven sign, so relocating the "
        "descriptor cannot preserve the address selected by negative-index "
        "legalization";
  } else if (analyzer->CanProve(source_relative.value() + IntConst(low) < 0)) {
    reason =
        "the finite access envelope starts below the buffer view origin and no "
        "constructible descriptor covers it";
  } else {
    reason = "cannot prove that any constructible descriptor covers the finite "
             "access envelope";
  }
  FailDescriptor(op_name, reason, address.buffer, loc);
}

DescriptorPlan ChooseLocalPlan(AnalyzerContext *analyzer,
                               const AccessAddress &address, int64_t low,
                               int64_t high, const std::string &op_name,
                               const Location &loc) {
  DescriptorPlan plan = LocalPlan(address, high);
  Rejection rejection = AcceptPlan(analyzer, address, plan, low, high);
  if (!Accepted(rejection)) {
    FailDescriptor(op_name, rejection.message, address.buffer, loc);
  }
  return plan;
}

PrimExpr ValidateExplicitDescriptor(AnalyzerContext *analyzer,
                                    const AccessAddress &address, int64_t low,
                                    int64_t high, const PrimExpr &delta,
                                    bool /*is_load*/,
                                    const std::string &op_name,
                                    const Location &loc) {
  if (!IsIntegerScalar(delta)) {
    Fail(op_name + " requires a scalar integer instruction offset", loc);
  }
  DescriptorPlan plan;
  plan.starts = address.starts;
  plan.extent = address.extent.value();
  plan.offset = delta;
  Rejection rejection = AcceptPlan(analyzer, address, plan, low, high);
  if (!Accepted(rejection)) {
    std::ostringstream oss;
    oss << op_name << " cannot verify the explicit access_ptr descriptor: "
        << rejection.message << " (" << BufferContext(address.buffer)
        << ", descriptor_extent=" << address.extent.value()
        << ", instruction_offset=" << delta << ", access_envelope=[" << low
        << ", " << high << "))";
    Fail(oss.str(), loc);
  }
  return delta;
}

PrimExpr PackFp4Offset(const PrimExpr &offset, const std::string &op_name,
                       const Location &loc) {
  std::optional<int64_t> constant = ConstInt(offset);
  if (constant.has_value()) {
    if (constant.value() % 2 != 0) {
      Fail(op_name + " requires an even FP4 element offset, got " +
               std::to_string(constant.value()),
           loc);
    }
    return IntConst(constant.value() / 2);
  }
  return tvm::floordiv(offset, IntConst(2));
}

Expr MakeDescriptor(const TensorVar &buffer, const Array<PrimExpr> &starts,
                    const PrimExpr &extent, int rw_mask) {
  return Call(buffer.ty()->DataPtrType(), AccessPtrOp(),
              {TensorLoad(buffer, starts), extent, IntImm::Int32(rw_mask)});
}

// ---------------------------------------------------------------------------
// Indexed owner identity, layout and capacity
// ---------------------------------------------------------------------------
Var ResolveStorageRoot(
    const Expr &expr,
    const std::unordered_map<const VarObj *, Var> &storage_roots) {
  if (const auto *var = expr.as<VarObj>()) {
    auto it = storage_roots.find(var);
    if (it != storage_roots.end()) {
      return it->second;
    }
    return GetRef<Var>(var);
  }
  if (const auto *load = expr.as<TensorLoadObj>()) {
    return ResolveStorageRoot(load->source, storage_roots);
  }
  if (const auto *call = expr.as<CallObj>()) {
    if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
         call->op.same_as(tirx::decl_tensor_op()) ||
         call->op.same_as(tirx::reinterpret_op()) ||
         call->op.same_as(tirx::ptr_byte_offset_op()) ||
         call->op.same_as(tirx::handle_add_byte_offset_op()) ||
         call->op.same_as(AccessPtrOp())) &&
        !call->args.empty()) {
      return ResolveStorageRoot(call->args[0], storage_roots);
    }
  }
  return Var{ffi::UnsafeInit{}};
}

TensorVar FindAllocationOwner(
    const std::vector<TensorVar> &active_allocations, const TensorVar &source,
    const std::unordered_map<const VarObj *, Var> &storage_roots,
    const std::string &op_name, const Location &loc) {
  Var source_root = ResolveStorageRoot(source, storage_roots);
  std::optional<TensorVar> owner;
  for (const TensorVar &buffer : active_allocations) {
    Var buf_root = ResolveStorageRoot(buffer, storage_roots);
    if (!buf_root.same_as(source_root)) {
      continue;
    }
    if (!owner.has_value()) {
      owner = buffer;
    } else if (!owner->same_as(buffer)) {
      Fail(op_name +
               " found multiple active allocations sharing the source data; "
               "the owner is ambiguous, and different allocation objects are "
               "never merged by data pointer",
           loc);
    }
  }
  if (!owner.has_value()) {
    Fail(op_name +
             " requires a unique local allocation that is active at this "
             "position and owns the source data; no active allocation was "
             "found (a parameter, view, or full-function collection table is "
             "not an owner)",
         loc);
  }
  return owner.value();
}

std::optional<std::string> OwnerTightReason(AnalyzerContext *analyzer,
                                            const TensorVar &owner) {
  Array<PrimExpr> shape = owner.shape();
  size_t ndim = shape.size();
  if (ndim == 0) {
    return std::string("the owner has no dimensions");
  }
  if (owner.ty()->HasDefaultLayout()) {
    return std::nullopt;
  }
  auto pattern = MatchShapeStridePattern(owner.ty());
  if (!pattern.has_value()) {
    return std::string("the owner has a non-strided layout");
  }
  auto [pat_shape, strides, elem_offset] = pattern.value();
  (void)pat_shape;
  (void)elem_offset;
  if (strides.size() != ndim) {
    return std::string("the owner stride rank ") +
           std::to_string(strides.size()) + " does not match its rank " +
           std::to_string(ndim);
  }
  // Compute the expected tight strides from the inner shape dimensions in a
  // value-preserving int64 domain.  Multiplying in the shape dtype wraps: for
  // shape (2, 67108865, 64) the int32 product 67108865 * 64 becomes 64, which
  // would accept an overlapping stride[0]=64 and reject the mathematically
  // tight stride[0]=4294967360.  The layout contract itself is unchanged.
  PrimExpr expected = IntImm::Int64(1);
  for (size_t dim = ndim; dim-- > 0;) {
    const PrimExpr &stride = strides[dim];
    if (!RepresentableInInt64(analyzer, stride)) {
      std::ostringstream oss;
      oss << "the owner layout is not provably tight row-major: stride[" << dim
          << "]=" << stride
          << " has an unsigned 64-bit range that cannot be compared without "
             "losing integer precision";
      return oss.str();
    }
    if (!analyzer->CanProveEqual(WidenToInt64(stride), expected)) {
      std::ostringstream oss;
      oss << "the owner layout is not provably tight row-major: stride[" << dim
          << "]=" << stride << " does not equal the expected " << expected;
      return oss.str();
    }
    if (dim > 0) {
      const PrimExpr &factor = shape[dim];
      if (!RepresentableInInt64(analyzer, factor)) {
        std::ostringstream oss;
        oss << "the owner layout is not provably tight row-major: dimension "
            << dim << " has an unsigned 64-bit length that cannot be widened "
            << "without losing integer precision";
        return oss.str();
      }
      __int128 product_bound =
          static_cast<__int128>(analyzer->ConstIntBound(expected)->max_value) *
          static_cast<__int128>(analyzer->ConstIntBound(factor)->max_value);
      if (product_bound > std::numeric_limits<int64_t>::max()) {
        std::ostringstream oss;
        oss << "the owner layout is not provably tight row-major within the "
               "signed 64-bit range: the expected stride outside dimension "
            << dim - 1 << " is the product of dimensions " << dim << ".."
            << ndim - 1 << ", whose upper bound exceeds int64";
        return oss.str();
      }
      expected = analyzer->Simplify(expected * WidenToInt64(factor));
    }
  }
  return std::nullopt;
}

PrimExpr OwnerExtent(AnalyzerContext *analyzer, const TensorVar &owner,
                     const std::string &op_name, const Location &loc) {
  bool all_static = true;
  int64_t static_extent = 1;
  int64_t max_extent = 1;
  int unbounded = 0;
  bool unbounded_uint = false;

  auto capacity_failure = [&](const std::string &detail) {
    Fail(op_name +
             " cannot represent the whole-owner element capacity as a stable "
             "descriptor extent: " +
             detail,
         loc);
  };

  Array<PrimExpr> shape_arr = owner.shape();
  for (size_t dim = 0; dim < shape_arr.size(); ++dim) {
    const PrimExpr &shape = shape_arr[dim];
    std::optional<int64_t> length = ConstInt(shape);
    int64_t factor_bound = 1;
    if (length.has_value()) {
      if (length.value() <= 0) {
        Fail(op_name + " owner dimension " + std::to_string(dim) +
                 " has non-positive length " + std::to_string(length.value()),
             loc);
      }
      static_extent = CheckedMul(static_extent, length.value(), op_name, loc);
      factor_bound = length.value();
    } else {
      all_static = false;
      if (!analyzer->CanProve(shape > 0)) {
        Fail(op_name + " cannot prove owner dimension " + std::to_string(dim) +
                 " is positive",
             loc);
      }
      if (!analyzer->CanProveEqual(shape, IntConst(1))) {
        sym::ConstIntBound bound = analyzer->ConstIntBound(shape);
        if (bound->max_value == sym::ConstIntBoundObj::kPosInf) {
          ++unbounded;
          unbounded_uint = unbounded_uint || IsUIntType(shape.ty());
        } else {
          if (bound->max_value <= 0) {
            capacity_failure("dimension " + std::to_string(dim) +
                             " has no positive upper bound");
          }
          factor_bound = bound->max_value;
        }
      }
    }
    if (factor_bound > 1) {
      __int128 next = static_cast<__int128>(max_extent) * factor_bound;
      if (next > std::numeric_limits<int64_t>::max()) {
        capacity_failure("the shape product exceeds the int64 capacity range");
      }
      max_extent = static_cast<int64_t>(next);
    }
  }
  if (all_static) {
    return IntImm::Int64(static_extent);
  }
  if (unbounded > 0) {
    if (unbounded > 1 || max_extent > 1 || unbounded_uint) {
      capacity_failure(
          "a symbolic owner dimension has no finite upper bound, so the shape "
          "product cannot be proven representable in int64");
    }
  }

  PrimExpr extent = IntImm::Int64(1);
  for (const PrimExpr &shape : shape_arr) {
    PrimExpr factor = analyzer->CanProveEqual(shape, IntConst(1))
                          ? PrimExpr(IntImm::Int64(1))
                          : WidenToInt64(shape);
    extent = extent * factor;
  }
  AnalyzerContext local_analyzer;
  extent = local_analyzer.Simplify(extent);
  if (!analyzer->CanProve(extent > 0)) {
    Fail(op_name +
             " cannot prove the whole-owner element capacity is positive; the "
             "owner shape product is not a stable capacity proof",
         loc);
  }
  return extent;
}

bool StableIndexedAddressNode(const PrimExpr &node) {
  return IsNonTensorVar(node) || node.as<IntImmObj>() ||
         node.as<prim::CastObj>() || node.as<prim::AddObj>() ||
         node.as<prim::SubObj>() || node.as<prim::MulObj>() ||
         node.as<prim::FloorDivObj>() || node.as<prim::FloorModObj>() ||
         node.as<prim::MinObj>() || node.as<prim::MaxObj>();
}

bool StableOwnerCapacityNode(const PrimExpr &node) {
  return StableIndexedAddressNode(node) || node.as<prim::DivObj>() ||
         node.as<prim::ModObj>() || node.as<prim::SelectObj>() ||
         node.as<prim::EQObj>() || node.as<prim::NEObj>() ||
         node.as<prim::LTObj>() || node.as<prim::LEObj>() ||
         node.as<prim::GTObj>() || node.as<prim::GEObj>() ||
         node.as<prim::AndObj>() || node.as<prim::OrObj>() ||
         node.as<prim::NotObj>();
}

struct ExpressionStabilityScan {
  bool has_load = false;
  bool has_call = false;
  std::string first_unstable_type;
};

ExpressionStabilityScan
ScanExpressionStability(const PrimExpr &expr,
                        bool (*is_stable)(const PrimExpr &)) {
  class Scanner : public StmtExprVisitor {
  public:
    using StmtExprVisitor::Visit;
    Scanner(bool (*pred)(const PrimExpr &)) : pred_(pred) {}
    ExpressionStabilityScan scan;

    Optional<VisitInterrupt> Visit(AnyView value) final {
      if (auto expr_opt = value.try_cast<PrimExpr>()) {
        const PrimExpr &node = expr_opt.value();
        scan.has_load = scan.has_load || node.as<TensorLoadObj>() != nullptr;
        scan.has_call = scan.has_call || node.as<CallObj>() != nullptr;
        if (scan.first_unstable_type.empty() && !pred_(node)) {
          scan.first_unstable_type = node->GetTypeKey();
        }
      }
      return StmtExprVisitor::Visit(value);
    }

  private:
    bool (*pred_)(const PrimExpr &);
  };
  auto scanner = ffi::make_object<Scanner>(is_stable);
  scanner->Visit(expr);
  return scanner->scan;
}

std::optional<std::string>
OwnerCapacityStabilityReason(const TensorVar &owner) {
  Array<PrimExpr> shape_arr = owner.shape();
  for (size_t dim = 0; dim < shape_arr.size(); ++dim) {
    const PrimExpr &shape = shape_arr[dim];
    ExpressionStabilityScan scan =
        ScanExpressionStability(shape, StableOwnerCapacityNode);
    std::string reason;
    if (scan.has_load) {
      reason = "the shape re-reads a buffer at the use point; save the shape "
               "value in a scalar Var before allocating the owner";
    } else if (scan.has_call) {
      reason =
          "the shape executes a call at the use point; save the shape value "
          "in a scalar Var before allocating the owner";
    } else if (!scan.first_unstable_type.empty()) {
      std::ostringstream oss;
      oss << "the shape contains a non-stable node of type "
          << scan.first_unstable_type
          << "; save the shape value in a scalar Var before allocating the "
             "owner";
      reason = oss.str();
    }
    if (!reason.empty()) {
      std::ostringstream oss;
      oss << "owner capacity is not a stable snapshot: shape dimension " << dim
          << " (length " << shape << ", " << BufferContext(owner)
          << ") cannot be rebuilt at the use point: " << reason;
      return oss.str();
    }
  }
  return std::nullopt;
}

void CheckIndexedAddressSnapshot(const AccessAddress &address,
                                 const std::string &op_name,
                                 const Location &loc) {
  std::string reason;
  Array<PrimExpr> source_offsets =
      address.buffer.ty()->ElemOffset(address.starts);
  if (source_offsets.size() != 1) {
    reason =
        "the source address has multiple linear components; axis separators "
        "are not supported";
  } else {
    ExpressionStabilityScan stability =
        ScanExpressionStability(source_offsets[0], StableIndexedAddressNode);
    if (stability.has_load) {
      reason = "the coordinates re-read a buffer at the use point; save the "
               "scalar value in a variable before binding the pointer";
    } else if (stability.has_call) {
      reason =
          "the coordinates execute a call at the use point; save the scalar "
          "value in a variable before binding the pointer";
    } else if (!stability.first_unstable_type.empty()) {
      std::ostringstream oss;
      oss << "the coordinates contain a non-stable node of type "
          << stability.first_unstable_type;
      reason = oss.str();
    }
  }
  if (!reason.empty()) {
    Fail(op_name +
             " cannot rebuild the descriptor from a bound pointer because its "
             "address is not a stable snapshot: " +
             reason,
         loc);
  }
}

struct IndexedOwner {
  TensorVar buffer{ffi::UnsafeInit{}};
  PrimExpr origin{ffi::UnsafeInit{}};
  PrimExpr extent{ffi::UnsafeInit{}};
  Optional<Stmt> decl_stmt;
};

bool IsByteAddressableIndexedType(PrimType dtype) {
  return dtype.IsScalar() && !IsBoolType(dtype) &&
         !dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn) &&
         (dtype.bits() == 8 || dtype.bits() == 16 || dtype.bits() == 32);
}

void CheckInt64ProductBound(AnalyzerContext *analyzer, const PrimExpr &value,
                            int64_t factor, const std::string &op_name,
                            const Location &loc) {
  int64_t bound = analyzer->ConstIntBound(value)->max_value;
  if (bound == sym::ConstIntBoundObj::kPosInf ||
      bound > std::numeric_limits<int64_t>::max() / factor) {
    Fail(op_name + " cannot represent the owner bit capacity within int64 when "
                   "changing the descriptor element type",
         loc);
  }
}

PrimExpr ConvertOwnerCapacity(AnalyzerContext *analyzer,
                              const PrimExpr &owner_extent,
                              PrimType owner_dtype, PrimType access_dtype,
                              const std::string &op_name, const Location &loc) {
  if (!IsByteAddressableIndexedType(owner_dtype) ||
      !IsByteAddressableIndexedType(access_dtype)) {
    Fail(op_name + " supports dtype-changing indexed views only for scalar "
                   "byte-addressable storage types",
         loc);
  }
  int64_t owner_bits = owner_dtype.bits();
  int64_t access_bits = access_dtype.bits();
  CheckInt64ProductBound(analyzer, owner_extent, owner_bits, op_name, loc);
  AnalyzerContext local_analyzer;
  PrimExpr owner_bits_expr = MakeConst(owner_extent.ty(), owner_bits);
  PrimExpr access_bits_expr = MakeConst(owner_extent.ty(), access_bits);
  PrimExpr zero = MakeZero(owner_extent.ty());
  PrimExpr bit_capacity =
      local_analyzer.Simplify(owner_extent * owner_bits_expr);
  if (!analyzer->CanProve(tvm::floormod(bit_capacity, access_bits_expr) ==
                          zero)) {
    Fail(op_name +
             " cannot convert the whole-owner capacity to the access element "
             "type without truncating bits",
         loc);
  }
  PrimExpr extent =
      local_analyzer.Simplify(tvm::floordiv(bit_capacity, access_bits_expr));
  if (!analyzer->CanProve(extent > 0)) {
    Fail(op_name +
             " cannot prove a positive whole-owner capacity in the access "
             "element type",
         loc);
  }
  return extent;
}

std::pair<TensorVar, Stmt> MakeTypedOwnerView(const TensorVar &owner,
                                              PrimType access_dtype,
                                              const PrimExpr &extent) {
  TensorType owner_ty = owner.ty();
  TensorType typed_ty({extent}, access_dtype, owner.scope(),
                      owner_ty->data_alignment, std::nullopt, owner->loc);
  TensorVar typed_owner(std::string(owner->name) + "_as_" +
                            std::to_string(access_dtype.bits()) + "bit",
                        std::move(typed_ty), owner->loc);
  Stmt decl_stmt =
      Bind(typed_owner,
           Call(typed_owner.ty(), tirx::decl_tensor_op(), {owner.data()},
                std::nullopt, {typed_owner.ty()}, owner->loc),
           owner->loc);
  return {std::move(typed_owner), std::move(decl_stmt)};
}

void ValidateDtypeChangingView(AnalyzerContext *analyzer,
                               const AccessAddress &address,
                               const TensorVar &owner,
                               const PrimExpr &typed_extent,
                               const std::string &op_name,
                               const Location &loc) {
  PrimType owner_dtype = owner.dtype();
  PrimType access_dtype = address.buffer.dtype();
  if (!IsByteAddressableIndexedType(owner_dtype) ||
      !IsByteAddressableIndexedType(access_dtype)) {
    Fail(op_name + " supports dtype-changing indexed views only for scalar "
                   "byte-addressable storage types",
         loc);
  }
  int64_t access_bytes = access_dtype.bits() / 8;
  if (owner.ty()->data_alignment % access_bytes != 0) {
    Fail(op_name +
             " cannot prove the allocation owner is aligned for the access "
             "element type",
         loc);
  }
  if (std::optional<std::string> stability =
          OwnerCapacityStabilityReason(address.buffer)) {
    Fail(op_name + " dtype-changing view " + stability.value(), loc);
  }
  if (std::optional<std::string> tight =
          OwnerTightReason(analyzer, address.buffer)) {
    Fail(op_name + " dtype-changing view is not usable: " + tight.value(), loc);
  }

  PrimExpr view_extent = OwnerExtent(analyzer, address.buffer, op_name, loc);
  Array<PrimExpr> view_origin =
      address.buffer.ty()->ElemOffset(BufferZeros(address.buffer));
  if (view_origin.size() != 1 ||
      !RepresentableInInt64(analyzer, view_origin[0])) {
    Fail(op_name + " requires a single, value-preserving scalar origin for a "
                   "dtype-changing view",
         loc);
  }
  PrimExpr origin64 = WidenToInt64(view_origin[0]);
  if (!analyzer->CanProve(origin64 >= 0) ||
      !analyzer->CanProve(origin64 <= typed_extent) ||
      !analyzer->CanProve(view_extent <= typed_extent - origin64)) {
    Fail(op_name +
             " dtype-changing view range is not provably contained in the "
             "allocation owner",
         loc);
  }
}

IndexedOwner ValidateIndexedOwner(
    AnalyzerContext *analyzer, const AccessAddress &address,
    const std::vector<TensorVar> &active_allocations,
    const std::unordered_map<const VarObj *, Var> &storage_roots,
    const std::string &op_name, const Location &loc) {
  TensorVar owner = FindAllocationOwner(active_allocations, address.buffer,
                                        storage_roots, op_name, loc);
  // Capacity stability is an owner property and must be checked before any
  // Analyzer folding, coverage, or extent construction can rewrite the shape.
  if (std::optional<std::string> stability =
          OwnerCapacityStabilityReason(owner)) {
    Fail(op_name + " " + stability.value(), loc);
  }
  if (address.explicit_address && address.from_binding) {
    CheckIndexedAddressSnapshot(address, op_name, loc);
  }
  ValidateUbBuffer(owner, op_name + " owner", loc);
  if (std::optional<std::string> tight = OwnerTightReason(analyzer, owner)) {
    Fail(op_name + " owner is not usable: " + tight.value(), loc);
  }
  Array<PrimExpr> owner_origin_expr =
      owner.ty()->ElemOffset(BufferZeros(owner));
  if (owner_origin_expr.size() != 1) {
    Fail(op_name +
             " owner requires a single scalar linear origin; axis separators "
             "are not supported",
         loc);
  }
  PrimExpr origin = owner_origin_expr[0];
  if (!analyzer->CanProveEqual(origin, IntConst(0))) {
    std::ostringstream oss;
    oss << op_name << " owner origin must be provably zero, but elem_offset "
        << origin << " (buffer " << BufferContext(owner)
        << ") is not provably zero";
    Fail(oss.str(), loc);
  }

  if (address.buffer.dtype() == owner.dtype()) {
    PrimExpr extent = OwnerExtent(analyzer, owner, op_name, loc);
    return {owner, origin, extent, std::nullopt};
  }

  PrimExpr owner_extent = OwnerExtent(analyzer, owner, op_name, loc);
  PrimExpr typed_extent =
      ConvertOwnerCapacity(analyzer, owner_extent, owner.dtype(),
                           address.buffer.dtype(), op_name, loc);
  ValidateDtypeChangingView(analyzer, address, owner, typed_extent, op_name,
                            loc);
  auto [typed_owner, decl_stmt] =
      MakeTypedOwnerView(owner, address.buffer.dtype(), typed_extent);
  return {typed_owner, MakeZero(address.buffer.shape()[0].ty()), typed_extent,
          decl_stmt};
}

// ---------------------------------------------------------------------------
// Mutator
// ---------------------------------------------------------------------------
class VmiMemoryAccessLegalizer
    : public tirx::StmtExprMutatorWithConstraintContext {
public:
  using Parent = tirx::StmtExprMutatorWithConstraintContext;
  using Parent::Mutate;
  using Parent::Mutate_;

  VmiMemoryAccessLegalizer() = default;

  static SeqStmt Apply(SeqStmt stmt) {
    auto legalizer = ffi::make_object<VmiMemoryAccessLegalizer>();
    return legalizer->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  AnalyzerContext SnapshotAnalyzer() const {
    return AnalyzerContext(constraints);
  }

  bool CanAnalyze(const PrimExpr &expr) {
    std::unordered_set<const VarObj *> active, checked;
    std::function<bool(const PrimExpr &)> check = [&](const PrimExpr &value) {
      bool safe = true;
      class CastSafetyVisitor : public StmtExprVisitor {
      public:
        using StmtExprVisitor::Visit;
        CastSafetyVisitor(
            bool *safe_ptr, std::unordered_set<const VarObj *> *active_ptr,
            std::unordered_set<const VarObj *> *checked_ptr,
            const std::vector<std::pair<Var, Expr>> *bindings_ptr,
            const std::function<bool(const PrimExpr &)> *recur_ptr,
            AnalyzerContext *analyzer_ptr)
            : safe_(safe_ptr), active_(active_ptr), checked_(checked_ptr),
              bindings_(bindings_ptr), recur_(recur_ptr),
              analyzer_(analyzer_ptr) {}

        Optional<VisitInterrupt> Visit(AnyView value_view) final {
          if (!*safe_) {
            return VisitInterrupt();
          }
          if (auto var_opt = value_view.try_cast<Var>()) {
            const VarObj *var = var_opt.value().get();
            if (!checked_->count(var)) {
              for (auto it = bindings_->rbegin(); it != bindings_->rend();
                   ++it) {
                if (it->first.get() == var) {
                  if (!active_->insert(var).second) {
                    *safe_ = false;
                    return VisitInterrupt();
                  }
                  if (auto prim_bound = it->second.as<PrimExpr>()) {
                    *safe_ = (*recur_)(prim_bound.value());
                  }
                  active_->erase(var);
                  break;
                }
              }
              if (*safe_) {
                checked_->insert(var);
              }
            }
          }
          if (!*safe_) {
            return VisitInterrupt();
          }
          if (const auto *cast = value_view.as<prim::CastObj>()) {
            if (auto dst_ty = cast->ty.as<PrimType>()) {
              CheckCast(cast->value, dst_ty.value());
            }
          } else if (const auto *call = value_view.as<CallObj>()) {
            if (call->op.same_as(tl::tl_cast_op()) && !call->args.empty()) {
              if (auto src = call->args[0].as<PrimExpr>()) {
                if (auto dst_ty = call->ty.as<PrimType>()) {
                  CheckCast(src.value(), dst_ty.value());
                }
              }
            }
          }
          return StmtExprVisitor::Visit(value_view);
        }

      private:
        void CheckCast(const PrimExpr &src, const PrimType &to) {
          if (!to.IsScalar()) {
            return;
          }
          PrimType from = src.ty();
          if (!(IsIntType(from) || IsUIntType(from)) ||
              !(IsIntType(to) || IsUIntType(to))) {
            return;
          }
          if (from == to ||
              (IsUIntType(from) && IsUIntType(to) &&
               to.bits() >= from.bits()) ||
              (IsIntType(from) && IsIntType(to) && to.bits() >= from.bits()) ||
              (IsUIntType(from) && IsIntType(to) && to.bits() > from.bits())) {
            return;
          }
          if (from.bits() > 64 || to.bits() > 64) {
            *safe_ = false;
            return;
          }
          sym::ConstIntBound bound = analyzer_->ConstIntBound(src);
          __int128 lo = IsUIntType(to) ? 0 : -(__int128(1) << (to.bits() - 1));
          __int128 hi =
              (__int128(1) << (to.bits() - (IsIntType(to) ? 1 : 0))) - 1;
          *safe_ = bound->min_value != sym::ConstIntBoundObj::kNegInf &&
                   bound->max_value != sym::ConstIntBoundObj::kPosInf &&
                   bound->min_value >= lo && bound->max_value <= hi;
        }

        bool *safe_;
        std::unordered_set<const VarObj *> *active_;
        std::unordered_set<const VarObj *> *checked_;
        const std::vector<std::pair<Var, Expr>> *bindings_;
        const std::function<bool(const PrimExpr &)> *recur_;
        AnalyzerContext *analyzer_;
      };
      AnalyzerContext analyzer = SnapshotAnalyzer();
      auto visitor = ffi::make_object<CastSafetyVisitor>(
          &safe, &active, &checked, &bindings_, &check, &analyzer);
      visitor->Visit(value);
      return safe;
    };
    return check(expr);
  }

  void BindScalarFacts(const Var &var, const PrimExpr &value) {
    const auto *var_pt = var->ty.as<PrimTypeObj>();
    if (var_pt == nullptr || !value.ty().IsScalar() || value.ty().bits() > 64 ||
        var_pt->dtype.bits > 64 ||
        !(IsIntType(value.ty()) || IsUIntType(value.ty())) ||
        SideEffect(value) > CallEffectKind::kPure || !CanAnalyze(value)) {
      return;
    }
    AnalyzerContext analyzer = SnapshotAnalyzer();
    PrimExpr simplified =
        analyzer.RewriteSimplify(analyzer.CanonicalSimplify(value));
    sym::ConstIntBound bound = analyzer.ConstIntBound(simplified);
    const PrimType dtype = GetRef<PrimType>(var_pt);
    __int128 lo = IsUIntType(dtype) ? 0 : -(__int128(1) << (dtype.bits() - 1));
    __int128 hi =
        (__int128(1) << (dtype.bits() - (IsIntType(dtype) ? 1 : 0))) - 1;
    AppendConstraint(sym::BindingConstraint(var, simplified));
    if (bound->min_value != sym::ConstIntBoundObj::kNegInf &&
        bound->max_value != sym::ConstIntBoundObj::kPosInf &&
        bound->min_value >= lo && bound->max_value <= hi) {
      if (auto pvar = var.as<PrimVar>()) {
        AppendConstraint(sym::PredicateConstraint(
            pvar.value() >= MakeConst(dtype, bound->min_value) &&
            pvar.value() <= MakeConst(dtype, bound->max_value)));
      }
    }
  }

  void RecordBindStorageRoot(const Var &lhs, const Expr &rhs) {
    if (const auto *call = rhs.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        storage_roots_.insert_or_assign(lhs.get(), lhs);
        return;
      }
      if ((call->op.same_as(tirx::decl_tensor_op()) ||
           call->op.same_as(tirx::tensor_data_ptr_op()) ||
           call->op.same_as(tirx::reinterpret_op())) &&
          !call->args.empty()) {
        Var root = ResolveStorageRoot(call->args[0], storage_roots_);
        if (root.defined()) {
          storage_roots_.insert_or_assign(lhs.get(), root);
        }
        return;
      }
    }
    if (const auto *var = rhs.as<VarObj>();
        var != nullptr && IsHandleExprOrType(var->ty)) {
      Var root = ResolveStorageRoot(rhs, storage_roots_);
      if (root.defined()) {
        storage_roots_.insert_or_assign(lhs.get(), root);
      }
    }
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode mode) final {
    Expr value = Mutate(op->value, mode).ValueOrUnchanged(op->value);
    if (auto prim_val = value.as<PrimExpr>()) {
      BindScalarFacts(op->var, prim_val.value());
    }
    if (value.same_as(op->value)) {
      return Unchanged();
    }
    return Bind(op->var, std::move(value), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode mode) final {
    PrimExpr extent = Range::GetExtentFromBeginEnd(op->begin, op->end);
    if (CanAnalyze(op->begin) && CanAnalyze(extent) && CanAnalyze(op->step)) {
      return Parent::Mutate_(op, mode);
    }
    return WithConstraintScope([&]() -> Expected<UnchangedOr<Stmt>> {
             PrimExpr begin =
                 Mutate(op->begin, mode).ValueOrUnchanged(op->begin);
             PrimExpr end = Mutate(op->end, mode).ValueOrUnchanged(op->end);
             PrimExpr step = Mutate(op->step, mode).ValueOrUnchanged(op->step);
             SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
             if (begin.same_as(op->begin) && end.same_as(op->end) &&
                 step.same_as(op->step) && body.same_as(op->body)) {
               return UnchangedOr<Stmt>(Unchanged());
             }
             return UnchangedOr<Stmt>(
                 For(op->var, std::move(begin), std::move(end), std::move(step),
                     op->kind, std::move(body), op->annotations, op->loc));
           })
        .value();
  }

  UnchangedOr<Stmt> Mutate_(const WhileObj *op, InplaceMode mode) final {
    return Parent::Mutate_(op, mode);
  }

  UnchangedOr<Stmt> Mutate_(const IfObj *op, InplaceMode mode) final {
    if (CanAnalyze(op->condition)) {
      return Parent::Mutate_(op, mode);
    }
    return WithConstraintScope([&]() -> Expected<UnchangedOr<Stmt>> {
             PrimExpr condition =
                 Mutate(op->condition, mode).ValueOrUnchanged(op->condition);
             SeqStmt then_case =
                 WithConstraintScope([&]() -> Expected<SeqStmt> {
                   return Mutate(op->then_case, mode)
                       .ValueOrUnchanged(op->then_case);
                 }).value();
             Optional<SeqStmt> else_case;
             if (op->else_case.has_value()) {
               else_case = WithConstraintScope([&]() -> Expected<SeqStmt> {
                             return Mutate(op->else_case.value(), mode)
                                 .ValueOrUnchanged(op->else_case.value());
                           }).value();
             }
             if (condition.same_as(op->condition) &&
                 then_case.same_as(op->then_case) &&
                 else_case.same_as(op->else_case)) {
               return UnchangedOr<Stmt>(Unchanged());
             }
             return UnchangedOr<Stmt>(If(std::move(condition),
                                         std::move(then_case),
                                         std::move(else_case), op->loc));
           })
        .value();
  }

  UnchangedOr<Stmt> Mutate_(const AssertStmtObj *op, InplaceMode mode) final {
    if (CanAnalyze(op->condition)) {
      return Parent::Mutate_(op, mode);
    }
    PrimExpr condition =
        Mutate(op->condition, mode).ValueOrUnchanged(op->condition);
    if (condition.same_as(op->condition)) {
      return Unchanged();
    }
    return AssertStmt(std::move(condition), op->error_kind, op->message_parts,
                      op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    bool safe = true;
    for (const Expr &arg : op->args) {
      if (auto prim_arg = arg.as<PrimExpr>()) {
        safe = safe && CanAnalyze(prim_arg.value());
      }
    }
    if (safe) {
      return Parent::Mutate_(op, mode);
    }
    return WithConstraintScope([&]() -> Expected<UnchangedOr<Stmt>> {
             Array<Expr> new_args;
             new_args.reserve(op->args.size());
             bool args_changed = false;
             for (const Expr &arg : op->args) {
               Expr mutated = Mutate(arg, mode).ValueOrUnchanged(arg);
               args_changed = args_changed || !mutated.same_as(arg);
               new_args.push_back(std::move(mutated));
             }
             SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
             if (!args_changed && body.same_as(op->body)) {
               return UnchangedOr<Stmt>(Unchanged());
             }
             return UnchangedOr<Stmt>(RegionStmt(
                 op->op, std::move(new_args), op->body_params, op->attrs,
                 std::move(body), op->result_vars, op->loc));
           })
        .value();
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::SelectObj *op,
                                InplaceMode mode) final {
    if (CanAnalyze(op->condition)) {
      return Parent::Mutate_(op, mode);
    }
    PrimExpr cond = Mutate(op->condition, mode).ValueOrUnchanged(op->condition);
    PrimExpr true_val =
        Mutate(op->true_value, mode).ValueOrUnchanged(op->true_value);
    PrimExpr false_val =
        Mutate(op->false_value, mode).ValueOrUnchanged(op->false_value);
    if (cond.same_as(op->condition) && true_val.same_as(op->true_value) &&
        false_val.same_as(op->false_value)) {
      return Unchanged();
    }
    return prim::Select(std::move(cond), std::move(true_val),
                        std::move(false_val), op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::LetObj *op,
                                InplaceMode mode) final {
    PrimExpr value = Mutate(op->value, mode).ValueOrUnchanged(op->value);
    return WithConstraintScope([&]() -> Expected<UnchangedOr<PrimExpr>> {
             BindScalarFacts(op->var, value);
             size_t mark = bindings_.size();
             bindings_.emplace_back(op->var, value);
             PrimExpr body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
             bindings_.erase(bindings_.begin() + mark, bindings_.end());
             if (value.same_as(op->value) && body.same_as(op->body)) {
               return UnchangedOr<PrimExpr>(Unchanged());
             }
             return UnchangedOr<PrimExpr>(prim::Let(op->var, std::move(value),
                                                    std::move(body), op->loc));
           })
        .value();
  }

  void CheckProofExpr(const PrimExpr &value, const std::string &op_name,
                      const Location &loc) {
    if (!CanAnalyze(value)) {
      Fail(op_name + " cannot prove memory access safety through a "
                     "potentially wrapping integer cast",
           loc);
    }
  }

  void CheckProofBuffer(const TensorVar &buffer, const std::string &op_name,
                        const Location &loc) {
    for (const auto &dim : buffer.shape()) {
      CheckProofExpr(dim, op_name, loc);
    }
    if (auto pattern = MatchShapeStridePattern(buffer.ty())) {
      auto [pat_shape, strides, elem_offset] = pattern.value();
      (void)pat_shape;
      for (const auto &stride : strides) {
        CheckProofExpr(stride, op_name, loc);
      }
      CheckProofExpr(elem_offset, op_name, loc);
    }
  }

  void CheckProofInputs(const AccessAddress &address, const PrimExpr &offset,
                        const std::string &op_name, const Location &loc) {
    for (const auto &start : address.starts) {
      CheckProofExpr(start, op_name, loc);
    }
    if (address.extent.has_value()) {
      CheckProofExpr(address.extent.value(), op_name, loc);
    }
    CheckProofExpr(offset, op_name, loc);
    CheckProofBuffer(address.buffer, op_name, loc);
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op, InplaceMode mode) final {
    return WithConstraintScope([&]() -> Expected<UnchangedOr<Stmt>> {
             size_t bind_mark = bindings_.size();
             size_t allocation_mark = active_allocations_.size();
             Array<Stmt> seq;
             seq.reserve(op->seq.size());
             bool changed = false;
             for (const Stmt &stmt : op->seq) {
               std::vector<Stmt> prev_prefix = std::move(pending_prefix_stmts_);
               pending_prefix_stmts_.clear();
               Stmt visited = Mutate(stmt, mode).ValueOrUnchanged(stmt);
               for (Stmt &prefix_stmt : pending_prefix_stmts_) {
                 seq.push_back(std::move(prefix_stmt));
                 changed = true;
               }
               pending_prefix_stmts_ = std::move(prev_prefix);

               if (const auto *original_bind = stmt.as<BindObj>()) {
                 const auto *visited_bind = visited.as<BindObj>();
                 Expr rhs = visited_bind != nullptr ? visited_bind->value
                                                    : original_bind->value;
                 bindings_.emplace_back(original_bind->var, rhs);
                 RecordBindStorageRoot(original_bind->var, rhs);
                 if (const auto *call = rhs.as<CallObj>()) {
                   if (call->op.same_as(tirx::alloc_tensor_op())) {
                     if (auto tv = original_bind->var.as<TensorVar>()) {
                       RegisterAllocation(tv.value());
                     }
                   }
                 }
               }
               changed = changed || !visited.same_as(stmt);
               seq.push_back(std::move(visited));
             }
             bindings_.erase(bindings_.begin() + bind_mark, bindings_.end());
             active_allocations_.erase(active_allocations_.begin() +
                                           allocation_mark,
                                       active_allocations_.end());
             if (!changed) {
               return UnchangedOr<Stmt>(Unchanged());
             }
             return UnchangedOr<Stmt>(SeqStmt(std::move(seq), op->loc));
           })
        .value();
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    bool safe_condition = true;
    if (op->op.same_as(prim::if_then_else_op()) && !op->args.empty()) {
      if (auto cond = op->args[0].as<PrimExpr>()) {
        safe_condition = CanAnalyze(cond.value());
      }
    }

    UnchangedOr<Expr> base_res = Unchanged();
    if (safe_condition) {
      base_res = Parent::Mutate_(op, mode);
    } else {
      Array<Expr> new_args;
      new_args.reserve(op->args.size());
      bool args_changed = false;
      for (const Expr &arg : op->args) {
        Expr mutated = Mutate(arg, mode).ValueOrUnchanged(arg);
        args_changed = args_changed || !mutated.same_as(arg);
        new_args.push_back(std::move(mutated));
      }
      if (args_changed) {
        base_res = Call(op->ty, op->op, std::move(new_args), op->attrs,
                        op->ty_args, op->loc);
      }
    }

    auto mutate_expr = [this, mode](const Expr &e) {
      return this->Mutate(e, mode).ValueOrUnchanged(e);
    };
    auto mutate_var = [this, mode](const Var &v) -> Optional<Var> {
      Expr mutated = this->Mutate(Expr(v), mode).ValueOrUnchanged(Expr(v));
      if (auto mv = mutated.as<Var>()) {
        return mv.value();
      }
      return std::nullopt;
    };
    UnchangedOr<Expr> visited_res =
        MutateCallWithAttrs(std::move(base_res), op, mutate_expr, mutate_var);

    Expr visited = std::move(visited_res).ValueOrUnchanged(GetRef<Expr>(op));
    const auto *call = visited.as<CallObj>();
    if (call == nullptr || !IsVmiMemoryAccess(call)) {
      if (visited.same_as(GetRef<Expr>(op))) {
        return Unchanged();
      }
      return visited;
    }
    if (call->op.same_as(VloadOp())) {
      return ProcessCall(call, /*is_load=*/true);
    }
    if (call->op.same_as(VstoreOp())) {
      return ProcessCall(call, /*is_load=*/false);
    }
    if (call->op.same_as(VgatherOp())) {
      return ProcessIndexedCall(call, /*is_gather=*/true);
    }
    if (call->op.same_as(VscatterOp())) {
      return ProcessIndexedCall(call, /*is_gather=*/false);
    }
    return visited;
  }

  Expr ProcessCall(const CallObj *call, bool is_load) {
    const std::string op_name = is_load ? "T.vmi.vload" : "T.vmi.vstore";
    const Location loc = call->loc;
    RejectDistModeAnnotation(call, op_name, loc);
    VmiModes modes = ParseModes(call, op_name, loc);
    AnalyzerContext analyzer = SnapshotAnalyzer();

    PrimExpr value0{ffi::UnsafeInit{}};
    Expr mask{ffi::UnsafeInit{}};
    bool has_mask = false;
    int address_index = 0;
    int64_t lanes = 0;

    if (is_load) {
      if (call->args.size() != 2) {
        Fail(op_name + " requires a pointer address and an instruction offset",
             loc);
      }
      std::optional<int64_t> size = AnnotationInt(call, "size", op_name, loc);
      if (!size.has_value()) {
        Fail(op_name + " requires a constant positive size annotation", loc);
      }
      if (size.value() <= 0) {
        Fail(op_name + " requires a positive size, got " +
                 std::to_string(size.value()),
             loc);
      }
      lanes = size.value();
    } else {
      if (call->args.size() != 3 && call->args.size() != 4) {
        Fail(op_name +
                 " requires a value, a pointer address and an instruction "
                 "offset",
             loc);
      }
      value0 = call->args[0].as_or_throw<PrimExpr>();
      address_index = 1;
      has_mask = call->args.size() == 4;
      if (has_mask) {
        mask = call->args[3];
      }
      lanes = value0.ty().lanes();
      if (modes.group.has_value() && has_mask) {
        Fail(op_name + " group mode does not take a mask operand", loc);
      }
    }

    PrimExpr input_offset =
        call->args[address_index + 1].as_or_throw<PrimExpr>();
    AccessAddress address = ParseAddress(call->args[address_index], is_load,
                                         op_name, loc, bindings_);
    CheckProofInputs(address, input_offset, op_name, loc);

    if (!IsIntegerScalar(input_offset)) {
      Fail(op_name + " requires a scalar integer instruction offset", loc);
    }
    if (!address.explicit_address) {
      if (!IsConstInt(analyzer.Simplify(input_offset), 0)) {
        Fail(
            op_name +
                " buffer addresses do not accept an offset; express the offset "
                "in the buffer index",
            loc);
      }
    }

    PrimType value_dtype = is_load ? address.buffer.dtype() : value0.ty();
    PrimType value_elem = is_load ? value_dtype : ElementOf(value_dtype);
    if (!is_load && value_elem != address.buffer.dtype()) {
      Fail(op_name + " requires the destination element dtype to match the "
                     "value element dtype; convert the value before storing",
           loc);
    }
    bool is_fp4 = value_elem.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn);
    if (is_fp4) {
      if (lanes % 2 != 0) {
        Fail(op_name +
                 " requires an even FP4 lane count for packed FP4 storage",
             loc);
      }
      if (is_load) {
        if (modes.group.has_value() || modes.block_stride.has_value()) {
          Fail(op_name + " only supports contiguous packed FP4 loads", loc);
        }
      } else if (modes.group.has_value() || modes.block_stride.has_value()) {
        Fail(op_name + " only supports contiguous packed FP4 stores", loc);
      }
      if (!is_load && has_mask) {
        PrimExpr mask_expr = mask.as_or_throw<PrimExpr>();
        if (!IsBoolType(mask_expr.ty())) {
          Fail(op_name + " of FP4 expects a VMI mask operand", loc);
        }
        if (mask_expr.ty().lanes() != lanes / 2) {
          Fail(op_name +
                   " of FP4 requires a physical FP4x2 mask with half as many "
                   "lanes as its logical FP4 value",
               loc);
        }
      }
    }

    std::pair<int64_t, int64_t> envelope =
        AccessEnvelope(modes, lanes, value_elem, is_load, op_name, loc);
    int64_t low = envelope.first;
    int64_t high = envelope.second;

    Expr pointer{ffi::UnsafeInit{}};
    PrimExpr new_offset{ffi::UnsafeInit{}};
    if (address.explicit_address) {
      new_offset = ValidateExplicitDescriptor(
          &analyzer, address, low, high, input_offset, is_load, op_name, loc);
      pointer = address.source_operand;
    } else {
      DescriptorPlan plan =
          low >= 0
              ? ChooseLocalPlan(&analyzer, address, low, high, op_name, loc)
              : ChooseNegativePlan(&analyzer, address, low, high, is_load,
                                   op_name, loc);
      pointer = MakeDescriptor(address.buffer, plan.starts, plan.extent,
                               is_load ? 1 : 2);
      new_offset = plan.offset;
    }

    if (is_fp4) {
      new_offset = PackFp4Offset(new_offset, op_name, loc);
    }

    Array<Expr> args;
    if (is_load) {
      args.push_back(pointer);
      args.push_back(new_offset);
    } else {
      args.push_back(value0);
      args.push_back(pointer);
      args.push_back(new_offset);
      if (has_mask) {
        args.push_back(mask);
      }
    }
    return Call(call->ty, call->op, std::move(args), call->attrs, call->ty_args,
                call->loc);
  }

  Expr ProcessIndexedCall(const CallObj *call, bool is_gather) {
    const std::string op_name = is_gather ? "T.vmi.vgather" : "T.vmi.vscatter";
    const Location loc = call->loc;
    const int address_index = is_gather ? 0 : 1;
    const size_t expected_args = is_gather ? 4 : 5;
    if (call->args.size() != expected_args) {
      Fail(op_name +
               (is_gather
                    ? " requires (pointer, offset, offsets, mask)"
                    : " requires (value, pointer, offset, offsets, mask)"),
           loc);
    }

    AnalyzerContext analyzer = SnapshotAnalyzer();
    PrimExpr input_offset =
        call->args[address_index + 1].as_or_throw<PrimExpr>();
    if (!IsIntegerScalar(input_offset)) {
      Fail(op_name + " requires a scalar integer instruction offset", loc);
    }
    AccessAddress address = ParseAddress(call->args[address_index], is_gather,
                                         op_name, loc, bindings_);
    CheckProofInputs(address, input_offset, op_name, loc);
    CheckProofBuffer(FindAllocationOwner(active_allocations_, address.buffer,
                                         storage_roots_, op_name, loc),
                     op_name, loc);
    IndexedOwner owner = ValidateIndexedOwner(
        &analyzer, address, active_allocations_, storage_roots_, op_name, loc);

    if (owner.buffer.dtype().MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn)) {
      Fail(op_name + " does not support packed FP4 source/destination buffers",
           loc);
    }
    if (!is_gather) {
      PrimType value_elem =
          ElementOf(call->args[0].as_or_throw<PrimExpr>().ty());
      if (value_elem != address.buffer.dtype()) {
        Fail(op_name +
                 " requires the destination element dtype to match the value "
                 "element dtype; convert the value before storing",
             loc);
      }
    }

    if (!ProvablyNonNegativeStarts(&analyzer, address)) {
      Fail(op_name +
               " source index is negative or has no proven sign; run "
               "negative-index legalization before descriptor construction",
           loc);
    }
    Array<PrimExpr> source_offsets =
        address.buffer.ty()->ElemOffset(address.starts);
    if (source_offsets.size() != 1) {
      Fail(op_name + " requires a single scalar linear source address; axis "
                     "separators are not supported",
           loc);
    }
    AnalyzerContext local_analyzer;
    PrimExpr instruction_offset = local_analyzer.Simplify(
        source_offsets[0] - owner.origin + input_offset);
    if (!analyzer.CanProveEqual(owner.origin + instruction_offset,
                                source_offsets[0] + input_offset)) {
      Fail(op_name + " descriptor construction does not preserve the original "
                     "access address",
           loc);
    }
    if (!analyzer.CanProve(instruction_offset >= 0)) {
      Fail(op_name +
               " requires the instruction base offset D = S - O + offset to be "
               "provably non-negative and inside the owner",
           loc);
    }
    PrimExpr capacity_offset = instruction_offset;
    const bool offset_comparable =
        RepresentableInInt64(&analyzer, capacity_offset);
    if (offset_comparable) {
      capacity_offset = WidenToInt64(capacity_offset);
    }
    if (!offset_comparable ||
        !analyzer.CanProve(capacity_offset < owner.extent)) {
      std::ostringstream oss;
      oss << op_name
          << " requires the instruction base offset D = S - O + offset to be "
             "provably inside the owner (D < whole-owner element capacity)";
      if (!offset_comparable) {
        oss << "; D has an unsigned 64-bit range that cannot be compared with "
               "the int64 capacity without losing integer precision";
      }
      Fail(oss.str(), loc);
    }

    if (owner.decl_stmt.has_value()) {
      pending_prefix_stmts_.push_back(owner.decl_stmt.value());
    }
    Expr pointer = MakeDescriptor(owner.buffer, BufferZeros(owner.buffer),
                                  owner.extent, is_gather ? 1 : 2);
    Array<Expr> args;
    args.reserve(call->args.size());
    for (size_t index = 0; index < call->args.size(); ++index) {
      if (index == static_cast<size_t>(address_index)) {
        args.push_back(pointer);
      } else if (index == static_cast<size_t>(address_index + 1)) {
        args.push_back(instruction_offset);
      } else {
        args.push_back(call->args[index]);
      }
    }
    return Call(call->ty, call->op, std::move(args), call->attrs, call->ty_args,
                call->loc);
  }

  void RegisterAllocation(const TensorVar &buffer) {
    for (const TensorVar &active : active_allocations_) {
      if (active.same_as(buffer)) {
        return;
      }
    }
    active_allocations_.push_back(buffer);
  }

  std::vector<std::pair<Var, Expr>> bindings_;
  std::vector<TensorVar> active_allocations_;
  std::unordered_map<const VarObj *, Var> storage_roots_;
  std::vector<Stmt> pending_prefix_stmts_;
};

void ScanResidualAutomaticAddresses(const Stmt &stmt) {
  class Scanner : public StmtExprVisitor {
  public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;

    Optional<VisitInterrupt> Visit_(const CallObj *call) final {
      if (call != nullptr && IsVmiMemoryAccess(call)) {
        bool is_load = call->op.same_as(VloadOp());
        bool is_store = call->op.same_as(VstoreOp());
        bool is_scatter = call->op.same_as(VscatterOp());
        std::string op_name;
        int address_index = 0;
        if (is_load) {
          op_name = "T.vmi.vload";
        } else if (is_store || is_scatter) {
          op_name = is_store ? "T.vmi.vstore" : "T.vmi.vscatter";
          address_index = 1;
        } else {
          op_name = "T.vmi.vgather";
          address_index = 0;
        }
        if (address_index < static_cast<int>(call->args.size())) {
          const Expr &address = call->args[address_index];
          if (address.as<TensorLoadObj>() != nullptr ||
              address.as<TensorVar>().has_value() ||
              address.as<TensorRegion>().has_value()) {
            Fail(std::string("internal error: ") + op_name +
                     " still carries an unconstructed automatic descriptor "
                     "address",
                 call->loc);
          }
        }
      }
      return StmtExprVisitor::Visit_(call);
    }
  };
  auto scanner = ffi::make_object<Scanner>();
  scanner->Visit(stmt);
}

bool HasVmiMemoryAccess(const Stmt &stmt) {
  class Detector : public StmtExprVisitor {
  public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;
    bool found{false};

    Optional<VisitInterrupt> Visit_(const CallObj *call) final {
      if (IsVmiMemoryAccess(call)) {
        found = true;
        return VisitInterrupt();
      }
      return StmtExprVisitor::Visit_(call);
    }
  };
  auto detector = ffi::make_object<Detector>();
  detector->Visit(stmt);
  return detector->found;
}

SeqStmt LegalizeVmiStmt(SeqStmt stmt) {
  SeqStmt result = VmiMemoryAccessLegalizer::Apply(std::move(stmt));
  ScanResidualAutomaticAddresses(result);
  return result;
}

} // namespace

namespace transform {

using namespace tirx::transform;

Pass LegalizePTOVMIMemoryAccess() {
  auto pass_func = [](tirx::Function func, const IRModule &,
                      const PassContext &) {
    Optional<Target> target = func->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.has_value() || !TargetIsPTO(target.value())) {
      return func;
    }
    if (!HasVmiMemoryAccess(func->body)) {
      return func;
    }
    SeqStmt body = LegalizeVmiStmt(func->body);
    if (body.same_as(func->body)) {
      return func;
    }
    func.CopyOnWrite()->body = std::move(body);
    return func;
  };
  return CreateFunctionPass(pass_func, 0, "tl.LegalizePTOVMIMemoryAccess");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.LegalizePTOVMIMemoryAccess",
                        LegalizePTOVMIMemoryAccess);
}

} // namespace transform
} // namespace tl
} // namespace tvm
