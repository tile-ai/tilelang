/*!
 * \file legalize_safe_memory_access.cc
 * \brief legalize safe memory access
 */

#include "support/check.h"
#include <tvm/ir/cast.h>
#include <tvm/runtime/logging.h>
#include <tvm/s_tir/utils.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <optional>
#include <utility>

#include "../op/builtin.h"
#include "../op/parallel.h"
#include "../op/utils.h"
#include "arith/ir_mutator_with_analyzer.h"
#include "common/access_ptr_utils.h"
#include "loop_partition.h"
#include "loop_vectorize.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
using arith::IRMutatorWithAnalyzer;

int GetConstAccessMask(const PrimExpr &expr) {
  const auto *imm = expr.as<IntImmNode>();
  ICHECK(imm) << "access_ptr rw_mask must be an integer constant, got " << expr;
  return static_cast<int>(imm->value);
}

bool AccessMaskMayUse(const PrimExpr &expr, int required_mask) {
  return (GetConstAccessMask(expr) & required_mask) != 0;
}

int MinAtomicAccessElements(const Op &op) {
  if (op == atomic_addx2_elem_op() || op == atomic_addx2_ret_elem_op()) {
    return 2;
  }
  if (op == atomic_addx4_elem_op() || op == atomic_addx4_ret_elem_op()) {
    return 4;
  }
  return 1;
}

PrimExpr EffectiveAccessExtent(const PrimExpr &extent, int min_elements) {
  if (min_elements <= 1) {
    return extent;
  }
  if (const int64_t *imm = as_const_int(extent)) {
    if (*imm < min_elements) {
      return make_const(extent.dtype(), min_elements);
    }
    return extent;
  }
  return tirx::Max(extent, make_const(extent.dtype(), min_elements));
}

DataType SelectIndexDType(const Array<PrimExpr> &indices,
                          const Array<PrimExpr> &shape,
                          const PrimExpr &extent) {
  auto needs_i64 = [](DataType dt) {
    DataType elem = dt.element_of();
    return elem.bits() > 32 || (elem.is_uint() && elem.bits() == 32);
  };
  for (const PrimExpr &idx : indices) {
    if (needs_i64(idx.dtype())) {
      return DataType::Int(64);
    }
  }
  for (const PrimExpr &dim : shape) {
    if (needs_i64(dim.dtype())) {
      return DataType::Int(64);
    }
  }
  if (needs_i64(extent.dtype())) {
    return DataType::Int(64);
  }
  return DataType::Int(32);
}

PrimExpr BaseIndexForPhysicalOffset(const PrimExpr &index) {
  if (const auto *ramp = index.as<RampNode>()) {
    return ramp->base;
  }
  if (const auto *broadcast = index.as<BroadcastNode>()) {
    return broadcast->value;
  }
  return index;
}

PrimExpr ComputePhysicalLinearOffset(arith::Analyzer *analyzer,
                                     const Buffer &buffer,
                                     const Array<PrimExpr> &indices) {
  size_t ndim = buffer->shape.size();
  ICHECK_EQ(indices.size(), ndim)
      << "Expected " << ndim << " indices for buffer " << buffer->name
      << ", got " << indices.size();
  PrimExpr base_elem_off = buffer->elem_offset.defined()
                               ? buffer->elem_offset
                               : IntImm(DataType::Int(32), 0);
  DataType idx_dtype = SelectIndexDType(indices, buffer->shape, base_elem_off);
  if (!buffer->strides.empty()) {
    DataType stride_dt =
        SelectIndexDType(buffer->strides, buffer->shape, base_elem_off);
    if (stride_dt.bits() > idx_dtype.bits()) {
      idx_dtype = stride_dt;
    }
  }
  auto to_idx = [&](const PrimExpr &e) {
    PrimExpr scalar = BaseIndexForPhysicalOffset(e);
    return scalar.dtype() == idx_dtype ? scalar : Cast(idx_dtype, scalar);
  };

  std::vector<PrimExpr> row_strides(ndim, make_const(idx_dtype, 1));
  for (size_t rev = ndim; rev > 1; --rev) {
    size_t d = rev - 2;
    row_strides[d] = row_strides[d + 1] * to_idx(buffer->shape[d + 1]);
  }

  PrimExpr offset = to_idx(base_elem_off);
  bool has_explicit_strides =
      !buffer->strides.empty() && buffer->strides.size() == ndim;
  for (size_t d = 0; d < ndim; ++d) {
    PrimExpr stride =
        has_explicit_strides ? to_idx(buffer->strides[d]) : row_strides[d];
    offset = offset + to_idx(indices[d]) * stride;
  }
  return analyzer->Simplify(offset);
}

Buffer MakePhysicalFlatBuffer(arith::Analyzer *analyzer,
                              const Buffer &orig_buffer,
                              bool zero_elem_offset) {
  Buffer flat = orig_buffer.GetFlattenedBuffer();
  PrimExpr elem_off = orig_buffer->elem_offset.defined()
                          ? orig_buffer->elem_offset
                          : make_const(flat->DefaultIndexType(), 0);
  DataType idx_dtype =
      SelectIndexDType(orig_buffer->strides, orig_buffer->shape, elem_off);
  auto to_idx = [&](const PrimExpr &e) {
    return e.dtype() == idx_dtype ? e : Cast(idx_dtype, e);
  };

  PrimExpr flat_extent;
  if (orig_buffer->strides.empty()) {
    flat_extent = make_const(idx_dtype, 1);
    for (const PrimExpr &dim : orig_buffer->shape) {
      flat_extent = flat_extent * to_idx(dim);
    }
  } else {
    flat_extent = make_const(idx_dtype, 1);
    for (const PrimExpr &dim : flat->shape) {
      flat_extent = flat_extent * to_idx(dim);
    }
    if (orig_buffer->strides.size() == orig_buffer->shape.size()) {
      bool all_positive_const_dims = !orig_buffer->shape.empty();
      for (const PrimExpr &dim : orig_buffer->shape) {
        const int64_t *imm = as_const_int(dim);
        if (!imm || *imm <= 0) {
          all_positive_const_dims = false;
          break;
        }
      }
      if (all_positive_const_dims) {
        PrimExpr one = make_const(idx_dtype, 1);
        PrimExpr zero = make_const(idx_dtype, 0);
        PrimExpr max_offset = one;
        for (size_t d = 0; d < orig_buffer->shape.size(); ++d) {
          PrimExpr extent_m1 = to_idx(orig_buffer->shape[d]) - one;
          PrimExpr pos_stride =
              tirx::Max(zero, to_idx(orig_buffer->strides[d]));
          max_offset = max_offset + extent_m1 * pos_stride;
        }
        flat_extent = tirx::Max(flat_extent, max_offset);
      }
    }
  }
  if (zero_elem_offset && !is_zero(elem_off)) {
    flat_extent =
        flat_extent + tirx::Max(make_const(idx_dtype, 0), to_idx(elem_off));
  }
  flat_extent = analyzer->Simplify(flat_extent);

  auto *writer = flat.CopyOnWrite();
  writer->shape = {flat_extent};
  writer->strides = {};
  writer->axis_separators = {};
  if (zero_elem_offset) {
    writer->elem_offset = make_const(flat->DefaultIndexType(), 0);
  }
  return flat;
}

struct ResolvedBufferSpan {
  Buffer buffer;
  Array<PrimExpr> indices;
  PrimExpr extent;
};

ResolvedBufferSpan ResolveTvmAccessPtrSpan(
    arith::Analyzer *analyzer, const Buffer &orig_buffer, DataType ptr_dtype,
    const PrimExpr &raw_offset, const PrimExpr &raw_extent,
    int min_ptr_elements = 1,
    const Optional<PrimExpr> &min_ptr_elems_expr = std::nullopt,
    const Optional<PrimExpr> &min_bytes_expr = std::nullopt) {
  Buffer flat = MakePhysicalFlatBuffer(analyzer, orig_buffer,
                                       /*zero_elem_offset=*/false);
  PrimExpr eff_ptr_extent = EffectiveAccessExtent(raw_extent, min_ptr_elements);
  if (min_ptr_elems_expr.defined()) {
    DataType ext_dt =
        SelectIndexDType({eff_ptr_extent}, {}, min_ptr_elems_expr.value());
    auto to_ext = [&](const PrimExpr &e) {
      return e.dtype() == ext_dt ? e : Cast(ext_dt, e);
    };
    eff_ptr_extent = analyzer->Simplify(
        tirx::Max(to_ext(eff_ptr_extent), to_ext(min_ptr_elems_expr.value())));
  }

  int ptr_bits = ptr_dtype.bits() * ptr_dtype.lanes();
  int buf_bits = flat->dtype.bits() * flat->dtype.lanes();
  PrimExpr offset = raw_offset;
  PrimExpr extent = eff_ptr_extent;

  if (ptr_bits > 0 && buf_bits > 0) {
    const int64_t *const_bytes = min_bytes_expr.defined()
                                     ? as_const_int(min_bytes_expr.value())
                                     : nullptr;
    bool simple_same_width =
        ptr_bits == buf_bits &&
        (!min_bytes_expr.defined() ||
         (const_bytes != nullptr && (*const_bytes * 8) % buf_bits == 0));
    if (simple_same_width) {
      if (const_bytes != nullptr && *const_bytes > 0) {
        int min_buf_elems = static_cast<int>((*const_bytes * 8) / buf_bits);
        extent = EffectiveAccessExtent(extent, min_buf_elems);
      }
    } else {
      PrimExpr extra =
          min_bytes_expr.defined() ? min_bytes_expr.value() : eff_ptr_extent;
      DataType calc_dtype =
          SelectIndexDType({raw_offset, eff_ptr_extent}, flat->shape, extra);
      auto to_calc = [&](const PrimExpr &e) {
        return e.dtype() == calc_dtype ? e : Cast(calc_dtype, e);
      };
      PrimExpr off = to_calc(raw_offset);
      PrimExpr ext = to_calc(eff_ptr_extent);
      PrimExpr one = make_const(calc_dtype, 1);
      PrimExpr ptr_bits_expr = make_const(calc_dtype, ptr_bits);
      PrimExpr buf_bits_expr = make_const(calc_dtype, buf_bits);
      PrimExpr transfer_bits = tirx::Max(one, ext) * ptr_bits_expr;
      if (min_bytes_expr.defined()) {
        transfer_bits =
            tirx::Max(transfer_bits, to_calc(min_bytes_expr.value()) *
                                         make_const(calc_dtype, 8));
      }
      PrimExpr start_elem =
          analyzer->Simplify(floordiv(off * ptr_bits_expr, buf_bits_expr));
      PrimExpr end_elem = analyzer->Simplify(
          floordiv(off * ptr_bits_expr + transfer_bits - one, buf_bits_expr));
      offset = start_elem;
      extent = analyzer->Simplify(tirx::Max(one, end_elem - start_elem + one));
    }
  }

  if (flat->elem_offset.defined() && !is_zero(flat->elem_offset)) {
    DataType idx_dtype =
        SelectIndexDType({offset, flat->elem_offset}, flat->shape, extent);
    auto to_idx = [&](const PrimExpr &e) {
      return e.dtype() == idx_dtype ? e : Cast(idx_dtype, e);
    };
    offset = analyzer->Simplify(to_idx(offset) - to_idx(flat->elem_offset));
    auto *writer = flat.CopyOnWrite();
    writer->elem_offset = make_const(flat->DefaultIndexType(), 0);
  }

  return {flat, {offset}, extent};
}

// Extract a scalar lane from vector expressions used in bounds predicates.
// This intentionally expands Ramp/Broadcast/Shuffle by structure instead of
// using Shuffle::ExtractElement, because the arithmetic prover handles the
// resulting scalar integer expressions more reliably.
struct VectorLaneScalarizer : public ExprMutator {
  explicit VectorLaneScalarizer(int lane) : lane_(lane) {}

private:
  int lane_;

  PrimExpr VisitExpr_(const RampNode *op) final {
    PrimExpr base = VisitExpr(op->base);
    PrimExpr stride = VisitExpr(op->stride);
    return base + stride * IntImm(stride.dtype(), lane_);
  }

  PrimExpr VisitExpr_(const BroadcastNode *op) final {
    return VisitExpr(op->value);
  }

  PrimExpr VisitExpr_(const ShuffleNode *op) final {
    ICHECK_LT(lane_, op->indices.size());
    const int64_t *idx = as_const_int(op->indices[lane_]);
    ICHECK(idx)
        << "Vector condition scalarization requires constant Shuffle indices: "
        << GetRef<Shuffle>(op);
    int64_t src_lane = *idx;
    for (const PrimExpr &vec : op->vectors) {
      ICHECK(!vec.dtype().is_scalable_vector());
      int lanes = vec.dtype().lanes();
      if (src_lane < lanes) {
        if (vec.dtype().is_scalar()) {
          ICHECK_EQ(src_lane, 0);
          return VisitExpr(vec);
        }
        return VectorLaneScalarizer(static_cast<int>(src_lane))(vec);
      }
      src_lane -= lanes;
    }
    ICHECK(false) << "Shuffle index out of range: " << GetRef<Shuffle>(op);
    return PrimExpr();
  }

  PrimExpr VisitExpr_(const CastNode *op) final {
    PrimExpr value = VisitExpr(op->value);
    DataType dtype =
        op->dtype.is_fixed_length_vector() ? op->dtype.element_of() : op->dtype;
    if (value.dtype() == dtype) {
      return value;
    } else {
      return Cast(dtype, value);
    }
  }
};

// SafeMemChecker for a BufferLoad/BufferStore node:
// 1. Identify BufferLoad and BufferStore nodes.
// 2. For each index, compare against the buffer's shape.
//    If the index might exceed the shape (upper bound too large),
//    log a warning (local/shared) or handle accordingly (global).
struct SafeMemChecker : public StmtExprVisitor {

  bool disableOOBWarning = false;

  SafeMemChecker(arith::Analyzer *analyzer, bool recursively_collect_conds,
                 const Map<Var, Buffer> *buffer_data_to_buffer = nullptr)
      : analyzer_(analyzer),
        recursively_collect_conds_(recursively_collect_conds),
        buffer_data_to_buffer_(buffer_data_to_buffer) {
    disableOOBWarning =
        tvm::transform::PassContext::Current()
            ->GetConfig(kDisableOutOfBoundWarning, Optional<Bool>())
            .value_or(true);
  }
  void VisitExpr_(const BufferLoadNode *op) final {
    // If the buffer is in global scope, we will check its indices and add
    // corresponding bound checks.
    // If the buffer is in shared/local, although out of bound accesses are
    // still possible, we assume the developers can handle them. This is because
    // we are writing TilePrograms. Therefore we only log warnings if there
    // are possible out-of-bounds.
    CheckBufferIndices(op->buffer, op->indices, /*is_load=*/true,
                       !disableOOBWarning && !IsGlobalBuffer(op->buffer));
    if (recursively_collect_conds_) {
      StmtExprVisitor::VisitExpr_(op);
    }
  }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(op->args.size(), 3U)
          << "tl.access_ptr expects 3 arguments, but got " << op->args;
      const auto *base_load = op->args[0].as<BufferLoadNode>();
      ICHECK(base_load) << "tl.access_ptr base must be BufferLoad, but got "
                        << op->args[0];

      int rw_mask = GetConstAccessMask(op->args[2]);
      PrimExpr extent = EffectiveAccessExtent(op->args[1], current_min_extent_);
      CheckAccessPtrIndices(base_load->buffer, base_load->indices, extent,
                            /*is_load=*/(rw_mask & kAccessRead) != 0,
                            !disableOOBWarning &&
                                !IsGlobalBuffer(base_load->buffer));

      if (recursively_collect_conds_) {
        int saved_min_extent = current_min_extent_;
        current_min_extent_ = 1;
        for (const PrimExpr &index : base_load->indices) {
          VisitExpr(index);
        }
        if (base_load->predicate.defined()) {
          VisitExpr(base_load->predicate.value());
        }
        VisitExpr(op->args[1]);
        VisitExpr(op->args[2]);
        current_min_extent_ = saved_min_extent;
      }
      return;
    }

    if (op->op.same_as(builtin::tvm_access_ptr()) &&
        buffer_data_to_buffer_ != nullptr) {
      ICHECK_EQ(op->args.size(), 5U)
          << "tvm_access_ptr expects 5 arguments, but got " << op->args;
      if (const auto *var = op->args[1].as<VarNode>()) {
        Var buffer_data = Downcast<Var>(op->args[1]);
        if (buffer_data_to_buffer_->count(buffer_data)) {
          Buffer orig = (*buffer_data_to_buffer_)[buffer_data];
          int rw_mask = GetConstAccessMask(op->args[4]);
          ResolvedBufferSpan span = ResolveTvmAccessPtrSpan(
              analyzer_, orig, op->args[0].dtype(), op->args[2], op->args[3],
              current_min_extent_);
          CheckAccessPtrIndices(span.buffer, span.indices, span.extent,
                                /*is_load=*/(rw_mask & kAccessRead) != 0,
                                !disableOOBWarning &&
                                    !IsGlobalBuffer(span.buffer));
        }
      }
      if (recursively_collect_conds_) {
        int saved_min_extent = current_min_extent_;
        current_min_extent_ = 1;
        StmtExprVisitor::VisitExpr_(op);
        current_min_extent_ = saved_min_extent;
      }
      return;
    }

    int saved_min_extent = current_min_extent_;
    if (op->op.as<OpNode>()) {
      int min_elems = MinAtomicAccessElements(Downcast<Op>(op->op));
      if (min_elems > 1) {
        current_min_extent_ = std::max(current_min_extent_, min_elems);
      }
    }
    StmtExprVisitor::VisitExpr_(op);
    current_min_extent_ = saved_min_extent;
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    // Check if the buffer is in global scope
    CheckBufferIndices(op->buffer, op->indices, /*is_load=*/false,
                       !disableOOBWarning && !IsGlobalBuffer(op->buffer));
    if (recursively_collect_conds_) {
      StmtExprVisitor::VisitStmt_(op);
    }
  }

  // Helper function to determine if a buffer is global
  bool IsGlobalBuffer(const Buffer &buffer) {
    // The storage scope is often encoded in the buffer->data var name or
    // associated attributes. In typical TVM IR, global buffers have scope
    // "global". Here we assume a helper function GetPtrStorageScope is
    // available. If not, you might need to parse buffer->data->name_hint or
    // associated attributes.
    String scope = buffer.scope();
    return scope == "global";
  }

  // Helper function to store a bounds predicate as scalar Bool(1) conditions.
  void PushCondition(const PrimExpr &cond) {
    if (cond.dtype().is_scalar()) {
      ICHECK(cond.dtype() == DataType::Bool(1))
          << "condition is not a boolean: " << cond;
      PushScalarCondition(cond);
      return;
    }
    PrimExpr simplified = analyzer_->Simplify(cond);
    ICHECK(simplified.dtype().is_fixed_length_vector() &&
           simplified.dtype().is_bool())
        << "condition is not a fixed-length boolean vector: " << simplified;
    int lanes = simplified.dtype().lanes();
    for (int lane = 0; lane < lanes; lane++) {
      PrimExpr scalar =
          analyzer_->Simplify(VectorLaneScalarizer(lane)(simplified));
      ICHECK(scalar.dtype() == DataType::Bool(1))
          << "scalarized condition is not a boolean: " << scalar;
      PushScalarCondition(scalar);
    }
  }

  // Keep only predicates that still need a runtime guard.
  void PushScalarCondition(const PrimExpr &cond) {
    try {
      if (analyzer_->CanProve(cond, arith::ProofStrength::kSymbolicBound)) {
        return;
      }
    } catch (const std::exception &) {
      // Keep the runtime guard if proving fails.
    }
    _conditions.push_back(cond);
  }

  void CheckUpperBoundExpr(const Buffer &buffer, const PrimExpr &upper_expr,
                           const PrimExpr &shape_dim, bool throw_warning) {
    if (throw_warning && HasAnalyzerFragilePattern(upper_expr)) {
      return;
    }
    PrimExpr upper_bound_cond = upper_expr < shape_dim;
    bool can_prove_upper = false;
    try {
      can_prove_upper = analyzer_->CanProve(
          upper_bound_cond, arith::ProofStrength::kSymbolicBound);
    } catch (const std::exception &) {
      can_prove_upper = false;
    }

    if (!can_prove_upper) {
      arith::ConstIntBound index_bound = analyzer_->const_int_bound(upper_expr);
      arith::ConstIntBound shape_bound = analyzer_->const_int_bound(shape_dim);
      if (index_bound->max_value < shape_bound->min_value) {
        can_prove_upper = true;
      }
    }

    if (!can_prove_upper) {
      if (throw_warning) {
        LOG(WARNING) << "Index access may exceed buffer bounds: " << upper_expr
                     << " >= " << shape_dim
                     << "; Buffer name: " << buffer->name;
      }
      if (IsGlobalBuffer(buffer)) {
        PushCondition(upper_bound_cond);
      }
    }
  }

  void CheckLowerBoundExpr(const Buffer &buffer, const PrimExpr &lower_expr,
                           bool throw_warning) {
    if (throw_warning && HasAnalyzerFragilePattern(lower_expr)) {
      return;
    }
    PrimExpr lower_bound_cond = lower_expr >= 0;
    bool can_prove_lower = false;
    try {
      can_prove_lower = analyzer_->CanProve(
          lower_bound_cond, arith::ProofStrength::kSymbolicBound);
    } catch (const std::exception &) {
      can_prove_lower = false;
    }

    if (!can_prove_lower) {
      arith::ConstIntBound index_bound = analyzer_->const_int_bound(lower_expr);
      if (index_bound->min_value >= 0) {
        can_prove_lower = true;
      }
    }

    if (!can_prove_lower) {
      if (throw_warning) {
        LOG(WARNING) << "Index access may be negative: " << lower_expr << " < 0"
                     << "; Buffer name: " << buffer->name;
      }
      if (IsGlobalBuffer(buffer)) {
        PushCondition(lower_bound_cond);
      }
    }
  }

  static bool IsConstantIndexExpr(const PrimExpr &expr) {
    bool is_constant = true;
    PostOrderVisit(expr, [&](const ObjectRef &obj) {
      if (obj.as<VarNode>() || obj.as<BufferLoadNode>()) {
        is_constant = false;
      }
    });
    return is_constant;
  }

  // Check each index against the buffer shape dimensions
  void CheckBufferIndices(const Buffer &buffer, const Array<PrimExpr> &indices,
                          bool is_load, bool throw_warning) {
    if (indices.size() != buffer->shape.size()) {
      LOG(WARNING) << "Buffer access dimension mismatch: indices size ("
                   << indices.size() << ") vs. shape size ("
                   << buffer->shape.size() << ")";
      return;
    }

    for (size_t i = 0; i < indices.size(); i++) {
      PrimExpr index = indices[i];
      if (IsConstantIndexExpr(index)) {
        continue;
      }
      CheckUpperBoundExpr(buffer, index, buffer->shape[i], throw_warning);
      CheckLowerBoundExpr(buffer, index, throw_warning);
    }
  }

  bool HasDenseRowMajorStrides(const Buffer &buffer) {
    if (buffer->strides.empty()) {
      return true;
    }
    if (buffer->strides.size() != buffer->shape.size()) {
      return false;
    }
    auto needs_i64 = [](DataType dt) {
      return dt.bits() > 32 || (dt.is_uint() && dt.bits() == 32);
    };
    DataType cmp_dtype = DataType::Int(32);
    for (const PrimExpr &dim : buffer->shape) {
      if (!dim.dtype().is_int() && !dim.dtype().is_uint()) {
        return false;
      }
      if (needs_i64(dim.dtype())) {
        cmp_dtype = DataType::Int(64);
      }
    }
    for (const PrimExpr &stride : buffer->strides) {
      if (!stride.dtype().is_int() && !stride.dtype().is_uint()) {
        return false;
      }
      if (needs_i64(stride.dtype())) {
        cmp_dtype = DataType::Int(64);
      }
    }
    auto to_cmp = [&](const PrimExpr &expr) {
      return expr.dtype() == cmp_dtype ? expr : Cast(cmp_dtype, expr);
    };

    PrimExpr expected_stride = make_const(cmp_dtype, 1);
    for (size_t rev = buffer->shape.size(); rev > 0; --rev) {
      size_t i = rev - 1;
      PrimExpr actual_stride = to_cmp(buffer->strides[i]);
      bool matches = false;
      try {
        matches = analyzer_->CanProveEqual(actual_stride, expected_stride);
      } catch (const std::exception &) {
        matches = false;
      }
      if (!matches) {
        return false;
      }
      expected_stride = expected_stride * to_cmp(buffer->shape[i]);
    }
    return true;
  }

  // Check contiguous access_ptr span [base, base + extent - 1] against buffer.
  void CheckAccessPtrIndices(const Buffer &buffer,
                             const Array<PrimExpr> &indices,
                             const PrimExpr &extent, bool is_load,
                             bool throw_warning) {
    if (is_one(extent)) {
      CheckBufferIndices(buffer, indices, is_load, throw_warning);
      return;
    }
    if (indices.size() != buffer->shape.size() || indices.empty()) {
      CheckBufferIndices(buffer, indices, is_load, throw_warning);
      return;
    }

    auto cast_to = [](const PrimExpr &expr, DataType dtype) {
      PrimExpr scalar = BaseIndexForPhysicalOffset(expr);
      return scalar.dtype() == dtype ? scalar : Cast(dtype, scalar);
    };

    DataType idx_dtype = SelectIndexDType(indices, buffer->shape, extent);
    PrimExpr ext = cast_to(extent, idx_dtype);
    PrimExpr one = make_const(idx_dtype, 1);
    bool ext_positive = false;
    try {
      ext_positive =
          analyzer_->CanProve(ext >= one, arith::ProofStrength::kSymbolicBound);
    } catch (const std::exception &) {
      ext_positive = false;
    }

    if (indices.size() == 1) {
      PrimExpr base = cast_to(indices[0], idx_dtype);
      PrimExpr shape_dim = cast_to(buffer->shape[0], idx_dtype);
      PrimExpr end_index = base + ext - one;
      if (!ext_positive) {
        CheckUpperBoundExpr(buffer, base, shape_dim, throw_warning);
      }
      CheckUpperBoundExpr(buffer, end_index, shape_dim, throw_warning);
      CheckLowerBoundExpr(buffer, base, throw_warning);
      return;
    }

    for (size_t i = 0; i + 1 < indices.size(); ++i) {
      PrimExpr index = indices[i];
      if (!IsConstantIndexExpr(index)) {
        CheckUpperBoundExpr(buffer, cast_to(index, idx_dtype),
                            cast_to(buffer->shape[i], idx_dtype),
                            throw_warning);
      }
      CheckLowerBoundExpr(buffer, cast_to(index, idx_dtype), throw_warning);
    }

    PrimExpr last_idx = cast_to(indices[indices.size() - 1], idx_dtype);
    PrimExpr last_shape = cast_to(buffer->shape[indices.size() - 1], idx_dtype);
    if (!HasDenseRowMajorStrides(buffer)) {
      if (!ext_positive) {
        CheckUpperBoundExpr(buffer, last_idx, last_shape, throw_warning);
      }
      CheckUpperBoundExpr(buffer, last_idx + ext - one, last_shape,
                          throw_warning);
      CheckLowerBoundExpr(buffer, last_idx, throw_warning);
      return;
    }

    if (!IsConstantIndexExpr(indices[indices.size() - 1])) {
      CheckUpperBoundExpr(buffer, last_idx, last_shape, throw_warning);
    }
    CheckLowerBoundExpr(buffer, last_idx, throw_warning);
    PrimExpr linear_index = make_const(idx_dtype, 0);
    PrimExpr total_elements = make_const(idx_dtype, 1);
    for (size_t i = 0; i < indices.size(); ++i) {
      PrimExpr dim = cast_to(buffer->shape[i], idx_dtype);
      linear_index = linear_index * dim + cast_to(indices[i], idx_dtype);
      total_elements = total_elements * dim;
    }
    CheckUpperBoundExpr(buffer, linear_index + ext - one, total_elements,
                        throw_warning);
  }

  static bool HasAnalyzerFragilePattern(const PrimExpr &expr) {
    bool fragile = false;
    PostOrderVisit(expr, [&](const ObjectRef &obj) {
      if (obj->IsInstance<FloorDivNode>() || obj->IsInstance<FloorModNode>() ||
          obj->IsInstance<DivNode>() || obj->IsInstance<ModNode>()) {
        fragile = true;
        return;
      }
      if (const auto *call = obj.as<CallNode>()) {
        if (const auto *op_node = call->op.as<OpNode>()) {
          String name = op_node->name;
          if (name == "tir.bitwise_and" || name == "tir.bitwise_or" ||
              name == "tir.bitwise_xor" || name == "tir.shift_left" ||
              name == "tir.shift_right") {
            fragile = true;
          }
        }
      }
    });
    return fragile;
  }

  Array<PrimExpr> GetConditions() { return _conditions; }

private:
  Array<PrimExpr> _conditions;
  arith::Analyzer *analyzer_;
  bool recursively_collect_conds_;
  const Map<Var, Buffer> *buffer_data_to_buffer_{nullptr};
  int current_min_extent_{1};
};

class SafeMemorysRewriter : public IRMutatorWithAnalyzer {
public:
  // Static method to substitute and transform the given PrimFunc
  static PrimFunc Substitute(PrimFunc f) {
    arith::Analyzer analyzer;
    // Create an instance of the legalizer with the analyzer
    SafeMemorysRewriter substituter(&analyzer);
    // Get a mutable copy of the function node
    PrimFuncNode *fptr = f.CopyOnWrite();
    for (const auto &[_, buffer] : f->buffer_map) {
      substituter.buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
    // Apply the legalizer to the function body
    fptr->body = substituter.VisitStmt(f->body);
    return f;
  }

private:
  struct AccessPtrInfo {
    BufferLoad base_load;
    PrimExpr raw_offset;
    PrimExpr raw_extent;
    PrimExpr rw_mask;
    DataType ptr_dtype;
    bool is_tvm_access_ptr{false};
  };

  // Constructor initializing the base class with the analyzer
  SafeMemorysRewriter(arith::Analyzer *analyzer)
      : arith::IRMutatorWithAnalyzer(analyzer) {}

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(tl::access_ptr())) {
      return VisitAccessPtrCall(op);
    }

    PrimExpr expr = IRMutatorWithAnalyzer::VisitExpr_(op);
    const auto *call_node = expr.as<CallNode>();
    if (!call_node || !call_node->op.as<OpNode>()) {
      return expr;
    }
    Call call = Downcast<Call>(expr);
    Op call_op = Downcast<Op>(call->op);
    if (!IsAtomicOp(call_op) || call.dtype().is_handle()) {
      return call;
    }

    Array<PrimExpr> conditions = CollectCallAccessPtrConditions(call);
    if (conditions.empty()) {
      return call;
    }

    std::optional<AccessPtrInfo> fallback_ptr =
        TryGetAccessPtrInfo(call->args[0]);
    if (!fallback_ptr.has_value()) {
      return call;
    }

    PrimExpr safe_value = GetSafeValue(fallback_ptr->base_load->buffer);
    // Cast preserves the lane count, so vector-returning atomics need their
    // scalar buffer fallback broadcast before any element-type conversion.
    if (safe_value.dtype().lanes() != call.dtype().lanes()) {
      ICHECK(safe_value.dtype().is_scalar() &&
             call.dtype().is_fixed_length_vector())
          << "Cannot adapt safe value " << safe_value << " with dtype "
          << safe_value.dtype() << " to atomic return dtype " << call.dtype();
      safe_value = Broadcast(safe_value, call.dtype().lanes());
    }
    if (safe_value.dtype() != call.dtype()) {
      safe_value = Cast(call.dtype(), safe_value);
    }
    safe_value = analyzer_->Simplify(safe_value);
    return if_then_else(CombineConditions(conditions), call, safe_value);
  }

  PrimExpr VisitAccessPtrCall(const CallNode *op) {
    ICHECK_EQ(op->args.size(), 3U)
        << "tl.access_ptr expects 3 args: (BufferLoad, extent, rw_mask)";
    auto visit_expr = [this](const PrimExpr &expr) {
      return this->VisitExpr(expr);
    };
    Array<PrimExpr> args{
        detail::VisitAccessPtrBase(op->args[0], visit_expr),
        VisitExpr(op->args[1]),
        VisitExpr(op->args[2]),
    };
    return Call(op->dtype, op->op, args, op->annotations, op->span);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto load = Downcast<BufferLoad>(IRMutatorWithAnalyzer::VisitExpr_(op));

    // For Load/Store, we only check the current node, not its children.
    // Since rewriter will recursively visit children.
    SafeMemChecker checker(analyzer_, /*recursively_collect_conds=*/false);
    checker(load);
    Array<PrimExpr> conditions = checker.GetConditions();

    if (conditions.empty()) {
      return load;
    }

    // For loading, we can always use safe value if the access is out of
    // bounds. Flattening reverses the evaluation order of the legacy nested
    // guards, so only do it when every condition is pure and total.
    PrimExpr safe_value = GetSafeValue(load->buffer);
    if (CanFlattenConditions(conditions)) {
      return if_then_else(CombineConditions(conditions), load, safe_value);
    }
    PrimExpr guarded = load;
    for (const PrimExpr &condition : conditions) {
      guarded = if_then_else(condition, guarded, safe_value);
    }
    return guarded;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    // Check if the buffer is in global scope
    auto store = Downcast<BufferStore>(IRMutatorWithAnalyzer::VisitStmt_(op));

    SafeMemChecker checker(analyzer_, /*recursively_collect_conds=*/false);
    checker(store);
    Array<PrimExpr> conditions = checker.GetConditions();

    // Skip boundary check if the store value is an IfThenElse
    if (const IfThenElseNode *if_node = store->value.as<IfThenElseNode>()) {
      if (!conditions.empty()) {
        LOG(WARNING)
            << "Skipping boundary check for store with IfThenElse value: "
            << store->value
            << "\nAs manual boundary check detected, potential out-of-bounds "
               "access may occur."
            << "\nAuto detect boundaries are " << conditions;
        return store;
      }
      return store;
    }

    if (conditions.empty()) {
      return store;
    }

    // If a store is out of bounds, we skip the corresponding stmt directly.
    if (CanFlattenConditions(conditions)) {
      return IfThenElse(CombineConditions(conditions), store, Stmt(),
                        store->span);
    }
    Stmt guarded = store;
    for (const PrimExpr &condition : conditions) {
      guarded = IfThenElse(condition, guarded, Stmt(), store->span);
    }
    return guarded;
  }

  // Recursively check Load/Store in the call arguments.
  // For example
  // T.call_extern("handle", "atomicAddx2", T.address_of(C),
  // T.address_of(C_shared))

  // NOTE(chaofan): This is currently not the most rigorous solution.
  // The check here is primarily intended to handle extern functions like
  // atomicAdd, which may involve memory access. Due to their special nature,
  // the BufferLoad in their parameters might be used for boundary checks of the
  // current statement. The current solution adopts a simplified approach:
  // directly applying the boundary constraints of all parameters to the
  // statement. While not entirely precise, it addresses most common scenarios.
  // Check if the call is an atomic operation
  bool IsAtomicOp(const Op &op) {
    return op == atomic_add_elem_op() || op == atomic_add_ret_elem_op() ||
           op == atomic_addx2_elem_op() || op == atomic_addx2_ret_elem_op() ||
           op == atomic_addx4_elem_op() || op == atomic_addx4_ret_elem_op() ||
           op == atomic_load_elem_op() || op == atomic_store_elem_op() ||
           op == atomic_max_elem_op() || op == atomic_max_ret_elem_op() ||
           op == atomic_min_elem_op() || op == atomic_min_ret_elem_op();
  }

  bool IsCPAsyncOp(const Op &op) {
    return op == builtin::ptx_cp_async() || op == tl::ptx_cp_async();
  }

  static constexpr int kCPAsyncDstPtrArg = 0;
  static constexpr int kCPAsyncSrcPtrArg = 1;

  std::optional<AccessPtrInfo> TryGetAccessPtrInfo(const PrimExpr &expr) {
    const auto *ptr_call = expr.as<CallNode>();
    if (!ptr_call) {
      return std::nullopt;
    }

    if (ptr_call->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(ptr_call->args.size(), 3U)
          << "tl.access_ptr expects 3 arguments, but got " << ptr_call->args;
      const auto *base_load = ptr_call->args[0].as<BufferLoadNode>();
      ICHECK(base_load) << "tl.access_ptr base must be BufferLoad, but got "
                        << ptr_call->args[0];
      BufferLoad load = Downcast<BufferLoad>(ptr_call->args[0]);
      return AccessPtrInfo{
          load,
          PrimExpr(),
          ptr_call->args[1],
          ptr_call->args[2],
          load->buffer->dtype,
          /*is_tvm_access_ptr=*/false,
      };
    }

    if (ptr_call->op.same_as(builtin::tvm_access_ptr())) {
      ICHECK_EQ(ptr_call->args.size(), 5U)
          << "tvm_access_ptr expects 5 arguments, but got " << ptr_call->args;
      const auto *var = ptr_call->args[1].as<VarNode>();
      ICHECK(var) << "tvm_access_ptr buffer data must be Var, but got "
                  << ptr_call->args[1];
      Var buffer_data = Downcast<Var>(ptr_call->args[1]);
      ICHECK(buffer_data_to_buffer_.count(buffer_data))
          << "Buffer data var " << buffer_data
          << " is not registered in buffer_data_to_buffer_.";
      Buffer orig = buffer_data_to_buffer_[buffer_data];
      DataType ptr_dtype = ptr_call->args[0].dtype();
      ResolvedBufferSpan span = ResolveTvmAccessPtrSpan(
          analyzer_, orig, ptr_dtype, ptr_call->args[2], ptr_call->args[3]);
      return AccessPtrInfo{
          BufferLoad(span.buffer, span.indices),
          ptr_call->args[2],
          ptr_call->args[3],
          ptr_call->args[4],
          ptr_dtype,
          /*is_tvm_access_ptr=*/true,
      };
    }

    return std::nullopt;
  }

  ResolvedBufferSpan ResolveAccessPtrSpan(
      const AccessPtrInfo &info, int min_ptr_elements = 1,
      const Optional<PrimExpr> &min_ptr_elems_expr = std::nullopt,
      const Optional<PrimExpr> &min_bytes_expr = std::nullopt) {
    if (info.is_tvm_access_ptr) {
      Buffer orig = buffer_data_to_buffer_[info.base_load->buffer->data];
      return ResolveTvmAccessPtrSpan(
          analyzer_, orig, info.ptr_dtype, info.raw_offset, info.raw_extent,
          min_ptr_elements, min_ptr_elems_expr, min_bytes_expr);
    }

    PrimExpr extent = EffectiveAccessExtent(info.raw_extent, min_ptr_elements);
    if (min_ptr_elems_expr.defined()) {
      DataType ext_dt =
          SelectIndexDType({extent}, {}, min_ptr_elems_expr.value());
      auto to_ext = [&](const PrimExpr &e) {
        return e.dtype() == ext_dt ? e : Cast(ext_dt, e);
      };
      extent = analyzer_->Simplify(
          tirx::Max(to_ext(extent), to_ext(min_ptr_elems_expr.value())));
    }
    if (min_bytes_expr.defined()) {
      int buf_bits = info.base_load->buffer->dtype.bits() *
                     info.base_load->buffer->dtype.lanes();
      if (buf_bits > 0) {
        if (const int64_t *num_bytes = as_const_int(min_bytes_expr.value());
            num_bytes && *num_bytes > 0) {
          int min_buf_elems =
              static_cast<int>((*num_bytes * 8 + buf_bits - 1) / buf_bits);
          extent = EffectiveAccessExtent(extent, min_buf_elems);
        } else {
          DataType ext_dt =
              SelectIndexDType({extent}, {}, min_bytes_expr.value());
          auto to_ext = [&](const PrimExpr &e) {
            return e.dtype() == ext_dt ? e : Cast(ext_dt, e);
          };
          PrimExpr req_elems =
              floordiv(to_ext(min_bytes_expr.value()) * make_const(ext_dt, 8) +
                           make_const(ext_dt, buf_bits - 1),
                       make_const(ext_dt, buf_bits));
          extent = analyzer_->Simplify(tirx::Max(to_ext(extent), req_elems));
        }
      }
    }
    return {info.base_load->buffer, info.base_load->indices, extent};
  }

  AccessPtrInfo GetRequiredAccessPtrInfo(const PrimExpr &expr,
                                         const char *context) {
    std::optional<AccessPtrInfo> info = TryGetAccessPtrInfo(expr);
    ICHECK(info.has_value())
        << context << " expects tl.access_ptr or tvm_access_ptr, got " << expr;
    return info.value();
  }

  Array<PrimExpr> CollectAccessPtrConditions(const PrimExpr &expr,
                                             int required_mask,
                                             int min_elements = 1) {
    Array<PrimExpr> conditions;
    std::optional<AccessPtrInfo> info = TryGetAccessPtrInfo(expr);
    if (!info.has_value() || !AccessMaskMayUse(info->rw_mask, required_mask)) {
      return conditions;
    }

    SafeMemChecker checker(analyzer_, /*recursively_collect_conds=*/false,
                           &buffer_data_to_buffer_);
    bool is_load = (GetConstAccessMask(info->rw_mask) & kAccessRead) != 0;
    ResolvedBufferSpan span = ResolveAccessPtrSpan(info.value(), min_elements);
    checker.CheckAccessPtrIndices(span.buffer, span.indices, span.extent,
                                  is_load, /*throw_warning=*/false);
    return checker.GetConditions();
  }

  Array<PrimExpr> CollectCallAccessPtrConditions(const Call &call) {
    Array<PrimExpr> conditions;
    int min_elements = call->op.as<OpNode>()
                           ? MinAtomicAccessElements(Downcast<Op>(call->op))
                           : 1;
    for (const PrimExpr &arg : call->args) {
      for (const PrimExpr &cond :
           CollectAccessPtrConditions(arg, kAccessReadWrite, min_elements)) {
        conditions.push_back(cond);
      }
    }
    return conditions;
  }

  bool NeedsEvaluateBoundaryCheck(const Call &call) {
    return call->op == builtin::call_extern() ||
           (call->op.as<OpNode>() && IsAtomicOp(Downcast<Op>(call->op)));
  }

  Array<PrimExpr> CollectCPAsyncConditions(const Call &call) {
    ICHECK_GE(call->args.size(), 3U)
        << "cp.async expects at least 3 arguments, but got " << call->args;
    Array<PrimExpr> conditions;
    AccessPtrInfo src_info =
        GetRequiredAccessPtrInfo(call->args[kCPAsyncSrcPtrArg], "cp.async");
    if (!AccessMaskMayUse(src_info.rw_mask, kAccessRead)) {
      return conditions;
    }

    Optional<PrimExpr> min_ptr_elems = std::nullopt;
    Optional<PrimExpr> min_bytes = std::nullopt;
    if (call->op.same_as(tl::ptx_cp_async())) {
      min_ptr_elems = call->args[2];
    } else if (call->op.same_as(builtin::ptx_cp_async())) {
      min_bytes = call->args[2];
    }
    ResolvedBufferSpan span = ResolveAccessPtrSpan(
        src_info, /*min_ptr_elements=*/1, min_ptr_elems, min_bytes);

    SafeMemChecker checker(analyzer_, /*recursively_collect_conds=*/false,
                           &buffer_data_to_buffer_);
    checker.CheckAccessPtrIndices(span.buffer, span.indices, span.extent,
                                  /*is_load=*/true, /*throw_warning=*/false);
    return checker.GetConditions();
  }

  Buffer GetCPAsyncSourceBuffer(const Call &call) {
    ICHECK_GE(call->args.size(), 3U)
        << "cp.async expects at least 3 arguments, but got " << call->args;
    AccessPtrInfo src_info =
        GetRequiredAccessPtrInfo(call->args[kCPAsyncSrcPtrArg], "cp.async");
    return src_info.base_load->buffer;
  }

  bool CanFlattenConditions(const Array<PrimExpr> &conditions) {
    for (const PrimExpr &condition : conditions) {
      ICHECK(condition.dtype() == DataType::Bool(1))
          << "Safe-memory condition must be a scalar boolean, but got "
          << condition.dtype() << ": " << condition;

      if (SideEffect(condition) > CallEffectKind::kPure) {
        return false;
      }

      bool is_total = true;
      PostOrderVisit(condition, [&](const ObjectRef &node) {
        if (node.as<CallNode>() || node.as<BufferLoadNode>() ||
            node.as<ProducerLoadNode>() || node.as<DivNode>() ||
            node.as<ModNode>() || node.as<FloorDivNode>() ||
            node.as<FloorModNode>()) {
          is_total = false;
        }
      });
      if (!is_total) {
        return false;
      }
    }
    return true;
  }

  PrimExpr CombineConditionsFrom(const Array<PrimExpr> &conditions, size_t i) {
    if (i == conditions.size()) {
      return PrimExpr();
    }

    PrimExpr condition = conditions[i];
    bool implied = false;
    try {
      implied =
          analyzer_->CanProve(condition, arith::ProofStrength::kSymbolicBound);
    } catch (const std::exception &) {
      // Keep the runtime guard if proving fails.
    }
    if (implied) {
      return CombineConditionsFrom(conditions, i + 1);
    }

    With<arith::ConstraintContext> constraint(analyzer_, condition);
    PrimExpr rest = CombineConditionsFrom(conditions, i + 1);
    return rest.defined() ? tirx::And(condition, rest) : condition;
  }

  PrimExpr CombineConditions(const Array<PrimExpr> &conditions) {
    ICHECK(!conditions.empty());
    for (const PrimExpr &condition : conditions) {
      ICHECK(condition.dtype() == DataType::Bool(1))
          << "Safe-memory condition must be a scalar boolean, but got "
          << condition.dtype() << ": " << condition;
    }
    PrimExpr combined = CombineConditionsFrom(conditions, 0);
    ICHECK(combined.defined());
    return analyzer_->Simplify(combined);
  }

  Optional<PrimExpr> GetCPAsyncPredicate(const Call &call) {
    if (call->args.size() >= 4U) {
      return call->args[3];
    }
    return Optional<PrimExpr>();
  }

  bool HasUnitInnermostStride(const Buffer &buffer) {
    if (buffer->strides.empty()) {
      return true;
    }
    PrimExpr inner = buffer->strides[buffer->strides.size() - 1];
    if (!inner.dtype().is_int() && !inner.dtype().is_uint()) {
      return false;
    }
    try {
      return analyzer_->CanProveEqual(inner, make_const(inner.dtype(), 1));
    } catch (const std::exception &) {
      return false;
    }
  }

  int64_t GetCPAsyncDstElements(const Call &call,
                                const AccessPtrInfo &dst_info) {
    DataType dst_dtype = dst_info.base_load->buffer->dtype;
    int dst_elem_bits = dst_dtype.bits() * dst_dtype.lanes();
    int ptr_bits = dst_info.ptr_dtype.bits() * dst_info.ptr_dtype.lanes();
    if (call->op.same_as(tl::ptx_cp_async())) {
      if (const int64_t *num_elems = as_const_int(call->args[2]);
          num_elems && *num_elems > 0) {
        if (ptr_bits > 0 && dst_elem_bits > 0) {
          return std::max<int64_t>(1, (*num_elems * ptr_bits) / dst_elem_bits);
        }
        return *num_elems;
      }
    } else if (call->op.same_as(builtin::ptx_cp_async())) {
      if (const int64_t *num_bytes = as_const_int(call->args[2]);
          num_bytes && *num_bytes > 0 && dst_elem_bits > 0) {
        return std::max<int64_t>(1, (*num_bytes * 8) / dst_elem_bits);
      }
    }
    if (const int64_t *ext = as_const_int(dst_info.raw_extent);
        ext && *ext > 0) {
      if (ptr_bits > 0 && dst_elem_bits > 0) {
        return std::max<int64_t>(1, (*ext * ptr_bits) / dst_elem_bits);
      }
      return *ext;
    }
    return 1;
  }

  Stmt MakeCPAsyncFallbackStore(const AccessPtrInfo &dst_info,
                                const PrimExpr &fill_value, int64_t dst_elems,
                                const Span &span) {
    Buffer dst_buffer = dst_info.base_load->buffer;
    Array<PrimExpr> dst_indices = dst_info.base_load->indices;
    if (!dst_info.is_tvm_access_ptr &&
        (dst_elems <= 1 || dst_indices.empty())) {
      return BufferStore(dst_buffer, fill_value, dst_indices,
                         /*predicate=*/std::nullopt, span);
    }

    bool can_index_last_axis = false;
    if (!dst_info.is_tvm_access_ptr && !dst_indices.empty() &&
        dst_buffer->axis_separators.empty() &&
        dst_buffer->shape.size() == dst_indices.size() &&
        HasUnitInnermostStride(dst_buffer)) {
      if (dst_indices.size() == 1) {
        can_index_last_axis = true;
      } else {
        size_t last_dim = dst_indices.size() - 1;
        PrimExpr last_idx = dst_indices[last_dim];
        DataType idx_dtype = SelectIndexDType(
            {last_idx}, {dst_buffer->shape[last_dim]},
            IntImm(DataType::Int(32), static_cast<int>(dst_elems)));
        auto to_idx = [&](const PrimExpr &e) {
          return e.dtype() == idx_dtype ? e : Cast(idx_dtype, e);
        };
        PrimExpr end_idx = to_idx(last_idx) +
                           make_const(idx_dtype, static_cast<int>(dst_elems));
        try {
          can_index_last_axis = analyzer_->CanProve(
              end_idx <= to_idx(dst_buffer->shape[last_dim]),
              arith::ProofStrength::kSymbolicBound);
        } catch (const std::exception &) {
          can_index_last_axis = false;
        }
      }
    }

    if (can_index_last_axis) {
      size_t last_dim = dst_indices.size() - 1;
      PrimExpr last_idx = dst_indices[last_dim];
      DataType idx_dtype = last_idx.dtype().element_of();
      if (dst_buffer->dtype.is_scalar()) {
        Array<PrimExpr> vec_indices = dst_indices;
        vec_indices.Set(last_dim, Ramp(last_idx, make_const(idx_dtype, 1),
                                       static_cast<int>(dst_elems)));
        return BufferStore(dst_buffer,
                           Broadcast(fill_value, static_cast<int>(dst_elems)),
                           vec_indices, /*predicate=*/std::nullopt, span);
      }

      Array<Stmt> stores;
      for (int64_t k = 0; k < dst_elems; ++k) {
        Array<PrimExpr> elem_indices = dst_indices;
        elem_indices.Set(
            last_dim, analyzer_->Simplify(last_idx + make_const(idx_dtype, k)));
        stores.push_back(BufferStore(dst_buffer, fill_value, elem_indices,
                                     /*predicate=*/std::nullopt, span));
      }
      return SeqStmt(stores, span);
    }

    Buffer orig_dst = dst_info.is_tvm_access_ptr &&
                              buffer_data_to_buffer_.count(dst_buffer->data)
                          ? buffer_data_to_buffer_[dst_buffer->data]
                          : dst_buffer;
    Buffer flat_dst = MakePhysicalFlatBuffer(analyzer_, orig_dst,
                                             /*zero_elem_offset=*/true);
    PrimExpr phys_base;
    if (dst_info.is_tvm_access_ptr) {
      int ptr_bits = dst_info.ptr_dtype.bits() * dst_info.ptr_dtype.lanes();
      int buf_bits = flat_dst->dtype.bits() * flat_dst->dtype.lanes();
      if (ptr_bits > 0 && buf_bits > 0 && ptr_bits != buf_bits) {
        DataType calc_dt =
            SelectIndexDType({dst_info.raw_offset}, flat_dst->shape,
                             IntImm(DataType::Int(32), 1));
        PrimExpr off = dst_info.raw_offset.dtype() == calc_dt
                           ? dst_info.raw_offset
                           : Cast(calc_dt, dst_info.raw_offset);
        phys_base =
            analyzer_->Simplify(floordiv(off * make_const(calc_dt, ptr_bits),
                                         make_const(calc_dt, buf_bits)));
      } else {
        phys_base = analyzer_->Simplify(dst_info.raw_offset);
      }
    } else {
      phys_base =
          ComputePhysicalLinearOffset(analyzer_, dst_buffer, dst_indices);
    }

    DataType phys_dtype = phys_base.dtype().element_of();
    if (dst_elems <= 1) {
      return BufferStore(flat_dst, fill_value, {phys_base},
                         /*predicate=*/std::nullopt, span);
    }
    if (flat_dst->dtype.is_scalar()) {
      return BufferStore(flat_dst,
                         Broadcast(fill_value, static_cast<int>(dst_elems)),
                         {Ramp(phys_base, make_const(phys_dtype, 1),
                               static_cast<int>(dst_elems))},
                         /*predicate=*/std::nullopt, span);
    }

    Array<Stmt> stores;
    for (int64_t k = 0; k < dst_elems; ++k) {
      stores.push_back(BufferStore(
          flat_dst, fill_value,
          {analyzer_->Simplify(phys_base + make_const(phys_dtype, k))},
          /*predicate=*/std::nullopt, span));
    }
    return SeqStmt(stores, span);
  }

  Stmt RewriteCPAsync(const Evaluate &evaluate, const Call &call,
                      const Array<PrimExpr> &conditions) {
    if (conditions.empty()) {
      return evaluate;
    }

    ICHECK_GE(call->args.size(), 3U)
        << "cp.async expects at least 3 arguments, but got " << call->args;
    AccessPtrInfo dst_info =
        GetRequiredAccessPtrInfo(call->args[kCPAsyncDstPtrArg], "cp.async");
    Buffer src_buffer = GetCPAsyncSourceBuffer(call);

    PrimExpr combined = CombineConditions(conditions);
    Optional<PrimExpr> existing_predicate = GetCPAsyncPredicate(call);

    PrimExpr safe_value = GetSafeValue(src_buffer);
    DataType dst_dtype = dst_info.base_load->buffer->dtype;
    if (safe_value.dtype().lanes() != dst_dtype.lanes()) {
      ICHECK(safe_value.dtype().is_scalar() &&
             dst_dtype.is_fixed_length_vector())
          << "Cannot adapt safe value " << safe_value << " with dtype "
          << safe_value.dtype() << " to cp.async destination dtype "
          << dst_dtype;
      safe_value = Broadcast(safe_value, dst_dtype.lanes());
    }
    if (safe_value.dtype() != dst_dtype) {
      safe_value = Cast(dst_dtype, safe_value);
    }
    safe_value = analyzer_->Simplify(safe_value);

    // Hardware zero-fill requires an all-zero bit pattern.
    if (IsZeroBitPattern(safe_value)) {
      PrimExpr predicate = existing_predicate.defined()
                               ? analyzer_->Simplify(tirx::And(
                                     existing_predicate.value(), combined))
                               : combined;
      Array<PrimExpr> new_args{call->args[0], call->args[1], call->args[2]};
      new_args.push_back(predicate);
      return Evaluate(
          Call(call->dtype, call->op, new_args, call->annotations, call->span));
    }

    int64_t dst_elems = GetCPAsyncDstElements(call, dst_info);
    PrimExpr fill_value = safe_value;
    if (existing_predicate.defined()) {
      PrimExpr pred = analyzer_->Simplify(existing_predicate.value());
      if (is_zero(pred)) {
        fill_value = make_zero(dst_dtype);
      } else if (!is_one(pred)) {
        fill_value = if_then_else(pred, safe_value, make_zero(dst_dtype));
      }
    }
    Stmt else_case = MakeCPAsyncFallbackStore(dst_info, fill_value, dst_elems,
                                              evaluate->span);
    return IfThenElse(combined, evaluate, else_case, evaluate->span);
  }

  Stmt WrapEvaluateWithConditions(const Evaluate &evaluate,
                                  const Array<PrimExpr> &conditions) {
    if (conditions.empty()) {
      return evaluate;
    }
    Stmt evaluate_with_conditions = evaluate;
    for (auto cond : conditions) {
      evaluate_with_conditions =
          IfThenElse(cond, evaluate_with_conditions, Stmt(), evaluate->span);
    }
    return evaluate_with_conditions;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    auto evaluate = Downcast<Evaluate>(op);

    if (const CallNode *call_node = op->value.as<CallNode>()) {
      Call call = Downcast<Call>(op->value);
      if (call->op.as<OpNode>() && IsCPAsyncOp(Downcast<Op>(call->op))) {
        Array<PrimExpr> conditions = CollectCPAsyncConditions(call);
        if (conditions.empty()) {
          // Fallback when we cannot recover the underlying buffer access
          // directly from the access_ptr arguments.
          SafeMemChecker checker(analyzer_, /*recursively_collect_conds=*/true,
                                 &buffer_data_to_buffer_);
          checker(call);
          conditions = checker.GetConditions();
        }
        return RewriteCPAsync(evaluate, call, conditions);
      }

      if (NeedsEvaluateBoundaryCheck(call)) {
        // For side-effect calls (extern/atomic), recursively collect
        // conditions from all children. We avoid rewriting BufferLoad in call
        // arguments directly to prevent nullptr issues in downstream lowering.
        SafeMemChecker checker(analyzer_, /*recursively_collect_conds=*/true,
                               &buffer_data_to_buffer_);
        checker(call);
        Array<PrimExpr> conditions = checker.GetConditions();
        return WrapEvaluateWithConditions(evaluate, conditions);
      }
    }

    return evaluate;
  }

  Stmt VisitStmt_(const AllocBufferNode *op) final {
    buffer_data_to_buffer_.Set(op->buffer->data, op->buffer);
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  Stmt VisitStmt_(const DeclBufferNode *op) final {
    buffer_data_to_buffer_.Set(op->buffer->data, op->buffer);
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    for (auto buffer : op->alloc_buffers) {
      buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
    if (op->annotations.count(attr::kSafeValueMap)) {
      auto map = op->annotations.Get(attr::kSafeValueMap)
                     ->as<Map<Var, PrimExpr>>()
                     .value();
      for (const auto &[var, safe_value] : map) {
        ICHECK(buffer_data_to_buffer_.count(var))
            << "buffer " << var << " is not found in the block "
            << buffer_data_to_buffer_;
        auto buffer = buffer_data_to_buffer_[var];
        annotated_safe_value_map_.Set(buffer, safe_value);
        annotated_safe_value_by_data_.Set(var, safe_value);
      }
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  // Get the safe value of the buffer
  PrimExpr GetSafeValue(const Buffer &buffer) {
    if (annotated_safe_value_map_.count(buffer)) {
      return annotated_safe_value_map_[buffer];
    }
    if (annotated_safe_value_by_data_.count(buffer->data)) {
      return annotated_safe_value_by_data_[buffer->data];
    }
    return make_zero(buffer->dtype);
  }

  Map<Var, Buffer> buffer_data_to_buffer_;
  Map<Buffer, PrimExpr> annotated_safe_value_map_;
  Map<Var, PrimExpr> annotated_safe_value_by_data_;
};

// Create a pass that legalizes vectorized loops in the IRModule
tvm::transform::Pass LegalizeSafeMemoryAccess() {
  using namespace tirx::transform;
  // Define the transformation function to be applied
  auto pass_func = [=](PrimFunc f, const IRModule &m, PassContext ctx) {
    bool disable_safe_memory_legalize =
        ctx->GetConfig<Bool>(kDisableSafeMemoryLegalize, Bool(false)).value();
    if (disable_safe_memory_legalize) {
      return f;
    }
    return SafeMemorysRewriter::Substitute(std::move(f));
  };
  // Create and return a PrimFunc pass with the transformation function
  return CreatePrimFuncPass(pass_func, 0, "tl.LegalizeSafeMemoryAccess", {});
}

// Register the pass globally so it can be used in the compilation pipeline
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LegalizeSafeMemoryAccess",
                        LegalizeSafeMemoryAccess);
}

} // namespace tl
} // namespace tvm
