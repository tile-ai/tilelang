/*!
 * \file layout/layout.cc
 *
 */

#include "layout.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "support/check.h"
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>

#include <tvm/arith/pattern.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include "arith/pattern_match.h"
#include "utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

Array<Var> CreateReshapeVars(const Array<PrimExpr> &shape,
                             arith::Analyzer *analyzer) {
  Array<Var> vars;
  vars.reserve(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    auto var = Var(std::string("n_") + std::to_string(i), shape[i].dtype());
    analyzer->Bind(var,
                   Range::FromMinExtent(make_zero(shape[i].dtype()), shape[i]));
    vars.push_back(var);
  }
  return vars;
}

PrimExpr PromoteToDtype(const PrimExpr &expr, DataType dtype) {
  return expr.dtype() == dtype ? expr : cast(dtype, expr);
}

bool ShapeNeedsInt64(const Array<PrimExpr> &shape, int64_t scale = 1) {
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  int64_t prod = 1;
  for (const auto &d : shape) {
    if (d.dtype().bits() > 32) {
      return true;
    }
    if (const auto *imm = d.as<IntImmNode>()) {
      if (imm->value > 0 && prod > kInt32Max / imm->value) {
        return true;
      }
      if (imm->value > 0) {
        prod *= imm->value;
      }
    }
  }
  if (scale > 1 && prod > kInt32Max / scale) {
    return true;
  }
  return false;
}

bool HasSymbolicDim(const Array<PrimExpr> &shape) {
  for (const auto &d : shape) {
    if (!d.as<IntImmNode>()) {
      return true;
    }
  }
  return false;
}

DataType SelectReshapeDtype(const Array<PrimExpr> &input_shape,
                            const Array<PrimExpr> &shape,
                            const PrimExpr &rescale_num,
                            const PrimExpr &rescale_den, int64_t flat_scale = 1,
                            bool promote_symbolic = false) {
  if (ShapeNeedsInt64(input_shape) || ShapeNeedsInt64(shape, flat_scale) ||
      rescale_num.dtype().bits() > 32 || rescale_den.dtype().bits() > 32) {
    return DataType::Int(64);
  }
  if (promote_symbolic && HasSymbolicDim(shape)) {
    return DataType::Int(64);
  }
  if (const auto *imm = rescale_den.as<IntImmNode>();
      imm && imm->value > 0 && ShapeNeedsInt64(shape, imm->value)) {
    return DataType::Int(64);
  }
  return DataType::Int(32);
}

PrimExpr ComputeShapeProduct(const Array<PrimExpr> &dims, DataType dtype) {
  PrimExpr prod = make_const(dtype, 1);
  for (const auto &d : dims) {
    prod = prod * PromoteToDtype(d, dtype);
  }
  return prod;
}

PrimExpr ComputeFlatIndex(const Array<PrimExpr> &shape, const Array<Var> &vars,
                          DataType idx_dtype) {
  PrimExpr flat_index = make_zero(idx_dtype);
  for (size_t i = 0; i < shape.size(); ++i) {
    PrimExpr stride = make_const(idx_dtype, 1);
    for (size_t j = i + 1; j < shape.size(); ++j) {
      stride = stride * PromoteToDtype(shape[j], idx_dtype);
    }
    flat_index = flat_index + PromoteToDtype(vars[i], idx_dtype) * stride;
  }
  return flat_index;
}

Array<PrimExpr> RecoverOriginalIndices(const Array<PrimExpr> &shape,
                                       const PrimExpr &flat_index,
                                       DataType idx_dtype) {
  Array<PrimExpr> original_indices;
  PrimExpr remaining = PromoteToDtype(flat_index, idx_dtype);
  for (size_t i = 0; i < shape.size(); ++i) {
    PrimExpr stride = make_const(idx_dtype, 1);
    for (size_t j = i + 1; j < shape.size(); ++j) {
      stride = stride * PromoteToDtype(shape[j], idx_dtype);
    }
    original_indices.push_back(floordiv(remaining, stride));
    remaining = floormod(remaining, stride);
  }
  return original_indices;
}

PrimExpr SubstituteWithDataTypeLegalization(const PrimExpr &expr,
                                            const Map<Var, PrimExpr> &vmap) {
  if (vmap.empty()) {
    return expr;
  }
  return tirx::SubstituteWithDataTypeLegalization(
      expr, [&](const Var &var) { return vmap.Get(var); });
}

Array<PrimExpr> SubstituteForwardIndex(const Array<PrimExpr> &forward_index,
                                       const Array<Var> &src_vars,
                                       const Array<PrimExpr> &original_indices,
                                       arith::Analyzer *analyzer) {
  ICHECK_EQ(src_vars.size(), original_indices.size());
  Map<Var, PrimExpr> vmap;
  for (size_t i = 0; i < src_vars.size(); ++i) {
    vmap.Set(src_vars[i], original_indices[i]);
  }
  return forward_index.Map([&](const PrimExpr &fwd_expr) {
    return analyzer->Simplify(
        SubstituteWithDataTypeLegalization(fwd_expr, vmap));
  });
}

PrimExpr SubstituteReshapedExpr(const PrimExpr &expr,
                                const Array<Var> &src_vars,
                                const Array<PrimExpr> &original_indices,
                                arith::Analyzer *analyzer) {
  ICHECK_EQ(src_vars.size(), original_indices.size());
  Map<Var, PrimExpr> vmap;
  for (size_t i = 0; i < src_vars.size(); ++i) {
    vmap.Set(src_vars[i], original_indices[i]);
  }
  return analyzer->Simplify(SubstituteWithDataTypeLegalization(expr, vmap));
}

/*!
 * \brief Derive the layout of a reinterpreting view (same storage, new
 *        element width).
 *
 * Layout outputs are measured in the buffer's own elements, so aliases of
 * one storage are compatible iff they induce the same storage-bit map,
 * bit(k) = flat_output(k) * elem_bits. Deriving a view's layout is unit
 * conversion through that map, and the directions are not symmetric:
 *  - Narrowing by a factor f: old element q becomes new elements
 *    f*q .. f*q+f-1; always representable, as last_output * f + lane.
 *  - Widening by f: representable only when every aligned group of f old
 *    elements sits contiguously in one aligned slot, which is proven here;
 *    a layout that interleaves storage below the new element width (e.g.
 *    the pack::16b TMEM form) has no compatible view layout, a hard error.
 *
 * Returns an undefined Layout when the widths match: the generic flat-index
 * reshape is exact then, and only then.
 */
Layout TryReinterpretReshape(const LayoutNode *layout_node,
                             const Array<PrimExpr> &shape,
                             arith::Analyzer *analyzer,
                             const PrimExpr &old_elem_bits_expr,
                             const PrimExpr &new_elem_bits_expr) {
  const int64_t *old_elem_bits = as_const_int(old_elem_bits_expr);
  const int64_t *new_elem_bits = as_const_int(new_elem_bits_expr);
  if (old_elem_bits == nullptr || new_elem_bits == nullptr ||
      *old_elem_bits == *new_elem_bits) {
    return Layout();
  }
  ICHECK_GT(*old_elem_bits, 0);
  ICHECK_GT(*new_elem_bits, 0);

  const Array<PrimExpr> &input_shape = layout_node->InputShape();
  const Array<Var> &src_vars = layout_node->InputVars();
  Array<Var> new_vars = CreateReshapeVars(shape, analyzer);

  if (*old_elem_bits > *new_elem_bits) {
    ICHECK_EQ(*old_elem_bits % *new_elem_bits, 0)
        << "cannot reinterpret " << *old_elem_bits << "-bit elements as "
        << *new_elem_bits << "-bit elements";
    int64_t pack_factor = *old_elem_bits / *new_elem_bits;
    DataType idx_dtype = SelectReshapeDtype(input_shape, shape, Integer(1),
                                            Integer(pack_factor));
    PrimExpr flat_index = ComputeFlatIndex(shape, new_vars, idx_dtype);
    PrimExpr pack = make_const(idx_dtype, pack_factor);
    PrimExpr old_flat_index = floordiv(flat_index, pack);
    PrimExpr lane_in_pack = floormod(flat_index, pack);

    Array<PrimExpr> original_indices =
        RecoverOriginalIndices(input_shape, old_flat_index, idx_dtype);
    Array<PrimExpr> new_forward_index = SubstituteForwardIndex(
        layout_node->GetForwardIndex(), src_vars, original_indices, analyzer);
    ICHECK(!new_forward_index.empty());
    PrimExpr last = new_forward_index.back();
    new_forward_index.Set(
        new_forward_index.size() - 1,
        analyzer->Simplify(
            last * PromoteToDtype(Integer(pack_factor), last.dtype()) +
            PromoteToDtype(lane_in_pack, last.dtype())));
    return Layout(shape, new_vars, new_forward_index);
  } else { // *old_elem_bits < *new_elem_bits
    ICHECK_EQ(*new_elem_bits % *old_elem_bits, 0)
        << "cannot reinterpret " << *old_elem_bits << "-bit elements as "
        << *new_elem_bits << "-bit elements";
    int64_t pack_factor = *new_elem_bits / *old_elem_bits;
    DataType idx_dtype = SelectReshapeDtype(
        input_shape, shape, Integer(1), Integer(pack_factor),
        /*flat_scale=*/pack_factor, /*promote_symbolic=*/true);
    PrimExpr flat_index = ComputeFlatIndex(shape, new_vars, idx_dtype);
    PrimExpr pack = make_const(idx_dtype, pack_factor);

    Var lane("_lane", idx_dtype);
    analyzer->Bind(lane, Range::FromMinExtent(make_zero(lane.dtype()), pack));
    Array<PrimExpr> base = SubstituteForwardIndex(
        layout_node->GetForwardIndex(), src_vars,
        RecoverOriginalIndices(input_shape, flat_index * pack, idx_dtype),
        analyzer);
    Array<PrimExpr> probe = SubstituteForwardIndex(
        layout_node->GetForwardIndex(), src_vars,
        RecoverOriginalIndices(input_shape, flat_index * pack + lane,
                               idx_dtype),
        analyzer);
    ICHECK(!base.empty());
    PrimExpr last_pack = make_const(base.back().dtype(), pack_factor);
    PrimExpr slot = floordiv(base.back(), last_pack);
    bool compatible = analyzer->CanProveEqual(
        probe.back(),
        slot * last_pack + PromoteToDtype(lane, last_pack.dtype()));
    for (size_t i = 0; compatible && i + 1 < base.size(); ++i) {
      compatible = analyzer->CanProveEqual(probe[i], base[i]);
    }
    ICHECK(compatible)
        << "cannot reinterpret layout " << layout_node->DebugOutput() << " as "
        << *new_elem_bits << "-bit elements: aliasing buffers must induce the "
        << "same storage layout, and this one interleaves storage below the "
        << "new element width";
    Array<PrimExpr> new_forward_index = base;
    new_forward_index.Set(new_forward_index.size() - 1,
                          analyzer->Simplify(slot));
    return Layout(shape, new_vars, new_forward_index);
  }
}

/*!
 * \brief The Fragment counterpart of TryReinterpretReshape above: the same
 *        unit conversion over the per-thread value index, with the thread
 *        mapping required to be invariant inside each widened group.
 */
Fragment TryReinterpretReshape(const FragmentNode *fragment_node,
                               const Array<PrimExpr> &shape,
                               arith::Analyzer *analyzer,
                               const PrimExpr &old_elem_bits_expr,
                               const PrimExpr &new_elem_bits_expr) {
  const int64_t *old_elem_bits = as_const_int(old_elem_bits_expr);
  const int64_t *new_elem_bits = as_const_int(new_elem_bits_expr);
  if (old_elem_bits == nullptr || new_elem_bits == nullptr ||
      *old_elem_bits == *new_elem_bits) {
    return Fragment();
  }
  ICHECK_GT(*old_elem_bits, 0);
  ICHECK_GT(*new_elem_bits, 0);

  const Array<PrimExpr> &input_shape = fragment_node->InputShape();
  const Array<Var> &src_vars = fragment_node->InputVars();
  Array<Var> new_vars = CreateReshapeVars(shape, analyzer);

  auto make_fragment = [&](Array<PrimExpr> forward_index,
                           PrimExpr forward_thread) {
    Fragment reshaped(shape, new_vars, forward_index, forward_thread,
                      fragment_node->ReplicateExtent(),
                      fragment_node->ReplicateVar());
    if (fragment_node->ThreadRange().defined()) {
      reshaped = reshaped->BindThreadRange(fragment_node->ThreadRange());
    }
    return reshaped;
  };

  if (*old_elem_bits > *new_elem_bits) {
    ICHECK_EQ(*old_elem_bits % *new_elem_bits, 0)
        << "cannot reinterpret " << *old_elem_bits << "-bit elements as "
        << *new_elem_bits << "-bit elements";
    int64_t pack_factor = *old_elem_bits / *new_elem_bits;
    DataType idx_dtype = SelectReshapeDtype(input_shape, shape, Integer(1),
                                            Integer(pack_factor));
    PrimExpr flat_index = ComputeFlatIndex(shape, new_vars, idx_dtype);
    PrimExpr pack = make_const(idx_dtype, pack_factor);
    PrimExpr old_flat_index = floordiv(flat_index, pack);
    PrimExpr lane_in_pack = floormod(flat_index, pack);

    Array<PrimExpr> original_indices =
        RecoverOriginalIndices(input_shape, old_flat_index, idx_dtype);
    Array<PrimExpr> new_forward_index = SubstituteForwardIndex(
        fragment_node->GetForwardIndex(), src_vars, original_indices, analyzer);
    ICHECK(!new_forward_index.empty());
    PrimExpr last = new_forward_index.back();
    new_forward_index.Set(
        new_forward_index.size() - 1,
        analyzer->Simplify(
            last * PromoteToDtype(Integer(pack_factor), last.dtype()) +
            PromoteToDtype(lane_in_pack, last.dtype())));
    PrimExpr new_forward_thread =
        SubstituteReshapedExpr(fragment_node->GetForwardThread(), src_vars,
                               original_indices, analyzer);
    return make_fragment(new_forward_index, new_forward_thread);
  } else { // *old_elem_bits < *new_elem_bits
    ICHECK_EQ(*new_elem_bits % *old_elem_bits, 0)
        << "cannot reinterpret " << *old_elem_bits << "-bit elements as "
        << *new_elem_bits << "-bit elements";
    int64_t pack_factor = *new_elem_bits / *old_elem_bits;
    DataType idx_dtype = SelectReshapeDtype(
        input_shape, shape, Integer(1), Integer(pack_factor),
        /*flat_scale=*/pack_factor, /*promote_symbolic=*/true);
    PrimExpr flat_index = ComputeFlatIndex(shape, new_vars, idx_dtype);
    PrimExpr pack = make_const(idx_dtype, pack_factor);
    Array<PrimExpr> original_indices =
        RecoverOriginalIndices(input_shape, flat_index * pack, idx_dtype);

    Var lane("_lane", idx_dtype);
    analyzer->Bind(lane, Range::FromMinExtent(make_zero(lane.dtype()), pack));
    Array<PrimExpr> probe_indices = RecoverOriginalIndices(
        input_shape, flat_index * pack + lane, idx_dtype);
    Array<PrimExpr> base = SubstituteForwardIndex(
        fragment_node->GetForwardIndex(), src_vars, original_indices, analyzer);
    Array<PrimExpr> probe = SubstituteForwardIndex(
        fragment_node->GetForwardIndex(), src_vars, probe_indices, analyzer);
    PrimExpr thread_base =
        SubstituteReshapedExpr(fragment_node->GetForwardThread(), src_vars,
                               original_indices, analyzer);
    PrimExpr thread_probe = SubstituteReshapedExpr(
        fragment_node->GetForwardThread(), src_vars, probe_indices, analyzer);
    ICHECK(!base.empty());
    PrimExpr last_pack = make_const(base.back().dtype(), pack_factor);
    PrimExpr slot = floordiv(base.back(), last_pack);
    bool compatible =
        analyzer->CanProveEqual(probe.back(),
                                slot * last_pack +
                                    PromoteToDtype(lane, last_pack.dtype())) &&
        analyzer->CanProveEqual(thread_probe, thread_base);
    for (size_t i = 0; compatible && i + 1 < base.size(); ++i) {
      compatible = analyzer->CanProveEqual(probe[i], base[i]);
    }
    ICHECK(compatible)
        << "cannot reinterpret fragment " << fragment_node->DebugOutput()
        << " as " << *new_elem_bits << "-bit elements: aliasing buffers must "
        << "induce the same storage layout, and this one interleaves storage "
        << "or threads below the new element width";
    Array<PrimExpr> new_forward_index = base;
    new_forward_index.Set(new_forward_index.size() - 1,
                          analyzer->Simplify(slot));
    return make_fragment(new_forward_index, thread_base);
  }
}

} // namespace

namespace detail {
Var MakeLayoutVar(size_t index) {
  return MakeLayoutVar(index, DataType::Int(32));
}

Var MakeLayoutVar(size_t index, DataType dtype) {
  std::string name = index < 16
                         ? std::string{'_', static_cast<char>('i' + index)}
                         : "_i" + std::to_string(index);
  return Var(name, dtype);
}
} // namespace detail

Array<Var> MakeLayoutVars(size_t ndim) {
  Array<Var> vars;
  vars.reserve(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    vars.push_back(detail::MakeLayoutVar(i));
  }
  return vars;
}

Array<Var> MakeLayoutVars(const Array<PrimExpr> &shape) {
  Array<Var> vars;
  vars.reserve(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    vars.push_back(detail::MakeLayoutVar(i, shape[i].dtype()));
  }
  return vars;
}

Var MakeReplicateVar() { return Var("_rep", DataType::Int(32)); }

Map<Var, Range> LayoutNode::GetVarMap() const {
  Map<Var, Range> map;
  for (size_t i = 0; i < InputDim(); i++) {
    map.Set(forward_vars_[i],
            Range::FromMinExtent(make_zero(input_size_[i].dtype()),
                                 input_size_[i]));
  }
  return map;
}

Map<Var, Range> FragmentNode::GetVarMap() const {
  auto map = LayoutNode::GetVarMap();
  map.Set(replicate_var_,
          Range::FromMinExtent(make_zero(ReplicateExtent().dtype()),
                               ReplicateExtent()));
  return map;
}

namespace {

constexpr int64_t kMaxExactLayoutDomain = 1 << 18;

struct IntTupleHash {
  size_t operator()(const std::vector<int64_t> &values) const {
    size_t seed = values.size();
    for (int64_t value : values) {
      seed ^=
          std::hash<int64_t>{}(value) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }
    return seed;
  }
};

std::string FormatIntTuple(const std::vector<int64_t> &values) {
  std::ostringstream os;
  os << '[';
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      os << ", ";
    }
    os << values[i];
  }
  os << ']';
  return os.str();
}

enum class ExactInjectivityStatus { kInjective, kNonInjective, kUnknown };

struct ExactInjectivityResult {
  ExactInjectivityStatus status;
  std::string detail;
};

ExactInjectivityResult
CheckStaticInjectivity(const Array<PrimExpr> &forward_indices,
                       const Map<Var, Range> &input_iters) {
  arith::Analyzer analyzer;
  std::vector<Var> vars;
  std::vector<int64_t> mins;
  std::vector<int64_t> extents;
  int64_t domain_size = 1;

  for (const auto &[var, range] : input_iters) {
    PrimExpr simplified_min = analyzer.Simplify(range->min);
    PrimExpr simplified_extent = analyzer.Simplify(range->extent);
    const int64_t *min = as_const_int(simplified_min);
    const int64_t *extent = as_const_int(simplified_extent);
    if (min == nullptr || extent == nullptr) {
      return {ExactInjectivityStatus::kUnknown,
              "the logical input domain is symbolic"};
    }
    if (*extent < 0) {
      return {ExactInjectivityStatus::kUnknown,
              "the logical input domain has a negative extent"};
    }
    if (*extent == 0) {
      return {ExactInjectivityStatus::kInjective, ""};
    }
    if (*extent > kMaxExactLayoutDomain / domain_size) {
      return {ExactInjectivityStatus::kUnknown,
              "the logical input domain exceeds the exact-check limit of " +
                  std::to_string(kMaxExactLayoutDomain) + " points"};
    }
    domain_size *= *extent;
    vars.push_back(var);
    mins.push_back(*min);
    extents.push_back(*extent);
  }

  using Coordinate = std::vector<int64_t>;
  std::unordered_map<Coordinate, Coordinate, IntTupleHash> first_preimage;
  first_preimage.reserve(static_cast<size_t>(domain_size));

  for (int64_t linear = 0; linear < domain_size; ++linear) {
    int64_t residual = linear;
    Coordinate input(vars.size());
    Map<Var, PrimExpr> substitution;
    for (size_t rev = vars.size(); rev > 0; --rev) {
      size_t i = rev - 1;
      input[i] = mins[i] + residual % extents[i];
      residual /= extents[i];
      substitution.Set(vars[i], IntImm(vars[i]->dtype, input[i]));
    }

    Coordinate output;
    output.reserve(forward_indices.size());
    for (const PrimExpr &index : forward_indices) {
      PrimExpr value = analyzer.Simplify(Substitute(index, substitution));
      std::optional<int64_t> constant = EvaluateConstantInteger(value);
      if (!constant) {
        return {ExactInjectivityStatus::kUnknown,
                "the forward map could not be evaluated exactly at logical "
                "coordinates " +
                    FormatIntTuple(input)};
      }
      output.push_back(*constant);
    }

    auto [it, inserted] = first_preimage.emplace(output, input);
    if (!inserted) {
      return {ExactInjectivityStatus::kNonInjective,
              "logical coordinates " + FormatIntTuple(it->second) + " and " +
                  FormatIntTuple(input) + " both map to physical coordinates " +
                  FormatIntTuple(output)};
    }
  }
  return {ExactInjectivityStatus::kInjective, ""};
}

enum class InverseRoundTripStatus { kValid, kInvalid, kUnknown };

struct InverseRoundTripResult {
  InverseRoundTripStatus status;
  std::string detail;
};

bool GetStaticDomain(const Array<PrimExpr> &shape,
                     std::vector<int64_t> *extents, int64_t *domain_size) {
  arith::Analyzer analyzer;
  *domain_size = 1;
  extents->clear();
  extents->reserve(shape.size());
  for (const PrimExpr &dim : shape) {
    const int64_t *extent = as_const_int(analyzer.Simplify(dim));
    if (extent == nullptr || *extent < 0) {
      return false;
    }
    if (*extent == 0) {
      *domain_size = 0;
    } else if (*domain_size != 0) {
      if (*extent > kMaxExactLayoutDomain / *domain_size) {
        return false;
      }
      *domain_size *= *extent;
    }
    extents->push_back(*extent);
  }
  return true;
}

std::vector<int64_t> UnflattenCoordinate(int64_t linear,
                                         const std::vector<int64_t> &extents) {
  std::vector<int64_t> coordinate(extents.size());
  for (size_t rev = extents.size(); rev > 0; --rev) {
    size_t i = rev - 1;
    coordinate[i] = linear % extents[i];
    linear /= extents[i];
  }
  return coordinate;
}

std::optional<std::vector<int64_t>>
EvaluateStaticMap(const Array<PrimExpr> &indices, const Array<Var> &vars,
                  const std::vector<int64_t> &input) {
  ICHECK_EQ(vars.size(), input.size());
  Map<Var, PrimExpr> substitution;
  for (size_t i = 0; i < input.size(); ++i) {
    Var placeholder = vars[i];
    substitution.Set(placeholder, IntImm(placeholder->dtype,
                                         static_cast<int64_t>(input[i])));
  }

  arith::Analyzer analyzer;
  std::vector<int64_t> output;
  output.reserve(indices.size());
  for (const PrimExpr &index : indices) {
    PrimExpr value = analyzer.Simplify(Substitute(index, substitution));
    std::optional<int64_t> constant = EvaluateConstantInteger(value);
    if (!constant) {
      return std::nullopt;
    }
    output.push_back(*constant);
  }
  return output;
}

bool CanProveInverseRoundTrip(const Array<PrimExpr> &input_shape,
                              const Array<PrimExpr> &output_shape,
                              const Array<Var> &forward_vars,
                              const Array<PrimExpr> &forward_indices,
                              const Array<Var> &backward_vars,
                              const Array<PrimExpr> &backward_indices) {
  arith::Analyzer analyzer;

  Array<Var> logical_vars;
  Map<Var, PrimExpr> logical_substitution;
  for (size_t i = 0; i < input_shape.size(); ++i) {
    Var var("__layout_logical_" + std::to_string(i), forward_vars[i].dtype());
    analyzer.Bind(var, Range(0, input_shape[i]));
    logical_vars.push_back(var);
    logical_substitution.Set(forward_vars[i], var);
  }
  Array<PrimExpr> physical_from_logical =
      Substitute(forward_indices, logical_substitution);
  Map<Var, PrimExpr> inverse_substitution;
  for (size_t i = 0; i < physical_from_logical.size(); ++i) {
    inverse_substitution.Set(backward_vars[i], physical_from_logical[i]);
  }
  Array<PrimExpr> recovered_logical =
      backward_indices.Map([&](const PrimExpr &e) {
        return SubstituteWithDataTypeLegalization(e, inverse_substitution);
      });
  for (size_t i = 0; i < logical_vars.size(); ++i) {
    if (!analyzer.CanProveEqual(recovered_logical[i], logical_vars[i])) {
      return false;
    }
  }

  Array<Var> physical_vars;
  Map<Var, PrimExpr> physical_substitution;
  for (size_t i = 0; i < output_shape.size(); ++i) {
    Var var("__layout_physical_" + std::to_string(i), backward_vars[i].dtype());
    analyzer.Bind(var, Range(0, output_shape[i]));
    physical_vars.push_back(var);
    physical_substitution.Set(backward_vars[i], var);
  }
  Array<PrimExpr> logical_from_physical =
      Substitute(backward_indices, physical_substitution);
  Map<Var, PrimExpr> forward_substitution;
  for (size_t i = 0; i < logical_from_physical.size(); ++i) {
    forward_substitution.Set(forward_vars[i], logical_from_physical[i]);
  }
  Array<PrimExpr> recovered_physical =
      forward_indices.Map([&](const PrimExpr &e) {
        return SubstituteWithDataTypeLegalization(e, forward_substitution);
      });
  for (size_t i = 0; i < physical_vars.size(); ++i) {
    if (!analyzer.CanProveEqual(recovered_physical[i], physical_vars[i])) {
      return false;
    }
  }
  return true;
}

InverseRoundTripResult CheckStaticInverseRoundTrip(
    const Array<PrimExpr> &input_shape, const Array<PrimExpr> &output_shape,
    const Array<Var> &forward_vars, const Array<PrimExpr> &forward_indices,
    const Array<Var> &backward_vars, const Array<PrimExpr> &backward_indices) {
  if (CanProveInverseRoundTrip(input_shape, output_shape, forward_vars,
                               forward_indices, backward_vars,
                               backward_indices)) {
    return {InverseRoundTripStatus::kValid, ""};
  }

  std::vector<int64_t> input_extents;
  std::vector<int64_t> output_extents;
  int64_t input_domain_size = 0;
  int64_t output_domain_size = 0;
  if (!GetStaticDomain(input_shape, &input_extents, &input_domain_size) ||
      !GetStaticDomain(output_shape, &output_extents, &output_domain_size)) {
    return {InverseRoundTripStatus::kUnknown,
            "the layout domain is symbolic or exceeds the exact-check limit"};
  }
  if (input_domain_size != output_domain_size) {
    return {InverseRoundTripStatus::kInvalid,
            "the logical and physical domains have different sizes"};
  }

  for (int64_t linear = 0; linear < input_domain_size; ++linear) {
    std::vector<int64_t> logical = UnflattenCoordinate(linear, input_extents);
    auto physical = EvaluateStaticMap(forward_indices, forward_vars, logical);
    if (!physical) {
      return {InverseRoundTripStatus::kUnknown,
              "the forward map could not be evaluated exactly at logical "
              "coordinate " +
                  FormatIntTuple(logical)};
    }
    auto recovered =
        EvaluateStaticMap(backward_indices, backward_vars, *physical);
    if (!recovered) {
      return {InverseRoundTripStatus::kUnknown,
              "the inverse map could not be evaluated exactly at physical "
              "coordinate " +
                  FormatIntTuple(*physical)};
    }
    if (*recovered != logical) {
      return {InverseRoundTripStatus::kInvalid,
              "logical coordinate " + FormatIntTuple(logical) +
                  " maps to physical coordinate " + FormatIntTuple(*physical) +
                  ", but the inferred inverse maps it to " +
                  FormatIntTuple(*recovered)};
    }
  }

  for (int64_t linear = 0; linear < output_domain_size; ++linear) {
    std::vector<int64_t> physical = UnflattenCoordinate(linear, output_extents);
    auto logical = EvaluateStaticMap(backward_indices, backward_vars, physical);
    if (!logical) {
      return {InverseRoundTripStatus::kUnknown,
              "the inverse map could not be evaluated exactly at physical "
              "coordinate " +
                  FormatIntTuple(physical)};
    }
    auto recovered = EvaluateStaticMap(forward_indices, forward_vars, *logical);
    if (!recovered) {
      return {InverseRoundTripStatus::kUnknown,
              "the forward map could not be evaluated exactly at logical "
              "coordinate " +
                  FormatIntTuple(*logical)};
    }
    if (*recovered != physical) {
      return {InverseRoundTripStatus::kInvalid,
              "physical coordinate " + FormatIntTuple(physical) +
                  " maps to logical coordinate " + FormatIntTuple(*logical) +
                  ", but the forward map maps it back to " +
                  FormatIntTuple(*recovered)};
    }
  }
  return {InverseRoundTripStatus::kValid, ""};
}

bool CanProveInjective(const Array<PrimExpr> &forward_indices,
                       const Map<Var, Range> &input_iters) {
  arith::Analyzer analyzer;
  Map<Var, PrimExpr> other_substitution;
  PrimExpr same_input = Bool(true);
  for (const auto &[var, range] : input_iters) {
    Var other(var->name_hint + "<OTHER>", var->dtype);
    analyzer.Bind(var, range);
    analyzer.Bind(other, range);
    other_substitution.Set(var, other);
    same_input = And(same_input, EQ(var, other));
  }

  PrimExpr same_output = Bool(true);
  for (const PrimExpr &index : forward_indices) {
    same_output =
        And(same_output, EQ(index, Substitute(index, other_substitution)));
  }
  auto exit_constraint = analyzer.EnterConstraint(same_output);
  bool injective = analyzer.CanProve(same_input);
  exit_constraint();
  return injective;
}

// A left inverse proves injectivity even when symbolic padding prevents a
// bijective IterMap. NoCheck only constructs the candidate: every logical
// coordinate must still be recovered on the original input domain.
bool CanProveLeftInverse(const Array<PrimExpr> &forward_indices,
                         const Map<Var, Range> &input_iters) {
  arith::Analyzer analyzer;
  PrimExpr nonempty = Bool(true);
  for (const auto &[var, range] : input_iters) {
    analyzer.Bind(var, range);
    nonempty = And(nonempty, range->extent > 0);
  }
  // Empty input domains are trivially injective. For a nonempty domain all
  // extents are positive, including symbolic strides in a flattened index.
  With<arith::ConstraintContext> constraint(&analyzer, nonempty);
  auto iter_map = arith::DetectIterMap(forward_indices, input_iters, 1,
                                       arith::IterMapLevel::NoCheck, &analyzer);
  if (!iter_map->errors.empty()) {
    return false;
  }
  Map<Var, PrimExpr> inverse;
  try {
    inverse = arith::InverseAffineIterMap(iter_map->indices, forward_indices);
  } catch (const Error &) {
    // NoCheck can produce overlapping iter sums that the inverse builder
    // cannot invert. Such a candidate supplies no proof of injectivity.
    return false;
  }
  for (const auto &[var, range] : input_iters) {
    auto it = inverse.find(var);
    PrimExpr recovered = it == inverse.end() ? range->min : (*it).second;
    if (!analyzer.CanProveEqual(recovered, var)) {
      return false;
    }
  }
  return true;
}

arith::IterMapResult MakeInjectivityError(const std::string &message) {
  arith::IterMapResult result;
  result->errors.push_back(message);
  return result;
}

arith::IterMapResult
DetectInjectiveMapping(const Array<PrimExpr> &forward_indices,
                       const Map<Var, Range> &input_iters,
                       bool require_padding_guard) {
  if (!require_padding_guard) {
    arith::Analyzer analyzer;
    arith::IterMapResult iter_map =
        arith::DetectIterMap(forward_indices, input_iters, 1,
                             arith::IterMapLevel::Bijective, &analyzer);
    if (iter_map->errors.empty()) {
      return iter_map;
    }
  }

  ExactInjectivityResult exact =
      CheckStaticInjectivity(forward_indices, input_iters);
  if (exact.status == ExactInjectivityStatus::kInjective) {
    return arith::IterMapResult();
  }
  if (exact.status == ExactInjectivityStatus::kNonInjective) {
    return MakeInjectivityError(exact.detail);
  }
  // The two symbolic proofs have disjoint blind spots, so neither subsumes
  // the other. CanProveInjective propagates equalities across outputs but
  // cannot invert floordiv/floormod with a symbolic divisor: it proves
  // (i, i + j) yet fails the padded partition ((i*n+j)%128, (i*n+j)//128).
  // CanProveLeftInverse decodes a mixed-radix IterMap digit by digit, which
  // handles that partition but has no candidate inverse for (i, i + j),
  // whose second output is not a radix chain. Keep both.
  if (CanProveInjective(forward_indices, input_iters) ||
      CanProveLeftInverse(forward_indices, input_iters)) {
    return arith::IterMapResult();
  }
  return MakeInjectivityError("injectivity could not be proven: " +
                              exact.detail);
}

} // namespace

LayoutNode::LayoutNode(Array<PrimExpr> input_size, Array<Var> forward_vars,
                       Array<PrimExpr> forward_index) {
  ICHECK_EQ(input_size.size(), forward_vars.size())
      << "LayoutNode: input_size (" << input_size.size()
      << ") and forward_vars (" << forward_vars.size() << ") must match";
  input_size_ = std::move(input_size);
  forward_vars_ = MakeLayoutVars(input_size_);
  Map<Var, PrimExpr> vmap;
  for (size_t i = 0; i < forward_vars.size(); ++i) {
    vmap.Set(forward_vars[i], forward_vars_[i]);
  }
  ICHECK_EQ(vmap.size(), forward_vars.size())
      << "LayoutNode: forward_vars must be distinct Vars, got " << forward_vars;
  arith::Analyzer analyzer;
  UpdateAnalyzer(&analyzer);
  forward_index_ = forward_index.Map([&](const PrimExpr &e) {
    return analyzer.Simplify(SubstituteWithDataTypeLegalization(e, vmap));
  });
}

Layout::Layout(Array<IterVar> forward_var, Array<PrimExpr> forward_index) {
  Array<PrimExpr> input_size;
  Array<Var> vars;
  input_size.reserve(forward_var.size());
  vars.reserve(forward_var.size());
  for (size_t i = 0; i < forward_var.size(); i++) {
    ICHECK(is_zero(forward_var[i]->dom->min));
    input_size.push_back(forward_var[i]->dom->extent);
    vars.push_back(forward_var[i]->var);
  }
  data_ = make_object<LayoutNode>(std::move(input_size), std::move(vars),
                                  std::move(forward_index));
}

Layout::Layout(Array<PrimExpr> input_size, Array<Var> forward_vars,
               Array<PrimExpr> forward_index) {
  data_ = make_object<LayoutNode>(
      std::move(input_size), std::move(forward_vars), std::move(forward_index));
}

void LayoutNode::RegisterReflection() {
  namespace refl = reflection;
  refl::ObjectDef<LayoutNode>()
      .def_ro("input_size", &LayoutNode::input_size_)
      .def_ro("forward_vars", &LayoutNode::forward_vars_,
              refl::AttachFieldFlag::SEqHashDef())
      .def_ro("forward_index", &LayoutNode::forward_index_)
      .def("_DebugOutput", &LayoutNode::DebugOutput);
}

void LayoutNode::UpdateAnalyzer(arith::Analyzer *analyzer) const {
  for (const auto &[var, dom] : GetVarMap()) {
    analyzer->Bind(var, dom);
  }
}

Array<PrimExpr> LayoutNode::GetForwardVars() const {
  Array<PrimExpr> vars;
  vars.reserve(forward_vars_.size());
  for (const Var &v : forward_vars_) {
    vars.push_back(v);
  }
  return vars;
}

Array<PrimExpr> LayoutNode::OutputShape() const {
  Array<PrimExpr> ret(OutputDim(), 1);
  arith::Analyzer analyzer;
  UpdateAnalyzer(&analyzer);
  for (size_t i = 0; i < ret.size(); i++) {
    auto ist = analyzer.int_set(forward_index_[i] + 1);
    if (arith::is_neg_inf(ist.min()) && arith::is_pos_inf(ist.max())) {
      // Analyzer couldn't form an IntervalSet (e.g. bitwise ops).
      // Fall back to ConstIntBound to derive a safe extent.
      auto cib = analyzer.const_int_bound(forward_index_[i]);
      if (cib->min_value != arith::ConstIntBound::kNegInf &&
          cib->max_value != arith::ConstIntBound::kPosInf &&
          cib->min_value >= 0) {
        // extent = max - min + 1, using 64-bit integer literal
        ret.Set(i, Integer(cib->max_value - cib->min_value + 1));
      } else {
        // Last-resort conservative fallback to avoid OOB/crash
        // Prefer to keep dimension from known input_size_ if available.
        if (i < input_size_.size()) {
          ret.Set(i, input_size_[i]);
        } else {
          ret.Set(i, Integer(1));
        }
      }
    } else {
      ret.Set(i, ist.max());
    }
  }
  return ret;
}

Array<Range> LayoutNode::MapRegionBounds(const Array<Range> &region) const {
  ICHECK_EQ(region.size(), InputDim())
      << "MapRegionBounds: region rank (" << region.size()
      << ") != layout input rank (" << InputDim() << ")";

  arith::Analyzer analyzer;
  // Bind each input variable to the sub-range [min, min + extent)
  // instead of the full extent [0, input_size) that OutputShape uses.
  for (size_t i = 0; i < InputDim(); i++) {
    PrimExpr min = region[i]->min;
    PrimExpr ext = region[i]->extent;
    analyzer.Bind(forward_vars_[i], Range(min, min + ext));
  }

  Array<Range> result;
  result.reserve(OutputDim());
  for (size_t i = 0; i < OutputDim(); i++) {
    auto ist = analyzer.int_set(forward_index_[i]);
    PrimExpr lo = ist.min();
    PrimExpr hi = ist.max();
    if (arith::is_neg_inf(lo) && arith::is_pos_inf(hi)) {
      // Analyzer couldn't form an IntervalSet (e.g. bitwise ops).
      // Fall back to ConstIntBound, mirroring OutputShape's strategy.
      auto cib = analyzer.const_int_bound(forward_index_[i]);
      if (cib->min_value != arith::ConstIntBound::kNegInf &&
          cib->max_value != arith::ConstIntBound::kPosInf &&
          cib->min_value >= 0) {
        lo = Integer(cib->min_value);
        hi = Integer(cib->max_value);
      } else {
        // Last-resort: use the full output dimension extent.
        Array<PrimExpr> out_shape = OutputShape();
        lo = Integer(0);
        hi = out_shape[i];
      }
    }
    result.push_back(Range(lo, hi + 1));
  }
  return result;
}

PrimExpr LayoutNode::GetLinearizedForwardIndex() const {
  Array<PrimExpr> output_shape = OutputShape();
  ICHECK_EQ(output_shape.size(), forward_index_.size());

  PrimExpr linearized_index = Integer(0);
  for (size_t i = 0; i < forward_index_.size(); ++i) {
    linearized_index = linearized_index * output_shape[i] + forward_index_[i];
  }
  return linearized_index;
}

PrimExpr LayoutNode::ForwardLinearized(const Array<PrimExpr> &vars) const {
  ICHECK_EQ(vars.size(), InputDim())
      << "ForwardLinearized: vars rank (" << vars.size()
      << ") != layout input rank (" << InputDim() << ")";
  Map<Var, PrimExpr> vmap;
  for (size_t i = 0; i < InputDim(); ++i) {
    vmap.Set(forward_vars_[i], vars[i]);
  }
  return SubstituteWithDataTypeLegalization(GetLinearizedForwardIndex(), vmap);
}

Array<PrimExpr> LayoutNode::Forward(const Array<PrimExpr> &vars) const {
  if (vars.empty())
    return forward_index_;
  ICHECK_GE(vars.size(), InputDim());

  // Take the last InputDim() elements for transformation
  Array<PrimExpr> transform_vars;
  for (size_t i = vars.size() - InputDim(); i < vars.size(); i++) {
    transform_vars.push_back(vars[i]);
  }

  Map<Var, PrimExpr> vmap;
  for (size_t i = 0; i < InputDim(); i++) {
    vmap.Set(forward_vars_[i], transform_vars[i]);
  }

  Array<PrimExpr> transformed = forward_index_.Map([&](const PrimExpr &e) {
    return SubstituteWithDataTypeLegalization(e, vmap);
  });
  // Concatenate with the remaining elements from vars
  Array<PrimExpr> result;
  for (size_t i = 0; i < vars.size() - InputDim(); i++) {
    result.push_back(vars[i]);
  }
  for (const auto &expr : transformed) {
    result.push_back(expr);
  }

  return result;
}

Layout LayoutNode::Repeat(int dim, int factor) const {
  if (factor < 1) {
    TVM_FFI_THROW(ValueError) << "factor must be >= 1, got " << factor;
  }
  if (factor == 1) {
    return GetRef<Layout>(this);
  }

  const int ndim = static_cast<int>(InputDim());
  if (ndim <= 0) {
    TVM_FFI_THROW(ValueError) << "Cannot repeat a 0-dim layout";
  }
  int normalized_dim = dim;
  if (normalized_dim < 0) {
    normalized_dim += ndim;
  }
  if (normalized_dim < 0 || normalized_dim >= ndim) {
    TVM_FFI_THROW(ValueError)
        << "dim out of range: dim=" << dim << ", ndim=" << ndim;
  }

  Array<PrimExpr> new_input_size = input_size_;
  PrimExpr extent_dim = input_size_[normalized_dim];
  new_input_size.Set(normalized_dim, extent_dim * Integer(factor));

  Var dim_var = forward_vars_[normalized_dim];
  Map<Var, PrimExpr> vmap;
  vmap.Set(dim_var, FloorMod(dim_var, extent_dim));

  Array<PrimExpr> new_forward_index;
  new_forward_index.reserve(OutputDim() + 1);
  new_forward_index.push_back(FloorDiv(dim_var, extent_dim));
  for (const auto &e : forward_index_) {
    new_forward_index.push_back(Substitute(e, vmap));
  }

  return Layout(new_input_size, forward_vars_, new_forward_index);
}

Layout LayoutNode::Expand(const Array<PrimExpr> &leading_shape) const {
  if (leading_shape.empty()) {
    return GetRef<Layout>(this);
  }

  for (size_t i = 0; i < leading_shape.size(); ++i) {
    if (auto imm = leading_shape[i].as<IntImm>()) {
      if ((*imm)->value <= 0) {
        TVM_FFI_THROW(ValueError)
            << "leading_shape[" << i << "] must be > 0, got " << (*imm)->value;
      }
    }
  }

  const size_t offset = leading_shape.size();

  Array<PrimExpr> new_input_size;
  new_input_size.reserve(offset + InputDim());
  for (const auto &s : leading_shape) {
    new_input_size.push_back(s);
  }
  for (const auto &s : input_size_) {
    new_input_size.push_back(s);
  }

  Array<Var> new_vars = MakeLayoutVars(new_input_size);
  Map<Var, PrimExpr> vmap;
  for (size_t i = 0; i < InputDim(); ++i) {
    vmap.Set(forward_vars_[i], new_vars[i + offset]);
  }

  Array<PrimExpr> new_forward_index;
  new_forward_index.reserve(offset + OutputDim());
  for (size_t i = 0; i < offset; ++i) {
    new_forward_index.push_back(new_vars[i]);
  }
  for (const auto &e : forward_index_) {
    new_forward_index.push_back(SubstituteWithDataTypeLegalization(e, vmap));
  }

  return Layout(new_input_size, new_vars, new_forward_index);
}

Fragment FragmentNode::Repeat(const Array<PrimExpr> &repeats,
                              bool repeat_on_thread,
                              bool lower_dim_first) const {
  ICHECK_EQ(repeats.size(), InputDim());
  Array<PrimExpr> new_input_size;
  Map<Var, PrimExpr> vmap;
  for (size_t i = 0; i < InputDim(); i++) {
    new_input_size.push_back(input_size_[i] * repeats[i]);
    vmap.Set(forward_vars_[i], FloorMod(forward_vars_[i], InputShape()[i]));
  }

  PrimExpr repeats_index = 0, repeat_stride = 1;
  if (lower_dim_first) {
    for (int i = InputDim() - 1; i >= 0; i--) {
      repeats_index +=
          repeat_stride * FloorDiv(forward_vars_[i], InputShape()[i]);
      repeat_stride *= repeats[i];
    }
  } else {
    for (size_t i = 0; i < InputDim(); i++) {
      repeats_index +=
          repeat_stride * FloorDiv(forward_vars_[i], InputShape()[i]);
      repeat_stride *= repeats[i];
    }
  }

  if (repeat_on_thread) {
    PrimExpr thread_size = ThreadExtent();
    auto new_forward_index = forward_index_.Map(
        [&](const PrimExpr &e) { return Substitute(e, vmap); });
    auto new_forward_thread =
        Substitute(forward_thread_, vmap) + thread_size * repeats_index;
    return Fragment(new_input_size, forward_vars_, new_forward_index,
                    new_forward_thread, replicate_size_, replicate_var_);
  } else {
    ICHECK(OutputDim() == 1);
    PrimExpr frag_len = OutputShape()[0];
    Array<PrimExpr> new_forward_index = {Substitute(forward_index_[0], vmap) +
                                         frag_len * repeats_index};
    PrimExpr new_forward_thread = Substitute(forward_thread_, vmap);
    return Fragment(new_input_size, forward_vars_, new_forward_index,
                    new_forward_thread, replicate_size_, replicate_var_);
  }
}

Fragment FragmentNode::Replicate(int repeats) const {
  ICHECK(repeats >= 1);
  Map<Var, PrimExpr> vmap;
  vmap.Set(replicate_var_, FloorMod(replicate_var_, ReplicateExtent()));
  PrimExpr new_forward_thread =
      Substitute(forward_thread_, vmap) +
      ThreadExtent() * FloorDiv(replicate_var_, ReplicateExtent());
  return Fragment(input_size_, forward_vars_, forward_index_,
                  new_forward_thread, ReplicateExtent() * repeats,
                  replicate_var_);
}

Fragment FragmentNode::DeReplicate() const {
  ICHECK(OutputDim() == 1);
  arith::Analyzer analyzer;
  UpdateAnalyzer(&analyzer);
  int factor = 1;
  auto rep_size = as_const_int(ReplicateExtent());
  auto idx_size = as_const_int(OutputShape()[0]);
  if (rep_size && idx_size) {
    factor = arith::ZeroAwareGCD(*rep_size, *idx_size);
  }
  if (factor == 1)
    return GetRef<Fragment>(this);

  Map<Var, PrimExpr> vmap;
  vmap.Set(replicate_var_,
           replicate_var_ * factor + FloorMod(forward_index_[0], factor));
  PrimExpr new_forward_thread = Substitute(forward_thread_, vmap);
  Array<PrimExpr> new_forward_index = {FloorDiv(forward_index_[0], factor)};
  return Fragment(input_size_, forward_vars_, new_forward_index,
                  new_forward_thread, int(*rep_size) / factor, replicate_var_)
      ->BindThreadRange(Range(0, ThreadExtent()));
}

Fragment FragmentNode::BindThreadRange(Range thread_range) const {
  auto n = make_object<FragmentNode>();
  n->input_size_ = input_size_;
  n->replicate_size_ = replicate_size_;
  n->thread_range_ = std::move(thread_range);
  n->forward_vars_ = MakeLayoutVars(n->input_size_);
  n->replicate_var_ = MakeReplicateVar();
  Map<Var, PrimExpr> input_vmap;
  for (size_t i = 0; i < InputDim(); ++i) {
    input_vmap.Set(forward_vars_[i], n->forward_vars_[i]);
  }
  n->forward_index_ = forward_index_.Map([&](const PrimExpr &e) {
    return SubstituteWithDataTypeLegalization(e, input_vmap);
  });
  Map<Var, PrimExpr> thread_vmap = input_vmap;
  thread_vmap.Set(replicate_var_, n->replicate_var_);
  n->forward_thread_ =
      SubstituteWithDataTypeLegalization(forward_thread_, thread_vmap);
  return Fragment(std::move(n));
}

std::pair<Layout, arith::IterMapLevel>
LayoutNode::InverseWithLevel(bool require_padding_guard) const {
  arith::Analyzer analyzer;
  auto collect_symbolic = [&](const Array<PrimExpr> &shape) {
    Array<PrimExpr> symbolic_dims;
    for (const auto &dim : shape) {
      if (!as_const_int(dim)) {
        symbolic_dims.push_back(dim);
      }
    }
    return symbolic_dims;
  };
  Array<PrimExpr> symbolic_dims = collect_symbolic(input_size_);
  Array<PrimExpr> output_shape = OutputShape();
  symbolic_dims.insert(symbolic_dims.end(), output_shape.begin(),
                       output_shape.end());
  symbolic_dims = collect_symbolic(symbolic_dims);
  bool is_static_shape = symbolic_dims.empty();
  auto level = (is_static_shape && !require_padding_guard)
                   ? arith::IterMapLevel::Bijective
                   : arith::IterMapLevel::NoCheck;
  if (!is_static_shape) {
    // Runtime guards keep dynamic tails safe, so we allow NoCheck here and
    // warn.
    DLOG(WARNING) << "Layout::Inverse on symbolic layout, falling back to "
                     "NoCheck; symbolic dims: "
                  << symbolic_dims;
  }
  arith::IterMapResult res =
      arith::DetectIterMap(forward_index_, GetVarMap(), 1, level, &analyzer);
  if (!res->errors.empty()) {
    std::ostringstream msg;
    msg << "Layout " << DebugOutput() << " has errors: " << res->errors;
    throw NormalizeIterException(msg.str());
  }

  auto outputs_shape = OutputShape();
  Array<Var> output_vars = MakeLayoutVars(outputs_shape);
  Array<PrimExpr> outputs;
  outputs.reserve(OutputDim());
  for (size_t i = 0; i < OutputDim(); i++) {
    outputs.push_back(output_vars[i]);
  }

  auto inv = arith::InverseAffineIterMap(res->indices, outputs);

  Array<PrimExpr> backward_index;
  for (size_t i = 0; i < InputDim(); i++) {
    if (inv.find(forward_vars_[i]) != inv.end()) {
      backward_index.push_back(inv[forward_vars_[i]]);
    } else {
      backward_index.push_back(0);
    }
  }

  if (level == arith::IterMapLevel::Bijective) {
    InverseRoundTripResult round_trip = CheckStaticInverseRoundTrip(
        input_size_, outputs_shape, forward_vars_, forward_index_, output_vars,
        backward_index);
    if (round_trip.status == InverseRoundTripStatus::kInvalid) {
      std::ostringstream msg;
      msg << "Layout " << DebugOutput()
          << " has a non-round-tripping inverse: " << round_trip.detail
          << ". Refusing to use an inferred inverse that changes coordinates.";
      throw NormalizeIterException(msg.str());
    }
  }

  return {Layout(outputs_shape, output_vars, backward_index), level};
}

Layout LayoutNode::Reshape(const Array<PrimExpr> &shape,
                           arith::Analyzer *analyzer,
                           const PrimExpr rescale_num,
                           const PrimExpr rescale_den) const {

  // Fast path: if shape is the same, return the original layout
  if (StructuralEqual()(InputShape(), shape)) {
    return GetRef<Layout>(this);
  }

  // Step 1. Prove the product relation holds under rescale:
  //   prod(InputShape) * rescale_num == prod(shape) * rescale_den
  DataType idx_dtype =
      SelectReshapeDtype(InputShape(), shape, rescale_num, rescale_den);
  PrimExpr input_shape_product = ComputeShapeProduct(InputShape(), idx_dtype);
  PrimExpr shape_product = ComputeShapeProduct(shape, idx_dtype);

  // Use provided analyzer if present, otherwise a local fallback to avoid
  // potential null dereference paths flagged by static analysis.
  arith::Analyzer fallback_analyzer;
  arith::Analyzer *az = analyzer ? analyzer : &fallback_analyzer;
  ICHECK(az->CanProveEqual(
      input_shape_product * PromoteToDtype(rescale_num, idx_dtype),
      shape_product * PromoteToDtype(rescale_den, idx_dtype)))
      << "InputShape() = " << InputShape() << " shape = " << shape
      << ", rescale_num = " << rescale_num << ", rescale_den = " << rescale_den;

  // The generic reshape below only reasons about a flat logical element
  // index, which is exact only when the element width is unchanged.
  // Reinterpreting views are handled first.
  if (auto reinterpreted =
          TryReinterpretReshape(this, shape, az, rescale_num, rescale_den);
      reinterpreted.defined()) {
    return reinterpreted;
  }

  // Step 2. Create new forward indices by reshaping
  Array<Var> new_vars = CreateReshapeVars(shape, az);
  // Step 3. Compute the flat index from new shape indices
  // flat_index = k0 * (s1 * s2 * ...) + k1 * (s2 * s3 * ...) + ... + kn
  PrimExpr flat_index = ComputeFlatIndex(shape, new_vars, idx_dtype);
  // Convert new flat index (in units of new elements) to the old flat index
  // (in units of old elements) using the rational rescale factor.
  // old_flat = floor((flat_index * rescale_den) / rescale_num)
  PrimExpr old_flat_index =
      floordiv(flat_index * PromoteToDtype(rescale_den, idx_dtype),
               PromoteToDtype(rescale_num, idx_dtype));
  Array<PrimExpr> original_indices =
      RecoverOriginalIndices(InputShape(), old_flat_index, idx_dtype);
  // Step 5. Substitute original indices into forward_index_
  Array<PrimExpr> new_forward_index = SubstituteForwardIndex(
      forward_index_, forward_vars_, original_indices, az);
  return Layout(shape, new_vars, new_forward_index);
}

Layout FragmentNode::Reshape(const Array<PrimExpr> &shape,
                             arith::Analyzer *analyzer,
                             const PrimExpr rescale_num,
                             const PrimExpr rescale_den) const {

  // Fast path: identical input shape, return self
  if (StructuralEqual()(InputShape(), shape)) {
    return GetRef<Fragment>(this);
  }

  // 1) Prove total number of elements remains the same
  DataType idx_dtype =
      SelectReshapeDtype(InputShape(), shape, rescale_num, rescale_den);
  PrimExpr input_prod = ComputeShapeProduct(InputShape(), idx_dtype);
  PrimExpr shape_prod = ComputeShapeProduct(shape, idx_dtype);

  // Use provided analyzer if present, otherwise a local fallback.
  arith::Analyzer fallback_analyzer;
  arith::Analyzer *az = analyzer ? analyzer : &fallback_analyzer;
  ICHECK(az->CanProveEqual(input_prod * PromoteToDtype(rescale_num, idx_dtype),
                           shape_prod * PromoteToDtype(rescale_den, idx_dtype)))
      << "InputShape() = " << InputShape() << " shape = " << shape
      << ", rescale_num = " << rescale_num << ", rescale_den = " << rescale_den
      << " input fragment layout is = " << DebugOutput();

  // Fragments need the same special handling as plain layouts so that
  // reinterpreting views keep a stable thread/data mapping through reshape.
  if (auto reinterpreted =
          TryReinterpretReshape(this, shape, az, rescale_num, rescale_den);
      reinterpreted.defined()) {
    return reinterpreted;
  }

  // 2) Build flat index from new-shape indices
  Array<Var> new_vars = CreateReshapeVars(shape, az);
  PrimExpr flat = ComputeFlatIndex(shape, new_vars, idx_dtype);
  // Convert to old flat index units using the rational rescale factor.
  // old_flat = floor((flat * rescale_den) / rescale_num)
  PrimExpr old_flat = floordiv(flat * PromoteToDtype(rescale_den, idx_dtype),
                               PromoteToDtype(rescale_num, idx_dtype));
  // 3) Recover original indices from flat index
  Array<PrimExpr> orig_indices =
      RecoverOriginalIndices(InputShape(), old_flat, idx_dtype);
  // 4) Substitute old placeholders with expressions of new indices
  Array<PrimExpr> new_forward_index =
      SubstituteForwardIndex(forward_index_, forward_vars_, orig_indices, az);
  PrimExpr new_forward_thread =
      SubstituteReshapedExpr(forward_thread_, forward_vars_, orig_indices, az);
  Fragment reshaped(shape, new_vars, new_forward_index, new_forward_thread,
                    ReplicateExtent(), replicate_var_);
  if (thread_range_.defined()) {
    reshaped = reshaped->BindThreadRange(thread_range_);
  }
  return reshaped;
}

Layout LayoutNode::Inverse() const {
  auto inverse_result = InverseWithLevel();
  return std::move(inverse_result.first);
}

PrimExpr infer_fragment_index(const Map<Var, Range> &input_iters,
                              const PrimExpr &forward_thread,
                              const Var &replicate_var,
                              arith::Analyzer *analyzer) {
  // we build iter_vars from input_iters, but set _rep to range [0, 1)
  // to make it not contribute to the index of the forward_idx
  Array<IterVar> iter_vars;
  for (const auto &[var, range_] : input_iters) {
    Range range = range_;
    if (var.same_as(replicate_var)) {
      range = Range(0, 1);
    }
    iter_vars.push_back(IterVar(range, var, IterVarType::kDataPar));
  }

  Array<arith::IterSplitExpr> splits =
      DivideUnusedIterators({forward_thread}, iter_vars, analyzer);
  return MakeFlattenedExpression(splits);
}

FragmentNode::FragmentNode(Array<PrimExpr> input_size, Array<Var> forward_vars,
                           Array<PrimExpr> forward_index,
                           PrimExpr forward_thread, PrimExpr replicate_size,
                           Optional<Var> replicate_var) {
  ICHECK_EQ(input_size.size(), forward_vars.size())
      << "FragmentNode: input_size (" << input_size.size()
      << ") and forward_vars (" << forward_vars.size() << ") must match";
  input_size_ = std::move(input_size);
  replicate_size_ = std::move(replicate_size);
  forward_vars_ = MakeLayoutVars(input_size_);
  replicate_var_ = MakeReplicateVar();

  Map<Var, PrimExpr> input_vmap;
  for (size_t i = 0; i < forward_vars.size(); ++i) {
    input_vmap.Set(forward_vars[i], forward_vars_[i]);
  }
  ICHECK_EQ(input_vmap.size(), forward_vars.size())
      << "FragmentNode: forward_vars must be distinct Vars, got "
      << forward_vars;

  Map<Var, PrimExpr> thread_vmap = input_vmap;
  if (replicate_var.defined()) {
    Var rep = replicate_var.value();
    ICHECK(!input_vmap.count(rep))
        << "FragmentNode: replicate_var (" << rep
        << ") must be distinct from forward_vars " << forward_vars;
    thread_vmap.Set(rep, replicate_var_);
  }

  arith::Analyzer analyzer;
  UpdateAnalyzer(&analyzer);
  forward_thread_ = analyzer.Simplify(
      SubstituteWithDataTypeLegalization(forward_thread, thread_vmap));
  if (forward_index.empty()) {
    forward_index = {infer_fragment_index(GetVarMap(), forward_thread_,
                                          replicate_var_, &analyzer)};
  } else {
    forward_index = forward_index.Map([&](const PrimExpr &e) {
      return SubstituteWithDataTypeLegalization(e, input_vmap);
    });
  }
  forward_index_ = forward_index.Map(
      [&](const PrimExpr &e) { return analyzer.Simplify(e); });
  if (replicate_var.defined()) {
    Var rep = replicate_var.value();
    for (const PrimExpr &e : forward_index_) {
      CHECK(!UsesVar(e,
                     [&](const VarNode *vn) {
                       return GetRef<Var>(vn).same_as(rep);
                     }),
            ValueError)
          << "Fragment forward_index must not depend on replication variable "
          << rep << ", got " << forward_index_;
    }
  }
}

Fragment::Fragment(Array<IterVar> forward_var, Array<PrimExpr> forward_index,
                   PrimExpr forward_thread, IterVar thread_replicate) {
  Array<PrimExpr> input_size;
  Array<Var> vars;
  input_size.reserve(forward_var.size());
  vars.reserve(forward_var.size());
  for (size_t i = 0; i < forward_var.size(); i++) {
    ICHECK(is_zero(forward_var[i]->dom->min));
    input_size.push_back(forward_var[i]->dom->extent);
    vars.push_back(forward_var[i]->var);
  }
  PrimExpr replicate_size = 1;
  Optional<Var> replicate_var;
  if (thread_replicate.defined()) {
    ICHECK(is_zero(thread_replicate->dom->min));
    replicate_size = thread_replicate->dom->extent;
    replicate_var = thread_replicate->var;
  }

  data_ = make_object<FragmentNode>(
      std::move(input_size), std::move(vars), std::move(forward_index),
      std::move(forward_thread), std::move(replicate_size),
      std::move(replicate_var));
}

Fragment::Fragment(Array<PrimExpr> input_size, Array<Var> forward_vars,
                   Array<PrimExpr> forward_index, PrimExpr forward_thread,
                   PrimExpr replicate_size, Optional<Var> replicate_var) {
  data_ = make_object<FragmentNode>(
      std::move(input_size), std::move(forward_vars), std::move(forward_index),
      std::move(forward_thread), std::move(replicate_size),
      std::move(replicate_var));
}

Fragment Fragment::FullyReplicated(Array<PrimExpr> shape,
                                   PrimExpr thread_extent) {
  Array<Var> vars = MakeLayoutVars(shape.size());
  Var rep = MakeReplicateVar();
  return Fragment(std::move(shape), std::move(vars), {}, rep, thread_extent,
                  rep)
      ->BindThreadRange(Range(0, thread_extent));
}

PartialFragmentNode::PartialFragmentNode(
    Array<PrimExpr> input_size, Array<Var> forward_vars,
    Array<PrimExpr> forward_index, PrimExpr forward_thread,
    PrimExpr replicate_size, PrimExpr combine_size, Optional<Var> replicate_var,
    Optional<Range> thread_range)
    : FragmentNode(std::move(input_size), std::move(forward_vars),
                   std::move(forward_index), std::move(forward_thread),
                   std::move(replicate_size), std::move(replicate_var)) {
  arith::Analyzer analyzer;
  combine_size_ = analyzer.Simplify(combine_size);
  // The low-bits convention only makes sense when the combine width evenly
  // tiles the replication coordinate.
  const int64_t *rep = as_const_int(replicate_size_);
  const int64_t *comb = as_const_int(combine_size_);
  if (rep != nullptr && comb != nullptr) {
    ICHECK(*comb >= 1 && *rep % *comb == 0)
        << "PartialFragment: combine width " << *comb
        << " must evenly divide the replication extent " << *rep;
  }
  // BindThreadRange copies into a plain FragmentNode and would drop the
  // partial kind, so the range is fixed at construction.
  if (thread_range.defined()) {
    thread_range_ = thread_range.value();
  }
}

PartialFragment::PartialFragment(Array<PrimExpr> input_size,
                                 Array<Var> forward_vars,
                                 Array<PrimExpr> forward_index,
                                 PrimExpr forward_thread,
                                 PrimExpr replicate_size, PrimExpr combine_size,
                                 Optional<Var> replicate_var,
                                 Optional<Range> thread_range) {
  data_ = make_object<PartialFragmentNode>(
      std::move(input_size), std::move(forward_vars), std::move(forward_index),
      std::move(forward_thread), std::move(replicate_size),
      std::move(combine_size), std::move(replicate_var),
      std::move(thread_range));
}

PartialFragment PartialFragment::FromFragment(const Fragment &fragment) {
  // Annotation semantics: every declared replica is an addend lane; copy
  // groups only ever come from loop replication, which a user-constructed
  // partial does not carry.
  const FragmentNode *node = fragment.get();
  ICHECK(node != nullptr) << "PartialFragment::FromFragment: null fragment";
  return PartialFragment::FromInduced(fragment, node->ReplicateExtent());
}

PartialFragment PartialFragment::FromInduced(const Fragment &fragment,
                                             PrimExpr combine_size) {
  const FragmentNode *node = fragment.get();
  ICHECK(node != nullptr) << "PartialFragment::FromInduced: null fragment";
  Optional<Range> thread_range;
  if (node->ThreadRange().defined()) {
    thread_range = node->ThreadRange();
  }
  return PartialFragment(node->InputShape(), node->InputVars(),
                         node->GetForwardIndex(), node->GetForwardThread(),
                         node->ReplicateExtent(), combine_size,
                         node->ReplicateVar(), thread_range);
}

PartialFragment PartialFragment::FullyReplicated(Array<PrimExpr> shape,
                                                 PrimExpr thread_extent,
                                                 Optional<Range> thread_range) {
  if (!thread_range.defined()) {
    thread_range = Range(0, thread_extent);
  }
  Array<Var> vars = MakeLayoutVars(shape.size());
  Var rep = MakeReplicateVar();
  return PartialFragment(std::move(shape), std::move(vars), {}, rep,
                         thread_extent, /*combine_size=*/thread_extent, rep,
                         thread_range);
}

Fragment PartialFragment::AsPostCollective() const {
  const PartialFragmentNode *node = get();
  ICHECK(node != nullptr) << "PartialFragment::AsPostCollective: null partial";
  Fragment ret(node->InputShape(), node->InputVars(), node->GetForwardIndex(),
               node->GetForwardThread(), node->ReplicateExtent(),
               node->ReplicateVar());
  if (node->ThreadRange().defined()) {
    ret = ret->BindThreadRange(node->ThreadRange());
  }
  return ret;
}

std::string PartialFragmentNode::DebugOutput() const {
  std::stringstream ss;
  arith::Analyzer analyzer;
  ss << "PartialFragment(" << InputShape() << " -> " << OutputShape()
     << ", replicate: " << ReplicateExtent() << " (combine " << combine_size_
     << " x copy "
     << analyzer.Simplify(FloorDiv(ReplicateExtent(), combine_size_)) << ")"
     << ", thread: " << ThreadExtent()
     << ", forward_thread: " << forward_thread_
     << ", forward_index: " << GetForwardIndex();
  if (thread_range_.defined()) {
    ss << ", thread_range: " << thread_range_;
  }
  ss << ")";
  return ss.str();
}

bool PartialFragmentNode::IsEqual(const LayoutNode *other,
                                  bool skip_index) const {
  if (other == nullptr || !other->IsInstance<PartialFragmentNode>()) {
    return false;
  }
  const auto *partial = static_cast<const PartialFragmentNode *>(other);
  // Same storage algebra with a different combine decomposition is a
  // DIFFERENT physical plan (e.g. 8 addend lanes x 16 copy groups vs the
  // FullParticipant 128): the decomposition is part of the identity.
  if (!StructuralEqual()(combine_size_, partial->combine_size_)) {
    return false;
  }
  return FragmentNode::IsEqual(partial, skip_index);
}

std::vector<std::pair<int, int>> PartialFragmentNode::CombineSteps() const {
  // Split `_rep = lo + combine_size * hi` and collect the thread-expression
  // splits sourced from `lo`: each one is a butterfly of `extent` lanes at
  // thread stride `scale` — the complete communication spec of the finalize
  // collective. Mirrors backend CollectThreadReduceSteps, which cannot be
  // used here for layering reasons.
  arith::Analyzer analyzer;
  PrimExpr rep_extent = ReplicateExtent();
  PrimExpr copy_extent = analyzer.Simplify(FloorDiv(rep_extent, combine_size_));
  Var lo("_rep_lo", replicate_var_.dtype());
  Var hi("_rep_hi", replicate_var_.dtype());
  PrimExpr thread =
      Substitute(forward_thread_, {{replicate_var_, lo + combine_size_ * hi}});
  Map<Var, Range> vmap;
  for (size_t i = 0; i < InputDim(); ++i) {
    vmap.Set(
        forward_vars_[i],
        Range::FromMinExtent(make_zero(DataType::Int(32)), InputShape()[i]));
  }
  vmap.Set(lo,
           Range::FromMinExtent(make_zero(DataType::Int(32)), combine_size_));
  vmap.Set(hi, Range::FromMinExtent(make_zero(DataType::Int(32)), copy_extent));
  arith::IterSumExpr sum = arith::NormalizeToIterSum(thread, vmap, &analyzer);
  std::vector<std::pair<int, int>> steps;
  for (const auto &split : sum->args) {
    auto mark = split->source->source.as<Var>();
    if (!mark || !mark.value().same_as(lo)) {
      continue;
    }
    const int64_t *scale = as_const_int(split->scale);
    const int64_t *extent = as_const_int(split->extent);
    ICHECK(scale != nullptr && extent != nullptr)
        << "PartialFragment::CombineSteps requires constant extents: "
        << DebugOutput();
    if (*extent == 1) {
      continue;
    }
    // (reducing_threads, scale), matching AnalyzeReducerUpdateSite's
    // convention: reducing_threads = extent * scale.
    steps.emplace_back(static_cast<int>(*extent * *scale),
                       static_cast<int>(*scale));
  }
  return steps;
}

// which means the forward_thread is rep_var -> lambda i, rep: rep
bool FragmentNode::IsCompletedReplicated() const {
  arith::Analyzer analyzer;
  return ExprDeepEqual()(analyzer.Simplify(forward_thread_), replicate_var_);
}

arith::IterMapResult
LayoutNode::DetectInjective(bool require_padding_guard) const {
  return DetectInjectiveMapping(forward_index_, GetVarMap(),
                                require_padding_guard);
}

arith::IterMapResult
FragmentNode::DetectInjective(bool require_padding_guard) const {
  // A fragment's physical identity includes its owning thread as well as its
  // per-thread indices. The replication coordinate is part of GetVarMap().
  Array<PrimExpr> indices{forward_thread_};
  indices.insert(indices.end(), forward_index_.begin(), forward_index_.end());
  return DetectInjectiveMapping(indices, GetVarMap(), require_padding_guard);
}

PrimExpr FragmentNode::ThreadExtent() const {
  Array<PrimExpr> ret(OutputDim(), 1);
  arith::Analyzer analyzer;
  UpdateAnalyzer(&analyzer);
  auto ist = analyzer.int_set(forward_thread_ + 1);
  return ist.max();
}

Array<PrimExpr> FragmentNode::GetForwardVars() const {
  Array<PrimExpr> vars;
  if (*as_const_int(ReplicateExtent()) > 1) {
    vars.push_back(replicate_var_);
  }
  for (const Var &v : forward_vars_) {
    vars.push_back(v);
  }
  return vars;
}

PrimExpr FragmentNode::ForwardThread(const Array<PrimExpr> &vars,
                                     const Optional<PrimExpr> &rep_var) const {
  Map<Var, PrimExpr> vmap;
  ICHECK_EQ(vars.size(), InputDim());
  for (size_t i = 0; i < InputDim(); i++) {
    vmap.Set(forward_vars_[i], vars[i]);
  }
  if (rep_var.defined()) {
    vmap.Set(replicate_var_, rep_var.value());
  }

  return SubstituteWithDataTypeLegalization(forward_thread_, vmap);
}

Layout FragmentNode::Inverse() const {
  auto result = InverseWithLevel();
  return std::move(result.first);
}

std::pair<Layout, arith::IterMapLevel>
FragmentNode::InverseWithLevel(bool require_padding_guard) const {
  auto input_size_copy = input_size_;
  input_size_copy.push_back(ReplicateExtent());
  Array<Var> vars_copy = forward_vars_;
  vars_copy.push_back(replicate_var_);
  auto forward_index_copy = forward_index_;
  forward_index_copy.push_back(forward_thread_);
  auto fwd = Layout(input_size_copy, vars_copy, forward_index_copy);
  return fwd->InverseWithLevel(require_padding_guard);
}

Fragment FragmentNode::CondenseReplicateVar() const {
  arith::Analyzer analyzer;
  auto input_iters = GetVarMap();
  PrimExpr new_forward_thread;
  IterVar new_thread_replicate;
  std::tie(new_forward_thread, new_thread_replicate) = CompressIterator(
      forward_thread_, ToIterVars(input_iters), replicate_var_, &analyzer);
  return Fragment(input_size_, forward_vars_, forward_index_,
                  new_forward_thread, new_thread_replicate->dom->extent,
                  new_thread_replicate->var);
}

std::pair<Fragment, PrimExpr>
CondenseReplicateVarKeepingBoundary(const Fragment &fragment,
                                    const PrimExpr &combine_size) {
  arith::Analyzer analyzer;
  const FragmentNode *node = fragment.get();
  ICHECK(node != nullptr);
  PrimExpr rep_extent = node->ReplicateExtent();
  PrimExpr copy_extent = analyzer.Simplify(FloorDiv(rep_extent, combine_size));
  Var rep_var = node->ReplicateVar();
  Var lo("_rep_lo", rep_var.dtype());
  Var hi("_rep_hi", rep_var.dtype());
  PrimExpr thread =
      Substitute(node->GetForwardThread(), {{rep_var, lo + combine_size * hi}});
  Map<Var, Range> vmap;
  for (size_t i = 0; i < node->InputDim(); ++i) {
    vmap.Set(node->InputVar(i),
             Range::FromMinExtent(make_zero(node->InputShape()[i].dtype()),
                                  node->InputShape()[i]));
  }
  vmap.Set(lo,
           Range::FromMinExtent(make_zero(DataType::Int(32)), combine_size));
  vmap.Set(hi, Range::FromMinExtent(make_zero(DataType::Int(32)), copy_extent));
  // The projection may have collapsed the two halves into a single
  // expression over `_rep` (e.g. `(lo + W*hi) // c` from a per-thread
  // serial run under loop replication). Re-simplify with the ranges bound
  // so the halves separate again; otherwise NormalizeToIterSum fuses
  // `lo + W*hi` into one iterator and CompressIterator, which attributes
  // splits per source var, cannot compress either half.
  for (const auto &[var, range] : vmap) {
    analyzer.Bind(var, range);
  }
  thread = analyzer.Simplify(thread);
  // Compress the combine half first, then the copy half; each keeps only
  // the sub-iterators that actually reach the thread expression.
  auto [expr_lo, lo_iv] =
      CompressIterator(thread, ToIterVars(vmap), lo, &analyzer);
  vmap.erase(lo);
  vmap.Set(lo_iv->var, lo_iv->dom);
  auto [expr_hi, hi_iv] =
      CompressIterator(expr_lo, ToIterVars(vmap), hi, &analyzer);
  PrimExpr w = analyzer.Simplify(lo_iv->dom->extent);
  PrimExpr c = analyzer.Simplify(hi_iv->dom->extent);
  Var new_rep = MakeReplicateVar();
  PrimExpr new_thread =
      Substitute(expr_hi, {{lo_iv->var, FloorMod(new_rep, w)},
                           {hi_iv->var, FloorDiv(new_rep, w)}});
  Fragment out(node->InputShape(), node->InputVars(), node->GetForwardIndex(),
               new_thread, analyzer.Simplify(w * c), new_rep);
  if (node->ThreadRange().defined()) {
    out = out->BindThreadRange(node->ThreadRange());
  }
  return {out, w};
}

std::string LayoutNode::DebugOutput() const {
  std::stringstream ss;
  ss << "Layout(" << InputShape() << " -> " << OutputShape()
     << ", transform: " << GetForwardVars() << " -> " << GetForwardIndex()
     << ")";
  return ss.str();
}

std::string FragmentNode::DebugOutput() const {
  std::stringstream ss;
  ss << "Fragment(" << InputShape() << " -> " << OutputShape()
     << ", replicate: " << ReplicateExtent() << ", thread: " << ThreadExtent()
     << ", forward_thread: " << forward_thread_
     << ", forward_index: " << GetForwardIndex();
  if (thread_range_.defined()) {
    ss << ", thread_range: " << thread_range_;
  }
  ss << ")";
  return ss.str();
}

bool LayoutNode::IsEqual(const LayoutNode *other, bool skip_index) const {
  bool ret = StructuralEqual()(this->InputShape(), other->InputShape());
  ret &= StructuralEqual()(this->OutputShape(), other->OutputShape());
  if (!ret) {
    return false;
  }
  if (!skip_index) {
    Array<PrimExpr> common_vars;
    for (size_t i = 0; i < this->InputDim(); i++) {
      common_vars.push_back(Var("_cmp_v" + std::to_string(i)));
    }

    auto this_forward = this->Forward(common_vars);
    auto other_forward = other->Forward(common_vars);

    if (!StructuralEqual()(this_forward, other_forward)) {
      return false;
    }
  }
  return ret;
}

bool FragmentNode::IsEqual(const LayoutNode *other, bool skip_index) const {
  if (other != nullptr && other->IsInstance<PartialFragmentNode>()) {
    return false;
  }
  return LayoutNode::IsEqual(other, skip_index);
}

bool FragmentNode::IsEqual(const FragmentNode *other, bool skip_index) const {
  // Fragment Layout Comparison can skip the index comparison
  // when the output shape is the same, as we can do
  // a[i, j] = b[j, i] in register level.

  bool ret = StructuralEqual()(this->InputShape(), other->InputShape());
  if (!ret) {
    // may be broadcast case
    return true;
  }
  if (this->thread_range_.defined() && other->thread_range_.defined()) {
    ret &= StructuralEqual()(this->thread_range_, other->thread_range_);
  }
  ret &= StructuralEqual()(this->OutputShape(), other->OutputShape());
  ret &= StructuralEqual()(this->ReplicateExtent(), other->ReplicateExtent());
  ret &= StructuralEqual()(this->ThreadExtent(), other->ThreadExtent());
  if (!ret) {
    return false;
  }
  if (!skip_index) {
    Array<PrimExpr> common_vars;
    for (size_t i = 0; i < this->InputDim(); i++) {
      common_vars.push_back(Var("_cmp_v" + std::to_string(i)));
    }
    Var common_rep("_cmp_rep");

    auto this_forward = this->Forward(common_vars);
    auto other_forward = other->Forward(common_vars);

    if (!StructuralEqual()(this_forward, other_forward)) {
      return false;
    }

    // Also compare forward_thread mapping.
    auto this_thread = this->ForwardThread(common_vars, common_rep);
    auto other_thread = other->ForwardThread(common_vars, common_rep);
    if (!StructuralEqual()(this_thread, other_thread)) {
      return false;
    }
  }
  return ret;
}

void FragmentNode::RegisterReflection() {
  namespace refl = reflection;
  refl::ObjectDef<FragmentNode>()
      .def_ro("replicate_var", &FragmentNode::replicate_var_,
              refl::AttachFieldFlag::SEqHashDef())
      .def_ro("forward_thread", &FragmentNode::forward_thread_)
      .def_ro("replicate_size", &FragmentNode::replicate_size_)
      .def_ro("thread_range", &FragmentNode::thread_range_)
      .def("_DebugOutput", &FragmentNode::DebugOutput);
}

void PartialFragmentNode::RegisterReflection() {
  namespace refl = reflection;
  // Base fields and _DebugOutput are inherited from FragmentNode's
  // reflection (DebugOutput dispatches virtually).
  refl::ObjectDef<PartialFragmentNode>().def_ro(
      "combine_size", &PartialFragmentNode::combine_size_);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef()
      .def_packed("tl.Layout",
                  [](PackedArgs args, Any *rv) {
                    *rv = Layout(args[0].cast<Array<IterVar>>(),
                                 args[1].cast<Array<PrimExpr>>());
                  })
      .def("tl.Layout_input_shape",
           [](Layout layout) { return layout->InputShape(); })
      .def("tl.Layout_output_shape",
           [](Layout layout) { return layout->OutputShape(); })
      .def("tl.Layout_inverse", [](Layout layout) { return layout->Inverse(); })
      .def("tl.Layout_reshape",
           [](Layout layout, Array<PrimExpr> shape, PrimExpr rescale_num,
              PrimExpr rescale_den) {
             return layout->Reshape(shape, nullptr, rescale_num, rescale_den);
           })
      .def("tl.Layout_index",
           [](Layout layout) { return layout->GetForwardIndex(); })
      .def("tl.Layout_linearized_index",
           [](Layout layout) { return layout->GetLinearizedForwardIndex(); })
      .def("tl.Layout_forward_vars",
           [](Layout layout) { return layout->GetForwardVars(); })
      .def("tl.Layout_repeat",
           [](Layout layout, int dim, int factor) {
             return layout->Repeat(dim, factor);
           })
      .def("tl.Layout_expand",
           [](Layout layout, Array<PrimExpr> leading_shape) {
             return layout->Expand(leading_shape);
           })
      .def("tl.Layout_is_equal",
           [](Layout layout, Layout other) {
             const LayoutNode *other_node = other.as<LayoutNode>();
             return layout->IsEqual(other_node);
           })
      .def("tl.Layout_map_region_bounds",
           [](Layout layout, Array<Range> region) {
             return layout->MapRegionBounds(region);
           })
      .def_packed("tl.Fragment",
                  [](PackedArgs args, Any *rv) {
                    *rv = Fragment(
                        /*forward_var=*/args[0].cast<Array<IterVar>>(),
                        /*forward_index=*/args[1].cast<Array<PrimExpr>>(),
                        /*forward_thread=*/args[2].cast<PrimExpr>(),
                        /*thread_replicate=*/args[3].cast<IterVar>());
                  })
      .def("tl.Fragment_is_equal",
           [](Fragment fragment, Fragment other) {
             const FragmentNode *other_node = other.as<FragmentNode>();
             return fragment->IsEqual(other_node);
           })
      .def("tl.Fragment_thread_size",
           [](Fragment fragment) { return fragment->ThreadExtent(); })
      .def("tl.Fragment_thread",
           [](Fragment fragment) { return fragment->GetForwardThread(); })
      .def("tl.Fragment_repeat",
           [](Fragment fragment, Array<PrimExpr> repeats, bool repeat_on_thread,
              bool lower_dim_first) {
             return fragment->Repeat(repeats, repeat_on_thread,
                                     lower_dim_first);
           })
      .def("tl.Fragment_replicate",
           [](Fragment fragment, int repeats) {
             return fragment->Replicate(repeats);
           })
      .def("tl.Fragment_condense_rep_var",
           [](Fragment fragment) { return fragment->CondenseReplicateVar(); })
      .def("tl.make_swizzled_layout",
           [](const Buffer &buffer, bool k_inner, bool allow_pad) {
             return MakeSwizzledLayout(buffer, k_inner, allow_pad);
           })
      .def("tl.make_volta_swizzled_layout",
           [](const Buffer &buffer, bool is_a, bool k_inner) {
             return MakeVoltaSwizzledLayout(buffer, is_a, k_inner);
           })
      .def("tl.make_wgmma_swizzled_layout",
           [](const Buffer &buffer, int continuity, bool k_inner) {
             return MakeWgmmaSwizzledLayout(buffer, continuity, k_inner);
           })
      .def("tl.make_tcgen05mma_swizzled_layout",
           [](const Buffer &buffer, int continuity, bool k_inner) {
             return MakeTcgen05MmaSwizzledLayout(buffer, continuity, k_inner);
           })
      .def("tl.make_full_bank_swizzled_layout",
           [](const Buffer &buffer) {
             return MakeFullBankSwizzleLayout(buffer);
           })
      .def("tl.make_half_bank_swizzled_layout",
           [](const Buffer &buffer) {
             return MakeHalfBankSwizzleLayout(buffer);
           })
      .def("tl.make_quarter_bank_swizzled_layout",
           [](const Buffer &buffer) {
             return MakeQuarterBankSwizzleLayout(buffer);
           })
      .def("tl.make_linear_layout",
           [](Array<PrimExpr> shape) { return MakeLinearLayout(shape); })
      .def("tl.make_gemm_fragment_8x8", []() { return MakeGemmFragment8x8(); })
      .def("tl.make_gemm_fragment_8x8_transposed",
           []() { return MakeGemmFragment8x8Transposed(); })
      .def("tl.make_fully_replicated_layout_fragment",
           [](Array<PrimExpr> shape, PrimExpr thread_extent) {
             return Fragment::FullyReplicated(shape, thread_extent);
           })
      .def_packed(
          "tl.PartialFragment",
          [](PackedArgs args, Any *rv) {
            // Same argument shape as tl.Fragment plus a trailing
            // combine width; the IterVar-form Fragment ctor does the
            // placeholder substitution, then the result is
            // reinterpreted as per-thread partials. `combine` is the
            // number of addend lanes in the low bits of the
            // replication coordinate; when absent, every declared
            // replica is an addend lane.
            Fragment fragment(
                /*forward_var=*/args[0].cast<Array<IterVar>>(),
                /*forward_index=*/args[1].cast<Array<PrimExpr>>(),
                /*forward_thread=*/args[2].cast<PrimExpr>(),
                /*thread_replicate=*/args[3].cast<IterVar>());
            if (args.size() <= 4) {
              *rv = PartialFragment::FromFragment(fragment);
              return;
            }
            int64_t combine = args[4].cast<int64_t>();
            const int64_t *rep = as_const_int(fragment->ReplicateExtent());
            if (combine < 1 || (rep != nullptr && *rep % combine != 0)) {
              TVM_FFI_THROW(ValueError)
                  << "PartialFragment: combine (" << combine
                  << ") must be >= 1 and evenly divide replicate ("
                  << fragment->ReplicateExtent() << ")";
            }
            *rv = PartialFragment::FromInduced(
                fragment, IntImm(DataType::Int(32), combine));
          })
      .def("tl.PartialFragment_from_fragment",
           [](Fragment fragment) {
             return PartialFragment::FromFragment(fragment);
           })
      .def("tl.PartialFragment_as_post_collective",
           [](PartialFragment partial) { return partial.AsPostCollective(); })
      .def("tl.PartialFragment_combine_steps",
           [](PartialFragment partial) {
             Array<Array<IntImm>> result;
             for (const auto &[reducing_threads, scale] :
                  partial->CombineSteps()) {
               result.push_back({IntImm(DataType::Int(32), reducing_threads),
                                 IntImm(DataType::Int(32), scale)});
             }
             return result;
           })
      .def("tl.make_fully_replicated_partial_fragment",
           [](Array<PrimExpr> shape, PrimExpr thread_extent) {
             return PartialFragment::FullyReplicated(shape, thread_extent);
           });
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  LayoutNode::RegisterReflection();
  FragmentNode::RegisterReflection();
  PartialFragmentNode::RegisterReflection();
}

} // namespace tl
} // namespace tvm
