/*!
 * \file layout/layout.cc
 *
 */

#include "layout.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/stmt_functor.h>

#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "support/printer_utils.h"
#include "utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

PrimExpr MakeInt(int64_t value) {
  auto ty = (value > std::numeric_limits<int32_t>::max() ||
             value < std::numeric_limits<int32_t>::min())
                ? PrimType::Int(64)
                : PrimType::Int(32);
  return IntImm(ty, value);
}

bool UsesVar(const PrimExpr &expr, const Var &target) {
  bool found = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      expr, [&](const VarObj *var) -> ffi::Expected<ffi::WalkResult> {
        if (var == target.get()) {
          found = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Skip();
      });
  return found;
}

Array<PrimVar> CreateReshapeVars(const Array<PrimExpr> &shape,
                                 AnalyzerContext *analyzer) {
  Array<PrimVar> vars;
  vars.reserve(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    auto var = PrimVar(std::string("n_") + std::to_string(i), shape[i].ty());
    analyzer->Bind(var, Range(0, shape[i]));
    vars.push_back(var);
  }
  return vars;
}

PrimExpr ComputeFlatIndex(const Array<PrimExpr> &shape,
                          const Array<PrimVar> &vars) {
  PrimExpr flat_index = IntImm::Int32(0);
  for (size_t i = 0; i < shape.size(); ++i) {
    PrimExpr stride = IntImm::Int32(1);
    for (size_t j = i + 1; j < shape.size(); ++j) {
      stride = stride * shape[j];
    }
    flat_index = flat_index + vars[i] * stride;
  }
  return flat_index;
}

Array<PrimExpr> RecoverOriginalIndices(const Array<PrimExpr> &shape,
                                       const PrimExpr &flat_index) {
  Array<PrimExpr> original_indices;
  PrimExpr remaining = flat_index;
  for (size_t i = 0; i < shape.size(); ++i) {
    PrimExpr stride = IntImm::Int32(1);
    for (size_t j = i + 1; j < shape.size(); ++j) {
      stride = stride * shape[j];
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
      expr, [&](const Var &var) -> Optional<PrimExpr> {
        if (auto val = vmap.Get(var)) {
          return val.value();
        }
        return std::nullopt;
      });
}

PrimExpr SubstituteExpr(const PrimExpr &expr, const Map<Var, PrimExpr> &vmap) {
  return SubstituteWithDataTypeLegalization(expr, vmap);
}

Array<PrimExpr> SubstituteExprs(const Array<PrimExpr> &exprs,
                                const Map<Var, PrimExpr> &vmap) {
  if (vmap.empty()) {
    return exprs;
  }
  return exprs.Map([&](const PrimExpr &e) {
    return SubstituteWithDataTypeLegalization(e, vmap);
  });
}

Array<PrimExpr> SubstituteForwardIndex(const Array<PrimExpr> &forward_index,
                                       const Array<PrimVar> &src_vars,
                                       const Array<PrimExpr> &original_indices,
                                       AnalyzerContext *analyzer) {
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
                                const Array<PrimVar> &src_vars,
                                const Array<PrimExpr> &original_indices,
                                AnalyzerContext *analyzer) {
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
                             AnalyzerContext *analyzer,
                             const PrimExpr &old_elem_bits_expr,
                             const PrimExpr &new_elem_bits_expr) {
  auto old_elem_bits = AsConstInt(old_elem_bits_expr);
  auto new_elem_bits = AsConstInt(new_elem_bits_expr);
  if (!old_elem_bits || !new_elem_bits || *old_elem_bits == *new_elem_bits) {
    return Layout();
  }
  ICHECK_GT(*old_elem_bits, 0);
  ICHECK_GT(*new_elem_bits, 0);

  const Array<PrimExpr> &input_shape = layout_node->InputShape();
  const Array<PrimVar> &src_vars = layout_node->InputVars();
  Array<PrimVar> new_vars = CreateReshapeVars(shape, analyzer);
  PrimExpr flat_index = ComputeFlatIndex(shape, new_vars);

  if (*old_elem_bits > *new_elem_bits) {
    ICHECK_EQ(*old_elem_bits % *new_elem_bits, 0)
        << "cannot reinterpret " << *old_elem_bits << "-bit elements as "
        << *new_elem_bits << "-bit elements";
    int64_t pack_factor = *old_elem_bits / *new_elem_bits;
    PrimExpr pack_expr = MakeInt(pack_factor);
    PrimExpr old_flat_index = floordiv(flat_index, pack_expr);
    PrimExpr lane_in_pack = floormod(flat_index, pack_expr);

    Array<PrimExpr> original_indices =
        RecoverOriginalIndices(input_shape, old_flat_index);
    Array<PrimExpr> new_forward_index = SubstituteForwardIndex(
        layout_node->GetForwardIndex(), src_vars, original_indices, analyzer);
    ICHECK(!new_forward_index.empty());
    PrimExpr last = new_forward_index.back();
    new_forward_index.Set(new_forward_index.size() - 1,
                          analyzer->Simplify(last * pack_expr + lane_in_pack));
    return Layout(shape, new_vars, new_forward_index);
  } else { // *old_elem_bits < *new_elem_bits
    ICHECK_EQ(*new_elem_bits % *old_elem_bits, 0)
        << "cannot reinterpret " << *old_elem_bits << "-bit elements as "
        << *new_elem_bits << "-bit elements";
    int64_t pack_factor = *new_elem_bits / *old_elem_bits;
    PrimExpr pack_expr = MakeInt(pack_factor);

    PrimVar lane("_lane", flat_index.ty());
    analyzer->Bind(lane, Range(0, pack_expr));
    Array<PrimExpr> base = SubstituteForwardIndex(
        layout_node->GetForwardIndex(), src_vars,
        RecoverOriginalIndices(input_shape, flat_index * pack_expr), analyzer);
    Array<PrimExpr> probe = SubstituteForwardIndex(
        layout_node->GetForwardIndex(), src_vars,
        RecoverOriginalIndices(input_shape, flat_index * pack_expr + lane),
        analyzer);
    ICHECK(!base.empty());
    PrimExpr slot = floordiv(base.back(), pack_expr);
    bool compatible =
        analyzer->CanProveEqual(probe.back(), slot * pack_expr + lane);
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
                               AnalyzerContext *analyzer,
                               const PrimExpr &old_elem_bits_expr,
                               const PrimExpr &new_elem_bits_expr) {
  auto old_elem_bits = AsConstInt(old_elem_bits_expr);
  auto new_elem_bits = AsConstInt(new_elem_bits_expr);
  if (!old_elem_bits || !new_elem_bits || *old_elem_bits == *new_elem_bits) {
    return Fragment();
  }
  ICHECK_GT(*old_elem_bits, 0);
  ICHECK_GT(*new_elem_bits, 0);

  const Array<PrimExpr> &input_shape = fragment_node->InputShape();
  const Array<PrimVar> &src_vars = fragment_node->InputVars();
  Array<PrimVar> new_vars = CreateReshapeVars(shape, analyzer);
  PrimExpr flat_index = ComputeFlatIndex(shape, new_vars);

  auto make_fragment = [&](Array<PrimExpr> forward_index,
                           PrimExpr forward_thread) {
    Fragment reshaped(shape, new_vars, forward_index, forward_thread,
                      fragment_node->ReplicateExtent(),
                      fragment_node->ReplicateVar());
    if (fragment_node->ThreadRange().has_value()) {
      reshaped = reshaped->BindThreadRange(fragment_node->ThreadRange());
    }
    return reshaped;
  };

  if (*old_elem_bits > *new_elem_bits) {
    ICHECK_EQ(*old_elem_bits % *new_elem_bits, 0)
        << "cannot reinterpret " << *old_elem_bits << "-bit elements as "
        << *new_elem_bits << "-bit elements";
    int64_t pack_factor = *old_elem_bits / *new_elem_bits;
    PrimExpr pack_expr = MakeInt(pack_factor);
    PrimExpr old_flat_index = floordiv(flat_index, pack_expr);
    PrimExpr lane_in_pack = floormod(flat_index, pack_expr);

    Array<PrimExpr> original_indices =
        RecoverOriginalIndices(input_shape, old_flat_index);
    Array<PrimExpr> new_forward_index = SubstituteForwardIndex(
        fragment_node->GetForwardIndex(), src_vars, original_indices, analyzer);
    ICHECK(!new_forward_index.empty());
    PrimExpr last = new_forward_index.back();
    new_forward_index.Set(new_forward_index.size() - 1,
                          analyzer->Simplify(last * pack_expr + lane_in_pack));
    PrimExpr new_forward_thread =
        SubstituteReshapedExpr(fragment_node->GetForwardThread(), src_vars,
                               original_indices, analyzer);
    return make_fragment(new_forward_index, new_forward_thread);
  } else { // *old_elem_bits < *new_elem_bits
    ICHECK_EQ(*new_elem_bits % *old_elem_bits, 0)
        << "cannot reinterpret " << *old_elem_bits << "-bit elements as "
        << *new_elem_bits << "-bit elements";
    int64_t pack_factor = *new_elem_bits / *old_elem_bits;
    PrimExpr pack_expr = MakeInt(pack_factor);
    Array<PrimExpr> original_indices =
        RecoverOriginalIndices(input_shape, flat_index * pack_expr);

    PrimVar lane("_lane", flat_index.ty());
    analyzer->Bind(lane, Range(0, pack_expr));
    Array<PrimExpr> probe_indices =
        RecoverOriginalIndices(input_shape, flat_index * pack_expr + lane);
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
    PrimExpr slot = floordiv(base.back(), pack_expr);
    bool compatible =
        analyzer->CanProveEqual(probe.back(), slot * pack_expr + lane) &&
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
PrimVar MakeLayoutVar(size_t index) {
  std::string name = index < 16
                         ? std::string{'_', static_cast<char>('i' + index)}
                         : "_i" + std::to_string(index);
  return PrimVar(name, PrimType::Int(32));
}
} // namespace detail

Array<PrimVar> MakeLayoutVars(size_t ndim) {
  Array<PrimVar> vars;
  vars.reserve(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    vars.push_back(detail::MakeLayoutVar(i));
  }
  return vars;
}

PrimVar MakeReplicateVar() { return PrimVar("_rep", PrimType::Int(32)); }

Map<PrimVar, Range> LayoutNode::GetVarMap() const {
  Map<PrimVar, Range> map;
  for (size_t i = 0; i < InputDim(); i++) {
    map.Set(forward_vars_[i], Range(0, input_size_[i]));
  }
  return map;
}

Map<PrimVar, Range> FragmentNode::GetVarMap() const {
  auto map = LayoutNode::GetVarMap();
  map.Set(replicate_var_, Range(0, ReplicateExtent()));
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
                       const Map<PrimVar, Range> &input_iters) {
  AnalyzerContext analyzer;
  std::vector<PrimVar> vars;
  std::vector<int64_t> mins;
  std::vector<int64_t> extents;
  int64_t domain_size = 1;

  for (const auto &[var, range] : input_iters) {
    PrimExpr simplified_min = analyzer.Simplify(range->begin);
    PrimExpr simplified_extent = analyzer.Simplify(range->extent);
    auto min = AsConstInt(simplified_min);
    auto extent = AsConstInt(simplified_extent);
    if (!min || !extent) {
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
      substitution.Set(vars[i], IntImm(vars[i].ty(), input[i]));
    }

    Coordinate output;
    output.reserve(forward_indices.size());
    for (const PrimExpr &index : forward_indices) {
      PrimExpr value = analyzer.Simplify(SubstituteExpr(index, substitution));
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
  AnalyzerContext analyzer;
  *domain_size = 1;
  extents->clear();
  extents->reserve(shape.size());
  for (const PrimExpr &dim : shape) {
    auto extent = AsConstInt(analyzer.Simplify(dim));
    if (!extent || *extent < 0) {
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
EvaluateStaticMap(const Array<PrimExpr> &indices, const Array<PrimVar> &vars,
                  const std::vector<int64_t> &input) {
  ICHECK_EQ(vars.size(), input.size());
  Map<Var, PrimExpr> substitution;
  for (size_t i = 0; i < input.size(); ++i) {
    PrimVar placeholder = vars[i];
    substitution.Set(placeholder, IntImm(placeholder.ty(), input[i]));
  }

  AnalyzerContext analyzer;
  std::vector<int64_t> output;
  output.reserve(indices.size());
  for (const PrimExpr &index : indices) {
    PrimExpr value = analyzer.Simplify(SubstituteExpr(index, substitution));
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
                              const Array<PrimVar> &forward_vars,
                              const Array<PrimExpr> &forward_indices,
                              const Array<PrimVar> &backward_vars,
                              const Array<PrimExpr> &backward_indices) {
  AnalyzerContext analyzer;

  Array<PrimVar> logical_vars;
  Map<Var, PrimExpr> logical_substitution;
  for (size_t i = 0; i < input_shape.size(); ++i) {
    PrimVar var("__layout_logical_" + std::to_string(i), forward_vars[i].ty());
    analyzer.Bind(var, Range(0, input_shape[i]));
    logical_vars.push_back(var);
    logical_substitution.Set(forward_vars[i], var);
  }
  Array<PrimExpr> physical_from_logical =
      SubstituteExprs(forward_indices, logical_substitution);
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

  Array<PrimVar> physical_vars;
  Map<Var, PrimExpr> physical_substitution;
  for (size_t i = 0; i < output_shape.size(); ++i) {
    PrimVar var("__layout_physical_" + std::to_string(i),
                backward_vars[i].ty());
    analyzer.Bind(var, Range(0, output_shape[i]));
    physical_vars.push_back(var);
    physical_substitution.Set(backward_vars[i], var);
  }
  Array<PrimExpr> logical_from_physical =
      SubstituteExprs(backward_indices, physical_substitution);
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
    const Array<PrimVar> &forward_vars, const Array<PrimExpr> &forward_indices,
    const Array<PrimVar> &backward_vars,
    const Array<PrimExpr> &backward_indices) {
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
                       const Map<PrimVar, Range> &input_iters) {
  AnalyzerContext analyzer;
  Map<Var, PrimExpr> other_substitution;
  PrimExpr same_input = IntImm::Bool(true);
  for (const auto &[var, range] : input_iters) {
    PrimVar other(std::string(var->name) + "<OTHER>", var.ty());
    analyzer.Bind(var, range);
    analyzer.Bind(other, range);
    other_substitution.Set(var, other);
    same_input = prim::And(same_input, prim::EQ(var, other));
  }

  PrimExpr same_output = IntImm::Bool(true);
  for (const PrimExpr &index : forward_indices) {
    same_output =
        prim::And(same_output,
                  prim::EQ(index, SubstituteExpr(index, other_substitution)));
  }
  auto guard = analyzer.WithConstraint(same_output);
  return analyzer.CanProve(same_input);
}

// A left inverse proves injectivity even when symbolic padding prevents a
// bijective IterMap. NoCheck only constructs the candidate: every logical
// coordinate must still be recovered on the original input domain.
bool CanProveLeftInverse(const Array<PrimExpr> &forward_indices,
                         const Map<PrimVar, Range> &input_iters) {
  AnalyzerContext analyzer;
  PrimExpr nonempty = IntImm::Bool(true);
  for (const auto &[var, range] : input_iters) {
    analyzer.Bind(var, range);
    nonempty = prim::And(nonempty, range->extent > 0);
  }
  // Empty input domains are trivially injective. For a nonempty domain all
  // extents are positive, including symbolic strides in a flattened index.
  auto guard = analyzer.WithConstraint(nonempty);
  auto iter_map =
      sym::DetectIterMap(forward_indices, input_iters, 1,
                         sym::IterMapLevel::NoCheck, analyzer.RawAnalyzer());
  if (!iter_map->errors.empty()) {
    return false;
  }
  Map<Var, PrimExpr> inverse;
  try {
    inverse = sym::InverseAffineIterMap(iter_map->indices, forward_indices);
  } catch (const Error &) {
    // NoCheck can produce overlapping iter sums that the inverse builder
    // cannot invert. Such a candidate supplies no proof of injectivity.
    return false;
  }
  for (const auto &[var, range] : input_iters) {
    auto it = inverse.find(var);
    PrimExpr recovered = it == inverse.end() ? range->begin : (*it).second;
    if (!analyzer.CanProveEqual(recovered, var)) {
      return false;
    }
  }
  return true;
}

sym::IterMapResult MakeInjectivityError(const std::string &message) {
  sym::IterMapResult result;
  result->errors.push_back(message);
  return result;
}

sym::IterMapResult
DetectInjectiveMapping(const Array<PrimExpr> &forward_indices,
                       const Map<PrimVar, Range> &input_iters,
                       bool require_padding_guard) {
  if (!require_padding_guard) {
    AnalyzerContext analyzer;
    sym::IterMapResult iter_map = sym::DetectIterMap(
        forward_indices, input_iters, 1, sym::IterMapLevel::Bijective,
        analyzer.RawAnalyzer());
    if (iter_map->errors.empty()) {
      return iter_map;
    }
  }

  ExactInjectivityResult exact =
      CheckStaticInjectivity(forward_indices, input_iters);
  if (exact.status == ExactInjectivityStatus::kInjective) {
    return sym::IterMapResult();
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
    return sym::IterMapResult();
  }
  return MakeInjectivityError("injectivity could not be proven: " +
                              exact.detail);
}

} // namespace

LayoutNode::LayoutNode(Array<PrimExpr> input_size, Array<PrimVar> forward_vars,
                       Array<PrimExpr> forward_index) {
  ICHECK_EQ(input_size.size(), forward_vars.size())
      << "LayoutNode: input_size (" << input_size.size()
      << ") and forward_vars (" << forward_vars.size() << ") must match";
  input_size_ = std::move(input_size);
  forward_vars_ = MakeLayoutVars(input_size_.size());
  Map<Var, PrimExpr> vmap;
  for (size_t i = 0; i < forward_vars.size(); ++i) {
    vmap.Set(forward_vars[i], forward_vars_[i]);
  }
  ICHECK_EQ(vmap.size(), forward_vars.size())
      << "LayoutNode: forward_vars must be distinct Vars, got " << forward_vars;
  AnalyzerContext analyzer;
  UpdateAnalyzer(&analyzer);
  forward_index_ = forward_index.Map([&](const PrimExpr &e) {
    return analyzer.Simplify(SubstituteWithDataTypeLegalization(e, vmap));
  });
}

Layout::Layout(Array<PrimExpr> input_size, Array<PrimVar> forward_vars,
               Array<PrimExpr> forward_index) {
  data_ = make_object<LayoutNode>(
      std::move(input_size), std::move(forward_vars), std::move(forward_index));
}

void LayoutNode::RegisterReflection() {
  namespace refl = reflection;
  refl::ObjectDef<LayoutNode>()
      .def_ro("input_size", &LayoutNode::input_size_)
      .def_ro("forward_vars", &LayoutNode::forward_vars_,
              refl::AttachFieldFlag::SEqHashDefSimple())
      .def_ro("forward_index", &LayoutNode::forward_index_)
      .def("_DebugOutput", &LayoutNode::DebugOutput);
}

void LayoutNode::UpdateAnalyzer(AnalyzerContext *analyzer) const {
  for (const auto &[var, dom] : GetVarMap()) {
    analyzer->Bind(var, dom);
  }
}

Array<PrimVar> LayoutNode::GetForwardVars() const { return forward_vars_; }

Array<PrimExpr> LayoutNode::OutputShape() const {
  Array<PrimExpr> ret(OutputDim(), 1);
  AnalyzerContext analyzer;
  UpdateAnalyzer(&analyzer);
  Map<Var, sym::IntSet> dom_map;
  for (const auto &[var, dom] : GetVarMap()) {
    dom_map.Set(var, sym::IntSet::FromRange(dom));
  }
  for (size_t i = 0; i < ret.size(); i++) {
    auto ist = analyzer.IntSet(forward_index_[i] + 1, dom_map);
    if (prim::is_neg_inf(ist.min()) && prim::is_pos_inf(ist.max())) {
      // Analyzer couldn't form an IntervalSet (e.g. bitwise ops).
      // Fall back to ConstIntBound to derive a safe extent.
      auto cib = analyzer.ConstIntBound(forward_index_[i]);
      if (cib->min_value != sym::ConstIntBound::kNegInf &&
          cib->max_value != sym::ConstIntBound::kPosInf &&
          cib->min_value >= 0) {
        // extent = max - min + 1
        ret.Set(i, MakeInt(cib->max_value - cib->min_value + 1));
      } else {
        // Last-resort conservative fallback to avoid OOB/crash
        // Prefer to keep dimension from known input_size_ if available.
        if (i < input_size_.size()) {
          ret.Set(i, input_size_[i]);
        } else {
          ret.Set(i, IntImm::Int32(1));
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

  AnalyzerContext analyzer;
  Map<Var, sym::IntSet> dom_map;
  // Bind each input variable to the sub-range [begin, begin + extent)
  // instead of the full extent [0, input_size) that OutputShape uses.
  for (size_t i = 0; i < InputDim(); i++) {
    PrimExpr begin = region[i]->begin;
    PrimExpr ext = region[i]->extent;
    Range dom(begin, begin + ext);
    analyzer.Bind(forward_vars_[i], dom);
    dom_map.Set(forward_vars_[i], sym::IntSet::FromRange(dom));
  }

  Array<Range> result;
  result.reserve(OutputDim());
  for (size_t i = 0; i < OutputDim(); i++) {
    auto ist = analyzer.IntSet(forward_index_[i], dom_map);
    PrimExpr lo = ist.min();
    PrimExpr hi = ist.max();
    if (prim::is_neg_inf(lo) && prim::is_pos_inf(hi)) {
      // Analyzer couldn't form an IntervalSet (e.g. bitwise ops).
      // Fall back to ConstIntBound, mirroring OutputShape's strategy.
      auto cib = analyzer.ConstIntBound(forward_index_[i]);
      if (cib->min_value != sym::ConstIntBound::kNegInf &&
          cib->max_value != sym::ConstIntBound::kPosInf &&
          cib->min_value >= 0) {
        lo = MakeInt(cib->min_value);
        hi = MakeInt(cib->max_value);
      } else {
        // Last-resort: use the full output dimension extent.
        Array<PrimExpr> out_shape = OutputShape();
        lo = IntImm::Int32(0);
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

  PrimExpr linearized_index = IntImm::Int32(0);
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
  new_input_size.Set(normalized_dim,
                     extent_dim * MakeConst(extent_dim.ty(), factor));

  PrimVar dim_var = forward_vars_[normalized_dim];
  Map<Var, PrimExpr> vmap;
  vmap.Set(dim_var, prim::FloorMod(dim_var, extent_dim));

  Array<PrimExpr> new_forward_index;
  new_forward_index.reserve(OutputDim() + 1);
  new_forward_index.push_back(prim::FloorDiv(dim_var, extent_dim));
  for (const auto &e : forward_index_) {
    new_forward_index.push_back(SubstituteExpr(e, vmap));
  }

  return Layout(new_input_size, forward_vars_, new_forward_index);
}

Layout LayoutNode::Expand(const Array<PrimExpr> &leading_shape) const {
  if (leading_shape.empty()) {
    return GetRef<Layout>(this);
  }

  for (size_t i = 0; i < leading_shape.size(); ++i) {
    if (auto imm = AsConstInt(leading_shape[i])) {
      if (*imm <= 0) {
        TVM_FFI_THROW(ValueError)
            << "leading_shape[" << i << "] must be > 0, got " << *imm;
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

  Array<PrimVar> new_vars = MakeLayoutVars(offset + InputDim());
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
    new_forward_index.push_back(SubstituteExpr(e, vmap));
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
    vmap.Set(forward_vars_[i],
             prim::FloorMod(forward_vars_[i], InputShape()[i]));
  }

  PrimExpr repeats_index = 0, repeat_stride = 1;
  if (lower_dim_first) {
    for (int i = static_cast<int>(InputDim()) - 1; i >= 0; i--) {
      repeats_index +=
          repeat_stride * prim::FloorDiv(forward_vars_[i], InputShape()[i]);
      repeat_stride *= repeats[i];
    }
  } else {
    for (size_t i = 0; i < InputDim(); i++) {
      repeats_index +=
          repeat_stride * prim::FloorDiv(forward_vars_[i], InputShape()[i]);
      repeat_stride *= repeats[i];
    }
  }

  if (repeat_on_thread) {
    PrimExpr thread_size = ThreadExtent();
    auto new_forward_index = forward_index_.Map(
        [&](const PrimExpr &e) { return SubstituteExpr(e, vmap); });
    auto new_forward_thread =
        SubstituteExpr(forward_thread_, vmap) + thread_size * repeats_index;
    return Fragment(new_input_size, forward_vars_, new_forward_index,
                    new_forward_thread, replicate_size_, replicate_var_);
  } else {
    ICHECK(OutputDim() == 1);
    PrimExpr frag_len = OutputShape()[0];
    Array<PrimExpr> new_forward_index = {
        SubstituteExpr(forward_index_[0], vmap) + frag_len * repeats_index};
    PrimExpr new_forward_thread = SubstituteExpr(forward_thread_, vmap);
    return Fragment(new_input_size, forward_vars_, new_forward_index,
                    new_forward_thread, replicate_size_, replicate_var_);
  }
}

Fragment FragmentNode::Replicate(int repeats) const {
  ICHECK(repeats >= 1);
  Map<Var, PrimExpr> vmap;
  vmap.Set(replicate_var_, prim::FloorMod(replicate_var_, ReplicateExtent()));
  PrimExpr new_forward_thread =
      SubstituteExpr(forward_thread_, vmap) +
      ThreadExtent() * prim::FloorDiv(replicate_var_, ReplicateExtent());
  return Fragment(input_size_, forward_vars_, forward_index_,
                  new_forward_thread, ReplicateExtent() * repeats,
                  replicate_var_);
}

Fragment FragmentNode::DeReplicate() const {
  ICHECK(OutputDim() == 1);
  AnalyzerContext analyzer;
  UpdateAnalyzer(&analyzer);
  int factor = 1;
  auto rep_size = AsConstInt(ReplicateExtent());
  auto idx_size = AsConstInt(OutputShape()[0]);
  if (rep_size && idx_size) {
    factor = static_cast<int>(std::gcd(*rep_size, *idx_size));
  }
  if (factor == 1)
    return GetRef<Fragment>(this);

  Map<Var, PrimExpr> vmap;
  vmap.Set(replicate_var_,
           replicate_var_ * factor + prim::FloorMod(forward_index_[0], factor));
  PrimExpr new_forward_thread = SubstituteExpr(forward_thread_, vmap);
  Array<PrimExpr> new_forward_index = {
      prim::FloorDiv(forward_index_[0], factor)};
  return Fragment(input_size_, forward_vars_, new_forward_index,
                  new_forward_thread, static_cast<int>(*rep_size) / factor,
                  replicate_var_)
      ->BindThreadRange(Range(0, ThreadExtent()));
}

Fragment FragmentNode::BindThreadRange(Optional<Range> thread_range) const {
  auto n = make_object<FragmentNode>(ffi::UnsafeInit{});
  n->input_size_ = input_size_;
  n->replicate_size_ = replicate_size_;
  n->thread_range_ = std::move(thread_range);
  n->forward_vars_ = MakeLayoutVars(InputDim());
  n->replicate_var_ = MakeReplicateVar();
  Map<Var, PrimExpr> input_vmap;
  for (size_t i = 0; i < InputDim(); ++i) {
    input_vmap.Set(forward_vars_[i], n->forward_vars_[i]);
  }
  n->forward_index_ = forward_index_.Map(
      [&](const PrimExpr &e) { return SubstituteExpr(e, input_vmap); });
  Map<Var, PrimExpr> thread_vmap = input_vmap;
  thread_vmap.Set(replicate_var_, n->replicate_var_);
  n->forward_thread_ = SubstituteExpr(forward_thread_, thread_vmap);
  return Fragment(std::move(n));
}

std::pair<Layout, sym::IterMapLevel>
LayoutNode::InverseWithLevel(bool require_padding_guard) const {
  AnalyzerContext analyzer;
  auto collect_symbolic = [&](const Array<PrimExpr> &shape) {
    Array<PrimExpr> symbolic_dims;
    for (const auto &dim : shape) {
      if (!AsConstInt(dim)) {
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
                   ? sym::IterMapLevel::Bijective
                   : sym::IterMapLevel::NoCheck;
  if (!is_static_shape) {
    // Runtime guards keep dynamic tails safe, so we allow NoCheck here and
    // warn.
    DLOG(WARNING) << "Layout::Inverse on symbolic layout, falling back to "
                     "NoCheck; symbolic dims: "
                  << symbolic_dims;
  }
  sym::IterMapResult res = sym::DetectIterMap(forward_index_, GetVarMap(), 1,
                                              level, analyzer.RawAnalyzer());
  if (!res->errors.empty()) {
    std::ostringstream msg;
    msg << "Layout " << DebugOutput() << " has errors: " << res->errors;
    throw NormalizeIterException(msg.str());
  }

  auto outputs_shape = OutputShape();
  Array<PrimVar> output_vars = MakeLayoutVars(OutputDim());
  Array<PrimExpr> outputs;
  outputs.reserve(OutputDim());
  for (size_t i = 0; i < OutputDim(); i++) {
    outputs.push_back(output_vars[i]);
  }

  auto inv = sym::InverseAffineIterMap(res->indices, outputs);

  Array<PrimExpr> backward_index;
  for (size_t i = 0; i < InputDim(); i++) {
    if (inv.find(forward_vars_[i]) != inv.end()) {
      backward_index.push_back(inv[forward_vars_[i]]);
    } else {
      backward_index.push_back(0);
    }
  }

  if (level == sym::IterMapLevel::Bijective) {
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
                           AnalyzerContext *analyzer,
                           const PrimExpr rescale_num,
                           const PrimExpr rescale_den) const {

  // Fast path: if shape is the same, return the original layout
  if (StructuralEqual()(InputShape(), shape)) {
    return GetRef<Layout>(this);
  }

  // Step 1. Prove the product relation holds under rescale:
  //   prod(InputShape) * rescale_num == prod(shape) * rescale_den
  PrimExpr input_shape_product = IntImm::Int32(1);
  for (const auto &dim : InputShape()) {
    input_shape_product *= dim;
  }
  PrimExpr shape_product = IntImm::Int32(1);
  for (const auto &dim : shape) {
    shape_product *= dim;
  }

  // Use provided analyzer if present, otherwise a local fallback to avoid
  // potential null dereference paths flagged by static analysis.
  AnalyzerContext fallback_analyzer;
  AnalyzerContext *az = analyzer ? analyzer : &fallback_analyzer;
  ICHECK(az->CanProveEqual(input_shape_product * rescale_num,
                           shape_product * rescale_den))
      << "InputShape() = " << InputShape() << " shape = " << shape
      << ", rescale_num = " << rescale_num << ", rescale_den = " << rescale_den;

  auto scope = az->WithScope();

  // The generic reshape below only reasons about a flat logical element
  // index, which is exact only when the element width is unchanged.
  // Reinterpreting views are handled first.
  if (auto reinterpreted =
          TryReinterpretReshape(this, shape, az, rescale_num, rescale_den);
      reinterpreted.defined()) {
    return reinterpreted;
  }

  // Step 2. Create new forward indices by reshaping
  Array<PrimVar> new_vars = CreateReshapeVars(shape, az);
  // Step 3. Compute the flat index from new shape indices
  // flat_index = k0 * (s1 * s2 * ...) + k1 * (s2 * s3 * ...) + ... + kn
  PrimExpr flat_index = ComputeFlatIndex(shape, new_vars);
  // Convert new flat index (in units of new elements) to the old flat index
  // (in units of old elements) using the rational rescale factor.
  // old_flat = floor((flat_index * rescale_den) / rescale_num)
  PrimExpr old_flat_index = floordiv(flat_index * rescale_den, rescale_num);
  Array<PrimExpr> original_indices =
      RecoverOriginalIndices(InputShape(), old_flat_index);
  // Step 5. Substitute original indices into forward_index_
  Array<PrimExpr> new_forward_index = SubstituteForwardIndex(
      forward_index_, forward_vars_, original_indices, az);
  return Layout(shape, new_vars, new_forward_index);
}

Layout FragmentNode::Reshape(const Array<PrimExpr> &shape,
                             AnalyzerContext *analyzer,
                             const PrimExpr rescale_num,
                             const PrimExpr rescale_den) const {

  // Fast path: identical input shape, return self
  if (StructuralEqual()(InputShape(), shape)) {
    return GetRef<Fragment>(this);
  }

  // 1) Prove total number of elements remains the same
  PrimExpr input_prod = IntImm::Int32(1);
  for (const auto &d : InputShape())
    input_prod *= d;
  PrimExpr shape_prod = IntImm::Int32(1);
  for (const auto &d : shape)
    shape_prod *= d;

  // Use provided analyzer if present, otherwise a local fallback.
  AnalyzerContext fallback_analyzer;
  AnalyzerContext *az = analyzer ? analyzer : &fallback_analyzer;
  ICHECK(az->CanProveEqual(input_prod * rescale_num, shape_prod * rescale_den))
      << "InputShape() = " << InputShape() << " shape = " << shape
      << ", rescale_num = " << rescale_num << ", rescale_den = " << rescale_den
      << " input fragment layout is = " << DebugOutput();

  auto scope = az->WithScope();

  // Fragments need the same special handling as plain layouts so that
  // reinterpreting views keep a stable thread/data mapping through reshape.
  if (auto reinterpreted =
          TryReinterpretReshape(this, shape, az, rescale_num, rescale_den);
      reinterpreted.defined()) {
    return reinterpreted;
  }

  // 2) Build flat index from new-shape indices
  Array<PrimVar> new_vars = CreateReshapeVars(shape, az);
  PrimExpr flat = ComputeFlatIndex(shape, new_vars);
  // Convert to old flat index units using the rational rescale factor.
  // old_flat = floor((flat * rescale_den) / rescale_num)
  PrimExpr old_flat = floordiv(flat * rescale_den, rescale_num);
  // 3) Recover original indices from flat index
  Array<PrimExpr> orig_indices = RecoverOriginalIndices(InputShape(), old_flat);
  // 4) Substitute old placeholders with expressions of new indices
  Array<PrimExpr> new_forward_index =
      SubstituteForwardIndex(forward_index_, forward_vars_, orig_indices, az);
  PrimExpr new_forward_thread =
      SubstituteReshapedExpr(forward_thread_, forward_vars_, orig_indices, az);
  Fragment reshaped(shape, new_vars, new_forward_index, new_forward_thread,
                    ReplicateExtent(), replicate_var_);
  if (thread_range_.has_value()) {
    reshaped = reshaped->BindThreadRange(thread_range_);
  }
  return reshaped;
}

Layout LayoutNode::Inverse() const {
  auto inverse_result = InverseWithLevel();
  return std::move(inverse_result.first);
}

namespace {

PrimExpr infer_fragment_index(const Array<PrimVar> &forward_vars,
                              const Array<PrimExpr> &input_size,
                              const PrimExpr &forward_thread,
                              const PrimVar &replicate_var,
                              AnalyzerContext *analyzer) {
  // Build ordered (var, range) list from forward_vars/input_size, and set
  // _rep to range [0, 1) so it does not contribute to the forward index.
  std::vector<std::pair<PrimVar, Range>> iter_vars;
  iter_vars.reserve(forward_vars.size() + 1);
  for (size_t i = 0; i < forward_vars.size(); ++i) {
    iter_vars.emplace_back(forward_vars[i], Range(0, input_size[i]));
  }
  iter_vars.emplace_back(replicate_var, Range(0, 1));

  Array<sym::IterSplitExpr> splits =
      DivideUnusedIterators({forward_thread}, iter_vars, analyzer);
  return MakeFlattenedExpression(splits);
}

} // namespace

FragmentNode::FragmentNode(Array<PrimExpr> input_size,
                           Array<PrimVar> forward_vars,
                           Array<PrimExpr> forward_index,
                           PrimExpr forward_thread, PrimExpr replicate_size,
                           Optional<PrimVar> replicate_var)
    : replicate_var_(ffi::UnsafeInit{}), forward_thread_(ffi::UnsafeInit{}),
      replicate_size_(ffi::UnsafeInit{}) {
  ICHECK_EQ(input_size.size(), forward_vars.size())
      << "FragmentNode: input_size (" << input_size.size()
      << ") and forward_vars (" << forward_vars.size() << ") must match";
  input_size_ = std::move(input_size);
  replicate_size_ = std::move(replicate_size);
  forward_vars_ = MakeLayoutVars(input_size_.size());
  replicate_var_ = MakeReplicateVar();

  Map<Var, PrimExpr> input_vmap;
  for (size_t i = 0; i < forward_vars.size(); ++i) {
    input_vmap.Set(forward_vars[i], forward_vars_[i]);
  }
  ICHECK_EQ(input_vmap.size(), forward_vars.size())
      << "FragmentNode: forward_vars must be distinct Vars, got "
      << forward_vars;

  Map<Var, PrimExpr> thread_vmap = input_vmap;
  if (replicate_var.has_value()) {
    PrimVar rep = replicate_var.value();
    ICHECK(!input_vmap.count(rep))
        << "FragmentNode: replicate_var (" << rep
        << ") must be distinct from forward_vars " << forward_vars;
    thread_vmap.Set(rep, replicate_var_);
  }

  AnalyzerContext analyzer;
  UpdateAnalyzer(&analyzer);
  forward_thread_ = analyzer.Simplify(
      SubstituteWithDataTypeLegalization(forward_thread, thread_vmap));
  if (forward_index.empty()) {
    forward_index = {infer_fragment_index(forward_vars_, input_size_,
                                          forward_thread_, replicate_var_,
                                          &analyzer)};
  } else {
    forward_index = forward_index.Map([&](const PrimExpr &e) {
      return SubstituteWithDataTypeLegalization(e, input_vmap);
    });
  }
  forward_index_ = forward_index.Map(
      [&](const PrimExpr &e) { return analyzer.Simplify(e); });
  if (replicate_var.has_value()) {
    Var rep = replicate_var.value();
    for (const PrimExpr &e : forward_index_) {
      CHECK(!UsesVar(e, rep), ValueError)
          << "Fragment forward_index must not depend on replication variable "
          << rep << ", got " << forward_index_;
    }
  }
}

Fragment::Fragment(Array<PrimExpr> input_size, Array<PrimVar> forward_vars,
                   Array<PrimExpr> forward_index, PrimExpr forward_thread,
                   PrimExpr replicate_size, Optional<PrimVar> replicate_var) {
  data_ = make_object<FragmentNode>(
      std::move(input_size), std::move(forward_vars), std::move(forward_index),
      std::move(forward_thread), std::move(replicate_size),
      std::move(replicate_var));
}

Fragment Fragment::FullyReplicated(Array<PrimExpr> shape,
                                   PrimExpr thread_extent) {
  Array<PrimVar> vars = MakeLayoutVars(shape.size());
  PrimVar rep = MakeReplicateVar();
  return Fragment(std::move(shape), std::move(vars), {}, rep, thread_extent,
                  rep)
      ->BindThreadRange(Range(0, thread_extent));
}

PartialFragmentNode::PartialFragmentNode(
    Array<PrimExpr> input_size, Array<PrimVar> forward_vars,
    Array<PrimExpr> forward_index, PrimExpr forward_thread,
    PrimExpr replicate_size, PrimExpr combine_size,
    Optional<PrimVar> replicate_var, Optional<Range> thread_range)
    : FragmentNode(std::move(input_size), std::move(forward_vars),
                   std::move(forward_index), std::move(forward_thread),
                   std::move(replicate_size), std::move(replicate_var)),
      combine_size_(ffi::UnsafeInit{}) {
  AnalyzerContext analyzer;
  combine_size_ = analyzer.Simplify(combine_size);
  // The low-bits convention only makes sense when the combine width evenly
  // tiles the replication coordinate.
  auto rep = AsConstInt(replicate_size_);
  auto comb = AsConstInt(combine_size_);
  if (rep && comb) {
    ICHECK(*comb >= 1 && *rep % *comb == 0)
        << "PartialFragment: combine width " << *comb
        << " must evenly divide the replication extent " << *rep;
  }
  // BindThreadRange copies into a plain FragmentNode and would drop the
  // partial kind, so the range is fixed at construction.
  if (thread_range.has_value()) {
    thread_range_ = thread_range.value();
  }
}

PartialFragment::PartialFragment(Array<PrimExpr> input_size,
                                 Array<PrimVar> forward_vars,
                                 Array<PrimExpr> forward_index,
                                 PrimExpr forward_thread,
                                 PrimExpr replicate_size, PrimExpr combine_size,
                                 Optional<PrimVar> replicate_var,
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
  return PartialFragment(node->InputShape(), node->InputVars(),
                         node->GetForwardIndex(), node->GetForwardThread(),
                         node->ReplicateExtent(), combine_size,
                         node->ReplicateVar(), node->ThreadRange());
}

PartialFragment PartialFragment::FullyReplicated(Array<PrimExpr> shape,
                                                 PrimExpr thread_extent,
                                                 Optional<Range> thread_range) {
  if (!thread_range.has_value()) {
    thread_range = Range(0, thread_extent);
  }
  Array<PrimVar> vars = MakeLayoutVars(shape.size());
  PrimVar rep = MakeReplicateVar();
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
  if (node->ThreadRange().has_value()) {
    ret = ret->BindThreadRange(node->ThreadRange());
  }
  return ret;
}

std::string PartialFragmentNode::DebugOutput() const {
  std::stringstream ss;
  AnalyzerContext analyzer;
  ss << "PartialFragment(" << InputShape() << " -> " << OutputShape()
     << ", replicate: " << ReplicateExtent() << " (combine " << combine_size_
     << " x copy "
     << analyzer.Simplify(prim::FloorDiv(ReplicateExtent(), combine_size_))
     << ")"
     << ", thread: " << ThreadExtent()
     << ", forward_thread: " << forward_thread_
     << ", forward_index: " << GetForwardIndex();
  if (thread_range_.has_value()) {
    ss << ", thread_range: " << thread_range_.value();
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
  AnalyzerContext analyzer;
  PrimExpr rep_extent = ReplicateExtent();
  PrimExpr copy_extent =
      analyzer.Simplify(prim::FloorDiv(rep_extent, combine_size_));
  PrimVar lo("_rep_lo", replicate_var_.ty());
  PrimVar hi("_rep_hi", replicate_var_.ty());
  PrimExpr thread = SubstituteExpr(forward_thread_,
                                   {{replicate_var_, lo + combine_size_ * hi}});
  Map<PrimVar, Range> vmap;
  for (size_t i = 0; i < InputDim(); ++i) {
    vmap.Set(forward_vars_[i], Range::FromMinExtent(MakeZero(PrimType::Int(32)),
                                                    InputShape()[i]));
  }
  vmap.Set(lo,
           Range::FromMinExtent(MakeZero(PrimType::Int(32)), combine_size_));
  vmap.Set(hi, Range::FromMinExtent(MakeZero(PrimType::Int(32)), copy_extent));
  sym::IterSumExpr sum =
      sym::NormalizeToIterSum(thread, vmap, analyzer.RawAnalyzer());
  std::vector<std::pair<int, int>> steps;
  for (const auto &split : sum->args) {
    const auto *mark = split->source->source.as<VarObj>();
    if (!mark || mark != lo.get()) {
      continue;
    }
    auto scale = AsConstInt(split->scale);
    auto extent = AsConstInt(split->extent);
    ICHECK(scale && extent)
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
  AnalyzerContext analyzer;
  return prim::ExprDeepEqual()(analyzer.Simplify(forward_thread_),
                               replicate_var_);
}

sym::IterMapResult
LayoutNode::DetectInjective(bool require_padding_guard) const {
  return DetectInjectiveMapping(forward_index_, GetVarMap(),
                                require_padding_guard);
}

sym::IterMapResult
FragmentNode::DetectInjective(bool require_padding_guard) const {
  // A fragment's physical identity includes its owning thread as well as its
  // per-thread indices. The replication coordinate is part of GetVarMap().
  Array<PrimExpr> indices{forward_thread_};
  indices.insert(indices.end(), forward_index_.begin(), forward_index_.end());
  return DetectInjectiveMapping(indices, GetVarMap(), require_padding_guard);
}

PrimExpr FragmentNode::ThreadExtent() const {
  AnalyzerContext analyzer;
  UpdateAnalyzer(&analyzer);
  Map<Var, sym::IntSet> dom_map;
  for (const auto &[var, dom] : GetVarMap()) {
    dom_map.Set(var, sym::IntSet::FromRange(dom));
  }
  auto ist = analyzer.IntSet(forward_thread_ + 1, dom_map);
  return ist.max();
}

Array<PrimVar> FragmentNode::GetForwardVars() const {
  Array<PrimVar> vars;
  auto rep = AsConstInt(ReplicateExtent());
  if (rep && *rep > 1) {
    vars.push_back(replicate_var_);
  }
  for (const PrimVar &v : forward_vars_) {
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
  if (rep_var.has_value()) {
    vmap.Set(replicate_var_, rep_var.value());
  }

  return SubstituteWithDataTypeLegalization(forward_thread_, vmap);
}

Layout FragmentNode::Inverse() const {
  auto result = InverseWithLevel();
  return std::move(result.first);
}

std::pair<Layout, sym::IterMapLevel>
FragmentNode::InverseWithLevel(bool require_padding_guard) const {
  auto input_size_copy = input_size_;
  input_size_copy.push_back(ReplicateExtent());
  Array<PrimVar> vars_copy = forward_vars_;
  vars_copy.push_back(replicate_var_);
  auto forward_index_copy = forward_index_;
  forward_index_copy.push_back(forward_thread_);
  auto fwd = Layout(input_size_copy, vars_copy, forward_index_copy);
  return fwd->InverseWithLevel(require_padding_guard);
}

Fragment FragmentNode::CondenseReplicateVar() const {
  AnalyzerContext analyzer;
  auto input_iters = GetVarMap();
  auto [new_forward_thread, new_rep_var, new_rep_range] =
      CompressIterator(forward_thread_, input_iters, replicate_var_, &analyzer);
  return Fragment(input_size_, forward_vars_, forward_index_,
                  new_forward_thread, new_rep_range->extent, new_rep_var);
}

std::pair<Fragment, PrimExpr>
CondenseReplicateVarKeepingBoundary(const Fragment &fragment,
                                    const PrimExpr &combine_size) {
  AnalyzerContext analyzer;
  const FragmentNode *node = fragment.get();
  ICHECK(node != nullptr);
  PrimExpr rep_extent = node->ReplicateExtent();
  PrimExpr copy_extent =
      analyzer.Simplify(prim::FloorDiv(rep_extent, combine_size));
  PrimVar rep_var = node->ReplicateVar();
  PrimVar lo("_rep_lo", rep_var.ty());
  PrimVar hi("_rep_hi", rep_var.ty());
  PrimExpr thread = SubstituteExpr(node->GetForwardThread(),
                                   {{rep_var, lo + combine_size * hi}});
  Map<PrimVar, Range> vmap;
  for (size_t i = 0; i < node->InputDim(); ++i) {
    vmap.Set(node->InputVar(i),
             Range::FromMinExtent(MakeZero(PrimType::Int(32)),
                                  node->InputShape()[i]));
  }
  vmap.Set(lo, Range::FromMinExtent(MakeZero(PrimType::Int(32)), combine_size));
  vmap.Set(hi, Range::FromMinExtent(MakeZero(PrimType::Int(32)), copy_extent));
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
  auto [expr_lo, lo_var, lo_dom] =
      CompressIterator(thread, vmap, lo, &analyzer);
  vmap.erase(lo);
  vmap.Set(lo_var, lo_dom);
  auto [expr_hi, hi_var, hi_dom] =
      CompressIterator(expr_lo, vmap, hi, &analyzer);
  PrimExpr w = analyzer.Simplify(lo_dom->extent);
  PrimExpr c = analyzer.Simplify(hi_dom->extent);
  PrimVar new_rep = MakeReplicateVar();
  PrimExpr new_thread =
      SubstituteExpr(expr_hi, {{lo_var, prim::FloorMod(new_rep, w)},
                               {hi_var, prim::FloorDiv(new_rep, w)}});
  Fragment out(node->InputShape(), node->InputVars(), node->GetForwardIndex(),
               new_thread, analyzer.Simplify(w * c), new_rep);
  if (node->ThreadRange().has_value()) {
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
  if (thread_range_.has_value()) {
    ss << ", thread_range: " << thread_range_.value();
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
      common_vars.push_back(PrimVar("_cmp_v" + std::to_string(i)));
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
  if (this->thread_range_.has_value() && other->thread_range_.has_value()) {
    ret &= StructuralEqual()(this->thread_range_.value(),
                             other->thread_range_.value());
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
      common_vars.push_back(PrimVar("_cmp_v" + std::to_string(i)));
    }
    PrimVar common_rep("_cmp_rep");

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
              refl::AttachFieldFlag::SEqHashDefSimple())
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
      .def("tl.Layout",
           [](Array<PrimExpr> input_size, Array<PrimVar> forward_vars,
              Array<PrimExpr> forward_index) {
             return Layout(std::move(input_size), std::move(forward_vars),
                           std::move(forward_index));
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
      .def("tl.Fragment",
           [](Array<PrimExpr> input_size, Array<PrimVar> forward_vars,
              Array<PrimExpr> forward_index, PrimExpr forward_thread,
              PrimExpr replicate_size, Optional<PrimVar> replicate_var) {
             return Fragment(
                 std::move(input_size), std::move(forward_vars),
                 std::move(forward_index), std::move(forward_thread),
                 std::move(replicate_size), std::move(replicate_var));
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
           [](const TensorVar &buffer, bool k_inner, bool allow_pad) {
             return MakeSwizzledLayout(buffer, k_inner, allow_pad);
           })
      .def("tl.make_volta_swizzled_layout",
           [](const TensorVar &buffer, bool is_a, bool k_inner) {
             return MakeVoltaSwizzledLayout(buffer, is_a, k_inner);
           })
      .def("tl.make_wgmma_swizzled_layout",
           [](const TensorVar &buffer, int continuity, bool k_inner) {
             return MakeWgmmaSwizzledLayout(buffer, continuity, k_inner);
           })
      .def("tl.make_tcgen05mma_swizzled_layout",
           [](const TensorVar &buffer, int continuity, bool k_inner) {
             return MakeTcgen05MmaSwizzledLayout(buffer, continuity, k_inner);
           })
      .def("tl.make_full_bank_swizzled_layout",
           [](const TensorVar &buffer) {
             return MakeFullBankSwizzleLayout(buffer);
           })
      .def("tl.make_half_bank_swizzled_layout",
           [](const TensorVar &buffer) {
             return MakeHalfBankSwizzleLayout(buffer);
           })
      .def("tl.make_quarter_bank_swizzled_layout",
           [](const TensorVar &buffer) {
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
      .def_packed("tl.PartialFragment",
                  [](PackedArgs args, Any *rv) {
                    // Same argument shape as tl.Fragment plus an optional
                    // trailing combine width; `combine` is the number of addend
                    // lanes in the low bits of the replication coordinate; when
                    // absent, every declared replica is an addend lane.
                    Fragment fragment(
                        /*input_size=*/args[0].cast<Array<PrimExpr>>(),
                        /*forward_vars=*/args[1].cast<Array<PrimVar>>(),
                        /*forward_index=*/args[2].cast<Array<PrimExpr>>(),
                        /*forward_thread=*/args[3].cast<PrimExpr>(),
                        /*replicate_size=*/args[4].cast<PrimExpr>(),
                        /*replicate_var=*/args[5].cast<Optional<PrimVar>>());
                    if (args.size() <= 6) {
                      *rv = PartialFragment::FromFragment(fragment);
                      return;
                    }
                    int64_t combine = args[6].cast<int64_t>();
                    auto rep = AsConstInt(fragment->ReplicateExtent());
                    if (combine < 1 || (rep && *rep % combine != 0)) {
                      TVM_FFI_THROW(ValueError)
                          << "PartialFragment: combine (" << combine
                          << ") must be >= 1 and evenly divide replicate ("
                          << fragment->ReplicateExtent() << ")";
                    }
                    *rv = PartialFragment::FromInduced(
                        fragment, IntImm(PrimType::Int(32), combine));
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
               result.push_back(
                   {IntImm::Int32(reducing_threads), IntImm::Int32(scale)});
             }
             return result;
           })
      .def("tl.make_fully_replicated_partial_fragment",
           [](Array<PrimExpr> shape, PrimExpr thread_extent) {
             return PartialFragment::FullyReplicated(shape, thread_extent);
           });
}

TVM_FFI_STATIC_INIT_BLOCK() {
  LayoutNode::RegisterReflection();
  FragmentNode::RegisterReflection();
  PartialFragmentNode::RegisterReflection();
  RegisterMetadataDocTranslate<LayoutNode>();
  RegisterMetadataDocTranslate<FragmentNode>();
  RegisterMetadataDocTranslate<PartialFragmentNode>();
}

} // namespace tl
} // namespace tvm
