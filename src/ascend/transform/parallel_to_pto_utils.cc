/*!
 * \file parallel_to_pto_utils.cc
 * \brief Shared read-only analysis for VerifyParallelToPTO and
 * VectorizeParallelToPTO.
 */

#include "parallel_to_pto_utils.h"

#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/iter_affine_map.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

#include "../../layout/utils.h"
#include "../../op/utils.h"
#include "op/tl_ops.h"
#include "support/analyzer_context.h"
#include "support/prim_expr_utils.h"

#include <functional>
#include <sstream>

namespace tvm {
namespace tl {
namespace pto {

using namespace tirx;
using ffi::Array;
using ffi::GetRef;
using ffi::Map;

std::string AccessPatternToString(AccessPattern pattern) {
  switch (pattern) {
  case AccessPattern::kContinuous:
    return "continuous";
  case AccessPattern::kLaneUniform:
    return "lane-uniform";
  default:
    return "unknown";
  }
}

namespace {

bool IsSupportedLoopVarDType(PrimType dtype) {
  return dtype == PrimType::Int(32) || dtype == PrimType::Int(64);
}

bool IsSignedIntType(PrimType dtype) { return tl::IsIntType(dtype); }

bool IsIntOrUIntType(PrimType dtype) {
  return tl::IsIntType(dtype) || tl::IsUIntType(dtype);
}

bool IsFloat32(PrimType dtype) {
  return dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 32);
}

bool IsFloat16(PrimType dtype) {
  return dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 16);
}

} // namespace

PtoInverseMapping InvertPtoLaneLayout(const For &loop) {
  auto anno = loop->annotations.Get(attr::kPtoParallelLoopLayout);
  if (!anno.has_value()) {
    throw PtoAnalysisError(
        "pto_parallel_loop_layout is missing on the outermost T.Parallel");
  }
  auto fragment_any = anno.value().try_cast<Fragment>();
  if (!fragment_any.has_value()) {
    throw PtoAnalysisError(
        "pto_parallel_loop_layout must be a tl.Fragment annotation");
  }
  Fragment fragment = fragment_any.value();

  // A 2D unit is the outermost For of a two-layer adjacent Parallel nest.
  const ForObj *inner_node = nullptr;
  if (auto body_for = tl::UnwrapSingleFor(loop->body)) {
    if (body_for.value()->kind == ForKind::kParallel) {
      inner_node = body_for.value().get();
    }
  }
  const bool is_2d = inner_node != nullptr;
  const size_t expected_dim = is_2d ? 2U : 1U;
  if (fragment->InputDim() != expected_dim) {
    std::ostringstream oss;
    oss << "pto_parallel_loop_layout input_size must be " << expected_dim
        << "D for a "
        << (is_2d ? "two-layer nested T.Parallel" : "1D T.Parallel")
        << ", got input dim " << fragment->InputDim();
    throw PtoAnalysisError(oss.str());
  }
  if (fragment->GetForwardIndex().size() != 1) {
    std::ostringstream oss;
    oss << "pto_parallel_loop_layout must have exactly one internal "
           "position dimension, got "
        << fragment->GetForwardIndex().size();
    throw PtoAnalysisError(oss.str());
  }
  if (!tl::IsConstInt(fragment->ReplicateExtent(), 1)) {
    throw PtoAnalysisError(
        "pto_parallel_loop_layout requires replicate_size == 1");
  }

  auto lanes_opt = tl::AsConstInt(fragment->ThreadExtent());
  if (!lanes_opt.has_value() || *lanes_opt <= 0) {
    throw PtoAnalysisError(
        "pto_parallel_loop_layout thread extent must be a positive constant");
  }
  int64_t lanes = *lanes_opt;
  if (lanes != 64 && lanes != 128 && lanes != 256) {
    std::ostringstream oss;
    oss << "T.SimdVF lanes must be one of {64, 128, 256}, got " << lanes;
    throw PtoAnalysisError(oss.str());
  }

  PrimExpr loop_extent = Range::GetExtentFromBeginEnd(loop->begin, loop->end);
  auto extent_opt = tl::AsConstInt(loop_extent);
  if (!extent_opt.has_value()) {
    std::ostringstream oss;
    oss << "pto_parallel_loop_layout loop extent must be a compile-time "
           "constant, got "
        << loop_extent;
    throw PtoAnalysisError(oss.str());
  }
  int64_t outer_extent = *extent_opt;
  int64_t inner_extent = 1;
  if (is_2d) {
    PrimExpr inner_ext_expr =
        Range::GetExtentFromBeginEnd(inner_node->begin, inner_node->end);
    auto inner_extent_opt = tl::AsConstInt(inner_ext_expr);
    if (!inner_extent_opt.has_value()) {
      std::ostringstream oss;
      oss << "pto_parallel_loop_layout inner loop extent must be a "
             "compile-time constant, got "
          << inner_ext_expr;
      throw PtoAnalysisError(oss.str());
    }
    inner_extent = *inner_extent_opt;
  }

  Array<PrimExpr> input_shape = fragment->InputShape();
  if (!is_2d) {
    if (input_shape.size() != 1u) {
      std::ostringstream oss;
      oss << "pto_parallel_loop_layout input shape " << input_shape
          << " must be 1D for a 1D T.Parallel";
      throw PtoAnalysisError(oss.str());
    }
    const auto [pad_1d, padded_1d] = CheckedPtoPadding(outer_extent, lanes);
    (void)pad_1d;
    auto frag_extent = tl::AsConstInt(input_shape[0]);
    if (!frag_extent.has_value() || *frag_extent != padded_1d) {
      std::ostringstream oss;
      oss << "pto_parallel_loop_layout input shape " << input_shape
          << " does not match the padded extent " << padded_1d
          << " (loop extent " << outer_extent << ", lanes " << lanes << "); "
          << "the vectorized dimension must be padded to ceil(E/L)*L";
      throw PtoAnalysisError(oss.str());
    }
  } else {
    if (input_shape.size() != 2u) {
      std::ostringstream oss;
      oss << "pto_parallel_loop_layout input shape " << input_shape
          << " must be 2D for a two-layer nested T.Parallel";
      throw PtoAnalysisError(oss.str());
    }
    for (const auto &dim : input_shape) {
      if (!tl::AsConstInt(dim).has_value()) {
        std::ostringstream oss;
        oss << "pto_parallel_loop_layout input shape " << input_shape
            << " must be compile-time constants, got " << input_shape;
        throw PtoAnalysisError(oss.str());
      }
    }
  }

  // Thread-range contract: [0, L).
  Optional<Range> thread_range = fragment->ThreadRange();
  if (thread_range.has_value()) {
    auto tr_min = tl::AsConstInt(thread_range.value()->begin);
    auto tr_ext = tl::AsConstInt(thread_range.value()->extent);
    if (!tr_min.has_value() || *tr_min != 0 || !tr_ext.has_value() ||
        *tr_ext != lanes) {
      std::ostringstream oss;
      oss << "pto_parallel_loop_layout thread_range must be [0, " << lanes
          << "), got [" << thread_range.value()->begin << ", "
          << thread_range.value()->extent << ")";
      throw PtoAnalysisError(oss.str());
    }
  }

  if (!IsSupportedLoopVarDType(loop->var.ty())) {
    std::ostringstream oss;
    oss << "pto_parallel_loop_layout requires an int32/int64 loop variable, "
           "got "
        << loop->var.ty();
    throw PtoAnalysisError(oss.str());
  }
  if (is_2d && !IsSupportedLoopVarDType(inner_node->var.ty())) {
    std::ostringstream oss;
    oss << "pto_parallel_loop_layout requires an int32/int64 inner loop "
           "variable, got "
        << inner_node->var.ty();
    throw PtoAnalysisError(oss.str());
  }

  auto invert = [&]() {
    try {
      return fragment->InverseWithLevel(/*require_padding_guard=*/false);
    } catch (const NormalizeIterException &err) {
      throw PtoAnalysisError(std::string("pto_parallel_loop_layout cannot be "
                                         "inverted: ") +
                             err.what());
    } catch (const ffi::Error &err) {
      throw PtoAnalysisError(std::string("pto_parallel_loop_layout cannot be "
                                         "inverted: ") +
                             err.what());
    }
  };
  auto inverse_info = invert();
  if (inverse_info.second != sym::IterMapLevel::Bijective) {
    std::ostringstream oss;
    oss << "pto_parallel_loop_layout is not bijectively invertible (level "
        << static_cast<int>(inverse_info.second)
        << "): " << fragment->DebugOutput();
    throw PtoAnalysisError(oss.str());
  }
  Layout inverse = inverse_info.first;

  // FragmentNode normalizes its forward/inverse vars to PrimType::Int(32).
  const PrimType frag_dt = PrimType::Int(32);
  PrimVar chunk_var("pto_chunk", frag_dt);
  PrimVar lane_var("pto_lane", frag_dt);
  Array<PrimExpr> logical = inverse->Forward({chunk_var, lane_var});

  PtoInverseMapping mapping;
  mapping.lane_var = lane_var;
  mapping.chunk_var = chunk_var;
  mapping.lanes = lanes;

  if (!is_2d) {
    ICHECK_EQ(logical.size(), 2u);
    const int64_t padded = CheckedPtoPadding(outer_extent, lanes).second;
    AnalyzerContext probe;
    probe.Bind(chunk_var,
               Range::FromMinExtent(tl::MakeZero(frag_dt),
                                    IntImm(frag_dt, padded / lanes)));
    probe.Bind(lane_var, Range::FromMinExtent(tl::MakeZero(frag_dt),
                                              IntImm(frag_dt, lanes)));
    PrimExpr canonical = chunk_var * IntImm(frag_dt, lanes) + lane_var;
    if (!probe.CanProveEqual(logical[0], canonical)) {
      std::ostringstream oss;
      oss << "pto_parallel_loop_layout does not use the canonical 1D "
             "mapping i = chunk * L + lane (got "
          << logical[0] << " from " << fragment->DebugOutput() << ")";
      throw PtoAnalysisError(oss.str());
    }
    mapping.logical_extent = outer_extent;
    mapping.padded_extent = padded;
    mapping.chunk_count = padded / lanes;
    mapping.tail_lanes = outer_extent % lanes;
    mapping.index_expr = logical[0];
    return mapping;
  }

  ICHECK_EQ(logical.size(), 3u);
  const int64_t M = outer_extent;
  const int64_t N = inner_extent;
  const auto bind_probe = [&](AnalyzerContext *probe, int64_t chunk_bound) {
    probe->Bind(chunk_var, Range::FromMinExtent(tl::MakeZero(frag_dt),
                                                IntImm(frag_dt, chunk_bound)));
    probe->Bind(lane_var, Range::FromMinExtent(tl::MakeZero(frag_dt),
                                               IntImm(frag_dt, lanes)));
  };
  PrimExpr t = chunk_var * IntImm(frag_dt, lanes) + lane_var;
  const auto matches = [&](bool select_inner) -> bool {
    const int64_t sel_extent = select_inner ? N : M;
    const auto [pad, padded] = CheckedPtoPadding(sel_extent, lanes);
    const int64_t kept_extent = select_inner ? M : N;
    auto frag_kept = tl::AsConstInt(input_shape[select_inner ? 0 : 1]);
    auto frag_sel = tl::AsConstInt(input_shape[select_inner ? 1 : 0]);
    if (!frag_kept.has_value() || !frag_sel.has_value() ||
        *frag_kept != kept_extent || *frag_sel != padded) {
      return false;
    }
    (void)pad;
    AnalyzerContext probe;
    bind_probe(&probe, kept_extent * padded / lanes);
    const PrimExpr &sel = select_inner ? logical[1] : logical[0];
    const PrimExpr &kept = select_inner ? logical[0] : logical[1];
    PrimExpr sel_imm = IntImm(t.ty(), padded);
    return probe.CanProveEqual(sel, prim::FloorMod(t, sel_imm)) &&
           probe.CanProveEqual(kept, prim::FloorDiv(t, sel_imm));
  };
  const bool inner_ok = matches(/*select_inner=*/true);
  const bool outer_ok = matches(/*select_inner=*/false);
  if (!inner_ok && !outer_ok) {
    std::ostringstream oss;
    oss << "pto_parallel_loop_layout does not use a canonical 2D mapping "
           "(j = t % P_N, i = t / P_N  or  i = t % P_M, j = t / P_M with "
           "t = chunk * L + lane, P_* = padded selected extent; the kept "
           "dim keeps its loop extent in the fragment shape); got (i, j) = ("
        << logical[0] << ", " << logical[1] << "), shape " << input_shape
        << ", loop extents (" << M << ", " << N << ") from "
        << fragment->DebugOutput();
    throw PtoAnalysisError(oss.str());
  }
  const bool select_inner = inner_ok;
  const int64_t sel_extent = select_inner ? N : M;
  const auto [pad_sel, P_sel] = CheckedPtoPadding(sel_extent, lanes);
  (void)pad_sel;
  mapping.is_2d = true;
  mapping.outer_var = loop->var;
  mapping.inner_var = inner_node->var;
  mapping.outer_extent = M;
  mapping.inner_extent = N;
  mapping.select_inner = select_inner;
  mapping.logical_extent = sel_extent;
  mapping.padded_extent = P_sel;
  mapping.chunk_count = P_sel / lanes;
  mapping.tail_lanes = sel_extent % lanes;
  mapping.index_expr = t;
  return mapping;
}

MemoryAccess AnalyzeBufferAccess(const TensorVar &buffer,
                                 const Array<PrimExpr> &indices, bool is_write,
                                 const PrimVar &loop_var,
                                 const PtoInverseMapping &mapping,
                                 AnalyzerContext *analyzer,
                                 const Map<Var, PrimExpr> &bind_env) {
  MemoryAccess access;
  access.buffer = buffer;
  access.elem_dtype = buffer.dtype();
  access.is_write = is_write;

  Array<PrimExpr> resolved;
  for (const auto &idx : indices) {
    auto opt = ResolveIndexAliases(idx, bind_env);
    if (!opt.has_value()) {
      std::ostringstream oss;
      oss << "buffer `" << buffer->name
          << "`: bind alias chain in index is too deep, cyclic, or "
             "depends on a loaded value (data-dependent addresses are "
             "not yet supported)";
      throw PtoAnalysisError(oss.str());
    }
    resolved.push_back(opt.value());
  }
  for (const auto &idx : resolved) {
    if (!IsSupportedAddressExpr(idx)) {
      std::ostringstream oss;
      oss << "buffer `" << buffer->name
          << "`: address expression contains a loaded value or an "
             "unsupported call (loaded values and opaque/extern calls "
             "cannot appear in addresses; they would be evaluated once per "
             "chunk instead of per element)";
      throw PtoAnalysisError(oss.str());
    }
  }

  PrimExpr loop_subst = (mapping.index_expr.ty() == loop_var.ty())
                            ? mapping.index_expr
                            : prim::cast(mapping.index_expr, loop_var.ty());
  Array<PrimExpr> indices_after_inverse;
  for (const auto &idx : resolved) {
    PrimExpr subst = SubstituteVar(idx, loop_var.get(), loop_subst);
    indices_after_inverse.push_back(
        analyzer != nullptr ? analyzer->Simplify(subst) : subst);
  }
  access.indices_after_inverse = indices_after_inverse;

  PrimExpr zero_lane = tl::MakeZero(mapping.lane_var.ty());
  Array<PrimExpr> start_indices;
  for (const auto &idx : indices_after_inverse) {
    PrimExpr subst = SubstituteVar(idx, mapping.lane_var.get(), zero_lane);
    start_indices.push_back(analyzer != nullptr ? analyzer->Simplify(subst)
                                                : subst);
  }
  access.start_indices = start_indices;

  Array<PrimExpr> elem_offsets = buffer.ty()->ElemOffset(indices_after_inverse);
  if (elem_offsets.size() != 1) {
    std::ostringstream oss;
    oss << "buffer `" << buffer->name
        << "`: ElemOffset must return exactly one physical axis, got "
        << elem_offsets.size();
    throw PtoAnalysisError(oss.str());
  }
  access.data_offset = analyzer != nullptr ? analyzer->Simplify(elem_offsets[0])
                                           : elem_offsets[0];

  Array<PrimExpr> start_elem_offsets = buffer.ty()->ElemOffset(start_indices);
  ICHECK_EQ(start_elem_offsets.size(), 1u);
  access.start_offset = analyzer != nullptr
                            ? analyzer->Simplify(start_elem_offsets[0])
                            : start_elem_offsets[0];

  AnalyzerContext proof;
  const PrimType lane_dt = mapping.lane_var.ty();
  const PrimType chunk_dt = mapping.chunk_var.ty();
  proof.Bind(mapping.lane_var,
             Range::FromMinExtent(tl::MakeZero(lane_dt),
                                  IntImm(lane_dt, mapping.lanes)));
  proof.Bind(mapping.chunk_var,
             Range::FromMinExtent(tl::MakeZero(chunk_dt),
                                  IntImm(chunk_dt, mapping.chunk_count)));
  if (mapping.is_2d && mapping.serial_var() != nullptr) {
    const VarObj *serial = mapping.serial_var();
    const PrimType serial_dt = serial->ty.as_or_throw<PrimType>();
    const int64_t kept_extent =
        mapping.select_inner ? mapping.outer_extent : mapping.inner_extent;
    proof.Bind(GetRef<Var>(serial),
               Range::FromMinExtent(tl::MakeZero(serial_dt),
                                    IntImm(serial_dt, kept_extent)));
  }
  {
    PrimExpr lane_expr =
        (access.data_offset.ty() == mapping.lane_var.ty())
            ? PrimExpr(mapping.lane_var)
            : prim::cast(mapping.lane_var, access.data_offset.ty());
    PrimExpr identity = access.data_offset - (access.start_offset + lane_expr);
    if (proof.CanProveEqual(identity, tl::MakeZero(identity.ty()))) {
      access.pattern = AccessPattern::kContinuous;
      return access;
    }
  }

  {
    PrimExpr at_zero = proof.Simplify(
        SubstituteVar(access.data_offset, mapping.lane_var.get(), zero_lane));
    if (proof.CanProveEqual(access.data_offset, at_zero)) {
      access.pattern = AccessPattern::kLaneUniform;
      return access;
    }
  }

  std::ostringstream oss;
  oss << "buffer `" << buffer->name
      << "`: cannot prove the address is continuous "
         "(data_offset == start + lane over the full lane range) or "
         "lane-uniform; only these two patterns are supported";
  throw PtoAnalysisError(oss.str());
}

bool IsSupportedElementDType(PrimType dtype) {
  if (dtype.bits() < 8 || dtype.lanes() != 1) {
    return false;
  }
  if (!tl::IsBoolType(dtype) && dtype.bits() != 8 && dtype.bits() != 16 &&
      dtype.bits() != 32) {
    return false;
  }
  return IsFloatFamily(dtype) || tl::IsIntType(dtype) ||
         tl::IsUIntType(dtype) || tl::IsBoolType(dtype) ||
         IsSupportedFloat8(dtype);
}

bool IsSupportedFloat8(PrimType dtype) {
  return dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3fn) ||
         dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2);
}

namespace {

// Whitelist check for *value* expressions. A TensorLoad's indices belong to
// address analysis, not value lowering. The value whitelist does not descend
// into indices.
class WhitelistVisitor : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  std::optional<std::string> unsupported;

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *) final {
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const VarObj *) final { return std::nullopt; }
  Optional<VisitInterrupt> Visit_(const IntImmObj *) final {
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const FloatImmObj *) final {
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const StringImmObj *) final {
    if (!unsupported.has_value()) {
      unsupported = "string constants are metadata-only; they cannot "
                    "appear in computation values";
    }
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::AddObj *op) final {
    return StmtExprVisitor::Visit_(op);
  }
  Optional<VisitInterrupt> Visit_(const prim::SubObj *op) final {
    return StmtExprVisitor::Visit_(op);
  }
  Optional<VisitInterrupt> Visit_(const prim::MulObj *op) final {
    return StmtExprVisitor::Visit_(op);
  }
  Optional<VisitInterrupt> Visit_(const prim::DivObj *op) final {
    return StmtExprVisitor::Visit_(op);
  }
  Optional<VisitInterrupt> Visit_(const prim::CastObj *op) final {
    return Visit(op->value);
  }

  void MarkUnsupported(const char *kind) {
    if (!unsupported.has_value()) {
      unsupported = std::string("unsupported expression node `") + kind +
                    "` (only buffer loads, constants, "
                    "scalars, loop indices, Add, Sub, Mul, Div, "
                    "fabs/exp/log/sqrt and Cast)";
    }
  }

  Optional<VisitInterrupt> Visit_(const prim::ModObj *) final {
    MarkUnsupported("Mod");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::FloorDivObj *) final {
    MarkUnsupported("FloorDiv");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::FloorModObj *) final {
    MarkUnsupported("FloorMod");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::MinObj *) final {
    MarkUnsupported("Min");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::MaxObj *) final {
    MarkUnsupported("Max");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::EQObj *) final {
    MarkUnsupported("EQ");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::NEObj *) final {
    MarkUnsupported("NE");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::LTObj *) final {
    MarkUnsupported("LT");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::LEObj *) final {
    MarkUnsupported("LE");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::GTObj *) final {
    MarkUnsupported("GT");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::GEObj *) final {
    MarkUnsupported("GE");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::AndObj *) final {
    MarkUnsupported("And");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::OrObj *) final {
    MarkUnsupported("Or");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::NotObj *) final {
    MarkUnsupported("Not");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::LShiftObj *) final {
    MarkUnsupported("LShift");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::RShiftObj *) final {
    MarkUnsupported("RShift");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::BitwiseAndObj *) final {
    MarkUnsupported("BitwiseAnd");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::BitwiseOrObj *) final {
    MarkUnsupported("BitwiseOr");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::BitwiseXorObj *) final {
    MarkUnsupported("BitwiseXor");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::BitwiseNotObj *) final {
    MarkUnsupported("BitwiseNot");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::SelectObj *) final {
    if (!unsupported.has_value()) {
      unsupported =
          "Select is not vectorizable yet (integer T.abs lowers to Select; "
          "it arrives with the PR-2 Select/cmp support)";
    }
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::RampObj *) final {
    MarkUnsupported("Ramp");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::BroadcastObj *) final {
    MarkUnsupported("Broadcast");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::ShuffleObj *) final {
    MarkUnsupported("Shuffle");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const prim::LetObj *) final {
    MarkUnsupported("Let");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const TensorRegionObj *) final {
    MarkUnsupported("TensorRegion");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const TupleObj *) final {
    MarkUnsupported("Tuple");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const TupleGetItemObj *) final {
    MarkUnsupported("TupleGetItem");
    return std::nullopt;
  }
  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::tl_cast_op())) {
      if (op->args.empty()) {
        if (!unsupported.has_value()) {
          unsupported = "tl.cast expects at least one operand";
        }
        return std::nullopt;
      }
      // Only visit the converted value; cast attributes and optional rbits
      // are validated by PlanValueCast.
      return Visit(op->args[0]);
    }
    if (auto call_op = op->op.as<Op>()) {
      const std::string name = call_op.value()->name;
      if (name == "prim.fabs" || name == "prim.exp" || name == "prim.log" ||
          name == "prim.sqrt") {
        if (op->args.size() != 1U) {
          if (!unsupported.has_value()) {
            unsupported = name + " expects exactly one operand";
          }
          return std::nullopt;
        }
        const PrimType arg = op->args[0].as_or_throw<PrimExpr>().ty();
        if (!IsSupportedVectorUnaryOp(name, arg)) {
          if (!unsupported.has_value()) {
            std::ostringstream oss;
            oss << arg;
            unsupported = name + " vectorization does not support " +
                          oss.str() +
                          " operands (per the VMI operation matrix)";
          }
          return std::nullopt;
        }
        return StmtExprVisitor::Visit_(op);
      }
    }
    {
      std::string name = "call";
      if (const auto *op_node = op->op.as<OpObj>()) {
        name = op_node->name;
      }
      if (!unsupported.has_value()) {
        unsupported = "unsupported Call `" + name +
                      "` (only prim.fabs/exp/log/sqrt are vectorizable)";
      }
    }
    return std::nullopt;
  }
};

class ExplicitSimdDetector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  bool found{false};

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (const auto *op_node = op->op.as<OpObj>()) {
      if (std::string(op_node->name).rfind("tl.simd.", 0) == 0) {
        found = true;
        return VisitInterrupt{};
      }
    }
    return StmtExprVisitor::Visit_(op);
  }
};

class RuntimeValueDetector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  bool has_runtime{false};

  Optional<VisitInterrupt> Visit_(const VarObj *) final {
    has_runtime = true;
    return VisitInterrupt{};
  }
  Optional<VisitInterrupt> Visit_(const TensorLoadObj *) final {
    has_runtime = true;
    return VisitInterrupt{};
  }
};

} // namespace

// ---------------------------------------------------------------------------
// Shared SIMD_VF region scan: one implementation for both passes.
// ---------------------------------------------------------------------------
bool UsesExplicitSIMD(const Stmt &stmt) {
  auto detector = ffi::make_object<ExplicitSimdDetector>();
  detector->Visit(stmt);
  return detector->found;
}

namespace {

void CollectAllParallelDeep(const Stmt &stmt,
                            std::vector<const ForObj *> &out) {
  if (const auto *for_node = stmt.as<ForObj>()) {
    if (for_node->kind == ForKind::kParallel) {
      if (UsesExplicitSIMD(for_node->body)) {
        CollectAllParallelDeep(for_node->body, out);
        return;
      }
      out.push_back(for_node);
    }
    CollectAllParallelDeep(for_node->body, out);
    return;
  }
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const auto &s : seq->seq) {
      CollectAllParallelDeep(s, out);
    }
    return;
  }
  if (const auto *region = stmt.as<RegionStmtObj>()) {
    CollectAllParallelDeep(region->body, out);
    return;
  }
  if (const auto *ite = stmt.as<IfObj>()) {
    CollectAllParallelDeep(ite->then_case, out);
    if (ite->else_case.has_value()) {
      CollectAllParallelDeep(ite->else_case.value(), out);
    }
    return;
  }
  if (const auto *while_node = stmt.as<WhileObj>()) {
    CollectAllParallelDeep(while_node->body, out);
    return;
  }
}

void DiscoverUnitsShared(const Stmt &stmt, PtoRegionScan *scan) {
  if (const auto *for_node = stmt.as<ForObj>()) {
    if (for_node->kind == ForKind::kParallel) {
      if (UsesExplicitSIMD(for_node->body)) {
        std::vector<const ForObj *> under;
        CollectAllParallelDeep(for_node->body, under);
        if (!under.empty()) {
          scan->has_unsupported_wrapper = true;
          scan->issue = "an automatic T.Parallel nested inside an explicit "
                        "SIMD T.Parallel is not yet supported";
        }
        return;
      }
      auto body_for = tl::UnwrapSingleFor(for_node->body);
      const ForObj *adjacent_inner =
          body_for.has_value() ? body_for.value().get() : nullptr;
      const bool inner_is_parallel = adjacent_inner != nullptr &&
                                     adjacent_inner->kind == ForKind::kParallel;
      std::vector<const ForObj *> deeper;
      CollectAllParallelDeep(
          inner_is_parallel ? adjacent_inner->body : for_node->body, deeper);
      if (!deeper.empty()) {
        scan->has_unsupported_wrapper = true;
        scan->issue =
            inner_is_parallel
                ? "three or more nested parallel layers are not yet "
                  "supported"
                : "a T.Parallel whose body mixes other statements with an "
                  "inner T.Parallel (a non-adjacent nest) is not yet "
                  "supported";
      }
      scan->units.push_back(GetRef<For>(for_node));
      return;
    }
    if (for_node->kind == ForKind::kVectorized) {
      std::vector<const ForObj *> under;
      CollectAllParallelDeep(stmt, under);
      if (!under.empty()) {
        scan->has_unsupported_wrapper = true;
        scan->issue =
            "a vectorized loop (ForKind::kVectorized) around T.Parallel is "
            "not yet supported";
      }
      return;
    }
    // A default/unrolled loop is a sequential wrapper.
    DiscoverUnitsShared(for_node->body, scan);
    return;
  }
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const auto &s : seq->seq) {
      DiscoverUnitsShared(s, scan);
    }
    return;
  }
  if (const auto *region = stmt.as<RegionStmtObj>()) {
    if (region->op.same_as(tirx::launch_thread_op())) {
      std::vector<const ForObj *> under;
      CollectAllParallelDeep(stmt, under);
      if (!under.empty()) {
        scan->has_unsupported_wrapper = true;
        std::ostringstream oss;
        oss << "a thread-bound region (tirx.launch_thread";
        if (!region->body_params.empty()) {
          oss << ", thread_binding `" << region->body_params[0]->name << "`";
        }
        oss << ") around T.Parallel is not supported: "
               "thread bindings are not allowed inside a converting "
               "SIMD_VF block";
        scan->issue = oss.str();
      }
      return;
    }
    DiscoverUnitsShared(region->body, scan);
    return;
  }
  if (stmt.as<IfObj>() != nullptr || stmt.as<WhileObj>() != nullptr) {
    std::vector<const ForObj *> under;
    CollectAllParallelDeep(stmt, under);
    if (!under.empty()) {
      scan->has_unsupported_wrapper = true;
      scan->issue = stmt.as<IfObj>() != nullptr
                        ? "T.Parallel under a conditional branch is not yet "
                          "supported"
                        : "T.Parallel under a while loop is not yet "
                          "supported";
    }
    return;
  }
}

} // namespace

PtoRegionScan ScanPtoRegion(const Stmt &region) {
  PtoRegionScan scan;
  DiscoverUnitsShared(region, &scan);
  std::vector<const ForObj *> all;
  CollectAllParallelDeep(region, all);
  scan.has_any_parallel = !all.empty();
  if (scan.has_any_parallel && scan.units.empty()) {
    scan.has_unsupported_wrapper = true;
    if (scan.issue.empty()) {
      scan.issue = "T.Parallel exists only under an unsupported wrapper";
    }
  }
  return scan;
}

std::string LaneUseToString(LaneUse use) {
  switch (use) {
  case LaneUse::kUniform:
    return "uniform";
  case LaneUse::kVarying:
    return "varying";
  default:
    return "unknown";
  }
}

namespace {

LaneUse AnalyzeLaneUseImpl(const PrimExpr &expr, LaneUseContext *ctx,
                           std::string *reason, bool metadata_mode) {
  if (expr.as<IntImmObj>() || expr.as<FloatImmObj>()) {
    return LaneUse::kUniform;
  }
  if (expr.as<StringImmObj>() != nullptr) {
    if (metadata_mode) {
      return LaneUse::kUniform;
    }
    if (reason != nullptr) {
      *reason = "string constants are metadata-only; they cannot appear "
                "in computation values";
    }
    return LaneUse::kUnknown;
  }
  if (const auto *var = expr.as<VarObj>()) {
    if (var == ctx->loop_var.get()) {
      return LaneUse::kVarying;
    }
    if (ctx->serial_var.has_value() && var == ctx->serial_var.value().get()) {
      return LaneUse::kUniform;
    }
    if (ctx->bind_env.count(GetRef<Var>(var))) {
      if (ctx->classified.count(GetRef<Var>(var))) {
        IntImm v = ctx->classified[GetRef<Var>(var)];
        return tl::IntImmVal(v) == 0 ? LaneUse::kUniform : LaneUse::kVarying;
      }
      if (ctx->visiting.count(var) != 0) {
        if (reason != nullptr) {
          *reason = "bind self/forward reference detected in lane-use "
                    "analysis";
        }
        return LaneUse::kUnknown;
      }
      if (ctx->budget <= 0) {
        if (reason != nullptr) {
          *reason = "lane-use analysis recursion budget exhausted";
        }
        return LaneUse::kUnknown;
      }
      ctx->visiting.insert(var);
      ctx->budget -= 1;
      const PrimExpr &def = ctx->bind_env[GetRef<Var>(var)];
      LaneUse use = AnalyzeLaneUseImpl(def, ctx, reason, metadata_mode);
      ctx->visiting.erase(var);
      if (use == LaneUse::kUnknown) {
        return use;
      }
      ctx->classified.Set(GetRef<Var>(var),
                          IntImm::Int32(use == LaneUse::kUniform ? 0 : 1));
      return use;
    }
    if (ctx->external_defs.count(var) != 0) {
      if (const auto *pt = var->ty.as<PrimTypeObj>()) {
        if (pt->dtype.lanes != 1) {
          if (reason != nullptr) {
            std::ostringstream oss;
            oss << "variable `" << var->name << "` has vector dtype " << var->ty
                << "; only scalar inputs are supported as computation values";
            *reason = oss.str();
          }
          return LaneUse::kUnknown;
        }
      }
      return LaneUse::kUniform;
    }
    if (reason != nullptr) {
      std::ostringstream oss;
      oss << "variable `" << var->name
          << "` is not defined in this unit or any outer scope";
      *reason = oss.str();
    }
    return LaneUse::kUnknown;
  }
  if (const auto *load = expr.as<TensorLoadObj>()) {
    auto tv = load->source.as<TensorVar>();
    if (!tv.has_value()) {
      if (reason != nullptr) {
        *reason = "TensorLoad source must be a TensorVar";
      }
      return LaneUse::kUnknown;
    }
    try {
      auto access = AnalyzeBufferAccess(
          tv.value(), load->indices, /*is_write=*/false, ctx->loop_var,
          ctx->mapping, ctx->analyzer, ctx->bind_env);
      if (access.pattern == AccessPattern::kLaneUniform) {
        return LaneUse::kUniform;
      }
      return LaneUse::kVarying;
    } catch (const PtoAnalysisError &err) {
      if (reason != nullptr) {
        *reason = err.what();
      }
      return LaneUse::kUnknown;
    }
  }
  if (const auto *call = expr.as<CallObj>()) {
    if (call->op.same_as(tl::tl_cast_op())) {
      if (call->args.empty()) {
        if (reason != nullptr) {
          *reason = "tl.cast expects at least one operand";
        }
        return LaneUse::kUnknown;
      }
      return AnalyzeLaneUseImpl(call->args[0].as_or_throw<PrimExpr>(), ctx,
                                reason, metadata_mode);
    }
    if (auto call_op = call->op.as<Op>()) {
      const std::string name = call_op.value()->name;
      if (name == "prim.fabs" || name == "prim.exp" || name == "prim.log" ||
          name == "prim.sqrt") {
        if (call->args.size() != 1U) {
          if (reason != nullptr) {
            *reason = name + " expects exactly one operand";
          }
          return LaneUse::kUnknown;
        }
        return AnalyzeLaneUseImpl(call->args[0].as_or_throw<PrimExpr>(), ctx,
                                  reason, metadata_mode);
      }
    }
  }
  LaneUse lhs, rhs;
  const PrimExpr *a = nullptr;
  const PrimExpr *b = nullptr;
  bool known_op = false;
  if (const auto *add = expr.as<prim::AddObj>()) {
    a = &add->a;
    b = &add->b;
    known_op = true;
  } else if (const auto *sub = expr.as<prim::SubObj>()) {
    a = &sub->a;
    b = &sub->b;
    known_op = true;
  } else if (const auto *mul = expr.as<prim::MulObj>()) {
    a = &mul->a;
    b = &mul->b;
    known_op = true;
  } else if (const auto *div = expr.as<prim::DivObj>()) {
    a = &div->a;
    b = &div->b;
    known_op = true;
  } else if (const auto *mod = expr.as<prim::ModObj>()) {
    a = &mod->a;
    b = &mod->b;
    known_op = metadata_mode;
  } else if (const auto *fdiv = expr.as<prim::FloorDivObj>()) {
    a = &fdiv->a;
    b = &fdiv->b;
    known_op = metadata_mode;
  } else if (const auto *fmod = expr.as<prim::FloorModObj>()) {
    a = &fmod->a;
    b = &fmod->b;
    known_op = metadata_mode;
  } else if (const auto *minn = expr.as<prim::MinObj>()) {
    a = &minn->a;
    b = &minn->b;
    known_op = metadata_mode;
  } else if (const auto *maxx = expr.as<prim::MaxObj>()) {
    a = &maxx->a;
    b = &maxx->b;
    known_op = metadata_mode;
  } else if (const auto *lt = expr.as<prim::LTObj>()) {
    a = &lt->a;
    b = &lt->b;
    known_op = metadata_mode;
  } else if (const auto *len = expr.as<prim::LEObj>()) {
    a = &len->a;
    b = &len->b;
    known_op = metadata_mode;
  } else if (const auto *gt = expr.as<prim::GTObj>()) {
    a = &gt->a;
    b = &gt->b;
    known_op = metadata_mode;
  } else if (const auto *ge = expr.as<prim::GEObj>()) {
    a = &ge->a;
    b = &ge->b;
    known_op = metadata_mode;
  } else if (const auto *eq = expr.as<prim::EQObj>()) {
    a = &eq->a;
    b = &eq->b;
    known_op = metadata_mode;
  } else if (const auto *ne = expr.as<prim::NEObj>()) {
    a = &ne->a;
    b = &ne->b;
    known_op = metadata_mode;
  } else if (const auto *andn = expr.as<prim::AndObj>()) {
    a = &andn->a;
    b = &andn->b;
    known_op = metadata_mode;
  } else if (const auto *orn = expr.as<prim::OrObj>()) {
    a = &orn->a;
    b = &orn->b;
    known_op = metadata_mode;
  }
  if (known_op) {
    lhs = AnalyzeLaneUseImpl(*a, ctx, reason, metadata_mode);
    rhs = AnalyzeLaneUseImpl(*b, ctx, reason, metadata_mode);
    if (lhs == LaneUse::kUnknown || rhs == LaneUse::kUnknown) {
      if (reason != nullptr && reason->empty()) {
        *reason = "unknown operand in binary expression";
      }
      return LaneUse::kUnknown;
    }
    return (lhs == LaneUse::kUniform && rhs == LaneUse::kUniform)
               ? LaneUse::kUniform
               : LaneUse::kVarying;
  }
  if (metadata_mode) {
    if (const auto *notn = expr.as<prim::NotObj>()) {
      return AnalyzeLaneUseImpl(notn->a, ctx, reason, metadata_mode);
    }
  }
  if (const auto *cast = expr.as<prim::CastObj>()) {
    return AnalyzeLaneUseImpl(cast->value, ctx, reason, metadata_mode);
  }
  if (reason != nullptr) {
    std::ostringstream oss;
    oss << "unsupported " << (metadata_mode ? "metadata" : "value") << " node `"
        << expr->GetTypeKey() << "` in lane-use analysis";
    *reason = oss.str();
  }
  return LaneUse::kUnknown;
}

} // namespace

LaneUse AnalyzeLaneUse(const PrimExpr &expr, LaneUseContext *ctx,
                       std::string *reason) {
  return AnalyzeLaneUseImpl(expr, ctx, reason, /*metadata_mode=*/false);
}

LaneUse AnalyzeLaneUseMeta(const PrimExpr &expr, LaneUseContext *ctx,
                           std::string *reason) {
  return AnalyzeLaneUseImpl(expr, ctx, reason, /*metadata_mode=*/true);
}

bool IsSupportedVectorUnaryOp(const std::string &tirx_op, PrimType dtype) {
  const int bits = dtype.bits();
  if (tirx_op == "prim.fabs") {
    return IsFloatFamily(dtype) && (bits == 16 || bits == 32);
  }
  if (tirx_op == "prim.exp" || tirx_op == "prim.log" ||
      tirx_op == "prim.sqrt") {
    return (IsFloat16(dtype) || IsFloat32(dtype));
  }
  return false;
}

bool ContainsRuntimeValue(const PrimExpr &expr) {
  auto detector = ffi::make_object<RuntimeValueDetector>();
  detector->Visit(expr);
  return detector->has_runtime;
}

bool IsFloatFamily(PrimType dtype) {
  return dtype.MatchesCode(DLDataTypeCode::kDLFloat) ||
         dtype.MatchesCode(DLDataTypeCode::kDLBfloat);
}

bool IsSupportedVectorBinaryOp(const std::string &vmi_op, PrimType dtype) {
  int bits = dtype.bits();
  const bool is_int_like = IsIntOrUIntType(dtype);
  const bool is_fp_like = IsFloatFamily(dtype) && (bits == 16 || bits == 32);
  if (vmi_op == "vmul") {
    return (is_int_like && (bits == 16 || bits == 32)) || is_fp_like;
  }
  if (vmi_op == "vadd" || vmi_op == "vsub") {
    return (is_int_like && (bits == 8 || bits == 16 || bits == 32)) ||
           is_fp_like;
  }
  if (vmi_op == "vdiv") {
    return IsFloat16(dtype) || IsFloat32(dtype);
  }
  return false;
}

namespace {

struct CastAttributes {
  bool has_round_key = false;
  bool has_round_mode = false;
  std::string round;
  bool has_sat = false;
  bool sat = true;
  bool has_rbits = false;
};

bool ReadCastAttributes(const ffi::Map<ffi::String, ffi::Any> &annotations,
                        CastAttributes *attrs, std::string *why) {
  for (const auto &[key_ref, value] : annotations) {
    const std::string key = std::string(key_ref);
    if (key == "round") {
      attrs->has_round_key = true;
      if (const auto *imm = value.as<StringImmObj>()) {
        attrs->round = imm->value;
      } else if (auto str = value.try_cast<ffi::String>()) {
        attrs->round = std::string(*str);
      } else {
        *why = "annotation `round` must be a string";
        return false;
      }
      attrs->has_round_mode = !attrs->round.empty();
    } else if (key == "sat") {
      attrs->has_sat = true;
      if (const auto *imm = value.as<IntImmObj>()) {
        int64_t v = tl::IntImmVal(imm);
        if (v != 0 && v != 1) {
          *why = "annotation `sat` must be a boolean (got " +
                 std::to_string(v) + ")";
          return false;
        }
        attrs->sat = v != 0;
      } else if (auto flag = value.try_cast<bool>()) {
        attrs->sat = *flag;
      } else if (auto flag = value.try_cast<int64_t>()) {
        if (*flag != 0 && *flag != 1) {
          *why = "annotation `sat` must be a boolean (got " +
                 std::to_string(*flag) + ")";
          return false;
        }
        attrs->sat = *flag != 0;
      } else {
        *why = "annotation `sat` must be a boolean";
        return false;
      }
    } else if (key == "rbits") {
      attrs->has_rbits = true;
    } else {
      *why = "unknown cast annotation `" + key + "`";
      return false;
    }
  }
  return true;
}

bool NormalizeCastRounding(const std::string &raw, std::string *token,
                           std::string *why) {
  if (raw == "rn") {
    *token = "R";
    return true;
  }
  if (raw == "rz") {
    *token = "Z";
    return true;
  }
  if (raw == "rp") {
    *token = "C";
    return true;
  }
  if (raw == "rm") {
    *token = "F";
    return true;
  }
  if (raw == "rs") {
    *why = "stochastic rounding (round=\"rs\") is not supported";
    return false;
  }
  static const std::set<std::string> kCanonical = {"R", "A", "H",
                                                   "Z", "C", "F"};
  if (kCanonical.count(raw) != 0) {
    *token = raw;
    return true;
  }
  *why = "rounding mode \"" + raw + "\" has no PTO vcvt meaning";
  return false;
}

const std::set<std::string> &Fp8AllowedRoundings() {
  static const std::set<std::string> kAllowed = {"R", "A", "H", "Z"};
  return kAllowed;
}

bool IsVmiLogicalLaneCount(int64_t lanes) {
  return lanes == 64 || lanes == 128 || lanes == 256;
}

std::string CastContextName(const CastContext &context) {
  if (context.value_kind == CastValueKind::kScalar) {
    return "scalar";
  }
  std::ostringstream oss;
  oss << "VMI, lanes=" << context.logical_lanes;
  return oss.str();
}

bool ValidateIdentityCastAttributes(const CastAttributes &attrs,
                                    const std::string &pair, std::string *why) {
  if (attrs.has_sat && !attrs.sat) {
    *why = pair + ": an identity cast does not accept sat=False";
    return false;
  }
  if (attrs.has_round_mode) {
    *why = pair + ": an identity cast does not accept a rounding mode";
    return false;
  }
  return true;
}

bool ValidateIntegerCastAttributes(const CastAttributes &attrs, bool narrowing,
                                   const std::string &pair, std::string *why) {
  if (attrs.has_round_mode) {
    *why = pair + ": integer conversions do not accept a rounding mode";
    return false;
  }
  if (attrs.has_sat) {
    if (!narrowing) {
      *why = pair + ": this integer conversion does not accept an explicit "
                    "saturation flag";
      return false;
    }
    if (attrs.sat) {
      *why = pair + ": integer narrowing accepts only sat=False (NOSAT), not "
                    "sat=True";
      return false;
    }
  }
  return true;
}

Optional<CastPlan> PlanScalarValueCast(PrimType from, PrimType to,
                                       const CastAttributes &attrs,
                                       const std::string &pair,
                                       std::string *reason) {
  auto reject = [&](const std::string &why) {
    if (reason != nullptr) {
      *reason = why;
    }
    return Optional<CastPlan>();
  };
  ScalarCastPlan keep;
  keep.action = ScalarCastAction::kKeepInput;
  ScalarCastPlan rebuild;
  rebuild.action = ScalarCastAction::kRebuildCast;
  if (from == to) {
    std::string why;
    if (!ValidateIdentityCastAttributes(attrs, pair, &why)) {
      return reject(why);
    }
    return CastPlan{keep};
  }
  const bool from_int = IsIntOrUIntType(from);
  const bool to_int = IsIntOrUIntType(to);
  if (from_int && to_int) {
    std::string why;
    if (!ValidateIntegerCastAttributes(attrs, to.bits() < from.bits(), pair,
                                       &why)) {
      return reject(why);
    }
    return CastPlan{rebuild};
  }
  if (IsSupportedFloat8(from) || IsSupportedFloat8(to)) {
    return reject(pair + ": non-identity FP8 conversions have no scalar "
                         "lowering inside SIMD_VF; use a lane-varying value "
                         "so the cast takes the VMI vcvt path");
  }
  const bool from_float = IsFloatFamily(from);
  const bool to_float = IsFloatFamily(to);
  if (from_float && to_float) {
    if (attrs.has_round_mode) {
      return reject(pair + ": this conversion does not accept a rounding mode");
    }
    const bool from_f32 = IsFloat32(from);
    const bool to_f32 = IsFloat32(to);
    if (!from_f32 && to_f32) {
      if (attrs.has_sat) {
        return reject(pair + ": this direction does not accept a saturation "
                             "mode");
      }
      return CastPlan{rebuild};
    }
    if (from_f32 && !to_f32) {
      if (attrs.has_sat && attrs.sat) {
        return reject(pair + ": this conversion accepts only sat=False "
                             "(non-saturating)");
      }
      return CastPlan{rebuild};
    }
    return reject(pair + ": cross-family f16 <-> bf16 narrowing has no "
                         "validated rounding semantics; convert through "
                         "float32 explicitly");
  }
  return reject(pair + ": no scalar conversion exists for this dtype pair");
}

Optional<CastPlan>
PlanVectorValueCast(PrimType from, PrimType to, const CastContext &context,
                    const CastAttributes &attrs, const std::string &round_token,
                    const std::string &pair, std::string *reason) {
  (void)context;
  auto reject = [&](const std::string &why) {
    if (reason != nullptr) {
      *reason = why;
    }
    return Optional<CastPlan>();
  };
  if (from == to) {
    std::string why;
    if (!ValidateIdentityCastAttributes(attrs, pair, &why)) {
      return reject(why);
    }
    return CastPlan{VectorCastPlan{}};
  }
  const bool from_int = IsIntOrUIntType(from);
  const bool to_int = IsIntOrUIntType(to);
  if (from_int && to_int) {
    std::string why;
    if (!ValidateIntegerCastAttributes(attrs, to.bits() < from.bits(), pair,
                                       &why)) {
      return reject(why);
    }
    VectorCastPlan plan;
    if (to.bits() < from.bits()) {
      plan.steps.push_back(
          {VectorCastOp::kIntegerTruncate, from, to, "", "NOSAT"});
      return CastPlan{plan};
    }
    if (to.bits() == from.bits()) {
      plan.steps.push_back(
          {VectorCastOp::kIntegerReinterpret, from, to, "", ""});
      return CastPlan{plan};
    }
    if (IsSignedIntType(from) == IsSignedIntType(to)) {
      plan.steps.push_back({VectorCastOp::kIntegerExtend, from, to, "", ""});
      return CastPlan{plan};
    }
    const PrimType intermediate = IsSignedIntType(from)
                                      ? PrimType::Int(to.bits())
                                      : PrimType::UInt(to.bits());
    plan.steps.push_back(
        {VectorCastOp::kIntegerExtend, from, intermediate, "", ""});
    plan.steps.push_back(
        {VectorCastOp::kIntegerReinterpret, intermediate, to, "", ""});
    return CastPlan{plan};
  }
  const bool from_fp8 = IsSupportedFloat8(from);
  const bool to_fp8 = IsSupportedFloat8(to);
  if (from_fp8 || to_fp8) {
    if (from_fp8 && to_fp8) {
      return reject(pair + ": conversions between the two FP8 types are not "
                           "supported (they are not a reinterpretation)");
    }
    VectorCastPlan plan;
    if (from_fp8 && IsFloat32(to)) {
      if (attrs.has_round_key) {
        return reject(pair + ": this direction does not accept a rounding "
                             "mode");
      }
      if (attrs.has_sat) {
        return reject(pair + ": this direction does not accept a saturation "
                             "mode");
      }
      plan.steps.push_back(
          {VectorCastOp::kNonIntegerConvert, from, to, "", ""});
      return CastPlan{plan};
    }
    if (to_fp8) {
      if (!IsFloat32(from)) {
        return reject(pair + ": the FP8 conversion instructions take a "
                             "float32 source; convert to float32 explicitly "
                             "first");
      }
      const std::set<std::string> &allowed = Fp8AllowedRoundings();
      const std::string token = attrs.has_round_mode ? round_token : "R";
      if (allowed.count(token) == 0) {
        std::ostringstream oss;
        oss << pair << ": rounding mode " << token;
        if (attrs.has_round_mode && attrs.round != token) {
          oss << " (from round=\"" << attrs.round << "\")";
        }
        oss << " is not supported by the FP8 conversion policy";
        return reject(oss.str());
      }
      plan.steps.push_back({VectorCastOp::kNonIntegerConvert, from, to, token,
                            (attrs.has_sat && !attrs.sat) ? "NOSAT" : "SAT"});
      return CastPlan{plan};
    }
    return reject(pair + ": FP8 -> FP16/BF16 and FP8 <-> integer are out of "
                         "scope; convert through float32 explicitly");
  }
  const bool from_float = IsFloatFamily(from);
  const bool to_float = IsFloatFamily(to);
  if (from_float && to_float) {
    if (attrs.has_round_mode) {
      return reject(pair + ": this conversion does not accept a rounding mode");
    }
    const bool from_f32 = IsFloat32(from);
    const bool to_f32 = IsFloat32(to);
    VectorCastPlan plan;
    if (!from_f32 && to_f32) {
      if (attrs.has_sat) {
        return reject(pair + ": this direction does not accept a saturation "
                             "mode");
      }
      plan.steps.push_back(
          {VectorCastOp::kNonIntegerConvert, from, to, "", ""});
      return CastPlan{plan};
    }
    if (from_f32 && !to_f32) {
      if (attrs.has_sat && attrs.sat) {
        return reject(pair + ": this conversion accepts only sat=False "
                             "(NOSAT)");
      }
      plan.steps.push_back(
          {VectorCastOp::kNonIntegerConvert, from, to, "R", "NOSAT"});
      return CastPlan{plan};
    }
    return reject(pair + ": cross-family f16 <-> bf16 narrowing has no "
                         "validated rounding semantics; convert through "
                         "float32 explicitly");
  }
  return reject(pair + ": float <-> integer conversions need per-combination "
                       "rounding/overflow validation");
}

Optional<CastPlan>
PlanValueCastImpl(PrimType from, PrimType to,
                  const ffi::Map<ffi::String, ffi::Any> &raw_annotations,
                  bool has_rbits_arg, const CastContext &context,
                  std::string *reason) {
  auto reject = [&](const std::string &why) {
    if (reason != nullptr) {
      *reason = why;
    }
    return Optional<CastPlan>();
  };
  std::ostringstream pair_os;
  pair_os << "`" << from << " -> " << to << "` (" << CastContextName(context)
          << ")";
  const std::string pair = pair_os.str();
  if (context.value_kind == CastValueKind::kScalar) {
    if (context.logical_lanes != 1) {
      return reject(pair +
                    ": a scalar cast context must have exactly one "
                    "logical lane, got " +
                    std::to_string(context.logical_lanes));
    }
  } else {
    if (!IsVmiLogicalLaneCount(context.logical_lanes)) {
      return reject(pair +
                    ": a VMI cast context requires logical lanes "
                    "64/128/256, got " +
                    std::to_string(context.logical_lanes));
    }
  }
  if (from.lanes() != 1 || to.lanes() != 1) {
    return reject(pair + ": value casts require lane-1 element operands");
  }
  if (!IsSupportedElementDType(from) || !IsSupportedElementDType(to)) {
    return reject(pair + " is outside the supported element dtype set");
  }

  CastAttributes attrs;
  if (has_rbits_arg) {
    attrs.has_rbits = true;
  }
  std::string why;
  if (!ReadCastAttributes(raw_annotations, &attrs, &why)) {
    return reject(pair + ": " + why);
  }
  if (attrs.has_rbits) {
    return reject(pair + ": the rbits operand (stochastic rounding) is not "
                         "supported");
  }
  std::string round_token;
  if (attrs.has_round_mode &&
      !NormalizeCastRounding(attrs.round, &round_token, &why)) {
    return reject(pair + ": " + why);
  }

  if (context.value_kind == CastValueKind::kScalar) {
    return PlanScalarValueCast(from, to, attrs, pair, reason);
  }
  return PlanVectorValueCast(from, to, context, attrs, round_token, pair,
                             reason);
}

} // namespace

Optional<CastPlan> PlanValueCast(const prim::CastObj *cast,
                                 const CastContext &context,
                                 std::string *reason) {
  ICHECK(cast != nullptr);
  PrimType from = cast->value.ty();
  PrimType to = cast->ty.as_or_throw<PrimType>();
  return PlanValueCastImpl(from, to, {}, /*has_rbits_arg=*/false, context,
                           reason);
}

Optional<CastPlan> PlanValueCast(const CallObj *call,
                                 const CastContext &context,
                                 std::string *reason) {
  if (call == nullptr || !call->op.same_as(tl::tl_cast_op()) ||
      call->args.empty()) {
    if (reason != nullptr) {
      *reason = "expected tl.cast call with at least one operand";
    }
    return Optional<CastPlan>();
  }
  if (call->args.size() > 2U) {
    if (reason != nullptr) {
      *reason = "tl.cast expects at most 2 operands (value[, rbits])";
    }
    return Optional<CastPlan>();
  }
  auto src_expr = call->args[0].as<PrimExpr>();
  auto dst_ty = call->ty.as<PrimType>();
  if (!src_expr.has_value() || !dst_ty.has_value()) {
    if (reason != nullptr) {
      *reason = "tl.cast must have a PrimExpr operand and PrimType result";
    }
    return Optional<CastPlan>();
  }
  ffi::Map<ffi::String, ffi::Any> raw_annos = GetCallAnnotations(call);
  const bool has_rbits_arg = call->args.size() >= 2U;
  return PlanValueCastImpl(src_expr.value().ty(), dst_ty.value(), raw_annos,
                           has_rbits_arg, context, reason);
}

Optional<CastPlan> PlanValueCast(const PrimExpr &expr,
                                 const CastContext &context,
                                 std::string *reason) {
  if (const auto *cast = expr.as<prim::CastObj>()) {
    return PlanValueCast(cast, context, reason);
  }
  if (const auto *call = expr.as<CallObj>()) {
    return PlanValueCast(call, context, reason);
  }
  if (reason != nullptr) {
    *reason =
        std::string("expected Cast or tl.cast call, got ") + expr->GetTypeKey();
  }
  return Optional<CastPlan>();
}

std::optional<std::string> FindUnsupportedExprNode(const PrimExpr &expr) {
  auto visitor = ffi::make_object<WhitelistVisitor>();
  visitor->Visit(expr);
  return visitor->unsupported;
}

} // namespace pto
} // namespace tl
} // namespace tvm
