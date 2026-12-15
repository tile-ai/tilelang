/*!
 * \file ascend/layout/ascend_layouts.cc
 * \brief Ascend fractal/NZ layout constructors and analysis on external
 * apache/tvm-tirx.
 */

#include "ascend/layout/ascend_layouts.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/layout.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <string>
#include <utility>

#include "layout/layout.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "support/printer_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

static Layout ExpandLayout2D(const Layout &base, const TensorVar &buffer) {
  const auto &shape = buffer.shape();
  Array<PrimExpr> leading_shape;
  leading_shape.reserve(shape.size() - 2);
  for (size_t i = 0; i + 2 < shape.size(); ++i) {
    leading_shape.push_back(shape[i]);
  }
  return base->Expand(leading_shape);
}

static constexpr int kAscendRowFractal = 16;

namespace {

class AscendFractalLayoutNode : public LayoutNode {
public:
  AscendFractalLayoutNode() = default;
  AscendFractalLayoutNode(Array<PrimExpr> input_size,
                          Array<PrimVar> forward_vars,
                          Array<PrimExpr> forward_index, AscendFractalKind kind)
      : LayoutNode(std::move(input_size), std::move(forward_vars),
                   std::move(forward_index)),
        kind_(static_cast<int>(kind)) {}

  AscendFractalKind Kind() const {
    return static_cast<AscendFractalKind>(kind_);
  }
  Layout Expand(const Array<PrimExpr> &leading_shape) const final;

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<AscendFractalLayoutNode>().def_ro(
        "kind", &AscendFractalLayoutNode::kind_);
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.AscendFractalLayout",
                                    AscendFractalLayoutNode, LayoutNode);
  static constexpr TVMFFISEqHashKind _type_s_eq_hash_kind =
      kTVMFFISEqHashKindTreeNode;

private:
  int kind_{-1};
};

Layout MakeTaggedAscendFractalLayout(Array<PrimExpr> input_size,
                                     Array<PrimVar> forward_vars,
                                     Array<PrimExpr> forward_index,
                                     AscendFractalKind kind) {
  ObjectPtr<LayoutNode> node = make_object<AscendFractalLayoutNode>(
      std::move(input_size), std::move(forward_vars), std::move(forward_index),
      kind);
  return Layout(std::move(node));
}

std::pair<LogicalAxis, LogicalAxis> GetAxesForKind(AscendFractalKind kind) {
  ICHECK(kind == AscendFractalKind::kMajorK ||
         kind == AscendFractalKind::kMajorMN ||
         kind == AscendFractalKind::kL0C || kind == AscendFractalKind::kSF);
  if (kind == AscendFractalKind::kMajorMN) {
    return {LogicalAxis::kRow, LogicalAxis::kCol};
  }
  return {LogicalAxis::kCol, LogicalAxis::kRow};
}

Layout
AscendFractalLayoutNode::Expand(const Array<PrimExpr> &leading_shape) const {
  Layout expanded = LayoutNode::Expand(leading_shape);
  if (leading_shape.empty()) {
    return expanded;
  }
  return MakeTaggedAscendFractalLayout(expanded->InputShape(),
                                       expanded->InputVars(),
                                       expanded->GetForwardIndex(), Kind());
}

} // namespace

bool IsAscendFractalLayout(const Layout &layout) {
  return layout.defined() && layout.as<AscendFractalLayoutNode>() != nullptr;
}

int AscendC0(int element_bits) {
  ICHECK(element_bits > 0 && 256 % element_bits == 0)
      << "Ascend NZ layout: unsupported element bits=" << element_bits;
  return 256 / element_bits;
}

static Layout MakeAscendMajorKLayout2D(PrimExpr rows, PrimExpr cols,
                                       int element_bits) {
  PrimExpr c0 = IntImm::Int32(AscendC0(element_bits));
  PrimExpr row_frac = IntImm::Int32(kAscendRowFractal);
  auto [i, j] = MakeLayoutVars<2>();
  PrimExpr ro = prim::FloorDiv(i, row_frac);
  PrimExpr ri = prim::FloorMod(i, row_frac);
  PrimExpr co = prim::FloorDiv(j, c0);
  PrimExpr ci = prim::FloorMod(j, c0);
  return MakeTaggedAscendFractalLayout(Array<PrimExpr>{rows, cols}, {i, j},
                                       {co, ro, ri, ci},
                                       AscendFractalKind::kMajorK);
}

static Layout MakeAscendMajorMNLayout2D(PrimExpr rows, PrimExpr cols,
                                        int element_bits) {
  PrimExpr c0 = IntImm::Int32(AscendC0(element_bits));
  PrimExpr row_frac = IntImm::Int32(kAscendRowFractal);
  auto [i, j] = MakeLayoutVars<2>();
  PrimExpr co = prim::FloorDiv(i, c0);
  PrimExpr ci = prim::FloorMod(i, c0);
  PrimExpr ro = prim::FloorDiv(j, row_frac);
  PrimExpr ri = prim::FloorMod(j, row_frac);
  return MakeTaggedAscendFractalLayout(Array<PrimExpr>{rows, cols}, {i, j},
                                       {co, ro, ri, ci},
                                       AscendFractalKind::kMajorMN);
}

static void CheckStaticDivisible(const PrimExpr &value, int divisor,
                                 const std::string &what) {
  if (divisor <= 1) {
    return;
  }
  sym::Analyzer analyzer;
  PrimExpr simplified = analyzer->Simplify(value);
  auto int_value = AsConstInt(simplified);
  ICHECK(int_value.has_value())
      << what << " requires a static extent to verify divisibility by "
      << divisor << ", got " << value;
  ICHECK(*int_value % divisor == 0)
      << what << " requires K-axis extent to be divisible by " << divisor
      << ", got " << *int_value
      << ". For blockscaled GEMM, GM->L1 copy supports auto padding for "
         "tail K values, so allocate the L1/L0 K axis to a multiple of "
      << divisor << ".";
}

Layout MakeAscendMajorKLayout(const TensorVar &buffer, int k_align) {
  const auto &shape = buffer.shape();
  ICHECK(shape.size() >= 2)
      << "MakeAscendMajorKLayout expects rank >= 2 buffer";
  size_t n = shape.size();
  PrimExpr rows = shape[n - 2];
  PrimExpr cols = shape[n - 1];
  CheckStaticDivisible(cols, k_align,
                       "Ascend MajorK layout for " + std::string(buffer->name));
  auto base = MakeAscendMajorKLayout2D(rows, cols, buffer.dtype().bits());
  return ExpandLayout2D(base, buffer);
}

Layout MakeAscendMajorMNLayout(const TensorVar &buffer, int k_align) {
  const auto &shape = buffer.shape();
  ICHECK(shape.size() >= 2)
      << "MakeAscendMajorMNLayout expects rank >= 2 buffer";
  size_t n = shape.size();
  PrimExpr rows = shape[n - 2];
  PrimExpr cols = shape[n - 1];
  CheckStaticDivisible(
      rows, k_align, "Ascend MajorMN layout for " + std::string(buffer->name));
  auto base = MakeAscendMajorMNLayout2D(rows, cols, buffer.dtype().bits());
  return ExpandLayout2D(base, buffer);
}

Layout MakeAscendNZLayout(const TensorVar &buffer) {
  return MakeAscendMajorKLayout(buffer);
}

Layout MakeAscendCompactNZLayout(const TensorVar &buffer) {
  const auto &shape = buffer.shape();
  if (shape.size() < 2) {
    TVM_FFI_THROW(ValueError)
        << "Compact Ascend NZ layout expects a rank >= 2 buffer";
  }

  int c0 = AscendC0(buffer.dtype().bits());
  const PrimExpr &cols = shape.back();
  auto cols_value = AsConstInt(cols);
  if (!cols_value.has_value()) {
    TVM_FFI_THROW(ValueError)
        << "Compact Ascend NZ layout requires a static column extent, got "
        << cols;
  }
  if (*cols_value % c0 != 0) {
    TVM_FFI_THROW(ValueError)
        << "Compact Ascend NZ layout requires columns divisible by C0=" << c0
        << ", got " << *cols_value;
  }

  Array<PrimVar> vars;
  vars.reserve(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    vars.push_back(PrimVar("i" + std::to_string(i), shape[i].ty()));
  }

  PrimType stage_ty = cols.ty();
  for (size_t i = 0; i + 2 < shape.size(); ++i) {
    if (shape[i].ty().bits() > stage_ty.bits()) {
      stage_ty = shape[i].ty();
    }
  }
  PrimExpr stage = MakeZero(stage_ty);
  for (size_t i = 0; i + 2 < shape.size(); ++i) {
    PrimExpr dim_i =
        shape[i].ty() == stage_ty ? shape[i] : prim::cast(shape[i], stage_ty);
    PrimExpr var_i = vars[i].ty() == stage_ty ? PrimExpr(vars[i])
                                              : prim::cast(vars[i], stage_ty);
    stage = stage * dim_i + var_i;
  }
  const PrimExpr &row = vars[vars.size() - 2];
  const PrimExpr &col = vars.back();
  PrimExpr c0_expr = MakeConst(cols.ty(), c0);
  PrimExpr c0_groups = tvm::floordiv(cols, c0_expr);
  PrimExpr col_group = tvm::floordiv(col, c0_expr);
  PrimExpr c0_groups_stage =
      c0_groups.ty() == stage_ty ? c0_groups : prim::cast(c0_groups, stage_ty);
  PrimExpr col_group_stage =
      col_group.ty() == stage_ty ? col_group : prim::cast(col_group, stage_ty);
  return Layout(shape, vars,
                {stage * c0_groups_stage + col_group_stage, row,
                 tvm::floormod(col, c0_expr)});
}

bool IsAscendCompactNZLayout(const Layout &layout, const TensorVar &buffer) {
  const auto &shape = buffer.shape();
  if (!layout.defined() || shape.size() < 2) {
    return false;
  }
  int bits = buffer.dtype().bits();
  if (bits <= 0 || 256 % bits != 0)
    return false;
  auto cols = AsConstInt(shape.back());
  if (!cols.has_value() || *cols % AscendC0(bits) != 0)
    return false;
  Layout expected = MakeAscendCompactNZLayout(buffer);
  return layout->IsEqual(expected.get());
}

static Layout MakeAscendL0CLayout2D(PrimExpr rows, PrimExpr cols) {
  PrimExpr frac = IntImm::Int32(kAscendRowFractal);
  auto [i, j] = MakeLayoutVars<2>();
  PrimExpr mo = prim::FloorDiv(i, frac);
  PrimExpr mi = prim::FloorMod(i, frac);
  PrimExpr no = prim::FloorDiv(j, frac);
  PrimExpr ni = prim::FloorMod(j, frac);
  return MakeTaggedAscendFractalLayout(Array<PrimExpr>{rows, cols}, {i, j},
                                       {no, mo, mi, ni},
                                       AscendFractalKind::kL0C);
}

Layout MakeAscendL0CLayout(const TensorVar &buffer) {
  const auto &shape = buffer.shape();
  ICHECK(shape.size() >= 2)
      << "L0C layout expects rank >= 2 buffer, got rank=" << shape.size();
  size_t ndim = shape.size();
  PrimExpr rows = shape[ndim - 2];
  PrimExpr cols = shape[ndim - 1];
  auto base = MakeAscendL0CLayout2D(rows, cols);
  return ExpandLayout2D(base, buffer);
}

static Layout MakeAscendSFLayout2D(PrimExpr mn, PrimExpr k, int element_bits) {
  PrimExpr mn_frac = IntImm::Int32(kAscendRowFractal);
  ICHECK(element_bits > 0 && 16 % element_bits == 0)
      << "SF layout expects element bits to divide 16, got " << element_bits;
  PrimExpr pack = IntImm::Int32(16 / element_bits);
  auto [i, j] = MakeLayoutVars<2>();
  PrimExpr mo = prim::FloorDiv(i, mn_frac);
  PrimExpr mi = prim::FloorMod(i, mn_frac);
  PrimExpr ko = prim::FloorDiv(j, pack);
  PrimExpr pi = prim::FloorMod(j, pack);
  return MakeTaggedAscendFractalLayout(
      Array<PrimExpr>{mn, k}, {i, j}, {mo, ko, mi, pi}, AscendFractalKind::kSF);
}

Layout MakeAscendSFLayout(const TensorVar &buffer) {
  const auto &shape = buffer.shape();
  ICHECK(shape.size() >= 2)
      << "SF layout expects rank >= 2 buffer with trailing [MN, K], got rank="
      << shape.size();
  size_t ndim = shape.size();
  PrimExpr mn = shape[ndim - 2];
  PrimExpr k = shape[ndim - 1];
  int bits = buffer.dtype().bits();
  ICHECK(bits > 0 && 16 % bits == 0)
      << "SF layout expects storage dtype whose bit width divides 16, got "
      << buffer.dtype();
  if (bits != 16) {
    sym::Analyzer analyzer;
    PrimExpr k_extent = analyzer->Simplify(k);
    auto k_value = AsConstInt(k_extent);
    ICHECK(k_value.has_value())
        << "SF_K layout for non-uint16 storage requires a static K-axis "
           "extent to verify 2-byte alignment, got "
        << k;
    ICHECK((*k_value * bits) % 16 == 0)
        << "SF_K layout for " << buffer->name << " with dtype "
        << buffer.dtype()
        << " requires the K-axis extent to be 2-byte aligned. Got K="
        << *k_value << ". Pad the K-axis with identity e8m0 scale value 127.";
  }
  auto base = MakeAscendSFLayout2D(mn, k, bits);
  return ExpandLayout2D(base, buffer);
}

bool TryExtractAscendFractalLayout(const Layout &layout, const TensorVar &buf,
                                   AscendFractalLayoutInfo *out) {
  const auto &shape = buf.shape();
  if (!layout.defined() || shape.size() < 2)
    return false;

  size_t n = shape.size();
  PrimExpr rows = shape[n - 2];
  PrimExpr cols = shape[n - 1];

  const auto *tagged = layout.as<AscendFractalLayoutNode>();
  ICHECK(tagged != nullptr)
      << "Expected a tagged canonical Ascend fractal layout for buffer "
      << buf->name << ", but got layout type " << layout->GetTypeKey()
      << ". Construct the layout with MakeAscendMajorKLayout, "
         "MakeAscendMajorMNLayout, MakeAscendL0CLayout, or MakeAscendSFLayout.";

  AscendFractalKind kind = tagged->Kind();
  auto [c0_axis, row16_axis] = GetAxesForKind(kind);
  auto axis_extent = [&](LogicalAxis axis) {
    return axis == LogicalAxis::kRow ? rows : cols;
  };
  PrimExpr c0_extent = axis_extent(c0_axis);
  PrimExpr row16_extent = axis_extent(row16_axis);
  PrimExpr row_frac = MakeConst(row16_extent.ty(), kAscendRowFractal);
  PrimExpr c0 = row_frac;
  if (kind == AscendFractalKind::kL0C) {
    c0 = MakeConst(c0_extent.ty(), kAscendRowFractal);
  } else if (kind == AscendFractalKind::kSF) {
    int element_bits = buf.dtype().bits();
    ICHECK(element_bits > 0 && 16 % element_bits == 0)
        << "Tagged Ascend SF layout expects element bits to divide 16, got "
        << element_bits << " for buffer " << buf->name;
    c0 = MakeConst(c0_extent.ty(), 16 / element_bits);
  } else {
    c0 = MakeConst(c0_extent.ty(), AscendC0(buf.dtype().bits()));
  }
  auto ceildiv_expr = [](const PrimExpr &v, const PrimExpr &f) {
    PrimExpr denom = f.ty() == v.ty() ? f : prim::cast(f, v.ty());
    return tvm::floordiv(v + denom - MakeOne(v.ty()), denom);
  };
  PrimExpr c0_outer = ceildiv_expr(c0_extent, c0);
  PrimExpr row16_outer = ceildiv_expr(row16_extent, row_frac);
  PrimExpr outer0 = kind == AscendFractalKind::kSF ? row16_outer : c0_outer;
  PrimExpr outer1 = kind == AscendFractalKind::kSF ? c0_outer : row16_outer;
  *out = {kind, c0, row_frac, rows, cols, outer0, outer1, c0_axis, row16_axis};
  return true;
}

bool TryExtractAscendFractalRegion(const Layout &layout,
                                   const Array<Range> &logical_region,
                                   AscendFractalRegionInfo *out) {
  if (!layout.defined() || logical_region.size() != layout->InputDim())
    return false;
  Array<Range> phys = layout->MapRegionBounds(logical_region);
  if (phys.size() < 4)
    return false;
  size_t n = phys.size();
  *out = {phys[n - 4], phys[n - 3], phys[n - 2], phys[n - 1]};
  return true;
}

Layout makeAscendNDLayout(const TensorVar &buffer) {
  const auto &shape = buffer.shape();
  int ndim = static_cast<int>(shape.size());
  Array<PrimVar> vars;
  Array<PrimExpr> forward_index;
  for (int i = 0; i < ndim; ++i) {
    PrimVar v("i" + std::to_string(i), shape[i].ty());
    vars.push_back(v);
    forward_index.push_back(v);
  }
  return Layout(shape, vars, forward_index);
}

TensorVar MakeStridedSlice(const TensorVar &phys_buf, const Layout &layout,
                           const Array<Range> &logical_region) {
  Array<Range> phys_region = layout->MapRegionBounds(logical_region);
  int n = static_cast<int>(phys_region.size());
  const auto &phys_shape = phys_buf.shape();

  ICHECK_EQ(n, static_cast<int>(phys_shape.size()))
      << "MakeStridedSlice: physical region rank (" << n
      << ") != physical buffer rank (" << phys_shape.size() << ")";

  Array<PrimExpr> strides;
  PrimExpr base_offset = IntImm::Int64(0);
  if (auto matched = tirx::MatchShapeStridePattern(phys_buf.ty())) {
    strides = matched.value().get<1>();
    base_offset = matched.value().get<2>();
  } else {
    strides = Array<PrimExpr>(n, IntImm::Int64(1));
    PrimExpr cur = IntImm::Int64(1);
    for (int i = n - 1; i >= 0; --i) {
      strides.Set(i, cur);
      cur = cur * phys_shape[i];
    }
  }

  PrimExpr offset = prim::cast(base_offset, PrimType::Int(64));
  Array<PrimExpr> shape;
  shape.reserve(n);
  for (int i = 0; i < n; ++i) {
    offset = offset + prim::cast(phys_region[i]->begin, PrimType::Int(64)) *
                          prim::cast(strides[i], PrimType::Int(64));
    shape.push_back(phys_region[i]->extent);
  }

  static const tirx::Axis mem_axis = tirx::Axis::Get("m");
  Array<tirx::Iter> shard;
  shard.reserve(n);
  for (int i = 0; i < n; ++i) {
    shard.push_back(tirx::Iter(shape[i], strides[i], mem_axis));
  }
  Map<tirx::Axis, PrimExpr> offset_map{{mem_axis, offset}};
  tirx::TileLayout tile_layout(std::move(shard), {}, std::move(offset_map));
  TensorType slice_ty(std::move(shape), phys_buf.dtype(), phys_buf.scope(),
                      phys_buf.ty()->data_alignment, std::move(tile_layout));
  return TensorVar(phys_buf->name + "_slice", std::move(slice_ty));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  AscendFractalLayoutNode::RegisterReflection();
  RegisterMetadataDocTranslate<AscendFractalLayoutNode>();
  refl::GlobalDef()
      .def("tl.make_ascend_major_k_layout",
           [](const TensorVar &buffer, int k_align) {
             return MakeAscendMajorKLayout(buffer, k_align);
           })
      .def("tl.make_ascend_major_mn_layout",
           [](const TensorVar &buffer, int k_align) {
             return MakeAscendMajorMNLayout(buffer, k_align);
           })
      .def("tl.make_ascend_l0c_layout",
           [](const TensorVar &buffer) { return MakeAscendL0CLayout(buffer); })
      .def("tl.make_ascend_sf_layout",
           [](const TensorVar &buffer) { return MakeAscendSFLayout(buffer); })
      .def("tl.make_ascend_nz_layout",
           [](const TensorVar &buffer) { return MakeAscendNZLayout(buffer); })
      .def("tl.make_ascend_compact_nz_layout",
           [](const TensorVar &buffer) {
             return MakeAscendCompactNZLayout(buffer);
           })
      .def("tl.try_extract_fractal_layout",
           [](Layout layout,
              const TensorVar &buf) -> Optional<Map<String, Any>> {
             AscendFractalLayoutInfo info;
             if (!TryExtractAscendFractalLayout(layout, buf, &info))
               return std::nullopt;
             return Map<String, Any>{
                 {"kind", IntImm::Int32(static_cast<int>(info.kind))},
                 {"c0", info.c0},
                 {"row_frac", info.row_frac},
                 {"rows", info.rows},
                 {"cols", info.cols},
                 {"outer0", info.outer0},
                 {"outer1", info.outer1},
                 {"c0_axis", IntImm::Int32(static_cast<int>(info.c0_axis))},
                 {"row16_axis",
                  IntImm::Int32(static_cast<int>(info.row16_axis))},
             };
           })
      .def("tl.make_strided_slice", [](const TensorVar &phys_buf, Layout layout,
                                       Array<Range> logical_region) {
        return MakeStridedSlice(phys_buf, layout, logical_region);
      });
}

} // namespace tl
} // namespace tvm
