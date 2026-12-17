/*!
 * \file tl/backend/common/op/atomic_simt.h
 * \brief Shared iteration and index mapping for SIMT atomic operations.
 */

#ifndef TVM_TL_BACKEND_COMMON_OP_ATOMIC_SIMT_H_
#define TVM_TL_BACKEND_COMMON_OP_ATOMIC_SIMT_H_

#include <cstddef>
#include <string>

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/optional.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/expr.h>

#include "op/operator.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {
namespace backend {

/*! \brief Validated loop variables and operand indices for a SIMT atomic. */
struct AtomicSIMTIndexMap {
  LoopVarRanges loop_vars;
  ffi::Array<PrimExpr> src_indices;
  ffi::Array<PrimExpr> dst_indices;
};

/*!
 * \brief Build destination-driven loops and validate operand index mappings.
 */
inline AtomicSIMTIndexMap
MakeAtomicSIMTIndexMap(const Op &operation, const TensorRegion &dst,
                       const ffi::Optional<TensorRegion> &src,
                       AnalyzerContext *analyzer) {
  AtomicSIMTIndexMap result;
  for (const Range &range : dst->region) {
    if (prim::IsOne(range->extent)) {
      continue;
    }
    PrimVar var(std::string{static_cast<char>('i' + result.loop_vars.size())},
                range->extent.ty());
    result.loop_vars.emplace_back(
        var, Range::FromMinExtent(MakeZero(var.ty()), range->extent));
  }
  if (result.loop_vars.empty()) {
    PrimVar var("i", PrimType::Int(32));
    result.loop_vars.emplace_back(
        var, Range::FromMinExtent(IntImm::Int32(0), IntImm::Int32(1)));
  }

  auto region_name = [](const TensorRegion &reg) -> ffi::String {
    return reg->source.as_or_throw<tirx::TensorVar>()->name;
  };

  auto make_indices = [&](const TensorRegion &region) {
    const ffi::Array<Range> &ranges = region->region;
    size_t non_unit_dims = 0;
    for (const Range &range : ranges) {
      non_unit_dims += !prim::IsOne(range->extent);
    }

    const size_t num_loop_vars = result.loop_vars.size();
    CHECK(num_loop_vars <= ranges.size() &&
              (non_unit_dims == num_loop_vars ||
               (non_unit_dims == 0 && num_loop_vars == 1)),
          ValueError)
        << "Cannot map atomic region to SIMT loop variables for "
        << operation->name << ": buffer " << region_name(region) << " has "
        << non_unit_dims << " non-unit dimensions, but there are "
        << num_loop_vars << " loop variables; src="
        << (src.has_value() ? region_name(src.value())
                            : ffi::String("<scalar expression>"))
        << ", dst=" << region_name(dst) << ", src_range="
        << (src.has_value() ? src.value()->region : ffi::Array<Range>{})
        << ", dst_range=" << dst->region;

    ffi::Array<PrimExpr> indices;
    size_t idx = 0;
    for (const Range &range : ranges) {
      if (prim::IsOne(range->extent)) {
        indices.push_back(range->begin);
        continue;
      }
      const LoopVarRange &loop = result.loop_vars[idx++];
      CHECK(analyzer->CanProveEqual(range->extent, loop.second->extent),
            ValueError)
          << "Cannot map atomic region to SIMT loop variables for "
          << operation->name << ": buffer " << region_name(region)
          << " has extent " << range->extent
          << " that does not match loop extent " << loop.second->extent
          << "; src="
          << (src.has_value() ? region_name(src.value())
                              : ffi::String("<scalar expression>"))
          << ", dst=" << region_name(dst) << ", src_range="
          << (src.has_value() ? src.value()->region : ffi::Array<Range>{})
          << ", dst_range=" << dst->region;
      indices.push_back(range->begin + loop.first);
    }
    return indices;
  };

  result.dst_indices = make_indices(dst);
  if (src.has_value()) {
    result.src_indices = make_indices(src.value());
  }
  return result;
}

} // namespace backend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_BACKEND_COMMON_OP_ATOMIC_SIMT_H_
