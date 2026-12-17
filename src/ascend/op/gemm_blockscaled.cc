/*!
 * \file tl/ascend/op/gemm_blockscaled.cc
 * \brief Ascend instruction selection for block-scaled GEMM.
 */

#include "op/gemm_blockscaled.h"

#include "ascend/op/utils.h"
#include "backend/common/target_utils.h"
#include "support/analyzer_context.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace ffi;
using namespace tirx;

void ValidateL0SFGemm(const GemmBlockScaled &gemm, const L0SFBindings &bindings,
                      AnalyzerContext *analyzer) {
  auto validate = [&](const TensorRegion &data, const TensorRegion &sf,
                      bool transpose, bool is_a) {
    TensorVar data_tv = data->source.as_or_throw<TensorVar>();
    TensorVar sf_tv = sf->source.as_or_throw<TensorVar>();
    if (IsL1Buffer(data_tv)) {
      ICHECK(IsL1Buffer(sf_tv))
          << "L1 gemm_blockscaled requires L1 scale operands";
      return;
    }
    ICHECK(is_a ? IsL0ABuffer(data_tv) : IsL0BBuffer(data_tv))
        << "gemm_blockscaled requires L0A/L0B data operands";
    ICHECK(is_a ? IsL0ASFBuffer(sf_tv) : IsL0BSFBuffer(sf_tv))
        << "gemm_blockscaled requires the matching L0A/L0B SF scope for "
        << data_tv->name;
    auto bound = bindings.Get(sf_tv);
    ICHECK(bound.has_value())
        << "L0 SF " << sf_tv->name
        << " has no allocation binding; use alloc_l0a_sf/alloc_l0b_sf";
    ICHECK(bound.value().same_as(data_tv))
        << "L0 SF " << sf_tv->name << " is bound to " << bound.value()->name
        << ", but gemm_blockscaled consumes " << data_tv->name;
    size_t rank = data->region.size();
    ICHECK_GE(rank, 2U);
    ICHECK_EQ(sf->region.size(), rank)
        << "L0 SF and data must have matching leading dimensions";
    for (size_t i = 0; i + 2 < rank; ++i) {
      ICHECK(analyzer->CanProveEqual(data->region[i]->begin,
                                     sf->region[i]->begin) &&
             analyzer->CanProveEqual(data->region[i]->extent,
                                     MakeOne(data->region[i]->extent.ty())) &&
             analyzer->CanProveEqual(sf->region[i]->extent,
                                     MakeOne(sf->region[i]->extent.ty())))
          << "L0 SF " << sf_tv->name
          << " and data must select the same leading index on axis " << i;
    }
    for (size_t i = rank - 2; i < rank; ++i) {
      ICHECK(analyzer->CanProveEqual(sf->region[i]->begin,
                                     MakeZero(sf->region[i]->begin.ty())))
          << "Compact L0 SF regions require zero-origin trailing dimensions";
    }
    int bits = sf_tv.dtype().bits();
    ICHECK((bits == 8 || bits == 16) && sf_tv.dtype().lanes() == 1)
        << "L0 SF storage must contain 8-bit scales or 16-bit scale pairs";
    PrimExpr mn = data->region[rank - (transpose ? 1 : 2)]->extent;
    PrimExpr k = data->region[rank - (transpose ? 2 : 1)]->extent;
    ICHECK(analyzer->CanProve(sf->region[rank - 2]->extent >= mn))
        << "L0 SF region must cover the data operand's MN extent";
    ICHECK(analyzer->CanProveEqual(
        sf->region[rank - 1]->extent *
            MakeConst(sf->region[rank - 1]->extent.ty(), 4 * bits),
        k))
        << "L0 SF region must match the compact data K extent (one scale "
           "per 32 K elements); slice both operands consistently";
  };
  validate(gemm->aRegion_, gemm->sfaRegion_, gemm->transA_, true);
  validate(gemm->bRegion_, gemm->sfbRegion_, !gemm->transB_, false);
}

namespace ascend {
namespace {

// Instruction key resolved by the Python registry
// (tilelang/ascend/op/gemm/__init__.py) to GemmMADBlockScaled.
constexpr const char *kAscendMADBlockScaled = "ascend.mad.blockscaled";

String SelectBlockScaledGemmInst(const GemmBlockScaled &op, int block_size,
                                 const Target &target) {
  (void)op;
  (void)block_size;
  (void)target;
  return kAscendMADBlockScaled;
}

} // namespace
} // namespace ascend

namespace {

bool MatchAscendGemmBlockScaledTarget(Target target) {
  return TargetIsAscend(target);
}

bool RegisterAscendGemmBlockScaled() {
  RegisterGemmBlockScaledImpl(GemmBlockScaledImpl{
      "ascend.GemmBlockScaled",
      MatchAscendGemmBlockScaledTarget,
      ascend::SelectBlockScaledGemmInst,
  });
  return true;
}

const bool ascend_gemm_blockscaled_registered = RegisterAscendGemmBlockScaled();

} // namespace

} // namespace tl
} // namespace tvm
