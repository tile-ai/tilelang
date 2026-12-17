/*!
 * \file tl/cuda/target_utils.h
 * \brief CUDA target attribute helpers.
 */

#ifndef TVM_TL_CUDA_TARGET_UTILS_H_
#define TVM_TL_CUDA_TARGET_UTILS_H_

#include <tvm/ir/type.h>
#include <tvm/target/target.h>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

TL_DLL bool TargetIsCuda(Target target);
TL_DLL bool TargetIsCuTeDSL(Target target);

TL_DLL bool TargetIsVolta(Target target);
TL_DLL bool TargetIsTuring(Target target);
TL_DLL bool TargetIsAmpere(Target target);
TL_DLL bool TargetIsHopper(Target target);
TL_DLL bool TargetIsSm100(Target target);
TL_DLL bool TargetIsSM120(Target target);

TL_DLL bool TargetCudaHasAsyncCopy(Target target);
TL_DLL int TargetCudaGetWarpSize(Target target);
TL_DLL bool TargetHasLdmatrix(Target target);
TL_DLL bool TargetHasStmatrix(Target target, bool is_m16n8 = false);
TL_DLL bool TargetHasTmem(Target target);
TL_DLL bool TargetHasBulkCopy(Target target);
TL_DLL bool TargetSupportsNamedBarrier(Target target);
TL_DLL bool TargetSupportVectorize256(Target target);
TL_DLL bool TargetHasSMVersionGE(Target target, int version);

TL_DLL bool IsCudaVectorizableFP8(PrimType dtype);
TL_DLL bool IsCudaVectorizableCast(PrimType from_ty, PrimType target_ty);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_CUDA_TARGET_UTILS_H_
