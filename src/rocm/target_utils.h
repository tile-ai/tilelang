/*!
 * \file tl/rocm/target_utils.h
 * \brief ROCm target attribute helpers.
 */

#ifndef TVM_TL_ROCM_TARGET_UTILS_H_
#define TVM_TL_ROCM_TARGET_UTILS_H_

#include <tvm/target/target.h>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

TL_DLL bool TargetIsRocm(Target target);
TL_DLL bool TargetIsCDNA(Target target);
TL_DLL bool TargetIsRDNA(Target target);
TL_DLL bool TargetIsGfx950(Target target);
TL_DLL bool TargetIsGfx1200(const Target &target);

TL_DLL bool TargetRocmHasAsyncCopy(Target target);
TL_DLL int TargetRocmGetWarpSize(Target target);
TL_DLL int TargetGetRDNAGeneration(Target target);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_ROCM_TARGET_UTILS_H_
