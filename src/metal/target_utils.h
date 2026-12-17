/*!
 * \file tl/metal/target_utils.h
 * \brief Metal target attribute helpers.
 */

#ifndef TVM_TL_METAL_TARGET_UTILS_H_
#define TVM_TL_METAL_TARGET_UTILS_H_

#include <tvm/target/target.h>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

TL_DLL bool TargetIsMetal(Target target);
TL_DLL int TargetMetalGetWarpSize(Target target);
TL_DLL bool TargetMetalSupportsMetal4(Target target);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_METAL_TARGET_UTILS_H_
