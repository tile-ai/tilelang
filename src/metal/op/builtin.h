/*!
 * \file tl/metal/op/builtin.h
 * \brief Metal-specific TileLang intrinsic Ops.
 */

#ifndef TVM_TL_METAL_OP_BUILTIN_H_
#define TVM_TL_METAL_OP_BUILTIN_H_

#include "op/builtin.h"

namespace tvm {
namespace tl {

// Metal simdgroup matrix operations (owned by TileLang on external tvm-tirx).

TL_DLL const Op &make_filled_simdgroup_matrix();
TL_DLL const Op &simdgroup_load();
TL_DLL const Op &simdgroup_store();
TL_DLL const Op &simdgroup_multiply_accumulate();

// Metal cooperative tensor operations.

TL_DLL const Op &cooperative_tensor_fill();
TL_DLL const Op &cooperative_tensor_load();
TL_DLL const Op &cooperative_tensor_store();
TL_DLL const Op &cooperative_tensor_multiply_accumulate();

} // namespace tl
} // namespace tvm

#endif // TVM_TL_METAL_OP_BUILTIN_H_
