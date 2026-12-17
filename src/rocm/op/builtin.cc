/*!
 * \file tl/rocm/op/builtin.cc
 * \brief Registration of ROCm-specific TileLang intrinsic Ops.
 */

#include "builtin.h"

#include "op/builtin_registry.h"

namespace tvm {
namespace tl {

using namespace tirx;

TIR_DEFINE_TL_BUILTIN(ds_read_tr16_b64, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(ds_read_tr8_b64, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(tvm_mfma, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tvm_mfma_store, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tvm_rdna_wmma, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tvm_rdna_wmma_store, CallEffectKind::kOpaque)

} // namespace tl
} // namespace tvm

#undef TIR_DEFINE_TL_BUILTIN
#undef TL_DEFINE_BUILTIN_ACCESSOR
