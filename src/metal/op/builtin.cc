/*!
 * \file tl/metal/op/builtin.cc
 * \brief Registration of Metal-specific TileLang intrinsic Ops.
 */

#include "builtin.h"

#include <tvm/ffi/reflection/enum_def.h>
#include <tvm/runtime/memory_scope.h>

#include "op/builtin_registry.h"

namespace tvm {
namespace tl {

using namespace tirx;

TVM_FFI_STATIC_INIT_BLOCK() {
  using Prop = runtime::MemoryAllocProperty;
  for (const char *name : {"metal.simdgroup", "metal.cooperative_tensor"}) {
    if (!runtime::MemoryScope::IsDefined(name)) {
      ffi::reflection::EnumDef<runtime::MemoryScopeObj>(name).set_attr(
          runtime::attr::kMemoryAllocProperty,
          static_cast<int>(Prop::kSeparateAllocations));
    }
  }
}

TIR_DEFINE_TL_BUILTIN(make_filled_simdgroup_matrix, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(simdgroup_load, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(simdgroup_store, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(simdgroup_multiply_accumulate, CallEffectKind::kOpaque)

TIR_DEFINE_TL_BUILTIN(cooperative_tensor_fill, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(cooperative_tensor_load, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(cooperative_tensor_store, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(cooperative_tensor_multiply_accumulate,
                      CallEffectKind::kOpaque)

} // namespace tl
} // namespace tvm

#undef TIR_DEFINE_TL_BUILTIN
#undef TL_DEFINE_BUILTIN_ACCESSOR
