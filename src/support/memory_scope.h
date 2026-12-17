/*!
 * \file support/memory_scope.h
 * \brief Cached MemoryScope singletons and scope registration helper.
 */
#ifndef TVM_TL_SUPPORT_MEMORY_SCOPE_H_
#define TVM_TL_SUPPORT_MEMORY_SCOPE_H_

#include <tvm/ffi/reflection/enum_def.h>
#include <tvm/runtime/memory_scope.h>

namespace tvm {
namespace tl {
namespace memory_scope {

inline void RegisterIfMissing(const char *name,
                              runtime::MemoryAllocProperty prop) {
  if (!runtime::MemoryScope::IsDefined(name)) {
    ffi::reflection::EnumDef<runtime::MemoryScopeObj>(name).set_attr(
        runtime::attr::kMemoryAllocProperty, static_cast<int>(prop));
  }
}

#define TL_DEFINE_MEMORY_SCOPE_ACCESSOR(FnName, ScopeName)                     \
  inline const runtime::MemoryScope &FnName() {                                \
    static const runtime::MemoryScope kScope =                                 \
        runtime::MemoryScope::Get(ScopeName);                                  \
    return kScope;                                                             \
  }

inline const runtime::MemoryScope &Global() {
  return runtime::MemoryScope::Global();
}

// Built-in tvm-tirx scopes
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(Shared, "shared")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedDyn, "shared.dyn")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(Local, "local")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(Warp, "warp")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(Tmem, "tmem")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(MetalSimdgroup, "metal.simdgroup")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(MetalCooperativeTensor,
                                "metal.cooperative_tensor")

// Backend-neutral TileLang scopes
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(LocalFragment, "local.fragment")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(LocalVar, "local.var")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(LocalReducer, "local.reducer")

// CUDA TileLang scopes (unconditionally registered via cuda/op/builtin.cc)
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedBarrier, "shared.barrier")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedClusterBarrier, "shared.cluster_barrier")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(LocalDescriptor, "local.descriptor")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(LocalDescriptorWgmma, "local.descriptor.wgmma")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(LocalDescriptorTcgen05Smem,
                                "local.descriptor.tcgen05_smem")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(LocalDescriptorTcgen05Instr,
                                "local.descriptor.tcgen05_instr")

} // namespace memory_scope
} // namespace tl
} // namespace tvm

#endif // TVM_TL_SUPPORT_MEMORY_SCOPE_H_
