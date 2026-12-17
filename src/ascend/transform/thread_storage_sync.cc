/*!
 * \file ascend/transform/thread_storage_sync.cc
 * \brief Ascend SIMT_VF thread storage synchronization pass adapter.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/module.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/transform.h>

#include <string>
#include <string_view>
#include <vector>

#include "op/builtin.h"
#include "transform/thread_storage_sync.h"

namespace tvm {
namespace tl {
namespace transform {

namespace {

bool IsGlobalScope(const runtime::MemoryScope &scope) {
  std::string_view name(scope.name().data(), scope.name().size());
  return name == "global" || name.rfind("global.", 0) == 0;
}

} // namespace

tvm::transform::Pass AscendThreadSync(const ffi::String &storage_scope) {
  runtime::MemoryScope sync_scope = runtime::MemoryScope::Get(storage_scope);
  std::vector<runtime::MemoryScope> sync_scopes;
  if (!IsGlobalScope(sync_scope)) {
    sync_scopes.push_back(std::move(sync_scope));
  }
  auto pass_func =
      [sync_scopes = std::move(sync_scopes)](tirx::Function f, IRModule m,
                                             tvm::transform::PassContext ctx) {
        (void)m;
        if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
          return f;
        }
        bool disable_syncthreads =
            ctx->GetConfig<bool>(kDisableThreadStorageSync).value_or(false);
        if (disable_syncthreads) {
          return f;
        }
        ThreadSyncOptions opts;
        opts.region_block_name = "SIMT_VF";
        opts.enable_partial_sync = false;
        return tl::TileLangThreadSync(std::move(f), sync_scopes, opts);
      };
  return tirx::transform::CreateFunctionPass(pass_func, 0,
                                             "tl.AscendThreadSync");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = ffi::reflection;
  refl::GlobalDef().def("tl.transform.AscendThreadSync", AscendThreadSync);
}

} // namespace transform
} // namespace tl
} // namespace tvm
