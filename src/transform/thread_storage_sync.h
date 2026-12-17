/*!
 * \file transform/thread_storage_sync.h
 * \brief Shared TileLang thread storage synchronization pass entrypoint.
 */
#ifndef TVM_TL_TRANSFORM_THREAD_STORAGE_SYNC_H_
#define TVM_TL_TRANSFORM_THREAD_STORAGE_SYNC_H_

#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/function.h>

#include <string>
#include <vector>

namespace tvm {
namespace tl {

struct ThreadSyncOptions {
  // When non-empty, run synchronization independently inside each
  // `tl.code_block` region whose `tl.block_name` equals `region_block_name`
  // (e.g., `"SIMT_VF"` on Ascend).
  std::string region_block_name;
  // Whether to lower divergent shared syncs to `tl.sync_thread_partial`.
  bool enable_partial_sync{true};
};

tirx::Function
TileLangThreadSync(tirx::Function func,
                   const std::vector<runtime::MemoryScope> &sync_scopes,
                   const ThreadSyncOptions &opts = {});

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_THREAD_STORAGE_SYNC_H_
