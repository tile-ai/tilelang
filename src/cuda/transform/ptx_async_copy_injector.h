#pragma once

#include <tvm/tirx/stmt.h>

namespace tvm {
namespace tl {

struct PTXAsyncCopyInjectResult {
  tvm::tirx::Stmt stmt;
  bool injected_ptx_async_copy{false};
};

struct AsyncCopyCandidateSummary {
  bool may_use_cp_async{false};
  bool has_sync_shared_write{false};
};

/*! \brief Inject PTX cp.async lowering patterns into a statement.
 *
 * This is the statement-level entrypoint used by other transforms to apply the
 * same rewrite as CUDA PTX async-copy passes, but scoped to a region (e.g.,
 * a lowered parallel loop) rather than the whole PrimFunc. Callers decide
 * whether a region should use async-copy lowering before invoking this helper.
 */
PTXAsyncCopyInjectResult
InjectPTXAsyncCopy(const tvm::tirx::Stmt &body,
                   bool async_without_async_commit_wait = false);

/*! \brief Classify shared-memory stores in a pre-lowering SIMT producer stmt.
 *
 * Uses the same zero-fill global-load matcher as PTXAsyncCopyInjector so warp
 * specialization can tell when a SIMT producer contains stores that cannot
 * lower to cp.async (e.g. type conversions or arithmetic) and therefore need a
 * synchronous mbarrier release.
 */
AsyncCopyCandidateSummary
AnalyzeAsyncCopyCandidates(const tvm::tirx::Stmt &stmt,
                           bool enable_async_copy = true);

} // namespace tl
} // namespace tvm
