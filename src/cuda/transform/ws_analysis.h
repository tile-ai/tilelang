/*!
 * \file ws_analysis.h
 * \brief Statement analysis shared by the warp-specialization passes.
 */
#pragma once

#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt.h>

#include <optional>
#include <unordered_map>
#include <utility>

#include "layout/layout.h"
#include "op/copy.h"
#include "op/operator.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {

using namespace tirx;

using BufferRemap =
    std::unordered_map<TensorVar, TensorVar, ffi::ObjectPtrHash,
                       ffi::ObjectPtrEqual>;
using BufferLayoutMap =
    std::unordered_map<Var, std::pair<TensorVar, Layout>, ffi::ObjectPtrHash,
                       ffi::ObjectPtrEqual>;

enum class TileStmtKind {
  kTmaProducer,     // TMA load (global->shared tile-op copy)
  kCpAsyncProducer, // tile-op copy selecting cp.async
  kCpAsyncRaw,      // raw ptx_cp_async / commit_group / wait_group statement
  kSimtProducer,    // Non-tile-op SIMT copy: For loop writing shared from global
  kTmaStore,        // TMA bulk store (shared->global tile-op copy)
  kTcgen05Mma,      // tcgen05 GEMM accumulating in tensor memory
  kConsumer,        // Everything else (compute, wgmma, plain copies)
};

/// The Evaluate(Call) inside else-less if / region wrappers, if the statement
/// has that shape.
TL_DLL ffi::Optional<Call> GetEvaluateCallInSimpleWrapper(const Stmt &stmt);

/// Hand-written synchronization or TMA control: barriers, arrives, waits,
/// raw TMA instructions, and block-wide syncs.
TL_DLL bool IsBarrierOrTmaControlCall(const CallObj *call);

/// Classify a tile-op copy as TMA load producer, cp.async producer, TMA
/// store, or consumer using coarse pre-layout checks.
TL_DLL TileStmtKind ClassifyCopy(const CopyNode *copy, Target target);

/// Classify a single statement in a pipeline loop body.
TL_DLL TileStmtKind ClassifyStmt(const Stmt &stmt, Target target);

struct GemmInfo {
  TensorVar accumulator{ffi::UnsafeInit{}};
  int wg_wait{0};
};

/// The accumulator and wg_wait of a dense or sparse gemm tile op;
/// nullopt for any other operator.
TL_DLL std::optional<GemmInfo> GetGemmInfo(const TileOperator &op);

TL_DLL bool IsProducer(TileStmtKind kind);

/// Both the T.ws() language-level region and the compiler-level
/// warp-specialization region.
TL_DLL bool HasManualWarpSpecialization(const Stmt &stmt);

/// Check whether a layout annotation on a shared tensor is compatible with TMA.
TL_DLL bool IsTmaCompatibleLayout(const Layout &layout,
                                  const TensorVar &buffer);

/// Merge one region's "layout_map" annotation into `layouts`, keyed by the
/// tensor var.
TL_DLL void CollectAnnotatedLayouts(const RegionStmt &region,
                                    BufferLayoutMap &layouts);

/// Rewrite every use of a remapped tensor (loads, stores, regions, bare vars)
/// to the replacement.
TL_DLL Stmt RemapBuffers(Stmt stmt, const BufferRemap &remap);

} // namespace tl
} // namespace tvm
