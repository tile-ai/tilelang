/*!
 * \file loop_partition.h
 * \brief Partition parallel loops onto threads
 */

#ifndef TVM_TL_LOOP_PARTITION_H_
#define TVM_TL_LOOP_PARTITION_H_

#include <tvm/target/target.h>
#include <tvm/tirx/stmt.h>

#include "../layout/layout.h"
#include "../op/operator.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {

using namespace tirx;

TL_DLL For PartitionLoop(For op, PrimExpr thread_index,
                         AnalyzerContext *analyzer, const Fragment &loop_layout,
                         bool require_padding_guard = false);

TL_DLL Fragment PlanLoopPartition(const For &op, size_t num_thread,
                                  int vectorize_size);

TL_DLL Fragment PlanLoopPartition(const For &op, int vectorize_size,
                                  const Range &thread_range);

TL_DLL For PragmaUnrollLoop(For stmt);

TL_DLL Stmt LowerParallelLoop(For loop, const Fragment &loop_layout,
                              PrimExpr thread_index,
                              const AnalyzerContext *analyzer,
                              const LayoutMap &layout_map = {},
                              ffi::Optional<PrimExpr> predicate = std::nullopt,
                              bool parallel_loop = true,
                              bool require_padding_guard = false,
                              ffi::Optional<Target> target = std::nullopt);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_LOOP_PARTITION_H_
