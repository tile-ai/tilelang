/*!
 * \file loop_vectorize.h
 * \brief A tool to automatically vectorize a for loop
 */

#ifndef TVM_TL_LOOP_VECTORIZE_H_
#define TVM_TL_LOOP_VECTORIZE_H_

#include <tvm/target/target.h>
#include <tvm/tirx/stmt.h>

#include "../op/operator.h"
#include "support/analyzer_context.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {

using namespace tirx;

TL_DLL int MaxVectorLoadBits(const Target &target, bool global_only_access);

TL_DLL ffi::Optional<TensorLoad> ExtractBufferLoadForAtomic(const Expr &expr);

TL_DLL int GetMaxAtomicVectorSize(const PrimType &dtype,
                                  const ffi::String &storage_scope,
                                  const Target &target);

TL_DLL int GetVectorizeSize(const For &loop, const LayoutMap &layout_map = {},
                            bool defer_cast_constraints = true,
                            ffi::Optional<Target> target = std::nullopt);

TL_DLL int GetVectorizeSize(const For &loop, const AnalyzerContext *analyzer,
                            const LayoutMap &layout_map = {},
                            bool defer_cast_constraints = true,
                            ffi::Optional<Target> target = std::nullopt);

TL_DLL For VectorizeLoop(const For &loop, const LayoutMap &layout_map = {},
                         int vectorize_hint = -1,
                         ffi::Optional<Target> target = std::nullopt);

TL_DLL For VectorizeLoop(const For &loop, const AnalyzerContext *analyzer,
                         const LayoutMap &layout_map = {},
                         int vectorize_hint = -1,
                         ffi::Optional<Target> target = std::nullopt);

TL_DLL bool CanProveIndependent(const PrimExpr &expr, Var var,
                                AnalyzerContext *analyzer);

TL_DLL bool IsExprInvariantInVectorBoundary(
    const PrimExpr &expr, const Var &var, const PrimExpr &extent,
    int target_vectorized_size, AnalyzerContext *analyzer,
    const PrimExpr &min = IntImm::Int32(0));

TL_DLL bool IndicesCanVectorize(const PrimExpr &expr, const Var &var,
                                const PrimExpr &extent,
                                int target_vectorized_size,
                                AnalyzerContext *analyzer,
                                bool allow_broadcast = true,
                                const PrimExpr &min = IntImm::Int32(0));

} // namespace tl
} // namespace tvm

#endif // TVM_TL_LOOP_VECTORIZE_H_
