/*!
 * \file assume.h
 * \brief Utils on assume statements.
 */

#ifndef TVM_TL_TRANSFORM_COMMON_ASSUME_H_
#define TVM_TL_TRANSFORM_COMMON_ASSUME_H_

#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/location.h>
#include <tvm/ir/stmt.h>

#include <optional>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

// Get the expression inside an unlowered evaluate-form assume statement
// (`Evaluate(Call(prim::assume_op(), {cond}))`), if any.
TL_DLL std::optional<PrimExpr> GetAssumeExprInEvaluateForm(const Stmt& stmt);

// Check if a statement is an unlowered evaluate-form assume statement.
TL_DLL bool IsAssumeInEvaluateForm(const Stmt& stmt);

// Get the expression inside a lowered scope-wide assume_always statement
// (`Evaluate(Call(tirx::assume_always_op(), {cond}))`), if any.
TL_DLL std::optional<PrimExpr> GetAssumeAlwaysExpr(const Stmt& stmt);

// Check if a statement is a lowered scope-wide assume_always statement.
TL_DLL bool IsAssumeAlwaysStmt(const Stmt& stmt);

// Build a lowered scope-wide `Evaluate(Call(tirx::assume_always_op(), {cond}, attrs))`
// statement with optional runtime-check marker and diagnostic message.
TL_DLL Stmt MakeAssumeAlwaysStmt(PrimExpr cond, bool requires_runtime_check = false,
                                 ffi::Optional<ffi::String> message = std::nullopt,
                                 Location loc = UnknownLoc());

// Check whether a `tirx::assume_always_op()` call carries the TileLang runtime-check marker.
TL_DLL bool AssumeRequiresRuntimeCheck(const CallObj* call);

// Extract the optional diagnostic message attached to an `assume_always` call.
TL_DLL ffi::Optional<ffi::String> GetAssumeMessage(const CallObj* call);

}  // namespace tl
}  // namespace tvm

#endif  // TVM_TL_TRANSFORM_COMMON_ASSUME_H_
