/*!
 * \file merge_if_stmt.h
 * \brief Merge consecutive If statements with the same condition
 */
#ifndef TVM_TL_TRANSFORM_MERGE_IF_STMT_H_
#define TVM_TL_TRANSFORM_MERGE_IF_STMT_H_

#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

using namespace tirx;

class MergeIfStmtRewriter;

TL_DLL tirx::Function MergeIfStmtSubstitute(tirx::Function& f);

TL_DLL Stmt ApplyMergeIfStmt(Stmt stmt);

}  // namespace tl
}  // namespace tvm

#endif  // TVM_TL_TRANSFORM_MERGE_IF_STMT_H_
