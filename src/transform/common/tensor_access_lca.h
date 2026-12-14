/*!
 * \file transform/common/tensor_access_lca.h
 * \brief Lowest common ancestor (LCA) statement analysis for TensorVar accesses.
 */
#ifndef TILELANG_TRANSFORM_COMMON_TENSOR_ACCESS_LCA_H_
#define TILELANG_TRANSFORM_COMMON_TENSOR_ACCESS_LCA_H_

#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/tirx/function.h>

#include <unordered_map>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

/*!
 * \brief Compute the lowest common ancestor (LCA) statement of all accesses
 *        to each TensorVar (and its data pointer) in \p func.
 *
 * Returns a map from VarObj* -> const StmtObj* (nullptr when accessed across
 * the entire function body root).
 */
TL_DLL std::unordered_map<const VarObj*, const StmtObj*> DetectTensorVarAccessLCA(
    const tirx::Function& func);

}  // namespace tl
}  // namespace tvm

#endif  // TILELANG_TRANSFORM_COMMON_TENSOR_ACCESS_LCA_H_
