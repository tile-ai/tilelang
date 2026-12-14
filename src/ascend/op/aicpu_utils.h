/*!
 * \file ascend/op/aicpu_utils.h
 * \brief Shared target matching and serial tile loops for AI CPU metadata.
 */
#ifndef TVM_TL_ASCEND_OP_AICPU_UTILS_H_
#define TVM_TL_ASCEND_OP_AICPU_UTILS_H_

#include <tvm/target/target.h>
#include <tvm/tirx/stmt_functor.h>

namespace tvm {
namespace tl {
namespace aicpu {

inline bool MatchTarget(Target target) {
  return target.defined() && target->kind->name == "ascend_aicpu";
}

// Tile operations expose logical element loops; AI CPU executes them serially.
// LowerNormalCopy must not be used: it plans SIMD/SIMT vector/thread layouts.
class SerialTileLoops : public tirx::StmtExprMutator {
  tirx::Stmt VisitStmt_(const tirx::ForNode *op) final {
    auto loop = Downcast<tirx::For>(tirx::StmtExprMutator::VisitStmt_(op));
    loop.CopyOnWrite()->kind = tirx::ForKind::kSerial;
    return loop;
  }
};

inline tirx::Stmt LowerSerialTileLoops(tirx::Stmt stmt) {
  return SerialTileLoops()(stmt);
}

} // namespace aicpu
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_OP_AICPU_UTILS_H_
