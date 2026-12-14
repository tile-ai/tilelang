/*!
 * \file ascend/op/copy_aicpu.cc
 * \brief Serial global/local copy lowering for AI CPU metadata.
 */
#include "ascend/op/aicpu_utils.h"
#include "op/copy.h"

namespace tvm {
namespace tl {
namespace {

const bool copy_registered = [] {
  RegisterCopyImpl(CopyImpl{"ascend_aicpu.Copy", aicpu::MatchTarget, 100,
                            [](const CopyNode &, const LayoutInferArgs &,
                               InferLevel) { return LayoutMap{}; },
                            [](const CopyNode &op, const LowerArgs &,
                               arith::Analyzer *analyzer) -> Stmt {
                              return aicpu::LowerSerialTileLoops(
                                  op.MakeSIMTLoop(analyzer));
                            }});
  return true;
}();

} // namespace
} // namespace tl
} // namespace tvm
