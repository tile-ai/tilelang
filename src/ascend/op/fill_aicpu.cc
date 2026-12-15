/*!
 * \file ascend/op/fill_aicpu.cc
 * \brief Serial global/local fill lowering for AI CPU metadata.
 */
#include "ascend/op/aicpu_utils.h"
#include "op/fill.h"

namespace tvm {
namespace tl {
namespace {

const bool fill_registered = [] {
  RegisterFillImpl(FillImpl{"ascend_aicpu.Fill", aicpu::MatchTarget,
                            [](const FillNode &op, const LowerArgs &,
                               arith::Analyzer *analyzer) -> Stmt {
                              // A scalar buffer has one element and needs no
                              // SIMT loop construction.
                              if (op.dst->shape.empty())
                                return BufferStore(op.dst, op.value, {});
                              return aicpu::LowerSerialTileLoops(
                                  op.MakeSIMTLoop(analyzer));
                            }});
  return true;
}();

} // namespace
} // namespace tl
} // namespace tvm
