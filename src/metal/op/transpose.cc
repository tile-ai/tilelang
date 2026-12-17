/*!
 * \file tl/metal/op/transpose.cc
 * \brief Metal implementation for tl.transpose lowering.
 */

#include "op/transpose.h"

#include "backend/common/op/transpose.h"
#include "backend/common/target_utils.h"

namespace tvm {
namespace tl {

namespace metal {

struct Transpose {
  static Stmt Lower(const TransposeNode &op, const LowerArgs &lower_args,
                    AnalyzerContext *analyzer) {
    return backend::Transpose::Lower(op, lower_args, analyzer);
  }
};

} // namespace metal

namespace {

bool MatchMetalTransposeTarget(Target target) { return TargetIsMetal(target); }

bool RegisterMetalTranspose() {
  RegisterTransposeImpl(TransposeImpl{
      "metal.Transpose",
      MatchMetalTransposeTarget,
      metal::Transpose::Lower,
  });
  return true;
}

const bool metal_transpose_registered = RegisterMetalTranspose();

} // namespace

} // namespace tl
} // namespace tvm
