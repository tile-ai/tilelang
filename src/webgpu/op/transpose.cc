/*!
 * \file tl/webgpu/op/transpose.cc
 * \brief WebGPU implementation for tl.transpose lowering.
 */

#include "op/transpose.h"

#include "backend/common/op/transpose.h"

namespace tvm {
namespace tl {

namespace webgpu {

struct Transpose {
  static Stmt Lower(const TransposeNode &op, const LowerArgs &lower_args,
                    AnalyzerContext *analyzer) {
    return backend::Transpose::Lower(op, lower_args, analyzer);
  }
};

} // namespace webgpu

namespace {

bool MatchWebGPUTransposeTarget(Target target) {
  return target.defined() && target->kind.defined() &&
         target->kind->name == "webgpu";
}

bool RegisterWebGPUTranspose() {
  RegisterTransposeImpl(TransposeImpl{
      "webgpu.Transpose",
      MatchWebGPUTransposeTarget,
      webgpu::Transpose::Lower,
  });
  return true;
}

const bool webgpu_transpose_registered = RegisterWebGPUTranspose();

} // namespace

} // namespace tl
} // namespace tvm
