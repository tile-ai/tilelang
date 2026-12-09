/*!
 * \file tl/webgpu/op/fill.cc
 * \brief WebGPU implementation for tl.fill lowering.
 */

#include "op/fill.h"

#include "backend/common/op/fill.h"

namespace tvm {
namespace tl {

namespace webgpu {

struct Fill {
  static Stmt Lower(const FillNode &op, const LowerArgs &lower_args,
                    AnalyzerContext *analyzer) {
    return backend::Fill::Lower(op, lower_args, analyzer);
  }
};

} // namespace webgpu

namespace {

bool MatchWebGPUFillTarget(Target target) {
  return target.defined() && target->kind.defined() &&
         target->kind->name == "webgpu";
}

bool RegisterWebGPUFill() {
  RegisterFillImpl(FillImpl{
      "webgpu.Fill",
      MatchWebGPUFillTarget,
      webgpu::Fill::Lower,
  });
  return true;
}

const bool webgpu_fill_registered = RegisterWebGPUFill();

} // namespace

} // namespace tl
} // namespace tvm
