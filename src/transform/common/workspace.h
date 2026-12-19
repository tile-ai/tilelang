#ifndef TVM_TL_TRANSFORM_COMMON_WORKSPACE_H_
#define TVM_TL_TRANSFORM_COMMON_WORKSPACE_H_

#include <utility>
#include <vector>

#include "op/operator.h"

namespace tvm::tl {

inline AllocSharedWorkspaceCallback MakeSharedWorkspaceAllocator(
    std::vector<ffi::Array<tirx::Buffer>> &workspace_stack,
    const Target &target, arith::Analyzer *analyzer) {
  return [&workspace_stack, target, analyzer](
             ffi::Array<PrimExpr> shape, DataType dtype, std::string name) {
    ffi::String scope = "shared.dyn";
    if (target->GetTargetDeviceType() == kDLWebGPU) {
      scope = "shared";
      for (size_t i = 0; i < shape.size(); ++i) {
        PrimExpr extent = analyzer->Simplify(shape[i]);
        ICHECK(extent.as<IntImmNode>())
            << "WebGPU shared workspace requires a constant shape, got "
            << shape;
        shape.Set(i, extent);
      }
    }
    tirx::Buffer workspace =
        tirx::decl_buffer(std::move(shape), dtype, std::move(name), scope);
    if (workspace_stack.empty()) {
      workspace_stack.emplace_back();
    }
    workspace_stack.back().push_back(workspace);
    return workspace;
  };
}

} // namespace tvm::tl

#endif
