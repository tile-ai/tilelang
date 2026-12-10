/*!
 * \file mark_cpu_atomics.cc
 * \brief Mark PrimFuncs that call atomic ops, for the CPU parallel-grid pass.
 *
 * Record serial fallbacks before LowerTileOp and LowerCPUAtomics erase
 * their identity. Native LLVM atomic adds remain visible to grid analysis.
 */

#include "cpu/op/atomic_rmw.h"
#include "cpu/op/builtin.h"
#include "op/atomic_add.h"
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tvm::ffi;

namespace transform {

using namespace tirx::transform;

namespace {

bool HasSerialAtomicCall(const Stmt &body, bool supports_llvm_add) {
  bool found = false;
  PostOrderVisit(body, [&](const ObjectRef &node) {
    if (const auto *call = node.as<CallNode>()) {
      if (const auto *op = call->op.as<OpNode>();
          op && (op->name.find("tl.atomic") == 0 ||
                 op->name.find("tl.tileop.atomic") == 0)) {
        if (supports_llvm_add) {
          if (cpu::MatchLLVMAtomicAdd(*call)) {
            return;
          }
          if (call->op.same_as(AtomicAdd::Get())) {
            AtomicAdd add(call->args, call->annotations);
            if (cpu::SupportsLLVMRegionAtomicAdd(*add.get(), add->dst)) {
              return;
            }
          }
        }
        found = true;
      }
    }
  });
  return found;
}

} // namespace

tvm::transform::Pass MarkCPUAtomics() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    auto target = func->GetAttr<Target>(tvm::attr::kTarget);
    if (HasSerialAtomicCall(
            func->body,
            target && cpu::TargetSupportsLLVMAtomicAdd(target.value()))) {
      return WithAttr(std::move(func), attr::kCPUHadAtomics, Bool(true));
    }
    return func;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.MarkCPUAtomics", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.cpu.transform.MarkCPUAtomics", MarkCPUAtomics);
}

} // namespace transform

} // namespace tl
} // namespace tvm
