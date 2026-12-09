/*!
 * \file mark_cpu_atomics.cc
 * \brief Mark Functions that call atomic ops, for the CPU parallel-grid pass.
 *
 * Both atomic forms are lowered to plain read-modify-write long before the
 * tail of the CPU pipeline (region forms `tl.tileop.atomic*` inside
 * LowerTileOp, scalar `tl.atomic_*_elem_op` intrinsics by LowerCPUAtomics),
 * so the parallel-grid pass cannot see them anymore. This pass runs before
 * LowerTileOp and tags the function with the ``tl.cpu_had_atomics``
 * attribute when any atomic op call is present; MaterializeCPUParallelGrid
 * refuses to parallelize such kernels — a parallel grid would turn the
 * serial RMW into a data race.
 */

#include "cpu/op/builtin.h"
#include "support/check.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string_view>
#include <utility>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tvm::ffi;

namespace transform {

using namespace tirx::transform;

namespace {

class AtomicCallFinder : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *call) final {
    if (const auto *op = call->op.as<OpObj>()) {
      std::string_view name(op->name.data(), op->name.size());
      if (name.starts_with("tl.atomic") ||
          name.starts_with("tl.tileop.atomic")) {
        found = true;
        return ffi::VisitInterrupt{};
      }
    }
    return StmtExprVisitor::Visit_(call);
  }

  bool found{false};
};

bool HasAtomicCall(const Stmt &body) {
  auto finder = ffi::make_object<AtomicCallFinder>();
  finder->Visit(body);
  return finder->found;
}

} // namespace

tvm::transform::Pass MarkCPUAtomics() {
  auto pass_func = [](tirx::Function func, IRModule mod,
                      tvm::transform::PassContext ctx) -> tirx::Function {
    (void)mod;
    (void)ctx;
    if (HasAtomicCall(func->body)) {
      return WithAttr(std::move(func), attr::kCPUHadAtomics, true);
    }
    return func;
  };
  return CreateFunctionPass(pass_func, 0, "tl.MarkCPUAtomics");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.cpu.transform.MarkCPUAtomics", MarkCPUAtomics);
}

} // namespace transform

} // namespace tl
} // namespace tvm
