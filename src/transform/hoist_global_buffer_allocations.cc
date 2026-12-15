/*!
 * \brief Hoist global buffer allocations to the top of the host root region.
 * \file hoist_global_buffer_allocations.cc
 */

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>

#include "../op/utils.h"
#include "common/attr.h"
#include "op/tl_ops.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tirx::transform;

namespace {

bool IsGlobalAllocTensorBind(const Stmt &stmt) {
  if (const auto *bind = stmt.as<BindObj>()) {
    if (const auto *call = bind->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        if (auto tv = bind->var.as<TensorVar>()) {
          return IsGlobalBuffer(tv.value());
        }
      }
    }
  }
  return false;
}

class HostMainBlockFinder : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static bool ContainsHostMainBlock(const Stmt &body) {
    auto finder = ffi::make_object<HostMainBlockFinder>();
    finder->Visit(body);
    return finder->found_;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (IsHostMainBlock(op)) {
      found_ = true;
      return ffi::VisitInterrupt();
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool found_{false};
};

class GlobalBufferAllocationsHoister : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit GlobalBufferAllocationsHoister(bool has_host_main)
      : has_host_main_(has_host_main) {}

  static tirx::Function Apply(tirx::Function func) {
    if (!func.defined()) {
      return func;
    }
    bool has_host_main = HostMainBlockFinder::ContainsHostMainBlock(func->body);
    auto hoister =
        ffi::make_object<GlobalBufferAllocationsHoister>(has_host_main);
    auto body_res = hoister->Mutate(func->body, ffi::InplaceMode::kDisallow);
    SeqStmt new_body = std::move(body_res).ValueOrUnchanged(func->body);
    if (!has_host_main && !hoister->hoisted_global_allocs_.empty()) {
      ffi::Array<Stmt> merged;
      merged.reserve(new_body->seq.size() +
                     hoister->hoisted_global_allocs_.size());
      size_t idx = 0;
      while (idx < new_body->seq.size() &&
             new_body->seq[idx].as<BindObj>() != nullptr) {
        merged.push_back(new_body->seq[idx]);
        ++idx;
      }
      for (const Stmt &alloc_stmt : hoister->hoisted_global_allocs_) {
        merged.push_back(alloc_stmt);
      }
      hoister->hoisted_global_allocs_.clear();
      for (; idx < new_body->seq.size(); ++idx) {
        merged.push_back(new_body->seq[idx]);
      }
      new_body = SeqStmt(std::move(merged), new_body->loc);
    }
    if (!new_body.same_as(func->body)) {
      func.CopyOnWrite()->body = std::move(new_body);
    }
    return func;
  }

private:
  static bool IsDeviceLaunchOrRootRegion(const RegionStmtObj *op) {
    return op->op.same_as(tirx::launch_thread_op()) ||
           op->op.same_as(tl::region_op::grid_launch()) ||
           IsDeviceMainBlock(op);
  }

  bool ShouldHoistFromCurrentScope() const {
    if (has_host_main_) {
      return under_host_main_ && !in_host_main_direct_;
    }
    return in_device_region_;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (has_host_main_ && IsHostMainBlock(op)) {
      bool prev_in_host_direct = in_host_main_direct_;
      bool prev_under_host = under_host_main_;
      in_host_main_direct_ = true;
      under_host_main_ = true;
      auto body_res = Mutate(op->body, inplace_mode);
      in_host_main_direct_ = prev_in_host_direct;
      under_host_main_ = prev_under_host;

      SeqStmt new_body = std::move(body_res).ValueOrUnchanged(op->body);
      if (hoisted_global_allocs_.empty()) {
        if (new_body.same_as(op->body)) {
          return ffi::Unchanged();
        }
        return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                          std::move(new_body), op->result_vars, op->loc);
      }

      // Insert hoisted global allocations right after any leading Bind
      // statements in the host root block so they dominate device blocks while
      // staying after any leading host scalar/buffer declarations.
      ffi::Array<Stmt> merged;
      merged.reserve(new_body->seq.size() + hoisted_global_allocs_.size());
      size_t idx = 0;
      while (idx < new_body->seq.size() &&
             new_body->seq[idx].as<BindObj>() != nullptr) {
        merged.push_back(new_body->seq[idx]);
        ++idx;
      }
      for (const Stmt &alloc_stmt : hoisted_global_allocs_) {
        merged.push_back(alloc_stmt);
      }
      hoisted_global_allocs_.clear();
      for (; idx < new_body->seq.size(); ++idx) {
        merged.push_back(new_body->seq[idx]);
      }
      return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                        SeqStmt(std::move(merged), new_body->loc),
                        op->result_vars, op->loc);
    }

    bool prev_in_host_direct = in_host_main_direct_;
    bool prev_in_device = in_device_region_;
    in_host_main_direct_ = false;
    if (!has_host_main_ && IsDeviceLaunchOrRootRegion(op)) {
      in_device_region_ = true;
    }
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    in_host_main_direct_ = prev_in_host_direct;
    in_device_region_ = prev_in_device;
    return res;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    bool prev = in_host_main_direct_;
    in_host_main_direct_ = false;
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    in_host_main_direct_ = prev;
    return res;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const IfObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    bool prev = in_host_main_direct_;
    in_host_main_direct_ = false;
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    in_host_main_direct_ = prev;
    return res;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const WhileObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    bool prev = in_host_main_direct_;
    in_host_main_direct_ = false;
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    in_host_main_direct_ = prev;
    return res;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (!ShouldHoistFromCurrentScope()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    ffi::Array<Stmt> new_seq;
    new_seq.reserve(op->seq.size());
    bool changed = false;
    for (const Stmt &stmt : op->seq) {
      if (IsGlobalAllocTensorBind(stmt)) {
        hoisted_global_allocs_.push_back(stmt);
        changed = true;
        continue;
      }
      auto res = Mutate(stmt, inplace_mode);
      if (!res.UnchangedOrSameAs(stmt)) {
        changed = true;
      }
      new_seq.push_back(std::move(res).ValueOrUnchanged(stmt));
    }
    if (!changed) {
      return ffi::Unchanged();
    }
    return SeqStmt(std::move(new_seq), op->loc);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    Stmt stmt = ffi::GetRef<Stmt>(op);
    if (ShouldHoistFromCurrentScope() && IsGlobalAllocTensorBind(stmt)) {
      hoisted_global_allocs_.push_back(std::move(stmt));
      return Evaluate(0, op->loc);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  bool has_host_main_{false};
  bool under_host_main_{false};
  bool in_host_main_direct_{false};
  bool in_device_region_{false};
  ffi::Array<Stmt> hoisted_global_allocs_;
};

} // namespace

tirx::Function HoistGlobalBufferAllocations(tirx::Function func) {
  return GlobalBufferAllocationsHoister::Apply(std::move(func));
}

namespace transform {

tvm::transform::Pass HoistGlobalBufferAllocations() {
  auto pass_func = [](tirx::Function f, IRModule m,
                      tvm::transform::PassContext ctx) {
    (void)m;
    (void)ctx;
    return ::tvm::tl::HoistGlobalBufferAllocations(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.HoistGlobalBufferAllocations");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.HoistGlobalBufferAllocations",
                        HoistGlobalBufferAllocations);
}

} // namespace transform

} // namespace tl
} // namespace tvm
