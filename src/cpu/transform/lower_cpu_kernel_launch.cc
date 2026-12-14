/*!
 * \file lower_cpu_kernel_launch.cc
 * \brief Prepare CPU grid identity and per-launch thread counts.
 */

#include "cpu/op/builtin.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string_view>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

bool IsGridLaunchRegion(const RegionStmtObj *op) {
  if (op == nullptr || !op->op.same_as(region_op::grid_launch())) {
    return false;
  }
  if (!op->args.empty()) {
    if (const auto *tag = op->args[0].as<StringImmObj>()) {
      std::string_view sv(tag->value.data(), tag->value.size());
      return sv.starts_with("blockIdx.");
    }
  }
  if (op->attrs.defined()) {
    if (auto tag_opt = op->attrs->dict.Get("thread_tag")) {
      if (auto tag = tag_opt.value().try_cast<String>()) {
        std::string_view sv(tag.value().data(), tag.value().size());
        return sv.starts_with("blockIdx.");
      }
    }
  }
  return false;
}

// Read only this launch's header, leaving nested launches independent.
class CPULaunchAnnotationExtractor : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  Optional<PrimExpr> NumThreads() const { return num_threads_; }

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) final {
    if (input.as<ExprObj>() != nullptr) {
      return ffi::Unchanged();
    }
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

 private:
  UnchangedOr<Stmt> Mutate_(const ForObj *, InplaceMode) final {
    return ffi::Unchanged();
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (IsGridLaunchRegion(op)) {
      return ffi::Unchanged();
    }
    if (!IsDeviceMainBlock(op)) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    if (!op->attrs.defined()) {
      return ffi::Unchanged();
    }
    auto value = op->attrs->dict.Get(attr::kCPUNumThreads);
    if (!value.has_value()) {
      return ffi::Unchanged();
    }
    int64_t count = 0;
    if (const auto *imm = value.value().as<IntImmObj>()) {
      count = IntImmVal(imm);
    } else {
      count = value.value().cast<int64_t>();
    }
    ICHECK_GT(count, 0) << attr::kCPUNumThreads << " must be positive";
    num_threads_ = IntImm::Int32(count);
    Map<String, Any> new_dict = op->attrs->dict;
    new_dict.erase(attr::kCPUNumThreads);
    return RegionStmt(op->op, op->args, op->body_params,
                      DictAttrs(std::move(new_dict)), op->body, op->result_vars,
                      op->loc);
  }

  Optional<PrimExpr> num_threads_;
};

class CPUKernelLaunchLowerer : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit CPUKernelLaunchLowerer(bool parallel) : parallel_(parallel) {}

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) final {
    if (input.as<ExprObj>() != nullptr) {
      return ffi::Unchanged();
    }
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

 private:
  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (IsGridLaunchRegion(op)) {
      std::vector<RegionStmt> regions;
      RegionStmt cur = GetRef<RegionStmt>(op);
      while (true) {
        regions.push_back(cur);
        if (cur->body->size() == 1) {
          if (const auto *next = cur->body[0].as<RegionStmtObj>();
              IsGridLaunchRegion(next)) {
            cur = GetRef<RegionStmt>(next);
            continue;
          }
        }
        break;
      }

      SeqStmt orig_body = regions.back()->body;
      auto extractor = ffi::make_object<CPULaunchAnnotationExtractor>();
      SeqStmt extracted_body =
          extractor->Mutate(orig_body).ValueOrUnchanged(orig_body);
      SeqStmt body =
          Mutate(extracted_body, inplace_mode).ValueOrUnchanged(extracted_body);
      Optional<PrimExpr> num_threads = extractor->NumThreads();

      if (!parallel_ && !num_threads.has_value() && body.same_as(orig_body)) {
        return ffi::Unchanged();
      }

      for (size_t i = regions.size(); i-- > 0;) {
        const RegionStmt &region = regions[i];
        Map<String, Any> attrs =
            region->attrs.defined() ? region->attrs->dict : Map<String, Any>{};
        if (parallel_ && !attrs.count(attr::kCPUGridDim)) {
          attrs.Set(attr::kCPUGridDim,
                    IntImm::Int32(static_cast<int64_t>(i)));
        }
        if (i == 0 && num_threads.has_value() &&
            !attrs.count(attr::kCPUNumThreads)) {
          attrs.Set(attr::kCPUNumThreads, num_threads.value());
        }
        RegionStmt updated(region->op, region->args, region->body_params,
                           DictAttrs(std::move(attrs)), body,
                           region->result_vars, region->loc);
        if (i == 0) {
          return updated;
        }
        body = SeqStmt({updated}, region->loc);
      }
      return ffi::Unchanged();
    }

    if (IsDeviceMainBlock(op)) {
      // A zero-dimensional launch has no grid loop to receive the metadata.
      auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
      bool mutated_unchanged = mutated.IsUnchanged();
      Stmt block = std::move(mutated).ValueOrUnchanged(GetRef<Stmt>(op));
      auto extractor = ffi::make_object<CPULaunchAnnotationExtractor>();
      auto stripped = extractor->Mutate(block);
      if (mutated_unchanged && stripped.IsUnchanged()) {
        return ffi::Unchanged();
      }
      return std::move(stripped).ValueOrUnchanged(block);
    }

    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  bool parallel_;
};

} // namespace

namespace transform {

tvm::transform::Pass LowerCPUKernelLaunch() {
  auto pass_func = [](tirx::Function func, IRModule mod,
                      tvm::transform::PassContext ctx) -> tirx::Function {
    (void)mod;
    bool parallel = ctx->GetConfig<bool>(kCPUParallel).value_or(false);
    auto lowerer = ffi::make_object<CPUKernelLaunchLowerer>(parallel);
    auto body_res = lowerer->Mutate(
        func->body,
        func.unique() ? ffi::InplaceMode::kAllow : ffi::InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return func;
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0,
                                             "tl.LowerCPUKernelLaunch");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.cpu.transform.LowerCPUKernelLaunch",
                        LowerCPUKernelLaunch);
}

} // namespace transform
} // namespace tl
} // namespace tvm
