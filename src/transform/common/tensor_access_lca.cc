/*!
 * \file transform/common/tensor_access_lca.cc
 * \brief Implementation of DetectTensorVarAccessLCA.
 */
#include "transform/common/tensor_access_lca.h"

#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <vector>

namespace tvm {
namespace tl {

namespace {

class TensorVarLCACollector : public tirx::StmtExprVisitor {
public:
  using tirx::StmtExprVisitor::Visit_;

  std::unordered_map<const VarObj *, const StmtObj *>
  Run(const tirx::Function &func) {
    scope_stack_.push_back(nullptr);
    Visit(func->body);
    scope_stack_.pop_back();
    return lca_;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
    Visit(op->begin);
    Visit(op->end);
    Visit(op->step);
    scope_stack_.push_back(op);
    Visit(op->body);
    scope_stack_.pop_back();
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const WhileObj *op) final {
    Visit(op->condition);
    scope_stack_.push_back(op);
    Visit(op->body);
    scope_stack_.pop_back();
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj *op) final {
    Visit(op->condition);
    scope_stack_.push_back(op);
    Visit(op->then_case);
    if (op->else_case.has_value())
      Visit(op->else_case.value());
    scope_stack_.pop_back();
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    for (const Expr &arg : op->args)
      Visit(arg);
    scope_stack_.push_back(op);
    Visit(op->body);
    scope_stack_.pop_back();
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    RecordAccess(op->source);
    return tirx::StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    RecordAccess(op->dest);
    return tirx::StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tirx::tensor_data_ptr_op()) && !op->args.empty()) {
      RecordAccess(op->args[0]);
    }
    return tirx::StmtExprVisitor::Visit_(op);
  }

private:
  void RecordAccess(const Expr &expr) {
    const VarObj *var = expr.as<VarObj>();
    if (var == nullptr)
      return;
    auto it = scope_paths_.find(var);
    if (it == scope_paths_.end()) {
      scope_paths_[var] = scope_stack_;
      lca_[var] = scope_stack_.back();
      return;
    }
    std::vector<const StmtObj *> &common = it->second;
    size_t k = 0;
    size_t limit = std::min(common.size(), scope_stack_.size());
    while (k < limit && common[k] == scope_stack_[k]) {
      ++k;
    }
    common.resize(k);
    lca_[var] = common.empty() ? nullptr : common.back();
  }

  std::vector<const StmtObj *> scope_stack_;
  std::unordered_map<const VarObj *, std::vector<const StmtObj *>> scope_paths_;
  std::unordered_map<const VarObj *, const StmtObj *> lca_;
};

} // namespace

std::unordered_map<const VarObj *, const StmtObj *>
DetectTensorVarAccessLCA(const tirx::Function &func) {
  auto collector = ffi::make_object<TensorVarLCACollector>();
  return collector->Run(func);
}

} // namespace tl
} // namespace tvm
