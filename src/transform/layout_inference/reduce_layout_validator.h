/*!
 * \file reduce_layout_validator.h
 * \brief Participation checks for reverse reduction layout inference.
 */
#ifndef TVM_TL_TRANSFORM_REDUCE_LAYOUT_VALIDATOR_H_
#define TVM_TL_TRANSFORM_REDUCE_LAYOUT_VALIDATOR_H_

#include "../../op/reduce.h"
#include "../../op/utils.h"
#include "arith/ir_visitor_with_analyzer.h"

#include <unordered_map>
#include <vector>

namespace tvm {
namespace tl {

// Only constructed when ordinary layout inference has failed. Collect the
// participation constraints once, then check each candidate's final layouts.
class ReduceLayoutValidator : private arith::IRVisitorWithAnalyzer {
public:
  ReduceLayoutValidator(const Stmt &body, const Target &target)
      : target_(target), check_(FindReduceFragmentCheck(target)) {
    if (check_) {
      VisitStmt(body);
    }
  }

  // A source inferred by one reduction can also feed a guarded reduction.
  bool CanLower(const std::vector<int> &members,
                const std::vector<TileOperator> &ops,
                const std::vector<ObjectRef> &stmts,
                const std::vector<Range> &bounds,
                const LayoutMap &layouts) const {
    for (int i : members) {
      const auto *op = ops[i].as<ReduceOpNode>();
      if (!op || !IsFragmentBuffer(op->src) || !IsFragmentBuffer(op->dst)) {
        continue;
      }
      if (!check_ || !layouts.count(op->src) || !layouts.count(op->dst)) {
        return false;
      }
      auto it = uniform_calls_.find(stmts[i].get());
      const auto *extent = as_const_int(bounds[i]->extent);
      bool full_block = it != uniform_calls_.end() && is_zero(bounds[i]->min) &&
                        extent && it->second == *extent;
      auto src = layouts[op->src].as<Fragment>();
      if (!src || !check_(*op, src.value(), bounds[i], target_, full_block)) {
        return false;
      }
    }
    return true;
  }

private:
  // Prune divergent scopes so reductions inside them remain unproven.
  bool IsUniform(const PrimExpr &expr) {
    bool uniform = true;
    PostOrderVisit(analyzer_.Simplify(expr), [&](const ObjectRef &node) {
      if ((thread_.defined() && node.same_as(thread_->var)) ||
          node.as<BufferLoadNode>() || node.as<CallNode>()) {
        uniform = false;
      }
    });
    return uniform;
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    if (IsUniform(ExtractRealCondition(op->condition))) {
      IRVisitorWithAnalyzer::VisitStmt_(op);
    }
  }

  void VisitStmt_(const ForNode *op) final {
    if (op->kind != ForKind::kParallel && IsUniform(op->min) &&
        IsUniform(op->extent)) {
      IRVisitorWithAnalyzer::VisitStmt_(op);
    }
  }

  void VisitStmt_(const WhileNode *op) final {
    if (IsUniform(op->condition)) {
      IRVisitorWithAnalyzer::VisitStmt_(op);
    }
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    auto prev = thread_;
    if (op->attr_key == tirx::attr::thread_extent) {
      auto iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "threadIdx.x") {
        thread_ = iv;
      } else if ((iv->thread_tag == "threadIdx.y" ||
                  iv->thread_tag == "threadIdx.z") &&
                 !is_one(op->value)) {
        // AllReduce indexes the workspace by threadIdx.x alone.
        return;
      }
    }
    IRVisitorWithAnalyzer::VisitStmt_(op);
    thread_ = prev;
  }

  void VisitExpr_(const CallNode *op) final {
    if (thread_.defined() && op->op.same_as(ReduceOp::Get())) {
      if (const auto *extent = as_const_int(thread_->dom->extent)) {
        uniform_calls_.emplace(op, *extent);
      }
    }
  }

  Target target_;
  ReduceFragmentCheck check_;
  IterVar thread_;
  std::unordered_map<const Object *, int64_t> uniform_calls_;
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_REDUCE_LAYOUT_VALIDATOR_H_
