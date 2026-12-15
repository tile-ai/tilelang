/*!
 * \file parallel_loop_layout_validator.h
 * \brief Validator for parallel loop layout annotations.
 */

#ifndef TVM_TL_TRANSFORM_PARALLEL_LOOP_LAYOUT_VALIDATOR_H_
#define TVM_TL_TRANSFORM_PARALLEL_LOOP_LAYOUT_VALIDATOR_H_

#include <tvm/ffi/cast.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/stmt_functor.h>

#include "../../layout/layout.h"
#include "../../op/utils.h"
#include "../../support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;

/*!
 * \brief Count the number of consecutive nested parallel loops starting from
 *        the given For node.
 * \param op The outermost For node to start counting from.
 * \return The number of consecutive nested parallel loops.
 */
inline int CountNestedParallelLoops(const ForObj *op) {
  int count = 0;
  const ForObj *current = op;
  while (current != nullptr && current->kind == ForKind::kParallel) {
    count++;
    auto next = UnwrapSingleFor(current->body);
    current = next.has_value() ? next.value().get() : nullptr;
  }
  return count;
}

/*!
 * \brief Validator that checks parallel loop layout annotations.
 *
 * Rationale: in TileLang's design, inner loops cannot control their outer
 * loops, while the outermost loop can manage its inner nested region. Hence
 * the layout annotation is placed on the outermost parallel loop so passes
 * can reason about and transform the whole nest from the outside.
 *
 * This validator checks:
 * 1. All parallel loops must have layout annotations (either directly or via
 *    an outer nested parallel loop).
 * 2. For nested parallel loops, only the outermost parallel loop should have
 *    the layout annotation.
 * 3. The layout's InputDim must equal the number of consecutive nested
 *    parallel loops.
 */
class ParallelLoopLayoutValidator : public tirx::StmtExprVisitor {
public:
  using tirx::StmtExprVisitor::Visit;
  using tirx::StmtExprVisitor::Visit_;

  /*!
   * \brief Validate parallel loop layout annotations in the given statement.
   * \param stmt The statement to validate.
   */
  static void Validate(const Stmt &stmt) {
    auto validator = ffi::make_object<ParallelLoopLayoutValidator>();
    validator->Visit(stmt);
  }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
    // Only validate parallel loops
    if (op->kind != ForKind::kParallel) {
      return tirx::StmtExprVisitor::Visit_(op);
    }

    // Check if this parallel loop has a layout annotation
    bool has_layout = op->annotations.count(attr::kParallelLoopLayout) > 0;

    // Count the number of consecutive nested parallel loops
    int nested_count = CountNestedParallelLoops(op);

    if (has_layout) {
      // This is the outermost parallel loop with layout annotation
      auto loop_layout = op->annotations.Get(attr::kParallelLoopLayout)
                             .value()
                             .cast<Fragment>();

      // Validate that layout's InputDim matches the number of nested parallel
      // loops
      int layout_input_dim = static_cast<int>(loop_layout->InputDim());
      ICHECK(layout_input_dim == nested_count)
          << "Layout InputDim mismatch for parallel loop.\n"
          << "Expected: " << nested_count
          << " (number of consecutive nested parallel loops)\n"
          << "Got: " << layout_input_dim << " (layout InputDim)\n"
          << "Loop: " << tvm::ffi::GetRef<For>(op) << "\n"
          << "For nested parallel loops, the layout annotation should be on "
          << "the outermost loop, and its InputDim should equal the total "
          << "number of nested parallel loops.";

      // Validate that inner parallel loops do NOT have layout annotations
      ValidateInnerParallelLoopsNoLayout(op->body, nested_count - 1);

      // Skip visiting inner parallel loops as they are part of this nested
      // structure. Visit the body of the innermost parallel loop instead.
      const ForObj *innermost = op;
      for (int i = 1; i < nested_count; i++) {
        auto next = UnwrapSingleFor(innermost->body);
        ICHECK(next.has_value());
        innermost = next.value().get();
      }
      return Visit(innermost->body);
    } else {
      // This parallel loop doesn't have a layout annotation
      // This is only valid if it's an inner loop of a nested parallel structure
      // But since we process from outermost to innermost, if we reach here
      // without a layout annotation, it's an error.
      LOG(FATAL)
          << "Parallel loop missing layout annotation.\n"
          << "Loop: " << tvm::ffi::GetRef<For>(op) << "\n"
          << "All parallel loops must have a layout annotation after "
          << "LayoutInference pass. For nested parallel loops, the annotation "
          << "should be on the outermost loop.";
      return std::nullopt;
    }
  }

  /*!
   * \brief Validate that inner parallel loops do not have layout annotations.
   * \param body The body to check (should be inner parallel loops).
   * \param remaining_count Number of remaining inner parallel loops to check.
   */
  void ValidateInnerParallelLoopsNoLayout(const SeqStmt &body,
                                          int remaining_count) {
    if (remaining_count <= 0) {
      return;
    }

    auto inner_opt = UnwrapSingleFor(body);
    ICHECK(inner_opt.has_value() &&
           inner_opt.value()->kind == ForKind::kParallel)
        << "Expected inner parallel loop but found: " << body;
    const ForObj *inner_for = inner_opt.value().get();

    ICHECK(!inner_for->annotations.count(attr::kParallelLoopLayout))
        << "Inner parallel loop should NOT have layout annotation.\n"
        << "Loop: " << tvm::ffi::GetRef<For>(inner_for) << "\n"
        << "For nested parallel loops, only the outermost parallel loop "
        << "should have the layout annotation.";

    ValidateInnerParallelLoopsNoLayout(inner_for->body, remaining_count - 1);
  }
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_PARALLEL_LOOP_LAYOUT_VALIDATOR_H_
