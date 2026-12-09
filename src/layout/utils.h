/*!
 * \file layout/utils.h
 * \brief Some arith tools for layout & fragment inference
 *
 */

#ifndef TVM_TL_LAYOUT_UTILS_H_
#define TVM_TL_LAYOUT_UTILS_H_

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tvm/sym/iter_affine_map.h>

#include "layout.h"
#include "support/analyzer_context.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

class NormalizeIterException : public std::exception {
public:
  const char *what() const noexcept override { return msg_.c_str(); }
  explicit NormalizeIterException(const std::string &msg) : msg_(msg) {}

private:
  std::string msg_;
};

/*!
 * \brief Fully evaluate a constant integer expression used by a layout.
 *
 * In addition to ordinary arithmetic, this handles the bitwise and shift
 * ops that sym::Analyzer may not fold for constant operands.
 *
 * \return The integer value, or std::nullopt for an unsupported expression.
 */
std::optional<int64_t> EvaluateConstantInteger(const PrimExpr &expr);

/*!
 * \brief Collect the IterSplit that is not used in expr.
 *
 *  If the expr is (x // 2) and x is in Range(4),
 *  then the result should be (x % 2)
 */
Array<sym::IterSplitExpr>
DivideUnusedIterators(const Array<PrimExpr> &exprs,
                      const std::vector<std::pair<PrimVar, Range>> &input_iters,
                      AnalyzerContext *analyzer);

/*!
 * \brief Compress the iterator var, remove the unused part of the var not
 * present in the expr.
 *
 * Returns {updated_expr, compressed_var, compressed_range}.
 */
std::tuple<PrimExpr, PrimVar, Range>
CompressIterator(const PrimExpr &expr, const Map<PrimVar, Range> &input_iters,
                 const PrimVar &var, AnalyzerContext *analyzer);

/*!
 * \brief Convert the iter splits returned by DivideUnusedIterators into
 * flattened expression
 *
 */
PrimExpr MakeFlattenedExpression(const Array<sym::IterSplitExpr> &splits);

/*!
 * \brief Convert an ordered list of (PrimVar, Range) pairs to a Map object
 *
 */
Map<PrimVar, Range> ToVMap(const std::vector<std::pair<PrimVar, Range>> &ivs);

/*!
 * \brief Compute the fragment layout of a reduction with its axis removed.
 *
 * A one-dimensional input produces shape {1}. Callers can reshape this
 * canonical layout to a keep-dim destination without changing ownership.
 */
Fragment ComputeReducerLayout(const Fragment &src_layout, int dim);

/*!
 * \brief Check whether the threads that access elements of a smaller fragment
 *        are a subset of the threads that access elements of a larger fragment.
 *
 * This function ensures that if the small fragment's layout corresponds to the
 * loop itself, accessing the large fragment's elements is valid. Additionally,
 * if small is updated to large, the originally valid access remains valid.
 *
 * \param small_frag The smaller fragment to check
 * \param large_frag The larger fragment to check against
 * \param small_frag_indices The indices used to access small_frag
 * \param large_frag_indices The indices used to access large_frag
 * \param analyzer The analyzer for simplification
 * \param check_forward_index Whether to also check physical index equality
 * \return true if small_frag's threads are contained in large_frag's threads
 */
bool ProveFragmentContains(Fragment small_frag, Fragment large_frag,
                           Array<PrimExpr> small_frag_indices,
                           Array<PrimExpr> large_frag_indices,
                           AnalyzerContext &analyzer,
                           bool check_forward_index = false);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_LAYOUT_UTILS_H_
