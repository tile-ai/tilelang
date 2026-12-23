/*!
 * \file layout/utils.h
 * \brief Some arith tools for layout & fragment inference
 *
 */

#ifndef TVM_TL_LAYOUT_UTILS_H_
#define TVM_TL_LAYOUT_UTILS_H_

#include <cstdint>
#include <optional>

#include "support/check.h"
#include <tvm/arith/iter_affine_map.h>

#include "layout.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

class NormalizeIterException : public std::exception {
public:
  const char *what() const noexcept override { return msg_.c_str(); }
  NormalizeIterException(const std::string &msg) : msg_(msg) {}

private:
  std::string msg_;
};

/*!
 * \brief Fully evaluate a constant integer expression used by a layout.
 *
 * In addition to ordinary arithmetic, this handles the bitwise and shift
 * builtins that arith::Analyzer does not currently fold for constant operands.
 *
 * \return The integer value, or std::nullopt for an unsupported expression.
 */
std::optional<int64_t> EvaluateConstantInteger(const PrimExpr &expr);

/*!
 * \brief Collect the IterSplit that is not used in expr.
 *
 *  If the expr is (x // 2) and x is in Range(4),
 *  than the result should be (x % 2)
 */
Array<arith::IterSplitExpr>
DivideUnusedIterators(const Array<PrimExpr> &exprs,
                      const Array<IterVar> input_iters,
                      arith::Analyzer *analyzer);

/*!
 * \brief Compress the iterator var, remove the unused part of the var not
 * present in the expr
 *
 *  Returns the compressed IterVar as well as the Updated iter sum expression.
 */
std::pair<PrimExpr, IterVar> CompressIterator(const PrimExpr &expr,
                                              const Array<IterVar> input_iters,
                                              const Var &var,
                                              arith::Analyzer *analyzer);

/*!
 * \brief Convert the iter splits returned by DivideUnusedIterators into
 * flattened expression
 *
 */
PrimExpr MakeFlattenedExpression(const Array<arith::IterSplitExpr> &splits);

/*!
 * \brief Convert an Array of IterVar to a Map object
 *
 */
Map<Var, Range> ToVMap(const Array<IterVar> &ivs);

/*!
 * \brief Convert a Map object to an Array of IterVar
 *
 */
Array<IterVar> ToIterVars(const Map<Var, Range> &vmap);

/*!
 * \brief Compute the fragment layout of a reduction with its axis removed.
 *
 * A one-dimensional input produces shape {1}. Callers can reshape this
 * canonical layout to a keep-dim destination without changing ownership.
 */
Fragment ComputeReducerLayout(const Fragment &src_layout, int dim);

/*!
 * \brief Infer an unreplicated source layout by splitting the reduction axis
 * equally among destination replicas. Return std::nullopt if inference fails.
 */
Optional<Fragment> TryComputeReduceSrcLayout(const Fragment &dst_layout,
                                             const Array<PrimExpr> &src_shape,
                                             int reduce_dim,
                                             DataType src_dtype,
                                             int64_t max_vector_bits);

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
                           arith::Analyzer &analyzer,
                           bool check_forward_index = false);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_LAYOUT_UTILS_H_
