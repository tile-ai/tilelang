/*!
 * \file layout/utils.cc
 * \brief Some arith tools for layout & fragment inference
 *
 */

#include "utils.h"

#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/sym/iter_affine_map.h>
#include <tvm/tirx/stmt_functor.h>

#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
using namespace sym;

Fragment ComputeReducerLayout(const Fragment &src_layout, int dim) {
  ICHECK_GE(dim, 0) << "ReduceOp: reduction axis must be non-negative";
  ICHECK_LT(dim, src_layout->InputDim())
      << "ReduceOp: reduction axis exceeds the source layout rank";
  PrimExpr src_rep_extent = src_layout->ReplicateExtent();
  PrimExpr reduce_extent = src_layout->InputShape()[dim];
  Array<PrimExpr> shape = src_layout->InputShape();
  shape.erase(shape.begin() + dim);
  Array<PrimVar> vars = MakeLayoutVars(shape.empty() ? 1 : shape.size());
  PrimVar rep = MakeReplicateVar();
  Array<PrimExpr> fwd;
  for (size_t i = 0; i + 1 < src_layout->InputDim(); ++i) {
    fwd.push_back(vars[i]);
  }
  fwd.insert(fwd.begin() + dim, prim::FloorMod(rep, reduce_extent));
  PrimExpr thread =
      src_layout->ForwardThread(fwd, prim::FloorDiv(rep, reduce_extent));

  if (shape.empty()) {
    shape.push_back(1);
  }
  return Fragment(shape, vars, {}, thread, reduce_extent * src_rep_extent, rep)
      ->CondenseReplicateVar()
      ->BindThreadRange(src_layout->ThreadRange());
}

std::optional<int64_t> EvaluateConstantInteger(const PrimExpr &expr) {
  if (auto constant = AsConstInt(expr)) {
    return *constant;
  }

  // Floored division/modulo (rounds toward -inf), matching FloorDiv/FloorMod.
  auto floor_div = [](int64_t lhs, int64_t rhs) {
    int64_t quotient = lhs / rhs;
    int64_t remainder = lhs % rhs;
    return quotient -
           ((remainder != 0) && ((remainder < 0) != (rhs < 0)) ? 1 : 0);
  };
  auto floor_mod = [&](int64_t lhs, int64_t rhs) {
    return lhs - floor_div(lhs, rhs) * rhs;
  };

  if (const auto *op = expr.as<prim::AddObj>()) {
    auto lhs = EvaluateConstantInteger(op->a);
    auto rhs = EvaluateConstantInteger(op->b);
    if (lhs && rhs) {
      return *lhs + *rhs;
    }
  } else if (const auto *op = expr.as<prim::SubObj>()) {
    auto lhs = EvaluateConstantInteger(op->a);
    auto rhs = EvaluateConstantInteger(op->b);
    if (lhs && rhs) {
      return *lhs - *rhs;
    }
  } else if (const auto *op = expr.as<prim::MulObj>()) {
    auto lhs = EvaluateConstantInteger(op->a);
    auto rhs = EvaluateConstantInteger(op->b);
    if (lhs && rhs) {
      return *lhs * *rhs;
    }
  } else if (const auto *op = expr.as<prim::FloorDivObj>()) {
    auto lhs = EvaluateConstantInteger(op->a);
    auto rhs = EvaluateConstantInteger(op->b);
    if (lhs && rhs && *rhs != 0) {
      return floor_div(*lhs, *rhs);
    }
  } else if (const auto *op = expr.as<prim::FloorModObj>()) {
    auto lhs = EvaluateConstantInteger(op->a);
    auto rhs = EvaluateConstantInteger(op->b);
    if (lhs && rhs && *rhs != 0) {
      return floor_mod(*lhs, *rhs);
    }
  } else if (const auto *op = expr.as<prim::BitwiseXorObj>()) {
    auto lhs = EvaluateConstantInteger(op->a);
    auto rhs = EvaluateConstantInteger(op->b);
    if (lhs && rhs) {
      return *lhs ^ *rhs;
    }
  } else if (const auto *op = expr.as<prim::BitwiseAndObj>()) {
    auto lhs = EvaluateConstantInteger(op->a);
    auto rhs = EvaluateConstantInteger(op->b);
    if (lhs && rhs) {
      return *lhs & *rhs;
    }
  } else if (const auto *op = expr.as<prim::BitwiseOrObj>()) {
    auto lhs = EvaluateConstantInteger(op->a);
    auto rhs = EvaluateConstantInteger(op->b);
    if (lhs && rhs) {
      return *lhs | *rhs;
    }
  } else if (const auto *op = expr.as<prim::LShiftObj>()) {
    auto lhs = EvaluateConstantInteger(op->a);
    auto rhs = EvaluateConstantInteger(op->b);
    if (lhs && rhs) {
      ICHECK(*rhs >= 0 && *rhs < 64);
      return *lhs << *rhs;
    }
  } else if (const auto *op = expr.as<prim::RShiftObj>()) {
    auto lhs = EvaluateConstantInteger(op->a);
    auto rhs = EvaluateConstantInteger(op->b);
    if (lhs && rhs) {
      ICHECK(*rhs >= 0 && *rhs < 64);
      return *lhs >> *rhs;
    }
  } else if (const auto *op = expr.as<prim::BitwiseNotObj>()) {
    if (auto value = EvaluateConstantInteger(op->a)) {
      return ~*value;
    }
  }
  return std::nullopt;
}

bool CanProveDivisible(const PrimExpr &lhs, const PrimExpr &rhs) {
  auto clhs = AsConstInt(lhs);
  auto crhs = AsConstInt(rhs);
  if (crhs && *crhs == 0) {
    return false;
  } else if (clhs && crhs) {
    return *clhs % *crhs == 0;
  }

  return false;
}

/*!
 * \brief Collector that collects the outgoing split reference of each IterMark.
 *
 *  These out-going splits can then be used to check if the iterators are
 * independent.
 */
class IterMarkSplitCollector {
public:
  // mark all IterMarks that are visited.
  std::unordered_set<IterMark, ObjectPtrHash, ObjectPtrEqual> visited_;
  // each iter mark to its outgoing splits that are referenced.
  std::unordered_map<IterMark, std::vector<IterSplitExpr>, ObjectPtrHash,
                     ObjectPtrEqual>
      mark2splits_;
  /*!
   * \brief Collect all mark2splits recursively from indices.
   * \param indices The iterator of interest.
   */
  void Collect(const Array<IterSumExpr> &indices) {
    for (IterSumExpr sum_expr : indices) {
      for (IterSplitExpr split : sum_expr->args) {
        this->CollectInternal(split->source);
        mark2splits_[split->source].push_back(split);
      }
    }
  }

  void CollectInternal(const IterMark &mark) {
    if (visited_.count(mark))
      return;
    visited_.insert(mark);
    if (auto *op = mark->source.as<IterSumExprObj>()) {
      for (IterSplitExpr split : op->args) {
        this->CollectInternal(split->source);
        mark2splits_[split->source].push_back(split);
      }
    }
  }
};

Array<IterSplitExpr> get_unused_iters(const IterMark &mark,
                                      const std::vector<IterSplitExpr> &splits,
                                      AnalyzerContext *analyzer) {
  PrimExpr expected_lower_factor = MakeConst(mark->source.ty(), 1);
  std::vector<bool> used(splits.size(), false);
  std::vector<IterSplitExpr> results;
  size_t i = 0;
  for (; i < splits.size();) {
    size_t j = 0;
    size_t lowest = splits.size();
    for (; j < splits.size(); ++j) {
      if (used[j])
        continue;
      if (!used[j] && analyzer->CanProveEqual(splits[j]->lower_factor,
                                              expected_lower_factor)) {
        break;
      }
      if (lowest == splits.size() ||
          CanProveDivisible(splits[lowest]->lower_factor,
                            splits[j]->lower_factor)) {
        lowest = j;
      }
    }
    if (j == splits.size()) {
      ICHECK(lowest != splits.size());
      ICHECK(CanProveDivisible(splits[lowest]->lower_factor,
                               expected_lower_factor))
          << " Cannot prove divisible for " << splits[lowest]->lower_factor
          << " and " << expected_lower_factor;
      results.emplace_back(
          mark, expected_lower_factor,
          analyzer->Simplify(prim::FloorDiv(splits[lowest]->lower_factor,
                                            expected_lower_factor)),
          MakeConst(mark->source.ty(), 1));
      expected_lower_factor = splits[lowest]->lower_factor;
    } else {
      used[j] = true;
      i++;
      expected_lower_factor =
          analyzer->Simplify(splits[j]->lower_factor * splits[j]->extent);
    }
  }
  // Iter split normalization may over-approximate the original mark span.
  // Treat over-coverage as fully covered instead of synthesizing a zero-extent
  // leftover iterator, which later normalizes into division by zero.
  bool covers_full_iter =
      analyzer->CanProveEqual(expected_lower_factor, mark->extent) ||
      analyzer->CanProve(expected_lower_factor > mark->extent);
  if (!covers_full_iter) {
    results.emplace_back(
        mark, expected_lower_factor,
        analyzer->Simplify(prim::FloorDiv(mark->extent, expected_lower_factor)),
        MakeConst(mark->source.ty(), 1));
  }
  return results;
}

struct IterExprPP {
  Map<String, PrimExpr> marks;
  std::string data;

  explicit IterExprPP(const PrimExpr &expr) { data = Visit(expr); }

  explicit IterExprPP(const IterMark &mark) { data = Visit_(mark.get()); }

  std::string Visit(const PrimExpr &expr) {
    if (auto *sum = expr.as<IterSumExprObj>()) {
      return Visit_(sum);
    } else if (auto *split = expr.as<IterSplitExprObj>()) {
      return Visit_(split);
    } else if (auto *var = expr.as<VarObj>()) {
      return std::string(var->name);
    } else {
      std::stringstream ss;
      ss << "<UNKNOWN: " << expr << ">";
      return ss.str();
    }
  }

  std::string Visit_(const IterMarkObj *op) {
    std::stringstream ss;
    ss << "(";
    ss << Visit(op->source);
    ss << ")";
    auto res = ss.str();
    marks.Set(res, op->extent);
    return res;
  }

  std::string Visit_(const IterSumExprObj *op) {
    std::stringstream ss;
    bool first = true;
    for (const auto &arg : op->args) {
      if (!first) {
        ss << " + ";
      } else {
        first = false;
      }
      ss << Visit_(arg.get());
    }
    return ss.str();
  }

  std::string Visit_(const IterSplitExprObj *op) {
    std::stringstream ss;
    ss << Visit_(op->source.get());
    if (!prim::IsOne(op->lower_factor)) {
      ss << " / " << op->lower_factor;
    }
    ss << " % " << op->extent;
    if (!prim::IsOne(op->scale)) {
      ss << " * " << op->scale;
    }
    return ss.str();
  }

  friend std::ostream &operator<<(std::ostream &os, const IterExprPP &pp) {
    os << "IterExpr(\n";
    os << "  expr=" << pp.data << "\n";
    os << "  iter_mark_extents=";
    if (pp.marks.empty()) {
      os << "{}\n";
    } else {
      os << "{\n";
      for (const auto &[k, v] : pp.marks) {
        os << "    " << k << ": " << v << ",\n";
      }
      os << "  }\n";
    }
    os << ")";
    return os;
  }
};

// Heuristic: detect per-iterator gaps ("unused" pieces) even when the iterator
// appears in fused forms across multiple index expressions. We first normalize
// every index into IterSumExpr, collect all splits per source Var, then
// consolidate them to avoid misclassifying a used split as unused.
Array<IterSplitExpr>
DivideUnusedIterators(const Array<PrimExpr> &exprs,
                      const std::vector<std::pair<PrimVar, Range>> &input_iters,
                      AnalyzerContext *analyzer) {
  Map<PrimVar, Range> vmap = ToVMap(input_iters);
  auto iter_sum = exprs.Map([&](const PrimExpr &e) {
    return NormalizeToIterSum(e, vmap, analyzer->RawAnalyzer());
  });
  IterMarkSplitCollector collector;
  collector.Collect(iter_sum);

  std::unordered_map<IterMark, std::vector<IterSplitExpr>, StructuralHash,
                     StructuralEqual>
      mark_splits;
  std::vector<IterMark> mark_order;

  // Step. 1: force add all input_iters to marks (some may not appear in
  // collector)
  for (const auto &[var, range] : input_iters) {
    IterMark mark(var, range->extent);
    mark_splits[mark] = {};
    mark_order.push_back(mark);
  }

  // Step. 2: add all collected marks and their splits
  for (const auto &mark : collector.visited_) {
    if (!mark_splits.count(mark)) {
      mark_splits[mark] = {};
      mark_order.push_back(mark);
    }
    for (const auto &splits : collector.mark2splits_[mark]) {
      mark_splits[mark].push_back(splits);
    }
  }

  Array<IterSplitExpr> results;
  // Step. 3: process marks in order and collect complement
  for (const auto &mark : mark_order) {
    const auto &existing_splits = mark_splits.at(mark);
    auto complement_splits = get_unused_iters(mark, existing_splits, analyzer);
    results.insert(results.end(), complement_splits.rbegin(),
                   complement_splits.rend());
  }

  return results;
}

PrimExpr MakeFlattenedExpression(const Array<sym::IterSplitExpr> &splits) {
  Array<sym::IterSplitExpr> lists;
  PrimExpr scale = 1;
  for (int i = static_cast<int>(splits.size()) - 1; i >= 0; i--) {
    auto scaled_split = sym::IterSplitExpr(
        splits[i]->source, splits[i]->lower_factor, splits[i]->extent, scale);
    lists.push_back(scaled_split);
    scale *= splits[i]->extent;
  }
  return sym::NormalizeIterMapToExpr(sym::IterSumExpr(lists, 0));
}

class IterSumMutator {
public:
  explicit IterSumMutator(const Map<IterSplitExpr, IterSplitExpr> &replace_map)
      : replace_map_(replace_map) {}

  IterSumExpr Mutate(const IterSumExpr &iter_sum) {
    Array<IterSplitExpr> args;
    for (const auto &split : iter_sum->args) {
      if (replace_map_.count(split)) {
        args.push_back(replace_map_[split]);
      } else {
        auto split_ = IterSplitExpr(Mutate(split->source), split->lower_factor,
                                    split->extent, split->scale);
        args.push_back(split_);
      }
    }
    return IterSumExpr(args, iter_sum->base);
  }

  IterMark Mutate(const IterMark &mark) {
    if (auto *op = mark->source.as<IterSumExprObj>()) {
      return IterMark(Mutate(GetRef<IterSumExpr>(op)), mark->extent);
    } else {
      return mark;
    }
  }

private:
  Map<IterSplitExpr, IterSplitExpr> replace_map_;
};

std::tuple<PrimExpr, PrimVar, Range>
CompressIterator(const PrimExpr &expr, const Map<PrimVar, Range> &input_iters,
                 const PrimVar &var, AnalyzerContext *analyzer) {
  auto iter_sum =
      sym::NormalizeToIterSum(expr, input_iters, analyzer->RawAnalyzer());
  IterMarkSplitCollector collector;
  collector.Collect({iter_sum});
  Optional<IterMark> mark;
  for (const IterMark &m : collector.visited_) {
    if (const auto *v = m->source.as<VarObj>(); v && v == var.get()) {
      mark = m;
      break;
    }
  }
  std::vector<sym::IterSplitExpr> splits;
  if (mark.has_value()) {
    splits = collector.mark2splits_[mark.value()];
  }

  PrimExpr extent = 1;
  for (const auto &split : splits) {
    extent *= split->extent;
  }
  extent = analyzer->Simplify(extent);

  PrimVar new_var(var->name, var.ty());
  Range new_range(0, extent);
  IterMark new_mark(new_var, extent);
  PrimExpr scale = 1;
  Map<IterSplitExpr, IterSplitExpr> replace_map;
  for (const auto &split : splits) {
    auto rescaled =
        sym::IterSplitExpr(new_mark, scale, split->extent, split->scale);
    replace_map.Set(split, rescaled);
    scale *= split->extent;
  }

  IterSumMutator mutator(replace_map);
  PrimExpr replaced =
      analyzer->Simplify(NormalizeIterMapToExpr(mutator.Mutate(iter_sum)));

  return {replaced, new_var, new_range};
}

Map<PrimVar, Range> ToVMap(const std::vector<std::pair<PrimVar, Range>> &ivs) {
  Map<PrimVar, Range> result;
  for (const auto &[var, range] : ivs) {
    result.Set(var, range);
  }
  return result;
}

// ProveFragmentContains checks whether the threads that access elements of a
// smaller fragment (small_frag) are a subset of the threads that access
// elements of a larger fragment (large_frag) for any given loop index. This
// function ensures that if the small fragment's layout corresponds to the loop
// itself, accessing the large fragment's elements is valid. Additionally, if
// small is updated to large, the originally valid access remains valid. The
// proof is performed by:
//
// 1. Defining a variable `rep_small` to represent the replicate index of the
//    small fragment that is being checked.
// 2. Using the `small_frag_indices` and `rep_small` to derive the thread
//    accessing the element in the small fragment.
// 3. Using `large_frag_indices` to derive the physical index of the large
//    fragment along with the thread information, and then feeding these into
//    the inverse of the large fragment to obtain the logical index and
//    replicate index.
// 4. Verifying the mapping by checking whether the computed thread using the
//    inverse layout corresponds to the original thread calculated for the small
//    fragment. If they don't match, this indicates that the inverse layout's
//    domain does not include the thread and thus the access is invalid.
// Thanks @huanqicao for contributing this algorithm.
bool ProveFragmentContains(Fragment small_frag, Fragment large_frag,
                           Array<PrimExpr> small_frag_indices,
                           Array<PrimExpr> large_frag_indices,
                           AnalyzerContext &analyzer,
                           bool check_forward_index) {
  // When check_forward_index is true, verify that the physical indices
  // (forward index) of both fragments are equal. This is required when
  // validating loop layout against buffer fragment, as code generation
  // needs to correctly derive buffer physical indices from loop layout.
  bool large_physical_is_fully_replicated = large_frag->IsCompletedReplicated();
  if (large_physical_is_fully_replicated) {
    return true; // fully replicated fragments are always compatible
  }

  if (check_forward_index) {
    auto small_physical = small_frag->Forward(small_frag_indices);
    auto large_physical = large_frag->Forward(large_frag_indices);
    // Dimension mismatch means they are not equal.
    if (small_physical.size() != large_physical.size()) {
      return false;
    }
    // Check each physical index component for equality.
    for (size_t i = 0; i < small_physical.size(); i++) {
      auto diff = analyzer.Simplify(small_physical[i] - large_physical[i]);
      if (!analyzer.CanProve(diff == MakeZero(diff.ty()))) {
        return false;
      }
    }
  }

  auto scope = analyzer.WithScope();
  PrimVar rep_small("__checking_frag_contains_rep",
                    small_frag->ReplicateExtent().ty());
  analyzer.Bind(rep_small,
                Range(MakeZero(small_frag->ReplicateExtent().ty()),
                      small_frag->ReplicateExtent()),
                true); // Bind the replicate extent of small_frag.
  // Derive thread for small_frag.
  auto thread = small_frag->ForwardThread(small_frag_indices, rep_small);

  // Get physical index and thread for large_frag.
  auto large_frag_physical_and_thread = large_frag->Forward(large_frag_indices);
  // Add small_frag's thread to the large fragment's thread info.
  large_frag_physical_and_thread.push_back(thread);
  // Get the inverse of the large fragment.
  auto inv_large_frag = large_frag->Inverse();
  // Compute logical index and replicate index using inverse layout.
  auto inv_large_frag_logical_and_rep =
      inv_large_frag->Forward(large_frag_physical_and_thread);

  // Extract replicate index from the result.
  auto inv_large_frag_rep =
      inv_large_frag_logical_and_rep[inv_large_frag_logical_and_rep.size() - 1];

  // Calculate thread based on the logical index and replicate index.
  auto check_thread =
      large_frag->ForwardThread(large_frag_indices, inv_large_frag_rep);

  // Simplify the difference between the threads.
  auto diff = analyzer.Simplify(thread - check_thread);
  // If the difference is zero, the threads match and the access is valid.
  return analyzer.CanProve(diff == MakeZero(diff.ty()));
}

} // namespace tl
} // namespace tvm
