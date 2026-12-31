/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file bitwise_index_utils.h
 * \brief Normalize affine-equivalent bitwise buffer index expressions before
 *        layout inference.
 */
#ifndef TVM_TL_TRANSFORM_LAYOUT_INFERENCE_BITWISE_INDEX_UTILS_H_
#define TVM_TL_TRANSFORM_LAYOUT_INFERENCE_BITWISE_INDEX_UTILS_H_

#include <tvm/arith/analyzer.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>

#include "arith/ir_mutator_with_analyzer.h"

namespace tvm {
namespace tl {
namespace bitwise_index_detail {

using BitwiseBindMap =
    std::unordered_map<tirx::Var, PrimExpr, ffi::ObjectPtrHash,
                       ffi::ObjectPtrEqual>;

inline bool IsPureScalarInt(const PrimExpr &expr) {
  return expr.dtype().is_scalar() &&
         (expr.dtype().is_int() || expr.dtype().is_uint()) &&
         tirx::SideEffect(expr) <= tirx::CallEffectKind::kPure;
}

/*!
 * \brief RAII scope guard for temporary variable bindings in BitwiseBindMap.
 *
 * When `val` is present, temporarily binds `var -> *val` and restores any
 * previous entry on destruction. When `val` is std::nullopt, temporarily
 * erases any existing entry for `var` (lexical shadowing) without inserting
 * empty entries when `var` is absent.
 */
class ScopedBind {
public:
  ScopedBind(BitwiseBindMap *map, tirx::Var var, std::optional<PrimExpr> val)
      : map_(map), var_(std::move(var)) {
    auto it = map_->find(var_);
    if (it != map_->end()) {
      had_prev_ = true;
      prev_ = std::move(it->second);
      if (val.has_value()) {
        it->second = std::move(*val);
      } else {
        map_->erase(it);
      }
    } else if (val.has_value()) {
      map_->emplace(var_, std::move(*val));
      inserted_ = true;
    }
  }

  ~ScopedBind() {
    if (had_prev_) {
      (*map_)[var_] = std::move(prev_);
    } else if (inserted_) {
      map_->erase(var_);
    }
  }

  ScopedBind(const ScopedBind &) = delete;
  ScopedBind &operator=(const ScopedBind &) = delete;

private:
  BitwiseBindMap *map_;
  tirx::Var var_;
  bool had_prev_{false};
  bool inserted_{false};
  PrimExpr prev_;
};

/*!
 * \brief Rewrite affine-equivalent power-of-two bitwise operations inside a
 *        buffer index expression into integer arithmetic (+, *, FloorDiv,
 *        FloorMod) so TVM's IterMap / RewriteSimplifier / LayoutInference can
 *        reason about them directly.
 *
 * Supported sound rewrites for scalar integer types (2 <= bits <= 64):
 *   - shift_left(x, k)      -> x * (1 << k)        (0 <= x <= max(T) >> k,
 *                                                   0 <= k <= max_sh)
 *   - shift_right(x, k)     -> floordiv(x, 1 << k) (x >= 0, 0 <= k <= max_sh)
 *   - bitwise_and(x, 2^k-1) -> floormod(x, 2^k)    (x >= 0, 2^k <= 2^max_sh)
 *   - bitwise_or(hi, lo)    -> hi + lo             (hi, lo >= 0, lo < 2^k,
 *                                                   hi divisible by 2^k)
 *
 * Non-affine bitwise ops (such as bitwise_xor / bitwise_not / non-disjoint
 * bitwise_or) and opaque CallNodes are left untouched so swizzle or data
 * bit-manipulation expressions are never disturbed.
 */
class BitwiseIndexExprRewriter : public tirx::ExprMutator {
public:
  BitwiseIndexExprRewriter(arith::Analyzer *analyzer, BitwiseBindMap *binds)
      : analyzer_(analyzer), binds_(binds) {}

protected:
  PrimExpr VisitExpr_(const tirx::VarNode *op) final {
    tirx::Var var = ffi::GetRef<tirx::Var>(op);
    auto it = binds_->find(var);
    if (it != binds_->end()) {
      return it->second;
    }
    return var;
  }

  PrimExpr VisitExpr_(const tirx::SelectNode *op) final {
    PrimExpr true_value = VisitExpr(op->true_value);
    PrimExpr false_value = VisitExpr(op->false_value);
    if (true_value.same_as(op->true_value) &&
        false_value.same_as(op->false_value)) {
      return ffi::GetRef<PrimExpr>(op);
    }
    return tirx::Select(op->condition, true_value, false_value, op->span);
  }

  PrimExpr VisitExpr_(const tirx::BufferLoadNode *op) final {
    // Nested BufferLoad indices are normalized by the outer statement mutator;
    // do not touch predicates or opaque indirect load values here.
    return ffi::GetRef<PrimExpr>(op);
  }

  PrimExpr VisitExpr_(const tirx::LetNode *op) final {
    const bool is_pure = IsPureScalarInt(op->value);
    std::optional<PrimExpr> scoped_val;
    if (is_pure) {
      PrimExpr norm_val = VisitExpr(op->value);
      if (!norm_val.same_as(op->value)) {
        scoped_val = analyzer_->Simplify(norm_val);
      }
    }
    ScopedBind bind(binds_, op->var, std::move(scoped_val));
    PrimExpr body = VisitExpr(op->body);
    if (body.same_as(op->body)) {
      return ffi::GetRef<PrimExpr>(op);
    }
    if (is_pure) {
      auto uses_var = [&](const tirx::VarNode *v) {
        return ffi::GetRef<tirx::Var>(v).same_as(op->var);
      };
      if (!tirx::UsesVar(body, uses_var)) {
        return body;
      }
    }
    return tirx::Let(op->var, op->value, body, op->span);
  }

  PrimExpr VisitExpr_(const tirx::CallNode *op) final {
    if (op->op.same_as(tirx::builtin::if_then_else()) && op->args.size() == 3) {
      PrimExpr true_value = VisitExpr(op->args[1]);
      PrimExpr false_value = VisitExpr(op->args[2]);
      if (true_value.same_as(op->args[1]) && false_value.same_as(op->args[2])) {
        return ffi::GetRef<PrimExpr>(op);
      }
      return tirx::Call(op->dtype, op->op,
                        {op->args[0], true_value, false_value}, op->annotations,
                        op->span);
    }

    const DataType dtype = op->dtype;
    if (!dtype.is_scalar() || (!dtype.is_int() && !dtype.is_uint()) ||
        dtype.bits() < 2 || dtype.bits() > 64) {
      return ffi::GetRef<PrimExpr>(op);
    }
    // Keep 1LL << k positive and representable in both `dtype` and int64_t.
    const int max_shift = dtype.is_int() ? (dtype.bits() - 2)
                                         : std::min<int>(dtype.bits() - 1, 62);

    if (op->op.same_as(tirx::builtin::shift_left()) && op->args.size() == 2) {
      PrimExpr rhs = VisitExpr(op->args[1]);
      auto shift = TryConstInt(rhs);
      if (shift.has_value() && *shift >= 0 && *shift <= max_shift) {
        PrimExpr lhs = VisitExpr(op->args[0]);
        if (lhs.dtype() == dtype && FitsShiftLeft(lhs, *shift, dtype)) {
          if (*shift == 0) {
            return lhs;
          }
          return tirx::Mul(lhs, tirx::make_const(dtype, int64_t{1} << *shift));
        }
      }
      return ffi::GetRef<PrimExpr>(op);
    }

    if (op->op.same_as(tirx::builtin::shift_right()) && op->args.size() == 2) {
      PrimExpr rhs = VisitExpr(op->args[1]);
      auto shift = TryConstInt(rhs);
      if (shift.has_value() && *shift >= 0 && *shift <= max_shift) {
        PrimExpr lhs = VisitExpr(op->args[0]);
        if (lhs.dtype() == dtype && IsNonNegative(lhs, dtype)) {
          if (*shift == 0) {
            return lhs;
          }
          return tirx::FloorDiv(lhs,
                                tirx::make_const(dtype, int64_t{1} << *shift));
        }
      }
      return ffi::GetRef<PrimExpr>(op);
    }

    if (op->op.same_as(tirx::builtin::bitwise_and()) && op->args.size() == 2) {
      PrimExpr lhs = VisitExpr(op->args[0]);
      PrimExpr rhs = VisitExpr(op->args[1]);
      auto try_mask =
          [&](const PrimExpr &val,
              const PrimExpr &mask_expr) -> std::optional<PrimExpr> {
        if (val.dtype() != dtype) {
          return std::nullopt;
        }
        auto mask = TryConstInt(mask_expr);
        if (!mask.has_value() || *mask < 0) {
          return std::nullopt;
        }
        if (*mask == 0) {
          if (tirx::SideEffect(val) <= tirx::CallEffectKind::kReadState) {
            return tirx::make_const(dtype, 0);
          }
          return std::nullopt;
        }
        uint64_t modulus = static_cast<uint64_t>(*mask) + 1;
        uint64_t max_mod = uint64_t{1} << max_shift;
        if ((modulus & (modulus - 1)) != 0 || modulus > max_mod) {
          return std::nullopt;
        }
        if (!IsNonNegative(val, dtype)) {
          return std::nullopt;
        }
        return tirx::FloorMod(
            val, tirx::make_const(dtype, static_cast<int64_t>(modulus)));
      };
      if (auto res = try_mask(lhs, rhs)) {
        return *res;
      }
      if (auto res = try_mask(rhs, lhs)) {
        return *res;
      }
      return ffi::GetRef<PrimExpr>(op);
    }

    if (op->op.same_as(tirx::builtin::bitwise_or()) && op->args.size() == 2) {
      PrimExpr lhs = VisitExpr(op->args[0]);
      PrimExpr rhs = VisitExpr(op->args[1]);
      if (lhs.dtype() == dtype && rhs.dtype() == dtype &&
          IsNonNegative(lhs, dtype) && IsNonNegative(rhs, dtype)) {
        auto try_disjoint_or =
            [&](const PrimExpr &hi,
                const PrimExpr &lo) -> std::optional<PrimExpr> {
          arith::ConstIntBound lo_bound =
              analyzer_->const_int_bound(analyzer_->rewrite_simplify(lo));
          if (lo_bound->min_value < 0) {
            return std::nullopt;
          }
          if (lo_bound->max_value == 0) {
            if (tirx::SideEffect(lo) <= tirx::CallEffectKind::kReadState) {
              return hi;
            }
            return std::nullopt;
          }
          if (lo_bound->max_value >= (int64_t{1} << 62)) {
            return std::nullopt;
          }
          int64_t pow2 = 1;
          while (pow2 <= lo_bound->max_value) {
            pow2 <<= 1;
          }
          arith::ModularSet hi_mod =
              analyzer_->modular_set(analyzer_->rewrite_simplify(hi));
          if (hi_mod->coeff % pow2 == 0 && hi_mod->base % pow2 == 0) {
            return tirx::Add(hi, lo);
          }
          return std::nullopt;
        };
        if (auto res = try_disjoint_or(lhs, rhs)) {
          return *res;
        }
        if (auto res = try_disjoint_or(rhs, lhs)) {
          return *res;
        }
      }
      return ffi::GetRef<PrimExpr>(op);
    }

    // Do not descend into bitwise_xor, bitwise_not, or opaque intrinsics.
    return ffi::GetRef<PrimExpr>(op);
  }

private:
  std::optional<int64_t> TryConstInt(const PrimExpr &expr) const {
    if (const int64_t *imm = tirx::as_const_int(expr)) {
      return *imm;
    }
    PrimExpr simplified = analyzer_->rewrite_simplify(expr);
    if (const int64_t *imm = tirx::as_const_int(simplified)) {
      return *imm;
    }
    return std::nullopt;
  }

  bool IsNonNegative(const PrimExpr &expr, DataType dtype) const {
    return dtype.is_uint() || analyzer_->CanProveGreaterEqual(expr, 0);
  }

  bool FitsShiftLeft(const PrimExpr &lhs, int64_t shift, DataType dtype) const {
    if (shift == 0) {
      return IsNonNegative(lhs, dtype);
    }
    const int bits = dtype.bits();
    const uint64_t max_int64 =
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t max_uint64 = std::numeric_limits<uint64_t>::max();
    uint64_t max_val = 0;
    if (dtype.is_int()) {
      max_val = (bits == 64) ? max_int64 : ((uint64_t{1} << (bits - 1)) - 1);
    } else {
      max_val = (bits == 64) ? max_uint64 : ((uint64_t{1} << bits) - 1);
    }
    const uint64_t max_lhs = max_val >> shift;
    arith::ConstIntBound bound =
        analyzer_->const_int_bound(analyzer_->rewrite_simplify(lhs));
    if (bound->min_value < 0 || bound->max_value < 0 ||
        bound->max_value == arith::ConstIntBound::kPosInf) {
      return false;
    }
    return static_cast<uint64_t>(bound->max_value) <= max_lhs;
  }

  arith::Analyzer *analyzer_;
  BitwiseBindMap *binds_;
};

} // namespace bitwise_index_detail

/*!
 * \brief Statement mutator that normalizes affine-equivalent bitwise
 *        expressions only where they appear as buffer indices (BufferLoad,
 *        BufferStore, and SBlock read/write BufferRegions), leaving data
 *        computations and predicates untouched.
 */
class BitwiseIndexNormalizer : public arith::IRMutatorWithAnalyzer {
public:
  static tirx::Stmt Normalize(const tirx::PrimFunc &func) {
    arith::Analyzer analyzer;
    BitwiseIndexNormalizer normalizer(&analyzer);
    normalizer.MarkBufferMapShapes(func);
    return normalizer.VisitStmt(func->body);
  }

private:
  explicit BitwiseIndexNormalizer(arith::Analyzer *analyzer)
      : arith::IRMutatorWithAnalyzer(analyzer) {}

  PrimExpr NormalizeIndexExpr(const PrimExpr &expr) {
    bitwise_index_detail::BitwiseIndexExprRewriter rewriter(analyzer_, &binds_);
    PrimExpr rewritten = rewriter(expr);
    if (rewritten.same_as(expr)) {
      return expr;
    }
    return analyzer_->Simplify(rewritten);
  }

  ffi::Array<PrimExpr> NormalizeIndices(const ffi::Array<PrimExpr> &indices) {
    bool changed = false;
    ffi::Array<PrimExpr> result;
    result.reserve(indices.size());
    for (const PrimExpr &idx : indices) {
      PrimExpr norm = NormalizeIndexExpr(idx);
      changed |= !norm.same_as(idx);
      result.push_back(std::move(norm));
    }
    return changed ? result : indices;
  }

  tirx::BufferRegion NormalizeBufferRegion(const tirx::BufferRegion &region) {
    bool changed = false;
    ffi::Array<Range> new_ranges;
    new_ranges.reserve(region->region.size());
    for (const Range &r : region->region) {
      PrimExpr new_min = NormalizeIndexExpr(r->min);
      PrimExpr new_extent = NormalizeIndexExpr(r->extent);
      if (!new_min.same_as(r->min) || !new_extent.same_as(r->extent)) {
        changed = true;
        new_ranges.push_back(
            Range::FromMinExtent(new_min, new_extent, r->span));
      } else {
        new_ranges.push_back(r);
      }
    }
    if (!changed) {
      return region;
    }
    return tirx::BufferRegion(region->buffer, new_ranges);
  }

  ffi::Array<tirx::BufferRegion>
  NormalizeBufferRegions(const ffi::Array<tirx::BufferRegion> &regions) {
    bool changed = false;
    ffi::Array<tirx::BufferRegion> result;
    result.reserve(regions.size());
    for (const tirx::BufferRegion &r : regions) {
      tirx::BufferRegion nr = NormalizeBufferRegion(r);
      changed |= !nr.same_as(r);
      result.push_back(std::move(nr));
    }
    return changed ? result : regions;
  }

  tirx::Stmt VisitStmt_(const tirx::BindNode *op) final {
    tirx::Bind bind =
        Downcast<tirx::Bind>(IRMutatorWithAnalyzer::VisitStmt_(op));
    if (bitwise_index_detail::IsPureScalarInt(bind->value)) {
      PrimExpr norm = NormalizeIndexExpr(bind->value);
      if (!norm.same_as(bind->value)) {
        binds_[bind->var] = std::move(norm);
        return bind;
      }
    }
    binds_.erase(bind->var);
    return bind;
  }

  PrimExpr VisitExpr_(const tirx::LetNode *op) final {
    PrimExpr value = this->VisitExpr(op->value);
    if (tirx::SideEffect(value) <= tirx::CallEffectKind::kPure) {
      analyzer_->Bind(op->var, value);
    }
    std::optional<PrimExpr> scoped_val;
    if (bitwise_index_detail::IsPureScalarInt(value)) {
      PrimExpr norm = NormalizeIndexExpr(value);
      if (!norm.same_as(value)) {
        scoped_val = std::move(norm);
      }
    }
    bitwise_index_detail::ScopedBind bind(&binds_, op->var,
                                          std::move(scoped_val));
    PrimExpr body = this->VisitExpr(op->body);
    if (value.same_as(op->value) && body.same_as(op->body)) {
      return ffi::GetRef<PrimExpr>(op);
    }
    return tirx::Let(op->var, value, body, op->span);
  }

  PrimExpr VisitExpr_(const tirx::BufferLoadNode *op) final {
    tirx::BufferLoad load =
        Downcast<tirx::BufferLoad>(IRMutatorWithAnalyzer::VisitExpr_(op));
    ffi::Array<PrimExpr> new_indices = NormalizeIndices(load->indices);
    if (new_indices.same_as(load->indices)) {
      return load;
    }
    return tirx::BufferLoad(load->buffer, new_indices, load->predicate,
                            load->span);
  }

  tirx::Stmt VisitStmt_(const tirx::BufferStoreNode *op) final {
    tirx::BufferStore store =
        Downcast<tirx::BufferStore>(IRMutatorWithAnalyzer::VisitStmt_(op));
    ffi::Array<PrimExpr> new_indices = NormalizeIndices(store->indices);
    if (new_indices.same_as(store->indices)) {
      return store;
    }
    return tirx::BufferStore(store->buffer, store->value, new_indices,
                             store->predicate, store->span);
  }

  tirx::Stmt VisitStmt_(const tirx::SBlockNode *op) final {
    tirx::SBlock block =
        Downcast<tirx::SBlock>(IRMutatorWithAnalyzer::VisitStmt_(op));
    ffi::Array<tirx::BufferRegion> new_reads =
        NormalizeBufferRegions(block->reads);
    ffi::Array<tirx::BufferRegion> new_writes =
        NormalizeBufferRegions(block->writes);
    if (new_reads.same_as(block->reads) && new_writes.same_as(block->writes)) {
      return block;
    }
    tirx::SBlockNode *n = block.CopyOnWrite();
    n->reads = std::move(new_reads);
    n->writes = std::move(new_writes);
    return block;
  }

  bitwise_index_detail::BitwiseBindMap binds_;
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_LAYOUT_INFERENCE_BITWISE_INDEX_UTILS_H_
