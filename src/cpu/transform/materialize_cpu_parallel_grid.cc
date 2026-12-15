/*!
 * \file materialize_cpu_parallel_grid.cc
 * \brief Convert the annotated CPU grid loop nests to parallel loops.
 *
 * LowerCPUKernelLaunch marks grid axes when ``tl.cpu_parallel`` is enabled.
 * This pass checks trip count, access independence, and allocation privacy
 * after loop lowering. Safe nests become parallel; others remain serial.
 * C collapses grid axes; LLVM parallelizes the first non-unit axis.
 * All grid markers are removed before codegen.
 */

#include "cpu/op/builtin.h"
#include "op/builtin.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/iter_affine_map.h>
#include <tvm/target/target.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tvm::ffi;

namespace {

bool HasGridAnnotation(const ForObj *op) {
  return op->annotations.count(attr::kCPUGridDim) > 0;
}

Map<ffi::String, ffi::Any>
StripGridAnnotation(const Map<ffi::String, ffi::Any> &annotations) {
  Map<ffi::String, ffi::Any> out;
  for (const auto &kv : annotations) {
    if (kv.first != attr::kCPUGridDim) {
      out.Set(kv.first, kv.second);
    }
  }
  return out;
}

bool IsAllocTensorBind(const BindObj *op) {
  if (op == nullptr) {
    return false;
  }
  const auto *call = op->value.as<CallObj>();
  return call != nullptr && call->op.same_as(tirx::alloc_tensor_op());
}

bool IsDeclTensorBind(const BindObj *op) {
  if (op == nullptr) {
    return false;
  }
  const auto *call = op->value.as<CallObj>();
  return call != nullptr && call->op.same_as(tirx::decl_tensor_op()) &&
         !call->args.empty();
}

Optional<Var> ExtractDeclTensorSourceVar(const Expr &expr) {
  if (auto v = expr.as<Var>()) {
    return v.value();
  }
  if (const auto *call = expr.as<CallObj>()) {
    if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
         call->op.same_as(tirx::reinterpret_op())) &&
        !call->args.empty()) {
      return ExtractDeclTensorSourceVar(call->args[0]);
    }
    if (call->op.same_as(tirx::ptr_byte_offset_op()) &&
        call->args.size() >= 2U) {
      if (auto off = call->args[1].as<PrimExpr>();
          off.has_value() && IsConstInt(off.value(), 0)) {
        return ExtractDeclTensorSourceVar(call->args[0]);
      }
    }
  }
  return std::nullopt;
}

PrimExpr ForExtent(const ForObj *op) {
  return Range::GetExtentFromBeginEnd(op->begin, op->end);
}

/*! \brief Per-tensor access census: shallowest in-nest depth of plain
 * loads/stores, owning annotated nest(s), and outside/opaque/store flags. */
class GridAccessAnalysis : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  explicit GridAccessAnalysis(const tirx::Function &func)
      // SplitHostDevice defaults the kernel ABI to noalias. Respect an
      // explicit opt-out before that later pass materializes the ABI.
      : no_alias_(func->GetAttr(tirx::attr::kNoAlias).value_or(true)) {
    for (const Var &param : func->params) {
      if (param->ty.as<TensorTypeObj>() != nullptr ||
          param->ty.as<PtrTypeObj>() != nullptr) {
        parameter_data_.insert(param);
      }
    }
    if (auto non_restrict =
            func->GetAttr<Array<Var>>(attr::kNonRestrictParams)) {
      for (const Var &data : non_restrict.value()) {
        non_restrict_data_.insert(data);
      }
    }
  }

  struct AccessInfo {
    Optional<tirx::TensorVar> allocation;
    int min_depth = 0;
    bool inside = false;        // plain load/store inside a nest
    bool outside = false;       // plain load/store outside every nest
    bool opaque = false;        // data var in a Call argument, anywhere
    bool opaque_inside = false; // opaque use inside a nest
    bool store_inside = false;  // plain store inside a nest
    std::unordered_set<const ForObj *> nests;
  };

  Var ResolveAlias(const Var &data) const {
    Var cur = data;
    std::unordered_set<const VarObj *> seen;
    while (seen.insert(cur.get()).second) {
      auto it = alias_parent_.find(cur);
      if (it == alias_parent_.end()) {
        break;
      }
      cur = it->second;
    }
    return cur;
  }

  AccessInfo Lookup(const Var &data) const {
    static const AccessInfo kNone{};
    auto it = info_.find(ResolveAlias(data));
    return it == info_.end() ? kNone : it->second;
  }

  //! alloc_tensor vars with grid-nest depth at declaration (0 = function
  //! scope; only those may sink).
  const std::unordered_map<Var, int, ObjectPtrHash, ObjectPtrEqual> &
  AllocDepths() const {
    return alloc_depths_;
  }

  //! True for vars declared by an alloc_tensor Bind anywhere (parameter and
  //! global buffers have no declaration).
  bool HasAllocation(const Var &data) const {
    return alloc_depths_.count(ResolveAlias(data)) > 0;
  }

  //! Distinct data vars need the parameter noalias guarantee.
  //! Unrecognized external buffers may be views of an existing parameter.
  bool MayAlias(const Var &lhs, const Var &rhs) const {
    Var root_lhs = ResolveAlias(lhs);
    Var root_rhs = ResolveAlias(rhs);
    return !no_alias_ || !parameter_data_.count(root_lhs) ||
           !parameter_data_.count(root_rhs) ||
           (non_restrict_data_.count(root_lhs) &&
            non_restrict_data_.count(root_rhs));
  }

private:
  Optional<VisitInterrupt> Visit_(const ForObj *op) override {
    bool grid = HasGridAnnotation(op);
    if (grid) {
      if (grid_depth_ == 0) {
        current_nest_ = op; // chain head of this annotated nest
      }
      ++grid_depth_;
    }
    auto res = StmtExprVisitor::Visit_(op);
    if (grid) {
      --grid_depth_;
      if (grid_depth_ == 0) {
        current_nest_ = nullptr;
      }
    }
    return res;
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) override {
    if (IsAllocTensorBind(op)) {
      // A declaration is not a use.
      known_alloc_vars_.insert(op->var.get());
      alloc_depths_[op->var] = grid_depth_;
      info_[op->var].allocation = op->var.as_or_throw<tirx::TensorVar>();
      return Visit(op->value);
    }
    if (IsDeclTensorBind(op)) {
      const auto *call = op->value.as<CallObj>();
      if (Optional<Var> src = ExtractDeclTensorSourceVar(call->args[0])) {
        alias_parent_.insert_or_assign(op->var, src.value());
        if (known_alloc_vars_.count(ResolveAlias(op->var).get())) {
          known_alloc_vars_.insert(op->var.get());
        }
        return Visit(op->var->ty);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) override {
    if (const auto *dest_var = op->dest.as<VarObj>()) {
      Var data = ResolveAlias(GetRef<Var>(dest_var));
      if (grid_depth_ > 0) {
        info_[data].store_inside = true;
      }
      Touch(data);
      for (const PrimExpr &idx : op->indices) {
        if (auto r = Visit(idx))
          return r;
      }
      return Visit(op->value);
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) override {
    if (const auto *src_var = op->source.as<VarObj>()) {
      Touch(ResolveAlias(GetRef<Var>(src_var)));
      for (const PrimExpr &idx : op->indices) {
        if (auto r = Visit(idx))
          return r;
      }
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const VarObj *op) override {
    Var root = ResolveAlias(GetRef<Var>(op));
    if (known_alloc_vars_.count(root.get())) {
      TouchOpaque(root);
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) override {
    // address_of / tl.access_ptr wrap their TensorLoad argument, hiding the
    // tensor from the bare-Var check above.
    if ((op->op.same_as(tirx::address_of_op()) ||
         op->op.same_as(tl::access_ptr())) &&
        !op->args.empty()) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (const auto *src_var = load->source.as<VarObj>()) {
          Var root = ResolveAlias(GetRef<Var>(src_var));
          if (known_alloc_vars_.count(root.get())) {
            TouchOpaque(root);
          }
        }
        for (const PrimExpr &idx : load->indices) {
          if (auto r = Visit(idx))
            return r;
        }
        for (size_t i = 1; i < op->args.size(); ++i) {
          if (auto r = Visit(op->args[i]))
            return r;
        }
        return std::nullopt;
      }
    }
    if (op->op.same_as(tirx::tensor_data_ptr_op()) && !op->args.empty()) {
      if (const auto *src_var = op->args[0].as<VarObj>()) {
        Var root = ResolveAlias(GetRef<Var>(src_var));
        if (known_alloc_vars_.count(root.get())) {
          TouchOpaque(root);
        }
      }
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  void TouchOpaque(const Var &data) {
    AccessInfo &entry = info_[data];
    entry.opaque = true;
    entry.min_depth = 0;
    if (grid_depth_ > 0) {
      entry.opaque_inside = true;
      entry.inside = true;
      entry.nests.insert(current_nest_);
    }
  }

  void Touch(const Var &data) {
    AccessInfo &entry = info_[data];
    if (grid_depth_ == 0) {
      entry.min_depth = 0;
      entry.outside = true;
    } else {
      entry.min_depth =
          entry.inside ? std::min(entry.min_depth, grid_depth_) : grid_depth_;
      entry.inside = true;
      entry.nests.insert(current_nest_);
    }
  }

  std::unordered_map<Var, AccessInfo, ObjectPtrHash, ObjectPtrEqual> info_;
  std::unordered_map<Var, int, ObjectPtrHash, ObjectPtrEqual> alloc_depths_;
  std::unordered_map<Var, Var, ObjectPtrHash, ObjectPtrEqual> alias_parent_;
  bool no_alias_;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> parameter_data_;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> non_restrict_data_;
  std::unordered_set<const VarObj *> known_alloc_vars_;
  const ForObj *current_nest_ = nullptr;
  int grid_depth_ = 0;
};

/*! \brief Scalarize a possibly-vectorized flat index for affine analysis:
 * a Ramp gets a synthetic lane variable, anything else is used as-is. */
PrimExpr ScalarizedIndex(const PrimExpr &index,
                         ffi::Map<PrimVar, Range> *ranges) {
  if (const auto *ramp = index.as<prim::RampObj>()) {
    PrimType idx_ty = ramp->base.ty();
    PrimVar lane("affine_lane", idx_ty);
    PrimExpr lanes_ext = ramp->lanes.ty() == idx_ty
                             ? ramp->lanes
                             : prim::cast(ramp->lanes, idx_ty);
    ranges->Set(lane, Range::FromMinExtent(MakeZero(idx_ty), lanes_ext));
    PrimExpr stride = ramp->stride.ty() == idx_ty
                          ? ramp->stride
                          : prim::cast(ramp->stride, idx_ty);
    return ramp->base + lane * stride;
  }
  return index;
}

/*! \brief Normalize lossless integer variable casts for DetectIterMap.
 * Narrowing is allowed only when the bound fits the destination dtype. */
class CastVarFreshener : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit CastVarFreshener(AnalyzerContext *analyzer) : analyzer_(analyzer) {}

  bool IsValid() const { return valid_; }

  const std::unordered_map<Var, PrimVar, ObjectPtrHash, ObjectPtrEqual> &
  FreshVars() const {
    return fresh_;
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::CastObj *op,
                                InplaceMode inplace_mode) override {
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    if (const auto *var = op->value.as<VarObj>();
        var && IsIntType(op_ty) && var->ty.as<PrimTypeObj>() != nullptr &&
        IsIntType(var->ty.as_or_throw<PrimType>())) {
      PrimType var_ty = var->ty.as_or_throw<PrimType>();
      PrimVar orig = GetRef<Var>(var).as_or_throw<PrimVar>();
      if (op_ty.bits() < var_ty.bits()) {
        sym::ConstIntBound bound = analyzer_->ConstIntBound(orig);
        int64_t limit = int64_t{1} << (op_ty.bits() - 1);
        if (bound->min_value < -limit || bound->max_value >= limit) {
          valid_ = false;
          return ffi::Unchanged();
        }
      }
      auto it = fresh_.find(orig);
      if (it != fresh_.end() && it->second.ty() != op_ty) {
        // One original variable cannot stand for independent iterators of
        // different dtypes. Keep the expression well-typed and refuse proof.
        valid_ = false;
        return ffi::Unchanged();
      }
      if (it == fresh_.end()) {
        it = fresh_
                 .emplace(orig, PrimVar(std::string(orig->name) + "_i" +
                                            std::to_string(op_ty.bits()),
                                        op_ty))
                 .first;
      }
      return PrimExpr(it->second);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

private:
  AnalyzerContext *analyzer_;
  bool valid_ = true;
  std::unordered_map<Var, PrimVar, ObjectPtrHash, ObjectPtrEqual> fresh_;
};

/*! \brief Prove the flat index is injective over the given variable scopes
 * (affine IterMap analysis at the bijective level). */
bool ProveInjectiveIndex(const PrimExpr &index,
                         const ffi::Map<PrimVar, Range> &ranges) {
  AnalyzerContext analyzer;
  for (const auto &[var, range] : ranges) {
    analyzer.Bind(var, range);
  }
  auto freshener = ffi::make_object<CastVarFreshener>(&analyzer);
  PrimExpr normalized = freshener->Mutate(index).ValueOrUnchanged(index);
  if (!freshener->IsValid()) {
    return false;
  }
  // A remaining use of the original iterator must not become an unrelated
  // symbolic parameter when its range is moved to the fresh iterator.
  if (UsesVar(normalized, [&](const VarObj *var) {
        return freshener->FreshVars().count(GetRef<Var>(var)) > 0;
      })) {
    return false;
  }
  normalized = analyzer.Simplify(normalized);
  ffi::Map<PrimVar, Range> norm_ranges;
  for (const auto &[var, range] : ranges) {
    auto it = freshener->FreshVars().find(var);
    // Use the fresh cast-typed var *instead of* the original: DetectIterMap
    // treats every range entry as an input iterator, so leaving both in
    // would make the map trivially non-bijective.
    if (it != freshener->FreshVars().end()) {
      PrimType new_ty = it->second.ty();
      PrimExpr r_min = range->begin.ty() == new_ty
                           ? range->begin
                           : prim::cast(range->begin, new_ty);
      PrimExpr r_ext = range->extent.ty() == new_ty
                           ? range->extent
                           : prim::cast(range->extent, new_ty);
      norm_ranges.Set(it->second, Range::FromMinExtent(r_min, r_ext));
    } else {
      norm_ranges.Set(var, range);
    }
  }
  auto res =
      sym::DetectIterMap({normalized}, norm_ranges,
                         /*predicate=*/IntImm::Bool(true),
                         sym::IterMapLevel::Bijective, analyzer.RawAnalyzer());
  return res->errors.empty();
}

class SameBufferLoadFinder : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  SameBufferLoadFinder(const GridAccessAnalysis &analysis, const VarObj *target)
      : analysis_(analysis), target_(target) {}

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (const auto *src = op->source.as<VarObj>()) {
      if (analysis_.ResolveAlias(GetRef<Var>(src)).get() == target_) {
        found = true;
        return VisitInterrupt{};
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool found{false};

private:
  const GridAccessAnalysis &analysis_;
  const VarObj *target_;
};

bool StoreReadsSameBuffer(const GridAccessAnalysis &analysis,
                          const TensorStore &op) {
  const auto *dest_var = op->dest.as<VarObj>();
  if (dest_var == nullptr) {
    return true;
  }
  Var root = analysis.ResolveAlias(GetRef<Var>(dest_var));
  auto finder = ffi::make_object<SameBufferLoadFinder>(analysis, root.get());
  finder->Visit(op->value);
  return finder->found;
}

/*! \brief Find the scope at whose completion a store covers its allocation.
 * A loop suffix must have constant extents, unit steps, and an injective
 * in-bounds physical index. trip*lanes*element_bits must equal the allocation's
 * capacity, so fully overwriting a smaller view does not reset its backing
 * storage. Partial writes, dynamic or zero-trip loops, and non-affine indices
 * do not count as a reset.
 * Returning enclosing.size() means the store itself covers the buffer. */
std::optional<size_t> FullRewriteScope(const TensorStore &op,
                                       const tirx::TensorVar &allocation,
                                       const std::vector<For> &enclosing) {
  auto dest_tv_opt = op->dest.as<tirx::TensorVar>();
  if (!dest_tv_opt.has_value()) {
    return std::nullopt;
  }
  tirx::TensorVar dest_tv = dest_tv_opt.value();
  TensorType alloc_ty = allocation.ty();
  TensorType dest_ty = dest_tv.ty();

  // alloc_tensor is dense after FlattenBuffer / StorageRewrite. Refuse other
  // allocation layouts rather than guessing their physical capacity.
  if (!alloc_ty->HasDefaultLayout() || alloc_ty->dtype.IsScalableVector() ||
      dest_ty->dtype.IsScalableVector()) {
    return std::nullopt;
  }
  int64_t allocation_bits =
      static_cast<int64_t>(alloc_ty->dtype.bits()) * alloc_ty->dtype.lanes();
  int64_t element_bits =
      static_cast<int64_t>(dest_ty->dtype.bits()) * dest_ty->dtype.lanes();
  // Sub-byte storage may be packed, and non-power-of-two elements may have
  // ABI padding. Their logical bit counts do not prove physical capacity.
  if (alloc_ty->dtype.bits() < 8 || dest_ty->dtype.bits() < 8 ||
      alloc_ty->dtype.MatchesCode(DLDataTypeCode::kDLOpaqueHandle) ||
      dest_ty->dtype.MatchesCode(DLDataTypeCode::kDLOpaqueHandle) ||
      allocation_bits <= 0 || element_bits <= 0 ||
      (allocation_bits & (allocation_bits - 1)) != 0 ||
      (element_bits & (element_bits - 1)) != 0) {
    return std::nullopt;
  }
  for (const PrimExpr &dim : alloc_ty->shape) {
    auto dim_val = AsConstInt(dim);
    if (!dim_val.has_value() || *dim_val <= 0 ||
        allocation_bits > std::numeric_limits<int64_t>::max() / *dim_val) {
      return std::nullopt;
    }
    allocation_bits *= *dim_val;
  }
  if (allocation_bits % element_bits != 0) {
    return std::nullopt;
  }
  int64_t numel = allocation_bits / element_bits;
  if (op->indices.size() != 1) {
    return std::nullopt;
  }
  Array<PrimExpr> offsets = dest_ty->ElemOffset(op->indices);
  if (offsets.size() != 1) {
    return std::nullopt;
  }
  PrimExpr index = offsets[0];
  int64_t lanes = 1;
  if (const auto *ramp = index.as<prim::RampObj>()) {
    auto l = AsConstInt(ramp->lanes);
    if (!l.has_value() || *l <= 0) {
      return std::nullopt;
    }
    lanes = *l;
  } else if (index.as<prim::BroadcastObj>()) {
    return std::nullopt;
  }

  // Prefer the innermost completed scope. An empty suffix also handles a
  // scalar store or a single contiguous vector store covering the buffer.
  for (size_t start = enclosing.size() + 1; start-- > 0;) {
    ffi::Map<PrimVar, Range> ranges;
    int64_t trip = 1;
    bool ok = true;
    for (size_t i = start; i < enclosing.size(); ++i) {
      const For &loop = enclosing[i];
      PrimExpr extent_expr = ForExtent(loop.get());
      auto extent_val = AsConstInt(extent_expr);
      if (!extent_val.has_value() || *extent_val <= 0 ||
          !prim::IsZero(loop->begin) || !prim::IsOne(loop->step)) {
        ok = false;
        break;
      }
      ranges.Set(loop->var, Range::FromMinExtent(loop->begin, extent_expr));
      if (trip > numel / *extent_val) {
        ok = false;
        break;
      }
      trip *= *extent_val;
    }
    if (!ok || numel % lanes != 0 || trip != numel / lanes) {
      continue;
    }
    PrimExpr scalar_index = ScalarizedIndex(index, &ranges);
    if (!scalar_index.ty().IsScalar()) {
      continue;
    }
    AnalyzerContext analyzer;
    for (const auto &[var, range] : ranges) {
      analyzer.Bind(var, range);
    }
    sym::ConstIntBound bound = analyzer.ConstIntBound(scalar_index);
    if (bound->min_value >= 0 && bound->max_value < numel &&
        ProveInjectiveIndex(scalar_index, ranges)) {
      return start;
    }
  }
  return std::nullopt;
}

/*! \brief Per-nest check: does a buffer read observe the previous grid
 * iteration's value? Publish whole-buffer initialization only after its
 * covering loop completes, and never propagate it out of a possibly empty
 * loop or conditional region. */
class IterationPrivacyChecker : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  explicit IterationPrivacyChecker(const GridAccessAnalysis &analysis)
      : analysis_(analysis) {}

  bool ReadsPrevious(const Var &data) const {
    return reads_previous_.count(data) > 0;
  }

private:
  using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

  Optional<VisitInterrupt> Visit_(const ForObj *op) override {
    VarSet before = initialized_;
    loop_stack_.push_back(GetRef<For>(op));
    loop_resets_.emplace_back();
    auto res = StmtExprVisitor::Visit_(op);
    auto extent_val = AsConstInt(ForExtent(op));
    if (extent_val.has_value() && *extent_val > 0 && prim::IsOne(op->step)) {
      initialized_.insert(loop_resets_.back().begin(),
                          loop_resets_.back().end());
    } else {
      initialized_ = std::move(before);
    }
    loop_resets_.pop_back();
    loop_stack_.pop_back();
    return res;
  }

  Optional<VisitInterrupt> Visit_(const IfObj *op) override {
    ++conditional_depth_;
    auto res = StmtExprVisitor::Visit_(op);
    --conditional_depth_;
    return res;
  }

  Optional<VisitInterrupt> Visit_(const WhileObj *op) override {
    ++conditional_depth_;
    auto res = StmtExprVisitor::Visit_(op);
    --conditional_depth_;
    return res;
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) override {
    if (IsDeclTensorBind(op)) {
      const auto *call = op->value.as<CallObj>();
      if (ExtractDeclTensorSourceVar(call->args[0]).has_value()) {
        return Visit(op->var->ty);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) override {
    // Visit value and indices first (so reads in RHS are checked before this
    // store marks the buffer initialized).
    for (const PrimExpr &idx : op->indices) {
      if (auto r = Visit(idx))
        return r;
    }
    if (auto r = Visit(op->value))
      return r;

    const auto *dest_var = op->dest.as<VarObj>();
    if (dest_var == nullptr) {
      return std::nullopt;
    }
    Var data = analysis_.ResolveAlias(GetRef<Var>(dest_var));
    TensorStore store = GetRef<TensorStore>(op);
    if (StoreReadsSameBuffer(analysis_, store) || conditional_depth_ > 0) {
      return std::nullopt;
    }
    Optional<tirx::TensorVar> allocation = analysis_.Lookup(data).allocation;
    if (!allocation.has_value()) {
      return std::nullopt;
    }
    if (auto scope = FullRewriteScope(store, allocation.value(), loop_stack_)) {
      if (*scope == loop_stack_.size()) {
        initialized_.insert(data);
      } else {
        loop_resets_[*scope].insert(data);
      }
    }
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) override {
    if (const auto *src_var = op->source.as<VarObj>()) {
      Var data = analysis_.ResolveAlias(GetRef<Var>(src_var));
      if (!initialized_.count(data)) {
        reads_previous_.insert(data);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  VarSet initialized_;
  VarSet reads_previous_;
  const GridAccessAnalysis &analysis_;
  std::vector<For> loop_stack_;
  std::vector<VarSet> loop_resets_;
  int conditional_depth_ = 0;
};

class UnsafeCallFinder : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  Optional<VisitInterrupt> Visit_(const CallObj *call) final {
    static const auto effect_map =
        Op::GetAttrMap(tvm::op_attr::kCallEffectKind);
    auto op = call->op.as<Op>();
    if (!op.has_value() || !effect_map.count(op.value()) ||
        static_cast<int>(effect_map[op.value()]) >
            static_cast<int>(CallEffectKind::kPure)) {
      unsafe_call = GetRef<Call>(call);
      return VisitInterrupt{};
    }
    return StmtExprVisitor::Visit_(call);
  }

  Optional<Call> unsafe_call;
};

/*! \brief Find calls whose effects cannot be proven safe to parallelize.
 * No pointer arguments does not imply purity: an extern may mutate its own
 * static state. Unknown callees/effects take the same conservative path. */
Optional<Call> FindUnsafeCall(const Stmt &body) {
  auto finder = ffi::make_object<UnsafeCallFinder>();
  finder->Visit(body);
  return finder->unsafe_call;
}

class NestedParallelFinder : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    if (op->kind == ForKind::kParallel) {
      found = true;
      return VisitInterrupt{};
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool found{false};
};

bool ContainsParallelLoop(const Stmt &body) {
  auto finder = ffi::make_object<NestedParallelFinder>();
  finder->Visit(body);
  return finder->found;
}

/*! \brief Per-nest check for parameter/global buffers (those without an
 * alloc_tensor): every write-relevant access must be provably race-free.
 * Accesses are collected during the traversal and evaluated in Finish():
 * opaque uses are unanalyzable (a bare data var in a Call argument, or
 * address_of — the callee may write past the addressed element); all store
 * addresses must agree and be injective over the parallel scope and the
 * per-iteration serial scopes (concurrent writes to one address race even
 * when the values agree); loads of a written buffer must use that same
 * address and storage element width. Distinct buffers also need the function's
 * parameter noalias guarantee, including its non-restrict exceptions.
 * Read-only buffers are always fine. */
class OverlapStoreChecker : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  OverlapStoreChecker(const GridAccessAnalysis &analysis,
                      std::vector<std::pair<PrimVar, Range>> parallel_scope,
                      std::vector<std::pair<PrimVar, Range>> outer_serial_scope)
      : analysis_(analysis), parallel_scope_(std::move(parallel_scope)),
        outer_serial_scope_(std::move(outer_serial_scope)) {}

  bool found() const { return found_; }
  const std::string &buffer_name() const { return buffer_name_; }
  const std::string &reason() const { return reason_; }

  //! Evaluate the collected accesses; call after the traversal.
  void Finish() {
    AnalyzerContext analyzer;
    for (const auto &[data, acc] : access_) {
      if (acc.opaque_unanalyzable) {
        Reject_(acc,
                "opaque pointer use (call_extern / address_of / access_ptr)");
        return;
      }
      if (!acc.stores.empty()) {
        if (acc.mixed_element_bits) {
          Reject_(acc, "buffer views use different element widths");
          return;
        }
        for (const auto &[other_data, other_acc] : access_) {
          if (!data.same_as(other_data) &&
              analysis_.MayAlias(data, other_data)) {
            Reject_(acc, "may alias buffer `" + other_acc.name + "`");
            return;
          }
        }
      }
      bool fail = false;
      Optional<PrimExpr> uniform;
      for (const StoreRec &rec : acc.stores) {
        Optional<PrimExpr> simplified =
            rec.index.has_value()
                ? Optional<PrimExpr>(analyzer.Simplify(rec.index.value()))
                : std::nullopt;
        if (!simplified.has_value()) {
          fail = true;
          reason_ = "unanalyzable store address";
          break;
        }
        if (!uniform.has_value()) {
          uniform = simplified;
        } else if (!StructuralEqual()(uniform.value(), simplified.value())) {
          fail = true; // stores to one buffer cover each other's addresses
          reason_ = "stores to one buffer cover each other's addresses";
          break;
        }
        auto ranges = rec.ranges;
        if (!ProveInjectiveIndex(ScalarizedIndex(rec.index.value(), &ranges),
                                 ranges)) {
          fail = true; // colliding write across grid iterations
          reason_ = "write addresses collide across grid iterations";
          break;
        }
      }
      if (!fail && uniform.has_value()) {
        // A written buffer may only be read at the same per-iteration
        // address; anything else is a loop-carried dependency.
        for (const Optional<PrimExpr> &ld : acc.load_indices) {
          if (!ld.has_value() ||
              !StructuralEqual()(uniform.value(),
                                 analyzer.Simplify(ld.value()))) {
            fail = true;
            reason_ = "cross-iteration dependency (loop-carried load)";
            break;
          }
        }
      }
      if (fail) {
        Reject_(acc, reason_);
        return;
      }
    }
  }

private:
  struct StoreRec {
    Optional<PrimExpr> index;
    ffi::Map<PrimVar, Range> ranges;
  };
  struct BufAccess {
    std::string name;
    std::vector<StoreRec> stores; // plain TensorStore addresses
    std::vector<Optional<PrimExpr>> load_indices;
    int element_bits = 0;
    bool mixed_element_bits = false;
    bool opaque_unanalyzable = false;
  };

  void Reject_(const BufAccess &acc, std::string reason) {
    found_ = true;
    buffer_name_ = acc.name;
    reason_ = std::move(reason);
  }

  BufAccess &RecordAccess_(const tirx::TensorVar &buffer) {
    Var root = analysis_.ResolveAlias(buffer);
    BufAccess &acc = access_[root];
    if (acc.name.empty()) {
      acc.name = std::string(root->name);
    }
    int element_bits = buffer.dtype().bits() * buffer.dtype().lanes();
    if (acc.element_bits != 0 && acc.element_bits != element_bits) {
      acc.mixed_element_bits = true;
    }
    acc.element_bits = element_bits;
    return acc;
  }

  ffi::Map<PrimVar, Range> CurrentRanges() const {
    ffi::Map<PrimVar, Range> ranges;
    for (const auto *scope :
         {&parallel_scope_, &outer_serial_scope_, &serial_scope_}) {
      for (const auto &[var, range] : *scope) {
        ranges.Set(var, range);
      }
    }
    return ranges;
  }

  Optional<VisitInterrupt> Visit_(const ForObj *op) override {
    serial_scope_.push_back(
        {op->var, Range::FromMinExtent(op->begin, ForExtent(op))});
    auto res = StmtExprVisitor::Visit_(op);
    serial_scope_.pop_back();
    return res;
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) override {
    if (auto tv = op->dest.as<tirx::TensorVar>()) {
      if (!analysis_.HasAllocation(tv.value())) {
        BufAccess &acc = RecordAccess_(tv.value());
        acc.stores.push_back({op->indices.size() == 1
                                  ? Optional<PrimExpr>(op->indices[0])
                                  : std::nullopt,
                              CurrentRanges()});
      }
      for (const PrimExpr &idx : op->indices) {
        if (auto r = Visit(idx))
          return r;
      }
      return Visit(op->value);
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) override {
    if (auto tv = op->source.as<tirx::TensorVar>()) {
      if (!analysis_.HasAllocation(tv.value())) {
        BufAccess &acc = RecordAccess_(tv.value());
        acc.load_indices.push_back(op->indices.size() == 1
                                       ? Optional<PrimExpr>(op->indices[0])
                                       : std::nullopt);
      }
      for (const PrimExpr &idx : op->indices) {
        if (auto r = Visit(idx))
          return r;
      }
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) override {
    if (IsDeclTensorBind(op)) {
      const auto *call = op->value.as<CallObj>();
      if (ExtractDeclTensorSourceVar(call->args[0]).has_value()) {
        return Visit(op->var->ty);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) override {
    // address_of hands the callee a raw pointer into the buffer; the write
    // range through that pointer is unanalyzable (the callee may store past
    // the addressed element), so it takes the same conservative path as
    // access_ptr: refuse.
    if ((op->op.same_as(tirx::address_of_op()) ||
         op->op.same_as(tl::access_ptr())) &&
        !op->args.empty()) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<tirx::TensorVar>()) {
          Var root = analysis_.ResolveAlias(tv.value());
          if (!analysis_.HasAllocation(root)) {
            BufAccess &acc = access_[root];
            acc.name = std::string(root->name);
            acc.opaque_unanalyzable = true;
          }
        }
        for (const PrimExpr &idx : load->indices) {
          if (auto r = Visit(idx))
            return r;
        }
        for (size_t i = 1; i < op->args.size(); ++i) {
          if (auto r = Visit(op->args[i]))
            return r;
        }
        return std::nullopt;
      }
    }
    if (op->op.same_as(tirx::tensor_data_ptr_op()) && !op->args.empty()) {
      if (const auto *src_var = op->args[0].as<VarObj>()) {
        Var root = analysis_.ResolveAlias(GetRef<Var>(src_var));
        if (!analysis_.HasAllocation(root)) {
          BufAccess &acc = access_[root];
          acc.name = std::string(root->name);
          acc.opaque_unanalyzable = true;
        }
      }
      return std::nullopt;
    }
    ++in_call_;
    auto res = StmtExprVisitor::Visit_(op);
    --in_call_;
    return res;
  }

  Optional<VisitInterrupt> Visit_(const VarObj *op) override {
    // A bare data var of a parameter/global buffer in a call argument is an
    // unanalyzable opaque use (call_extern / access_ptr). Create the entry
    // on demand: the buffer may have no plain load/store inside the nest.
    if (in_call_ > 0 && (op->ty.as<TensorTypeObj>() != nullptr ||
                         op->ty.as<PtrTypeObj>() != nullptr)) {
      Var root = analysis_.ResolveAlias(GetRef<Var>(op));
      if (!analysis_.HasAllocation(root)) {
        BufAccess &acc = access_[root];
        acc.name = std::string(root->name);
        acc.opaque_unanalyzable = true;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  const GridAccessAnalysis &analysis_;
  std::vector<std::pair<PrimVar, Range>> parallel_scope_;
  std::vector<std::pair<PrimVar, Range>> outer_serial_scope_;
  std::vector<std::pair<PrimVar, Range>> serial_scope_;
  std::unordered_map<Var, BufAccess, ObjectPtrHash, ObjectPtrEqual> access_;
  int in_call_ = 0;
  bool found_ = false;
  std::string buffer_name_;
  std::string reason_;
};

class GridRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  GridRewriter(bool collapse_all_dims, int64_t min_trip,
               const GridAccessAnalysis &analysis, bool force_serial = false)
      : collapse_all_dims_(collapse_all_dims), min_trip_(min_trip),
        analysis_(analysis), force_serial_(force_serial) {}

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) final {
    if (input.as<ExprObj>() != nullptr) {
      return ffi::Unchanged();
    }
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  //! The annotated chain head reachable through transparent wrappers, if any.
  static const ForObj *TransparentNestHead(const Stmt &stmt) {
    if (const auto *f = stmt.as<ForObj>()) {
      return HasGridAnnotation(f) ? f : nullptr;
    }
    if (const auto *region = stmt.as<RegionStmtObj>()) {
      if (region->body_params.empty() && region->result_vars.empty() &&
          region->body->size() == 1) {
        return TransparentNestHead(region->body[0]);
      }
    }
    return nullptr;
  }

  // SeqStmt is the only place where sibling allocations can be collected
  // for sinking; everything else uses the mutator's default recursion.
  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) override {
    Array<Stmt> out;
    out.reserve(op->seq.size());
    bool changed = false;
    for (const Stmt &elem : op->seq) {
      const ForObj *head = in_parallel_ ? nullptr : TransparentNestHead(elem);
      if (head != nullptr) {
        std::vector<Stmt> sunk = CollectSinkableAllocs(out, head);
        Stmt converted = ConvertNestElement(elem, head, std::move(sunk));
        if (const auto *seq = converted.as<SeqStmtObj>()) {
          for (const Stmt &s : seq->seq) {
            out.push_back(s);
          }
        } else {
          out.push_back(std::move(converted));
        }
        changed = true;
        continue;
      }
      auto res = Mutate(elem, inplace_mode);
      if (!res.UnchangedOrSameAs(elem)) {
        changed = true;
        Stmt mutated = std::move(res).ValueUnchecked();
        if (const auto *seq = mutated.as<SeqStmtObj>()) {
          for (const Stmt &s : seq->seq) {
            out.push_back(s);
          }
        } else {
          out.push_back(std::move(mutated));
        }
      } else {
        out.push_back(elem);
      }
    }
    if (!changed) {
      return ffi::Unchanged();
    }
    return SeqStmt(std::move(out), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op,
                            InplaceMode inplace_mode) override {
    if (!HasGridAnnotation(op)) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    if (in_parallel_) {
      // Nested inside an already-parallel region: strip and stay serial.
      LOG(WARNING) << "tl.cpu_parallel: grid loop `" << op->var->name
                   << "` is nested inside another parallelized nest; it "
                      "stays serial";
      SeqStmt body = Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
      return For(op->var, op->begin, op->end, op->step, ForKind::kDefault,
                 std::move(body), StripGridAnnotation(op->annotations),
                 op->loc);
    }
    return ConvertThenVisit(op, {});
  }

private:
  //! Convert the nest headed by `head`, rebuilding transparent wrappers.
  Stmt ConvertNestElement(const Stmt &elem, const ForObj *head,
                          std::vector<Stmt> sunk) {
    if (const auto *region = elem.as<RegionStmtObj>()) {
      Stmt inner = ConvertNestElement(region->body[0], head, std::move(sunk));
      SeqStmt inner_seq = inner.as<SeqStmt>().value_or(SeqStmt({inner}));
      return RegionStmt(region->op, region->args, region->body_params,
                        region->attrs, std::move(inner_seq),
                        region->result_vars, region->loc);
    }
    return ConvertThenVisit(head, std::move(sunk));
  }

  //! Convert the nest headed by `head`, then keep visiting the result: an
  //! annotated nest hidden deeper must stay serial when this one turned
  //! parallel, and converts independently otherwise.
  Stmt ConvertThenVisit(const ForObj *head, std::vector<Stmt> sunk) {
    auto [result, converted] = ConvertGridNest(head, std::move(sunk));
    bool was_in_parallel = in_parallel_;
    in_parallel_ = converted;
    Stmt out = Mutate(result).ValueOrUnchanged(result);
    in_parallel_ = was_in_parallel;
    return out;
  }

  static std::vector<const ForObj *> CollectChain(const ForObj *head) {
    std::vector<const ForObj *> loops;
    const ForObj *cur = head;
    while (cur && HasGridAnnotation(cur)) {
      loops.push_back(cur);
      auto next_for = UnwrapSingleFor(cur->body);
      cur = next_for.has_value() ? next_for.value().get() : nullptr;
    }
    return loops;
  }

  /*! \brief Sink target within the chain: the innermost dim on ``c`` (keeps
   * collapse(n) perfect nesting), the single parallelized dim on ``llvm``. */
  static size_t SinkIndex(const std::vector<const ForObj *> &loops,
                          bool collapse_all_dims) {
    if (collapse_all_dims) {
      return loops.size() - 1;
    }
    for (size_t i = 0; i < loops.size(); ++i) {
      auto extent = AsConstInt(ForExtent(loops[i]));
      if (!extent.has_value() || *extent != 1) {
        return i;
      }
    }
    return 0;
  }

  //! True when every use is a plain load/store inside the `head` nest.
  static bool FullyOwnedBy(const GridAccessAnalysis::AccessInfo &info,
                           const ForObj *head) {
    return !info.opaque && !info.outside && info.inside &&
           info.nests.size() == 1 && *info.nests.begin() == head;
  }

  //! True when the buffer may be sunk into the `head` nest.
  static bool SinkableAlloc(const GridAccessAnalysis::AccessInfo &info,
                            const ForObj *head, int sink_depth) {
    return FullyOwnedBy(info, head) && info.min_depth >= sink_depth;
  }

  //! Move sinkable allocations out of `out` and return them.
  std::vector<Stmt> CollectSinkableAllocs(Array<Stmt> &out,
                                          const ForObj *grid_head) {
    if (out.empty()) {
      return {};
    }

    int sink_depth = static_cast<int>(SinkIndex(CollectChain(grid_head),
                                                collapse_all_dims_)) +
                     1;
    std::vector<Stmt> sunk;
    std::unordered_set<const VarObj *> sunk_vars;
    Array<Stmt> kept;
    for (const Stmt &elem : out) {
      const auto *bind = elem.as<BindObj>();
      if (IsAllocTensorBind(bind) &&
          SinkableAlloc(analysis_.Lookup(bind->var), grid_head, sink_depth) &&
          !Privacy(grid_head).ReadsPrevious(bind->var)) {
        sunk.push_back(elem);
        sunk_vars.insert(bind->var.get());
      } else if (IsDeclTensorBind(bind)) {
        const auto *call = bind->value.as<CallObj>();
        Optional<Var> src = ExtractDeclTensorSourceVar(call->args[0]);
        if (src.has_value() &&
            sunk_vars.count(analysis_.ResolveAlias(src.value()).get())) {
          sunk.push_back(elem);
          sunk_vars.insert(bind->var.get());
        } else {
          kept.push_back(elem);
        }
      } else {
        kept.push_back(elem);
      }
    }
    out = std::move(kept);
    return sunk;
  }

  /*! \brief Lazily run (and cache) the iteration-privacy check over the
   * sink body of the nest headed by `head`. */
  IterationPrivacyChecker &Privacy(const ForObj *head) {
    auto it = privacy_cache_.find(head);
    if (it == privacy_cache_.end()) {
      auto checker = ffi::make_object<IterationPrivacyChecker>(analysis_);
      std::vector<const ForObj *> loops = CollectChain(head);
      checker->Visit(loops[SinkIndex(loops, collapse_all_dims_)]->body);
      it = privacy_cache_.emplace(head, std::move(checker)).first;
    }
    return *(it->second);
  }

  /*! \brief Rewrite the outermost annotated grid nest `head`; the bool
   * reports whether it was converted to parallel. */
  std::pair<Stmt, bool> ConvertGridNest(const ForObj *head,
                                        std::vector<Stmt> sunk) {
    std::vector<const ForObj *> loops = CollectChain(head);
    int sink_depth = static_cast<int>(SinkIndex(loops, collapse_all_dims_)) + 1;
    // Failure paths: rebuild serial with annotations stripped.
    auto rebuild_serial = [&loops, &sunk]() -> std::pair<Stmt, bool> {
      SeqStmt body = loops.back()->body;
      for (int i = static_cast<int>(loops.size()) - 1; i >= 0; --i) {
        const ForObj *op = loops[i];
        For rebuilt(op->var, op->begin, op->end, op->step, ForKind::kDefault,
                    std::move(body), StripGridAnnotation(op->annotations),
                    op->loc);
        if (i == 0) {
          if (!sunk.empty()) {
            Array<Stmt> elements(sunk.begin(), sunk.end());
            elements.push_back(rebuilt);
            return {SeqStmt(std::move(elements)), false};
          }
          return {rebuilt, false};
        }
        body = SeqStmt({rebuilt}, op->loc);
      }
      return {body, false};
    };

    // Atomic kernels keep the serial lowering (see pass_func): strip the
    // annotations without converting.
    if (force_serial_) {
      return rebuild_serial();
    }

    int64_t trip = 1;
    bool dynamic_extents = false;
    for (const ForObj *op : loops) {
      auto extent = AsConstInt(ForExtent(op));
      if (!extent.has_value()) {
        dynamic_extents = true;
        break;
      }
      if (*extent <= 0) {
        return rebuild_serial();
      }
      trip *= *extent;
    }
    if (dynamic_extents && min_trip_ > 0) {
      LOG(WARNING) << "tl.cpu_parallel: cannot evaluate "
                      "tl.cpu_parallel_min_trip against a dynamic grid "
                      "extent; grid loop `"
                   << head->var->name << "` stays serial";
      return rebuild_serial();
    }
    if (!dynamic_extents && trip < min_trip_) {
      return rebuild_serial();
    }

    size_t parallel_idx = SinkIndex(loops, collapse_all_dims_);

    if (!collapse_all_dims_) {
      // The llvm parallel launch requires min=0 / step=1 and no nesting.
      const ForObj *marked = loops[parallel_idx];
      if (!IsConstInt(marked->begin, 0)) {
        LOG(WARNING) << "tl.cpu_parallel: grid loop `" << marked->var->name
                     << "` does not start at 0, which the llvm parallel "
                        "launch requires; it stays serial";
        return rebuild_serial();
      }
      if (!IsConstInt(marked->step, 1)) {
        LOG(WARNING) << "tl.cpu_parallel: grid loop `" << marked->var->name
                     << "` has a non-unit step, which the llvm parallel "
                        "launch requires to be 1; it stays serial";
        return rebuild_serial();
      }
      if (ContainsParallelLoop(loops[parallel_idx]->body)) {
        LOG(WARNING) << "tl.cpu_parallel: the nest of grid loop `"
                     << head->var->name
                     << "` already contains a parallel loop, which the llvm "
                        "backend rejects; it stays serial";
        return rebuild_serial();
      }
    }

    if (auto call = FindUnsafeCall(loops.back()->body)) {
      LOG(WARNING) << "tl.cpu_parallel: call `" << call.value()->op
                   << "` has effects that cannot be proven safe across grid "
                      "iterations; grid loop `"
                   << head->var->name << "` stays serial";
      return rebuild_serial();
    }

    // Refuse writes to parameter/global buffers that cannot be proven
    // race-free across grid iterations.
    {
      std::vector<std::pair<PrimVar, Range>> parallel_scope, outer_serial;
      for (size_t i = 0; i < loops.size(); ++i) {
        bool parallel_dim =
            collapse_all_dims_ || static_cast<size_t>(i) == parallel_idx;
        (parallel_dim ? parallel_scope : outer_serial)
            .emplace_back(
                loops[i]->var,
                Range::FromMinExtent(loops[i]->begin, ForExtent(loops[i])));
      }
      auto overlap = ffi::make_object<OverlapStoreChecker>(
          analysis_, std::move(parallel_scope), std::move(outer_serial));
      overlap->Visit(loops.back()->body);
      overlap->Finish();
      if (overlap->found()) {
        LOG(WARNING) << "tl.cpu_parallel: buffer `" << overlap->buffer_name()
                     << "` cannot be proven race-free across grid iterations "
                        "("
                     << overlap->reason() << "); grid loop `" << head->var->name
                     << "` stays serial";
        return rebuild_serial();
      }
    }

    // Refuse to parallelize when a function-scope buffer is mutated (or
    // opaquely used) inside the nest but cannot be privatized into it;
    // load-only sharing (e.g. a table initialized before the nest) is
    // race-free.
    for (const auto &kv : analysis_.AllocDepths()) {
      const Var &data = kv.first;
      if (kv.second != 0) {
        continue;
      }
      GridAccessAnalysis::AccessInfo info = analysis_.Lookup(data);
      if (!info.nests.count(head)) {
        continue; // not used inside this nest
      }
      if (SinkableAlloc(info, head, sink_depth) &&
          !Privacy(head).ReadsPrevious(data)) {
        bool was_sunk =
            std::any_of(sunk.begin(), sunk.end(), [&](const Stmt &s) {
              const auto *bind = s.as<BindObj>();
              return IsAllocTensorBind(bind) && bind->var.same_as(data);
            });
        if (!was_sunk) {
          LOG(WARNING) << "tl.cpu_parallel: buffer `" << data->name
                       << "` is used only inside the nest of grid loop `"
                       << head->var->name
                       << "` but its allocation is not adjacent to it, so it "
                          "cannot be privatized; the nest stays serial";
          return rebuild_serial();
        }
        continue;
      }
      if (info.store_inside || info.opaque_inside) {
        const char *reason =
            Privacy(head).ReadsPrevious(data)
                ? "it carries state across grid iterations"
            : info.opaque_inside
                ? "it is referenced through opaque accesses (call_extern / "
                  "address_of / access_ptr)"
            : info.outside          ? "it is also used outside the nest"
            : info.nests.size() > 1 ? "it is shared by multiple grid nests"
                                    : "it is used across grid levels";
        LOG(WARNING) << "tl.cpu_parallel: buffer `" << data->name
                     << "` is mutated inside the nest of grid loop `"
                     << head->var->name << "` but cannot be privatized ("
                     << reason << "); the nest stays serial";
        return rebuild_serial();
      }
    }

    // Rebuild from the true innermost body so loops below the parallelized
    // dim are not duplicated; splice the sunk allocations when the wrap
    // reaches the parallel dim.
    SeqStmt body = loops.back()->body;
    for (int i = static_cast<int>(loops.size()) - 1; i >= 0; --i) {
      if (static_cast<size_t>(i) == parallel_idx && !sunk.empty()) {
        Array<Stmt> elements;
        elements.reserve(sunk.size() + body->seq.size());
        for (const Stmt &s : sunk) {
          elements.push_back(s);
        }
        for (const Stmt &s : body->seq) {
          elements.push_back(s);
        }
        body = SeqStmt(std::move(elements));
      }
      const ForObj *op = loops[i];
      ForKind kind =
          (collapse_all_dims_ || static_cast<size_t>(i) == parallel_idx)
              ? ForKind::kParallel
              : ForKind::kDefault;
      Map<ffi::String, ffi::Any> annotations =
          StripGridAnnotation(op->annotations);
      For rebuilt(op->var, op->begin, op->end, op->step, kind, std::move(body),
                  std::move(annotations), op->loc);
      if (i == 0) {
        return {rebuilt, true};
      }
      body = SeqStmt({rebuilt}, op->loc);
    }

    return {body, true};
  }

  bool collapse_all_dims_;
  int64_t min_trip_;
  const GridAccessAnalysis &analysis_;
  std::unordered_map<const ForObj *, ffi::ObjectPtr<IterationPrivacyChecker>>
      privacy_cache_;
  // Strip annotations without converting (kernels marked tl.cpu_had_atomics).
  bool force_serial_;
  // True while visiting the body of a successfully parallelized nest:
  // annotated nests found there must stay serial.
  bool in_parallel_ = false;
};

} // namespace

namespace transform {

using namespace tirx::transform;

tvm::transform::Pass MaterializeCPUParallelGrid() {
  auto pass_func = [](tirx::Function func, IRModule mod,
                      tvm::transform::PassContext ctx) -> tirx::Function {
    (void)mod;
    auto opt_target = func->GetAttr(tvm::attr::kTarget);
    if (!opt_target.has_value())
      return func;
    std::string kind = opt_target.value()->kind->name;
    bool collapse_all_dims;
    if (kind == "c") {
      collapse_all_dims = true;
    } else if (kind == "llvm") {
      collapse_all_dims = false;
    } else {
      return func;
    }

    auto analysis = ffi::make_object<GridAccessAnalysis>(func);
    analysis->Visit(func->body);

    int64_t min_trip = ctx->GetConfig<int64_t>(kCPUParallelMinTrip).value_or(0);

    bool force_serial =
        func->GetAttr<bool>(attr::kCPUHadAtomics).value_or(false);
    if (force_serial) {
      LOG(WARNING) << "tl.cpu_parallel: the kernel calls atomic ops, which "
                      "are lowered to serial read-modify-write on CPU; the "
                      "grid nest stays serial to avoid a data race";
    }

    auto rewriter = ffi::make_object<GridRewriter>(collapse_all_dims, min_trip,
                                                   *analysis, force_serial);
    auto body_res = rewriter->Mutate(
        func->body,
        func.unique() ? ffi::InplaceMode::kAllow : ffi::InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return func;
  };
  return CreateFunctionPass(pass_func, 0, "tl.MaterializeCPUParallelGrid");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.cpu.transform.MaterializeCPUParallelGrid",
                        MaterializeCPUParallelGrid);
}

} // namespace transform

} // namespace tl
} // namespace tvm
