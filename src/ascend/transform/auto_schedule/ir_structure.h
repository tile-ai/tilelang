#pragma once
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

#include "ascend/op/utils.h"
#include "op/gemm.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/tirx_compat.h"
#include "transform/common/assume.h"
#include "transform/common/attr.h"
#include "transform/common/constr_visitor.h"
#include "transform/common/stmt_attr_utils.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../ascend_pipe.h"
#include "../buffer_version.h"
#include "../core_mask.h"

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;
using ffi::Any;
using ffi::String;

// Forward declarations
class IRStructure;
class TaskNode;
class ControlNode;

// HBM bandwidth-contention resource bits. These are tracked separately from
// ResourcePipe because a load and a store use different issue pipes but can
// still contend on the same HBM port.
enum class HbmPort : uint16_t {
  kNone = 0,
  kAiv = 1 << 0, // AIV HBM port: GM<->UB
  kAic = 1 << 1, // AIC HBM port: GM->L1 / L0C->GM
  // UB->GM and L0C->GM share the HBM store path even though their commands
  // issue from different cores and hardware pipes.
  kStore = 1 << 2,
};

constexpr uint16_t kHbmCoreAffinityMask =
    static_cast<uint16_t>(HbmPort::kAiv) | static_cast<uint16_t>(HbmPort::kAic);

// Special scalar "registers" written by config/control intrinsics and read by
// their consumers. Pipe-order registers model a scalar synchronization call
// that fences the hardware pipe named by its argument without making the call
// itself consume that pipe.
enum class SpecialRegister : uint16_t {
  kNone = 0,
  kHf32Mode = 1 << 0,    // set_hf32_mode      <- read by Cube (MAD) ops
  kPadValue = 1 << 1,    // set_copy_pad_value <- read by padded MTE2 copies
  kLoopControl = 1 << 2, // loop_break         <- read by every sibling (fence)
  kAtomicMode = 1 << 3,  // set_atomic         <- read by GM-store copies
  kPipeMTE1 = 1 << 4,
  kPipeMTE2 = 1 << 5,
  kPipeMTE3 = 1 << 6,
  kPipeCube = 1 << 7,
  kPipeVector = 1 << 8,
  kPipeFixpipe = 1 << 9,
  kPipeScalar = 1 << 10,
  kMmadDirection = 1 << 11, // set_mmad_direction <- read by Cube (MAD) ops
};

inline uint16_t PipeSpecialRegisterMask(uint16_t pipe_mask) {
  uint16_t mask = 0;
  auto add_pipe = [&](ResourcePipe pipe, SpecialRegister reg) {
    if (pipe_mask & static_cast<uint16_t>(pipe))
      mask |= static_cast<uint16_t>(reg);
  };
  add_pipe(ResourcePipe::kMTE1, SpecialRegister::kPipeMTE1);
  add_pipe(ResourcePipe::kMTE2, SpecialRegister::kPipeMTE2);
  add_pipe(ResourcePipe::kMTE3, SpecialRegister::kPipeMTE3);
  add_pipe(ResourcePipe::kCube, SpecialRegister::kPipeCube);
  add_pipe(ResourcePipe::kVector, SpecialRegister::kPipeVector);
  add_pipe(ResourcePipe::kFixpipe, SpecialRegister::kPipeFixpipe);
  add_pipe(ResourcePipe::kScalar, SpecialRegister::kPipeScalar);
  return mask;
}

// Resolve backing physical storage Var across T.view (decl_tensor_op) aliases.
using TensorStorageRootMap =
    std::unordered_map<Var, Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;

inline Var ResolveTensorStorageRoot(const Var &tv,
                                    const TensorStorageRootMap &roots) {
  auto it = roots.find(tv);
  return it != roots.end() ? it->second : tv;
}

inline ffi::Optional<Var> ResolveDeclTensorPointerRoot(
    const Expr &ptr, const TensorStorageRootMap &roots) {
  Expr cur = ptr;
  while (true) {
    if (auto tv = cur.as<tirx::TensorVar>()) {
      return ResolveTensorStorageRoot(tv.value(), roots);
    }
    if (auto v = cur.as<Var>()) {
      return ResolveTensorStorageRoot(v.value(), roots);
    }
    if (const auto *load = cur.as<TensorLoadObj>()) {
      cur = load->source;
      continue;
    }
    if (const auto *call = cur.as<CallObj>()) {
      if (!call->args.empty() &&
          (call->op.same_as(tirx::tensor_data_ptr_op()) ||
           call->op.same_as(tirx::reinterpret_op()) ||
           call->op.same_as(tirx::ptr_byte_offset_op()) ||
           call->op.same_as(tirx::handle_add_byte_offset_op()) ||
           call->op.same_as(tl::tvm_access_ptr()) ||
           call->op.same_as(tl::access_ptr()))) {
        cur = call->args[0];
        continue;
      }
    }
    return std::nullopt;
  }
}

inline TensorStorageRootMap CollectTensorStorageRoots(const Stmt &stmt) {
  TensorStorageRootMap roots;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt,
      [&](const BindObj *bind) -> ffi::Expected<ffi::WalkResult> {
        const auto *call = bind->value.as<CallObj>();
        auto tv = bind->var.as<tirx::TensorVar>();
        if (call != nullptr && tv.has_value()) {
          if (call->op.same_as(tirx::alloc_tensor_op())) {
            roots.insert_or_assign(tv.value(), tv.value());
          } else if (call->op.same_as(tirx::decl_tensor_op()) &&
                     !call->args.empty()) {
            if (auto root =
                    ResolveDeclTensorPointerRoot(call->args[0], roots)) {
              roots.insert_or_assign(tv.value(), root.value());
            }
          }
        }
        return ffi::WalkResult::Advance();
      });
  return roots;
}

// Helper function to compare if two regions are equal
inline bool RegionsEqual(const ffi::Array<Range> &a,
                         const ffi::Array<Range> &b) {
  if (a.size() != b.size())
    return false;

  AnalyzerContext analyzer;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!analyzer.CanProveEqual(a[i]->begin, b[i]->begin)) {
      return false;
    }
    if (!analyzer.CanProveEqual(a[i]->extent, b[i]->extent)) {
      return false;
    }
  }
  return true;
}

// Return true only when every point in `inner` is provably contained in
// `outer`. This is stricter than overlap and is suitable for checking whether
// one task's declared write footprint fully defines another task's read.
inline bool RegionCovers(const ffi::Array<Range> &outer,
                         const ffi::Array<Range> &inner) {
  if (outer.size() != inner.size())
    return false;

  AnalyzerContext analyzer;
  for (size_t i = 0; i < outer.size(); ++i) {
    PrimExpr outer_end = outer[i]->begin + outer[i]->extent;
    PrimExpr inner_end = inner[i]->begin + inner[i]->extent;
    if (!analyzer.CanProve(outer[i]->begin <= inner[i]->begin) ||
        !analyzer.CanProve(inner_end <= outer_end)) {
      return false;
    }
  }
  return true;
}

constexpr int64_t kDynamicSerialTripCountFallback = 100;

inline int64_t GetSerialTripCount(const For &loop,
                                  AnalyzerContext *analyzer = nullptr) {
  AnalyzerContext local_analyzer;
  if (analyzer == nullptr)
    analyzer = &local_analyzer;

  auto upper_bound_or = [&](const PrimExpr &expr, int64_t fallback) {
    if (auto value = tl::AsConstInt(expr))
      return *value;

    sym::ConstIntBound bound = analyzer->ConstIntBound(expr);
    AnalyzerContext unconstrained_analyzer;
    PrimVar unconstrained("unconstrained_trip_count",
                          expr.ty().as_or_throw<PrimType>());
    int64_t unconstrained_max =
        unconstrained_analyzer.ConstIntBound(unconstrained)->max_value;
    bool has_useful_bound = bound->max_value >= 0 &&
                            bound->max_value != sym::ConstIntBound::kPosInf &&
                            bound->max_value < unconstrained_max;
    return has_useful_bound ? bound->max_value : fallback;
  };

  PrimExpr step = loop->step;
  PrimExpr extent_expr = Range::GetExtentFromBeginEnd(loop->begin, loop->end);
  int64_t extent =
      upper_bound_or(extent_expr, kDynamicSerialTripCountFallback);
  // A trip-count upper bound needs a lower bound for a symbolic positive
  // step.  Use one when the step is not constant; using its upper bound would
  // underestimate the number of serial iterations.
  auto constant_step = tl::AsConstInt(step);
  int64_t step_value = constant_step ? *constant_step : 1;
  if (extent <= 0)
    return 0;
  if (step_value <= 0)
    return extent;
  return extent / step_value + (extent % step_value != 0);
}

namespace ir_structure_detail {

class VarExprSubstitutor : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  VarExprSubstitutor(const Var &old_var, const Var &new_var)
      : old_var_(old_var), new_var_(new_var) {}

  Stmt SubstituteStmt(const Stmt &stmt) {
    if (!stmt.defined() || old_var_.same_as(new_var_)) {
      return stmt;
    }
    return Mutate(stmt, ffi::InplaceMode::kDisallow).ValueOrUnchanged(stmt);
  }

  Expr SubstituteExpr(const Expr &expr) {
    if (!expr.defined() || old_var_.same_as(new_var_)) {
      return expr;
    }
    return Mutate(expr, ffi::InplaceMode::kDisallow).ValueOrUnchanged(expr);
  }

  PrimExpr SubstitutePrim(const PrimExpr &expr) {
    if (!expr.defined() || old_var_.same_as(new_var_)) {
      return expr;
    }
    return Mutate(expr, ffi::InplaceMode::kDisallow).ValueOrUnchanged(expr);
  }

  ffi::Any SubstituteAny(const ffi::Any &value) {
    if (value.type_index() == ffi::TypeIndex::kTVMFFINone ||
        old_var_.same_as(new_var_)) {
      return value;
    }
    if (auto expr = value.as<Expr>()) {
      return SubstituteExpr(expr.value());
    }
    if (const auto *dict = value.as<DictAttrsObj>()) {
      bool changed = false;
      ffi::Map<ffi::String, ffi::Any> new_dict =
          SubstituteStringMap(dict->dict, &changed);
      return changed ? ffi::Any(DictAttrs(std::move(new_dict))) : value;
    }
    if (auto tv_arr = value.as<ffi::Array<TensorVar>>()) {
      if (auto new_tv = new_var_.as<TensorVar>()) {
        bool changed = false;
        ffi::Array<TensorVar> result;
        result.reserve(tv_arr.value().size());
        for (const TensorVar &elem : tv_arr.value()) {
          if (elem.same_as(old_var_)) {
            result.push_back(new_tv.value());
            changed = true;
          } else {
            result.push_back(elem);
          }
        }
        return changed ? ffi::Any(std::move(result)) : value;
      }
    }
    if (auto var_arr = value.as<ffi::Array<Var>>()) {
      bool changed = false;
      ffi::Array<Var> result;
      result.reserve(var_arr.value().size());
      for (const Var &elem : var_arr.value()) {
        if (elem.same_as(old_var_)) {
          result.push_back(new_var_);
          changed = true;
        } else {
          result.push_back(elem);
        }
      }
      return changed ? ffi::Any(std::move(result)) : value;
    }
    if (auto arr = value.try_cast<ffi::Array<ffi::Any>>()) {
      bool changed = false;
      ffi::Array<ffi::Any> result;
      result.reserve(arr.value().size());
      for (const ffi::Any &entry : arr.value()) {
        ffi::Any sub = SubstituteAny(entry);
        changed = changed || !sub.same_as(entry);
        result.push_back(std::move(sub));
      }
      return changed ? ffi::Any(std::move(result)) : value;
    }
    if (auto map = value.try_cast<ffi::Map<ffi::Any, ffi::Any>>()) {
      bool changed = false;
      ffi::Map<ffi::Any, ffi::Any> result;
      for (const auto &[k, v] : map.value()) {
        ffi::Any nk = SubstituteAny(k);
        ffi::Any nv = SubstituteAny(v);
        changed = changed || !nk.same_as(k) || !nv.same_as(v);
        result.Set(std::move(nk), std::move(nv));
      }
      return changed ? ffi::Any(std::move(result)) : value;
    }
    return value;
  }

  ffi::Map<ffi::String, ffi::Any>
  SubstituteStringMap(const ffi::Map<ffi::String, ffi::Any> &annos,
                      bool *out_changed) {
    if (annos.empty() || old_var_.same_as(new_var_)) {
      *out_changed = false;
      return annos;
    }
    bool changed = false;
    ffi::Map<ffi::String, ffi::Any> pre_filtered;
    ffi::Map<ffi::String, ffi::Any> var_arr_updates;
    for (const auto &[k, v] : annos) {
      if (v.as<ffi::Array<TensorVar>>() || v.as<ffi::Array<Var>>()) {
        ffi::Any sub = SubstituteAny(v);
        if (!sub.same_as(v)) {
          changed = true;
          var_arr_updates.Set(k, std::move(sub));
        } else {
          var_arr_updates.Set(k, v);
        }
      } else {
        pre_filtered.Set(k, v);
      }
    }

    bool typed_changed = false;
    ffi::Map<ffi::String, ffi::Any> typed_mut = tl::MutateAnnotationsMapWith(
        pre_filtered, [this](const Expr &e) { return SubstituteExpr(e); },
        [this](const Var &v) -> ffi::Optional<Var> {
          return v.same_as(old_var_) ? ffi::Optional<Var>(new_var_)
                                     : std::nullopt;
        },
        &typed_changed);
    changed = changed || typed_changed;

    ffi::Map<ffi::String, ffi::Any> result;
    for (const auto &[k, v] : var_arr_updates) {
      result.Set(k, v);
    }
    for (const auto &[k, v] : typed_mut) {
      if (v.as<DictAttrsObj>() ||
          (!v.as<Expr>() && !v.as<ffi::Array<PrimExpr>>() &&
           !v.as<ffi::Array<Expr>>() &&
           !v.as<ffi::Map<Var, ffi::Array<PrimExpr>>>() &&
           !v.as<ffi::Map<TensorVar, tl::Layout>>() &&
           !v.as<ffi::Map<Var, tl::Layout>>() &&
           !v.as<ffi::Map<Var, ffi::String>>() &&
           !v.as<ffi::Map<Var, PrimExpr>>())) {
        ffi::Any sub = SubstituteAny(v);
        if (!sub.same_as(v)) {
          changed = true;
          result.Set(k, std::move(sub));
          continue;
        }
      }
      result.Set(k, v);
    }
    *out_changed = changed;
    return changed ? result : annos;
  }

  ConstrSet SubstituteConstrSet(const ConstrSet &ctx) {
    if (ctx.constrs_.empty() || old_var_.same_as(new_var_)) {
      return ctx;
    }
    ConstrSet out;
    out.constrs_.reserve(ctx.constrs_.size());
    for (const Constr &c : ctx.constrs_) {
      switch (c.kind) {
      case Constr::kConstr:
        out.constrs_.emplace_back(SubstitutePrim(c.value.value()), c.is_assume);
        break;
      case Constr::kBindValue:
        out.constrs_.emplace_back(
            c.var.value().same_as(old_var_) ? new_var_ : c.var.value(),
            SubstitutePrim(c.value.value()));
        break;
      case Constr::kBindRange: {
        const Range &r = c.range.value();
        out.constrs_.emplace_back(
            c.var.value().same_as(old_var_) ? new_var_ : c.var.value(),
            Range::FromMinExtent(SubstitutePrim(r->begin),
                                 SubstitutePrim(r->extent)));
        break;
      }
      }
    }
    return out;
  }

  ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (def_region_kind() == kTVMFFIDefRegionKindNone &&
        op == old_var_.get()) {
      return Expr(new_var_);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    auto base = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool base_unchanged = base.IsUnchanged();
    Call call = std::move(base)
                    .ValueOrUnchanged(ffi::GetRef<Expr>(op))
                    .as_or_throw<Call>();
    if (const auto *dict = call->attrs.as<DictAttrsObj>()) {
      bool ann_changed = false;
      ffi::Map<ffi::String, ffi::Any> new_dict =
          SubstituteStringMap(dict->dict, &ann_changed);
      if (ann_changed) {
        return Expr(Call(call->ty, call->op, call->args,
                         DictAttrs(std::move(new_dict)), call->ty_args,
                         call->loc));
      }
    }
    return base_unchanged ? ffi::UnchangedOr<Expr>(ffi::Unchanged())
                          : ffi::UnchangedOr<Expr>(std::move(call));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    auto base = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool base_unchanged = base.IsUnchanged();
    For loop = std::move(base)
                   .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                   .as_or_throw<For>();
    bool ann_changed = false;
    ffi::Map<ffi::String, ffi::Any> new_annos =
        SubstituteStringMap(loop->annotations, &ann_changed);
    if (!ann_changed) {
      return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                            : ffi::UnchangedOr<Stmt>(std::move(loop));
    }
    return Stmt(For(loop->var, loop->begin, loop->end, loop->step, loop->kind,
                    loop->body, std::move(new_annos), loop->loc));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    auto base = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool base_unchanged = base.IsUnchanged();
    RegionStmt reg = std::move(base)
                         .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                         .as_or_throw<RegionStmt>();
    bool ann_changed = false;
    ffi::Map<ffi::String, ffi::Any> new_dict =
        SubstituteStringMap(reg->attrs->dict, &ann_changed);
    if (!ann_changed) {
      return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                            : ffi::UnchangedOr<Stmt>(std::move(reg));
    }
    return Stmt(RegionStmt(reg->op, reg->args, reg->body_params,
                           DictAttrs(std::move(new_dict)), reg->body,
                           reg->result_vars, reg->loc));
  }

private:
  Var old_var_;
  Var new_var_;
};

} // namespace ir_structure_detail

// A wrapper introduced at a node relative to its nearest surviving structural
// ancestor. Guards are scheduling metadata rather than schedulable tasks.
class Guard {
public:
  enum class Kind { kCondition, kAttribute };

  virtual ~Guard() = default;
  virtual Kind GetKind() const = 0;
  virtual std::unique_ptr<Guard> Clone() const = 0;
  virtual void SubstituteVar(const Var &old_var, const Var &new_var) = 0;
  virtual Stmt Wrap(Stmt body) const = 0;

  bool IsCondition() const { return GetKind() == Kind::kCondition; }
  bool IsAttribute() const { return GetKind() == Kind::kAttribute; }
};

class ConditionGuard final : public Guard {
public:
  explicit ConditionGuard(PrimExpr condition)
      : condition(std::move(condition)) {}

  Kind GetKind() const final { return Kind::kCondition; }
  std::unique_ptr<Guard> Clone() const final {
    return std::make_unique<ConditionGuard>(condition);
  }
  void SubstituteVar(const Var &old_var, const Var &new_var) final {
    if (old_var.same_as(new_var))
      return;
    if (auto pv = new_var.as<PrimExpr>()) {
      ffi::Map<Var, PrimExpr> subs;
      subs.Set(old_var, pv.value());
      condition = tl::SubstituteMap(condition, subs);
    } else {
      auto sub = ffi::make_object<ir_structure_detail::VarExprSubstitutor>(
          old_var, new_var);
      condition = sub->SubstitutePrim(condition);
    }
  }
  Stmt Wrap(Stmt body) const final {
    return If(condition, SeqStmt(std::move(body)), std::nullopt);
  }

  PrimExpr condition;
};

class AttributeGuard final : public Guard {
public:
  AttributeGuard(Any node, String key, PrimExpr value,
                 Location loc = UnknownLoc(),
                 ffi::Optional<Op> region_op = std::nullopt,
                 ffi::Array<Expr> region_args = {},
                 ffi::Optional<DictAttrs> region_attrs = std::nullopt)
      : node(std::move(node)), key(std::move(key)), value(std::move(value)),
        loc(std::move(loc)), region_op(std::move(region_op)),
        region_args(std::move(region_args)),
        region_attrs(std::move(region_attrs)) {}

  Kind GetKind() const final { return Kind::kAttribute; }
  std::unique_ptr<Guard> Clone() const final {
    return std::make_unique<AttributeGuard>(node, key, value, loc, region_op,
                                            region_args, region_attrs);
  }
  void SubstituteVar(const Var &old_var, const Var &new_var) final {
    if (old_var.same_as(new_var))
      return;
    if (auto pv = new_var.as<PrimExpr>()) {
      ffi::Map<Var, PrimExpr> subs;
      subs.Set(old_var, pv.value());
      if (auto pe = node.as<PrimExpr>()) {
        node = tl::SubstituteMap(pe.value(), subs);
      }
      if (value.defined()) {
        value = tl::SubstituteMap(value, subs);
      }
      if (!region_args.empty()) {
        ffi::Array<Expr> new_args;
        new_args.reserve(region_args.size());
        for (const Expr &arg : region_args) {
          if (auto pe = arg.as<PrimExpr>()) {
            new_args.push_back(tl::SubstituteMap(pe.value(), subs));
          } else if (arg.same_as(old_var)) {
            new_args.push_back(new_var);
          } else {
            new_args.push_back(arg);
          }
        }
        region_args = std::move(new_args);
      }
      if (region_attrs.has_value()) {
        bool ann_changed = false;
        auto sub = ffi::make_object<ir_structure_detail::VarExprSubstitutor>(
            old_var, new_var);
        ffi::Map<ffi::String, ffi::Any> new_dict = tl::MutateAnnotationsMapWith(
            region_attrs.value()->dict,
            [&](const Expr &e) -> Expr {
              if (auto pe = e.as<PrimExpr>()) {
                return tl::SubstituteMap(pe.value(), subs);
              }
              return sub->SubstituteExpr(e);
            },
            [&](const Var &v) -> ffi::Optional<Var> {
              return v.same_as(old_var) ? ffi::Optional<Var>(new_var)
                                        : std::nullopt;
            },
            &ann_changed);
        ffi::Map<ffi::String, ffi::Any> final_dict;
        for (const auto &[k, v] : new_dict) {
          if (v.as<DictAttrsObj>() ||
              (!v.as<Expr>() && !v.as<ffi::Array<PrimExpr>>() &&
               !v.as<ffi::Array<Expr>>() &&
               !v.as<ffi::Map<Var, ffi::Array<PrimExpr>>>() &&
               !v.as<ffi::Map<TensorVar, tl::Layout>>() &&
               !v.as<ffi::Map<Var, tl::Layout>>() &&
               !v.as<ffi::Map<Var, ffi::String>>() &&
               !v.as<ffi::Map<Var, PrimExpr>>())) {
            ffi::Any mapped = sub->SubstituteAny(v);
            if (!mapped.same_as(v)) {
              ann_changed = true;
              final_dict.Set(k, std::move(mapped));
              continue;
            }
          }
          final_dict.Set(k, v);
        }
        if (ann_changed) {
          region_attrs = DictAttrs(std::move(final_dict));
        }
      }
    } else {
      auto sub = ffi::make_object<ir_structure_detail::VarExprSubstitutor>(
          old_var, new_var);
      node = sub->SubstituteAny(node);
      if (value.defined()) {
        value = sub->SubstitutePrim(value);
      }
      if (!region_args.empty()) {
        ffi::Array<Expr> new_args;
        new_args.reserve(region_args.size());
        bool changed = false;
        for (const Expr &arg : region_args) {
          Expr mapped = sub->SubstituteExpr(arg);
          changed = changed || !mapped.same_as(arg);
          new_args.push_back(std::move(mapped));
        }
        if (changed)
          region_args = std::move(new_args);
      }
      if (region_attrs.has_value()) {
        bool ann_changed = false;
        ffi::Map<ffi::String, ffi::Any> new_dict =
            sub->SubstituteStringMap(region_attrs.value()->dict, &ann_changed);
        if (ann_changed)
          region_attrs = DictAttrs(std::move(new_dict));
      }
    }
  }
  Stmt Wrap(Stmt body) const final {
    if (region_op.has_value()) {
      return RegionStmt(region_op.value(), region_args, {},
                        region_attrs.value_or(DictAttrs()),
                        SeqStmt(std::move(body)), {}, loc);
    }
    bool req_check = (key == tl::attr::kAssumeRequiresRuntimeCheck);
    Stmt assume = tl::MakeAssumeAlwaysStmt(node.as_or_throw<PrimExpr>(),
                                           req_check, std::nullopt, loc);
    if (const auto *seq = body.as<SeqStmtObj>()) {
      ffi::Array<Stmt> stmts;
      stmts.reserve(seq->size() + 1);
      stmts.push_back(std::move(assume));
      for (const Stmt &s : seq->seq) {
        stmts.push_back(s);
      }
      return SeqStmt(std::move(stmts));
    }
    return SeqStmt({std::move(assume), std::move(body)});
  }

  Any node;
  String key;
  PrimExpr value;
  Location loc;
  ffi::Optional<Op> region_op;
  ffi::Array<Expr> region_args;
  ffi::Optional<DictAttrs> region_attrs;
};

using GuardList = std::vector<std::unique_ptr<Guard>>;

// Optional pass-local state owned by an IRStructure node. Concrete extra-info
// types are declared by the pass that owns them; shared IR only defines their
// lifecycle and substitution hooks.
class IRExtraInfo {
public:
  virtual ~IRExtraInfo() = default;
  virtual std::unique_ptr<IRExtraInfo> Clone() const = 0;
  virtual void SubstituteVar(const Var &, const Var &) {}
};

// Structural and dependency-analysis state shared by both local IR phases.
class IRStructure {
public:
  enum class Kind { kTask, kControl };

  explicit IRStructure(std::unique_ptr<IRExtraInfo> extra_info = nullptr)
      : extra_info_(std::move(extra_info)) {}

  virtual ~IRStructure() = default;
  virtual Kind GetKind() const = 0;
  virtual std::shared_ptr<IRStructure> Clone() const = 0;

  // The parent does not own this node; ownership remains with the parent's
  // shared_ptr fields. Root nodes have no parent.
  IRStructure *GetParent() { return parent_; }
  const IRStructure *GetParent() const { return parent_; }
  void SetParent(IRStructure *parent) {
    ICHECK(parent != this) << "An IRStructure node cannot parent itself";
    parent_ = parent;
  }

  // Return whether this node is the given ancestor or lies in its subtree.
  bool IsWithin(const IRStructure *ancestor) const {
    for (const IRStructure *node = this; node != nullptr;
         node = node->GetParent()) {
      if (node == ancestor)
        return true;
    }
    return false;
  }

  // Return the lowest common ancestor with another node. Nodes in different
  // top-level trees have no explicit common ancestor and return null.
  IRStructure *GetLowestCommonAncestor(IRStructure *other);

  // Return the structural path from an ancestor to this node, inclusive. A
  // null ancestor means the root of this node's tree.
  std::vector<IRStructure *> PathFrom(IRStructure *ancestor = nullptr);

  // Return the ancestor's direct child on the path to this node. The argument
  // must be a strict ancestor of this node.
  IRStructure *GetChildOnPathFrom(IRStructure *ancestor);

  template <typename T> T *GetExtraInfo() {
    ICHECK(extra_info_ != nullptr) << "Expected pass-local IR extra info";
    return static_cast<T *>(extra_info_.get());
  }

  // Guard deltas introduced at this node relative to its nearest
  // surviving structural ancestor.
  const GuardList &GetGuards() const { return guards_; }
  // Return whether condition or attribute-node guards access this storage.
  bool GuardsTouchStorage(const Var &storage) const;
  PrimExpr GetConditionGuard() const;
  bool HasGuards() const { return !guards_.empty(); }
  // True iff the node carries a real *conditional* guard
  bool HasConditions() const {
    for (const auto &guard : guards_) {
      if (guard->IsCondition())
        return true;
    }
    return false;
  }
  void SetGuards(GuardList guards) { guards_ = std::move(guards); }
  // Prepend a conditional guard (the delta stack is built outermost-last, so
  // new outer guards go to the front).
  void PrependCondition(const PrimExpr &cond) {
    guards_.insert(guards_.begin(), std::make_unique<ConditionGuard>(cond));
  }
  // Prepend an attribute/region guard wrapper supported by AutoSchedule.
  void PrependAttribute(const Any &node, const String &key,
                        const PrimExpr &value, const Location &loc) {
    guards_.insert(guards_.begin(),
                   std::make_unique<AttributeGuard>(node, key, value, loc));
  }

  // Pipeline stage assigned by the Z3 scheduler: producer = 0, consumers are
  // positive (value = latency in stages). See lower_scheduled_tir.cc.
  int GetStage() const { return stage_; }
  void SetStage(int stage) { stage_ = stage; }

  // Task cost carried by T.Task annotations or synthesized for a ControlNode.
  // These are ordinary IR properties used by scheduling and dependency
  // analysis, rather than scratch state owned by one pass.
  void SetLatency(int64_t latency) { latency_ = latency; }
  int64_t GetLatency() const { return latency_; }
  void SetII(int64_t ii) { ii_ = ii; }
  int64_t GetII() const { return ii_; }

  // Position in the scheduled sibling list. Together with stage this determines
  // the emitted software-pipeline order inside the current parent.
  size_t GetIndex() const { return index_; }
  void SetIndex(size_t index) { index_ = index; }

  // Helper methods for safe casting
  bool IsTask() const { return GetKind() == Kind::kTask; }
  bool IsControl() const { return GetKind() == Kind::kControl; }

  // Substitute a var inside this node's own guard deltas. Call from each
  // node's SubstituteVar override so core specialization reaches both If
  // conditions and propagated attribute guards.
  void SubstituteVarInGuards(const Var &old_var, const Var &new_var) {
    for (auto &guard : guards_) {
      guard->SubstituteVar(old_var, new_var);
    }
  }
  void SubstituteVarInStorageRoots(const Var &old_var, const Var &new_var) {
    if (!storage_roots_ || old_var.same_as(new_var))
      return;
    bool found = false;
    for (const auto &[k, v] : *storage_roots_) {
      if (k.same_as(old_var) || v.same_as(old_var)) {
        found = true;
        break;
      }
    }
    if (!found)
      return;
    auto updated = std::make_shared<TensorStorageRootMap>();
    updated->reserve(storage_roots_->size());
    for (const auto &[k, v] : *storage_roots_) {
      Var nk = k.same_as(old_var) ? new_var : k;
      Var nv = v.same_as(old_var) ? new_var : v;
      updated->insert_or_assign(std::move(nk), std::move(nv));
    }
    storage_roots_ = std::move(updated);
  }

  void SetStorageRoots(std::shared_ptr<const TensorStorageRootMap> roots) {
    storage_roots_ = std::move(roots);
  }
  const std::shared_ptr<const TensorStorageRootMap> &GetStorageRoots() const {
    return storage_roots_;
  }
  Var StorageRoot(const Expr &source) const {
    Var v = source.as_or_throw<Var>();
    if (storage_roots_) {
      return ResolveTensorStorageRoot(v, *storage_roots_);
    }
    return v;
  }

  void CopyBaseMetadataFrom(const IRStructure &other) {
    guards_.clear();
    guards_.reserve(other.guards_.size());
    for (const auto &guard : other.guards_) {
      guards_.push_back(guard->Clone());
    }
    storage_roots_ = other.storage_roots_;
    stage_ = other.stage_;
    index_ = other.index_;
    latency_ = other.latency_;
    ii_ = other.ii_;
  }

  // Resource pipe bitmask (accessible by all IR nodes)
  virtual uint16_t GetPipeMask() const = 0;
  bool UsesPipe(ResourcePipe pipe) const {
    return (GetPipeMask() & static_cast<uint16_t>(pipe)) != 0;
  }
  bool UsesOnlyPipe(ResourcePipe pipe) const {
    return GetPipeMask() == static_cast<uint16_t>(pipe);
  }

  // HBM port-contention bitmask. Composite nodes OR-aggregate descendants;
  // only TaskNode stores a settable mask.
  virtual uint16_t GetHbmMask() const = 0;

  // Logical access regions. Physical footprints are derived from current IR.
  virtual std::vector<TensorRegion> GetReadRegions() const = 0;
  virtual std::vector<TensorRegion> GetWriteRegions() const = 0;

  // Storage identity is the root allocation Var (resolved across decl_tensor
  // views), so aliases with different shapes and strides are treated as
  // accesses to the same physical allocation.
  bool ReadsStorage(const Var &storage) const {
    for (const TensorRegion &region : GetReadRegions()) {
      if (StorageRoot(region->source).same_as(storage))
        return true;
    }
    return false;
  }
  bool WritesStorage(const Var &storage) const {
    for (const TensorRegion &region : GetWriteRegions()) {
      if (StorageRoot(region->source).same_as(storage))
        return true;
    }
    return false;
  }
  bool TouchesStorage(const Var &storage) const {
    return ReadsStorage(storage) || WritesStorage(storage);
  }

  // Return unique on-chip storage identities touched by this node. Composite
  // nodes include their complete subtree through GetRead/WriteRegions().
  // MX scale-factor handles count as storage here so the multi-buffer
  // eligibility planner claims an owner loop for them; their version count
  // is never chosen independently — AutoSchedule copies it from the bound
  // data tile after selection.
  std::vector<Var> GetOnChipStorages() const {
    std::vector<Var> storages;
    std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual> seen;
    auto collect = [&](const std::vector<TensorRegion> &regions) {
      for (const TensorRegion &region : regions) {
        if (auto tv = region->source.as<tirx::TensorVar>()) {
          Var root = StorageRoot(tv.value());
          if ((IsAscendOnChipBuffer(tv.value()) || IsL0SFBuffer(tv.value())) &&
              seen.insert(root).second) {
            storages.push_back(root);
          }
        }
      }
    };
    collect(GetReadRegions());
    collect(GetWriteRegions());
    return storages;
  }

  // Variable access (used for dependency analysis)
  virtual std::vector<Var> GetReadVars() const = 0;
  virtual std::vector<Var> GetWriteVars() const = 0;

  // Substitute a variable throughout this IR node
  virtual void SubstituteVar(const Var &old_var, const Var &new_var) = 0;

  // Special scalar registers this node *writes* (bitmask of SpecialRegister).
  // Only leaf config/control intrinsics write; everything else returns 0.
  virtual uint16_t GetSpecialWriteMask() const { return 0; }

  // Special scalar registers this node *reads*:
  //   Cube (MAD) reads HF32 mode and MAD direction (derived from the Cube pipe)
  //   padded GM->UB copies read the pad-value register (only copies that carry
  //     data_select / pad_value)
  //   loop_break is a fence: every node implicitly reads the loop-control
  //     register, so any loop_break write orders against all siblings.
  uint16_t GetSpecialReadMask() const {
    uint16_t mask = static_cast<uint16_t>(SpecialRegister::kLoopControl);
    if (UsesPipe(ResourcePipe::kCube)) {
      mask |= static_cast<uint16_t>(SpecialRegister::kHf32Mode) |
              static_cast<uint16_t>(SpecialRegister::kMmadDirection);
    }
    if (ReadsPadValueRegister())
      mask |= static_cast<uint16_t>(SpecialRegister::kPadValue);
    if (ReadsAtomicRegister())
      mask |= static_cast<uint16_t>(SpecialRegister::kAtomicMode);
    mask |= PipeSpecialRegisterMask(GetPipeMask());
    return mask;
  }

  // Whether this node contains a padded GM->UB copy.
  virtual bool ReadsPadValueRegister() const { return false; }

  // Whether this node contains a copy that stores to GM.
  virtual bool ReadsAtomicRegister() const { return false; }

  bool WritesSpecialRegister(SpecialRegister reg) const {
    return (GetSpecialWriteMask() & static_cast<uint16_t>(reg)) != 0;
  }

  // Whether this node is the loop_break marker (writes the loop-control
  // register). Used by core broadcast + sequence scans.
  bool ContainsLoopBreak() const {
    return WritesSpecialRegister(SpecialRegister::kLoopControl);
  }

protected:
  std::unique_ptr<IRExtraInfo> CloneExtraInfo() const {
    return extra_info_ ? extra_info_->Clone() : nullptr;
  }
  void SubstituteVarInExtraInfo(const Var &old_var, const Var &new_var) {
    if (extra_info_)
      extra_info_->SubstituteVar(old_var, new_var);
  }

private:
  IRStructure *parent_{nullptr};
  std::unique_ptr<IRExtraInfo> extra_info_;
  std::shared_ptr<const TensorStorageRootMap> storage_roots_;
  GuardList guards_;
  int stage_{0};
  size_t index_{0};
  int64_t latency_{0};
  int64_t ii_{0};
};

// Task node: one atomic scheduler node. Ordinary tasks contain one statement;
// an explicit Task marker may group a structured sequence into this one
// node while scheduling and dependency analysis keep it atomic.
class TaskNode : public IRStructure {
public:
  explicit TaskNode(std::unique_ptr<IRExtraInfo> extra_info = nullptr)
      : IRStructure(std::move(extra_info)) {}

  Stmt stmt{ffi::UnsafeInit{}};

  // Snapshot of the surrounding-scope ConstrSet at the moment this task was
  // built or decoded. Captures ancestor For ranges, Bind definitions,
  // kernel-block launch_thread iter ranges, assume_always, and
  // If / Select branch guards. Populated by the scheduled-TIR builder
  // or decoder when the TaskNode is constructed; consumed by
  // RegionsMayConflict so the prover sees the symbol environment each region
  // was written under.
  ConstrSet outer_ctx;

  // Return the constraints available immediately before this task's own
  // condition guards take effect. This retains enclosing control and prior
  // Bind facts without assuming the conclusion of a guard implication proof.
  ConstrSet GetContextBeforeConditionGuards() const;

  Kind GetKind() const override { return Kind::kTask; }

  // Resource pipe mask
  uint16_t GetPipeMask() const override { return pipe_mask_; }
  uint16_t GetHbmMask() const override { return hbm_mask_; }

  // Special scalar registers written by this leaf (config/control intrinsics).
  uint16_t GetSpecialWriteMask() const override { return special_write_mask_; }

  // A padded GM->UB copy (data_select / pad_value) in this leaf reads the
  // pad-value register.
  bool ReadsPadValueRegister() const override { return reads_pad_value_; }

  // A copy that stores to GM in this leaf reads the atomic-mode register.
  bool ReadsAtomicRegister() const override { return reads_atomic_; }

  // Logical access regions. Physical footprints are derived from current IR.
  std::vector<TensorRegion> GetReadRegions() const override {
    return read_regions_;
  }
  std::vector<TensorRegion> GetWriteRegions() const override {
    return write_regions_;
  }
  std::vector<Var> GetReadVars() const override { return read_vars_; }
  std::vector<Var> GetWriteVars() const override { return write_vars_; }

  // Setters
  void SetPipeMask(uint16_t mask) { pipe_mask_ = mask; }
  void SetHbmMask(uint16_t mask) { hbm_mask_ = mask; }
  void SetSpecialWriteMask(uint16_t mask) { special_write_mask_ = mask; }
  void SetReadsPadValue(bool v) { reads_pad_value_ = v; }
  void SetReadsAtomic(bool v) { reads_atomic_ = v; }
  void MarkPerCoreTask() { is_per_core_task_ = true; }
  bool IsPerCoreTask() const { return is_per_core_task_; }
  void AddSpecialWrite(SpecialRegister reg) {
    special_write_mask_ |= static_cast<uint16_t>(reg);
  }
  void SetReadRegions(const std::vector<TensorRegion> &regions) {
    read_regions_ = regions;
  }
  void SetWriteRegions(const std::vector<TensorRegion> &regions) {
    write_regions_ = regions;
  }
  const ffi::Map<Var, ffi::Optional<PrimExpr>> &GetL0Pitches() const {
    return l0_pitches_;
  }
  ffi::Optional<PrimExpr> GetL0Pitch(const Var &storage) const {
    auto it = l0_pitches_.find(storage);
    return it == l0_pitches_.end() ? ffi::Optional<PrimExpr>() : (*it).second;
  }
  void SetL0Pitches(const ffi::Map<Var, ffi::Optional<PrimExpr>> &pitches) {
    l0_pitches_ = pitches;
  }
  void SetReadVars(const std::vector<Var> &vars) { read_vars_ = vars; }
  void SetWriteVars(const std::vector<Var> &vars) { write_vars_ = vars; }
  void SubstituteVar(const Var &old_var, const Var &new_var) override {
    if (old_var.same_as(new_var))
      return;
    ffi::Map<Var, PrimExpr> substitution;
    ffi::ObjectPtr<ir_structure_detail::VarExprSubstitutor> expr_sub;
    if (auto pv = new_var.as<PrimExpr>()) {
      substitution.Set(old_var, pv.value());
    } else {
      expr_sub = ffi::make_object<ir_structure_detail::VarExprSubstitutor>(
          old_var, new_var);
    }
    auto sub_prim = [&](const PrimExpr &e) {
      return !substitution.empty() ? tl::SubstituteMap(e, substitution)
                                   : expr_sub->SubstitutePrim(e);
    };
    auto substitute_vars = [&](std::vector<Var> &vars) {
      for (auto &var : vars) {
        if (var.same_as(old_var))
          var = new_var;
      }
    };
    auto substitute_regions = [&](std::vector<TensorRegion> &regions) {
      for (auto &region : regions) {
        Expr source = region->source.same_as(old_var) ? Expr(new_var)
                                                      : region->source;
        ffi::Array<Range> new_ranges;
        new_ranges.reserve(region->region.size());
        for (const Range &r : region->region) {
          PrimExpr begin = sub_prim(r->begin);
          PrimExpr extent = sub_prim(r->extent);
          new_ranges.push_back(Range::FromMinExtent(begin, extent));
        }
        region = TensorRegion(std::move(source), std::move(new_ranges),
                              region->ty, region->loc);
      }
    };
    substitute_vars(read_vars_);
    substitute_vars(write_vars_);
    substitute_regions(read_regions_);
    substitute_regions(write_regions_);
    ffi::Map<Var, ffi::Optional<PrimExpr>> pitches;
    for (const auto &[storage, pitch] : l0_pitches_) {
      pitches.Set(storage.same_as(old_var) ? new_var : storage,
                  pitch.has_value()
                      ? ffi::Optional<PrimExpr>(sub_prim(pitch.value()))
                      : std::nullopt);
    }
    l0_pitches_ = std::move(pitches);
    if (!substitution.empty()) {
      outer_ctx = outer_ctx.Substitute(substitution);
      if (stmt.defined()) {
        stmt = tl::SubstituteStmtWithCallAttrs(stmt, substitution);
      }
    } else {
      outer_ctx = expr_sub->SubstituteConstrSet(outer_ctx);
      if (stmt.defined()) {
        stmt = expr_sub->SubstituteStmt(stmt);
      }
    }
    SubstituteVarInStorageRoots(old_var, new_var);
    SubstituteVarInGuards(old_var, new_var);
    SubstituteVarInExtraInfo(old_var, new_var);
  }
  void SetCoreMask(CoreMask core_mask) {
    ICHECK(IsValidCoreMask(core_mask));
    core_mask_ = core_mask;
  }
  CoreMask GetCoreMask() const { return core_mask_; }

  // Clone method
  std::shared_ptr<IRStructure> Clone() const override;

  // Helper methods to add regions (for incremental analysis)
  void AddReadRegion(const TensorRegion &region) {
    for (const auto &existing : read_regions_) {
      if (existing->source.same_as(region->source) &&
          RegionsEqual(existing->region, region->region)) {
        return;
      }
    }
    read_regions_.push_back(region);
  }

  void AddWriteRegion(const TensorRegion &region) {
    for (const auto &existing : write_regions_) {
      if (existing->source.same_as(region->source) &&
          RegionsEqual(existing->region, region->region)) {
        return;
      }
    }
    write_regions_.push_back(region);
  }

  void AddReadVar(const Var &var) {
    for (const auto &existing : read_vars_) {
      if (existing.same_as(var))
        return;
    }
    read_vars_.push_back(var);
  }
  void AddWriteVar(const Var &var) {
    for (const auto &existing : write_vars_) {
      if (existing.same_as(var))
        return;
    }
    write_vars_.push_back(var);
  }

private:
  // Resource pipe mask (bitmask of ResourcePipe values)
  uint16_t pipe_mask_{0};
  uint16_t hbm_mask_{0};
  // Special scalar registers written by this leaf (bitmask of SpecialRegister).
  uint16_t special_write_mask_{0};
  // Whether a padded GM->UB copy in this leaf reads the pad-value register.
  bool reads_pad_value_{false};
  bool reads_atomic_{false};
  // A T.PerCoreTask is scheduled as one logical group. When InsertSync
  // materializes synchronization, same-core syncs are moved beside each
  // inferred or explicitly marked candidate.
  bool is_per_core_task_{false};

  // Logical access regions. Physical footprints are derived from current IR.
  std::vector<TensorRegion> read_regions_;
  std::vector<TensorRegion> write_regions_;
  ffi::Map<Var, ffi::Optional<PrimExpr>> l0_pitches_;
  std::vector<Var> read_vars_;
  std::vector<Var> write_vars_;

  CoreMask core_mask_{kCoreUnassigned};
};

// Control node: contains a For operation and an ordered list of child
// IRStructures (the loop body). The SequenceNode level was removed: the loop
// body's ordered children live directly here.
class ControlNode : public IRStructure {
public:
  explicit ControlNode(std::unique_ptr<IRExtraInfo> extra_info = nullptr)
      : IRStructure(std::move(extra_info)) {}

  For control{ffi::UnsafeInit{}}; // The For operation
  std::shared_ptr<TaskNode> task;
  std::vector<std::shared_ptr<IRStructure>> children;

  Kind GetKind() const override { return Kind::kControl; }

  bool BodyHasLoopBreak() const {
    for (const auto &child : children) {
      if (child && child->ContainsLoopBreak())
        return true;
    }
    return false;
  }

  // Resource pipe mask (aggregate from children)
  uint16_t GetPipeMask() const override {
    uint16_t mask = 0;
    for (const auto &child : children) {
      if (child)
        mask |= child->GetPipeMask();
    }
    return mask;
  }
  uint16_t GetHbmMask() const override {
    uint16_t mask = 0;
    for (const auto &child : children) {
      if (child)
        mask |= child->GetHbmMask();
    }
    return mask;
  }

  // Special-register writes survive the control boundary and must order
  // sibling nodes outside the loop. loop_break is the sole exception: it only
  // controls the loop that directly contains it and must not fence outer
  // siblings.
  uint16_t GetSpecialWriteMask() const override {
    uint16_t mask = task ? task->GetSpecialWriteMask() : 0;
    for (const auto &child : children) {
      if (child)
        mask |= child->GetSpecialWriteMask();
    }
    return mask & static_cast<uint16_t>(
                      ~static_cast<uint16_t>(SpecialRegister::kLoopControl));
  }

  // A loop reads the pad-value register if any child (or its own task) contains
  // a padded GM->UB copy.
  bool ReadsPadValueRegister() const override {
    for (const auto &child : children) {
      if (child && child->ReadsPadValueRegister())
        return true;
    }
    return task && task->ReadsPadValueRegister();
  }

  // A loop reads the atomic register if any child (or its own task) stores to
  // GM.
  bool ReadsAtomicRegister() const override {
    for (const auto &child : children) {
      if (child && child->ReadsAtomicRegister())
        return true;
    }
    return task && task->ReadsAtomicRegister();
  }

  // Memory access regions (aggregate from children & task)
  std::vector<TensorRegion> GetReadRegions() const override {
    std::vector<TensorRegion> regions;
    for (const auto &child : children) {
      if (child) {
        auto child_regions = child->GetReadRegions();
        regions.insert(regions.end(), child_regions.begin(),
                       child_regions.end());
      }
    }
    if (task) {
      auto task_regions = task->GetReadRegions();
      regions.insert(regions.end(), task_regions.begin(), task_regions.end());
    }
    return regions;
  }
  std::vector<TensorRegion> GetWriteRegions() const override {
    std::vector<TensorRegion> regions;
    for (const auto &child : children) {
      if (child) {
        auto child_regions = child->GetWriteRegions();
        regions.insert(regions.end(), child_regions.begin(),
                       child_regions.end());
      }
    }
    if (task) {
      auto task_regions = task->GetWriteRegions();
      regions.insert(regions.end(), task_regions.begin(), task_regions.end());
    }
    return regions;
  }

  // Variable access (aggregate from children & task)
  std::vector<Var> GetReadVars() const override {
    std::vector<Var> vars;
    for (const auto &child : children) {
      if (child) {
        auto child_vars = child->GetReadVars();
        vars.insert(vars.end(), child_vars.begin(), child_vars.end());
      }
    }
    if (task) {
      auto task_vars = task->GetReadVars();
      vars.insert(vars.end(), task_vars.begin(), task_vars.end());
    }
    return vars;
  }
  std::vector<Var> GetWriteVars() const override {
    std::vector<Var> vars;
    for (const auto &child : children) {
      if (child) {
        auto child_vars = child->GetWriteVars();
        vars.insert(vars.end(), child_vars.begin(), child_vars.end());
      }
    }
    if (task) {
      auto task_vars = task->GetWriteVars();
      vars.insert(vars.end(), task_vars.begin(), task_vars.end());
    }
    return vars;
  }

  void SubstituteVar(const Var &old_var, const Var &new_var) override {
    if (old_var.same_as(new_var))
      return;
    ffi::Map<Var, PrimExpr> substitution;
    if (auto pv = new_var.as<PrimExpr>()) {
      substitution.Set(old_var, pv.value());
    }
    for (auto &child : children) {
      if (child)
        child->SubstituteVar(old_var, new_var);
    }
    if (task)
      task->SubstituteVar(old_var, new_var);
    if (!substitution.empty()) {
      For new_for = control;
      ForObj *for_node = new_for.CopyOnWrite();
      for_node->begin = tl::SubstituteMap(control->begin, substitution);
      for_node->end = tl::SubstituteMap(control->end, substitution);
      for_node->step = tl::SubstituteMap(control->step, substitution);
      bool ann_changed = false;
      ffi::Map<ffi::String, ffi::Any> new_annos = tl::MutateAnnotationsMapWith(
          control->annotations,
          [&](const Expr &e) -> Expr {
            if (auto pe = e.as<PrimExpr>()) {
              return tl::SubstituteMap(pe.value(), substitution);
            }
            return e.same_as(old_var) ? Expr(new_var) : e;
          },
          [&](const Var &v) -> ffi::Optional<Var> {
            return v.same_as(old_var) ? ffi::Optional<Var>(new_var)
                                      : std::nullopt;
          },
          &ann_changed);
      if (ann_changed) {
        for_node->annotations = std::move(new_annos);
      }
      control = std::move(new_for);
      loop_body_ctx_ = loop_body_ctx_.Substitute(substitution);
    } else {
      auto expr_sub =
          ffi::make_object<ir_structure_detail::VarExprSubstitutor>(old_var,
                                                                    new_var);
      PrimExpr new_begin = expr_sub->SubstitutePrim(control->begin);
      PrimExpr new_end = expr_sub->SubstitutePrim(control->end);
      PrimExpr new_step = expr_sub->SubstitutePrim(control->step);
      bool ann_changed = false;
      ffi::Map<ffi::String, ffi::Any> new_annos =
          expr_sub->SubstituteStringMap(control->annotations, &ann_changed);
      if (!new_begin.same_as(control->begin) ||
          !new_end.same_as(control->end) || !new_step.same_as(control->step) ||
          ann_changed) {
        For new_for = control;
        ForObj *for_node = new_for.CopyOnWrite();
        for_node->begin = std::move(new_begin);
        for_node->end = std::move(new_end);
        for_node->step = std::move(new_step);
        if (ann_changed) {
          for_node->annotations = std::move(new_annos);
        }
        control = std::move(new_for);
      }
      loop_body_ctx_ = expr_sub->SubstituteConstrSet(loop_body_ctx_);
    }
    SubstituteVarInStorageRoots(old_var, new_var);
    SubstituteVarInGuards(old_var, new_var);
    SubstituteVarInExtraInfo(old_var, new_var);
  }

  // Clone method
  std::shared_ptr<IRStructure> Clone() const override;

  int64_t GetTripCount() const {
    AnalyzerContext analyzer;
    if (task)
      task->outer_ctx.Populate(analyzer);
    return GetSerialTripCount(control, &analyzer);
  }

  ControlNode *GetParentControl() {
    IRStructure *parent = GetParent();
    if (parent == nullptr)
      return nullptr;
    ICHECK(parent->IsControl());
    return static_cast<ControlNode *>(parent);
  }

  const ControlNode *GetParentControl() const {
    const IRStructure *parent = GetParent();
    if (parent == nullptr)
      return nullptr;
    ICHECK(parent->IsControl());
    return static_cast<const ControlNode *>(parent);
  }

  // Return the root-to-this chain of enclosing loop controls, inclusive.
  std::vector<const ControlNode *> GetAncestorControls() const {
    std::vector<const ControlNode *> controls;
    for (const ControlNode *control = this; control != nullptr;
         control = control->GetParentControl()) {
      controls.push_back(control);
    }
    std::reverse(controls.begin(), controls.end());
    return controls;
  }

  // Constraints available when proving facts about this loop body: the loop's
  // outer context, iteration range, non-empty condition, and direct top-level
  // Bind definitions. Conditional definitions retain their definition guards.
  void InitializeLoopBodyContext();
  const ConstrSet &GetLoopBodyContext() const { return loop_body_ctx_; }

  ControlNode *GetOutermostControl() {
    ControlNode *outermost = this;
    while (ControlNode *parent = outermost->GetParentControl())
      outermost = parent;
    return outermost;
  }

  bool IsMultiBufferEligible(const Var &storage) const {
    auto annotation = control->annotations.Get(kMultiBufferEligible);
    if (!annotation.has_value())
      return false;
    for (const Var &eligible :
         annotation.value().cast<ffi::Array<Var>>()) {
      if (eligible.same_as(storage))
        return true;
    }
    return false;
  }

  bool BodyTouchesStorage(const Var &storage) const {
    for (const auto &child : children) {
      if (child && child->TouchesStorage(storage))
        return true;
    }
    return false;
  }

private:
  ConstrSet loop_body_ctx_;
};

// Pass-local multi-buffer owner loops keyed by storage identity. Each owner
// vector follows tree order at collection time and remains valid while the
// decoded IRStructure tree is alive.
using MultiBufferOwnerMap = std::unordered_map<Var, std::vector<ControlNode *>,
                                               ffi::ObjectPtrHash,
                                               ffi::ObjectPtrEqual>;

// Compare root-to-node (stage, index) paths. Returns -2 when lhs is an
// ancestor of rhs, +2 when rhs is an ancestor of lhs, and -1/+1 for ordinary
// lexicographic order. A null node is the virtual root above every tree.
int CompareIRStructure(IRStructure *lhs, IRStructure *rhs);

// Flatten the current iteration over a loop and all of its ancestors. The
// kernel top level (null) has iteration zero.
PrimExpr CalculateIterationCount(ControlNode *loop = nullptr);

// ConstrSet-populated analyzers are proof-only. Their rewrites must never enter
// emitted IR because the context may contain freshened mutable reads.
bool GuardsEquivalent(const PrimExpr &a, const PrimExpr &b,
                      const ConstrSet &outer_ctx);
bool GuardImplies(const PrimExpr &premise, const PrimExpr &conclusion,
                  const ConstrSet &outer_ctx);
Stmt WrapWithGuard(Stmt stmt, const PrimExpr &guard);

inline bool IsRegisterRegion(const TensorRegion &region) {
  auto tv = region->source.as<tirx::TensorVar>();
  if (!tv.has_value())
    return false;
  String scope = tv.value().scope().name();
  return scope == "local" || scope == "local.var" || scope == "local.fragment";
}

// Variables recomputed within a loop and its enclosing loops, for proving
// stability across repeated entries of a nested owner.
std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
CollectIterationVariantVars(ControlNode *scope);

void CollectAllTaskNodes(IRStructure *node, std::vector<TaskNode *> &all_tasks);

inline void
CollectAllTaskNodes(const std::vector<std::shared_ptr<IRStructure>> &nodes,
                    std::vector<TaskNode *> &all_tasks) {
  for (const auto &node : nodes)
    CollectAllTaskNodes(node.get(), all_tasks);
}

// Debug logging helpers.
void PrintIRStructure(const IRStructure *node, int indent = 0);

} // namespace ascend
} // namespace tl
} // namespace tvm
