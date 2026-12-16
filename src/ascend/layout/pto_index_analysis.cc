/*!
 * \file pto_index_analysis.cc
 * \brief Low-level read-only index/address analysis shared by PTO lane-layout
 * planning and the PTO Verify/Vectorize consumers (see pto_index_analysis.h).
 */

#include "pto_index_analysis.h"

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/op.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "op/builtin.h"

namespace tvm {
namespace tl {
namespace pto {

using namespace tirx;
using ffi::GetRef;
using ffi::Map;
using ffi::ObjectRef;

namespace {

// Substitute `from` -> `to` inside an expression DAG with memoization.
class VarSubstituter : public tvm::ExprMutator {
public:
  VarSubstituter(const VarObj *from, PrimExpr to)
      : from_(from), to_(std::move(to)) {}

  using tvm::ExprMutator::Mutate;
  using tvm::ExprMutator::Mutate_;

  ffi::UnchangedOr<ffi::Any>
  Mutate(ffi::AnyView value,
         ffi::InplaceMode inplace_mode = ffi::InplaceMode::kDisallow) final {
    (void)inplace_mode;
    const auto *obj = value.as<ffi::Object>();
    if (obj == nullptr) {
      return ffi::Any(value);
    }
    if (auto it = memo_.find(obj); it != memo_.end()) {
      if (!it->second.has_value()) {
        return ffi::Unchanged();
      }
      return ffi::Any(it->second.value());
    }
    auto res = tvm::ExprMutator::Mutate(value, ffi::InplaceMode::kDisallow);
    if (res.IsUnchanged()) {
      memo_.emplace(obj, std::nullopt);
      return ffi::Unchanged();
    }
    ffi::Any replaced = std::move(res).ValueUnchecked();
    memo_.emplace(obj, replaced);
    return replaced;
  }

private:
  ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    (void)inplace_mode;
    if (op == from_) {
      return Expr(to_);
    }
    return ffi::Unchanged();
  }
  const VarObj *from_;
  PrimExpr to_;
  std::unordered_map<const ffi::Object *, std::optional<ffi::Any>> memo_;
};

} // namespace

PrimExpr SubstituteVar(const PrimExpr &expr, const VarObj *from, PrimExpr to) {
  auto mutator = ffi::make_object<VarSubstituter>(from, std::move(to));
  return mutator->Mutate(expr).ValueOrUnchanged(expr);
}

std::pair<int64_t, int64_t> CheckedPtoPadding(int64_t extent, int64_t lanes) {
  // The PTO lane loop indexes with int32, so any extent above the int32
  // range can never execute; rejecting it here (before the padding
  // addition) also makes an int64 overflow of extent + pad impossible:
  // with extent <= INT32_MAX and lanes <= 256, extent + pad stays far
  // below INT64_MAX.
  if (extent < 0) {
    std::ostringstream oss;
    oss << "PTO extent " << extent << " must be non-negative";
    throw PtoAnalysisError(oss.str());
  }
  if (lanes <= 0) {
    std::ostringstream oss;
    oss << "PTO lanes " << lanes << " must be positive";
    throw PtoAnalysisError(oss.str());
  }
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  if (extent > kMaxIndex) {
    std::ostringstream oss;
    oss << "PTO extent " << extent << " exceeds the int32 index space (max "
        << kMaxIndex << ")";
    throw PtoAnalysisError(oss.str());
  }
  const int64_t rem = extent % lanes;
  const int64_t pad = rem == 0 ? 0 : lanes - rem;
  // Classified re-check: an extent within int32 still gets a distinct
  // diagnostic when the padded value itself crosses the boundary (check before
  // addition to avoid signed int64 overflow when lanes is huge).
  if (pad > kMaxIndex - extent) {
    std::ostringstream oss;
    oss << "PTO padded extent exceeds the int32 index space (max " << kMaxIndex
        << ") for extent=" << extent << ", lanes=" << lanes;
    throw PtoAnalysisError(oss.str());
  }
  const int64_t padded = extent + pad;
  return {pad, padded};
}

Optional<PrimExpr> ResolveIndexAliases(const PrimExpr &index,
                                       const Map<Var, PrimExpr> &bind_env) {
  if (bind_env.empty()) {
    return index;
  }
  // A Bind definition containing a TensorLoad is an SSA
  // *value*, not a coordinate alias — never expand it into a memory read.
  // The check runs at *every* substitution step (not only on the original
  // index) so the value-identity rule propagates through coordinate
  // alias chains (alias = saved; ... A[i + alias - IDX[i]]).
  auto def_is_pure_coordinate = [&](const PrimExpr &def_expr) {
    bool has_load = false;
    std::unordered_set<const ffi::Object *> visited;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        def_expr,
        [&](const TensorLoadObj *) -> ffi::Expected<ffi::WalkResult> {
          has_load = true;
          return ffi::WalkResult::Interrupt();
        },
        [&](const ExprObj *node) -> ffi::Expected<ffi::WalkResult> {
          if (!visited.insert(node).second) {
            return ffi::WalkResult::Skip();
          }
          return ffi::WalkResult::Advance();
        },
        [&](const TypeObj *) -> ffi::Expected<ffi::WalkResult> {
          return ffi::WalkResult::Skip();
        });
    return !has_load;
  };
  constexpr int kMaxDepth = 64;
  // Expression-size budget. The depth cap alone is not enough —
  // every substitution round can double the expression (x1 = i + i;
  // x2 = x1 + x1; ...), so a 26-deep chain already exploded to 2^26 nodes
  // and died minutes later on a raw tvm int32-literal assertion instead of
  // a diagnostic. Count the nodes after each round and reject once the
  // budget is exceeded. Legal chains (plain var aliases, (i + x) - x
  // style cancellations) stay far below the budget and resolve quickly.
  constexpr int64_t kMaxNodes = 4096;
  // Walk expanded tree nodes (no visited set) with an early cap at kMaxNodes +
  // 1 so exponentially shared DAGs (x_k = x_{k-1} + x_{k-1}) are rejected in
  // O(kMaxNodes) without undercounting repeated variables.
  auto exceeds_node_budget = [](const PrimExpr &expr) {
    int64_t nodes = 0;
    bool exceeded = false;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        expr,
        [&](const ExprObj *) -> ffi::Expected<ffi::WalkResult> {
          if (++nodes > kMaxNodes) {
            exceeded = true;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Advance();
        },
        [&](const TypeObj *) -> ffi::Expected<ffi::WalkResult> {
          return ffi::WalkResult::Skip();
        });
    return exceeded;
  };
  bool exhausted = true;
  std::function<bool(PrimExpr &, int)> resolve = [&](PrimExpr &expr,
                                                     int depth) -> bool {
    if (depth > kMaxDepth) {
      exhausted = false;
      return false;
    }
    const VarObj *found = nullptr;
    std::unordered_set<const ffi::Object *> visited;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        expr,
        [&](const VarObj *var_obj) -> ffi::Expected<ffi::WalkResult> {
          if (!visited.insert(var_obj).second) {
            return ffi::WalkResult::Skip();
          }
          if (bind_env.count(GetRef<Var>(var_obj))) {
            found = var_obj;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Skip();
        },
        [&](const ExprObj *node) -> ffi::Expected<ffi::WalkResult> {
          if (!visited.insert(node).second) {
            return ffi::WalkResult::Skip();
          }
          return ffi::WalkResult::Advance();
        },
        [&](const TypeObj *) -> ffi::Expected<ffi::WalkResult> {
          return ffi::WalkResult::Skip();
        });
    if (found == nullptr) {
      return true;
    }
    // Check the definition *before* substituting; a load-valued
    // definition reached through any alias depth is rejected.
    const PrimExpr &def = bind_env[GetRef<Var>(found)];
    if (!def_is_pure_coordinate(def)) {
      exhausted = false;
      return false;
    }
    expr = SubstituteVar(expr, found, def);
    if (exceeds_node_budget(expr)) {
      std::ostringstream oss;
      oss << "bind alias resolution exceeded the expression-size budget ("
          << kMaxNodes
          << " nodes); the alias chain expands too much "
             "(e.g. doubling definitions like x = y + y)";
      throw PtoAnalysisError(oss.str());
    }
    return resolve(expr, depth + 1);
  };
  PrimExpr result = index;
  try {
    if (!resolve(result, 0) || !exhausted) {
      return Optional<PrimExpr>();
    }
  } catch (const ffi::Error &err) {
    // A tvm-internal failure during substitution (e.g. an int32
    // literal overflowing while an expression is rebuilt) must surface as
    // an analysis diagnostic, not a raw Check failed crash.
    throw PtoAnalysisError(
        std::string("bind alias resolution hit a tvm-internal error: ") +
        err.what());
  }
  return result;
}

bool IsSupportedAddressExpr(const PrimExpr &expr) {
  // Addresses may contain coordinate arithmetic, constants, casts
  // and pure intrinsics — anything whose per-chunk evaluation is
  // equivalent. Opaque/extern calls (call_extern is kOpaque in TVM) have
  // no lowering rule; evaluating them once per chunk instead of per
  // logical point changes the program, so they are rejected. A load
  // inside an index makes the address data-dependent: the alias resolver
  // already rejects Bind-introduced loaded indices, and a direct load
  // must follow the same rule.
  class AddressCheck : public tvm::ExprVisitor {
  public:
    using tvm::ExprVisitor::Visit;
    using tvm::ExprVisitor::Visit_;

    bool supported = true;

    ffi::Optional<ffi::VisitInterrupt> Visit(ffi::AnyView value) final {
      if (!supported) {
        return ffi::VisitInterrupt();
      }
      if (const auto *obj = value.as<ffi::Object>()) {
        if (!visited_.insert(obj).second) {
          return std::nullopt;
        }
      }
      return tvm::ExprVisitor::Visit(value);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
      if (!supported) {
        return ffi::VisitInterrupt();
      }
      // Pure index intrinsics with defined semantics may appear; only
      // known-pure builtins are currently allowed.
      // call_extern/call_pure_extern/call_llvm_intrin etc. are rejected:
      // their effect is opaque to this pass.
      if (op->op.same_as(tl::access_ptr()) ||
          op->op.same_as(tirx::address_of_op()) ||
          op->op.same_as(tirx::tensor_data_ptr_op()) ||
          op->op.same_as(tirx::ptr_byte_offset_op()) ||
          op->op.same_as(tirx::reinterpret_op())) {
        return tvm::ExprVisitor::Visit_(op);
      }
      supported = false;
      return ffi::VisitInterrupt();
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *) final {
      supported = false;
      return ffi::VisitInterrupt();
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *) final {
      return std::nullopt;
    }

  private:
    std::unordered_set<const ffi::Object *> visited_;
  };
  auto checker = ffi::make_object<AddressCheck>();
  checker->Visit(expr);
  return checker->supported;
}

} // namespace pto
} // namespace tl
} // namespace tvm
