/*!
 * \file inject_assumes.cc
 * \brief Inject assumes on tensor shape boundary checks and sub-byte stride
 *        divisibility. Also convert user-authored evaluate-form `prim.assume`
 *        calls into `tirx.assume_always` statements with runtime-check
 * metadata.
 */

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/annotation.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/assume.h"
#include "common/attr.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm::tl {

using namespace tirx;

namespace {

struct AssumeCreator {
  struct Item {
    PrimExpr expr;
    std::vector<TensorVar> tensors;
  };

  struct StrideDivisibilityItem {
    PrimExpr stride;
    int pack_factor;
    std::vector<TensorVar> tensors;
  };

  ffi::StructuralHash sh;
  ffi::StructuralEqual se;
  // Grouped by expr, since the amount of variadic shape symbols is usually
  // much smaller than tensors.
  std::vector<Item> items;
  std::unordered_map<size_t, std::vector<size_t>> buckets;

  std::vector<StrideDivisibilityItem> stride_div_items;
  std::unordered_map<size_t, std::vector<size_t>> stride_div_buckets;

  void AddExpr(const PrimExpr &e, const TensorVar &tensor) {
    size_t h = static_cast<size_t>(sh(e));
    auto &bucket = buckets[h];
    auto it = std::find_if(bucket.begin(), bucket.end(),
                           [&](size_t y) { return se(e, items[y].expr); });
    if (it == bucket.end()) {
      size_t index = items.size();
      items.push_back({e, {tensor}});
      bucket.push_back(index);
    } else {
      items[*it].tensors.push_back(tensor);
    }
  }

  void AddTensor(const TensorVar &tensor) {
    for (const PrimExpr &shape : tensor.shape()) {
      if (shape.as<IntImmObj>() != nullptr)
        continue;
      AddExpr(shape, tensor);
    }
  }

  void AddStrideExpr(const PrimExpr &stride, int pack_factor,
                     const TensorVar &tensor) {
    size_t h = static_cast<size_t>(sh(stride));
    auto &bucket = stride_div_buckets[h];
    auto it = std::find_if(bucket.begin(), bucket.end(), [&](size_t y) {
      return se(stride, stride_div_items[y].stride);
    });
    if (it == bucket.end()) {
      size_t index = stride_div_items.size();
      stride_div_items.push_back({stride, pack_factor, {tensor}});
      bucket.push_back(index);
    } else {
      auto &item = stride_div_items[*it];
      item.tensors.push_back(tensor);
      // Use the largest pack_factor (strongest constraint).
      item.pack_factor = std::max(item.pack_factor, pack_factor);
    }
  }

  void AddTensorStrides(const TensorVar &tensor) {
    int element_bits = tensor.dtype().bits() * tensor.dtype().lanes();
    if (element_bits >= 8 || !tensor.ty()->layout.has_value())
      return;
    auto pattern = tirx::MatchShapeStridePattern(tensor.ty());
    if (!pattern.has_value())
      return;
    const auto &strides = pattern.value().get<1>();
    if (strides.empty())
      return;
    int pack_factor = 8 / element_bits;
    for (size_t k = 0; k + 1 < strides.size(); ++k) {
      const PrimExpr &stride = strides[k];
      if (stride.as<IntImmObj>() != nullptr)
        continue;
      AddStrideExpr(stride, pack_factor, tensor);
    }
  }

  bool Empty() const { return items.empty() && stride_div_items.empty(); }

  std::vector<Stmt> BuildAssumes() const {
    std::vector<Stmt> stmts;
    stmts.reserve(items.size() + stride_div_items.size());
    sym::Analyzer analyzer;
    for (const auto &e : items) {
      PrimExpr simplified =
          analyzer->Simplify(prim::GE(e.expr, MakeZero(e.expr.ty())));
      std::stringstream ss;
      ss << "Buffer shape should be greater than or equal to 0: shape `"
         << e.expr << "` from buffer ";
      for (size_t i = 0; i < e.tensors.size(); ++i) {
        if (i)
          ss << ", ";
        ss << "`" << e.tensors[i]->name << "`";
      }
      stmts.push_back(MakeAssumeAlwaysStmt(std::move(simplified),
                                           /*requires_runtime_check=*/false,
                                           ffi::String(ss.str())));
    }
    // Inject stride divisibility assumes for sub-byte dtypes.
    // E.g. for fp4 (pack_factor=2), non-last-dim strides must be even.
    for (const auto &e : stride_div_items) {
      PrimExpr cond =
          prim::EQ(floormod(e.stride, MakeConst(e.stride.ty(), e.pack_factor)),
                   MakeZero(e.stride.ty()));
      std::stringstream ss;
      ss << "Sub-byte buffer stride must be divisible by " << e.pack_factor
         << ": stride `" << e.stride << "` from buffer ";
      for (size_t i = 0; i < e.tensors.size(); ++i) {
        if (i)
          ss << ", ";
        ss << "`" << e.tensors[i]->name << "`";
      }
      stmts.push_back(MakeAssumeAlwaysStmt(std::move(cond),
                                           /*requires_runtime_check=*/false,
                                           ffi::String(ss.str())));
    }
    return stmts;
  }
};

class AssumeInjector : public tirx::StmtExprMutator {
public:
  using Base = tirx::StmtExprMutator;
  using Base::Mutate;
  using Base::Mutate_;

  explicit AssumeInjector(Function f) : func_(std::move(f)) {}

  static Function Substitute(Function f) {
    auto injector = ffi::make_object<AssumeInjector>(f);
    auto body_res =
        injector->Mutate(f->body, f.unique() ? ffi::InplaceMode::kAllow
                                             : ffi::InplaceMode::kDisallow);
    SeqStmt body = body_res.UnchangedOrSameAs(f->body)
                       ? f->body
                       : std::move(body_res).ValueUnchecked();

    // If the function had no explicit host root RegionStmt, inject parameter
    // assumes at the entry of the function body.
    if (!injector->injected_func_params_) {
      AssumeCreator creator;
      injector->CollectFuncParamTensors(&creator);
      if (!creator.Empty()) {
        std::vector<Stmt> assumes = creator.BuildAssumes();
        ffi::Array<Stmt> new_seq;
        new_seq.reserve(assumes.size() + body->seq.size());
        for (Stmt &s : assumes)
          new_seq.push_back(std::move(s));
        for (const Stmt &s : body->seq)
          new_seq.push_back(s);
        body = SeqStmt(std::move(new_seq), body->loc);
      }
    }

    if (!body.same_as(f->body)) {
      f.CopyOnWrite()->body = std::move(body);
    }
    return f;
  }

private:
  void CollectFuncParamTensors(AssumeCreator *creator) const {
    for (const Var &param : func_->params) {
      if (auto tv = param.as<TensorVar>()) {
        creator->AddTensor(tv.value());
        creator->AddTensorStrides(tv.value());
      }
    }
  }

  static bool IsTensorBinding(const Stmt &stmt,
                              ffi::Optional<TensorVar> *out_tensor) {
    const auto *bind = stmt.as<BindObj>();
    if (bind == nullptr)
      return false;
    const auto *call = bind->value.as<CallObj>();
    if (call == nullptr)
      return false;
    if (!call->op.same_as(tirx::alloc_tensor_op()) &&
        !call->op.same_as(tirx::decl_tensor_op())) {
      return false;
    }
    if (auto tv = bind->var.as<TensorVar>()) {
      *out_tensor = tv.value();
      return true;
    }
    return false;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    ffi::Array<Stmt> new_seq;
    new_seq.reserve(op->seq.size());
    bool changed = false;

    for (const Stmt &orig_stmt : op->seq) {
      auto mutated = Mutate(orig_stmt, inplace_mode);
      Stmt stmt = mutated.UnchangedOrSameAs(orig_stmt)
                      ? orig_stmt
                      : std::move(mutated).ValueUnchecked();
      if (!stmt.same_as(orig_stmt)) {
        changed = true;
      }

      // Convert user-authored evaluate-form `prim.assume(cond)` into
      // `tirx.assume_always(cond)` carrying the runtime-check marker.
      if (auto assume_expr = GetAssumeExprInEvaluateForm(stmt)) {
        std::stringstream ss;
        ss << "Assume: " << assume_expr.value();
        new_seq.push_back(MakeAssumeAlwaysStmt(
            assume_expr.value(), /*requires_runtime_check=*/true,
            ffi::String(ss.str()), stmt->loc));
        changed = true;
        continue;
      }

      new_seq.push_back(stmt);

      // Inject shape/stride assumes immediately after tensor alloc/decl
      // bindings so they are in scope for all subsequent statements in this
      // sequence.
      ffi::Optional<TensorVar> bound_tensor;
      if (IsTensorBinding(stmt, &bound_tensor)) {
        AssumeCreator c;
        c.AddTensor(bound_tensor.value());
        c.AddTensorStrides(bound_tensor.value());
        if (!c.Empty()) {
          for (Stmt &assume_stmt : c.BuildAssumes()) {
            new_seq.push_back(std::move(assume_stmt));
          }
          changed = true;
        }
      }
    }

    if (!changed)
      return ffi::Unchanged();
    return SeqStmt(std::move(new_seq), op->loc);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    auto res = Base::Mutate_(op, inplace_mode);
    RegionStmt region =
        res.UnchangedOrSameAs(ffi::GetRef<Stmt>(op))
            ? ffi::GetRef<RegionStmt>(op)
            : std::move(res).ValueUnchecked().as_or_throw<RegionStmt>();

    if (IsHostMainBlock(region.get())) {
      injected_func_params_ = true;
      AssumeCreator c;
      CollectFuncParamTensors(&c);
      if (!c.Empty()) {
        std::vector<Stmt> assumes = c.BuildAssumes();
        ffi::Array<Stmt> new_seq;
        new_seq.reserve(assumes.size() + region->body->seq.size());
        for (Stmt &s : assumes)
          new_seq.push_back(std::move(s));
        for (const Stmt &s : region->body->seq)
          new_seq.push_back(s);
        return RegionStmt(region->op, region->args, region->body_params,
                          region->attrs,
                          SeqStmt(std::move(new_seq), region->body->loc),
                          region->result_vars, region->loc);
      }
    }

    if (region.same_as(ffi::GetRef<Stmt>(op)))
      return ffi::Unchanged();
    return region;
  }

  Function func_;
  bool injected_func_params_{false};
};

} // namespace

using namespace tirx::transform;

tvm::transform::Pass InjectAssumes() {
  auto pass_func = [](Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return AssumeInjector::Substitute(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.InjectAssumes");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.InjectAssumes", InjectAssumes);
}

} // namespace tvm::tl
