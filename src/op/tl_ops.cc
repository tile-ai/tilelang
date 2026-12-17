/*!
 * \file op/tl_ops.cc
 * \brief Static registration of TileLang custom MemoryScopes, RegionStmt ops,
 *        and core custom intrinsic ops (tl.cast, tl.isfinite).
 */
#include "op/tl_ops.h"

#include <tvm/ffi/reflection/enum_def.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/structural_mutate_with_constraint_context.h>

#include <utility>

namespace tvm {
namespace tl {

namespace {

void RegisterScopeIfMissing(const char *name,
                            runtime::MemoryAllocProperty prop) {
  if (!runtime::MemoryScope::IsDefined(name)) {
    ffi::reflection::EnumDef<runtime::MemoryScopeObj>(name).set_attr(
        runtime::attr::kMemoryAllocProperty, static_cast<int>(prop));
  }
}

void RegisterTileLangMemoryScopes() {
  using Prop = runtime::MemoryAllocProperty;
  // Register TileLang-specific scopes; built-ins (global, shared, shared.dyn,
  // warp, local) are already registered by tvm_runtime.
  const std::pair<const char *, Prop> kScopes[] = {
      // Local / register scopes
      {"local.fragment", Prop::kSeparateAllocations},
      {"local.var", Prop::kSeparateAllocations},
      {"local.reducer", Prop::kSeparateAllocations},
      {"local.descriptor", Prop::kSeparateAllocations},
      {"local.descriptor.wgmma", Prop::kSeparateAllocations},
      {"local.descriptor.tcgen05_smem", Prop::kSeparateAllocations},
      {"local.descriptor.tcgen05_instr", Prop::kSeparateAllocations},
      // Shared / barrier scopes
      {"shared.barrier", Prop::kNormal},
      {"shared.cluster_barrier", Prop::kNormal},
      // WMMA legacy scopes
      {"wmma.matrix_a", Prop::kSeparateAllocations},
      {"wmma.matrix_b", Prop::kSeparateAllocations},
      {"wmma.accumulator", Prop::kSeparateAllocations},
      // Ascend NPU memory hierarchy scopes
      {"shared.l1", Prop::kNormal},
      {"shared.l1.dyn", Prop::kSingleAllocation},
      {"shared.l0a", Prop::kNormal},
      {"shared.l0a.dyn", Prop::kSingleAllocation},
      {"shared.l0a.sf", Prop::kNormal},
      {"shared.l0b", Prop::kNormal},
      {"shared.l0b.dyn", Prop::kSingleAllocation},
      {"shared.l0b.sf", Prop::kNormal},
      {"shared.l0c", Prop::kNormal},
      {"shared.l0c.dyn", Prop::kSingleAllocation},
      {"shared.ss", Prop::kNormal},
      {"shared.ss.dyn", Prop::kSingleAllocation},
      {"shared.bt", Prop::kNormal},
      {"shared.fp", Prop::kNormal},
      {"shared.aiv0", Prop::kNormal},
      {"shared.aiv1", Prop::kNormal},
  };
  for (const auto &[name, prop] : kScopes) {
    RegisterScopeIfMissing(name, prop);
  }
}

ffi::Array<Var> EmptyRegionBodyParams(const CallObj *) { return {}; }

void ValidateNoResultRegion(const RegionStmtObj *region) {
  TVM_FFI_CHECK(region->result_vars.empty(), ValueError)
      << region->op->name << " expects no result variables";
}

ffi::Array<Var> GridLaunchBodyParams(const CallObj *call) {
  // args are {StringImm(thread_tag), PrimExpr(extent)} with 1 body_param (the
  // grid index var).
  PrimType ty = PrimType::Int(32);
  if (call->args.size() >= 2) {
    if (auto pe = call->args[1].as<PrimExpr>()) {
      ty = pe.value().ty();
    }
  } else if (call->args.size() == 1) {
    if (auto pe = call->args[0].as<PrimExpr>()) {
      ty = pe.value().ty();
    }
  }
  return {PrimVar("b0", ty)};
}

template <typename Traversal>
ffi::Expected<void> AddGridLaunchRange(Traversal *traversal,
                                       const ffi::Array<Expr> &args,
                                       const ffi::Array<Var> &body_params) {
  try {
    if (body_params.size() == 1 && (args.size() >= 2 || args.size() == 1)) {
      const Expr &extent_arg = args.size() >= 2 ? args[1] : args[0];
      if (auto extent = extent_arg.as<PrimExpr>()) {
        traversal->AppendConstraint(sym::RangeConstraint(
            body_params[0], Range::FromMinExtent(IntImm(extent.value().ty(), 0),
                                                 extent.value())));
      }
    }
    return {};
  } catch (const ffi::Error &error) {
    return ffi::Unexpected(error);
  }
}

ffi::Expected<ffi::Optional<ffi::VisitInterrupt>>
GridLaunchVisit(tirx::StructuralVisitorWithConstraintContextObj *visitor,
                ffi::AnyView value) noexcept {
  if (!value.as<RegionStmtObj>()) {
    return visitor->ffi::StructuralVisitorObj::DefaultVisitExpected(value);
  }
  const auto *self = ffi::detail::AnyUnsafe::RawObjectPtrFromAnyViewAfterCheck<
      const RegionStmtObj>(value);
  TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(visitor->VisitExpected(self->attrs));
  TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(visitor->VisitExpected(self->args));
  TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(
      visitor->WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
        return visitor->VisitExpected(self->body_params);
      }));
  auto result_body = visitor->WithConstraintScope(
      [&]() -> ffi::Expected<ffi::Optional<ffi::VisitInterrupt>> {
        if (auto res =
                AddGridLaunchRange(visitor, self->args, self->body_params);
            res.is_err()) {
          return ffi::Unexpected(std::move(res).error());
        }
        return visitor->VisitExpected(self->body);
      });
  TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(result_body);
  return visitor->WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
    return visitor->VisitExpected(self->result_vars);
  });
}

template <ffi::InplaceMode kMode>
ffi::Expected<ffi::UnchangedOr<ffi::Any>>
GridLaunchMutateImpl(tirx::StructuralMutatorWithConstraintContextObj *mutator,
                     ffi::AnyView value) noexcept {
  if (!value.as<RegionStmtObj>()) {
    return mutator->ffi::StructuralMutatorObj::DefaultMutateExpected(value,
                                                                     kMode);
  }
  const auto *self = ffi::detail::AnyUnsafe::RawObjectPtrFromAnyViewAfterCheck<
      const RegionStmtObj>(value);
  TVM_FFI_S_MUTATE_ASSIGN_OR_RETURN(
      ffi::UnchangedOr<DictAttrs>, mapped_attrs,
      mutator->MutateExpected(self->attrs, kMode));
  TVM_FFI_S_MUTATE_ASSIGN_OR_RETURN(ffi::UnchangedOr<ffi::Array<Expr>>,
                                    mapped_args,
                                    mutator->MutateExpected(self->args, kMode));
  ffi::Array<Var> old_body_params = self->body_params;
  TVM_FFI_S_MUTATE_ASSIGN_OR_RETURN(
      ffi::UnchangedOr<ffi::Array<Var>>, mapped_body_params,
      mutator->WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
        return mutator->MutateExpected(self->body_params, kMode);
      }));
  TVM_FFI_S_MUTATE_ASSIGN_OR_RETURN(
      ffi::UnchangedOr<Stmt>, mapped_body,
      mutator->WithConstraintScope(
          [&]() -> ffi::Expected<ffi::UnchangedOr<ffi::Any>> {
            const auto &body_params =
                mapped_body_params.IsUnchanged()
                    ? self->body_params
                    : ffi::AnyView(mapped_body_params).cast<ffi::Array<Var>>();
            if (body_params.size() != old_body_params.size()) {
              return ffi::Unexpected(
                  ffi::Error("ValueError",
                             "A region definition rewrite must preserve "
                             "the number of parameters",
                             ""));
            }
            for (size_t i = 0; i < body_params.size(); ++i) {
              if (!body_params[i].same_as(old_body_params[i])) {
                auto remap = mutator->VarRemapSetExpected(old_body_params[i],
                                                          body_params[i]);
                TVM_FFI_S_MUTATE_MAYBE_EARLY_RETURN(remap);
              }
            }
            const auto &args =
                mapped_args.IsUnchanged()
                    ? self->args
                    : ffi::AnyView(mapped_args).cast<ffi::Array<Expr>>();
            if (auto res = AddGridLaunchRange(mutator, args, body_params);
                res.is_err()) {
              return ffi::Unexpected(std::move(res).error());
            }
            return mutator->MutateExpected(self->body, kMode);
          }));
  ffi::Array<Var> old_result_vars = self->result_vars;
  TVM_FFI_S_MUTATE_ASSIGN_OR_RETURN(
      ffi::UnchangedOr<ffi::Array<Var>>, mapped_result_vars,
      mutator->WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
        return mutator->MutateExpected(self->result_vars, kMode);
      }));
  const auto &result_vars =
      mapped_result_vars.IsUnchanged()
          ? self->result_vars
          : ffi::AnyView(mapped_result_vars).cast<ffi::Array<Var>>();
  if (result_vars.size() != old_result_vars.size()) {
    return ffi::Unexpected(ffi::Error("ValueError",
                                      "A region definition rewrite must "
                                      "preserve the number of results",
                                      ""));
  }
  for (size_t i = 0; i < result_vars.size(); ++i) {
    if (!result_vars[i].same_as(old_result_vars[i])) {
      auto remap =
          mutator->VarRemapSetExpected(old_result_vars[i], result_vars[i]);
      TVM_FFI_S_MUTATE_MAYBE_EARLY_RETURN(remap);
    }
  }
  if (mapped_args.UnchangedOrSameAs(self->args) &&
      mapped_attrs.UnchangedOrSameAs(self->attrs) &&
      mapped_body_params.UnchangedOrSameAs(self->body_params) &&
      mapped_body.UnchangedOrSameAs(self->body) &&
      mapped_result_vars.UnchangedOrSameAs(self->result_vars)) {
    return ffi::Unchanged();
  }
  if constexpr (kMode == ffi::InplaceMode::kAllow) {
    auto *copy = const_cast<RegionStmtObj *>(self);
    if (!mapped_args.IsUnchanged())
      copy->args = std::move(mapped_args).ValueUnchecked();
    if (!mapped_attrs.IsUnchanged())
      copy->attrs = std::move(mapped_attrs).ValueUnchecked();
    if (!mapped_body_params.IsUnchanged())
      copy->body_params = std::move(mapped_body_params).ValueUnchecked();
    if (!mapped_body.IsUnchanged())
      copy->body = SeqStmt(std::move(mapped_body).ValueUnchecked());
    if (!mapped_result_vars.IsUnchanged())
      copy->result_vars = std::move(mapped_result_vars).ValueUnchecked();
    return ffi::Unchanged();
  } else {
    auto copy = ffi::make_object<RegionStmtObj>(*self);
    if (!mapped_args.IsUnchanged())
      copy->args = std::move(mapped_args).ValueUnchecked();
    if (!mapped_attrs.IsUnchanged())
      copy->attrs = std::move(mapped_attrs).ValueUnchecked();
    if (!mapped_body_params.IsUnchanged())
      copy->body_params = std::move(mapped_body_params).ValueUnchecked();
    if (!mapped_body.IsUnchanged())
      copy->body = SeqStmt(std::move(mapped_body).ValueUnchecked());
    if (!mapped_result_vars.IsUnchanged())
      copy->result_vars = std::move(mapped_result_vars).ValueUnchecked();
    return ffi::Any(std::move(copy));
  }
}

ffi::Expected<ffi::UnchangedOr<ffi::Any>>
GridLaunchMutate(tirx::StructuralMutatorWithConstraintContextObj *mutator,
                 ffi::AnyView value) noexcept {
  return GridLaunchMutateImpl<ffi::InplaceMode::kDisallow>(mutator, value);
}

ffi::Expected<ffi::UnchangedOr<ffi::Any>> GridLaunchMaybeInplaceMutate(
    tirx::StructuralMutatorWithConstraintContextObj *mutator,
    ffi::AnyView value) noexcept {
  return GridLaunchMutateImpl<ffi::InplaceMode::kAllow>(mutator, value);
}

} // namespace

namespace region_op {

#define DEFINE_TL_REGION_OP(fn_name, op_name)                                  \
  const Op &fn_name() {                                                        \
    static const Op op = Op::Get(op_name);                                     \
    return op;                                                                 \
  }

DEFINE_TL_REGION_OP(kernel_root, "tl.kernel_root")
DEFINE_TL_REGION_OP(grid_launch, "tl.grid_launch")
DEFINE_TL_REGION_OP(warp_specialize, "tl.warp_specialize")
DEFINE_TL_REGION_OP(pipeline_exec_scope, "tl.pipeline_exec_scope")
DEFINE_TL_REGION_OP(code_block, "tl.code_block")
DEFINE_TL_REGION_OP(lexical_alloc_scope, "tl.lexical_alloc_scope")

#undef DEFINE_TL_REGION_OP

} // namespace region_op

const Op &tl_cast_op() {
  static const Op op = Op::Get("tl.cast");
  return op;
}

const Op &tl_isfinite_op() {
  static const Op op = Op::Get("tl.isfinite");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  RegisterTileLangMemoryScopes();

  auto register_seq_region = [](const char *name, const char *doc) {
    OpDef(name, doc)
        .signature(sig::var_args("args"), sig::call_attrs<DictAttrsObj>())
        .set_attr(tvm::op_attr::kRegionIsSequentialScope, true)
        .set_native_fn_attr<&EmptyRegionBodyParams>(
            tvm::op_attr::kRegionGetBodyParams)
        .set_native_fn_attr<&ValidateNoResultRegion>(
            tvm::op_attr::kRegionValidate)
        .expose();
  };

  register_seq_region(
      "tl.kernel_root",
      "TileLang root kernel/host block carrying layout and schedule metadata.");
  register_seq_region("tl.warp_specialize",
                      "TileLang warp-specialization region.");
  register_seq_region("tl.pipeline_exec_scope",
                      "TileLang pipeline execution stage scope.");
  register_seq_region("tl.code_block", "Raw target source code block region.");
  register_seq_region("tl.lexical_alloc_scope",
                      "Lexical scope bounding local allocations.");

  OpDef("tl.grid_launch", "Target-neutral TileLang grid launch region.")
      .signature(sig::var_args("args"), sig::call_attrs<DictAttrsObj>())
      .set_native_fn_attr<&GridLaunchBodyParams>(
          tvm::op_attr::kRegionGetBodyParams)
      .set_native_fn_attr<&GridLaunchVisit>(
          tirx::op_attr::kStructuralVisitWithConstraintContext)
      .set_native_fn_attr<&GridLaunchMutate>(
          tirx::op_attr::kStructuralMutateWithConstraintContext)
      .set_native_fn_attr<&GridLaunchMaybeInplaceMutate>(
          tirx::op_attr::kStructuralMaybeInplaceMutateWithConstraintContext)
      .set_native_fn_attr<&ValidateNoResultRegion>(
          tvm::op_attr::kRegionValidate)
      .expose();

  OpDef("tl.cast",
        "TileLang annotated cast (rounding/saturation/rbits/tfloat32).")
      .signature(sig::var_args("args"), sig::call_attrs<DictAttrsObj>())
      .set_attr(tvm::op_attr::kCallEffectKind, tvm::CallEffectKind::kPure)
      .expose();

  OpDef("tl.isfinite", "Return whether a floating-point value is finite.")
      .signature(sig::arg<PrimExpr>("x"))
      .set_attr(tvm::op_attr::kCallEffectKind, tvm::CallEffectKind::kPure)
      .set_attr(tvm::tirx::op_attr::kVectorizable, true)
      .expose();
}

} // namespace tl
} // namespace tvm
