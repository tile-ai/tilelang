/*!
 * \file tl/ascend/op/builtin.cc
 * \brief Registration of Ascend-specific TileLang intrinsic Ops.
 */

#include "builtin.h"

#include <tvm/ir/attrs.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/structural_mutate_with_constraint_context.h>

#include "op/builtin_registry.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

ffi::Expected<ffi::Optional<ffi::VisitInterrupt>>
VmiCallAttrsVisit(StructuralVisitorWithConstraintContextObj *visitor,
                  ffi::AnyView value) noexcept {
  TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(
      visitor->ffi::StructuralVisitorObj::DefaultVisitExpected(value));
  const auto *self = value.cast<const CallObj *>();
  if (self->attrs.has_value()) {
    TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(
        visitor->VisitExpected(self->attrs.value()));
  }
  return std::nullopt;
}

ffi::Expected<ffi::UnchangedOr<ffi::Any>>
VmiCallAttrsMutate(StructuralMutatorWithConstraintContextObj *mutator,
                   ffi::AnyView value) noexcept {
  TVM_FFI_S_MUTATE_ASSIGN_OR_RETURN(
      ffi::UnchangedOr<Call>, mapped_call_u,
      mutator->ffi::StructuralMutatorObj::DefaultMutateExpected(
          value, ffi::InplaceMode::kDisallow));
  const auto *self = value.cast<const CallObj *>();
  ffi::UnchangedOr<Attrs> mapped_attrs_u = ffi::Unchanged();
  if (self->attrs.has_value()) {
    TVM_FFI_S_MUTATE_ASSIGN_OR_RETURN(
        ffi::UnchangedOr<Attrs>, descended_attrs_u,
        mutator->MutateExpected(self->attrs.value(),
                                ffi::InplaceMode::kDisallow));
    mapped_attrs_u = std::move(descended_attrs_u);
  }
  if (mapped_call_u.IsUnchanged() &&
      (!self->attrs.has_value() ||
       mapped_attrs_u.UnchangedOrSameAs(self->attrs.value()))) {
    return ffi::Unchanged();
  }
  Call base =
      std::move(mapped_call_u).ValueOrUnchanged(ffi::GetRef<Call>(self));
  ffi::ObjectPtr<CallObj> copy = ffi::make_object<CallObj>(*base.get());
  if (!mapped_attrs_u.IsUnchanged()) {
    copy->attrs = std::move(mapped_attrs_u).ValueUnchecked();
  }
  return ffi::Any(std::move(copy));
}

ffi::Expected<ffi::UnchangedOr<ffi::Any>> VmiCallAttrsMaybeInplaceMutate(
    StructuralMutatorWithConstraintContextObj *mutator,
    ffi::AnyView value) noexcept {
  TVM_FFI_S_MUTATE_ASSIGN_OR_RETURN(
      ffi::UnchangedOr<Call>, mapped_call_u,
      mutator->ffi::StructuralMutatorObj::DefaultMutateExpected(
          value, ffi::InplaceMode::kAllow));
  auto *self = const_cast<CallObj *>(value.cast<const CallObj *>());
  ffi::UnchangedOr<Attrs> mapped_attrs_u = ffi::Unchanged();
  if (self->attrs.has_value()) {
    TVM_FFI_S_MUTATE_ASSIGN_OR_RETURN(
        ffi::UnchangedOr<Attrs>, descended_attrs_u,
        mutator->MutateExpected(self->attrs.value(), ffi::InplaceMode::kAllow));
    mapped_attrs_u = std::move(descended_attrs_u);
  }
  if (mapped_call_u.IsUnchanged()) {
    if (!mapped_attrs_u.IsUnchanged()) {
      self->attrs = std::move(mapped_attrs_u).ValueUnchecked();
    }
    return ffi::Unchanged();
  }
  Call base = std::move(mapped_call_u).ValueUnchecked();
  if (!mapped_attrs_u.IsUnchanged()) {
    ffi::ObjectPtr<CallObj> copy = ffi::make_object<CallObj>(*base.get());
    copy->attrs = std::move(mapped_attrs_u).ValueUnchecked();
    return ffi::Any(std::move(copy));
  }
  return ffi::Any(std::move(base));
}

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  using tvm::transform::PassContext;
  PassContext::RegisterConfigOption<bool>(kEnableAutoSchedule);
}

// Emitted by tilelang.ascend.language.assume_conflict/assume_no_conflict and
// consumed by src/ascend/transform/normalize_conflict_hints.cc, so it lives
// with the rest of the Ascend op registrations.
TIR_DEFINE_TL_BUILTIN(conflict_hint, CallEffectKind::kPure)

// The T.simd.* ops are registered under a "tl.simd.<name>" prefix while their
// accessors are simd_<name>, so they need a macro of their own; the neutral
// TIR_DEFINE_TL_BUILTIN (op/builtin_registry.h) maps both names to the same
// identifier.
#define TIR_DEFINE_TL_SIMD_BUILTIN(Name, EffectKind)                           \
  const Op &simd_##Name() {                                                    \
    static const Op op = Op::Get("tl.simd." #Name);                            \
    return op;                                                                 \
  }                                                                            \
  TVM_FFI_STATIC_INIT_BLOCK() {                                                \
    OpDef("tl.simd." #Name)                                                    \
        .set_attr(tvm::op_attr::kCallEffectKind, (EffectKind),                 \
                  /*override=*/true)                                           \
        .expose();                                                             \
  }

#define TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(Name)                                \
  TIR_DEFINE_TL_SIMD_BUILTIN(Name, CallEffectKind::kOpaque)

#define TIR_DEFINE_TL_SIMD_PURE_BUILTIN(Name)                                  \
  TIR_DEFINE_TL_SIMD_BUILTIN(Name, CallEffectKind::kPure)

TIR_DEFINE_TL_BUILTIN(ascend_pipe_barrier, CallEffectKind::kOpaque)

TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(pset)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(pge)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(pand)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(por)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(pxor)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(pnot)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(psel)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(pld)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(pst)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vld)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vld2)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vsts)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vst2)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vadd)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vaddc)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vsubc)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vaddcs)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vsubcs)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vmull)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vlrelu)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vprelu)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(update_mask)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(ppack)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(punpack)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(pintlv)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(pdintlv)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vunpack)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vusqz)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vsub)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vmul)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vmula)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vmadd)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vaxpy)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vdiv)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vmax)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vmin)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vand)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vor)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vxor)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vshl)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vshr)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vexp)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vln)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vsqrt)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vabs)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vneg)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vrelu)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vnot)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vdup)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vdupv)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vcpadd)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vcadd)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vcmax)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vcmin)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vci)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vcmp)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vcmps)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vcgadd)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vcgmax)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vcgmin)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vsqz)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(dhistv2)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(chistv2)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vsstb)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vgatherb)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vgather2)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vscatter)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vintlv)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vdintlv)
TIR_DEFINE_TL_SIMD_PURE_BUILTIN(pair_get)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vpack)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vcvt)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vexpdif)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vabsdif)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vsel)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vselr)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vmaxs)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vmins)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vmuls)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vadds)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vshls)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(vshrs)
TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN(mem_bar)

// VMI builtin registration macros (mirrors TIR_DEFINE_TL_BUILTIN from
// builtin_registry.h, but under the tl.vmi.* op prefix).
#define TIR_DEFINE_TL_VMI_BUILTIN(Name, EffectKind)                            \
  const Op &vmi_##Name() {                                                     \
    static const Op op = Op::Get("tl.vmi." #Name);                             \
    return op;                                                                 \
  }                                                                            \
  TVM_FFI_STATIC_INIT_BLOCK() {                                                \
    OpDef("tl.vmi." #Name)                                                     \
        .set_attr(tvm::op_attr::kCallEffectKind, (EffectKind),                 \
                  /*override=*/true)                                           \
        .expose();                                                             \
  }

#define TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(Name)                                 \
  TIR_DEFINE_TL_VMI_BUILTIN(Name, CallEffectKind::kOpaque)

#define TIR_DEFINE_TL_VMI_PURE_BUILTIN(Name)                                   \
  TIR_DEFINE_TL_VMI_BUILTIN(Name, CallEffectKind::kPure)

// VMI builtins are registered separately from the Python wrappers so later
// passes/codegen can match on stable tl.vmi.* op identities. The positional
// operand ABI plus annotation lowering rules are documented next to the
// declarations in builtin.h and correspond to tilelang/ascend/language/vmi.py.
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vload)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vstore)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(create_mask)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vci)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vbrc)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vintlv)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vdintlv)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vunzip)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vzip)
TIR_DEFINE_TL_VMI_PURE_BUILTIN(pair_get)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vadd)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vsub)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vmul)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vdiv)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vmax)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vmin)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vand)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vor)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vxor)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vshl)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vshr)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vabs)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vneg)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vrelu)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vexp)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vln)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vsqrt)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vnot)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vadds)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vmuls)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vmaxs)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vmins)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vshls)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vshrs)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vcmp)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vcmps)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vsel)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vselr)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vcadd)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vcmax)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vcmin)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vcvt)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vinterpret_cast)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vexpdif)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vaxpy)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vlrelu)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vprelu)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vmull)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vmula)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vdhist)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vchist)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vgather)
TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN(vscatter)

// tl.vmi.vload and tl.vmi.vstore may store a dynamic stride PrimExpr in
// CallObj::attrs; traverse attrs during constraint-context visits/mutations.
TVM_FFI_STATIC_INIT_BLOCK() {
  for (const char *name : {"tl.vmi.vload", "tl.vmi.vstore"}) {
    OpDef(name)
        .set_native_fn_attr<&VmiCallAttrsVisit>(
            tirx::op_attr::kStructuralVisitWithConstraintContext,
            /*override=*/true)
        .set_native_fn_attr<&VmiCallAttrsMutate>(
            tirx::op_attr::kStructuralMutateWithConstraintContext,
            /*override=*/true)
        .set_native_fn_attr<&VmiCallAttrsMaybeInplaceMutate>(
            tirx::op_attr::kStructuralMaybeInplaceMutateWithConstraintContext,
            /*override=*/true);
  }
}

TIR_DEFINE_TL_BUILTIN(ascend_set_flag, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_wait_flag, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_threadfence, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_cross_core_set_flag, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_cross_core_wait_flag, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_copy_gm_to_ubuf, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_set_copy_pad_value, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_copy_ubuf_to_gm, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_copy_gm_to_cbuf, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_fill_l1, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_load_cbuf_to_ca, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_load_cbuf_to_cb, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_load_ca_sf, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_load_cb_sf, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_copy_matrix_cc_to_ub, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_copy_ubuf_to_cbuf, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_nd2nz_scatter, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_nd2nz_post_copy, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_copy_matrix_cc_to_gm, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_mad, CallEffectKind::kOpaque)
// L0 block-scaled MAD (MXFP8). Same args as ascend_mad; reads the per-block
// scale factors from the L0A/L0B MX registers loaded beforehand.
TIR_DEFINE_TL_BUILTIN(ascend_mad_mx, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_gemm_l1, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_blockscaled_gemm_l1, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_read_gm_bypass_dcache, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(ascend_write_gm_bypass_dcache, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_get_buf, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_rls_buf, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_set_hf32_mode, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_set_mmad_direction, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_set_atomic, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ascend_set_atomic_none, CallEffectKind::kOpaque)

#undef TIR_DEFINE_TL_VMI_PURE_BUILTIN
#undef TIR_DEFINE_TL_VMI_OPAQUE_BUILTIN
#undef TIR_DEFINE_TL_VMI_BUILTIN
#undef TIR_DEFINE_TL_SIMD_PURE_BUILTIN
#undef TIR_DEFINE_TL_SIMD_OPAQUE_BUILTIN
#undef TIR_DEFINE_TL_SIMD_BUILTIN
#undef TIR_DEFINE_TL_BUILTIN
#undef TL_DEFINE_BUILTIN_ACCESSOR

} // namespace tl
} // namespace tvm
