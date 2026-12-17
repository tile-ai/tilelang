/*!
 * \file tl/ascend/op/utils.h
 * \brief Ascend on-chip scope predicates and DMA pointer helpers.
 *
 * The scopes named here (L1, L0A/L0B/L0C and their dynamic variants) exist only
 * on Ascend, so they stay out of the backend-neutral src/op/utils.h.
 */

#ifndef TVM_TL_ASCEND_OP_UTILS_H_
#define TVM_TL_ASCEND_OP_UTILS_H_

#include <tvm/ir/prim/op.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>

#include <algorithm>

#include "../../op/builtin.h"
#include "../../op/utils.h"
#include "support/analyzer_context.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

constexpr const char *kL0SFBindings = "tl.l0_sf_bindings";
using L0SFBindings = ffi::Map<Var, Var>;

// The annotation is emitted by alloc_l0*_sf, never inferred from consumers.
L0SFBindings CollectL0SFBindings(const Stmt &body);
class GemmBlockScaled;
void ValidateL0SFGemm(const GemmBlockScaled &gemm, const L0SFBindings &bindings,
                      AnalyzerContext *analyzer);

namespace memory_scope {
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedL1, "shared.l1")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedL1Dyn, "shared.l1.dyn")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedL0A, "shared.l0a")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedL0ADyn, "shared.l0a.dyn")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedL0ASF, "shared.l0a.sf")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedL0B, "shared.l0b")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedL0BDyn, "shared.l0b.dyn")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedL0BSF, "shared.l0b.sf")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedL0C, "shared.l0c")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedL0CDyn, "shared.l0c.dyn")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedSS, "shared.ss")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedSSDyn, "shared.ss.dyn")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedBT, "shared.bt")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedFP, "shared.fp")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedAiv0, "shared.aiv0")
TL_DEFINE_MEMORY_SCOPE_ACCESSOR(SharedAiv1, "shared.aiv1")
} // namespace memory_scope

inline bool IsSSBuffer(const tirx::TensorVar &buffer) {
  if (!buffer.defined())
    return false;
  const runtime::MemoryScope &scope = buffer.scope();
  return scope == memory_scope::SharedSS() ||
         scope == memory_scope::SharedSSDyn();
}

inline bool IsL1Buffer(const tirx::TensorVar &buffer) {
  if (!buffer.defined())
    return false;
  const runtime::MemoryScope &scope = buffer.scope();
  return scope == memory_scope::SharedL1() ||
         scope == memory_scope::SharedL1Dyn();
}

inline bool IsL0ABuffer(const tirx::TensorVar &buffer) {
  if (!buffer.defined())
    return false;
  const runtime::MemoryScope &scope = buffer.scope();
  return scope == memory_scope::SharedL0A() ||
         scope == memory_scope::SharedL0ADyn();
}

inline bool IsL0BBuffer(const tirx::TensorVar &buffer) {
  if (!buffer.defined())
    return false;
  const runtime::MemoryScope &scope = buffer.scope();
  return scope == memory_scope::SharedL0B() ||
         scope == memory_scope::SharedL0BDyn();
}

// MX scale-factor handles (alloc_l0a_sf/alloc_l0b_sf): dedicated scopes for
// the slot shadow of an L0A/L0B data tile. They never materialize storage —
// the hardware keys the slots to the bound data tile's address — so every
// allocation accounting excludes them by scope. Versioning and address reuse
// group them with their data tile; logical access analysis keeps them separate.
inline bool IsL0ASFBuffer(const tirx::TensorVar &buffer) {
  return buffer.defined() && buffer.scope() == memory_scope::SharedL0ASF();
}

inline bool IsL0BSFBuffer(const tirx::TensorVar &buffer) {
  return buffer.defined() && buffer.scope() == memory_scope::SharedL0BSF();
}

inline bool IsL0SFBuffer(const tirx::TensorVar &buffer) {
  return IsL0ASFBuffer(buffer) || IsL0BSFBuffer(buffer);
}

inline bool IsL0CBuffer(const tirx::TensorVar &buffer) {
  if (!buffer.defined())
    return false;
  const runtime::MemoryScope &scope = buffer.scope();
  return scope == memory_scope::SharedL0C() ||
         scope == memory_scope::SharedL0CDyn();
}

inline bool IsAscendOnChipBuffer(const tirx::TensorVar &buffer) {
  return IsSharedBuffer(buffer) || IsL1Buffer(buffer) || IsL0ABuffer(buffer) ||
         IsL0BBuffer(buffer) || IsL0CBuffer(buffer) || IsSSBuffer(buffer);
}

/*!
 * \brief A view-preserving pointer whose innermost 2-D position travels as
 *        separate intrinsic arguments.
 *
 * The Ascend L1->L0 loads pass the M/K start positions as their own arguments
 * (``ascend_load_cbuf_to_ca(dst, src, mStartPosition, kStartPosition, ...)``
 * and the ``asc_copy_l12l0a_mx`` scale companion). The pointer is therefore
 * expected to carry only the *leading* dimensions -- the pipeline version, for
 * example -- and counting the last two dims into the offset as well would place
 * that position twice.
 *
 * Keep the TensorVar identity until layout lowering: a data Var alone cannot
 * identify which canonical matrix view supplies the physical addresses.
 */
inline Expr MakeAscendLeadingDimAccessPtr(const TensorRegion &region,
                                          int rw_mask) {
  tirx::TensorVar tensor = region->source.as_or_throw<tirx::TensorVar>();
  // ffi::Array is copy-on-write, so Set() here does not disturb the caller.
  auto leading = region->region;
  int n = static_cast<int>(leading.size());
  // Only a region with at least two dims has an inner 2-D position to separate.
  // A 1-D region keeps the neutral behaviour, where the begin *is* the offset.
  for (int i = std::max(0, n - 2); n >= 2 && i < n; ++i) {
    const auto &r = leading[i];
    leading.Set(i, Range::FromMinExtent(MakeZero(r->begin.ty()), r->extent));
  }
  ffi::Array<PrimExpr> indices;
  for (const Range &range : leading)
    indices.push_back(range->begin);
  PrimExpr extent = leading.back()->extent;
  if (n >= 2)
    extent = extent * leading[n - 2]->extent;
  return Call(tensor.ty()->DataPtrType(), tl::access_ptr(),
              {TensorLoad(tensor, indices), extent, IntImm::Int32(rw_mask)});
}

} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_OP_UTILS_H_
