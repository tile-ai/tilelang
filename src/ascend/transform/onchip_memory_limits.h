// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file onchip_memory_limits.h
 * \brief Unified physical specifications for Ascend on-chip memory pools.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_ONCHIP_MEMORY_LIMITS_H_
#define TVM_TL_ASCEND_TRANSFORM_ONCHIP_MEMORY_LIMITS_H_

#include <tvm/ffi/optional.h>
#include <tvm/target/target.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

#include <cstdint>
#include <optional>
#include <string>

#include "ascend/target_utils.h"
#include "transform/common/attr.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {
namespace ascend {

/*! \brief Physical alignment and effective capacity of one Ascend SRAM pool. */
struct OnChipMemoryPoolSpec {
  const char *name;
  int alignment;
  int64_t capacity;
};

// SIMT_VF (asc_vf_call) reserves 32 KiB of the usable Unified Buffer for its
// data cache, after compiler reservations are applied. SIMD_VF does not.
// vf_regions.h's IsVFRegion also matches SIMD_VF, so it is not a substitute
// for this detector.
class SimtVFDetector : public tirx::StmtExprVisitor {
public:
  bool found = false;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tl::region_op::code_block())) {
      if (auto bname = op->attrs->dict.Get(tl::kBlockNameAttr);
          bname.has_value() && bname.value().cast<ffi::String>() == "SIMT_VF") {
        found = true;
        return ffi::VisitInterrupt{};
      }
    }
    return tirx::StmtExprVisitor::Visit_(op);
  }
};

inline bool HasSimtVF(const Stmt &stmt) {
  auto detector = ffi::make_object<SimtVFDetector>();
  detector->Visit(stmt);
  return detector->found;
}

/*!
 * \brief Resolve physical alignment and effective capacity for an Ascend
 *        on-chip storage scope.
 *
 * Describes hardware pool geometry only; callers own the target gate deciding
 * whether a missing or non-Ascend target skips enforcement. For UB
 * (`shared` / `shared.dyn`), `allow_ub_reserve_release` enables reading
 * Bisheng UB-reserve release flags from `tl.device_compile_flags` (plain
 * AscendC only; PTO does not forward those flags), and `has_simt_vf` deducts
 * the 32 KiB SIMT_VF data-cache reservation.
 */
inline std::optional<OnChipMemoryPoolSpec>
GetOnChipMemoryPoolSpec(const std::string &scope, bool has_simt_vf = false,
                        bool allow_ub_reserve_release = true) {
  if (scope == "shared" || scope == "shared.dyn") {
    int64_t capacity = kAscendUBMemoryBytes;
    if (allow_ub_reserve_release) {
      capacity += AscendReleasedUBReserveBytes();
    }
    if (has_simt_vf) {
      capacity -= kAscendSimtContextBytes;
    }
    return OnChipMemoryPoolSpec{"UB", 32, capacity};
  }
  if (scope == "shared.l1" || scope == "shared.l1.dyn") {
    return OnChipMemoryPoolSpec{"L1", 512, kAscendL1MemoryBytes};
  }
  if (scope == "shared.l0a" || scope == "shared.l0a.dyn") {
    return OnChipMemoryPoolSpec{"L0A", 512, kAscendL0ABMemoryBytes};
  }
  if (scope == "shared.l0b" || scope == "shared.l0b.dyn") {
    return OnChipMemoryPoolSpec{"L0B", 512, kAscendL0ABMemoryBytes};
  }
  if (scope == "shared.l0c" || scope == "shared.l0c.dyn") {
    return OnChipMemoryPoolSpec{"L0C", 1024, kAscendL0CMemoryBytes};
  }
  if (scope == "shared.ss" || scope == "shared.ss.dyn") {
    return OnChipMemoryPoolSpec{"SS", 32, kAscendSSMemoryBytes};
  }
  return std::nullopt;
}

/*!
 * \brief Resolve pool specs using `target` to gate Bisheng UB reserve release.
 *
 * Plain AscendC and empty targets (standalone pass tests) allow Bisheng UB
 * reserve release; PTO does not forward `tl.device_compile_flags` to ptoas.
 */
inline std::optional<OnChipMemoryPoolSpec>
GetOnChipMemoryPoolSpec(const std::string &scope,
                        const ffi::Optional<Target> &target,
                        bool has_simt_vf = false) {
  const bool is_pto = target.has_value() && TargetIsPTO(target.value());
  return GetOnChipMemoryPoolSpec(scope, has_simt_vf, !is_pto);
}

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_ONCHIP_MEMORY_LIMITS_H_
