/*!
 * \file tl/ascend/op/ub_version_layout.h
 * \brief Shared UB layout contract for DMA planning and address lowering.
 */
#pragma once

#include <tvm/tirx/stmt.h>
#include <unordered_map>

namespace tvm {
namespace tl {

// All aliases of a storage use the same bit coordinates, even across dtypes.
struct UBVersionLayout {
  PrimExpr storage_base_bits;
  PrimExpr compact_slot_bits;
  PrimExpr aligned_slot_bits;
  PrimExpr physical_extent_bits;
};

using UBVersionLayouts =
    std::unordered_map<tirx::Var, UBVersionLayout, ffi::ObjectPtrHash,
                       ffi::ObjectPtrEqual>;

UBVersionLayouts CollectUBVersionLayouts(const tirx::Stmt &body);

} // namespace tl
} // namespace tvm
