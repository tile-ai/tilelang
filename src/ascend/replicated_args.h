#pragma once

#include <cstddef>

namespace tvm::tl::ascend_abi {

// Keep the serialized launch tag stable across pass option renames.
inline constexpr char kReplicateArgs[] = "tl.ascend_replicate_args";
// Eight independently addressable copies of the same ACL kernel arguments.
inline constexpr std::size_t kArgCopies = 8;
inline constexpr std::size_t kSlotBytes = 512;

static_assert((kArgCopies & (kArgCopies - 1)) == 0);

} // namespace tvm::tl::ascend_abi
