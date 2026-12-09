/*!
 * \file common.h
 * \brief Shared declarations of the AutoWarpSpecialization entrypoint and
 * schedulers.
 */
#pragma once

#include <tvm/ffi/optional.h>
#include <tvm/target/target.h>
#include <tvm/tirx/stmt.h>

#include "support/check.h"
#include "support/tirx_compat.h"
#include "transform/common/warp_specialize.h"

namespace tvm {
namespace tl {
namespace cuda {

using SchedulerFn = ffi::Optional<WSSchedule> (*)(const RegionStmt &root_region,
                                                  const SeqStmt &body,
                                                  int worker_threads,
                                                  const Target &target);

// An id value arrives as an ffi String (loop / region annotations) or as a
// StringImm (call / region annotations).
inline ffi::String ExtractOpId(const ffi::Any &value) {
  if (auto string = value.try_cast<ffi::String>()) {
    return string.value();
  }
  if (const auto *imm = value.as<StringImmObj>()) {
    return imm->value;
  }
  TVM_FFI_THROW(ValueError) << "AutoWarpSpecialization op id must be a string";
  return "";
}

inline bool IsWSOpRegion(const RegionStmtObj *op) {
  return op != nullptr && op->op.same_as(region_op::warp_specialize()) &&
         op->attrs.defined() && op->attrs->dict.count(kWSOpIdKey);
}

inline ffi::String GetWSOpId(const RegionStmtObj *op) {
  ICHECK(IsWSOpRegion(op));
  return ExtractOpId(op->attrs->dict.at(kWSOpIdKey));
}

inline ffi::Optional<While> MatchSingleWhile(const SeqStmt &body) {
  if (body->size() == 1U) {
    return body[0].as<While>();
  }
  return std::nullopt;
}

} // namespace cuda
} // namespace tl
} // namespace tvm
