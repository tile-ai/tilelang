/*!
 * \file role_based_scheduler.h
 * \brief The "role_based" automatic warp-specialization scheduler.
 */
#pragma once

#include "./common.h"

namespace tvm {
namespace tl {
namespace cuda {

ffi::Optional<WSSchedule> RoleBasedSchedule(const RegionStmt &root_region,
                                            const SeqStmt &body,
                                            int worker_threads,
                                            const Target &target);

} // namespace cuda
} // namespace tl
} // namespace tvm
