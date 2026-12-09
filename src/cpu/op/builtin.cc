/*!
 * \file tl/cpu/op/builtin.cc
 * \brief Registration of CPU-specific TileLang pass configurations.
 */

#include "builtin.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>

#include <cstdint>

namespace tvm {
namespace tl {

using namespace tirx;

TVM_FFI_STATIC_INIT_BLOCK() {
  using tvm::transform::PassContext;
  PassContext::RegisterConfigOption<bool>(kCPUParallel);
  PassContext::RegisterConfigOption<int64_t>(kCPUParallelMinTrip);
}

} // namespace tl
} // namespace tvm
