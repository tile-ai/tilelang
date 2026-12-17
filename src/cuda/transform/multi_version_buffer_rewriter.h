/*!
 * \brief Internal helper for pipeline buffer multi-versioning.
 * \file multi_version_buffer_rewriter.h
 */

#ifndef TVM_TL_TRANSFORM_MULTI_VERSION_BUFFER_REWRITER_H_
#define TVM_TL_TRANSFORM_MULTI_VERSION_BUFFER_REWRITER_H_

#include <tvm/tirx/function.h>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

TL_DLL tirx::Function ApplyMultiVersionBufferRewriter(tirx::Function f);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_MULTI_VERSION_BUFFER_REWRITER_H_
