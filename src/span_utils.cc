/*!
 * \file tl/span_utils.cc
 * \brief FFI entry points to inject and read source Locations on tvm-tirx IR
 * nodes.
 */
#include "span_utils.h"

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

void SetStmtSpan(Stmt stmt, Location loc) { stmt.get()->loc = std::move(loc); }

void SetBufferSpan(TensorVar tensor, Location loc) {
  tensor.get()->loc = std::move(loc);
}

void SetPrimFuncSpan(tirx::Function func, Location loc) {
  func.get()->loc = std::move(loc);
}

String SpanToString(const Location &loc) { return FormatLocation(loc); }

void StampSubtreeSpans(const Stmt &stmt, const Location &loc) {
  if (ExtractSourceLoc(loc) == nullptr) {
    return;
  }
  ffi::StructuralWalk<ffi::WalkOrder::kPostOrder>(
      stmt, [&loc](const Stmt &node) -> ffi::Expected<ffi::WalkResult> {
        if (ExtractSourceLoc(node->loc) == nullptr) {
          node.get()->loc = loc;
        }
        return ffi::WalkResult::Advance();
      });
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("tl.ir.SetStmtSpan", &SetStmtSpan)
      .def("tl.ir.SetBufferSpan", &SetBufferSpan)
      .def("tl.ir.SetPrimFuncSpan", &SetPrimFuncSpan)
      .def("tl.ir.StampSubtreeSpans", &StampSubtreeSpans)
      .def("tl.ir.SpanToString", &SpanToString);
}

} // namespace tl
} // namespace tvm
