/*!
 * \file tl/span_utils.cc
 * \brief FFI entry points to inject and read source Locations on tvm-tirx IR nodes.
 */
#include "span_utils.h"

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

void SetStmtSpan(Stmt stmt, Location loc) { stmt.get()->loc = std::move(loc); }

Location GetStmtSpan(const Stmt& stmt) { return stmt->loc; }

void SetBufferSpan(TensorVar tensor, Location loc) { tensor.get()->loc = std::move(loc); }

Location GetBufferSpan(const TensorVar& tensor) { return tensor->loc; }

void SetPrimFuncSpan(tirx::Function func, Location loc) { func.get()->loc = std::move(loc); }

Location GetPrimFuncSpan(const tirx::Function& func) { return func->loc; }

String SpanToString(const Location& loc) { return FormatLocation(loc); }

void StampSubtreeSpans(const Stmt& stmt, const Location& loc) {
  if (ExtractSourceLoc(loc) == nullptr) {
    return;
  }
  ffi::StructuralWalk<ffi::WalkOrder::kPostOrder>(
      stmt, [&loc](const Stmt& node) -> ffi::Expected<ffi::WalkResult> {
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
      .def("tl.ir.GetStmtSpan", &GetStmtSpan)
      .def("tl.ir.SetBufferSpan", &SetBufferSpan)
      .def("tl.ir.GetBufferSpan", &GetBufferSpan)
      .def("tl.ir.SetPrimFuncSpan", &SetPrimFuncSpan)
      .def("tl.ir.GetPrimFuncSpan", &GetPrimFuncSpan)
      .def("tl.ir.StampSubtreeSpans", &StampSubtreeSpans)
      .def("tl.ir.SpanToString", &SpanToString);
}

}  // namespace tl
}  // namespace tvm
