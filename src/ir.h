/*!
 * \file tl/ir.h
 * \brief Frame builders shared by the TileLang frontend and its dialects.
 */
#ifndef TILELANG_IR_H_
#define TILELANG_IR_H_

#include <tvm/ffi/reflection/creator.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/logging.h>
#include <tvm/script/ir_builder/frame.h>
#include <tvm/script/ir_builder/ir.h>
#include <tvm/tirx/script/ir_builder/frame.h>
#include <tvm/tirx/script/ir_builder/ir.h>
#include <tvm/tirx/stmt.h>

#include <string>

#include "support/check.h"
#include "support/tirx_compat.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {

using namespace script::ir_builder::ir;
using namespace ffi;

// Build a ForFrame that emits a target-neutral tl.grid_launch RegionStmt for
// one grid (program index) axis of a kernel launch. MaterializeKernelLaunch
// lowers tl.grid_launch to tirx.launch_thread on GPU or serial For on CPU.
TL_DLL ForFrame MakeThreadBindingFrame(const std::string& name, const String& thread_tag,
                                       const PrimExpr& extent,
                                       const Map<String, Any>& annotations = {});

// Build a frame whose exit prefixes the body with
// `tx = tl.launch_thread_idx(0); ty = ...; tz = ...` Bind statements.
TL_DLL ForFrame MakeLaunchThreadFrame();

/*!
 * \brief A frame that represents a kernel launch.
 */
class KernelLaunchFrameObj : public StmtFrameObj {
 public:
  /*! \brief Grid loops, thread placeholders and the root region, outer to inner. */
  Array<StmtFrame> frames;
  /*! \brief Program (grid) index vars, one per launch axis. */
  Array<Var> grid_vars;
  /*! \brief Grid extents, one per launch axis. */
  Array<PrimExpr> grid_extents;
  /*! \brief Placeholder thread index vars for the x, y and z axes. */
  Array<Var> thread_vars;
  /*! \brief Requested SIMT thread-block extents, when threads= was given. */
  Optional<Array<PrimExpr>> thread_extents;

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<KernelLaunchFrameObj>()
        .def_ro("frames", &KernelLaunchFrameObj::frames)
        .def_ro("grid_vars", &KernelLaunchFrameObj::grid_vars)
        .def_ro("grid_extents", &KernelLaunchFrameObj::grid_extents)
        .def_ro("thread_vars", &KernelLaunchFrameObj::thread_vars)
        .def_ro("thread_extents", &KernelLaunchFrameObj::thread_extents);
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.KernelLaunchFrame", KernelLaunchFrameObj, StmtFrameObj);

 public:
  TL_DLL void EnterWithScope() final {
    for (auto frame = frames.begin(); frame != frames.end(); ++frame) (*frame)->EnterWithScope();
  }
  TL_DLL void ExitWithScope() final {
    for (auto frame = frames.rbegin(); frame != frames.rend(); ++frame) (*frame)->ExitWithScope();
  }
};

using KernelLaunchFrameNode = KernelLaunchFrameObj;

class KernelLaunchFrame : public StmtFrame {
 public:
  explicit KernelLaunchFrame(ObjectPtr<KernelLaunchFrameObj> data) : StmtFrame(UnsafeInit{}) {
    ICHECK(data != nullptr);
    data_ = std::move(data);
  }
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(KernelLaunchFrame, StmtFrame, KernelLaunchFrameObj);
};

}  // namespace tl
}  // namespace tvm

#endif  // TILELANG_IR_H_
