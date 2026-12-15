/*!
 * \file tl/ascend/ir.cc
 * \brief Ascend-specific TileLang frontend frames on external apache/tvm-tirx.
 */

#include "ir.h"

#include <tvm/ffi/reflection/creator.h>
#include <tvm/ir/stmt.h>
#include <tvm/script/ir_builder/frame.h>
#include <tvm/script/ir_builder/ir.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>

#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace script::ir_builder::ir;
using namespace ffi;

namespace {

Stmt WrapLaunchThreadRegion(const Var &var, const String &thread_tag,
                            const PrimExpr &extent, Stmt inner) {
  return RegionStmt(tirx::launch_thread_op(), {StringImm(thread_tag), extent},
                    {var}, DictAttrs(), SeqStmt(std::move(inner)), {});
}

Stmt WrapCodeBlock(const char *name, Map<String, Any> annotations, Stmt body) {
  annotations.Set(kBlockNameAttr, String(name));
  return RegionStmt(region_op::code_block(), {}, {}, DictAttrs(annotations),
                    SeqStmt(std::move(body)), {});
}

} // namespace

KernelLaunchFrame MixedKernelLaunch(const Array<PrimExpr> &grid_size,
                                    PrimExpr cthread_extent,
                                    const Map<String, Any> &attrs) {
  ObjectPtr<KernelLaunchFrameObj> n = make_object<KernelLaunchFrameObj>();

  ICHECK_EQ(grid_size.size(), 1U) << "MixedKernel only supports 1-D grid";
  const auto *vector_count = cthread_extent.as<IntImmObj>();
  ICHECK(vector_count != nullptr &&
         (IntImmVal(vector_count) == 1 || IntImmVal(vector_count) == 2))
      << "Mixed-kernel vector_count must be the constant integer 1 or 2, got "
      << cthread_extent;

  ForFrame bx_frame = MakeThreadBindingFrame("bx", "blockIdx.x", grid_size[0]);
  n->grid_vars.push_back(bx_frame->vars[0]);
  n->grid_extents.push_back(grid_size[0]);
  n->frames.push_back(bx_frame);

  ForFrame sid_frame = MakeThreadBindingFrame("sid", "cthread", cthread_extent);
  n->grid_vars.push_back(sid_frame->vars[0]);
  n->grid_extents.push_back(cthread_extent);
  n->frames.push_back(sid_frame);

  ForFrame thread_frame = MakeLaunchThreadFrame();
  n->thread_vars = thread_frame->vars;
  n->frames.push_back(thread_frame);

  Map<String, Any> block_annotations = attrs;
  block_annotations.Set(kBlockNameAttr, String(DeviceMainBlockName));
  block_annotations.Set("vector_count", cthread_extent);
  RegionFrame main_block = Region(region_op::kernel_root(), {}, Array<Var>{},
                                  DictAttrs(block_annotations));
  n->frames.push_back(main_block);

  return KernelLaunchFrame(n);
}

class SimtVFFrameObj : public StmtFrameObj {
public:
  Array<PrimExpr> thread_extents;
  Array<Var> thread_vars;
  int64_t vf_latency_{0};
  int64_t source_index_{0};

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<SimtVFFrameObj>()
        .def_ro("thread_extents", &SimtVFFrameObj::thread_extents)
        .def_ro("thread_vars", &SimtVFFrameObj::thread_vars);
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.SimtVFFrame", SimtVFFrameObj,
                                    StmtFrameObj);

public:
  TL_DLL void EnterWithScope() final { StmtFrameObj::EnterWithScope(); }

  TL_DLL void ExitWithScope() final {
    StmtFrameObj::ExitWithScope();
    ICHECK_EQ(thread_extents.size(), 3U)
        << "SimtVF requires exactly 3 thread extents [tx, ty, tz]";
    ICHECK_EQ(thread_vars.size(), 3U)
        << "SimtVF requires exactly 3 thread vars [tx, ty, tz]";

    Stmt body = SeqStmt(stmts);
    Map<String, Any> scope_attrs;
    scope_attrs.Set("tl.simtvf_scope", IntImm(PrimType::Int(32), 1));
    body = RegionStmt(region_op::code_block(), {StringImm("simtvf")}, {},
                      DictAttrs(scope_attrs), SeqStmt(std::move(body)), {});

    body = WrapLaunchThreadRegion(thread_vars[2], "threadIdx.z",
                                  thread_extents[2], std::move(body));
    body = WrapLaunchThreadRegion(thread_vars[1], "threadIdx.y",
                                  thread_extents[1], std::move(body));
    body = WrapLaunchThreadRegion(thread_vars[0], "threadIdx.x",
                                  thread_extents[0], std::move(body));

    Map<String, Any> simtvf_annotations;
    simtvf_annotations.Set("tl.vf_source_index",
                           IntImm(PrimType::Int(64), source_index_));
    if (vf_latency_ > 0) {
      simtvf_annotations.Set("tl.vf_latency",
                             IntImm(PrimType::Int(64), vf_latency_));
    }
    Stmt stmt = WrapCodeBlock("SIMT_VF", std::move(simtvf_annotations),
                              std::move(body));
    AddToParent(std::move(stmt), UnknownLoc());
  }
};

class SimtVFFrame : public StmtFrame {
public:
  explicit SimtVFFrame(ObjectPtr<SimtVFFrameObj> data)
      : StmtFrame(UnsafeInit{}) {
    ICHECK(data != nullptr);
    data_ = std::move(data);
  }
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(SimtVFFrame, StmtFrame,
                                                SimtVFFrameObj);
};

SimtVFFrame SimtVF(const Array<PrimExpr> &thread_extents, int64_t vf_latency,
                   int64_t source_index) {
  ICHECK_EQ(thread_extents.size(), 3U)
      << "SimtVF requires exactly 3 thread extents [tx, ty, tz]";
  ObjectPtr<SimtVFFrameObj> n = make_object<SimtVFFrameObj>();
  n->thread_extents = thread_extents;
  PrimType dtype = PrimType::Int(32);
  n->thread_vars = {
      PrimVar("simtvf_tx", dtype),
      PrimVar("simtvf_ty", dtype),
      PrimVar("simtvf_tz", dtype),
  };
  n->vf_latency_ = vf_latency;
  n->source_index_ = source_index;
  return SimtVFFrame(n);
}

class SimdVFFrameObj : public StmtFrameObj {
public:
  int64_t vf_latency_{0};
  int64_t source_index_{0};
  int64_t lanes_{128};

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<SimdVFFrameObj>();
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.SimdVFFrame", SimdVFFrameObj,
                                    StmtFrameObj);

public:
  TL_DLL void EnterWithScope() final { StmtFrameObj::EnterWithScope(); }

  TL_DLL void ExitWithScope() final {
    StmtFrameObj::ExitWithScope();
    Stmt body = SeqStmt(stmts);

    Map<String, Any> scope_attrs;
    scope_attrs.Set("tl.simdvf_scope", IntImm(PrimType::Int(32), 1));
    body = RegionStmt(region_op::code_block(), {StringImm("simdvf")}, {},
                      DictAttrs(scope_attrs), SeqStmt(std::move(body)), {});

    Map<String, Any> simdvf_annotations;
    simdvf_annotations.Set("tl.vf_source_index",
                           IntImm(PrimType::Int(64), source_index_));
    simdvf_annotations.Set("tl.simdvf_lanes",
                           IntImm(PrimType::Int(64), lanes_));
    if (vf_latency_ > 0) {
      simdvf_annotations.Set("tl.vf_latency",
                             IntImm(PrimType::Int(64), vf_latency_));
    }
    Stmt stmt = WrapCodeBlock("SIMD_VF", std::move(simdvf_annotations),
                              std::move(body));
    AddToParent(std::move(stmt), UnknownLoc());
  }
};

class SimdVFFrame : public StmtFrame {
public:
  explicit SimdVFFrame(ObjectPtr<SimdVFFrameObj> data)
      : StmtFrame(UnsafeInit{}) {
    ICHECK(data != nullptr);
    data_ = std::move(data);
  }
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(SimdVFFrame, StmtFrame,
                                                SimdVFFrameObj);
};

bool SimdVFLanesValid(int64_t lanes) {
  return lanes == 64 || lanes == 128 || lanes == 256;
}

SimdVFFrame SimdVF(int64_t vf_latency, int64_t source_index, int64_t lanes) {
  ICHECK(SimdVFLanesValid(lanes))
      << "ValueError: T.SimdVF lanes must be one of {64, 128, 256}, got "
      << lanes;
  ObjectPtr<SimdVFFrameObj> n = make_object<SimdVFFrameObj>();
  n->vf_latency_ = vf_latency;
  n->source_index_ = source_index;
  n->lanes_ = lanes;
  return SimdVFFrame(n);
}

class CubeFrameObj : public StmtFrameObj {
public:
  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<CubeFrameObj>();
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.CubeFrame", CubeFrameObj, StmtFrameObj);

public:
  TL_DLL void EnterWithScope() final { StmtFrameObj::EnterWithScope(); }

  TL_DLL void ExitWithScope() final {
    StmtFrameObj::ExitWithScope();
    Stmt body = SeqStmt(stmts);
    Stmt stmt = WrapCodeBlock("CUBE", {}, std::move(body));
    AddToParent(std::move(stmt), UnknownLoc());
  }
};

class CubeFrame : public StmtFrame {
public:
  explicit CubeFrame(ObjectPtr<CubeFrameObj> data) : StmtFrame(UnsafeInit{}) {
    ICHECK(data != nullptr);
    data_ = std::move(data);
  }
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(CubeFrame, StmtFrame,
                                                CubeFrameObj);
};

CubeFrame Cube() { return CubeFrame(make_object<CubeFrameObj>()); }

class VectorFrameObj : public StmtFrameObj {
public:
  int vector_count{1};
  Var sid_var{UnsafeInit{}};

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<VectorFrameObj>()
        .def_ro("vector_count", &VectorFrameObj::vector_count)
        .def_ro("sid_var", &VectorFrameObj::sid_var);
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.VectorFrame", VectorFrameObj,
                                    StmtFrameObj);

public:
  TL_DLL void EnterWithScope() final { StmtFrameObj::EnterWithScope(); }

  TL_DLL void ExitWithScope() final {
    StmtFrameObj::ExitWithScope();
    Stmt body = SeqStmt(stmts);

    PrimType dtype = PrimType::Int(32);
    PrimExpr extent = IntImm(dtype, vector_count);
    body = WrapLaunchThreadRegion(sid_var, "cthread", extent, std::move(body));

    Map<String, Any> annotations;
    annotations.Set("vector_count", IntImm(dtype, vector_count));
    Stmt stmt =
        WrapCodeBlock("VECTOR", std::move(annotations), std::move(body));
    AddToParent(std::move(stmt), UnknownLoc());
  }
};

class VectorFrame : public StmtFrame {
public:
  explicit VectorFrame(ObjectPtr<VectorFrameObj> data)
      : StmtFrame(UnsafeInit{}) {
    ICHECK(data != nullptr);
    data_ = std::move(data);
  }
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(VectorFrame, StmtFrame,
                                                VectorFrameObj);
};

VectorFrame Vector(int vector_count) {
  ICHECK(vector_count >= 1 && vector_count <= 2)
      << "Vector core count must be 1 or 2, got " << vector_count;
  auto n = make_object<VectorFrameObj>();
  n->vector_count = vector_count;
  n->sid_var = PrimVar("sid", PrimType::Int(32));
  return VectorFrame(n);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef()
      .def("tl.SimtVF", SimtVF)
      .def("tl.Cube", Cube)
      .def("tl.Vector", Vector)
      .def("tl.MixedKernelLaunch", MixedKernelLaunch)
      .def("tl.SimdVF",
           [](int64_t vf_latency, int64_t source_index, int64_t lanes) {
             return SimdVF(vf_latency, source_index, lanes);
           });
  SimtVFFrameObj::RegisterReflection();
  SimdVFFrameObj::RegisterReflection();
  CubeFrameObj::RegisterReflection();
  VectorFrameObj::RegisterReflection();
}

} // namespace tl
} // namespace tvm
