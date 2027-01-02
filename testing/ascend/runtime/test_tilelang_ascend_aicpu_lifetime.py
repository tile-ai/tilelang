"""Fault injection for AI CPU submission and workspace lifetime; no CANN/NPU."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import tilelang.testing

from testing.ascend.runtime.test_tilelang_ascend_arg_pack import _FAKE_CANN


pytestmark = tilelang.testing.requires_ascend.marks("compile-only")


def _fault_runtime():
    source = _FAKE_CANN.replace(
        "bool complete = false;",
        "bool complete = false; int sequence = 0, complete_through = 0, launches = 0;"
        " thread_local int fault = 0; int live_workspaces = 0, allocations = 0, fail_allocation = 0;",
    )
    source = source.replace(
        "thread_local void* context = reinterpret_cast<void*>(0x101);",
        "thread_local void* context = nullptr;",
    )
    source = source.replace(
        "struct Event { void* context; Binary* binary = nullptr; };",
        "struct Event { void* context; Binary* binary = nullptr; int sequence = 0; };",
    )
    source = source.replace(
        'extern "C" {',
        'extern "C" {\n'
        "void fake_fault(int value) { fault=value; }\n"
        "void fake_finish(int value) { std::lock_guard<std::mutex> lock(mutex); complete_through=value; }\n"
        "int fake_launches() { std::lock_guard<std::mutex> lock(mutex); return launches; }\n"
        "int fake_live() { std::lock_guard<std::mutex> lock(mutex); return live_workspaces; }\n"
        "void fake_fail_allocation(int value) { fail_allocation=value; }\n",
        1,
    )
    source = source.replace(
        "int32_t aclrtGetCurrentContext(void** out) { *out = context; return 0; }",
        "int32_t aclrtGetCurrentContext(void** out) { if (fault==1) { fault=0; return 1; } *out=context; return context ? 0 : 1; }",
    )
    source = source.replace(
        "int32_t aclrtSetCurrentContext(void* value) {",
        "int32_t aclrtSetCurrentContext(void* value) { if (fault==2 && reinterpret_cast<uintptr_t>(value)==0x102) { fault=0; return 1; }",
    )
    source = source.replace(
        "  bool cpu = options != nullptr;",
        "  if (fault==6) { fault=0; return 1; }\n  bool cpu = options != nullptr;",
    )
    source = source.replace(
        "  auto* binary = static_cast<Binary*>(value);\n  if (binary->device != device",
        "  ++launches; if (fault==4) { fault=0; return 1; }\n  auto* binary = static_cast<Binary*>(value);\n  if (binary->device != device",
    )
    source = source.replace(
        "  *out = new Event{context}; ++events; return 0;",
        "  if (fault==3) { fault=0; return 1; }\n  *out = new Event{context,nullptr,++sequence}; ++events; return 0;",
    )
    source = source.replace(
        "  auto* event = static_cast<Event*>(value);\n  if (event->context != context || !launched)",
        "  if (fault==5) { fault=0; return 1; }\n"
        "  auto* event = static_cast<Event*>(value);\n  if (event->context != context || !launched)",
    )
    source = source.replace(
        "*status = complete ? 1 : 0;",
        "*status = (complete || static_cast<Event*>(value)->sequence <= complete_through) ? 1 : 0;",
    )
    source = source.replace(
        "event->context != context || !complete",
        "event->context != context || (!complete && event->sequence > complete_through)",
    )
    return (
        source
        + r"""
#include <dlpack/dlpack.h>
extern "C" int fake_allocator(DLTensor* prototype, DLManagedTensorVersioned** out,
                               void* error_ctx, void (*SetError)(void*,const char*,const char*)) {
  std::lock_guard<std::mutex> lock(mutex);
  if (++allocations==fail_allocation) {
    SetError(error_ctx,"RuntimeError","injected allocation failure");
    return -1;
  }
  auto* tensor=new DLManagedTensorVersioned{};
  tensor->version={DLPACK_MAJOR_VERSION,DLPACK_MINOR_VERSION};
  tensor->dl_tensor=*prototype;
  tensor->dl_tensor.shape=new int64_t[prototype->ndim];
  int64_t bytes=(prototype->dtype.bits+7)/8;
  for(int i=0;i<prototype->ndim;++i) {
    tensor->dl_tensor.shape[i]=prototype->shape[i];
    bytes*=prototype->shape[i];
  }
  tensor->dl_tensor.data=new char[bytes];
  tensor->dl_tensor.strides=nullptr;
  tensor->dl_tensor.byte_offset=0;
  tensor->deleter=[](DLManagedTensorVersioned* value) {
    std::lock_guard<std::mutex> lock(mutex);
    --live_workspaces;
    delete[] static_cast<char*>(value->dl_tensor.data);
    delete[] value->dl_tensor.shape;
    delete value;
  };
  ++live_workspaces;
  *out=tensor;
  return 0;
}
"""
    )


_CHECK = r"""
import ctypes as c
import gc
from pathlib import Path
import sys
import time

import tilelang
from tilelang import tvm
from tvm import tirx
import tvm_ffi.core
from tilelang.backend import create_backend_context
from tilelang.engine.lower import host_codegen
from testing.ascend.aicpu.test_module import _load, _payload, device_library

api=c.CDLL(sys.argv[1])
api.fake_context.restype=c.c_size_t
api.fake_select(0,c.c_size_t(0x101))
runtime=c.CDLL(tvm_ffi.core.__file__)
runtime.TVMFFIEnvSetDLPackManagedTensorAllocator.argtypes=[c.c_void_p,c.c_int,c.c_void_p]
assert runtime.TVMFFIEnvSetDLPackManagedTensorAllocator(c.cast(api.fake_allocator,c.c_void_p),1,None)==0

def wait(predicate):
    deadline=time.monotonic()+5
    while not predicate() and time.monotonic()<deadline:
        time.sleep(0.01)
    assert predicate(), (api.fake_live(), api.fake_stat(5), api.fake_launches())

def fails(call, text):
    try:
        call()
    except Exception as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError("expected failure: "+text)

def make_host(after=None, repeat=False, second_allocation=False, aot=False, external=False, pass_pointer=False, legacy=False):
    workspace=tirx.Var("workspace","handle")
    allocate=tirx.call_packed("tl.aicpu.alloc_workspace",tirx.IntImm("int64",32))
    allocate=tirx.Call("handle",allocate.op,allocate.args)
    body=[tirx.Bind(workspace,allocate)]
    if second_allocation:
        body.append(tirx.Bind(tirx.Var("other","handle"),allocate))
    params=[tirx.Var("external","handle")] if external else []
    body.append(tirx.Evaluate(tirx.call_packed("kernel",params[0] if external else workspace)))
    if after:
        body.append(tirx.Evaluate(tirx.call_packed(after,*([workspace] if pass_pointer else []))))
    if repeat:
        body.append(tirx.Evaluate(tirx.call_packed("kernel",workspace)))
    if legacy:
        body.append(tirx.Evaluate(tirx.call_packed("tl.aicpu.free_workspace",workspace)))
    function=tirx.PrimFunc(params,tirx.SeqStmt(body)).with_attrs({
        "global_symbol":"invoke","target":tvm.target.Target("c",host="c"),
        "tl.aicpu.workspace_scope":1,"tirx.is_entry_func":1,
    })
    if legacy:
        function=function.without_attr("tl.aicpu.workspace_scope")
    mod=tilelang.transform.MakePackedAPI()(tvm.IRModule({"invoke":function}))
    context=create_backend_context("ascend_aicpu","c","tvm_ffi")
    host=host_codegen(mod,context)
    host.import_module(_load(_payload(device_library(arg_bytes=8),((3,64,1),))))
    if aot:
        path=Path(sys.argv[1]).parent/"workspace.so"
        host.export_library(str(path))
        relocated=path.with_name("relocated.so")
        path.rename(relocated)
        return tvm.runtime.load_module(str(relocated))
    return tvm.runtime.Executable(host).jit()

case=sys.argv[2]
if case=="missing":
    module=_load(_payload(device_library()))
    entry=module.get_function("kernel")
    fails(entry,sys.argv[3])
    assert api.fake_launches()==0
elif case=="load":
    module=_load(_payload(device_library()))
    entry=module.get_function("kernel")
    api.fake_fault(6)
    fails(entry,"aclrtBinaryLoadFromData")
    entry()
    assert api.fake_launches()==1 and api.fake_stat(1)==1
    api.fake_complete()
elif case=="create":
    host=make_host()
    entry=host.get_function("invoke")
    api.fake_fault(3)
    fails(entry,"aclrtCreateEventExWithFlag")
    assert api.fake_launches()==0 and api.fake_live()==0 and api.fake_stat(5)==0
    entry()
    assert api.fake_launches()==1 and api.fake_live()==1
    api.fake_complete()
    wait(lambda: api.fake_live()==0)
elif case in ("save","restore"):
    module=_load(_payload(device_library()))
    entry=module.get_function("kernel")
    entry()
    api.fake_select(0,c.c_size_t(0x102))
    api.fake_fault(1 if case=="save" else 2)
    fails(entry,"aclrtGetCurrentContext" if case=="save" else "restore")
    assert api.fake_context()==0x102 and api.fake_launches()==1
    entry()
    assert api.fake_context()==0x102 and api.fake_launches()==2
    api.fake_complete()
elif case in ("launch","record"):
    host=make_host()
    entry=host.get_function("invoke")
    api.fake_fault(4 if case=="launch" else 5)
    fails(entry,"aclrtLaunchKernelWithHostArgs" if case=="launch" else "aclrtRecordEvent")
    assert api.fake_live()==1
    fails(entry,"AI CPU device has failed")
    del entry,host
    gc.collect()
    # Queued after the failed module, this healthy module proves that the
    # retainer has visited the failed module before retiring the sentinel.
    sentinel=_load(_payload(device_library()))
    sentinel_entry=sentinel.get_function("kernel")
    sentinel_entry()
    api.fake_complete()
    del sentinel_entry,sentinel
    gc.collect()
    wait(lambda: api.fake_stat(5)==1 and api.fake_stat(3)==1)
    assert api.fake_live()==1 and api.fake_stat(4)==0
elif case=="retire":
    host=make_host()
    entry=host.get_function("invoke")
    entry()
    entry()
    assert api.fake_live()==2
    api.fake_finish(1)
    wait(lambda: api.fake_live()==1)
    entry()
    assert api.fake_live()==2
    api.fake_finish(2)
    wait(lambda: api.fake_live()==1)
    api.fake_finish(3)
    wait(lambda: api.fake_live()==0)
elif case=="shared":
    host=make_host(repeat=True)
    host.get_function("invoke")()
    assert api.fake_launches()==2 and api.fake_live()==1
    api.fake_finish(1)
    wait(lambda: api.fake_stat(5)==1)
    assert api.fake_live()==1
    api.fake_finish(2)
    wait(lambda: api.fake_live()==0)
elif case in ("host_error","aot_error"):
    @tvm.ffi.register_global_func("lifetime.fail",override=True)
    def fail():
        raise RuntimeError("injected host failure")
    host=make_host(after="lifetime.fail",aot=case=="aot_error")
    fails(host.get_function("invoke"),"injected host failure")
    assert api.fake_live()==1 and api.fake_launches()==1
    api.fake_complete()
    wait(lambda: api.fake_live()==0)
elif case=="legacy":
    host=make_host(aot=True,legacy=True)
    host.get_function("invoke")()
    assert api.fake_live()==1 and api.fake_launches()==1
    api.fake_complete()
    wait(lambda: api.fake_live()==0)
elif case=="allocation":
    host=make_host(second_allocation=True)
    api.fake_fail_allocation(2)
    fails(host.get_function("invoke"),"injected allocation failure")
    assert api.fake_live()==0 and api.fake_launches()==0
elif case=="nested_share":
    inner=make_host(external=True)
    @tvm.ffi.register_global_func("lifetime.nested",override=True)
    def nested(pointer):
        inner.get_function("invoke")(pointer)
    outer=make_host(after="lifetime.nested",pass_pointer=True)
    outer.get_function("invoke")()
    assert api.fake_launches()==2 and api.fake_live()==2
    api.fake_finish(1)
    wait(lambda: api.fake_stat(5)==1)
    assert api.fake_live()==2
    api.fake_finish(2)
    wait(lambda: api.fake_live()==0)
elif case=="nested":
    @tvm.ffi.register_global_func("lifetime.fail",override=True)
    def fail():
        raise RuntimeError("nested host failure")
    inner=make_host(after="lifetime.fail")
    @tvm.ffi.register_global_func("lifetime.nested",override=True)
    def nested():
        fails(inner.get_function("invoke"),"nested host failure")
    outer=make_host(after="lifetime.nested",repeat=True)
    outer.get_function("invoke")()
    assert api.fake_launches()==3 and api.fake_live()==2
    api.fake_finish(2)
    wait(lambda: api.fake_live()==1)
    api.fake_finish(3)
    wait(lambda: api.fake_live()==0)
else:
    raise AssertionError(case)
print("PASS",case)
"""


def _run(tmp_path, case, missing=None):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a Host C++ compiler is required")
    root = Path(__file__).resolve().parents[3]
    source = _fault_runtime()
    if missing:
        source = source.replace("int32_t " + missing + "(", "int32_t omitted_" + missing + "(")
    cpp = tmp_path / "fake.cc"
    cpp.write_text(source)
    library = tmp_path / "libascendcl.so"
    include = root / "3rdparty/tvm/3rdparty/tvm-ffi/3rdparty/dlpack/include"
    subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", "-I" + str(include), str(cpp), "-o", str(library)], check=True)
    script = tmp_path / "check.py"
    script.write_text(_CHECK)
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = str(tmp_path) + os.pathsep + environment.get("LD_LIBRARY_PATH", "")
    environment["PYTHONPATH"] = str(root) + os.pathsep + environment.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, str(script), str(library), case, missing or ""],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "symbol",
    [
        "aclrtCreateEventExWithFlag",
        "aclrtRecordEvent",
        "aclrtQueryEventStatus",
        "aclrtDestroyEvent",
        "aclrtGetCurrentContext",
        "aclrtSetCurrentContext",
    ],
)
def test_missing_completion_api_never_launches(tmp_path, symbol):
    _run(tmp_path, "missing", symbol)


@pytest.mark.parametrize("case", ["create", "save", "restore", "load"])
def test_prelaunch_failure_remains_retryable(tmp_path, case):
    _run(tmp_path, case)


@pytest.mark.parametrize("case", ["launch", "record"])
def test_uncertain_submission_quarantines_resources(tmp_path, case):
    _run(tmp_path, case)


@pytest.mark.parametrize("case", ["retire", "shared", "host_error", "aot_error", "allocation", "nested", "nested_share", "legacy"])
def test_workspace_ownership_follows_invocation_and_tickets(tmp_path, case):
    _run(tmp_path, case)
