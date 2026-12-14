"""Exercise matching Ascend argument layouts and AI CPU device lifetimes without CANN."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


_FAKE_CANN = r"""
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace {
struct Binary { int device; void* context; bool cpu; int pending = 0; };
struct Event { void* context; Binary* binary = nullptr; };
thread_local int device = 0;
thread_local void* context = reinterpret_cast<void*>(0x101);
thread_local Binary* launched = nullptr;
std::mutex mutex;
std::vector<uint8_t> packed;
int loads[2]{}, unloads[2]{}, unsafe_unloads = 0, events = 0;
bool complete = false;
}

extern "C" {
void fake_select(int selected_device, uintptr_t selected_context) {
  device = selected_device; context = reinterpret_cast<void*>(selected_context);
}
uintptr_t fake_context() { return reinterpret_cast<uintptr_t>(context); }
void fake_complete() { std::lock_guard<std::mutex> lock(mutex); complete = true; }
int fake_stat(int which) {
  std::lock_guard<std::mutex> lock(mutex);
  switch (which) {
    case 0: return loads[0]; case 1: return loads[1];
    case 2: return unloads[0]; case 3: return unloads[1];
    case 4: return unsafe_unloads; default: return events;
  }
}
size_t fake_args(void* destination, size_t capacity) {
  std::lock_guard<std::mutex> lock(mutex);
  if (capacity >= packed.size()) std::memcpy(destination, packed.data(), packed.size());
  return packed.size();
}
int32_t aclrtGetDevice(int32_t* out) { *out = device; return 0; }
int32_t aclrtGetCurrentContext(void** out) { *out = context; return 0; }
int32_t aclrtSetCurrentContext(void* value) {
  context = value;
  device = (reinterpret_cast<uintptr_t>(context) >> 8) == 2 ? 1 : 0;
  return 0;
}
int32_t aclrtBinaryLoadFromData(const void*, size_t, const void* options, void** out) {
  std::lock_guard<std::mutex> lock(mutex);
  bool cpu = options != nullptr;
  if (cpu) {
    struct Option { int type; uint32_t value[4]; };
    struct Options { Option* options; size_t count; };
    const auto* config = static_cast<const Options*>(options);
    if (config->count != 1 || config->options->type != 3 || config->options->value[0] != 2)
      return 1;
  }
  *out = new Binary{device, context, cpu};
  ++loads[cpu]; return 0;
}
int32_t aclrtBinaryGetFunction(void* binary, const char*, void** out) { *out = binary; return 0; }
int32_t aclrtRegisterCpuFunc(void* binary, const char* name, const char*, void** out) {
  if (std::strcmp(name, "tl_aicpu_kernel_entry") != 0) return 1;
  *out = binary; return 0;
}
int32_t aclrtBinaryUnLoad(void* value) {
  std::lock_guard<std::mutex> lock(mutex);
  auto* binary = static_cast<Binary*>(value);
  if (context != binary->context || binary->pending != 0) { ++unsafe_unloads; return 1; }
  ++unloads[binary->cpu]; delete binary; return 0;
}
int32_t aclrtLaunchKernelWithHostArgs(void* value, uint32_t blocks, void*, void*,
                                    void* args, size_t bytes, void*, size_t) {
  std::lock_guard<std::mutex> lock(mutex);
  auto* binary = static_cast<Binary*>(value);
  if (binary->device != device || blocks != 1) return 1;
  auto* data = static_cast<const uint8_t*>(args);
  packed.assign(data, data + bytes); launched = binary; return 0;
}
int32_t aclrtCreateEventExWithFlag(void** out, uint32_t) {
  std::lock_guard<std::mutex> lock(mutex);
  *out = new Event{context}; ++events; return 0;
}
int32_t aclrtRecordEvent(void* value, void*) {
  std::lock_guard<std::mutex> lock(mutex);
  auto* event = static_cast<Event*>(value);
  if (event->context != context || !launched) return 1;
  event->binary = launched; ++launched->pending; return 0;
}
int32_t aclrtQueryEventStatus(void* value, int32_t* status) {
  std::lock_guard<std::mutex> lock(mutex);
  if (static_cast<Event*>(value)->context != context) return 1;
  *status = complete ? 1 : 0; return 0;
}
int32_t aclrtDestroyEvent(void* value) {
  std::lock_guard<std::mutex> lock(mutex);
  auto* event = static_cast<Event*>(value);
  if (event->context != context || !complete) return 1;
  --event->binary->pending; --events; delete event; return 0;
}
const char* aclGetRecentErrMsg() { return "fake ACL state mismatch"; }
}
"""

_CHECK = r"""
import ctypes as c
import gc
import struct
import sys
import time

import tilelang
from testing.ascend.aicpu.test_module import _load, _payload, device_library

api = c.CDLL(sys.argv[1])
api.fake_context.restype = c.c_size_t
api.fake_args.restype = c.c_size_t
types = ((0,32,1),(1,32,1),(2,32,1),(6,8,1),(0,64,1),(1,64,1))
values = (-17, (1<<32)-1, -1.25, True, (1<<40)+7, (1<<62)+5)
expected = struct.pack("<iIfB3xqQ", *values)

def capture():
    buffer = c.create_string_buffer(128)
    size = api.fake_args(buffer, c.c_size_t(len(buffer)))
    return buffer.raw[:size]

def missing(function):
    try:
        function(*values[:-1])
    except Exception as error:
        assert "Missing AI CPU arguments" in str(error), str(error)
    else:
        raise AssertionError("missing arguments were accepted")

load_core = tilelang.tvm.ffi.get_global_func("ffi.Module.load_from_bytes.asc")
core = load_core(bytearray(_payload(b"device", tuple((1,8,1) if dtype == (6,8,1) else dtype for dtype in types), fmt=b"aibin")))
entry = core.get_function("kernel")
entry(*values)
assert capture() == expected
del entry, core
gc.collect()

# Preserve the existing AI Core width/alignment behavior beyond AI CPU's dtypes.
narrow_types = ((0,8,1),(1,16,1),(2,64,1),(0,64,1))
core = load_core(bytearray(_payload(b"device", narrow_types, fmt=b"aibin")))
entry = core.get_function("kernel")
entry(-7, 65535, -1.25, (1<<40)+3)
assert capture() == struct.pack("<b3xH2xdq", -7, 65535, -1.25, (1<<40)+3)
del entry, core
gc.collect()
assert api.fake_stat(0) == 2 and api.fake_stat(2) == 2

cpu = _load(_payload(device_library(arg_bytes=32), types))
assert api.fake_stat(1) == 0 and api.fake_stat(5) == 0
entry = cpu.get_function("kernel")
assert api.fake_stat(1) == 0 and api.fake_stat(5) == 0
for device, context in [(0,0x101),(0,0x102),(1,0x201),(0,0x103)]:
    api.fake_select(device, c.c_size_t(context))
    entry(*values)
    assert capture() == expected
    assert api.fake_context() == context
assert api.fake_stat(1) == 2  # One load for each Device ID, not each Context.
assert api.fake_stat(5) == 4
missing(entry)
del entry, cpu
gc.collect()
assert api.fake_stat(3) == 0  # Incomplete work still owns the device binary.
assert api.fake_stat(4) == 0
api.fake_complete()
# Retirement is automatic; observe ACL counters without an explicit collect call.
deadline = time.monotonic() + 5
while api.fake_stat(3) != 2 and time.monotonic() < deadline:
    time.sleep(0.01)
assert api.fake_stat(3) == 2
assert api.fake_stat(5) == 0 and api.fake_stat(4) == 0
assert api.fake_context() == 0x103
"""


def test_matching_packing_device_cache_and_async_retirement(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a Host C++ compiler is required for the fake-CANN regression")
    source = tmp_path / "fake.cc"
    library = tmp_path / "libascendcl.so"
    source.write_text(_FAKE_CANN)
    subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    check = tmp_path / "check.py"
    check.write_text(_CHECK)
    root = Path(__file__).resolve().parents[3]
    environment = dict(os.environ, LD_LIBRARY_PATH=str(tmp_path) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    environment["PYTHONPATH"] = str(root) + os.pathsep + environment.get("PYTHONPATH", "")
    subprocess.run(
        [sys.executable, str(check), str(library)],
        cwd=root,
        env=environment,
        check=True,
        text=True,
        capture_output=True,
        timeout=60,
    )


def test_aibin_inspection_returns_original_bytes(tmp_path):
    if shutil.which("c++") is None:
        pytest.skip("a Host C++ compiler is required for native binary inspection")
    from tvm_ffi import cpp
    from tilelang import tvm
    from testing.ascend.aicpu.test_module import _load, _payload, device_library

    # InspectSource is a native String interface. Bridge to Bytes before Python
    # decoding, so the ELF's non-UTF-8 machine field is preserved losslessly.
    bridge = cpp.load_inline(
        "tilelang_aicpu_binary_inspection",
        cpp_sources="""
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/string.h>
tvm::ffi::Bytes InspectBinary(tvm::ffi::Module module) {
  tvm::ffi::String data = module->InspectSource("aibin");
  return tvm::ffi::Bytes(data.data(), data.size());
}
""",
        functions="InspectBinary",
        build_directory=str(tmp_path / "bridge"),
    )
    binary = device_library()
    cpu = _load(_payload(binary))
    core = tvm.ffi.get_global_func("ffi.Module.load_from_bytes.asc")(bytearray(_payload(binary)))
    for module in (core, cpu):
        assert bytes(bridge["InspectBinary"](module)) == binary
    # Source-only queries keep their existing meaning after deserialization.
    assert cpu.inspect_source() == "" and cpu.inspect_source("aicpu") == ""
    assert cpu.inspect_source("unknown") == ""
