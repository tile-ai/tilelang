"""VMI memory-access descriptors and interface adaptation (structural).

Hardware independent.  Each case lowers the real TileLang PTO pipeline (no
device execution) and inspects the produced TIR/PTODSL.  Cases that the
backend can express also call ``tilelang.compile``, which runs PTODSL -> PTOAS
(VPTO) -> Bisheng; that is compile evidence, not numerical evidence (device
results live in ``test_pto_vmi_memory_access_run.py``).

The frontend keeps an ordinary ``T.vmi.vload``/``T.vmi.vstore`` address as the
raw ``BufferLoad``; ``LegalizePTOVMIMemoryAccess`` builds the descriptor in TIR
after ``InjectAssumes``, so the proof sees branch facts and the result is
visible to the scheduler.  This file verifies:

* Descriptor construction: the true start address and the per-access-mode
  effective extent.  The VMI instruction offset is zero unless a relocation
  candidate moves the source position into it; descriptor base + instruction
  offset always equals the original access address after the normal
  negative-index legalization.
* Physical envelopes: supported ordinary single-element loads declare one
  element, while other ordinary loads round up to full physical vectors; group
  envelopes cover all groups (a slot counts one element per group, a static
  negative stride relocates the lowest address and compensates with the
  instruction offset, a padded row-major view declares its logical prefix from
  the buffer origin, and a whole tight buffer is used only when its envelope
  and every axis start are proven compatible with the buffer).
  A dynamic group or block stride is rejected instead of falling back to a
  fabricated range; a static negative stride is rejected only when no complete
  descriptor preserves the address; ``block_stride`` extents are measured in
  32B blocks.  Genuine FP4 descriptors stay logical and are packed exactly
  once; packed (PK) store extents stay logical target elements; gather/scatter
  preserve non-zero bases.
* Descriptor-local validation: automatic and explicit descriptors preserve the
  source address and contain the complete instruction envelope.  Logical region
  reconstruction is delegated to the shared memory detector, so cross-row,
  transposed and dynamic accesses do not require a duplicate frontend coverage
  proof.  API, UB-scope, mask, direction and element-unit checks stay in the
  frontend.
* Masks never shrink the may-write extent, a logical ``size=80`` load declares
  both physical reads, and the descriptor pass runs exactly once on the PTO
  path in the documented position (and never for plain AscendC).
* Code generation rejects an unlowered outermost raw address at the correct
  VMI operand; a nested scalar read inside a formal descriptor stays a real
  read.
* Removed interface parameters (``repeat_stride``, vload ``unpack`` /
  ``to_dtype``, vstore ``pmode``) fail in a legal scope.

``size=80`` VMI vectors are not constructible by the PTODSL VMI API
(lane counts are 1/2/4/8/64/128/256).  Their real lowering is verified with a
direct PTOAS compile of the PTO form the descriptor describes; the TileLang
diagnostics/descriptors are verified structurally.
"""

from __future__ import annotations

import itertools
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager

import pytest
import torch  # noqa: F401  (torch/torch_npu must import before tilelang/ptodsl)

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

import tvm_ffi
import tvm_tirx
from tvm_tirx import ir, prim, sym, tirx

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.target import normalize_ascend_target, normalize_pto_target
from tilelang.engine.lower import lower as _lower
from tilelang.instrumentation import (
    PassEventObserver,
    PassInstrumentationTool,
    StackedPassInstrument,
    compile_pass_instrumentation,
    create_pass_instruments,
)
from tilelang.language.eager.utils import construct_strides

FP4 = "float4_e2m1fn"
F16 = "float16"
F32 = "float32"
F8_E4M3 = "float8_e4m3fn"


# ---------------------------------------------------------------------------
# Pipeline/diagnostic helpers
# ---------------------------------------------------------------------------
def _lower_pto(func):
    """Lower *func* for the PTO target and capture the pre-LowerAccessPtr module."""
    artifact, observer = _lower_pto_traced(func, capture_start="tl.LowerAccessPtr")
    artifact._pre_lower_access_ptr_mod = observer.started_module
    return artifact


def _compile_pto(func, *, pass_configs=None):
    """Compile through the PTODSL -> PTOAS (VPTO) -> Bisheng pipeline."""
    if shutil.which("ptoas") is None or shutil.which("bisheng") is None:
        pytest.skip("ptoas/bisheng toolchain is unavailable in the current environment")
    return tilelang.compile(func, target="pto", out_idx=-1, pass_configs=pass_configs)


class _TraceObserver(PassEventObserver):
    """Record visited pass names and selected module boundaries."""

    def __init__(self, capture_start=None, capture_finish=None, capture_finished=()):
        self.names = []
        self.capture_start = capture_start
        self.capture_finish = capture_finish
        self.capture_finished = frozenset(capture_finished)
        self.started_module = None
        self.finished_module = None
        self.finished_modules = {}

    def pass_started(self, mod, event):
        self.names.append(event.name)
        if event.name == self.capture_start and self.started_module is None:
            self.started_module = mod

    def pass_finished(self, mod, event, state):
        if event.name == self.capture_finish and self.finished_module is None:
            self.finished_module = mod
        if event.name in self.capture_finished and event.name not in self.finished_modules:
            self.finished_modules[event.name] = mod


class _TraceTool(PassInstrumentationTool):
    def __init__(self, observer):
        self.observer = observer

    def create_pass_instrument(self):
        return StackedPassInstrument(self.observer)


_TRACE_IDS = itertools.count()


def _lower_pto_traced(
    func,
    *,
    target_name="pto",
    auto_schedule=True,
    capture_start=None,
    capture_finish=None,
    capture_finished=(),
):
    """Lower *func* with the real product pipeline and record its pass trace."""
    observer = _TraceObserver(
        capture_start=capture_start,
        capture_finish=capture_finish,
        capture_finished=capture_finished,
    )
    name = f"vmi-descriptor-trace-{next(_TRACE_IDS)}"
    target = normalize_pto_target("pto") if target_name == "pto" else normalize_ascend_target("ascend")
    with (
        compile_pass_instrumentation(name=name, tools=[_TraceTool(observer)]),
        tvm_tirx.transform.PassContext(
            config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: auto_schedule},
            instruments=create_pass_instruments(context=name),
        ),
    ):
        artifact = _lower(func, target=target)
    return artifact, observer


def _pto_source(func):
    """Generate PTODSL for *func* without compiling, through the real backend."""
    target = normalize_pto_target("pto")
    build = tvm_ffi.get_global_func("target.build.tilelang_pto_without_compile")
    mod = tirx.transform.BindTarget(target)(tvm_tirx.IRModule({"main": func}))
    return build(mod, target).inspect_source()


def _iter_calls(artifact, op_name):
    for func in artifact.device_mod.functions.values():
        found = []

        def visit(node, found=found):
            if isinstance(node, ir.Call) and getattr(node.op, "name", "") == op_name:
                found.append(node)

        tvm_ffi.structural_walk(func.body, visit, order="post")
        for node in found:
            yield func, node


def _resolve_binding(expr, func):
    """Resolve a local handle binding (``p = access_ptr(...)``) to its value."""
    if not isinstance(expr, ir.Var):
        return expr
    found = {}

    def visit(node):
        if isinstance(node, (tirx.Let, ir.Bind)) and node.var is not None and node.var.same_as(expr):
            found["value"] = node.value

    tvm_ffi.structural_walk(func.body, visit, order="post")
    return found.get("value", expr)


def _const(expr):
    simplified = sym.Analyzer().simplify(expr)
    assert isinstance(simplified, ir.IntImm), f"expected a constant, got {simplified!r}"
    return int(simplified.value)


def _single(artifact, op_name):
    pairs = list(_iter_calls(artifact, op_name))
    assert len(pairs) == 1, f"expected exactly one {op_name}, got {len(pairs)}"
    return pairs[0]


def _assert_descriptor_error(build, op, reason, *, explicit=False, descriptor=True):
    """Assert the descriptor pass rejects an unprovable footprint.

    ``descriptor=False`` covers diagnostics emitted directly by the pass before
    it selects a plan (dynamic/negative group and block strides); those do not
    carry the descriptor-context sentence or the buffer context.
    """
    with pytest.raises(RuntimeError) as excinfo:
        _lower_pto(build())
    message = str(excinfo.value)
    assert "LegalizePTOVMIMemoryAccess" in message, message
    if descriptor:
        prefix = (
            "cannot verify the explicit access_ptr descriptor"
            if explicit
            else "cannot construct a descriptor covering the complete physical access"
        )
        assert f"{op} {prefix}" in message, message
        assert "buffer '" in message and ": shape=[" in message, message
    assert f"{op} " in message, message
    assert reason in message, message
    return message


def _ptr_position(op_name):
    return 1 if op_name in ("tl.vmi.vstore", "tl.vmi.vscatter") else 0


def _decl_tensor_byte_offset(var, func):
    """Accumulate enclosing decl_tensor(ptr_byte_offset(...)) base byte offsets for *var*."""
    decls = {}

    def visit(node):
        if (
            isinstance(node, ir.Bind)
            and isinstance(node.value, ir.Call)
            and isinstance(node.value.op, ir.Op)
            and node.value.op.name == "tirx.decl_tensor"
        ):
            decls[node.var] = node.value.args[0]

    tvm_ffi.structural_walk(func.body, visit, order="post")
    total = ir.IntImm("int64", 0)
    cur = var
    visited = set()
    while isinstance(cur, ir.Var) and cur in decls and cur not in visited:
        visited.add(cur)
        ptr = decls[cur]
        while isinstance(ptr, ir.Call) and isinstance(ptr.op, ir.Op):
            if ptr.op.name == "tirx.ptr_byte_offset":
                total = total + prim.Cast("int64", ptr.args[1])
                ptr = ptr.args[0]
            elif ptr.op.name == "tirx.tensor_data_ptr":
                ptr = ptr.args[0]
                break
            else:
                break
        cur = ptr
    return total


def _ptr_base_var(ptr):
    if isinstance(ptr, ir.Call) and isinstance(ptr.op, ir.Op):
        if ptr.op.name == "tirx.address_of":
            return ptr.args[0].source
        if ptr.op.name == "tirx.ptr_byte_offset":
            return _ptr_base_var(ptr.args[0])
        if ptr.op.name == "tirx.tensor_data_ptr":
            return ptr.args[0]
    return ptr if isinstance(ptr, ir.Var) else None


def _bytes_to_elems(byte_off, dt):
    bits = dt.bits * dt.lanes
    if bits % 8 == 0:
        return prim.floordiv(byte_off, ir.IntImm(byte_off.ty.dtype, bits // 8))
    return byte_off * ir.IntImm(byte_off.ty.dtype, 8 // bits)


def _lowered_ptr_offset(ptr, func=None):
    """Extract the element offset from a lowered native pointer op."""
    assert isinstance(ptr, ir.Call) and isinstance(ptr.op, ir.Op), f"expected native pointer op, got {ptr!r}"
    dt = None
    if ptr.op.name == "tirx.address_of":
        base = ptr.args[0]
        assert isinstance(base, ir.TensorLoad) and len(base.indices) == 1, ptr
        elem_off = base.indices[0]
        dt = ir.PrimType(base.source.dtype).dtype
    elif ptr.op.name == "tirx.ptr_byte_offset":
        dt = ptr.ty.element_type.dtype
        elem_off = _bytes_to_elems(ptr.args[1], dt)
    elif ptr.op.name == "tirx.tensor_data_ptr":
        elem_off = ir.IntImm("int32", 0)
        dt = ir.PrimType(ptr.args[0].dtype).dtype
    else:
        raise AssertionError(f"expected tirx.address_of / tirx.ptr_byte_offset / tirx.tensor_data_ptr, got {ptr!r}")
    if func is not None and dt is not None:
        base_var = _ptr_base_var(ptr)
        if base_var is not None:
            base_bytes = _decl_tensor_byte_offset(base_var, func)
            elem_off = prim.Cast("int64", elem_off) + _bytes_to_elems(base_bytes, dt)
    return elem_off


def _pre_lower_ptr(artifact, op_name):
    """Return pre-LowerAccessPtr (tl.access_ptr, vmi_call) and verify final native lowering."""
    final_func, final_call = _single(artifact, op_name)
    ptr_pos = _ptr_position(op_name)
    final_ptr = _resolve_binding(final_call.args[ptr_pos], final_func)
    assert (
        isinstance(final_ptr, ir.Call)
        and isinstance(final_ptr.op, ir.Op)
        and final_ptr.op.name in ("tirx.address_of", "tirx.ptr_byte_offset", "tirx.tensor_data_ptr")
    ), f"{op_name} final address is not a native pointer op: {final_ptr!r}"

    pre_mod = getattr(artifact, "_pre_lower_access_ptr_mod", None)
    assert pre_mod is not None, "expected pre-LowerAccessPtr snapshot on artifact"

    class _PreArtifact:
        device_mod = pre_mod

    pre_func, pre_call = _single(_PreArtifact(), op_name)
    pre_ptr = _resolve_binding(pre_call.args[ptr_pos], pre_func)
    assert isinstance(pre_ptr, ir.Call) and isinstance(pre_ptr.op, ir.Op) and pre_ptr.op.name == "tl.access_ptr", (
        f"{op_name} pre-LowerAccessPtr address is not tl.access_ptr: {pre_ptr!r}"
    )
    return pre_ptr, pre_call


def _descriptor(artifact, op_name):
    """Return (descriptor_offset, extent, rw_mask, instruction_offset) and verify final lowering."""
    pre_mod = getattr(artifact, "_pre_lower_access_ptr_mod", None)
    assert pre_mod is not None, "expected pre-LowerAccessPtr snapshot on artifact"
    desc = _raw_descriptor_in_module(pre_mod, op_name)

    func, call = _single(artifact, op_name)
    ptr_pos = _ptr_position(op_name)
    ptr = _resolve_binding(call.args[ptr_pos], func)
    final_offset = _const(_lowered_ptr_offset(ptr, func))
    final_inst_offset = _const(call.args[ptr_pos + 1])
    assert final_offset == desc[0], (final_offset, desc)
    assert final_inst_offset == desc[3], (final_inst_offset, desc)
    return desc


def _vload_descriptor(func):
    return _descriptor(_lower_pto(func), "tl.vmi.vload")


def _vstore_descriptor(func):
    return _descriptor(_lower_pto(func), "tl.vmi.vstore")


@contextmanager
def _capture_rewrite_input():
    """Capture the module handed to RewriteFp4ToFp4x2, then delegate."""
    captured = {}
    original = ascend_transform.RewriteFp4ToFp4x2

    def factory():
        rewrite = original()

        def run(mod):
            captured["module"] = mod
            return rewrite(mod)

        return run

    ascend_transform.RewriteFp4ToFp4x2 = factory
    try:
        yield captured
    finally:
        ascend_transform.RewriteFp4ToFp4x2 = original


def _descriptor_in_module(mod, op_name):
    return _raw_descriptor_in_module(mod, op_name)


def _ptoas_vpto(pto_text: str) -> str:
    """Compile direct PTO IR through PTOAS and return the VPTO text."""
    if shutil.which("ptoas") is None:
        pytest.skip("ptoas is unavailable in the current environment")
    work = tempfile.mkdtemp(prefix="vmi-vpto-", dir=os.environ.get("TMPDIR") or None)
    pto_path = os.path.join(work, "case.pto")
    vpto_path = os.path.join(work, "case.vpto.mlir")
    with open(pto_path, "w", encoding="utf-8") as file:
        file.write(pto_text)
    result = subprocess.run(
        ["ptoas", "--pto-arch=a5", "--pto-backend=vpto", "--emit-vpto", pto_path, "-o", vpto_path],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, f"PTOAS rejected the probe:\n{result.stderr}"
    with open(vpto_path, encoding="utf-8") as file:
        return file.read()


# ---------------------------------------------------------------------------
# Ordinary non-zero BufferLoad start
# ---------------------------------------------------------------------------
def _load_store_kernel():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((320,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((512,), F32)
            T.copy(A, work[0:256])
            T.fill(work[256:320], T.float32(-5.0))
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                v = T.vmi.vload(work[64], size=64)
                T.vmi.vstore(v, work[192], mask)
            T.copy(work[0:320], C)

    return main


def _func_calls(func, op_name):
    """Calls of *op_name* in an unlowered frontend PrimFunc."""
    found = []

    def visit(node):
        if isinstance(node, ir.Call) and getattr(node.op, "name", "") == op_name:
            found.append(node)

    tvm_ffi.structural_walk(func.body, visit, order="post")
    return found


@pytest.mark.pto
def test_frontend_keeps_ordinary_raw_address():
    """The frontend keeps automatic addresses raw until the descriptor pass.

    ``vload``/``vstore`` address operands stay ``BufferLoad`` with their
    original scalar starts; an explicit binding keeps the original ``p`` Var.
    No automatic ``tl.access_ptr`` is constructed before lowering.
    """
    ordinary = _load_store_kernel()
    (load,) = _func_calls(ordinary, "tl.vmi.vload")
    assert isinstance(load.args[0], ir.TensorLoad), load.args[0]
    assert int(load.args[0].indices[0]) == 64
    assert _const(load.args[1]) == 0
    (store,) = _func_calls(ordinary, "tl.vmi.vstore")
    assert isinstance(store.args[1], ir.TensorLoad), store.args[1]
    assert int(store.args[1].indices[0]) == 192
    assert not _func_calls(ordinary, "tl.access_ptr")

    explicit = _explicit_pointer_kernel()
    (bound_load,) = _func_calls(explicit, "tl.vmi.vload")
    assert isinstance(bound_load.args[0], ir.Var), bound_load.args[0]
    assert _const(bound_load.args[1]) == 16
    (pointer,) = _func_calls(explicit, "tl.access_ptr")
    assert isinstance(pointer.args[0], ir.TensorLoad)
    assert _const(pointer.args[1]) == 128
    assert _const(pointer.args[2]) == 1


def _runtime_branch_kernel():
    """Tight (2,128) view with a dynamic start selected by a real branch."""

    @T.prim_func
    def main(A: T.Tensor((256,), F32), k: T.int32, C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            view = T.match_buffer(work.data, (2, 128), F32, scope="shared.dyn")
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                if k >= 0 and k <= 1:
                    value = T.vmi.vload(view[0, k * 64], size=64)
                    T.vmi.vstore(value, view[1, 0], mask)
            T.copy(work, C)

    return main


@pytest.mark.pto
def test_runtime_branch_compiles_through_pipeline():
    """A runtime branch preserves the dynamic descriptor through the pipeline."""
    artifact = _lower_pto(_runtime_branch_kernel())
    ptr, call = _pre_lower_ptr(artifact, "tl.vmi.vload")
    assert _const(ptr.args[1]) == 64
    assert _const(ptr.args[2]) == 1
    assert _const(call.args[1]) == 0


@pytest.mark.pto
def test_load_descriptor_originates_at_actual_load():
    """vload(work[64], size=64) declares [64,128) and instruction offset 0."""
    artifact = _lower_pto(_load_store_kernel())
    assert _descriptor(artifact, "tl.vmi.vload") == (64, 64, 1, 0)

    source = artifact.kernel_source
    vload_line = next(ln.strip() for ln in source.splitlines() if "vmi.vload" in ln)
    assert "addptr" in vload_line and ", 64)" in vload_line, vload_line
    assert ", 0, size=64)" in vload_line, vload_line


@pytest.mark.pto
def test_store_descriptor_originates_at_actual_destination():
    """vstore(..., work[192]) declares may-write [192,256) with offset 0."""
    artifact = _lower_pto(_load_store_kernel())
    assert _descriptor(artifact, "tl.vmi.vstore") == (192, 64, 2, 0)

    source = artifact.kernel_source
    vstore_line = next(ln.strip() for ln in source.splitlines() if "vmi.vstore" in ln)
    assert "addptr" in vstore_line and ", 192)" in vstore_line, vstore_line
    assert "), 0, mask)" in vstore_line, vstore_line


# ---------------------------------------------------------------------------
# Buffer / BufferRegion / elem_offset
# ---------------------------------------------------------------------------
def _buffer_region_kernel():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                v = T.vmi.vload(work[0:64], size=64)
                T.vmi.vstore(v, work[128], mask)
            T.copy(work, C)

    return main


def _elem_offset_kernel():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            T.copy(A, work)
            with T.SimdVF():
                view = T.match_buffer(work.data, (128,), F32, elem_offset=16, scope="shared.dyn")
                mask = T.vmi.create_mask(64, size=64)
                v = T.vmi.vload(view[32], size=64)
                T.vmi.vstore(v, view[32], mask)
            T.copy(work, C)

    return main


@pytest.mark.pto
def test_buffer_region_source_declares_from_region_minimum():
    assert _vload_descriptor(_buffer_region_kernel()) == (0, 64, 1, 0)


@pytest.mark.pto
def test_ramp_source_uses_the_public_buffer_region_base():
    """An automatic BufferLoad with a Ramp index consumes ``Ramp.base``.

    This is the public ``get_buffer_region_from_load``/``T.access_ptr``
    convention.  The Ramp lanes and stride describe the vector value, not the
    VMI physical envelope, so they never participate in the descriptor.
    """

    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            T.copy(A, work)
            with T.SimdVF():
                v = T.vmi.vload(work[prim.Ramp(32, 1, 64)], size=64)
                T.vmi.vstore(v, work[128])
            T.copy(work, C)

    artifact = _lower_pto(main)
    assert _descriptor(artifact, "tl.vmi.vload") == (32, 64, 1, 0)
    vload_line = next(line.strip() for line in artifact.kernel_source.splitlines() if "vmi.vload" in line)
    assert "addptr" in vload_line and ", 32)" in vload_line, vload_line


@pytest.mark.pto
def test_elem_offset_counted_exactly_once():
    """A view with elem_offset=16 loaded at index 32 starts at element 48."""
    artifact = _lower_pto(_elem_offset_kernel())
    assert _descriptor(artifact, "tl.vmi.vload") == (48, 64, 1, 0)
    assert _descriptor(artifact, "tl.vmi.vstore") == (48, 64, 2, 0)


# ---------------------------------------------------------------------------
# Physical-vector rounding of ordinary loads
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("dtype", "size", "expected"),
    [
        ("int8", 300, 512),  # b8 VL = 256
        (F16, 200, 256),  # b16 VL = 128
        (F32, 80, 128),  # b32 VL = 64 (structural: PTODSL cannot build 80)
    ],
    ids=["b8", "b16", "b32-size80"],
)
@pytest.mark.pto
def test_ordinary_load_covers_full_physical_vectors(dtype, size, expected):
    @T.prim_func
    def main(A: T.Tensor((1024,), dtype), C: T.Tensor((1024,), dtype)):
        with T.Kernel(1):
            work = T.alloc_shared((1024,), dtype)
            T.copy(A, work)
            with T.SimdVF():
                v = T.vmi.vload(work[64], size=size)
                T.vmi.vstore(v, work[512])
            T.copy(work, C)

    assert _vload_descriptor(main) == (64, expected, 1, 0)
    assert _vstore_descriptor(main) == (512, size, 2, 0)


# ---------------------------------------------------------------------------
# Small version slots: real cross-slot declarations stay rejected
# ---------------------------------------------------------------------------
def _versioned_cross_slot_kernel():
    @T.prim_func
    def main(A: T.Tensor((4,), F32), C: T.Tensor((128,), F32)):
        with T.Kernel(1):
            rstd = T.alloc_shared((2,), F32)
            out = T.alloc_shared((64,), F32)
            T.annotate_buffer_versions({rstd: 2})
            for w in T.serial(2):
                T.copy(A[w * 2 : w * 2 + 2], rstd)
                with T.SimdVF():
                    ptr = T.access_ptr(rstd[0], "r", extent=3)
                    scalar = T.vmi.vload(ptr, size=1)
                    value = T.vmi.vbrc(scalar, size=64, group=1)
                    mask = T.vmi.create_mask(64, size=64)
                    T.vmi.vstore(value, out[0], mask)
                T.copy(out, C[w * 64 : w * 64 + 64])

    return main


@pytest.mark.pto
def test_versioned_explicit_cross_slot_descriptor_is_still_rejected():
    with pytest.raises(RuntimeError, match="crosses a 32-byte-aligned version slot"):
        _lower_pto(_versioned_cross_slot_kernel())


# ---------------------------------------------------------------------------
# Logical size 80 / masks never shrink the footprint
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_size80_load_declares_two_full_physical_reads():
    """b32 size 80 loads two 64-lane physical reads, so the extent is 128."""

    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            T.copy(A, work)
            with T.SimdVF():
                v = T.vmi.vload(work[64], size=80)
                T.vmi.vstore(v, work[128])
            T.copy(work, C)

    assert _vload_descriptor(main) == (64, 128, 1, 0)
    assert _vstore_descriptor(main) == (128, 80, 2, 0)


@pytest.mark.pto
def test_size80_backend_lowering_covers_second_physical_chunk():
    """Direct PTOAS compile of the size-80 PTO form the descriptor describes.

    The PTODSL VMI API cannot construct an 80-lane VMI vreg
    (``_check_vmi_lane_count``), so this verifies the backend lowering itself:
    two full vlds at offsets 64 and 128.
    """
    pto_text = """module {
  func.func @group1_n80_s80() attributes {pto.kernel} {
    %start = arith.constant 64 : index
    %stride = arith.constant 80 : index
    %base = arith.constant 0 : i64
    %dest = arith.constant 4096 : i64
    %src = pto.castptr %base : i64 -> !pto.ptr<f32, ub>
    %dst = pto.castptr %dest : i64 -> !pto.ptr<f32, ub>
    pto.vecscope {
      %v = "pto.vmi.vload"(%src, %start, %stride)
          <{group = 1 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 0>}>
          : (!pto.ptr<f32, ub>, index, index) -> !pto.vmi.vreg<80xf32>
      "pto.vmi.vstore"(%v, %dst, %start, %stride)
          <{group = 1 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0>}>
          : (!pto.vmi.vreg<80xf32>, !pto.ptr<f32, ub>, index, index) -> ()
    }
    return
  }
}
"""
    vpto = _ptoas_vpto(pto_text)
    assert "pto.vlds %0[%c64]" in vpto, vpto
    assert "pto.vlds %0[%c128]" in vpto, vpto


@pytest.mark.pto
def test_store_mask_activity_does_not_shrink_may_write():
    """A partial or all-false mask keeps the full 64-lane may-write span."""

    def kernel(mask_active):
        @T.prim_func
        def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
            with T.Kernel(1):
                work = T.alloc_shared((256,), F32)
                T.copy(A, work)
                with T.SimdVF():
                    mask = T.vmi.create_mask(mask_active, size=64)
                    v = T.vmi.vload(work[0], size=64)
                    T.vmi.vstore(v, work[128], mask)
                T.copy(work, C)

        return main

    for active in (0, 10, 64):
        assert _vstore_descriptor(kernel(active)) == (128, 64, 2, 0), active


# ---------------------------------------------------------------------------
# Group envelopes, negative and dynamic stride
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_group_ordinary_envelope_covers_all_groups():
    """A=64, N=128, G=2, S=128 => [64,256)."""

    @T.prim_func
    def main(A: T.Tensor((512,), F32), C: T.Tensor((512,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((512,), F32)
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                v = T.vmi.vload(work[64], size=128, group=2, stride=128)
                T.vmi.vstore(v, work[256], mask)
            T.copy(work, C)

    assert _vload_descriptor(main) == (64, 192, 1, 0)


@pytest.mark.pto
def test_group_slot_uses_one_element_per_group():
    @T.prim_func
    def slot(A: T.Tensor((768,), F32), C: T.Tensor((768,), F32)):
        with T.Kernel(1):
            # G=8/S=64: source touches index 512; the destination starting at
            # 256 touches 256 + 7*64 = 704.  Both need legal, initialized
            # storage, so allocate/initialize 768 elements.
            work = T.alloc_shared((768,), F32)
            T.copy(A, work)
            with T.SimdVF():
                v = T.vmi.vload(work[64], size=8, group=8, stride=64)
                T.vmi.vstore(v, work[256], group=8, stride=64)
            T.copy(work, C)

    assert _vload_descriptor(slot) == (64, 449, 1, 0)
    assert _vstore_descriptor(slot) == (256, 449, 2, 0)


@pytest.mark.pto
def test_group_static_negative_stride_relocates_lowest_address():
    """A=192, N=128, G=2, S=-128 => envelope [64,256) and instruction offset 128."""

    @T.prim_func
    def main(A: T.Tensor((512,), F32), C: T.Tensor((512,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((512,), F32)
            T.copy(A, work)
            with T.SimdVF():
                v = T.vmi.vload(work[192], size=128, group=2, stride=-128)
                T.vmi.vstore(v, work[192], group=2, stride=-128)
            T.copy(work, C)

    artifact = _lower_pto(main)
    assert _descriptor(artifact, "tl.vmi.vload") == (64, 192, 1, 128)
    assert _descriptor(artifact, "tl.vmi.vstore") == (64, 192, 2, 128)


@pytest.mark.parametrize("is_load", [True, False], ids=["load", "store"])
@pytest.mark.pto
def test_group_dynamic_stride_has_no_proven_bounds(is_load):
    """A runtime group stride has no finite envelope, even on a tight buffer."""

    def build():
        @T.prim_func
        def main(A: T.Tensor((512,), F32), C: T.Tensor((512,), F32), stride: T.int32):
            with T.Kernel(1):
                work = T.alloc_shared((512,), F32)
                T.copy(A, work)
                with T.SimdVF():
                    if is_load:
                        mask = T.vmi.create_mask(128, size=128)
                        v = T.vmi.vload(work[192], size=128, group=2, stride=stride)
                        T.vmi.vstore(v, work[0], mask)
                    else:
                        v = T.vmi.vload(work[0], size=128)
                        T.vmi.vstore(v, work[192], group=2, stride=stride)
                T.copy(work, C)

        return main

    op = "T.vmi.vload" if is_load else "T.vmi.vstore"
    _assert_descriptor_error(build, op, "group stride has no proven bounds", descriptor=False)


@pytest.mark.pto
def test_group_negative_stride_below_view_origin_is_rejected():
    """The envelope is finite, but no view descriptor expresses its low start."""

    def build():
        @T.prim_func
        def main(A: T.Tensor((512,), F32), C: T.Tensor((512,), F32)):
            with T.Kernel(1):
                work = T.alloc_shared((512,), F32)
                T.copy(A, work)
                with T.SimdVF():
                    view = T.match_buffer(work.data, (2, 64), F32, strides=(128, 1), elem_offset=128, scope="shared.dyn")
                    v = T.vmi.vload(view[0, 0], size=128, group=2, stride=-128)
                    T.vmi.vstore(v, work[0])
                T.copy(work, C)

        return main

    _assert_descriptor_error(build, "T.vmi.vload", "finite access envelope starts below the buffer view origin")


@pytest.mark.pto
def test_group_negative_stride_shifted_index_below_zero_is_rejected():
    """Relocating a 1-D descriptor must not produce a negative buffer index."""

    def build():
        @T.prim_func
        def main(A: T.Tensor((512,), F32), C: T.Tensor((512,), F32)):
            with T.Kernel(1):
                work = T.alloc_shared((512,), F32)
                T.copy(A, work)
                with T.SimdVF():
                    v = T.vmi.vload(work[64], size=128, group=2, stride=-128)
                    T.vmi.vstore(v, work[0])
                T.copy(work, C)

        return main

    _assert_descriptor_error(build, "T.vmi.vload", "finite access envelope starts below the buffer view origin")


@pytest.mark.pto
def test_group_negative_stride_dense_root_form_keeps_finite_descriptor():
    """The equivalent root[128] form stays supported with address-preserving offset."""

    @T.prim_func
    def main(A: T.Tensor((512,), F32), C: T.Tensor((512,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((512,), F32)
            T.copy(A, work)
            with T.SimdVF():
                v = T.vmi.vload(work[128], size=128, group=2, stride=-128)
                T.vmi.vstore(v, work[128], group=2, stride=-128)
            T.copy(work, C)

    artifact = _lower_pto(main)
    assert _descriptor(artifact, "tl.vmi.vload") == (0, 192, 1, 128)
    assert _descriptor(artifact, "tl.vmi.vstore") == (0, 192, 2, 128)


@pytest.mark.pto
def test_group_negative_stride_nd_uses_padded_origin_plan():
    """A dense 2-D buffer meets the padded-origin layout condition."""

    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((4, 64), F32)
            T.copy(A, work)
            with T.SimdVF():
                v = T.vmi.vload(work[3, 0], size=128, group=2, stride=-64)
                T.vmi.vstore(v, work[3, 0], group=2, stride=-64)
            T.copy(work, C)

    artifact = _lower_pto(main)
    assert _descriptor(artifact, "tl.vmi.vload") == (0, 256, 1, 192)


@pytest.mark.parametrize("is_load", [True, False], ids=["load", "store"])
@pytest.mark.pto
def test_group_negative_stride_negative_coordinate_uses_legalized_address(is_load):
    """work[2,-32] is normalized to work[2,32] (linear 160) before the pass.

    The descriptor relocates to the tight buffer origin with instruction offset
    160, so the group-1 address (96) still matches the normalized coordinate.
    """

    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((4, 64), F32)
            T.copy(A, work)
            with T.SimdVF():
                if is_load:
                    mask = T.vmi.create_mask(128, size=128)
                    v = T.vmi.vload(work[2, -32], size=128, group=2, stride=-64)
                    T.vmi.vstore(v, work[0, 0], mask)
                else:
                    v = T.vmi.vload(work[0, 0], size=128)
                    T.vmi.vstore(v, work[2, -32], group=2, stride=-64)
            T.copy(work, C)

    artifact = _lower_pto(main)
    if is_load:
        assert _descriptor(artifact, "tl.vmi.vload") == (0, 256, 1, 160)
    else:
        assert _descriptor(artifact, "tl.vmi.vstore") == (0, 256, 2, 160)


# ---------------------------------------------------------------------------
# Padded static negative group stride
# ---------------------------------------------------------------------------
def _padded_view_kernel(row=1, col=0):
    view_data = {}

    @T.prim_func
    def main(A: T.Tensor((512,), F32), C: T.Tensor((512,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((512,), F32)
            T.copy(A, work)
            view = T.StridedTensor((2, 128), (256, 1), F32, data=work.data, scope="shared.dyn")
            view_data["work"] = work
            view_data["view"] = view
            with T.SimdVF():
                v = T.vmi.vload(view[row, col], size=128, group=2, stride=-256)
                T.vmi.vstore(v, view[row, col], group=2, stride=-256)
            T.copy(work, C)

    return main, view_data["work"]


def _ptr_tensor_var(ptr):
    """Extract the immediate TensorVar from a lowered native pointer."""
    assert isinstance(ptr, ir.Call) and isinstance(ptr.op, ir.Op), ptr
    if ptr.op.name == "tirx.address_of":
        assert isinstance(ptr.args[0], ir.TensorLoad), ptr
        return ptr.args[0].source
    if ptr.op.name == "tirx.tensor_data_ptr":
        return ptr.args[0]
    if ptr.op.name in ("tirx.ptr_byte_offset", "tirx.handle_add_byte_offset", "tirx.reinterpret"):
        return _ptr_tensor_var(ptr.args[0])
    raise AssertionError(f"expected native pointer op, got {ptr!r}")


def _ptr_storage_root(ptr, func):
    """Resolve a lowered native pointer back to its root TensorVar."""
    tv = _ptr_tensor_var(ptr)
    binds = []

    def visit(node):
        if isinstance(node, ir.Bind):
            binds.append((node.var, node.value))

    tvm_ffi.structural_walk(func.body, visit, order="post")
    cur = tv
    for _ in range(len(binds) + 1):
        match = next((val for var, val in binds if var.same_as(cur)), None)
        if (
            isinstance(match, ir.Call)
            and getattr(match.op, "name", "") == "tirx.decl_tensor"
            and match.args
            and isinstance(match.args[0], ir.Call)
            and match.args[0].op.name == "tirx.tensor_data_ptr"
        ):
            cur = match.args[0].args[0]
        else:
            break
    return cur


@pytest.mark.pto
def test_padded_group_negative_stride_uses_buffer_origin():
    """view[1,0] with group stride -256 reads [0,320): the buffer origin covers it."""
    main, work = _padded_view_kernel(1, 0)
    artifact = _lower_pto(main)
    load_func, load_call = _single(artifact, "tl.vmi.vload")
    store_func, store_call = _single(artifact, "tl.vmi.vstore")
    load_ptr = _resolve_binding(load_call.args[0], load_func)
    store_ptr = _resolve_binding(store_call.args[1], store_func)

    assert _descriptor(artifact, "tl.vmi.vload") == (0, 320, 1, 256)
    assert _descriptor(artifact, "tl.vmi.vstore") == (0, 320, 2, 256)
    # The descriptor keeps the original view storage and instruction offsets
    # carry the source offset once: the first accessed element stays at 256.
    assert _ptr_storage_root(load_ptr, load_func).same_as(work)
    assert _ptr_storage_root(store_ptr, store_func).same_as(work)
    load_tv = _ptr_tensor_var(load_ptr)
    store_tv = _ptr_tensor_var(store_ptr)
    assert load_tv.same_as(store_tv) and load_tv.name == "view"
    assert _const(_lowered_ptr_offset(load_ptr)) + _const(load_call.args[1]) == 256
    assert _const(_lowered_ptr_offset(store_ptr)) + _const(store_call.args[2]) == 256


@pytest.mark.pto
def test_padded_group_negative_stride_counts_elem_offset_once():
    """The descriptor origin carries elem_offset; the relative offset excludes it."""
    view_data = {}

    @T.prim_func
    def main(A: T.Tensor((512,), F32), C: T.Tensor((512,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((512,), F32)
            T.copy(A, work)
            view = T.match_buffer(work.data, (2, 128), F32, strides=(256, 1), elem_offset=16, scope="shared.dyn")
            view_data["work"] = work
            with T.SimdVF():
                v = T.vmi.vload(view[1, 0], size=128, group=2, stride=-256)
                T.vmi.vstore(v, view[1, 0], group=2, stride=-256)
            T.copy(work, C)

    artifact = _lower_pto(main)
    func, call = _single(artifact, "tl.vmi.vload")
    ptr = _resolve_binding(call.args[0], func)
    assert _descriptor(artifact, "tl.vmi.vload") == (16, 320, 1, 256)
    assert _descriptor(artifact, "tl.vmi.vstore") == (16, 320, 2, 256)
    assert _ptr_storage_root(ptr, func).same_as(view_data["work"])
    assert _ptr_tensor_var(ptr).name == "view"
    # elem_offset (16) + relative (256) still starts at element 272.
    assert _const(_lowered_ptr_offset(ptr)) + _const(call.args[1]) == 272


def _sync_events(ir_mod):
    """Ordered copy/sync/load events in evaluation order (one IR pass)."""
    from testing.ascend._ir import calls as ir_calls
    from testing.ascend._ir import statements as ir_statements

    events = []
    for stmt, _ in ir_statements(ir_mod):
        if not isinstance(stmt, (ir.Evaluate, ir.Bind)):
            continue
        for call in ir_calls(stmt, "tl.tileop.ascend_copy"):
            destination = call.args[1].args[0]
            events.append(("copy", tuple(int(index) for index in destination.indices)))
        for call in ir_calls(stmt, "tl.ascend_set_flag"):
            events.append(("set", str(getattr(call.args[0], "value", call.args[0]))))
        for call in ir_calls(stmt, "tl.ascend_wait_flag"):
            events.append(("wait", str(getattr(call.args[0], "value", call.args[0]))))
        if ir_calls(stmt, "tl.vmi.vload"):
            events.append(("vload", None))
    return events


@pytest.mark.pto
def test_padded_low_group_dma_synchronizes_before_vmi_load():
    """Only the low group is initialized, so no other DMA can mask a missing pair."""

    @T.prim_func
    def main(A: T.Tensor((64,), F32), C: T.Tensor((128,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((512,), F32)
            out = T.alloc_shared((128,), F32)
            view = T.StridedTensor((2, 128), (256, 1), F32, data=work.data, scope="shared.dyn")
            T.copy(A, view[0, 0:64])
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                value = T.vmi.vload(view[1, 0], size=128, group=2, stride=-256)
                T.vmi.vstore(value, out[0], mask)
            T.copy(out, C)

    _, observer = _lower_pto_traced(main, capture_finish="tl.InsertSync")
    events = _sync_events(observer.finished_module)
    dma = [index for index, event in enumerate(events) if event == ("copy", (0, 0))]
    assert len(dma) == 1, events
    loads = [index for index, event in enumerate(events) if event[0] == "vload"]
    assert len(loads) == 1, events
    sets = [index for index, event in enumerate(events) if event == ("set", "MTE2_V")]
    waits = [index for index, event in enumerate(events) if event == ("wait", "MTE2_V")]
    assert sets and waits, f"missing MTE2->V pair for the low-group DMA: {events}"
    set_index = next(index for index in sets if index > dma[0])
    wait_index = next(index for index in waits if index > set_index)
    assert dma[0] < set_index < wait_index < loads[0], events


def _raw_descriptor_in_module(mod, op_name):
    """Read a pre-LowerAccessPtr descriptor from a captured pipeline module."""

    class _Artifact:
        device_mod = mod

    func, call = _single(_Artifact(), op_name)
    ptr_pos = _ptr_position(op_name)
    ptr = _resolve_binding(call.args[ptr_pos], func)
    assert isinstance(ptr, ir.Call) and ptr.op.name == "tl.access_ptr"
    base = ptr.args[0]
    if isinstance(base, ir.TensorLoad):
        buf = base.source
        if buf.ty.layout is not None:
            offsets = [buf.ty.layout.apply(*list(base.indices)).get("m", ir.IntImm("int32", 0))]
        else:
            strides = construct_strides(list(buf.shape))
            offset = ir.IntImm("int32", 0)
            for idx, stride in zip(base.indices, strides):
                offset = offset + idx * stride
            offsets = [offset]
        assert len(offsets) == 1
        base_bytes = _decl_tensor_byte_offset(buf, func)
        desc_offset = _const(prim.Cast("int64", offsets[0]) + _bytes_to_elems(base_bytes, ir.PrimType(buf.dtype).dtype))
    else:
        desc_offset = _const(_lowered_ptr_offset(base, func))
    return (
        desc_offset,
        _const(ptr.args[1]),
        _const(ptr.args[2]),
        _const(call.args[ptr_pos + 1]),
    )


def _vmi_sync_trace(ir_mod, pipe):
    from testing.ascend._ir import nodes

    trace = []
    events = []
    for call in nodes(ir_mod, ir.Call):
        if call.op.name == "tl.tileop.ascend_copy":
            trace.append("copy")
        elif call.op.name == "tl.vmi.vload":
            trace.append("vload")
        elif call.op.name == "tl.vmi.vstore":
            trace.append("vstore")
        elif call.op.name in ("tl.ascend_set_flag", "tl.ascend_wait_flag"):
            if str(getattr(call.args[0], "value", call.args[0])) != pipe:
                continue
            trace.append("set" if call.op.name == "tl.ascend_set_flag" else "wait")
            events.append(call)
    return trace, events


def _pointer_region_pipeline_kernel(layout, is_load):
    transposed = layout == "transposed"

    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((2, 128), F32)
            view = None
            if transposed:
                view = T.StridedTensor((128, 2), (1, 128), F32, data=work.data, scope="shared.dyn")
            if is_load:
                out = T.alloc_shared((128,), F32)
                if transposed:
                    T.copy(A[:64], view[:64, 1])
                else:
                    T.copy(A[:64], work[1, :64])
                with T.SimdVF():
                    mask = T.vmi.create_mask(128, size=128)
                    if transposed:
                        value = T.vmi.vload(view[64, 0], size=128)
                    else:
                        value = T.vmi.vload(work[0, 64], size=128)
                    T.vmi.vstore(value, out[0], mask)
                T.copy(out, C[:128])
            else:
                T.copy(A, work)
                with T.SimdVF():
                    mask = T.vmi.create_mask(128, size=128)
                    value = T.vmi.vload(work[0, 0], size=128)
                    if transposed:
                        T.vmi.vstore(value, view[64, 0], mask)
                    else:
                        T.vmi.vstore(value, work[0, 64], mask)
                T.copy(work[1, :64], C[128:192])

    return main


@pytest.mark.parametrize("auto_schedule", [True, False], ids=["schedule-and-sync", "without-schedule"])
@pytest.mark.parametrize("layout", ["cross_row", "transposed"])
@pytest.mark.parametrize("is_load", [True, False], ids=["load", "store"])
@pytest.mark.pto
def test_vmi_pointer_region_real_pto_pipeline(layout, is_load, auto_schedule):
    """Exercise descriptors and dependencies through the real PTO pipeline."""
    func = _pointer_region_pipeline_kernel(layout, is_load)
    passes = ("tl.LegalizePTOVMIMemoryAccess", "tl.AutoSchedule", "tl.InsertSync")
    artifact, observer = _lower_pto_traced(
        func,
        auto_schedule=auto_schedule,
        capture_finished=passes,
    )
    legalized = observer.finished_modules.get("tl.LegalizePTOVMIMemoryAccess")
    assert legalized is not None, observer.names
    op_name = "tl.vmi.vload" if is_load else "tl.vmi.vstore"
    assert _raw_descriptor_in_module(legalized, op_name) == (64, 128, 1 if is_load else 2, 0)
    assert "pto.vmi.vload(" in artifact.kernel_source

    if not auto_schedule:
        assert "tl.AutoSchedule" not in observer.names
        assert "tl.InsertSync" not in observer.names
        kernel = _compile_pto(
            func,
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
        )
        assert "pto.vmi.vload(" in kernel.get_kernel_source()
        return

    positions = [observer.names.index(name) for name in passes]
    assert positions == sorted(positions), observer.names
    scheduled = observer.finished_modules.get("tl.AutoSchedule")
    synchronized = observer.finished_modules.get("tl.InsertSync")
    assert scheduled is not None and synchronized is not None
    pipe = "MTE2_V" if is_load else "V_MTE3"
    trace, events = _vmi_sync_trace(synchronized, pipe)
    expected = ["copy", "set", "wait", "vload", "vstore", "copy"] if is_load else ["copy", "vload", "vstore", "set", "wait", "copy"]
    assert trace == expected, trace
    assert len(events) == 2
    ir.assert_structural_equal(events[0].args[1], events[1].args[1])


# ---------------------------------------------------------------------------
# Pipeline placement and the codegen guard for the descriptor pass
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_descriptor_pipeline_order():
    """The descriptor runs once after InjectAssumes and before VerifyBufferInit.

    AutoSchedule only controls the later scheduling passes; it never gates or
    duplicates descriptor legalization.
    """
    expected = [
        "tl.LegalizeNegativeIndex",
        "tl.InjectAssumes",
        "tl.NormalizePTOAllocMarkers",
        "tl.LegalizePTOVMIMemoryAccess",
        "tl.VerifyBufferInit",
    ]
    for auto_schedule in (True, False):
        artifact, observer = _lower_pto_traced(
            _load_store_kernel(),
            auto_schedule=auto_schedule,
            capture_start="tl.VerifyBufferInit" if auto_schedule else None,
        )
        names = observer.names
        assert names.count("tl.LegalizePTOVMIMemoryAccess") == 1, (auto_schedule, names)
        positions = [names.index(name) for name in expected]
        assert positions == sorted(positions), (auto_schedule, positions)
        if auto_schedule:
            assert "tl.MaterializeScheduleUnits" in names, names
            assert names.index("tl.VerifyBufferInit") < names.index("tl.MaterializeScheduleUnits")
        else:
            assert "tl.MaterializeScheduleUnits" not in names, names
            assert "tl.InsertSync" not in names, names
        assert "pto.vmi.vload(" in artifact.kernel_source
        if auto_schedule:
            module = observer.started_module
            assert module is not None
            func = next(iter(module.functions.values()))
            loads = []

            def collect_vload(node, loads=loads):
                if isinstance(node, ir.Call) and getattr(node.op, "name", "") == "tl.vmi.vload":
                    loads.append(node)

            tvm_ffi.structural_walk(
                func.body,
                collect_vload,
                order="post",
            )
            assert len(loads) == 1, loads
            address = loads[0].args[0]
            assert isinstance(address, ir.Call) and address.op.name == "tl.access_ptr", address
            assert _const(address.args[1]) == 64
            assert _const(address.args[2]) == 1


@pytest.mark.pto
def test_descriptor_pass_is_pto_only():
    """Plain AscendC lowering must not run the PTO descriptor or marker passes."""

    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            T.copy(A, work)
            T.copy(work, C)

    artifact, observer = _lower_pto_traced(main, target_name="ascend")
    assert "tl.LegalizePTOVMIMemoryAccess" not in observer.names
    assert "tl.NormalizePTOAllocMarkers" not in observer.names
    assert "tl.VerifyBufferInit" in observer.names
    assert artifact.kernel_source


@pytest.mark.pto
def test_vmi_store_does_not_fake_a_read(capfd):
    """A write-only VMI store is not reported as a read by VerifyBufferInit."""
    artifact = _lower_pto(_store_only_kernel())
    stderr = capfd.readouterr().err
    assert "Buffer read before initialization" not in stderr, stderr
    # The merged UB layout places the source first; only the rw mask matters here.
    assert _descriptor(artifact, "tl.vmi.vstore") == (_merged_target_offset(F32, F32, count=64), 64, 2, 0)


@pytest.mark.pto
def test_one_lane_vmi_value_remains_vmi_data():
    """A size=1 VMI value keeps its scalar TIR dtype but is still VMI data.

    Lane count is not a provenance check: the pass must admit the value the
    frontend produced instead of rejecting it as a non-vector scalar.
    """
    artifact = _lower_pto(_lane_one_store_kernel())
    load = _descriptor(artifact, "tl.vmi.vload")
    store = _descriptor(artifact, "tl.vmi.vstore")
    assert load[1:] == (1, 1, 0), load
    assert store[1:] == (1, 2, 0), store
    func, call = _single(artifact, "tl.vmi.vstore")
    value = _resolve_binding(call.args[0], func)
    assert isinstance(value, ir.Call) and value.op.name == "tl.vmi.vload", value


@pytest.mark.pto
def test_formal_vmi_read_does_not_hide_a_later_scalar_read(capfd):
    """A read-only VMI descriptor is not a writer for VerifyBufferInit.

    The raw-address form made ``ForEachOpaqueWrite`` treat the direct
    ``BufferLoad`` argument as a possible writer, which hid the existing
    uninitialized-read warning for the later scalar read.  With the descriptor
    in place, the later scalar read of ``work`` is diagnosed.  This does not
    claim detection of VMI-only uninitialized loads: the unchanged verifier
    skips read descriptors on opaque calls.
    """
    _lower_pto(_uninitialized_vmi_read_kernel())
    stderr = capfd.readouterr().err
    assert "Buffer read before initialization" in stderr, stderr
    assert "`work`" in stderr, stderr


def _store_only_kernel():
    @T.prim_func
    def main(A: T.Tensor((64,), F32), C: T.Tensor((64,), F32)):
        with T.Kernel(1):
            source = T.alloc_shared((64,), F32)
            dest = T.alloc_shared((64,), F32)
            T.copy(A, source)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                v = T.vmi.vload(source[0], size=64)
                T.vmi.vstore(v, dest[0], mask)
            T.copy(source, C)

    return main


def _lane_one_store_kernel():
    @T.prim_func
    def main(A: T.Tensor((64,), F32), C: T.Tensor((64,), F32)):
        with T.Kernel(1):
            source = T.alloc_shared((64,), F32)
            dest = T.alloc_shared((64,), F32)
            T.copy(A, source)
            with T.SimdVF():
                value = T.vmi.vload(source[0], size=1, group=1, stride=1)
                T.vmi.vstore(value, dest[0], group=1, stride=1)
            T.copy(dest, C)

    return main


def _uninitialized_vmi_read_kernel():
    @T.prim_func
    def main(C: T.Tensor((64,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((64,), F32)  # never written
            out = T.alloc_shared((64,), F32)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                v = T.vmi.vload(work[0], size=64)
                scalar = work[0]  # ordinary scalar read of the same buffer
                T.vmi.vstore(T.vmi.vadd(v, T.vmi.vbrc(scalar, size=64), mask), out[0], mask)
            T.copy(out, C)

    return main


_CODEGEN_SOURCE = "vmi_unlowered_address_case.py"


def _raw_vload_address_func():
    work = tirx.Var("work", tirx.TensorType((256,), F32, scope="shared.dyn"))
    raw = ir.TensorLoad(work, [ir.IntImm("int32", 64)])
    loc = ir.SourceLoc(ir.SourceName(_CODEGEN_SOURCE), 12, 7, 12, 24)
    call = ir.Call(
        ir.Op.get("tl.vmi.vload"),
        [raw, ir.IntImm("int32", 0)],
        attrs={"size": 64},
        loc=loc,
        ty="float32x64",
    )
    return tirx.Function([], ir.Evaluate(call), None, ir.DictAttrs({"global_symbol": "main"}))


def _raw_vstore_address_func():
    work = tirx.Var("work", tirx.TensorType((256,), F32, scope="shared.dyn"))
    out = tirx.Var("out", tirx.TensorType((256,), F32, scope="shared.dyn"))
    value = ir.Call(
        ir.Op.get("tl.vmi.vload"),
        [
            tirx.address_of(ir.TensorLoad(work, [ir.IntImm("int32", 0)])),
            ir.IntImm("int32", 0),
        ],
        attrs={"size": 64},
        ty="float32x64",
    )
    raw = ir.TensorLoad(out, [ir.IntImm("int32", 128)])
    loc = ir.SourceLoc(ir.SourceName(_CODEGEN_SOURCE), 20, 9, 20, 30)
    store = ir.Call(
        ir.Op.get("tl.vmi.vstore"),
        [value, raw, ir.IntImm("int32", 0)],
        attrs={"size": 64},
        loc=loc,
        ty="void",
    )
    body = ir.SeqStmt(
        [
            ir.Bind(work, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[work.ty], ty=work.ty)),
            ir.Bind(out, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[out.ty], ty=out.ty)),
            ir.Evaluate(store),
        ]
    )
    return tirx.Function([], body, None, ir.DictAttrs({"global_symbol": "main"}))


def _inner_index_address_func():
    data = tirx.Var("data", tirx.TensorType((256,), F32, scope="shared.dyn"))
    index = tirx.Var("index", tirx.TensorType((2,), "int32", scope="shared.dyn"))
    offset = ir.TensorLoad(index, [ir.IntImm("int32", 0)])
    pointer = tirx.address_of(ir.TensorLoad(data, [offset]))
    value = ir.Call(
        ir.Op.get("tl.vmi.vload"),
        [pointer, ir.IntImm("int32", 0)],
        attrs={"size": 64},
        ty="float32x64",
    )
    body = ir.SeqStmt(
        [
            ir.Bind(data, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[data.ty], ty=data.ty)),
            ir.Bind(index, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[index.ty], ty=index.ty)),
            ir.Evaluate(value),
        ]
    )
    return tirx.Function([], body, None, ir.DictAttrs({"global_symbol": "main"}))


@pytest.mark.pto
def test_codegen_rejects_unlowered_outermost_vmi_address():
    """Only the actual address operand is diagnosed, with op, pass and span."""
    with pytest.raises(RuntimeError) as excinfo:
        _pto_source(_raw_vload_address_func())
    message = str(excinfo.value)
    assert "LegalizePTOVMIMemoryAccess" in message, message
    assert "tl.vmi.vload address operand 0" in message, message
    assert f"{_CODEGEN_SOURCE}:12:7" in message, message

    with pytest.raises(RuntimeError) as excinfo:
        _pto_source(_raw_vstore_address_func())
    message = str(excinfo.value)
    assert "LegalizePTOVMIMemoryAccess" in message, message
    assert "tl.vmi.vstore address operand 1" in message, message
    assert f"{_CODEGEN_SOURCE}:20:9" in message, message


@pytest.mark.pto
def test_codegen_allows_a_nested_index_read_in_a_formal_address():
    """The scalar read inside an explicit access_ptr is not the address operand."""
    source = _pto_source(_inner_index_address_func())
    assert "pto.vmi.vload(" in source, source
    assert "pto.load(index, 0)" in source, source


# ---------------------------------------------------------------------------
# block_stride
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("dtype", "size", "block_stride", "expected_extent"),
    [
        (F32, 64, 1, 64),  # one full b32 vector, contiguous blocks
        (F32, 64, 2, 120),  # [64, 184)
        (F32, 128, 2, 248),  # two full vectors: [64, 312)
        (F16, 128, 2, 240),  # b16: 8 blocks of 16 elements
    ],
    ids=["b32-single-vl-s1", "b32-single-vl-s2", "b32-double-vl-s2", "b16-single-vl-s2"],
)
@pytest.mark.pto
def test_block_stride_envelope_uses_32b_blocks(dtype, size, block_stride, expected_extent):
    # The destination at 320 spans up to 320 + expected_extent = 568 (b32
    # double-VL) / 560 (b16); allocate and initialize the real footprint.
    @T.prim_func
    def main(A: T.Tensor((768,), dtype), C: T.Tensor((768,), dtype)):
        with T.Kernel(1):
            work = T.alloc_shared((768,), dtype)
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(size, size=size)
                v = T.vmi.vload(work[64], size=size, block_stride=block_stride)
                T.vmi.vstore(v, work[320], mask, block_stride=block_stride)
            T.copy(work, C)

    artifact = _lower_pto(main)
    assert _descriptor(artifact, "tl.vmi.vload") == (64, expected_extent, 1, 0)
    assert _descriptor(artifact, "tl.vmi.vstore") == (320, expected_extent, 2, 0)


@pytest.mark.parametrize(
    ("dynamic", "reason"),
    [
        (True, "block stride has no proven bounds"),
        (False, "negative block-stride control words have no proven physical bounds"),
    ],
    ids=["dynamic", "negative"],
)
@pytest.mark.pto
def test_block_stride_without_proven_bounds_is_rejected(dynamic, reason):
    def build():
        @T.prim_func
        def main(A: T.Tensor((768,), F32), C: T.Tensor((768,), F32), block_stride: T.int32):
            with T.Kernel(1):
                work = T.alloc_shared((768,), F32)
                T.copy(A, work)
                with T.SimdVF():
                    mask = T.vmi.create_mask(64, size=64)
                    if dynamic:
                        v = T.vmi.vload(work[64], size=64, block_stride=block_stride)
                    else:
                        v = T.vmi.vload(work[64], size=64, block_stride=-1)
                    T.vmi.vstore(v, work[320], mask)
                T.copy(work, C)

        return main

    _assert_descriptor_error(build, "T.vmi.vload", reason, descriptor=False)


# ---------------------------------------------------------------------------
# Genuine FP4
# ---------------------------------------------------------------------------
def _fp4_kernel(index=64, size=128):
    @T.prim_func
    def main(A: T.Tensor((256,), FP4), C: T.Tensor((256,), FP4)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), FP4)
            out = T.alloc_shared((256,), FP4)
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(max(size // 2, 1), size=max(size // 2, 1))
                v = T.vmi.vload(work[index], size=size)
                T.vmi.vstore(v, out[index], mask)
            T.copy(out, C)

    return main


@pytest.mark.parametrize(
    ("index", "size"),
    [(64, 128), (2, 2)],
    ids=["full-vector", "packed-pair-nonzero-start"],
)
@pytest.mark.pto
def test_fp4_descriptor_stays_logical_then_packed_once(index, size):
    with _capture_rewrite_input() as captured:
        artifact = _lower_pto(_fp4_kernel(index=index, size=size))
    before = captured["module"]

    # Logical FP4 element units before the rewrite.
    assert _descriptor_in_module(before, "tl.vmi.vload") == (index, size, 1, 0)
    assert _descriptor_in_module(before, "tl.vmi.vstore") == (index, size, 2, 0)

    # Exactly one physical packing: the single rewrite pass halves both.
    rewritten = ascend_transform.RewriteFp4ToFp4x2()(before)
    assert _descriptor_in_module(rewritten, "tl.vmi.vload") == (index // 2, size // 2, 1, 0)
    assert _descriptor_in_module(rewritten, "tl.vmi.vstore") == (index // 2, size // 2, 2, 0)

    source = artifact.kernel_source
    load_line = next(ln.strip() for ln in source.splitlines() if "vmi.vload" in ln)
    assert "addptr" in load_line and f", {index // 2})" in load_line, load_line
    assert load_line.rstrip().endswith(f"size=({size} // 2))"), load_line


@pytest.mark.pto
def test_fp4_odd_start_is_still_rejected():
    """The logical descriptor keeps the odd start; the later FP4 pack rejects it."""
    with pytest.raises(RuntimeError, match="fp4 (index|access_ptr offset) must be even"):
        _lower_pto(_fp4_kernel(index=65))


@pytest.mark.pto
def test_fp4_single_logical_element_is_still_rejected():
    with pytest.raises((TypeError, ValueError, RuntimeError), match="even FP4"):
        _lower_pto(_fp4_kernel(index=0, size=1))


# ---------------------------------------------------------------------------
# Packed (PK) stores keep logical target-element extents
# ---------------------------------------------------------------------------
def _bits(dtype) -> int:
    return int(tvm_ffi.dtype(dtype).bits)


def _merged_target_offset(src, dst, count=512) -> int:
    """Offset of a target buffer merged after ``count`` source elements.

    MergeUBAllocations packs the source span first in these two-buffer
    kernels; descriptors are in destination-element units.  Deriving the
    expectation keeps the assertion on the absolute may-write start while
    making the layout assumption explicit.
    """
    source_bytes = count * _bits(src) // 8
    return source_bytes // (_bits(dst) // 8)


@pytest.mark.parametrize(
    ("src", "dst", "vcvt_kwargs"),
    [
        (F32, F16, {"rounding": "R", "saturate": "SAT"}),
        (F32, F8_E4M3, {"rounding": "R", "saturate": "SAT"}),
        ("int16", "int8", {"saturate": "NOSAT"}),
    ],
    ids=["pk-b32", "pk4-b32", "pk-b16"],
)
@pytest.mark.pto
def test_packed_store_declares_logical_target_elements(src, dst, vcvt_kwargs):
    size = 128

    @T.prim_func
    def main(A: T.Tensor((512,), src), C: T.Tensor((512,), dst)):
        with T.Kernel(1):
            source = T.alloc_shared((512,), src)
            target = T.alloc_shared((512,), dst)
            T.copy(A, source)
            with T.SimdVF():
                mask = T.vmi.create_mask(size, size=size)
                v = T.vmi.vload(source[64], size=size)
                narrowed = T.vmi.vcvt(v, to_dtype=dst, **vcvt_kwargs)
                T.vmi.vstore(narrowed, target[64], mask)
            T.copy(target, C)

    artifact = _lower_pto(main)
    target_offset = _merged_target_offset(src, dst) + 64
    # The may-write span stays the logical target element count (128), not a
    # physical vreg capacity or a PK-derived fraction.
    assert _descriptor(artifact, "tl.vmi.vstore") == (target_offset, size, 2, 0)
    src_extent = 128 if src == F32 else size
    assert _descriptor(artifact, "tl.vmi.vload") == (64, src_extent, 1, 0)

    kernel = _compile_pto(main)
    assert "pto.vmi.vcvt(" in kernel.get_kernel_source()


# ---------------------------------------------------------------------------
# Explicit access_ptr + extra offset
# ---------------------------------------------------------------------------
def _explicit_pointer_kernel():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                p = T.access_ptr(work[32], "r", extent=128)
                v = T.vmi.vload(p, 16, size=64)
                T.vmi.vstore(v, work[128], mask)
            T.copy(work, C)

    return main


@pytest.mark.pto
def test_explicit_pointer_keeps_declaration_and_extra_offset():
    artifact = _lower_pto(_explicit_pointer_kernel())
    # The caller-declared descriptor is not overwritten (offset 32, extent 128),
    # and the extra offset is preserved (16), not zeroed or folded twice.
    assert _descriptor(artifact, "tl.vmi.vload") == (32, 128, 1, 16)

    source = artifact.kernel_source
    lines = [ln.strip() for ln in source.splitlines()]
    definition = next(ln for ln in lines if ln.startswith("p = "))
    assert "pto.addptr(" in definition and ", 32)" in definition, definition
    # The VMI instruction offset stays 16: the base is counted once.
    assert "vload(p, 16, size=64)" in source, source


@pytest.mark.pto
def test_explicit_pointer_requires_scalar_integer_instruction_offset():
    """The explicit-pointer instruction offset stays a frontend type check.

    Envelope containment is checked by the descriptor pass, but the offset
    selects a position inside the caller-declared descriptor and must remain a
    scalar integer at the API boundary.
    """

    def build():
        @T.prim_func
        def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
            with T.Kernel(1):
                work = T.alloc_shared((256,), F32)
                T.copy(A, work)
                with T.SimdVF():
                    p = T.access_ptr(work[0], "r", extent=64)
                    value = T.vmi.vload(p, 0.5, size=64)
                    T.vmi.vstore(value, work[64])
                T.copy(work, C)

        return main

    with pytest.raises(TypeError, match="scalar integer instruction offset"):
        build()


@pytest.mark.pto
def test_explicit_pointer_scope_validation_is_preserved():
    """Recovering the element type from an immediate access_ptr does not
    bypass the UB scope check for indirect-address operations."""

    def build():
        @T.prim_func
        def main(A: T.Tensor((256,), F32), I: T.Tensor((64,), "uint32"), C: T.Tensor((256,), F32)):
            with T.Kernel(1):
                work = T.alloc_shared((256,), F32)
                index = T.alloc_shared((64,), "uint32")
                T.copy(A, work)
                T.copy(I, index)
                with T.SimdVF():
                    mask = T.vmi.create_mask(64, size=64)
                    offsets = T.vmi.vload(index[0], size=64)
                    p = T.access_ptr(A[0], "r", extent=64)
                    v = T.vmi.vgather(p, offsets, mask)
                    T.vmi.vstore(v, work[192], mask)
                T.copy(work, C)

        return main

    with pytest.raises(TypeError, match="requires a UB pointer"):
        build()


# ---------------------------------------------------------------------------
# Ordinary descriptors: local and explicit addresses
# ---------------------------------------------------------------------------
def _ordinary_access_kernel(shape, starts, size, *, is_load, strides=None, explicit=False, extent=None, mask_lanes=None):
    """Build one ordinary UB view access over a tight or transposed view.

    The opposite side of the access always uses the tight root buffer, so only
    the tested address can make a case fail.  ``mask_lanes`` adds a small store
    mask; masks never shrink the may-write envelope.
    """
    if explicit and extent is None:
        extent = size

    @T.prim_func
    def main(A: T.Tensor((1024,), F32), C: T.Tensor((1024,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((1024,), F32)
            T.copy(A, work)
            if strides is None:
                view = T.match_buffer(work.data, shape, F32, scope="shared.dyn")
            else:
                view = T.StridedTensor(shape, strides, F32, data=work.data, scope="shared.dyn")
            with T.SimdVF():
                if mask_lanes is None:
                    mask = None
                else:
                    mask = T.vmi.create_mask(mask_lanes, size=size)
                if is_load:
                    if explicit:
                        value = T.vmi.vload(T.access_ptr(view[starts], "r", extent=extent), 0, size=size)
                    else:
                        value = T.vmi.vload(view[starts], size=size)
                    T.vmi.vstore(value, work[0], mask)
                else:
                    value = T.vmi.vload(work[0], size=size)
                    if explicit:
                        T.vmi.vstore(value, T.access_ptr(view[starts], "w", extent=extent), mask)
                    else:
                        T.vmi.vstore(value, view[starts], mask)
            T.copy(work, C)

    return main


@pytest.mark.parametrize(
    ("shape", "starts", "size", "is_load", "expected"),
    [
        ((4, 128), (0, 32), 64, True, (32, 64, 1, 0)),
        ((4, 128), (3, 0), 128, True, (384, 128, 1, 0)),
        ((4, 128), (1, 0), 128, True, (128, 128, 1, 0)),
        ((4, 128), (0, 64), 80, True, (64, 128, 1, 0)),
    ],
    ids=["in-row", "last-row", "first-row", "rounded-cross-row"],
)
@pytest.mark.pto
def test_ordinary_local_descriptor_allows_cross_row_access(shape, starts, size, is_load, expected):
    """The local descriptor preserves the start and physical envelope without
    reproducing the memory detector's logical region proof."""
    descriptor = _vload_descriptor if is_load else _vstore_descriptor
    assert descriptor(_ordinary_access_kernel(shape, starts, size, is_load=is_load)) == expected


@pytest.mark.parametrize("explicit", [False, True], ids=["store-direct", "store-explicit"])
@pytest.mark.pto
def test_cross_row_small_mask_store_preserves_may_write_envelope(explicit):
    """A one-lane store mask does not shrink the cross-row may-write envelope."""
    kernel = _ordinary_access_kernel((2, 128), (0, 64), 128, is_load=False, explicit=explicit, mask_lanes=1)
    assert _vstore_descriptor(kernel) == (64, 128, 2, 0)


@pytest.mark.parametrize(
    ("shape", "starts", "extent", "size", "expected"),
    [
        ((4, 128), (0, 64), 192, 128, (64, 192, 1, 0)),
        ((2, 128), (0, 32), 64, 64, (32, 64, 1, 0)),
        ((4, 128), (0, 0), 256, 128, (0, 256, 1, 0)),
        ((2, 4, 128), (0, 0, 0), 512, 256, (0, 512, 1, 0)),
        ((2, 128), (0, 64), 128, 128, (64, 128, 1, 0)),
        ((4, 128), (0, 96), 64, 64, (96, 64, 1, 0)),
        ((2, 4, 128), (0, 1, 0), 512, 256, (128, 512, 1, 0)),
    ],
    ids=[
        "two-row",
        "in-row",
        "origin-256",
        "3d-512",
        "cross-row-2x128",
        "carry-start-96",
        "3d-high-axis-carry-512",
    ],
)
@pytest.mark.pto
def test_explicit_descriptor_preserves_declaration_without_logical_coverage(shape, starts, extent, size, expected):
    """An explicit access_ptr keeps its declaration when it contains the
    instruction's complete physical envelope."""

    def build():
        return _ordinary_access_kernel(shape, starts, size, is_load=True, explicit=True, extent=extent)

    assert _vload_descriptor(build()) == expected
    if shape == (4, 128) and extent == 192:
        # One representative case goes through PTODSL -> PTOAS -> Bisheng.
        kernel = _compile_pto(build())
        assert "pto.vmi.vload(" in kernel.get_kernel_source()


@pytest.mark.pto
def test_explicit_pointer_whole_dense_permutation_is_accepted():
    """An explicit descriptor remains unchanged for a whole dense permutation."""

    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            T.copy(A, work)
            view = T.StridedTensor((128, 2), (1, 128), F32, data=work.data, scope="shared.dyn")
            with T.SimdVF():
                p = T.access_ptr(view[0, 0], "r", extent=256)
                v = T.vmi.vload(p, size=256)
                T.vmi.vstore(v, work[0])
            T.copy(work, C)

    assert _vload_descriptor(main) == (0, 256, 1, 0)


@pytest.mark.pto
def test_explicit_pointer_partial_permutation_is_accepted():
    """A partial explicit descriptor needs envelope containment, not a whole
    dense permutation proof."""

    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            T.copy(A, work)
            view = T.StridedTensor((128, 2), (1, 128), F32, data=work.data, scope="shared.dyn")
            with T.SimdVF():
                p = T.access_ptr(view[0, 0], "r", extent=128)
                v = T.vmi.vload(p, size=128)
                T.vmi.vstore(v, work[0])
            T.copy(work, C)

    assert _vload_descriptor(main) == (0, 128, 1, 0)


@pytest.mark.pto
def test_explicit_pointer_envelope_and_direction_diagnostics():
    def kernel(body):
        @T.prim_func
        def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
            with T.Kernel(1):
                work = T.alloc_shared((256,), F32)
                T.copy(A, work)
                with T.SimdVF():
                    body(work)
                T.copy(work, C)

        return main

    def too_small(work):
        p = T.access_ptr(work[0], "r", extent=32)
        return T.vmi.vstore(T.vmi.vload(p, 0, size=64), work[128])

    _assert_descriptor_error(
        lambda: kernel(too_small),
        "T.vmi.vload",
        "instruction_offset + envelope_high <= descriptor_extent cannot be proven",
        explicit=True,
    )

    def negative_offset(work):
        p = T.access_ptr(work[64], "r", extent=128)
        return T.vmi.vstore(T.vmi.vload(p, -16, size=64), work[128])

    _assert_descriptor_error(
        lambda: kernel(negative_offset),
        "T.vmi.vload",
        "0 <= instruction_offset + envelope_low cannot be proven",
        explicit=True,
    )

    def wrong_direction(work):
        p = T.access_ptr(work[0], "w", extent=64)
        return T.vmi.vstore(T.vmi.vload(p, 0, size=64), work[128])

    # Direction is an API contract, not a footprint proof: it stays frontend.
    with pytest.raises(TypeError, match="declare read access"):
        kernel(wrong_direction)()

    def zero_extent(work):
        p = T.access_ptr(work[0], "r", extent=0)
        return T.vmi.vstore(T.vmi.vload(p, 0, size=64), work[128])

    _assert_descriptor_error(
        lambda: kernel(zero_extent),
        "T.vmi.vload",
        "descriptor extent must be positive",
        explicit=True,
    )


@pytest.mark.pto
def test_ordinary_address_rejects_unrecoverable_handles():
    def raw_data():
        @T.prim_func
        def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
            with T.Kernel(1):
                work = T.alloc_shared((256,), F32)
                T.copy(A, work)
                with T.SimdVF():
                    v = T.vmi.vload(work.data, 0, size=64)
                    T.vmi.vstore(v, work[128])
                T.copy(work, C)

        return main

    with pytest.raises(TypeError, match="requires a Tensor address or an explicit tl.access_ptr"):
        raw_data()

    def scalar_handle(k):
        @T.prim_func
        def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
            with T.Kernel(1):
                work = T.alloc_shared((256,), F32)
                T.copy(A, work)
                with T.SimdVF():
                    v = T.vmi.vload(k, 0, size=64)
                    T.vmi.vstore(v, work[128])
                T.copy(work, C)

        return main

    # A numeric handle is never followed to its definition and treated as a
    # pointer.
    with pytest.raises(TypeError, match="got a scalar int32 variable"):
        scalar_handle(ir.Var("unused", "int32"))()

    with pytest.raises(TypeError, match="no recoverable definition"):
        scalar_handle(ir.Var("raw_handle", "handle"))()

    def multi_level():
        from tilelang.ascend.language import vmi as vmi_language
        from tilelang.language.frame import clear_let_values, register_let_value

        first = ir.Var("probe_first", "handle")
        second = ir.Var("probe_second", "handle")
        register_let_value(first, second)
        try:
            vmi_language._parse_vmi_address(first, is_load=True, context="T.vmi.vload(...)")
        finally:
            clear_let_values()

    with pytest.raises(TypeError, match="multi-level pointer aliases"):
        multi_level()


@pytest.mark.parametrize("is_load", [True, False], ids=["load", "store"])
@pytest.mark.pto
def test_ordinary_accesses_require_a_ub_buffer(is_load):
    """Direct and explicit ordinary addresses share the UB scope check."""

    def build():
        @T.prim_func
        def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
            with T.Kernel(1):
                work = T.alloc_shared((256,), F32)
                T.copy(A, work)
                with T.SimdVF():
                    if is_load:
                        v = T.vmi.vload(A[0], size=64)
                        T.vmi.vstore(v, work[128])
                    else:
                        v = T.vmi.vload(work[0], size=64)
                        T.vmi.vstore(v, C[0], T.vmi.create_mask(64, size=64))
                T.copy(work, C)

        return main

    with pytest.raises(TypeError, match="requires a UB pointer"):
        build()


@pytest.mark.pto
def test_ordinary_dynamic_outer_row_is_accepted():
    """The outermost axis has no outward carry to prove, so a legal dynamic
    row coordinate stays expressible without a general bounds proof."""

    @T.prim_func
    def main(A: T.Tensor((1024,), F32), C: T.Tensor((1024,), F32), k: T.int32):
        with T.Kernel(1):
            work = T.alloc_shared((1024,), F32)
            T.copy(A, work)
            view = T.match_buffer(work.data, (4, 128), F32, scope="shared.dyn")
            with T.SimdVF():
                v = T.vmi.vload(view[k, 0], size=256)
                T.vmi.vstore(v, work[512])
            T.copy(work, C)

    artifact = _lower_pto(main)
    ptr, call = _pre_lower_ptr(artifact, "tl.vmi.vload")
    assert _const(ptr.args[1]) == 256
    assert _const(ptr.args[2]) == 1
    assert _const(call.args[1]) == 0


@pytest.mark.pto
def test_vstore_requires_matching_value_and_destination_element_dtype():
    """The descriptor extent and the value lanes must use the same element unit."""

    def build():
        @T.prim_func
        def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
            with T.Kernel(1):
                work = T.alloc_shared((256,), F32)
                out = T.alloc_shared((256,), F16)
                T.copy(A, work)
                with T.SimdVF():
                    v = T.vmi.vload(work[0], size=64)
                    T.vmi.vstore(v, out[128])
                T.copy(work, C)

        return main

    with pytest.raises(TypeError, match="destination element dtype float16"):
        build()


# ---------------------------------------------------------------------------
# Ordinary dynamic indices: proof from active loop domains and stable lets
# ---------------------------------------------------------------------------
def _serial_in_row():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((2, 128), F32)
            T.copy(A, work)
            with T.SimdVF():
                for i in T.serial(2):
                    col = 64 * i
                    T.vmi.vstore(T.vmi.vload(work[0, col], size=64), work[1, 0])
            T.copy(work, C)

    return main


def _chained_let_in_row():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((2, 128), F32)
            T.copy(A, work)
            with T.SimdVF():
                for i in T.serial(1, 3):
                    base = i - 1
                    col = 64 * base
                    T.vmi.vstore(T.vmi.vload(work[0, col], size=64), work[1, 0])
            T.copy(work, C)

    return main


def _nested_in_row():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((2, 128), F32)
            T.copy(A, work)
            with T.SimdVF():
                for i in T.serial(2):
                    for j in T.serial(2):
                        col = 32 * i + 16 * j
                        T.vmi.vstore(T.vmi.vload(work[0, col], size=64), work[1, 0])
            T.copy(work, C)

    return main


@pytest.mark.parametrize(
    "factory",
    [_serial_in_row, _chained_let_in_row, _nested_in_row],
    ids=["serial", "chained-let", "nested"],
)
@pytest.mark.pto
def test_ordinary_dynamic_in_row_indices_are_accepted(factory):
    """Loop domains and stable lets prove that the inner start stays in its row.

    The descriptor keeps the symbolic start, so only the extent and the zero
    instruction offset are asserted structurally.
    """
    artifact = _lower_pto(factory())
    ptr, call = _pre_lower_ptr(artifact, "tl.vmi.vload")
    assert _const(ptr.args[1]) == 64
    assert _const(ptr.args[2]) == 1
    assert _const(call.args[1]) == 0


def _serial_wrap():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((2, 128), F32)
            T.copy(A, work)
            with T.SimdVF():
                for i in T.serial(3):
                    col = 64 * i
                    T.vmi.vstore(T.vmi.vload(work[0, col], size=64), work[1, 0])
            T.copy(work, C)

    return main


def _mutable_snapshot():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((2, 128), F32)
            T.copy(A, work)
            with T.SimdVF():
                index = T.alloc_var("int32", init=0)
                snapshot = index
                col = 64 * snapshot
                T.vmi.vstore(T.vmi.vload(work[0, col], size=64), work[1, 0])
            T.copy(work, C)

    return main


def _unknown_inner_start():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32), k: T.int32):
        with T.Kernel(1):
            work = T.alloc_shared((2, 128), F32)
            T.copy(A, work)
            with T.SimdVF():
                T.vmi.vstore(T.vmi.vload(work[0, k], size=64), work[1, 0])
            T.copy(work, C)

    return main


@pytest.mark.parametrize(
    "factory",
    [_serial_wrap, _mutable_snapshot, _unknown_inner_start],
    ids=["serial-3", "mutable-snapshot", "unknown-scalar"],
)
@pytest.mark.pto
def test_ordinary_dynamic_row_crossing_is_accepted(factory):
    """Dynamic starts retain their descriptors without a frontend region proof."""
    artifact = _lower_pto(factory())
    ptr, call = _pre_lower_ptr(artifact, "tl.vmi.vload")
    assert _const(ptr.args[1]) == 64
    assert _const(call.args[1]) == 0


@pytest.mark.pto
def test_ordinary_dynamic_shape_wrap_is_accepted():
    """A dynamic row length does not require an in-row coverage proof."""

    @T.prim_func
    def main(A: T.Tensor((512,), F32), C: T.Tensor((512,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((512,), F32)
            T.copy(A, work)
            with T.SimdVF():
                for i in T.serial(2):
                    n = 64 * (i + 1)
                    view = T.match_buffer(work.data, (2, n), F32, scope="shared.dyn")
                    v = T.vmi.vload(view[0, 16], size=64)
                    T.vmi.vstore(v, work[2 * n])
            T.copy(work, C)

    artifact = _lower_pto(main)
    ptr, call = _pre_lower_ptr(artifact, "tl.vmi.vload")
    assert _const(ptr.args[1]) == 64
    assert _const(call.args[1]) == 0


def _symbolic_extent_kernel(col):
    @T.prim_func
    def main(A: T.Tensor((512,), F32), C: T.Tensor((512,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((512,), F32)
            T.copy(A, work)
            view = T.match_buffer(work.data, (4, 128), F32, scope="shared.dyn")
            with T.SimdVF():
                for i in T.serial(2):
                    count = 64 * (i + 1)
                    p = T.access_ptr(view[0, col], "r", extent=count)
                    v = T.vmi.vload(p, size=64)
                    T.vmi.vstore(v, work[384])
            T.copy(work, C)

    return main


@pytest.mark.parametrize("col", [0, 64], ids=["in-row", "cross-row"])
@pytest.mark.pto
def test_explicit_symbolic_extent_allows_cross_row_start(col):
    """A symbolic explicit extent requires positivity and envelope containment,
    not an innermost-row proof."""
    artifact = _lower_pto(_symbolic_extent_kernel(col))
    ptr, call = _pre_lower_ptr(artifact, "tl.vmi.vload")
    assert _const(call.args[1]) == 0
    extent_expr = ptr.args[1]
    extent_vars = []

    def collect_var(node):
        if isinstance(node, ir.Var):
            extent_vars.append(node)

    tvm_ffi.structural_walk(extent_expr, collect_var, order="post")
    (loop_var,) = extent_vars
    for iteration, expected in enumerate((64, 128)):
        extent = tvm_ffi.structural_map(
            extent_expr,
            (ir.Var, lambda node, iteration=iteration: ir.IntImm(str(loop_var.ty.dtype), iteration) if node.same_as(loop_var) else node),
        )
        assert _const(extent) == expected
    if col == 64:
        kernel = _compile_pto(_symbolic_extent_kernel(col))
        assert "pto.vmi.vload(" in kernel.get_kernel_source()


# ---------------------------------------------------------------------------
# Gather/scatter non-zero bases (no footprint analysis)
# ---------------------------------------------------------------------------
def _gather_kernel():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), I: T.Tensor((64,), "uint32"), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            index = T.alloc_shared((64,), "uint32")
            T.copy(A, work)
            T.copy(I, index)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                offsets = T.vmi.vload(index[0], size=64)
                v = T.vmi.vgather(work[64], offsets, mask)
                T.vmi.vstore(v, work[192], mask)
            T.copy(work, C)

    return main


def _scatter_kernel():
    @T.prim_func
    def main(A: T.Tensor((256,), F32), I: T.Tensor((64,), "uint32"), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            index = T.alloc_shared((64,), "uint32")
            T.copy(A, work)
            T.copy(I, index)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                offsets = T.vmi.vload(index[0], size=64)
                value = T.vmi.vload(work[128], size=64)
                T.vmi.vscatter(value, work[64], offsets, mask)
            T.copy(work, C)

    return main


def _negative_view_kernel():
    @T.prim_func
    def main(A: T.Tensor((4, 64), F32), I: T.Tensor((64,), "uint32"), C: T.Tensor((4, 64), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((4, 64), F32)
            index = T.alloc_shared((64,), "uint32")
            T.copy(A, work)
            T.copy(I, index)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                offsets = T.vmi.vload(index[0], size=64)
                v = T.vmi.vgather(work[2, -32], offsets, mask)
                T.vmi.vstore(v, work[3, -64], mask)
            T.copy(work, C)

    return main


@pytest.mark.pto
def test_indexed_frontend_keeps_raw_address():
    for kernel, op_name, address_index in (
        (_gather_kernel, "tl.vmi.vgather", 0),
        (_scatter_kernel, "tl.vmi.vscatter", 1),
    ):
        found = []

        def visit(node, found=found, op_name=op_name):
            if isinstance(node, ir.Call) and getattr(node.op, "name", "") == op_name:
                found.append(node)

        tvm_ffi.structural_walk(kernel().body, visit, order="post")
        assert len(found) == 1, (op_name, found)
        address = found[0].args[address_index]
        assert isinstance(address, ir.TensorLoad), (op_name, address)
        assert str(address.source.scope()) in ("shared", "shared.dyn")


@pytest.mark.pto
def test_gather_descriptor_uses_owner_base():
    artifact = _lower_pto(_gather_kernel())
    assert _descriptor(artifact, "tl.vmi.vgather") == (0, 256, 1, 64)
    line = next(ln.strip() for ln in artifact.kernel_source.splitlines() if "vmi.vgather" in ln)
    assert "addptr" in line and ", 64)" in line, line

    negative_artifact = _lower_pto(_negative_view_kernel())
    assert _descriptor(negative_artifact, "tl.vmi.vgather") == (0, 256, 1, 160)
    negative_line = next(ln.strip() for ln in negative_artifact.kernel_source.splitlines() if "vmi.vgather" in ln)
    assert "addptr" in negative_line and ", 160)" in negative_line, negative_line


@pytest.mark.pto
def test_scatter_descriptor_uses_owner_base():
    artifact = _lower_pto(_scatter_kernel())
    assert _descriptor(artifact, "tl.vmi.vscatter") == (0, 256, 2, 64)
    line = next(ln.strip() for ln in artifact.kernel_source.splitlines() if "vmi.vscatter" in ln)
    assert "addptr" in line and ", 64)" in line, line


# ---------------------------------------------------------------------------
# Removed VMI interface parameters
# ---------------------------------------------------------------------------
def _vmi_body_kernel(body):
    @T.prim_func
    def main(A: T.Tensor((256,), F32), C: T.Tensor((256,), F32)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), F32)
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                body(work, mask)
            T.copy(work, C)

    return main


@pytest.mark.parametrize(
    ("case_id", "body", "message"),
    [
        (
            "vload-repeat-stride",
            lambda work, mask: T.vmi.vload(work[0], size=64, repeat_stride=0),
            "unexpected keyword argument 'repeat_stride'",
        ),
        (
            "vstore-repeat-stride",
            lambda work, mask: T.vmi.vstore(T.vmi.vload(work[0], size=64), work[0], mask, repeat_stride=0),
            "unexpected keyword argument 'repeat_stride'",
        ),
        (
            "vload-to-dtype",
            lambda work, mask: T.vmi.vload(work[0], size=64, to_dtype=F16),
            "unexpected keyword argument 'to_dtype'",
        ),
        (
            "vstore-pmode",
            lambda work, mask: T.vmi.vstore(T.vmi.vload(work[0], size=64), work[0], mask, pmode="zero"),
            "unexpected keyword argument 'pmode'",
        ),
    ],
)
@pytest.mark.pto
def test_removed_vmi_parameters_fail_in_legal_scope(case_id, body, message):
    with pytest.raises(TypeError, match=message):
        _vmi_body_kernel(body)
