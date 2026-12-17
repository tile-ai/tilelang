"""PTO VMI value provenance and scalar-only consumer boundaries.

The codegen records every ``Bind``/``Let`` definition and classifies value
origins (scalar, VMI data/mask/pair/void, handle, other vector, unknown) with a
pure query that never prints, emits, or mutates the persistent definition
table.  These tests pin:

* lane-1 VMI data stays VMI data through aliases and ``vbrc(group=1)``: a VMI
  data source is passed to ``vbrc`` directly, without the signless integer
  bridge (no ``pto.cast``/``vinterpret_cast`` wrapper);
* every registered VMI producer has an explicit return contract
  (data/mask/pair/void, with ``pair_get`` extracting lane-1 data from a pair);
* unknown VMI origins stay unknown through aliases and are diagnosed at
  scalar consumers instead of ever defaulting to scalar;
* true scalar integer bridges (literal/dynamic, width/signedness) are
  preserved;
* lexical ``Let`` scoping, same-name/different-Var identity, per-function
  definition-table reset, definition-cycle detection, and linear-time
  classification of deep scalar expressions;
* grouped ``vbrc`` accepts numeric local.var reads without changing their
  classification.

Direct codegen (``target.build.tilelang_pto_without_compile`` +
``inspect_source``) is used where the standard lowering pipeline would inline
the alias/``Let`` structure under test.  Fatal diagnostics surface as
``tvm.error.InternalError``.  Backend compilation evidence is included;
device numerics live in ``test_pto_vmi_value_provenance_run.py``.

The "unknown VMI op" contract is exercised with a uniquely named test-only op
registered through ``ir.RegisterOp``.  It is never added to the product
contract table; the codegen must diagnose its result as unknown.
"""

from __future__ import annotations

import re
import shutil

import pytest
import torch  # noqa: F401  (torch/torch_npu must import before tilelang/ptodsl)

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

import tvm_ffi
import tvm_tirx
from tvm_tirx import ir, prim, tirx

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.engine.lower import lower as _lower

_Op = ir.Op.get
_BUILD = tvm_ffi.get_global_func("target.build.tilelang_pto_without_compile")
_INTERNAL_ERROR = RuntimeError

VMI_DATA_OPS = [
    "vci",
    "vbrc",
    "vzip",
    "vadd",
    "vsub",
    "vmul",
    "vdiv",
    "vmax",
    "vmin",
    "vand",
    "vor",
    "vxor",
    "vshl",
    "vshr",
    "vabs",
    "vneg",
    "vrelu",
    "vexp",
    "vln",
    "vsqrt",
    "vnot",
    "vadds",
    "vmuls",
    "vmaxs",
    "vmins",
    "vshls",
    "vshrs",
    "vsel",
    "vselr",
    "vcadd",
    "vcmax",
    "vcmin",
    "vcvt",
    "vinterpret_cast",
    "vexpdif",
    "vaxpy",
    "vlrelu",
    "vprelu",
    "vmula",
    "vdhist",
    "vchist",
    "vgather",
]
VMI_MASK_OPS = ["create_mask", "vcmp", "vcmps"]
VMI_PAIR_OPS = ["vintlv", "vdintlv", "vunzip", "vmull"]
VMI_VOID_OPS = ["vstore", "vscatter"]
UNKNOWN_VMI_OP_NAME = "tl.vmi.provenance_test_unknown_result"


# ---------------------------------------------------------------------------
# Lowering / direct codegen helpers
# ---------------------------------------------------------------------------
def _target():
    return normalize_pto_target("pto")


def _lowered(func):
    return _lower(func, target=_target())


def _kernel_source(func):
    return _lowered(func).kernel_source


def _compile(func):
    if shutil.which("ptoas") is None or shutil.which("bisheng") is None:
        pytest.skip("ptoas/bisheng toolchain is unavailable in the current environment")
    return tilelang.compile(func, target="pto", out_idx=-1)


def _source_of(module):
    target = _target()
    module = tirx.transform.BindTarget(target)(module)
    return _BUILD(module, target).inspect_source()


def _raw_source(body, params=()):
    """Codegen a raw PrimFunc without the TileLang lowering pipeline."""
    func = tirx.Function(list(params), body, None, ir.DictAttrs({"global_symbol": "main"}))
    return _source_of(tvm_tirx.IRModule({"main": func}))


def _codegen_device_fn(artifact, fn, global_symbol="main"):
    gvar = ir.GlobalVar(global_symbol)
    fn = fn.with_attr("global_symbol", global_symbol)
    target = _target()
    module = tirx.transform.BindTarget(target)(tvm_tirx.IRModule({gvar: fn}))
    module = tilelang.transform.LowerIntrin()(module)
    module = tilelang.transform.HoistBroadcastValues()(module)
    return _source_of(module)


def _lines(source, needle):
    return [line.strip() for line in source.splitlines() if needle in line]


def _one(source, needle):
    hits = _lines(source, needle)
    assert len(hits) == 1, f"expected one line containing {needle!r}, got {hits!r}"
    return hits[0]


def _expr(line):
    """Strip an optional ``name = `` SSA assignment prefix from a source line."""
    match = re.match(r"^[A-Za-z_]\w* = (.*)$", line)
    return match.group(1) if match else line


def _expect_error(pattern, build):
    with pytest.raises(_INTERNAL_ERROR, match=re.escape(pattern)):
        build()


_UNKNOWN_VMI_OP = None


def _unknown_vmi_op():
    """Register the test-only VMI op once with no provenance contract.

    The product table is deliberately not extended; this op only proves that a
    ``tl.vmi.*`` result without an explicit return contract stays unknown.  The
    registration entry point and attribute write fail loudly if unavailable.
    """
    global _UNKNOWN_VMI_OP
    if _UNKNOWN_VMI_OP is None:
        if UNKNOWN_VMI_OP_NAME not in ir.Op.list_op_names():
            register = tvm_ffi.get_global_func("ir.RegisterOp")
            register(UNKNOWN_VMI_OP_NAME, "Test-only VMI op without a contract.")
        op = ir.Op.get(UNKNOWN_VMI_OP_NAME)
        # Pure call effect, as required by the codegen's purity check.
        op.set_attr("TCallEffectKind", 0)
        _UNKNOWN_VMI_OP = op
    return _UNKNOWN_VMI_OP


# ---------------------------------------------------------------------------
# Real PTO kernels (standard lowering + codegen or full compile)
# ---------------------------------------------------------------------------
def _reduce_broadcast(dtype, reduce_name, *, omit_reduce_mask=False):
    reduce = getattr(T.vmi, reduce_name)

    @T.prim_func
    def main(A: T.Tensor((128,), dtype), C: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), dtype)
            out = T.alloc_shared((128,), dtype)
            T.copy(A, work[0:128])
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                x = T.vmi.vload(work[0], size=128)
                r = reduce(x) if omit_reduce_mask else reduce(x, mask)
                y = T.vmi.vbrc(r, size=128, group=1)
                T.vmi.vstore(y, out[0], mask)
            T.copy(out, C)

    return main


def _scalar_bridge(dtype, literal):
    @T.prim_func
    def main(A: T.Tensor((128,), dtype), scale: T.int32, C: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            work = T.alloc_shared((128,), dtype)
            around = T.alloc_shared((128,), dtype)
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                base = T.int32(7) if literal else scale
                y = T.vmi.vbrc(base, size=128)
                z = T.vmi.vci(base, size=128)
                T.vmi.vstore(T.vmi.vadd(y, z, mask), around[0], mask)
            T.copy(around, C)

    return main


def _reinterpret_kernel():
    @T.prim_func
    def main(A: T.Tensor((128,), "uint32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            work = T.alloc_shared((128,), "uint32")
            out = T.alloc_shared((128,), "int32")
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                x = T.vmi.vload(work[0], size=128)
                y = T.reinterpret(x, "int32x128")
                T.vmi.vstore(y, out[0], mask)
            T.copy(out, C)

    return main


def _vci_from_vmi():
    @T.prim_func
    def main(A: T.Tensor((128,), "int32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            work = T.alloc_shared((128,), "int32")
            out = T.alloc_shared((128,), "int32")
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                x = T.vmi.vload(work[0], size=128)
                r = T.vmi.vcmax(x, mask)
                y = T.vmi.vci(r, size=128)
                T.vmi.vstore(y, out[0], mask)
            T.copy(out, C)

    return main


def _scalar_load_after_vmi_store():
    @T.prim_func
    def main(A: T.Tensor((128,), "int32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            work = T.alloc_shared((128,), "int32")
            out = T.alloc_shared((128,), "int32")
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                x = T.vmi.vload(work[0], size=128)
                T.vmi.vstore(x, work[0], mask)
                s = work[0]
                y = T.vmi.vbrc(s, size=128)
                T.vmi.vstore(y, out[0], mask)
            T.copy(out, C)

    return main


def _local_var_vmi_store(value_is_vmi):
    @T.prim_func
    def main(A: T.Tensor((128,), "int32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            work = T.alloc_shared((128,), "int32")
            out = T.alloc_shared((128,), "int32")
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                x = T.vmi.vload(work[0], size=128)
                slot = T.alloc_var("int32")
                value = T.vmi.vcmax(x, mask) if value_is_vmi else work[0]
                slot = value
                T.vmi.vstore(T.vmi.vbrc(slot, size=128), out[0], mask)
            T.copy(out, C)

    return main


def _mutable_register(dtype, lanes, group):
    @T.prim_func
    def main(A: T.Tensor((128,), dtype), C: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            src = T.alloc_shared((128,), dtype)
            dst = T.alloc_shared((128,), dtype)
            T.copy(A, src)
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                slot = T.vmi.alloc_var(dtype, size=lanes)
                slot = T.vmi.vload(src[0], size=lanes)
                value = T.vmi.vbrc(slot, size=128, group=group)
                T.vmi.vstore(value, dst[0], mask)
            T.copy(dst, C)

    return main


# ---------------------------------------------------------------------------
# Raw producer/consumer helpers (direct codegen contracts)
# ---------------------------------------------------------------------------
def _vbrc(arg, group=1):
    annotations = {"size": 128}
    if group is not None:
        annotations["group"] = group
    return ir.Call(_Op("tl.vmi.vbrc"), [arg], attrs=annotations, ty="int32x128")


def _vmi_data_producer(op_name):
    op = _Op(f"tl.vmi.{op_name}")
    if op_name in ("vci", "vbrc"):
        return ir.Call(op, [ir.IntImm("int32", 0)], ty="int32"), ()
    if op_name == "vgather":
        ptr = ir.Var("ptr", "handle")
        offsets = ir.Var("offsets", "int32x128")
        mask = ir.Var("mask", "boolx128")
        call = ir.Call(op, [ptr, ir.IntImm("int32", 0), offsets, mask], ty="int32")
        return call, (ptr, offsets, mask)
    return ir.Call(op, [], ty="int32"), ()


def _device_fn(func):
    artifact = _lowered(func)
    assert len(artifact.device_mod.functions) == 1
    gvar = next(iter(artifact.device_mod.functions.keys()))
    return artifact, gvar, artifact.device_mod.functions[gvar]


def _find_vbrc_call(fn):
    found = []

    def visit(node):
        if isinstance(node, ir.Call) and getattr(node.op, "name", "") == "tl.vmi.vbrc":
            found.append(node)

    tvm_ffi.structural_walk(fn.body, visit, order="post")
    assert len(found) == 1, f"expected one vbrc call, got {len(found)}"
    return found[0]


def _find_binding(fn, var):
    found = []

    def visit(node):
        if isinstance(node, ir.Bind) and node.var.same_as(var):
            found.append(node)

    tvm_ffi.structural_walk(fn.body, visit, order="post")
    assert len(found) == 1, f"expected one binding for {var}, got {len(found)}"
    return found[0]


def _transform(fn, preorder):
    body = tvm_ffi.structural_map(fn.body, (ir.Bind, preorder))
    return fn.with_body(body)


def _replace_vbrc_source(fn, make_source, drop_producer=False):
    """Replace the vbrc source with ``make_source(producer_bind, source_var)``."""
    call = _find_vbrc_call(fn)
    source_var = call.args[0]
    producer_bind = _find_binding(fn, source_var)

    def preorder(node):
        if node.var.same_as(source_var):
            if drop_producer:
                return ir.Evaluate(ir.IntImm("int32", 0))
            return node
        if (
            isinstance(node.value, ir.Call)
            and getattr(node.value.op, "name", "") == "tl.vmi.vbrc"
            and node.value.args[0].same_as(source_var)
        ):
            value = node.value
            new_call = ir.Call(
                value.op,
                [make_source(producer_bind, source_var), *value.args[1:]],
                attrs=value.attrs,
                ty_args=value.ty_args,
                loc=value.loc,
                ty=value.ty,
            )
            return ir.Bind(node.var, new_call)
        return node

    return _transform(fn, preorder)


def _alias_chain_source(fn):
    call = _find_vbrc_call(fn)
    source_var = call.args[0]
    alias_a = ir.Var("alias_a", source_var.ty)
    alias_b = ir.Var("alias_b", source_var.ty)

    def preorder(node):
        if node.var.same_as(source_var):
            return ir.SeqStmt([node, ir.Bind(alias_a, node.var), ir.Bind(alias_b, alias_a)])
        if (
            isinstance(node.value, ir.Call)
            and getattr(node.value.op, "name", "") == "tl.vmi.vbrc"
            and node.value.args[0].same_as(source_var)
        ):
            value = node.value
            new_call = ir.Call(
                value.op,
                [alias_b, *value.args[1:]],
                attrs=value.attrs,
                ty_args=value.ty_args,
                loc=value.loc,
                ty=value.ty,
            )
            return ir.Bind(node.var, new_call)
        return node

    return _transform(fn, preorder)


def _let_source(fn, nested):
    def make_source(producer_bind, source_var):
        let_var = ir.Var("let_t", source_var.ty)
        body = tirx.Let(let_var, producer_bind.value, let_var)
        if nested:
            inner_var = ir.Var("let_u", source_var.ty)
            body = tirx.Let(let_var, producer_bind.value, tirx.Let(inner_var, let_var, inner_var))
        return body

    return _replace_vbrc_source(fn, make_source, drop_producer=True)


def _direct_call_source(fn):
    return _replace_vbrc_source(fn, lambda producer_bind, source_var: producer_bind.value, drop_producer=True)


# ---------------------------------------------------------------------------
# A. Core lane-1 VMI data -> vbrc(group=1), scalar bridges, reinterpret
# ---------------------------------------------------------------------------
def _assert_direct_vbrc(source, producer_name):
    producer_line = _one(source, f"pto.vmi.{producer_name}(")
    bound = producer_line.split("=", 1)[0].strip()
    vbrc_line = _one(source, "pto.vmi.vbrc(")
    assert _expr(vbrc_line) == f"pto.vmi.vbrc({bound}, group=1, size=128)"
    assert source.count(f"pto.vmi.{producer_name}(") == 1


@pytest.mark.pto
def test_int32_vcmax_vbrc_uses_vmi_source_directly():
    source = _kernel_source(_reduce_broadcast("int32", "vcmax"))
    _assert_direct_vbrc(source, "vcmax")


@pytest.mark.pto
def test_uint32_vcmin_vbrc_uses_vmi_source_directly():
    source = _kernel_source(_reduce_broadcast("uint32", "vcmin"))
    _assert_direct_vbrc(source, "vcmin")


@pytest.mark.pto
def test_float32_vcmax_vbrc_control_uses_vmi_source_directly():
    source = _kernel_source(_reduce_broadcast("float32", "vcmax"))
    _assert_direct_vbrc(source, "vcmax")


@pytest.mark.pto
@pytest.mark.parametrize("reduce_name", ["vcmax", "vcmin", "vcadd"])
def test_omitted_reduce_mask_uses_full_source_lanes(reduce_name):
    source = _kernel_source(_reduce_broadcast("int32", reduce_name, omit_reduce_mask=True))
    mask_lines = [line for line in source.splitlines() if "pto.vmi.create_mask(128, size=128)" in line]
    assert len(mask_lines) == 2  # Explicit store mask plus the reduction's default mask.
    default_mask = mask_lines[-1].split("=", 1)[0].strip()
    assert f"{reduce_name}(" in source
    assert default_mask in _one(source, f"pto.vmi.{reduce_name}(")


@pytest.mark.pto
def test_scalar_literal_bridge_is_preserved():
    source = _kernel_source(_scalar_bridge("int32", literal=True))
    assert _expr(_one(source, "pto.vmi.vbrc(pto.si32(7), size=128)")) == ("pto.vmi.vbrc(pto.si32(7), size=128)")
    assert _expr(_one(source, "pto.vmi.vci(")).startswith("pto.vmi.vinterpret_cast(pto.vmi.vci(pto.i32(7), size=128), to_dtype=pto.si32)")


@pytest.mark.pto
def test_scalar_dynamic_bridge_is_preserved():
    source = _kernel_source(_scalar_bridge("int32", literal=False))
    # Dynamic integer scalar sources take the signless bridge and recover the
    # authored signedness on the VMI result.
    assert _expr(_one(source, "pto.vmi.vbrc(")) == (
        "pto.vmi.vinterpret_cast(pto.vmi.vbrc(pto.cast(base, pto.i32), size=128), to_dtype=pto.si32)"
    )
    assert _expr(_one(source, "pto.vmi.vci(")) == (
        "pto.vmi.vinterpret_cast(pto.vmi.vci(pto.cast(base, pto.i32), size=128), to_dtype=pto.si32)"
    )


@pytest.mark.pto
def test_vmi_reinterpret_uses_vinterpret_cast():
    source = _kernel_source(_reinterpret_kernel())
    assert "pto.vmi.vinterpret_cast(x, to_dtype=pto.si32)" in _one(source, "pto.vmi.vstore(")
    assert "vbitcast" not in source


# ---------------------------------------------------------------------------
# Pure SIMD register arrays stay on ordinary vector paths
# ---------------------------------------------------------------------------
def _pure_simd_array_cast():
    @T.prim_func
    def main(X: T.Tensor((64,), "float32"), Y: T.Tensor((64,), "float16")):
        with T.Kernel(1):
            src = T.alloc_shared((64,), "float32")
            dst = T.alloc_shared((64,), "float16")
            T.copy(X, src)
            with T.SimdVF():
                regs = T.simd.alloc_local((2,), "float32")
                regs[0] = T.simd.vld(src[0])
                y = T.Cast("float16x64", regs[0])
                T.simd.vsts(dst[0], y, dist="PK_B32")
            T.copy(dst, Y)

    return main


@pytest.mark.pto
def test_pure_simd_register_array_cast_uses_ordinary_cast():
    # The array element reaches T.Cast through a pure SIMD allocation.  It must
    # not enter the VMI cast guard and must keep the ordinary float cast path.
    func = _pure_simd_array_cast()
    assert "tl.vmi." not in func.script(), func.script()
    source = _kernel_source(func)
    assert "pto.vmi." not in source
    cast_line = _one(source, "pto.cast(regs_tl_slot_0, pto.f16)")
    assert cast_line.startswith("y = pto.cast(")
    assert _one(source, "pto.vsts(").startswith("pto.vsts(y,")


# ---------------------------------------------------------------------------
# B. Grouped-vbrc mutable local.var register compatibility
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_mutable_register_grouped_vbrc_is_preserved():
    # Grouped vbrc accepts this numeric local.var read without classifying it
    # as VMI data. Its classification stays other-vector, and the source is
    # emitted directly without a scalar cast.
    source = _kernel_source(_mutable_register("float32", 4, 4))
    vbrc_line = _one(source, "pto.vmi.vbrc(")
    assert "pto.vmi.vbrc(slot, group=4, size=128)" in vbrc_line
    assert "pto.cast(slot" not in vbrc_line
    assert "slot = pto.vmi.vreg(4, pto.f32)" in source
    assert "slot = pto.vmi.vload(" in source


# ---------------------------------------------------------------------------
# Explicit mutable VMI data slots (allocation marker)
# ---------------------------------------------------------------------------
_MARKER = "tl.vmi.alloc_kind"


def _mutable_slot(dtype):
    @T.prim_func
    def main(A: T.Tensor((128,), dtype), C: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), dtype)
            out = T.alloc_shared((128,), dtype)
            T.copy(A, work[0:128])
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                x = T.vmi.vload(work[0], size=128)
                slot = T.vmi.alloc_var(dtype, size=1)
                slot = T.vmi.vcmax(x, mask)
                y = T.vmi.vbrc(slot, size=128, group=1)
                T.vmi.vstore(y, out[0], mask)
            T.copy(out, C)

    return main


def _mutable_slot_branch(dtype):
    @T.prim_func
    def main(A: T.Tensor((128,), dtype), scale: T.int32, C: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            work = T.alloc_shared((128,), dtype)
            out = T.alloc_shared((128,), dtype)
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                x = T.vmi.vload(work[0], size=128)
                slot = T.vmi.alloc_var(dtype, size=1)
                if scale > 0:
                    slot = T.vmi.vcmax(x, mask)
                else:
                    slot = T.vmi.vcmin(x, mask)
                T.vmi.vstore(T.vmi.vbrc(slot, size=128, group=1), out[0], mask)
            T.copy(out, C)

    return main


def _mutable_slot_runtime_carry(dtype, marked=True):
    @T.prim_func
    def main(A: T.Tensor((128,), dtype), C: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            work = T.alloc_shared((128,), dtype)
            out = T.alloc_shared((128,), dtype)
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                mask1 = T.vmi.create_mask(1, size=1)
                x = T.vmi.vload(work[0], size=128)
                if marked:
                    slot = T.vmi.alloc_var(dtype, size=1)
                else:
                    slot = T.alloc_var(dtype)
                # Preloop VMI value, read and updated inside the runtime loop.
                slot = T.vmi.vcmax(x, mask)
                for _ in T.serial(2):
                    old = slot
                    slot = T.vmi.vadd(old, old, mask1)
                T.vmi.vstore(T.vmi.vbrc(slot, size=128, group=1), out[0], mask)
            T.copy(out, C)

    return main


def _mutable_slot_in_explicit_loop(dtype):
    @T.prim_func
    def main(A: T.Tensor((128,), dtype), C: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), dtype)
            out = T.alloc_shared((128,), dtype)
            T.copy(A, work[0:128])
            for _ in T.unroll(2, explicit=True):
                with T.SimdVF():
                    mask = T.vmi.create_mask(128, size=128)
                    x = T.vmi.vload(work[0], size=128)
                    slot = T.vmi.alloc_var(dtype, size=1)
                    slot = T.vmi.vcmax(x, mask)
                    T.vmi.vstore(T.vmi.vbrc(slot, size=128, group=1), out[0], mask)
            T.copy(out, C)

    return main


def _allocations(fn):
    found = []
    tvm_ffi.structural_walk(
        fn.body,
        lambda node: (
            found.append(node)
            if isinstance(node, ir.Bind) and isinstance(node.value, ir.Call) and getattr(node.value.op, "name", "") == "tirx.alloc_tensor"
            else None
        ),
        order="post",
    )
    return found


def _marked_allocations(fn):
    return [node for node in _allocations(fn) if _MARKER in (node.value.attrs or {})]


def _marker_carriers(fn):
    found = []
    tvm_ffi.structural_walk(
        fn.body,
        lambda node: found.append(node) if isinstance(node, ir.RegionStmt) and _MARKER in (node.attrs or {}) else None,
        order="post",
    )
    return found


@pytest.mark.parametrize(("dtype", "pto_type"), [("int32", "pto.si32"), ("float32", "pto.f32")])
@pytest.mark.pto
def test_single_lane_mutable_slot_annotation_reaches_device_ir(dtype, pto_type):
    artifact, _, fn = _device_fn(_mutable_slot(dtype))
    marked = _marked_allocations(fn)
    assert len(marked) == 1, marked
    (allocation,) = marked
    assert str(allocation.value.attrs[_MARKER]) == "data"
    assert str(allocation.var.scope()) == "local.var"
    assert str(allocation.var.dtype) == dtype
    # Import consumed the temporary carrier: the kind survives only as the
    # final allocation annotation, and codegen still classifies the register.
    assert not _marker_carriers(fn)
    assert f"slot = pto.vmi.vreg(1, {pto_type})" in artifact.kernel_source


@pytest.mark.pto
def test_multi_lane_mutable_slot_annotation_reaches_device_ir():
    artifact, _, fn = _device_fn(_mutable_register("float32", 4, 4))
    marked = _marked_allocations(fn)
    assert len(marked) == 1, marked
    (allocation,) = marked
    assert str(allocation.value.attrs[_MARKER]) == "data"
    assert str(allocation.var.dtype) == "float32x4"
    assert not _marker_carriers(fn)
    assert "slot = pto.vmi.vreg(4, pto.f32)" in artifact.kernel_source


@pytest.mark.pto
def test_explicit_loop_slot_markers_reach_device_ir():
    artifact, _, fn = _device_fn(_mutable_slot_in_explicit_loop("int32"))
    marked = _marked_allocations(fn)
    assert len(marked) == 2, marked
    assert all(str(node.value.attrs[_MARKER]) == "data" for node in marked)
    assert not marked[0].var.same_as(marked[1].var)
    assert not _marker_carriers(fn)
    assert artifact.kernel_source.count("= pto.vmi.vreg(1, pto.si32)") == 2
    assert "pto.cast(slot" not in artifact.kernel_source


@pytest.mark.parametrize("dtype", ["int32", "float32"])
@pytest.mark.pto
def test_marked_slot_runtime_loop_carry_compiles_through_backend(dtype):
    source = _compile(_mutable_slot_runtime_carry(dtype)).get_kernel_source()
    assert "old = slot" in source
    assert "slot = pto.vmi.vadd(old, old, mask1)" in source
    assert "pto.cast(" not in _one(source, "pto.vmi.vbrc(")


# ---------------------------------------------------------------------------
# VMI register arrays: allocation marker and value provenance
# ---------------------------------------------------------------------------
def _marked_array_buffer(shape=(2,), dtype="int32x64", name="regs"):
    return tirx.Var(name, tirx.TensorType(shape, dtype, scope="local"))


def _marked_array_allocation(regs):
    return ir.Bind(regs, ir.Call(_Op("tirx.alloc_tensor"), [], attrs={_MARKER: "data_array"}, ty_args=[regs.ty], ty=regs.ty))


def _vmi_array_alias_and_reinterpret():
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), Y: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            work = T.alloc_shared((64,), "float32")
            out = T.alloc_shared((64,), "int32")
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                regs = T.vmi.alloc_local((2,), T.vmi.vreg(64, "float32"))
                regs[0] = T.vmi.vload(work[0], size=64)
                alias = regs[0]
                regs[1] = alias
                y = T.reinterpret(regs[1], "int32x64")
                T.vmi.vstore(y, out[0], mask)
            T.copy(out, Y)

    return main


@pytest.mark.pto
def test_vmi_register_array_alias_and_reinterpret_stay_vmi_data():
    source = _compile(_vmi_array_alias_and_reinterpret()).get_kernel_source()
    assert "regs_tl_slot_0 = None" in source
    assert "regs_tl_slot_1 = None" in source
    assert re.search(r"regs_tl_slot_0 = pto\.vmi\.vload\(", source), source
    assert re.search(r"regs_tl_slot_1 = (regs_tl_slot_0|alias)\b", source), source
    reinterpret_line = _one(source, "pto.vmi.vinterpret_cast(")
    assert "regs_tl_slot_1" in reinterpret_line
    assert "to_dtype=pto.si32" in reinterpret_line
    assert "pto.cast(" not in reinterpret_line
    assert "vbitcast" not in source


@pytest.mark.pto
def test_marked_register_array_same_dtype_cast_is_a_transparent_alias():
    regs = _marked_array_buffer()
    body = ir.SeqStmt(
        [
            _marked_array_allocation(regs),
            ir.TensorStore(regs, [0], _vmi_producer("int32x64")),
            ir.TensorStore(regs, [1], prim.Cast("int32x64", ir.TensorLoad(regs, [0]))),
        ]
    )
    source = _raw_source(body)
    assert "regs_tl_slot_0 = pto.vmi.vcmax()" in source
    assert "regs_tl_slot_1 = regs_tl_slot_0" in source


@pytest.mark.pto
def test_marked_register_array_generic_cast_is_rejected():
    regs = _marked_array_buffer()
    body = ir.SeqStmt(
        [
            _marked_array_allocation(regs),
            ir.Evaluate(prim.Cast("float32x64", ir.TensorLoad(regs, [0]))),
        ]
    )
    _expect_error(
        "PTO integer cast cannot consume VMI data",
        lambda: _raw_source(body),
    )


def _vmi_array_multidim_update(dtype):
    @T.prim_func
    def main(A: T.Tensor((256,), dtype), C: T.Tensor((320,), dtype)):
        with T.Kernel(1):
            work = T.alloc_shared((256,), dtype)
            out = T.alloc_shared((320,), dtype)
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                regs = T.vmi.alloc_local((2, 2), T.vmi.vreg(64, dtype))
                for i in T.unroll(2, explicit=True):
                    for j in T.unroll(2, explicit=True):
                        regs[i, j] = T.vmi.vload(work[64 * (2 * i + j)], size=64)
                slot = T.vmi.alloc_var(dtype, size=1)
                slot = T.vmi.vcmax(regs[1, 0], mask)
                for _ in T.serial(3):
                    regs[1, 1] = T.vmi.vadds(regs[1, 1], 1, mask)
                T.vmi.vstore(regs[0, 0], out[0], mask)
                T.vmi.vstore(regs[0, 1], out[64], mask)
                T.vmi.vstore(regs[1, 0], out[128], mask)
                T.vmi.vstore(regs[1, 1], out[192], mask)
                T.vmi.vstore(T.vmi.vbrc(slot, size=64, group=1), out[256], mask)
            T.copy(out, C)

    return main


@pytest.mark.parametrize(
    ("dtype", "pto_type"),
    [("int32", "pto.si32")],
)
@pytest.mark.pto
def test_vmi_register_array_multidim_unroll_and_runtime_update_compile(dtype, pto_type):
    source = _compile(_vmi_array_multidim_update(dtype)).get_kernel_source()
    for index in range(4):
        assert f"regs_tl_slot_{index} = None" in source
    # The array is initialized as independent register names, never as one
    # multi-lane vreg allocation.
    assert "pto.vmi.vreg(4" not in source
    assert f"slot = pto.vmi.vreg(1, {pto_type})" in source
    assert source.count("pto.vmi.vload(") == 4
    assert "regs_tl_slot_2" in _one(source, "slot = pto.vmi.vcmax(")
    assert re.search(r"for \w+ in range\(0, 3, 1\):", source), source
    vadds_line = _one(source, "pto.vmi.vadds(")
    assert vadds_line.startswith("regs_tl_slot_3 = pto.vmi.vadds(regs_tl_slot_3, 1,")
    vbrc_line = _one(source, "pto.vmi.vbrc(")
    assert "pto.vmi.vbrc(slot, group=1, size=64)" in vbrc_line
    assert "pto.cast(slot" not in vbrc_line
    assert "pto.cast(regs_tl_slot" not in source


@pytest.mark.pto
def test_vmi_register_array_markers_reach_device_ir_after_flatten():
    artifact, _, fn = _device_fn(_vmi_array_multidim_update("uint32"))
    marked = [node for node in _marked_allocations(fn) if str(node.value.attrs[_MARKER]) == "data_array"]
    assert len(marked) == 1, marked
    (allocation,) = marked
    buffer = allocation.var
    assert str(buffer.scope()) == "local"
    assert str(buffer.dtype) == "uint32x64"
    assert [int(dim) for dim in buffer.shape] == [4]

    stores = []
    loads = []

    def visit(node):
        if isinstance(node, ir.TensorStore) and node.dest.same_as(buffer):
            stores.append(node)
        elif isinstance(node, ir.TensorLoad) and node.source.same_as(buffer):
            loads.append(node)

    tvm_ffi.structural_walk(fn.body, visit, order="post")
    assert sorted({int(node.indices[0]) for node in stores}) == [0, 1, 2, 3]
    assert sorted({int(node.indices[0]) for node in loads}) == [0, 1, 2, 3]
    assert not _marker_carriers(fn)
    assert "regs_tl_slot_3 = pto.vmi.vadds(" in artifact.kernel_source


# ---------------------------------------------------------------------------
# Direct codegen contracts for the allocation marker
# ---------------------------------------------------------------------------
def _marked_slot_buffer(dtype="int32"):
    return tirx.Var("slot", tirx.TensorType((1,), dtype, scope="local.var"))


def _marked_slot_allocation(slot):
    return ir.Bind(slot, ir.Call(_Op("tirx.alloc_tensor"), [], attrs={_MARKER: "data"}, ty_args=[slot.ty], ty=slot.ty))


def _vmi_producer(dtype="int32"):
    return ir.Call(_Op("tl.vmi.vcmax"), [], ty=dtype)


@pytest.mark.pto
def test_marked_slot_store_load_and_initialization():
    slot = _marked_slot_buffer()
    body = ir.SeqStmt(
        [
            _marked_slot_allocation(slot),
            ir.TensorStore(slot, [0], _vmi_producer()),
            ir.Evaluate(_vbrc(ir.TensorLoad(slot, [0]))),
        ]
    )
    source = _raw_source(body)
    assert "slot = pto.vmi.vreg(1, pto.si32)" in source
    assert "slot = pto.vmi.vcmax()" in source
    assert source.count("pto.vmi.vcmax(") == 1
    vbrc_line = _one(source, "pto.vmi.vbrc(")
    assert "pto.vmi.vbrc(slot, group=1, size=128)" in vbrc_line
    assert "pto.cast(" not in vbrc_line


@pytest.mark.pto
def test_marked_slot_store_rejects_scalar_rhs():
    slot = _marked_slot_buffer()
    body = ir.SeqStmt(
        [
            _marked_slot_allocation(slot),
            ir.TensorStore(slot, [0], ir.IntImm("int32", 1)),
        ]
    )
    _expect_error(
        "PTO VMI data slot store requires a VMI data RHS; got scalar",
        lambda: _raw_source(body),
    )


@pytest.mark.pto
def test_marked_slot_rejects_a_different_dtype_view():
    slot = _marked_slot_buffer()
    view = tirx.Var("slot_view", tirx.TensorType((1,), "float32", scope="local.var"))
    body = ir.SeqStmt(
        [
            _marked_slot_allocation(slot),
            ir.Bind(view, ir.Call(_Op("tirx.decl_tensor"), [slot.data], ty_args=[view.ty], ty=view.ty)),
            ir.TensorStore(view, [0], ir.FloatImm("float32", 0.0)),
        ]
    )
    _expect_error(
        "marked VMI allocation has conflicting dtype views",
        lambda: _raw_source(body),
    )


@pytest.mark.pto
def test_marked_slot_rejects_nonzero_index():
    slot = _marked_slot_buffer()
    body = ir.SeqStmt(
        [
            _marked_slot_allocation(slot),
            ir.TensorStore(slot, [1], _vmi_producer()),
        ]
    )
    _expect_error("PTO VMI data slot store expects index 0", lambda: _raw_source(body))

    load_body = ir.SeqStmt(
        [
            _marked_slot_allocation(slot),
            ir.Evaluate(_vbrc(ir.TensorLoad(slot, [1]))),
        ]
    )
    _expect_error("PTO VMI data slot load expects index 0", lambda: _raw_source(load_body))


@pytest.mark.pto
def test_unmarked_scalar_slot_still_rejects_a_vmi_store():
    slot = tirx.Var("plain", tirx.TensorType((1,), "int32", scope="local.var"))
    body = ir.SeqStmt(
        [
            ir.Bind(slot, ir.Call(_Op("tirx.alloc_tensor"), [], ty_args=[slot.ty], ty=slot.ty)),
            ir.TensorStore(slot, [0], _vmi_producer()),
        ]
    )
    _expect_error(
        "PTO local.var integer store expects a scalar; got VMI data",
        lambda: _raw_source(body),
    )


@pytest.mark.pto
def test_marked_register_array_rejects_a_different_dtype_view():
    regs = _marked_array_buffer()
    view = tirx.Var("regs_view", tirx.TensorType((2,), "float32x64", scope="local"))
    body = ir.SeqStmt(
        [
            _marked_array_allocation(regs),
            ir.Bind(view, ir.Call(_Op("tirx.decl_tensor"), [regs.data], ty_args=[view.ty], ty=view.ty)),
            ir.Evaluate(_vbrc(ir.TensorLoad(view, [0]))),
        ]
    )
    _expect_error(
        "marked VMI allocation has conflicting dtype views",
        lambda: _raw_source(body),
    )


def _unknown_vmi_call(dtype="int32x64"):
    return ir.Call(_unknown_vmi_op(), [], ty=dtype)


@pytest.mark.parametrize(
    ("make_rhs", "kind_name"),
    [
        (lambda: ir.Call(_Op("tl.vmi.vintlv"), [], ty="int32x64"), "VMI pair"),
        (lambda: _unknown_vmi_call(), "unknown"),
        (
            lambda: prim.Add(
                ir.Call(_Op("tl.vmi.vcmax"), [], ty="int32x64"),
                ir.Call(_Op("tl.vmi.vcmax"), [], ty="int32x64"),
            ),
            "unknown",
        ),
    ],
)
@pytest.mark.pto
def test_marked_register_array_store_rejects_non_data_rhs(make_rhs, kind_name):
    regs = _marked_array_buffer()
    body = ir.SeqStmt(
        [
            _marked_array_allocation(regs),
            ir.TensorStore(regs, [0], make_rhs()),
        ]
    )
    _expect_error(
        f"PTO VMI register array store requires a VMI data RHS; got {kind_name}",
        lambda: _raw_source(body),
    )


@pytest.mark.pto
def test_marked_register_array_store_rejects_an_ordinary_vector_rhs():
    regs = _marked_array_buffer()
    plain = tirx.Var("plain_regs", tirx.TensorType((2,), "int32x64", scope="local"))
    body = ir.SeqStmt(
        [
            ir.Bind(plain, ir.Call(_Op("tirx.alloc_tensor"), [], ty_args=[plain.ty], ty=plain.ty)),
            _marked_array_allocation(regs),
            ir.TensorStore(regs, [0], ir.TensorLoad(plain, [0])),
        ]
    )
    _expect_error(
        "PTO VMI register array store requires a VMI data RHS; got other vector",
        lambda: _raw_source(body),
    )


@pytest.mark.pto
def test_marked_register_array_cannot_be_used_as_an_address():
    regs = _marked_array_buffer()
    body = ir.SeqStmt(
        [
            _marked_array_allocation(regs),
            ir.Evaluate(tirx.address_of(ir.TensorLoad(regs, [0]))),
        ]
    )
    _expect_error(
        "PTO VMI register array `regs` cannot be used as a memory address",
        lambda: _raw_source(body),
    )


@pytest.mark.pto
def test_marked_register_array_requires_constant_indices():
    regs = _marked_array_buffer()
    index = ir.Var("i", "int32")
    store_body = ir.SeqStmt(
        [
            _marked_array_allocation(regs),
            ir.TensorStore(regs, [index], _vmi_producer("int32x64")),
        ]
    )
    _expect_error(
        "PTO VMI local register buffer `regs` requires a compile-time constant index",
        lambda: _raw_source(store_body),
    )

    load_body = ir.SeqStmt(
        [
            _marked_array_allocation(regs),
            ir.Evaluate(_vbrc(ir.TensorLoad(regs, [index]), group=64)),
        ]
    )
    _expect_error(
        "PTO VMI local register buffer `regs` requires a compile-time constant index",
        lambda: _raw_source(load_body),
    )


@pytest.mark.pto
def test_marked_register_array_cannot_use_simt_backing():
    regs = _marked_array_buffer()
    simt_body = ir.SeqStmt(
        [
            _marked_array_allocation(regs),
            ir.Evaluate(ir.IntImm("int32", 0)),
        ]
    )
    body = ir.RegionStmt(_Op("tl.code_block"), [], [], ir.DictAttrs({"tl.block_name": "SIMT_VF"}), simt_body, [])
    _expect_error(
        "PTO VMI register array `regs` cannot use SIMT local backing",
        lambda: _raw_source(body),
    )


@pytest.mark.pto
def test_vmi_allocation_table_resets_between_functions():
    regs = _marked_array_buffer()
    plain_other = tirx.Var("plain_other", tirx.TensorType((2,), "int32x64", scope="local"))
    array_body = ir.SeqStmt(
        [
            _marked_array_allocation(regs),
            ir.TensorStore(regs, [0], _vmi_producer("int32x64")),
        ]
    )
    plain_body = ir.SeqStmt(
        [
            ir.Bind(regs, ir.Call(_Op("tirx.alloc_tensor"), [], ty_args=[regs.ty], ty=regs.ty)),
            ir.Bind(plain_other, ir.Call(_Op("tirx.alloc_tensor"), [], ty_args=[plain_other.ty], ty=plain_other.ty)),
            ir.TensorStore(regs, [1], ir.TensorLoad(plain_other, [0])),
        ]
    )
    target = _target()
    array_fn = tirx.Function([], array_body, None, ir.DictAttrs({"global_symbol": "a_array_fn", "target": target}))
    plain_fn = tirx.Function([], plain_body, None, ir.DictAttrs({"global_symbol": "b_plain_fn", "target": target}))
    module = tvm_tirx.IRModule(
        {
            ir.GlobalVar("a_array_fn"): array_fn,
            ir.GlobalVar("b_plain_fn"): plain_fn,
        }
    )
    source = _source_of(module)
    array_section = _function_section(source, "a_array_fn")
    plain_section = _function_section(source, "b_plain_fn")
    assert "regs_tl_slot_0 = pto.vmi.vcmax()" in array_section
    # The unmarked allocation in the next function reuses the same TensorVar and
    # must not inherit the register-array category from the first function.
    assert "regs_tl_slot_1 = plain_other_tl_slot_0" in plain_section


def _plain_array_buffer(shape=(2,), dtype="int32x64", name="plain_regs"):
    return tirx.Var(name, tirx.TensorType(shape, dtype, scope="local"))


@pytest.mark.parametrize(
    ("make_rhs", "kind_name"),
    [
        (lambda: _vmi_producer("int32x64"), "VMI data"),
        (lambda: ir.Call(_Op("tl.vmi.vintlv"), [], ty="int32x64"), "VMI pair"),
        (lambda: _unknown_vmi_call(), "unknown"),
        (
            lambda: prim.Add(
                ir.Call(_Op("tl.vmi.vcmax"), [], ty="int32x64"),
                ir.Call(_Op("tl.vmi.vcmax"), [], ty="int32x64"),
            ),
            "unknown",
        ),
    ],
)
@pytest.mark.pto
def test_ordinary_register_array_store_rejects_vmi_values(make_rhs, kind_name):
    array = _plain_array_buffer()
    body = ir.SeqStmt(
        [
            ir.Bind(array, ir.Call(_Op("tirx.alloc_tensor"), [], ty_args=[array.ty], ty=array.ty)),
            ir.TensorStore(array, [0], make_rhs()),
        ]
    )
    _expect_error(
        f"PTO ordinary vector register array store requires an ordinary vector RHS; got {kind_name}",
        lambda: _raw_source(body),
    )


@pytest.mark.pto
def test_ordinary_register_array_store_rejects_vmi_aliases():
    array = _plain_array_buffer()
    producer = ir.Call(_Op("tl.vmi.vcmax"), [], ty="int32x64")
    alias = ir.Var("vmi_alias", "int32x64")
    bind_body = ir.SeqStmt(
        [
            ir.Bind(array, ir.Call(_Op("tirx.alloc_tensor"), [], ty_args=[array.ty], ty=array.ty)),
            ir.Bind(alias, producer),
            ir.TensorStore(array, [0], alias),
        ]
    )
    _expect_error(
        "PTO ordinary vector register array store requires an ordinary vector RHS; got VMI data",
        lambda: _raw_source(bind_body),
    )

    let_var = ir.Var("vmi_let", "int32x64")
    let_body = ir.SeqStmt(
        [
            ir.Bind(array, ir.Call(_Op("tirx.alloc_tensor"), [], ty_args=[array.ty], ty=array.ty)),
            ir.TensorStore(
                array,
                [0],
                tirx.Let(
                    let_var,
                    ir.Call(_Op("tl.vmi.vcmax"), [], ty="int32x64"),
                    let_var,
                ),
            ),
        ]
    )
    _expect_error(
        "PTO ordinary vector register array store requires an ordinary vector RHS; got VMI data",
        lambda: _raw_source(let_body),
    )


@pytest.mark.pto
def test_ordinary_register_array_store_keeps_its_ordinary_vector_route():
    array = _plain_array_buffer()
    body = ir.SeqStmt(
        [
            ir.Bind(array, ir.Call(_Op("tirx.alloc_tensor"), [], ty_args=[array.ty], ty=array.ty)),
            ir.TensorStore(array, [1], ir.TensorLoad(array, [0])),
        ]
    )
    source = _raw_source(body)
    assert "plain_regs_tl_slot_0 = None" in source
    assert "plain_regs_tl_slot_1 = plain_regs_tl_slot_0" in source


@pytest.mark.pto
def test_plain_local_var_and_local_fragment_stores_keep_their_routes():
    slot = tirx.Var("plain", tirx.TensorType((1,), "int32", scope="local.var"))
    body = ir.SeqStmt(
        [
            ir.Bind(slot, ir.Call(_Op("tirx.alloc_tensor"), [], ty_args=[slot.ty], ty=slot.ty)),
            ir.TensorStore(slot, [0], ir.IntImm("int32", 5)),
        ]
    )
    assert "plain = pto.const(5, dtype=pto.si32)" in _raw_source(body)

    # Regression test: ptodsl's pto.const(...) rejects Python bool literals
    # (True/False). Both local.var initializers (kLocalVarInit) and scalar
    # stores with bool IntImm must emit 0/1 instead of False/True.
    cond_slot = tirx.Var("__cond_0", tirx.TensorType((1,), "int8", scope="local.var"))
    bool_slot = tirx.Var("flag", tirx.TensorType((1,), "bool", scope="local.var"))
    cond_body = ir.SeqStmt(
        [
            ir.Bind(
                cond_slot,
                ir.Call(
                    _Op("tirx.alloc_tensor"),
                    [],
                    attrs=ir.DictAttrs({"tl.local_var_init": ir.IntImm("bool", 0)}),
                    ty_args=[cond_slot.ty],
                    ty=cond_slot.ty,
                ),
            ),
            ir.Bind(
                bool_slot,
                ir.Call(
                    _Op("tirx.alloc_tensor"),
                    [],
                    attrs=ir.DictAttrs({"tl.local_var_init": ir.IntImm("bool", 0)}),
                    ty_args=[bool_slot.ty],
                    ty=bool_slot.ty,
                ),
            ),
            ir.TensorStore(bool_slot, [0], ir.IntImm("bool", 1)),
        ]
    )
    cond_src = _raw_source(cond_body)
    assert "pto.const(False" not in cond_src, cond_src
    assert "pto.const(True" not in cond_src, cond_src
    assert "tl_cond_0 = pto.const(0, dtype=pto.si8)" in cond_src, cond_src
    assert "flag = pto.const(0, dtype=pto.i1)" in cond_src, cond_src
    assert "flag = pto.const(1, dtype=pto.i1)" in cond_src, cond_src

    frag = tirx.Var("frag", tirx.TensorType((2,), "int32x64", scope="local.fragment"))
    body = ir.SeqStmt(
        [
            ir.Bind(frag, ir.Call(_Op("tirx.alloc_tensor"), [], ty_args=[frag.ty], ty=frag.ty)),
            ir.TensorStore(frag, [1], ir.TensorLoad(frag, [0])),
        ]
    )
    source = _raw_source(body)
    assert "frag_tl_slot_1 = frag_tl_slot_0" in source


# ---------------------------------------------------------------------------
# C. Aliases, Let scoping, Var identity, per-function reset, cycles
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_multi_level_alias_chain_keeps_vmi_data():
    artifact, _, fn = _device_fn(_reduce_broadcast("int32", "vcmax"))
    source = _codegen_device_fn(artifact, _alias_chain_source(fn))
    assert "alias_a = r" in source or re.search(r"alias_a = \w+", source)
    assert re.search(r"alias_b = alias_a", source)
    assert _expr(_one(source, "pto.vmi.vbrc(")) == ("pto.vmi.vbrc(alias_b, group=1, size=128)")
    assert source.count("pto.vmi.vcmax(") == 1


@pytest.mark.pto
def test_direct_nested_producer_call_keeps_vmi_data():
    artifact, _, fn = _device_fn(_reduce_broadcast("int32", "vcmax"))
    source = _codegen_device_fn(artifact, _direct_call_source(fn))
    vbrc_line = _one(source, "pto.vmi.vbrc(")
    assert "pto.vmi.vbrc(pto.vmi.vcmax(" in vbrc_line
    assert vbrc_line.endswith(", group=1, size=128)")
    assert source.count("pto.vmi.vcmax(") == 1


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.pto
def test_let_source_is_query_local_and_producer_runs_once(nested):
    artifact, _, fn = _device_fn(_reduce_broadcast("int32", "vcmax"))
    source = _codegen_device_fn(artifact, _let_source(fn, nested=nested))
    vbrc_line = _one(source, "pto.vmi.vbrc(")
    if nested:
        assert "(lambda let_t: (lambda let_u: let_u)(let_t))(pto.vmi.vcmax(" in vbrc_line
    else:
        assert "(lambda let_t: let_t)(pto.vmi.vcmax(" in vbrc_line
    assert vbrc_line.endswith(", group=1, size=128)")
    assert "pto.cast(" not in vbrc_line
    assert source.count("pto.vmi.vcmax(") == 1


@pytest.mark.pto
def test_same_named_different_vars_are_not_conflated():
    artifact, _, fn = _device_fn(_reduce_broadcast("int32", "vcmax"))
    call = _find_vbrc_call(fn)
    source_var = call.args[0]
    same_name = ir.Var(source_var.name, source_var.ty)

    def preorder(node):
        if isinstance(node.value, ir.Call) and getattr(node.value.op, "name", "") == "tl.vmi.vbrc":
            second = ir.Call(
                _Op("tl.vmi.vbrc"),
                [same_name],
                attrs={"size": 128},
                ty="int32x128",
            )
            return ir.SeqStmt(
                [
                    node,
                    ir.Bind(same_name, ir.IntImm("int32", 5)),
                    ir.Evaluate(second),
                ]
            )
        return node

    source = _codegen_device_fn(artifact, _transform(fn, preorder))
    vbrc_lines = _lines(source, "pto.vmi.vbrc(")
    assert len(vbrc_lines) == 2
    assert re.search(r"pto\.vmi\.vbrc\(\w+, group=1, size=128\)", vbrc_lines[0])
    assert "group" not in vbrc_lines[1]
    # The same-named scalar Var is bridged independently of the VMI data Var,
    # proving the table is keyed by Var identity, not name.  The printer
    # disambiguates the duplicate Python name (r vs r_1).
    assert re.search(
        rf"pto\.vmi\.vbrc\(pto\.cast\({source_var.name}_\d+, pto\.i32\), size=128\)",
        vbrc_lines[1],
    ), vbrc_lines[1]


def _two_function_reset_module(order):
    """One codegen run with the same Var defined in one function and used as a
    true scalar parameter in another.  Function names select the generation
    order (the module map is name-ordered), so both orders are covered without
    relying on insertion order."""
    artifact_a, _, fn_a = _device_fn(_reduce_broadcast("int32", "vcmax"))
    shared = ir.Var("shared_reset", "int32")

    call_a = _find_vbrc_call(fn_a)
    old_a = call_a.args[0]

    def preorder_a(node):
        if node.var.same_as(old_a):
            return ir.Bind(shared, node.value)
        if isinstance(node.value, ir.Call):
            value = node.value
            if getattr(value.op, "name", "") == "tl.vmi.vbrc" and value.args[0].same_as(old_a):
                return ir.Bind(
                    node.var,
                    ir.Call(
                        value.op,
                        [shared, *value.args[1:]],
                        attrs=value.attrs,
                        ty_args=value.ty_args,
                        loc=value.loc,
                        ty=value.ty,
                    ),
                )
        return node

    fn_a = fn_a.with_body(tvm_ffi.structural_map(fn_a.body, (ir.Bind, preorder_a)))

    # The SAME Var object is an ordinary scalar parameter here: no Bind, no VMI
    # producer.  A leaked definition table would misclassify it as VMI data.
    scalar_vbrc = ir.Call(_Op("tl.vmi.vbrc"), [shared], attrs={"size": 128}, ty="int32x128")

    if order == "vmi-first":
        vmi_name, scalar_name = "a_vmi_fn", "b_scalar_fn"
    else:
        vmi_name, scalar_name = "b_vmi_fn", "a_scalar_fn"
    target = _target()
    fn_a = fn_a.with_attr("global_symbol", vmi_name).with_attr("target", target)
    fn_b = tirx.Function([shared], ir.Evaluate(scalar_vbrc), None, ir.DictAttrs({"global_symbol": scalar_name, "target": target}))
    vmi_entry = (ir.GlobalVar(vmi_name), fn_a)
    scalar_entry = (ir.GlobalVar(scalar_name), fn_b)
    entries = [vmi_entry, scalar_entry]
    if order == "scalar-first":
        entries.reverse()
    module = tirx.transform.BindTarget(target)(tvm_tirx.IRModule(dict(entries)))
    module = tilelang.transform.LowerIntrin()(module)
    module = tilelang.transform.HoistBroadcastValues()(module)
    return _source_of(module), vmi_name, scalar_name


def _function_section(source, name):
    start = source.index(f"def {name}(")
    end = source.find("def ", start + 1)
    return source[start : end if end != -1 else len(source)]


@pytest.mark.pto
def test_same_var_across_two_functions_resets_definition_table():
    observed_orders = []
    for order in ("vmi-first", "scalar-first"):
        source, vmi_name, scalar_name = _two_function_reset_module(order)
        section_vmi = _function_section(source, vmi_name)
        section_scalar = _function_section(source, scalar_name)
        assert "pto.vmi.vbrc(shared_reset, group=1, size=128)" in section_vmi
        assert "pto.cast(shared_reset" not in section_vmi
        assert "pto.vmi.vbrc(pto.cast(shared_reset, pto.i32), size=128)" in section_scalar
        assert "pto.vmi.vbrc(shared_reset, group=1" not in section_scalar
        observed_orders.append("vmi-first" if source.index(f"def {vmi_name}(") < source.index(f"def {scalar_name}(") else "scalar-first")
    assert sorted(observed_orders) == ["scalar-first", "vmi-first"]


@pytest.mark.pto
def test_definition_cycle_is_detected():
    x = ir.Var("cycle_x", "int32")
    body = ir.SeqStmt(
        [
            ir.Bind(x, prim.Add(x, ir.IntImm("int32", 1))),
            ir.Evaluate(_vbrc(x, group=None)),
        ]
    )
    _expect_error("PTO SSA definition cycle detected", lambda: _raw_source(body))


# ---------------------------------------------------------------------------
# D. Unknown-origin propagation and diagnosis
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_registered_unknown_vmi_op_through_alias_stays_unknown():
    unknown = ir.Var("unknown_x", "int32")
    alias = ir.Var("unknown_alias", "int32")
    body = ir.SeqStmt(
        [
            ir.Bind(unknown, ir.Call(_unknown_vmi_op(), [], ty="int32")),
            ir.Bind(alias, unknown),
            ir.Evaluate(_vbrc(alias, group=None)),
        ]
    )
    _expect_error("cannot broadcast unknown (T.int32, lanes=1)", lambda: _raw_source(body))


@pytest.mark.pto
def test_unknown_vmi_origin_diagnosed_at_vci():
    x = ir.Var("x", "int32")
    alias = ir.Var("alias", "int32")
    body = ir.SeqStmt(
        [
            ir.Bind(x, ir.Call(_Op("tl.vmi.vcmax"), [], ty="int32")),
            ir.Bind(alias, x),
            ir.Evaluate(
                ir.Call(
                    _Op("tl.vmi.vci"),
                    [prim.Cast("float32", alias)],
                    attrs={"size": 128},
                    ty="int32x128",
                )
            ),
        ]
    )
    _expect_error("tl.vmi.vci base expects a scalar; got unknown", lambda: _raw_source(body))


# ---------------------------------------------------------------------------
# E. Registered producer return-contract matrix
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("op_name", VMI_DATA_OPS)
@pytest.mark.pto
def test_registered_vmi_data_producer_never_enters_scalar_bridge(op_name):
    producer, params = _vmi_data_producer(op_name)
    if op_name == "vgather":
        # The gather printer requires a real access-pointer operand and the
        # function-signature printer cannot emit a synthetic handle parameter.
        # The return contract is asserted through pair_get's source validation,
        # which classifies the gather result before printing it (free variables
        # are only rendered by the TIR printer in the diagnostic): it must be
        # VMI data, not scalar/unknown.
        get = ir.Call(_Op("tl.vmi.pair_get"), [producer, ir.IntImm("int32", 0)], ty="int32")
        _expect_error(
            "tl.vmi.pair_get source must be a VMI pair; got VMI data",
            lambda: _raw_source(ir.Evaluate(get)),
        )
        return
    source = _raw_source(ir.Evaluate(_vbrc(producer)), params)
    vbrc_line = _one(source, "pto.vmi.vbrc(")
    assert "pto.cast(" not in vbrc_line
    assert vbrc_line.endswith(", group=1, size=128)")


@pytest.mark.pto
def test_vload_lane1_is_vmi_data():
    producer = ir.Call(_Op("tl.vmi.vload"), [], ty="int32")
    source = _raw_source(ir.Evaluate(_vbrc(producer)))
    assert "pto.cast(" not in _one(source, "pto.vmi.vbrc(")


@pytest.mark.parametrize("op_name", VMI_MASK_OPS)
@pytest.mark.pto
def test_vmi_mask_producer_is_not_broadcast_as_data(op_name):
    producer = ir.Call(_Op(f"tl.vmi.{op_name}"), [], ty="boolx128")
    _expect_error(
        "tl.vmi.vbrc with group=... requires a VMI vreg; got VMI mask",
        lambda: _raw_source(ir.Evaluate(_vbrc(producer))),
    )


@pytest.mark.parametrize("op_name", VMI_PAIR_OPS)
@pytest.mark.pto
def test_vmi_pair_producer_is_not_broadcast_as_data(op_name):
    producer = ir.Call(_Op(f"tl.vmi.{op_name}"), [], ty="int32x128")
    _expect_error(
        "tl.vmi.vbrc with group=... requires a VMI vreg; got VMI pair",
        lambda: _raw_source(ir.Evaluate(_vbrc(producer))),
    )


@pytest.mark.parametrize("op_name", VMI_VOID_OPS)
@pytest.mark.pto
def test_vmi_void_producer_is_not_broadcast_as_data(op_name):
    producer = ir.Call(_Op(f"tl.vmi.{op_name}"), [], ty="void")
    _expect_error(
        "tl.vmi.vbrc with group=... requires a VMI vreg; got void",
        lambda: _raw_source(ir.Evaluate(_vbrc(producer))),
    )


@pytest.mark.pto
def test_pair_get_returns_data_from_pair():
    pair = ir.Call(_Op("tl.vmi.vintlv"), [], ty="int32x128")
    get = ir.Call(_Op("tl.vmi.pair_get"), [pair, ir.IntImm("int32", 0)], ty="int32")
    source = _raw_source(ir.Evaluate(_vbrc(get)))
    assert _expr(_one(source, "pto.vmi.vbrc(")) == "pto.vmi.vbrc((pto.vmi.vintlv())[0], group=1, size=128)"


# ---------------------------------------------------------------------------
# F. Scalar-only consumers
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_vci_rejects_vmi_data_source():
    _expect_error(
        "tl.vmi.vci base expects a scalar; got VMI data",
        lambda: _kernel_source(_vci_from_vmi()),
    )


@pytest.mark.pto
def test_vbrc_group_rejects_true_scalar_source():
    _expect_error(
        "tl.vmi.vbrc with group=... requires a VMI vreg; got scalar",
        lambda: _raw_source(ir.Evaluate(_vbrc(ir.IntImm("int32", 0), group=1))),
    )


@pytest.mark.pto
def test_ordinary_scalar_load_after_vmi_store_stays_scalar():
    source = _kernel_source(_scalar_load_after_vmi_store())
    vbrc_line = _one(source, "pto.vmi.vbrc(")
    assert "pto.cast(" in vbrc_line
    assert "group" not in vbrc_line


@pytest.mark.pto
def test_local_var_store_rejects_vmi_data():
    _expect_error(
        "PTO local.var integer store expects a scalar; got VMI data",
        lambda: _kernel_source(_local_var_vmi_store(value_is_vmi=True)),
    )


@pytest.mark.pto
def test_local_var_store_keeps_scalar_value():
    source = _kernel_source(_local_var_vmi_store(value_is_vmi=False))
    assert "slot = pto.const(0, dtype=pto.si32)" in source
    assert re.search(r"slot = pto\.cast\(\w+, pto\.si32\)", source)
    assert "pto.cast(slot, pto.i32)" in _one(source, "pto.vmi.vbrc(")


@pytest.mark.pto
def test_select_branch_rejects_vmi_data():
    data = ir.Var("data", "int32")
    cond = ir.Var("cond", "bool")
    body = ir.SeqStmt(
        [
            ir.Bind(data, ir.Call(_Op("tl.vmi.vcmax"), [], ty="int32")),
            ir.Evaluate(prim.Select(cond, data, ir.IntImm("int32", 0))),
        ]
    )
    _expect_error(
        "PTO select branch expects a scalar; got VMI data",
        lambda: _raw_source(body, (cond,)),
    )


# ---------------------------------------------------------------------------
# G. Deep scalar expressions stay bounded
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_deep_scalar_expression_chain_is_classified_linearly():
    x = ir.Var("x", "int32")
    expr = x
    for i in range(200):
        expr = prim.Add(expr, ir.IntImm("int32", i + 1))
    source = _raw_source(ir.Evaluate(ir.Call(_Op("tl.vmi.vci"), [expr], ty="int32")), (x,))
    # The scalar bridge proves one classification of the 200-deep chain.
    assert "pto.vmi.vinterpret_cast(pto.vmi.vci(pto.cast(" in source
