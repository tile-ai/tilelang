"""VF legality is checked on source TIR, before scheduling or device lowering."""

import pytest
import tilelang.ascend.language as T
from tilelang.ascend.analysis import VFChecker
from tvm_tirx import ir, tirx
from testing.ascend._ir import copy, kernel, seq


def _vf_block(name, body, alloc_buffers=()):
    allocs = [ir.Bind(b, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[b.ty], ty=b.ty)) for b in alloc_buffers]
    body_stmts = list(body.seq) if isinstance(body, ir.SeqStmt) else [body]
    return ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": name}),
        ir.SeqStmt([*allocs, *body_stmts]),
        [],
    )


def _check(before, error=None):
    if error:
        with pytest.raises(ValueError, match=error):
            VFChecker()(before)
    else:
        ir.assert_structural_equal(VFChecker()(before), before)


@pytest.mark.parametrize(
    "vf, cast, error", [(None, False, None), (None, True, "DMA copies cannot perform type casting"), ("SIMT_VF", True, None)]
)
def test_copy_dtype_contract(vf, cast, error):
    a = tirx.Var("A", tirx.TensorType((64,), "float16"))
    ub = tirx.Var("ub", tirx.TensorType((64,), "float32" if cast else "float16", "shared.dyn"))
    body = copy(a, ub)
    if vf:
        body = _vf_block(vf, body)
    _check(kernel(body, buffers=[ub], params=[a]), error)


@pytest.mark.parametrize("vf", [None, "SIMT_VF", "SIMD_VF"])
def test_parallel_loop_requires_a_vf(vf):
    ub = tirx.Var("ub", tirx.TensorType((64,), "float32", "shared.dyn"))
    i = tirx.Var("i", "int32")
    body = ir.For(i, 0, 64, 1, ir.ForKind.PARALLEL, ir.TensorStore(ub, [i], ir.const(1, "float32")))
    if vf:
        body = _vf_block(vf, body)
    _check(kernel(body, buffers=[ub]), None if vf else "Parallel loops outside VF blocks")


@pytest.mark.parametrize("vf", ["SIMT_VF", "SIMD_VF"])
@pytest.mark.parametrize("access", ["load", "store", "copy"])
def test_global_memory_access_depends_on_vf_kind(vf, access):
    a = tirx.Var("A", tirx.TensorType((64,), "float32"))
    ub = tirx.Var("ub", tirx.TensorType((64,), "float32", "shared.dyn"))
    if access == "copy":
        body = copy(a, ub)
    elif access == "load":
        body = ir.TensorStore(ub, [0], a[0])
    else:
        body = ir.TensorStore(a, [0], ub[0])
    _check(
        kernel(_vf_block(vf, body), buffers=[ub], params=[a]),
        "SIMD_VF blocks cannot access global memory" if vf == "SIMD_VF" else None,
    )


@pytest.mark.parametrize("vf", ["SIMT_VF", "SIMD_VF"])
@pytest.mark.parametrize("outside", [False, True])
def test_local_scalar_writes_cannot_require_pointer_capture(vf, outside):
    value = tirx.Var("value", tirx.TensorType((1,), "int32", "local.var"))
    body = _vf_block(vf, ir.Evaluate(T.fill(value, 1)), alloc_buffers=[] if outside else [value])
    _check(kernel(body, buffers=[value] if outside else []), "pointer-type capture" if outside else None)


@pytest.mark.parametrize("vf, scope", [("SIMD_VF", "shared.dyn"), ("SIMT_VF", "shared.dyn"), ("SIMT_VF", "local")])
@pytest.mark.parametrize("outside", [False, True])
def test_vf_allocation_lifetime(vf, scope, outside):
    # Construct IR directly so this exercises VFChecker's scope rule rather
    # than the parser's generic immutable-variable visibility check.
    temp = tirx.Var("temp", tirx.TensorType((1,), "int32", scope))
    out = tirx.Var("out", tirx.TensorType((1,), "int32"))
    block = _vf_block(vf, ir.TensorStore(temp, [0], 1), alloc_buffers=[] if outside else [temp])
    before = kernel(seq(block, ir.TensorStore(out, [0], temp[0])), buffers=[temp] if outside else [], params=[out])
    _check(before, None if outside else "accessed outside its allocation scope")
