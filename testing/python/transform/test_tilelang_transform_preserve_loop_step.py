import pytest

import numpy as np
import tvm_ffi

import tilelang as tl
import tvm_tirx
from tvm_tirx import ir, prim, tirx


def test_lower_opaque_block_preserves_non_unit_loop_step():
    output_buffer = ir.Var("output", tirx.TensorType((6,), "int32"))
    i = ir.Var("i", "int32")
    loop = ir.For(
        i,
        1,
        6,
        ir.IntImm("int32", 2),
        ir.ForKind.DEFAULT,
        ir.SeqStmt([ir.TensorStore(output_buffer, [i], 1)]),
    )
    before = tirx.Function([output_buffer], ir.SeqStmt([loop])).with_attr("global_symbol", "main")

    mod = tl.transform.LowerOpaqueBlock()(tvm_tirx.IRModule.from_expr(before))
    executable = tvm_tirx.compile(mod["main"], target="c").jit(options=["-std=c++17"])

    output = tvm_tirx.runtime.tensor(np.zeros(6, dtype="int32"))
    executable["main"](output)

    np.testing.assert_array_equal(
        output.numpy(),
        np.array([0, 1, 0, 1, 0, 1], dtype="int32"),
    )


@pytest.mark.parametrize("rng", [(0, 6, 2), (0, 5, 2)], ids=lambda v: f"rng=({v[0]},{v[1]},{v[2]})")
@pytest.mark.parametrize("explicit", [False, True], ids=lambda v: f"explicit={v}")
def test_unroll_loop_preserves_non_unit_loop_step(rng, explicit):
    output_buffer = ir.Var("output", tirx.TensorType((8,), "int32"))
    i = ir.Var("i", "int32")
    start, stop, step = rng
    loop = ir.For(
        i,
        start,
        stop,
        ir.IntImm("int32", step),
        ir.ForKind.UNROLLED,
        ir.SeqStmt([ir.TensorStore(output_buffer, [i], i)]),
        annotations={"tirx.unroll_explicit": explicit},
    )
    before = tirx.Function([output_buffer], ir.SeqStmt([loop])).with_attr("global_symbol", "main")

    mod = tl.transform.UnrollLoop()(tvm_tirx.IRModule.from_expr(before))
    executable = tvm_tirx.compile(mod["main"], target="c").jit(options=["-std=c++17"])

    output = tvm_tirx.runtime.tensor(np.zeros(8, dtype="int32"))
    executable["main"](output)

    np.testing.assert_array_equal(
        output.numpy(),
        np.array([0, 0, 2, 0, 4, 0, 0, 0], dtype="int32"),
    )


def test_unroll_loop_preserves_empty_non_unit_loop():
    output_buffer = ir.Var("output", tirx.TensorType((1,), "int32"))
    i = ir.Var("i", "int32")
    loop = ir.For(
        i,
        0,
        0,
        ir.IntImm("int32", 2),
        ir.ForKind.UNROLLED,
        ir.SeqStmt([ir.TensorStore(output_buffer, [0], 1)]),
        annotations={"tirx.unroll_explicit": True},
    )
    before = tirx.Function([output_buffer], ir.SeqStmt([loop])).with_attr("global_symbol", "main")

    mod = tl.transform.UnrollLoop()(tvm_tirx.IRModule.from_expr(before))
    executable = tvm_tirx.compile(mod["main"], target="c").jit(options=["-std=c++17"])

    output = tvm_tirx.runtime.tensor(np.zeros(1, dtype="int32"))
    executable["main"](output)

    np.testing.assert_array_equal(output.numpy(), np.zeros(1, dtype="int32"))


def _build_loop_source(backend, start, stop, step, kind, unroll_factor=None, lexical_scope=False):
    i = ir.Var("i", "int32")
    output = ir.Var("output", tirx.TensorType((32,), "int32"))
    body = ir.SeqStmt([ir.TensorStore(output, [i], i)])
    if lexical_scope:
        body = ir.SeqStmt([ir.RegionStmt(ir.Op.get("tl.lexical_alloc_scope"), [], [], None, body)])
    # Construct raw For IR because TileLang's frontend normalizes loop steps.
    loop_step = 1 if step is None else step
    annos = {"pragma_unroll_factor": unroll_factor} if unroll_factor is not None else None
    body = ir.For(i, start, stop, loop_step, kind, body, annotations=annos)
    params = [output]
    params.extend(tirx.analysis.undefined_vars(body, params))
    func = tirx.Function(params, ir.SeqStmt([body]))
    func = func.with_attr("global_symbol", "loop_step")
    func = func.with_attr("calling_conv", ir.CallingConv.DEVICE_KERNEL_LAUNCH)
    mod = tvm_tirx.IRModule({"loop_step": func})
    build = tvm_ffi.get_global_func(f"target.build.tilelang_{backend}_without_compile", allow_missing=True)
    if build is None:
        pytest.skip(f"TileLang was built without the {backend} code generator")
    target_config = {"kind": "cuda", "arch": "sm_80"} if backend == "cuda" else {"kind": "rocm", "mcpu": "gfx942"}
    return build(mod, tvm_tirx.target.Target(target_config)).inspect_source()


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("kind", [ir.ForKind.DEFAULT, ir.ForKind.UNROLLED])
@pytest.mark.parametrize(
    "start, stop, step",
    [(0, 8, None), (0, 8, 1), (0, 8, 2), (3, 13, 3)],
)
def test_loop_step_codegen(backend, start, stop, step, kind):
    source = _build_loop_source(backend, start, stop, step, kind)

    increment = "++i" if (step is None or step == 1) else f"i += {step}"
    assert f"for (int i = {start}; i < {stop}; {increment}) {{" in source
    assert ("#pragma unroll\n" in source) == (kind == ir.ForKind.UNROLLED)


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("start", [0, 3])
def test_loop_codegen_simplifies_expressions(backend, start):
    n = ir.Var("n", "int32")
    minimum = prim.Add(ir.IntImm("int32", start), ir.IntImm("int32", 0))
    stop = prim.Add(n, ir.IntImm("int32", 0))
    step = prim.Add(ir.IntImm("int32", 1), ir.IntImm("int32", 1))
    source = _build_loop_source(backend, minimum, stop, step, ir.ForKind.DEFAULT)

    assert f"for (int i = {start}; i < n; i += 2) {{" in source


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("kind", [ir.ForKind.DEFAULT, ir.ForKind.UNROLLED])
def test_symbolic_loop_step_codegen(backend, kind):
    step = ir.Var("step", "int32")
    source = _build_loop_source(backend, 3, 13, step, kind)

    assert "for (int i = 3; i < 13; i += step) {" in source


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_loop_step_preserves_lexical_scope(backend):
    source = _build_loop_source(backend, 3, 13, 3, ir.ForKind.UNROLLED, lexical_scope=True)

    assert "#pragma unroll\n  for (int i = 3; i < 13; i += 3) {\n    output[i] = i;\n  }" in source


def test_cuda_loop_step_preserves_unroll_factor():
    source = _build_loop_source("cuda", 3, 13, 3, ir.ForKind.UNROLLED, unroll_factor=2)

    assert "#pragma unroll 2\n  for (int i = 3; i < 13; i += 3) {\n    output[i] = i;\n  }" in source
