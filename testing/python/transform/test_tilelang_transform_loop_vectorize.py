import pytest
import tvm_ffi

import tilelang as tl
import tilelang.language as T
from tilelang.language.proxy import _make_tile_layout
import tilelang.testing
import tvm_tirx
from tvm_tirx import ir, prim, tirx


_TARGET = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_80"})
_SM89_TARGET = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_89"})
_SM90_TARGET = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_90"})


def _run_layout_inference(func):
    mod = tvm_tirx.IRModule({"main": func})
    mod = tirx.transform.BindTarget(_TARGET)(mod)
    mod = tl.transform.MaterializeKernelLaunch()(mod)
    return tl.transform.LayoutInference()(mod)


def _run_vectorized_loop_legalizer(func):
    mod = tvm_tirx.IRModule({"main": func})
    mod = tirx.transform.BindTarget(_TARGET)(mod)
    return tl.transform.LegalizeVectorizedLoop()(mod)


def _run_vectorize_loop(func, target=_SM90_TARGET):
    mod = tvm_tirx.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tirx.transform.BindTarget(target)(mod)
    mod = tl.transform.FlattenBuffer()(mod)
    mod = tl.transform.VectorizeLoop()(mod)
    return tl.transform.LowerAccessPtr()(mod)


@tilelang.testing.requires_cuda
def test_nested_vectorized_loop_uses_inner_min():
    a = ir.Var("A", tirx.TensorType((16,), "int32", scope="global"))
    b = ir.Var("B", tirx.TensorType((16,), "int32", scope="global"))
    outer, inner = ir.Var("j", "int32"), ir.Var("i", "int32")
    index = outer * 8 + inner
    body = ir.TensorStore(b, [index], ir.TensorLoad(a, [index]) + 1)
    inner_loop = ir.For(inner, 2, 6, 1, ir.ForKind.DEFAULT, ir.SeqStmt([body]))
    main = tirx.Function(
        [a, b],
        ir.SeqStmt([ir.For(outer, 0, 2, 1, ir.ForKind.VECTORIZED, ir.SeqStmt([inner_loop]))]),
        ir.PrimType("void"),
        ir.DictAttrs({"global_symbol": "main"}),
    )

    transformed = _run_vectorized_loop_legalizer(main)
    assert _vectorized_extents(transformed["main"]) == [2]
    assert not _undefined_local_vars(transformed["main"])


def _atomic_op_names(func):
    names = []

    def collect(node):
        if isinstance(node, ir.Call) and isinstance(node.op, ir.Op) and node.op.name.startswith("tl.atomic_add"):
            names.append(node.op.name)

    tvm_ffi.structural_walk(func.body, collect, order="post")
    return names


def _loop_kinds(func):
    kinds = []

    def collect(node):
        if isinstance(node, ir.For):
            kinds.append(node.kind)

    tvm_ffi.structural_walk(func.body, collect, order="post")
    return kinds


def _undefined_local_vars(func):
    return tirx.analysis.undefined_vars(func.body, list(func.params))


def test_fp32_shared_atomic_stays_scalar_on_sm90():
    @T.prim_func
    def main(A: T.Tensor((4,), T.float32)):
        shared = T.alloc_shared((4,), "float32", scope="shared")
        for i in T.vectorized(4):
            T.atomic_add(shared[i], A[i])

    transformed = _run_vectorize_loop(main)

    assert _atomic_op_names(transformed["main"]) == ["tl.atomic_add_elem_op"]
    assert _loop_kinds(transformed["main"]) == [ir.ForKind.DEFAULT]
    assert not _undefined_local_vars(transformed["main"])


def test_fp32_atomic_stays_scalar_on_sm89():
    @T.prim_func
    def main(A: T.Tensor((4,), T.float32), output: T.Tensor((4,), T.float32)):
        for i in T.vectorized(4):
            T.atomic_add(output[i], A[i])

    transformed = _run_vectorize_loop(main, _SM89_TARGET)

    assert _atomic_op_names(transformed["main"]) == ["tl.atomic_add_elem_op"]
    assert _loop_kinds(transformed["main"]) == [ir.ForKind.DEFAULT]
    assert not _undefined_local_vars(transformed["main"])


def test_fp32_global_atomic_keeps_x4_vectorization_on_sm90():
    @T.prim_func
    def main(A: T.Tensor((4,), T.float32), output: T.Tensor((4,), T.float32)):
        for i in T.vectorized(4):
            T.atomic_add(output[i], A[i])

    transformed = _run_vectorize_loop(main)

    assert _atomic_op_names(transformed["main"]) == ["tl.atomic_addx4_elem_op"]


def test_fp16_shared_atomic_keeps_x2_vectorization_on_sm90():
    @T.prim_func
    def main(A: T.Tensor((2,), T.float16)):
        shared = T.alloc_shared((2,), "float16", scope="shared")
        for i in T.vectorized(2):
            T.atomic_add(shared[i], A[i])

    transformed = _run_vectorize_loop(main)

    assert _atomic_op_names(transformed["main"]) == ["tl.atomic_addx2_elem_op"]


def _vectorized_extents(func):
    extents = []

    def collect(node):
        if isinstance(node, ir.For) and node.kind == ir.ForKind.VECTORIZED:
            extents.append(int(node.end) - int(node.begin))

    tvm_ffi.structural_walk(func.body, collect, order="post")
    return extents


def _plan_atomic_loop(
    index, pointer_form="access_ptr", dtype="float32", scope="global", shape=(64,), strides=None, elem_offset=0, loop_min=0
):
    """Check the planner before the execution vectorizer can scalarize anything."""
    i = ir.Var("i", "int32")
    offset = ir.Var("offset", "int64")
    layout = _make_tile_layout(shape, strides, elem_offset if elem_offset != 0 else None)
    source = ir.Var("source", tirx.TensorType((8,), dtype, scope="global"))
    output = ir.Var("output", tirx.TensorType(shape, dtype, scope=scope or "global", layout=layout))
    indices = index(i, offset)
    if not isinstance(indices, list):
        indices = [indices]
    load = ir.TensorLoad(output, indices)
    if pointer_form == "access_ptr":
        ptr = ir.Call(ir.Op.get("tl.access_ptr"), [load, ir.IntImm("int32", 1), ir.IntImm("int32", 3)], ty=output.data.ty)
    elif pointer_form == "address_of":
        ptr = tirx.address_of(load)
    else:
        assert len(indices) == 1
        elem_bytes = tvm_ffi.dtype(dtype).bits // 8
        idx0 = indices[0]
        if isinstance(idx0, int):
            byte_offset = ir.IntImm("int32", idx0 * elem_bytes)
        else:
            byte_offset = idx0 * ir.IntImm(idx0.ty.dtype, elem_bytes)
        base = tirx.ptr_byte_offset(output.data, byte_offset, ty=output.data.ty)
        ptr = ir.Call(ir.Op.get("tl.access_ptr"), [base, ir.IntImm("int32", 1), ir.IntImm("int32", 3)], ty=output.data.ty)
    atomic = T.call_intrin("handle", "tl.atomic_add_elem_op", ptr, ir.TensorLoad(source, [i - loop_min]), 0)
    body = ir.For(i, loop_min, loop_min + 8, 1, ir.ForKind.VECTORIZED, ir.SeqStmt([ir.Evaluate(atomic)]))
    func = tirx.Function([source, output, offset], ir.SeqStmt([body]), ir.PrimType("void"), ir.DictAttrs({"global_symbol": "main"}))
    return tvm_tirx.IRModule({"main": func})


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("pointer_form", ["access_ptr", "address_of", "ptr_byte_offset"])
@pytest.mark.parametrize(
    "loop_min,index,width",
    [(2, lambda i, _: i, 2), (-2, lambda i, _: i + 2, 4)],
)
def test_atomic_plan_uses_loop_min(loop_min, index, width, pointer_form):
    mod = _plan_atomic_loop(index, pointer_form, loop_min=loop_min)
    mod = tirx.transform.BindTarget(_SM90_TARGET)(mod)
    planned = tl.transform.LegalizeVectorizedLoop()(mod)
    assert _vectorized_extents(planned["main"]) == [width]
    lowered = tl.transform.FlattenBuffer()(planned)
    emitted = tl.transform.LowerAccessPtr()(tl.transform.VectorizeLoop()(lowered))
    assert _atomic_op_names(emitted["main"]) == [f"tl.atomic_addx{width}_elem_op"]
    assert not _undefined_local_vars(emitted["main"])


@pytest.mark.parametrize("access", ["broadcast", "condition"])
def test_vector_group_boundary_is_relative_to_min(access):
    a = ir.Var("A", tirx.TensorType((2,), "int32", scope="global"))
    b = ir.Var("B", tirx.TensorType((4,), "int32", scope="global"))
    i = ir.Var("i", "int32")
    if access == "broadcast":
        body = ir.TensorStore(b, [i - 2], ir.TensorLoad(a, [prim.floordiv(i, 4)]))
    else:
        body = ir.If(prim.floordiv(i, 4) == 0, ir.SeqStmt([ir.TensorStore(b, [i - 2], i)]), None)
    func = tirx.Function(
        [a, b],
        ir.SeqStmt([ir.For(i, 2, 6, 1, ir.ForKind.VECTORIZED, ir.SeqStmt([body]))]),
        ir.PrimType("void"),
        ir.DictAttrs({"global_symbol": "main"}),
    )
    mod = tirx.transform.BindTarget(tvm_tirx.target.Target("c"))(tvm_tirx.IRModule.from_expr(func))
    planned = tl.transform.LegalizeVectorizedLoop()(mod)
    # At width 4 the lane values of i // 4 are [0, 0, 1, 1], not uniform.
    assert _vectorized_extents(planned["main"]) == [2]


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("pointer_form", ["access_ptr", "address_of", "ptr_byte_offset"])
@pytest.mark.parametrize(
    "index,width",
    [
        pytest.param(lambda i, _: i, 4, id="contiguous"),
        pytest.param(lambda i, _: i + 2, 2, id="two-aligned"),
        pytest.param(lambda i, _: i // 2, 1, id="repeated"),
        pytest.param(lambda i, _: (i // 2) * 2, 1, id="repeated-aligned"),
        pytest.param(lambda i, _: (i // 2) * 2 + 1, 1, id="repeated-odd"),
        pytest.param(lambda i, _: 0, 1, id="constant"),
        pytest.param(lambda i, _: i * 2, 1, id="strided"),
        pytest.param(lambda i, _: i % 2, 2, id="periodic"),
        pytest.param(lambda i, _: i // 4 * 6 + i % 4, 2, id="later-group-two-aligned"),
        pytest.param(lambda i, _: i // 4 * 5 + i % 4, 1, id="later-group-unaligned"),
        pytest.param(lambda i, offset: offset * 4 + i.astype("int64"), 4, id="dynamic-int64"),
        pytest.param(lambda i, offset: offset + i.astype("int64"), 1, id="unknown-alignment"),
    ],
)
def test_atomic_destination_width_is_planned(index, width, pointer_form):
    mod = _plan_atomic_loop(index, pointer_form)
    mod = tirx.transform.BindTarget(_SM90_TARGET)(mod)
    planned = tl.transform.LegalizeVectorizedLoop()(mod)
    assert _vectorized_extents(planned["main"]) == ([width] if width > 1 else [])
    lowered = tl.transform.FlattenBuffer()(planned)
    emitted = tl.transform.LowerAccessPtr()(tl.transform.VectorizeLoop()(lowered))
    op = f"tl.atomic_addx{width}_elem_op" if width > 1 else "tl.atomic_add_elem_op"
    assert _atomic_op_names(emitted["main"]) == [op]
    assert not _undefined_local_vars(emitted["main"])


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("pointer_form", ["access_ptr", "address_of", "ptr_byte_offset"])
@pytest.mark.parametrize(
    "dtype,scope,target,width",
    [
        ("float32", "global", _SM90_TARGET, 4),
        ("float32", "", _SM90_TARGET, 4),
        ("float32", "shared", _SM90_TARGET, 1),
        ("float32", "global", _SM89_TARGET, 1),
        ("float16", "global", _SM90_TARGET, 2),
        ("float16", "shared", _SM90_TARGET, 2),
        ("bfloat16", "global", _SM90_TARGET, 2),
    ],
)
def test_atomic_capability_limits_the_plan(dtype, scope, target, width, pointer_form):
    mod = _plan_atomic_loop(lambda i, _: i, pointer_form=pointer_form, dtype=dtype, scope=scope)
    mod = tirx.transform.BindTarget(target)(mod)
    planned = tl.transform.LegalizeVectorizedLoop()(mod)
    assert _vectorized_extents(planned["main"]) == ([width] if width > 1 else [])
    lowered = tl.transform.FlattenBuffer()(planned)
    emitted = tl.transform.LowerAccessPtr()(tl.transform.VectorizeLoop()(lowered))
    op = f"tl.atomic_addx{width}_elem_op" if width > 1 else "tl.atomic_add_elem_op"
    assert _atomic_op_names(emitted["main"]) == [op]


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("strides,elem_offset,width", [(None, 0, 4), ((4, 2), 0, 1), (None, 2, 2)])
def test_atomic_plan_uses_physical_offset(strides, elem_offset, width):
    mod = _plan_atomic_loop(lambda i, _: [i // 2, i % 2], shape=(4, 2), strides=strides, elem_offset=elem_offset)
    mod = tirx.transform.BindTarget(_SM90_TARGET)(mod)
    planned = tl.transform.LegalizeVectorizedLoop()(mod)
    assert _vectorized_extents(planned["main"]) == ([width] if width > 1 else [])


@pytest.mark.parametrize("access_kind", ["load", "store", "implicit-row-stride"])
def test_large_int32_affine_index_does_not_abort_layout_inference(access_kind):
    """Regression for issue #3027's host-side vectorization analysis ICE."""
    extent = 4
    stride = 600_000_000

    if access_kind == "load":

        @T.prim_func
        def main(
            A: T.Tensor((2_000_000_000,), T.float32),
            output: T.Tensor((extent,), T.float32),
        ):
            with T.Kernel(1, threads=extent):
                for i in T.Parallel(extent):
                    output[i] = A[i * stride]

    elif access_kind == "store":

        @T.prim_func
        def main(
            A: T.Tensor((extent,), T.float32),
            output: T.Tensor((2_000_000_000,), T.float32),
        ):
            with T.Kernel(1, threads=extent):
                for i in T.Parallel(extent):
                    output[i * stride] = A[i]

    else:

        @T.prim_func
        def main(
            A: T.Tensor((extent, stride), T.float32),
            output: T.Tensor((extent,), T.float32),
        ):
            with T.Kernel(1, threads=extent):
                for i in T.Parallel(extent):
                    output[i] = A[i, 0]

    _run_layout_inference(main)


@pytest.mark.parametrize("extent", [4, 8])
def test_large_int32_affine_index_with_bounded_residual_does_not_abort(extent):
    """The final index fits int32 even though canonical coefficients do not."""
    group_size = 4
    stride = 600_000_000

    @T.prim_func
    def main(
        A: T.Tensor((2_000_000_000,), T.float32),
        output: T.Tensor((extent,), T.float32),
    ):
        with T.Kernel(1, threads=extent):
            for i in T.Parallel(extent):
                output[i] = A[(i - (i // group_size) * group_size) * stride]

    _run_layout_inference(main)


def test_large_int32_bounded_residual_condition_does_not_abort():
    """Conditions must be widened before their first canonical simplification."""
    extent = 8
    group_size = 4
    stride = 600_000_000

    @T.prim_func
    def main(
        A: T.Tensor((extent,), T.float32),
        output: T.Tensor((extent,), T.float32),
    ):
        with T.Kernel(1, threads=extent):
            for i in T.Parallel(extent):
                if (i - (i // group_size) * group_size) * stride != 0:
                    output[i] = A[i]

    _run_layout_inference(main)


def test_large_int32_bounded_residual_access_ptr_does_not_abort():
    """Form 2 tl.access_ptr(ptr_byte_offset) offsets must be widened before simplification."""
    extent = 8
    group_size = 4
    stride = 600_000_000

    @T.prim_func
    def main(A: T.Tensor((2_000_000_000,), T.float32)):
        with T.Kernel(1, threads=extent):
            for i in T.Parallel(extent):
                T.evaluate(
                    T.call_intrin(
                        "float32",
                        "tl.atomic_add_elem_op",
                        ir.Call(
                            ir.Op.get("tl.access_ptr"),
                            [
                                tirx.ptr_byte_offset(
                                    A.data,
                                    (i - (i // group_size) * group_size) * stride,
                                    ty=A.data.ty,
                                ),
                                ir.IntImm("int32", 1),
                                ir.IntImm("int32", 3),
                            ],
                            ty=A.data.ty,
                        ),
                        T.float32(1),
                        T.int32(0),
                    )
                )

    _run_layout_inference(main)


def test_overflow_promotion_preserves_let_var_binding():
    """Promoted Let bodies must reference the rewritten binder."""
    extent = 4
    stride = 600_000_000
    loop_var = ir.Var("i", "int32")
    let_var = ir.Var("offset", "int32")
    input_buffer = ir.Var("A", tirx.TensorType((2_000_000_000,), "float32", scope="global"))
    output_buffer = ir.Var("output", tirx.TensorType((extent,), "float32", scope="global"))
    scaled_offset = loop_var * stride
    index = prim.Let(let_var, scaled_offset, let_var - scaled_offset)
    body = ir.TensorStore(
        output_buffer,
        [loop_var],
        ir.TensorLoad(input_buffer, [index]),
    )
    loop = ir.For(
        loop_var,
        0,
        extent,
        1,
        ir.ForKind.VECTORIZED,
        ir.SeqStmt([body]),
    )
    func = tirx.Function(
        [input_buffer, output_buffer],
        ir.SeqStmt([loop]),
        ir.PrimType("void"),
        ir.DictAttrs({"global_symbol": "main"}),
    )

    transformed = _run_vectorized_loop_legalizer(func)

    assert _vectorized_extents(transformed["main"]) == [extent]


def test_large_int32_affine_index_under_int64_cast_does_not_abort():
    """A wide cast must preserve the narrow arithmetic it encloses."""
    extent = 8
    group_size = 4
    stride = 600_000_000

    @T.prim_func
    def main(
        A: T.Tensor((2_000_000_000,), T.float32),
        output: T.Tensor((extent,), T.float32),
    ):
        with T.Kernel(1, threads=extent):
            for i in T.Parallel(extent):
                idx = T.cast(
                    (i - (i // group_size) * group_size) * stride,
                    "int64",
                )
                output[i] = A[idx]

    load_indices = []
    bindings = []

    def collect(node):
        if isinstance(node, ir.TensorLoad) and node.source.name == "A":
            load_indices.append(node.indices[0])
        elif isinstance(node, ir.Bind):
            bindings.append((node.var, node.value))

    tvm_ffi.structural_walk(main.body, collect, order="post")
    assert len(load_indices) == 1
    assert isinstance(load_indices[0], ir.Var)
    cast_values = [value for var, value in bindings if var.same_as(load_indices[0])]
    assert len(cast_values) == 1
    assert isinstance(cast_values[0], prim.Cast)
    assert str(cast_values[0].ty) == "int64"
    assert str(cast_values[0].value.ty) == "int32"

    _run_layout_inference(main)


def test_large_offset_unit_stride_remains_vectorizable():
    """Analysis-only int64 promotion must preserve unit-stride Ramp detection."""
    extent = 4
    offset = 600_000_000

    @T.prim_func
    def main(
        A: T.Tensor((2_000_000_000,), T.float32),
        output: T.Tensor((extent,), T.float32),
    ):
        with T.Kernel(1, threads=extent):
            for i in T.vectorized(extent):
                output[i] = A[offset + i]

    transformed = _run_vectorized_loop_legalizer(main)

    assert _vectorized_extents(transformed["main"]) == [extent]


def test_large_coefficient_boundary_invariant_index_remains_vectorizable():
    """A large coefficient must not turn a successful proof into scalarization."""
    extent = 8
    stride = 600_000_000
    vector_size = 4

    @T.prim_func
    def main(
        A: T.Tensor((2_000_000_000,), T.float32),
        output: T.Tensor((extent,), T.float32),
    ):
        with T.Kernel(1, threads=extent):
            for i in T.vectorized(extent):
                output[i] = A[(i // vector_size) * stride]

    transformed = _run_vectorized_loop_legalizer(main)

    assert _vectorized_extents(transformed["main"]) == [vector_size]


def test_overflow_promotion_preserves_atomic_vector_lanes():
    """Widening a dynamic row offset must not break x4 atomic lanes."""
    extent = 128
    lanes = 4
    row_size = 576

    @T.prim_func
    def main(
        A: T.Tensor((512, row_size), T.float32),
        indices: T.Tensor((extent,), T.int32),
        values: T.Tensor((extent, lanes), T.float32),
    ):
        with T.Kernel(1, threads=extent):
            for i in T.Parallel(extent):
                T.atomic_addx4(A[indices[i], i * lanes], values[i, 0])

    _run_layout_inference(main)
