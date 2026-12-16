"""DMA bounds are clamped without introducing scheduling-time copy guards."""

import pytest
import tvm_ffi
import tvm_tirx
from tvm_tirx import ir, prim, tirx
from tilelang.ascend import language as T, transform
from tilelang.layout import make_ascend_nz_layout, make_ascend_major_k_layout
from testing.ascend._ir import calls, nodes


def _subst(expr, mapping):
    return tvm_ffi.structural_map(expr, (ir.Var, lambda v: ir.const(mapping[v], v.ty) if v in mapping else v))


def _copy_module(
    src_shape,
    dst_shape,
    src_min,
    src_extent,
    dst_min=None,
    dst_extent=None,
    *,
    scope="shared.l1",
    transpose=False,
    explicit_task=False,
    extra_buffers=(),
):
    src = tirx.Var("src", tirx.TensorType(src_shape, "bfloat16", "global"))
    dst = tirx.Var("dst", tirx.TensorType(dst_shape, "bfloat16", scope))

    def region(buffer, mask, mins, extents):
        return ir.Call(ir.Op.get("tl.region"), [buffer[tuple(mins)], ir.const(mask), *extents], ty="handle")

    copy = ir.Call(
        ir.Op.get("tl.tileop.ascend_copy"),
        [
            region(src, 1, src_min, src_extent),
            region(dst, 2, dst_min or [0] * len(dst_shape), dst_extent or dst_shape),
        ],
        attrs={"transpose": ir.IntImm("int32", 1)} if transpose else None,
        ty="handle",
    )
    attrs = {"tl.block_name": "tilelang_root"}
    if scope == "shared.l1":
        attrs["layout_map"] = {dst: make_ascend_nz_layout(dst)}
    body = ir.Evaluate(copy)
    if explicit_task:
        body = ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [],
            [],
            ir.DictAttrs({"tl.ascend_task": ir.IntImm("int32", 1)}),
            ir.SeqStmt([body]),
            [],
        )
    allocs = [ir.Bind(b, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[b.ty], ty=b.ty)) for b in [dst, *extra_buffers]]
    root = ir.RegionStmt(ir.Op.get("tl.kernel_root"), [], [], ir.DictAttrs(attrs), ir.SeqStmt([*allocs, body]), [])
    params = [src, *[v for v in tirx.analysis.undefined_vars(root, [src]) if not v.same_as(src)]]
    return tvm_tirx.IRModule({"main": tirx.Function(params, ir.SeqStmt([root]), None, ir.DictAttrs({"global_symbol": "main"}))})


@pytest.mark.parametrize("transpose", [False, True], ids=["direct", "transpose"])
@pytest.mark.parametrize("explicit_task", [False, True], ids=["implicit-task", "explicit-task"])
def test_clamped_copy_and_padding_use_destination_axes(transpose, explicit_task):
    before = _copy_module(
        (8, 10) if transpose else (10, 8),
        (16, 32),
        [0, 0],
        [32, 16] if transpose else [16, 32],
        transpose=transpose,
        explicit_task=explicit_task,
    )
    after = transform.AscendInsertOOBPadding()(before)
    (copy,) = calls(after, "tl.tileop.ascend_copy")
    assert [int(x) for x in copy.args[0].args[2:]] == ([8, 10] if transpose else [10, 8])
    assert [int(x) for x in copy.args[1].args[2:]] == [10, 8]
    fills = calls(after, "tl.tileop.fill")
    regions = {
        tuple(
            int(tvm_tirx.sym.Analyzer().simplify(x))
            for x in [*[r.begin for r in call.args[0].region], *[r.extent for r in call.args[0].region]]
        )
        for call in fills
    }
    assert regions == {(0, 16, 16, 16), (10, 0, 6, 32)}
    assert all(float(call.args[1]) == 0 for call in fills)
    assert not nodes(after, ir.If)
    # The copy and its zero padding complete one tile, including inside T.Task.
    (task,) = [node for node in nodes(after, ir.RegionStmt) if "tl.ascend_task" in node.attrs]
    assert [stmt.value.op.name for stmt in task.body.seq] == ["tl.tileop.ascend_copy", "tl.tileop.fill", "tl.tileop.fill"]


@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("complete", [False, True], ids=["partial-axis", "full-axis"])
def test_padding_requires_the_complete_orthogonal_axis(axis, complete):
    width = 32 if complete else 17
    if axis == "row":
        before = _copy_module((16, 64), (16, 32), [8, 0], [16, width], dst_extent=[16, width])
        message = "covering the full col axis"
    else:
        before = _copy_module((32, 128), (32, 64), [0, 112], [width, 64], dst_extent=[width, 64])
        message = "covering the full row axis"
    if not complete:
        with pytest.raises(RuntimeError, match=message):
            transform.AscendInsertOOBPadding()(before)
    else:
        after = transform.AscendInsertOOBPadding()(before)
        assert len(calls(after, "tl.tileop.fill")) == 1


@pytest.mark.parametrize("case", ["short-region", "larger-destination", "padded-destination-row"])
def test_in_bounds_copy_does_not_fill_extra_storage(case):
    if case == "short-region":
        before = _copy_module((16, 64), (16, 16), [0, 0], [15, 15], dst_extent=[15, 15])
    elif case == "larger-destination":
        before = _copy_module((16, 32), (16, 64), [0, 0], [16, 32])
    else:
        before = _copy_module((1, 32), (16, 32), [0, 0], [1, 32], dst_min=[15, 0], dst_extent=[1, 32])
    after = transform.AscendInsertOOBPadding()(before)
    ir.assert_structural_equal(after, before)


def test_tile_aligned_opaque_offset_has_no_partial_row_padding():
    index_buf = tirx.Var("index", tirx.TensorType((1,), "int32", "local.var"))
    before = _copy_module((64, 16), (16, 16), [index_buf[0] * 16, 0], [16, 16], extra_buffers=(index_buf,))
    after = transform.AscendInsertOOBPadding()(before)
    assert not calls(after, "tl.tileop.fill")


def test_dynamic_copy_clamps_extents_without_guarding_the_first_write():
    rows, group = tirx.Var("rows", "int32"), tirx.Var("group", "int32")
    before = _copy_module((4, 16, 64), (16, 64), [group, 0, 0], [1, rows, 64], dst_extent=[rows, 64], scope="shared.dyn")
    after = transform.AscendInsertOOBPadding()(before)
    assert not nodes(after, ir.If)
    (copy,) = calls(after, "tl.tileop.ascend_copy")
    root = next(r for r in nodes(after, ir.RegionStmt) if r.op.name == "tl.kernel_root")
    assert len(root.body.seq) == 2 and isinstance(root.body.seq[1], ir.Evaluate)
    for group_value, row_count in [(0, 0), (0, 5), (3, 16), (4, 5)]:
        actual = [int(tvm_tirx.sym.Analyzer().simplify(_subst(x, {rows: row_count, group: group_value}))) for x in copy.args[0].args[2:]]
        assert actual == [int(group_value < 4), row_count, 64]


def _mx_operand_copy(layout, actual_k, k_alloc=128, dtype="float8_e4m3fn", *, explicit_task=False):
    mn = 64 if dtype == "float4_e2m1fn" else 32
    src_transposed = layout != "k-contiguous"
    dst_transposed = layout == "mn-contiguous"
    src_shape = (k_alloc, mn) if src_transposed else (mn, k_alloc)
    dst_shape = (k_alloc, mn) if dst_transposed else (mn, k_alloc)
    a = tirx.Var("A", tirx.TensorType(src_shape, dtype, "global"))
    l1 = tirx.Var("l1", tirx.TensorType(dst_shape, dtype, "shared.l1"))
    scale = tirx.Var("scale", tirx.TensorType((mn, k_alloc // 64), "int16", "shared.l1"))
    l0a = tirx.Var("l0a", tirx.TensorType(dst_shape, dtype, "shared.l0a"))
    l0b = tirx.Var("l0b", tirx.TensorType((mn, k_alloc), dtype, "shared.l0b"))
    sfa = tirx.Var("sfa", tirx.TensorType((mn, k_alloc // 64), "int16", "shared.l0a.sf"))
    sfb = tirx.Var("sfb", tirx.TensorType((mn, k_alloc // 64), "int16", "shared.l0b.sf"))
    acc = tirx.Var("acc", tirx.TensorType((mn, mn), "float32", "shared.l0c"))

    def region(buffer, transposed):
        shape = (actual_k, mn) if transposed else (mn, actual_k)
        return ir.TensorRegion(buffer, [ir.Range.from_min_extent(0, extent) for extent in shape], ir.TensorRegionType())

    # The MX load and consumer identify the semantic K axis. Their other inputs
    # are already available at this pass boundary; no full kernel is needed.
    stmts = [
        ir.Evaluate(T.copy(region(a, src_transposed), region(l1, dst_transposed), transpose=src_transposed != dst_transposed)),
        ir.Evaluate(T.copy(l1, l0a)),
        ir.Evaluate(T.copy(scale, sfa)),
        ir.Evaluate(T.gemm_blockscaled(l0a, l0b, acc, sfa, sfb, transpose_A=dst_transposed, transpose_B=True, clear_accum=True)),
    ]
    if explicit_task:
        stmts = [
            ir.RegionStmt(
                ir.Op.get("tl.code_block"),
                [],
                [],
                ir.DictAttrs({"tl.ascend_task": ir.IntImm("int32", 1)}),
                ir.SeqStmt([stmts[0]]),
                [],
            ),
            *stmts[1:],
        ]
    allocs = [
        ir.Bind(b, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[b.ty], ty=b.ty)) for b in [l1, scale, l0a, l0b, acc, sfa, sfb]
    ]
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs(
            {
                "tl.block_name": "tilelang_root",
                "tl.l0_sf_bindings": {sfa: l0a, sfb: l0b},
                "layout_map": {l1: make_ascend_major_k_layout(l1)},
            }
        ),
        ir.SeqStmt([*allocs, *stmts]),
        [],
    )
    params = [a, *[v for v in tirx.analysis.undefined_vars(root, [a]) if not v.same_as(a)]]
    return tvm_tirx.IRModule({"main": tirx.Function(params, ir.SeqStmt([root]), None, ir.DictAttrs({"global_symbol": "main"}))}), l1


@pytest.mark.parametrize(
    "dtype, layout, actual_k, tail",
    [
        ("float8_e4m3fn", "k-contiguous", 65, (96, 32)),
        ("float8_e4m3fn", "mn-contiguous", 65, (65, 63)),
        ("float8_e4m3fn", "transpose-to-k-contiguous", 65, (96, 32)),
        ("float8_e4m3fn", "k-contiguous", 33, None),
        ("float8_e4m3fn", "mn-contiguous", 64, None),
        ("float8_e4m3fn", "transpose-to-k-contiguous", 33, None),
        ("float4_e2m1fn", "k-contiguous", 4, None),
        ("float4_e2m1fn", "k-contiguous", 34, None),
        ("float4_e2m1fn", "mn-contiguous", 4, (4, 60)),
        ("float4_e2m1fn", "mn-contiguous", 34, (34, 30)),
        ("float4_e2m1fn", "mn-contiguous", 66, (66, 62)),
        ("float4_e2m1fn", "mn-contiguous", 64, None),
        ("float4_e2m1fn", "transpose-to-k-contiguous", 66, None),
    ],
)
@pytest.mark.parametrize("explicit_task", [False, True], ids=["implicit-task", "explicit-task"])
def test_mx_copy_pads_only_the_unwritten_k_tail(dtype, layout, actual_k, tail, explicit_task):
    before, l1 = _mx_operand_copy(layout, actual_k, dtype=dtype, explicit_task=explicit_task)
    after = transform.AscendInsertOOBPadding()(before)
    fills = calls(after, "tl.tileop.fill")
    assert len(fills) == (tail is not None)
    tasks = [node for node in nodes(after, ir.RegionStmt) if "tl.ascend_task" in node.attrs]
    if tail is None:
        assert len(tasks) == int(explicit_task)
        return
    (task,) = tasks
    assert [stmt.value.op.name for stmt in task.body.seq] == ["tl.tileop.ascend_copy", "tl.tileop.fill"]
    (fill,) = fills
    dst, value = fill.args
    assert dst.source.same_as(l1)
    assert float(value) == 0
    k_axis = 0 if layout == "mn-contiguous" else 1
    start, extent = tail
    assert [int(r.begin) for r in dst.region] == ([start, 0] if k_axis == 0 else [0, start])
    mn = 64 if dtype == "float4_e2m1fn" else 32
    assert [int(r.extent) for r in dst.region] == ([extent, mn] if k_axis == 0 else [mn, extent])
    # Padding must follow the GM write and precede the MX operand's L1 read.
    copies = calls(after, "tl.tileop.ascend_copy")
    operations = nodes(after, ir.Call)

    def position(call):
        return next(i for i, candidate in enumerate(operations) if candidate.same_as(call))

    assert position(copies[0]) < position(fill) < position(copies[1])


def test_mx_padding_rejects_an_incomplete_physical_scale_group():
    before, _ = _mx_operand_copy("k-contiguous", 96, k_alloc=96)
    with pytest.raises(RuntimeError, match="divisible by 64"):
        transform.AscendInsertOOBPadding()(before)


@pytest.mark.parametrize("batch_begin", [0, 2, 3, 5])
def test_batch_tail_clamps_without_fill(batch_begin):
    before = _copy_module((3, 16, 32), (5, 16, 32), [batch_begin, 0, 0], [4, 16, 32], dst_min=[1, 0, 0], dst_extent=[4, 16, 32])
    after = transform.AscendInsertOOBPadding()(before)
    (copy,) = calls(after, "tl.tileop.ascend_copy")
    valid_batches = max(3 - batch_begin, 0)
    assert int(copy.args[0].args[2]) == valid_batches
    assert int(copy.args[1].args[2]) == valid_batches
    assert not calls(after, "tl.tileop.fill")


@pytest.mark.parametrize("rank", [2, 3])
def test_single_matrix_symbolic_origin_preserves_legacy_behavior(rank):
    # A fixed selector need not have a statically provable nonnegative origin.
    origin = tirx.Var("origin", "int32")
    dst_origin = origin * 16 if rank == 2 else origin
    if rank == 2:
        before = _copy_module((32, 16), (32, 16), [0, 0], [16, 16], dst_min=[dst_origin, 0], dst_extent=[16, 16])
    else:
        before = _copy_module((4, 16, 16), (4, 16, 16), [origin, 0, 0], [1, 16, 16], dst_min=[origin, 0, 0], dst_extent=[1, 16, 16])
    after = transform.AscendInsertOOBPadding()(before)
    (copy,) = calls(after, "tl.tileop.ascend_copy")
    assert tvm_tirx.sym.Analyzer().can_prove_equal(copy.args[1].args[0].indices[0], dst_origin)
    assert not nodes(after, ir.If)

    target = tvm_tirx.target.Target("ascend")
    after["main"] = after["main"].with_attr("target", target)
    lowered = transform.AscendLowerTileOp()(after)
    (dma,) = calls(lowered, "tl.ascend_copy_gm_to_cbuf")
    assert len(dma.args) == 12


@pytest.mark.parametrize("batch_begin", [0, 2, 3])
def test_batch_padding_leaves_extra_destination_capacity_untouched(batch_begin):
    before = _copy_module((3, 16, 32), (5, 16, 32), [batch_begin, 0, 0], [2, 16, 32], dst_min=[1, 0, 0], dst_extent=[4, 16, 32])
    after = transform.AscendInsertOOBPadding()(before)
    if batch_begin == 0:
        ir.assert_structural_equal(after, before)
        return
    (copy,) = calls(after, "tl.tileop.ascend_copy")
    valid_batches = max(3 - batch_begin, 0)
    assert int(copy.args[0].args[2]) == valid_batches
    assert not calls(after, "tl.tileop.fill")


def test_batch_symbolic_origins_use_common_axis_clamping():
    origin = tirx.Var("origin", "int32")
    before = _copy_module((8, 16, 32), (8, 16, 32), [origin, 0, 0], [2, 16, 32], dst_min=[origin, 0, 0], dst_extent=[2, 16, 32])
    after = transform.AscendInsertOOBPadding()(before)
    (copy,) = calls(after, "tl.tileop.ascend_copy")
    assert copy.args[0].args[0].indices[0].same_as(origin)
    assert copy.args[1].args[0].indices[0].same_as(origin)


@pytest.mark.parametrize("batch_begin", [1, 3])
@pytest.mark.parametrize("staged", [False, True])
def test_matrix_tail_fills_only_valid_batches(batch_begin, staged):
    dst_shape = ([2] if staged else []) + [5, 32, 32]
    dst_min = ([1] if staged else []) + [1, 0, 0]
    dst_extent = ([1] if staged else []) + [4, 32, 32]
    before = _copy_module((3, 20, 10), dst_shape, [batch_begin, 0, 0], [4, 32, 32], dst_min=dst_min, dst_extent=dst_extent)
    after = transform.AscendInsertOOBPadding()(before)
    fills = calls(after, "tl.tileop.fill")
    if batch_begin == 3:
        assert not fills
        return
    assert len(fills) == 2  # M and N tails, with no whole-batch fill.
    loops = nodes(after, ir.For)
    assert len(loops) == 2
    for loop in loops:
        assert int(loop.end - loop.begin) == 2
        (fill,) = calls(loop.body, "tl.tileop.fill")
        indices = [r.begin for r in fill.args[0].region]
        if staged:
            assert int(indices[0]) == 1
        first_batch = _subst(indices[-3], {loop.var: 0})
        assert int(tvm_tirx.sym.Analyzer().simplify(first_batch)) == 1


@pytest.mark.parametrize("layout", ["k-contiguous", "mn-contiguous", "transpose-to-k-contiguous"])
@pytest.mark.parametrize("explicit_task", [False, True], ids=["implicit-task", "explicit-task"])
def test_mx_dynamic_tail_guard_stays_inside_copy_task(layout, explicit_task):
    actual_k = tirx.Var("actual_k", "int32")
    before, _ = _mx_operand_copy(layout, prim.min(prim.max(actual_k, 1), 128), explicit_task=explicit_task)
    after = transform.AscendInsertOOBPadding()(before)
    (task,) = [node for node in nodes(after, ir.RegionStmt) if "tl.ascend_task" in node.attrs]
    copy, guard = task.body.seq
    assert isinstance(copy, ir.Evaluate) and copy.value.op.name == "tl.tileop.ascend_copy"
    assert isinstance(guard, ir.If)
    assert guard.then_case.seq[0].value.op.name == "tl.tileop.fill"
    assert guard.else_case is None
    analyzer = tvm_tirx.sym.Analyzer()
    for k in (32, 33, 64, 65, 96, 127, 128):
        condition = _subst(guard.condition, {actual_k: k})
        expected = k % 64 != 0 if layout == "mn-contiguous" else (k + 31) // 32 < 2 * ((k + 63) // 64)
        assert bool(int(analyzer.simplify(condition))) == expected
