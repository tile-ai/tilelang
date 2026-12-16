"""Canonical Cube allocations, aliases and logical-to-padded indices."""

import pytest
import tvm_ffi
import tvm_tirx
from tvm_tirx import ir, prim, tirx
import tilelang
from tilelang.ascend import language as T, transform
from tilelang.language import proxy
from tilelang.layout import make_ascend_l0c_layout, make_ascend_nz_layout, make_ascend_major_mn_layout, make_ascend_sf_layout
from testing.ascend._ir import calls, nodes, kernel, copy


def _raw_access_ptr(buf, elem_offset: int, extent: int = 1, rw_mask: int = 1):
    elem_bytes = ir.PrimType(buf.dtype).dtype.bits // 8
    base = tirx.ptr_byte_offset(buf.data, ir.IntImm("int32", elem_offset * elem_bytes), ty=buf.data.ty)
    return ir.Call(
        ir.Op.get("tl.access_ptr"),
        [base, ir.IntImm("int32", extent), ir.IntImm("int32", rw_mask)],
        ty=buf.data.ty,
    )


def _decl_view(view, owner):
    return ir.Bind(view, ir.Call(ir.Op.get("tirx.decl_tensor"), [owner.data], ty_args=[view.ty], ty=view.ty))


def _allocs(ir_node):
    return [
        b
        for b in nodes(ir_node, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.alloc_tensor"
    ]


def _decl_roots(ir_node):
    return {
        b.var: b.value.args[0].args[0]
        for b in nodes(ir_node, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.decl_tensor"
    }


def _subst(expr, mapping):
    return tvm_ffi.structural_map(expr, (ir.Var, lambda v: ir.const(mapping[v], v.ty) if v in mapping else v))


def _kernel_root(mod):
    return next(r for r in nodes(mod, ir.RegionStmt) if r.op.name == "tl.kernel_root")


def _module(owner, view, body):
    return kernel(body, buffers=[owner], annotations={"layout_map": {view: make_ascend_nz_layout(view)}})


@pytest.mark.parametrize(
    "shape,dtype,padded",
    [
        ((15, 32), "bfloat16", (16, 32)),
        ((17, 15), "bfloat16", (32, 16)),
        ((16, 32), "bfloat16", (16, 32)),
        ((24, 64), "float32", (32, 64)),
        ((2, 15, 15), "bfloat16", (2, 16, 16)),
    ],
)
def test_canonical_allocation_rounds_only_fractal_axes(shape, dtype, padded):
    buffer = tirx.Var("tile", tirx.TensorType(shape, dtype, "shared.l1"))
    before = _module(buffer, buffer, ir.Evaluate(buffer[tuple(0 for _ in shape)]))
    after = transform.NormalizeAscendFractalStorage()(before)
    allocation = _allocs(after)[0].var
    assert tuple(int(x) for x in allocation.shape) == padded
    assert allocation.name == buffer.name
    ir.assert_structural_equal(after, transform.NormalizeAscendFractalStorage()(after))


@pytest.mark.parametrize("kind", ["view", "reshape", "reinterpret"])
def test_alias_accesses_preserve_views_on_one_allocation(kind):
    owner_shape = (15, 15) if kind == "view" else (225,)
    owner = tirx.Var("owner", tirx.TensorType(owner_shape, "uint16" if kind == "reinterpret" else "bfloat16", "shared.l1"))
    view = tirx.Var("view", tirx.TensorType((15, 15), "bfloat16", owner.ty.scope))
    before = _module(owner, view, ir.SeqStmt([_decl_view(view, owner), ir.TensorStore(view, [1, 0], ir.const(1, "bfloat16"))]))
    after = transform.NormalizeAscendFractalStorage()(before)
    allocation = _allocs(after)[0].var
    (store,) = nodes(after, ir.TensorStore)
    assert not store.dest.same_as(allocation)
    assert _decl_roots(after)[store.dest].same_as(allocation)
    assert allocation.name == owner.name
    assert allocation.dtype == "bfloat16"
    assert tuple(int(x) for x in allocation.shape) == (16, 16)
    assert tuple(int(x) for x in store.indices) == (1, 0)


@pytest.mark.parametrize("raw", [False, True], ids=["reshaped-access", "raw-pointer"])
def test_pointer_base_is_reexpressed_in_canonical_indices(raw):
    owner = tirx.Var("owner", tirx.TensorType((15, 15), "bfloat16", "shared.l1"))
    alias = tirx.Var("alias", tirx.TensorType((3, 75), "bfloat16", owner.ty.scope))
    row = tirx.Var("row", "int32")
    pointer = _raw_access_ptr(owner, 15, extent=1) if raw else T.access_ptr(alias[row, 0], "r", extent=1)
    body = ir.Evaluate(tirx.call_extern("consume", pointer, ty="int32"))
    layouts = {owner: make_ascend_nz_layout(owner)}
    if not raw:
        layouts[alias] = layouts[owner].reshape(alias.shape)
    inner = body if raw else ir.For(row, 0, 3, 1, ir.ForKind.DEFAULT, ir.SeqStmt([body]))
    before = kernel(ir.SeqStmt([_decl_view(alias, owner), inner]), buffers=[owner], annotations={"layout_map": layouts})
    after = transform.NormalizeAscendFractalStorage()(before)
    (pointer,) = calls(after, "tl.access_ptr")
    load, extent, _ = pointer.args
    alloc = _allocs(after)[0].var
    assert _decl_roots(after).get(load.source, load.source).same_as(alloc)
    analyzer = tvm_tirx.sym.Analyzer()
    assert analyzer.can_prove_equal(load.indices[0], 1 if raw else row * 5)
    assert int(load.indices[1]) == 0 and int(extent) == 1


def test_accessed_cube_view_cannot_borrow_another_views_layout():
    owner = tirx.Var("owner", tirx.TensorType((15, 15), "bfloat16", "shared.l1"))
    alias = tirx.Var("alias", tirx.TensorType((3, 75), "bfloat16", owner.ty.scope))
    pointer = T.access_ptr(alias[1, 0], "r", extent=1)
    before = _module(owner, owner, ir.SeqStmt([_decl_view(alias, owner), ir.Evaluate(tirx.call_extern("consume", pointer, ty="int32"))]))
    with pytest.raises(RuntimeError, match="Cube view alias needs its own layout"):
        transform.NormalizeAscendFractalStorage()(before)


@pytest.mark.parametrize(
    "kind,message",
    [
        ("width", "Cube aliases must preserve element width"),
        ("raw-dtype", "Cube raw pointer must use the canonical operand dtype"),
    ],
)
def test_incompatible_alias_storage_is_rejected(kind, message):
    owner = tirx.Var("owner", tirx.TensorType((450 if kind == "width" else 225,), "uint8" if kind == "width" else "uint16", "shared.l1"))
    view = tirx.Var("view", tirx.TensorType((15, 15), "bfloat16", owner.ty.scope))
    stmts = [_decl_view(view, owner), ir.Evaluate(view[0, 0])]
    if kind == "raw-dtype":
        stmts.append(ir.Evaluate(tirx.call_extern("consume", _raw_access_ptr(owner, 15, extent=1), ty="int32")))
    before = _module(owner, view, ir.SeqStmt(stmts))
    with pytest.raises(RuntimeError, match=message):
        transform.NormalizeAscendFractalStorage()(before)


@pytest.mark.parametrize("rows,expected_rows", [(17, 17), (31, 32)])
def test_oob_copy_expands_only_a_complete_destination_axis(rows, expected_rows):
    src = tirx.Var("src", tirx.TensorType((31, 128), "bfloat16", "global"))
    dst = tirx.Var("dst", tirx.TensorType((31, 64), "bfloat16", "shared.l1"))
    read = ir.TensorRegion(src, [ir.Range(0, rows), ir.Range(112, 176)], ir.TensorRegionType())
    write = ir.TensorRegion(dst, [ir.Range(0, rows), ir.Range(0, 64)], ir.TensorRegionType())
    before = kernel(
        ir.Evaluate(T.copy(read, write)), buffers=[dst], params=[src], annotations={"layout_map": {dst: make_ascend_nz_layout(dst)}}
    )
    after = transform.NormalizeAscendFractalStorage()(before)
    (copy,) = calls(after, "tl.tileop.ascend_copy")
    assert [int(x) for x in copy.args[0].args[2:]] == [rows, 64]
    assert [int(x) for x in copy.args[1].args[2:]] == [expected_rows, 64]


def _make_alias_region_module(view_shape, mins, extents):
    owner = tirx.Var("owner", tirx.TensorType((15, 15), "bfloat16", "shared.l1"))
    view = tirx.Var("view", tirx.TensorType(view_shape, "bfloat16", owner.ty.scope))
    layout = tilelang.layout.make_ascend_nz_layout(owner)
    ranges = [ir.Range.from_min_extent(start, extent) for start, extent in zip(mins, extents)]
    region = ir.TensorRegion(view, ranges, ir.TensorRegionType())
    load = ir.TensorLoad(view, mins)
    region_call = ir.Call(ir.Op.get("tl.region"), [load, ir.const(1), *[ir.const(x) for x in extents]], ty="handle")
    body = ir.SeqStmt(
        [
            _decl_view(view, owner),
            ir.Evaluate(region),
            ir.TensorStore(view, mins, ir.const(7, "bfloat16")),
            ir.Evaluate(load),
            ir.Evaluate(region_call),
        ]
    )
    return kernel(body, buffers=[owner], annotations={"layout_map": {owner: layout, view: layout.reshape(view_shape)}})


def test_alias_indices_and_access_regions_use_the_same_padded_storage():
    normalized = tilelang.ascend.transform.NormalizeAscendFractalStorage()(_make_alias_region_module((225,), (15,), (30,)))
    owner = _allocs(normalized)[0].var
    (reg,) = nodes(normalized, ir.TensorRegion)
    alias = reg.source
    assert not owner.same_as(alias)
    assert _decl_roots(normalized)[alias].same_as(owner)
    assert tuple(int(x) for x in owner.shape) == tuple(int(x) for x in alias.shape) == (16, 16)
    assert [(int(r.begin), int(r.extent)) for r in reg.region] == [(1, 2), (0, 15)]
    (store,) = nodes(normalized, ir.TensorStore)
    loads = nodes(normalized, ir.TensorLoad)
    assert len(loads) == 2
    for node in [store, *loads]:
        assert tuple(int(x) for x in node.indices) == (1, 0)
        buf = node.dest if isinstance(node, ir.TensorStore) else node.source
        assert tuple(int(x) for x in buf.shape) == (16, 16)
    ir.assert_structural_equal(normalized, tilelang.ascend.transform.NormalizeAscendFractalStorage()(normalized))


def test_alias_normalization_preserves_allocation_properties():
    owner = tirx.Var("owner", tirx.TensorType((225,), "uint16", "shared.l1", data_alignment=1024))
    view = tirx.Var("view", tirx.TensorType((15, 15), "bfloat16", owner.ty.scope))
    layout = tilelang.layout.make_ascend_nz_layout(view)
    mod = kernel(
        ir.SeqStmt([_decl_view(view, owner), ir.Evaluate(ir.TensorLoad(view, [1, 0]))]),
        buffers=[owner],
        annotations={"layout_map": {view: layout, owner: layout.reshape((225,))}},
    )
    normalized = tilelang.ascend.transform.NormalizeAscendFractalStorage()(mod)
    allocation = _allocs(normalized)[0].var
    assert allocation.name == owner.name
    assert allocation.ty.data_alignment == 1024
    assert allocation.dtype == "bfloat16"
    assert tuple(int(x) for x in allocation.shape) == (16, 16)
    (load,) = nodes(normalized, ir.TensorLoad)
    view_buffer = load.source
    assert not allocation.same_as(view_buffer)
    assert _decl_roots(normalized)[view_buffer].same_as(allocation)
    assert allocation.name == "owner" and view_buffer.name == "view"


@pytest.mark.parametrize(
    "shape,view_shape,transpose", [((64, 128), (64, 128), False), ((64, 128), (128, 64), True), ((17, 32), (32, 17), False)]
)
def test_independent_cube_views_preserve_their_matrix_geometry(shape, view_shape, transpose):
    owner = tirx.Var("owner", tirx.TensorType(shape, "bfloat16", "shared.l0b"))
    view = tirx.Var("view", tirx.TensorType(view_shape, "bfloat16", owner.ty.scope))
    layouts = {
        owner: tilelang.layout.make_ascend_major_k_layout(owner),
        view: (tilelang.layout.make_ascend_major_k_layout if transpose else tilelang.layout.make_ascend_major_mn_layout)(view),
    }
    body = ir.SeqStmt([_decl_view(view, owner), ir.Evaluate(owner[1, 0]), ir.TensorStore(view, [0, 1], ir.const(7, "bfloat16"))])
    before = kernel(body, buffers=[owner], annotations={"layout_map": layouts})
    after = transform.NormalizeAscendFractalStorage()(before)
    root = _kernel_root(after)
    (read,) = nodes(after, ir.TensorLoad)
    (write,) = nodes(after, ir.TensorStore)
    assert not read.source.same_as(write.dest)
    assert _decl_roots(after)[write.dest].same_as(read.source)
    assert tuple(int(x) for x in read.indices) == (1, 0)
    assert tuple(int(x) for x in write.indices) == (0, 1)
    assert tuple(int(x) for x in read.source.shape) == tuple((x + 15) // 16 * 16 for x in shape)
    assert tuple(int(x) for x in write.dest.shape) == tuple((x + 15) // 16 * 16 for x in view_shape)
    assert len(_allocs(after)) == 1
    assert not root.attrs["layout_map"][read.source].is_equal(root.attrs["layout_map"][write.dest])
    ir.assert_structural_equal(after, transform.NormalizeAscendFractalStorage()(after))


@pytest.mark.parametrize(
    "dtype,shape,view_shape,view_layout",
    [
        ("bfloat16", (15, 16), (8, 30), make_ascend_nz_layout),
        # Both unpadded layouts cover 128 elements, but their Cube padding differs.
        ("float32", (8, 16), (8, 16), make_ascend_major_mn_layout),
    ],
)
def test_cube_views_with_different_padded_sizes_are_rejected(dtype, shape, view_shape, view_layout):
    owner = tirx.Var("owner", tirx.TensorType(shape, dtype, "shared.l0b"))
    view = tirx.Var("view", tirx.TensorType(view_shape, dtype, owner.ty.scope))
    before = kernel(
        ir.SeqStmt([_decl_view(view, owner), ir.Evaluate(view[0, 0])]),
        buffers=[owner],
        annotations={"layout_map": {owner: make_ascend_nz_layout(owner), view: view_layout(view)}},
    )
    with pytest.raises(RuntimeError, match="equal physical sizes including padding"):
        transform.NormalizeAscendFractalStorage()(before)


@pytest.mark.parametrize("source", ["owner", "view"])
@pytest.mark.parametrize("reverse_annotations", [False, True])
def test_reshape_uses_its_layout_when_storage_has_distinct_matrix_views(source, reverse_annotations):
    owner = tirx.Var("owner", tirx.TensorType((17, 32), "bfloat16", "shared.l0b"))
    view = tirx.Var("view", tirx.TensorType((32, 17), "bfloat16", owner.ty.scope))
    reshaped = tirx.Var("reshaped", tirx.TensorType((544,), "bfloat16", owner.ty.scope))
    layouts = {owner: make_ascend_nz_layout(owner), view: make_ascend_major_mn_layout(view)}
    matrix = owner if source == "owner" else view
    layouts[reshaped] = layouts[matrix].reshape(reshaped.shape)
    if reverse_annotations:
        layouts = dict(reversed(list(layouts.items())))
    body = ir.SeqStmt(
        [
            _decl_view(view, owner),
            _decl_view(reshaped, owner),
            *[ir.Evaluate(buf[1, 0]) for buf in (owner, view)],
            ir.Evaluate(reshaped[35]),
        ]
    )
    before = kernel(body, buffers=[owner], annotations={"layout_map": layouts})
    after = transform.NormalizeAscendFractalStorage()(before)
    root = _kernel_root(after)
    loads = nodes(after, ir.TensorLoad)
    assert len(loads) == 3
    read = loads[-1]
    assert tuple(int(x) for x in read.indices) == ((1, 3) if source == "owner" else (2, 1))
    assert tuple(int(x) for x in read.source.shape) == (32, 32)
    assert read.source.name == "reshaped"
    alloc = _allocs(after)[0].var
    assert not read.source.same_as(alloc)
    roots = _decl_roots(after)
    assert all(roots.get(load.source, load.source).same_as(alloc) for load in loads)
    expected = (make_ascend_nz_layout if source == "owner" else make_ascend_major_mn_layout)(read.source)
    assert root.attrs["layout_map"][read.source].is_equal(expected)
    ir.assert_structural_equal(after, transform.NormalizeAscendFractalStorage()(after))


@pytest.mark.parametrize("raw", [False, True], ids=["typed-view", "ambiguous-data-pointer"])
def test_distinct_cube_layouts_require_typed_pointers(raw):
    owner = tirx.Var("owner", tirx.TensorType((64, 128), "bfloat16", "shared.l0b"))
    view = tirx.Var("view", tirx.TensorType((128, 64), "bfloat16", owner.ty.scope))
    pointer = _raw_access_ptr(owner, 64, extent=1) if raw else T.access_ptr(view[1, 0], "r", extent=1)
    before = kernel(
        ir.SeqStmt([_decl_view(view, owner), ir.Evaluate(tirx.call_extern("consume", pointer, ty="int32"))]),
        buffers=[owner],
        annotations={
            "layout_map": {owner: tilelang.layout.make_ascend_major_k_layout(owner), view: tilelang.layout.make_ascend_major_k_layout(view)}
        },
    )
    if raw:
        with pytest.raises(RuntimeError, match="Raw Cube pointers cannot select among distinct view layouts"):
            transform.NormalizeAscendFractalStorage()(before)
    else:
        after = transform.NormalizeAscendFractalStorage()(before)
        (pointer,) = calls(after, "tl.access_ptr")
        assert tuple(int(x) for x in pointer.args[0].source.shape) == (128, 64)
        assert tuple(int(x) for x in pointer.args[0].indices) == (1, 0)


def test_non_rectangular_alias_region_is_rejected():
    # Three logical elements in different rows cannot become an 11-row DMA.
    with pytest.raises(RuntimeError, match="not a contiguous rectangular matrix"):
        tilelang.ascend.transform.NormalizeAscendFractalStorage()(_make_alias_region_module((3, 75), (0, 0), (3, 1)))


def test_overlapping_alias_region_is_rejected():
    # The 3x80 source box repeats logical elements across the 75-element row
    # stride, even though its bounding box is also 240 elements (16x15).
    with pytest.raises(RuntimeError, match="crosses an original reshape axis"):
        tilelang.ascend.transform.NormalizeAscendFractalStorage()(_make_alias_region_module((3, 75), (0, 0), (3, 80)))


def _make_region(buffer, extents, access_mask, mins=None):
    return ir.Call(
        ir.Op.get("tl.region"),
        [
            ir.TensorLoad(buffer, mins if mins is not None else [0] * len(extents)),
            ir.const(access_mask),
            *extents,
        ],
        ty="handle",
    )


def _make_fixpipe_module(
    *,
    dst_dtype="float32",
    src_cols=16,
    dst_cols=16,
    rows=4,
    cols=4,
    dst_strides=None,
    assumptions=(),
    params=(),
    dual_dst_ctl=0,
    src_extents=None,
    dst_extents=None,
    dst_shape=None,
    dst_mins=None,
    copy_op="tl.tileop.ascend_copy",
):
    src = tirx.Var("l0c", tirx.TensorType((16, src_cols), "float32", "shared.l0c"))
    actual_dst_shape = dst_shape if dst_shape is not None else (16, dst_cols)
    dst = tirx.Var(
        "ub",
        tirx.TensorType(
            actual_dst_shape,
            dst_dtype,
            "shared",
            layout=proxy._make_tile_layout(actual_dst_shape, strides=dst_strides) if dst_strides is not None else None,
        ),
    )
    annotations = {"dual_dst_ctl": ir.IntImm("int32", dual_dst_ctl)}
    copy_call = ir.Call(
        ir.Op.get(copy_op),
        [
            _make_region(src, src_extents if src_extents is not None else (rows, cols), 1),
            _make_region(dst, dst_extents if dst_extents is not None else (rows, cols), 2, dst_mins),
        ],
        attrs=annotations,
        ty="handle",
    )
    stmts = [ir.Evaluate(tirx.assume_always(c)) for c in assumptions] + [ir.Evaluate(copy_call)]
    return kernel(
        ir.SeqStmt(stmts), buffers=[src, dst], params=list(params), annotations={"layout_map": {src: make_ascend_l0c_layout(src)}}
    )


def _normalize(mod):
    return tilelang.ascend.transform.NormalizeAscendFractalStorage()(mod)


def _find_copy(mod):
    copies = [c for c in nodes(mod, ir.Call) if isinstance(c.op, ir.Op) and c.op.name in ("tl.tileop.copy", "tl.tileop.ascend_copy")]
    assert len(copies) == 1
    return copies[0]


def _region_extents(region_call):
    return list(region_call.args[2:])


@pytest.mark.parametrize(
    "dst_dtype,aligned_cols",
    [
        ("float32", 8),
        ("bfloat16", 16),
        ("int8", 32),
    ],
)
@pytest.mark.parametrize("copy_op", ["tl.tileop.copy", "tl.tileop.ascend_copy"])
def test_l0c_to_ub_regions_are_padded_to_32_bytes(dst_dtype, aligned_cols, copy_op):
    mod = _make_fixpipe_module(
        dst_dtype=dst_dtype,
        copy_op=copy_op,
        src_cols=max(16, aligned_cols),
        dst_cols=max(16, aligned_cols),
    )
    normalized = _normalize(mod)
    copy = _find_copy(normalized)

    assert [int(x) for x in _region_extents(copy.args[0])] == [4, aligned_cols]
    assert [int(x) for x in _region_extents(copy.args[1])] == [4, aligned_cols]
    ir.assert_structural_equal(normalized, _normalize(normalized))


def test_l0c_to_ub_dynamic_tail_is_rounded_up():
    actual_n = tirx.Var("actual_n", "int32")
    mod = _make_fixpipe_module(
        cols=actual_n,
        assumptions=(actual_n >= 0, actual_n <= 4),
        params=(actual_n,),
    )
    copy = _find_copy(_normalize(mod))
    src_width = _region_extents(copy.args[0])[-1]
    dst_width = _region_extents(copy.args[1])[-1]

    ir.assert_structural_equal(src_width, dst_width)
    for value in range(5):
        width = _subst(dst_width, {actual_n: value})
        assert int(tvm_tirx.sym.Analyzer().simplify(width)) == (8 if value else 0)


@pytest.mark.parametrize("rows", [1, 4])
def test_l0c_to_ub_warns_for_unaligned_ub_row_stride(capfd, rows):
    mod = _make_fixpipe_module(rows=rows, dst_cols=16, dst_strides=(12, 1))
    capfd.readouterr()
    copy = _find_copy(_normalize(mod))
    stderr = capfd.readouterr().err

    assert "destination ub row stride is 48 bytes" in stderr
    assert "not a multiple of 32 bytes" in stderr
    assert [int(x) for x in _region_extents(copy.args[1])] == [rows, 8]


@pytest.mark.parametrize(
    "src_extents,dst_extents",
    [((0, 4), (4, 4)), ((4, 0), (4, 4)), ((4, 4), (0, 4)), ((4, 4), (4, 0))],
)
def test_l0c_to_ub_empty_copy_does_not_warn_or_pad(capfd, src_extents, dst_extents):
    mod = _make_fixpipe_module(src_extents=src_extents, dst_extents=dst_extents, dst_strides=(12, 1))
    capfd.readouterr()
    copy = _find_copy(_normalize(mod))
    assert "Ascend L0C->UB copy:" not in capfd.readouterr().err
    for region, expected in zip(copy.args, (src_extents, dst_extents)):
        assert [int(x) for x in _region_extents(region)] == list(expected)


@pytest.mark.parametrize("known_empty", [False, True])
def test_l0c_to_ub_symbolic_empty_copy_diagnostic(capfd, known_empty):
    n = tirx.Var("n", "int32")
    mod = _make_fixpipe_module(
        cols=n,
        dst_strides=(12, 1),
        params=(n,),
        assumptions=(n == 0,) if known_empty else (n >= 0, n <= 4),
    )
    capfd.readouterr()
    _normalize(mod)
    assert ("not a multiple of 32 bytes" in capfd.readouterr().err) == (not known_empty)


@pytest.mark.parametrize("dst_dtype,expected_width", [("bfloat16", 16), ("int8", 4)])
def test_l0c_to_ub_source_capacity_includes_fractal_padding(capfd, dst_dtype, expected_width):
    mod = _make_fixpipe_module(src_cols=4, dst_cols=32, dst_dtype=dst_dtype)
    capfd.readouterr()
    copy = _find_copy(_normalize(mod))
    assert int(copy.args[0].args[0].source.shape[-1]) == 16
    assert int(_region_extents(copy.args[1])[-1]) == expected_width
    assert ("cannot prove padding" in capfd.readouterr().err) == (dst_dtype == "int8")


@pytest.mark.parametrize("dst_cols,stride", [(16, 4), (4, 8)])
def test_l0c_to_ub_padding_respects_shape_and_stride(capfd, dst_cols, stride):
    mod = _make_fixpipe_module(dst_cols=dst_cols, dst_strides=(stride, 1))
    capfd.readouterr()
    copy = _find_copy(_normalize(mod))
    stderr = capfd.readouterr().err

    assert "cannot prove padding n_size=4 to 8 elements fits" in stderr
    assert [int(x) for x in _region_extents(copy.args[0])] == [4, 4]
    assert [int(x) for x in _region_extents(copy.args[1])] == [4, 4]


def test_l0c_to_ub_n_split_dual_copy_keeps_its_region():
    mod = _make_fixpipe_module(src_cols=32, src_extents=(4, 32), dst_extents=(4, 16), dual_dst_ctl=2)
    copy = _find_copy(_normalize(mod))

    assert [int(x) for x in _region_extents(copy.args[0])] == [4, 32]
    assert [int(x) for x in _region_extents(copy.args[1])] == [4, 16]


@pytest.mark.parametrize(
    "dual,src_n,dst_n,expected_src,expected_dst",
    [(0, 16, 4, 16, 8), (0, 10, 4, 10, 8), (0, 16, 8, 16, 8), (1, 10, 8, 16, 16), (1, 4, 16, 8, 16)],
)
def test_l0c_to_ub_pads_the_hardware_transfer_width(dual, src_n, dst_n, expected_src, expected_dst):
    mod = _make_fixpipe_module(src_extents=(4, src_n), dst_extents=(2 if dual else 4, dst_n), dual_dst_ctl=dual)
    normalized = _normalize(mod)
    copy = _find_copy(normalized)
    assert [int(x) for x in _region_extents(copy.args[0])] == [4, expected_src]
    assert [int(x) for x in _region_extents(copy.args[1])] == [2 if dual else 4, expected_dst]
    ir.assert_structural_equal(normalized, _normalize(normalized))


@pytest.mark.parametrize("known_unit_stride", [False, True])
def test_l0c_to_ub_symbolic_inner_stride(capfd, known_unit_stride):
    stride = tirx.Var("inner_stride", "int32")
    mod = _make_fixpipe_module(dst_strides=(8, stride), params=(stride,), assumptions=(stride == 1,) if known_unit_stride else ())
    capfd.readouterr()
    copy = _find_copy(_normalize(mod))
    stderr = capfd.readouterr().err
    assert int(_region_extents(copy.args[1])[-1]) == (8 if known_unit_stride else 4)
    assert ("cannot prove a contiguous 2D destination layout" in stderr) == (not known_unit_stride)


@pytest.mark.parametrize("known_aligned_stride", [False, True])
def test_l0c_to_ub_symbolic_row_stride(capfd, known_aligned_stride):
    stride = tirx.Var("row_stride", "int32")
    mod = _make_fixpipe_module(
        dst_strides=(stride, 1),
        params=(stride,),
        assumptions=(stride >= 8, stride % 8 == 0) if known_aligned_stride else (),
    )
    capfd.readouterr()
    copy = _find_copy(_normalize(mod))
    stderr = capfd.readouterr().err
    assert int(_region_extents(copy.args[1])[-1]) == (8 if known_aligned_stride else 4)
    assert ("cannot prove it is a multiple of 32 bytes" in stderr) == (not known_aligned_stride)
    assert "it is not a multiple" not in stderr
    assert "undefined" not in stderr


@pytest.mark.parametrize("col_min,expected_width", [(8, 8), (12, 4)])
def test_l0c_to_ub_padding_respects_destination_offset(col_min, expected_width):
    copy = _find_copy(_normalize(_make_fixpipe_module(dst_mins=(0, col_min))))
    assert int(_region_extents(copy.args[1])[-1]) == expected_width
    assert int(copy.args[1].args[0].indices[-1]) == col_min


def test_l0c_to_ub_trailing_unit_axis_uses_the_transfer_axis():
    mod = _make_fixpipe_module(dst_shape=(16, 16, 1), dst_extents=(4, 4, 1))
    copy = _find_copy(_normalize(mod))
    assert [int(x) for x in _region_extents(copy.args[0])] == [4, 8]
    assert [int(x) for x in _region_extents(copy.args[1])] == [4, 8, 1]


def test_l0c_to_ub_unknown_capacity_keeps_the_original_region(capfd):
    n = tirx.Var("n", "int32")
    mod = _make_fixpipe_module(cols=n, params=(n,))
    capfd.readouterr()
    copy = _find_copy(_normalize(mod))
    stderr = capfd.readouterr().err
    ir.assert_structural_equal(_region_extents(copy.args[1])[-1], n)
    assert "cannot prove padding" in stderr
    assert "undefined" not in stderr


def test_l0c_to_ub_padding_preserves_an_empty_source():
    n = tirx.Var("n", "int32")
    mod = _make_fixpipe_module(src_extents=(4, n), params=(n,), assumptions=(n >= 0, n <= 4))
    copy = _find_copy(_normalize(mod))
    width = _region_extents(copy.args[0])[-1]
    for value in (0, 4):
        evaluated = _subst(width, {n: value})
        assert int(tvm_tirx.sym.Analyzer().simplify(evaluated)) == (8 if value else 0)


@pytest.mark.parametrize("dual,src_n,dst_n,expected_n", [(False, 4, 4, 8), (False, 10, 4, 8), (True, 10, 8, 16)])
def test_l0c_to_ub_lowered_descriptor_is_aligned(dual, src_n, dst_n, expected_n):
    dst_m = 2 if dual else 4

    @T.prim_func
    def main(A: T.Tensor((16, 16), "bfloat16"), B: T.Tensor((16, 16), "bfloat16"), C: T.Tensor((dst_m, dst_n), "float32")):
        with T.Kernel(1):
            a = T.alloc_l1((16, 16), "bfloat16")
            b = T.alloc_l1((16, 16), "bfloat16")
            accum = T.alloc_l0c((16, 16), "float32")
            ub = T.alloc_shared((dst_m, 16), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, accum, transpose_B=True, clear_accum=True)
            if dual:
                T.dual_copy(accum[:4, :src_n], ub[:, :dst_n])
            else:
                T.copy(accum[:4, :src_n], ub[:, :dst_n])
            T.copy(ub[:, :dst_n], C)

    descriptors = []

    @ir.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.AscendLowerTileOp":
                for node in calls(mod, "tl.ascend_copy_matrix_cc_to_ub"):
                    descriptors.append(tuple(int(node.args[i]) for i in (3, 5, 7)))

    with ir.transform.PassContext(instruments=[Capture()]):
        tilelang.lower(main, target="ascend")
    assert descriptors == [(expected_n, 16, int(dual))]


@pytest.mark.parametrize(
    "dtype,major_mn,transpose,source,destination,expected_source,expected_destination,pitch",
    [
        ("bfloat16", False, False, [24, 16], [24, 16], [32, 16], [32, 16], 2),
        ("bfloat16", False, False, [24, 16], [64, 32], [32, 16], [32, 16], 4),
        ("bfloat16", False, True, [24, 16], [16, 24], [32, 16], [16, 32], 1),
        ("float32", False, False, [17, 1], [17, 1], [32, 8], [32, 8], 2),
        ("float8_e4m3fn", False, False, [16, 17], [16, 17], [16, 32], [16, 32], 1),
        ("float8_e4m3fn", True, False, [17, 17], [17, 17], [32, 32], [32, 32], 2),
    ],
)
def test_l0_copy_regions_match_instruction_transfer(
    dtype, major_mn, transpose, source, destination, expected_source, expected_destination, pitch
):
    src = tirx.Var("src", tirx.TensorType((64, 64), dtype, "shared.l1"))
    dst = tirx.Var("dst", tirx.TensorType((64, 64), dtype, "shared.l0a"))
    layout = make_ascend_major_mn_layout if major_mn else make_ascend_nz_layout
    before = kernel(
        copy(src, dst, src_shape=source, dst_shape=destination, annotations={"transpose": ir.IntImm("int32", int(transpose))}),
        buffers=[src, dst],
        annotations={"layout_map": {src: layout(src), dst: layout(dst)}},
    )
    after = _normalize(before)
    operation = _find_copy(after)
    assert [int(x) for x in operation.args[0].args[2:]] == expected_source
    assert [int(x) for x in operation.args[1].args[2:]] == expected_destination
    ir.assert_structural_equal(after, _normalize(after))
    (load,) = calls(transform.AscendLowerTileOp()(after), "tl.ascend_load_cbuf_to_ca")
    assert int(load.args[7]) == pitch


@pytest.mark.parametrize("empty_operand", ["source", "destination"])
def test_l0_copy_normalization_preserves_dynamic_empty_transfer(empty_operand):
    n = tirx.Var("n", "int32")
    rows = prim.min(prim.max(n, -1), 24)
    src = tirx.Var("src", tirx.TensorType((32, 16), "bfloat16", "shared.l1"))
    dst = tirx.Var("dst", tirx.TensorType((32, 16), "bfloat16", "shared.l0a"))
    # A fixed source fits the destination whenever its symbolic size is positive.
    src_rows, dst_rows = (rows, 32) if empty_operand == "source" else (1, prim.min(prim.max(n, -1), 16))
    before = kernel(
        copy(src, dst, src_shape=[src_rows, 16], dst_shape=[dst_rows, 16]),
        buffers=[src, dst],
        params=[n],
        annotations={"layout_map": {src: make_ascend_nz_layout(src), dst: make_ascend_nz_layout(dst)}},
    )
    after = _normalize(before)
    operation = _find_copy(after)
    analyzer = tvm_tirx.sym.Analyzer()
    for value in (-1, 0, 1, 24):
        extents = [analyzer.simplify(_subst(operand.args[2], {n: value})) for operand in operation.args[:2]]
        expected = 0 if value <= 0 else (32 if value == 24 and empty_operand == "source" else 16)
        assert [int(x) for x in extents] == [expected, expected]
    lowered = transform.AscendLowerTileOp()(after)
    assert calls(lowered, "tl.ascend_load_cbuf_to_ca")
    (guard,) = nodes(lowered, ir.If)
    for value in (-1, 0, 1, 24):
        condition = analyzer.simplify(_subst(guard.condition, {n: value}))
        assert bool(condition) == (value > 0)


@pytest.mark.parametrize("dtype,source,expected", [("uint8", [24, 3], [32, 4]), ("uint16", [24, 3], [32, 3])])
def test_sf_source_uses_scale_pair_transfer_geometry(dtype, source, expected):
    src = tirx.Var("src", tirx.TensorType((32, 4), dtype, "shared.l1"))
    dst = tirx.Var("sf", tirx.TensorType((32, 4), dtype, "shared.l0a.sf"))
    before = kernel(
        copy(src, dst, src_shape=source, dst_shape=source),
        buffers=[src, dst],
        annotations={"layout_map": {src: make_ascend_sf_layout(src)}},
    )
    operation = _find_copy(_normalize(before))
    assert [int(x) for x in operation.args[0].args[2:]] == expected
    # The destination is a virtual handle describing the bound effective tile.
    assert [int(x) for x in operation.args[1].args[2:]] == source
