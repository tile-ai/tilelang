"""AscendLowerTileOp maps logical copy regions to DMA instruction geometry."""

import math

import pytest
import tvm_ffi
import tvm_tirx
from tvm_tirx import ir, prim, tirx
from tilelang import transform as tl_transform
from tilelang.ascend import language as T, transform
from tilelang.language import proxy
from tilelang.layout import (
    make_ascend_nz_layout,
    make_ascend_l0c_layout,
    make_ascend_major_k_layout,
    make_ascend_major_mn_layout,
    make_ascend_sf_layout,
)
from testing.ascend._ir import allocated_buffer, calls, nodes, kernel


def _subst(expr, mapping):
    return tvm_ffi.structural_map(expr, (ir.Var, lambda v: ir.const(mapping[v], v.ty) if v in mapping else v))


def _buf(name, shape, dtype, scope="global", *, strides=None, elem_offset=None):
    layout = (
        proxy._make_tile_layout(shape, strides=strides, elem_offset=elem_offset)
        if (strides is not None or elem_offset is not None)
        else None
    )
    return tirx.Var(name, tirx.TensorType(shape, dtype, scope, layout=layout))


def _region(buffer, extents=None, mins=None):
    return ir.TensorRegion(
        buffer,
        [
            ir.Range.from_min_extent(m, e)
            for m, e in zip(mins if mins is not None else [0] * len(buffer.shape), extents if extents is not None else buffer.shape)
        ],
        ir.TensorRegionType(),
    )


def _lower(src, dst, src_region=None, dst_region=None, *, layouts=None, bindings=None, wrap=None, normalize=False, **kwargs):
    copy = T.copy(src_region if src_region is not None else src, dst_region if dst_region is not None else dst, **kwargs)
    buffers = [src, dst]
    for buffer in layouts or {}:
        if not any(buffer.same_as(b) for b in buffers):
            buffers.append(buffer)
    globals_ = [b for b in buffers if b.ty.scope == "global"]
    locals_ = [b for b in buffers if b.ty.scope != "global"]
    body = ir.Evaluate(copy)
    if wrap:
        body = wrap(body)
    allocs = [ir.Bind(b, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[b.ty], ty=b.ty)) for b in locals_]
    body_stmts = list(body.seq) if isinstance(body, ir.SeqStmt) else [body]
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root", "layout_map": layouts or {}, "tl.l0_sf_bindings": bindings or {}}),
        ir.SeqStmt([*allocs, *body_stmts]),
        [],
    )
    target = tvm_tirx.target.Target("ascend")
    params = list(globals_)
    params += [v for v in tirx.analysis.undefined_vars(root, params) if not any(v.same_as(p) for p in params)]
    func = tirx.Function(params, ir.SeqStmt([root]), None, ir.DictAttrs({"global_symbol": "main", "target": target}))
    mod = tvm_tirx.IRModule({"main": func})
    if normalize:
        mod = transform.NormalizeAscendFractalStorage()(mod)
    return tl_transform.LowerAccessPtr()(transform.AscendLowerTileOp()(mod))


def _equal(actual, expected):
    assert len(actual) == len(expected)
    analyzer = tvm_tirx.sym.Analyzer()
    for a, b in zip(actual, expected):
        assert analyzer.can_prove_equal(a, b), (a, b)


def _load_elem_offset(load: ir.TensorLoad):
    buf = load.source
    indices = list(load.indices)
    if buf.ty.layout is not None:
        return buf.ty.layout.apply(*indices).get("m", ir.IntImm("int32", 0))
    offset = ir.IntImm("int32", 0)
    stride = ir.IntImm("int32", 1)
    for idx, dim in zip(reversed(indices), reversed(list(buf.ty.shape))):
        offset = offset + idx * stride
        stride = stride * dim
    return offset


def _ptr_source(ptr):
    if isinstance(ptr, ir.Call) and isinstance(ptr.op, ir.Op):
        name = ptr.op.name
        if name == "tirx.address_of":
            return ptr.args[0].source
        if name == "tirx.tensor_data_ptr":
            return ptr.args[0]
        if name in ("tirx.ptr_byte_offset", "tirx.handle_add_byte_offset", "tirx.reinterpret"):
            return _ptr_source(ptr.args[0])
    return ptr


def _ptr_byte_offset(ptr):
    if isinstance(ptr, ir.Call) and isinstance(ptr.op, ir.Op):
        name = ptr.op.name
        if name == "tirx.address_of":
            load = ptr.args[0]
            dt = load.source.dtype
            bits = dt.bits * dt.lanes
            elem_off = _load_elem_offset(load)
            return elem_off * ir.IntImm(elem_off.ty.dtype, bits // 8) if bits % 8 == 0 else prim.floordiv(elem_off, 8 // bits)
        if name == "tirx.tensor_data_ptr":
            return ir.IntImm("int32", 0)
        if name in ("tirx.ptr_byte_offset", "tirx.handle_add_byte_offset"):
            base_off = _ptr_byte_offset(ptr.args[0])
            if isinstance(base_off, ir.IntImm) and int(base_off.value) == 0:
                return ptr.args[1]
            return base_off + ptr.args[1]
        if name == "tirx.reinterpret":
            return _ptr_byte_offset(ptr.args[0])
    raise AssertionError(f"Expected native pointer op, got {ptr}")


def _ptr_elem_offset(ptr):
    if isinstance(ptr, ir.Call) and isinstance(ptr.op, ir.Op):
        name = ptr.op.name
        if name == "tirx.address_of":
            return _load_elem_offset(ptr.args[0])
        if name == "tirx.tensor_data_ptr":
            return ir.IntImm("int32", 0)
        if name in ("tirx.ptr_byte_offset", "tirx.handle_add_byte_offset"):
            dt = ptr.ty.element_type.dtype
            bits = dt.bits * dt.lanes
            byte_off = _ptr_byte_offset(ptr)
            if bits % 8 == 0:
                return prim.floordiv(byte_off, ir.IntImm(byte_off.ty.dtype, bits // 8))
            return byte_off * ir.IntImm(byte_off.ty.dtype, 8 // bits)
    raise AssertionError(f"Expected native pointer op, got {ptr}")


@pytest.mark.parametrize("scope", ["shared.l0a", "shared.l0b"])
def test_whole_buffer_transpose_preserves_ascend_copy_geometry(scope):
    src = _buf("src", (32, 16), "bfloat16", "shared.l1")
    dst = _buf("dst", (16, 32), "bfloat16", scope)
    after = _lower(src, dst, layouts={src: make_ascend_nz_layout(src), dst: make_ascend_major_k_layout(dst)}, transpose=True)
    (load,) = calls(after, "tl.ascend_load_cbuf_to_ca" if scope.endswith("a") else "tl.ascend_load_cbuf_to_cb")
    assert int(load.args[8]) == 1


def test_whole_buffer_copy_accepts_symbolic_transposed_shapes():
    rows = tirx.Var("rows", "int32")
    src = _buf("src", (2 * rows, 16), "bfloat16", "shared.l1")
    dst = _buf("dst", (16, rows * 2), "bfloat16", "shared.l0a")
    copy = T.copy(src, dst, transpose=True)
    assert copy.op.name == "tl.tileop.ascend_copy"
    assert int(copy.attrs["transpose"]) == 1


def test_whole_buffer_copy_rejects_unequal_element_counts():
    src = _buf("src", (32, 16), "bfloat16", "shared.l1")
    dst = _buf("dst", (16, 64), "bfloat16", "shared.l0a")
    with pytest.raises(ValueError, match="Ascend T.copy src/dst element count mismatch"):
        T.copy(src, dst, transpose=True)


@pytest.mark.parametrize(
    "src_shape,dst_shape,src_extent,dst_extent,expected",
    [
        ((16,), (16,), (16,), (16,), (1, 64, 64, 64)),
        ((16,), (4, 64), (16,), (4, 4), (4, 16, 16, 256)),
        ((4, 8), (4, 16), (4, 4), (4, 4), (4, 16, 32, 64)),
        ((4, 64), (4, 1), (4, 1), (4, 1), (4, 4, 256, 4)),
    ],
    ids=["contiguous", "split-at-ub-row", "independent-pitches", "single-element-rows"],
)
@pytest.mark.parametrize("store", [False, True], ids=["gm-to-ub", "ub-to-gm"])
def test_dma_bursts_follow_both_physical_row_boundaries(src_shape, dst_shape, src_extent, dst_extent, expected, store):
    src = _buf("src", src_shape, "int32", "shared.dyn" if store else "global")
    dst = _buf("dst", dst_shape, "int32", "global" if store else "shared.dyn")
    after = _lower(src, dst, _region(src, src_extent), _region(dst, dst_extent))
    (copy,) = calls(after, "tl.ascend_copy_ubuf_to_gm" if store else "tl.ascend_copy_gm_to_ubuf")
    # Burst count, bytes per burst, source pitch, destination pitch (bytes).
    indices = (3, 4, 7, 6) if store else (3, 4, 9, 10)
    _equal([copy.args[i] for i in indices], expected)


@pytest.mark.parametrize("case", ["whole-buffer", "strided-slice", "symbolic-strided-slice"])
@pytest.mark.parametrize("store", [False, True], ids=["gm-to-ub", "ub-to-gm"])
def test_dma_copy_preserves_buffer_element_offsets(case, store):
    whole_buffer = case == "whole-buffer"
    src_offset = tirx.Var("src_offset", "int64") if case == "symbolic-strided-slice" else 256
    dst_offset = tirx.Var("dst_offset", "int64") if case == "symbolic-strided-slice" else 512
    shape = (256,) if whole_buffer else (4, 64)
    dtype = "uint8" if whole_buffer else "int32"
    src = _buf(
        "src",
        shape,
        dtype,
        "shared.dyn" if store else "global",
        strides=None if whole_buffer else (80, 1),
        elem_offset=src_offset,
    )
    dst = _buf(
        "dst",
        shape,
        dtype,
        "global" if store else "shared.dyn",
        strides=None if whole_buffer else (96, 1),
        elem_offset=dst_offset,
    )
    after = _lower(
        src,
        dst,
        None if whole_buffer else _region(src, [2, 16], [1, 8]),
        None if whole_buffer else _region(dst, [2, 16], [2, 16]),
    )
    (copy,) = calls(after, "tl.ascend_copy_ubuf_to_gm" if store else "tl.ascend_copy_gm_to_ubuf")
    dst_ptr, src_ptr = copy.args[:2]
    assert _ptr_source(src_ptr).same_as(src)
    assert _ptr_source(dst_ptr).same_as(dst)
    _equal(
        [_ptr_elem_offset(src_ptr), _ptr_elem_offset(dst_ptr)],
        [src_offset, dst_offset] if whole_buffer else [src_offset + 88, dst_offset + 208],
    )
    indices = (3, 4, 7, 6) if store else (3, 4, 9, 10)
    _equal([copy.args[i] for i in indices], [1, 256, 256, 256] if whole_buffer else [2, 64, 320, 384])


@pytest.mark.parametrize("store", [False, True], ids=["gm-to-ub", "ub-to-gm"])
@pytest.mark.parametrize("cols", [3, 4], ids=["partial-byte", "whole-byte"])
def test_packed_fp4_rows_require_whole_bytes(store, cols):
    src = _buf("src", (4, 64), "float4_e2m1fn", "shared.dyn" if store else "global")
    dst = _buf("dst", (4, 64), "float4_e2m1fn", "global" if store else "shared.dyn")
    if cols % 2:
        with pytest.raises(RuntimeError, match="packed sub-byte row must be byte-aligned"):
            _lower(src, dst, _region(src, [4, cols]), _region(dst, [4, cols]))
    else:
        after = _lower(src, dst, _region(src, [4, cols]), _region(dst, [4, cols]))
        (copy,) = calls(after, "tl.ascend_copy_ubuf_to_gm" if store else "tl.ascend_copy_gm_to_ubuf")
        _equal(copy.args[3:5], [4, 2])


def test_dynamic_rows_keep_the_stride_across_a_fixed_middle_axis():
    rows = tirx.Var("rows", "int32")
    src = _buf("src", (4, 2, 32), "float32")
    dst = _buf("dst", (4, 32), "float32", "shared.dyn")
    after = _lower(src, dst, _region(src, [rows, 1, 32]), _region(dst, [rows, 32]))
    (copy,) = calls(after, "tl.ascend_copy_gm_to_ubuf")
    _equal([copy.args[i] for i in (3, 4, 9, 10)], [rows, 128, 256, 128])
    # The guard belongs to instruction lowering, after scheduling sees the write.
    (guard,) = nodes(after, ir.If)
    for count in (0, 1, 4):
        condition = _subst(guard.condition, {rows: count})
        assert bool(tvm_tirx.sym.Analyzer().simplify(condition)) == (count > 0)


def test_fixed_outer_axis_affects_the_pointer_but_not_the_l1_row_pitch():
    group = tirx.Var("group", "int32")
    src = _buf("src", (4, 16, 64), "bfloat16", strides=(2000, 80, 1))
    dst = _buf("dst", (16, 64), "bfloat16", "shared.l1")
    after = _lower(src, dst, _region(src, [1, 16, 64], [group, 0, 0]), layouts={dst: make_ascend_nz_layout(dst)})
    (copy,) = calls(after, "tl.ascend_copy_gm_to_cbuf")
    _equal([copy.args[i] for i in (3, 5, 6)], [160, 16, 64])
    _equal([_ptr_elem_offset(copy.args[1])], [group * 2000])


@pytest.mark.parametrize("case", ["grouped", "tail"])
def test_fix_uses_destination_extent_and_preserves_source_pitch(case):
    rows = 16 if case == "grouped" else 128
    src = _buf("src", (rows, 16), "float32", "shared.l0c")
    dst = _buf(
        "dst",
        (4, 16, 16) if case == "grouped" else (200, 16),
        "float32",
        strides=(1000, 40, 1) if case == "grouped" else None,
    )
    region = _region(dst, [1, 8, 12], [2, 0, 0]) if case == "grouped" else _region(dst, [72, 16], [128, 0])
    after = _lower(src, dst, dst_region=region, layouts={src: make_ascend_l0c_layout(src)})
    (copy,) = calls(after, "tl.ascend_copy_matrix_cc_to_gm")
    _equal(copy.args[3:7], [12, 8, 40, 16] if case == "grouped" else [16, 72, 16, 128])


@pytest.mark.parametrize("dual,src_shape", [(0, (32, 64)), (1, (64, 64)), (2, (32, 128))], ids=["single", "split-m", "split-n"])
def test_fix_nz_uses_physical_panel_pitch_and_slice_origin(dual, src_shape):
    src = _buf("src", src_shape, "float32", "shared.l0c")
    dst = _buf("dst", (2, 64, 96), "float32", "shared")
    after = _lower(
        src,
        dst,
        dst_region=_region(dst, [1, 32, 64], [1, 16, 16]),
        layouts={src: make_ascend_l0c_layout(src), dst: make_ascend_l0c_layout(dst)},
        annotations={"dual_dst_ctl": dual},
        unit_flag_ctrl=3,
    )
    (copy,) = calls(after, "tl.ascend_copy_matrix_cc_to_ub")
    _equal(copy.args[3:8], [src_shape[1], src_shape[0], 64 * 16, src_shape[0], dual])
    _equal([_ptr_elem_offset(copy.args[0]), copy.args[10], copy.args[14]], [64 * 96 + 64 * 16 + 16 * 16, 3, 0])


@pytest.mark.parametrize("column,width", [(8, 32), (0, 24)])
def test_fix_nz_rejects_partial_column_panels(column, width):
    src = _buf("src", (32, width), "float32", "shared.l0c")
    dst = _buf("dst", (32, 64), "float32", "shared")
    with pytest.raises(ValueError, match="aligned to 16 elements"):
        _lower(
            src,
            dst,
            dst_region=_region(dst, [32, width], [0, column]),
            layouts={src: make_ascend_l0c_layout(src), dst: make_ascend_l0c_layout(dst)},
        )


def test_fix_nz_rejects_l1_float32_panel_width():
    src = _buf("src", (32, 64), "float32", "shared.l0c")
    dst = _buf("dst", (32, 64), "float32", "shared")
    with pytest.raises(ValueError, match="use make_ascend_l0c_layout"):
        _lower(src, dst, layouts={src: make_ascend_l0c_layout(src), dst: make_ascend_major_k_layout(dst)})


def test_fix_nz_rejects_noncompact_logical_strides():
    src = _buf("src", (32, 64), "float32", "shared.l0c")
    dst = _buf("dst", (32, 64), "float32", "shared", strides=(80, 1))
    with pytest.raises(ValueError, match="requires dense logical strides"):
        _lower(src, dst, layouts={src: make_ascend_l0c_layout(src), dst: make_ascend_l0c_layout(dst)})


@pytest.mark.parametrize("scope", ["shared.l1", "shared.dyn"])
def test_nonrepresentable_dma_geometry_is_rejected(scope):
    src = _buf("src", (2, 3, 4), "bfloat16", strides=(20, 5, 1) if scope == "shared.l1" else (14, 4, 1))
    dst = _buf("dst", (6, 4) if scope == "shared.l1" else (2, 3, 5), "bfloat16", scope)
    layout = {dst: make_ascend_nz_layout(dst)} if scope == "shared.l1" else {}
    with pytest.raises(RuntimeError, match="[Oo]uter-loop lowering"):
        _lower(src, dst, dst_region=_region(dst, [6, 4] if scope == "shared.l1" else [2, 3, 4]), layouts=layout)


@pytest.mark.parametrize("explicit", [False, True], ids=["compact-default", "explicit-l0-pitch"])
@pytest.mark.parametrize("symbolic", [False, True], ids=["static-region", "dynamic-region"])
@pytest.mark.parametrize(
    "src_scope,dst_scope",
    [
        ("shared.l1", "shared.l0a"),
        ("shared.l1", "shared.l0b"),
        ("shared.l1.dyn", "shared.l0a.dyn"),
        ("shared.l1.dyn", "shared.l0b.dyn"),
    ],
)
def test_l1_to_l0_compact_pitch_can_be_overridden(explicit, symbolic, src_scope, dst_scope):
    m, k = (prim.min(prim.max(tirx.Var(name, "int32"), 1), 64) for name in ("m", "k")) if symbolic else (17, 18)
    src = _buf("src", (64, 64), "bfloat16", src_scope)
    dst = _buf("dst", (64, 64), "bfloat16", dst_scope)
    after = _lower(
        src,
        dst,
        _region(src, [m, k]),
        _region(dst, [m, k]),
        layouts={src: make_ascend_nz_layout(src), dst: make_ascend_major_k_layout(dst)},
        l0_pitch=4 if explicit else None,
    )
    (copy,) = calls(after, "tl.ascend_load_cbuf_to_ca" if dst_scope.startswith("shared.l0a") else "tl.ascend_load_cbuf_to_cb")
    _equal(copy.args[4:8], [T.ceildiv(m, 16), T.ceildiv(k, 16), 4, 4 if explicit else T.ceildiv(m, 16)])


@pytest.mark.parametrize(
    "dtype,major_mn,transpose,leading,offset,geometry",
    [
        ("bfloat16", False, False, False, 4608, [2, 4, 2, 4, 4, 4, 0]),
        ("bfloat16", True, False, True, 5120, [2, 4, 2, 4, 4, 8, 1]),
        ("bfloat16", False, True, False, 5120, [2, 4, 2, 4, 4, 8, 1]),
        ("bfloat16", True, True, False, 4608, [2, 4, 2, 4, 4, 4, 0]),
        ("float32", True, False, False, 4608, [2, 8, 2, 8, 4, 8, 1]),
        ("float8_e4m3fn", True, False, False, 10240, [4, 2, 4, 2, 8, 8, 1]),
    ],
    ids=["ordinary", "v-leading-plane", "explicit-transpose", "transpose-cancels", "fp32", "fp8"],
)
def test_partial_l0_copy_uses_full_pitch_and_mapped_destination_origin(dtype, major_mn, transpose, leading, offset, geometry):
    rows = 128 if dtype == "float8_e4m3fn" else 64
    plane = [2, 3] if leading else []
    index = [1, 2] if leading else []
    src = _buf("src", (*plane, rows, 128), dtype, "shared.l1")
    dst = _buf("dst", (*plane, *((128, rows) if transpose else (rows, 128))), dtype, "shared.l0b")
    shape, origin = [rows // 2, 64], [rows // 2, 64]
    after = _lower(
        src,
        dst,
        _region(src, [1] * len(plane) + shape, index + origin),
        _region(dst, [1] * len(plane) + (shape[::-1] if transpose else shape), index + (origin[::-1] if transpose else origin)),
        layouts={src: make_ascend_major_k_layout(src), dst: (make_ascend_major_mn_layout if major_mn else make_ascend_major_k_layout)(dst)},
        transpose=transpose,
        l0_pitch=geometry[5],
    )
    (load,) = calls(after, "tl.ascend_load_cbuf_to_cb")
    base = 5 * rows * 128 if leading else 0
    _equal([_ptr_elem_offset(load.args[0]), _ptr_elem_offset(load.args[1])], [base + offset, base])
    _equal(load.args[2:], geometry)


@pytest.mark.parametrize(
    "src_min,dst_min,extent,l0_pitch,diagnostic",
    [
        ([0, 0], [32, 0], [32, 32], None, "requires an explicit l0_pitch"),
        ([0, 0], [8, 0], [16, 32], 4, "destination row16 origin"),
        ([0, 0], [16, 8], [16, 32], 4, "destination C0 origin"),
        ([8, 0], [16, 0], [16, 32], 4, "source row16 origin"),
        ([0, 0], [48, 0], [32, 32], 4, "destination region exceeds"),
        ([48, 0], [16, 0], [32, 32], 4, "source region exceeds"),
        ([0, 0], [16, 0], [24, 32], 4, "source row16 extent"),
    ],
)
@pytest.mark.parametrize("normalize", [False, True], ids=["lower", "normalize-and-lower"])
def test_partial_l0_copy_rejects_misalignment_and_offset_overflow(src_min, dst_min, extent, l0_pitch, diagnostic, normalize):
    src = _buf("src", (64, 64), "bfloat16", "shared.l1")
    dst = _buf("dst", (64, 64), "bfloat16", "shared.l0a")
    with pytest.raises(ValueError, match=diagnostic):
        _lower(
            src,
            dst,
            _region(src, extent, src_min),
            _region(dst, extent, dst_min),
            layouts={src: make_ascend_major_k_layout(src), dst: make_ascend_major_k_layout(dst)},
            l0_pitch=l0_pitch,
            normalize=normalize,
        )


@pytest.mark.parametrize(
    "v_layout,oversized,full_m",
    [(False, False, False), (True, False, False), (False, True, False), (False, False, True)],
    ids=["q-compact-m", "v-compact-n", "oversized", "full-m-partial-drain"],
)
def test_explicit_l0_pitch_controls_offsets_and_keeps_plane_capacity(v_layout, oversized, full_m):
    src = _buf("src", (2, 64, 64), "bfloat16", "shared.l1")
    a = _buf("a", (2, 64, 64), "bfloat16", "shared.l0a")
    b = _buf("b", (2, 64, 64), "bfloat16", "shared.l0b")
    c = _buf("c", (2, 64, 64), "float32", "shared.l0c")
    ub = _buf("ub", (16, 64), "float32", "shared")
    dst = b if v_layout else a
    m, n = (64, 24) if v_layout else (24, 64)
    if full_m:
        m = 64
    pitch = ((n if v_layout else m) + 15) // 16
    statements = []
    for part in range(2):
        origin = [1, part * 32, 0] if v_layout else [1, 0, part * 32]
        region = [1, 64 if oversized or full_m else 32, 32]
        statements.append(ir.Evaluate(T.copy(_region(src, region, origin), _region(dst, region, origin), l0_pitch=pitch)))
    if not v_layout:
        statements.append(ir.Evaluate(T.copy(_region(c, [1, 16, 64], [1, 0, 0]), ub, l0_pitch=pitch)))
    mod = kernel(
        ir.SeqStmt(statements),
        buffers=[src, a, b, c, ub],
        annotations={
            "layout_map": {
                src: make_ascend_major_k_layout(src),
                a: make_ascend_major_k_layout(a),
                b: (make_ascend_major_mn_layout if v_layout else make_ascend_major_k_layout)(b),
                c: make_ascend_l0c_layout(c),
            },
        },
    )
    if oversized:
        with pytest.raises(ValueError, match="l0_pitch"):
            transform.AscendLowerTileOp()(mod)
        return
    after = tl_transform.LowerAccessPtr()(transform.AscendLowerTileOp()(mod))
    loads = calls(after, "tl.ascend_load_cbuf_to_cb" if v_layout else "tl.ascend_load_cbuf_to_ca")
    _equal([load.args[7] for load in loads], [pitch, pitch])
    for load in loads:
        assert load.args[0].op.name == "tirx.ptr_byte_offset"
    _equal([load.args[0].args[1] for load in loads], [4096 * 2, (4096 + 2 * pitch * 256) * 2])
    _equal([_ptr_elem_offset(load.args[1]) for load in loads], [4096, 4096])
    assert math.prod(int(x) for x in allocated_buffer(after, dst.name).shape) == 2 * 64 * 64
    if not v_layout:
        (drain,) = calls(after, "tl.ascend_copy_matrix_cc_to_ub")
        _equal([drain.args[6]], [pitch * 16])  # Only 16 rows are drained; l0_pitch describes the larger tile.


@pytest.mark.parametrize(
    "src_scope,dst_scope,pitch",
    [
        ("shared.l0c", "global", 4),
        ("shared.l0c.dyn", "global", 4),
        ("shared.l0c.dyn", "shared", 4),
        ("shared.l0c.dyn", "shared.dyn", 4),
        ("shared.l0c", "global", 1),
        ("shared.l0c", "global", 5),
        ("shared.l0c", "shared", 1),
        ("shared.l0c", "shared", 5),
    ],
)
def test_l0c_copy_explicit_pitch_covers_region_and_fits_capacity(src_scope, dst_scope, pitch):
    src = _buf("src", (64, 64), "float32", src_scope)
    dst = _buf("dst", (32, 64), "float32", dst_scope)

    def lower():
        return _lower(src, dst, _region(src, [32, 64]), layouts={src: make_ascend_l0c_layout(src)}, l0_pitch=pitch)

    if pitch != 4:
        with pytest.raises(ValueError, match="l0_pitch must cover the source region and fit capacity"):
            lower()
    else:
        (drain,) = calls(lower(), "tl.ascend_copy_matrix_cc_to_gm" if dst_scope == "global" else "tl.ascend_copy_matrix_cc_to_ub")
        _equal([drain.args[6]], [64])


def test_explicit_dynamic_l0_pitch_maps_each_iteration_independently():
    src = _buf("src", (64, 64), "bfloat16", "shared.l1")
    dst = _buf("dst", (64, 64), "bfloat16", "shared.l0a")
    i = tirx.Var("i", "int32")
    after = _lower(
        src,
        dst,
        _region(src, [32 + 16 * i, 32], [0, 32]),
        _region(dst, [32 + 16 * i, 32], [0, 32]),
        layouts={src: make_ascend_major_k_layout(src), dst: make_ascend_major_k_layout(dst)},
        l0_pitch=2 + i,
        wrap=lambda body: ir.For(i, 0, 3, 1, ir.ForKind.DEFAULT, ir.SeqStmt([body])),
    )
    (load,) = calls(after, "tl.ascend_load_cbuf_to_ca")
    assert load.args[0].op.name == "tirx.ptr_byte_offset"
    _equal([load.args[7], load.args[0].args[1]], [2 + i, 2 * (2 + i) * 256 * 2])


@pytest.mark.parametrize("l0_pitch,error", [(0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)])
def test_copy_l0_pitch_rejects_invalid_values(l0_pitch, error):
    src = _buf("src", (64, 64), "bfloat16", "shared.l1")
    dst = _buf("dst", (64, 64), "bfloat16", "shared.l0a")
    with pytest.raises(error, match="l0_pitch"):
        T.copy(src, dst, l0_pitch=l0_pitch)


def test_copy_l0_pitch_is_only_supported_on_l0_paths():
    src = _buf("src", (64, 64), "bfloat16")
    dst = _buf("dst", (64, 64), "bfloat16", "shared.l1")
    with pytest.raises(ValueError, match="l0_pitch is supported only"):
        T.copy(src, dst, l0_pitch=4)


def test_pad_value_is_set_before_the_padded_dma():
    @T.prim_func
    def before(src: T.Tensor((4, 30), "float32")):
        dst = T.alloc_shared((4, 32), "float32")
        T.copy(src, dst[:, :30], pad_value=0.0)

    target = tvm_tirx.target.Target("ascend")
    after = transform.AscendLowerTileOp()(tvm_tirx.IRModule({"main": before.with_attr("target", target)}))
    (copy,) = calls(after, "tl.ascend_copy_gm_to_ubuf")
    _equal([copy.args[i] for i in (3, 4, 5, 6, 7, 9, 10)], [4, 120, 0, 2, 1, 120, 128])
    body = after["main"].body
    assert isinstance(body, ir.SeqStmt)
    assert body.seq[1].value.op.name == "tl.ascend_set_copy_pad_value"
    assert float(body.seq[1].value.args[0]) == 0.0
    assert body.seq[2].value.same_as(copy)


@pytest.mark.parametrize("implicit", [False, True], ids=["explicit-transpose", "layout-transpose"])
@pytest.mark.parametrize(
    "dtype,mn,k,dst_k,error",
    [
        ("bfloat16", 24, 32, 32, None),
        ("float8_e4m3fn", 64, 64, 64, None),
        ("float8_e4m3fn", 64, 48, 48, "m_step to be divisible by 2"),
        ("float8_e4m3fn", 64, 16, 32, "m_step to be divisible by 2"),
        ("float32", 32, 24, 32, None),
        ("float32", 24, 32, 32, "k_step to be divisible by 2"),
        ("float32", 32, 24, 24, "only covers 3x2"),
    ],
)
def test_transposed_load_validates_physical_groups_and_destination_capacity(implicit, dtype, mn, k, dst_k, error):
    src = _buf("src", (64, 64), dtype, "shared.l1")
    dst = _buf("dst", (dst_k, mn) if implicit else (mn, dst_k), dtype, "shared.l0a")
    layouts = {src: make_ascend_nz_layout(src), dst: make_ascend_major_mn_layout(dst) if implicit else make_ascend_major_k_layout(dst)}

    def run():
        return _lower(src, dst, _region(src, [k, mn]), layouts=layouts, transpose=not implicit)

    if error:
        with pytest.raises(ValueError, match=error):
            run()
    else:
        (load,) = calls(run(), "tl.ascend_load_cbuf_to_ca")
        assert int(load.args[8]) == 1


@pytest.mark.parametrize("axis,diagnostic", [(0, "source row16 origin"), (1, "source C0 origin")])
@pytest.mark.parametrize("misaligned", [False, True])
def test_alignment_checks_only_nonempty_iterations_but_preserves_the_guard(axis, diagnostic, misaligned):
    i = tirx.Var("i", "int32")
    start = prim.min(i * 16, 40)
    extent = prim.min(16, 40 - start)
    src = _buf("src", (64, 64), "bfloat16", "shared.l1")
    dst = _buf("dst", (16, 16), "bfloat16", "shared.l0a")
    mins, extents = [0, 0], [16, 16]
    mins[axis], extents[axis] = start + (8 if misaligned else 0), extent

    def run():
        return _lower(
            src,
            dst,
            _region(src, extents, mins),
            transpose=True,
            layouts={src: make_ascend_nz_layout(src), dst: make_ascend_major_k_layout(dst)},
            wrap=lambda body: ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, ir.SeqStmt([body])),
        )

    if misaligned:
        with pytest.raises(ValueError, match=diagnostic):
            run()
    else:
        after = run()
        (guard,) = nodes(after, ir.If)
        assert calls(guard.then_case, "tl.ascend_load_cbuf_to_ca")
        for iteration in range(4):
            condition = _subst(guard.condition, {i: iteration})
            assert bool(tvm_tirx.sym.Analyzer().simplify(condition)) == (iteration < 3)


def test_simt_copy_is_lowered_per_thread_and_does_not_change_later_dma():
    src = _buf("src", (64,), "float32")
    dst = _buf("dst", (64,), "float32", "shared.dyn")
    # This prefix is the thread-domain marker emitted by the SimtVF frontend.
    tx = tirx.Var("simtvf_thread", "int32")

    def wrap(copy):
        launch = ir.RegionStmt(
            ir.Op.get("tirx.launch_thread"),
            [ir.StringImm("threadIdx.x"), 32],
            [tx],
            ir.DictAttrs({}),
            ir.SeqStmt([copy]),
            [],
        )
        vf = ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [],
            [],
            ir.DictAttrs({"tl.block_name": "SIMT_VF"}),
            ir.SeqStmt([launch]),
            [],
        )
        return ir.SeqStmt([vf, copy])

    after = _lower(src, dst, wrap=wrap)
    (vf,) = [block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMT_VF"]
    assert not calls(vf, "tl.ascend_copy_gm_to_ubuf")
    assert any(load.source.same_as(src) for load in nodes(vf, ir.TensorLoad))
    assert any(store.dest.same_as(dst) for store in nodes(vf, ir.TensorStore))
    assert len(calls(after, "tl.ascend_copy_gm_to_ubuf")) == 1


@pytest.mark.parametrize(
    "leading,index,scope,transposed,dtype,pack",
    [
        pytest.param((), (), "shared.l0a", False, "uint16", 1, id="compact-a"),
        pytest.param((3,), (1,), "shared.l0b", False, "uint16", 1, id="leading-b"),
        pytest.param((2, 3), (1, 2), "shared.l0a", False, "uint8", 2, id="two-leading-byte-scales"),
        pytest.param((2, 3), (1, 2), "shared.l0b", True, "uint16", 1, id="two-leading-transposed-b"),
        pytest.param((), (), "shared.l0a", True, "uint8", 2, id="transposed-a-byte-scales"),
    ],
)
def test_sf_copy_uses_bound_data_address_and_compact_pitch(leading, index, scope, transposed, dtype, pack):
    # No GEMM and no multi-buffer metadata: every leading dimension is ordinary.
    data = _buf("data", (*leading, *((128, 64) if transposed else (64, 128))), "float8_e4m3fn", scope)
    sf = _buf("sf", (*leading, 64, 2 * pack), dtype, scope + ".sf")
    src = _buf("source", (64, 4 * pack), dtype, "shared.l1")
    after = _lower(
        src,
        sf,
        _region(src, [32, pack], [16, pack]),
        _region(sf, [*([1] * len(leading)), 32, pack], [*index, 0, 0]),
        layouts={src: make_ascend_sf_layout(src), data: (make_ascend_major_mn_layout if transposed else make_ascend_major_k_layout)(data)},
        bindings={sf: data},
    )
    (load,) = calls(after, "tl.ascend_load_ca_sf" if scope.endswith("a") else "tl.ascend_load_cb_sf")
    tile = 0
    for size, position in zip(leading, index):
        tile = tile * size + position
    assert _ptr_source(load.args[0]).same_as(allocated_buffer(after, "data"))
    _equal([_ptr_elem_offset(load.args[0])], [tile * 64 * 128])
    _equal(load.args[2:], [1, 1, 2, 1, 4, 1])


@pytest.mark.parametrize(
    "case,diagnostic",
    [
        ("row-origin", "source origin"),
        ("pair-origin", "source origin"),
        ("dst-origin", "zero-origin"),
        ("capacity", "bound data allocation"),
        ("compact-region", "compact destination region"),
        ("short-source", "compact destination region"),
    ],
)
def test_sf_copy_rejects_unrepresentable_physical_regions(case, diagnostic):
    src = _buf("src", (32, 8), "uint8", "shared.l1")
    data = _buf("data", (32, 128), "float8_e4m3fn", "shared.l0a")
    sf = _buf("sf", (32, 8), "uint8", "shared.l0a.sf")
    src_extents = [16, 8 if case == "capacity" else 2 if case == "short-source" else 4]
    dst_extents = [16, 8 if case == "capacity" else 2 if case == "compact-region" else 4]
    with pytest.raises(RuntimeError, match=diagnostic):
        _lower(
            src,
            sf,
            _region(src, src_extents, [1 if case == "row-origin" else 0, 1 if case == "pair-origin" else 0]),
            _region(sf, dst_extents, [1 if case == "dst-origin" else 0, 0]),
            layouts={src: make_ascend_sf_layout(src), data: make_ascend_major_k_layout(data)},
            bindings={sf: data},
        )


@pytest.mark.parametrize(
    "axis,lower_bound,upper_bound,valid",
    [
        pytest.param("mn", 0, 32, True, id="bounded-mn"),
        pytest.param("mn", 0, 64, False, id="unknown-mn"),
        pytest.param("mn", 33, 64, False, id="overflow-mn"),
        pytest.param("mn", 33, 32, True, id="unreachable-mn"),
        pytest.param("k", 0, 2, True, id="bounded-k"),
        pytest.param("k", 0, 8, False, id="unknown-k"),
        pytest.param("k", 3, 8, False, id="overflow-k"),
        pytest.param("k", 3, 2, True, id="unreachable-k"),
    ],
)
def test_dynamic_sf_copy_requires_proven_data_capacity(axis, lower_bound, upper_bound, valid):
    n = tirx.Var("n", "int32")
    src = _buf("src", (64, 8), "uint16", "shared.l1")
    sf = _buf("sf", (64, 8), "uint16", "shared.l0a.sf")
    data = _buf("data", (32, 128), "float8_e4m3fn", "shared.l0a")
    extents = [n, 1] if axis == "mn" else [16, n]

    def lower():
        return _lower(
            src,
            sf,
            _region(src, extents),
            _region(sf, extents),
            layouts={src: make_ascend_sf_layout(src), data: make_ascend_major_k_layout(data)},
            bindings={sf: data},
            wrap=lambda body: ir.If(prim.And(n >= lower_bound, n <= upper_bound), ir.SeqStmt([body]), None),
        )

    if not valid:
        with pytest.raises(RuntimeError, match="must fit its bound data allocation"):
            lower()
        return
    (load,) = calls(lower(), "tl.ascend_load_ca_sf")
    if lower_bound <= upper_bound:
        _equal(load.args[4:6], [prim.floordiv(n + 15, 16), 1] if axis == "mn" else [1, n])


@pytest.mark.parametrize("major_mn,pitch,offset", [(False, 4, 8704), (True, 8, 12288)], ids=["qk", "pv"])
def test_address_backed_l0_view_remaps_partial_copy_origin(major_mn, pitch, offset):
    """A view has no alloc_buffer entry, but its DMA origin still uses NZ."""
    import re
    import tilelang

    @T.prim_func
    def main():
        with T.Kernel(1):
            src = T.alloc_l1((32, 128), "bfloat16")
            storage = T.alloc_l0b((16384,), "bfloat16")
            dst = T.make_tensor_from_addr(
                T.access_ptr(storage[0], "rw", extent=16384), (2, 64, 128), "bfloat16", storage_scope="shared.l0b"
            )
            T.annotate_layout(
                {
                    src: make_ascend_major_k_layout(src),
                    dst: make_ascend_major_mn_layout(dst) if major_mn else make_ascend_major_k_layout(dst),
                }
            )
            with T.Cube():
                T.copy(src, dst[1, 32:, :], l0_pitch=pitch)

    with ir.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        lowered = tilelang.lower(main, target="ascend")
    source = lowered.kernel_source
    instruction = "asc_copy_l12l0b_transpose" if major_mn else "asc_copy_l12l0b"
    assert re.search(rf"{instruction}\(.*dst\)\s*\+\s*{offset * 2}\)\)", source) or re.search(
        rf"{instruction}\(.*dst \+ {offset}\)", source
    ), source
    # The remapped data variable must still be defined by the pointer binding.
    assert re.search(r"__cb__ bfloat16_t\s*\*\s*dst\s*=", source), source


@pytest.mark.parametrize(
    "storage_dtype,view_dtype,view_cols",
    [("float32", "bfloat16", 256), ("bfloat16", "float32", 64), ("float32", "float32", 64)],
    ids=["narrow", "widen", "same-width-reshape"],
)
@pytest.mark.parametrize("prefix", [0, 64])
@pytest.mark.parametrize("row,col", [(0, 0), (1, 16)])
@pytest.mark.parametrize("annotate_view", [False, True], ids=["ordinary-view", "explicit-view"])
def test_dma_reinterpreted_view_prefix_uses_pointer_element_units(storage_dtype, view_dtype, view_cols, prefix, row, col, annotate_view):
    """Both DMA directions must agree with the view's byte address."""
    import tilelang

    storage_bytes = ir.PrimType(storage_dtype).dtype.bits // 8
    view_bytes = ir.PrimType(view_dtype).dtype.bits // 8
    view_rows = 512 * storage_bytes // (view_cols * view_bytes)

    @T.prim_func
    def main(A: T.Tensor((2, 32), view_dtype), O: T.Tensor((2, 32), view_dtype)):
        with T.Kernel(1):
            storage = T.alloc_shared((4, 128), storage_dtype)
            view = T.view(storage, shape=(view_rows, view_cols), dtype=view_dtype)
            T.annotate_layout({storage: tilelang.layout.Layout((4, 128), lambda r, c: r * 128 + c + prefix)})
            if annotate_view:
                T.annotate_layout(
                    {
                        view: tilelang.layout.Layout(
                            (view_rows, view_cols), lambda r, c: r * view_cols + c + prefix * storage_bytes // view_bytes
                        )
                    }
                )
            with T.Vector():
                T.copy(A, view[row : row + 2, col : col + 32])
                T.copy(view[row : row + 2, col : col + 32], O)

    captured = []

    @ir.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.AscendLowerTileOp":
                captured.append(mod)

    with ir.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}, instruments=[Capture()]):
        tilelang.lower(main, target="ascend")

    assert len(captured) == 1
    lowered = tl_transform.LowerAccessPtr()(captured[0])
    (load,) = calls(lowered, "tl.ascend_copy_gm_to_ubuf")
    (store,) = calls(lowered, "tl.ascend_copy_ubuf_to_gm")
    # Only the view's own annotation selects the prefix. The owner's layout
    # changes its allocation size, but never the view's addressing.
    expected_bytes = (prefix * storage_bytes if annotate_view else 0) + (row * view_cols + col) * view_bytes
    for ptr in (load.args[0], store.args[1]):
        assert ptr.op.name in ("tirx.address_of", "tirx.ptr_byte_offset", "tirx.tensor_data_ptr")
        assert isinstance(ptr.ty, ir.PtrType) and ptr.ty.element_type.dtype == view_dtype
        _equal([_ptr_byte_offset(ptr)], [expected_bytes])


@pytest.mark.parametrize("normalize", [False, True])
def test_sf_tail_source_fits_its_fractal_allocation(normalize):
    src = _buf("src", (24, 4), "uint8", "shared.l1")
    data = _buf("data", (32, 128), "float8_e4m3fn", "shared.l0a")
    sf = _buf("sf", (24, 4), "uint8", "shared.l0a.sf")
    after = _lower(
        src,
        sf,
        layouts={src: make_ascend_sf_layout(src), data: make_ascend_major_k_layout(data)},
        bindings={sf: data},
        normalize=normalize,
    )
    (load,) = calls(after, "tl.ascend_load_ca_sf")
    _equal(load.args[4:8], [2, 2, 2, 2])
