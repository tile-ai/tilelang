"""InsertNd2Nz recognizes physical layouts before scheduling."""

import pytest
import tvm_tirx
from tvm_tirx import ir, tirx
from tilelang.ascend import language as T, transform
from tilelang.language import proxy
from tilelang.layout import make_ascend_compact_nz_layout
from testing.ascend._ir import allocated_buffer, calls, copy, kernel, seq


def _decl_view(view, owner):
    return ir.Bind(view, ir.Call(ir.Op.get("tirx.decl_tensor"), [owner.data], ty_args=[view.ty], ty=view.ty))


def _module(*, rows=16, cols=128, padding=1, strides=None, staged=False, reshape=False, vf=None):
    src_shape = (2, rows, cols) if staged else (rows, cols)
    src_layout = proxy._make_tile_layout(src_shape, strides=strides) if strides is not None else None
    src = tirx.Var("src", tirx.TensorType(src_shape, "bfloat16", "shared.dyn", layout=src_layout))
    owner = tirx.Var("storage", tirx.TensorType((rows // 2, cols * 2), "bfloat16", "shared.dyn")) if reshape else src
    dst = tirx.Var("dst", tirx.TensorType((2, rows + padding, cols) if staged else (rows + padding, cols), "float32", "shared.dyn"))
    i = tirx.Var("stage", "int32")

    def region(buffer):
        ranges = [ir.Range.from_min_extent(i, 1)] if staged else []
        return ir.TensorRegion(buffer, ranges + [ir.Range(0, rows), ir.Range(0, cols)], ir.TensorRegionType())

    body = ir.Evaluate(T.copy(region(src), region(dst)))
    if vf:
        body = ir.RegionStmt(ir.Op.get("tl.code_block"), [], [], ir.DictAttrs({"tl.block_name": vf}), ir.SeqStmt([body]), [])
    if staged:
        body = ir.For(i, 0, 2, 1, ir.ForKind.DEFAULT, body if isinstance(body, ir.SeqStmt) else ir.SeqStmt([body]))
    if reshape:
        body = ir.SeqStmt([_decl_view(src, owner), body])
    return kernel(body, buffers=[owner, dst], annotations={"layout_map": {dst: make_ascend_compact_nz_layout(dst)}})


@pytest.mark.parametrize("case", ["plain", "staged", "reshape", "simd", "simt"])
def test_scatter_regions_and_vf_boundary(case):
    before = _module(staged=case == "staged", reshape=case == "reshape", vf={"simd": "SIMD_VF", "simt": "SIMT_VF"}.get(case))
    after = transform.InsertNd2Nz()(before)
    if case == "simt":
        ir.assert_structural_equal(after, before)
        return
    (scatter,) = calls(after, "tl.ascend_nd2nz_scatter")
    assert [int(x) for x in scatter.args[2:4]] == [16, 128]
    assert [str(x.value) for x in scatter.args[5:]] == ["bfloat16_t", "float"]
    assert not calls(after, "tl.tileop.ascend_copy")
    # The destination footprint includes the bank-conflict padding row.
    analyzer = tvm_tirx.sym.Analyzer()
    assert int(analyzer.simplify(scatter.args[0].args[1])) == 16 * 128
    assert int(analyzer.simplify(scatter.args[1].args[1])) == ((128 // 8 - 1) * 17 + 16) * 8
    if case == "staged":
        src_index = scatter.args[0].args[0].indices[0]
        dst_index = scatter.args[1].args[0].indices[0]
        assert src_index.same_as(dst_index)


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"padding": 0}, None),
        ({"strides": (256, 1)}, "compact trailing source matrix"),
        ({"staged": True, "strides": (2047, 128, 1)}, "32-byte-aligned source address"),
        ({"staged": True, "strides": (2048, 128, 1)}, None),
    ],
)
def test_scatter_storage_requirements(kwargs, error):
    before = _module(**kwargs)
    if error:
        with pytest.raises(ValueError, match=error):
            transform.InsertNd2Nz()(before)
    else:
        assert len(calls(transform.InsertNd2Nz()(before), "tl.ascend_nd2nz_scatter")) == 1


@pytest.mark.parametrize("padding", [0, 1, 7])
@pytest.mark.parametrize("parts", [1, 2, 4, 8])
def test_partial_nz_copy_uses_complete_storage_pitches(padding, parts):
    from tilelang.layout import make_ascend_nz_layout

    nz = tirx.Var("nz", tirx.TensorType((2, 64 + padding, 128), "bfloat16", "shared.dyn"))
    dst = tirx.Var("dst", tirx.TensorType((2, 64, 128), "bfloat16", "shared.l1"))
    rows = 64 // parts
    before = kernel(
        seq(
            *[
                copy(nz, dst, src_indices=[1, r, 16], dst_indices=[1, r, 32], src_shape=[1, rows, 64], dst_shape=[1, rows, 64])
                for r in range(0, 64, rows)
            ]
        ),
        buffers=[nz, dst],
        annotations={"layout_map": {nz: make_ascend_compact_nz_layout(nz), dst: make_ascend_nz_layout(dst)}},
    )
    after = transform.InsertNd2Nz()(before)
    copies = calls(after, "tl.ascend_nd2nz_post_copy")
    assert len(copies) == parts
    for i, call in enumerate(copies):
        assert [int(x) for x in call.args[2:6]] == [rows, 64, 64 + padding, 64]
        assert [int(x) for x in call.args[1].args[0].indices] == [1, i * rows, 16]
        assert [int(x) for x in call.args[0].args[0].indices] == [1, i * rows, 32]
        assert int(tvm_tirx.sym.Analyzer().simplify(call.args[1].args[1])) == (3 * (64 + padding) + rows) * 16


@pytest.mark.parametrize("padding", [0, 1, 7])
def test_partial_scatter_uses_destination_storage_pitch(padding):
    src = tirx.Var("src", tirx.TensorType((16, 128), "bfloat16", "shared.dyn"))
    dst = tirx.Var("dst", tirx.TensorType((64 + padding, 256), "bfloat16", "shared.dyn"))
    before = kernel(
        copy(src, dst, dst_indices=[32, 16], dst_shape=[16, 128]),
        buffers=[src, dst],
        annotations={"layout_map": {dst: make_ascend_compact_nz_layout(dst)}},
    )
    after = transform.InsertNd2Nz()(before)
    (scatter,) = calls(after, "tl.ascend_nd2nz_scatter")
    assert [int(x) for x in scatter.args[2:5]] == [16, 128, 64 + padding]
    assert [int(x) for x in scatter.args[1].args[0].indices] == [32, 16]


@pytest.mark.parametrize(
    "case,error",
    [
        ("out-of-bounds", "provably in bounds"),
        ("column-start", "C0-aligned"),
        ("column-width", "C0-aligned"),
        ("dtype", "dtype conversion"),
        ("destination-layout", "MajorK destination"),
    ],
)
def test_invalid_partial_nz_regions(case, error):
    from tilelang.layout import make_ascend_nz_layout, make_ascend_major_mn_layout

    src = tirx.Var("src", tirx.TensorType((64, 128), "bfloat16", "shared.dyn"))
    dst = tirx.Var("dst", tirx.TensorType((64, 128), "float16" if case == "dtype" else "bfloat16", "shared.l1"))
    rows = 65 if case == "out-of-bounds" else 32
    cols = 63 if case == "column-width" else 64
    before = kernel(
        copy(src, dst, src_indices=[0, 1 if case == "column-start" else 0], src_shape=[rows, cols], dst_shape=[rows, cols]),
        buffers=[src, dst],
        annotations={
            "layout_map": {
                src: make_ascend_compact_nz_layout(src),
                dst: (make_ascend_major_mn_layout if case == "destination-layout" else make_ascend_nz_layout)(dst),
            }
        },
    )
    with pytest.raises(ValueError, match=error):
        transform.InsertNd2Nz()(before)


@pytest.mark.parametrize("parts", [1, 2, 4])
def test_explicit_physical_view_pitch_does_not_depend_on_partition(parts):
    # The BF16 view retains the 8192-byte FP32 owner's capacity and 64-block
    # C0-group stride without allocating additional storage.
    owner = tirx.Var("owner", tirx.TensorType((32, 64), "float32", "shared.dyn"))
    view = tirx.Var("view", tirx.TensorType((4096,), "bfloat16", owner.ty.scope))
    dst = tirx.Var("dst", tirx.TensorType((4096,), "bfloat16", "shared.l1"))
    rows = 32 // parts
    before = kernel(
        seq(
            _decl_view(view, owner),
            *[
                ir.Evaluate(
                    T.ascend_nd2nz_post_copy(dst[(32 + r) * 16], view[r * 16], rows, 64, src_pitch=64, dst_pitch=64, dtype="bfloat16")
                )
                for r in range(0, 32, rows)
            ],
        ),
        buffers=[owner, dst],
    )
    after = transform.InsertNd2Nz()(before)
    copies = calls(after, "tl.ascend_nd2nz_post_copy")
    assert len(copies) == parts
    assert all([int(x) for x in call.args[2:6]] == [rows, 64, 64, 64] for call in copies)
    assert [int(x) for x in allocated_buffer(after, "owner").shape] == [32, 64]


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"src_pitch": 7}, "pitches >= rows"),
        ({"src_pitch": 65544}, "instruction field range"),
        ({"cols": 4096 * 16}, "instruction field range"),
        ({"offset": 1}, "32-byte-aligned"),
        ({"offset": 4000}, "physical span exceeds"),
    ],
)
def test_explicit_post_copy_rejects_invalid_geometry(kwargs, error):
    src = tirx.Var("src", tirx.TensorType((4096,), "bfloat16", "shared.dyn"))
    dst = tirx.Var("dst", tirx.TensorType((4096,), "bfloat16", "shared.l1"))
    args = {"src_pitch": 64, "dst_pitch": 64, "cols": 64, "offset": 0, **kwargs}
    call = T.ascend_nd2nz_post_copy(dst[0], src[args.pop("offset")], 8, dtype="bfloat16", **args)
    with pytest.raises(ValueError, match=error):
        transform.InsertNd2Nz()(kernel(ir.Evaluate(call), buffers=[src, dst]))


@pytest.mark.parametrize("rows,cols", [(0, 64), (8, 0)])
def test_empty_post_copy_does_not_compute_a_negative_span(rows, cols):
    src = tirx.Var("src", tirx.TensorType((4096,), "bfloat16", "shared.dyn"))
    dst = tirx.Var("dst", tirx.TensorType((4096,), "bfloat16", "shared.l1"))
    before = kernel(
        ir.Evaluate(T.ascend_nd2nz_post_copy(dst[0], src[0], rows, cols, src_pitch=64, dst_pitch=64, dtype="bfloat16")),
        buffers=[src, dst],
    )
    assert not calls(transform.InsertNd2Nz()(before), "tl.ascend_nd2nz_post_copy")


@pytest.mark.parametrize("source_rows,rows,pitch", [(1, 1, 1), (8, 8, 8), (17, 8, 32)])
def test_canonical_nz_source_pitch_includes_fractal_rounding(source_rows, rows, pitch):
    from tilelang.layout import make_ascend_nz_layout

    src = tirx.Var("src", tirx.TensorType((source_rows, 64), "bfloat16", "shared.dyn"))
    dst = tirx.Var("dst", tirx.TensorType((32, 64), "bfloat16", "shared.l1"))
    before = kernel(
        copy(src, dst, src_shape=[rows, 64], dst_shape=[rows, 64]),
        buffers=[src, dst],
        annotations={"layout_map": {src: make_ascend_nz_layout(src), dst: make_ascend_nz_layout(dst)}},
    )
    (call,) = calls(transform.InsertNd2Nz()(before), "tl.ascend_nd2nz_post_copy")
    assert [int(x) for x in call.args[2:6]] == [rows, 64, pitch, 32]


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("explicit_strides", [False, True])
def test_explicit_post_copy_uses_dense_physical_layout_strides(staged, explicit_strides):
    from tilelang.layout import make_ascend_nz_layout

    src_shape = (2, 65, 128) if staged else (65, 128)
    dst_shape = (2, 64, 16) if staged else (64, 16)
    src_strides = ((65 * 128, 128, 1) if staged else (128, 1)) if explicit_strides else None
    dst_strides = ((64 * 16, 16, 1) if staged else (16, 1)) if explicit_strides else None
    src = tirx.Var(
        "src",
        tirx.TensorType(
            src_shape,
            "bfloat16",
            "shared.dyn",
            layout=proxy._make_tile_layout(src_shape, strides=src_strides) if src_strides is not None else None,
        ),
    )
    dst = tirx.Var(
        "dst",
        tirx.TensorType(
            dst_shape,
            "bfloat16",
            "shared.l1",
            layout=proxy._make_tile_layout(dst_shape, strides=dst_strides) if dst_strides is not None else None,
        ),
    )
    prefix = (1,) if staged else ()
    before = kernel(
        ir.Evaluate(
            T.ascend_nd2nz_post_copy(dst[prefix + (0, 0)], src[prefix + (0, 16)], 64, 16, src_pitch=65, dst_pitch=64, dtype="bfloat16")
        ),
        buffers=[src, dst],
        annotations={"layout_map": {src: make_ascend_compact_nz_layout(src), dst: make_ascend_nz_layout(dst)}},
    )
    assert len(calls(transform.InsertNd2Nz()(before), "tl.ascend_nd2nz_post_copy")) == 1


@pytest.mark.parametrize("elem_offset,index,valid", [(16, 0, True), (1024, 0, True), (16, -16, False), (16, 16, False), (-16, 0, False)])
def test_explicit_post_copy_checks_capacity_relative_to_view(elem_offset, index, valid):
    owner = tirx.Var("owner", tirx.TensorType((2048,), "bfloat16", "shared.dyn"))
    view = tirx.Var(
        "view",
        tirx.TensorType(
            (1024,),
            "bfloat16",
            owner.ty.scope,
            layout=proxy._make_tile_layout((1024,), elem_offset=elem_offset),
        ),
    )
    dst = tirx.Var("dst", tirx.TensorType((1024,), "bfloat16", "shared.l1"))
    before = kernel(
        ir.SeqStmt(
            [
                _decl_view(view, owner),
                ir.Evaluate(T.ascend_nd2nz_post_copy(dst[0], view[index], 64, 16, src_pitch=64, dst_pitch=64, dtype="bfloat16")),
            ]
        ),
        buffers=[owner, dst],
    )
    if valid:
        assert len(calls(transform.InsertNd2Nz()(before), "tl.ascend_nd2nz_post_copy")) == 1
    else:
        with pytest.raises(ValueError, match="physical span exceeds"):
            transform.InsertNd2Nz()(before)
