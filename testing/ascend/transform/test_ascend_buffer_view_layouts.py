"""Layouts belong to buffer views; pointers and allocations retain that split."""

import pytest
import tilelang
import tilelang.testing
import tvm_tirx as tvm
from tvm_tirx import ir, tirx
from tilelang.ascend import language as T, transform
from tilelang.layout import Fragment, Layout, make_ascend_major_k_layout, make_ascend_major_mn_layout

from testing.ascend._ir import calls, copy, kernel, nodes


def _decl_view(view, owner):
    return ir.Bind(view, ir.Call(ir.Op.get("tirx.decl_tensor"), [owner.data], ty_args=[view.ty], ty=view.ty))


def _decl_roots(ir_node):
    return {
        b.var: b.value.args[0].args[0]
        for b in nodes(ir_node, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.decl_tensor"
    }


def _kernel_root(mod):
    return next(r for r in nodes(mod, ir.RegionStmt) if r.op.name == "tl.kernel_root")


def _views():
    owner = tirx.Var("owner", tirx.TensorType((8, 16), "float32", "shared"))
    view = tirx.Var("view", tirx.TensorType(owner.shape, owner.dtype, owner.ty.scope))
    return owner, view, Layout(owner.shape, lambda i, j: (i, j)), Layout(view.shape, lambda i, j: (j, i))


@pytest.mark.parametrize("region", [None, "SIMT_VF", "SIMD_VF"])
def test_explicit_layouts_remain_attached_to_each_view(region):
    owner, view, first, second = _views()
    body = ir.SeqStmt([ir.Evaluate(owner[3, 5]), ir.Evaluate(view[3, 5])])
    annotations = {"layout_map": {owner: first, view: second}}
    if region:
        if region == "SIMT_VF":
            tx = tirx.Var("tx", "int32")
            body = ir.RegionStmt(ir.Op.get("tirx.launch_thread"), [ir.StringImm("threadIdx.x"), 32], [tx], ir.DictAttrs({}), body, [])
        body = ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [],
            [],
            ir.DictAttrs({"tl.block_name": region, **annotations}),
            body if isinstance(body, ir.SeqStmt) else ir.SeqStmt([body]),
            [],
        )
        annotations = {}
    mod = kernel(ir.SeqStmt([_decl_view(view, owner), body]), buffers=[owner], annotations=annotations)
    inferred = transform.AscendLayoutInference()(mod)
    layouts = _kernel_root(inferred).attrs["layout_map"]
    assert layouts[owner].is_equal(first)
    assert layouts[view].is_equal(second)


@pytest.mark.parametrize("annotate_owner", [True, False], ids=["owner", "unused-view"])
def test_unannotated_reshape_does_not_inherit_a_memory_layout(annotate_owner):
    owner, _, layout, _ = _views()
    view = tirx.Var("reshaped", tirx.TensorType((4, 32), owner.dtype, owner.ty.scope))
    annotations = {owner: layout} if annotate_owner else {view: layout.reshape(view.shape)}
    accessed = view if annotate_owner else owner
    mod = kernel(
        ir.SeqStmt([_decl_view(view, owner), ir.Evaluate(accessed[1, 7])]), buffers=[owner], annotations={"layout_map": annotations}
    )
    inferred = transform.AscendLayoutInference()(mod)
    layouts = _kernel_root(inferred).attrs["layout_map"]
    annotated = owner if annotate_owner else view
    assert layouts[annotated].is_equal(annotations[annotated])
    assert accessed not in layouts


@pytest.mark.parametrize("access_annotated_view", [True, False], ids=["accessed-view", "unused-view"])
def test_unannotated_access_is_independent_of_distinct_alias_layouts(access_annotated_view):
    owner, view, first, second = _views()
    unknown = tirx.Var("unknown", tirx.TensorType(owner.shape, owner.dtype, owner.ty.scope))
    accessed = (owner, view, unknown) if access_annotated_view else (owner, unknown)
    body = ir.SeqStmt([_decl_view(view, owner), _decl_view(unknown, owner), *[ir.Evaluate(buf[0, 0]) for buf in accessed]])
    mod = kernel(body, buffers=[owner], annotations={"layout_map": {owner: first, view: second}})
    inferred = transform.AscendLayoutInference()(mod)
    layouts = _kernel_root(inferred).attrs["layout_map"]
    assert layouts[owner].is_equal(first)
    assert layouts[view].is_equal(second)
    assert unknown not in layouts


@pytest.mark.parametrize(
    "src_scope,dst_scope,alias_on_source",
    [
        ("global", "shared.l1", False),
        ("shared.l1", "shared.l0a", True),
        ("shared.l1", "shared.l0b", True),
        ("shared.l1", "shared.l0a", False),
        ("shared.l1", "shared.l0b", False),
    ],
)
def test_copy_defaults_do_not_inherit_another_view_layout(src_scope, dst_scope, alias_on_source):
    owner = tirx.Var("owner", tirx.TensorType((32, 32), "bfloat16", src_scope if alias_on_source else dst_scope))
    view = tirx.Var("view", tirx.TensorType(owner.shape, owner.dtype, owner.ty.scope))
    other = tirx.Var("other", tirx.TensorType(owner.shape, owner.dtype, dst_scope if alias_on_source else src_scope))
    layout = make_ascend_major_mn_layout(owner)
    copy_stmt = copy(view, other) if alias_on_source else copy(other, view)
    body = ir.SeqStmt([_decl_view(view, owner), copy_stmt])
    mod = kernel(
        body,
        buffers=[owner] if other.ty.scope == "global" else [owner, other],
        params=[other] if other.ty.scope == "global" else [],
        annotations={"layout_map": {owner: layout}},
    )
    inferred = transform.AscendLayoutInference()(mod)
    layouts = _kernel_root(inferred).attrs["layout_map"]
    assert layouts[owner].is_equal(layout)
    assert layouts[view].is_equal(make_ascend_major_k_layout(view))


def test_copy_default_is_independent_of_distinct_alias_layouts():
    owner = tirx.Var("owner", tirx.TensorType((32, 32), "bfloat16", "shared.l1"))
    second = tirx.Var("second", tirx.TensorType(owner.shape, owner.dtype, owner.ty.scope))
    unknown = tirx.Var("unknown", tirx.TensorType(owner.shape, owner.dtype, owner.ty.scope))
    dst = tirx.Var("dst", tirx.TensorType(owner.shape, owner.dtype, "shared.l0a"))
    body = ir.SeqStmt([_decl_view(second, owner), _decl_view(unknown, owner), ir.Evaluate(second[0, 0]), copy(unknown, dst)])
    mod = kernel(
        body,
        buffers=[owner, dst],
        annotations={"layout_map": {owner: make_ascend_major_mn_layout(owner), second: make_ascend_major_k_layout(second)}},
    )
    inferred = transform.AscendLayoutInference()(mod)
    layouts = _kernel_root(inferred).attrs["layout_map"]
    assert layouts[owner].is_equal(make_ascend_major_mn_layout(owner))
    assert layouts[unknown].is_equal(make_ascend_major_k_layout(unknown))


def test_unused_storage_owner_does_not_need_a_view_layout():
    owner, first_view, _, _ = _views()
    second_view = tirx.Var("second", tirx.TensorType(owner.shape, owner.dtype, owner.ty.scope))
    first = Layout(first_view.shape, lambda i, j: (i, j))
    second = Layout(second_view.shape, lambda i, j: (j, i))
    body = ir.SeqStmt(
        [_decl_view(first_view, owner), _decl_view(second_view, owner), *[ir.Evaluate(buf[0, 0]) for buf in (first_view, second_view)]]
    )
    mod = kernel(body, buffers=[owner], annotations={"layout_map": {first_view: first, second_view: second}})
    inferred = transform.AscendLayoutInference()(mod)
    layouts = _kernel_root(inferred).attrs["layout_map"]
    assert layouts[first_view].is_equal(first)
    assert layouts[second_view].is_equal(second)
    assert owner not in layouts


def test_layout_annotations_require_buffer_keys():
    owner, view, layout, _ = _views()
    mod = kernel(
        ir.SeqStmt([_decl_view(view, owner), ir.Evaluate(view[0, 0])]), buffers=[owner], annotations={"layout_map": {owner.data: layout}}
    )
    with pytest.raises(RuntimeError, match="TensorVar"):
        transform.AscendLayoutInference()(mod)


def test_fragment_aliases_reject_conflicting_thread_ownership():
    owner = tirx.Var("owner", tirx.TensorType((256,), "float32", "local.fragment"))
    view = tirx.Var("view", tirx.TensorType(owner.shape, owner.dtype, owner.ty.scope))
    first = Fragment((256,), forward_thread_fn=lambda i: i % 32, forward_index_fn=lambda i: i // 32)
    second = Fragment((256,), forward_thread_fn=lambda i: (i + 1) % 32, forward_index_fn=lambda i: i // 32)
    mod = kernel(
        ir.SeqStmt([_decl_view(view, owner), ir.Evaluate(view[0])]),
        buffers=[owner],
        annotations={"layout_map": {owner: first, view: second}},
    )
    with pytest.raises(RuntimeError, match="Conflicting fragment layouts for aliases"):
        transform.AscendLayoutInference()(mod)


@pytest.mark.parametrize("annotate_owner", [True, False])
def test_view_layouts_must_preserve_the_storage_footprint(annotate_owner):
    owner, view, first, _ = _views()
    second = Layout(view.shape, lambda i, j: (i, j * 2))
    body = ir.SeqStmt([_decl_view(view, owner), *[ir.Evaluate(buf[0, 0]) for buf in (owner, view)]])
    layouts = {owner: first, view: second} if annotate_owner else {view: second}
    mod = kernel(body, buffers=[owner], annotations={"layout_map": layouts})
    with pytest.raises(RuntimeError, match="equal physical sizes"):
        transform.NormalizeAscendFractalStorage()(transform.AscendLayoutInference()(mod))


def test_typed_pointers_use_each_view_layout_and_one_storage():
    owner, view, first, second = _views()
    body = ir.SeqStmt([_decl_view(view, owner), *[ir.Evaluate(T.access_ptr(buf[3, 5], "r", extent=1)) for buf in (owner, view)]])
    mod = kernel(body, buffers=[owner], annotations={"layout_map": {owner: first, view: second}})
    mod = transform.AscendLowerTileOp()(mod)
    mod = tilelang.transform.LowerAccessPtr()(mod)
    pointers = calls(mod, "tirx.address_of")
    assert len(pointers) == 2
    roots = _decl_roots(mod)
    loads = [ptr.args[0] for ptr in pointers]
    assert roots.get(loads[0].source, loads[0].source).same_as(roots.get(loads[1].source, loads[1].source))

    def _linear_offset(load):
        offset = ir.IntImm("int32", 0)
        stride = ir.IntImm("int32", 1)
        for idx, dim in zip(reversed(list(load.indices)), reversed(list(load.source.shape))):
            offset = offset + idx * stride
            stride = stride * dim
        return offset

    analyzer = tvm.sym.Analyzer()
    assert analyzer.can_prove_equal(_linear_offset(loads[0]), 3 * 16 + 5)
    assert analyzer.can_prove_equal(_linear_offset(loads[1]), 5 * 8 + 3)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("annotation", ["both", "owner", "view", "unused-view"])
def test_ub_view_reads_the_same_bytes_through_its_own_layout(annotation):
    import torch

    @T.prim_func
    def transpose(A: T.Tensor((8, 16), "float32"), B: T.Tensor((16, 8), "float32")):
        with T.Kernel(1):
            storage = T.alloc_shared((8, 16), "float32")
            view = T.view(storage, (16, 8))
            if annotation == "both":
                T.annotate_layout({storage: Layout((8, 16), lambda i, j: (i, j)), view: Layout((16, 8), lambda i, j: (j, i))})
            elif annotation == "owner":
                T.annotate_layout({storage: Layout((8, 16), lambda i, j: (j, i))})
            elif annotation == "view":
                T.annotate_layout({view: Layout((16, 8), lambda i, j: (j, i))})
            else:
                unused = T.view(storage, (8, 16))
                T.annotate_layout({unused: Layout((8, 16), lambda i, j: (j, i))})
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(8, 16):
                    storage[i, j] = A[i, j]
                for i, j in T.Parallel(16, 8):
                    B[i, j] = view[i, j]

    compiled = tilelang.compile(transpose, target="ascend", out_idx=-1)
    source = torch.arange(128, dtype=torch.float32, device="npu").reshape(8, 16)
    expected = source.reshape(16, 8) if annotation == "unused-view" else source.T
    torch.testing.assert_close(compiled(source), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("annotation", ["both", "unused-view"])
def test_l1_views_use_only_their_own_layouts(annotation):
    import torch

    @T.prim_func
    def program(A: T.Tensor((32, 32), "bfloat16"), B: T.Tensor((32, 32), "bfloat16"), C: T.Tensor((32, 32), "float32")):
        with T.Kernel(1):
            owner = T.alloc_l1((32, 32), "bfloat16")
            view = T.reshape(owner, (32, 32))
            b = T.alloc_l1((32, 32), "bfloat16")
            a0 = T.alloc_l0a((32, 32), "bfloat16")
            b0 = T.alloc_l0b((32, 32), "bfloat16")
            accum = T.alloc_l0c((32, 32), "float32")
            if annotation == "both":
                T.annotate_layout({owner: make_ascend_major_mn_layout(owner), view: make_ascend_major_mn_layout(view)})
            else:
                T.annotate_layout({view: make_ascend_major_mn_layout(view)})
            T.copy(A, owner, transpose=annotation == "both")
            T.copy(B, b)
            if annotation == "both":
                T.copy(view, a0)
            else:
                T.copy(owner, a0)
            T.copy(b, b0)
            T.gemm(a0, b0, accum, transpose_B=True, clear_accum=True)
            T.copy(accum, C)

    compiled = tilelang.compile(program, target="ascend", out_idx=-1)
    a = ((torch.arange(1024).reshape(32, 32) * 7 + 3) % 17 - 8).to(device="npu", dtype=torch.bfloat16)
    b = ((torch.arange(1024).reshape(32, 32) * 5 + 1) % 13 - 6).to(device="npu", dtype=torch.bfloat16)
    torch.testing.assert_close(compiled(a, b).cpu(), a.cpu().float() @ b.cpu().float().T, rtol=0, atol=0)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("annotate_owner", [True, False], ids=["owner", "view"])
def test_fragment_reshape_preserves_annotated_thread_ownership(annotate_owner):
    import torch

    layout = Fragment(
        (16, 16),
        forward_thread_fn=lambda i, j: (j * 16 + i) % 32,
        forward_index_fn=lambda i, j: (j * 16 + i) // 32,
    )

    @T.prim_func
    def program(A: T.Tensor((256,), "float32"), B: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((256,), "float32")
            dst = T.alloc_shared((256,), "float32")
            T.copy(A, src)
            with T.SimtVF(threads=32):
                owner = T.alloc_fragment((16, 16), "float32")
                view = T.reshape(owner, (256,))
                if annotate_owner:
                    T.annotate_layout({owner: layout})
                else:
                    T.annotate_layout({view: layout.reshape((256,))})
                for i in T.Parallel(256):
                    view[i] = src[i] + T.cast(T.get_thread_binding(), "float32")
                for i in T.Parallel(256):
                    dst[i] = view[i]
            T.copy(dst, B)

    # Observe scalar lane ownership without relying on vectorized casts.
    compiled = tilelang.compile(program, target="ascend", out_idx=-1, pass_configs={tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True})
    source = torch.arange(256, dtype=torch.float32, device="npu")
    logical = torch.arange(256, dtype=torch.int64, device="npu")
    lanes = ((logical % 16) * 16 + logical // 16) % 32
    torch.testing.assert_close(compiled(source), source + lanes.float(), rtol=0, atol=0)
