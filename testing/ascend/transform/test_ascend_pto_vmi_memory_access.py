"""High-value direct-TIR regressions for ``LegalizePTOVMIMemoryAccess``.

The pass consumes post-``LegalizeNegativeIndex`` IR: an automatic VMI address
is the original scalar-origin ``TensorLoad`` and an explicit address is a
``tl.access_ptr`` call, either direct or reached through one direct handle
``Bind``/``Let``.  These cases pin descriptor construction, physical
envelopes, negative-index/group candidates and explicit preservation in the
C++ legalization pass that the frontend tests cannot inspect directly.

These are host-only IR tests covering the contracts that must remain in-tree.
"""

import pytest
import tvm_ffi
import tvm_tirx
from tvm_tirx import ir, prim, tirx

import tilelang
from tilelang.ascend import transform as ascend
from tilelang.language import proxy
from testing.ascend._ir import calls, nodes

_PTO_TARGET = tvm_tirx.target.Target({"kind": "ascend", "keys": ["pto", "ascend"]})


# ---------------------------------------------------------------------------
# IR builders
# ---------------------------------------------------------------------------
def _int(value, dtype="int32"):
    return ir.IntImm(dtype, int(value))


def _seq(stmt):
    if isinstance(stmt, ir.SeqStmt):
        return stmt
    if isinstance(stmt, (list, tuple)):
        return ir.SeqStmt(stmt)
    return ir.SeqStmt([stmt])


def _buffer(shape, dtype="float32", *, name="work", scope="shared", strides=None, elem_offset=0, data_alignment=0):
    layout = None
    if strides is not None or isinstance(elem_offset, ir.Expr) or elem_offset:
        norm_strides = (
            tuple(s if isinstance(s, ir.Expr) else (_int(s, "int64") if s > 2**31 - 1 else _int(s)) for s in strides)
            if strides is not None
            else None
        )
        norm_offset = elem_offset if isinstance(elem_offset, ir.Expr) else _int(elem_offset)
        layout = proxy._make_tile_layout(shape, strides=norm_strides, elem_offset=norm_offset)
    return tirx.Var(name, tirx.TensorType(shape, dtype, scope, layout=layout, data_alignment=data_alignment))


def _alloc(tv):
    return ir.Bind(tv, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[tv.ty], ty=tv.ty))


def _decl(view, owner):
    return ir.Bind(view, ir.Call(ir.Op.get("tirx.decl_tensor"), [owner], ty_args=[view.ty], ty=view.ty))


def _load(buffer, indices):
    return ir.TensorLoad(buffer, list(indices))


def _access_ptr(buffer, indices, extent, mask, dtype="int32"):
    return tirx.call_intrin(
        ir.Op.get("tl.access_ptr"),
        _load(buffer, indices),
        extent if isinstance(extent, ir.Expr) else _int(extent, dtype),
        _int(mask),
        ty="handle",
    )


def _annotation(value):
    if isinstance(value, str):
        return ir.StringImm(value)
    return value


def _annotation_text(annotations, key):
    value = annotations[key]
    return value.value if isinstance(value, ir.StringImm) else str(value)


def _vload(source, offset=0, *, elem="float32", size=64, **annotations):
    attrs = {"size": size}
    args = [source, offset if isinstance(offset, ir.Expr) else _int(offset)]
    stride = annotations.pop("stride", None)
    block_stride = annotations.pop("block_stride", None)
    if stride is not None:
        attrs["has_stride"] = True
        args.append(stride if isinstance(stride, ir.Expr) else _int(stride))
    if block_stride is not None:
        attrs["has_block_stride"] = True
        args.append(block_stride if isinstance(block_stride, ir.Expr) else _int(block_stride))
    attrs.update({key: _annotation(value) for key, value in annotations.items() if value is not None})
    return tirx.call_intrin(
        ir.Op.get("tl.vmi.vload"),
        *args,
        attrs=attrs,
        ty=f"{elem}x{size}",
    )


def _vstore(value, destination, offset=0, mask=None, **annotations):
    args = [value, destination, offset if isinstance(offset, ir.Expr) else _int(offset)]
    if mask is not None:
        args.append(mask)
    attrs = {}
    stride = annotations.pop("stride", None)
    block_stride = annotations.pop("block_stride", None)
    if stride is not None:
        attrs["has_stride"] = True
        args.append(stride if isinstance(stride, ir.Expr) else _int(stride))
    if block_stride is not None:
        attrs["has_block_stride"] = True
        args.append(block_stride if isinstance(block_stride, ir.Expr) else _int(block_stride))
    attrs.update({key: _annotation(val) for key, val in annotations.items() if val is not None})
    return tirx.call_intrin(ir.Op.get("tl.vmi.vstore"), *args, attrs=attrs or None, ty="void")


def _vec(name, elem="float32", lanes=64):
    return tirx.Var(name, f"{elem}x{lanes}")


def _mask(name, lanes=64):
    return tirx.Var(name, f"boolx{lanes}")


def _evaluate(call):
    return ir.Evaluate(call)


def _module(body, params=(), target=_PTO_TARGET):
    mod = tvm_tirx.IRModule({"main": tirx.Function(list(params), _seq(body))})
    if target is not None:
        mod = tirx.transform.BindTarget(target)(mod)
    return mod


def _run(body, params=(), target=_PTO_TARGET):
    return ascend.LegalizePTOVMIMemoryAccess()(_module(body, params, target))["main"].body


def _legalize_negative(body):
    return tilelang.transform.LegalizeNegativeIndex()(_module(body))["main"].body


def _vmi_calls(ir_node, name="tl.vmi.vload"):
    return calls(ir_node, name)


def _descriptor(call, address_index=0):
    pointer = call.args[address_index]
    assert isinstance(pointer, ir.Call), pointer
    assert isinstance(pointer.op, ir.Op) and pointer.op.name == "tl.access_ptr", pointer
    base = pointer.args[0]
    assert isinstance(base, ir.TensorLoad), base
    return base, pointer


def _logical_offset(buffer, indices):
    """Element offset from the buffer's logical origin (elem_offset cancels)."""
    layout = buffer.ty.layout
    if layout is None:
        stride = 1
        offset = _int(0)
        for dim, idx in reversed(list(zip(buffer.shape, indices))):
            offset = offset + idx * stride
            stride = stride * dim
        return offset
    zeros = [_int(0, str(dim.ty)) for dim in buffer.shape]
    val = layout.apply(*indices).get("m", _int(0))
    origin = layout.apply(*zeros).get("m", _int(0))
    return val - origin


def _constant(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    assert isinstance(value, ir.IntImm), value
    return int(value.value)


def _assert_no_raw_address(body):
    names = (
        "tl.vmi.vload",
        "tl.vmi.vstore",
        "tl.vmi.vgather",
        "tl.vmi.vscatter",
    )
    for name in names:
        for call in _vmi_calls(body, name):
            if name.endswith("vload"):
                address_index = 0
            elif name.endswith("vstore") or name.endswith("vscatter"):
                address_index = 1
            else:
                address_index = 0
            address = call.args[address_index]
            assert not isinstance(address, (ir.TensorLoad, ir.TensorRegion)) and not tirx.is_tensor_var(address), address


def _assert_plan(call, *, address_index, b, e, d, rw):
    base, pointer = _descriptor(call, address_index)
    assert _constant(_logical_offset(base.source, base.indices)) == b
    assert _constant(pointer.args[1]) == e
    assert _constant(pointer.args[2]) == rw
    assert _constant(call.args[address_index + 1]) == d
    return base, pointer


def _indexed_gather(op_name, source, offset=0, *, offsets=None, mask=None, elem="float32", lanes=64, **annotations):
    offsets = offsets if offsets is not None else tirx.Var("offsets", f"uint32x{lanes}")
    mask = mask if mask is not None else tirx.Var("mask", f"boolx{lanes}")
    attrs = {key: _annotation(value) for key, value in annotations.items() if value is not None}
    return tirx.call_intrin(
        ir.Op.get(op_name),
        source,
        offset if isinstance(offset, ir.Expr) else _int(offset),
        offsets,
        mask,
        attrs=attrs or None,
        ty=f"{elem}x{lanes}",
    )


def _vgather(source, offset=0, **kwargs):
    return _indexed_gather("tl.vmi.vgather", source, offset, **kwargs)


def _vscatter(value, destination, offset=0, *, offsets=None, mask=None, lanes=64, **annotations):
    offsets = offsets if offsets is not None else tirx.Var("offsets", f"uint32x{lanes}")
    mask = mask if mask is not None else tirx.Var("mask", f"boolx{lanes}")
    attrs = {key: _annotation(value) for key, value in annotations.items() if value is not None}
    return tirx.call_intrin(
        ir.Op.get("tl.vmi.vscatter"),
        value,
        destination,
        offset if isinstance(offset, ir.Expr) else _int(offset),
        offsets,
        mask,
        attrs=attrs or None,
        ty="void",
    )


def _sblock(body, *buffers):
    stmts = [_alloc(b) for b in buffers]
    if isinstance(body, ir.SeqStmt):
        stmts.extend(body.seq)
    elif isinstance(body, (list, tuple)):
        stmts.extend(body)
    else:
        stmts.append(body)
    return ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "root"}),
        ir.SeqStmt(stmts),
        [],
    )


def _assert_owner_plan(call, *, address_index, owner, e, d, rw):
    base, pointer = _descriptor(call, address_index)
    assert base.source.same_as(owner), (base.source, owner)
    assert all(_constant(index) == 0 for index in base.indices)
    assert str(pointer.args[1].ty) == "int64", pointer.args[1]
    assert _constant(pointer.args[1]) == e
    assert _constant(pointer.args[2]) == rw
    assert _constant(call.args[address_index + 1]) == d
    return base, pointer


def _view(owner, shape, *, name="view", strides=None, elem_offset=0, dtype=None, scope=None):
    layout = None
    if strides is not None or isinstance(elem_offset, ir.Expr) or elem_offset:
        norm_strides = tuple(value if isinstance(value, ir.Expr) else _int(value) for value in strides) if strides is not None else None
        norm_offset = elem_offset if isinstance(elem_offset, ir.Expr) else _int(elem_offset)
        layout = proxy._make_tile_layout(shape, strides=norm_strides, elem_offset=norm_offset)
    return tirx.Var(
        name,
        tirx.TensorType(
            shape,
            dtype or owner.dtype,
            scope if scope is not None else owner.scope(),
            layout=layout,
        ),
    )


def _unwrap_ptr_var(expr):
    cur = expr
    while isinstance(cur, ir.Call) and cur.args:
        cur = cur.args[0]
    return cur


def _resolves_to_owner(body, tv, owner):
    decls = {
        b.var: _unwrap_ptr_var(b.value.args[0])
        for b in nodes(body, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.decl_tensor" and b.value.args
    }
    cur = tv
    seen = set()
    while cur not in seen:
        seen.add(cur)
        if cur.same_as(owner):
            return True
        if cur not in decls:
            return False
        cur = decls[cur]
    return False


# ---------------------------------------------------------------------------
# Ordinary descriptor construction and envelopes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "size,extent",
    [
        (64, 64),
        (80, 128),
    ],
    ids=["load64", "load-tail80"],
)
@pytest.mark.pto
def test_ordinary_load_envelope(size, extent):
    work = _buffer((512,))
    call = _vload(_load(work, [_int(64)]), size=size)

    body = _run(_evaluate(call))

    (out,) = _vmi_calls(body)
    _assert_plan(out, address_index=0, b=64, e=extent, d=0, rw=1)
    assert out.ty == call.ty, "the VMI result dtype is preserved"
    assert _constant(out.attrs["size"]) == size
    _assert_no_raw_address(body)


@pytest.mark.pto
def test_store_mask_keeps_full_extent():
    work = _buffer((512,))
    value = _vec("value")
    mask = _mask("mask")
    call = _vstore(value, _load(work, [_int(0)]), mask=mask)

    body = _run(_evaluate(call))
    (out,) = _vmi_calls(body, "tl.vmi.vstore")
    _assert_plan(out, address_index=1, b=0, e=64, d=0, rw=2)
    assert out.args[0].same_as(value)
    assert out.args[3].same_as(mask), "the user mask is preserved and never shrinks the store extent"
    _assert_no_raw_address(body)


@pytest.mark.pto
def test_group_and_block_envelopes():
    work = _buffer((512,))
    # A negative group stride is relocated by the first candidate: the
    # descriptor starts at the lowest address and the instruction offset
    # carries the displacement.
    call = _vload(_load(work, [_int(192)]), size=128, group=2, stride=-128)
    body = _run(_evaluate(call))
    (out,) = _vmi_calls(body)
    base, _ = _assert_plan(out, address_index=0, b=64, e=192, d=128, rw=1)
    assert _constant(_logical_offset(base.source, base.indices)) + _constant(out.args[1]) == 192

    # group=1 has no inter-group displacement: a dynamic stride is inert.
    k = tirx.Var("k", "int32")
    call = _vload(_load(work, [_int(0)]), size=64, group=1, stride=k)
    body = _run(_evaluate(call))
    (out,) = _vmi_calls(body)
    _assert_plan(out, address_index=0, b=0, e=64, d=0, rw=1)
    assert str(out.args[2]) == "k"

    with pytest.raises(RuntimeError, match="stride"):
        _run(_evaluate(_vload(_load(work, [_int(0)]), size=64, group=2, stride=k)))

    # The block stride is expressed in 32-byte blocks: E=(K-1)*S*B+B.
    call = _vload(_load(work, [_int(0)]), size=64, block_stride=2)
    body = _run(_evaluate(call))
    (out,) = _vmi_calls(body)
    _assert_plan(out, address_index=0, b=0, e=120, d=0, rw=1)

    # A single logical lane still uses the block-stride envelope, not the
    # ordinary single-element broadcast shortcut.
    call = _vload(_load(work, [_int(0)]), size=1, block_stride=2)
    body = _run(_evaluate(call))
    (out,) = _vmi_calls(body)
    _assert_plan(out, address_index=0, b=0, e=120, d=0, rw=1)

    with pytest.raises(RuntimeError, match="block"):
        _run(_evaluate(_vload(_load(work, [_int(0)]), size=64, block_stride=k)))
    with pytest.raises(RuntimeError, match="block"):
        _run(_evaluate(_vload(_load(work, [_int(0)]), size=64, block_stride=-1)))


@pytest.mark.pto
def test_negative_index_and_group_candidates():
    # Negative indices are normalized by the preceding pass before descriptor
    # construction consumes the scalar origin.
    work = _buffer((512,))
    call = _vload(_load(work, [_int(-64)]), size=64)
    normalized = _legalize_negative(_evaluate(call))
    (normalized_load,) = [node for node in nodes(normalized, ir.TensorLoad) if node.source.same_as(work)]
    assert _constant(normalized_load.indices[0]) == 448
    body = _run(normalized)
    (out,) = _vmi_calls(body)
    _assert_plan(out, address_index=0, b=448, e=64, d=0, rw=1)

    # A padded view relocates to its origin and declares the padded prefix.
    padded = _buffer((4, 64), strides=(128, 1), elem_offset=16)
    call = _vload(_load(padded, [_int(2), _int(0)]), size=64, group=2, stride=-64)
    body = _run(_evaluate(call))
    (out,) = _vmi_calls(body)
    base, pointer = _descriptor(out, 0)
    assert all(_constant(index) == 0 for index in base.indices)
    assert _constant(pointer.args[1]) == 320
    assert _constant(out.args[1]) == 256
    assert _constant(_logical_offset(padded, [_int(2), _int(0)])) == 256, "B+D preserves the source address"
    assert _constant(_logical_offset(base.source, base.indices)) + _constant(out.args[1]) == 256

    with pytest.raises(RuntimeError, match="below"):
        _run(_evaluate(_vload(_load(padded, [_int(0), _int(0)]), size=64, group=2, stride=-64)))

    # A tight two-dimensional buffer falls through to the whole-buffer origin.
    tight = _buffer((2, 128))
    call = _vload(_load(tight, [_int(1), _int(64)]), size=64, group=2, stride=-64)
    body = _run(_evaluate(call))
    (out,) = _vmi_calls(body)
    base, pointer = _descriptor(out, 0)
    assert all(_constant(index) == 0 for index in base.indices)
    assert _constant(pointer.args[1]) == 256
    assert _constant(out.args[1]) == 192
    assert _constant(_logical_offset(base.source, base.indices)) + _constant(out.args[1]) == 192


# ---------------------------------------------------------------------------
# Explicit declarations and direct handle bindings
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_explicit_descriptor_preserved_and_diagnosed():
    work = _buffer((512,))
    pointer = _access_ptr(work, [_int(32)], 128, 3)
    call = _vload(pointer, 16, size=64)

    body = _run(_evaluate(call))
    (out,) = _vmi_calls(body)
    assert out.args[0].same_as(pointer), "an explicit pointer keeps its original operand"
    assert _constant(out.args[1]) == 16
    assert _constant(pointer.args[1]) == 128
    assert _constant(pointer.args[2]) == 3, "rw_mask=3 is preserved"

    handle = tirx.Var("p", "handle")
    bound = ir.SeqStmt([ir.Bind(handle, pointer), _evaluate(_vload(handle, 16, size=64))])
    body = _run(bound)
    (out,) = _vmi_calls(body)
    assert out.args[0].same_as(handle), "a directly bound handle stays the pointer operand"
    assert _constant(out.args[1]) == 16

    # Bind definitions are lexical to their enclosing block/branch (prim.Let only
    # accepts PrimExpr in tvm-tirx, so PtrType handles bind via ir.Bind).
    scoped_handle = tirx.Var("scoped_p", "handle")
    outside = ir.SeqStmt(
        [
            ir.If(
                ir.IntImm("bool", 1),
                ir.SeqStmt([ir.Bind(scoped_handle, pointer), _evaluate(_vload(scoped_handle, 16, size=64))]),
                _seq(_evaluate(0)),
            ),
            _evaluate(_vload(scoped_handle, 16, size=64)),
        ]
    )
    with pytest.raises(RuntimeError, match="no recoverable definition"):
        _run(outside)

    alias = tirx.Var("q", "handle")
    nested = ir.SeqStmt(
        [
            ir.Bind(handle, pointer),
            ir.Bind(alias, handle),
            _evaluate(_vload(alias, 16, size=64)),
        ]
    )
    with pytest.raises(RuntimeError, match="multi-level"):
        _run(nested)

    with pytest.raises(RuntimeError, match="exceeds"):
        _run(_evaluate(_vload(_access_ptr(work, [_int(0)], 1, 1), 0, size=64)))
    with pytest.raises(RuntimeError, match="read access"):
        _run(_evaluate(_vload(_access_ptr(work, [_int(0)], 128, 2), 0, size=64)))
    with pytest.raises(RuntimeError, match="write access"):
        _run(_evaluate(_vstore(_vec("v"), _access_ptr(work, [_int(0)], 128, 1))))
    with pytest.raises(RuntimeError, match="scalar integer"):
        _run(_evaluate(_vload(_load(work, [_int(0)]), tirx.Var("bad", "float32"), size=64)))


# ---------------------------------------------------------------------------
# Ordinary single-element broadcast loads
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "dtype",
    [
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "float16",
        "bfloat16",
        "float32",
        "float8_e4m3fn",
        "float8_e5m2",
    ],
)
@pytest.mark.pto
def test_single_element_load_uses_scalar_broadcast_envelope(dtype):
    work = _buffer((2,), dtype=dtype)
    call = _vload(_load(work, [_int(1)]), elem=dtype, size=1)

    body = _run(_evaluate(call))

    (out,) = _vmi_calls(body)
    _assert_plan(out, address_index=0, b=1, e=1, d=0, rw=1)
    assert out.ty == call.ty
    assert _constant(out.attrs["size"]) == 1


@pytest.mark.pto
def test_single_element_explicit_descriptor_is_not_shrunk():
    work = _buffer((512,))
    pointer = _access_ptr(work, [_int(32)], 64, 1)
    call = _vload(pointer, 0, size=1)

    body = _run(_evaluate(call))

    (out,) = _vmi_calls(body)
    assert out.args[0].same_as(pointer)
    assert _constant(pointer.args[1]) == 64
    assert _constant(out.args[1]) == 0

    small = _buffer((2,))
    explicit_one = _access_ptr(small, [_int(1)], 1, 1)
    body = _run(_evaluate(_vload(explicit_one, 0, size=1)))
    (out,) = _vmi_calls(body)
    assert out.args[0].same_as(explicit_one)
    assert _constant(explicit_one.args[1]) == 1


# ---------------------------------------------------------------------------
# Descriptor construction without a local logical-region proof
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_descriptor_construction_without_logical_coverage():
    work = _buffer((2, 128))
    body = _run(_evaluate(_vload(_load(work, [_int(0), _int(64)]), size=64)))
    (out,) = _vmi_calls(body)
    _assert_plan(out, address_index=0, b=64, e=64, d=0, rw=1)

    body = _run(_evaluate(_vload(_load(work, [_int(0), _int(64)]), size=128)))
    (out,) = _vmi_calls(body)
    _assert_plan(out, address_index=0, b=64, e=128, d=0, rw=1)

    body = _run(_evaluate(_vload(_load(work, [_int(0), _int(64)]), size=192)))
    (out,) = _vmi_calls(body)
    _assert_plan(out, address_index=0, b=64, e=192, d=0, rw=1)

    padded = _buffer((2, 64), strides=(128, 1))
    body = _run(_evaluate(_vload(_load(padded, [_int(0), _int(0)]), size=64)))
    (out,) = _vmi_calls(body)
    _assert_plan(out, address_index=0, b=0, e=64, d=0, rw=1)

    permuted = _buffer((2, 64), strides=(1, 2))
    pointer = _access_ptr(permuted, [_int(0), _int(0)], 128, 1)
    body = _run(_evaluate(_vload(pointer, 0, size=128)))
    (out,) = _vmi_calls(body)
    assert out.args[0].same_as(pointer)
    assert _constant(pointer.args[1]) == 128

    broken = _buffer((2, 64), strides=(1, 3))
    pointer = _access_ptr(broken, [_int(0), _int(0)], 128, 1)
    body = _run(_evaluate(_vload(pointer, 0, size=128)))
    (out,) = _vmi_calls(body)
    assert out.args[0].same_as(pointer)
    assert _constant(pointer.args[1]) == 128


# ---------------------------------------------------------------------------
# FP4: prove in logical units, then pack the scalar offset once
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_fp4_logical_units_and_packing():
    fp4 = _buffer((256,), dtype="float4_e2m1fn", name="fp4")
    pointer = _access_ptr(fp4, [_int(32)], 128, 1)
    call = _vload(pointer, 16, elem="float4_e2m1fn", size=64)
    alloc = _alloc(fp4)

    body = _run(ir.SeqStmt([alloc, _evaluate(call)]))
    (out,) = _vmi_calls(body)
    assert out.args[0].same_as(pointer), "the descriptor base/extent stay in logical units"
    assert _constant(pointer.args[1]) == 128
    assert _constant(out.args[1]) == 8, "the independent scalar offset is packed once"

    mod = _module(ir.SeqStmt([alloc, _evaluate(call)]))
    mod = ascend.LegalizePTOVMIMemoryAccess()(mod)
    mod = ascend.RewriteFp4ToFp4x2()(mod)
    # The production pipeline simplifies right after the FP4 rewrite
    # (tilelang/ascend/pipeline.py), so a host-only check reproduces that step.
    mod = tilelang.transform.Simplify()(mod)
    (packed,) = _vmi_calls(mod)
    packed_ptr = packed.args[0]
    assert isinstance(packed_ptr, ir.Call) and packed_ptr.op.name == "tl.access_ptr"
    assert isinstance(packed_ptr.args[0], ir.TensorLoad)
    assert _constant(packed_ptr.args[0].indices[0]) == 16
    assert _constant(packed_ptr.args[1]) == 64
    assert _constant(packed.args[1]) == 8

    lowered = tilelang.transform.LowerAccessPtr()(mod)
    (lowered_call,) = _vmi_calls(lowered)
    lowered_ptr = lowered_call.args[0]
    assert isinstance(lowered_ptr, ir.Call) and lowered_ptr.op.name == "tirx.address_of"
    assert isinstance(lowered_ptr.args[0], ir.TensorLoad)
    assert _constant(lowered_ptr.args[0].indices[0]) == 16
    assert _constant(lowered_call.args[1]) == 8

    with pytest.raises(RuntimeError, match="even FP4"):
        _run(
            ir.SeqStmt(
                [
                    _alloc(fp4),
                    _evaluate(_vload(pointer, 17, elem="float4_e2m1fn", size=64)),
                ]
            )
        )

    d = tirx.Var("d", "int32")
    guarded = ir.If(
        prim.And(d >= 0, d <= 64),
        _seq(_evaluate(_vload(pointer, d, elem="float4_e2m1fn", size=64))),
        _seq(_evaluate(0)),
    )
    body = _run(ir.SeqStmt([_alloc(fp4), guarded]))
    (out,) = _vmi_calls(body)
    assert isinstance(out.args[1], prim.FloorDiv)
    assert out.args[1].a.same_as(d) and _constant(out.args[1].b) == 2


# ---------------------------------------------------------------------------
# Branch, For and explicit context
# ---------------------------------------------------------------------------
def _bounded_2d(body_fn, lower=0, upper=1):
    k = tirx.Var("k", "int32")
    condition = prim.And(k >= lower, k <= upper) if lower is not None else ir.IntImm("bool", 1)
    return k, ir.If(condition, _seq(body_fn(k)), _seq(_evaluate(0)))


def _access_k(k, work, *, size=64):
    return _vload(_load(work, [_int(0), k * 64]), size=size)


@pytest.mark.pto
def test_branch_for_and_while_context():
    work = _buffer((2, 128))
    k, body = _bounded_2d(lambda k: _evaluate(_access_k(k, work)), 0, 1)
    after = _run(body, params=[k])
    (out,) = _vmi_calls(after)
    base, pointer = _descriptor(out, 0)
    assert tvm_ffi.structural_equal(base.indices[1], k * 64) and _constant(pointer.args[1]) == 64

    k, body = _bounded_2d(lambda k: _evaluate(_access_k(k, work)), 0, 2)
    after = _run(body, params=[k])
    (out,) = _vmi_calls(after)
    assert tvm_ffi.structural_equal(_descriptor(out, 0)[0].indices[1], k * 64)

    k = tirx.Var("k", "int32")
    after = _run(_evaluate(_access_k(k, work)), params=[k])
    (out,) = _vmi_calls(after)
    assert tvm_ffi.structural_equal(_descriptor(out, 0)[0].indices[1], k * 64)

    i = tirx.Var("i", "int32")
    loop = ir.For(i, 0, 2, 1, ir.ForKind.DEFAULT, _seq(_evaluate(_access_k(i, work))))
    after = _run(loop)
    (out,) = _vmi_calls(after)
    assert tvm_ffi.structural_equal(_descriptor(out, 0)[0].indices[1], i * 64)

    i = tirx.Var("i2", "int32")
    loop = ir.For(i, 0, 3, 1, ir.ForKind.DEFAULT, _seq(_evaluate(_access_k(i, work))))
    after = _run(loop)
    (out,) = _vmi_calls(after)
    assert tvm_ffi.structural_equal(_descriptor(out, 0)[0].indices[1], i * 64)

    body = _run(
        ir.While(
            ir.IntImm("bool", 1),
            _seq(_evaluate(_vload(_load(work, [_int(0), _int(0)]), size=64))),
        )
    )
    (out,) = _vmi_calls(body)
    _assert_plan(out, address_index=0, b=0, e=64, d=0, rw=1)

    k = tirx.Var("k_while", "int32")
    outer_if = ir.If(
        prim.And(k >= 0, k <= 1),
        _seq(ir.While(ir.IntImm("bool", 1), _seq(_evaluate(_access_k(k, work))))),
        _seq(_evaluate(0)),
    )
    assert len(_vmi_calls(_run(outer_if, params=[k]))) == 1

    k = tirx.Var("k_while_only", "int32")
    while_only = ir.While(
        prim.And(k >= 0, k < 2),
        _seq(_evaluate(_access_k(k, work))),
    )
    assert len(_vmi_calls(_run(while_only, params=[k]))) == 1

    k = tirx.Var("k_inner_if", "int32")
    inner_if = ir.While(
        ir.IntImm("bool", 1),
        _seq(
            ir.If(
                prim.And(k >= 0, k <= 1),
                _seq(_evaluate(_access_k(k, work))),
                _seq(_evaluate(0)),
            )
        ),
    )
    assert len(_vmi_calls(_run(inner_if, params=[k]))) == 1


# ---------------------------------------------------------------------------
# Mutable-index descriptor construction
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_mutable_index_keeps_dynamic_descriptor():
    work = _buffer((2, 128))
    index = tirx.Var("index", tirx.TensorType((1,), "int32", "local"))
    guard = prim.And(index[0] >= 0, index[0] <= 1)
    body = ir.If(guard, _seq(_evaluate(_vload(_load(work, [_int(0), index[0] * 64]), size=64))), _seq(_evaluate(0)))
    after = _run(body)
    (out,) = _vmi_calls(after)
    base, pointer = _descriptor(out, 0)
    assert tvm_ffi.structural_equal(base.indices[1], index[0] * 64)
    assert _constant(pointer.args[1]) == 64


# ---------------------------------------------------------------------------
# Indexed gather/scatter: real owner descriptors
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_indexed_uses_active_owner_descriptor():
    work = _buffer((256,))
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")

    # The real-pipeline tests assert B0/E256/D64 for gather and scatter; one
    # direct-TIR case pins the non-address operands and an annotation that the
    # pipeline does not inspect.
    call = _vgather(_load(work, [_int(64)]), offsets=offsets, mask=mask, pmode="zero")
    body = _run(_sblock(_evaluate(call), work))
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    _assert_owner_plan(out, address_index=0, owner=work, e=256, d=64, rw=1)
    assert out.ty == call.ty, "the gather result dtype is preserved"
    assert out.args[2].same_as(offsets) and out.args[3].same_as(mask)
    assert _annotation_text(out.attrs, "pmode") == "zero"
    _assert_no_raw_address(body)

    # A direct explicit pointer is reconstructed from the same owner; its old
    # lanes extent is not retained as the descriptor extent.
    pointer = _access_ptr(work, [_int(64)], 64, 1)
    call = _vgather(pointer, offsets=offsets, mask=mask)
    body = _run(_sblock(_evaluate(call), work))
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    _assert_owner_plan(out, address_index=0, owner=work, e=256, d=64, rw=1)
    _assert_no_raw_address(body)


def _assert_typed_owner_plan(call, *, body, address_index, owner, dtype, e, d, rw):
    base, pointer = _descriptor(call, address_index)
    assert not base.source.same_as(owner)
    assert _resolves_to_owner(body, base.source, owner)
    assert str(base.source.dtype) == dtype
    assert base.source.ty.layout is None or int(base.source.ty.layout.offset.get(tirx.layout.Axis.m, 0)) == 0
    assert all(_constant(index) == 0 for index in base.indices)
    assert str(pointer.args[1].ty) == "int64"
    assert _constant(pointer.args[1]) == e
    assert _constant(pointer.args[2]) == rw
    assert _constant(call.args[address_index + 1]) == d
    return base, pointer


@pytest.mark.parametrize(
    ("owner_dtype", "view_dtype"),
    [
        ("uint8", "uint16"),
        ("uint16", "uint8"),
        ("int16", "uint16"),
    ],
    ids=["widen-elements", "narrow-elements", "same-width-reinterpret"],
)
@pytest.mark.pto
def test_indexed_dtype_view_uses_access_element_units(owner_dtype, view_dtype):
    owner_bits = int(owner_dtype[-1]) if owner_dtype[-1] == "8" else 16
    view_bits = int(view_dtype[-1]) if view_dtype[-1] == "8" else 16
    owner = _buffer((2048 // owner_bits,), dtype=owner_dtype)
    view = _view(owner, (2048 // view_bits,), dtype=view_dtype)
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")
    call = _vgather(_load(view, [_int(3)]), offsets=offsets, mask=mask, elem=view_dtype)

    body = _run(_sblock([_decl(view, owner), _evaluate(call)], owner))

    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    _assert_typed_owner_plan(out, body=body, address_index=0, owner=owner, dtype=view_dtype, e=2048 // view_bits, d=3, rw=1)
    assert out.ty == call.ty
    assert out.args[2].same_as(offsets) and out.args[3].same_as(mask)


@pytest.mark.pto
def test_indexed_dtype_view_elem_offset_is_counted_once():
    owner = _buffer((256,), dtype="uint8")
    view = _view(owner, (64,), dtype="uint16", elem_offset=8)
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")

    for explicit in (False, True):
        source = _access_ptr(view, [_int(3)], 64, 1) if explicit else _load(view, [_int(3)])
        call = _vgather(source, offsets=offsets, mask=mask, elem="uint16")
        body = _run(_sblock([_decl(view, owner), _evaluate(call)], owner))
        (out,) = _vmi_calls(body, "tl.vmi.vgather")
        _assert_typed_owner_plan(out, body=body, address_index=0, owner=owner, dtype="uint16", e=128, d=11, rw=1)


@pytest.mark.pto
def test_scatter_value_matches_access_view_dtype():
    owner = _buffer((256,), dtype="uint8")
    view = _view(owner, (128,), dtype="uint16")
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")
    value = _vec("value", "uint16")
    call = _vscatter(value, _load(view, [_int(3)]), offsets=offsets, mask=mask)

    body = _run(_sblock([_decl(view, owner), _evaluate(call)], owner))

    (out,) = _vmi_calls(body, "tl.vmi.vscatter")
    _assert_typed_owner_plan(out, body=body, address_index=1, owner=owner, dtype="uint16", e=128, d=3, rw=2)
    assert out.args[0].same_as(value)

    wrong_value = _vec("wrong_value", "uint8")
    wrong = _vscatter(wrong_value, _load(view, [_int(3)]), offsets=offsets, mask=mask)
    with pytest.raises(RuntimeError, match="destination element dtype"):
        _run(_sblock([_decl(view, owner), _evaluate(wrong)], owner))


@pytest.mark.pto
def test_indexed_dtype_view_rejects_unsafe_layout_and_range():
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")
    owner = _buffer((256,), dtype="uint8")

    too_large = _view(owner, (129,), dtype="uint16")
    with pytest.raises(RuntimeError, match="view range"):
        _run(
            _sblock(
                [_decl(too_large, owner), _evaluate(_vgather(_load(too_large, [_int(0)]), offsets=offsets, mask=mask, elem="uint16"))],
                owner,
            )
        )

    padded = _view(owner, (64,), dtype="uint16", strides=(128,))
    with pytest.raises(RuntimeError, match="tight row-major"):
        _run(
            _sblock([_decl(padded, owner), _evaluate(_vgather(_load(padded, [_int(0)]), offsets=offsets, mask=mask, elem="uint16"))], owner)
        )

    unaligned = _buffer((256,), dtype="uint8", name="unaligned_owner", scope="shared", data_alignment=1)
    words = _view(unaligned, (128,), dtype="uint16")
    with pytest.raises(RuntimeError, match="aligned"):
        _run(
            _sblock(
                [_decl(words, unaligned), _evaluate(_vgather(_load(words, [_int(0)]), offsets=offsets, mask=mask, elem="uint16"))],
                unaligned,
            )
        )

    huge = _buffer((2**62,), dtype="uint16", name="huge_owner")
    bytes_view = _view(huge, (1,), dtype="uint8")
    with pytest.raises(RuntimeError, match="owner bit capacity"):
        _run(_sblock([_decl(bytes_view, huge), _evaluate(_vgather(_load(bytes_view, [_int(0)]), offsets=offsets, mask=mask))], huge))

    owner32 = _buffer((64,), dtype="uint32")
    view64 = _view(owner32, (32,), dtype="uint64")
    with pytest.raises(RuntimeError, match="byte-addressable"):
        _run(
            _sblock(
                [_decl(view64, owner32), _evaluate(_vgather(_load(view64, [_int(0)]), offsets=offsets, mask=mask, elem="uint64"))], owner32
            )
        )


@pytest.mark.pto
def test_indexed_dtype_view_requires_exact_dynamic_capacity_conversion():
    n = tirx.Var("n", "int32")
    owner = _buffer((n,), dtype="uint8", name="dynamic_bytes", scope="shared")
    view = _view(owner, (prim.FloorDiv(n, _int(2)),), name="dynamic_words", dtype="uint16")
    call = _vgather(_load(view, [_int(0)]), offsets=_vec("offsets", "uint32"), mask=_mask("mask"), elem="uint16")

    bounded = ir.If(prim.And(n > 0, n <= 256), _seq(_evaluate(call)), _seq(_evaluate(0)))
    with pytest.raises(RuntimeError, match="without truncating bits"):
        _run(_sblock([_decl(view, owner), bounded], owner), params=[n])

    divisible = ir.If(
        prim.And(prim.And(n > 0, n <= 256), prim.FloorMod(n, _int(2)) == 0),
        _seq(_evaluate(call)),
        _seq(_evaluate(0)),
    )
    body = _run(_sblock([_decl(view, owner), divisible], owner), params=[n])
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    base, pointer = _descriptor(out, 0)
    assert _resolves_to_owner(body, base.source, owner)
    assert str(base.source.dtype) == "uint16"
    expected = prim.FloorDiv(prim.Cast("int64", n), _int(2, "int64"))
    ir.assert_structural_equal(pointer.args[1], expected)
    ir.assert_structural_equal(base.source.shape[0], expected)


@pytest.mark.pto
def test_indexed_owner_extent_is_int64_and_preserves_source_types():
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")

    # A small static capacity is int64; the source int32 shape/stride nodes
    # and dtypes stay untouched.
    shape32 = _int(64, "int32")
    stride32 = _int(1, "int32")
    small = _buffer((shape32,), "float32", name="small_owner", scope="shared", strides=(stride32,))
    call = _vgather(_load(small, [_int(0)]), offsets=offsets, mask=mask)
    (out,) = _vmi_calls(_run(_sblock(_evaluate(call), small)), "tl.vmi.vgather")
    _, pointer = _assert_owner_plan(out, address_index=0, owner=small, e=64, d=0, rw=1)
    assert isinstance(pointer.args[1], ir.IntImm)
    assert small.shape[0].same_as(shape32) and small.ty.layout.shard[0].stride.same_as(stride32)
    assert str(small.shape[0].ty) == str(small.ty.layout.shard[0].stride.ty) == "int32"

    # An int64 shape is already in the target domain.
    n64 = tirx.Var("n64", "int64")
    owner64 = _buffer((n64,), "float32", name="owner64", scope="shared")
    call64 = _vgather(_load(owner64, [_int(0)]), offsets=offsets, mask=mask)
    guarded = ir.If(n64 > _int(0, "int64"), _seq(_evaluate(call64)), _seq(_evaluate(0)))
    (out64,) = _vmi_calls(_run(_sblock(guarded, owner64), params=[n64]), "tl.vmi.vgather")
    _, pointer64 = _descriptor(out64, 0)
    assert owner64.shape[0].same_as(n64) and pointer64.args[1].same_as(n64)

    # Static capacity still uses the __int128 overflow check.
    huge = _int(2**32, "int64")
    overflowing = _buffer((huge, huge), "float32", name="overflowing", scope="shared")
    call = _vgather(_load(overflowing, [_int(0), _int(0)]), offsets=offsets, mask=mask)
    with pytest.raises(RuntimeError, match="overflows int64"):
        _run(_sblock(_evaluate(call), overflowing))


@pytest.mark.pto
def test_indexed_owner_requirements():
    work = _buffer((512,), name="owner")
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")

    def gather(source, **kwargs):
        return _vgather(source, offsets=offsets, mask=mask, **kwargs)

    # No allocation: a buffer parameter or a bare declaration is not an owner.
    with pytest.raises(RuntimeError, match="no active allocation"):
        _run(_evaluate(gather(_load(work, [_int(32)]))))

    # A source view may be padded and have a non-zero elem_offset; the owner
    # only supplies identity, layout and capacity.  The padded prefix is
    # counted exactly once in the complete source offset (S=304).
    view = _view(work, (4, 64), strides=(256, 1), elem_offset=16)
    body = _run(_sblock([_decl(view, work), _evaluate(gather(_load(view, [_int(1), _int(32)])))], work))
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    _assert_owner_plan(out, address_index=0, owner=work, e=512, d=304, rw=1)

    # Same TensorVar registered twice is one allocation, not ambiguity.
    body = _run(_sblock(_evaluate(gather(_load(work, [_int(32)]))), work, work))
    assert len(_vmi_calls(body, "tl.vmi.vgather")) == 1

    # Note: legacy "distinct allocations that share data are ambiguous" sub-case
    # was removed because in tvm-tirx each `Bind(..., tirx.alloc_tensor)` defines
    # a distinct `TensorVar` storage root and `tirx.decl_tensor` does not
    # register a separate allocation.

    # Owner layout must be tight row-major; a source view may still be padded.
    padded_owner = _buffer((2, 256), name="padded_owner", strides=(512, 1))
    padded_view = _view(padded_owner, (512,), name="padded_view")
    with pytest.raises(RuntimeError, match="tight row-major"):
        _run(_sblock([_decl(padded_view, padded_owner), _evaluate(gather(_load(padded_view, [_int(32)])))], padded_owner))

    # The owner origin must be provably zero and its capacity positive.
    offset_owner = _buffer((512,), name="offset_owner", elem_offset=16)
    offset_view = _view(offset_owner, (512,), name="offset_view")
    with pytest.raises(RuntimeError, match="elem_offset"):
        _run(_sblock([_decl(offset_view, offset_owner), _evaluate(gather(_load(offset_view, [_int(32)])))], offset_owner))

    empty_owner = _buffer((0,), name="empty_owner")
    empty_view = _view(empty_owner, (1,), name="empty_view")
    with pytest.raises(RuntimeError, match="non-positive"):
        _run(_sblock([_decl(empty_view, empty_owner), _evaluate(gather(_load(empty_view, [_int(0)])))], empty_owner))

    # The instruction base offset must be provably inside the owner.
    far_view = _view(work, (1024,), name="far_view")
    with pytest.raises(RuntimeError, match="inside the owner"):
        _run(_sblock([_decl(far_view, work), _evaluate(gather(_load(far_view, [_int(600)])))], work))


@pytest.mark.pto
def test_indexed_owner_tight_stride_width():
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")

    # The expected tight strides are inner shape products.  Computing them in
    # the shape dtype wraps an int32 product (67108865 * 64 becomes 64), which
    # would accept the overlapping layout below and reject the mathematically
    # tight stride.  The comparison must also keep the wide stride wide.
    wide = _buffer((2, 67108865, 64), name="wide_owner", strides=(2**32 + 64, 64, 1))
    call = _vgather(_load(wide, [_int(0)] * 3), offsets=offsets, mask=mask)
    body = _run(_sblock(_evaluate(call), wide))
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    base, pointer = _descriptor(out, 0)
    assert base.source.same_as(wide)
    assert str(pointer.args[1].ty) == "int64", pointer.args[1]
    assert _constant(pointer.args[1]) == 2 * 67108865 * 64
    assert _constant(out.args[1]) == 0

    overlap = _buffer((2, 67108865, 64), name="overlap_owner", strides=(64, 64, 1))
    call = _vgather(_load(overlap, [_int(0)] * 3), offsets=offsets, mask=mask)
    with pytest.raises(RuntimeError, match="tight row-major"):
        _run(_sblock(_evaluate(call), overlap))


@pytest.mark.pto
def test_indexed_owner_scope_and_order():
    work = _buffer((256,))
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")
    call = _vgather(_load(work, [_int(64)]), offsets=offsets, mask=mask)
    true = ir.IntImm("bool", 1)

    # alloc_tensor Bind is visible only to later siblings in the same statement list.
    declared = ir.SeqStmt([_alloc(work), _evaluate(call)])
    body = _run(declared)
    assert len(_vmi_calls(body, "tl.vmi.vgather")) == 1
    before_declaration = ir.SeqStmt([_evaluate(call), _alloc(work)])
    with pytest.raises(RuntimeError, match="no active allocation"):
        _run(before_declaration)

    branch_decl = ir.If(
        true,
        ir.SeqStmt([_alloc(work), _evaluate(call)]),
        _seq(_evaluate(0)),
    )
    body = _run(branch_decl)
    assert len(_vmi_calls(body, "tl.vmi.vgather")) == 1
    branch_leak = ir.SeqStmt([branch_decl, _evaluate(call)])
    with pytest.raises(RuntimeError, match="no active allocation"):
        _run(branch_leak)

    # If the folded branch is itself only a declaration, the declaration is
    # still lexical to the original If.  Registering the visited declaration as
    # an outer sibling would incorrectly legalize the following gather/bind.
    lone_pointer = _access_ptr(work, [_int(64)], 64, 1)

    def folded(stmt, truth):
        if truth:
            return ir.If(ir.IntImm("bool", 1), _seq(stmt), _seq(_evaluate(0)))
        return ir.If(ir.IntImm("bool", 0), _seq(_evaluate(0)), _seq(stmt))

    for truth in (1, 0):
        lone_alloc = folded(_alloc(work), truth)
        with pytest.raises(RuntimeError, match="no active allocation"):
            _run(ir.SeqStmt([lone_alloc, _evaluate(call)]))

        lone_handle = tirx.Var("lone_handle", "handle")
        lone_bind = folded(ir.Bind(lone_handle, lone_pointer), truth)
        with pytest.raises(RuntimeError, match="no recoverable definition"):
            _run(
                _sblock(
                    ir.SeqStmt([lone_bind, _evaluate(_vgather(lone_handle, offsets=offsets, mask=mask))]),
                    work,
                )
            )


@pytest.mark.pto
def test_indexed_dynamic_owner_capacity():
    n = tirx.Var("n", "int32")
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")

    def run_guarded(owner, indices):
        call = _vgather(_load(owner, indices), offsets=offsets, mask=mask)
        guarded = ir.If(n > 0, _seq(_evaluate(call)), _seq(_evaluate(0)))
        body = _run(_sblock(guarded, owner), params=[n])
        (out,) = _vmi_calls(body, "tl.vmi.vgather")
        return out

    # One-dimensional dynamic owner (n > 0).  The surrounding dynamic owner
    # cases cover the full shape matrix.
    owner = _buffer((n,), "float32", name="owner", scope="shared")
    out = run_guarded(owner, [_int(0)])
    base, pointer = _descriptor(out, 0)
    assert base.source.same_as(owner)
    # The source int32 Var is unchanged; the emitted capacity is widened.
    assert owner.shape[0].same_as(n) and str(owner.shape[0].ty) == "int32"
    extent = pointer.args[1]
    assert isinstance(extent, prim.Cast) and extent.value.same_as(n)
    assert str(extent.ty) == "int64"
    assert _constant(pointer.args[2]) == 1 and _constant(out.args[1]) == 0

    # Dynamic outer dimensions no longer require a length-one coverage proof.
    # The independent capacity representation checks still apply.
    m = tirx.Var("m", "int32")
    owner_nm = _buffer((n, m), "float32", name="owner_nm", scope="shared")
    call_nm = _vgather(_load(owner_nm, [_int(0), _int(0)]), offsets=offsets, mask=mask)
    bounded_outer = ir.If(prim.And(n == 2, m == 128), _seq(_evaluate(call_nm)), _seq(_evaluate(0)))
    body = _run(_sblock(bounded_outer, owner_nm), params=[n, m])
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    base_nm, _ = _descriptor(out, 0)
    assert base_nm.source.same_as(owner_nm)

    dynamic_outer = ir.If(prim.And(n > 1, m > 0), _seq(_evaluate(call_nm)), _seq(_evaluate(0)))
    body = _run(_sblock(dynamic_outer, owner_nm), params=[n, m])
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    base_nm, pointer_nm = _descriptor(out, 0)
    assert base_nm.source.same_as(owner_nm)
    assert str(pointer_nm.args[1].ty) == "int64"

    one_outer = ir.If(prim.And(n == 1, m > 0), _seq(_evaluate(call_nm)), _seq(_evaluate(0)))
    body = _run(_sblock(one_outer, owner_nm), params=[n, m])
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    base_nm, _ = _descriptor(out, 0)
    assert base_nm.source.same_as(owner_nm)

    # (n, 64) keeps its innermost static axis inside the capacity product, so
    # the outer symbolic axis is the one consumed whole.  The capacity must be
    # widened before multiplication: an int32 n * 64 overflows and the
    # mathematical value 4294967360 is the real owner capacity.
    owner_n64 = _buffer((n, 64), "float32", name="owner_n64", scope="shared")
    call_n64 = _vgather(_load(owner_n64, [_int(0), _int(0)]), offsets=offsets, mask=mask)
    capacity_guard = ir.If(n == 67108865, _seq(_evaluate(call_n64)), _seq(_evaluate(0)))
    body = _run(_sblock(capacity_guard, owner_n64), params=[n])
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    base_n64, pointer_n64 = _descriptor(out, 0)
    assert base_n64.source.same_as(owner_n64)
    assert str(pointer_n64.args[1].ty) == "int64", pointer_n64.args[1]
    folded = tvm_tirx.sym.Analyzer().simplify(
        tvm_ffi.structural_map(pointer_n64.args[1], (ir.Var, lambda v: _int(67108865) if v.same_as(n) else v))
    )
    assert isinstance(folded, ir.IntImm) and int(folded.value) == 67108865 * 64, folded
    assert _constant(out.args[1]) == 0


@pytest.mark.pto
def test_indexed_offset_capacity_comparison_width():
    work = _buffer((256,), name="work")
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")

    def run(offset, indices=None):
        call = _vgather(_load(work, indices or [_int(0)]), offset, offsets=offsets, mask=mask)
        return _run(_sblock(_evaluate(call), work))

    # The static owner capacity is int64 and must not be used to narrow D:
    # wide int64 and uint32 offsets are compared in a value-preserving domain
    # and rejected through the normal inside-owner diagnostic instead of
    # throwing while constructing an out-of-range int32 literal.
    for offset in (_int(2**32 + 64, "int64"), _int(2**32 - 1, "uint32")):
        with pytest.raises(RuntimeError, match="provably inside the owner"):
            run(offset)

    # Signed and unsigned offsets that fit keep their original expression and
    # width in the emitted instruction offset, including a symbolic uint32.
    for dtype in ("int64", "uint32"):
        (out,) = _vmi_calls(run(_int(64, dtype)), "tl.vmi.vgather")
        assert str(out.args[1].ty) == dtype, out.args[1]
        assert _constant(out.args[1]) == 64

    d32u = tirx.Var("d32u", "uint32")
    call = _vgather(_load(work, [_int(0)]), d32u, offsets=offsets, mask=mask)
    guarded = ir.If(d32u < _int(256, "uint32"), _seq(_evaluate(call)), _seq(_evaluate(0)))
    (out,) = _vmi_calls(_run(_sblock(guarded, work), params=[d32u]), "tl.vmi.vgather")
    assert isinstance(out.args[1], ir.Var) and out.args[1].same_as(d32u), out.args[1]


@pytest.mark.pto
def test_indexed_bound_pointer_snapshot():
    work = _buffer((256,))
    index = _buffer((1,), "int32", name="index", scope="shared")
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")

    # A saved scalar variable is a stable snapshot leaf: later mutation of the
    # buffer it was read from does not change the rebuilt descriptor offset.
    k = tirx.Var("k", "int32")
    handle = tirx.Var("p", "handle")
    pointer = _access_ptr(work, [k], 64, 1)
    branch = ir.If(
        prim.And(k >= 0, k <= 192),
        ir.SeqStmt(
            [
                ir.Bind(handle, pointer),
                ir.TensorStore(index, [_int(0)], _int(64)),
                _evaluate(_vgather(handle, offsets=offsets, mask=mask)),
            ]
        ),
        _seq(_evaluate(0)),
    )
    body = _run(_sblock(ir.SeqStmt([ir.Bind(k, _load(index, [_int(0)])), branch]), work, index))
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    base, descriptor = _descriptor(out, 0)
    assert base.source.same_as(work)
    assert _constant(descriptor.args[1]) == 256
    assert _constant(descriptor.args[2]) == 1
    assert tvm_tirx.sym.Analyzer().simplify(out.args[1]).same_as(k), out.args[1]

    # A bound pointer whose coordinates contain a mutable read is not a stable
    # snapshot: rebuilding it would re-execute that read at the use point.
    mutable_pointer = _access_ptr(work, [_load(index, [_int(0)])], 64, 1)
    mutable = tirx.Var("mutable", "handle")
    mutable_branch = ir.SeqStmt(
        [
            ir.Bind(mutable, mutable_pointer),
            ir.TensorStore(index, [_int(0)], _int(64)),
            _evaluate(_vgather(mutable, offsets=offsets, mask=mask)),
        ]
    )
    with pytest.raises(RuntimeError, match="stable snapshot"):
        _run(_sblock(mutable_branch, work, index))

    # A direct address is evaluated at the use point, so it is not a snapshot;
    # the normal sign and owner-base proofs still apply.
    direct = _vgather(
        _load(work, [prim.FloorMod(_load(index, [_int(0)]), _int(256))]),
        offsets=offsets,
        mask=mask,
    )
    body = _run(_sblock(_evaluate(direct), work, index))
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    base, descriptor = _descriptor(out, 0)
    assert base.source.same_as(work)
    assert _constant(descriptor.args[1]) == 256
    assert isinstance(out.args[1], prim.FloorMod)

    # Ordinary bound pointers are not subject to the indexed snapshot check.
    ordinary = tirx.Var("ordinary", "handle")
    ordinary_pointer = _access_ptr(work, [_load(index, [_int(0)])], 64, 1)
    ordinary_body = ir.SeqStmt([ir.Bind(ordinary, ordinary_pointer), _evaluate(_vload(ordinary, 0, size=64))])
    body = _run(_sblock(ordinary_body, work, index))
    (out,) = _vmi_calls(body, "tl.vmi.vload")
    assert out.args[0].same_as(ordinary), "ordinary explicit pointer behavior is unchanged"

    # A view without explicit strides derives its strides from shape.  A shape
    # read that enters the linear address is copied into the rebuilt S/D and
    # must be snapshot-stable even though it is not in starts or strides.
    dynamic_inner = prim.FloorMod(_load(index, [_int(0)]), _int(64)) + _int(1)
    implicit_view = _view(work, (4, dynamic_inner), name="implicit_view")
    shape_handle = tirx.Var("shape_handle", "handle")
    shape_pointer = _access_ptr(implicit_view, [_int(1), _int(0)], 1, 1)
    shape_body = ir.SeqStmt(
        [
            _decl(implicit_view, work),
            ir.Bind(shape_handle, shape_pointer),
            ir.TensorStore(index, [_int(0)], _int(16)),
            _evaluate(_vgather(shape_handle, offsets=offsets, mask=mask)),
        ]
    )
    with pytest.raises(RuntimeError, match="stable snapshot"):
        _run(_sblock(shape_body, work, index))

    # An unrelated shape expression outside the actual address is not copied
    # and must not be rejected just because it reads memory.
    irrelevant_view = _view(work, (dynamic_inner, 64), name="irrelevant_view")
    safe_handle = tirx.Var("safe_handle", "handle")
    safe_pointer = _access_ptr(irrelevant_view, [_int(0), _int(32)], 1, 1)
    safe_body = ir.SeqStmt(
        [
            _decl(irrelevant_view, work),
            ir.Bind(safe_handle, safe_pointer),
            ir.TensorStore(index, [_int(0)], _int(16)),
            _evaluate(_vgather(safe_handle, offsets=offsets, mask=mask)),
        ]
    )
    body = _run(_sblock(safe_body, work, index))
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    base, descriptor = _descriptor(out, 0)
    assert base.source.same_as(work)
    assert _constant(descriptor.args[1]) == 256
    assert _constant(out.args[1]) == 32


@pytest.mark.pto
def test_indexed_owner_capacity_stability():
    index = _buffer((1,), "int32", name="index", scope="shared")
    offsets = _vec("offsets", "uint32")
    mask = _mask("mask")

    def run_shape(shape, name):
        owner = _buffer((shape,), "float32", name=name, scope="shared")
        body = _evaluate(_vgather(_load(owner, [_int(0)]), offsets=offsets, mask=mask))
        return _run(_sblock(body, owner))

    # The allocation shape is evaluated when the owner is allocated.  Rebuilding
    # E at the gather would re-read index[0] after the store below, so the
    # descriptor would claim a capacity unrelated to the real allocation.
    mutable_shape = prim.FloorMod(_load(index, [_int(0)]), _int(64)) + _int(1)
    owner = _buffer((mutable_shape,), "float32", name="owner", scope="shared")
    gather = _vgather(_load(owner, [_int(0)]), offsets=offsets, mask=mask)
    mutable_body = ir.SeqStmt([ir.TensorStore(index, [_int(0)], _int(0)), _evaluate(gather)])
    with pytest.raises(
        RuntimeError,
        match=r"owner capacity is not a stable snapshot: shape dimension 0 .*scalar Var",
    ):
        _run(_sblock(mutable_body, owner, index))

    # A scalar saved before the allocation is a stable snapshot leaf.  Mutating
    # index afterwards must not change E, and E must still reference the saved
    # Var instead of re-expanding its mutable definition.
    saved = tirx.Var("saved_shape", "int32")
    saved_owner = _buffer((saved,), "float32", name="saved_owner", scope="shared")
    saved_gather = _vgather(_load(saved_owner, [_int(0)]), offsets=offsets, mask=mask)
    saved_body = ir.SeqStmt(
        [
            ir.Bind(saved, prim.FloorMod(_load(index, [_int(0)]), _int(64)) + _int(1)),
            ir.If(
                prim.And(saved > 0, saved <= 64),
                _seq(
                    _sblock(
                        ir.SeqStmt(
                            [
                                ir.TensorStore(index, [_int(0)], _int(0)),
                                _evaluate(saved_gather),
                            ]
                        ),
                        saved_owner,
                    )
                ),
                _seq(_evaluate(0)),
            ),
        ]
    )
    body = _run(_sblock(saved_body, index))
    (out,) = _vmi_calls(body, "tl.vmi.vgather")
    base, descriptor = _descriptor(out, 0)
    assert base.source.same_as(saved_owner)
    extent = descriptor.args[1]
    assert isinstance(extent, prim.Cast) and extent.value.same_as(saved), extent
    assert str(extent.ty) == "int64", extent
    assert _constant(out.args[1]) == 0

    # The raw shape is scanned before the analyzer folds it: a read that would
    # fold away (index[0] * 0) is still re-evaluated at the use point.
    foldable_shape = prim.Mul(_load(index, [_int(0)]), _int(0)) + _int(64)
    with pytest.raises(
        RuntimeError,
        match=r"owner capacity is not a stable snapshot: shape dimension 0 .*scalar Var",
    ):
        run_shape(foldable_shape, "foldable_owner")

    # Direct Calls are rejected conservatively, including pure calls; a scalar
    # Var is the supported snapshot.
    with pytest.raises(RuntimeError, match="executes a call"):
        run_shape(tirx.call_pure_extern("capacity_value", ty="int32"), "call_owner")

    # A pure call is stable once its value is saved in a scalar Var: E must use
    # that Var instead of re-expanding the call at the gather.  A stable integer
    # expression may also combine the saved Var with comparisons, Select, and
    # FloorMod that are evaluated from the saved snapshot at the use point.
    capacity = tirx.Var("saved_capacity", "int32")
    capacity_owner = _buffer((capacity,), "float32", name="capacity_owner", scope="shared")
    stable_owner = _buffer(
        (prim.Select(capacity > 0, prim.FloorMod(capacity, _int(64)) + _int(1), _int(64)),),
        "float32",
        name="stable_owner",
        scope="shared",
    )
    capacity_body = ir.SeqStmt(
        [
            ir.Bind(
                capacity,
                prim.FloorMod(tirx.call_pure_extern("capacity_value", ty="int32"), _int(64)) + _int(1),
            ),
            ir.If(
                prim.And(capacity > 0, capacity <= 64),
                _seq(
                    _sblock(
                        ir.SeqStmt(
                            [
                                _evaluate(
                                    _vgather(
                                        _load(capacity_owner, [_int(0)]),
                                        offsets=offsets,
                                        mask=mask,
                                    )
                                ),
                                _evaluate(
                                    _vgather(
                                        _load(stable_owner, [_int(0)]),
                                        offsets=offsets,
                                        mask=mask,
                                    )
                                ),
                            ]
                        ),
                        capacity_owner,
                        stable_owner,
                    )
                ),
                _seq(_evaluate(0)),
            ),
        ]
    )
    body = _run(_sblock(capacity_body, index))
    capacity_out, stable_out = _vmi_calls(body, "tl.vmi.vgather")
    capacity_base, capacity_descriptor = _descriptor(capacity_out, 0)
    assert capacity_base.source.same_as(capacity_owner)
    capacity_extent = capacity_descriptor.args[1]
    assert isinstance(capacity_extent, prim.Cast) and capacity_extent.value.same_as(capacity)
    assert str(capacity_extent.ty) == "int64"
    stable_base, stable_descriptor = _descriptor(stable_out, 0)
    assert stable_base.source.same_as(stable_owner)
    stable_extent = stable_descriptor.args[1]
    assert str(stable_extent.ty) == "int64", stable_extent
    stable_nodes = []
    tvm_ffi.structural_walk(stable_extent, stable_nodes.append, order="post")
    assert any(isinstance(node, prim.Select) for node in stable_nodes)
    assert any(isinstance(node, prim.FloorMod) for node in stable_nodes)
    assert not any(isinstance(node, (ir.TensorLoad, ir.Call)) for node in stable_nodes)


# ---------------------------------------------------------------------------
# Target isolation
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_passes_through_non_target_and_non_vmi():
    work = _buffer((64,))
    body = _evaluate(_vload(_load(work, [_int(0)]), size=64))

    for target in (None, tvm_tirx.target.Target({"kind": "cuda"})):
        mod = _module(body, target=target)
        after = ascend.LegalizePTOVMIMemoryAccess()(mod)
        assert after["main"].body.same_as(mod["main"].body)

    pointer = _access_ptr(work, [_int(0)], 64, 1)
    mod = _module(_evaluate(pointer))
    after = ascend.LegalizePTOVMIMemoryAccess()(mod)
    assert after["main"].body.same_as(mod["main"].body)


def test_shared_scalar_definitions_with_fixed_vmi_addresses():
    work = _buffer((128,))
    i = tirx.Var("i", "int64")
    scalars = [tirx.Var(f"a{level}", "int64") for level in range(65)]
    seq = [ir.Bind(scalars[0], i), ir.Bind(scalars[1], i + _int(1, "int64"))]
    for level in range(2, len(scalars)):
        seq.append(ir.Bind(scalars[level], scalars[level - 1] + scalars[level - 2]))
    value = _vec("value")
    seq.extend([ir.Bind(value, _vload(_load(work, [_int(0)]))), _evaluate(_vstore(value, _load(work, [_int(64)])))])
    body = ir.For(i, _int(0, "int64"), _int(2, "int64"), _int(1, "int64"), ir.ForKind.DEFAULT, ir.SeqStmt(seq))

    result = _run(_sblock(body, work))
    load = _vmi_calls(result)[0]
    store = _vmi_calls(result, "tl.vmi.vstore")[0]
    _assert_plan(load, address_index=0, b=0, e=64, d=0, rw=1)
    _assert_plan(store, address_index=1, b=64, e=64, d=0, rw=2)


def test_non_vmi_unsigned_cast_is_not_analyzed():
    i = tirx.Var("i", "int32")
    signed = tirx.Var("signed", "int32")
    unsigned = tirx.Var("unsigned", "uint32")
    body = ir.For(
        i,
        0,
        64,
        1,
        ir.ForKind.DEFAULT,
        ir.SeqStmt(
            [
                ir.Bind(signed, i - 1),
                ir.Bind(unsigned, prim.Cast("uint32", signed)),
                ir.Evaluate(unsigned),
            ]
        ),
    )
    mod = _module(body)
    ir.assert_structural_equal(ascend.LegalizePTOVMIMemoryAccess()(mod), mod)


@pytest.mark.parametrize("binding", ["bind", "let", "alias"])
@pytest.mark.parametrize("memory_uses_cast", [False, True])
def test_wrapping_cast_with_vmi(binding, memory_uses_cast):
    work = _buffer((64,))
    i, signed = tirx.Var("i", "int32"), tirx.Var("signed", "int32")
    unsigned = tirx.Var("unsigned", "uint32")
    alias = tirx.Var("alias", "uint32")
    cast = prim.Cast("uint32", signed)
    index = prim.Cast("int32", alias if binding == "alias" else unsigned) if memory_uses_cast else _int(0)
    load = _vload(_load(work, [index]), size=64)
    if binding == "let":
        tail = _evaluate(tirx.Let(unsigned, cast, load))
    else:
        seq = [ir.Bind(unsigned, cast)]
        if binding == "alias":
            seq.append(ir.Bind(alias, unsigned + ir.IntImm("uint32", 0)))
        seq.append(_evaluate(load))
        tail = ir.SeqStmt(seq)
    body = ir.For(i, 0, 64, 1, ir.ForKind.DEFAULT, ir.SeqStmt([ir.Bind(signed, i - 1), tail]))
    if memory_uses_cast:
        with pytest.raises(RuntimeError, match="potentially wrapping integer cast"):
            _run(_sblock(body, work))
    else:
        result = _run(_sblock(body, work))
        assert len(_vmi_calls(result)) == 1
        _assert_no_raw_address(result)


def test_nonwrapping_cast_keeps_descriptor_proof():
    work = _buffer((128,))
    i, unsigned = tirx.Var("i", "int32"), tirx.Var("unsigned", "uint32")
    body = ir.For(
        i,
        0,
        65,
        1,
        ir.ForKind.DEFAULT,
        ir.SeqStmt(
            [
                ir.Bind(unsigned, prim.Cast("uint32", i)),
                _evaluate(_vload(_load(work, [prim.Cast("int32", unsigned)]), size=64)),
            ]
        ),
    )
    _assert_no_raw_address(_run(_sblock(body, work)))


@pytest.mark.parametrize("field", ["offset", "extent", "shape", "stride", "elem_offset"])
def test_wrapping_cast_in_descriptor_metadata_rejected(field):
    i = tirx.Var("i", "int32")
    unsigned = tirx.Var("unsigned", "uint32")
    value = prim.Cast("int64", unsigned)
    kwargs = {}
    if field == "stride":
        kwargs["strides"] = [value]
    if field == "elem_offset":
        kwargs["elem_offset"] = value
    work = _buffer([value if field == "shape" else 64], "float32", scope="shared", **kwargs)
    pointer = _access_ptr(work, [_int(0)], value if field == "extent" else 64, 1)
    load = _vload(pointer, offset=value if field == "offset" else 0)
    body = ir.For(
        i,
        0,
        64,
        1,
        ir.ForKind.DEFAULT,
        ir.SeqStmt(
            [
                ir.Bind(unsigned, prim.Cast("uint32", i - 1)),
                _evaluate(load),
            ]
        ),
    )
    with pytest.raises(RuntimeError, match="potentially wrapping integer cast"):
        _run(_sblock(body, work))


@pytest.mark.parametrize("context", ["if", "assert", "assume", "select", "call"])
def test_wrapping_cast_condition_does_not_install_false_facts(context):
    i = tirx.Var("i", "int32")
    unsigned = tirx.Var("unsigned", "uint32")
    cast = prim.Cast("uint32", i - 1)
    condition = cast < ir.IntImm("uint32", 64)
    work = _buffer((64,))
    # The same condition at runtime cannot justify narrowing the cast globally.
    bad = _evaluate(_vload(_load(work, [prim.Cast("int64", unsigned)]), size=1))
    if context == "if":
        tail = ir.If(condition, _seq(bad), _seq(_evaluate(0)))
    elif context == "assert":
        tail = ir.SeqStmt([ir.AssertStmt(condition, ir.StringImm("RuntimeError"), [ir.StringImm("range")]), bad])
    elif context == "assume":
        tail = ir.SeqStmt([_evaluate(tirx.assume_always(condition)), bad])
    else:
        guarded = (
            prim.Select(condition, unsigned, ir.IntImm("uint32", 0))
            if context == "select"
            else prim.if_then_else(condition, unsigned, ir.IntImm("uint32", 0))
        )
        tail = _evaluate(_vload(_load(work, [prim.Cast("int64", guarded)]), size=1))
    body = ir.For(
        i,
        0,
        64,
        1,
        ir.ForKind.DEFAULT,
        ir.SeqStmt(
            [
                ir.Bind(unsigned, cast),
                tail,
            ]
        ),
    )
    with pytest.raises(RuntimeError, match="potentially wrapping integer cast"):
        _run(_sblock(body, work))


def test_descriptor_construction_with_branch_assertion():
    work = _buffer((1, 128))
    i = tirx.Var("i", "int32")
    condition = prim.Cast("uint32", i - 1) < _int(2, "uint32")
    assertion = ir.AssertStmt(i < 2, ir.StringImm("RuntimeError"), [ir.StringImm("range")])
    store = _evaluate(_vstore(_vec("value"), _load(work, [_int(0), 64 * i])))
    tail = ir.If(condition, ir.SeqStmt([assertion, store]), None)
    body = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, _seq(tail))
    _assert_no_raw_address(_run(_sblock(body, work)))


@pytest.mark.parametrize("scope", ["for_min", "for_extent", "block_min", "block_extent", "attr", "assume", "while"])
def test_descriptor_construction_with_body_assertion(scope):
    work = _buffer((1, 128))
    i, j = tirx.Var("i", "int32"), tirx.Var("j", "int32")
    execute_body = tirx.Var("execute_body", "bool")
    unsafe = prim.Cast("int32", prim.Cast("uint32", i - 1))
    assertion = ir.AssertStmt(i < 2, ir.StringImm("RuntimeError"), [ir.StringImm("range")])
    store = _evaluate(_vstore(_vec("value"), _load(work, [_int(0), 64 * i])))
    scoped_body = ir.SeqStmt([assertion, store])
    if scope == "for_min":
        wrapper = ir.For(j, unsafe, unsafe, 1, ir.ForKind.DEFAULT, scoped_body)
    elif scope == "for_extent":
        # Keep the wrapping cast in an expression whose runtime value is zero.
        wrapper = ir.For(j, 0, prim.Mul(unsafe, _int(0)), 1, ir.ForKind.DEFAULT, scoped_body)
    elif scope.startswith("block"):
        minimum = unsafe if scope == "block_min" else _int(0)
        extent = _int(1) if scope == "block_min" else prim.Add(prim.Sub(unsafe, unsafe), _int(1))
        wrapper = ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [minimum if scope == "block_min" else extent],
            [],
            ir.DictAttrs({}),
            scoped_body,
            [],
        )
    elif scope == "attr":
        wrapper = ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [unsafe],
            [],
            ir.DictAttrs({"test_scope": _int(1)}),
            scoped_body,
            [],
        )
    elif scope == "assume":
        condition = prim.Cast("uint32", i - 1) < _int(2, "uint32")
        wrapper = ir.SeqStmt([_evaluate(tirx.assume_always(condition)), assertion, store])
    else:
        wrapper = ir.While(execute_body, scoped_body)
    body = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, _seq(wrapper))
    result = _run(_sblock(body, work), params=[execute_body])
    assert len(_vmi_calls(result, "tl.vmi.vstore")) == 1
    _assert_no_raw_address(result)


def test_cast_safe_in_guarded_scope_keeps_proof():
    work = _buffer((128,))
    i, unsigned = tirx.Var("i", "int32"), tirx.Var("unsigned", "uint32")
    body = ir.For(
        i,
        0,
        65,
        1,
        ir.ForKind.DEFAULT,
        ir.If(
            i >= 1,
            ir.SeqStmt(
                [
                    ir.Bind(unsigned, prim.Cast("uint32", i - 1)),
                    _evaluate(_vload(_load(work, [prim.Cast("int32", unsigned)]), size=64)),
                ]
            ),
            _seq(_evaluate(0)),
        ),
    )
    _assert_no_raw_address(_run(_sblock(body, work)))


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "uint64", "int8", "int16"])
def test_narrowing_and_signedness_cast_cannot_prove_small_access(dtype):
    work = _buffer((64,))
    i, small = tirx.Var("i", "int32"), tirx.Var("small", dtype)
    source = i - 1 if dtype.startswith("uint") else i * 2048
    body = ir.For(
        i,
        0,
        64,
        1,
        ir.ForKind.DEFAULT,
        ir.SeqStmt(
            [
                ir.Bind(small, prim.Cast(dtype, source)),
                _evaluate(_vload(_load(work, [prim.Cast("int64", small)]), size=1)),
            ]
        ),
    )
    with pytest.raises(RuntimeError, match="potentially wrapping integer cast"):
        _run(_sblock(body, work))


def test_wrapping_let_does_not_pollute_outer_scalar_proof():
    work = _buffer((64,))
    i = tirx.Var("i", "int32")
    outer, inner = tirx.Var("offset", "uint32"), tirx.Var("offset", "uint32")
    harmless = tirx.Let(inner, prim.Cast("uint32", i - 1), _vload(_load(work, [_int(0)]), size=64))
    body = ir.For(
        i,
        0,
        64,
        1,
        ir.ForKind.DEFAULT,
        ir.SeqStmt(
            [
                ir.Bind(outer, ir.IntImm("uint32", 0)),
                _evaluate(harmless),
                _evaluate(_vload(_load(work, [prim.Cast("int32", outer)]), size=64)),
            ]
        ),
    )
    result = _run(_sblock(body, work))
    assert len(_vmi_calls(result)) == 2
    _assert_no_raw_address(result)


def test_cast_guarded_through_scalar_alias_keeps_proof():
    work = _buffer((128,))
    i, signed = tirx.Var("i", "int32"), tirx.Var("signed", "int32")
    unsigned = tirx.Var("unsigned", "uint32")
    body = ir.For(
        i,
        0,
        65,
        1,
        ir.ForKind.DEFAULT,
        ir.SeqStmt(
            [
                ir.Bind(signed, i - 1),
                ir.If(
                    signed >= 0,
                    ir.SeqStmt(
                        [
                            ir.Bind(unsigned, prim.Cast("uint32", signed)),
                            _evaluate(_vload(_load(work, [prim.Cast("int32", unsigned)]), size=64)),
                        ]
                    ),
                    _seq(_evaluate(0)),
                ),
            ]
        ),
    )
    _assert_no_raw_address(_run(_sblock(body, work)))
