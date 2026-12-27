"""RewriteFp4ToFp4x2 counts genuine fp4 storage in packed pairs, nothing else.

An fp4 ``T.view`` over non-fp4 storage indexes that storage in bytes, so its
accesses must not be halved when fp4 storage shows up elsewhere in the kernel
(issue #5272). Storage that really is fp4 is still re-indexed in pairs.
"""

import pytest
from tilelang import tvm
from tilelang.ascend import transform
from tvm import tirx
from testing.ascend._ir import nodes

FP4 = "float4_e2m1fn"
FP4X2 = "float4_e2m1fnx2"


def _fp4_views():
    """An fp4 T.view over each of two int8 buffers, addressed in bytes.

    The views share the data Var of the storage, as T.view leaves them
    after FlattenBuffer: they are not declared, only accessed.
    """
    source = tirx.decl_buffer((64,), "int8", name="source")
    target = tirx.decl_buffer((64,), "int8", name="target")
    view = tirx.decl_buffer((128,), FP4, name="view", data=source.data)
    result = tirx.decl_buffer((128,), FP4, name="result", data=target.data)
    return source, target, view, result


def _rewrite(body, *params):
    before = tvm.IRModule({"main": tirx.PrimFunc([buffer.data for buffer in params], body)})
    return transform.RewriteFp4ToFp4x2()(before)


@pytest.mark.parametrize("index", [2, 1], ids=["even", "odd"])
# T.alloc_shared declares its buffer flat; T.alloc_local allocates it.
@pytest.mark.parametrize("declare", [tirx.DeclBuffer, tirx.AllocBuffer], ids=["shared", "local"])
def test_byte_backed_view_keeps_its_index_next_to_fp4_storage(index, declare):
    source, target, view, result = _fp4_views()
    i = tirx.const(index)
    fp4 = tirx.decl_buffer((128,), FP4, name="fp4", scope="shared.dyn")
    after = _rewrite(tirx.SeqStmt([declare(fp4), tirx.BufferStore(result, view[i], [i])]), source, target)
    (load,), (store,) = nodes(after, tirx.BufferLoad), nodes(after, tirx.BufferStore)
    assert load.buffer.data.same_as(source.data) and int(load.indices[0]) == index
    assert store.buffer.data.same_as(target.data) and int(store.indices[0]) == index
    # Element types still agree with the accesses to the fp4 storage.
    assert load.buffer.dtype == store.buffer.dtype == load.dtype == FP4X2


def test_scalar_fp4_value_keeps_a_scalar_access_to_a_view():
    source, target, view, result = _fp4_views()
    i = tirx.const(1)
    copy = tirx.BufferStore(result, view[i], [i])
    fill = tirx.BufferStore(result, tirx.Cast(FP4, tirx.const(1.0, "float32")), [i])
    fp4 = tirx.decl_buffer((128,), FP4, name="fp4", scope="shared.dyn")
    after = _rewrite(tirx.SeqStmt([tirx.DeclBuffer(fp4), copy, fill]), source, target)
    (load,), (copied, filled) = nodes(after, tirx.BufferLoad), nodes(after, tirx.BufferStore)
    assert load.buffer.dtype == copied.buffer.dtype == load.dtype == FP4X2
    assert int(load.indices[0]) == int(copied.indices[0]) == 1
    assert filled.buffer.data.same_as(target.data)
    assert filled.buffer.dtype == filled.value.dtype == FP4 and int(filled.indices[0]) == 1


@pytest.mark.parametrize("packed", [False, True], ids=["fp4", "packed-pairs"])
def test_fp4_storage_is_indexed_in_pairs(packed):
    if packed:
        # A scalar fp4 view of storage that is already typed as packed pairs.
        storage = tirx.decl_buffer((64,), FP4X2, name="storage")
        buffer = tirx.decl_buffer((128,), FP4, name="buffer", data=storage.data)
    else:
        storage = buffer = tirx.decl_buffer((128,), FP4, name="buffer")
    i = tirx.const(4)
    after = _rewrite(tirx.SeqStmt([tirx.DeclBuffer(buffer), tirx.BufferStore(buffer, buffer[i], [i])]), storage)
    (load,), (store,) = nodes(after, tirx.BufferLoad), nodes(after, tirx.BufferStore)
    (decl,) = nodes(after, tirx.DeclBuffer)
    # fp4 element 4 is packed pair 2.
    for access in (load, store):
        tvm.ir.assert_structural_equal(access.indices[0], tirx.FloorDiv(i, tirx.const(2)))
    assert load.dtype == load.buffer.dtype == store.buffer.dtype == decl.buffer.dtype == FP4X2
    tvm.ir.assert_structural_equal(decl.buffer.shape[0], tirx.FloorDiv(tirx.const(128), tirx.const(2)))


@pytest.mark.parametrize("through_view", [False, True], ids=["int8", "fp4-view"])
def test_kernel_without_fp4_storage_is_unchanged(through_view):
    source, target, view, result = _fp4_views()
    i = tirx.const(4)
    if through_view:
        body = tirx.BufferStore(result, view[i], [i])
    else:
        body = tirx.BufferStore(target, source[i], [i])
    before = tvm.IRModule({"main": tirx.PrimFunc([source.data, target.data], body)})
    tvm.ir.assert_structural_equal(transform.RewriteFp4ToFp4x2()(before), before)
