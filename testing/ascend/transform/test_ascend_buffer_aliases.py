"""Manual alias inference uses completion edges on the accessing hardware pipe."""

import pytest
import tilelang.ascend.language as T
import tvm_tirx as tvm
from tvm_tirx import ir, tirx
from tilelang.ascend import transform
from tilelang.utils.language import tensor_access_ptr


def _call(name, *args):
    return ir.Evaluate(ir.Call(ir.Op.get("tl." + name), list(args), ty="void"))


def _load(gm, ub):
    return _call("ascend_copy_gm_to_ubuf", tensor_access_ptr(ub, "w"), tensor_access_ptr(gm, "r"), 0, 1, 256, 0, 0, 0, 0, 0, 0)


def _store(ub, gm):
    return _call("ascend_copy_ubuf_to_gm", tensor_access_ptr(gm, "w"), tensor_access_ptr(ub, "r"), 0, 1, 256, 0, 0, 0)


def _flags(pipe):
    return [_call("ascend_set_flag", pipe, 0), _call("ascend_wait_flag", pipe, 0)]


def _module(buffers, body, gm):
    allocs = [ir.Bind(b, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[b.ty], ty=b.ty)) for b in buffers]
    return tvm.IRModule({"main": tirx.Function([gm], ir.SeqStmt([*allocs, *body]), None, ir.DictAttrs({"global_symbol": "main"}))})


def _may_alias(after, a, b):
    return b in after["main"].attrs["tl.buffer_alias_map"][a]


@pytest.mark.parametrize("release", ["none", "acquire-only", "MTE3_MTE2", "PIPE_ALL"])
def test_dma_read_requires_a_completion_edge_before_reuse(release):
    gm = tirx.Var("gm", tirx.TensorType((64,), "float32", "global"))
    a = tirx.Var("a", tirx.TensorType((64,), "float32", "shared.dyn"))
    b = tirx.Var("b", tirx.TensorType((64,), "float32", "shared.dyn"))
    between = []
    if release == "acquire-only":
        between = [_call("ascend_wait_flag", "MTE3_MTE2", 0)]
    elif release == "MTE3_MTE2":
        between = _flags(release)
    elif release == "PIPE_ALL":
        between = [_call("ascend_pipe_barrier", "PIPE_ALL")]
    before = _module(
        [a, b], [_load(gm, a), *_flags("MTE2_MTE3"), _store(a, gm), *between, _load(gm, b), *_flags("MTE2_MTE3"), _store(b, gm)], gm
    )
    after = transform.InferBufferAliases()(before)
    assert _may_alias(after, a, b) == (release in ("MTE3_MTE2", "PIPE_ALL"))


@pytest.mark.parametrize("release_pipe", ["S_MTE2", "V_MTE2"])
def test_pad_value_operand_is_scalar_even_inside_vector_block(release_pipe):
    gm = tirx.Var("gm", tirx.TensorType((64,), "float32", "global"))
    a = tirx.Var("a", tirx.TensorType((64,), "float32", "shared.dyn"))
    b = tirx.Var("b", tirx.TensorType((64,), "float32", "shared.dyn"))
    body = ir.SeqStmt(
        [_load(gm, a), *_flags("MTE2_S"), ir.Evaluate(T.ascend_set_copy_pad_value(a[0])), *_flags(release_pipe), _load(gm, b)]
    )
    vector = ir.RegionStmt(ir.Op.get("tl.code_block"), [], [], ir.DictAttrs({"tl.block_name": "VECTOR"}), body, [])
    before = _module([a, b], [vector], gm)
    after = transform.InferBufferAliases()(before)
    assert _may_alias(after, a, b) == (release_pipe == "S_MTE2")


@pytest.mark.parametrize("release_pipe", ["PIPE_MTE1", "PIPE_FIX"])
def test_cross_core_handshake_only_releases_its_local_pipe(release_pipe):
    gm = tirx.Var("gm", tirx.TensorType((64,), "float32", "global"))
    a = tirx.Var("a", tirx.TensorType((64,), "float32", "shared.l1"))
    b = tirx.Var("b", tirx.TensorType((64,), "float32", "shared.l1"))
    l0a = tirx.Var("l0a", tirx.TensorType((64,), "float32", "shared.l0a"))
    # The Cube reader is MTE1. A FIX release cannot complete that read, even
    # if Vector returns a token that Cube acquires on MTE2 before filling b.
    cube_read = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "CUBE"}),
        ir.SeqStmt(
            [
                _call(
                    "ascend_copy_gm_to_cbuf", tensor_access_ptr(a, "w"), tensor_access_ptr(gm, "r"), 0, 16, 0, 4, 16, 0, 0, 0, 4, "float32"
                ),
                *_flags("MTE2_MTE1"),
                _call("ascend_load_cbuf_to_ca", tensor_access_ptr(l0a, "w"), tensor_access_ptr(a, "r")),
                _call("ascend_cross_core_set_flag", 4, release_pipe, 0),
            ]
        ),
        [],
    )
    vector = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "VECTOR"}),
        ir.SeqStmt(
            [
                _call("ascend_cross_core_wait_flag", 4, "PIPE_MTE3", 0),
                _call("ascend_cross_core_set_flag", 4, "PIPE_MTE3", 1),
            ]
        ),
        [],
    )
    cube_write = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "CUBE"}),
        ir.SeqStmt(
            [
                _call("ascend_cross_core_wait_flag", 4, "PIPE_MTE2", 1),
                _call(
                    "ascend_copy_gm_to_cbuf", tensor_access_ptr(b, "w"), tensor_access_ptr(gm, "r"), 0, 16, 0, 4, 16, 0, 0, 0, 4, "float32"
                ),
            ]
        ),
        [],
    )
    before = _module([a, b, l0a], [cube_read, vector, cube_write], gm)
    after = transform.InferBufferAliases()(before)
    assert _may_alias(after, a, b) == (release_pipe == "PIPE_MTE1")
