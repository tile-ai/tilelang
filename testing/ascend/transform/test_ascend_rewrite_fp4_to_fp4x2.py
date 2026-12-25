"""Byte-backed fp4 T.views keep byte addressing next to genuine fp4 storage.

``RewriteFp4ToFp4x2`` halves fp4 indices only for storage that really is fp4.
``V = T.view(A_int8, ..., dtype="float4_e2m1fn")`` indexes ``A`` in bytes, so
an unrelated genuine fp4 buffer in the same kernel must not change how the
views are accessed (issue #5272). The kernel without that buffer is the
reference. One test checks that genuine fp4 storage is still re-indexed, and
the PTO test pins where the PTO codegen rejects a writable fp4 view.

These tests lower to source only, so they run on hosts without an NPU.
"""

import re

import pytest
import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tvm.target import Target

FP4 = "float4_e2m1fn"
_ACCESS = re.compile(r"float4_e2m1x2_t\*\)(?:V|W)\b")
_PTO = Target({"kind": "ascend", "keys": ["pto", "ascend"]})


def _accesses(prim_func):
    """The generated lines that read V or write W."""
    source = tilelang.lower(prim_func, target="ascend").kernel_source
    return [ln.strip() for ln in source.splitlines() if _ACCESS.search(ln)]


def _copy_view_byte(with_fp4_storage, index=2):
    @T.prim_func
    def main(A: T.Tensor((64,), "int8"), Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            if with_fp4_storage:
                B = T.alloc_shared((128,), FP4)
                T.evaluate(T.call_extern("int32", "keep", T.access_ptr(B, "r")))
            V = T.view(A, shape=(128,), dtype=FP4)
            W = T.view(Out, shape=(128,), dtype=FP4)
            W[index] = V[index]

    return main


@pytest.mark.parametrize("index", [2, 1], ids=["even", "odd"])
def test_view_access_does_not_depend_on_unrelated_fp4_storage(index):
    assert _accesses(_copy_view_byte(True, index)) == _accesses(_copy_view_byte(False, index))


@pytest.mark.pto
@pytest.mark.parametrize("with_fp4_storage", [False, True], ids=["views-only", "with-fp4-storage"])
def test_pto_rejects_scalar_access_to_a_writable_fp4_view(with_fp4_storage):
    # The PTO codegen lowers scalar bypass accesses only. The view's store is
    # marked for the bypass whether it carries the scalar or the packed pair
    # dtype, so both kernels stop at that check.
    with pytest.raises(tvm.error.InternalError, match="PTO GM dcache bypass only supports"):
        tilelang.lower(_copy_view_byte(with_fp4_storage), target=_PTO)


def test_writable_view_keeps_dcache_bypass_next_to_fp4_storage():
    def kernel(with_fp4_storage):
        @T.prim_func
        def main(A: T.Tensor((64,), "int8"), Out: T.Tensor((64,), "int8")):
            with T.Kernel(1):
                if with_fp4_storage:
                    B = T.alloc_shared((128,), FP4)
                    T.evaluate(T.call_extern("int32", "keep", T.access_ptr(B, "r")))
                W = T.view(Out, shape=(128,), dtype=FP4)
                W[2] = W[1]

        return main

    assert _accesses(kernel(True)) == _accesses(kernel(False))


def test_view_of_shared_int8_storage_keeps_byte_addressing():
    @T.prim_func
    def main(Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            G = T.alloc_shared((128,), FP4)
            B = T.alloc_shared((64,), "int8")
            T.evaluate(T.call_extern("int32", "keep", T.access_ptr(G, "r")))
            T.evaluate(T.call_extern("int32", "keep", T.access_ptr(B, "r")))
            V = T.view(B, shape=(128,), dtype=FP4)
            W = T.view(Out, shape=(128,), dtype=FP4)
            W[2] = V[2]

    source = tilelang.lower(main, target="ascend").kernel_source
    # B's byte offset in the merged UB buffer, and the byte V[2] must read.
    (store,) = [ln for ln in source.splitlines() if "write_gm_bypass_dcache" in ln]
    base = re.search(r"int8_t\*\)buf_dyn_shmem\)\[(\d+)\]", source)
    load = re.search(r"float4_e2m1x2_t\*\)buf_dyn_shmem\)\[(\d+)\]", store)
    assert base and load, source
    assert int(load.group(1)) == int(base.group(1)) + 2


def test_genuine_fp4_storage_is_still_indexed_in_pairs():
    @T.prim_func
    def main(Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            B = T.alloc_shared((128,), FP4)
            VB = T.view(B, shape=(128,), dtype=FP4)
            W = T.view(Out, shape=(128,), dtype=FP4)
            T.evaluate(T.call_extern("int32", "keep", T.access_ptr(B, "r")))
            W[2] = VB[4]

    (store,) = _accesses(main)
    # The byte-backed view is written at byte 2; genuine fp4 element 4 is
    # packed pair 2.
    assert re.search(r"float4_e2m1x2_t\*\)W \+ 2\)", store), store
    assert re.search(r"\bVB\[2\]", store), store
