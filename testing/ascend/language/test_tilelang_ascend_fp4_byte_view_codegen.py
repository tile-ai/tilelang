"""A byte-backed fp4 T.view is accessed the same with or without fp4 storage nearby.

``V = T.view(A_int8, ..., dtype="float4_e2m1fn")`` indexes ``A`` in bytes.
The kernel without fp4 storage is the reference for the one that also has it
(issue #5272). The tests lower to source only, so they run on hosts without
an NPU.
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


def _copy_views(with_fp4_storage, index):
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


def _accesses(kernel, target="ascend"):
    """The generated lines that read V or write W."""
    source = tilelang.lower(kernel, target=target).kernel_source
    return [ln.strip() for ln in source.splitlines() if _ACCESS.search(ln)]


@pytest.mark.parametrize("index", [2, 1], ids=["even", "odd"])
def test_view_access_does_not_depend_on_fp4_storage(index):
    assert _accesses(_copy_views(True, index)) == _accesses(_copy_views(False, index))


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


@pytest.mark.pto
@pytest.mark.parametrize("with_fp4_storage", [False, True], ids=["views-only", "with-fp4-storage"])
def test_pto_rejects_scalar_access_to_a_writable_fp4_view(with_fp4_storage):
    # The PTO codegen lowers scalar dcache bypass accesses only, so both
    # kernels stop at that check instead of one of them reaching PTO DSL.
    with pytest.raises(tvm.error.InternalError, match="PTO GM dcache bypass only supports"):
        tilelang.lower(_copy_views(with_fp4_storage, 2), target=_PTO)
