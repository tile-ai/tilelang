"""Byte-backed fp4 T.view aliases must keep byte addressing (issue #5272).

``RewriteFp4ToFp4x2`` halves fp4 indices only for data vars genuinely
allocated / typed as fp4. A ``T.view(A_int8, dtype="float4_e2m1fn")`` keeps
byte-based addressing, so ``V[2]`` must stay index 2 no matter whether an
unrelated genuine fp4 buffer exists in the same kernel, and ``V[1]`` must not
trip the pass's even-index check. The same contract reaches
``MergeUBAllocations``: a view over byte storage merged at a nonzero byte
offset must keep that byte base instead of scaling it to fp4-element units.

These tests lower to source only, so they run on hosts without an NPU.
"""

import re

import tilelang
import tilelang.ascend.language as T


def _lower(prim_func):
    return tilelang.lower(prim_func, target="ascend").kernel_source


# Bracketed accesses: ((__gm__ float4_e2m1x2_t*)V)[2]
_LOAD_INDEX = re.compile(r"float4_e2m1x2_t\*\)\w+\)\[(\d+)\]")
# Pointer-arithmetic stores: ((__gm__ float4_e2m1x2_t*)W + 2)
_STORE_OFFSET = re.compile(r"float4_e2m1x2_t\*\)\w+\s*\+\s*(\d+)\)")


def _fp4_lines(source):
    # Skip address-of descriptors like (&(((__ubuf__ float4_e2m1x2_t*)B)[0]))
    # emitted for access_ptr arguments; only data accesses count.
    return [ln for ln in source.splitlines() if "float4_e2m1x2_t" in ln and "&((" not in ln]


def _load_indices(source):
    return [int(m.group(1)) for ln in _fp4_lines(source) for m in _LOAD_INDEX.finditer(ln)]


def _store_offsets(source):
    return [int(m.group(1)) for ln in _fp4_lines(source) for m in _STORE_OFFSET.finditer(ln)]


def test_view_over_int8_keeps_byte_addressing_without_fp4_buffers():
    @T.prim_func
    def kernel(A: T.Tensor((64,), "int8"), Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            V = T.view(A, shape=(128,), dtype="float4_e2m1fn")
            W = T.view(Out, shape=(128,), dtype="float4_e2m1fn")
            W[2] = V[2]

    src = _lower(kernel)
    assert _load_indices(src) == [2]
    assert _store_offsets(src) == [2]


def test_view_over_int8_keeps_byte_addressing_beside_genuine_fp4():
    # With the bug, the unrelated genuine fp4 buffer made the pass halve the
    # view indices: byte offset 2 silently became 1, and the even store index
    # 2 became 1. Retyped views emit direct bracket accesses on both sides.
    @T.prim_func
    def kernel(A: T.Tensor((64,), "int8"), Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            B = T.alloc_shared((128,), "float4_e2m1fn")
            T.evaluate(T.call_extern("int32", "keep", T.access_ptr(B, "r")))
            V = T.view(A, shape=(128,), dtype="float4_e2m1fn")
            W = T.view(Out, shape=(128,), dtype="float4_e2m1fn")
            W[2] = V[2]

    src = _lower(kernel)
    # The writable view's store goes through the byte-wide dcache bypass, so
    # only the read-side load stays a bracket access.
    assert _load_indices(src) == [2]
    assert _store_offsets(src) == [2]


def test_odd_view_indices_beside_genuine_fp4_do_not_crash():
    # With the bug, the halved odd indices tripped the pass's even-index
    # check on both the load and the store.
    @T.prim_func
    def kernel(A: T.Tensor((64,), "int8"), Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            B = T.alloc_shared((128,), "float4_e2m1fn")
            T.evaluate(T.call_extern("int32", "keep", T.access_ptr(B, "r")))
            V = T.view(A, shape=(128,), dtype="float4_e2m1fn")
            W = T.view(Out, shape=(128,), dtype="float4_e2m1fn")
            W[1] = V[1]

    src = _lower(kernel)
    assert _load_indices(src) == [1]
    assert _store_offsets(src) == [1]


def test_genuine_fp4_storage_is_still_halved():
    @T.prim_func
    def kernel(A: T.Tensor((64,), "int8"), Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            B = T.alloc_shared((128,), "float4_e2m1fn")
            VB = T.view(B, shape=(128,), dtype="float4_e2m1fn")
            W = T.view(Out, shape=(128,), dtype="float4_e2m1fn")
            T.evaluate(T.call_extern("int32", "keep", T.access_ptr(B, "r")))
            W[2] = VB[4]

    src = _lower(kernel)
    # The byte-backed view keeps byte addressing (bypass store at byte 2);
    # the genuine fp4 view is rewritten to packed-pair units, halving its
    # index 4 to 2 on the load. That load is a bare pointer access on the
    # bypass call's right-hand side.
    assert _load_indices(src) == []
    assert _store_offsets(src) == [2]
    assert re.search(r"\), \w+\[2\]\)", src)


def test_view_over_int8_keeps_byte_base_in_merged_ub():
    @T.prim_func
    def kernel(A: T.Tensor((64,), "int8"), Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            B0 = T.alloc_shared((64,), "int8")
            B1 = T.alloc_shared((64,), "int8")
            T.evaluate(T.call_extern("int32", "keep", T.access_ptr(B0, "r")))
            V = T.view(B1, shape=(128,), dtype="float4_e2m1fn")
            W = T.view(Out, shape=(128,), dtype="float4_e2m1fn")
            W[0] = V[0]

    src = _lower(kernel)
    # The merged UB arena aligns allocations: after the 64-byte B0, B1 starts
    # at byte 128. The retyped fp4x2 view counts in bytes, so the load must
    # address byte 128 — the pre-fix kernel scaled that byte base by 8/4 into
    # fp4-element units instead (256 with this alignment).
    assert _load_indices(src) == [128]
    assert _store_offsets(src) == [0]


def test_writable_fp4_access_keeps_bypass_under_pto_codegen():
    # The packed fp4 pair is one byte; the PTO codegen's dcache-bypass
    # contract must accept it (pto.f4e2m1x2 payload) rather than trip the
    # scalar-only checks when the retyped accesses reach target=pto.
    from tvm.target import Target

    @T.prim_func
    def kernel(A: T.Tensor((64,), "int8"), Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            V = T.view(A, shape=(128,), dtype="float4_e2m1fn")
            W = T.view(Out, shape=(128,), dtype="float4_e2m1fn")
            W[2] = V[2] + W[1]

    src = tilelang.lower(kernel, target=Target({"kind": "ascend", "keys": ["pto", "ascend"]})).kernel_source
    bypass_lines = [ln.strip() for ln in src.splitlines() if "gm_bypass_dcache" in ln]
    assert any("read_gm_bypass_dcache" in ln for ln in bypass_lines), src
    assert any("write_gm_bypass_dcache" in ln for ln in bypass_lines), src
    assert all("pto.f4e2m1x2" in ln for ln in bypass_lines), bypass_lines
