"""LLVM CPU atomic lowering and execution tests."""

import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.testing.ir import assert_call_count, collect_nodes


def _compile_llvm(func, out_idx):
    with tvm.target.Target("llvm"):
        return tilelang.compile(func, out_idx=out_idx, target="llvm", execution_backend="tvm_ffi")


def _host_supports_atomicrmw():
    arch = tvm.target.codegen.llvm_get_system_triple().split("-", 1)[0]
    return (
        arch in {"x86", "x86_64", "x86_64h", "amd64", "i386", "i486", "i586", "i686", "arm", "armeb", "thumb", "thumbeb"}
        or arch.startswith(("armv", "thumbv"))
        or arch in {"aarch64", "aarch64_be", "aarch64_32", "arm64", "arm64e", "arm64_32"}
    )


@tilelang.testing.requires_llvm
@pytest.mark.parametrize("dtype", ["int32", "int64", "float32", "float64", "float16", "bfloat16"])
def test_llvm_atomic_add_scalar_return_prev(dtype):
    @T.prim_func
    def main(A: T.Tensor((8,), dtype), B: T.Tensor((3,), dtype), P: T.Tensor((8,), dtype)):
        with T.Kernel(1):
            T.atomic_add(B[1], 2, memory_order="relaxed")
            for i in T.serial(8):
                P[i] = T.atomic_add(B[1], A[i], return_prev=True)

    kernel = _compile_llvm(main, out_idx=[2])
    source = kernel.get_host_source()
    if dtype in ("float16", "bfloat16"):
        assert "atomicrmw" not in source
    elif _host_supports_atomicrmw():
        opcode = "fadd" if dtype.startswith("float") else "add"
        assert re.search(rf"atomicrmw {opcode} .* monotonic", source)

    tdtype = getattr(torch, dtype)
    values = torch.arange(8).to(tdtype)
    dst = torch.tensor([9, 1, 9], dtype=tdtype)
    prev = kernel(values, dst)
    torch.testing.assert_close(prev, (3 + values.cumsum(0) - values).to(tdtype))
    torch.testing.assert_close(dst, torch.tensor([9, 31, 9], dtype=tdtype))


@tilelang.testing.requires_llvm
@pytest.mark.parametrize("dtype,order", [("int32", None), ("float64", "relaxed"), ("int32", "seq_cst")])
def test_llvm_atomic_add_region_slice(dtype, order):
    @T.prim_func
    def main(Src: T.Tensor((4, 5), "int32"), Dst: T.Tensor((4, 6), dtype)):
        with T.Kernel(1):
            T.atomic_add(Dst[1:3, 2:5], Src[2:4, 1:4], memory_order=order)

    kernel = _compile_llvm(main, out_idx=[])
    source = kernel.get_host_source()
    if order == "seq_cst":
        assert "atomicrmw" not in source
    elif _host_supports_atomicrmw():
        opcode = "fadd" if dtype == "float64" else "add"
        assert re.search(rf"atomicrmw {opcode} .* monotonic", source)
    src = torch.arange(20, dtype=torch.int32).reshape(4, 5)
    dst = torch.ones((4, 6), dtype=getattr(torch, dtype))
    expected = dst.clone()
    expected[1:3, 2:5] += src[2:4, 1:4]
    kernel(src, dst)
    torch.testing.assert_close(dst, expected)


@tilelang.testing.requires_llvm
def test_llvm_atomic_add_riscv64_serial_fallback():
    @T.prim_func
    def main(Src: T.Tensor((4,), "int32"), Dst: T.Tensor((4,), "int32")):
        T.atomic_add(Dst[0], 1)
        T.atomic_add(Dst[:], Src[:])

    mod = tvm.IRModule({"main": main})
    with tvm.target.Target({"kind": "llvm", "mtriple": "riscv64-linux-gnu"}) as target:
        mod = tvm.tirx.transform.BindTarget(target)(mod)
        mod = tilelang.transform.LowerTileOp()(mod)
        mod = tilelang.cpu.transform.LowerCPUAtomics()(mod)

    assert_call_count(mod["main"], op="tirx.atomic_add", count=0)
    stores = collect_nodes(mod["main"], tvm.tirx.BufferStore)
    assert len(stores) == 2
    for store in stores:
        assert isinstance(store.value, tvm.tirx.Add)
        assert any(load.buffer.same_as(store.buffer) for load in collect_nodes(store.value, tvm.tirx.BufferLoad))


@tilelang.testing.requires_llvm
def test_llvm_atomic_add_out_of_bounds_addend():
    @T.prim_func
    def main(Src: T.Tensor((1,), "int32"), Dst: T.Tensor((1,), "int32"), i: T.int32):
        with T.Kernel(1):
            T.atomic_add(Dst[0], Src[i] + 1)

    kernel = _compile_llvm(main, out_idx=[])
    storage = torch.tensor([3, 7], dtype=torch.int32)
    dst = torch.zeros(1, dtype=torch.int32)
    kernel(storage[:1], dst, 1)
    assert dst.item() == 1


@tilelang.testing.requires_llvm
@pytest.mark.parametrize("atomic", [T.atomic_add, T.atomic_max])
def test_llvm_atomic_evaluates_index_once(atomic):
    @T.prim_func
    def main(Counter: T.Tensor((1,), "int32"), Dst: T.Tensor((4,), "int32")):
        with T.Kernel(1):
            atomic(Dst[T.atomic_add(Counter[0], 1, memory_order="relaxed", return_prev=True)], 5)

    kernel = _compile_llvm(main, out_idx=[])
    counter = torch.zeros(1, dtype=torch.int32)
    dst = torch.zeros(4, dtype=torch.int32)
    kernel(counter, dst)
    assert counter.item() == 1
    torch.testing.assert_close(dst, torch.tensor([5, 0, 0, 0], dtype=torch.int32))


@tilelang.testing.requires_llvm
def test_llvm_atomic_add_non_relaxed_return_prev():
    @T.prim_func
    def main(Dst: T.Tensor((1,), "int32"), Prev: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            Prev[0] = T.atomic_add(Dst[0], 5, memory_order="acquire", return_prev=True)

    kernel = _compile_llvm(main, out_idx=[1])
    assert "atomicrmw" not in kernel.get_host_source()
    dst = torch.tensor([3], dtype=torch.int32)
    torch.testing.assert_close(kernel(dst), torch.tensor([3], dtype=torch.int32))
    torch.testing.assert_close(dst, torch.tensor([8], dtype=torch.int32))


@tilelang.testing.requires_llvm
def test_llvm_serial_atomic_reads_dst_after_nested_update():
    @T.prim_func
    def main(Dst: T.Tensor((1,), "int32"), Prev: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            Prev[0] = T.atomic_add(Dst[0], T.atomic_add(Dst[0], 5, return_prev=True), memory_order="acquire", return_prev=True)
            T.atomic_add(Dst[0], T.atomic_add(Dst[0], 1, return_prev=True), memory_order="acquire")

    kernel = _compile_llvm(main, out_idx=[1])
    dst = torch.tensor([3], dtype=torch.int32)
    torch.testing.assert_close(kernel(dst), torch.tensor([8], dtype=torch.int32))
    torch.testing.assert_close(dst, torch.tensor([23], dtype=torch.int32))


@tilelang.testing.requires_llvm
def test_llvm_atomic_evaluates_index_before_fallback_addend():
    @T.prim_func
    def main(C: T.Tensor((1,), "int32"), Dst: T.Tensor((2,), "int32"), Prev: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            Prev[0] = T.atomic_add(
                Dst[T.atomic_add(C[0], 1, memory_order="relaxed", return_prev=True)],
                T.atomic_add(C[0], 1, memory_order="seq_cst", return_prev=True),
                memory_order="relaxed",
                return_prev=True,
            )

    kernel = _compile_llvm(main, out_idx=[2])
    counter = torch.zeros(1, dtype=torch.int32)
    dst = torch.tensor([3, 7], dtype=torch.int32)
    prev = kernel(counter, dst)
    assert counter.item() == 2
    torch.testing.assert_close(dst, torch.tensor([4, 7], dtype=torch.int32))
    assert prev.item() == 3


@tilelang.testing.requires_llvm
def test_llvm_immediate_atomic_evaluates_index_before_fallback_addend():
    @T.prim_func
    def main(C: T.Tensor((1,), "int32"), Dst: T.Tensor((2,), "int32")):
        T.atomic_add(Dst[T.atomic_add(C[0], 1, return_prev=True)], T.atomic_add(C[0], 1, memory_order="seq_cst", return_prev=True))

    with tvm.target.Target({"kind": "llvm", "mtriple": "x86_64-linux-gnu"}) as target:
        mod = tvm.tirx.transform.BindTarget(target)(tvm.IRModule({"main": main}))
        mod = tilelang.cpu.transform.LowerCPUAtomics(defer_llvm_add=False)(mod)

    index, old, update, add = mod["main"].body.seq
    assert_call_count(index.value, op="tirx.atomic_add", count=1)
    assert old.value.buffer.same_as(update.buffer)
    assert add.value.args[0].args[0].indices[0].same_as(index.var)
    assert add.value.args[1].same_as(old.var)


@tilelang.testing.requires_llvm
def test_llvm_atomic_add_vectorized():
    @T.prim_func
    def main(Dst: T.Tensor((8,), "int32")):
        with T.Kernel(1):
            for i in T.vectorized(8):
                T.atomic_add(Dst[i], 1)
                T.atomic_add(Dst[0], 1)

    kernel = _compile_llvm(main, out_idx=[])
    if _host_supports_atomicrmw():
        assert re.search(r"atomicrmw add .* monotonic", kernel.get_host_source())
    dst = torch.zeros(8, dtype=torch.int32)
    kernel(dst)
    torch.testing.assert_close(dst, torch.tensor([9] + [1] * 7, dtype=torch.int32))


@tilelang.testing.requires_llvm
def test_llvm_atomic_add_vectorize_and_readonly_passes():
    @T.prim_func
    def main(Src: T.Tensor((8,), "int32"), Dst: T.Tensor((8,), "int32")):
        for i in T.vectorized(1, 8, annotations={"pragma_unroll_explicit": 0}):
            T.atomic_add(Dst[i], Src[i])

    mod = tvm.IRModule({"main": main})
    with tvm.target.Target({"kind": "llvm", "mtriple": "x86_64-linux-gnu"}) as target:
        mod = tvm.tirx.transform.BindTarget(target)(mod)
        mod = tilelang.cpu.transform.LowerCPUAtomics()(mod)
        mod = tilelang.transform.VectorizeLoop()(mod)
        mod = tilelang.transform.AnnotateReadOnlyParams()(mod)
    func = mod["main"]
    loop = func.body
    assert loop.kind == tvm.tirx.ForKind.SERIAL
    assert int(loop.min) == 1 and int(loop.extent) == 7
    assert int(loop.annotations["pragma_unroll_explicit"]) == 0
    assert list(func.attrs["tl.readonly_param_indices"]) == [0]


@tilelang.testing.requires_llvm
def test_llvm_atomic_add_bounds():
    @T.prim_func
    def main(Dst: T.Tensor((4,), "int32"), Prev: T.Tensor((5,), "int32")):
        with T.Kernel(1):
            for i in T.serial(5):
                T.atomic_add(Dst[i], 1)
                Prev[i] = T.atomic_add(Dst[i], 2, return_prev=True)

    kernel = _compile_llvm(main, out_idx=[1])
    storage = torch.full((5,), 7, dtype=torch.int32)
    prev = kernel(storage[:4])
    torch.testing.assert_close(prev, torch.tensor([8] * 4 + [0], dtype=torch.int32))
    torch.testing.assert_close(storage, torch.tensor([10] * 4 + [7], dtype=torch.int32))


@tilelang.testing.requires_llvm
@pytest.mark.parametrize("op", ["max", "min"])
def test_llvm_atomic_max_min_region(op):
    emit = T.atomic_max if op == "max" else T.atomic_min
    M, N = 4, 8
    dtype = "float32"

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), Init: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype)):
        with T.Kernel(1):
            for i, j in T.grid(M, N):
                B[i, j] = Init[i, j]
            emit(B, A)

    kernel = _compile_llvm(main, out_idx=[2])
    gen = torch.Generator(device="cpu").manual_seed(7)
    A = torch.randn((M, N), dtype=torch.float32, generator=gen)
    Init = torch.randn((M, N), dtype=torch.float32, generator=gen)
    out = kernel(A, Init)
    assert "atomicrmw" not in kernel.get_host_source()
    combine = torch.maximum if op == "max" else torch.minimum
    torch.testing.assert_close(out, combine(Init, A), rtol=1e-4, atol=1e-4)


@tilelang.testing.requires_llvm
def test_llvm_atomic_addx4():
    dtype = "float32"

    @T.prim_func
    def main(Val: T.Tensor((4,), dtype), Init: T.Tensor((4,), dtype), Dst: T.Tensor((4,), dtype)):
        with T.Kernel(1):
            for i in T.serial(4):
                Dst[i] = Init[i]
            T.atomic_addx4(Dst[0:4], Val[0:4])

    kernel = _compile_llvm(main, out_idx=[2])
    gen = torch.Generator(device="cpu").manual_seed(7)
    Val = torch.randn((4,), dtype=torch.float32, generator=gen)
    Init = torch.randn((4,), dtype=torch.float32, generator=gen)
    out = kernel(Val, Init)
    torch.testing.assert_close(out, Init + Val, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    tilelang.testing.main()
