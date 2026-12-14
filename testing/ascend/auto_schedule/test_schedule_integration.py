"""Small integration checks for scheduling, physical layouts and kernel splitting.

Pass-local contracts are tested in the neighboring files with explicit IR.
Only these tests deliberately exercise multiple compiler stages.
"""

import pytest
import tvm_ffi
import tvm_tirx as tvm
import tilelang
import tilelang.testing
import tilelang.ascend.language as T
from tvm_tirx import ir
from testing.ascend._ir import nodes, calls, allocated_buffer, schedule, statements


def _allocs(node):
    return [
        b.var
        for b in nodes(node, ir.Bind)
        if isinstance(b.value, ir.Call)
        and isinstance(b.value.op, ir.Op)
        and b.value.op.name == "tirx.alloc_tensor"
    ]

TILE = 16
STEPS = 4


@tilelang.testing.requires_ascend
def test_dense_view_gather_finishes_before_dma_overwrite():
    import torch

    @T.prim_func
    def main(A: T.Tensor((2, 256), "float32"), B: T.Tensor((256,), "float32"), Out: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            work = T.alloc_shared((2, 256), "float32")
            view = T.view(work, shape=(2, 256), strides=(256, 1))
            out = T.alloc_shared((64,), "float32")
            with T.Stage(0):
                T.copy(A, view)
                with T.SimdVF():
                    index = T.simd.alloc_var("uint32")
                    index = T.simd.vdup(T.uint32(0), "uint32")
                    # Delay the indirect read so an unordered DMA can overtake
                    # it. Index 256 reaches row 1 despite the row-0 base pointer.
                    for _ in T.serial(256):
                        index = T.simd.vadds(index, T.uint32(1))
                    T.simd.vsts(out[0], T.simd.vgather2(view[0, 0], index))
                T.copy(B, view[1, :])
                T.copy(out, Out)

    compiled = tilelang.compile(main, target="ascend", out_idx=-1)
    a = torch.full((2, 256), 100.0, device="npu")
    b = torch.full((256,), 200.0, device="npu")
    expected = torch.full((64,), 100.0)
    for _ in range(10):
        torch.testing.assert_close(compiled(a, b).cpu(), expected, rtol=0, atol=0)


def _make_padding_live_in_program(first_setter_stage, last_setter_stage, steps=4):
    @T.prim_func
    def main(A: T.Tensor((steps, 30), "float32"), O: T.Tensor((steps, 32), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((32,), "float32")
            T.ascend_set_copy_pad_value(-1.0, dtype="float32")
            for i in T.Pipelined(steps, num_stages=2, annotations={"enable_offset": True}):
                with T.Stage(0):
                    T.copy(A[i, :], ub[:30], data_select=True)
                    T.copy(ub, O[i, :])
                with T.Stage(first_setter_stage):
                    T.ascend_set_copy_pad_value(1.0, dtype="float32")
                with T.Stage(last_setter_stage):
                    T.ascend_set_copy_pad_value(2.0, dtype="float32")

    return main


def test_padding_live_in_rejects_overwrite_during_pipeline_startup():
    with pytest.raises(RuntimeError, match="Manual schedule constraints are infeasible"):
        tilelang.lower(_make_padding_live_in_program(0, 1), target="ascend")


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("setter_stage", [0, 1], ids=["same-stage", "delayed-setters"])
@pytest.mark.parametrize("steps", [1, 4], ids=["single-iteration", "steady-state"])
def test_padding_live_in_survives_pipeline_startup(setter_stage, steps):
    import torch

    program = _make_padding_live_in_program(setter_stage, setter_stage, steps)
    a = torch.arange(steps * 30, dtype=torch.float32).reshape(steps, 30)
    result = tilelang.compile(program, target="ascend", out_idx=-1)(a.npu())
    expected = torch.full((steps, 32), 2.0)
    expected[0, 30:] = -1.0
    expected[:, :30] = a
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def _make_shared_l0_ring_program(k_tiles):
    k_extent = k_tiles * TILE

    @T.prim_func
    def main(
        A: T.Tensor((2 * TILE, k_extent), "bfloat16"),
        B: T.Tensor((TILE, k_extent), "bfloat16"),
        C: T.Tensor((2, TILE, TILE), "float32"),
    ):
        with T.Kernel(1):
            l1a = T.alloc_l1((2 * TILE, k_extent), "bfloat16")
            l1b = T.alloc_l1((TILE, k_extent), "bfloat16")
            l0a = T.alloc_l0a((TILE, TILE), "bfloat16")
            l0b = T.alloc_l0b((TILE, TILE), "bfloat16")
            l0c = T.alloc_l0c((TILE, TILE), "float32")
            T.annotate_buffer_versions({l0a: 2, l0b: 2})
            T.copy(A, l1a)
            T.copy(B, l1b)
            # Two sibling reductions share the same physical operand buffers.
            for owner in T.Unroll(2, explicit=True):
                for k in T.Pipelined(k_tiles, num_stages=2):
                    T.copy(l1a[owner * TILE : (owner + 1) * TILE, k * TILE : (k + 1) * TILE], l0a)
                    T.copy(l1b[:, k * TILE : (k + 1) * TILE], l0b)
                    T.gemm(l0a, l0b, l0c, transpose_B=True, clear_accum=k == 0)
                T.copy(l0c, C[owner, :, :])

    return main


def _make_counter_l1_layout_program():
    tile = 64

    @T.prim_func
    def main(A: T.Tensor((4 * tile, tile), "bfloat16")):
        with T.Kernel(1):
            l1 = T.alloc_l1((tile, tile), "bfloat16")
            l0 = T.alloc_l0a((tile, tile), "bfloat16")
            T.annotate_buffer_versions({l1: (3, "counter")})
            for i in T.Pipelined(
                4,
                num_stages=3,
                annotations={"multi_buffer_eligible": [l1]},
            ):
                T.copy(A[i * tile : (i + 1) * tile, :], l1)
                T.copy(l1, l0)

    return main


def _make_epilogue_program(sids: int):
    @T.prim_func
    def main(
        A: T.Tensor((STEPS, TILE, TILE), "bfloat16"),
        B: T.Tensor((STEPS, TILE, TILE), "bfloat16"),
        C: T.Tensor((STEPS, TILE, TILE), "float32"),
    ):
        with T.MixedKernel(1, sids=sids):
            a_l1 = T.alloc_l1((TILE, TILE), "bfloat16")
            b_l1 = T.alloc_l1((TILE, TILE), "bfloat16")
            accum = T.alloc_l0c((TILE, TILE), "float32")
            output = T.alloc_shared((TILE // sids, TILE), "float32")
            T.annotate_buffer_versions({output: 2})

            for step in T.Pipelined(STEPS, num_stages=2):
                T.copy(A[step, :, :], a_l1)
                T.copy(B[step, :, :], b_l1)
                T.gemm(
                    a_l1,
                    b_l1,
                    accum,
                    transpose_B=True,
                    clear_accum=True,
                    unit_flag_ctrl=3,
                )
                if sids == 1:
                    T.copy(accum, output, unit_flag_ctrl=3)
                    T.copy(output, C[step, :, :])
                else:
                    # Each AIV owns half of the output; launch-count coverage
                    # must not depend on synchronizing overlapping GM stores.
                    T.dual_copy(accum, output, unit_flag_ctrl=3)
                    T.dual_copy(output, C[step, :, :])

    return main


def make_multi_kernel_program():
    @T.prim_func
    def main(
        a: T.Tensor((64,), "float32"),
        b: T.Tensor((64,), "float32"),
        c: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(1):
            T.annotate_unlimit_memory("shared")
            ub0 = T.alloc_shared((64,), "float32")
            T.copy(a, ub0)
            T.copy(ub0, c)

        with T.Kernel(1):
            T.annotate_unlimit_memory("shared.l1")
            ub1 = T.alloc_shared((64,), "float32")
            T.copy(c, ub1)
            T.copy(ub1, b)

    return main


@pytest.mark.parametrize("k_tiles", [1, 2], ids=["single-k-tile", "pipelined-k"])
def test_sibling_l0_rings_survive_layout_lowering(k_tiles):
    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.PrepareMultiBuffer", "tl.MaterializeMultiBuffer", "tl.AscendLowerTileOp"):
                snapshots[info.name] = mod

    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(_make_shared_l0_ring_program(k_tiles), target="ascend")
    prepared = snapshots["tl.PrepareMultiBuffer"]
    a, b = allocated_buffer(prepared, "l0a"), allocated_buffer(prepared, "l0b")
    owners = [loop for loop in nodes(prepared, ir.For) if a in loop.annotations.get("tl.multi_buffer_counter_map", {})]
    assert len(owners) == 2
    counters = [loop.annotations["tl.multi_buffer_counter_map"][a] for loop in owners]
    assert all(clock.same_as(counters[0]) for clock in counters)
    assert all(loop.annotations["tl.multi_buffer_counter_map"][b].same_as(counters[0]) for loop in owners)
    materialized = snapshots["tl.MaterializeMultiBuffer"]
    assert int(allocated_buffer(materialized, "l0a").shape[0]) == 2
    lowered = tilelang.transform.LowerAccessPtr()(snapshots["tl.AscendLowerTileOp"])
    physical_a = allocated_buffer(lowered, "l0a")
    offsets = []
    for call in calls(lowered, "tirx.address_of"):
        load = call.args[0]
        if isinstance(load, ir.TensorLoad) and load.source.same_as(physical_a):
            linear = ir.IntImm("int32", 0)
            stride = ir.IntImm("int32", 1)
            for idx, dim in zip(reversed(list(load.indices)), reversed(list(physical_a.shape))):
                linear = linear + idx * stride
                stride = stride * dim
            offsets.append(linear)
    for call in calls(lowered, "tirx.ptr_byte_offset"):
        if (
            isinstance(call.args[0], ir.Call)
            and isinstance(call.args[0].op, ir.Op)
            and call.args[0].op.name == "tirx.tensor_data_ptr"
            and call.args[0].args[0].same_as(physical_a)
        ):
            offsets.append(call.args[1])
    # Stale logical layout entries must not erase the automatic version axis
    # while decoding flat DMA/MMAD pointers into physical fractal coordinates.
    assert offsets and any(not tvm.sym.Analyzer().can_prove_equal(offset, 0) for offset in offsets)
    assert artifact.kernel_source and artifact.device_mod


def test_counter_slot_is_compatible_with_l1_layout_lowering():
    artifact = tilelang.lower(_make_counter_l1_layout_program(), target="ascend")
    assert artifact.kernel_source and artifact.device_mod


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "prefix,versions,storage_dtype,view_dtype,mode",
    [
        (64, 1, "float32", "float32", "iteration"),
        (0, 2, "float32", "float32", "iteration"),
        (64, 2, "float32", "float32", "iteration"),
        (64, 3, "float32", "bfloat16", "counter"),
        (64, 2, "bfloat16", "float32", "iteration"),
        (1, 2, "float32", "float32", "iteration"),
    ],
    ids=["single-version", "dense", "padded", "narrow-counter", "widen", "unaligned-slot"],
)
def test_padded_storage_versions_preserve_ordinary_view_addresses(prefix, versions, storage_dtype, view_dtype, mode):
    """Layout padding, version expansion and UB alignment must agree in bytes."""
    import torch

    storage_bits, view_bits = tvm_ffi.dtype(storage_dtype).bits, tvm_ffi.dtype(view_dtype).bits
    view_extent = 512 * storage_bits // view_bits
    view_prefix = prefix * storage_bits // view_bits
    output_extent = view_extent - view_prefix

    @T.prim_func
    def main(A: T.Tensor((4, 512), storage_dtype), O: T.Tensor((4, output_extent), view_dtype)):
        with T.Kernel(1):
            owner = T.alloc_shared((512,), storage_dtype)
            view = T.view(owner, shape=(view_extent,), dtype=view_dtype)
            T.annotate_layout({owner: tilelang.layout.Layout((512,), lambda i: i + prefix)})
            T.annotate_buffer_versions({owner: (versions, mode)})
            for step in T.Pipelined(4, num_stages=max(versions, 2)):
                if prefix == 1:
                    # Scalar accesses allow a slot whose physical size is not
                    # 32B-aligned; the later UB alignment pass must preserve it.
                    with T.SimtVF(threads=128):
                        for i in T.Parallel(512):
                            owner[i] = A[step, i]
                    with T.SimtVF(threads=128):
                        for i in T.Parallel(output_extent):
                            O[step, i] = view[i + view_prefix]
                else:
                    T.copy(A[step, :], owner)
                    T.copy(view[view_prefix:view_extent], O[step, :])

    a = torch.arange(1, 4 * 512 + 1, dtype=torch.float32).reshape(4, 512).to(getattr(torch, storage_dtype))
    result = tilelang.compile(main, target="ascend", out_idx=-1)(a.npu())
    expected = a.view(getattr(torch, view_dtype))[:, :output_extent]
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def test_oob_copy_padding_does_not_serialize_mte2():
    @T.prim_func
    def main(A: T.Tensor((31, 32), "bfloat16"), B: T.Tensor((16, 32), "bfloat16"), C: T.Tensor((31, 16), "float32")):
        with T.Kernel(1):
            a = T.alloc_l1((16, 32), "bfloat16")
            b = T.alloc_l1((16, 32), "bfloat16")
            a0 = T.alloc_l0a((16, 32), "bfloat16")
            b0 = T.alloc_l0b((16, 32), "bfloat16")
            acc = T.alloc_l0c((16, 16), "float32")
            # Opaque offsets make copy/padding footprints conservatively overlap.
            row_idx = T.alloc_var("int32", init=0)
            T.copy(B, b)
            for i in T.Pipelined(2, num_stages=2):
                T.copy(A[row_idx : row_idx + 16, :], a)
                T.copy(a, a0)
                T.copy(b, b0)
                T.gemm(a0, b0, acc, transpose_B=True, clear_accum=True)
                T.copy(acc, C[i * 16 : (i + 1) * 16, :])
                row_idx += 16

    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.InsertSync":
                snapshots[info.name] = mod

    with tvm.transform.PassContext(instruments=[Capture()]):
        tilelang.lower(main, target="ascend", enable_device_compile=False)
    after = snapshots["tl.InsertSync"]
    assert calls(after, "tl.tileop.fill"), "The last tile must still be zero padded"
    assert not [call for call in calls(after, "tl.ascend_pipe_barrier") if call.args[0].value == "PIPE_MTE2"]
    # Grouping the MTE2 writes must preserve the handoff to the L1 consumer.
    for operation in ("set", "wait"):
        assert [call for call in calls(after, "tl.ascend_" + operation + "_flag") if call.args[0].value == "MTE2_MTE1"]


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float4_e2m1fn"], ids=["fp8", "fp4"])
@pytest.mark.parametrize("transpose", [False, True], ids=["k-contiguous", "mn-contiguous"])
@pytest.mark.parametrize("explicit_task", [False, True], ids=["implicit-task", "explicit-task"])
def test_per_core_mx_copy_padding_survives_lowering(dtype, transpose, explicit_task):
    mn, k_alloc = 64, 128
    shape = (k_alloc, mn) if transpose else (mn, k_alloc)

    @T.prim_func
    def main(
        A: T.Tensor((mn, k_alloc), dtype),
        B: T.Tensor((mn, k_alloc), dtype),
        SA: T.Tensor((2, mn), "uint16"),
        SB: T.Tensor((2, mn), "uint16"),
        C: T.Tensor((mn, mn), "float32"),
        actual_k: T.int32,
    ):
        with T.Kernel(1):
            a = T.alloc_l1(shape, dtype)
            b = T.alloc_l1(shape, dtype)
            sa = T.alloc_l1((mn, 2), "uint16")
            sb = T.alloc_l1((mn, 2), "uint16")
            a0 = T.alloc_l0a(shape, dtype)
            b0 = T.alloc_l0b(shape, dtype)
            sa0 = T.alloc_l0a_sf(a0, sf_shape=(mn, 2))
            sb0 = T.alloc_l0b_sf(b0, sf_shape=(mn, 2))
            acc = T.alloc_l0c((mn, mn), "float32")
            k = T.min(T.max(actual_k, 65), k_alloc)
            # OOB insertion, rather than the DSL, creates the conditional fill.
            with T.PerCoreTask():
                if explicit_task:
                    with T.Task():
                        if transpose:
                            T.copy(A[:, :k], a[:k, :], transpose=True)
                        else:
                            T.copy(A[:, :k], a[:, :k])
                else:
                    if transpose:
                        T.copy(A[:, :k], a[:k, :], transpose=True)
                    else:
                        T.copy(A[:, :k], a[:, :k])
            if transpose:
                T.copy(B[:, :k], b[:k, :], transpose=True)
            else:
                T.copy(B[:, :k], b[:, :k])
            T.copy(SA, sa, transpose=True)
            T.copy(SB, sb, transpose=True)
            T.copy(a, a0)
            T.copy(b, b0)
            T.copy(sa, sa0)
            T.copy(sb, sb0)
            T.gemm_blockscaled(a0, b0, acc, sa0, sb0, transpose_A=transpose, transpose_B=not transpose, clear_accum=True)
            T.copy(acc, C)

    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.AscendInsertOOBPadding", "tl.MaterializeScheduleUnits", "tl.InsertSync"):
                snapshots[info.name] = mod

    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(main, target="ascend", enable_device_compile=False)
    assert artifact.kernel_source and artifact.device_mod
    needs_fill = transpose or dtype == "float8_e4m3fn"
    for name in ("tl.AscendInsertOOBPadding", "tl.MaterializeScheduleUnits"):
        (group,) = [node for node in nodes(snapshots[name], ir.RegionStmt) if "tl.ascend_per_core_task" in node.attrs]
        assert len(calls(group, "tl.tileop.ascend_copy")) == 1
        assert len(calls(group, "tl.tileop.fill")) == int(needs_fill)
        if needs_fill:
            (task,) = [node for node in nodes(group, ir.RegionStmt) if "tl.ascend_task" in node.attrs]
            assert calls(task.body.seq[0], "tl.tileop.ascend_copy")
            (guard,) = nodes(task, ir.If)
            assert len(calls(guard, "tl.tileop.fill")) == 1

    scheduled = snapshots["tl.InsertSync"]
    assert not [call for call in calls(scheduled, "tl.ascend_pipe_barrier") if call.args[0].value == "PIPE_MTE2"]
    # InsertSync may coalesce the A/B handoff. Completion must follow the
    # PerCoreTask copy and padding, rather than sit inside a padding guard.
    operations = [(stmt.value, parents) for stmt, parents in statements(scheduled) if isinstance(stmt, ir.Evaluate)]
    notify_idx = next(
        idx
        for idx, (call, _) in enumerate(operations)
        if isinstance(call, ir.Call)
        and isinstance(call.op, ir.Op)
        and call.op.name == "tl.ascend_set_flag"
        and call.args[0].value == "MTE2_MTE1"
    )
    notify, parents = operations[notify_idx]
    assert not any(isinstance(parent, ir.If) for parent in parents)
    before_notify = [call for call, _ in operations[:notify_idx] if isinstance(call, ir.Call) and isinstance(call.op, ir.Op)]
    assert sum(call.op.name == "tl.tileop.ascend_copy" for call in before_notify) >= 1
    assert sum(call.op.name == "tl.tileop.fill" for call in before_notify) >= int(needs_fill)
    assert any(
        isinstance(call, ir.Call)
        and isinstance(call.op, ir.Op)
        and call.op.name == "tl.ascend_wait_flag"
        and call.args[0].value == "MTE2_MTE1"
        and tvm_ffi.structural_equal(call.args[1], notify.args[1])
        for call, _ in operations[notify_idx + 1 :]
    )


def _make_subcore_gemm(pattern, steps, unit_flag=0):
    @T.prim_func
    def main(
        A: T.Tensor((steps, 32, 32), "bfloat16"),
        B: T.Tensor((32, 32), "bfloat16"),
        C: T.Tensor((steps, 32, 32), "float32"),
    ):
        with T.MixedKernel(1) as (_, sid):
            a_l1 = T.alloc_l1((32, 32), "bfloat16")
            b_l1 = T.alloc_l1((32, 32), "bfloat16")
            accum = T.alloc_l0c((32, 32), "float32")
            dq = T.alloc_shared((32, 32), "bfloat16")
            half = T.alloc_shared((16, 32), "bfloat16")
            epi = T.alloc_shared((32, 32), "float32")
            T.annotate_buffer_versions({epi: (2, "counter")})
            T.copy(B, b_l1)
            for i in T.Pipelined(steps, num_stages=2):
                if pattern == "epilogue":
                    T.copy(A[i, :, :], a_l1)
                elif pattern == "halves":
                    T.copy(A[i, sid * 16 : (sid + 1) * 16, :], half)
                    with T.SimdVF():
                        value = T.simd.vld(half[0, 0])
                        T.simd.vsts(half[0, 0], value)
                    T.copy(half, a_l1[sid * 16 : (sid + 1) * 16, :])
                elif pattern == "fixed":
                    if sid == 0:
                        T.copy(A[i, :, :], dq)
                        with T.SimdVF():
                            value = T.simd.vld(dq[0, 0])
                            T.simd.vsts(dq[0, 0], value)
                        T.copy(dq, a_l1)
                else:
                    if sid == i % 2:
                        T.copy(A[i, :, :], dq)
                        with T.SimdVF():
                            value = T.simd.vld(dq[0, 0])
                            T.simd.vsts(dq[0, 0], value)
                        T.copy(dq, a_l1)
                T.gemm(a_l1, b_l1, accum, transpose_B=True, clear_accum=True, unit_flag_ctrl=unit_flag)
                if pattern == "fixed":
                    if sid == 1:
                        T.copy(accum, epi, unit_flag_ctrl=unit_flag)
                        with T.SimdVF():
                            value = T.simd.vld(epi[0, 0])
                            T.simd.vsts(epi[0, 0], value)
                        T.copy(epi, C[i, :, :])
                else:
                    if sid == (i + 1) % 2:
                        T.copy(accum, epi, unit_flag_ctrl=unit_flag)
                        with T.SimdVF():
                            value = T.simd.vld(epi[0, 0])
                            T.simd.vsts(epi[0, 0], value)
                        T.copy(epi, C[i, :, :])

    return main


@pytest.mark.parametrize("pattern", ["epilogue", "fixed", "halves", "switch"])
def test_subcore_roles_survive_complete_lowering(pattern):
    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.ResolveCore", "tl.MaterializeMultiBuffer"):
                snapshots[info.name] = mod

    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(_make_subcore_gemm(pattern, 5), target="ascend")
    assert artifact.kernel_source and artifact.device_mod
    resolved = snapshots["tl.ResolveCore"]
    copies = [
        task for task in nodes(resolved, ir.RegionStmt) if "tl.ascend_task" in task.attrs and calls(task.body, "tl.tileop.ascend_copy")
    ]
    assert {1, 2, 4} <= {int(task.attrs["tl.ascend_task"]["core_mask"]) for task in copies}
    materialized = snapshots["tl.MaterializeMultiBuffer"]
    func = materialized["main"]
    output = func.params[2]
    buffers = [
        call.args[0].args[0].source for call in calls(materialized, "tl.tileop.ascend_copy") if call.args[1].args[0].source.same_as(output)
    ]
    assert len(buffers) == (1 if pattern == "fixed" else 2)
    assert len(set(buffers)) == len(buffers)
    allocations = _allocs(materialized)
    assert all(buffer.ty.scope.name == "shared.dyn" and any(buffer.same_as(allocated) for allocated in allocations) for buffer in buffers)
    assert all(tuple(int(dim) for dim in buffer.shape) == (2, 32, 32) for buffer in buffers)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "pattern, steps, unit_flag",
    [
        ("epilogue", 1, 0),
        ("epilogue", 5, 0),
        ("fixed", 5, 0),
        ("halves", 5, 0),
        ("switch", 5, 0),
        ("epilogue", 5, 3),
        ("fixed", 5, 3),
    ],
)
def test_subcore_gemm_results(pattern, steps, unit_flag):
    import torch

    torch.manual_seed(23)
    a = torch.randn(steps, 32, 32, dtype=torch.bfloat16).npu()
    b = torch.randn(32, 32, dtype=torch.bfloat16).npu()
    output = tilelang.compile(_make_subcore_gemm(pattern, steps, unit_flag), target="ascend", out_idx=-1)(a, b)
    torch.testing.assert_close(output.cpu(), a.cpu().float() @ b.cpu().float().T, rtol=0.01, atol=0.02)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("rows, dual, unit_flag", [(16, True, 3), (32, True, 3), (16, False, 0)])
def test_subcore_fixpipe_synchronization(rows, dual, unit_flag):
    import torch

    outputs = 1 if dual else 2

    @T.prim_func
    def main(A: T.Tensor((rows, 32), "bfloat16"), B: T.Tensor((32, 32), "bfloat16"), C: T.Tensor((outputs, rows, 32), "float32")):
        with T.MixedKernel(1) as (_, sid):
            a = T.alloc_l1((rows, 32), "bfloat16")
            b = T.alloc_l1((32, 32), "bfloat16")
            accum = T.alloc_l0c((rows, 32), "float32")
            ub = T.alloc_shared((rows // 2 if dual else rows, 32), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, accum, transpose_B=True, clear_accum=True, unit_flag_ctrl=unit_flag)
            if dual:
                T.dual_copy(accum, ub, unit_flag_ctrl=unit_flag)
                with T.SimdVF():
                    value = T.simd.vld(ub[0, 0])
                    T.simd.vsts(ub[0, 0], value)
                T.copy(ub, C[0, sid * (rows // 2) : (sid + 1) * (rows // 2), :])
            else:
                T.copy(accum, ub, unit_flag_ctrl=unit_flag)
                T.copy(ub, C[sid, :, :])

    torch.manual_seed(37)
    a = torch.randn(rows, 32, dtype=torch.bfloat16).npu()
    b = torch.randn(32, 32, dtype=torch.bfloat16).npu()
    output = tilelang.compile(main, target="ascend", out_idx=-1)(a, b).cpu()
    expected = a.cpu().float() @ b.cpu().float().T
    torch.testing.assert_close(output, expected.expand(outputs, rows, 32), rtol=0.01, atol=0.02)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("loop_kind", ["pipelined", "while"])
def test_subcore_loops_can_have_different_extents(loop_kind):
    import torch

    @T.prim_func
    def main(A: T.Tensor((2, 3, 64), "float32"), C: T.Tensor((2, 3, 64), "float32")):
        with T.MixedKernel(1) as (_, sid):
            ub = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({ub: (2, "counter")})
            if loop_kind == "while":
                i = T.alloc_var("int32", init=0)
                while i < sid + 2:
                    T.copy(A[sid, i, :], ub)
                    T.copy(ub, C[sid, i, :])
                    i += 1
            else:
                for i in T.Pipelined(sid + 2, num_stages=2):
                    T.copy(A[sid, i, :], ub)
                    T.copy(ub, C[sid, i, :])

    a = torch.randn(2, 3, 64).npu()
    output = torch.full_like(a, -1)
    tilelang.compile(main, target="ascend")(a, output)
    expected = a.cpu()
    expected[0, 2] = -1
    torch.testing.assert_close(output.cpu(), expected)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("break_sid", [0, 1])
def test_subcore_break_preserves_the_other_cube_stream(break_sid):
    import torch

    @T.prim_func
    def main(
        A: T.Tensor((4, 32, 32), "bfloat16"),
        B: T.Tensor((32, 32), "bfloat16"),
        V: T.Tensor((4, 32, 32), "float32"),
        C: T.Tensor((2, 4, 32, 32), "float32"),
    ):
        with T.MixedKernel(1) as (_, sid):
            a = T.alloc_l1((32, 32), "bfloat16")
            b = T.alloc_l1((32, 32), "bfloat16")
            acc = T.alloc_l0c((32, 32), "float32")
            ub = T.alloc_shared((32, 32), "float32")
            T.copy(B, b)
            for i in T.serial(4):
                if sid == break_sid and i == 1:
                    T.loop_break()
                if sid == 0:
                    T.copy(V[i, :, :], ub)
                else:
                    T.copy(A[i, :, :], a)
                    T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
                    T.copy(acc, ub)
                T.copy(ub, C[sid, i, :, :])

    a = torch.ones((4, 32, 32), dtype=torch.bfloat16).npu()
    b = torch.ones((32, 32), dtype=torch.bfloat16).npu()
    v = torch.full((4, 32, 32), 7.0).npu()
    output = torch.full((2, 4, 32, 32), -1.0).npu()
    tilelang.compile(main, target="ascend")(a, b, v, output)
    expected = torch.stack((v.cpu(), torch.full_like(v.cpu(), 32.0)))
    expected[break_sid, 1:] = -1
    torch.testing.assert_close(output.cpu(), expected)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("owner", [0, 1])
@pytest.mark.parametrize("consumer", ["copy", "loop-bound", "loop-break"])
def test_subcore_scalar_loop_exit_reaches_later_cube_consumers(owner, consumer):
    import torch

    @T.prim_func
    def main(A: T.Tensor((4, 32, 32), "bfloat16"), B: T.Tensor((32, 32), "bfloat16"), C: T.Tensor((32, 32), "float32")):
        with T.MixedKernel(1) as (_, sid):
            a = T.alloc_l1((32, 32), "bfloat16")
            b = T.alloc_l1((32, 32), "bfloat16")
            acc = T.alloc_l0c((32, 32), "float32")
            count = T.alloc_var("int32", init=0)
            for i in T.serial(4):
                if sid == owner:
                    if i == 1:
                        T.loop_break()
                    count += 1
            if sid == owner:
                T.copy(B, b)
                for j in T.serial(count if consumer == "loop-bound" else (1 if consumer == "copy" else 4)):
                    if consumer == "loop-break" and j >= count:
                        T.loop_break()
                    T.copy(A[count - 1 if consumer == "copy" else j, :, :], a)
                    T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
                    T.copy(acc, C)

    a = torch.arange(1, 5, dtype=torch.float32)[:, None, None].expand(4, 32, 32).contiguous().to(torch.bfloat16).npu()
    b = torch.ones((32, 32), dtype=torch.bfloat16).npu()
    output = torch.full((32, 32), -1.0).npu()
    tilelang.compile(main, target="ascend")(a, b, output)
    torch.testing.assert_close(output.cpu(), torch.full((32, 32), 32.0))


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("varying_stride", [False, True])
def test_subcore_strided_view_preserves_physical_storage(varying_stride):
    import torch

    @T.prim_func
    def main(
        A: T.Tensor((32, 32), "bfloat16"),
        B: T.Tensor((32, 32), "bfloat16"),
        C: T.Tensor((2, 32, 32), "float32"),
        Storage: T.Tensor((2, 32, 64), "float32"),
    ):
        with T.MixedKernel(1) as (_, sid):
            a = T.alloc_l1((32, 32), "bfloat16")
            b = T.alloc_l1((32, 32), "bfloat16")
            acc = T.alloc_l0c((32, 32), "float32")
            storage = T.alloc_shared((32, 64), "float32")
            view = T.StridedTensor(
                (32, 32), ((sid + 1) * 32 if varying_stride else 64, 1), "float32", data=storage.data, scope="shared.dyn"
            )
            T.fill(storage, -1.0)
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, view)
            T.copy(view, C[sid, :, :])
            T.copy(storage, Storage[sid, :, :])

    a = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32).to(torch.bfloat16).npu()
    b = torch.eye(32, dtype=torch.bfloat16).npu()
    output = torch.empty((2, 32, 32), dtype=torch.float32).npu()
    storage = torch.empty((2, 32, 64), dtype=torch.float32).npu()
    tilelang.compile(main, target="ascend")(a, b, output, storage)
    expected = a.cpu().float()
    expected_storage = torch.full((2, 32, 64), -1.0)
    for sid in range(2):
        row_stride = (sid + 1) * 32 if varying_stride else 64
        expected_storage[sid].as_strided((32, 32), (row_stride, 1)).copy_(expected)
    torch.testing.assert_close(output.cpu(), expected.expand(2, 32, 32), rtol=0, atol=0)
    torch.testing.assert_close(storage.cpu(), expected_storage, rtol=0, atol=0)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("routing", ["constant", "parameter", "local"])
@pytest.mark.parametrize("explicit", [False, True])
def test_per_core_fixpipe_dispatch_preserves_each_subcore_output(routing, explicit):
    import torch

    @T.prim_func
    def main(A: T.Tensor((4, 32, 32), "bfloat16"), B: T.Tensor((32, 32), "bfloat16"), C: T.Tensor((4, 2, 32, 32), "float32")):
        with T.MixedKernel(4) as (bx, sid):
            a = T.alloc_l1((32, 32), "bfloat16")
            b = T.alloc_l1((32, 32), "bfloat16")
            acc = T.alloc_l0c((32, 32), "float32")
            ub = T.alloc_shared((32, 32), "float32")
            T.fill(ub, 0.0)
            T.copy(A[bx, :, :], a)
            T.copy(B, b)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            with T.PerCoreTask():
                if bx % 2 == 0:
                    if explicit:
                        with T.Task():
                            route = bx // 2 % 2
                            T.copy(acc, ub, sub_blockid=0 if routing == "constant" else (route if routing == "local" else bx // 2 % 2))
                    else:
                        route = bx // 2 % 2
                        T.copy(acc, ub, sub_blockid=0 if routing == "constant" else (route if routing == "local" else bx // 2 % 2))
                elif explicit:
                    with T.Task():
                        route = (bx // 2 + 1) % 2
                        T.copy(acc, ub, sub_blockid=1 if routing == "constant" else (route if routing == "local" else (bx // 2 + 1) % 2))
                else:
                    route = (bx // 2 + 1) % 2
                    T.copy(acc, ub, sub_blockid=1 if routing == "constant" else (route if routing == "local" else (bx // 2 + 1) % 2))
            T.copy(ub, C[bx, sid, :, :])

    a = torch.arange(1, 5, dtype=torch.float32)[:, None, None].expand(4, 32, 32).contiguous().to(torch.bfloat16).npu()
    b = torch.ones((32, 32), dtype=torch.bfloat16).npu()
    output = torch.full((4, 2, 32, 32), -1.0).npu()
    tilelang.compile(main, target="ascend")(a, b, output)
    expected = torch.zeros_like(output.cpu())
    for block in range(4):
        sid = block % 2 if routing == "constant" else (block // 2 + block % 2) % 2
        expected[block, sid] = 32.0 * (block + 1)
    torch.testing.assert_close(output.cpu(), expected)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("direction", ["load", "store"])
def test_per_core_vector_dispatch_preserves_each_subcore_output(direction):
    import torch

    @T.prim_func
    def main(A: T.Tensor((2, 2, 64), "float32"), C: T.Tensor((2, 2, 64), "float32")):
        with T.MixedKernel(2) as (bx, sid):
            ub = T.alloc_shared((64,), "float32")
            if direction == "load":
                with T.PerCoreTask():
                    if bx == 0:
                        with T.Task():
                            T.copy(A[0, sid, :], ub)
                    else:
                        with T.Task():
                            T.copy(A[1, sid, :], ub)
            else:
                T.copy(A[bx, sid, :], ub)
            if direction == "store":
                with T.PerCoreTask():
                    if bx == 0:
                        with T.Task():
                            T.copy(ub, C[0, sid, :])
                    else:
                        with T.Task():
                            T.copy(ub, C[1, sid, :])
                # Different participation forces subcore projection even
                # though the candidate selection itself is subcore-uniform.
                if sid == 0:
                    T.fill(ub, 0.0)
            else:
                if sid == 0:
                    T.copy(ub, C[bx, 0, :])
                else:
                    T.copy(ub, C[bx, 1, :])

    data = torch.arange(256, dtype=torch.float32).reshape(2, 2, 64).npu()
    output = torch.full_like(data, -1.0)
    tilelang.compile(main, target="ascend")(data, output)
    torch.testing.assert_close(output.cpu(), data.cpu(), rtol=0, atol=0)


def test_subcore_mutable_scalar_is_replicated_with_its_guard():
    from testing.ascend._ir import schedule

    @T.prim_func
    def main(C: T.Tensor((5, 16, 16), "float32")):
        with T.MixedKernel(1) as (_, sid):
            accum = T.alloc_l0c((16, 16), "float32")
            ub = T.alloc_shared((16, 16), "float32")
            progress = T.alloc_var("int32", init=0)
            for i in T.serial(5):
                if sid == i % 2 and progress < sid + 2:
                    T.copy(accum, ub)
                    T.copy(ub, C[i, :, :])
                    progress += 1

    # L0C copies attach frontend layout hints; scheduling consumes the
    # normalized Buffer-keyed map produced by layout inference.
    resolved = schedule(main, through="ResolveCore", auto_schedule=False, infer_layouts=True)
    progress = [buffer for buffer in _allocs(resolved) if buffer.name.startswith("progress")]
    assert len(progress) == 2 and not progress[0].same_as(progress[1])
    masks = {
        int(task.attrs["tl.ascend_task"]["core_mask"])
        for task in nodes(resolved, ir.RegionStmt)
        if "tl.ascend_task" in task.attrs
        and any(store.dest.same_as(buffer) for store in nodes(task.body, ir.TensorStore) for buffer in progress)
    }
    # C's shared storage epoch is the union of the two guards. Both scalar
    # states can be recomputed on all three cores, independently of UB data.
    assert masks == {7}


@pytest.mark.parametrize("sids", [1, 2])
def test_mixed_kernel_uses_requested_vector_count(sids):
    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.AssignCore", "tl.InsertSync", "tl.LowerScheduledTIR"):
                snapshots[info.name] = mod

    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(_make_epilogue_program(sids), target="ascend")
    vector_mask = 1 if sids == 1 else 5
    assigned = [task for task in nodes(snapshots["tl.AssignCore"], ir.RegionStmt) if "tl.ascend_task" in task.attrs]
    masks = {int(task.attrs["tl.ascend_task"]["core_mask"]) for task in assigned}
    assert vector_mask in masks
    assert all(mask & (2 | vector_mask) == mask for mask in masks)

    # AIC flags address exactly the participating AIV banks. The uniform AIV
    # body and its synchronization stay shared when both subcores participate.
    cube_banks = set()
    analyzer = tvm.sym.Analyzer()
    for task in nodes(snapshots["tl.InsertSync"], ir.RegionStmt):
        if "tl.ascend_task" not in task.attrs:
            continue
        for operation in ("set", "wait"):
            for call in calls(task.body, "tl.ascend_cross_core_" + operation + "_flag"):
                if int(task.attrs["tl.ascend_task"]["core_mask"]) == 2:
                    bound = analyzer.const_int_bound(call.args[2])
                    assert bound.min_value // 16 == bound.max_value // 16
                    cube_banks.add(bound.min_value // 16)
                else:
                    assert int(task.attrs["tl.ascend_task"]["core_mask"]) == vector_mask
    assert cube_banks == set(range(sids))
    vectors = [reg for reg in nodes(snapshots["tl.LowerScheduledTIR"], ir.RegionStmt) if reg.attrs.get("tl.block_name") == "VECTOR"]
    assert len(vectors) == 1 and int(vectors[0].attrs["vector_count"]) == sids
    assert "asc_sync_intra_arrive(" in artifact.kernel_source
    assert "asc_sync_intra_wait(" in artifact.kernel_source
    if sids == 1:
        assert "if (asc_get_sub_block_id() == 0)" in artifact.kernel_source


def test_every_kernel_is_scheduled_and_called_in_program_order():
    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.InsertSync", "tl.LowerScheduledTIR"):
                snapshots[info.name] = mod

    program = make_multi_kernel_program()
    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(program, target="ascend")
    for name, mod in snapshots.items():
        roots = [reg for reg in nodes(mod, ir.RegionStmt) if reg.op.name == "tl.kernel_root"]
        assert len(roots) == 2
        assert len([reg for reg in nodes(mod, ir.RegionStmt) if "tl.buffer_alias_map" in reg.attrs]) == 2
    lowered = snapshots["tl.LowerScheduledTIR"]
    assert not any(
        k in reg.attrs for reg in nodes(lowered, ir.RegionStmt) for k in ("tl.schedule_unit", "tl.ascend_task", "tl.ascend_per_core_task")
    )
    symbols = {gvar.name_hint for gvar in artifact.device_mod.functions}
    assert len(symbols) == 2
    (host,) = artifact.host_mod.functions.values()
    host_calls = [
        call for call in calls(host, "tirx.call_packed") if isinstance(call.args[0], ir.StringImm) and call.args[0].value in symbols
    ]
    assert len(host_calls) == 2 and {call.args[0].value for call in host_calls} == symbols
    decl_sources = {}
    for bind in nodes(host, ir.Bind):
        if (
            isinstance(bind.value, ir.Call)
            and isinstance(bind.value.op, ir.Op)
            and bind.value.op.name == "tirx.decl_tensor"
            and bind.value.args
        ):
            cur = bind.value.args[0]
            while isinstance(cur, ir.Call) and isinstance(cur.op, ir.Op) and cur.op.name == "tirx.reinterpret" and cur.args:
                cur = cur.args[0]
            if isinstance(cur, ir.Call) and isinstance(cur.op, ir.Op) and cur.op.name == "tirx.tensor_data_ptr" and cur.args:
                decl_sources[bind.var] = cur.args[0]

    def _resolve_param(var):
        seen = set()
        while var in decl_sources and var not in seen:
            seen.add(var)
            var = decl_sources[var]
        return var

    a, b, c = program.params
    for call, expected in zip(host_calls, ({a, c}, {b, c})):
        actual = {
            _resolve_param(arg.args[0])
            for arg in call.args
            if isinstance(arg, ir.Call) and isinstance(arg.op, ir.Op) and arg.op.name == "tirx.tensor_data_ptr"
        } & {a, b, c}
        assert actual == expected


def _make_nested_loop_break_program():
    @T.prim_func
    def main(
        A: T.Tensor((64, 64), "bfloat16"),
        X: T.Tensor((64,), "float32"),
        Y: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((64, 64), "bfloat16")
            x_ub = T.alloc_shared((64,), "float32")
            i = T.alloc_var("int32")
            i = 0
            while i < 2:
                T.copy(A, a_l1)
                for _ in T.serial(2):
                    T.copy(X, x_ub)
                    T.copy(x_ub, Y)
                i = i + 1

    return main


def test_nested_loop_break_is_emitted_on_every_core():
    source = tilelang.lower(_make_nested_loop_break_program(), target="ascend").kernel_source
    aic_start = source.index("if ASC_IS_AIC")
    aiv_start = source.index("if ASC_IS_AIV")
    assert "break;" in source[aic_start:aiv_start]
    assert "break;" in source[aiv_start:]


def test_single_version_sibling_protocol_survives_reuse_and_lowering():
    @T.prim_func
    def main(A: T.Tensor((8, 64), "float32"), C: T.Tensor((8, 64), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({ub: (1, "auto")})
            for i in T.Pipelined(4, num_stages=2, annotations={"enable_offset": True}):
                with T.Stage(0):
                    for _first in T.serial(1):
                        T.copy(A[2 * i, :], ub)
                        T.copy(ub, C[2 * i, :])
                with T.Stage(1):
                    for _second in T.serial(1):
                        T.copy(A[2 * i + 1, :], ub)
                        T.copy(ub, C[2 * i + 1, :])

    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.InsertSync", "tl.MaterializeMultiBuffer", "tl.LowerScheduledTIR", "tl.MergeUBAllocations"):
                snapshots[info.name] = mod

    # This integration boundary protects the single-version counter cleanup
    # together with the alias contract produced by InsertSync and consumed by packing.
    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(main, target="ascend")
    inserted = snapshots["tl.InsertSync"]
    ub = allocated_buffer(inserted, "ub")
    owners = [loop for loop in nodes(inserted, ir.For) if ub in loop.annotations.get("tl.multi_buffer_counter_map", {})]
    assert len(owners) == 2
    counter = owners[0].annotations["tl.multi_buffer_counter_map"][ub]
    assert owners[1].annotations["tl.multi_buffer_counter_map"][ub].same_as(counter)
    for operation in ("set", "wait"):
        flags = [call for call in calls(inserted, "tl.ascend_" + operation + "_flag") if call.args[0].value == "MTE3_MTE2"]
        assert flags and all(isinstance(call.args[1], ir.IntImm) for call in flags)
    materialized = snapshots["tl.MaterializeMultiBuffer"]
    assert tuple(int(dim) for dim in allocated_buffer(materialized, "ub").shape) == (64,)
    assert not any(buffer.same_as(counter) for buffer in _allocs(materialized))
    assert not any(
        (node.source if isinstance(node, ir.TensorLoad) else node.dest).same_as(counter)
        for kind in (ir.TensorLoad, ir.TensorStore)
        for node in nodes(materialized, kind)
    )
    assert any("tl.buffer_alias_map" in reg.attrs for reg in nodes(materialized, ir.RegionStmt))
    assert any("tl.buffer_alias_map" in reg.attrs for reg in nodes(snapshots["tl.LowerScheduledTIR"], ir.RegionStmt))
    merged = snapshots["tl.MergeUBAllocations"]
    assert not any("tl.buffer_alias_map" in reg.attrs for reg in nodes(merged, ir.RegionStmt)) and not any(
        "tl.buffer_alias_map" in func.attrs for func in merged.functions.values()
    )
    assert artifact.kernel_source and artifact.device_mod


def test_mmad_direction_reaches_only_cube_and_precedes_its_gemm():
    @T.prim_func
    def main(A: T.Tensor((16, 16), "bfloat16"), B: T.Tensor((16, 16), "bfloat16"), C: T.Tensor((2, 16, 16), "float32")):
        with T.MixedKernel(1, sids=1):
            a = T.alloc_l1((16, 16), "bfloat16")
            b = T.alloc_l1((16, 16), "bfloat16")
            a_l0 = T.alloc_l0a((16, 16), "bfloat16")
            b_l0 = T.alloc_l0b((16, 16), "bfloat16")
            c0 = T.alloc_l0c((16, 16), "float32")
            c1 = T.alloc_l0c((16, 16), "float32")
            ub = T.alloc_shared((16, 16), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.copy(a, a_l0)
            T.copy(b, b_l0)
            T.set_mmad_direction("n")
            T.gemm(a_l0, b_l0, c0, transpose_B=True, clear_accum=True)
            T.set_mmad_direction("m")
            T.gemm(a_l0, b_l0, c1, transpose_B=True, clear_accum=True)
            T.copy(c0, ub)
            T.copy(ub, C[0, :, :])
            T.copy(c1, ub)
            T.copy(ub, C[1, :, :])

    source = tilelang.lower(main, target="ascend").kernel_source
    aic, aiv = source.split("if ASC_IS_AIC", 1)[1].split("if ASC_IS_AIV", 1)
    assert aic.count("asc_set_mmad_direction_n();") == 1
    assert aic.count("asc_set_mmad_direction_m();") == 1
    assert aic.index("asc_set_mmad_direction_n();") < aic.index("asc_mmad(")
    assert aic.index("asc_mmad(") < aic.index("asc_set_mmad_direction_m();") < aic.rindex("asc_mmad(")
    assert "asc_set_mmad_direction" not in aiv


@pytest.mark.parametrize("versions", [1, 2], ids=["single-version", "ring"])
def test_sf_group_owners_survive_a_plain_gemm_sibling(versions):
    @T.prim_func
    def main(
        A: T.Tensor((16, 128), "float8_e4m3fn"),
        B: T.Tensor((16, 128), "float8_e4m3fn"),
        S: T.Tensor((2, 16), "uint16"),
        C: T.Tensor((2, 3, 16, 16), "float32"),
    ):
        with T.Kernel(1):
            a1 = T.alloc_l1((16, 128), "float8_e4m3fn")
            b1 = T.alloc_l1((16, 128), "float8_e4m3fn")
            s1 = T.alloc_l1((16, 2), "uint16")
            a0 = T.alloc_l0a((16, 128), "float8_e4m3fn")
            b0 = T.alloc_l0b((16, 128), "float8_e4m3fn")
            sa = T.alloc_l0a_sf(a0)
            sb = T.alloc_l0b_sf(b0)
            acc = T.alloc_l0c((16, 16), "float32")
            T.annotate_buffer_versions({a0: (versions, "auto"), b0: (versions, "auto")})
            T.copy(A, a1)
            T.copy(B, b1)
            T.copy(S, s1, transpose=True)
            for owner in T.Unroll(2, explicit=True):
                for i in T.Pipelined(3, num_stages=2):
                    T.copy(a1, a0)
                    T.copy(b1, b0)
                    if owner == 0:
                        T.copy(s1, sa)
                        T.copy(s1, sb)
                        T.gemm_blockscaled(a0, b0, acc, sa, sb, transpose_B=True, clear_accum=True)
                    else:
                        T.gemm(a0, b0, acc, transpose_B=True, clear_accum=True)
                    T.copy(acc, C[owner, i, :, :])

    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.InsertSync", "tl.MaterializeMultiBuffer"):
                snapshots[info.name] = mod

    # Owner and counter metadata must survive Prepare -> ResolveCore -> Sync
    # and reconstruct the same physical ring in MaterializeMultiBuffer.
    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(main, target="ascend")
    prepared = snapshots["tl.InsertSync"]
    for data_name, sf_name in [("a0", "sa"), ("b0", "sb")]:
        data, sf = allocated_buffer(prepared, data_name), allocated_buffer(prepared, sf_name)
        owners = [loop for loop in nodes(prepared, ir.For) if data in loop.annotations.get("multi_buffer_eligible", [])]
        assert len(owners) == 2
        counters = [loop.annotations["tl.multi_buffer_counter_map"] for loop in owners]
        assert all(
            mapping[data].same_as(counters[0][data]) and mapping[sf].same_as(mapping[data]) for mapping in counters
        )
        for name in (data_name, sf_name):
            shape = allocated_buffer(snapshots["tl.MaterializeMultiBuffer"], name).shape
            assert len(shape) == (3 if versions > 1 else 2)
            if versions > 1:
                assert int(shape[0]) == versions
    assert artifact.kernel_source and artifact.device_mod


@tilelang.testing.requires_ascend
def test_scalar_snapshot_precedes_pipeline_update():
    import torch

    @T.prim_func
    def main(A: T.Tensor((16,), "float32"), O: T.Tensor((16,), "float32")):
        with T.Kernel(1):
            accum = T.alloc_var("float32", init=0)
            out = T.alloc_shared((16,), "float32")
            for i in T.Pipelined(16, num_stages=2):
                previous = accum
                for _ in T.serial(2):
                    accum += A[i]
                out[i] = previous
            T.copy(out, O)

    a = torch.arange(16, dtype=torch.float32)
    result = tilelang.compile(main, target="ascend", out_idx=-1)(a.npu())
    torch.testing.assert_close(result.cpu(), 2 * (a.cumsum(0) - a), rtol=0, atol=0)


def _placed_versioned_kernel(b_address, unlimit=False, rows=16):
    @T.prim_func
    def main(A: T.Tensor((4, rows, 16), "bfloat16"), B: T.Tensor((4, 16, 16), "bfloat16"), C: T.Tensor((4, rows, 16), "float32")):
        with T.Kernel(1):
            a = T.alloc_l1((rows, 16), "bfloat16")
            b = T.alloc_l1((16, 16), "bfloat16")
            a_view = T.view(a, shape=(rows, 16))
            aq = T.alloc_l0a((rows, 16), "bfloat16")
            bk = T.alloc_l0b((16, 16), "bfloat16")
            c = T.alloc_l0c((rows, 16), "float32")
            T.annotate_buffer_versions({a: 2, b: 2, aq: 2, bk: 2, c: 2})
            T.annotate_buffer_addresses({a: 0, a_view: 0, b: b_address, aq: 512, bk: 1024, c: 2048})
            if unlimit:
                T.annotate_unlimit_memory("shared.l1")
            for i in T.Pipelined(4, num_stages=2, annotations={"enable_offset": True}):
                with T.Stage(0), T.Task():
                    T.copy(A[i, :, :], a)
                    T.copy(B[i, :, :], b)
                with T.Stage(1):
                    T.copy(a_view, aq)
                    T.copy(b, bk)
                    T.gemm(aq, bk, c, transpose_B=True, clear_accum=True)
                    T.copy(c, C[i, :, :])

    return main


def test_pipeline_preserves_addresses_across_versions_layout_remap_and_flatten():
    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.MaterializeMultiBuffer", "tl.LowerScheduledTIR", "tl.AscendLowerTileOp", "tl.MergeUBAllocations"):
                snapshots[info.name] = mod

    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(_placed_versioned_kernel(262144), target="ascend")
    physical = snapshots["tl.MaterializeMultiBuffer"]
    buffers = [buffer for buffer in _allocs(physical) if buffer.ty.scope.name == "shared.l1"]
    assert len(buffers) == 2 and all(int(buffer.shape[0]) == 2 for buffer in buffers)
    for stage in ("tl.LowerScheduledTIR", "tl.AscendLowerTileOp"):
        mod = snapshots[stage]
        (placement,) = [reg.attrs["tl.ascend_buffer_addresses"] for reg in nodes(mod, ir.RegionStmt) if "tl.ascend_buffer_addresses" in reg.attrs]
        storages = [
            buffer
            for buffer in _allocs(mod)
            if buffer.ty.scope.name in ("shared.l1", "shared.l0a", "shared.l0b", "shared.l0c")
        ]
        assert len(placement) == 5
        assert all(any(key.same_as(storage) for storage in storages) for key in placement)
        assert sorted(int(address) for address in placement.values()) == [0, 512, 1024, 2048, 262144]
    merged = snapshots["tl.MergeUBAllocations"]
    allocations = [buffer for func in merged.functions.values() for buffer in _allocs(func)]
    (allocation,) = [buffer for buffer in allocations if buffer.ty.scope.name == "shared.l1.dyn"]
    assert int(allocation.shape[0]) == 262144 + 1024
    for scope, expected_bytes in [("shared.l0a.dyn", 1536), ("shared.l0b.dyn", 2048), ("shared.l0c.dyn", 4096)]:
        (allocation,) = [buffer for buffer in allocations if buffer.ty.scope.name == scope]
        assert int(allocation.shape[0]) == expected_bytes
    assert not any(
        "tl.ascend_buffer_addresses" in reg.attrs for func in merged.functions.values() for reg in nodes(func, ir.RegionStmt)
    ) and not any(
        "tl.ascend_buffer_addresses" in func.attrs for func in merged.functions.values()
    )
    assert artifact.kernel_source and artifact.device_mod


def test_overlap_is_checked_after_automatic_versions_expand():
    # Each logical tile is only 512 bytes, but two physical versions occupy 1024.
    with pytest.raises(RuntimeError, match="Buffer placements overlap"):
        tilelang.lower(_placed_versioned_kernel(512), target="ascend")


def test_fractal_padding_is_included_in_the_physical_footprint():
    # Two 17x16 BF16 logical tiles take 1088 bytes, but padded 32x16 tiles
    # take 2048. An address of 1536 therefore overlaps only after padding.
    with pytest.raises(RuntimeError, match="Buffer placements overlap"):
        tilelang.lower(_placed_versioned_kernel(1536, rows=17), target="ascend")


@pytest.mark.parametrize("unlimit", [False, True])
def test_holes_and_versions_cannot_exceed_physical_capacity(unlimit):
    # The original tile fits; the final second version crosses the L1 boundary.
    with pytest.raises(RuntimeError, match="capacity of 524288 bytes"):
        tilelang.lower(_placed_versioned_kernel(524288 - 512, unlimit), target="ascend")


def test_unscheduled_pipeline_rejects_placement_instead_of_dropping_it():
    with (
        pytest.raises(RuntimeError, match="requires the Ascend scheduled pipeline"),
        tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}),
    ):
        tilelang.lower(_placed_versioned_kernel(262144), target="ascend")


def _placed_ub_kernel(address=64, versions=2, simt=False):
    @T.prim_func
    def main(A: T.Tensor((4, 64), "float32"), C: T.Tensor((4, 64), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((64,), "float32")
            alias = T.view(ub, shape=(64,))
            # Placement may precede the version declaration and use an alias.
            T.annotate_buffer_addresses({alias: address})
            if versions == 1:
                T.annotate_buffer_versions({ub: 1})
            else:
                T.annotate_buffer_versions({ub: (versions, "counter")})
            for i in T.Pipelined(4, num_stages=2):
                T.copy(A[i, :], ub)
                if simt:
                    with T.SimtVF(threads=32):
                        for j in T.Parallel(64):
                            ub[j] = ub[j] + 1.0
                T.copy(alias, C[i, :])

    return main


@pytest.mark.parametrize("versions,simt", [(1, False), (2, False), (2, True)])
def test_ub_placement_survives_version_and_vf_lowering(versions, simt):
    artifact = tilelang.lower(_placed_ub_kernel(versions=versions, simt=simt), target="ascend")
    allocations = [buffer for func in artifact.device_mod.functions.values() for buffer in _allocs(func)]
    (allocation,) = [buffer for buffer in allocations if buffer.ty.scope.name == "shared.dyn"]
    assert int(allocation.shape[0]) == 64 + versions * 256
    assert "__ubuf__" in artifact.kernel_source


def test_simt_context_limits_placement_after_full_lowering():
    with pytest.raises(RuntimeError, match="capacity of 221184 bytes"):
        tilelang.lower(_placed_ub_kernel(address=216 * 1024 - 256, simt=True), target="ascend")


@pytest.mark.parametrize("owner", [0, 1], ids=["aiv0", "aiv1"])
def test_ub_placement_keeps_only_active_subcore_storage(owner):
    @T.prim_func
    def main(A: T.Tensor((16, 16), "float32"), C: T.Tensor((16, 16), "float32")):
        with T.MixedKernel(1) as (_, sid):
            cube = T.alloc_l1((16, 16), "float32")
            ub = T.alloc_shared((16, 16), "float32")
            T.annotate_buffer_versions({ub: 1})
            T.annotate_buffer_addresses({ub: 64})
            T.copy(A, cube)
            if sid == owner:
                T.copy(A, ub)
                T.copy(ub, C)

    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.AssignCore":
                snapshots[info.name] = mod

    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(main, target="ascend")
    (root,) = [reg for reg in nodes(snapshots["tl.AssignCore"], ir.RegionStmt) if "tl.ascend_buffer_addresses" in reg.attrs]
    (buffer,) = [buffer for buffer in _allocs(root) if buffer.ty.scope.name == "shared.dyn"]
    addresses = root.attrs["tl.ascend_buffer_addresses"]
    assert len(addresses) == 1 and int(addresses[buffer]) == 64
    assert int(root.attrs["tl.buffer_versions_map"][buffer]) == 1
    assert int(root.attrs["tl.aiv_storage_map"][buffer]) == owner

    allocations = [buffer for func in artifact.device_mod.functions.values() for buffer in _allocs(func)]
    (allocation,) = [buffer for buffer in allocations if buffer.ty.scope.name == "shared.dyn"]
    assert int(allocation.shape[0]) == 64 + 16 * 16 * 4
    assert artifact.kernel_source


@pytest.mark.parametrize("place_live", [False, True])
@pytest.mark.parametrize("dead_use", ["unused", "constant-branch"])
def test_placement_drops_eliminated_allocations(place_live, dead_use):
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), C: T.Tensor((64,), "float32")):
        with T.Kernel(1) as bx:
            live = T.alloc_shared((64,), "float32")
            dead = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({live: 1, dead: 1})
            if place_live:
                T.annotate_buffer_addresses({live: 512, dead: 64})
            else:
                T.annotate_buffer_addresses({dead: 64})
            if dead_use == "constant-branch" and bx >= 1:
                T.copy(A, dead)
            T.copy(A, live)
            T.copy(live, C)

    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.AscendRemoveNoOp":
                snapshots[info.name] = mod

    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(main, target="ascend")
    after = snapshots["tl.AscendRemoveNoOp"]
    addresses = [func.attrs["tl.ascend_buffer_addresses"] for func in after.functions.values() if "tl.ascend_buffer_addresses" in func.attrs]
    assert len(addresses) == int(place_live)
    if place_live:
        (storage,) = addresses[0]
        assert int(addresses[0][storage]) == 512
        assert any(storage.same_as(buffer) for buffer in _allocs(after))
    allocations = [
        buffer
        for func in artifact.device_mod.functions.values()
        for buffer in _allocs(func)
        if buffer.ty.scope.name == "shared.dyn"
    ]
    (allocation,) = allocations
    assert int(allocation.shape[0]) * tvm_ffi.dtype(allocation.dtype).bits // 8 == (512 if place_live else 0) + 256
    assert artifact.kernel_source


@pytest.mark.parametrize("pointer_kind", ["raw", "access_ptr"])
@pytest.mark.parametrize("address", [0, 64])
@pytest.mark.parametrize("dtype,ctype", [("int32", "int32_t"), ("float16", "half")])
def test_placement_rewrites_extern_storage_pointers(pointer_kind, address, dtype, ctype):
    @T.prim_func
    def main(out: T.Tensor((1,), dtype)):
        with T.Kernel(1):
            T.import_source(f"__aicore__ inline {ctype} read_second(__ubuf__ {ctype}* p) {{ return p[1]; }}\n")
            a = T.alloc_shared((8,), dtype)
            T.annotate_buffer_versions({a: 1})
            T.annotate_buffer_addresses({a: address})
            with T.Task():
                a[0] = T.Cast(dtype, 100)
                a[1] = T.Cast(dtype, 200)
                if pointer_kind == "raw":
                    out[0] = T.call_extern(dtype, "read_second", a.data) + a[0]
                else:
                    out[0] = T.call_extern(dtype, "read_second", T.access_ptr(a[0], "r", extent=2)) + a[0]

    snapshots = {}

    @tvm.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.MergeUBAllocations":
                snapshots[info.name] = mod

    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(main, target="ascend")
    merged = snapshots["tl.MergeUBAllocations"]
    (allocation,) = [
        buffer for func in merged.functions.values() for buffer in _allocs(func) if buffer.ty.scope.name == "shared.dyn"
    ]
    (external,) = [
        call for func in merged.functions.values() for call in calls(func, "tirx.call_extern") if call.args[0].value == "read_second"
    ]
    pointer = external.args[1]
    if pointer_kind == "raw":
        if address == 0:
            assert pointer.op.name == "tirx.tensor_data_ptr"
            view_var = pointer.args[0]
            assert view_var.ty.dtype == dtype
            (view_bind,) = [
                b
                for func in merged.functions.values()
                for b in nodes(func, ir.Bind)
                if b.var.same_as(view_var)
            ]
            assert view_bind.value.op.name == "tirx.decl_tensor"
            assert view_bind.value.args[0].op.name == "tirx.tensor_data_ptr"
            assert view_bind.value.args[0].args[0].same_as(allocation)
        else:
            assert pointer.op.name == "tirx.ptr_byte_offset"
            assert pointer.args[0].op.name == "tirx.tensor_data_ptr"
            assert pointer.args[0].args[0].same_as(allocation)
            assert int(tvm.sym.Analyzer().simplify(pointer.args[1])) == address
    else:
        assert pointer.op.name == "tl.access_ptr"
        base = pointer.args[0]
        assert isinstance(base, ir.TensorLoad)
        assert isinstance(pointer.ty, ir.PtrType) and pointer.ty.element_type.dtype == dtype
        view_var = base.source
        if not view_var.same_as(allocation):
            (view_bind,) = [b for func in merged.functions.values() for b in nodes(func, ir.Bind) if b.var.same_as(view_var)]
            assert view_bind.value.op.name == "tirx.decl_tensor"
            assert view_bind.value.args[0].op.name == "tirx.tensor_data_ptr"
            assert view_bind.value.args[0].args[0].same_as(allocation)
        assert int(tvm.sym.Analyzer().simplify(base.indices[0])) * tvm_ffi.dtype(dtype).bits // 8 == address
    assert artifact.kernel_source


def _placed_ss_kernel():
    @T.prim_func
    def main(seed: T.Tensor((16, 16), "float16"), out: T.Tensor((4, 2), "uint32")):
        with T.MixedKernel(1) as (_, sid):
            words = T.alloc_ss((2,), "uint32")
            cube = T.alloc_l1((16, 16), "float16")
            T.annotate_buffer_versions({words: 2})
            T.annotate_buffer_addresses({words: 96})
            T.copy(seed, cube)
            for i in T.Pipelined(4, num_stages=2, annotations={"enable_offset": True}):
                with T.Stage(0):
                    words[sid] = T.Cast("uint32", (i + 1) * (100 + sid))
                with T.Stage(1):
                    out[i, 0] = words[0]
                    out[i, 1] = words[1]

    return main


def test_ss_placement_survives_cross_core_version_lowering():
    artifact = tilelang.lower(_placed_ss_kernel(), target="ascend")
    allocations = [buffer for func in artifact.device_mod.functions.values() for buffer in _allocs(func)]
    (allocation,) = [buffer for buffer in allocations if buffer.ty.scope.name == "shared.ss.dyn"]
    assert int(allocation.shape[0]) == 128  # Start at byte 96; two 8-byte versions, rounded to 32.
    assert "volatile __ssbuf__ uint8_t" in artifact.kernel_source


@tilelang.testing.requires_ascend
def test_write_counter_retains_values_across_guarded_iterations():
    import torch

    @T.prim_func
    def main(A: T.Tensor((18, 64), "float32"), C: T.Tensor((18, 64), "float32"), start: T.int32):
        with T.Kernel(1):
            cached = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({cached: (2, "write_counter")})
            if start >= 0:
                for i in T.Pipelined(18, num_stages=2):
                    if i >= start and (i - start) % 3 != 2:
                        if (i - start) % 6 == 0:
                            T.copy(A[i, :], cached)
                        T.copy(cached, C[i, :])

    compiled = tilelang.compile(main, target="ascend")
    source = torch.arange(18 * 64, dtype=torch.float32).reshape(18, 64)
    a = source.npu()
    for start in (0, 1, 4, 18):
        output = torch.full_like(a, -1)
        compiled(a, output, start)
        expected = torch.full_like(source, -1)
        for i in range(start, 18):
            if (i - start) % 3 != 2:
                expected[i] = source[start + ((i - start) // 6) * 6]
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


def _make_write_counter_nested_update_program(case, explicit_owner):
    write_at = 1 if case in ("middle-trip", "late-read") else 0

    @T.prim_func
    def main(A: T.Tensor((3, 64), "float32"), C: T.Tensor((3, 64), "float32")):
        with T.Kernel(1):
            cached = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({cached: (2, "write_counter")})
            for i in T.Pipelined(3, num_stages=2, annotations={"multi_buffer_eligible": [cached]} if explicit_owner else {}):
                with T.Stage(0):
                    if case == "mutually-exclusive":
                        if i % 2 == 1:
                            T.copy(A[i, :], cached)
                        if i % 2 == 0:
                            for _j in T.serial(2):
                                T.copy(A[i, :], cached)
                    elif case == "conditional-prefix":
                        if i % 2 == 0:
                            T.copy(A[i, :], cached)
                        for _j in T.serial(2):
                            if i % 2 == 0:
                                with T.SimtVF(threads=64):
                                    for k in T.Parallel(64):
                                        cached[k] = cached[k] + 1.0
                    elif case == "late-read" or case == "late-rmw":
                        for j in T.serial(3):
                            if j == write_at:
                                T.copy(A[i, :], cached)
                            if j == 2:
                                if case == "late-read":
                                    T.copy(cached, C[i, :])
                                else:
                                    with T.SimtVF(threads=64):
                                        for k in T.Parallel(64):
                                            cached[k] = cached[k] + 1.0
                    else:
                        for j in T.serial(3):
                            if j == write_at:
                                T.copy(A[i, :], cached)
                        with T.SimtVF(threads=64):
                            for k in T.Parallel(64):
                                cached[k] = cached[k] + 1.0
                    T.copy(cached, C[i, :])

    return main


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("case", ["mutually-exclusive", "middle-trip", "conditional-prefix"])
def test_write_counter_nested_update_values(case):
    import torch

    compiled = tilelang.compile(_make_write_counter_nested_update_program(case, case == "conditional-prefix"), target="ascend")
    source = torch.arange(3 * 64, dtype=torch.float32).reshape(3, 64)
    expected = source if case == "mutually-exclusive" else source + 1
    if case == "conditional-prefix":
        expected = source[[0, 0, 2]] + 2
    a, c = source.npu(), torch.empty_like(source).npu()
    for _ in range(2):
        c.fill_(-1)
        compiled(a, c)
        torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_write_counter_infers_sibling_owners_and_preserves_values_between_them():
    import torch

    @T.prim_func
    def main(A: T.Tensor((2, 9, 64), "float32"), C: T.Tensor((2, 16, 64), "float32")):
        with T.Kernel(1):
            cached = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({cached: (2, "write_counter")})
            for tile in T.serial(2):
                for i in T.Pipelined(5, num_stages=2):
                    if i % 2 == 0:
                        T.copy(A[tile, i, :], cached)
                    T.copy(cached, C[tile, i, :])
                for j in T.serial(3):
                    T.copy(cached, C[tile, 5 + j, :])
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(cached, C[tile, 8 + 2 * k, :])
                    if k % 2 == 1:
                        T.copy(A[tile, 5 + k, :], cached)
                    T.copy(cached, C[tile, 9 + 2 * k, :])

    compiled = tilelang.compile(main, target="ascend")
    source = torch.arange(2 * 9 * 64, dtype=torch.float32).reshape(2, 9, 64)
    expected = torch.empty((2, 16, 64), dtype=torch.float32)
    for tile in range(2):
        for i in range(5):
            expected[tile, i] = source[tile, i - i % 2]
        expected[tile, 5:8] = source[tile, 4]
        current = source[tile, 4]
        for k in range(4):
            expected[tile, 8 + 2 * k] = current
            if k % 2:
                current = source[tile, 5 + k]
            expected[tile, 9 + 2 * k] = current
    a, c = source.npu(), torch.empty_like(expected).npu()
    for _ in range(2):
        c.fill_(-1)
        compiled(a, c)
        torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_write_counter_shared_clock_preserves_intermediate_reads():
    import torch

    @T.prim_func
    def main(A: T.Tensor((7, 64), "float32"), O: T.Tensor((2, 3, 3, 64), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((64,), "float32")
            y = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({x: (2, "write_counter"), y: (2, "write_counter")})
            for j in T.Pipelined(2, num_stages=2):
                with T.Stage(0):
                    with T.Task():
                        T.copy(A[j, :], x)
                        T.copy(A[j, :], y)
                    T.copy(x, O[0, j, 1, :])
                    T.copy(y, O[0, j, 2, :])
            for i in T.Pipelined(3, num_stages=2):
                with T.Stage(0):
                    if i % 2 == 0:
                        with T.Task():
                            T.copy(A[i, :], x)
                            T.copy(A[i, :], y)
                    T.copy(y, O[1, i, 0, :])
                    with T.Task():
                        T.copy(A[4 + i, :], x)
                        T.copy(A[4 + i, :], y)
                    T.copy(x, O[1, i, 1, :])
                    T.copy(y, O[1, i, 2, :])

    compiled = tilelang.compile(main, target="ascend")
    source = torch.arange(7 * 64, dtype=torch.float32).reshape(7, 64) + 1
    expected = torch.full((2, 3, 3, 64), -1.0)
    expected[0, :2, 1:, :] = source[:2, None, :]
    expected[1] = torch.stack((source[[0, 4, 2]], source[4:7], source[4:7]), dim=1)
    a, out = source.npu(), torch.empty_like(expected).npu()
    for _ in range(2):
        out.fill_(-1)
        compiled(a, out)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("versions, loop_kind", [(1, "for"), (2, "while"), (3, "for")])
def test_write_counter_fill_patches_and_intermediate_read(versions, loop_kind):
    import torch

    @T.prim_func
    def main(A: T.Tensor((12, 64), "float32"), C: T.Tensor((12, 64), "float32"), D: T.Tensor((12, 64), "float32")):
        with T.Kernel(1):
            cached = T.alloc_shared((64,), "float32")
            ordinary = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({cached: (versions, "write_counter"), ordinary: (2, "iteration")})
            for i in T.Pipelined(12, num_stages=2, annotations={"multi_buffer_eligible": [cached, ordinary], "enable_offset": True}):
                with T.Stage(0):
                    T.copy(A[i, :], ordinary)
                    T.copy(ordinary, C[i, :])
                with T.Stage(1):
                    if i % 3 == 0:
                        T.fill(cached, -1.0)
                        if loop_kind == "for":
                            for j in T.serial(2):
                                if (i + j) % 2 == 0:
                                    T.copy(A[i, j * 32 : (j + 1) * 32], cached[j * 32 : (j + 1) * 32])
                        else:
                            j = T.alloc_var("int32", init=0)
                            while j < 2:
                                if (i + j) % 2 == 0:
                                    T.copy(A[i, j * 32 : (j + 1) * 32], cached[j * 32 : (j + 1) * 32])
                                j += 1
                        T.copy(cached, C[i, :])
                        T.copy(A[i, :32], cached[32:64])
                    T.copy(cached, D[i, :])

    compiled = tilelang.compile(main, target="ascend")
    source = torch.arange(12 * 64, dtype=torch.float32).reshape(12, 64)
    a, c, d = source.npu(), torch.full_like(source, -2).npu(), torch.empty_like(source).npu()
    compiled(a, c, d)
    expected_c, expected_d = source.clone(), torch.empty_like(source)
    for i in range(12):
        if i % 3 == 0:
            current = torch.full((64,), -1.0)
            for j in range(2):
                if (i + j) % 2 == 0:
                    current[j * 32 : (j + 1) * 32] = source[i, j * 32 : (j + 1) * 32]
            expected_c[i] = current
            current[32:] = source[i, :32]
        expected_d[i] = current
    torch.testing.assert_close(c.cpu(), expected_c, rtol=0, atol=0)
    torch.testing.assert_close(d.cpu(), expected_d, rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_write_counter_sparse_simt_update():
    import torch

    @T.prim_func
    def main(A: T.Tensor((7, 64), "float32"), C: T.Tensor((7, 64), "float32"), divisor: T.int32):
        with T.Kernel(1):
            cached = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({cached: (2, "write_counter")})
            for i in T.Pipelined(7, num_stages=2):
                if i % 3 == 0:
                    with T.SimtVF(threads=64):
                        for j in T.Parallel(64):
                            if j % divisor == 0:
                                cached[j] = A[i, j]
                with T.SimtVF(threads=64):
                    for j in T.Parallel(64):
                        if j % divisor == 0:
                            C[i, j] = cached[j]

    compiled = tilelang.compile(main, target="ascend")
    source = torch.arange(7 * 64, dtype=torch.float32).reshape(7, 64)
    a = source.npu()
    for divisor in (2, 3, 7):
        c = torch.full_like(a, -1)
        compiled(a, c, divisor)
        expected = torch.full_like(source, -1)
        for i in range(7):
            expected[i, ::divisor] = source[(i // 3) * 3, ::divisor]
        torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_write_counter_first_write_in_a_possibly_empty_while():
    import torch

    @T.prim_func
    def main(A: T.Tensor((7, 64), "float32"), C: T.Tensor((7, 64), "float32"), D: T.Tensor((7, 64), "float32")):
        with T.Kernel(1):
            cached = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({cached: (2, "write_counter")})
            for i in T.Pipelined(7, num_stages=2, annotations={"multi_buffer_eligible": [cached]}):
                if i == 0:
                    T.copy(A[0, :], cached)
                j = T.alloc_var("int32", init=0)
                while j < i % 3:
                    T.copy(A[i, :], cached)
                    T.copy(cached, C[i, :])
                    j += 1
                T.copy(cached, D[i, :])

    compiled = tilelang.compile(main, target="ascend")
    source = torch.arange(7 * 64, dtype=torch.float32).reshape(7, 64)
    a, c, d = source.npu(), torch.full_like(source, -1).npu(), torch.empty_like(source).npu()
    compiled(a, c, d)
    expected_c, expected_d = torch.full_like(source, -1), torch.empty_like(source)
    current = source[0]
    for i in range(7):
        if i % 3:
            current = source[i]
            expected_c[i] = current
        expected_d[i] = current
    torch.testing.assert_close(c.cpu(), expected_c, rtol=0, atol=0)
    torch.testing.assert_close(d.cpu(), expected_d, rtol=0, atol=0)


@pytest.mark.parametrize("case", ["late-read", "late-rmw"])
def test_write_counter_conservative_ring_diagnostic_remains_a_warning(case, capfd):
    # Normalized Bind snapshots and loop summaries reach the local ring checker.
    # Its conservative diagnostic must not prevent downstream materialization.
    program = _make_write_counter_nested_update_program(case, explicit_owner=True)
    after = schedule(program, through="MaterializeMultiBuffer", auto_schedule=False)
    assert tuple(allocated_buffer(after, "cached").shape) == (2, 64)
    assert "synchronization ring is malformed" in capfd.readouterr().err


@pytest.mark.parametrize("case", ["conditional-prefix", "late-rmw"])
def test_write_counter_nested_rmw_requires_an_explicit_owner(case):
    # Bind snapshots from normalization must retain the legacy loop summary.
    program = _make_write_counter_nested_update_program(case, explicit_owner=False)
    with pytest.raises(RuntimeError, match="complete loop owners.*write_counter"):
        schedule(program, through="AnnotateMultiBufferEligible", auto_schedule=False)
