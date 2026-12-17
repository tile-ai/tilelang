"""Cube views preserve distinct layouts on one versioned storage allocation."""

import pytest
import tvm_ffi
import tvm_tirx
import tilelang
import tilelang.ascend.language as T
import tilelang.testing
from tilelang.layout import make_ascend_major_k_layout, make_ascend_major_mn_layout
from tvm_tirx import ir
from testing.ascend._ir import nodes


def _retimed_layout_views(qk_steps=4, pv_steps=4, alias_kind="view", transpose_pv=False, annotation="both"):
    @T.prim_func
    def main(
        Q: T.Tensor((64, 128), "bfloat16"),
        K: T.Tensor((64, 128), "bfloat16"),
        CQ: T.Tensor((3, 64, 64), "float32"),
        CV: T.Tensor((3, pv_steps, 64, 128), "float32"),
    ):
        with T.Kernel(1):
            q = T.alloc_l1((64, 128), "bfloat16")
            k0 = T.alloc_l1((32, 128), "bfloat16")
            k1 = T.alloc_l1((32, 128), "bfloat16")
            aq = T.alloc_l0a((64, 128), "bfloat16")
            bq = T.alloc_l0b((64, 128), "bfloat16")
            if alias_kind == "view":
                bv = T.view(bq, (128, 64) if transpose_pv else (64, 128))
            else:
                bv = T.reshape(bq, (128, 64) if transpose_pv else (64, 128))
            cq = T.alloc_l0c((64, 64), "float32")
            cv = T.alloc_l0c((pv_steps, 64, 128), "float32")
            T.annotate_buffer_versions({q: 1, k0: 1, k1: 1, aq: 4, bq: 4, cq: 1, cv: 1})
            if annotation == "both":
                T.annotate_layout(
                    {
                        bq: make_ascend_major_k_layout(bq),
                        bv: make_ascend_major_k_layout(bv) if transpose_pv else make_ascend_major_mn_layout(bv),
                    }
                )
            elif annotation == "owner":
                T.annotate_layout({bq: make_ascend_major_k_layout(bq)})
            T.copy(Q, q)
            T.copy(K[:32, :], k0)
            T.copy(K[32:, :], k1)
            # Keep the Cube mode fixed so this regression isolates storage
            # ownership from separately scheduled configuration changes.
            for step in T.Pipelined(3, num_stages=2, annotations={"enable_offset": True}):
                with T.Stage(0):
                    for d in T.Pipelined(qk_steps, num_stages=4):
                        with T.Stage(0):
                            T.copy(q, aq)
                            with T.Task():
                                T.copy(k0, bq[:32, :], l0_pitch=4)
                                T.copy(k1, bq[32:, :], l0_pitch=4)
                            T.gemm(aq, bq, cq, transpose_B=True, clear_accum=d == 0)
                    T.copy(cq, CQ[step, :, :])
                with T.Stage(1):
                    for _region in T.Pipelined(1, num_stages=4):
                        with T.Stage(0):
                            T.copy(q[:, :64], aq[:, :64])
                        for d in T.Pipelined(pv_steps, num_stages=2):
                            with T.Stage(0):
                                with T.Task():
                                    if transpose_pv:
                                        T.copy(k0, bv[:, :32], transpose=True, l0_pitch=8)
                                        T.copy(k1, bv[:, 32:], transpose=True, l0_pitch=8)
                                    else:
                                        T.copy(k0, bv[:32, :], l0_pitch=8)
                                        T.copy(k1, bv[32:, :], l0_pitch=8)
                                T.gemm(aq[:, :64], bv, cv[d, :, :], transpose_B=transpose_pv, clear_accum=True)
                        for d in T.Pipelined(pv_steps, num_stages=2):
                            with T.Stage(0):
                                T.copy(cv[d, :, :], CV[step, d, :, :])

    return main


@pytest.mark.parametrize("alias_kind", ["view", "reshape"])
@pytest.mark.parametrize("transpose_pv,annotation", [(False, "both"), (True, "both"), (False, "none"), (True, "none"), (False, "owner")])
def test_storage_views_keep_layouts_and_share_one_version_clock(alias_kind, transpose_pv, annotation):
    snapshots = {}

    @tvm_tirx.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in (
                "tl.NormalizeAscendFractalStorage",
                "tl.PrepareMultiBuffer",
                "tl.MaterializeMultiBuffer",
                "tl.MergeUBAllocations",
            ):
                snapshots[info.name] = mod

    with tvm_tirx.transform.PassContext(config={"tl.disable_shared_memory_reuse": True}, instruments=[Capture()]):
        tilelang.lower(_retimed_layout_views(3, 2, alias_kind, transpose_pv, annotation), target="ascend", enable_device_compile=False)

    def l0b_layouts(mod):
        return {
            buffer: layout
            for reg in nodes(mod, ir.RegionStmt)
            for buffer, layout in reg.attrs.get("layout_map", {}).items()
            if buffer.ty.scope.name == "shared.l0b"
        }

    layouts = l0b_layouts(snapshots["tl.NormalizeAscendFractalStorage"])
    assert len(layouts) == 2
    first, second = layouts
    owners = {
        b.var: b.value.args[0].args[0]
        for b in nodes(snapshots["tl.NormalizeAscendFractalStorage"], ir.Bind)
        if isinstance(b.value, ir.Call)
        and isinstance(b.value.op, ir.Op)
        and b.value.op.name == "tirx.decl_tensor"
        and len(b.value.args) > 0
        and isinstance(b.value.args[0], ir.Call)
        and isinstance(b.value.args[0].op, ir.Op)
        and b.value.args[0].op.name == "tirx.tensor_data_ptr"
    }
    owner = owners.get(first, first)
    assert owner.same_as(owners.get(second, second))
    assert not layouts[first].is_equal(layouts[second])
    expected_shapes = {(64, 128), (128, 64)} if transpose_pv else {(64, 128)}
    assert {tuple(int(x) for x in buffer.shape) for buffer in layouts} == expected_shapes

    clocks = [
        counter
        for loop in nodes(snapshots["tl.PrepareMultiBuffer"], ir.For)
        for storage, counter in loop.annotations.get("tl.multi_buffer_counter_map", {}).items()
        if storage.same_as(owner)
    ]
    assert len(clocks) == 2 and clocks[0].same_as(clocks[1])
    expanded = {buffer: layout for buffer, layout in l0b_layouts(snapshots["tl.MaterializeMultiBuffer"]).items() if len(buffer.shape) == 3}
    assert len(expanded) == 2
    for buffer, layout in expanded.items():
        assert int(buffer.shape[0]) == 4 and int(buffer.ty.layout.shard[0].stride) == 8192
        expected = make_ascend_major_k_layout(buffer) if transpose_pv or buffer.name == "bq" else make_ascend_major_mn_layout(buffer)
        assert layout.is_equal(expected)
    allocations = [
        b.var
        for func in snapshots["tl.MergeUBAllocations"].functions.values()
        for b in nodes(func, ir.Bind)
        if isinstance(b.value, ir.Call)
        and isinstance(b.value.op, ir.Op)
        and b.value.op.name == "tirx.alloc_tensor"
        and b.var.ty.scope.name.startswith("shared.l0b")
    ]
    assert len(allocations) == 1
    assert int(allocations[0].shape[0]) * tvm_ffi.dtype(allocations[0].dtype).bits // 8 == 65536


@pytest.mark.parametrize(
    "alias_kind,transpose_pv,annotation",
    [("view", False, "both"), ("reshape", True, "both"), ("view", True, "none"), ("view", False, "owner")],
)
@tilelang.testing.requires_ascend
def test_view_values_across_owner_lengths_and_launches(alias_kind, transpose_pv, annotation):
    import torch

    torch.npu.set_device(0)
    torch.npu.set_op_timeout_ms(30000)
    kernel = tilelang.compile(_retimed_layout_views(3, 2, alias_kind, transpose_pv, annotation), target="ascend", out_idx=[2, 3])
    for seed in (7, 11, 19):
        torch.manual_seed(seed)
        q = torch.randint(-2, 3, (64, 128), dtype=torch.int32).to(dtype=torch.bfloat16, device="npu")
        k = torch.randint(-2, 3, (64, 128), dtype=torch.int32).to(dtype=torch.bfloat16, device="npu")
        cq, cv = kernel(q, k)
        torch.npu.synchronize()
        expected_qk = 3 * (q.cpu().float() @ k.cpu().float().T)
        expected_pv = q.cpu().float()[:, :64] @ k.cpu().float()
        torch.testing.assert_close(cq.cpu(), expected_qk.expand(3, 64, 64), rtol=0, atol=0)
        torch.testing.assert_close(cv.cpu(), expected_pv.expand(3, 2, 64, 128), rtol=0, atol=0)
