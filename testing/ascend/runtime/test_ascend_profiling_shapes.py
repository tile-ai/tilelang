"""Verify Ascend operator tensor shapes are reported in ACLGraph and eager profiling."""

import csv
import glob
import os
import struct

import pytest
import torch

import tilelang
import tilelang.ascend.language as T
import tilelang.testing
from tilelang.ascend.host_profile import (
    _analyze_prim_func_io,
    _get_torch_dtype_map,
    _pack_tensor_infos,
    _split_io_tensors,
)


def _vector_add_prim_func(n: int = 8192):
    num_blocks, num_threads, tile = 8, 256, 1024

    @T.prim_func
    def tl_vecadd_prof_shape(
        A: T.Tensor((n,), "float32"),
        B: T.Tensor((n,), "float32"),
        C: T.Tensor((n,), "float32"),
    ):
        with T.Kernel(num_blocks) as bx:
            a = T.alloc_shared((tile,), "float32")
            b = T.alloc_shared((tile,), "float32")
            c = T.alloc_shared((tile,), "float32")
            begin = bx * tile
            T.copy(A[begin : begin + tile], a)
            T.copy(B[begin : begin + tile], b)
            with T.SimtVF(threads=num_threads):
                for i in T.Parallel(tile):
                    c[i] = a[i] + b[i]
            T.copy(c, C[begin : begin + tile])

    return tl_vecadd_prof_shape


def test_analyze_prim_func_io_separates_reads_and_writes():
    read_indices, written_indices = _analyze_prim_func_io(_vector_add_prim_func(8192))
    assert read_indices == frozenset({0, 1})
    assert written_indices == frozenset({2})


def test_split_io_tensors_and_pack_layout():
    a = torch.empty((4, 8), dtype=torch.bfloat16)
    b = torch.empty((8, 16), dtype=torch.bfloat16)
    c = torch.empty((4, 16), dtype=torch.float32)

    assert _split_io_tensors((a, b), c, frozenset({0, 1}), frozenset({2}), torch.Tensor) == ([a, b], [c])
    ins, outs = _split_io_tensors((a, b, c), [], frozenset({0, 1}), frozenset({2}), torch.Tensor)
    assert (ins, outs) == ([a, b], [c])

    payload = _pack_tensor_infos(ins, outs, _get_torch_dtype_map(), None)
    assert len(payload) == 3 * 44
    # (tensor_type, format=ND(2), dtype, shape[8])
    assert struct.unpack_from("<11I", payload, 0) == (0, 2, 27, 4, 8, 0, 0, 0, 0, 0, 0)
    assert struct.unpack_from("<11I", payload, 44) == (0, 2, 27, 8, 16, 0, 0, 0, 0, 0, 0)
    assert struct.unpack_from("<11I", payload, 88) == (1, 2, 0, 4, 16, 0, 0, 0, 0, 0, 0)


def _capture_graph(fn, *, report_shape: bool = True):
    graph = torch.npu.NPUGraph()
    with torch.npu.stream(torch.npu.Stream()):
        if report_shape:
            with torch.npu.graph(graph):
                fn()
        else:
            super(torch.npu.NPUGraph, graph).capture_begin(pool=None, capture_error_mode="global", report_shape=False)
            try:
                fn()
            finally:
                graph.capture_end()
    torch.npu.synchronize()
    return graph


def _profile_replay_rows(torch_npu, graph, prof_dir: str, level) -> list[dict[str, str]]:
    exp_cfg = torch_npu.profiler._ExperimentalConfig(profiler_level=level)
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=True,
        experimental_config=exp_cfg,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir),
    ) as prof:
        graph.replay()
        torch.npu.synchronize()
        prof.step()
    csv_files = glob.glob(os.path.join(prof_dir, "**", "kernel_details.csv"), recursive=True)
    assert csv_files, f"No kernel_details.csv found under {prof_dir}"
    with open(csv_files[0], newline="") as fp:
        return [r for r in csv.DictReader(fp) if "tl_vecadd_prof_shape" in r["Name"]]


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(("profile_env", "report_shape"), [("0", True), ("1", False)])
def test_aclgraph_skips_shapes_when_disabled(monkeypatch, tmp_path, profile_env, report_shape):
    torch_npu = pytest.importorskip("torch_npu")
    monkeypatch.setenv("TILELANG_ASCEND_PROFILE", profile_env)

    n = 8192
    with tilelang.testing.without_kernel_cache():
        kernel = tilelang.compile(_vector_add_prim_func(n), out_idx=-1)
    assert hasattr(kernel.torch_function, "__wrapped__") == (profile_env == "1")

    a = torch.randn(n, device="npu", dtype=torch.float32)
    b = torch.randn(n, device="npu", dtype=torch.float32)
    kernel(a, b)
    torch.npu.synchronize()

    graph = _capture_graph(lambda: kernel(a, b), report_shape=report_shape)
    rows = _profile_replay_rows(torch_npu, graph, str(tmp_path / "prof"), torch_npu.profiler.ProfilerLevel.Level1)
    assert rows and rows[0]["Input Shapes"] == "N/A" and rows[0]["Output Shapes"] == "N/A"


@tilelang.testing.requires_ascend
def test_aclgraph_profiling_reports_tensor_shapes(monkeypatch, tmp_path):
    torch_npu = pytest.importorskip("torch_npu")
    monkeypatch.setenv("TILELANG_ASCEND_PROFILE", "1")

    n = 8192
    with tilelang.testing.without_kernel_cache():
        k_callee_out = tilelang.compile(_vector_add_prim_func(n), out_idx=-1)
        k_caller_out = tilelang.compile(_vector_add_prim_func(n), out_idx=None)
    assert hasattr(k_callee_out.torch_function, "__wrapped__")
    assert hasattr(k_caller_out.torch_function, "__wrapped__")

    a = torch.randn(n, device="npu", dtype=torch.float32)
    b = torch.randn(n, device="npu", dtype=torch.float32)
    c = torch.empty(n, device="npu", dtype=torch.float32)
    k_callee_out(a, b)
    k_caller_out(a, b, c)
    torch.npu.synchronize()

    graph = _capture_graph(lambda: (k_callee_out(a, b), k_caller_out(a, b, c)))
    for name, level in (("l1", torch_npu.profiler.ProfilerLevel.Level1), ("l0", torch_npu.profiler.ProfilerLevel.Level0)):
        rows = _profile_replay_rows(torch_npu, graph, str(tmp_path / f"prof_{name}"), level)
        assert len(rows) >= 2
        for row in rows[:2]:
            assert row["Input Shapes"] == f'"{n};{n}"'
            assert row["Input Data Types"] == "FLOAT;FLOAT"
            assert row["Input Formats"] == "ND;ND"
            assert row["Output Shapes"] == f'"{n}"'
            assert row["Output Data Types"] == "FLOAT"
            assert row["Output Formats"] == "ND"
