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
    _WARNED_UNSUPPORTED_DTYPES,
    _analyze_prim_func_io,
    _get_torch_dtype_map,
    _pack_tensor_infos,
    _split_io_tensors,
)

# All 23 TileLang dtypes partitioned by current AscendC codegen support.
# Compilable: (tl_dtype, torch_attr, ge_dtype_id, csv_dtype_name, runtime_shape)
_COMPILABLE_DTYPES = [
    ("float32", "float32", 0, "FLOAT", (256,)),
    ("float16", "float16", 1, "FLOAT16", (256,)),
    ("int32", "int32", 3, "INT32", (256,)),
    ("bfloat16", "bfloat16", 27, "DT_BF16", (256,)),
    ("float8_e4m3fn", "float8_e4m3fn", 36, "DT_FLOAT8_E4M3FN", (256,)),
    ("int8", "int8", 2, "INT8", (256,)),
    ("uint8", "uint8", 4, "UINT8", (256,)),
    ("uint32", "uint32", 8, "UINT32", (256,)),
    ("float4_e2m1fn", "float4_e2m1fn_x2", 40, "DT_FLOAT4_E2M1", (128,)),
    ("float8_e5m2", "float8_e5m2", 35, "DT_FLOAT8_E5M2", (256,)),
    ("int16", "int16", 6, "INT16", (256,)),
    ("int64", "int64", 9, "INT64", (256,)),
    ("bool", "bool", 12, "BOOL", (256,)),
    ("float64", "float64", 11, "DOUBLE", (256,)),
    ("uint16", "uint16", 7, "UINT16", (256,)),
    ("float8_e4m3", "float8_e4m3fn", 36, "DT_FLOAT8_E4M3FN", (256,)),
    ("uint64", "uint64", 10, "UINT64", (256,)),
    ("float8_e8m0fnu", "float8_e8m0fnu", 37, "DT_FLOAT8_E8M0", (256,)),
]

# Not yet supported by AscendC codegen: (tl_dtype, torch_attr, ge_dtype_id, expects_warning)
_UNCOMPILABLE_DTYPES = [
    ("tfloat32", "float32", 0, False),
    ("int4", "int4", 29, False),
    ("float8_e4m3fnuz", "float8_e4m3fnuz", 28, True),
    ("float8_e5m2fnuz", "float8_e5m2fnuz", 28, True),
    ("uint4", "uint4", 28, True),
]

_ALL_DTYPE_PACK_CASES = [
    *((name, torch_attr, ge_id, False) for name, torch_attr, ge_id, _, _ in _COMPILABLE_DTYPES),
    *_UNCOMPILABLE_DTYPES,
]

# (case_id, kernel_name, in_shapes, in_dtypes, in_fmts, out_shapes, out_dtypes, out_fmts)
_INPUT_EXPR_CASES = [
    ("tensor_static_callee_out", "tl_prof_expr_static_callee", '"256"', "FLOAT", "ND", '"256"', "FLOAT", "ND"),
    ("tensor_static_caller_out", "tl_prof_expr_static_caller", '"256"', "FLOAT", "ND", '"256"', "FLOAT", "ND"),
    ("tensor_multi_out", "tl_prof_expr_multi_out", '"16,128"', "FLOAT", "ND", '"16,128;8,128"', "FLOAT;FLOAT", "ND;ND"),
    ("tensor_dynamic_expr", "tl_prof_expr_dynamic", '"12,128"', "FLOAT16", "ND", '"12,128"', "FLOAT16", "ND"),
    ("strided_tensor_caller_out", "tl_prof_expr_strided_caller", '"16,128"', "DT_BF16", "ND", '"16,128"', "DT_BF16", "ND"),
    ("strided_tensor_callee_out", "tl_prof_expr_strided_callee", '"12,128"', "FLOAT", "ND", '"12,128"', "FLOAT", "ND"),
]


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


def _copy_prim_func(dtype: str, name: str, n: int = 256):
    @T.prim_func
    def _copy(A: T.Tensor((n,), dtype), B: T.Tensor((n,), dtype)):
        with T.Kernel(1) as _:
            buf = T.alloc_shared((n,), dtype)
            T.copy(A[0:n], buf)
            T.copy(buf, B[0:n])

    return _copy.with_attr("global_symbol", name)


def _multi_out_copy_prim_func(name: str = "tl_prof_expr_multi_out"):
    @T.prim_func
    def _multi(
        A: T.Tensor((16, 128), "float32"),
        B: T.Tensor((16, 128), "float32"),
        C: T.Tensor((8, 128), "float32"),
    ):
        with T.Kernel(1) as _:
            buf_b = T.alloc_shared((16, 128), "float32")
            buf_c = T.alloc_shared((8, 128), "float32")
            T.copy(A[0:16, 0:128], buf_b)
            T.copy(buf_b, B[0:16, 0:128])
            T.copy(A[0:8, 0:128], buf_c)
            T.copy(buf_c, C[0:8, 0:128])

    return _multi.with_attr("global_symbol", name)


def _dynamic_expr_copy_prim_func(name: str = "tl_prof_expr_dynamic"):
    num = T.dynamic("num")

    @T.prim_func
    def _dyn(
        A: T.Tensor((num * 2, 128), "float16"),
        B: T.Tensor((num * 2, 128), "float16"),
    ):
        with T.Kernel(1) as _:
            for r in T.serial(num * 2):
                buf = T.alloc_shared((128,), "float16")
                T.copy(A[r, 0:128], buf)
                T.copy(buf, B[r, 0:128])

    return _dyn.with_attr("global_symbol", name)


def _strided_copy_prim_func(dtype: str, *, dst_strided: bool, name: str):
    rows, s0, s1 = T.dynamic("rows"), T.dynamic("s0"), T.dynamic("s1")
    dst_ty = T.StridedTensor((rows, 128), (s1, 1), dtype) if dst_strided else T.Tensor((rows, 128), dtype)

    @T.prim_func
    def _strided(src: T.StridedTensor((rows, 128), (s0, 1), dtype), dst: dst_ty):
        with T.Kernel(1) as _:
            for r in T.serial(rows):
                buf = T.alloc_shared((128,), dtype)
                T.copy(src[r, 0:128], buf)
                T.copy(buf, dst[r, 0:128])

    return _strided.with_attr("global_symbol", name)


# ---------------------------------------------------------------------------
# Host-only (non-NPU) unit tests
# ---------------------------------------------------------------------------


def test_analyze_prim_func_io_separates_reads_and_writes():
    assert _analyze_prim_func_io(_vector_add_prim_func(8192)) == (frozenset({0, 1}), frozenset({2}))
    assert _analyze_prim_func_io(_multi_out_copy_prim_func()) == (frozenset({0}), frozenset({1, 2}))
    assert _analyze_prim_func_io(_dynamic_expr_copy_prim_func()) == (frozenset({0}), frozenset({1}))
    assert _analyze_prim_func_io(_strided_copy_prim_func("bfloat16", dst_strided=True, name="strided_io")) == (
        frozenset({0}),
        frozenset({1}),
    )


def test_split_io_tensors_and_pack_layout():
    a = torch.empty((4, 8), dtype=torch.bfloat16)
    b = torch.empty((8, 16), dtype=torch.bfloat16)
    c = torch.empty((4, 16), dtype=torch.float32)

    assert _split_io_tensors((a, b), c, frozenset({0, 1}), frozenset({2}), torch.Tensor) == ([a, b], [c])
    assert _split_io_tensors((a, 128), [b, c], frozenset({0}), frozenset({1, 2}), torch.Tensor) == ([a], [b, c])
    ins, outs = _split_io_tensors((a, b, c), [], frozenset({0, 1}), frozenset({2}), torch.Tensor)
    assert (ins, outs) == ([a, b], [c])

    dmap = _get_torch_dtype_map()
    payload = _pack_tensor_infos(ins, outs, dmap, None)
    assert len(payload) == 3 * 44
    # (tensor_type, format=ND(2), dtype, shape[8])
    assert struct.unpack_from("<11I", payload, 0) == (0, 2, 27, 4, 8, 0, 0, 0, 0, 0, 0)
    assert struct.unpack_from("<11I", payload, 44) == (0, 2, 27, 8, 16, 0, 0, 0, 0, 0, 0)
    assert struct.unpack_from("<11I", payload, 88) == (1, 2, 0, 4, 16, 0, 0, 0, 0, 0, 0)

    # Non-contiguous strided slice preserves logical shape
    sliced = torch.empty((6, 32), dtype=torch.float16)[:, :16]
    assert not sliced.is_contiguous()
    assert struct.unpack_from("<11I", _pack_tensor_infos([sliced], [], dmap, None), 0) == (0, 2, 1, 6, 16, 0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize(
    ("tl_dtype", "torch_attr", "expected_ge_id", "expects_warning"),
    _ALL_DTYPE_PACK_CASES,
    ids=[case[0] for case in _ALL_DTYPE_PACK_CASES],
)
def test_pack_tensor_infos_all_dtypes(caplog, tl_dtype, torch_attr, expected_ge_id, expects_warning):
    dt = getattr(torch, torch_attr, None)
    if dt is None:
        pytest.skip(f"torch.{torch_attr} is unavailable in this PyTorch build ({tl_dtype})")

    dmap = _get_torch_dtype_map()
    _WARNED_UNSUPPORTED_DTYPES.discard(dt)
    tensor = torch.empty((3, 5), dtype=dt)
    with caplog.at_level("WARNING", logger="tilelang.ascend.host_profile"):
        p1 = _pack_tensor_infos([tensor], [], dmap, None)
        p2 = _pack_tensor_infos([tensor], [], dmap, None)

    assert p1 == p2
    assert struct.unpack_from("<11I", p1, 0) == (0, 2, expected_ge_id, 3, 5, 0, 0, 0, 0, 0, 0)
    assert len(caplog.records) == (1 if expects_warning else 0)


# ---------------------------------------------------------------------------
# Ascend NPU ACLGraph end-to-end tests
# ---------------------------------------------------------------------------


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


def _profile_replay_csv(torch_npu, graph, prof_dir: str, level) -> list[dict[str, str]]:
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
        return list(csv.DictReader(fp))


def _find_kernel_rows(rows: list[dict[str, str]], name: str) -> list[dict[str, str]]:
    return [row for row in rows if row["Name"] == name or row["Name"].startswith(f"{name}_")]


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
    rows = _find_kernel_rows(
        _profile_replay_csv(torch_npu, graph, str(tmp_path / "prof"), torch_npu.profiler.ProfilerLevel.Level1),
        "tl_vecadd_prof_shape",
    )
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
        rows = _find_kernel_rows(
            _profile_replay_csv(torch_npu, graph, str(tmp_path / f"prof_{name}"), level),
            "tl_vecadd_prof_shape",
        )
        assert len(rows) >= 2
        for row in rows[:2]:
            assert row["Input Shapes"] == f'"{n};{n}"'
            assert row["Input Data Types"] == "FLOAT;FLOAT"
            assert row["Input Formats"] == "ND;ND"
            assert row["Output Shapes"] == f'"{n}"'
            assert row["Output Data Types"] == "FLOAT"
            assert row["Output Formats"] == "ND"


@pytest.fixture(scope="module")
def aclgraph_input_expr_rows(tmp_path_factory):
    torch_npu = pytest.importorskip("torch_npu")
    with pytest.MonkeyPatch.context() as mp, tilelang.testing.without_kernel_cache():
        mp.setenv("TILELANG_ASCEND_PROFILE", "1")
        k_static_callee = tilelang.compile(_copy_prim_func("float32", "tl_prof_expr_static_callee"), out_idx=-1)
        k_static_caller = tilelang.compile(_copy_prim_func("float32", "tl_prof_expr_static_caller"), out_idx=None)
        k_multi_out = tilelang.compile(_multi_out_copy_prim_func("tl_prof_expr_multi_out"), out_idx=[1, 2])
        k_dyn = tilelang.compile(_dynamic_expr_copy_prim_func("tl_prof_expr_dynamic"), out_idx=-1)
        k_strided_caller = tilelang.compile(
            _strided_copy_prim_func("bfloat16", dst_strided=True, name="tl_prof_expr_strided_caller"),
            out_idx=None,
        )
        k_strided_callee = tilelang.compile(
            _strided_copy_prim_func("float32", dst_strided=False, name="tl_prof_expr_strided_callee"),
            out_idx=-1,
        )

        x_static = torch.randn(256, device="npu", dtype=torch.float32)
        y_static = torch.empty_like(x_static)
        x_multi = torch.randn(16, 128, device="npu", dtype=torch.float32)
        x_dyn = torch.randn(12, 128, device="npu", dtype=torch.float16)
        src_bf16 = torch.randn(16, 256, device="npu", dtype=torch.bfloat16)[:, :128]
        dst_bf16 = torch.empty(16, 256, device="npu", dtype=torch.bfloat16)[:, 64:192]
        src_f32 = torch.randn(12, 256, device="npu", dtype=torch.float32)[:, :128]
        assert not src_bf16.is_contiguous() and not dst_bf16.is_contiguous() and not src_f32.is_contiguous()

        def run_all():
            out_sc = k_static_callee(x_static)
            k_static_caller(x_static, y_static)
            out_b, out_c = k_multi_out(x_multi)
            out_dyn = k_dyn(x_dyn)
            k_strided_caller(src_bf16, dst_bf16)
            out_strided = k_strided_callee(src_f32)
            return out_sc, out_b, out_c, out_dyn, out_strided

        out_sc, out_b, out_c, out_dyn, out_strided = run_all()
        torch.npu.synchronize()
        assert torch.equal(out_sc, x_static) and torch.equal(y_static, x_static)
        assert torch.equal(out_b, x_multi) and torch.equal(out_c, x_multi[:8])
        assert torch.equal(out_dyn, x_dyn)
        assert torch.equal(dst_bf16, src_bf16) and torch.equal(out_strided, src_f32)

        graph = _capture_graph(run_all)
        prof_dir = str(tmp_path_factory.mktemp("prof_expr"))
        return _profile_replay_csv(torch_npu, graph, prof_dir, torch_npu.profiler.ProfilerLevel.Level1)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    ("case_id", "kernel_name", "in_shapes", "in_dtypes", "in_fmts", "out_shapes", "out_dtypes", "out_fmts"),
    _INPUT_EXPR_CASES,
    ids=[case[0] for case in _INPUT_EXPR_CASES],
)
def test_aclgraph_input_expressions(
    aclgraph_input_expr_rows, case_id, kernel_name, in_shapes, in_dtypes, in_fmts, out_shapes, out_dtypes, out_fmts
):
    rows = _find_kernel_rows(aclgraph_input_expr_rows, kernel_name)
    assert rows, f"Missing kernel_details.csv row for {case_id} ({kernel_name})"
    row = rows[0]
    assert row["Input Shapes"] == in_shapes
    assert row["Input Data Types"] == in_dtypes
    assert row["Input Formats"] == in_fmts
    assert row["Output Shapes"] == out_shapes
    assert row["Output Data Types"] == out_dtypes
    assert row["Output Formats"] == out_fmts


@pytest.fixture(scope="module")
def aclgraph_compilable_dtype_rows(tmp_path_factory):
    torch_npu = pytest.importorskip("torch_npu")
    with pytest.MonkeyPatch.context() as mp, tilelang.testing.without_kernel_cache():
        mp.setenv("TILELANG_ASCEND_PROFILE", "1")
        calls = []
        for tl_dtype, torch_attr, _, _, shape in _COMPILABLE_DTYPES:
            torch_dtype = getattr(torch, torch_attr, None)
            if torch_dtype is None:
                continue
            kernel = tilelang.compile(_copy_prim_func(tl_dtype, f"tl_prof_dt_{tl_dtype}_k"), out_idx=-1)
            inp = torch.empty(shape, device="npu", dtype=torch_dtype)
            kernel(inp)
            calls.append((kernel, inp))
        torch.npu.synchronize()

        graph = _capture_graph(lambda: [k(x) for k, x in calls])
        prof_dir = str(tmp_path_factory.mktemp("prof_dtypes"))
        return _profile_replay_csv(torch_npu, graph, prof_dir, torch_npu.profiler.ProfilerLevel.Level1)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    ("tl_dtype", "torch_attr", "ge_id", "csv_dtype", "shape"),
    _COMPILABLE_DTYPES,
    ids=[case[0] for case in _COMPILABLE_DTYPES],
)
def test_aclgraph_compilable_dtypes(aclgraph_compilable_dtype_rows, tl_dtype, torch_attr, ge_id, csv_dtype, shape):
    if getattr(torch, torch_attr, None) is None:
        pytest.skip(f"torch.{torch_attr} is unavailable in this PyTorch build ({tl_dtype})")

    rows = _find_kernel_rows(aclgraph_compilable_dtype_rows, f"tl_prof_dt_{tl_dtype}_k")
    assert rows, f"Missing kernel_details.csv row for dtype {tl_dtype}"
    row = rows[0]
    expected_shape = f'"{",".join(str(d) for d in shape)}"'
    assert row["Input Shapes"] == expected_shape
    assert row["Input Data Types"] == csv_dtype
    assert row["Input Formats"] == "ND"
    assert row["Output Shapes"] == expected_shape
    assert row["Output Data Types"] == csv_dtype
    assert row["Output Formats"] == "ND"


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    ("tl_dtype", "torch_attr", "expected_ge_id", "expects_warning"),
    _UNCOMPILABLE_DTYPES,
    ids=[case[0] for case in _UNCOMPILABLE_DTYPES],
)
def test_npu_uncompilable_dtypes_fallback(caplog, tl_dtype, torch_attr, expected_ge_id, expects_warning):
    torch_npu = pytest.importorskip("torch_npu")
    dt = getattr(torch, torch_attr, None)
    if dt is None:
        pytest.skip(f"torch.{torch_attr} is unavailable in this PyTorch build ({tl_dtype})")

    dmap = _get_torch_dtype_map()
    _WARNED_UNSUPPORTED_DTYPES.discard(dt)
    tensor = torch.empty((4, 8), device="npu", dtype=dt)
    with caplog.at_level("WARNING", logger="tilelang.ascend.host_profile"):
        p1 = _pack_tensor_infos([tensor], [tensor], dmap, torch_npu.get_npu_format)
        p2 = _pack_tensor_infos([tensor], [tensor], dmap, torch_npu.get_npu_format)

    assert p1 == p2
    assert struct.unpack_from("<11I", p1, 0) == (0, 2, expected_ge_id, 4, 8, 0, 0, 0, 0, 0, 0)
    assert struct.unpack_from("<11I", p1, 44) == (1, 2, expected_ge_id, 4, 8, 0, 0, 0, 0, 0, 0)
    assert len(caplog.records) == (1 if expects_warning else 0)
