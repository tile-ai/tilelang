"""Opt-in real AI Core fault test; the invalid launch lives in a subprocess."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


_CHILD = r"""
import ctypes
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch_npu

import tilelang
from tilelang.ascend import language as T

root = Path(os.environ["TILELANG_HW_FAULT_DIR"])
tilelang.disable_cache()
mode = os.environ["TILELANG_HW_FAULT_MODE"]
backend = os.environ["TILELANG_HW_FAULT_BACKEND"]
fault_rows = int(os.environ["TILELANG_HW_FAULT_ROWS"])
ROWS = T.dynamic("rows")

@T.prim_func
def aic_fault_e2e(
    x: T.Tensor((ROWS, 16, 16), T.float32),
    y: T.Tensor((ROWS, 16, 16), T.float32),
    z: T.Tensor((ROWS, 16, 16), T.float32),
):
    with T.Kernel(ROWS) as row, T.SimtVF(threads=128):
        for i in T.Parallel(256):
            z[row, i // 16, i % 16] = x[row, i // 16, i % 16] + y[row, i // 16, i % 16]


def matmul_fault(mixed):
    @T.prim_func
    def main(
        x: T.Tensor((ROWS, 16, 16), T.float32),
        y: T.Tensor((ROWS, 16, 16), T.float32),
        z: T.Tensor((ROWS, 16, 16), T.float32),
    ):
        with T.Kernel(ROWS) as row:
            T.set_hf32_mode(None)
            x_l1 = T.alloc_l1((16, 16), T.float32)
            y_l1 = T.alloc_l1((16, 16), T.float32)
            res = T.alloc_l0c((16, 16), T.float32)
            temp = T.alloc_shared((8, 16), T.float32)
            for k in T.Pipelined(1):
                T.copy(x[row, :, :], x_l1)
                T.copy(y[row, :, :], y_l1)
                T.gemm(x_l1, y_l1, res, transpose_B=True, clear_accum=True)
            if mixed:
                T.dual_copy(res, temp)
                T.dual_copy(temp, z[row, :, :])
            else:
                T.copy(res, z[row, :, :])
    return main


kernel = tilelang.compile(
    aic_fault_e2e if mode == "vector" else matmul_fault(mode == "mix"),
    out_idx=2, target=backend, execution_backend="tvm_ffi",
    pass_configs={"tl.ascend_exception_dump": True},
)
source = kernel.adapter.get_kernel_source()
assert "__tl_exception_dump_info" not in source and "ExceptionDumpInfo" not in source
if mode == "mix":
    if backend == "pto":
        assert 'mixed_kernel_section("cube")' in source
        assert 'mixed_kernel_section("vector")' in source
    else:
        assert "__mix__(1, 2)" in source
if mode != "vector":
    assert ("PTOGemmL1Template" if backend == "pto" else "ascend_gemm_l1") in source


def inputs(rows):
    index = np.arange(rows * 256, dtype=np.int32).reshape(rows, 16, 16)
    x = (((index * 3 + 7) % 17) - 8).astype(np.float32) * np.float32(0.25)
    y = (((index * 7 + 11) % 13) - 6).astype(np.float32) * np.float32(0.5)
    return x, y


# Reuse this compiled kernel at different lengths before the fault. This also
# installs the production callback and catches stale per-launch metadata.
for rows in (1, 3):
    normal_x, normal_y = inputs(rows)
    x = torch.from_numpy(normal_x).to("npu")
    y = torch.from_numpy(normal_y).to("npu")
    z = kernel(x, y)
    torch.npu.synchronize()
    golden = normal_x + normal_y if mode == "vector" else normal_x @ normal_y.swapaxes(-1, -2)
    np.testing.assert_array_equal(z.cpu().numpy(), golden)

x_expected, y_expected = inputs(fault_rows)
np.save(root / "expected_x.npy", x_expected)
np.save(root / "expected_y.npy", y_expected)
x = torch.from_numpy(x_expected).to("npu")
y = torch.from_numpy(y_expected).to("npu")
torch.npu.synchronize()

device_mod = kernel.artifact.device_mod
assert len(device_mod.functions) == 1
func = next(iter(device_mod.functions.values()))
name = str(func.attrs["global_symbol"])
metadata = [list(map(int, entry)) for entry in func.attrs["tl.ascend_exception_dump_tensors"]]
raw_args = [None] * len(func.params)
addresses = {"x": x.data_ptr(), "y": y.data_ptr(), "z": 0}
tensor_names = []
for pointer_index, elements_index, dtype, bits in metadata:
    tensor_name = str(func.params[pointer_index].name)
    assert tensor_name in addresses and dtype == 0 and bits == 32
    raw_args[pointer_index] = ctypes.c_void_p(addresses[tensor_name])
    raw_args[elements_index] = x_expected.size
    tensor_names.append(tensor_name)
for index, param in enumerate(func.params):
    if raw_args[index] is None:
        assert str(param.name) == "rows", param
        raw_args[index] = fault_rows
launch_tags = [str(tag) for tag in func.attrs.get("tirx.kernel_launch_params", [])]
for tag in launch_tags:
    if tag.startswith("blockIdx."):
        raw_args.append(fault_rows if tag == "blockIdx.x" else 1)
    elif tag == "tirx.use_dyn_shared_memory":
        # The fixed Mix epilogue owns an 8x16 float32 UB tile, as in its host call.
        raw_args.append(8 * 16 * 4 if mode == "mix" else 0)
    else:
        raise AssertionError(f"Unexpected launch tag: {tag}")

plan = {
    "kernel_name": name,
    "backend": "tvm_ffi",
    "target": backend,
    "mode": mode,
    "fault_rows": fault_rows,
    "elements_per_tensor": x_expected.size,
    "normal_rows": [1, 3],
    "device": torch.npu.get_device_name(0),
    "warmup_correct": True,
    "tensor_names": tensor_names,
    "null_tensor": "z",
    "metadata": metadata,
    "launch_tags": launch_tags,
}
(root / "plan.json").write_text(json.dumps(plan, indent=2))
(root / "kernel.asc").write_text(source)
print("ABOUT_TO_TRIGGER_REAL_AI_CORE_FAULT", name, flush=True)

# Bypass the host tensor validator only for this intentional NULL store. The
# production path still builds the real exception metadata and launch.
native = kernel.adapter.rt_mod.imports[0][name]
failure = None
stage = "launch"
try:
    native(*raw_args)
    stage = "synchronize"
    torch.npu.synchronize()
except Exception as error:
    failure = str(error)
    print("REAL_AI_CORE_EXCEPTION", stage, failure, flush=True)
assert failure is not None, "The intentional NULL output did not fault"
assert any(term in failure.lower() for term in ("vector core", "ai core", "aicore", "507035", "507015")), failure

# Keep input allocations alive while CANN's reporting thread invokes TileLang's
# callback and writes the dump. Never invoke the dump helper manually here.
deadline = time.monotonic() + 30
dump_files = []
while time.monotonic() < deadline:
    dump_files = list(Path(os.environ["ASCEND_DUMP_PATH"]).glob(
        f"extra-info/data-dump/*/{name}.custom.*"
    ))
    if dump_files and all(path.stat().st_size > 0 for path in dump_files):
        time.sleep(2)
        break
    time.sleep(0.25)
(root / "fault.json").write_text(json.dumps({
    "stage": stage, "exception": failure,
    "dump_files": [str(path) for path in dump_files],
}, indent=2))
print("FAULT_CHILD_FINISHED", len(dump_files), flush=True)
# The faulted ACL context is intentionally confined to this child process.
os._exit(0)
"""


@pytest.mark.skipif(
    os.environ.get("TILELANG_TEST_ASCEND_HW_EXCEPTION") != "1",
    reason="set TILELANG_TEST_ASCEND_HW_EXCEPTION=1 to trigger a real AI Core exception",
)
@pytest.mark.parametrize("backend", ["ascend", "pto"])
@pytest.mark.parametrize("mode", ["vector", "cube", "mix"])
@pytest.mark.parametrize("fault_rows", [2, 5])
def test_real_ai_core_exception_dump_roundtrip(tmp_path, mode, fault_rows, backend):
    """NULL output -> real CANN callback -> custom dump -> exact input bytes."""
    # Check recovery prerequisites before launching a faulting child process.
    ascend_home = os.environ.get("ASCEND_HOME_PATH")
    assert ascend_home, "CANN parser requires ASCEND_HOME_PATH to be set"
    parser = (Path(ascend_home) / "tools/msaicerr/msaicerr.py").resolve()
    assert parser.is_file(), f"CANN parser is missing: {parser}"
    root = tmp_path.resolve()
    child = root / "fault_child.py"
    child.write_text(_CHILD)
    (root / "dump").mkdir()
    env = os.environ.copy()
    env["TILELANG_HW_FAULT_DIR"] = str(root)
    env["TILELANG_HW_FAULT_MODE"] = mode
    env["TILELANG_HW_FAULT_BACKEND"] = backend
    env["TILELANG_HW_FAULT_ROWS"] = str(fault_rows)
    env["ASCEND_DUMP_PATH"] = str(root / "dump")
    env["ASCEND_DUMP_SCENE"] = "aic_err_brief_dump"
    env["PYTHONUNBUFFERED"] = "1"
    repo = Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, str(child)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    (root / "child.stdout.log").write_text(result.stdout)
    (root / "child.stderr.log").write_text(result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ABOUT_TO_TRIGGER_REAL_AI_CORE_FAULT" in result.stdout
    plan = json.loads((root / "plan.json").read_text())
    fault = json.loads((root / "fault.json").read_text())
    assert plan["warmup_correct"]
    assert plan["normal_rows"] == [1, 3] and plan["fault_rows"] == fault_rows
    assert fault["dump_files"], result.stdout + result.stderr
    evidence = (fault["exception"] + result.stdout + result.stderr).lower()
    assert any(term in evidence for term in ("vector core exception", "ai core exception", "aicore", "507035", "507015")), evidence

    # Exercise the installed CANN parser directly. This isolated run has one
    # dump; no production file-discovery or dtype-decoding wrapper is needed.
    assert len(fault["dump_files"]) == 1, fault["dump_files"]
    dump_file = Path(fault["dump_files"][0])
    parsed_dir = root / "parsed"
    parsed_dir.mkdir()
    parsed = subprocess.run(
        [sys.executable, str(parser), "-d", str(dump_file), "-out", str(parsed_dir)],
        cwd=parsed_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    (root / "parser.stdout.log").write_text(parsed.stdout)
    (root / "parser.stderr.log").write_text(parsed.stderr)
    assert parsed.returncode == 0, parsed.stdout + parsed.stderr
    names = [name for name in plan["tensor_names"] if name != plan["null_tensor"]]
    assert names == ["x", "y"]
    assert len([path for path in parsed_dir.rglob(f"{dump_file.name}.*") if path.suffix in (".bin", ".npy")]) == 2
    checks = []
    for index, name in enumerate(names):
        candidates = [path for path in parsed_dir.rglob(f"{dump_file.name}.input.{index}.float32.*") if path.suffix in (".bin", ".npy")]
        assert len(candidates) == 1, candidates
        tensor_file = candidates[0]
        expected = np.load(root / f"expected_{name}.npy", allow_pickle=False).reshape(-1)
        # The fixture is explicitly float32. Raw .bin has no dtype header;
        # .npy supplies its own shape and dtype. Both must preserve exact bits.
        recovered = (
            np.load(tensor_file, allow_pickle=False) if tensor_file.suffix == ".npy" else np.fromfile(tensor_file, dtype="<f4")
        ).reshape(-1)
        assert recovered.dtype == expected.dtype
        np.testing.assert_array_equal(recovered, expected)
        assert recovered.tobytes() == expected.tobytes()
        np.save(root / f"recovered_{name}.npy", recovered)
        checks.append(
            {
                "name": name,
                "elements": recovered.size,
                "bytes": recovered.nbytes,
                "dtype": str(recovered.dtype),
                "max_absolute_error": float(np.max(np.abs(recovered - expected))),
                "expected_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
                "recovered_sha256": hashlib.sha256(recovered.tobytes()).hexdigest(),
                "parsed_file": str(tensor_file),
            }
        )
    report = {"passed": True, "plan": plan, "fault": fault, "checks": checks}
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print("REAL_AI_CORE_DUMP_ROUNDTRIP_PASSED", root, flush=True)


@pytest.mark.parametrize("ascend_home", [None, "missing-cann"])
def test_missing_cann_parser_fails_before_fault_launch(monkeypatch, tmp_path, ascend_home):
    if ascend_home is None:
        monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    else:
        monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path / ascend_home))

    def unexpected_child(*args, **kwargs):
        pytest.fail("a hardware fault must not be launched without the CANN parser")

    monkeypatch.setattr(subprocess, "run", unexpected_child)
    with pytest.raises(AssertionError, match="CANN parser"):
        test_real_ai_core_exception_dump_roundtrip(tmp_path, "vector", 2, "ascend")
