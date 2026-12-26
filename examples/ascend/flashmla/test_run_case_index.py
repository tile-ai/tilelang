"""CPU-only regression for FlashMLA runner --case index checks."""

import contextlib
import io
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

RUNNERS = (
    Path(__file__).with_name("run_prefill.py"),
    Path(__file__).with_name("run_decode.py"),
)


class CaseReached(Exception):
    """Raised when data generation is called, meaning the runner accepted this --case."""


def generate_data(*args):
    raise CaseReached


def noop(*args, **kwargs):
    pass


def module(name, **attrs):
    result = ModuleType(name)
    vars(result).update(attrs)
    return result


def runner_stubs():
    """Build module stubs that avoid NPU and FlashMLA dependencies, covering runner import and case-list construction."""
    torch_stub = module(
        "torch",
        __version__="stub",
        bfloat16=object(),
        device=lambda *args: "npu:0",
        npu=SimpleNamespace(current_device=lambda: 0, set_op_timeout_ms=noop, get_device_name=lambda _: "stub"),
        set_default_device=noop,
        set_default_dtype=noop,
        set_float32_matmul_precision=noop,
    )
    return {
        "torch": torch_stub,
        "torch_npu": module("torch_npu", __version__="stub"),
        "lib": module(
            "lib",
            TestParam=lambda *args, **kwargs: object(),
            RawTestParamForDecode=lambda *args, **kwargs: SimpleNamespace(to_test_param=lambda: object()),
            generate_testcase=generate_data,
            generate_testcase_for_decode=generate_data,
        ),
        "ref": module("ref"),
        "quant": module("quant", KVCacheLayout=SimpleNamespace(V41_FP8Sparse="fp8", V41_FP4Sparse="fp4")),
        "flash_mla": module("flash_mla"),
        "kernelkit": module("kernelkit"),
        "examples.ascend.flashmla.testing": module("examples.ascend.flashmla.testing", prepare_prefill=noop, prepare_decode=noop),
    }


def run_runner(runner, argv):
    """Run the runner entry with stub modules and return the captured stdout and stderr."""
    stdout = io.StringIO()
    stderr = io.StringIO()
    with (
        patch.dict(sys.modules, runner_stubs()),
        patch.object(sys, "argv", argv),
        patch.object(sys, "path", sys.path[:]),
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
        runpy.run_path(str(runner), run_name="__main__")
    return stdout.getvalue(), stderr.getvalue()


def smoke_argv(runner, output, case=None):
    argv = [str(runner), "--reference", str(output.parent), "--mode", "smoke", "--output", str(output)]
    if case is not None:
        argv.extend(["--case", str(case)])
    return argv


@pytest.mark.parametrize("runner", RUNNERS, ids=["prefill", "decode"])
def test_in_range_case_still_runs(runner):
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "results.json"
        with pytest.raises(CaseReached):
            run_runner(runner, smoke_argv(runner, output, case=0))
        assert not output.exists()


@pytest.mark.parametrize("runner", RUNNERS, ids=["prefill", "decode"])
@pytest.mark.parametrize("case", [-1, 99])
def test_out_of_range_case_exits_without_writing(runner, case):
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "results.json"
        sentinel = b'{"sentinel":"previous report"}\n'
        output.write_bytes(sentinel)
        with pytest.raises(SystemExit) as exited:
            run_runner(runner, smoke_argv(runner, output, case=case))
        assert exited.value.code == 2
        assert output.read_bytes() == sentinel


@pytest.mark.parametrize("runner", RUNNERS, ids=["prefill", "decode"])
def test_bench_rounds_validation_still_rejects_nonpositive(runner):
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "results.json"
        argv = [
            str(runner),
            "--reference",
            str(output.parent),
            "--mode",
            "bench",
            "--rounds",
            "0",
            "--output",
            str(output),
        ]
        with pytest.raises(SystemExit) as exited:
            run_runner(runner, argv)
        assert exited.value.code == 2
        assert not output.exists()
