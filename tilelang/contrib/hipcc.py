# pylint: disable=invalid-name
"""Utility to invoke hipcc compiler in the system"""
# File is copied from a modified version of hipcc.py to support
# compilation of HIP code with hipcc compiler
# Source Path:
# https://github1s.com/TileLang/tvm/blob/upstream/python/tvm/contrib/hipcc.py

from __future__ import annotations

import os
import subprocess
import tempfile

from tvm_tirx.ir.transform import PassContext
from tvm_tirx.support import utils
from tvm_tirx.target import Target

from tilelang.env import env

from .rocm import find_hipcc, find_rocm_path, get_rocm_arch

from .hip_resource_info import filter_and_record, hipcc_remark_flag


def py_str(x):
    return x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else str(x)


def _resolve_artifact_paths(temp, file_name, target_format, kernels_output_dir=None):
    if kernels_output_dir is None:
        return temp.relpath(f"{file_name}.cc"), temp.relpath(f"{file_name}.{target_format}")

    os.makedirs(kernels_output_dir, exist_ok=True)
    fd, temp_code = tempfile.mkstemp(prefix=f"{file_name}_", suffix=".cc", dir=kernels_output_dir)
    os.close(fd)
    file_stem, _ = os.path.splitext(os.path.basename(temp_code))
    temp_target = os.path.join(kernels_output_dir, f"{file_stem}.{target_format}")
    return temp_code, temp_target


def compile_hip(
    code,
    target_format="hsaco",
    arch=None,
    options=None,
    path_target=None,
    verbose=False,
    target: Target | None = None,
):
    """Compile HIP code with hipcc.

    Parameters
    ----------
    code : str
        The HIP code.

    target_format : str
        The target format of hipcc compiler.

    arch : str
        The AMD GPU architecture.

    options : str or list of str
        The additional options.

    path_target : str, optional
        Output file.

    Return
    ------
    hsaco : bytearray
        The bytearray of the hsaco
    """
    if arch is None:
        if target is not None and "mcpu" in target.attrs:
            arch = str(target.attrs["mcpu"])
        else:
            rocm_path = find_rocm_path()
            arch = get_rocm_arch(rocm_path)

    temp = utils.tempdir(keep_for_debug=not env.should_cleanup_temp_files())
    file_name = "my_kernel"
    if target_format not in ["hsaco"]:
        raise ValueError("target_format must be hsaco")
    pass_context = PassContext.current()
    kernels_output_dir = pass_context.config.get("hip.kernels_output_dir", None)
    temp_code, temp_target = _resolve_artifact_paths(temp, file_name, target_format, kernels_output_dir=kernels_output_dir)

    with open(temp_code, "w") as out_file:
        out_file.write(code)

    file_target = path_target if path_target else temp_target
    cmd = [find_hipcc()]
    cmd += ["-O3", "-c"]
    # Always include line info for better profiling and mapping
    cmd += ["-gline-tables-only"]
    if isinstance(arch, str):
        cmd += [f"--offload-arch={arch}"]
    if target_format == "hsaco":
        cmd += ["--genco"]
    if options:
        if isinstance(options, str):
            cmd += [options]
        elif isinstance(options, list):
            cmd += options
        else:
            raise ValueError("options must be str or list of str")

    # -Rpass-analysis=kernel-resource-usage prints per-kernel VGPR /
    # scratch / spill counts as clang remarks; tilelang parses + strips
    # them in `filter_and_record` so they don't drown autotune logs.
    cmd += [hipcc_remark_flag()]

    cmd += ["-o", file_target]
    cmd += [temp_code]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    (out, _) = proc.communicate()
    out_text = filter_and_record(py_str(out))
    if verbose:
        print(out_text)

    if proc.returncode != 0:
        msg = code
        msg += "\nCompilation error:\n"
        msg += out_text
        raise RuntimeError(msg)

    with open(file_target, "rb") as f:
        data = bytearray(f.read())
        if not data:
            raise RuntimeError("Compilation error: empty result is generated")
        return data
