# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""Utility for ROCm backend"""

# ruff: noqa
import logging
import re
import shutil
import subprocess
import os
from os.path import join, exists

import tvm_ffi
import tvm_tirx
from tvm_tirx.support import utils

from .cc import _py_str

logger = logging.getLogger(__name__)


def find_lld(required=True):
    """Find ld.lld in system.

    Parameters
    ----------
    required : bool
        Whether it is required,
        runtime error will be raised if the compiler is required.

    Returns
    -------
    valid_list : list of str
        List of possible paths.

    Note
    ----
    This function will first search ld.lld that
    matches the major llvm version that built with tvm
    """
    lld_list = []
    major = tvm_tirx.codegen.llvm.version_major(allow_none=True)
    if major is not None:
        lld_list += [f"ld.lld-{major}.0"]
        lld_list += [f"ld.lld-{major}"]
    lld_list += ["ld.lld"]
    lld_list += [f"/opt/rocm/llvm/bin/{x}" for x in lld_list]
    valid_list = [utils.which(x) for x in lld_list]
    valid_list = [x for x in valid_list if x]
    if not valid_list and required:
        raise RuntimeError("cannot find ld.lld, candidates are: " + str(lld_list))
    return valid_list


def rocm_link(in_file, out_file, lld=None):
    """Link relocatable ELF object to shared ELF object using lld

    Parameters
    ----------
    in_file : str
        Input file name (relocatable ELF object file)

    out_file : str
        Output file name (shared ELF object file)

    lld : str, optional
        The lld linker, if not specified,
        we will try to guess the matched clang version.
    """

    # if our result has undefined symbols, it will fail to load
    # (hipModuleLoad/hipModuleLoadData), but with a somewhat opaque message
    # so we have ld.lld check this here.
    # If you get a complaint about missing symbols you might want to check the
    # list of bitcode files below.
    args = [
        lld if lld is not None else find_lld()[0],
        "--no-undefined",
        "-shared",
        in_file,
        "-o",
        out_file,
    ]
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (out, _) = proc.communicate()

    if proc.returncode != 0:
        msg = "Linking error using ld.lld:\n"
        msg += _py_str(out)
        raise RuntimeError(msg)


def callback_rocm_link(obj_bin):
    """Links object file generated from LLVM to HSA Code Object

    Parameters
    ----------
    obj_bin : bytearray
        The object file

    Return
    ------
    cobj_bin : bytearray
        The HSA Code Object
    """
    tmp_dir = utils.tempdir()
    tmp_obj = tmp_dir.relpath("rocm_kernel.o")
    tmp_cobj = tmp_dir.relpath("rocm_kernel.co")
    with open(tmp_obj, "wb") as out_file:
        out_file.write(bytes(obj_bin))
    rocm_link(tmp_obj, tmp_cobj)
    cobj_bin = bytearray(open(tmp_cobj, "rb").read())
    return cobj_bin


def callback_rocm_bitcode_path(rocdl_dir=None):
    """Utility function to find ROCm device library bitcodes

    Parameters
    ----------
    rocdl_dir : str
        The path to rocm library directory
        The default value is the standard location
    """
    # seems link order matters.

    if rocdl_dir is None:
        if exists("/opt/rocm/amdgcn/bitcode/"):
            rocdl_dir = "/opt/rocm/amdgcn/bitcode/"  # starting with rocm 3.9
        else:
            rocdl_dir = "/opt/rocm/lib/"  # until rocm 3.8

    bitcode_names = [
        "oclc_daz_opt_on",
        "ocml",
        "irif",  # this does not exist in rocm 3.9, drop eventually
        "oclc_correctly_rounded_sqrt_off",
        "oclc_correctly_rounded_sqrt_on",
        "oclc_daz_opt_off",
        "oclc_finite_only_off",
        "oclc_finite_only_on",
        # todo (t-vi): an alternative might be to scan for the
        "oclc_isa_version_803",
        "oclc_isa_version_900",  # isa version files (if the linker throws out
        "oclc_isa_version_906",  # the unneeded ones or we filter for the arch we need)
        "oclc_isa_version_1030",
        "oclc_unsafe_math_off",
        "oclc_unsafe_math_on",
        "oclc_wavefrontsize64_on",
        "oclc_abi_version_500",
    ]

    bitcode_files = []
    for n in bitcode_names:
        p = join(rocdl_dir, n + ".bc")  # rocm >= 3.9
        if not exists(p):  # rocm <= 3.8
            p = join(rocdl_dir, n + ".amdgcn.bc")
        if exists(p):
            bitcode_files.append(p)
        elif "isa_version" not in n and n not in {"irif"}:
            raise RuntimeError("could not find bitcode " + n)

    return tvm_ffi.convert(bitcode_files)


def parse_compute_version(compute_version):
    """Parse compute capability string to divide major and minor version

    Parameters
    ----------
    compute_version : str
        compute capability of a GPU (e.g. "6.0")

    Returns
    -------
    major : int
        major version number
    minor : int
        minor version number
    """
    split_ver = compute_version.split(".")
    try:
        major = int(split_ver[0])
        minor = int(split_ver[1])
        return major, minor
    except (IndexError, ValueError) as err:
        # pylint: disable=raise-missing-from
        raise RuntimeError("Compute version parsing error: " + str(err))


MFMA_ARCHS = ("gfx908", "gfx90a", "gfx940", "gfx941", "gfx942", "gfx950")


def have_matrixcore(compute_version=None):
    """Whether the GPU has MFMA matrix cores (CDNA: gfx908, gfx90a, gfx94x, gfx950).

    RDNA GPUs (compute version 10.x-12.x) have WMMA instead of MFMA, and MFMA
    code must not be run on them.

    Parameters
    ----------
    compute_version : str, optional
        compute capability of a GPU (e.g. "9.4").

    Returns
    -------
    have_matrixcore : bool
        True if MFMA matrix cores are available, False otherwise
    """
    if compute_version is None:
        if tvm_tirx.rocm(0).exist:
            compute_version = tvm_tirx.rocm(0).compute_version
        else:
            raise RuntimeError("No ROCm runtime found")
    major, _ = parse_compute_version(compute_version)
    if major != 9:
        return False  # GCN <= 8.x: no matrix cores; RDNA 10.x-12.x: WMMA, not MFMA
    try:
        arch = get_rocm_arch()
    except Exception:  # pylint: disable=broad-except
        return True
    return arch in MFMA_ARCHS


@tvm_ffi.register_global_func("tl.rocm_get_arch")
def get_rocm_arch(rocm_path="/opt/rocm"):
    """Utility function to get the AMD GPU architecture

    Parameters
    ----------
    rocm_path : str
        The path to rocm installation directory

    Returns
    -------
    gpu_arch : str
        The AMD GPU architecture
    """
    gpu_arch = "gfx900"

    def _arch_from_rocminfo(prefix):
        if not prefix:
            return None
        rocminfo = os.path.join(prefix, "bin", "rocminfo")
        if not os.path.exists(rocminfo):
            return None
        try:
            # Bound the probe: a hung rocminfo (e.g. stuck GPU discovery) must
            # not block arch detection before the torch/gfx900 fallbacks.
            output = subprocess.check_output([rocminfo], timeout=10).decode("utf-8")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            return None
        match = re.search(r"Name:\s+(gfx\d+[a-zA-Z]*)", output)
        return match.group(1) if match else None

    # Try the caller-provided prefix first (default /opt/rocm, as on a classic
    # system install). If ROCm is not under that prefix -- e.g. a pip-packaged
    # ROCm SDK (rocm-sdk / _rocm_sdk_devel) with no /opt/rocm -- re-locate the
    # toolchain via find_rocm_path(), which honors ROCM_PATH and hipcc on PATH.
    arch = _arch_from_rocminfo(rocm_path)
    if arch is None:
        try:
            arch = _arch_from_rocminfo(find_rocm_path())
        except RuntimeError:
            arch = None
    if arch is not None:
        return arch

    # Last resort before the hard-coded default: ask the runtime through torch,
    # which reports gcnArchName even for pip-SDK installs that ship no rocminfo
    # under a conventional prefix.
    try:
        from tilelang.rocm.target import _detect_rocm_arch

        torch_arch = _detect_rocm_arch()
        if torch_arch:
            return torch_arch
    except Exception:
        pass

    print("ROCm not detected, using default gfx900")
    return gpu_arch


# Well-known ROCm install prefix used as the last-resort hipcc candidate.
# Module-level so tests can point it at a scratch toolchain.
DEFAULT_ROCM_PATH = "/opt/rocm"


def _hipcc_toolchain_prefix(hipcc_path):
    """Return the toolchain prefix a hipcc binary belongs to ({prefix}/bin/hipcc)."""
    return os.path.dirname(os.path.dirname(os.path.realpath(hipcc_path)))


def _hip_headers_exist(prefix):
    """Whether a toolchain prefix carries the public HIP headers."""
    return exists(join(prefix, "include", "hip", "hip_runtime.h"))


def _which_all(cmd):
    """All resolutions of ``cmd`` across PATH entries, in PATH order."""
    results = []
    for path_dir in os.environ.get("PATH", "").split(os.pathsep):
        if not path_dir:
            continue
        found = shutil.which(cmd, path=path_dir)
        if found:
            results.append(found)
    return results


_warned_incomplete_hipcc = set()


def find_hipcc():
    """Resolve the hipcc executable to invoke for JIT compilation.

    Resolution order:
        1. ``$ROCM_PATH/bin/hipcc`` -- an explicit ROCM_PATH is honored as-is.
        2. every ``hipcc`` on PATH, in PATH order.
        3. ``/opt/rocm/bin/hipcc``.

    Candidates from 2 and 3 are only accepted when their toolchain prefix
    carries the public HIP headers (``include/hip/hip_runtime.h``). Partial
    toolchains without headers exist in the wild (e.g. the preview compiler
    that some ROCm 7 installs prepend to PATH) and fail on any TileLang
    kernel; skipping them lets a complete sibling install win. If no
    candidate validates, the first existing one is returned so the compiler
    can report its own error.

    Returns
    -------
    path : str
        Path to the hipcc executable.
    """
    rocm_path = os.environ.get("ROCM_PATH")
    if rocm_path:
        explicit = join(rocm_path, "bin", "hipcc")
        if exists(explicit):
            return explicit

    candidates = _which_all("hipcc") + [join(DEFAULT_ROCM_PATH, "bin", "hipcc")]
    candidates = [c for c in dict.fromkeys(candidates) if exists(c)]
    for candidate in candidates:
        prefix = _hipcc_toolchain_prefix(candidate)
        if _hip_headers_exist(prefix):
            return candidate
        if candidate not in _warned_incomplete_hipcc:
            _warned_incomplete_hipcc.add(candidate)
            logger.warning(
                "Skipping hipcc at %s: no HIP headers under %s (incomplete HIP toolchain); trying the next candidate. Set ROCM_PATH to override.",
                candidate,
                prefix,
            )
    if candidates:
        return candidates[0]
    raise RuntimeError("Cannot find hipcc. Install ROCm or set ROCM_PATH to a ROCm SDK containing bin/hipcc.")


def find_rocm_path():
    """Utility function to find ROCm path

    Returns
    -------
    path : str
        Path to ROCm root.
    """
    if "ROCM_PATH" in os.environ:
        return os.environ["ROCM_PATH"]
    try:
        hipcc = find_hipcc()
    except RuntimeError:
        hipcc = None
    if hipcc is not None:
        return _hipcc_toolchain_prefix(hipcc)
    if os.path.exists(os.path.join(DEFAULT_ROCM_PATH, "bin/hipcc")):
        return DEFAULT_ROCM_PATH
    raise RuntimeError("Cannot find ROCm path")
