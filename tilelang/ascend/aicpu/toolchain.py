"""CANN AI CPU device compilation and acl_host_args binary caching."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import tempfile

from tilelang.cache.ascend_binary_cache import AicpuBinaryCache
from tilelang.contrib.bisheng import normalize_options
from tilelang.env import TILELANG_TEMPLATE_PATH
from tilelang.transform import PassConfigKey

LAUNCH_ABI = "acl_host_args"
MODULE_FORMAT = AicpuBinaryCache.binary_format


def validate_options(options):
    options = normalize_options(options)
    for flag in options:
        if flag == "--cce-aicpu-launch-with-interface" or flag.startswith("--cce-aicpu-launch-with-interface="):
            raise ValueError("ascend_aicpu acl_host_args is incompatible with --cce-aicpu-launch-with-interface; remove this option")
        if flag.startswith(("--npu-arch", "--cce-aicpu-sysroot", "--cce-aicpu-toolkit-path")):
            raise ValueError(f"ascend_aicpu owns the target/toolchain option {flag!r}; use Target attributes")
        if flag in ("-o", "--output", "-x", "-c", "-shared", "--shared", "--cce-aicore-only", "--cce-aicpu-only", "--offload-device-only"):
            raise ValueError(f"ascend_aicpu owns the compiler output/language option {flag!r}")
    return options


def _cann_root():
    roots = [
        os.environ.get("ASCEND_HOME_PATH"),
        os.environ.get("ASCEND_TOOLKIT_HOME"),
        "/usr/local/Ascend/cann",
        "/usr/local/Ascend/ascend-toolkit/latest",
    ]
    for root in roots:
        if root and (Path(root) / "toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++").is_file():
            return Path(root).resolve()
    raise RuntimeError("AI CPU compilation requires CANN with the Bisheng and AArch64 HCC toolchains; source CANN set_env.sh")


@lru_cache(maxsize=1)
def toolchain_identity():
    root = _cann_root()
    compiler = root / "compiler/ccec_compiler/bin/bisheng"
    if not compiler.is_file():
        compiler = root / f"{platform.machine()}-linux/ccec_compiler/bin/bisheng"
    if not compiler.is_file():
        raise RuntimeError(f"CANN AI CPU Bisheng was not found under {root}")
    linker = root / "toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++"
    versions = {}
    for name, path in (("compiler", compiler), ("linker", linker)):
        result = subprocess.run([str(path), "--version"], capture_output=True, text=True, check=True, timeout=30)
        versions[name] = result.stdout + result.stderr
    files = [
        root / "asc/include/aicpu_api/aicpu_api.h",
        root / "compiler/version.info",
        root / "lib64/device/lib64/libaicpu_api.a",
        root / "lib64/device/lib64/libc_sec.so",
        root / "toolkit/toolchain/hcc/sysroot/usr/include/features.h",
        Path(__file__),
        Path(__file__).with_name("pipeline.py"),
        Path(__file__).with_name("backend.py"),
        Path(__file__).with_name("language.py"),
        Path(TILELANG_TEMPLATE_PATH) / "tl_templates/ascend/aicpu_abi.h",
    ]
    return {
        "abi": LAUNCH_ABI,
        "module_format": MODULE_FORMAT,
        "loading": "acl_cpu_kernel_mode_2",
        "root": str(root),
        "compiler": str(compiler.resolve()),
        "linker": str(linker.resolve()),
        "versions": versions,
        "headers": {str(p): sha256(p.read_bytes()).hexdigest() for p in files},
    }


def cache_fingerprint(target=None, pass_config=None, compile_flags=None):
    """Contribution to the outer JIT key, before it can skip device Build."""
    config = pass_config or {}
    validate_options(config.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS))
    validate_options(compile_flags)
    return sha256(json.dumps(toolchain_identity(), sort_keys=True).encode()).hexdigest()


def compile_aicpu(code, arg_bytes, target, pass_config=None):
    config = pass_config or {}
    flags = validate_options(config.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS))
    arch = str(target.attrs.get("arch", target.attrs.get("mcpu", "dav-3510")))
    if arch != "dav-3510":
        raise ValueError(f"ascend_aicpu is qualified for dav-3510 only, got {arch!r}")
    stamp = toolchain_identity()
    key = AicpuBinaryCache.make_key(
        code=code,
        target_kind=target.kind.name,
        target_arch=arch,
        compile_format=MODULE_FORMAT,
        arg_bytes=arg_bytes,
        options=flags,
        toolchain=stamp,
    )
    cached = AicpuBinaryCache.load(key, MODULE_FORMAT)
    if cached is not None:
        return cached
    root = _cann_root()
    hcc = root / "toolkit/toolchain/hcc"
    with tempfile.TemporaryDirectory(prefix="tilelang-aicpu-build-") as folder:
        work = Path(folder)
        source, obj, library = work / "kernel.aicpu", work / "kernel.o", work / "kernel.aibin"
        source.write_text(code)
        includes = []
        for version in sorted((hcc / "aarch64-target-linux-gnu/include/c++").iterdir(), reverse=True):
            for path in (version, version / "aarch64-target-linux-gnu", version / "backward"):
                if path.is_dir():
                    includes.extend(("-isystem", str(path)))
        commands = [
            [
                stamp["compiler"],
                "-x",
                "aicpu",
                "--cce-aicpu-only",
                "-c",
                "-std=c++17",
                "-fPIC",
                "-O2",
                "-fwrapv",
                "-fno-strict-aliasing",
                "-I" + str(root / "asc/include/aicpu_api"),
                "-I" + TILELANG_TEMPLATE_PATH,
                "--cce-aicpu-toolkit-path=" + str(hcc / "bin"),
                "--cce-aicpu-sysroot=" + str(hcc / "sysroot"),
                *includes,
                *flags,
                str(source),
                "-o",
                str(obj),
            ],
            [
                stamp["linker"],
                "--sysroot=" + str(hcc / "sysroot"),
                "-shared",
                "-Wl,--as-needed,-z,defs,-z,relro,-z,now",
                str(obj),
                "-L" + str(root / "lib64/device/lib64"),
                "-laicpu_api",
                "-lc_sec",
                "-o",
                str(library),
            ],
        ]
        for command in commands:
            result = subprocess.run(command, capture_output=True, text=True, timeout=300)
            if result.returncode:
                raise RuntimeError(f"AI CPU device build failed: {command}\n{result.stdout}\n{result.stderr}\nDevice source:\n{code}")
        blob = library.read_bytes()
    validate_artifact(blob, arg_bytes)
    AicpuBinaryCache.save(key, MODULE_FORMAT, blob)
    return blob


def validate_artifact(blob, arg_bytes=None):
    """Validate the AArch64 device ELF and its acl_host_args parameter contract."""
    if len(blob) < 64 or blob[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<HH", blob, 16) != (3, 183):
        raise ValueError("AI CPU artifact must be a little-endian AArch64 device ELF64 shared library")
    offset = struct.unpack_from("<Q", blob, 40)[0]
    entry_size, count, names_index = struct.unpack_from("<HHH", blob, 58)
    if entry_size != 64 or names_index >= count or offset + count * entry_size > len(blob):
        raise ValueError("AI CPU artifact has invalid ELF section metadata")

    def section(index):
        return struct.unpack_from("<IIQQQQIIQQ", blob, offset + index * entry_size)

    names = section(names_index)
    if names[4] + names[5] > len(blob):
        raise ValueError("AI CPU artifact has truncated ELF section names")
    table = blob[names[4] : names[4] + names[5]]
    for index in range(count):
        info = section(index)
        if info[0] >= len(table):
            raise ValueError("AI CPU artifact has invalid ELF section names")
        end = table.find(b"\0", info[0])
        if end < 0:
            raise ValueError("AI CPU artifact has unterminated ELF section names")
        name = table[info[0] : end]
        if name == b".tl_aicpu_abi":
            if info[1] != 1 or info[5] != 24 or info[4] + info[5] > len(blob):
                raise ValueError("AI CPU device ABI/argument layout mismatch")
            abi, size = struct.unpack_from("<16sQ", blob, info[4])
            if abi != b"acl_host_args".ljust(16, b"\0") or size == 0 or size % 8 or (arg_bytes is not None and size != arg_bytes):
                raise ValueError("AI CPU device ABI/argument layout mismatch")
            return
    raise ValueError("AI CPU device library is missing .tl_aicpu_abi; recompile the kernel")
