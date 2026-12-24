"""Regression tests for shared cache entry permissions (CPU-only, no GPU)."""

import contextlib
import os
import stat
from pathlib import Path

import pytest

import tilelang
from tilelang import env, tvm
from tilelang.autotuner import AutoTuner
from tilelang.autotuner.param import (
    BEST_CONFIG_PATH,
    DEVICE_KERNEL_PATH,
    FUNCTION_PATH,
    HOST_KERNEL_PATH,
    KERNEL_LIB_PATH,
    LATENCY_PATH,
    OUT_IDX_PATH,
    PARAMS_PATH,
    AutotuneResult,
)
from tilelang.cache.ascend_binary_cache import AscendBinaryCache, PTOBinaryCache
from tilelang.cache.cuda_binary_cache import CUDABinaryCache
from tilelang.cache.kernel_cache import KernelCache
from tilelang.cache.permissions import legalize_staged_entry
from tilelang.engine.param import KernelParam
from tilelang.jit.adapter.cutedsl.adapter import CuTeDSLKernelAdapter
from tilelang.language.eager.utils import disk_compile

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX permission bits")


class _FakeKernel:
    def __init__(self, libpath, execution_backend: str = "cython"):
        self.execution_backend = execution_backend
        self.adapter = type(
            "_Adapter",
            (),
            {
                "libpath": libpath,
                "get_kernel_source": lambda self: "// host",
                "get_host_source": lambda self: "// host",
            },
        )()
        self.kernel_source = "// device kernel"
        self.params = [KernelParam(tvm.DataType("float32"), [4])]


def _fake_func():
    return None


def _require_umask_support(tmp_path: Path) -> None:
    probe = tmp_path / "umask_probe"
    with _umask(0o077):
        probe.mkdir()
    if _mode(probe) != 0o700:
        pytest.skip("filesystem does not honor umask")


@contextlib.contextmanager
def _umask(mask: int):
    previous = os.umask(mask)
    try:
        yield
    finally:
        os.umask(previous)


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    """Point TILELANG_CACHE_DIR at a fresh root; ``shared`` toggles the SGID bit."""

    def make(shared: bool = True, mode: int = 0o2755, name: str = "cache") -> Path:
        root = tmp_path / name
        root.mkdir()
        if shared:
            root.chmod(mode)
            # Skip (instead of failing) on filesystems without POSIX mode/SGID
            # support, e.g. vfat or some network mounts.
            if _mode(root) != mode or not os.stat(root).st_mode & stat.S_ISGID:
                pytest.skip("filesystem does not support POSIX modes with SGID")
        monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(root))
        monkeypatch.setattr(env, "TILELANG_DISABLE_CACHE", "0")
        tilelang.enable_cache()
        return root

    return make


def _save(cache: KernelCache, key: str, tmp_path: Path) -> None:
    lib = tmp_path / f"{key}.so"
    lib.write_bytes(b"fake-so")
    with _umask(0o077):
        cache._save_kernel_to_disk(key, _FakeKernel(str(lib)))


@pytest.mark.parametrize("root_mode", [0o2755, 0o2775], ids=["2755", "2775"])
def test_shared_root_publishes_group_accessible_entry(cache_root, tmp_path, monkeypatch, root_mode):
    root = cache_root(shared=True, mode=root_mode)
    with _umask(0o077):
        cache = KernelCache()
        KernelCache._create_dirs()
        _save(cache, "k", tmp_path)

    namespace_root = Path(cache._get_namespace_root(str(root)))
    for directory in (
        namespace_root.parent,
        namespace_root,
        Path(cache._get_write_cache_root()),
        Path(cache._get_staging_root()),
    ):
        assert _mode(directory) == root_mode
        assert os.stat(directory).st_mode & stat.S_ISGID

    # Existing intermediate directories must not be re-chmodded by later writers
    # (which would fail with EPERM when owned by another group member).
    chmodded = []
    real_chmod = os.chmod
    monkeypatch.setattr(os, "chmod", lambda path, mode, *a, **kw: (chmodded.append(Path(path)), real_chmod(path, mode, *a, **kw))[1])
    KernelCache._create_dirs()
    assert chmodded == []
    monkeypatch.setattr(os, "chmod", real_chmod)

    entry = Path(cache._get_write_cache_path("k"))
    assert _mode(entry) == 0o2755
    assert os.stat(entry).st_mode & stat.S_ISGID
    for name in (
        cache.device_kernel_path,
        cache.host_kernel_path,
        cache.kernel_lib_path,
        cache.params_path,
        cache.manifest_path,
    ):
        file_path = entry / name
        assert _mode(file_path) == 0o644
        assert not os.stat(file_path).st_mode & stat.S_ISGID

    staged_exec = tmp_path / "staged_exec"
    staged_exec.mkdir()
    exec_file = staged_exec / "executable.so"
    with _umask(0o077):
        exec_file.write_bytes(b"fake-exec")
        exec_file.chmod(0o700)
        legalize_staged_entry(str(staged_exec))
    assert _mode(exec_file) == 0o755


def test_shared_multi_root_uses_write_dir(cache_root, tmp_path, monkeypatch):
    shared_write = cache_root(shared=True, mode=0o2775, name="shared_write")
    readonly_fallback = tmp_path / "readonly_fallback"
    readonly_fallback.mkdir(mode=0o700)
    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", f"{shared_write}{os.pathsep}{readonly_fallback}")

    cache = KernelCache()
    _save(cache, "multi", tmp_path)

    entry = Path(cache._get_write_cache_path("multi"))
    assert entry.is_relative_to(shared_write)
    assert _mode(entry) == 0o2755
    assert _mode(entry / cache.kernel_lib_path) == 0o644
    assert list(readonly_fallback.iterdir()) == []


def test_private_root_keeps_umask_permissions(cache_root, tmp_path):
    _require_umask_support(tmp_path)

    root = cache_root(shared=False)
    with _umask(0o077):
        cache = KernelCache()
        KernelCache._create_dirs()
        _save(cache, "k", tmp_path)

    namespace_root = Path(cache._get_namespace_root(str(root)))
    assert _mode(namespace_root) == 0o700
    entry = Path(cache._get_write_cache_path("k"))
    assert _mode(entry) == 0o700
    assert _mode(entry / cache.kernel_lib_path) == 0o600
    assert not os.stat(entry).st_mode & stat.S_ISGID


@pytest.mark.parametrize("root_mode", [0o2755, 0o2775], ids=["2755", "2775"])
def test_binary_cache_shared_root_publishes_group_accessible_entry(cache_root, monkeypatch, root_mode):
    root = cache_root(shared=True, mode=root_mode)
    caches = [
        (AscendBinaryCache, "aibin", b"fake-ascend-elf"),
        (PTOBinaryCache, "aibin", b"fake-pto-elf"),
        (CUDABinaryCache, "cubin", b"fake-cuda-cubin"),
    ]

    with _umask(0o077):
        AscendBinaryCache.save("k1", "aibin", b"fake-ascend-elf")

    version_root = Path(AscendBinaryCache._get_namespace_root(str(root)))
    shared_staging_parent = version_root / ".staging"
    for directory in (
        version_root,
        Path(AscendBinaryCache._get_write_cache_root()),
        shared_staging_parent,
        Path(AscendBinaryCache._get_staging_root()),
    ):
        assert _mode(directory) == root_mode
        assert os.stat(directory).st_mode & stat.S_ISGID

    # Sibling binary caches and subsequent saves must not re-chmod existing
    # intermediate directories (which may be owned by another group member).
    chmodded = []
    real_chmod = os.chmod
    monkeypatch.setattr(os, "chmod", lambda path, mode, *a, **kw: (chmodded.append(Path(path)), real_chmod(path, mode, *a, **kw))[1])
    with _umask(0o077):
        for cache_cls, compile_format, payload in caches:
            cache_cls.save("k2", compile_format, payload)
    monkeypatch.setattr(os, "chmod", real_chmod)

    existing_ascend_dirs = {
        version_root,
        shared_staging_parent,
        Path(AscendBinaryCache._get_write_cache_root()),
        Path(AscendBinaryCache._get_staging_root()),
    }
    assert existing_ascend_dirs.isdisjoint(chmodded)

    for cache_cls, compile_format, _ in caches:
        for directory in (
            Path(cache_cls._get_write_cache_root()),
            Path(cache_cls._get_staging_root()),
        ):
            assert _mode(directory) == root_mode
            assert os.stat(directory).st_mode & stat.S_ISGID
        binary_path = Path(cache_cls.get_write_path("k2", compile_format))
        entry = binary_path.parent
        assert _mode(entry) == 0o2755
        assert os.stat(entry).st_mode & stat.S_ISGID
        for file_path in (binary_path, entry / "metadata.json"):
            assert _mode(file_path) == 0o644
            assert not os.stat(file_path).st_mode & stat.S_ISGID


def test_binary_cache_shared_multi_root_and_private_root(cache_root, tmp_path, monkeypatch):
    _require_umask_support(tmp_path)

    shared_write = cache_root(shared=True, mode=0o2775, name="shared_write")
    readonly_fallback = tmp_path / "readonly_fallback"
    readonly_fallback.mkdir(mode=0o700)
    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", f"{shared_write}{os.pathsep}{readonly_fallback}")

    with _umask(0o077):
        AscendBinaryCache.save("multi", "aibin", b"fake-aibin")

    binary_path = Path(AscendBinaryCache.get_write_path("multi", "aibin"))
    assert binary_path.is_relative_to(shared_write)
    assert _mode(binary_path.parent) == 0o2755
    assert _mode(binary_path) == 0o644
    assert list(readonly_fallback.iterdir()) == []

    private_root = cache_root(shared=False, name="private_binary")
    with _umask(0o077):
        AscendBinaryCache.save("priv", "aibin", b"fake-aibin")

    private_binary = Path(AscendBinaryCache.get_write_path("priv", "aibin"))
    assert _mode(Path(AscendBinaryCache._get_namespace_root(str(private_root)))) == 0o700
    assert _mode(Path(AscendBinaryCache._get_write_cache_root())) == 0o700
    assert _mode(Path(AscendBinaryCache._get_staging_root())) == 0o700
    assert _mode(private_binary.parent) == 0o700
    assert _mode(private_binary) == 0o600
    assert not os.stat(private_binary.parent).st_mode & stat.S_ISGID


def _make_autotune_result(tmp_path: Path, name: str = "kernel_lib.so") -> AutotuneResult:
    lib = tmp_path / name
    lib.write_bytes(b"fake-so")
    _fake_func.attrs = None
    return AutotuneResult(
        latency=1.0,
        config={"threads": 128},
        ref_latency=2.0,
        libcode="// libcode",
        func=_fake_func,
        kernel=_FakeKernel(str(lib)),
    )


@pytest.mark.parametrize("root_mode", [0o2755, 0o2775], ids=["2755", "2775"])
def test_autotune_shared_root_publishes_group_accessible_entry(cache_root, tmp_path, monkeypatch, root_mode):
    cache_root(shared=True, mode=root_mode)
    tuner = AutoTuner(_fake_func, configs=[])
    result = _make_autotune_result(tmp_path)

    with _umask(0o077):
        result.save_to_disk(tuner.write_cache_dir / "k1")

    autotuner_dir = tuner.write_cache_dir
    namespace_root = autotuner_dir.parent
    staging_root = namespace_root / ".staging"
    for directory in (namespace_root.parent, namespace_root, autotuner_dir, staging_root):
        assert _mode(directory) == root_mode
        assert os.stat(directory).st_mode & stat.S_ISGID

    chmodded = []
    real_chmod = os.chmod
    monkeypatch.setattr(os, "chmod", lambda path, mode, *a, **kw: (chmodded.append(Path(path)), real_chmod(path, mode, *a, **kw))[1])
    with _umask(0o077):
        result.save_to_disk(tuner.write_cache_dir / "k2")
    monkeypatch.setattr(os, "chmod", real_chmod)

    assert {namespace_root.parent, namespace_root, autotuner_dir, staging_root}.isdisjoint(chmodded)

    entry = autotuner_dir / "k1"
    assert _mode(entry) == 0o2755
    assert os.stat(entry).st_mode & stat.S_ISGID
    for name in (
        BEST_CONFIG_PATH,
        FUNCTION_PATH,
        OUT_IDX_PATH,
        LATENCY_PATH,
        DEVICE_KERNEL_PATH,
        HOST_KERNEL_PATH,
        KERNEL_LIB_PATH,
        PARAMS_PATH,
    ):
        file_path = entry / name
        assert _mode(file_path) == 0o644
        assert not os.stat(file_path).st_mode & stat.S_ISGID


def test_autotune_private_and_external_paths_keep_umask_permissions(cache_root, tmp_path):
    _require_umask_support(tmp_path)

    private_root = cache_root(shared=False, name="private_autotune")
    tuner = AutoTuner(_fake_func, configs=[])
    result = _make_autotune_result(tmp_path)

    with _umask(0o077):
        result.save_to_disk(tuner.write_cache_dir / "priv")

    assert _mode(tuner.write_cache_dir) == 0o700
    assert _mode(tuner.write_cache_dir / "priv") == 0o700
    assert _mode(tuner.write_cache_dir / "priv" / BEST_CONFIG_PATH) == 0o600
    assert not os.stat(tuner.write_cache_dir / "priv").st_mode & stat.S_ISGID

    # Saving to a path outside TILELANG_CACHE_DIR must not inherit the SGID
    # root's shared permissions.
    cache_root(shared=True, mode=0o2775, name="shared_autotune")
    external_entry = tmp_path / "external_root" / "ns" / "autotuner" / "ext"
    with _umask(0o077):
        result.save_to_disk(external_entry)

    assert _mode(external_entry) == 0o700
    assert _mode(external_entry / BEST_CONFIG_PATH) == 0o600
    assert not os.stat(external_entry).st_mode & stat.S_ISGID
    assert private_root.is_dir()


def test_cutedsl_deferred_cubin_inherits_shared_cache_permissions(cache_root, tmp_path):
    _require_umask_support(tmp_path)

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src_py = src_dir / "mod.py"
    src_py.write_text("# mod")
    (src_dir / "mod.cubin").write_bytes(b"fake-cubin")

    shared_root = cache_root(shared=True, mode=0o2775, name="shared_cutedsl")
    shared_entry = shared_root / "entry"
    shared_entry.mkdir()
    adapter = CuTeDSLKernelAdapter.__new__(CuTeDSLKernelAdapter)
    adapter.libpath = str(src_py)
    adapter._cache_path = str(shared_entry)
    with _umask(0o077):
        adapter._save_cubin_to_cache_if_needed()

    shared_cubin = shared_entry / "kernel.cubin"
    assert shared_cubin.read_bytes() == b"fake-cubin"
    assert _mode(shared_cubin) == 0o644
    assert not os.stat(shared_cubin).st_mode & stat.S_ISGID

    private_root = cache_root(shared=False, name="private_cutedsl")
    private_entry = private_root / "entry"
    private_entry.mkdir()
    private_adapter = CuTeDSLKernelAdapter.__new__(CuTeDSLKernelAdapter)
    private_adapter.libpath = str(src_py)
    private_adapter._cache_path = str(private_entry)
    with _umask(0o077):
        private_adapter._save_cubin_to_cache_if_needed()

    private_cubin = private_entry / "kernel.cubin"
    assert private_cubin.read_bytes() == b"fake-cubin"
    assert _mode(private_cubin) == 0o600


@pytest.mark.parametrize("root_mode", [0o2755, 0o2775], ids=["2755", "2775"])
def test_eager_disk_compile_shared_root_permissions(cache_root, monkeypatch, root_mode):
    root = cache_root(shared=True, mode=root_mode)
    with _umask(0o077):
        code = disk_compile("value = 42", "example")

    namespace = {}
    exec(code, namespace)
    assert namespace["value"] == 42

    py_cache = root / "py-cache"
    assert _mode(py_cache) == root_mode
    assert os.stat(py_cache).st_mode & stat.S_ISGID
    [py_file] = list(py_cache.glob("example.*.py"))
    assert _mode(py_file) == 0o644
    assert not os.stat(py_file).st_mode & stat.S_ISGID

    # Re-compiling the same source must succeed when the cached file is
    # read-only (e.g. owned by another group member) and must not re-chmod
    # py-cache.
    py_file.chmod(0o444)
    chmodded = []
    real_chmod = os.chmod
    monkeypatch.setattr(os, "chmod", lambda path, mode, *a, **kw: (chmodded.append(Path(path)), real_chmod(path, mode, *a, **kw))[1])
    try:
        with _umask(0o077):
            code2 = disk_compile("value = 42", "example")
    finally:
        monkeypatch.setattr(os, "chmod", real_chmod)
        py_file.chmod(0o644)

    namespace2 = {}
    exec(code2, namespace2)
    assert namespace2["value"] == 42
    assert chmodded == []


def test_eager_disk_compile_private_root_keeps_umask_permissions(cache_root, tmp_path):
    _require_umask_support(tmp_path)

    root = cache_root(shared=False, name="private_py_cache")
    with _umask(0o077):
        disk_compile("value = 7", "example")

    py_cache = root / "py-cache"
    assert _mode(py_cache) == 0o700
    [py_file] = list(py_cache.glob("example.*.py"))
    assert _mode(py_file) == 0o600
    assert not os.stat(py_cache).st_mode & stat.S_ISGID
