"""Cross-host cache for compiled device binaries, shared by backend caches."""

from __future__ import annotations

import contextlib
import errno
import functools
import json
import os
import shutil
import sys
import uuid
from hashlib import sha256
from typing import Any, ClassVar

from tilelang import __version__
from tilelang.cache.permissions import legalize_staged_entry, makedirs_shared, shared_cache_dir_mode
from tilelang.env import env


class BinaryCache:
    """Immutable, verified cache of raw device binaries keyed by content hash.

    Each key is an immutable directory containing metadata.json (format tag,
    payload size, sha256) and a raw kernel binary. Entries are staged privately
    and published with a single directory rename, so concurrent writers cannot
    observe partial entries and the first publication wins. Published entries
    are never modified or deleted: on 3FS, unlinking a binary can invalidate
    another reader's open fd, so corruption is reported as an error.

    Subclasses set ``cache_root_dir`` (directory under the version namespace),
    ``cache_format`` (metadata format tag) and ``binary_kind`` (backend name
    used in error messages), and provide their own ``make_key`` built on
    :meth:`_finalize_key`.
    """

    cache_root_dir: ClassVar[str]
    cache_format: ClassVar[str]
    binary_kind: ClassVar[str]

    @staticmethod
    def _sanitize_path_component(component: str) -> str:
        sanitized = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in component)
        sanitized = sanitized.strip("._-")
        return sanitized or "unknown"

    @staticmethod
    def _format_version_namespace(version: str) -> str:
        public, sep, local = version.partition("+")
        public = BinaryCache._sanitize_path_component(public)
        if not sep:
            return public
        local = "".join(ch if ch.isalnum() else "_" for ch in local).strip("_")
        return f"{public}_{local}" if local else public

    @classmethod
    def _get_namespace_root(cls, root: str) -> str:
        """Append the version namespace to a cache root."""
        version = cls._format_version_namespace(__version__)
        return os.path.join(root, version)

    @classmethod
    def _get_write_cache_root(cls) -> str:
        return os.path.join(cls._get_namespace_root(env.get_cache_write_dir()), cls.cache_root_dir)

    @classmethod
    def _get_staging_root(cls) -> str:
        return os.path.join(cls._get_namespace_root(env.get_cache_write_dir()), ".staging", cls.cache_root_dir)

    @staticmethod
    @functools.cache
    def _get_tilelang_lib_stamp() -> str | None:
        """Return a content hash for native TileLang libraries when requested."""
        import importlib

        lib_dirs: list[str] = []
        try:
            env_mod = importlib.import_module("tilelang.env")
            lib_dirs.extend(getattr(env_mod, "TL_LIBS", []) or [])
        except Exception:
            pass

        if sys.platform == "win32":
            lib_names = ["tvm_runtime.dll", "tvm_compiler.dll", "tvm_ffi.dll"]
        elif sys.platform == "darwin":
            lib_names = [
                "libtilelang.dylib",
                "libtilelang.so",
                "libtvm_runtime.dylib",
                "libtvm_compiler.dylib",
            ]
        else:
            lib_names = ["libtilelang.so", "libtvm_runtime.so", "libtvm_compiler.so"]

        stamps: list[str] = []
        seen_names: set[str] = set()
        for lib_dir in lib_dirs:
            for name in lib_names:
                if name in seen_names:
                    continue
                path = os.path.join(lib_dir, name)
                if os.path.exists(path):
                    file_hash = sha256()
                    with open(path, "rb") as f:
                        for chunk in iter(lambda: f.read(1 << 20), b""):
                            file_hash.update(chunk)
                    stamps.append(f"{name}:{file_hash.hexdigest()}")
                    seen_names.add(name)
        if stamps:
            return "|".join(stamps)
        return None

    @classmethod
    def _finalize_key(cls, key_data: dict[str, Any]) -> str:
        if env.should_use_kernel_cache_lib_stamp():
            lib_stamp = cls._get_tilelang_lib_stamp()
            if lib_stamp:
                key_data["tilelang_lib"] = lib_stamp
        key_string = json.dumps(key_data, sort_keys=True)
        return sha256(key_string.encode()).hexdigest()

    @classmethod
    def get_write_path(cls, key: str, compile_format: str) -> str:
        return os.path.join(cls._get_write_cache_root(), key, f"kernel.{compile_format}")

    @classmethod
    def load(cls, key: str, compile_format: str) -> bytes | None:
        if not env.is_cache_enabled():
            return None
        for root in env.get_cache_read_dirs():
            path = os.path.join(cls._get_namespace_root(root), cls.cache_root_dir, key, f"kernel.{compile_format}")
            data = cls._load_path(path)
            if data is not None:
                return data
        return None

    @classmethod
    def _load_path(cls, path: str) -> bytes | None:
        if not os.path.lexists(os.path.dirname(path)):
            return None
        with open(path, "rb") as f:
            data = f.read()
        with open(os.path.join(os.path.dirname(path), "metadata.json"), encoding="utf-8") as f:
            metadata = json.load(f)
        if not isinstance(metadata, dict) or metadata.get("format") != cls.cache_format:
            raise ValueError(f"Invalid binary cache metadata at {path}")

        payload_size = metadata.get("size")
        if type(payload_size) is not int or payload_size <= 0 or len(data) != payload_size:
            raise ValueError(f"Binary cache entry at {path} failed size verification")
        if sha256(data).hexdigest() != metadata.get("sha256"):
            raise ValueError(f"Binary cache entry at {path} failed checksum verification")
        return data

    @classmethod
    def save(cls, key: str, compile_format: str, data: bytes) -> None:
        if not data:
            raise ValueError(f"Cannot cache an empty {cls.binary_kind} binary")
        if not env.is_cache_enabled():
            return

        write_root = env.get_cache_write_dir()
        os.makedirs(write_root, exist_ok=True)
        shared_dir_mode = shared_cache_dir_mode(write_root)

        cache_root = cls._get_write_cache_root()
        makedirs_shared(cache_root, shared_dir_mode)
        path = cls.get_write_path(key, compile_format)
        cache_path = os.path.dirname(path)
        # Published directories are immutable. Invalid entries require offline
        # cleanup of the whole entry to avoid invalidating concurrent readers.
        if os.path.lexists(cache_path):
            return

        staging_root = cls._get_staging_root()
        makedirs_shared(staging_root, shared_dir_mode)
        staging_path = os.path.join(staging_root, f"{key}.{os.getpid()}.{uuid.uuid4().hex}")
        os.mkdir(staging_path)
        try:
            data = bytes(data)
            metadata = {"format": cls.cache_format, "size": len(data), "sha256": sha256(data).hexdigest()}
            with open(os.path.join(staging_path, os.path.basename(path)), "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            with open(os.path.join(staging_path, "metadata.json"), "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, sort_keys=True)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            # Shared caches: give the staged entry group-readable permissions
            # before it is published via rename.
            legalize_staged_entry(staging_path, write_root=write_root)
            cls._fsync_dir(staging_path)

            try:
                # Both roots live in the same namespace/filesystem. Rename
                # publishes both files together and cannot overwrite another
                # writer's nonempty directory: the first publication wins.
                os.rename(staging_path, cache_path)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
            else:
                cls._fsync_dir(cache_root)
                cls._fsync_dir(staging_root)
        finally:
            # Only remove this writer's private staging directory.
            shutil.rmtree(staging_path, ignore_errors=True)

    @staticmethod
    def _fsync_dir(path: str) -> None:
        """Best-effort durability barrier for the published directory entry."""
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            with contextlib.suppress(OSError):
                os.fsync(fd)
        finally:
            os.close(fd)
