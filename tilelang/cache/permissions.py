"""Shared-cache POSIX permission helpers for SGID cache roots."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from tilelang.env import env


def is_within_dir(path: str | os.PathLike[str], root: str | os.PathLike[str]) -> bool:
    """Return True when *path* is equal to or nested beneath *root*."""
    abs_path = Path(os.path.abspath(path))
    abs_root = Path(os.path.abspath(root))
    if abs_path.is_relative_to(abs_root):
        return True
    return Path(os.path.realpath(path)).is_relative_to(Path(os.path.realpath(root)))


def shared_cache_dir_mode(write_root: str | os.PathLike[str] | None = None) -> int | None:
    """Return the mode for newly created shared-cache directories, or ``None``.

    Returns ``0o2755 | (root_mode & stat.S_IWGRP)`` when *write_root* carries the
    SGID bit. Returns ``None`` for private roots and filesystems without SGID.
    """
    root = env.get_cache_write_dir() if write_root is None else os.fspath(write_root)
    root_mode = os.stat(root).st_mode
    if not root_mode & stat.S_ISGID:
        return None
    return 0o2755 | (root_mode & stat.S_IWGRP)


def makedirs_shared(path: str | os.PathLike[str], mode: int | None) -> None:
    """Create *path* and missing parents, chmodding only newly created dirs."""
    path_str = os.fspath(path)
    if mode is None:
        os.makedirs(path_str, exist_ok=True)
        return
    path_str = os.path.abspath(path_str)
    if os.path.isdir(path_str):
        return
    parent = os.path.dirname(path_str)
    if parent and parent != path_str:
        makedirs_shared(parent, mode)
    try:
        os.mkdir(path_str)
    except FileExistsError:
        if not os.path.isdir(path_str):
            raise
    else:
        os.chmod(path_str, mode)


def legalize_shared_file(path: str | os.PathLike[str], write_root: str | os.PathLike[str] | None = None) -> None:
    """Make a newly created cache file group/other readable on an SGID root."""
    if shared_cache_dir_mode(write_root) is None:
        return
    mode = 0o755 if os.lstat(path).st_mode & 0o111 else 0o644
    os.chmod(path, mode)


def legalize_staged_entry(staging_path: str | os.PathLike[str], write_root: str | os.PathLike[str] | None = None) -> None:
    """Make a staged entry group/other readable before it is published.

    Only a group-shared cache (SGID on the writable cache root) is adjusted.
    Cache roots without SGID, including filesystems that do not support the
    bit (e.g. Windows), are left untouched and keep the normal umask-derived
    permissions. Only the entry directory carries the SGID bit: files get
    0o644 (or 0o755 when executable).
    """
    if shared_cache_dir_mode(write_root) is None:
        return
    staging_str = os.fspath(staging_path)
    os.chmod(staging_str, 0o2755)
    for entry in os.scandir(staging_str):
        if entry.is_file(follow_symlinks=False):
            mode = 0o755 if entry.stat(follow_symlinks=False).st_mode & 0o111 else 0o644
            os.chmod(entry.path, mode)
