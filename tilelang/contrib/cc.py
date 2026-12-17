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
"""Util to invoke C/C++ compilers in the system.

Delegates shared-library/executable/symbol helpers to ``tvm_tirx.support.cc``
while keeping TileLang-specific compiler discovery (Windows MSVC fallback,
``get_cplus_compiler``, ``is_darwin``) and a non-mutating ``cross_compiler``.
"""

from __future__ import annotations

import functools
import os
import platform
import sys

from tvm_tirx.support.cc import (
    create_executable,
    create_shared,
    create_staticlib,
    get_global_symbol_section_map,
    get_target_by_dump_machine,
)


def _py_str(x):
    return x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else str(x)


def _is_windows_like() -> bool:
    return sys.platform == "win32"


def get_cc():
    """Return the path to the default C/C++ compiler."""
    env_cxx = os.environ.get("CXX") or os.environ.get("CC")
    if env_cxx:
        return env_cxx

    if _is_windows_like():
        from tilelang.contrib.msvc import get_windows_compiler

        compiler, _kind = get_windows_compiler()
        return compiler

    cc_names = ["g++", "gcc", "clang++", "clang", "c++", "cc"]
    dirs_in_path = os.get_exec_path()
    for cc in cc_names:
        for d in dirs_in_path:
            cc_path = os.path.join(d, cc)
            if os.path.isfile(cc_path) and os.access(cc_path, os.X_OK):
                return cc_path
    return None


@functools.cache
def get_cplus_compiler():
    """Return the path to the default C++ compiler."""
    env_cxx = os.environ.get("CXX") or os.environ.get("CC")
    if env_cxx:
        return env_cxx

    if _is_windows_like():
        from tilelang.contrib.msvc import get_windows_compiler

        compiler, _kind = get_windows_compiler()
        return compiler

    cc_names = ["g++", "clang++", "c++"]
    dirs_in_path = os.get_exec_path()
    for cc in cc_names:
        for d in dirs_in_path:
            cc_path = os.path.join(d, cc)
            if os.path.isfile(cc_path) and os.access(cc_path, os.X_OK):
                return cc_path
    return None


def is_darwin() -> bool:
    return platform.system() == "Darwin"


def cross_compiler(compile_func, options=None, output_format=None, get_target_triple=None, add_files=None):
    """Create a cross compiler function without mutating ``options`` across calls."""
    base_options = [] if options is None else options
    kwargs = {}
    add_files = [] if add_files is None else add_files

    if isinstance(compile_func, str):
        kwargs = {"cc": compile_func}
        compile_func = create_shared

    def _fcompile(outputs, objects, options=None):
        all_options = list(base_options)
        if options is not None:
            all_options += options
        compile_func(outputs, objects + add_files, options=all_options, **kwargs)

    if not output_format and hasattr(compile_func, "output_format"):
        output_format = compile_func.output_format
    output_format = output_format if output_format else "so"

    if not get_target_triple and hasattr(compile_func, "get_target_triple"):
        get_target_triple = compile_func.get_target_triple

    _fcompile.output_format = output_format
    _fcompile.get_target_triple = get_target_triple
    return _fcompile


__all__ = [
    "create_executable",
    "create_shared",
    "create_staticlib",
    "cross_compiler",
    "get_cc",
    "get_cplus_compiler",
    "get_global_symbol_section_map",
    "get_target_by_dump_machine",
    "is_darwin",
]
