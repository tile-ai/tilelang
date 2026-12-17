from __future__ import annotations

from tilelang.backend.device_codegen import global_func_device_codegen


build_metal = global_func_device_codegen("target.build.tilelang_metal")
build_metal_without_compile = global_func_device_codegen("target.build.tilelang_metal_without_compile")
