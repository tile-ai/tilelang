from __future__ import annotations

from tilelang.backend.device_codegen import DeviceCodegen, global_func_device_codegen
from tilelang.backend.execution_backend import ExecutionBackendSpec
from tilelang import tvm
from tilelang.backend.host_codegen import HostCodegen, STANDARD_HOST_CODEGENS
from tilelang.backend.module import BackendModule, register_backend
from .pipeline import PIPELINE
from .toolchain import cache_fingerprint


def tilelang_callback_aicpu_compile(code, arg_bytes, target, pass_config=None):
    from .toolchain import compile_aicpu

    return bytearray(compile_aicpu(str(code), int(arg_bytes), target, pass_config))


def _host_codegen(kind):
    def build(mod, target):
        host = STANDARD_HOST_CODEGENS[kind].lower(mod, target)
        if any(func.attrs.get("tl.aicpu.workspace_scope", 0) for func in mod.functions.values()):
            host = tvm.ffi.get_global_func("tl.aicpu.wrap_workspace_host")(host)
        return host

    return HostCodegen(kind, build)


BACKEND = register_backend(
    BackendModule(
        name="ascend_aicpu",
        target_kinds=("ascend_aicpu",),
        pipelines={"ascend_aicpu": PIPELINE},
        device_codegens={
            "ascend_aicpu": DeviceCodegen(
                "ascend_aicpu",
                build=global_func_device_codegen("target.build.tilelang_ascend_aicpu"),
                build_without_compile=global_func_device_codegen("target.build.tilelang_ascend_aicpu_without_compile"),
            )
        },
        host_codegens={kind: _host_codegen(kind) for kind in STANDARD_HOST_CODEGENS},
        execution_backends=(
            ExecutionBackendSpec(
                "tvm_ffi",
                enable_host_codegen=True,
                enable_device_compile=True,
                supports_callee_allocated_outputs=True,
            ),
        ),
        callbacks={"tilelang_callback_aicpu_compile": tilelang_callback_aicpu_compile},
        cache_fingerprint=cache_fingerprint,
    )
)
