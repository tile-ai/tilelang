import os

from tilelang.cache.kernel_cache import KernelCache
from tilelang.jit import JITKernel
from tilelang.jit.adapter.utils import is_cpu_target


class TVMFFIKernelCache(KernelCache):
    kernel_lib_path = "executable.so"

    @staticmethod
    def _get_export_kwargs(kernel: JITKernel) -> dict:
        host = kernel.artifact.target_host if kernel.artifact is not None else None
        if host is not None and is_cpu_target(host):
            base = KernelCache._get_source_compile_args()
        else:
            base = KernelCache._get_export_link_args()

        if not is_cpu_target(kernel.target):
            return base

        # export_library recompiles C kernels independently of the in-memory JIT.
        from tilelang.cpu.toolchain import get_compile_flags

        flags = get_compile_flags(kernel.target, kernel.pass_configs, execution_backend="tvm_ffi")
        if flags:
            return {**base, "options": [*base.get("options", ()), *flags]}
        return base

    @classmethod
    def _export_executable(cls, kernel: JITKernel, path: str):
        executable = kernel.adapter.get_exportable_executable()
        KernelCache._safe_write_executable(executable, path, export_kwargs=cls._get_export_kwargs(kernel))

    def _save_wrapper_kernel_code_to_disk(self, kernel: JITKernel, cache_path: str, verbose: bool = False):
        host_kernel_path = os.path.join(cache_path, self.host_kernel_path)
        if verbose:
            self.logger.debug(f"Saving wrapped kernel source code to file: {host_kernel_path}")
        KernelCache._safe_write_file(host_kernel_path, "w", lambda file: file.write(kernel.adapter.get_host_source()))

    def _save_so_cubin_to_disk(self, kernel: JITKernel, cache_path: str, verbose: bool = False):
        kernel_lib_path = os.path.join(cache_path, self.kernel_lib_path)
        if verbose:
            self.logger.debug(f"Saving kernel executable to file: {kernel_lib_path}")
        self._export_executable(kernel, kernel_lib_path)
