from __future__ import annotations
from dataclasses import dataclass
import logging
import tvm_ffi
import tvm_tirx
from tvm_tirx import ir, tirx
from tilelang.language.dtypes import get_tvm_dtype

# Configuration for different hardware architectures.
# Each entry contains: (cores per SM, default clock (GHz), FLOPs per cycle, max SM count)
ARCH_CONFIGS = {"80": (128, 1.41, 2, 108), "86": (128, 1.70, 2, 84), "89": (128, 2.52, 2, 128)}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceInfo:
    """Minimal hardware descriptor consumed by :class:`Analyzer`."""

    compute_capability: str
    bandwidth: tuple[int, int] = (750, 12080)

    @classmethod
    def from_current_device(cls) -> DeviceInfo:
        import torch

        if torch.version.hip is not None:
            dev = tvm_tirx.runtime.rocm(0)
            if not dev.exist:
                raise RuntimeError("Cannot find HIP device 0.")
            return cls(
                compute_capability=dev.compute_version.replace(".", ""),
                bandwidth=(1300, 14000),
            )
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
            return cls(
                compute_capability=f"{major}{minor}",
                bandwidth=(750, 12080),
            )
        raise RuntimeError("No CUDA or HIP device is available to infer DeviceInfo.")


@dataclass(frozen=True)
class AnalysisResult:
    """
    A data class to store the results of the analysis.
    Attributes:
        total_flops: Total floating-point operations.
        total_global_bytes: Total bytes transferred to/from global memory.
        estimated_time: Estimated execution time (seconds).
        tflops: Achieved TFLOPS (trillions of FLOPs per second).
        bandwidth_GBps: Achieved memory bandwidth in GB/s.
    """

    total_flops: int
    total_global_bytes: int
    estimated_time: float
    expected_tflops: float
    expected_bandwidth_GBps: float


class Analyzer:
    """
    A class to analyze the performance of a TVM IR module.
    It calculates metrics such as FLOPs, memory bandwidth, and estimated execution time.
    """

    def __init__(self, fn, device=None):
        """
        Initialize the Analyzer.
        Args:
            fn: A TVM IRModule or tirx.Function to analyze.
            device: Optional target device information (defaults to current device).
        """
        if isinstance(fn, tirx.Function):
            self.fn = tvm_tirx.IRModule({"main": fn})
        else:
            self.fn = fn
        self.device = DeviceInfo.from_current_device() if device is None else device
        self.total_flops = 0  # Total floating-point operations
        self.total_global_bytes = 0  # Total global memory bytes
        self.block_counts = {"blockIdx.x": 1, "blockIdx.y": 1}  # Block dimensions
        self.loop_stack = []  # Stack to track nested loops
        self.global_buffers = set()  # Set of global memory tensor vars

    @staticmethod
    def _extract_buffer(arg):
        if isinstance(arg, ir.TensorRegion):
            return arg.source
        if isinstance(arg, ir.Call) and arg.args:
            first = arg.args[0]
            if isinstance(first, (ir.TensorLoad, ir.TensorRegion)):
                return first.source
        return None

    def _analyze_copy(self, call):
        """
        Analyze memory copy operations (e.g., tl.copy).
        Args:
            call: A TVM Call node representing the copy operation.
        """
        src_buffer = self._extract_buffer(call.args[0])
        dst_buffer = self._extract_buffer(call.args[1])

        # Determine if the source or destination is a global buffer
        if src_buffer in self.global_buffers:
            buffer_region = call.args[0]
            target_buf = src_buffer
        elif dst_buffer in self.global_buffers:
            buffer_region = call.args[1]
            target_buf = dst_buffer
        else:
            return

        # Calculate the number of elements being copied
        elements = 1
        if isinstance(buffer_region, ir.TensorRegion):
            for r in buffer_region.region:
                elements *= r.extent.value if hasattr(r.extent, "value") else r.extent
        else:
            for r in range(2, len(buffer_region.args)):
                arg_r = buffer_region.args[r]
                elements *= arg_r.value if hasattr(arg_r, "value") else arg_r
        dtype_bits = get_tvm_dtype(target_buf.dtype).bits
        dtype_size = dtype_bits // 8 if dtype_bits >= 8 else dtype_bits / 8
        bytes_transferred = elements * dtype_size  # Total bytes transferred

        # Account for loop and block dimensions
        loop_product = 1
        for extent in self.loop_stack:
            loop_product *= extent.value if hasattr(extent, "value") else extent
        total_blocks = self.block_counts["blockIdx.x"] * self.block_counts["blockIdx.y"]
        total_bytes = bytes_transferred * loop_product * total_blocks
        self.total_global_bytes += total_bytes

    def _analyze_gemm(self, call):
        """
        Analyze matrix multiplication (GEMM) operations (e.g., tl.gemm).
        Args:
            call: A TVM Call node representing the GEMM operation.
        """
        M = call.args[5].value
        N = call.args[6].value
        K = call.args[7].value
        flops_per_call = 2 * M * N * K  # FLOPs for one GEMM operation

        # Account for loop and block dimensions
        loop_product = 1
        for extent in self.loop_stack:
            loop_product *= extent.value if hasattr(extent, "value") else extent
        total_blocks = self.block_counts["blockIdx.x"] * self.block_counts["blockIdx.y"]
        self.total_flops += flops_per_call * loop_product * total_blocks

    def ir_pass(self):
        """
        Traverse the IR module to extract performance-related information.
        Returns:
            self: The Analyzer instance.
        """
        for f in self.fn.functions.values():
            if not isinstance(f, tirx.Function):
                continue
            # Initialize the set of global tensor parameters
            self.global_buffers = {p for p in f.params if tirx.is_tensor_var(p)}
            self.block_counts = {"blockIdx.x": 1, "blockIdx.y": 1}
            self.loop_stack.clear()

            def _visit_region(stmt: ir.RegionStmt, visitor):
                if isinstance(stmt.op, ir.Op) and stmt.op.name in ("tirx.launch_thread", "tl.grid_launch") and len(stmt.args) >= 2:
                    tag_arg = stmt.args[0]
                    thread_tag = tag_arg.value if isinstance(tag_arg, ir.StringImm) else str(tag_arg)
                    if thread_tag in self.block_counts:
                        extent_arg = stmt.args[1]
                        extent = extent_arg.value if hasattr(extent_arg, "value") else extent_arg
                        self.block_counts[thread_tag] = extent
                visitor.visit(stmt.body)

            def _visit_for(stmt: ir.For, visitor):
                begin_val = stmt.begin.value if hasattr(stmt.begin, "value") else stmt.begin
                end_val = stmt.end.value if hasattr(stmt.end, "value") else stmt.end
                extent = end_val - begin_val
                self.loop_stack.append(extent)
                try:
                    visitor.visit(stmt.body)
                finally:
                    if self.loop_stack:
                        self.loop_stack.pop()

            def _visit_eval(stmt: ir.Evaluate, visitor):
                value = stmt.value
                if isinstance(value, ir.Call) and isinstance(value.op, ir.Op):
                    if value.op.name in ("tl.copy", "tl.tileop.copy"):
                        self._analyze_copy(value)
                    elif value.op.name in ("tl.gemm", "tl.tileop.gemm"):
                        self._analyze_gemm(value)

            tvm_ffi.structural_visit(
                f.body,
                (
                    (ir.RegionStmt, _visit_region),
                    (ir.For, _visit_for),
                    (ir.Evaluate, _visit_eval),
                ),
            )
        return self

    def calculate(self) -> AnalysisResult:
        """
        Calculate performance metrics based on the analysis.
        Returns:
            AnalysisResult: The calculated performance metrics.
        """

        def get_peak_tflops(device) -> float | None:
            """
            Get the peak TFLOPS for the target device.
            Args:
                device: The target device information.
            Returns:
                float: The peak TFLOPS.
            """
            arch_key = device.compute_capability[:2]
            if arch_key not in ARCH_CONFIGS:
                logger.info(f"Unsupported compute capability: {device.compute_capability}, theoretical peak tflops will be None")
                return None

            cores_per_sm, default_clock, flops_per_cycle, compute_max_core = ARCH_CONFIGS[arch_key]
            total_cores = compute_max_core * cores_per_sm
            tflops = (total_cores * default_clock * flops_per_cycle) / 1e3
            return round(tflops, 1)

        # Calculate memory bandwidth and peak TFLOPS
        bandwidth_GBps = self.device.bandwidth[1] / 1000
        peak_tflops = get_peak_tflops(self.device)

        # Estimate memory and compute times
        mem_time = self.total_global_bytes / (bandwidth_GBps * 1e9)
        compute_time = self.total_flops / (peak_tflops * 1e12) if peak_tflops else None
        estimated_time = max(mem_time, compute_time) if peak_tflops else mem_time

        # Return the analysis results
        return AnalysisResult(
            total_flops=self.total_flops,
            total_global_bytes=self.total_global_bytes,
            estimated_time=estimated_time,
            expected_tflops=peak_tflops,
            expected_bandwidth_GBps=bandwidth_GBps,
        )

    @classmethod
    def analysis(cls, fn, device=None):
        """
        Perform a full analysis of the given IR module or tirx.Function.
        Args:
            fn: A TVM IRModule or tirx.Function to analyze.
            device: Optional target device information (defaults to current device).
        Returns:
            AnalysisResult: The calculated performance metrics.
        """
        return cls(fn, device).ir_pass().calculate()
