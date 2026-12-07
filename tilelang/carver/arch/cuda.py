from __future__ import annotations
import re
import tvm
from tvm.target import Target
from .arch_base import TileDevice
from .driver import cuda_driver

# Matches an SM arch string in full: one optional "sm_" prefix, the numeric
# compute capability, then the trailing feature-set letters nvcc and CUTLASS use
# for Hopper and newer ("sm_90a", "sm_100a", "sm_103a"). Anchoring the prefix
# here rather than stripping it first means a malformed value like "sm_sm_90"
# has no way to slip through.
_SM_VERSION_PATTERN = re.compile(r"^(?:sm_)?(\d+)[a-zA-Z]*$")


def check_sm_version(arch: str) -> int:
    """Return the numeric compute capability of an SM arch string, or -1.

    ``sm_90`` and ``sm_90a`` both describe compute capability 9.0, so both
    parse to 90. Anything that is not a well formed SM arch, such as a HIP
    ``gfx942`` target, returns -1.
    """
    match = _SM_VERSION_PATTERN.match(arch)
    return int(match.group(1)) if match else -1


def is_cuda_arch(arch: TileDevice) -> bool:
    return isinstance(arch, CUDA)


def is_volta_arch(arch: TileDevice) -> bool:
    conditions = [True]
    conditions.append(is_cuda_arch(arch))
    conditions.append(arch.sm_version >= 70)
    conditions.append(arch.sm_version < 80)
    return all(conditions)


def is_ampere_arch(arch: TileDevice) -> bool:
    conditions = [True]
    conditions.append(is_cuda_arch(arch))
    conditions.append(arch.sm_version >= 80 and arch.sm_version < 89)
    return all(conditions)


def is_ada_arch(arch: TileDevice) -> bool:
    conditions = [True]
    conditions.append(is_cuda_arch(arch))
    conditions.append(arch.sm_version == 89)
    return all(conditions)


def is_hopper_arch(arch: TileDevice) -> bool:
    conditions = [True]
    conditions.append(is_cuda_arch(arch))
    conditions.append(arch.sm_version == 90)
    return all(conditions)


def is_blackwell_arch(arch: TileDevice) -> bool:
    return is_cuda_arch(arch) and 100 <= arch.sm_version < 130


def has_mma_support(arch: TileDevice) -> bool:
    conditions = [True]
    conditions.append(is_cuda_arch(arch))
    conditions.append(arch.sm_version >= 80)
    return all(conditions)


def _get_target_attr(target: Target, name: str) -> int | None:
    value = getattr(target, name, None)
    if value is None:
        value = target.attrs.get(name, None)
    return int(value) if value is not None else None


def _get_l2_cache_size_bytes(target: Target) -> int:
    target_value = _get_target_attr(target, "l2_cache_size_bytes")
    if target_value is not None:
        return target_value

    prop = cuda_driver.get_cuda_device_properties()
    if prop is not None and hasattr(prop, "L2_cache_size"):
        return int(prop.L2_cache_size)

    persisting_l2 = cuda_driver.get_persisting_l2_cache_max_size()
    return int(persisting_l2) if persisting_l2 is not None else 0


volta_tensorcore_supported = [
    ("float16", "float32"),
    ("float16", "float16"),
]
ampere_tensorcore_supported = [
    ("bfloat16", "float32"),
    ("float16", "float32"),
    ("float16", "float16"),
    ("int8", "int32"),
    ("int4", "int32"),
    ("int2", "int32"),
    ("int1", "int32"),
]
ada_tensorcore_supported = [
    ("bfloat16", "float32"),
    ("float16", "float32"),
    ("float16", "float16"),
    ("int8", "int32"),
    ("float8_e5m2", "float32"),
    ("float8_e4m3", "float32"),
]
hopper_tensorcore_supported = ada_tensorcore_supported
blackwell_tensorcore_supported = hopper_tensorcore_supported


# TODO(lei): we should consider the dtype of the input a and b
# instead of assuming both a and b share the same dtype.
# As the tensorcore may supports float8_e4m3 * float8_e5m2
def is_tensorcore_supported_precision(in_dtype: str, accum_dtype: str, arch: TileDevice) -> bool:
    if is_volta_arch(arch):
        return (in_dtype, accum_dtype) in volta_tensorcore_supported
    elif is_ampere_arch(arch):
        return (in_dtype, accum_dtype) in ampere_tensorcore_supported
    elif is_ada_arch(arch):
        return (in_dtype, accum_dtype) in ada_tensorcore_supported
    elif is_hopper_arch(arch):
        return (in_dtype, accum_dtype) in hopper_tensorcore_supported
    elif is_blackwell_arch(arch):
        return (in_dtype, accum_dtype) in blackwell_tensorcore_supported
    else:
        raise ValueError(f"Unsupported architecture: {arch}")


class TensorInstruction:
    def __init__(
        self,
        name: str,
        shape: list[int],
    ):
        self.name: str = name
        # only hold the shape of M and N
        self.shape: list[int] = shape


class CUDA(TileDevice):
    def __init__(self, target: Target | str):
        if isinstance(target, str):
            from tilelang.backend.target import determine_target

            target = determine_target(target, return_object=True)
        self.target = target
        self.sm_version = check_sm_version(self.target.attrs["arch"])
        device = tvm.runtime.cuda(0)
        if not device.exist:
            raise RuntimeError("Cannot find cuda device 0.")
        self.name = cuda_driver.get_device_name()
        self.device: tvm.runtime.Device = device
        self.platform: str = "CUDA"
        # TODO(lei): maybe static shared memory, can be improved in future
        self.smem_cap = cuda_driver.get_shared_memory_per_block()
        self.compute_max_core = device.multi_processor_count
        self.warp_size = device.warp_size
        self.compute_capability = device.compute_version.replace(".", "")
        self.reg_cap: int = 65536
        self.max_smem_usage: int = 2 * self.smem_cap
        self.sm_partition: int = 4
        self.l2_cache_size_bytes: int = _get_l2_cache_size_bytes(target)
        # the number of transaction size in bytes
        self.transaction_size: list[int] = [32, 128]  # in bytes
        # bandwidth in MB/s, will be used for recommend basic tile size
        # TODO(lei): find some way to get the real bandwidth
        # However, the ratio of bandwidth between different devices can
        # be similar. The bandwidth can work for another devices as well.
        self.bandwidth: list[int] = [750, 12080]
        # get the available tensor instructions during runtime to avoid
        # the dependency of the tensor intrinsics registration
        self.available_tensor_instructions: list[TensorInstruction] = None

    def get_avaliable_tensorintrin_shapes(self):
        self.available_tensor_instructions = (
            TensorInstruction("mma", [16, 16]),
            TensorInstruction("wmma", [16, 16]),
        )
        return [t.shape for t in self.available_tensor_instructions]

    def __repr__(self):
        return f"CUDA({self.target})"


__all__ = [
    "is_cuda_arch",
    "is_volta_arch",
    "is_ampere_arch",
    "is_ada_arch",
    "is_hopper_arch",
    "is_blackwell_arch",
    "is_tensorcore_supported_precision",
    "has_mma_support",
    "CUDA",
]
