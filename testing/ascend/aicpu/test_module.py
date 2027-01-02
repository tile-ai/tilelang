"""AI CPU device-module compatibility checks; no compiler or NPU required."""

import struct

import pytest

from tilelang import tvm
from tilelang.ascend.aicpu.toolchain import validate_artifact

FORMAT = b"aibin"


def _bytes(value):
    return struct.pack("<Q", len(value)) + value


def _payload(binary, arg_types=(), names=("kernel",), fmt=FORMAT, launch_tags=(), arg_extra_tags=()):
    # Standard TVM serializers: format, Map[String, FunctionInfo], device bytes.
    functions = struct.pack("<Q", len(names))
    for name in names:
        name = name.encode()
        functions += _bytes(name) + _bytes(name)
        functions += struct.pack("<Q", len(arg_types))
        functions += b"".join(struct.pack("<BBH", *dtype) for dtype in arg_types)
        functions += struct.pack("<Q", len(launch_tags))
        functions += b"".join(_bytes(tag.encode()) for tag in launch_tags)
        functions += struct.pack("<Q", len(arg_extra_tags))
        functions += b"".join(struct.pack("<i", tag) for tag in arg_extra_tags)
    return _bytes(fmt) + functions + _bytes(binary)


def _load(data):
    loader = tvm.ffi.get_global_func("ffi.Module.load_from_bytes.ascend_aicpu")
    return loader(bytearray(data))


def device_library(abi=b"acl_host_args", arg_bytes=8):
    # Minimal ELF metadata, never submitted to ACL. Hardware tests load real ELF.
    names = b"\0.shstrtab\0.tl_aicpu_abi\0"
    sections_offset = 64
    names_offset = sections_offset + 3 * 64
    abi_offset = names_offset + len(names)
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<HH", header, 16, 3, 183)  # ET_DYN, EM_AARCH64
    struct.pack_into("<Q", header, 40, sections_offset)
    struct.pack_into("<HHH", header, 58, 64, 3, 1)

    def section(name, kind, offset, size):
        return struct.pack("<IIQQQQIIQQ", name, kind, 0, 0, offset, size, 0, 0, 1, 0)

    return (
        bytes(header)
        + bytes(64)
        + section(1, 3, names_offset, len(names))
        + section(11, 1, abi_offset, 24)
        + names
        + struct.pack("<16sQ", abi, arg_bytes)
    )


@pytest.mark.parametrize(
    "arg_types,arg_bytes",
    [
        ((), 8),
        (((0, 32, 1), (0, 64, 1), (1, 32, 1), (1, 64, 1), (2, 32, 1), (6, 8, 1), (3, 64, 1), (1, 1, 1)), 56),
    ],
)
def test_compact_module_loads_supported_layouts(arg_types, arg_bytes):
    binary = device_library(arg_bytes=arg_bytes)
    validate_artifact(binary, arg_bytes)
    # Constructing the module and looking up its entry require no ACL context.
    module = _load(_payload(binary, arg_types))
    assert module.kind == "ascend_aicpu"
    assert module.get_function("kernel") is not None


@pytest.mark.parametrize("fmt", [b"so", b"aibix", b"native_wrapper.raw_args_v1", b"native_wrapper.raw_args_v1.v2"])
def test_rejects_incompatible_module_format(fmt):
    with pytest.raises(Exception, match="Unsupported AI CPU module format: recompile"):
        _load(_payload(device_library(), fmt=fmt))


@pytest.mark.parametrize("data", [b"", b"not an AI CPU artifact", b"TLAICPU1" + b"legacy manifest"])
def test_rejects_legacy_or_invalid_module(data):
    with pytest.raises(Exception, match="Unsupported AI CPU module format: recompile"):
        _load(data)


@pytest.mark.parametrize("part", ["format", "functions", "binary"])
def test_rejects_truncated_module(part):
    data = {
        "format": struct.pack("<Q", len(FORMAT)) + FORMAT[:-1],
        "functions": _bytes(FORMAT) + struct.pack("<Q", 1),
        "binary": _payload(b"truncated")[:-1],
    }[part]
    with pytest.raises(Exception, match="Truncated AI CPU artifact"):
        _load(data)


@pytest.mark.parametrize("names", [(), ("first", "second")])
def test_rejects_invalid_function_count(names):
    with pytest.raises(Exception, match="AI CPU requires one function"):
        _load(_payload(device_library(), names=names))


@pytest.mark.parametrize(
    "dtype",
    [
        (0, 8, 1),
        (0, 16, 1),
        (1, 8, 1),
        (1, 16, 1),
        (2, 64, 1),
        (3, 32, 1),
        (0, 32, 4),
        (6, 1, 1),
    ],
)
def test_rejects_unsupported_argument_layout(dtype):
    with pytest.raises(Exception, match="Unsupported AI CPU acl_host_args argument type"):
        _load(_payload(device_library(), (dtype,)))


@pytest.mark.parametrize("field,value", [(4, 1), (5, 2), (16, 1), (18, 62)])
def test_rejects_incompatible_device_elf(field, value):
    binary = bytearray(device_library())
    binary[field] = value
    for load in (lambda: _load(_payload(binary)), lambda: validate_artifact(binary)):
        with pytest.raises(Exception, match="little-endian AArch64 device ELF64"):
            load()


@pytest.mark.parametrize("abi,arg_bytes", [(b"aibin", 8), (b"raw_args_v1", 8), (b"raw_args_v2", 8), (b"", 8), (b"acl_host_args", 16)])
def test_rejects_device_abi_or_argument_size_mismatch(abi, arg_bytes):
    binary = device_library(abi, arg_bytes)
    for load in (lambda: _load(_payload(binary)), lambda: validate_artifact(binary, 8)):
        with pytest.raises(Exception, match="device ABI/argument layout mismatch"):
            load()


@pytest.mark.parametrize("mutation", ["missing_abi", "section_count", "section_names", "abi_offset", "abi_type", "unterminated_name"])
def test_rejects_malformed_device_metadata(mutation):
    binary = bytearray(device_library())
    if mutation == "missing_abi":
        binary[64 + 2 * 64] = 1  # Give the ABI section the string-table name.
    elif mutation == "section_count":
        struct.pack_into("<H", binary, 60, 65535)
    elif mutation == "section_names":
        struct.pack_into("<Q", binary, 64 + 64 + 24, len(binary))
    elif mutation == "abi_type":
        struct.pack_into("<I", binary, 64 + 2 * 64 + 4, 8)  # SHT_NOBITS
    elif mutation == "unterminated_name":
        size = struct.unpack_from("<Q", binary, 64 + 64 + 32)[0]
        struct.pack_into("<Q", binary, 64 + 64 + 32, size - 1)
    else:
        struct.pack_into("<Q", binary, 64 + 2 * 64 + 24, len(binary))
    for load in (lambda: _load(_payload(binary)), lambda: validate_artifact(binary, 8)):
        with pytest.raises(Exception, match="AI CPU"):
            load()


@pytest.mark.parametrize("extra_tags", [(0,), (1,)])
def test_rejects_unsupported_argument_metadata(extra_tags):
    with pytest.raises(Exception, match="AI CPU.*extra kernel argument tags"):
        _load(_payload(device_library(), arg_extra_tags=extra_tags))


@pytest.mark.parametrize(
    "tags",
    [
        ("unknown.launch.tag",),
        ("threadIdx.x",),
        ("tirx.use_dyn_shared_memory",),
        ("tirx.use_cooperative_launch",),
        ("tir.cluster_dim_x",),
        ("blockIdx.x", "blockIdx.x"),
    ],
)
def test_rejects_unsupported_launch_metadata(tags):
    with pytest.raises(Exception, match="AI CPU.*launch tag"):
        _load(_payload(device_library(), launch_tags=tags))


@pytest.mark.parametrize("tags", [(), ("blockIdx.x",), ("blockIdx.z", "blockIdx.x", "blockIdx.y")])
def test_accepts_unit_grid_launch_metadata(tags):
    module = _load(_payload(device_library(), launch_tags=tags))
    assert module.get_function("kernel") is not None


@pytest.mark.parametrize(
    "arg_types,tags,args,message",
    [
        ((), ("blockIdx.x",), (), "launch argument count"),
        ((), ("blockIdx.x",), (1, 1), "launch argument count"),
        ((), (), (1,), "launch argument count"),
        ((), ("blockIdx.x",), (2,), "T.Kernel"),
        (((0, 32, 1),), ("blockIdx.x",), (), "Missing AI CPU arguments"),
        (((0, 32, 1),), ("blockIdx.x",), (7,), "launch argument count"),
        (((0, 32, 1),), ("blockIdx.x",), (7, 1, 1), "launch argument count"),
        (((0, 32, 1),), (), (7, 1), "launch argument count"),
        (((0, 32, 1),), ("blockIdx.x",), (7, 2), "T.Kernel"),
    ],
)
def test_rejects_invalid_launch_arguments_before_acl(arg_types, tags, args, message):
    module = _load(_payload(device_library(), arg_types, launch_tags=tags))
    with pytest.raises(Exception, match=message):
        module.get_function("kernel")(*args)


@pytest.mark.parametrize("data", [b"", b"bad", struct.pack("<Q", 1)])
def test_workspace_host_rejects_invalid_import_slot(data):
    loader = tvm.ffi.get_global_func("ffi.Module.load_from_bytes.ascend_aicpu_workspace")
    with pytest.raises(Exception, match="Invalid AI CPU workspace host module"):
        loader(bytearray(data))
