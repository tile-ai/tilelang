"""NVRTC Source Wrapper for TileLang.

Generates Python runtime code for launching CUDA kernels compiled via NVRTC.

Why this exists:
- NVRTC compiles kernels at runtime, needs Python launch code (not C++)
- TMA descriptors must be initialized once per unique buffer, not per kernel
- L2 cache policies require explicit CUDA Driver API setup/teardown

Key design:
- Two-pass generation: collect all descriptors first, then generate launches
- Dict-based deduplication ensures TMA descriptors created only once
- Generates pure Python using cuda.bindings.driver for zero C++ dependency
"""

from __future__ import annotations
from typing import Any, ClassVar

import tvm_ffi
import tvm_tirx as tvm
from tvm_tirx import IRModule, ir, tirx
from tvm_tirx.target import Target

from tilelang.jit.adapter.wrapper import TLCUDASourceWrapper
from tilelang.jit.adapter.utils import (
    parse_tma_descriptor_args,
    pythonic_expr,
    unwrap_tensor_var,
)
from tilelang.language.dtypes import expr_dtype
from tilelang.language.utils import get_tensor_strides

# Field indices from tvm::tirx::TVMStructFieldKind (tvm/tirx/op/abi.h).
_DLTENSOR_DATA = 1
_DLTENSOR_SHAPE = 2
_DLTENSOR_STRIDES = 3
_TVM_FFI_ANY_UNION_VALUE = 15
_INT64_ARRAY_ELEM = 17


def _collect_host_var_aliases(host_func: tirx.Function | None, prim_func: tirx.Function) -> dict[ir.Var, ir.Var]:
    """Map host-lowered Bind alias Vars back to canonical ``prim_func`` Vars."""
    if host_func is None or len(host_func.params) < 2:
        return {}

    args_var = host_func.params[1]
    callee_out_indices = {int(x) for x in (prim_func.attrs.get("tilelang_callee_allocated_outputs", []) if prim_func.attrs else [])}
    packed_idx_to_param: dict[int, ir.Var] = {}
    packed_idx = 0
    canon_set: set[ir.Var] = set(prim_func.params)
    for i, param in enumerate(prim_func.params):
        if i not in callee_out_indices:
            packed_idx_to_param[packed_idx] = param
            packed_idx += 1
        if tirx.is_tensor_var(param):
            for dim in param.shape:
                if isinstance(dim, ir.Var):
                    canon_set.add(dim)
            for stride in get_tensor_strides(param):
                if isinstance(stride, ir.Var):
                    canon_set.add(stride)

    abi_field_get_op = ir.Op.get("tirx.abi_field_get")
    decl_tensor_op = ir.Op.get("tirx.decl_tensor")
    reinterpret_op = ir.Op.get("tirx.reinterpret")
    tensor_data_ptr_op = ir.Op.get("tirx.tensor_data_ptr")
    call_packed_op = ir.Op.get("tirx.call_packed")

    def _unwrap_alias_source(expr: ir.Expr) -> ir.Var | None:
        while isinstance(expr, ir.Call):
            if expr.op in (tensor_data_ptr_op, decl_tensor_op, reinterpret_op) and expr.args:
                expr = expr.args[0]
            elif (
                expr.op == call_packed_op
                and len(expr.args) >= 2
                and isinstance(expr.args[0], ir.StringImm)
                and expr.args[0].value in ("tl.cuda.get_host_mapped_pointer", "tl.ascend.get_host_mapped_pointer")
            ):
                expr = expr.args[1]
            else:
                return None
        return expr if isinstance(expr, ir.Var) else None

    var_to_canon: dict[ir.Var, ir.Var] = {}
    shape_ptr_to_tensor: dict[ir.Var, ir.Var] = {}
    strides_ptr_to_tensor: dict[ir.Var, ir.Var] = {}

    def _on_bind(node: Any) -> None:
        if not isinstance(node, ir.Bind):
            return
        var = node.var
        val = node.value

        src = _unwrap_alias_source(val)
        if src is not None:
            canon = var_to_canon.get(src, src)
            if canon in canon_set:
                var_to_canon[var] = canon
                return

        abi_calls: list[tuple[ir.Var, int, int]] = []

        def _find_abi(sub: Any) -> None:
            if isinstance(sub, ir.Call) and sub.op == abi_field_get_op and len(sub.args) == 3:
                base, idx, field = sub.args
                if isinstance(base, ir.Var) and isinstance(idx, ir.IntImm) and isinstance(field, ir.IntImm):
                    abi_calls.append((base, int(idx.value), int(field.value)))

        tvm_ffi.structural_walk(val, _find_abi)

        for base, idx, field in abi_calls:
            if base == args_var and field == _TVM_FFI_ANY_UNION_VALUE and idx in packed_idx_to_param:
                var_to_canon[var] = packed_idx_to_param[idx]
                return
            if base in var_to_canon and tirx.is_tensor_var(var_to_canon[base]):
                tensor_param = var_to_canon[base]
                if field == _DLTENSOR_SHAPE:
                    shape_ptr_to_tensor[var] = tensor_param
                    return
                if field == _DLTENSOR_STRIDES:
                    strides_ptr_to_tensor[var] = tensor_param
                    return
                if field == _DLTENSOR_DATA:
                    var_to_canon[var] = tensor_param
                    return
            if field == _INT64_ARRAY_ELEM:
                if base in shape_ptr_to_tensor:
                    tensor_param = shape_ptr_to_tensor[base]
                    if 0 <= idx < len(tensor_param.shape) and isinstance(tensor_param.shape[idx], ir.Var):
                        var_to_canon[var] = tensor_param.shape[idx]
                        return
                if base in strides_ptr_to_tensor:
                    tensor_param = strides_ptr_to_tensor[base]
                    strides = get_tensor_strides(tensor_param)
                    if 0 <= idx < len(strides) and isinstance(strides[idx], ir.Var):
                        var_to_canon[var] = strides[idx]
                        return

    tvm_ffi.structural_walk(host_func.body, _on_bind)
    return var_to_canon


PREDEF_HOST_FUNC_PY = """
from cuda.bindings.driver import (
    CUtensorMapDataType,
    CUtensorMapInterleave,
    CUtensorMapSwizzle,
    CUtensorMapL2promotion,
    CUtensorMapFloatOOBfill,
    cuTensorMapEncodeTiled,
    cuTensorMapEncodeIm2col,
    CUresult,
    cuKernelSetAttribute,
    CUfunction_attribute,
    CUdevice,
    CUlaunchConfig,
    cuLaunchKernelEx,
    cuuint64_t,
    cuuint32_t,
    CUkernel,
    CUlaunchAttribute,
    CUlaunchAttributeID,
)
import ctypes

_function_names = {}

def call({}):
    {}
"""

TMA_DESC_INIT_FUNC_PY = """
    {0}_type = CUtensorMapDataType({1})
    {0}_tensorRank = {2}
    {0}_globalAddress = {3}.data_ptr()
    {0}_globalDim = [{4}]
    {0}_globalStride = [{5}][1:]
    {0}_boxDim = [{6}]
    {0}_elementStrides = [{7}]
    {0}_interleave = CUtensorMapInterleave({8})
    {0}_swizzle = CUtensorMapSwizzle({9})
    {0}_l2Promotion = CUtensorMapL2promotion({10})
    {0}_oobFill = CUtensorMapFloatOOBfill({11})

    res, {0} = cuTensorMapEncodeTiled(
        {0}_type,
        {0}_tensorRank,
        {0}_globalAddress,
        {0}_globalDim,
        {0}_globalStride,
        {0}_boxDim,
        {0}_elementStrides,
        {0}_interleave,
        {0}_swizzle,
        {0}_l2Promotion,
        {0}_oobFill,
    )

    if res != CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Failed to initialize the TMA descriptor {0}: {{res}}")
"""

TMA_IM2COL_DESC_INIT_FUNC_PY = """
    {0}_type = CUtensorMapDataType({1})
    {0}_tensorRank = {2}
    {0}_globalAddress = {3}.data_ptr()
    {0}_globalDim = [{4}]
    {0}_globalStride = [{5}][1:]
    {0}_elementStrides = [{6}]
    {0}_lowerCorner = [{7}]
    {0}_upperCorner = [{8}]
    {0}_channelsPerPixel = {9}
    {0}_pixelsPerColumn = {10}
    {0}_interleave = CUtensorMapInterleave({11})
    {0}_swizzle = CUtensorMapSwizzle({12})
    {0}_l2Promotion = CUtensorMapL2promotion({13})
    {0}_oobFill = CUtensorMapFloatOOBfill({14})

    res, {0} = cuTensorMapEncodeIm2col(
        {0}_type,
        {0}_tensorRank,
        {0}_globalAddress,
        {0}_globalDim,
        {0}_globalStride,
        {0}_lowerCorner,
        {0}_upperCorner,
        {0}_channelsPerPixel,
        {0}_pixelsPerColumn,
        {0}_elementStrides,
        {0}_interleave,
        {0}_swizzle,
        {0}_l2Promotion,
        {0}_oobFill,
    )

    if res != CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Failed to initialize the TMA descriptor {0}: {{res}}")
"""

L2_PERSISTENT_MAP_CREATE_HANDLE_PY = """
    from cuda.bindings.driver import (
        CUstreamAttrValue,
        CUstreamAttrID,
        CUlimit,
        CUaccessProperty,
        cuCtxGetLimit,
        cuCtxSetLimit,
        cuStreamSetAttribute,
        cuCtxResetPersistingL2Cache,
    )

    stream_attribute = CUstreamAttrValue()
    res, init_persisting_l2_cache_size = cuCtxGetLimit(CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE)
    if res != CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Failed to get L2 cache size limit: {{res}}")
"""

L2_PERSISTENT_MAP_INIT_FUNC_PY = """
    stream_attribute.accessPolicyWindow.hitRatio = {1}
    stream_attribute.accessPolicyWindow.hitProp = CUaccessProperty.CU_ACCESS_PROPERTY_PERSISTING
    stream_attribute.accessPolicyWindow.missProp = CUaccessProperty.CU_ACCESS_PROPERTY_STREAMING

    res = cuCtxSetLimit(CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE, {2})[0]
    if res != CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Failed to set L2 cache size limit: {{res}}")

    stream_attribute.accessPolicyWindow.base_ptr = {0}.data_ptr()
    stream_attribute.accessPolicyWindow.num_bytes = {2}

    res = cuStreamSetAttribute(stream, CUstreamAttrID.CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW, stream_attribute)[0]
    if res != CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Failed to set stream L2 access policy: {{res}}")
"""

L2_PERSISTENT_MAP_RESET_HANDLE_PY = """
    stream_attribute.accessPolicyWindow.num_bytes = 0
    res = cuStreamSetAttribute(stream, CUstreamAttrID.CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW, stream_attribute)[0]
    if res != CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Failed to reset stream L2 access policy: {{res}}")

    res = cuCtxResetPersistingL2Cache()[0]
    if res != CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Failed to reset L2 cache: {{res}}")

    res = cuCtxSetLimit(CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE, init_persisting_l2_cache_size)[0]
    if res != CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Failed to restore L2 cache size limit: {{res}}")
"""

PDL_SYNC_PY = """
    num_attrs = 1
    attrs = [CUlaunchAttribute()]
    attrs[0].id = CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    attrs[0].value.programmaticStreamSerializationAllowed = 1

    config.numAttrs = num_attrs
    config.attrs = attrs
"""

KERNEL_LAUNCH_FUNC_PY = """
    res = cuKernelSetAttribute(
        CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        {7},
        kernels["{0}"],
        CUdevice({10})
    )[0]
    if res != CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Failed to set max dynamic shared memory size to {7} for kernel {0}: {{res}}")

    config = CUlaunchConfig()
    config.gridDimX = {1}
    config.gridDimY = {2}
    config.gridDimZ = {3}
    config.blockDimX = {4}
    config.blockDimY = {5}
    config.blockDimZ = {6}
    config.sharedMemBytes = {7}
    config.hStream = stream
    {11}

    arg_values = {8}
    arg_types = {9}

    res = cuLaunchKernelEx(config, kernels["{0}"], (arg_values, arg_types), 0)[0]
    if res != CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Failed to launch kernel {0}: {{res}}")
"""


class TLNVRTCSourceWrapper(TLCUDASourceWrapper):
    """NVRTC backend wrapper: generates Python kernel launch code.

    Core responsibility: transform TVM IRModule into executable Python function
    that initializes resources (TMA descriptors, L2 cache) and launches kernels
    via CUDA Driver API.

    Data flow:
        IRModule → collect kernel metadata → deduplicate resources →
        generate Python code → executable function

    Why Python generation instead of C++:
        NVRTC workflow requires runtime compilation, Python is the natural host.
        Using cuda.bindings.driver eliminates C++ wrapper complexity.
    """

    _TYPE_MAP: ClassVar[dict[str, str]] = {
        "float32": "ctypes.c_float",
        "float16": "ctypes.c_uint16",
        "bfloat16": "ctypes.c_uint16",
        "float8_e4m3": "ctypes.c_uint8",
        "float8_e4m3fn": "ctypes.c_uint8",
        "float8_e5m2": "ctypes.c_uint8",
        "float64": "ctypes.c_double",
        "int64": "ctypes.c_int64",
        "uint64": "ctypes.c_uint64",
        "int32": "ctypes.c_int32",
        "uint32": "ctypes.c_uint32",
        "bool": "ctypes.c_bool",
        "int8": "ctypes.c_int8",
        "uint8": "ctypes.c_uint8",
        "int16": "ctypes.c_int16",
        "uint16": "ctypes.c_uint16",
        "uchar": "ctypes.c_uint8",
    }

    _generated_host_func: str | None = None

    def __init__(
        self,
        scheduled_ir_module: IRModule,
        source: str,
        target: Target,
        device_mod: IRModule | None = None,
        host_mod: IRModule | None = None,
        pass_configs: dict[str, Any] | None = None,
    ):
        """Initialize NVRTC wrapper with compiled IR modules.

        Args:
            scheduled_ir_module: TVM IR after scheduling passes
            source: Generated CUDA C++ source code
            target: Compilation target (should be NVRTC-compatible)
            device_mod: Device-side IR module (kernel functions)
            host_mod: Host-side IR module (launch logic)
            pass_configs: Optional compiler pass configurations
        """
        super().__init__(scheduled_ir_module, source, target, device_mod, host_mod, pass_configs)

    @property
    def host_func(self):
        """Override parent's host_func to return generated Python code."""
        if self._generated_host_func is not None:
            return self._generated_host_func
        return super().host_func

    @host_func.setter
    def host_func(self, value):
        """Allow setting generated host function code."""
        self._generated_host_func = value

    def _pythonic_expr(self, expr: ir.Expr) -> str:
        """Convert TVM expression to Python string, ignoring casts.

        Casts are noise in generated Python code - Python is dynamically typed.
        """
        return pythonic_expr(
            expr,
            self._TYPE_MAP,
            ignore_cast=True,
            floor_div_op="//",
            var_name_map=getattr(self, "_argument_names", None),
        )

    def _collect_function_args(self):
        """Keep the adapter's positional ABI, naming inputs by Var identity."""
        self._argument_names = {}
        function_args = []

        def append(var, arg_type):
            if var in self._argument_names:
                return
            # Do not reuse user names: these can collide with wrapper locals,
            # imported modules, or another Var with the same name.
            name = f"_tl_arg_{len(function_args)}"
            self._argument_names[var] = name
            function_args.append({"name": name, "type": arg_type, "var": var})

        for param in self.prim_func.params:
            if tirx.is_tensor_var(param):
                append(param, "ctypes.c_void_p")
            else:
                append(param, self._lookup_type(expr_dtype(param)))

        # Shapes precede strides, matching NVRTCKernelAdapter's runtime ABI.
        for param in self.prim_func.params:
            if tirx.is_tensor_var(param):
                for value in param.shape:
                    if isinstance(value, ir.Var):
                        append(value, self._lookup_type(expr_dtype(value)))
        for param in self.prim_func.params:
            if tirx.is_tensor_var(param):
                for value in get_tensor_strides(param):
                    if isinstance(value, ir.Var):
                        append(value, self._lookup_type(expr_dtype(value)))
        return function_args

    def _collect_kernel_call_args(self, function_params, function_args, desc_name_map, desc_name_var_map):
        """Read call-site values, not the device code generator's printed names."""
        by_var = {arg["var"]: arg for arg in function_args}
        descriptor_names = {var: name for name, var in desc_name_var_map.items()}
        call_args = []
        for raw_param in function_params:
            param = unwrap_tensor_var(raw_param)
            param = getattr(self, "_host_var_aliases", {}).get(param, param)
            if param in by_var:
                arg = by_var[param]
                value = arg["name"]
                if arg["type"] == "ctypes.c_void_p":
                    value += ".data_ptr()"
                call_args.append((value, arg["type"]))
            elif self.tma_descriptor_args is not None and param in self.tma_descriptor_args:
                name = descriptor_names.get(param)
                if name is None:
                    name = f"_tl_tma_{len(descriptor_names)}"
                    descriptor_names[param] = name
                    desc_name_var_map[name] = param
                    desc_name_map[name] = self._pythonic_expr(self.tma_descriptor_args[param][4])
                call_args.append((name, "None"))
            elif str(expr_dtype(raw_param)) != "handle":
                call_args.append((self._pythonic_expr(raw_param), self._lookup_type(expr_dtype(raw_param))))
            else:
                raise ValueError(f"Cannot resolve NVRTC kernel argument by identity: {raw_param}")
        return call_args

    def create_dispatch_func(self, code, function_informations):
        """Generate Python dispatch function that launches multiple CUDA kernels.

        Why two-pass design:
            Pass 1: Collect TMA descriptors from all kernels into shared dicts
            Pass 2: Generate code - descriptors first (deduplicated), then launches

            Single-pass would create duplicate descriptors for each kernel.
            Dict naturally deduplicates by descriptor name.

        Args:
            code: CUDA C++ source containing kernel declarations
            function_informations: Dict mapping kernel names to metadata
                (grid/block dims, params, shared memory size)

        Returns:
            Python source code defining a call() function that:
            1. Initializes L2 cache policies (if needed)
            2. Creates TMA descriptors once per unique buffer
            3. Launches each kernel with cuLaunchKernelEx
            4. Resets L2 cache policies (if needed)
        """
        function_args = self._collect_function_args()
        self._host_var_aliases = _collect_host_var_aliases(self.host_func, self.prim_func)
        for alias_var, canon_var in self._host_var_aliases.items():
            if alias_var not in self._argument_names and canon_var in self._argument_names:
                self._argument_names[alias_var] = self._argument_names[canon_var]

        # Format the function arguments for declaration
        def_args = ", ".join(["kernels", *[arg["name"] for arg in function_args], "stream=0"])

        # Check if any function needs L2 Persistent Map
        has_l2_persistent_map = False
        for function_name, _ in function_informations.items():
            if function_name in self.l2_persistent_map:
                has_l2_persistent_map = True
                break

        desc_name_map: dict[str, str] = {}
        desc_name_var_map: dict[str, tvm.tirx.Var] = {}
        device_index = 0
        kernel_launch_code = """"""
        if has_l2_persistent_map:
            kernel_launch_code += L2_PERSISTENT_MAP_CREATE_HANDLE_PY

        # First pass: collect all TMA descriptors from all kernels to avoid duplication
        kernel_info_list = []
        for function_name, function_info in function_informations.items():
            block_info = function_info["block_info"]
            grid_info = function_info["grid_info"]
            dynamic_smem_buf = function_info["dynamic_smem_buf"]
            function_params = function_info["function_params"]

            call_args = self._collect_kernel_call_args(function_params, function_args, desc_name_map, desc_name_var_map)
            # Launch extents refer to device Vars, whose identities differ from
            # the original host Vars. Bind them through this exact call site.
            for device_param, host_param in zip(self.device_mod[function_name].params, function_params, strict=True):
                if not tirx.is_tensor_var(device_param) and str(expr_dtype(device_param)) != "handle":
                    self._argument_names[device_param] = f"({self._pythonic_expr(host_param)})"

            for arg_name, arg_type in call_args:
                if arg_type == "ctypes.c_void_p":
                    device_index = f"{arg_name.replace('.data_ptr()', '')}.device.index"
                    break

            # Store kernel info for second pass
            kernel_info_list.append(
                {
                    "function_name": function_name,
                    "block_info": block_info,
                    "grid_info": grid_info,
                    "dynamic_smem_buf": dynamic_smem_buf,
                    "call_args": call_args,
                    "device_index": device_index,
                }
            )

        # Generate TMA descriptor initialization code once for all kernels
        kernel_launch_code += self.generate_tma_descriptor_args(desc_name_map, desc_name_var_map)

        # Second pass: generate kernel launch code for each kernel
        for kernel_info in kernel_info_list:
            function_name = kernel_info["function_name"]
            block_info = kernel_info["block_info"]
            grid_info = kernel_info["grid_info"]
            dynamic_smem_buf = kernel_info["dynamic_smem_buf"]
            call_args = kernel_info["call_args"]
            device_index = kernel_info["device_index"]

            # Tuples, also for a kernel with a single argument.
            arg_names = "(" + "".join(f"{arg[0]}, " for arg in call_args) + ")"
            arg_types = "(" + "".join(f"{arg[1]}, " for arg in call_args) + ")"
            smem_str = 0 if dynamic_smem_buf is None else dynamic_smem_buf

            # Generate L2 persistent map initialization for this function
            init_l2_persistent_map = self.generate_l2_persistent_map(function_name)
            kernel_launch_code += init_l2_persistent_map

            pdl_sync_code = self.generate_pdl_sync_code(function_name)

            # Generate kernel launch code
            kernel_launch_code += KERNEL_LAUNCH_FUNC_PY.format(
                function_name,
                self._pythonic_expr(grid_info[0]),
                self._pythonic_expr(grid_info[1]),
                self._pythonic_expr(grid_info[2]),
                self._pythonic_expr(block_info[0]),
                self._pythonic_expr(block_info[1]),
                self._pythonic_expr(block_info[2]),
                smem_str,
                arg_names,
                arg_types,
                device_index,
                pdl_sync_code,
            )

        # Reset L2 persistent map after all kernel execution
        if has_l2_persistent_map:
            kernel_launch_code += L2_PERSISTENT_MAP_RESET_HANDLE_PY

        # Wrap the kernel dispatch logic in an external C function
        host_func = PREDEF_HOST_FUNC_PY.format(repr(list(function_informations.keys())), def_args, kernel_launch_code)
        return host_func

    def generate_l2_persistent_map(self, function_name: str) -> str:
        """Generate Python code to configure L2 cache persistence for a kernel.

        L2 persistence pins frequently-accessed data in L2 cache to reduce
        memory bandwidth. Requires explicit setup via CUDA stream attributes.

        Args:
            function_name: Kernel name to check for L2 persistence config

        Returns:
            Python code that sets stream access policy window, or empty
            string if no L2 persistence configured for this kernel.
        """
        if function_name not in self.l2_persistent_map:
            return ""
        init_l2_persistent_map = ""
        for buffer_name, (hit_ratio, size_in_bytes) in self.l2_persistent_map[function_name].items():
            matches = [param for param in self.prim_func.params if tirx.is_tensor_var(param) and param.name == buffer_name]
            if len(matches) != 1:
                raise ValueError(f"Ambiguous L2 persistent buffer name: {buffer_name}")
            buffer_name = self._argument_names[matches[0]]
            # Get persisting_l2_cache_max_size
            from tilelang.cuda.driver import get_persisting_l2_cache_max_size

            persisting_l2_cache_max_size = get_persisting_l2_cache_max_size()
            try:
                num_bytes = min(size_in_bytes, persisting_l2_cache_max_size)
            except TypeError:
                # as size_in_bytes may be a symbolic expression
                num_bytes = persisting_l2_cache_max_size
            init_l2_persistent_map += L2_PERSISTENT_MAP_INIT_FUNC_PY.format(buffer_name, float(hit_ratio), self._pythonic_expr(num_bytes))

        return init_l2_persistent_map

    def generate_pdl_sync_code(self, function_name: str) -> str:
        """
        Generate Python code to insert PDL synchronization for a given kernel.
        """
        if function_name not in self.pdl_sync_map:
            return ""

        return PDL_SYNC_PY

    def generate_tma_descriptor_args(self, desc_name_map: dict[str, str], desc_name_var_map: dict[str, tvm.tirx.Var]) -> str:
        """Generate Python code to initialize TMA descriptors.

        TMA (Tensor Memory Accelerator) descriptors are opaque CUDA objects
        that describe memory layout for async copies. Must be created on host
        before kernel launch.

        Args:
            desc_name_map: Maps descriptor variable names to buffer names
            desc_name_var_map: Maps descriptor names to TVM variables

        Returns:
            Python code that calls cuTensorMapEncodeTiled/Im2col for each
            unique descriptor. Empty string if no TMA descriptors needed.
        """
        tma_descriptor_init = ""
        if self.tma_descriptor_args is None:
            return tma_descriptor_init

        # Parse TMA descriptor arguments using the common utility
        parsed_params = parse_tma_descriptor_args(
            self.tma_descriptor_args,
            desc_name_map,
            desc_name_var_map,
            self._pythonic_expr,
        )

        # Generate Python code from parsed parameters
        for params in parsed_params:
            if not params.is_img2col:
                tma_descriptor_init += TMA_DESC_INIT_FUNC_PY.format(
                    params.handle_name,
                    params.dtype,
                    params.tensor_rank,
                    params.global_address,
                    ", ".join(map(lambda x: f"cuuint64_t({x})", params.global_dim)),
                    ", ".join(map(lambda x: f"cuuint64_t({x})", params.global_stride)),
                    ", ".join(map(lambda x: f"cuuint32_t({x})", params.box_dim)),
                    ", ".join(map(lambda x: f"cuuint32_t({x})", params.element_strides)),
                    params.interleave,
                    params.swizzle,
                    params.l2_promotion,
                    params.oob_fill,
                )
            else:
                tma_descriptor_init += TMA_IM2COL_DESC_INIT_FUNC_PY.format(
                    params.handle_name,
                    params.dtype,
                    params.tensor_rank,
                    params.global_address,
                    ", ".join(map(lambda x: f"cuuint64_t({x})", params.global_dim)),
                    ", ".join(map(lambda x: f"cuuint64_t({x})", params.global_stride)),
                    ", ".join(map(lambda x: f"cuuint32_t({x})", params.element_strides)),
                    ", ".join(params.lower_corner),
                    ", ".join(params.upper_corner),
                    params.smem_box_channel,
                    params.smem_box_pixel,
                    params.interleave,
                    params.swizzle,
                    params.l2_promotion,
                    params.oob_fill,
                )

        return tma_descriptor_init

    def update_lib_code(self, code: str):
        """Update library code and generate host dispatch function.

        Entry point for code generation. Walks the host IR to extract kernel
        call sites, matches them with device kernels, then generates Python
        dispatch code via create_dispatch_func().

        Args:
            code: CUDA C++ source code containing compiled kernels

        Returns:
            The same code string (stored in self.lib_code). Side effect:
            sets self.host_func to generated Python dispatcher.
        """
        # Update the library code with the given code string
        self.lib_code = code

        # Organize function information for code generation
        function_informations = {}
        for function_name in self.function_names:
            # Do not update function with dispatch host function
            if (function_name not in self.block_info) or (function_name not in self.grid_info):
                continue

            assert function_name in self.device_mod, f"Function {function_name} not found in device module"
            device_func = self.device_mod[function_name]
            kernel_params_cnt = len(device_func.params)
            function_params: list[str] | None = None

            call_packed_op = ir.Op.get("tirx.call_packed")

            def visitor(node, fn=function_name, param_cnt=kernel_params_cnt, op=call_packed_op):
                nonlocal function_params
                if isinstance(node, ir.Call):
                    if node.op != op:
                        return
                    args = node.args
                    if not args or args[0] != fn:
                        return
                    if len(args) < 1 + param_cnt:
                        raise AssertionError("tirx.call_packed should have at least 1 argument and match device function parameters")
                    function_params = args[1 : 1 + param_cnt]

            tvm_ffi.structural_walk(self.host_func.body, visitor)
            assert function_params is not None, "function_params should not be None"

            function_informations[function_name] = {
                "function_name": function_name,
                "block_info": self.block_info[function_name],
                "grid_info": self.grid_info[function_name],
                "dynamic_smem_buf": self.dynamic_smem_buf[function_name],
                "function_params": function_params,
            }

        # Create the host function wrapper for the CUDA kernel
        self.host_func = self.create_dispatch_func(code, function_informations)
        return self.lib_code

    def get_stream_type(self) -> dict[str, str]:
        """Return stream parameter spec for Python signature.

        NVRTC backend uses raw int for stream handle (not cudaStream_t pointer).
        Default to 0 (NULL stream) for convenience.
        """
        return {"name": "stream=0", "type": "int"}
