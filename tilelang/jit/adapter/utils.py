from __future__ import annotations

import re
from typing import Any, Literal
from collections.abc import Callable
import tvm_ffi
import tvm_tirx as tvm
from tvm_tirx import ir, tirx
from tvm_tirx.target import Target


def get_tensor_strides(tensor_var: ir.Var) -> list[ir.Expr]:
    """Extract explicit stride expressions from a TensorVar's layout, if present."""
    ty = getattr(tensor_var, "ty", None)
    layout = getattr(ty, "layout", None) if ty is not None else None
    if layout is None:
        return []
    if isinstance(layout, tirx.TileLayout) and len(layout.shard) == len(tensor_var.shape):
        return [it.stride for it in layout.shard]
    return []


def get_expr_dtype(expr: Any) -> tvm_ffi.dtype:
    """Return the primitive or element dtype of a TIRx expression or Var."""
    if isinstance(expr, tvm_ffi.dtype):
        return expr
    ty = getattr(expr, "ty", None)
    if isinstance(ty, (ir.PrimType, tirx.TensorType)):
        return ty.dtype
    if isinstance(ty, ir.PtrType):
        return tvm_ffi.dtype("handle")
    if hasattr(expr, "dtype"):
        return tvm_ffi.dtype(str(expr.dtype))
    return tvm_ffi.dtype("handle")


def unwrap_tensor_var(expr: Any) -> Any:
    """Unwrap a ``tirx.tensor_data_ptr(t)`` call back to its underlying TensorVar ``t``."""
    if isinstance(expr, ir.Call) and expr.op == ir.Op.get("tirx.tensor_data_ptr") and len(expr.args) == 1:
        return expr.args[0]
    return expr


def collect_host_var_aliases(host_func: tirx.Function | None, prim_func: tirx.Function) -> dict[ir.Var, ir.Var]:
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
            if base == args_var and field == 15 and idx in packed_idx_to_param:
                var_to_canon[var] = packed_idx_to_param[idx]
                return
            if base in var_to_canon and tirx.is_tensor_var(var_to_canon[base]):
                tensor_param = var_to_canon[base]
                if field == 2:
                    shape_ptr_to_tensor[var] = tensor_param
                    return
                if field == 3:
                    strides_ptr_to_tensor[var] = tensor_param
                    return
                if field == 1:
                    var_to_canon[var] = tensor_param
                    return
            if field == 17:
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


def get_output_scalar_dim_map(func: tirx.Function, result_idx: list[int]) -> dict[tuple[int, int], int]:
    """Resolve output dimensions to authored scalar argument positions.

    Match Vars only within the Function: cached KernelParam shapes are loaded
    separately and do not share Var identities with it. Positional metadata
    also distinguishes different scalar parameters with the same name.
    """
    scalar_indices = {
        param: i for i, param in enumerate(func.params) if not tirx.is_tensor_var(param) and isinstance(param.ty, ir.PrimType)
    }
    result = {}
    for output_index in result_idx:
        tensor_var = func.params[output_index]
        for dim_index, dim in enumerate(tensor_var.shape):
            if isinstance(dim, ir.Var) and dim in scalar_indices:
                result[output_index, dim_index] = scalar_indices[dim]
    return result


def match_global_kernel(source: str, annotation: str = "__global__") -> int:
    pattern = r"__global__\s+void\s+[__launch_bounds__\(\d+\)\s+]\w+"
    for line in source.split("\n"):
        if annotation in line:
            matched = re.findall(pattern, line)
            if len(matched) >= 1:
                return source.index(matched[0])
    raise ValueError("No global kernel found in the source code")


def match_declare_kernel(source: str, annotation: str = "__global__") -> int:
    pattern = r"__global__\s+void\s+(?:__launch_bounds__\(\d+\)\s+)?\w+"
    for line in source.split("\n"):
        if annotation in line:
            matched = re.findall(pattern, line)
            if len(matched) >= 1:
                return source.index(matched[0] + "(")
    raise ValueError("No global kernel found in the source code")


def match_declare_kernel_cutedsl(source: str, annotation: str = "@cute.kernel") -> int:
    # Match decorator followed by function definition across lines
    # \s+ allows any whitespace including newlines between decorator and def
    pattern = r"@cute\.kernel\s+def\s+(\w+)"
    matched = re.search(pattern, source, re.MULTILINE)
    if matched:
        # Find the position of the opening parenthesis after the function name
        # matched.start(1) gives position of function name
        func_name_pos = matched.start(1)
        # Find the '(' after function name
        paren_pos = source.find("(", func_name_pos)
        if paren_pos != -1:
            return paren_pos
    raise ValueError("No global kernel found in the source code")


def extract_python_func_declaration(source: str, func_name: str) -> str:
    """Extract the full Python function declaration from decorator to colon.

    Args:
        source: Source code containing the function
        func_name: Name of the function to extract (can include '(' suffix)

    Returns:
        The function declaration from 'def' to ':', including parameters

    Example:
        For code:
            @cute.kernel
            def kernel(arg1: cute.Tensor, arg2: int):
                ...
        Returns: "def kernel(arg1: cute.Tensor, arg2: int)"
    """
    # Remove '(' suffix if present
    if func_name.endswith("("):
        func_name = func_name[:-1]

    # Match from def to the closing ) followed by :
    # This handles multi-line function signatures
    pattern = rf"def\s+{re.escape(func_name)}\s*\([^)]*\)"
    matched = re.search(pattern, source, re.DOTALL)
    if matched:
        return matched.group(0)

    raise ValueError(f"No function declaration found for {func_name}")


def match_declare_kernel_cpu(source: str, annotation: str = "int32_t") -> int:
    pattern = r"int32_t\s+\w+"
    for line in source.split("\n"):
        if annotation in line:
            matched = re.findall(pattern, line)
            if len(matched) >= 1:
                return source.index(matched[0] + "(")
    raise ValueError("No global kernel found in the source code")


def is_cuda_target(target: Target) -> bool:
    return target.kind.name == "cuda"


def is_hip_target(target: Target) -> bool:
    return target.kind.name == "hip"


def is_cpu_target(target: Target) -> bool:
    return target.kind.name in ["c"]


def is_metal_target(target: Target) -> bool:
    return target.kind.name == "metal"


def is_ascend_target(target: Target) -> bool:
    return target.kind.name == "ascend"


def is_cutedsl_target(target: Target) -> bool:
    return target.kind.name == "cuda" and "cutedsl" in target.keys


def pythonic_expr(
    expr: ir.Expr,
    dtype_map: dict[str, str] | None = None,
    ignore_cast: bool = False,
    floor_div_op: str = "/",
    func_name_map: dict[str, str] | None = None,
    expression_style: Literal["legacy", "python", "cxx"] = "legacy",
    var_name_map: dict[ir.Var, str] | None = None,
) -> str:
    """
    Converts a TIRx Expr into a Python-style string, correctly handling operator precedence.

    Args:
        expr: The TIRx Expr to convert.
        dtype_map: A dictionary mapping data types to their string representations.
        ignore_cast: Whether to ignore the cast operator and return the string representation of the value without the cast.
        floor_div_op: Operator to use for tirx.FloorDiv. Default '/' preserves prior
                      behavior (suitable for generating C/C++ expressions). For generating
                      Python code where integer division is required (e.g. grid/block),
                      pass '//' explicitly.
        func_name_map: Optional mapping for rendered helper function names, e.g.
                       {"max": "std::max"} when generating C++.
        expression_style: Controls conditional and logical operator spelling.
                          ``legacy`` preserves the historical output.
        var_name_map: Optional identity-based names for variables in generated wrappers.
    Returns:
        A string representation of the expression.
    """
    if not isinstance(expr, ir.Expr):
        return str(expr)

    default_cxx_type_map = {
        "bool": "bool",
        "int8": "int8_t",
        "uint8": "uint8_t",
        "int16": "int16_t",
        "uint16": "uint16_t",
        "int32": "int32_t",
        "uint32": "uint32_t",
        "int64": "int64_t",
        "uint64": "uint64_t",
        "float32": "float",
        "float64": "double",
    }

    def _target_type(dtype: tvm_ffi.dtype) -> str:
        dtype_name = str(dtype)
        if dtype_map is not None:
            mapped = dtype_map.get(dtype_name)
            if mapped is not None:
                return mapped
        if expression_style == "cxx":
            mapped = default_cxx_type_map.get(dtype_name)
            if mapped is not None:
                return mapped
        raise ValueError(f"No target type mapping for dtype {dtype_name}")

    # 1. Define operator precedence (higher value means higher precedence)
    # Based on Python's operator precedence
    PRECEDENCE = {
        ir.Call: 20,  # Includes min, max
        tirx.Cast: 20,  # Treated like a function call
        tirx.Mul: 13,
        tirx.FloorDiv: 13,
        tirx.Div: 13,  # For tirx.Div if it appears
        tirx.FloorMod: 13,
        tirx.Add: 12,
        tirx.Sub: 12,
        tirx.LT: 10,
        tirx.LE: 10,
        tirx.GT: 10,
        tirx.GE: 10,
        tirx.EQ: 10,
        tirx.NE: 10,
        tirx.And: 5,
        tirx.Or: 4,
        # Atoms (Var, IntImm) have the highest precedence implicitly
    }
    # By default, atomic expressions (variables, constants) have the highest precedence
    ATOMIC_PRECEDENCE = 100

    node_to_result_map = {}  # Stores (string, precedence) for each node

    def _visitor(node):
        # 2. Visitor returns (str, precedence) tuple
        if not isinstance(node, ir.Expr) or node in node_to_result_map:
            return

        if isinstance(node, ir.Var):
            s, p = (
                (var_name_map.get(node, node.name) if var_name_map is not None else node.name),
                ATOMIC_PRECEDENCE,
            )
        elif isinstance(node, (ir.IntImm, ir.FloatImm)):
            s, p = str(node.value), ATOMIC_PRECEDENCE
        elif isinstance(node, tirx.Cast):
            # C-style cast has high precedence
            value_str, _ = node_to_result_map[node.value]
            if ignore_cast:
                s = value_str
            else:
                node_dtype = get_expr_dtype(node)
                type_str = _target_type(node_dtype) if dtype_map is not None or expression_style == "cxx" else node_dtype
                s = f"({type_str}){value_str}"
            p = PRECEDENCE.get(type(node), ATOMIC_PRECEDENCE)
        elif isinstance(
            node,
            (
                tirx.Mul,
                tirx.FloorDiv,
                tirx.Add,
                tirx.Sub,
                tirx.FloorMod,
                tirx.LT,
                tirx.LE,
                tirx.GT,
                tirx.GE,
                tirx.EQ,
                tirx.NE,
                tirx.And,
                tirx.Or,
            ),
        ):
            op_map = {
                tirx.Mul: "*",
                tirx.FloorDiv: floor_div_op,
                tirx.Add: "+",
                tirx.Sub: "-",
                tirx.FloorMod: "%",
                tirx.LT: "<",
                tirx.LE: "<=",
                tirx.GT: ">",
                tirx.GE: ">=",
                tirx.EQ: "==",
                tirx.NE: "!=",
                tirx.And: "&&" if expression_style == "cxx" else "and",
                tirx.Or: "||" if expression_style == "cxx" else "or",
            }
            op_str = f" {op_map[type(node)]} "
            my_precedence = PRECEDENCE[type(node)]

            a_str, a_precedence = node_to_result_map[node.a]
            b_str, b_precedence = node_to_result_map[node.b]

            # 3. Add parentheses intelligently
            # Add parentheses if the left operand's precedence is lower than the current operator
            if a_precedence < my_precedence:
                a_str = f"({a_str})"
            # Add parentheses if the right operand's precedence is lower than or equal to the current operator
            # 'Equal' is to handle non-associative operations, e.g., a - (b - c)
            if b_precedence <= my_precedence:
                b_str = f"({b_str})"

            s = f"{a_str}{op_str}{b_str}"
            p = my_precedence
        elif isinstance(node, tirx.Select):
            condition_str, _ = node_to_result_map[node.condition]
            true_str, _ = node_to_result_map[node.true_value]
            false_str, _ = node_to_result_map[node.false_value]
            if expression_style == "cxx":
                s = f"({condition_str} ? {true_str} : {false_str})"
            elif expression_style == "python":
                s = f"({true_str} if {condition_str} else {false_str})"
            else:
                s = str(node)
            p = ATOMIC_PRECEDENCE
        elif isinstance(node, (tirx.Min, tirx.Max)):
            op_name = "min" if isinstance(node, tirx.Min) else "max"
            if func_name_map is not None:
                op_name = func_name_map.get(op_name, op_name)
            elif expression_style == "cxx":
                op_name = f"std::{op_name}"
            a_str, _ = node_to_result_map[node.a]
            b_str, _ = node_to_result_map[node.b]
            if expression_style == "cxx":
                # std::min/max require both arguments to deduce the same T.
                # IntImm/FloatImm rendering intentionally omits authored
                # dtype, so specify the TIR result dtype explicitly.
                op_name = f"{op_name}<{_target_type(get_expr_dtype(node))}>"
            s = f"{op_name}({a_str}, {b_str})"
            # Function calls have high precedence
            p = PRECEDENCE.get(ir.Call, ATOMIC_PRECEDENCE)
        elif isinstance(node, ir.Call) and node.op == ir.Op.get("tirx.tensor_data_ptr") and len(node.args) == 1:
            s, p = node_to_result_map[node.args[0]]
        else:
            # Fallback for unhandled expression types
            s, p = str(node), 0

        node_to_result_map[node] = (s, p)

    # Perform post-order traversal
    tvm_ffi.structural_walk(expr, _visitor, order="post")

    return next(iter(node_to_result_map[expr]), "")


def maybe_desc_name(name: str, matches: list[str], i: int, desc_name_map: dict[str, str] | None = None) -> bool:
    """
    Check if a parameter name corresponds to a TMA descriptor.

    Args:
        name: The parameter name to check.
        matches: List of all matched parameter names.
        i: Index of the current match.
        desc_name_map: Optional mapping to store descriptor name relationships.

    Returns:
        True if the parameter is a TMA descriptor.
    """
    match = matches[i]
    if not (match == name + "_desc" or match.startswith(name + "_desc_")):
        return False
    desc_decls = []
    if i > 0:
        desc_decls.append(matches[i - 1])
    if i < len(matches) - 1:
        desc_decls.append(matches[i + 1])
    is_descriptor = any(decl == "CUtensorMap" for decl in desc_decls)
    if is_descriptor and desc_name_map is not None:
        desc_name_map[match] = name
    return is_descriptor


def parse_function_call_args(
    declaration: str,
    function_args: list[dict[str, str]],
    function_params: list[Any],
    desc_name_map: dict[str, str] | None = None,
    desc_name_var_map: dict[str, tvm.tirx.Var] | None = None,
    transform_arg: Callable[[str, str], Any] | None = None,
) -> list[Any]:
    """
    Parse function call arguments from a kernel declaration.

    Args:
        declaration: The kernel function declaration string.
        function_args: List of function argument specifications.
        function_params: List of function parameters from TVM IR.
        desc_name_map: Optional mapping for descriptor names.
        desc_name_var_map: Optional mapping from descriptor names to TVM variables.
        transform_arg: Optional function to transform each argument (name, type) -> result.

    Returns:
        List of parsed call arguments.
    """
    pattern = r"[,\s]*(?:\w+\s*\*+\s*__restrict__\s+)?(\w+)"
    matches = re.findall(pattern, declaration)
    call_args = []

    for i, match in enumerate(matches):
        for arg in function_args:
            if arg["name"] == match:
                if transform_arg is not None:
                    call_args.append(transform_arg(match, arg["type"]))
                else:
                    call_args.append(match)
            elif maybe_desc_name(arg["name"], matches, i, desc_name_map):
                if transform_arg is not None:
                    call_args.append(transform_arg(match, "None"))
                else:
                    call_args.append(match)
                if desc_name_var_map is not None and function_params is not None:
                    assert len(call_args) <= len(function_params), f"Too many arguments: {len(call_args)} > {len(function_params)}"
                    desc_name_var_map[match] = function_params[len(call_args) - 1]

    return call_args


class TMADescriptorParams:
    """Parsed TMA descriptor parameters."""

    def __init__(self, handle_name: str, dtype: str, tensor_rank: int, global_address: Any, is_img2col: bool = False):
        self.handle_name = handle_name
        self.dtype = dtype
        self.tensor_rank = tensor_rank
        self.global_address = global_address
        self.is_img2col = is_img2col

        # Common fields
        self.global_dim: list[str] = []
        self.global_stride: list[str] = []
        self.element_strides: list[str] = []
        self.interleave: str = ""
        self.swizzle: str = ""
        self.l2_promotion: str = ""
        self.oob_fill: str = ""

        # Tiled-specific fields
        self.box_dim: list[str] = []

        # Im2col-specific fields
        self.lower_corner: list[str] = []
        self.upper_corner: list[str] = []
        self.smem_box_channel: str = ""
        self.smem_box_pixel: str = ""


def parse_tma_descriptor_args(
    tma_descriptor_args: dict[tvm.tirx.Var, list[Any]],
    desc_name_map: dict[str, str],
    desc_name_var_map: dict[str, tvm.tirx.Var],
    pythonic_expr_func: Callable[[Any], str],
) -> list[TMADescriptorParams]:
    """
    Parse TMA descriptor arguments into structured parameters.

    Args:
        tma_descriptor_args: Dictionary mapping TMA descriptor variables to their arguments.
        desc_name_map: Mapping from descriptor handles to parameter names.
        desc_name_var_map: Mapping from descriptor handles to TVM variables.
        pythonic_expr_func: Function to convert TVM expressions to strings.

    Returns:
        List of parsed TMA descriptor parameters.
    """
    if not tma_descriptor_args:
        return []

    results = []

    for handle_name, _ in desc_name_map.items():
        assert handle_name in desc_name_var_map, f"Handle name {handle_name} not found in desc_name_var_map"
        desc_var = desc_name_var_map[handle_name]

        assert desc_var in tma_descriptor_args, f"TMA descriptor {desc_var} not found in {tma_descriptor_args}"
        args = tma_descriptor_args[desc_var]

        # Skip __tvm_tensormap_create_tiled and second element (like CUDA version)
        if len(args) < 3:
            raise ValueError(f"TMA descriptor args too short: {len(args)} elements, expected at least 3")

        tma_create_str, _, dtype, tensor_rank, global_address, *remaining_args = args

        is_img2col = tma_create_str.value == "__tvm_tensormap_create_im2col"

        # Convert basic fields
        dtype = pythonic_expr_func(dtype)
        tensor_rank = int(pythonic_expr_func(tensor_rank))

        # Validate tensor_rank
        if not isinstance(tensor_rank, int) or tensor_rank <= 0:
            raise ValueError(f"Invalid tensor_rank: {tensor_rank}. Must be a positive integer")

        global_address = pythonic_expr_func(global_address)
        params = TMADescriptorParams(handle_name, dtype, tensor_rank, global_address, is_img2col)

        if not is_img2col:
            # Tiled mode
            expected_args_len = 4 * tensor_rank + 4
            if len(remaining_args) < expected_args_len:
                raise ValueError(
                    f"Insufficient remaining args: got {len(remaining_args)}, expected {expected_args_len} for tensor_rank {tensor_rank}"
                )

            # Extract dimensions and strides
            params.global_dim = [pythonic_expr_func(i) for i in remaining_args[:tensor_rank]]
            params.global_stride = [pythonic_expr_func(i) for i in remaining_args[tensor_rank : 2 * tensor_rank]]
            params.box_dim = [pythonic_expr_func(i) for i in remaining_args[2 * tensor_rank : 3 * tensor_rank]]
            params.element_strides = [pythonic_expr_func(i) for i in remaining_args[3 * tensor_rank : 4 * tensor_rank]]

            # Extract remaining parameters
            try:
                interleave, swizzle, l2_promotion, oob_fill = remaining_args[4 * tensor_rank : 4 * tensor_rank + 4]
                params.interleave = pythonic_expr_func(interleave)
                params.swizzle = pythonic_expr_func(swizzle)
                params.l2_promotion = pythonic_expr_func(l2_promotion)
                params.oob_fill = pythonic_expr_func(oob_fill)
            except ValueError as e:
                raise ValueError("Failed to unpack the final 4 TMA parameters (interleave, swizzle, l2Promotion, oobFill)") from e
        else:
            # Im2col mode
            expected_args_len = 5 * tensor_rank + 2
            if len(remaining_args) < expected_args_len:
                raise ValueError(
                    f"Insufficient remaining args: got {len(remaining_args)}, expected {expected_args_len} for tensor_rank {tensor_rank}"
                )

            # Extract dimensions and strides
            params.global_dim = [pythonic_expr_func(i) for i in remaining_args[:tensor_rank]]
            params.global_stride = [pythonic_expr_func(i) for i in remaining_args[tensor_rank : 2 * tensor_rank]]
            params.element_strides = [pythonic_expr_func(i) for i in remaining_args[2 * tensor_rank : 3 * tensor_rank]]
            params.lower_corner = [pythonic_expr_func(i) for i in remaining_args[3 * tensor_rank : 4 * tensor_rank - 2]]
            params.upper_corner = [pythonic_expr_func(i) for i in remaining_args[4 * tensor_rank - 2 : 5 * tensor_rank - 4]]

            # Extract remaining parameters
            try:
                smem_box_pixel, smem_box_channel, interleave, swizzle, l2_promotion, oob_fill = remaining_args[
                    5 * tensor_rank - 4 : 5 * tensor_rank + 2
                ]
                params.smem_box_pixel = pythonic_expr_func(smem_box_pixel)
                params.smem_box_channel = pythonic_expr_func(smem_box_channel)
                params.interleave = pythonic_expr_func(interleave)
                params.swizzle = pythonic_expr_func(swizzle)
                params.l2_promotion = pythonic_expr_func(l2_promotion)
                params.oob_fill = pythonic_expr_func(oob_fill)
            except ValueError as e:
                raise ValueError(
                    "Failed to unpack the final 6 TMA parameters "
                    "(smem_box_pixel, smem_box_channel, interleave, swizzle, l2Promotion, oobFill)"
                ) from e

        results.append(params)

    return results
