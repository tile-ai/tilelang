"""Preserve host tensor extents for opt-in Ascend exception dumps."""

from __future__ import annotations

from tvm import DataType, IRModule, arith, ir, tirx

EXCEPTION_DUMP_ATTR = "tl.ascend_exception_dump_tensors"
EXCEPTION_DUMP_TAG = "tl.ascend_exception_dump.v1"
MAX_DUMP_TENSORS = 16
# Each attribute entry is [pointer_arg_index, numel_arg_index, acl_dtype, bits].
# Indices refer to the split device signature, whose order can differ from the
# user function. The runtime appends the record as opaque trailing bytes;
# kernel codegen only prints the ordinary parameters, including these lengths.

# Values from aclDataType. Other byte-addressable scalar types use ACL_UINT8
# and a byte count, preserving their storage without inventing a CANN dtype.
_ACL_DTYPES = {
    "float32": 0,
    "float16": 1,
    "int8": 2,
    "int32": 3,
    "uint8": 4,
    "int16": 6,
    "uint16": 7,
    "uint32": 8,
    "int64": 9,
    "uint64": 10,
    "float64": 11,
    "bool": 12,
    "bfloat16": 27,
}


def annotate_exception_dump(mod: IRModule) -> IRModule:
    """Append host-computed tensor lengths after SplitHostDevice.

    The host still owns its buffer map here, including dynamic shapes. Device
    pointers alone no longer retain that information after LowerAccessPtr.
    Keeping lengths as ordinary scalar kernel arguments lets the existing host
    codegen, launch lowering and serialized FunctionInfo carry them unchanged.
    """
    analyzer = arith.Analyzer()
    plans = {}
    updates = {}

    for global_var, func in mod.functions.items():
        if not isinstance(func, tirx.PrimFunc):
            continue
        # Match by data Var identity, not printed names. DMA-only device bodies
        # may already have lost Buffer nodes, while the host map still has shape.
        buffers = {buffer.data: buffer for buffer in func.buffer_map.values()}

        workspaces = {}

        def collect_allocations(node, workspaces=workspaces):
            # AscendDeviceAPI cannot allocate host workspaces. Detect both IR
            # forms so dump mode reports them instead of silently omitting them.
            if isinstance(node, tirx.AllocBuffer):
                workspaces[node.buffer.data] = node.buffer
            elif isinstance(node, tirx.SBlock):
                for buffer in node.alloc_buffers:
                    workspaces[buffer.data] = buffer

        tirx.stmt_functor.post_order_visit(func.body, collect_allocations)

        def rewrite_call(node, buffers=buffers, workspaces=workspaces):
            if not isinstance(node, tirx.Call) or not isinstance(node.op, ir.GlobalVar):
                return None
            callee = mod[node.op]
            if not isinstance(callee, tirx.PrimFunc) or not callee.attrs:
                return None
            target = callee.attrs.get("target")
            if target is None or target.kind.name != "ascend":
                return None
            if "code_block_source" in callee.attrs:
                raise ValueError("Ascend exception dump does not support source-code kernels")
            metadata = []
            lengths = []
            for pointer_index, argument in enumerate(node.args):
                buffer = buffers.get(argument) if isinstance(argument, tirx.Var) else None
                if buffer is None:
                    workspace = workspaces.get(argument) if isinstance(argument, tirx.Var) else None
                    if workspace is not None:
                        raise ValueError(f"Ascend exception dump does not support host-allocated workspace '{workspace.name}'")
                    continue
                dtype = str(buffer.dtype)
                storage_dtype = DataType(dtype)
                acl_dtype = _ACL_DTYPES.get(dtype)
                raw_bytes = acl_dtype is None
                if raw_bytes and (storage_dtype.lanes != 1 or storage_dtype.bits == 0 or storage_dtype.bits % 8):
                    # Packed/scalable/vector storage needs a proven physical
                    # layout; rounding logical bits can overread an allocation.
                    raise ValueError(f"Ascend exception dump does not support tensor dtype {dtype}: storage byte size is unknown")
                # Canonical lowering may materialize dense strides explicitly.
                # Only reject layouts with holes or an unknown starting offset.
                if buffer.strides:
                    expected_stride = tirx.const(1, "int64")
                    for stride, extent in zip(reversed(buffer.strides), reversed(buffer.shape)):
                        # A singleton axis never changes the addressed offset.
                        if analyzer.can_prove_equal(extent, 1):
                            continue
                        if not analyzer.can_prove_equal(stride, expected_stride):
                            raise ValueError("Ascend exception dump requires contiguous tensor buffers")
                        expected_stride = expected_stride * tirx.Cast("int64", extent)
                if not analyzer.can_prove_equal(buffer.elem_offset, 0):
                    raise ValueError("Ascend exception dump requires a zero tensor element offset")
                elements = tirx.const(1, "uint64")
                for dimension in buffer.shape:
                    # Widen each factor before multiplying; casting only the
                    # product would preserve an earlier int32 overflow.
                    elements = elements * tirx.Cast("uint64", dimension)
                if raw_bytes:
                    elements = elements * (storage_dtype.bits // 8)
                elements = analyzer.simplify(elements)
                bits = 8 if raw_bytes or dtype == "bool" else storage_dtype.bits
                metadata.append((pointer_index, len(callee.params) + len(lengths), 4 if raw_bytes else acl_dtype, bits))
                lengths.append(elements)
            if len(metadata) > MAX_DUMP_TENSORS:
                raise ValueError(f"Ascend exception dump supports at most {MAX_DUMP_TENSORS} tensors per kernel")
            previous = plans.get(node.op)
            # Calls to one device function share its parameter layout, but may
            # supply different runtime lengths for their dynamic buffers.
            if previous is not None and previous != metadata:
                raise ValueError("Ascend exception dump requires consistent tensor arguments at each kernel call")
            plans[node.op] = metadata
            return tirx.Call(node.dtype, node.op, [*node.args, *lengths], annotations=node.annotations, span=node.span)

        body = tirx.stmt_functor.ir_transform(func.body, None, rewrite_call, ["tirx.Call"])
        updates[global_var] = func.with_body(body, span=func.span)

    for global_var, metadata in plans.items():
        func = updates[global_var]
        name = str(func.attrs.get("global_symbol", global_var.name_hint))
        if len(name.encode("utf-8")) >= 128:
            raise ValueError("Ascend exception dump kernel names must contain fewer than 128 UTF-8 bytes")
        params = [*func.params, *(tirx.Var(f"__tl_dump_numel_{i}", "uint64") for i in range(len(metadata)))]
        func = tirx.PrimFunc(params, func.body, func.ret_type, func.buffer_map, func.attrs, func.span)
        updates[global_var] = func.with_attr(EXCEPTION_DUMP_ATTR, [list(entry) for entry in metadata])

    result = mod.clone()
    for global_var, func in updates.items():
        result.update_func(global_var, func)
    return result
