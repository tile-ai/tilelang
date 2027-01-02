"""Serial metadata lowering, independent of the Ascend AI Core scheduler."""

from __future__ import annotations

from tvm import DataType, IRModule, tirx
from tvm.target import Target

import tilelang
from tilelang.backend.pass_pipeline import PassPipeline
from tilelang.ir import get_buffer_span, get_prim_func_span, get_stmt_span

LOCAL_MEMORY_LIMIT = 32768
_SCALAR_DTYPES = {"bool", "int32", "uint32", "int64", "uint64", "float32"}
_AI_CORE_SCOPES = {"CUBE": "T.Cube", "VECTOR": "T.Vector", "SIMD_VF": "T.SimdVF", "SIMT_VF": "T.SimtVF"}


def _validate_func(func):
    host_symbols = {param for param in func.params if str(param.dtype) != "handle"}

    def collect_symbol(node):
        if isinstance(node, tirx.Var):
            host_symbols.add(node)

    for parameter in func.buffer_map.values():
        for expression in [*parameter.shape, *parameter.strides, parameter.elem_offset]:
            tirx.stmt_functor.post_order_visit(expression, collect_symbol)
    local_bytes = 0
    seen_allocations = set()

    def fail(node, message):
        name = str(func.attrs.get("global_symbol", "<metadata>")) if func.attrs else "<metadata>"
        if isinstance(node, tirx.Stmt):
            span = get_stmt_span(node)
        elif isinstance(node, tirx.Buffer):
            span = get_buffer_span(node)
        else:
            span = getattr(node, "span", None)
        span = span or get_prim_func_span(func)
        location = f" at {span.source_name.name}:{span.line}" if span and span.source_name else ""
        raise ValueError(f"ascend_aicpu kernel {name}{location}: {message}")

    def check_buffer(buf, node):
        if buf.scope() not in ("global", "local", "local.var", ""):
            fail(node, f"buffer {buf.name!r} uses unsupported scope {buf.scope()!r}; use GM or small local arrays")
        if str(buf.dtype) not in _SCALAR_DTYPES:
            fail(node, f"unsupported buffer dtype {buf.dtype}; use int32/64, uint32/64, float32 or bool")

    def check_call(call, diagnostic_node):
        if not hasattr(call.op, "name"):
            return
        name = call.op.name
        if name.startswith("tl.") and not (name in ("tl.tileop.copy", "tl.tileop.fill", "tl.region") or name.startswith("tl.launch_")):
            fail(diagnostic_node, f"unsupported operation {name}; use scalar expressions and serial GM access")
        if any(part in name for part in ("atomic", "thread_allreduce", "warp", "shuffle", "tvm_storage_sync", "ptx", "tvm_mma")):
            fail(diagnostic_node, f"unsupported operation {name}; use single-task serial updates")

    def visit(node):
        nonlocal local_bytes
        if isinstance(node, tirx.SBlock) and node.name_hint in _AI_CORE_SCOPES:
            fail(node, f"unsupported AI Core scope {_AI_CORE_SCOPES[node.name_hint]}; use scalar expressions and T.serial")
        if isinstance(node, tirx.AttrStmt) and node.attr_key in ("tl.simdvf_scope", "tl.simtvf_scope"):
            capability = "T.SimdVF" if node.attr_key == "tl.simdvf_scope" else "T.SimtVF"
            fail(node, f"unsupported AI Core scope {capability}; use scalar expressions and T.serial")
        if isinstance(node, tirx.Evaluate) and isinstance(node.value, tirx.Call):
            # Calls have no statement span; report their enclosing source statement.
            check_call(node.value, node)
        if isinstance(node, tirx.For):
            unit_grid = (
                node.kind == tirx.ForKind.THREAD_BINDING
                and node.thread_binding.thread_tag == "blockIdx.x"
                and isinstance(node.extent, tirx.IntImm)
                and int(node.extent) == 1
            )
            if not unit_grid and node.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED):
                fail(node, "only serial/unrolled loops are supported; replace T.Parallel/vectorized/thread bindings with T.serial")
            if node.annotations:
                fail(node, "pipelined and persistent loops are not supported; use finite serial metadata loops")
        if isinstance(node, tirx.BufferLoad | tirx.BufferStore):
            check_buffer(node.buffer, node)
        buffers = []
        if isinstance(node, tirx.AllocBuffer):
            buffers = [node.buffer]
        elif isinstance(node, tirx.SBlock):
            buffers = list(node.alloc_buffers)
        for buf in buffers:
            check_buffer(buf, node)
            identity = buf.data
            if identity in seen_allocations:
                continue
            seen_allocations.add(identity)
            if buf.scope() == "global":

                def check_dimension(node):
                    if isinstance(node, tirx.BufferLoad) or (isinstance(node, tirx.Var) and node not in host_symbols):
                        fail(
                            node,
                            "GM workspace dimensions must use host-visible input shapes/scalars; use preallocated capacity for device-derived sizes",
                        )

                for dimension in buf.shape:
                    tirx.stmt_functor.post_order_visit(dimension, check_dimension)
            if buf.scope() != "global":
                size = (DataType(buf.dtype).bits + 7) // 8
                for dim in buf.shape:
                    if not isinstance(dim, tirx.IntImm):
                        fail(node, "local arrays must have static size; use GM workspace")
                    size *= int(dim)
                local_bytes += size
                if local_bytes > LOCAL_MEMORY_LIMIT:
                    fail(node, f"local arrays exceed {LOCAL_MEMORY_LIMIT} bytes; use GM workspace")
        if isinstance(node, tirx.PrimExpr):
            dtype = str(node.dtype)
            if dtype not in _SCALAR_DTYPES and dtype not in ("handle", "void", ""):
                fail(node, f"unsupported expression dtype {dtype}; use scalar int32/64, uint32/64, float32 or bool")
        if isinstance(node, tirx.Call):
            check_call(node, node)
        if (
            isinstance(node, tirx.AttrStmt)
            and node.attr_key == "thread_extent"
            and (not isinstance(node.value, tirx.IntImm) or int(node.value) != 1)
        ):
            fail(node, "only a single logical task T.Kernel(1) is supported")
        return True

    for buf in func.buffer_map.values():
        check_buffer(buf, func)
    # Reject enclosing hardware scopes/operations before their implementation details.
    tirx.stmt_functor.pre_order_visit(func.body, visit)


def _validate(mod):
    for func in mod.functions.values():
        if isinstance(func, tirx.PrimFunc):
            _validate_func(func)


def AicpuPassPipelineBody(mod: IRModule, target: Target) -> IRModule:
    _validate(mod)
    mod = tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch(
        lower_grid_binding=True,
        lower_thread_binding=False,
        default_threads=None,
        unsupported_annotations=["cluster_dims"],
    )(mod)
    mod = tilelang.transform.LegalizeNegativeIndex()(mod)
    mod = tilelang.transform.InjectAssumes()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.IfStmtBinding()(mod)
    mod = tilelang.transform.LayoutInference()(mod)
    mod = tilelang.transform.LowerTileOp()(mod)
    mod = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    mod = tilelang.transform.LowerAccessPtr()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.PlanAndUpdateBufferAllocationLocation()(mod)
    mod = tilelang.transform.HoistGlobalBufferAllocations()(mod)
    mod = tilelang.transform.LowerOpaqueBlock()(mod)
    mod = tilelang.transform.FlattenBuffer()(mod)
    mod = tilelang.transform.StorageRewrite()(mod)
    mod = tilelang.transform.UnrollLoop()(mod)
    mod = tirx.transform.Simplify()(mod)
    mod = tirx.transform.RemoveNoOp()(mod)
    mod = tirx.transform.VerifyMemory()(mod)
    mod = tirx.transform.AnnotateEntryFunc()(mod)
    mod = tilelang.transform.AnnotateDeviceRegions()(mod)
    mod = tilelang.transform.SplitHostDevice()(mod)
    mod = tilelang.transform.AnnotateReadOnlyParams()(mod)
    mod = _lower_host_workspace(mod)
    mod = tilelang.transform.MakePackedAPI()(mod)
    mod = tilelang.transform.LowerDeviceKernelLaunch()(mod)
    return mod


def _lower_host_workspace(mod):
    """Use Torch's environment allocator rather than the device API allocator."""
    from tvm.ir import CallingConv

    updated = {}
    for global_var, func in mod.functions.items():
        if not isinstance(func, tirx.PrimFunc) or func.attrs.get("calling_conv", 0) == CallingConv.DEVICE_KERNEL_LAUNCH:
            updated[global_var] = func
            continue
        allocations = []

        def lower(node, allocations=allocations):
            if isinstance(node, tirx.AllocBuffer) and node.buffer.scope() == "global":
                buf = node.buffer
                size = tirx.IntImm("int64", (DataType(buf.dtype).bits + 7) // 8)
                for dim in buf.shape:
                    size *= tirx.Cast("int64", dim)
                allocations.append(buf.data)
                allocate = tirx.call_packed("tl.aicpu.alloc_workspace", size)
                allocate = tirx.Call("handle", allocate.op, allocate.args)
                return tirx.SeqStmt([tirx.Bind(buf.data, allocate), tirx.DeclBuffer(buf)])
            return None

        body = tirx.stmt_functor.ir_transform(func.body, None, lower)
        if allocations:
            # The native host-module wrapper releases owners on every return,
            # including packed-call failures; device tickets own separate leases.
            func = func.with_body(body).with_attr("tl.aicpu.workspace_scope", 1)
        updated[global_var] = func
    return IRModule(updated, attrs=mod.attrs)


PIPELINE = PassPipeline("ascend_aicpu", AicpuPassPipelineBody)
