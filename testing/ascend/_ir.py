"""Small IR builders and inspection helpers for host-only Ascend pass tests.

The scheduling prefix ends at the requested pass. It deliberately excludes
device lowering, code generation, and compilation. Tests of a pass with an
already prepared input should call that pass directly instead.
"""

import tvm_ffi
import tvm_tirx
from tvm_tirx import ir, tirx

import tilelang
from tilelang.ascend import transform as ascend


def seq(*stmts):
    return stmts[0] if len(stmts) == 1 else ir.SeqStmt(stmts)


def region(buffer, mask, indices=None, shape=None):
    return ir.Call(
        ir.Op.get("tl.region"),
        [buffer[tuple(indices or [0] * len(buffer.shape))], mask, *(shape or buffer.shape)],
        ty="handle",
    )


def copy(src, dst, *, src_indices=None, dst_indices=None, src_shape=None, dst_shape=None, annotations=None):
    args = [region(src, 1, src_indices, src_shape), region(dst, 2, dst_indices, dst_shape)]
    attrs = dict(annotations) if annotations else {}
    if "sub_blockid" in attrs:
        sub_blockid = attrs.pop("sub_blockid")
        args.append(ir.IntImm("int32", sub_blockid) if isinstance(sub_blockid, int) else sub_blockid)
        attrs["has_sub_blockid"] = ir.IntImm("int32", 1)
    if "l0_pitch" in attrs:
        l0_pitch = attrs.pop("l0_pitch")
        args.append(ir.IntImm("int32", l0_pitch) if isinstance(l0_pitch, int) else l0_pitch)
        attrs["has_l0_pitch"] = ir.IntImm("int32", 1)
    return ir.Evaluate(
        ir.Call(
            ir.Op.get("tl.tileop.ascend_copy"),
            args,
            attrs=attrs or None,
            ty="handle",
        )
    )


def kernel(body, *, buffers=(), params=(), annotations=None):
    allocs = [ir.Bind(b, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[b.ty], ty=b.ty)) for b in buffers]
    body_stmts = list(body.seq) if isinstance(body, ir.SeqStmt) else [body]
    root_body = ir.SeqStmt([*allocs, *body_stmts])
    attrs = dict(annotations or {})
    attrs.setdefault("tl.block_name", "tilelang_root")
    root = ir.RegionStmt(ir.Op.get("tl.kernel_root"), [], [], ir.DictAttrs(attrs), root_body, [])
    func = tirx.Function(
        list(params),
        ir.SeqStmt([root]),
        None,
        ir.DictAttrs({"global_symbol": "main", "target": tvm_tirx.target.Target("ascend")}),
    )
    return tvm_tirx.IRModule({"main": func})


def nodes(ir_node, kind):
    found = []
    if isinstance(ir_node, tvm_tirx.IRModule):
        for func in ir_node.functions.values():
            if isinstance(func, tirx.Function):
                tvm_ffi.structural_walk(
                    func.body,
                    lambda node: found.append(node) if isinstance(node, kind) else None,
                    order="post",
                )
        return found
    if isinstance(ir_node, tirx.Function):
        ir_node = ir_node.body
    tvm_ffi.structural_walk(
        ir_node,
        lambda node: found.append(node) if isinstance(node, kind) else None,
        order="post",
    )
    return found


def calls(ir_node, name):
    return [node for node in nodes(ir_node, ir.Call) if isinstance(node.op, ir.Op) and node.op.name == name]


def schedule_snapshots(program, pass_names, *, auto_schedule=True, infer_layouts=False):
    """Run the scheduling prerequisites and stop at the last requested boundary.

    This helper accepts frontend programs, including explicit unrolls and dual
    copies. Tests needing physical layouts can opt into layout inference or
    supply an input whose layouts are already canonical.
    """
    pipeline = (
        ascend.NormalizeControlFlowForSchedule,
        ascend.NormalizeConflictHints,
        ascend.MaterializeScheduleUnits,
        ascend.AssignCore,
        ascend.AnnotateMultiBufferEligible,
        ascend.EstimateLatency,
        ascend.AutoSchedule,
        ascend.PrepareMultiBuffer,
        ascend.ResolveCore,
        ascend.InsertSync,
        ascend.MaterializeMultiBuffer,
        ascend.LowerScheduledTIR,
        ascend.RestoreWhileLoops,
    )
    if not auto_schedule:
        pipeline = tuple(factory for factory in pipeline if factory != ascend.EstimateLatency)

    # For sync-only tests, the fixture supplies source order, explicit stages,
    # and explicit buffer counts. Fill only unspecified stages with zero; no
    # latency estimate or solver is needed to construct this scheduled input.
    def use_source_order(mod):
        def assign_stage(node):
            if "tl.schedule_unit" in node.attrs and int(node.attrs["tl.schedule_unit"]["stage"]) < 0:
                new_attrs = dict(node.attrs)
                unit_meta = dict(node.attrs["tl.schedule_unit"])
                unit_meta["stage"] = ir.IntImm("int64", 0)
                new_attrs["tl.schedule_unit"] = unit_meta
                return ir.RegionStmt(
                    node.op,
                    node.args,
                    node.body_params,
                    ir.DictAttrs(new_attrs),
                    node.body,
                    node.result_vars,
                    loc=node.loc,
                )
            return node

        return tvm_tirx.IRModule(
            {gvar: func.with_body(tvm_ffi.structural_map(func.body, (ir.RegionStmt, assign_stage))) for gvar, func in mod.functions.items()}
        )

    requested = set(pass_names)
    available = {"tl." + factory.__name__ for factory in pipeline}
    if not requested:
        raise ValueError("At least one scheduling pass must be requested")
    if not requested <= available:
        raise ValueError(f"Unknown or disabled scheduling passes: {sorted(requested - available)}")
    snapshots = {}
    target = tvm_tirx.target.Target("ascend")
    mod = tvm_tirx.IRModule({"main": program.with_attr("global_symbol", "main")})
    mod = tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch(
        lower_grid_binding=True,
        lower_thread_binding=False,
        default_threads=None,
        unsupported_annotations=["cluster_dims"],
        launch_dim_tags=["cthread"],
    )(mod)
    mod = tilelang.transform.AddWrapperForSingleBufStore()(mod)
    mod = tilelang.transform.InjectAssumes()(mod)
    mod = ascend.RewriteDualCopy()(mod)
    mod = ascend.UnrollLoopSkipVF()(mod)
    mod = tilelang.transform.Simplify()(mod)
    if infer_layouts:
        mod = ascend.AscendLayoutInference()(mod)
        mod = ascend.NormalizeAscendFractalStorage()(mod)
    for factory in pipeline:
        if not auto_schedule and factory == ascend.AutoSchedule:
            mod = use_source_order(mod)
        else:
            mod = factory()(mod)
        name = "tl." + factory.__name__
        if name in requested:
            snapshots[name] = mod
            if snapshots.keys() == requested:
                return snapshots


def schedule(program, through="InsertSync", *, auto_schedule=True, infer_layouts=False):
    name = "tl." + through
    return schedule_snapshots(program, {name}, auto_schedule=auto_schedule, infer_layouts=infer_layouts)[name]


def statements(ir_node, ancestors=()):
    """Yield statements with their lexical parents, without inspecting text."""
    if isinstance(ir_node, tvm_tirx.IRModule):
        ir_node = ir_node["main"].body
    elif isinstance(ir_node, tirx.Function):
        ir_node = ir_node.body
    yield ir_node, ancestors
    parents = (*ancestors, ir_node)
    if isinstance(ir_node, ir.SeqStmt):
        children = ir_node.seq
    elif isinstance(ir_node, ir.If):
        children = [ir_node.then_case] + ([ir_node.else_case] if ir_node.else_case is not None else [])
    elif isinstance(ir_node, (ir.RegionStmt, ir.For, ir.While)):
        children = [ir_node.body]
    else:
        children = []
    for child in children:
        yield from statements(child, parents)


def allocated_buffer(ir_node, name):
    return next(
        b.var
        for b in nodes(ir_node, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.alloc_tensor" and b.var.name == name
    )


def task_core_masks(ir_node, op_name):
    return {
        int(task.attrs["tl.ascend_task"]["core_mask"])
        for task in nodes(ir_node, ir.RegionStmt)
        if "tl.ascend_task" in task.attrs and calls(task.body, op_name)
    }
