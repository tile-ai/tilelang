from __future__ import annotations

import tvm_ffi
from tvm_tirx import ir, tirx
from tvm_tirx.ir import For, ForKind, IntImm, Op, RegionStmt, TensorLoad, TensorStore, Var
from tvm_tirx.tirx import Function
from tvm_tirx.tirx.transform import function_pass


_LAUNCH_THREAD_OP = Op.get("tirx.launch_thread")


def AddWrapperForSingleBufStore():
    """
    Creates a TIRx pass that wraps single fragment tensor stores with parallel loops.

    This transformation adds T.Parallel wrappers around tensor stores that:
    1. Access fragment tensors with index 0
    2. Are not inside existing tile operations or thread bindings
    3. Don't access fragment tensors with non-zero indices

    Returns:
        A function_pass that applies the transformation
    """

    def pass_fn(func: Function, mod, ctx):
        # Counter for tracking nested tile operations
        tile_operation_depth = 0
        # Set of variables bound to threads
        thread_binding_vars: set[Var] = set()

        def get_used_variables(operation) -> set[Var]:
            used_variables: set[Var] = set()

            def visit_variable(node):
                if isinstance(node, Var):
                    used_variables.add(node)

            tvm_ffi.structural_walk(operation, visit_variable)
            return used_variables

        def collect_buffer_accesses(statement) -> tuple[list[Var], list[Var]]:
            accessed_tensors: set[Var] = set()

            def visit_access(node):
                if isinstance(node, TensorLoad) and tirx.is_tensor_var(node.source):
                    accessed_tensors.add(node.source)
                elif isinstance(node, TensorStore) and tirx.is_tensor_var(node.dest):
                    accessed_tensors.add(node.dest)

            tvm_ffi.structural_walk(statement, visit_access)

            local_buffers: list[Var] = []
            fragment_buffers: list[Var] = []
            for tensor in accessed_tensors:
                scope = str(tensor.scope())
                if scope == "local.fragment":
                    fragment_buffers.append(tensor)
                elif scope.startswith("local"):
                    local_buffers.append(tensor)
            return local_buffers, fragment_buffers

        def collect_buffer_indices(statement) -> dict[Var, list]:
            tensor_to_indices: dict[Var, list] = {}

            def visit_access(node):
                if isinstance(node, TensorLoad) and tirx.is_tensor_var(node.source):
                    tensor_to_indices[node.source] = list(node.indices)
                elif isinstance(node, TensorStore) and tirx.is_tensor_var(node.dest):
                    tensor_to_indices[node.dest] = list(node.indices)

            tvm_ffi.structural_walk(statement, visit_access)
            return tensor_to_indices

        def is_tile_operation_loop(loop: For) -> bool:
            return loop.kind == ForKind.PARALLEL or (loop.annotations is not None and "num_stages" in loop.annotations)

        def on_region(stmt: RegionStmt, mutator):
            if stmt.op.same_as(_LAUNCH_THREAD_OP):
                for param in stmt.body_params:
                    thread_binding_vars.add(param)
            return mutator.default_mutate(stmt)

        def on_for(stmt: For, mutator):
            nonlocal tile_operation_depth
            is_tile = is_tile_operation_loop(stmt)
            if is_tile:
                tile_operation_depth += 1
            try:
                return mutator.default_mutate(stmt)
            finally:
                if is_tile:
                    tile_operation_depth -= 1

        def on_store(stmt: TensorStore, mutator):
            mutated = mutator.default_mutate(stmt)
            if not isinstance(mutated, TensorStore):
                return mutated

            used_variables = get_used_variables(mutated)
            thread_bound_variables = used_variables.intersection(thread_binding_vars)

            # Only transform if not inside tile operations and no thread bindings
            if tile_operation_depth == 0 and len(thread_bound_variables) == 0:
                _, fragment_buffers = collect_buffer_accesses(mutated)
                if len(fragment_buffers) == 0:
                    return mutated

                # Validate fragment tensor indices - only index 0 is supported
                buffer_indices = collect_buffer_indices(mutated)
                for tensor, indices in buffer_indices.items():
                    if str(tensor.scope()) != "local.fragment":
                        continue
                    for index in indices:
                        if isinstance(index, IntImm) and int(index.value) != 0:
                            raise ValueError(
                                f"Fragment buffer access with non-zero index [{index}] is not supported. "
                                "Only fragment[0] access is allowed."
                            )

                # Wrap fragment[0] access with T.Parallel loop
                return For(Var("_", "int32"), 0, 1, 1, ForKind.PARALLEL, [mutated], loc=mutated.loc)

            return mutated

        new_body = tvm_ffi.structural_mutate(
            func.body,
            [
                (RegionStmt, on_region),
                (For, on_for),
                (TensorStore, on_store),
            ],
        )

        return func.with_body(new_body, loc=func.loc)

    return function_pass(pass_fn, opt_level=0, name="tl.AddWrapperForSingleBufStore")
