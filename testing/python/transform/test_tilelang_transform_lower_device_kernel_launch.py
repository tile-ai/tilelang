import tilelang
import tilelang.testing
import tvm_tirx


def test_same_device_cross_target_call_uses_callee_global_symbol():
    callee_gvar = tvm_tirx.ir.GlobalVar("callee_hint")
    callee = (
        tvm_tirx.tirx.Function([], tvm_tirx.ir.SeqStmt([tvm_tirx.ir.Evaluate(0)]))
        .with_attr("target", tvm_tirx.target.Target("llvm"))
        .with_attr("global_symbol", "actual_callee")
    )
    caller = (
        tvm_tirx.tirx.Function(
            [],
            tvm_tirx.ir.SeqStmt([tvm_tirx.ir.Evaluate(tvm_tirx.ir.Call(callee_gvar, [], ty=tvm_tirx.ir.PrimType("int32")))]),
        )
        .with_attr("target", tvm_tirx.target.Target({"kind": "llvm", "mcpu": "generic"}))
        .with_attr("global_symbol", "caller")
    )
    mod = tvm_tirx.IRModule({callee_gvar: callee, "caller": caller})

    after = tilelang.transform.LowerDeviceKernelLaunch()(mod)
    call = after["caller"].body[0].value

    assert call.op.same_as(tvm_tirx.ir.Op.get("tirx.call_extern"))
    assert call.args[0].value == "actual_callee"


@tilelang.testing.requires_cuda
def test_cuda_kernel_launch_emits_cuda_launch_fields():
    import tilelang.language as T

    @T.prim_func
    def main(A: T.Tensor((128,), T.float32)):
        with T.Kernel(4, threads=32) as bx:
            tx = T.get_thread_binding()
            smem = T.alloc_shared((32,), T.float32, scope="shared.dyn")
            smem[tx] = A[bx * 32 + tx]
            A[bx * 32 + tx] = smem[tx]

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_90"})
    artifact = tilelang.lower(main, target=target)
    dev_funcs = list(artifact.device_mod.functions.values())
    assert len(dev_funcs) == 1
    dev_fn = dev_funcs[0]
    assert "tirx.kernel_launch_params" not in dev_fn.attrs
    launch_fields = [str(f) for f in dev_fn.attrs["cuda.launch_fields"]]
    assert "grid.x" in launch_fields
    assert "block.x" in launch_fields
    assert "dynamic_smem_bytes" in launch_fields


if __name__ == "__main__":
    tilelang.testing.main()
