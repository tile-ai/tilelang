import tilelang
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


if __name__ == "__main__":
    tilelang.testing.main()
