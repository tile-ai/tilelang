import tilelang
from tilelang import tvm


def test_same_device_cross_target_call_uses_callee_global_symbol():
    callee_gvar = tvm.ir.GlobalVar("callee_hint")
    callee = (
        tvm.tirx.Function([], tvm.ir.SeqStmt([tvm.ir.Evaluate(0)]))
        .with_attr("target", tvm.target.Target("llvm"))
        .with_attr("global_symbol", "actual_callee")
    )
    caller = (
        tvm.tirx.Function(
            [],
            tvm.ir.SeqStmt([tvm.ir.Evaluate(tvm.ir.Call(callee_gvar, [], ty=tvm.ir.PrimType("int32")))]),
        )
        .with_attr("target", tvm.target.Target({"kind": "llvm", "mcpu": "generic"}))
        .with_attr("global_symbol", "caller")
    )
    mod = tvm.IRModule({callee_gvar: callee, "caller": caller})

    after = tilelang.transform.LowerDeviceKernelLaunch()(mod)
    call = after["caller"].body[0].value

    assert call.op.same_as(tvm.ir.Op.get("tirx.call_extern"))
    assert call.args[0].value == "actual_callee"


if __name__ == "__main__":
    tilelang.testing.main()
