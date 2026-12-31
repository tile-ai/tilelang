import tilelang
import tilelang.testing
from tilelang import tvm


def _make_prim_func(body):
    return tvm.tirx.PrimFunc([], body).with_attr("global_symbol", "main")


def test_sync_grid_marks_cooperative_launch():
    sync_grid = tvm.ir.Op.get("tl.sync_grid")
    func = _make_prim_func(tvm.tirx.Evaluate(tvm.tirx.Call("handle", sync_grid, [])))

    after = tilelang.transform.AnnotateCooperativeLaunch()(tvm.IRModule({"main": func}))

    assert int(after["main"].attrs["use_cooperative_groups"]) == 1


def test_kernel_without_sync_grid_is_not_marked():
    func = _make_prim_func(tvm.tirx.Evaluate(0))

    after = tilelang.transform.AnnotateCooperativeLaunch()(tvm.IRModule({"main": func}))

    assert after["main"].attrs.get("use_cooperative_groups") is None


def test_cuda_compatibility_alias_marks_cooperative_launch():
    sync_grid = tvm.ir.Op.get("tl.sync_grid")
    func = _make_prim_func(tvm.tirx.Evaluate(tvm.tirx.Call("handle", sync_grid, [])))

    after = tilelang.cuda.transform.PersistThreadblock()(tvm.IRModule({"main": func}))

    assert int(after["main"].attrs["use_cooperative_groups"]) == 1


if __name__ == "__main__":
    tilelang.testing.main()
