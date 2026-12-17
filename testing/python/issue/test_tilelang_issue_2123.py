import tilelang
import tilelang.testing
from tilelang.testing.ir import assert_call_count, collect_calls
import tilelang.language as T
import tvm_tirx
from tilelang.cuda.pipeline import CUDAPassPipelineBody, CUDAPassPipelineBodyPrologue
from tilelang.transform import LowerAccessPtr


def issue_2123_atomic_load_repro(num_tiles, threads=32):
    @T.prim_func
    def kernel(status: T.Tensor((num_tiles,), T.int32), out: T.Tensor((1,), T.int32)):
        with T.Kernel(num_tiles, threads=threads) as tile:
            look = T.alloc_var(T.int32)
            state = T.alloc_var(T.int32)
            done = T.alloc_var(T.bool)
            tx = T.get_thread_binding()
            if tx == 0:
                look = tile - 1
                done = look < 0
                state = 0
                while not done:
                    state = T.atomic_load(status[look], memory_order="acquire")
                    if state != 0:
                        done = True
                    else:
                        look -= 1
                        done = look < 0
                if tile == num_tiles - 1:
                    out[0] = state

    return kernel


def _assert_access_ptr_lowered(mod):
    assert collect_calls(mod["main"], op="tirx.address_of")
    assert_call_count(mod["main"], op="tl.access_ptr", count=0)


def test_issue_2123_atomic_load_lower_access_ptr_direct():
    func = issue_2123_atomic_load_repro(4).with_attr("global_symbol", "main")
    mod = tvm_tirx.IRModule.from_expr(func)

    lowered = LowerAccessPtr()(mod)

    _assert_access_ptr_lowered(lowered)


@tilelang.testing.requires_cuda
def test_issue_2123_atomic_load_lower_access_ptr_pipeline():
    target = tvm_tirx.target.Target("cuda", host="llvm")
    func = issue_2123_atomic_load_repro(4).with_attr("global_symbol", "main")
    mod = tvm_tirx.IRModule.from_expr(func)

    prologue = CUDAPassPipelineBodyPrologue(mod, target)
    assert collect_calls(prologue["main"], op="tl.access_ptr")

    lowered = CUDAPassPipelineBody(mod, target)
    for lowered_func in lowered.functions.values():
        if isinstance(lowered_func, tvm_tirx.tirx.Function):
            assert_call_count(lowered_func, op="tl.access_ptr", count=0)
    assert any(
        collect_calls(lowered_func, op="tirx.address_of")
        for lowered_func in lowered.functions.values()
        if isinstance(lowered_func, tvm_tirx.tirx.Function)
    )


if __name__ == "__main__":
    tilelang.testing.main()
