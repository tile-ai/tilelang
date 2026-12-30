import torch

import tilelang
import tilelang.language as T
import tilelang.testing


def _get_sig_line(code: str) -> str:
    # Find the kernel signature line in generated CUDA code
    for line in code.splitlines():
        line = line.strip()
        if line.startswith('extern "C" __global__ void'):
            return line
    raise AssertionError("Kernel signature not found in generated code")


@tilelang.testing.requires_cuda
def test_cuda_restrict_default_has_restrict():
    N = 128

    @T.prim_func
    def kernel(x: T.Tensor((N,), T.float32), y: T.Tensor((N,), T.float32)):
        with T.Kernel(N, threads=32) as pid:
            y[pid] = x[pid] + 1.0

    artifact = tilelang.lower(kernel, target="cuda")
    sig = _get_sig_line(artifact.kernel_source)
    # By default, kNoAlias is set and both pointers are restrict-qualified
    assert "__restrict__" in sig


@tilelang.testing.requires_cuda
def test_cuda_restrict_annotation_removes_restrict():
    N = 128

    @T.prim_func
    def kernel_body_annot(x: T.Tensor((N,), T.float32), y: T.Tensor((N,), T.float32)):
        # Explicitly mark buffers that may alias as non-restrict
        with T.Kernel(N, threads=32) as pid:
            T.annotate_restrict_buffers(x, y)
            y[pid] = x[pid] + 1.0

    art1 = tilelang.lower(kernel_body_annot, target="cuda")
    sig1 = _get_sig_line(art1.kernel_source)
    # No parameter should be emitted with __restrict__
    assert "__restrict__" not in sig1


@tilelang.testing.requires_cuda
def test_cuda_restrict_annotation_keeps_handle_suffix_buffers():
    N = 128

    @T.prim_func
    def kernel_body_annot(A: T.Tensor((N,), T.float32), A_handle: T.Tensor((N,), T.float32)):
        with T.Kernel(N, threads=32) as pid:
            T.annotate_restrict_buffers(A, A_handle)
            A_handle[pid] = A[pid] + 1.0

    artifact = tilelang.lower(kernel_body_annot, target="cuda")
    sig = _get_sig_line(artifact.kernel_source)
    assert "__restrict__" not in sig


def _param_clause(sig: str, name: str) -> str:
    lparen = sig.find("(")
    rparen = sig.rfind(")")
    assert lparen != -1 and rparen != -1, f"Malformed signature: {sig}"
    for param in sig[lparen + 1 : rparen].split(","):
        param = param.strip()
        if param.endswith(f" {name}"):
            return param
    raise AssertionError(f"Parameter {name!r} not found in signature: {sig}")


@tilelang.testing.requires_cuda
def test_cuda_restrict_readwrite_param_drops_restrict():
    """Read-write global buffers must not be marked __restrict__ (issue #5447)."""
    B, W, N = 64, 4, 32

    @T.prim_func
    def kernel(
        A: T.Tensor((B, N), T.float32),
        S: T.Tensor((B, N), T.float32),
        O: T.Tensor((B, W, N), T.float32),
    ):
        with T.Kernel(B, threads=W * N) as b:
            a = T.alloc_fragment((N,), T.float32)
            o = T.alloc_fragment((W, N), T.float32)
            T.annotate_layout({o: T.Fragment((W, N), forward_fn=lambda w, i: (w * N + i, 0))})
            T.copy(A[b, 0], a)
            T.copy(a, S[b, 0])
            T.sync_threads()
            T.copy(S[b, 0], a)
            for w, i in T.Parallel(W, N):
                o[w, i] = a[i]
            T.copy(o, O[b, 0, 0])

    artifact = tilelang.lower(kernel, target="cuda")
    sig = _get_sig_line(artifact.kernel_source)
    assert "__restrict__" in _param_clause(sig, "A")
    assert "__restrict__" in _param_clause(sig, "O")
    assert "__restrict__" not in _param_clause(sig, "S")

    A = torch.arange(1, B * N + 1, dtype=torch.float32, device="cuda").reshape(B, N)
    S = torch.full((B, N), -1.0, dtype=torch.float32, device="cuda")
    O = torch.zeros((B, W, N), dtype=torch.float32, device="cuda")
    compiled = tilelang.compile(kernel)
    compiled(A, S, O)
    assert torch.equal(S, A)
    assert torch.equal(O, A[:, None, :].expand_as(O))


@tilelang.testing.requires_cuda
def test_cuda_restrict_readwrite_only_drops_rw_param():
    """Only read-write params lose __restrict__; read-only and write-only keep it."""
    N = 128

    @T.prim_func
    def kernel(
        A: T.Tensor((N,), T.float32),
        S: T.Tensor((N,), T.float32),
        O: T.Tensor((N,), T.float32),
    ):
        with T.Kernel(N, threads=32) as pid:
            S[pid] = S[pid] + A[pid]
            O[pid] = S[pid]

    artifact = tilelang.lower(kernel, target="cuda")
    sig = _get_sig_line(artifact.kernel_source)
    assert "const float* __restrict__" in _param_clause(sig, "A")
    assert "__restrict__" in _param_clause(sig, "O")
    assert "__restrict__" not in _param_clause(sig, "S")


@tilelang.testing.requires_cuda
def test_cuda_restrict_pointer_table_keeps_restrict():
    """Loading an output pointer from a read-only pointer table keeps __restrict__ on the table."""

    @T.prim_func
    def kernel(
        c_ptrs: T.Tensor((4,), T.uint64),
        idx: T.int32,
    ):
        with T.Kernel(1, threads=32) as pid:
            C = T.make_tensor(c_ptrs[idx], (32,), T.float32)
            C[pid] = 1.0

    artifact = tilelang.lower(kernel, target="cuda")
    sig = _get_sig_line(artifact.kernel_source)
    assert "__restrict__" in _param_clause(sig, "c_ptrs")


@tilelang.testing.requires_cuda
def test_cuda_restrict_readonly_alias_view_keeps_restrict():
    """Address-taking in a handle alias initializer must not mark a read-only param as written."""
    N = 128

    @T.prim_func
    def kernel(
        A: T.Tensor((N,), T.float32),
        S: T.Tensor((N,), T.float32),
        B: T.Tensor((N,), T.float32),
    ):
        with T.Kernel(N, threads=32) as pid:
            a_view = T.make_tensor(T.address_of(A[0]), (N,), T.float32)
            s_view = T.make_tensor(T.address_of(S[0]), (N,), T.float32)
            s_view[pid] = a_view[pid] + 1.0
            T.sync_threads()
            B[pid] = s_view[pid] + a_view[pid]

    artifact = tilelang.lower(kernel, target="cuda")
    sig = _get_sig_line(artifact.kernel_source)
    assert "__restrict__" in _param_clause(sig, "A")
    assert "__restrict__" in _param_clause(sig, "B")
    assert "__restrict__" not in _param_clause(sig, "S")


@tilelang.testing.requires_cuda
def test_cuda_restrict_call_extern_compound_handle_drops_restrict():
    """Compound handle expressions passed to call_extern must drop __restrict__ on all sources."""
    N = 128

    @T.prim_func
    def kernel(
        A: T.Tensor((N,), T.float32),
        B: T.Tensor((N,), T.float32),
        C: T.Tensor((N,), T.float32),
        flag: T.int32,
    ):
        with T.Kernel(N, threads=32) as pid:
            a_view = T.make_tensor(T.address_of(A[0]), (N,), T.float32)
            b_view = T.make_tensor(T.address_of(B[0]), (N,), T.float32)
            T.call_extern("void", "extern_fn", T.if_then_else(flag > 0, a_view.data, b_view.data))
            C[pid] = 1.0

    artifact = tilelang.lower(kernel, target="cuda")
    sig = _get_sig_line(artifact.kernel_source)
    assert "__restrict__" not in _param_clause(sig, "A")
    assert "__restrict__" not in _param_clause(sig, "B")
    assert "__restrict__" in _param_clause(sig, "C")


@tilelang.testing.requires_cuda
def test_cuda_restrict_call_extern_readonly_access_ptr_keeps_restrict():
    """Read-only access_ptr in call_extern preserves __restrict__, while rw drops it."""
    N = 128

    @T.prim_func
    def kernel(
        A: T.Tensor((N,), T.float32),
        C: T.Tensor((N,), T.float32),
        B: T.Tensor((N,), T.float32),
    ):
        with T.Kernel(N, threads=32) as pid:
            T.call_extern(
                "void",
                "extern_rw_fn",
                T.access_ptr(A, "r"),
                T.access_ptr(C, "rw"),
            )
            B[pid] = 1.0

    artifact = tilelang.lower(kernel, target="cuda")
    sig = _get_sig_line(artifact.kernel_source)
    assert "__restrict__" in _param_clause(sig, "A")
    assert "__restrict__" not in _param_clause(sig, "C")
    assert "__restrict__" in _param_clause(sig, "B")


@tilelang.testing.requires_cuda
def test_cuda_restrict_mark_ptr_arg_inline_conditional_drops_restrict():
    """Inline conditional pointer passed to tl.stg32 must drop __restrict__ on both branches."""
    import tvm
    from tvm import tirx

    pt = tvm.ir.PointerType(tvm.ir.PrimType("float32"), "global")
    A = tirx.Var("A", pt)
    B = tirx.Var("B", pt)
    C = tirx.Var("C", pt)
    flag = tirx.Var("flag", "int32")
    A_buf = tirx.decl_buffer((128,), "float32", data=A)
    B_buf = tirx.decl_buffer((128,), "float32", data=B)
    C_buf = tirx.decl_buffer((128,), "float32", data=C)
    ptr = tirx.if_then_else(flag > 0, A, B)
    st = tirx.SeqStmt(
        [
            tirx.Evaluate(
                tirx.call_intrin(
                    "void",
                    tvm.ir.Op.get("tl.stg32"),
                    ptr,
                    tirx.FloatImm("float32", 1.0),
                )
            ),
            tirx.BufferStore(
                C_buf,
                tirx.BufferLoad(A_buf, [0]) + tirx.BufferLoad(B_buf, [0]),
                [0],
            ),
        ]
    )
    func = tirx.PrimFunc([A, B, C, flag], st).with_attrs(
        {
            "global_symbol": "test_inline_stg",
            "calling_conv": 2,
            "tirx.noalias": True,
            "tirx.is_global_func": True,
        }
    )
    mod = tvm.IRModule({"test_inline_stg": func})
    cg = tvm.ffi.get_global_func("target.build.tilelang_cuda_without_compile")(mod, tvm.target.Target("cuda"))
    sig = _get_sig_line(cg.inspect_source())
    assert "__restrict__" not in _param_clause(sig, "A")
    assert "__restrict__" not in _param_clause(sig, "B")
    assert "__restrict__" in _param_clause(sig, "C")


if __name__ == "__main__":
    tilelang.testing.main()
