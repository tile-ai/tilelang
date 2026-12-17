import tilelang
import tilelang.language as T
import tilelang.testing
import torch


def matmul(M, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def gemm(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.ClusterKernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128, cluster_dims=(2, 1, 1)) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])

    return gemm


@tilelang.jit(out_idx=-1)
def get_cta_rank_in_cluster(cluster_size=4):
    assert 128 % cluster_size == 0

    @T.prim_func
    def main(A: T.Tensor((128), T.int32)):
        with T.ClusterKernel(128, cluster_dims=(cluster_size, 1, 1)) as bx:
            T.cluster_arrive()
            T.cluster_wait()
            cta_rank_in_cluster = T.block_rank_in_cluster()
            if T.get_thread_binding() == 0:
                A[bx] = cta_rank_in_cluster
            T.cluster_sync()

    return main


@tilelang.jit(out_idx=-1)
def get_cluster_id_kernel(cluster_size=4):
    assert 128 % cluster_size == 0

    @T.prim_func
    def main(A: T.Tensor((128, 2), T.int32)):
        with T.ClusterKernel(128, cluster_dims=(cluster_size, 1, 1)) as bx:
            if T.get_thread_binding() == 0:
                A[bx, 0] = T.get_cluster_id()
                # Program-space cluster id and the hardware rank must agree on
                # which programs form a cluster.
                A[bx, 1] = T.get_cluster_id() * T.get_cluster_size() + T.block_rank_in_cluster()

    return main


@tilelang.jit(out_idx=-1)
def barrier_kernel():
    @T.prim_func
    def main(A: T.Tensor((128), T.int32)):
        with T.ClusterKernel(128, threads=128, cluster_dims=(4, 1, 1)):
            mbar = T.alloc_cluster_barrier([256])
            T.cluster_sync()
            T.mbarrier_arrive(mbar, 0)
            if T.block_rank_in_cluster() == 0:
                T.mbarrier_wait_parity(mbar, 0)
            T.cluster_sync()

    return main


def _get_clc_query_codegen_source() -> str:
    @T.prim_func
    def main(A: T.Tensor((2,), T.int32)):
        with T.Kernel(1, threads=1):
            result = T.alloc_shared((4,), T.uint32)
            A[0] = T.clc_is_canceled(result)
            A[1] = T.Cast("int32", T.clc_get_first_ctaid_x(result))

    artifact = tilelang.lower(main, target="cuda")
    return artifact.kernel_source


def run_cython_cluster_launch():
    kernel = matmul(1024, 1024, 1024, 128, 128, 32)
    mod = tilelang.compile(kernel, execution_backend="cython")
    assert "clusterDim = {2, 1, 1}" in mod.get_host_source()


def run_tvm_ffi_cluster_launch():
    import re

    kernel = matmul(1024, 1024, 1024, 128, 128, 32)
    mod = tilelang.compile(kernel, execution_backend="tvm_ffi")
    host_source = mod.get_host_source()
    if host_source.lstrip().startswith("; ModuleID ="):
        # Default tvm-tirx builds enable LLVM host codegen, which emits
        # TVMFFIAny stack_ffi_any[3..5] = (2, 1, 1) cluster_dims as LLVM IR.
        gep_by_offset = {}
        for offset in (48, 56, 64, 72, 80, 88):
            match = re.search(rf"(%\w+)\s*=\s*getelementptr\b[^,\n]*,\s*ptr %stack_ffi_any,\s*i64 {offset}\b", host_source)
            assert match is not None, f"Missing stack_ffi_any GEP for byte offset {offset} in LLVM host IR"
            gep_by_offset[offset] = match.group(1)

        setup_match = re.search(
            r"(?m)^[A-Za-z0-9_.]+:[^\n]*\n(?:(?!^[A-Za-z0-9_.]+:)[\s\S])*?@\.tvm_func\.gemm_kernel",
            host_source,
        )
        assert setup_match is not None, "Missing @.tvm_func.gemm_kernel launch setup block in LLVM host IR"
        launch_block = setup_match.group(0)
        assert re.search(r"call i32 %\w+\(ptr %\w+, ptr nonnull %stack_ffi_any, i32 12,", host_source[setup_match.end() :]), (
            "Missing 12-arg @.tvm_func.gemm_kernel launch call in LLVM host IR"
        )

        for slot_idx, (hdr_off, val_off, expected_dim) in enumerate(((48, 56, 2), (64, 72, 1), (80, 88, 1)), start=3):
            hdr_ptr = re.escape(gep_by_offset[hdr_off])
            val_ptr = re.escape(gep_by_offset[val_off])
            assert re.search(rf"store (?:<2 x i32> <i32 1, i32 0>|i32 1), ptr {hdr_ptr}\b", launch_block), (
                f"Missing TVMFFIAny[{slot_idx}] int type header store in LLVM host IR"
            )
            assert re.search(rf"store i64 {expected_dim}, ptr {val_ptr}\b", launch_block), (
                f"Missing TVMFFIAny[{slot_idx}] cluster_dim={expected_dim} store in LLVM host IR"
            )
        return

    check_str = r"""
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)2);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)1);
"""
    assert check_str in host_source


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_cluster_launch():
    run_cython_cluster_launch()
    run_tvm_ffi_cluster_launch()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_cluster_launch_intrinsics(cluster_size=4):
    kernel = get_cta_rank_in_cluster(cluster_size)
    result = kernel()
    ref = torch.arange(128, dtype=torch.int32, device="cuda") % cluster_size
    assert torch.all(result == ref)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_cluster_id_matches_hardware_rank(cluster_size=4):
    result = get_cluster_id_kernel(cluster_size)()
    bx = torch.arange(128, dtype=torch.int32, device="cuda")
    assert torch.all(result[:, 0] == bx // cluster_size)
    assert torch.all(result[:, 1] == bx)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_cluster_barrier():
    kernel = barrier_kernel()
    kernel()


@tilelang.testing.requires_cuda
def test_clc_query_codegen_includes_cluster_header():
    src = _get_clc_query_codegen_source()
    print("=== clc query codegen ===")
    print(src)

    assert "#include <tl_templates/cuda/cluster.h>" in src
    assert "tl::clc_is_canceled(" in src
    assert "tl::clc_get_first_ctaid_x(" in src


if __name__ == "__main__":
    tilelang.testing.main()
