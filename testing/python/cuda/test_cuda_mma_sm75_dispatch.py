import shutil
import subprocess

import pytest

import tilelang.language as T
from tilelang import tvm
import tilelang.testing
from tilelang.cuda.intrinsics.macro.mma_macro_generator import TensorCoreIntrinEmitter, TensorCoreIntrinEmitterWithLadderTransform
from tilelang.cuda.intrinsics.macro.mma_sm75_macro_generator import TensorCoreIntrinEmitterSM75
from tilelang.cuda.op.gemm.gemm_fma import GemmFMA
from tilelang.cuda.op.gemm.gemm_mma import GemmMMA
from tilelang.cuda.op.gemm.gemm_mma_sm70 import GemmMMASm70
from tilelang.cuda.op.gemm.gemm_mma_sm75 import GemmMMASm75
from tilelang.tileop.gemm.registry import resolve_gemm_impl


def test_sm75_uses_sm75_mma_gemm_impl():
    Target = tvm.target.Target

    assert resolve_gemm_impl("cuda.mma", Target({"kind": "cuda", "arch": "sm_70"})) is GemmMMASm70
    assert resolve_gemm_impl("cuda.mma", Target({"kind": "cuda", "arch": "sm_75"})) is GemmMMASm75
    assert resolve_gemm_impl("cuda.mma", Target({"kind": "cuda", "arch": "sm_80"})) is GemmMMA
    assert resolve_gemm_impl("cuda.fma", Target({"kind": "cuda", "arch": "sm_70"})) is GemmFMA
    assert resolve_gemm_impl("cuda.fma", Target({"kind": "cuda", "arch": "sm_75"})) is GemmFMA


def test_sm75_fp16_emitter_uses_m16n8k8_shape():
    emitter = TensorCoreIntrinEmitterSM75(
        a_dtype=T.float16,
        b_dtype=T.float16,
        accum_dtype=T.float32,
        a_transposed=False,
        b_transposed=True,
        block_row_warps=2,
        block_col_warps=2,
        warp_row_tiles=32,
        warp_col_tiles=32,
        chunk=32,
    )

    assert emitter.mma_prefix == "m16n8k8"
    assert emitter.micro_size_x == 16
    assert emitter.micro_size_y == 8
    assert emitter.micro_size_k == 8
    assert emitter.local_size_a == 4
    assert emitter.local_size_b == 2
    assert emitter.local_size_out == 4
    assert emitter.warp_rows == 2
    assert emitter.warp_cols == 4


def test_sm75_int8_emitter_uses_m8n8k16_shape():
    emitter = TensorCoreIntrinEmitterSM75(
        a_dtype=T.int8,
        b_dtype=T.int8,
        accum_dtype=T.int32,
        a_transposed=False,
        b_transposed=True,
        block_row_warps=2,
        block_col_warps=2,
        warp_row_tiles=32,
        warp_col_tiles=32,
        chunk=64,
    )

    assert emitter.mma_prefix == "m8n8k16"
    assert emitter.micro_size_x == 8
    assert emitter.micro_size_y == 8
    assert emitter.micro_size_k == 16
    assert emitter.local_size_a == 4
    assert emitter.local_size_b == 4
    assert emitter.local_size_out == 2
    assert emitter.warp_rows == 4
    assert emitter.warp_cols == 4
    assert emitter.get_store_index_map() is not None


def test_sm75_uint8_emitter_uses_m8n8k16_shape():
    emitter = TensorCoreIntrinEmitterSM75(
        a_dtype=T.uint8,
        b_dtype=T.uint8,
        accum_dtype=T.int32,
        a_transposed=False,
        b_transposed=True,
        block_row_warps=2,
        block_col_warps=2,
        warp_row_tiles=32,
        warp_col_tiles=32,
        chunk=64,
    )

    assert emitter.mma_prefix == "m8n8k16"
    assert emitter.micro_size_x == 8
    assert emitter.micro_size_y == 8
    assert emitter.micro_size_k == 16
    assert emitter.local_size_a == 4
    assert emitter.local_size_b == 4
    assert emitter.local_size_out == 2


def test_sm75_int4_emitter_uses_m8n8k32_shape():
    emitter = TensorCoreIntrinEmitterSM75(
        a_dtype=T.int4,
        b_dtype=T.int4,
        accum_dtype=T.int32,
        a_transposed=False,
        b_transposed=True,
        block_row_warps=2,
        block_col_warps=2,
        warp_row_tiles=32,
        warp_col_tiles=32,
        chunk=64,
    )

    assert emitter.mma_prefix == "m8n8k32"
    assert emitter.micro_size_x == 8
    assert emitter.micro_size_y == 8
    assert emitter.micro_size_k == 32
    assert emitter.local_size_a == 8
    assert emitter.local_size_b == 8
    assert emitter.local_size_out == 2
    assert emitter.warp_rows == 4
    assert emitter.warp_cols == 4
    assert emitter.get_store_index_map() is not None


def test_sm75_m8n8_integer_emitter_uses_matching_store_lane_map():
    emitter = TensorCoreIntrinEmitterSM75(
        a_dtype=T.int8,
        b_dtype=T.int8,
        accum_dtype=T.int32,
        a_transposed=False,
        b_transposed=True,
        block_row_warps=2,
        block_col_warps=2,
        warp_row_tiles=32,
        warp_col_tiles=32,
        chunk=64,
    )

    assert emitter.local_size_out == 2
    assert emitter._use_fp64_store_index_map()


def test_non_turing_int8_emitter_keeps_sm80_m16n8k32_shape():
    emitter = TensorCoreIntrinEmitter(
        a_dtype=T.int8,
        b_dtype=T.int8,
        accum_dtype=T.int32,
        a_transposed=False,
        b_transposed=True,
        block_row_warps=2,
        block_col_warps=2,
        warp_row_tiles=32,
        warp_col_tiles=32,
        chunk=64,
    )

    assert emitter.mma_prefix == "m16n8k32"
    assert emitter.micro_size_x == 16
    assert emitter.micro_size_k == 32
    assert emitter.micro_size_y == 16
    assert emitter.local_size_a == 16
    assert emitter.local_size_b == 16
    assert emitter.local_size_out == 8


def test_uint4_mma_emitter_is_not_advertised_until_fragment_layouts_support_it():
    with pytest.raises(ValueError, match="Unsupported dtype: uint4"):
        TensorCoreIntrinEmitterSM75(
            a_dtype="uint4",
            b_dtype="uint4",
            accum_dtype=T.int32,
            a_transposed=False,
            b_transposed=True,
            block_row_warps=2,
            block_col_warps=2,
            warp_row_tiles=32,
            warp_col_tiles=32,
            chunk=64,
        )


def test_ladder_transform_int8_micro_size_uses_actual_k_dim():
    emitter = TensorCoreIntrinEmitterWithLadderTransform(
        a_dtype=T.int8,
        b_dtype=T.int8,
        accum_dtype=T.int32,
        a_transposed=False,
        b_transposed=True,
        block_row_warps=2,
        block_col_warps=2,
        warp_row_tiles=32,
        warp_col_tiles=32,
        chunk=64,
    )

    assert emitter.mma_prefix == "m16n8k32"
    assert emitter.micro_size_x == 16
    assert emitter.micro_size_y == 16
    assert emitter.micro_size_k == 32
    assert emitter.local_size_a == 16
    assert emitter.local_size_b == 16
    assert emitter.local_size_out == 8


def test_ladder_transform_emitter_rejects_partial_k_atom():
    with pytest.raises(ValueError, match="tile K=8 must be divisible by 16") as error:
        TensorCoreIntrinEmitterWithLadderTransform(warp_row_tiles=32, warp_col_tiles=32, chunk=8)
    assert "zero-fill the extra K elements of both A and B" in str(error.value)


@tilelang.testing.requires_cuda
def test_common_header_compiles_without_using_st_bulk_shared(tmp_path):
    """`#include <tl_templates/cuda/common.h>` must compile on its own.

    A non-dependent ``static_assert(false, ...)`` inside ``st_bulk_shared`` fires
    when the template is *defined*, so every translation unit including this
    header failed to compile even when ``st_bulk_shared`` was never instantiated
    -- e.g. the nvcc ``--shared`` host-library path, which compiles the header
    but uses none of it.

    The guarded fallback is selected by the CUDA *toolkit* version, so force it
    with -D instead of skipping: CI builds with CUDA >= 12.8, where the real
    branch would otherwise never be compiled.
    """
    from tilelang.env import CUTLASS_INCLUDE_DIR, TILELANG_TEMPLATE_PATH

    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc is not available")

    source = tmp_path / "include_only.cu"
    source.write_text(
        '#include <tl_templates/cuda/common.h>\nextern "C" __global__ void tl_include_only(float *p) { p[threadIdx.x] = 1.0f; }\n'
    )
    output = tmp_path / "include_only.o"
    # `--shared` compiles the host side too, which is where the guarded branch is
    # emitted; `--cubin` alone does not reproduce the failure.
    proc = subprocess.run(
        [
            nvcc,
            "-D__CUDACC_VER_MAJOR__=12",
            "-D__CUDACC_VER_MINOR__=4",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            "-std=c++17",
            "-arch=sm_75",
            f"-I{TILELANG_TEMPLATE_PATH}",
            f"-I{CUTLASS_INCLUDE_DIR}",
            "-o",
            str(output),
            str(source),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


if __name__ == "__main__":
    tilelang.testing.main()
