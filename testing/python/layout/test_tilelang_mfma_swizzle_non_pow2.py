import pytest

import tilelang.testing
from tvm_tirx import tirx

from tilelang.rocm.intrinsics import make_mfma_swizzle_layout

tilelang.testing.set_random_seed()


@pytest.mark.parametrize(
    "rows,cols,dtype,vec_size",
    [
        (32, 96, "float16", 8),
        (32, 192, "float16", 8),
        (32, 192, "float8_e4m3fn", 8),
        (32, 48, "float16", 4),
        (32, 4, "float16", 8),
        (32, 64, "float16", 8),
        (32, 128, "float16", 8),
    ],
)
def test_mfma_swizzle_layout_in_bounds_and_bijective(rows, cols, dtype, vec_size):
    buf = tirx.Var("A", tirx.TensorType((rows, cols), dtype, scope="shared"))
    layout = make_mfma_swizzle_layout(buf, vecSize=vec_size)

    seen = set()
    step = vec_size if cols >= vec_size else 1
    for r in range(rows):
        for c in range(0, cols, step):
            out = layout.map_forward_index([r, c])
            nr, nc = int(out[0]), int(out[1])
            assert nr == r
            assert 0 <= nc < cols, f"Out-of-bounds col {nc} >= {cols} at ({r}, {c})"
            lin = nr * cols + nc
            assert lin not in seen, f"Collision at linear offset {lin} for ({r}, {c})"
            seen.add(lin)


if __name__ == "__main__":
    tilelang.testing.main()
