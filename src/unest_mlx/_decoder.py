"""FP32 convolution of the full-resolution decoder and skip channels on M5."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from medmlx_core.typing import MetalKernel, MlxRuntime

if TYPE_CHECKING:
    from mlx.core import array


# One SIMD group computes 16 adjacent voxels and all 32 output channels.
# The tile never straddles a row. Keep MLX 0.32.5's implicit 3D convolution
# order: 16-channel blocks, then spatial taps, then two 8-wide products.
_SOURCE = r"""
constexpr int D = 96, C = 64, O = 32;
const uint lane = thread_index_in_simdgroup;
const int row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const int col = ((lane >> 2) & 2) * 2 + (lane & 1) * 2;
const int first = threadgroup_position_in_grid.y * 32 + simdgroup_index_in_threadgroup * 16 + row;
const int z = first / (D * D), y = (first / D) % D, x = first % D;
const ulong batch = threadgroup_position_in_grid.z;
using tile = metal::simdgroup_float8x8;
tile acc[2][4];
#pragma unroll
for (short i = 0; i < 2; ++i)
    for (short j = 0; j < 4; ++j)
        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
for (int block = 0; block < C; block += 16) {
    // The two 32-channel halves meet on a channel-block boundary.
    const device float *image = (block < O ? features : skip) + batch * D * D * D * O;
    for (int t = 0; t < TAPS; ++t) {
        const int tap = (TAPS == 1) ? 13 : t;
        const int dx = tap % 3 - 1, dy = (tap / 3) % 3 - 1, dz = tap / 9 - 1;
        const bool inside = uint(y + dy) < D && uint(z + dz) < D;
        const int start = (first + (dz * D + dy) * D + dx) * O + (block % O) + col;
        const int base = (t * C + block + row) * O + col;
        #pragma unroll
        for (short k = 0; k < 16; k += 8) {
            tile a[2], w[4];
            #pragma unroll
            for (short i = 0; i < 2; ++i) {
                float2 v = inside && uint(x + dx + i * 8) < D
                    ? *reinterpret_cast<const device float2*>(image + (start + i * 8 * O + k))
                    : float2(0);
                a[i].thread_elements()[0] = v.x;
                a[i].thread_elements()[1] = v.y;
            }
            #pragma unroll
            for (short j = 0; j < 4; ++j) {
                float2 v = *reinterpret_cast<const device float2*>(weights + base + k * O + j * 8);
                w[j].thread_elements()[0] = v.x;
                w[j].thread_elements()[1] = v.y;
            }
            #pragma unroll
            for (short i = 0; i < 2; ++i) {
                #pragma unroll
                for (short j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], w[j], acc[i][j]);
            }
        }
    }
}
#pragma unroll
for (short i = 0; i < 2; ++i) {
    #pragma unroll
    for (short j = 0; j < 4; ++j) {
        ulong at = (batch * D * D * D + first + i * 8) * O + col + j * 8;
        *reinterpret_cast<device float2*>(output + at) =
            float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
    }
}
"""


@cache
def _kernel(mx: MlxRuntime) -> MetalKernel:
    return mx.fast.metal_kernel(
        name="unest_decoder_conv_fp32",
        input_names=["features", "skip", "weights"],
        output_names=["output"],
        source=_SOURCE,
    )


def decoder_conv(
    features: array, skip: array, weight: array, mx: MlxRuntime, *, transposed: bool = False
) -> array:
    """Convolve the final pair of NDHWC features without concatenating them."""
    weights = weight if transposed else mx.transpose(weight, (2, 3, 4, 1, 0))
    return _kernel(mx)(
        inputs=[features, skip, weights],
        template=[("TAPS", weight.shape[2] ** 3)],
        grid=(64, 96**3 // 32, features.shape[0]),
        threadgroup=(64, 1, 1),
        output_shapes=[features.shape],
        output_dtypes=[mx.float32],
    )[0]
