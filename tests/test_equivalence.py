"""Seeded graph comparison against the pinned upstream Torch implementation.

Uses reduced-width seeded weights and an HCC-TACE CT input.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError
from medmlx_core.nax_conv import nax_available
from medmlx_core.runtime import apple_gpu_generation
from medmlx_core.typing import MlxRuntime

from tests._contracts import LevelMetadata, WindowMetadata
from tests.fixture_cases import (
    fixture_metadata,
    level_case,
    recording,
    small_weights,
    window_input,
)
from tests.numerical import assert_upstream_close
from unest_mlx import UNesT
from unest_mlx._decoder import decoder_conv
from unest_mlx._typing import FloatArray

pytestmark = pytest.mark.mlx


@pytest.mark.parametrize("kernel_size", [1, 3])
def test_released_decoder_preserves_full_precision_products(
    mx: MlxRuntime, kernel_size: int
) -> None:
    """Compare both decoder branches with the full channels-last join."""
    if (apple_gpu_generation(mx) or 0) < 17:
        pytest.skip("The split decoder uses M5 FP32 products")
    rng = np.random.default_rng(147)
    shape = (1, 96, 96, 96, 32)
    features = mx.array(rng.standard_normal(shape, dtype=np.float32))
    skip = mx.array(rng.standard_normal(shape, dtype=np.float32))
    filters = mx.array(
        rng.standard_normal((32, 64, kernel_size, kernel_size, kernel_size), dtype=np.float32)
    )
    weights = mx.transpose(filters, (0, 2, 3, 4, 1))
    expected = mx.conv3d(
        mx.concatenate([features, skip], axis=-1), weights, padding=kernel_size // 2
    )
    actual = decoder_conv(features, skip, filters, mx)
    mx.eval(expected, actual)
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint32), np.asarray(expected).view(np.uint32), strict=True
    )


@pytest.fixture(scope="module")
def window_output(mx: MlxRuntime) -> FloatArray:
    """Run the seeded native UNesT window fixture."""
    with np.load(recording("unest_window_0"), allow_pickle=False) as fixture:
        info = cast(WindowMetadata, fixture_metadata(fixture))
    shapes = {key: tuple(shape) for key, shape in info["required_shapes"].items()}
    weights = small_weights(shapes, info["weights_seed"])
    network = UNesT({key: mx.array(value) for key, value in weights.items()}, mx=mx)
    output = network(mx.array(window_input()))
    mx.eval(output)
    return cast(FloatArray, np.array(output))


def test_full_graph_matches_upstream(window_output: FloatArray) -> None:
    """Compare the complete native graph with recorded upstream output tiles."""
    for part in range(8):
        with np.load(recording(f"unest_window_{part}"), allow_pickle=False) as fixture:
            info = cast(WindowMetadata, fixture_metadata(fixture))
            actual = window_output[:, :, info["depth_start"] : info["depth_stop"]]
            # Retain the pre-existing absolute bound across all eight tiles.
            assert_upstream_close(actual, fixture["output"], "window")


@pytest.mark.parametrize("level", range(3))
def test_transformer_levels_match_upstream(level: int, mx: MlxRuntime) -> None:
    """Compare each native transformer level with the upstream recording."""
    with np.load(recording(f"unest_level_{level}"), allow_pickle=False) as fixture:
        info = cast(LevelMetadata, fixture_metadata(fixture))
        weights, inputs = level_case(level, info["seed"])
        network = UNesT({key: mx.array(value) for key, value in weights.items()}, mx=mx)
        actual = network.transformer_level(mx.array(inputs), level)
        mx.eval(actual)
        # Absolute bounds from tests/fixtures/numerical_contract.json; native Metal passed them.
        assert_upstream_close(
            cast(FloatArray, np.array(actual)), fixture["output"], f"level_{level}"
        )


def test_fast_fp32_window_matches_upstream(mx: MlxRuntime) -> None:
    """Compare fast-fp32 (NAX split-FP16) full graph against upstream window tiles."""
    with np.load(recording("unest_window_0"), allow_pickle=False) as fixture:
        info = cast(WindowMetadata, fixture_metadata(fixture))
    shapes = {key: tuple(shape) for key, shape in info["required_shapes"].items()}
    weights = small_weights(shapes, info["weights_seed"])
    network = UNesT(
        {key: mx.array(value) for key, value in weights.items()},
        mx=mx,
        precision="fast-fp32",
    )
    output = network(mx.array(window_input()))
    mx.eval(output)
    actual_all = cast(FloatArray, np.array(output))
    for part in range(8):
        with np.load(recording(f"unest_window_{part}"), allow_pickle=False) as tile:
            tile_info = cast(WindowMetadata, fixture_metadata(tile))
            actual = actual_all[:, :, tile_info["depth_start"] : tile_info["depth_stop"]]
            assert_upstream_close(actual, tile["output"], "window")


def test_fast_fp16_window_close_to_source_fp32(
    mx: MlxRuntime, window_output: FloatArray
) -> None:
    """Verify fast-fp16 returns finite float32 logits close to source-fp32."""
    with np.load(recording("unest_window_0"), allow_pickle=False) as fixture:
        info = cast(WindowMetadata, fixture_metadata(fixture))
    shapes = {key: tuple(shape) for key, shape in info["required_shapes"].items()}
    weights = small_weights(shapes, info["weights_seed"])
    network = UNesT(
        {key: mx.array(value) for key, value in weights.items()},
        mx=mx,
        precision="fast-fp16",
    )
    output = network(mx.array(window_input()))
    mx.eval(output)
    fp16 = cast(FloatArray, np.array(output))
    assert fp16.dtype == np.float32 and np.isfinite(fp16).all()
    assert np.max(np.abs(fp16 - window_output)) < 5e-3
    assert np.mean(fp16.argmax(axis=1) == window_output.argmax(axis=1)) > 0.998


def test_tf32_requires_early_opt_in_and_runs_in_fresh_process(
    tmp_path: Path, mx: MlxRuntime, window_output: FloatArray
) -> None:
    """Reject late tf32 after full-FP32 initialization; succeed in a fresh M5 process."""
    with np.load(recording("unest_window_0"), allow_pickle=False) as fixture:
        info = cast(WindowMetadata, fixture_metadata(fixture))
    shapes = {key: tuple(shape) for key, shape in info["required_shapes"].items()}
    weights = small_weights(shapes, info["weights_seed"])
    with pytest.raises(InvalidInputError, match="precision='tf32'"):
        UNesT({key: mx.array(value) for key, value in weights.items()}, mx=mx, precision="tf32")

    if not nax_available(mx):
        return
    weights_path = tmp_path / "weights.safetensors"
    mx.save_safetensors(str(weights_path), {k: mx.array(v) for k, v in weights.items()})
    in_path = tmp_path / "in.npy"
    out_path = tmp_path / "tf32.npy"
    np.save(in_path, window_input())
    code = (
        "import numpy as np\n"
        "from medmlx_core import request_tf32\n"
        "from medmlx_core.runtime import import_mlx\n"
        "from unest_mlx import UNesT\n"
        "request_tf32(True)\n"
        "mx = import_mlx()\n"
        f"w = mx.load({str(weights_path)!r})\n"
        "net = UNesT(w, mx=mx, precision='tf32')\n"
        f"out = net(mx.array(np.load({str(in_path)!r})))\n"
        "mx.eval(out)\n"
        f"np.save({str(out_path)!r}, np.array(out))\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    tf32 = cast(FloatArray, np.load(out_path))
    assert tf32.dtype == np.float32 and np.isfinite(tf32).all()
    assert np.max(np.abs(tf32 - window_output)) < 1e-3
