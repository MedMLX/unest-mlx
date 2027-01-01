"""Property-based tests covering numerical, geometric, memory, and safety contracts."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import nibabel as nib_runtime
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from medmlx_core import transforms as core_transforms
from medmlx_core.errors import ModelExecutionError
from medmlx_core.metal_resample import bundle_resample
from medmlx_core.typing import MlxRuntime

from tests._contracts import NiftiIo
from tests.fixture_cases import level_case
from tests.numerical import full_probabilities
from unest_mlx import UNesT, medmlx, mlx_weights, transforms
from unest_mlx._typing import DoubleArray, FloatArray

if TYPE_CHECKING:
    from mlx.core import array

nib = cast(NiftiIo, nib_runtime)

_NONPOSITIVE_LOGIT_EDGES = st.one_of(
    st.floats(max_value=0.0, width=32, allow_nan=False, allow_infinity=True),
    st.sampled_from(
        [
            -np.inf,
            -1e30,
            -104.0001,
            -104.0,
            -103.5,
            -1.0,
            -0.0,
            0.0,
            np.nan,
        ]
    ),
)


@settings(max_examples=50, deadline=None)
@given(
    values=hnp.arrays(
        np.float32,
        shape=st.tuples(st.integers(1, 32)),
        elements=_NONPOSITIVE_LOGIT_EDGES,
    )
)
def test_softmax_sleef_expf_no_warnings_and_matches_edge_regimes(values: FloatArray) -> None:
    """Vectorized softmax handles underflow, -inf, and NaN without float-to-int32 UB warnings."""
    logits = np.stack([np.zeros_like(values), values], axis=0).reshape(2, values.size, 1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        probs = full_probabilities(logits)

    assert probs.dtype == np.float32
    assert probs.shape == logits.shape
    p0 = probs[0, :, 0, 0]
    p1 = probs[1, :, 0, 0]

    underflow = values < np.float32(-104)
    is_nan = np.isnan(values)
    in_range = (values >= np.float32(-104)) & (values <= np.float32(0.0))

    assert np.all(p0[underflow] == np.float32(1.0))
    assert np.all(p1[underflow] == np.float32(0.0))
    assert np.all(np.isnan(p0[is_nan]))
    assert np.all(np.isnan(p1[is_nan]))
    if np.any(in_range):
        exp_ref = np.exp(values[in_range].astype(np.float64))
        expected_p1 = (exp_ref / (1.0 + exp_ref)).astype(np.float32)
        min_subnormal = np.finfo(np.float32).smallest_subnormal
        ulp_diff = np.abs(
            p1[in_range].astype(np.float64) - expected_p1.astype(np.float64)
        ) / np.maximum(np.spacing(expected_p1).astype(np.float64), min_subnormal)
        assert np.all(ulp_diff <= 2.0)


@pytest.mark.mlx
@pytest.mark.parametrize("non_cubic", [False, True])
@settings(max_examples=20, deadline=None)
@given(
    level=st.integers(min_value=0, max_value=2),
    edge=st.integers(min_value=1, max_value=23).filter(
        lambda e: e % 6 != 0
    ),
    other=st.integers(min_value=6, max_value=12),
)
def test_transformer_level_rejects_invalid_spatial_edges(
    mx: MlxRuntime, non_cubic: bool, level: int, edge: int, other: int
) -> None:
    """transformer_level raises ValueError instead of silently truncating edge // 6."""
    weights, _ = level_case(level, seed=11)
    network = UNesT({key: mx.array(value) for key, value in weights.items()}, mx=mx)
    channels = 8 * 2**level if level == 0 else 4 * 2**level
    if level > 0:
        # After stride-2 pooling with kernel=3, padding=1: out = (in - 1) // 2 + 1.
        # Choose input spatial edge so pooled edge is `edge` (2 * edge - 1 or 2 * edge).
        d_in = 2 * edge
        h_in = 2 * (other if non_cubic and other != edge else edge)
        w_in = 2 * edge
    else:
        d_in = edge
        h_in = other if non_cubic and other != edge else edge
        w_in = edge
    bad_input = mx.zeros((1, channels, d_in, h_in, w_in), dtype=mx.float32)
    with pytest.raises(ValueError, match="divisible by 6"):
        network.transformer_level(bad_input, level)


@pytest.mark.mlx
@settings(max_examples=10, deadline=None)
@given(
    bad_shape=st.one_of(
        st.tuples(st.just(1), st.just(4), st.integers(2, 6), st.integers(2, 6)),
        st.tuples(st.just(1), st.just(4), st.integers(2, 6), st.integers(2, 6), st.just(99)),
    )
)
def test_wrongly_shaped_logits_raise_model_execution_error(
    mx: MlxRuntime,
    bad_shape: tuple[int, ...],
) -> None:
    """run() raises ModelExecutionError when predictor logits fail shape contract."""
    from unest_mlx import mlx_predictor

    def fake_load(
        path: Path, *, mx: MlxRuntime, precision: str = "source-fp32"
    ) -> Callable[[array], array]:
        return lambda x: x

    class BadPredictor:
        def __init__(self, network: object, *, mx: object, sw_batch_size: int = 4) -> None:
            pass

        def __call__(self, values: FloatArray) -> FloatArray:
            return np.zeros(bad_shape, dtype=np.float32)

    with TemporaryDirectory() as raw_dir, pytest.MonkeyPatch.context() as mp:
        tmp_path = Path(raw_dir)
        image_path = tmp_path / "scan.nii.gz"
        img = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), np.eye(4))
        img.set_qform(np.eye(4), code=1)
        img.set_sform(np.eye(4), code=1)
        nib.save(img, image_path)

        weights_dir = tmp_path / "weights"
        weights_dir.mkdir()
        mx.save_safetensors(
            str(weights_dir / "unest.safetensors"), {"out.conv.conv.bias": mx.zeros((4,))}
        )
        mp.setattr(mlx_weights, "required_shapes", lambda: {"out.conv.conv.bias": (4,)})
        mp.setattr(medmlx, "_load_network", fake_load)
        mp.setattr(mlx_predictor, "UNesTPredictor", BadPredictor)
        with pytest.raises(ModelExecutionError, match="UNesT logits"):
            medmlx.run(image_path=image_path, weights_path=weights_dir, output_dir=tmp_path / "out")


_SIGNED_SPACING = st.one_of(
    st.floats(-2.2, -0.8, allow_nan=False, allow_infinity=False),
    st.floats(0.8, 2.2, allow_nan=False, allow_infinity=False),
)


@pytest.mark.mlx
@settings(max_examples=15, deadline=None)
@given(
    shape=st.tuples(st.integers(3, 6), st.integers(3, 6), st.integers(3, 6)),
    spacings=st.tuples(_SIGNED_SPACING, _SIGNED_SPACING, _SIGNED_SPACING),
    perm=st.permutations([0, 1, 2]),
    data=st.data(),
)
def test_labels_from_logits_matches_softmax_then_blockwise_argmax(
    shape: tuple[int, int, int],
    spacings: tuple[float, float, float],
    perm: list[int],
    data: st.DataObject,
) -> None:
    """Fused labels_from_logits matches softmax + bundle_resample argmax + orient."""
    linear = np.eye(3, dtype=np.float64)[:, perm] * np.array(spacings, dtype=np.float64)
    affine: DoubleArray = np.eye(4, dtype=np.float64)
    affine[:3, :3] = linear
    affine[:3, 3] = data.draw(
        hnp.arrays(
            np.float64,
            shape=(3,),
            elements=st.floats(-30.0, 30.0, allow_nan=False, allow_infinity=False),
        )
    )

    _, geometry = transforms.preprocess(np.zeros(shape, dtype=np.float32), affine)
    logits = data.draw(
        hnp.arrays(
            np.float32,
            shape=(4, *geometry.network_shape),
            elements=st.floats(-4.0, 4.0, width=32, allow_nan=False, allow_infinity=False),
        )
    )

    fused = transforms.labels_from_logits(logits, geometry)
    probabilities = full_probabilities(logits)
    resampled, resampled_affine = bundle_resample(
        probabilities,
        geometry.network_affine,
        geometry.oriented_affine,
        geometry.oriented_shape,
        arithmetic="small-bmm",
        argmax=True,
    )
    expected = core_transforms.orient(
        resampled, resampled_affine, core_transforms.axis_codes(geometry.original_affine)
    )[0][0]

    assert fused.shape == geometry.original_shape
    assert fused.dtype == np.float32
    assert np.isfinite(fused).all()
    assert set(np.unique(fused).tolist()) <= {0.0, 1.0, 2.0, 3.0}
    assert np.array_equal(fused, expected)
