"""Property-based tests covering numerical, geometric, memory, and safety contracts."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, NoReturn, cast

import medmlx_core.weights as core_weights
import nibabel as nib_runtime
import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from medmlx_core import transforms as core_transforms
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.metal_resample import bundle_resample
from medmlx_core.typing import MlxRuntime
from medmlx_core.volumes import read_monai_volume, write_volume

from tests._contracts import NiftiIo
from tests.fixture_cases import DeterministicNetwork, SeedRuntime, level_case
from unest_mlx import UNesT, UNesTPredictor, medmlx, mlx_weights, transforms
from unest_mlx._typing import DoubleArray, FloatArray

if TYPE_CHECKING:
    from mlx.core import Dtype, array

nib = cast(NiftiIo, nib_runtime)

_FLOAT32_WITH_EDGES = st.one_of(
    st.floats(width=32, allow_nan=True, allow_infinity=True),
    st.sampled_from(
        [
            -np.inf,
            -1e30,
            -104.0001,
            -104.0,
            -103.5,
            -0.0,
            0.0,
            88.72283,
            88.72284,
            89.0,
            200.0,
            1e30,
            np.inf,
            np.nan,
        ]
    ),
)


# --- _sleef_expf (Bug 1) ------------------------------------------------------------


@settings(max_examples=50, deadline=None)
@given(
    values=hnp.arrays(
        np.float32,
        shape=st.sampled_from([(8,), (16,), (4, 8)]),
        elements=_FLOAT32_WITH_EDGES,
    )
)
def test_sleef_expf_no_warnings_and_matches_ieee_regimes(values: FloatArray) -> None:
    """_sleef_expf never triggers float-to-int32 UB warnings and handles all edge regimes."""
    sleef_expf = cast(Callable[[FloatArray], FloatArray], transforms.__dict__["_sleef_expf"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = sleef_expf(values)

    assert actual.dtype == np.float32
    assert actual.shape == values.shape

    underflow = values < np.float32(-104)
    overflow = values > np.float32(88.72283)
    is_nan = np.isnan(values)
    in_range = (values >= np.float32(-104)) & (values <= np.float32(88.72283))

    assert np.all(actual[underflow] == np.float32(0.0))
    assert np.all(actual[overflow] == np.float32(np.inf))
    assert np.all(np.isnan(actual[is_nan]))
    if np.any(in_range):
        expected = np.exp(values[in_range].astype(np.float64)).astype(np.float32)
        min_subnormal = np.finfo(np.float32).smallest_subnormal
        ulp_diff = np.abs(
            actual[in_range].astype(np.float64) - expected.astype(np.float64)
        ) / np.maximum(np.spacing(expected).astype(np.float64), min_subnormal)
        assert np.all(ulp_diff <= 2.0)


# --- edge % 6 validation (Bug 2) ----------------------------------------------------


@pytest.mark.mlx
@settings(max_examples=20, deadline=None)
@given(
    level=st.integers(min_value=0, max_value=2),
    edge=st.integers(min_value=1, max_value=23).filter(
        lambda e: e % 6 != 0
    ),
    other=st.integers(min_value=6, max_value=12),
    non_cubic=st.booleans(),
)
def test_transformer_level_rejects_invalid_spatial_edges(
    mx: MlxRuntime, level: int, edge: int, other: int, non_cubic: bool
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


# --- 8665c2f: meter and micron NIfTI headers converted to mm ------------------------


@pytest.mark.mlx
@settings(max_examples=12, deadline=None)
@given(
    shape=st.tuples(
        st.integers(3, 5), st.integers(3, 5), st.integers(3, 5)
    ),
    spacings=st.tuples(
        st.floats(0.5, 3.0, allow_nan=False, allow_infinity=False),
        st.floats(0.5, 3.0, allow_nan=False, allow_infinity=False),
        st.floats(0.5, 3.0, allow_nan=False, allow_infinity=False),
    ),
    signs=st.tuples(
        st.sampled_from([-1.0, 1.0]),
        st.sampled_from([-1.0, 1.0]),
        st.sampled_from([-1.0, 1.0]),
    ),
    unit_scale=st.sampled_from([("meter", 1e-3), ("micron", 1e3)]),
    seed=st.integers(0, 10000),
)
def test_meter_and_micron_headers_match_millimeter_preprocessing(
    shape: tuple[int, int, int],
    spacings: tuple[float, float, float],
    signs: tuple[float, float, float],
    unit_scale: tuple[str, float],
    seed: int,
) -> None:
    """Meter and micron NIfTI headers scale to mm and match mm preprocessing (8665c2f)."""
    # NIfTI-1 stores affines in float32, so 1e-3/1e3 unit scaling shifts exact .5 ties.
    assume(all(abs(((n - 1) * s) % 1.0 - 0.5) > 1e-3 for n, s in zip(shape, spacings, strict=True)))
    unit, scale = unit_scale
    rng = np.random.default_rng(seed)
    voxels = rng.integers(-200, 300, size=shape, dtype=np.int16)
    affine_mm = np.eye(4, dtype=np.float64)
    affine_mm[:3, :3] = np.diag([s * g for s, g in zip(spacings, signs, strict=True)])
    affine_mm[:3, 3] = rng.uniform(-50.0, 50.0, size=3)

    with TemporaryDirectory() as raw_dir:
        tmp_path = Path(raw_dir)
        mm_path = tmp_path / "scan_mm.nii.gz"
        scaled_path = tmp_path / f"scan_{unit}.nii.gz"

        img_mm = nib.Nifti1Image(voxels, affine_mm)
        img_mm.set_qform(affine_mm, code=1)
        img_mm.set_sform(affine_mm, code=1)
        img_mm.header.set_xyzt_units("mm")
        nib.save(img_mm, mm_path)

        affine_scaled = affine_mm.copy()
        affine_scaled[:3] *= scale
        img_scaled = nib.Nifti1Image(voxels, affine_scaled)
        img_scaled.set_qform(affine_scaled, code=1)
        img_scaled.set_sform(affine_scaled, code=1)
        img_scaled.header.set_xyzt_units(unit)
        nib.save(img_scaled, scaled_path)

        vol_mm = read_monai_volume(mm_path)
        vol_scaled = read_monai_volume(scaled_path)
        assert np.allclose(vol_mm.affine, vol_scaled.affine, rtol=1e-4, atol=1e-4)

        net_mm, geom_mm = transforms.preprocess(vol_mm.data, vol_mm.affine)
        net_scaled, geom_scaled = transforms.preprocess(vol_scaled.data, vol_scaled.affine)
        assert geom_mm.network_shape == geom_scaled.network_shape
        assert np.allclose(net_mm, net_scaled, rtol=1e-4, atol=1e-4)

        out_path = tmp_path / "mask.nii.gz"
        write_volume(
            out_path, np.zeros(shape, dtype=np.float32), vol_scaled.affine, dtype=np.float32
        )
        written = nib.load(out_path)
        assert np.allclose(written.affine, vol_mm.affine, rtol=1e-4, atol=1e-4)


# --- 73ed515: wrongly shaped UNesT logits raise ModelExecutionError -----------------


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
    """run() raises ModelExecutionError when predictor logits fail shape contract (73ed515)."""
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


# --- cfcf9a8: protect model output publication --------------------------------------


@settings(max_examples=12, deadline=None)
@given(
    existing_bytes=st.binary(min_size=1, max_size=32),
    dangling=st.booleans(),
)
def test_output_publication_refuses_existing_or_dangling_targets(
    existing_bytes: bytes,
    dangling: bool,
) -> None:
    """run() refuses existing files and dangling symlinks before weight download (cfcf9a8)."""

    def fail_download(model_id: str) -> NoReturn:
        raise AssertionError(f"downloaded {model_id} before checking outputs")

    with TemporaryDirectory() as raw_dir, pytest.MonkeyPatch.context() as mp:
        mp.setattr(core_weights, "weights_dir", fail_download)
        tmp_path = Path(raw_dir)
        source = tmp_path / "scan.nii.gz"
        source.write_bytes(b"unread")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        target = out_dir / medmlx.OUTPUT_NAME
        if dangling:
            target.symlink_to(tmp_path / "missing_target.nii.gz")
        else:
            target.write_bytes(existing_bytes)

        with pytest.raises(InvalidInputError):
            medmlx.run(image_path=source, output_dir=out_dir, overwrite=False)

        if dangling:
            assert target.is_symlink()
        else:
            assert target.read_bytes() == existing_bytes


# --- cdd06bf: overlap window inference & padded finite check ------------------------


@pytest.mark.mlx
@settings(max_examples=8, deadline=None)
@given(
    shape=st.tuples(
        st.just(1),
        st.just(1),
        st.integers(4, 10),
        st.integers(4, 10),
        st.integers(4, 10),
    ),
    sw_batch_size=st.sampled_from([1, 2, 4]),
)
def test_predictor_rejects_nonfinite_padded_logits_and_matches_batches(
    mx: MlxRuntime, shape: tuple[int, int, int, int, int], sw_batch_size: int
) -> None:
    """UNesTPredictor checks padded window regions for non-finite logits (cdd06bf)."""

    def bad_padded(values: array) -> array:
        return mx.where(values == 0, mx.array(float("nan")), values)

    with pytest.raises(RuntimeError, match="non-finite logits"):
        UNesTPredictor(bad_padded, mx=mx, sw_batch_size=sw_batch_size)(
            np.ones(shape, dtype=np.float32)
        )

    seed_mx = cast("SeedRuntime[array, Dtype]", mx)
    net_a: DeterministicNetwork[array, Dtype] = DeterministicNetwork(7, mx=seed_mx)
    net_b: DeterministicNetwork[array, Dtype] = DeterministicNetwork(7, mx=seed_mx)
    host = np.ones((1, 1, 100, 8, 8), dtype=np.float32)
    out_a = UNesTPredictor(net_a, mx=mx, sw_batch_size=1)(host)
    out_b = UNesTPredictor(net_b, mx=mx, sw_batch_size=sw_batch_size)(host)
    assert np.array_equal(out_a, out_b)


# --- 0c37f9b: chunked vs unchunked attention equivalence ----------------------------


@pytest.mark.mlx
@settings(max_examples=12, deadline=None)
@given(
    grid=st.integers(min_value=1, max_value=3),
    seed=st.integers(0, 10000),
)
def test_chunked_attention_matches_unchunked_across_block_counts(
    mx: MlxRuntime, grid: int, seed: int
) -> None:
    """8-block chunked attention inside UNesT.transformer_level matches unchunked attention."""
    weights_np, _ = level_case(0, seed)
    blocks = grid**3
    channels = 8
    rng = np.random.default_rng(seed)
    weights_np["nestViT.levels.0.pos_embed"] = (
        rng.standard_normal((1, blocks, 216, channels)) * 0.05
    ).astype(np.float32)
    weights_mx = {name: mx.array(value) for name, value in weights_np.items()}
    mx.eval(weights_mx)
    net = UNesT(weights_mx, mx=mx, precision="source-fp32")

    edge = 6 * grid
    x_np = (rng.standard_normal((1, channels, edge, edge, edge)) * 0.25).astype(np.float32)
    chunked = net.transformer_level(mx.array(x_np), 0)

    # Unchunked reference matching UNesT.transformer_level math without the 8-block split.
    x_ndhwc = mx.transpose(mx.array(x_np), (0, 2, 3, 4, 1))
    ref = mx.reshape(x_ndhwc, (1, grid, 6, grid, 6, grid, 6, channels))
    ref = mx.reshape(mx.transpose(ref, (0, 1, 3, 5, 2, 4, 6, 7)), (1, blocks, 216, channels))
    ref = ref + net.weights["nestViT.levels.0.pos_embed"]
    heads = 4
    scale = (channels // heads) ** -0.5
    for layer in range(2):
        blk = f"nestViT.levels.0.transformer_encoder.{layer}"
        y = mx.fast.layer_norm(
            ref, net.weights[f"{blk}.norm1.weight"], net.weights[f"{blk}.norm1.bias"], 1e-6
        )
        qkv = y @ net.weights[f"{blk}.attn.qkv.weight"].T + net.weights[f"{blk}.attn.qkv.bias"]
        qkv = mx.transpose(
            mx.reshape(qkv, (1, blocks, 216, 3, heads, channels // heads)), (3, 0, 4, 1, 2, 5)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        attended = mx.softmax((q @ k.swapaxes(-2, -1)) * scale, axis=-1) @ v
        y_proj = mx.reshape(
            mx.transpose(attended, (0, 2, 3, 4, 1)), (1, blocks, 216, channels)
        )
        ref = ref + (
            y_proj @ net.weights[f"{blk}.attn.proj.weight"].T
            + net.weights[f"{blk}.attn.proj.bias"]
        )
        norm2 = mx.fast.layer_norm(
            ref, net.weights[f"{blk}.norm2.weight"], net.weights[f"{blk}.norm2.bias"], 1e-6
        )
        fc1 = norm2 @ net.weights[f"{blk}.mlp.fc1.weight"].T + net.weights[f"{blk}.mlp.fc1.bias"]
        ref = ref + (
            net.nn.gelu(fc1) @ net.weights[f"{blk}.mlp.fc2.weight"].T
            + net.weights[f"{blk}.mlp.fc2.bias"]
        )
    ref = mx.reshape(ref, (1, grid, grid, grid, 6, 6, 6, channels))
    unchunked = mx.reshape(
        mx.transpose(ref, (0, 7, 1, 4, 2, 5, 3, 6)), (1, channels, edge, edge, edge)
    )
    mx.eval(chunked, unchunked)
    np.testing.assert_allclose(
        cast(FloatArray, np.array(chunked)),
        cast(FloatArray, np.array(unchunked)),
        rtol=0.0,
        atol=1e-5,
    )


# --- a018fc6: blockwise argmax restoration / labels_from_logits ---------------------


@pytest.mark.mlx
@settings(max_examples=15, deadline=None)
@given(
    shape=st.tuples(st.integers(3, 6), st.integers(3, 6), st.integers(3, 6)),
    spacings=st.tuples(
        st.floats(0.8, 2.2, allow_nan=False, allow_infinity=False),
        st.floats(0.8, 2.2, allow_nan=False, allow_infinity=False),
        st.floats(0.8, 2.2, allow_nan=False, allow_infinity=False),
    ),
    perm=st.permutations([0, 1, 2]),
    signs=st.tuples(
        st.sampled_from([-1.0, 1.0]),
        st.sampled_from([-1.0, 1.0]),
        st.sampled_from([-1.0, 1.0]),
    ),
    seed=st.integers(0, 10000),
)
def test_labels_from_logits_matches_softmax_then_blockwise_argmax(
    shape: tuple[int, int, int],
    spacings: tuple[float, float, float],
    perm: list[int],
    signs: tuple[float, float, float],
    seed: int,
) -> None:
    """Fused labels_from_logits matches softmax + bundle_resample argmax + orient (a018fc6)."""
    rng = np.random.default_rng(seed)
    linear = np.eye(3, dtype=np.float64)[:, perm] * np.array(
        [s * g for s, g in zip(spacings, signs, strict=True)], dtype=np.float64
    )
    affine: DoubleArray = np.eye(4, dtype=np.float64)
    affine[:3, :3] = linear
    affine[:3, 3] = rng.uniform(-30.0, 30.0, size=3)

    _, geometry = transforms.preprocess(np.zeros(shape, dtype=np.float32), affine)
    logits = rng.standard_normal((4, *geometry.network_shape)).astype(np.float32)

    fused = transforms.labels_from_logits(logits, geometry)
    probabilities = transforms.softmax(logits)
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
