"""Public runner checked against the pinned upstream Torch/MONAI pipeline.

The end-to-end case uses an HCC-TACE CT crop and seeded reduced-width weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import NoReturn, cast

import medmlx_core.weights as core_weights
import nibabel as nib_runtime
import numpy as np
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.outputs import validate_outputs
from medmlx_core.typing import MlxRuntime

from tests._contracts import NiftiIo, RunnerMetadata
from tests.fixture_cases import ct_path, fixture_metadata, recording, runner_weights, write_ct_crop
from unest_mlx import medmlx, mlx_weights

nib = cast(NiftiIo, nib_runtime)


@pytest.mark.mlx
@pytest.mark.parametrize("batch_size", [1, 4])
def test_run_matches_upstream_pipeline_bitwise(
    tmp_path: Path, mx: MlxRuntime, monkeypatch: pytest.MonkeyPatch, batch_size: int,
) -> None:
    """Compare the real CT's saved mask with the recorded upstream pipeline."""
    weights = runner_weights(mlx_weights.required_shapes())
    checkpoint = tmp_path / "weights" / "unest.safetensors"
    checkpoint.parent.mkdir()
    mx.save_safetensors(str(checkpoint), {key: mx.array(value) for key, value in weights.items()})
    image = tmp_path / "ct_crop.nii.gz"
    write_ct_crop(image)
    # Only the expected inventory is reduced; loading, admission, and the graph are real.
    shapes = {key: value.shape for key, value in weights.items()}
    monkeypatch.setattr(mlx_weights, "required_shapes", lambda: dict(shapes))
    result = medmlx.run(
        image_path=image, weights_path=checkpoint.parent, output_dir=tmp_path / "out",
        sw_batch_size=batch_size,
    )
    assert result["details"]["sliding_window"]["sw_batch_size"] == batch_size
    mask_artifact = validate_outputs(result).artifacts["mask"]
    assert (mask_artifact["kind"], mask_artifact.get("grid_of")) == ("label_map", "image_path")
    assert mask_artifact.get("labels") == [
        {"value": label["value"], "name": label["name"]} for label in medmlx.LABELS
    ]
    written = nib.load(result["outputs"]["mask"])
    with np.load(recording("runner_end_to_end"), allow_pickle=False) as fixture:
        info = cast(RunnerMetadata, fixture_metadata(fixture))
        assert (info["windows"], info["sw_batch_size"], info["window_batches"]) == (2, 4, [2])
        assert np.array_equal(np.asanyarray(nib.load(image).dataobj), fixture["input_data"])
        assert np.array_equal(np.asanyarray(written.dataobj), fixture["saved"])
        assert np.array_equal(written.affine, fixture["saved_affine"])
        assert fixture["saved_codes"].tolist() == [1, 1]


@pytest.mark.mlx
def test_loaded_model_matches_one_shot_runs(
    tmp_path: Path, mx: MlxRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A loaded network reproduces one-shot masks for two different CTs, then rejects reuse."""
    weights = runner_weights(mlx_weights.required_shapes())
    checkpoint = tmp_path / "weights" / "unest.safetensors"
    checkpoint.parent.mkdir()
    mx.save_safetensors(str(checkpoint), {key: mx.array(value) for key, value in weights.items()})
    shapes = {key: value.shape for key, value in weights.items()}
    monkeypatch.setattr(mlx_weights, "required_shapes", lambda: dict(shapes))
    first = tmp_path / "ct_crop.nii.gz"
    write_ct_crop(first)
    source = nib.load(first)
    second = tmp_path / "ct_flipped.nii.gz"
    nib.save(nib.Nifti1Image(np.asanyarray(source.dataobj)[::-1].copy(), source.affine), second)
    images = (first, second)
    with medmlx.load_model(weights_path=checkpoint.parent) as model:
        loaded = [
            model.run(image_path=image, output_dir=tmp_path / f"loaded{index}", sw_batch_size=1)
            for index, image in enumerate(images)
        ]
    with pytest.raises(RuntimeError):
        model.run(image_path=first, output_dir=tmp_path / "closed")
    for index, (image, result) in enumerate(zip(images, loaded, strict=True)):
        single = medmlx.run(
            image_path=image, weights_path=checkpoint.parent,
            output_dir=tmp_path / f"single{index}", sw_batch_size=1,
        )
        assert Path(result["outputs"]["mask"]).read_bytes() == Path(
            single["outputs"]["mask"]
        ).read_bytes()


@pytest.mark.mlx
@pytest.mark.parametrize(("unit", "scale"), [("meter", 1e-3), ("micron", 1e3)])
def test_run_converts_meter_and_micron_headers_to_millimeters(
    tmp_path: Path, mx: MlxRuntime, monkeypatch: pytest.MonkeyPatch, unit: str, scale: float,
) -> None:
    """A copy of the CT in meters or microns gives the millimeter mask and its mm geometry."""
    weights = runner_weights(mlx_weights.required_shapes())
    checkpoint = tmp_path / "weights" / "unest.safetensors"
    checkpoint.parent.mkdir()
    mx.save_safetensors(str(checkpoint), {key: mx.array(value) for key, value in weights.items()})
    shapes = {key: value.shape for key, value in weights.items()}
    monkeypatch.setattr(mlx_weights, "required_shapes", lambda: dict(shapes))
    millimeter = tmp_path / "ct_mm.nii.gz"
    write_ct_crop(millimeter)
    source = nib.load(millimeter)
    affine = source.affine.copy()
    affine[:3] *= scale
    converted = nib.Nifti1Image(np.asanyarray(source.dataobj), affine)
    converted.set_qform(affine, code=1)
    converted.set_sform(affine, code=1)
    converted.header.set_xyzt_units(unit)
    other = tmp_path / f"ct_{unit}.nii.gz"
    nib.save(converted, other)
    masks = [
        nib.load(
            medmlx.run(
                image_path=path, weights_path=checkpoint.parent, output_dir=tmp_path / name
            )["outputs"]["mask"]
        )
        for path, name in ((millimeter, "mm"), (other, unit))
    ]
    assert np.array_equal(np.asanyarray(masks[0].dataobj), np.asanyarray(masks[1].dataobj))
    assert np.allclose(masks[0].affine, masks[1].affine, rtol=0.0, atol=1e-4)
    assert np.allclose(masks[1].affine, source.affine, rtol=0.0, atol=1e-4)


@pytest.mark.parametrize(
    "problem", ["bad_suffix", "non_bool_overwrite", "existing_output", "dangling_output",
                "zero_batch", "bool_batch", "corrupt_image"]
)
def test_run_rejects_bad_arguments_before_downloading_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    """Each rejection category fails before the weights download starts."""

    def download(model_id: str) -> NoReturn:
        """Fail if the download starts before the refusal."""
        raise AssertionError(f"downloaded {model_id} before checking arguments")

    monkeypatch.setattr(core_weights, "weights_dir", download)
    source = tmp_path / ("scan.txt" if problem == "bad_suffix" else "scan.nii.gz")
    if problem in {"corrupt_image", "bad_suffix"}:
        source.write_bytes(b"invalid NIfTI")
    else:
        nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), source)
    output_dir = tmp_path / "out"
    if problem == "existing_output":
        output_dir.mkdir()
        (output_dir / medmlx.OUTPUT_NAME).write_bytes(b"kept")
    elif problem == "dangling_output":
        output_dir.mkdir()
        (output_dir / medmlx.OUTPUT_NAME).symlink_to(tmp_path / "missing.nii.gz")
    overwrite = cast(bool, "false") if problem == "non_bool_overwrite" else False
    with pytest.raises(InvalidInputError):
        medmlx.run(
            image_path=source, output_dir=output_dir, overwrite=overwrite,
            sw_batch_size=0 if problem == "zero_batch" else cast(int, True)
            if problem == "bool_batch" else 4,
        )


@pytest.mark.parametrize(
    "defect", ["missing", "torch", "file", pytest.param("mismatched", marks=pytest.mark.mlx)]
)
def test_rejects_missing_or_unconverted_weights(
    tmp_path: Path, defect: str, request: pytest.FixtureRequest
) -> None:
    """Reject a checkpoint file, a folder without the native checkpoint, or bad tensors."""
    image = tmp_path / "image.nii.gz"
    if defect == "mismatched":
        volume = nib.load(ct_path())
        crop = np.asanyarray(volume.dataobj)[200:216, 200:216, 40:48]
        affine = volume.affine.copy()
        affine[:3, 3] += affine[:3, :3] @ np.array([200, 200, 40])
        nib.save(nib.Nifti1Image(crop, affine), image)
    else:
        nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), image)
    folder = tmp_path / "weights"
    folder.mkdir()
    weights = folder / ("model.pt" if defect == "torch" else "unest.safetensors")
    if defect in ("torch", "file"):
        weights.write_bytes(b"")
    elif defect == "mismatched":
        # A checkpoint holding only one of the released tensors fails the strict inventory.
        mx = request.getfixturevalue("mx")
        mx.save_safetensors(str(weights), {"out.conv.conv.bias": mx.zeros((4,))})
    given = weights if defect == "file" else folder
    with pytest.raises(AssetNotReadyError):
        medmlx.run(image_path=image, weights_path=given, output_dir=tmp_path / "out")


@pytest.mark.mlx
def test_run_translates_sliding_window_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from medmlx_core import sliding_window

    def load_stub(*args: object, **kwargs: object) -> object:
        return object()

    def bad_window(*args: object, **kwargs: object) -> NoReturn:
        raise ValueError("window output has the wrong shape")

    image = tmp_path / "image.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), image)
    (tmp_path / "unest.safetensors").touch()
    monkeypatch.setattr(medmlx, "_load_network", load_stub)
    monkeypatch.setattr(sliding_window, "sliding_window_inference", bad_window)
    with pytest.raises(ModelExecutionError) as failure:
        medmlx.run(image_path=image, weights_path=tmp_path, output_dir=tmp_path)
    assert isinstance(failure.value.__cause__, ValueError)


def test_run_rejects_invalid_precision_and_cli_exposes_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject unknown precision before download and expose --precision via medmlx CLI."""
    import argparse
    from typing import Literal

    from medmlx_core.cli import add_options

    def download(model_id: str) -> NoReturn:
        raise AssertionError(f"downloaded {model_id} before checking arguments")

    monkeypatch.setattr(core_weights, "weights_dir", download)
    source = tmp_path / "scan.nii.gz"
    source.write_bytes(b"unread")
    with pytest.raises(InvalidInputError, match="precision"):
        medmlx.run(
            image_path=source,
            output_dir=tmp_path / "out",
            precision=cast(Literal["source-fp32"], "bad"),
        )
    parser = argparse.ArgumentParser()
    add_options(parser, medmlx.run)
    base = ["--image-path", str(source), "--output-dir", str(tmp_path / "out")]
    for choice in ("source-fp32", "fast-fp32", "tf32", "fast-fp16"):
        assert parser.parse_args([*base, "--precision", choice]).precision == choice
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--precision", "bad"])


@pytest.mark.parametrize("precision", ["source-fp32", "fast-fp32", "fast-fp16"])
def test_full_float32_precisions_refuse_a_tf32_process(
    monkeypatch: pytest.MonkeyPatch, precision: str
) -> None:
    """A process already on TF32 cannot build a network that reports full float32."""
    from typing import Literal

    from unest_mlx import mlx_model

    monkeypatch.setattr(mlx_model, "tf32_active", lambda: True)
    with pytest.raises(InvalidInputError, match="new process"):
        mlx_model.UNesT(
            {}, mx=cast(MlxRuntime, object()), precision=cast(Literal["source-fp32"], precision)
        )
