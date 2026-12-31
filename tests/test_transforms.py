"""Bitwise preprocessing, inversion, and writing against seeded upstream MONAI recordings."""

from pathlib import Path
from typing import cast

import nibabel as nib_runtime
import numpy as np
import pytest
from medmlx_core.volumes import read_monai_volume, read_volume, write_volume

from tests._contracts import NiftiIo, RecordedTransforms
from tests.fixture_cases import (
    HEADER_CASES,
    RUNNER_CASES,
    fixture_metadata,
    recording,
    write_header_case,
    write_runner_case,
)
from tests.numerical import full_probabilities
from unest_mlx import transforms
from unest_mlx._typing import DoubleArray, FloatArray

nib = cast(NiftiIo, nib_runtime)

Case = tuple[DoubleArray, FloatArray, RecordedTransforms]

# --- bundle transforms ---------------------------------------------------------------


@pytest.fixture(params=sorted((*RUNNER_CASES, *HEADER_CASES)))
def case(request: pytest.FixtureRequest, tmp_path: Path) -> Case:
    """Load an upstream transform fixture case."""
    path = recording(f"runner_{request.param}")
    with np.load(path, allow_pickle=False) as fixture:
        expected = {key: fixture[key] for key in fixture.files}
        info = fixture_metadata(fixture)
    expected.pop("metadata")
    assert info["torch_threads"] == 1
    path = tmp_path / f"{request.param}.nii.gz"
    if request.param in RUNNER_CASES:
        write_runner_case(request.param, path)
    else:
        write_header_case(request.param, path)
    volume = read_volume(path)
    assert np.array_equal(volume.data, expected["input_data"])
    assert np.array_equal(volume.affine, expected["input_affine"])
    monai_volume = read_monai_volume(path)
    assert np.array_equal(monai_volume.data, expected["input_data"])
    assert np.array_equal(monai_volume.affine, expected["reader_affine"])
    return monai_volume.affine, monai_volume.data, cast(RecordedTransforms, expected)


def test_preprocessing_matches_monai_bitwise(case: Case) -> None:
    """Compare preprocessing with the MONAI recording bitwise."""
    affine, data, expected = case
    image, geometry = transforms.preprocess(data, affine)
    assert image.dtype == expected["image"].dtype == np.float32
    assert np.array_equal(image, expected["image"])
    assert np.array_equal(geometry.network_affine, expected["network_affine"])
    assert geometry.network_shape == expected["image"].shape[1:]


def test_postprocessing_matches_monai_bitwise(case: Case) -> None:
    """Compare postprocessing with the MONAI recording bitwise."""
    affine, data, expected = case
    _, geometry = transforms.preprocess(data, affine)
    probabilities = full_probabilities(expected["logits"])
    assert np.array_equal(probabilities, expected["probabilities"])
    labels = transforms.labels_from_logits(expected["logits"], geometry)
    assert labels.dtype == expected["saved"].dtype == np.float32
    assert np.array_equal(labels, expected["labels"])
    assert np.array_equal(labels, expected["saved"])
    # Header correction defines the reader grid preserved by upstream inversion/writing.
    assert np.array_equal(expected["saved_affine"], expected["reader_affine"])
    assert expected["saved_codes"].tolist() == [1, 1]


def test_writer_matches_upstream_saved_data_and_grid(case: Case, tmp_path: Path) -> None:
    """Compare saved image data and geometry with the upstream recording."""
    _, _, expected = case
    path = tmp_path / "mask.nii.gz"
    write_volume(path, expected["labels"], expected["reader_affine"], dtype=np.float32)
    image = nib.load(str(path))
    assert np.array_equal(np.asanyarray(image.dataobj), expected["saved"])
    assert np.array_equal(image.affine, expected["saved_affine"])
    assert [int(image.header[key]) for key in ("qform_code", "sform_code")] == [1, 1]
