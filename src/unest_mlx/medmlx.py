"""medmlx declaration and end-to-end runner for renal UNesT segmentation.

Follows ``renalStructures_UNEST_segmentation`` 0.2.7's inference configuration:
the NIfTI reader, RAS/1 mm preprocessing, batches of four 96-cubed windows,
softmax, inverse transforms, argmax, and float32 NIfTI writing.

The model is intended for contrast-enhanced CT in the arterial or portal venous phase,
as in the upstream bundle's training data. It has failed on the non-contrast scans tried
so far (the kidneys were missed), so check enhancement before running it.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from medmlx_core import request_tf32
from medmlx_core.declarations import EstimateImage, ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.files import input_file, output_targets, publish
from medmlx_core.outputs import artifact
from medmlx_core.runtime import import_mlx
from medmlx_core.transforms import axis_codes
from medmlx_core.typing import MlxRuntime
from medmlx_core.volumes import read_monai_volume, write_volume
from medmlx_core.weights import load_tensors, weights_file, weights_revision

from unest_mlx._typing import DoubleArray, FloatArray, Label, NativeNetwork, RunResult

if TYPE_CHECKING:
    from unest_mlx.transforms import Geometry

OUTPUT_NAME = "mask.nii.gz"
_PRECISIONS = ("source-fp32", "fast-fp32", "tf32", "fast-fp16")
# The bundle's configs/metadata.json network_data_format.outputs.pred.channel_def.
LABELS: tuple[Label, ...] = (
    {"value": 0, "name": "background"},
    {"value": 1, "name": "kidney cortex"},
    {"value": 2, "name": "medulla"},
    {"value": 3, "name": "pelvicalyceal system"},
)

MODEL: ModelDeclaration = {
    "id": "unest",
    "label": "Renal structures UNesT segmentation",
    "task": "segmentation",
    "input_requirements": [
        {"images": {"image_path": {
            "modality": "CT", "contrast": "enhanced", "phase": phase, "units": "HU",
        }}}
        for phase in ("arterial", "portal_venous")
    ],
    "run": "unest_mlx.medmlx:run",
    "validate_arguments": "unest_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "unest_mlx.medmlx:estimate_peak_bytes",
    "cohort": "unest_mlx.medmlx:load_model",
    # Measured MLX peak for a 512x512x99 contrast CT; larger inputs need more.
    "peak_memory_gb": 4.0,
    "summary": (
        "Kidney cortex, medulla, and pelvicalyceal system segmentation for one CT "
        "volume with the MONAI renalStructures_UNEST_segmentation 0.2.7 bundle."
    ),
    "labels": {str(label["value"]): label["name"] for label in LABELS},
    "example_arguments": {
        "image_path": "abdomen_ct.nii.gz",
        "output_dir": "unest_out",
    },
}
# configs/inference.json: SlidingWindowInferer(roi_size=[96, 96, 96], sw_batch_size=4,
# overlap=0.5). The roi size and overlap are fixed in UNesTPredictor.
SW_BATCH_SIZE = 4


def estimate_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object],
) -> int | None:
    """Budget a full kidney grid plus the measured four-window UNesT working set."""
    if len(images) != 1 or arguments.get("weights_path") is not None:
        return None
    shape, spacing = images[0]["shape"], images[0]["spacing_mm"]
    if len(shape) != 3 or not spacing or len(spacing) != 3:
        return None
    extent = [n * mm for n, mm in zip(shape, spacing, strict=True)]
    if not all(math.isfinite(x) and 0 < x < 2**31 for x in extent):
        return None
    batch = arguments.get("sw_batch_size", SW_BATCH_SIZE)
    if type(batch) is not int or batch < 1:
        return None
    # The network sees 1 mm voxels. Charge one input, four logits and blend weights
    # beyond the reference CT. Extra windows scale the entire measured working set.
    voxels = math.prod(max(96, math.ceil(n)) for n in extent)
    peak = math.ceil(4_000_000_000 * max(1, batch / SW_BATCH_SIZE))
    return peak + 24 * max(0, voxels - 512 * 512 * 99)


def validate_arguments(*, precision: str, sw_batch_size: object, **_: object) -> None:
    """Check window batching and allowed arithmetic without changing the MLX process."""
    if precision not in _PRECISIONS:
        raise InvalidInputError(f"precision must be one of {', '.join(_PRECISIONS)}")
    if type(sw_batch_size) is not int or sw_batch_size < 1:
        raise InvalidInputError("sw_batch_size must be a positive integer")


def run(
    *,
    image_path: str | os.PathLike[str],
    weights_path: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str],
    overwrite: bool = False,
    sw_batch_size: int = SW_BATCH_SIZE,
    precision: Literal["source-fp32", "fast-fp32", "tf32", "fast-fp16"] = "source-fp32",
) -> RunResult:
    """Segment kidney cortex, medulla, and pelvicalyceal system in one CT volume.

    Preprocessing follows the bundle: reorient to RAS, resample to 1 mm spacing
    (bilinear), clip -175 to 250 HU and scale to 0-1. Windows of 96x96x96 voxels with 0.5
    overlap are run through the network, softmaxed, resampled back to the input grid and
    reduced with argmax. The model targets contrast-enhanced CT (arterial or portal venous
    phase) and has failed on non-contrast scans. To segment several CTs with one loaded
    network, use :func:`load_model`.

    Args:
        image_path: 3D CT NIfTI (``.nii`` or ``.nii.gz``) in Hounsfield units, with
            contrast enhancement. Header slope and intercept are applied on read.
            Meter and micron spatial units are converted to mm; unspecified is taken as mm.
        weights_path: Optional model folder containing ``unest.safetensors``.
            Omit to download and reuse ``MedMLX/unest-renal-ct-mlx`` automatically.
        output_dir: Directory for ``mask.nii.gz``; created when the mask is written.
        overwrite: Replace an existing mask in ``output_dir`` (default ``False``);
            input aliases are refused.
        sw_batch_size: Positive number of windows evaluated together; defaults to
            the source batch of four. Smaller batches reduce activation residency.
        precision: Numerical precision mode: ``"source-fp32"`` (default, exact
            source-parity FP32), ``"fast-fp32"`` (FP32 + exact split-FP16 NAX),
            ``"tf32"`` (M5 TF32 matmuls + NAX), or ``"fast-fp16"`` (FP16 NAX
            convolutions, deconv, and transformer matmuls with FP32 normalization,
            softmax, and output logits).

    Returns:
        ``{"outputs": {"mask": path}, "artifacts": {"mask": ...}, "details": {...}}``. The
        mask artifact is a ``label_map`` in ``image_physical`` space on ``image_path``'s grid,
        labeled with the four bundle classes (``LABELS``). The mask keeps the input's
        shape and reader affine; upstream header correction may replace a conflicting
        affine with the form matching the header zooms. Like ``SaveImaged`` it stores
        float32 label values 0-3 with sform and qform code 1 and mm spatial units.

    Raises:
        InvalidInputError: The image is missing, not a finite 3D NIfTI with a valid
            affine and float32-range voxels (``medmlx_core.volumes.read_monai_volume``),
            has an unknown spatial unit, ``overwrite`` is not a bool, ``precision`` is
            invalid (or ``tf32`` cannot be activated), ``output_dir`` is not a directory,
            or the mask exists and ``overwrite`` is false.
        AssetNotReadyError: ``weights_path`` is not a folder, or its
            ``unest.safetensors`` is missing, unreadable or does not match the released
            tensor inventory.
        ModelExecutionError: The network failed, or produced logits of the wrong shape,
            non-finite logits or invalid labels.
        MissingDependencyError: MLX or its Metal GPU is unavailable (no CPU fallback).
    """

    started = time.perf_counter()
    # Check every argument before downloading weights or loading MLX.
    source, mask_path = _targets(image_path, output_dir, overwrite, sw_batch_size)
    _check_precision(precision)
    mx = import_mlx() if weights_path is None else None
    weights = weights_file("unest", weights_path, "unest.safetensors")
    reader_affine, network_input, geometry = _read(source)
    if mx is None:
        mx = import_mlx()
    # The one-shot run builds the network after preprocessing, as before.
    network = _load_network(weights, mx=mx, precision=precision)
    return _segment(
        network, mx, network_input, geometry, reader_affine, mask_path,
        sw_batch_size=sw_batch_size, precision=precision,
        revision=weights_revision(weights.parent), started=started,
    )


class UNesTModel:
    """One loaded UNesT network reused for serial CT volumes until :meth:`close`.

    Weight admission and network construction happen once, for one ``precision``;
    each :meth:`run` call then has the one-shot :func:`run` contract for one CT.
    The model owns only the network: volumes, logits and masks belong to each call,
    and MLX's buffer cache is cleared after each call. ``weights_revision`` is read
    at loading.
    """

    def __init__(
        self,
        *,
        weights_path: str | os.PathLike[str] | None = None,
        precision: Literal["source-fp32", "fast-fp32", "tf32", "fast-fp16"] = "source-fp32",
    ) -> None:
        """Admit and load the checkpoint, raising like :func:`run`."""
        _check_precision(precision)
        mx = import_mlx()
        weights = weights_file("unest", weights_path, "unest.safetensors")
        self._mx = mx
        self._precision = precision
        self._revision = weights_revision(weights.parent)
        self._network: NativeNetwork | None = _load_network(weights, mx=mx, precision=precision)

    def run(
        self,
        *,
        image_path: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        overwrite: bool = False,
        sw_batch_size: int = SW_BATCH_SIZE,
    ) -> RunResult:
        """Segment one CT with the loaded network; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        network = self._network
        if network is None:
            raise RuntimeError("UNesT model is closed")
        started = time.perf_counter()
        source, mask_path = _targets(image_path, output_dir, overwrite, sw_batch_size)
        try:
            reader_affine, network_input, geometry = _read(source)
            return _segment(
                network, self._mx, network_input, geometry, reader_affine, mask_path,
                sw_batch_size=sw_batch_size, precision=self._precision,
                revision=self._revision, started=started,
            )
        finally:
            # Return this case's freed buffers so the next case starts from the
            # resident weights alone, as a one-shot run in a new process would.
            self._mx.clear_cache()

    def close(self) -> None:
        """Release the network; later :meth:`run` calls raise ``RuntimeError``."""
        self._network = None
        self._mx.clear_cache()

    def __enter__(self) -> UNesTModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(
    *,
    weights_path: str | os.PathLike[str] | None = None,
    precision: Literal["source-fp32", "fast-fp32", "tf32", "fast-fp16"] = "source-fp32",
) -> UNesTModel:
    """Load UNesT once to segment several CT volumes, or for a MedMLX cohort.

    ``weights_path`` and ``precision`` have their meaning in :func:`run`. Close the
    returned model, or use it as a context manager, to release it.
    """
    return UNesTModel(weights_path=weights_path, precision=precision)


def _targets(
    image_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    overwrite: bool,
    sw_batch_size: int,
) -> tuple[Path, Path]:
    """Return the CT and mask paths after the preflight input and output checks."""
    source = input_file("image_path", image_path).absolute()
    if not source.name.lower().endswith((".nii", ".nii.gz")):
        raise InvalidInputError(f"image_path must be a .nii or .nii.gz file: {source}")
    if type(sw_batch_size) is not int or sw_batch_size <= 0:
        raise InvalidInputError("sw_batch_size must be a positive integer")
    mask_path = output_targets(
        output_dir, {"mask": OUTPUT_NAME}, overwrite=overwrite, inputs=[source]
    )["mask"]
    return source, mask_path


def _check_precision(precision: str) -> None:
    """Reject an unknown precision and switch the process to TF32 when it is requested."""
    if precision not in _PRECISIONS:
        raise InvalidInputError(f"precision must be one of {', '.join(_PRECISIONS)}")
    if precision == "tf32":
        request_tf32(True)


def _read(source: Path) -> tuple[DoubleArray, FloatArray, Geometry]:
    """Read the CT and return its reader affine, network input and resampling geometry."""
    from unest_mlx import transforms

    volume = read_monai_volume(source)
    reader_affine = volume.affine
    network_input, geometry = transforms.preprocess(volume.data, reader_affine)
    return reader_affine, network_input, geometry


def _segment(
    network: NativeNetwork,
    mx: MlxRuntime,
    network_input: FloatArray,
    geometry: Geometry,
    reader_affine: DoubleArray,
    mask_path: Path,
    *,
    sw_batch_size: int,
    precision: str,
    revision: str | None,
    started: float,
) -> RunResult:
    """Run the sliding window over one preprocessed CT, then write and describe its mask."""
    from unest_mlx import transforms
    from unest_mlx.mlx_predictor import UNesTPredictor

    predictor = UNesTPredictor(network, mx=mx, sw_batch_size=sw_batch_size)
    try:
        logits = predictor(network_input[None])
    except RuntimeError as error:
        raise ModelExecutionError(str(error)) from error
    logits = logits[0]
    if logits.ndim != 4 or tuple(logits.shape[1:]) != geometry.network_shape:
        raise ModelExecutionError(
            f"UNesT logits {logits.shape} do not match {geometry.network_shape}"
        )
    labels = transforms.labels_from_logits(logits, geometry)
    del logits
    counts = np.bincount(labels.astype(np.uint8).ravel(), minlength=len(LABELS))
    # Like MONAI's NibabelWriter: float32 labels, sform and qform code 1, mm units.
    publish(
        {
            mask_path: lambda partial: write_volume(
                partial, labels, reader_affine, dtype=np.float32
            )
        }
    )
    return {
        "outputs": {"mask": mask_path.resolve().as_posix()},
        "artifacts": {
            "mask": artifact(
                kind="label_map",
                coordinate_space="image_physical",
                grid_of="image_path",
                labels=[{"value": label["value"], "name": label["name"]} for label in LABELS],
            )
        },
        "details": {
            "weights_revision": revision,
            "labels": [cast(Label, dict(label)) for label in LABELS],
            "voxel_counts": {
                str(label["name"]): int(counts[label["value"]])
                for label in LABELS
            },
            "shape": [int(value) for value in labels.shape],
            "dtype": "float32",
            "input_orientation": axis_codes(reader_affine),
            "network_shape": [int(value) for value in geometry.network_shape],
            "sliding_window": {
                "roi_size": [96, 96, 96],
                "sw_batch_size": sw_batch_size,
                "overlap": 0.5,
            },
            "precision": precision,
            "mlx_device": str(mx.default_device()),
            "duration_seconds": round(time.perf_counter() - started, 3),
        },
    }


def _load_network(
    path: Path,
    *,
    mx: MlxRuntime,
    precision: Literal["source-fp32", "fast-fp32", "tf32", "fast-fp16"] = "source-fp32",
) -> NativeNetwork:
    """Load ``path``, check it against the released inventory and build the MLX network."""

    from unest_mlx import mlx_weights
    from unest_mlx.mlx_model import UNesT

    weights = load_tensors(
        path, model_id="unest", label="UNesT", shapes=mlx_weights.required_shapes()
    )
    return UNesT(weights, mx=mx, precision=precision)
