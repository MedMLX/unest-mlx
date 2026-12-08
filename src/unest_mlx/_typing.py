"""Native tensor, image geometry and result contracts for the renal bundle."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NotRequired, TypedDict

import numpy as np
from medmlx_core.outputs import RunResult as _RunResult
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mlx.core import array


type FloatArray = NDArray[np.float32]
type DoubleArray = NDArray[np.float64]
type IntArray = NDArray[np.int_]
type NativeNetwork = Callable[[array], array]


class Label(TypedDict):
    """One entry of the mask's label table: integer voxel value and structure name."""

    value: int
    name: str


class SlidingWindowDetails(TypedDict):
    roi_size: list[int]
    sw_batch_size: int
    overlap: float


class RunDetails(TypedDict):
    """JSON-compatible run metadata returned under ``details`` by ``medmlx.run``.

    ``voxel_counts`` is keyed by label name. ``shape`` and ``dtype`` describe the
    written mask (the input grid, float32). ``input_orientation`` is the axis-code string
    of the reader affine before reorientation to RAS (for example ``"LAS"``).
    ``network_shape`` is the voxel grid the network ran on after RAS reorientation and
    1 mm resampling. ``mlx_device`` is ``str(mx.default_device())`` and
    ``duration_seconds`` is wall time from the start of the call until the mask has been
    written, so it includes image reading and weight loading.
    """

    weights_revision: NotRequired[str | None]
    labels: list[Label]
    voxel_counts: dict[str, int]
    shape: list[int]
    dtype: str
    input_orientation: str
    network_shape: list[int]
    sliding_window: SlidingWindowDetails
    precision: str
    mlx_device: str
    duration_seconds: float


class RunOutputs(TypedDict):
    """Files written by a run; ``mask`` is the absolute path of ``mask.nii.gz``."""

    mask: str


# Return value of ``unest_mlx.medmlx.run``.
type RunResult = _RunResult[RunDetails, RunOutputs]
