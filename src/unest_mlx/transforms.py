"""Image geometry and label restoration for the MONAI 1.6.0 renal UNesT bundle.

The pinned bundle configuration (``configs/inference.json``, no ``_disabled_`` steps)
preprocesses with ``LoadImaged`` (nibabel reader) -> ``EnsureChannelFirstd`` ->
``Orientationd("RAS")`` -> ``Spacingd(1 mm, bilinear)`` -> ``ScaleIntensityRanged``
(-175..250 HU -> 0..1, clipped), and postprocesses with ``Activationsd(softmax)`` ->
``Invertd`` (bilinear inverse of the spacing and orientation) ->
``AsDiscreted(argmax)``. Reference recordings use the upstream MONAI 1.6.0 package.

Conventions: volumes are channel first, ``(C, X, Y, Z)``, where the three spatial axes
are the array's own storage axes (after ``preprocess`` they are the RAS axes). Affines
are float64 4x4 voxel-to-world matrices in millimeters, as in nibabel.

Header correction, orientation, spacing and intensity scaling on the way in come from
``medmlx_core.transforms``. Metal restores the recorded bundle grid before inverse orientation.

MONAI resamples through Torch ``affine_grid`` and ``grid_sample`` in float64.
The affine arithmetic and vectorized softmax follow the pinned Torch reference
recorded on macOS arm64 with one thread. The implementation preserves the
reference's multiply-add grouping and float32 exponential rounding. Preprocessing,
probabilities, inversion, labels, and written grids are compared exactly with those
upstream recordings (synthetic inputs only); other recording platforms are outside the
package's scope.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from medmlx_core import transforms as core_transforms
from medmlx_core.geometry import AFFINE_TOL as AFFINE_TOL
from medmlx_core.metal_resample import bundle_resample
from numpy.typing import ArrayLike, NDArray

from unest_mlx._typing import (
    DoubleArray,
    FloatArray,
)

PIXDIM = (1.0, 1.0, 1.0)
AXCODES = "RAS"
# ScaleIntensityRanged window: -175..250 HU is mapped linearly to 0..1 and clipped.
A_MIN, A_MAX, B_MIN, B_MAX = -175, 250, 0.0, 1.0
# Float32 lanes used by the pinned Torch reference's vectorized softmax.
_VECTOR_LANES = 8
# Largest float32 whose expf is finite (0x42b17217); larger values overflow to +inf.
_EXP_OVERFLOW = np.float32(88.72283)
_EXP_UNDERFLOW = np.float32(-104)


@dataclass(frozen=True)
class Geometry:
    """Grids and affines tracked by the forward transforms for the inversion.

    Shapes are voxel counts per spatial axis; affines are 4x4 voxel-to-world matrices
    interpreted in mm. These transforms do not inspect NIfTI unit metadata.
    ``original_*`` is the reader grid of the input volume, ``oriented_*`` the grid after
    reorientation to RAS, and ``network_*`` the 1 mm grid the network runs on.
    """

    original_affine: DoubleArray
    original_shape: tuple[int, int, int]
    oriented_affine: DoubleArray
    oriented_shape: tuple[int, int, int]
    network_affine: DoubleArray
    network_shape: tuple[int, int, int]


def _two_sum(a: DoubleArray, b: DoubleArray) -> tuple[DoubleArray, DoubleArray]:
    """Error-free sum (Knuth): ``(s, e)`` with ``s = fl(a + b)`` and ``a + b = s + e``."""

    total = a + b
    shifted = total - a
    return total, (a - (total - shifted)) + (b - shifted)


def preprocess(data: FloatArray, affine: DoubleArray) -> tuple[FloatArray, Geometry]:
    """Bundle preprocessing of one 3D volume; returns ``1xXxYxZ`` float32 network input.

    Args:
        data: Float32 voxel values in Hounsfield units, in the reader's storage order
            ``(X, Y, Z)``.
        affine: The reader's 4x4 voxel-to-world affine (``read_monai_volume``).

    Returns:
        The volume reoriented to RAS, bilinearly resampled to 1 mm spacing and scaled to
        [0, 1], plus the ``Geometry`` needed by ``labels_from_logits``. An axis
        whose spacing is already within ``AFFINE_TOL`` of 1 mm keeps its spacing rather
        than being snapped, as in MONAI's ``Spacing``.
    """

    original_affine = np.array(affine, dtype=np.float64, copy=True)
    image = data[None]
    original_shape = cast(tuple[int, int, int], tuple(int(value) for value in image.shape[1:]))
    image, oriented_affine = core_transforms.orient(image, original_affine, AXCODES)
    oriented_shape = cast(tuple[int, int, int], tuple(int(value) for value in image.shape[1:]))
    image, network_affine = core_transforms.spacing(image, oriented_affine, PIXDIM, backend="metal")
    network_shape = cast(tuple[int, int, int], tuple(int(value) for value in image.shape[1:]))
    geometry = Geometry(
        original_affine=original_affine,
        original_shape=original_shape,
        oriented_affine=oriented_affine,
        oriented_shape=oriented_shape,
        network_affine=network_affine,
        network_shape=network_shape,
    )
    scaled = core_transforms.scale_intensity_range(image, A_MIN, A_MAX, B_MIN, B_MAX)
    return scaled, geometry


def _fma32(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> FloatArray:
    """Correctly rounded float32 ``a * b + c`` (exact product, sum rounded to odd)."""

    product = np.asarray(a, np.float32).astype(np.float64) * np.asarray(b, np.float32)
    total, error = _two_sum(product, np.asarray(c, np.float32).astype(np.float64))
    even = (total.view(np.int64) & 1) == 0
    toward = np.where(error > 0, np.inf, -np.inf)
    total = np.where((error != 0) & even, np.nextafter(total, toward), total)
    return total.astype(np.float32)


def _sleef_expf(values: FloatArray) -> FloatArray:
    """SLEEF ``expf_u10`` with fused multiply-adds, Torch's ``Vectorized<float>::exp``."""

    underflow = values < _EXP_UNDERFLOW
    overflow = values > _EXP_OVERFLOW
    # Mask non-finite and out-of-range lanes before rint().astype(int32) so -inf,
    # +inf, NaN, and x > 88.72283 never trigger float-to-int32 UB or exponent overflow.
    in_range = (values >= _EXP_UNDERFLOW) & (values <= _EXP_OVERFLOW)
    safe = np.where(in_range, values, np.float32(0.0))
    q = np.rint(
        safe * np.float32(1.442695040888963407359924681001892137426645954152985934)
    ).astype(np.int32)
    qf = q.astype(np.float32)
    s = _fma32(qf, np.float32(-0.693145751953125), safe)
    s = _fma32(qf, np.float32(-1.428606765330187045e-06), s)
    u = np.float32(0.000198527617612853646278381)
    for coefficient in (
        0.00139304355252534151077271,
        0.00833336077630519866943359,
        0.0416664853692054748535156,
        0.166666671633720397949219,
        0.5,
    ):
        u = _fma32(u, s, np.float32(coefficient))
    u = np.float32(1.0) + _fma32(s * s, u, s)
    half = q >> 1
    u = u * ((half + 127) << 23).astype(np.int32).view(np.float32)
    u = u * ((q - half + 127) << 23).astype(np.int32).view(np.float32)
    u = np.where(underflow, np.float32(0.0), u)
    u = np.where(overflow, np.float32(np.inf), u)
    return np.where(np.isnan(values), values, u).astype(np.float32)


def _block_softmax(block: FloatArray, scalar: bool) -> FloatArray:
    """Evaluate a block with Torch's SIMD exponential or its scalar tail."""
    shifted = block - block.max(axis=0)
    exponent = (np.exp(shifted.astype(np.float64)).astype(np.float32)
                if scalar else _sleef_expf(shifted))
    total = exponent[0].copy()
    for channel in exponent[1:]:
        total += channel
    return exponent / total


def source_softmax(size: int) -> core_transforms.SourceSoftmax:
    """Select Torch's vector or scalar exponential by voxel offset in the full source grid."""
    vectorized = size - size % _VECTOR_LANES

    def exact(values: FloatArray, offsets: NDArray[np.int64]) -> FloatArray:
        probabilities = np.empty_like(values)
        scalar = offsets >= vectorized
        for use_scalar, selected in ((False, ~scalar), (True, scalar)):
            if selected.any():
                probabilities[:, selected] = _block_softmax(values[:, selected], use_scalar)
        return probabilities

    return exact


def labels_from_logits(logits: FloatArray, geometry: Geometry) -> FloatArray:
    """Restore source-grid labels directly from network logits in depth slabs."""
    labels, _ = bundle_resample(
        logits, geometry.network_affine, geometry.oriented_affine, geometry.oriented_shape,
        arithmetic="small-bmm", argmax=True, softmax=source_softmax(logits[0].size),
    )
    # Undo the recorded axis moves from an exact RAS grid. At 45 degrees of obliquity
    # rounding could give the oriented affine other axis codes than the scan had.
    axcodes = core_transforms.axis_codes(geometry.original_affine)
    return core_transforms.orient(labels, np.eye(4), axcodes)[0][0]

