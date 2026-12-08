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

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import cast

import nibabel as nib_runtime
import numpy as np
from medmlx_core import transforms as core_transforms
from medmlx_core.geometry import AFFINE_TOL as AFFINE_TOL
from medmlx_core.geometry import fma as fma
from medmlx_core.metal_resample import bundle_resample
from medmlx_core.volumes import Volume
from numpy.typing import ArrayLike, NDArray

from unest_mlx._typing import (
    DoubleArray,
    FloatArray,
    Nibabel,
    NumpyFlip,
    RealArray,
)

nib = cast(Nibabel, nib_runtime)

PIXDIM = (1.0, 1.0, 1.0)
AXCODES = "RAS"
# ScaleIntensityRanged window: -175..250 HU is mapped linearly to 0..1 and clipped.
A_MIN, A_MAX, B_MIN, B_MAX = -175, 250, 0.0, 1.0
# The source softmax evaluates disjoint spatial blocks concurrently.
_THREADS = min(8, os.cpu_count() or 1)
# Output voxels per block. The concurrent blocks together span the 2**21 voxels
# that bounded the serial loop's float64 temporaries, so threading does not
# raise peak memory. Every voxel's value is independent of the block size.
_BLOCK_VOXELS = max(1, (1 << 21) // _THREADS)
# Float32 lanes used by the pinned Torch reference's vectorized softmax.
_VECTOR_LANES = 8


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


def _each_block(starts: range, work: Callable[[int], None]) -> None:
    """Run ``work`` for each block start on a thread pool, re-raising its first error.

    Blocks write disjoint outputs and NumPy releases the GIL in their arithmetic
    and gathers, so the threads change only the elapsed time, not any value.
    """

    with ThreadPoolExecutor(max_workers=_THREADS) as pool:
        for task in [pool.submit(work, start) for start in starts]:
            task.result()


def spatial_resample(
    image: RealArray,
    src_affine: DoubleArray,
    dst_affine: DoubleArray,
    spatial_size: tuple[int, ...],
    *,
    channel_argmax: bool = False,
) -> tuple[FloatArray, DoubleArray]:
    """MONAI ``SpatialResample`` (bilinear, border, float64); returns float32 data and affine.

    ``channel_argmax`` returns float32 ``argmax`` labels ``(1, *spatial_size)`` of the
    resampled float32 data instead, computed per slab on Metal.

    ``image`` is ``(C, X, Y, Z)`` on the grid ``src_affine``; the result is sampled onto
    ``dst_affine`` with ``spatial_size`` voxels. The data is returned unresampled
    (cast to float32) when the shapes are ``np.allclose`` and either the affines or
    their relative transform and identity are ``np.allclose`` with ``atol=AFFINE_TOL``.
    These comparisons retain NumPy's default relative tolerance as well.
    """

    return bundle_resample(
        image.astype(np.float32, copy=False), src_affine, dst_affine, spatial_size,
        arithmetic="small-bmm", argmax=channel_argmax,
    )


# --- orientation --------------------------------------------------------------------


def _orientation[T: np.bool_ | np.integer | np.floating](
    image: NDArray[T], affine: DoubleArray, axcodes: str | tuple[str, ...]
) -> tuple[NDArray[T], DoubleArray]:
    """Flip and permute the spatial axes of a ``(C, X, Y, Z)`` array to follow ``axcodes``.

    No interpolation: only axis flips and transposes. Returns a contiguous array and the
    affine of the reordered grid.
    """
    shape = tuple(int(value) for value in image.shape[1:])
    source = nib.io_orientation(np.array(affine, dtype=np.float64, copy=True))
    target = nib.orientations.axcodes2ornt(axcodes)
    ornt = nib.orientations.ornt_transform(source, target)
    xform = nib.orientations.inv_ornt_aff(ornt, shape)
    ornt[:, 0] += 1
    ornt = np.concatenate([np.array([[0, 1]]), ornt])
    axes = [axis for axis, flip in enumerate(ornt[:, 1]) if flip == -1]
    transpose = np.arange(len(shape) + 1)
    transpose[: len(ornt)] = np.argsort(ornt[:, 0])
    if axes:
        image = cast(NumpyFlip, np.flip)(image, axis=axes)
    if not np.all(transpose == np.arange(image.ndim)):
        image = np.transpose(image, transpose.tolist())
    return np.ascontiguousarray(image), np.asarray(affine, dtype=np.float64) @ xform


# --- bundle pipeline ----------------------------------------------------------------


def reader_affine(volume: Volume[np.float32]) -> DoubleArray:
    """The affine MONAI's nibabel reader continues with after its header correction.

    ``read_volume`` has converted meter and micron headers to millimeters, so the
    fields are the header's values in mm, as MONAI reads an mm header.
    """

    # NIfTI-1 stores its fields as float32 and NIfTI-2 as float64.
    header_float = np.float64 if volume.header["pixdim"].dtype == np.float64 else np.float32
    affine, _ = core_transforms.correct_nifti_header(
        volume.affine,
        volume.zooms,
        volume.sform,
        volume.sform_code,
        volume.qform,
        volume.qform_code,
        header_float=header_float,
    )
    return affine


def preprocess(data: FloatArray, affine: DoubleArray) -> tuple[FloatArray, Geometry]:
    """Bundle preprocessing of one 3D volume; returns ``1xXxYxZ`` float32 network input.

    Args:
        data: Float32 voxel values in Hounsfield units, in the reader's storage order
            ``(X, Y, Z)``.
        affine: The reader's 4x4 voxel-to-world affine (``reader_affine``).

    Returns:
        The volume reoriented to RAS, bilinearly resampled to 1 mm spacing and scaled to
        [0, 1], plus the ``Geometry`` needed by ``labels_from_probabilities``. An axis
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

    q = np.rint(values * np.float32(1.442695040888963407359924681001892137426645954152985934))
    q = q.astype(np.int32)
    qf = q.astype(np.float32)
    s = _fma32(qf, np.float32(-0.693145751953125), values)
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
    underflow = values < np.float32(-104)
    q = np.where(underflow, 0, q)  # Those lanes return zero; keep their scaling finite.
    half = q >> 1
    u = u * ((half + 127) << 23).astype(np.int32).view(np.float32)
    u = u * ((q - half + 127) << 23).astype(np.int32).view(np.float32)
    return np.where(underflow, np.float32(0), u).astype(np.float32)


def _source_softmax(block: FloatArray, scalar: bool) -> FloatArray:
    """Evaluate a block with Torch's SIMD exponential or its scalar tail."""
    shifted = block - block.max(axis=0)
    exponent = (np.exp(shifted.astype(np.float64)).astype(np.float32)
                if scalar else _sleef_expf(shifted))
    total = exponent[0].copy()
    for channel in exponent[1:]:
        total += channel
    return exponent / total


def softmax(logits: FloatArray, *, out: FloatArray | None = None) -> FloatArray:
    """Torch's float32 CPU softmax over the channel axis (axis 0 of ``(C, X, Y, Z)``).

    Torch exponentiates eight spatial positions at a time with SLEEF ``exp``; the
    remaining positions use the C library ``expf``. Both divide by the channel sum.
    """

    logits = np.asarray(logits, dtype=np.float32)
    flat = logits.reshape(logits.shape[0], -1)
    if out is None:
        output = np.empty_like(flat)
    else:
        # Each block reads its own voxels before writing them, so ``out`` may be
        # ``logits``; a contiguous buffer keeps the reshape a view of it.
        if out.shape != logits.shape or out.dtype != np.float32 or not out.flags.c_contiguous:
            raise ValueError("softmax out must be a C-contiguous float32 array like logits")
        output = out.reshape(flat.shape)
    vectorized = flat.shape[1] - flat.shape[1] % _VECTOR_LANES

    def softmax_block(start: int) -> None:
        """Compute source-ordered softmax for one block of output voxels."""
        stop = min(start + _BLOCK_VOXELS, flat.shape[1])
        for begin, end, scalar in (
            (start, min(stop, vectorized), False),
            (max(start, vectorized), stop, True),
        ):
            if begin >= end:
                continue
            output[:, begin:end] = _source_softmax(flat[:, begin:end], scalar)


    _each_block(range(0, flat.shape[1], _BLOCK_VOXELS), softmax_block)
    return output.reshape(logits.shape)


def labels_from_probabilities(probabilities: FloatArray, geometry: Geometry) -> FloatArray:
    """Invert spacing then orientation and take the argmax: ``(X, Y, Z)`` float32 labels.

    ``probabilities`` is ``(C, *geometry.network_shape)``; the result is on the reader
    grid. The argmax runs per resampling block, and orientation, a spatial
    flip/transpose, then moves one label channel, so the resampled probabilities are
    never stored on the reader grid.
    """

    labels, affine = spatial_resample(
        probabilities,
        geometry.network_affine,
        geometry.oriented_affine,
        geometry.oriented_shape,
        channel_argmax=True,
    )
    return _source_orientation(labels, affine, geometry)


def labels_from_logits(logits: FloatArray, geometry: Geometry) -> FloatArray:
    """Restore source-grid labels directly from network logits in depth slabs."""
    size = int(np.prod(logits.shape[1:]))
    vectorized = size - size % _VECTOR_LANES

    def exact(values: FloatArray, offsets: NDArray[np.int64]) -> FloatArray:
        probabilities = np.empty_like(values)
        scalar = offsets >= vectorized
        for use_scalar, selected in ((False, ~scalar), (True, scalar)):
            if selected.any():
                probabilities[:, selected] = _source_softmax(values[:, selected], use_scalar)
        return probabilities

    labels, affine = bundle_resample(
        logits, geometry.network_affine, geometry.oriented_affine, geometry.oriented_shape,
        arithmetic="small-bmm", argmax=True, softmax=exact,
    )
    return _source_orientation(labels, affine, geometry)


def _source_orientation(labels: FloatArray, affine: DoubleArray, geometry: Geometry) -> FloatArray:
    axcodes = nib.orientations.aff2axcodes(geometry.original_affine)
    return _orientation(labels, affine, axcodes)[0][0]

