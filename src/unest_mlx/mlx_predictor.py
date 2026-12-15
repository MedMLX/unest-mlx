"""Pure MLX/NumPy sliding-window prediction for the renal UNesT bundle."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from medmlx_core import runtime as core_runtime
from medmlx_core.typing import HostArray, MlxRuntime

from unest_mlx._typing import (
    FloatArray,
    NativeNetwork,
)

if TYPE_CHECKING:
    from mlx.core import array

import numpy as np
from medmlx_core.errors import InvalidInputError

_CACHE_LIMIT_ENV = "MEDMLX_MLX_CACHE_LIMIT_MB"
_GIB = 1 << 30
_MIB = 1 << 20
_applied_cache_key: tuple[int, str | None] | None = None


@runtime_checkable
class _CacheLimitRuntime(Protocol):
    def apply_default_cache_limit(self, mx: MlxRuntime | None = None) -> int | None: ...


def apply_cache_limit(mx: MlxRuntime) -> int | None:
    """Apply medmlx-core's default MLX cache limit, with a bounded fallback on core <0.3.8."""
    global _applied_cache_key
    raw = os.environ.get(_CACHE_LIMIT_ENV)
    key = (id(mx), raw)
    if key == _applied_cache_key:
        return None
    if isinstance(core_runtime, _CacheLimitRuntime):
        limit = core_runtime.apply_default_cache_limit(mx)
        _applied_cache_key = key
        return limit
    if raw is not None and raw.strip():
        text = raw.strip().casefold()
        if text in {"off", "unlimited", "none"}:
            _applied_cache_key = key
            return None
        if not (text.isascii() and text.isdigit()):
            raise InvalidInputError(
                f"{_CACHE_LIMIT_ENV} must be a non-negative integer (MiB) or "
                f"'unlimited'; got {raw!r}"
            )
        target = int(text) * _MIB
    else:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, OSError, ValueError):
            total = 0
        if total <= 0:
            target = _GIB
        elif total <= 24 * _GIB:
            target = 512 * _MIB
        elif total <= 48 * _GIB:
            target = _GIB
        else:
            target = 2 * _GIB
    mx.set_cache_limit(target)
    _applied_cache_key = key
    return target


class NonFiniteLogitsError(RuntimeError):
    """Raised when a sliding-window network call produces non-finite logits."""


class UNesTPredictor:
    """Predict preprocessed NCDHW volumes with an already loaded MLX network.

    The bundle uses 96-cubed windows, batches of four, 0.5 overlap, and all
    other MONAI defaults: uniform (constant) blending and zero padding. Checkpoint
    loading belongs to the caller. Logits are returned as float32 NumPy arrays on the
    preprocessed input grid.

    Args:
        network: Callable mapping a float32 MLX ``(N, 1, 96, 96, 96)`` window batch to
            ``(N, C, 96, 96, 96)`` logits, normally a ``UNesT``.
        mx: MLX runtime from ``medmlx_core.runtime.import_mlx()``.
        sw_batch_size: Windows per network call. The bundle uses 4; the value does not
            change the window layout.

    Raises:
        InvalidInputError: ``sw_batch_size`` is not a positive integer.
    """

    network_label = "UNesT"

    def __init__(
        self, network: NativeNetwork, *, mx: MlxRuntime, sw_batch_size: int = 4
    ) -> None:
        """Validate sliding-window controls and initialize the native predictor."""
        if (
            isinstance(sw_batch_size, bool)
            or not isinstance(cast(object, sw_batch_size), int)
            or (sw_batch_size < 1)
        ):
            raise InvalidInputError("sw_batch_size must be a positive integer")
        self.network = network
        self.mx = mx
        apply_cache_limit(mx)
        self.sw_batch_size = sw_batch_size

    def forward(self, values: HostArray | array) -> FloatArray:
        """Return source-bundle sliding-window logits on the preprocessed grid.

        Require finite float32 input shaped ``(B, 1, D, H, W)``: a preprocessed CT
        expected to be scaled to [0, 1] on the 1 mm RAS grid. Range and geometry
        are caller responsibilities and are not checked here. Windows are 96x96x96 with 0.5 overlap;
        volumes smaller than a window are zero padded. Return channel-first float32
        NumPy logits ``(B, C, D, H, W)`` (not softmaxed), leaving source-grid
        restoration and label conversion to the caller.

        Raises:
            InvalidInputError: The input is not 5D with one channel, or is not finite
                float32.
            RuntimeError: The network produced non-finite logits.
        """
        host = np.asarray(values)
        if host.ndim != 5 or host.shape[1] != 1:
            raise InvalidInputError("UNesT input must have shape Bx1xDxHxW")
        if host.dtype != np.float32 or not np.isfinite(host).all():
            raise InvalidInputError(f"{self.network_label} input must be finite float32")
        from medmlx_core.sliding_window import sliding_window_inference

        from unest_mlx.mlx_model import UNesT

        # Only the frozen inference graph is known to be independent of call
        # history. Coordinates index the host image exactly when no pad is needed.
        # Keep at most one bundle batch of logits (54 MiB) for this call.
        reuse = (
            type(self.network) is UNesT
            and self.sw_batch_size <= 4
            and min(host.shape[2:]) >= 96
        )
        background: array | None = None
        finite_flags: list[array] = []

        def _record_finite(output: array) -> array:
            flag = self.mx.all(self.mx.isfinite(output))
            self.mx.async_eval(flag)
            finite_flags.append(flag)
            if len(finite_flags) >= 2 and not bool(finite_flags.pop(0).item()):
                raise NonFiniteLogitsError(f"{self.network_label} produced non-finite logits")
            return output

        def predict(batch: array, coordinates: list[list[slice]]) -> array:
            nonlocal background
            if len(coordinates) != self.sw_batch_size:
                return _record_finite(self.network(batch))
            for coordinate in coordinates:
                # Reject most CT windows cheaply, then check every bit (+0 only).
                bits = host[tuple(coordinate)].view(np.uint32)
                if bits[..., ::32, ::32, ::32].any() or bits.any():
                    return _record_finite(self.network(batch))
            if background is None:
                background = _record_finite(self.network(batch))
            return background

        def predict_plain(batch: array) -> array:
            return _record_finite(self.network(batch))

        output = sliding_window_inference(
            cast(FloatArray, host),
            roi_size=(96, 96, 96),
            sw_batch_size=self.sw_batch_size,
            predictor=predict if reuse else predict_plain,
            with_coord=reuse,
            overlap=0.5,
            accumulation="mlx",
            overlap_prediction=True,
            check_finite=False,
        )
        if finite_flags and not all(bool(flag.item()) for flag in finite_flags):
            raise NonFiniteLogitsError(f"{self.network_label} produced non-finite logits")
        return output

    def __call__(self, values: HostArray | array) -> FloatArray:
        """Alias for ``forward``."""
        return self.forward(values)
