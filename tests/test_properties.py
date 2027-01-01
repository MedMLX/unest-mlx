"""Property-based tests covering vectorized softmax edge-regime numerics."""

from __future__ import annotations

import warnings

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from tests.numerical import full_probabilities
from unest_mlx._typing import FloatArray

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
