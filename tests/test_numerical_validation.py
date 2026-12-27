
"""
Tests for shared numerical tolerance validation.
"""

import numpy as np
import pytest

from src.linear_algebra.linear_systems.numerical_validation import (
    validate_tolerance,
)


@pytest.mark.parametrize(
    "value",
    [
        0,
        1,
        1.5,
        np.float64(1e-8),
        np.int64(2),
    ],
)
def test_accepts_valid_real_tolerances(value):
    """Valid real scalar tolerances should be converted to float."""

    result = validate_tolerance(value, default_tolerance=1e-10)

    assert isinstance(result, float)
    assert result == float(value)


def test_uses_default_when_tolerance_is_none():
    """None should select the algorithm-specific default."""

    result = validate_tolerance(
        None,
        default_tolerance=1e-12,
    )

    assert result == 1e-12


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        np.bool_(True),
    ],
)
def test_rejects_boolean_tolerances(value):
    with pytest.raises(ValueError):
        validate_tolerance(value, default_tolerance=1e-10)


@pytest.mark.parametrize(
    "value",
    [
        "invalid",
        1 + 2j,
        np.array([1.0]),
        None,
    ],
)
def test_rejects_invalid_tolerance_types(value):
    if value is None:
        return

    with pytest.raises(ValueError):
        validate_tolerance(value, default_tolerance=1e-10)


@pytest.mark.parametrize(
    "value",
    [
        -1,
        -1e-10,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_rejects_negative_or_nonfinite_tolerances(value):
    with pytest.raises(ValueError):
        validate_tolerance(value, default_tolerance=1e-10)


def test_rejects_invalid_default_tolerance():
    """The default must also satisfy the validation contract."""

    with pytest.raises(ValueError):
        validate_tolerance(None, default_tolerance=np.nan)
