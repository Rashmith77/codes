
"""Tests for matrix definiteness."""

import numpy as np
import pytest

from src.linear_algebra.matrix_properties.definiteness import (
    analyze_definiteness,
    is_positive_definite,
    is_positive_semidefinite,
)


def test_positive_definite():
    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    assert is_positive_definite(A)


def test_positive_semidefinite():
    A = np.array([
        [1.0, 1.0],
        [1.0, 1.0],
    ])

    assert is_positive_semidefinite(A)
    assert not is_positive_definite(A)


def test_negative_definite():
    A = -np.eye(3)

    result = analyze_definiteness(A)

    assert result["classification"] == "negative_definite"


def test_negative_semidefinite():
    A = np.diag([-2.0, -1.0, 0.0])

    result = analyze_definiteness(A)

    assert result["classification"] == "negative_semidefinite"


def test_indefinite_matrix():
    A = np.diag([2.0, -3.0])

    result = analyze_definiteness(A)

    assert result["classification"] == "indefinite"


def test_complex_hermitian_positive_definite():
    A = np.array([
        [3.0, 1.0 + 1.0j],
        [1.0 - 1.0j, 4.0],
    ])

    assert is_positive_definite(A)


def test_identity_matrix():
    assert is_positive_definite(np.eye(4))


def test_zero_matrix():
    A = np.zeros((3, 3))

    assert is_positive_semidefinite(A)
    assert not is_positive_definite(A)


def test_non_hermitian_matrix():
    A = np.array([
        [1.0, 2.0],
        [0.0, 1.0],
    ])

    with pytest.raises(ValueError):
        analyze_definiteness(A)


def test_custom_tolerance():
    A = np.diag([1.0, 1e-12])

    result = analyze_definiteness(A, tolerance=1e-10)

    assert result["classification"] == "positive_semidefinite"


def test_invalid_tolerance():
    with pytest.raises(ValueError):
        analyze_definiteness(np.eye(2), tolerance=-1)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_definiteness_is_stable_at_extreme_scales(scale):
    A = scale * np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])
    result = analyze_definiteness(A)
    assert result["classification"] == "positive_definite"
    assert result["is_positive_definite"]
    assert np.all(np.isfinite(result["eigenvalues"]))
