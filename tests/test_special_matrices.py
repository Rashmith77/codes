
"""Tests for Hermitian, skew-Hermitian, and normal matrices."""

import numpy as np
import pytest

from src.linear_algebra.matrix_properties.special_matrices import (
    hermitian_error,
    skew_hermitian_error,
    normality_error,
    is_hermitian,
    is_skew_hermitian,
    is_normal,
)


def test_hermitian_matrix():
    """A real symmetric matrix is Hermitian."""

    A = np.array([
        [2.0, 1.0],
        [1.0, 3.0],
    ])

    assert is_hermitian(A)


def test_complex_hermitian_matrix():
    A = np.array([
        [2.0, 1.0 + 2.0j],
        [1.0 - 2.0j, 4.0],
    ])

    assert is_hermitian(A)


def test_non_hermitian_matrix():
    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
    ])

    assert not is_hermitian(A)


def test_skew_hermitian_matrix():
    A = np.array([
        [0.0, 2.0],
        [-2.0, 0.0],
    ])

    assert is_skew_hermitian(A)


def test_complex_skew_hermitian_matrix():
    A = np.array([
        [2.0j, 1.0 + 2.0j],
        [-1.0 + 2.0j, -3.0j],
    ])

    assert is_skew_hermitian(A)


def test_normal_hermitian_matrix():
    A = np.array([
        [2.0, 1.0j],
        [-1.0j, 3.0],
    ])

    assert is_normal(A)


def test_normal_skew_hermitian_matrix():
    A = np.array([
        [1.0j, 2.0],
        [-2.0, 3.0j],
    ])

    assert is_normal(A)


def test_normal_unitary_matrix():
    U = np.diag([
        1.0,
        1.0j,
        -1.0,
    ])

    assert is_normal(U)


def test_non_normal_matrix():
    A = np.array([
        [1.0, 1.0],
        [0.0, 2.0],
    ])

    assert not is_normal(A)


def test_error_functions():
    A = np.eye(3)

    assert hermitian_error(A) < 1e-14
    assert skew_hermitian_error(A) > 0
    assert normality_error(A) < 1e-14


def test_zero_matrix():
    A = np.zeros((2, 2))

    assert is_hermitian(A)
    assert is_skew_hermitian(A)
    assert is_normal(A)


def test_invalid_tolerance():
    with pytest.raises(ValueError):
        is_hermitian(np.eye(2), tolerance=-1)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_normality_error_large_scaled_identity_is_zero(scale):
    A = scale * np.eye(3)
    assert normality_error(A) == 0.0
    assert is_normal(A)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_hermitian_checks_are_stable_at_extreme_scales(scale):
    A = scale * np.array([
        [2.0, 1.0 + 2.0j],
        [1.0 - 2.0j, 4.0],
    ])
    assert is_hermitian(A)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_skew_hermitian_checks_are_stable_at_extreme_scales(scale):
    A = scale * np.array([
        [2.0j, 1.0 + 2.0j],
        [-1.0 + 2.0j, -3.0j],
    ])
    assert is_skew_hermitian(A)


def test_normality_error_nonzero_unrepresentable_result_is_infinite():
    A = 1e200 * np.array([
        [1.0, 1.0],
        [0.0, 2.0],
    ])
    assert np.isinf(normality_error(A))
    assert not is_normal(A)
