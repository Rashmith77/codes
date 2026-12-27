
"""Tests for matrix powers, exponential, and logarithm."""

import numpy as np
import pytest

from src.linear_algebra.matrix_functions.matrix_functions import (
    matrix_power,
    matrix_exponential,
    matrix_logarithm,
)


def test_matrix_power_two():
    """A^2 must use matrix multiplication."""

    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
    ])

    assert np.allclose(
        matrix_power(A, 2),
        A @ A,
    )


def test_matrix_power_zero():
    """A^0 must equal the identity matrix."""

    A = np.array([
        [2.0, 1.0],
        [1.0, 3.0],
    ])

    assert np.allclose(
        matrix_power(A, 0),
        np.eye(2),
    )


def test_matrix_power_negative():
    """A^-1 must equal the ordinary matrix inverse."""

    A = np.array([
        [2.0, 1.0],
        [1.0, 2.0],
    ])

    assert np.allclose(
        matrix_power(A, -1),
        np.linalg.inv(A),
    )


def test_negative_power_singular_matrix():
    """A singular matrix cannot have a negative integer power."""

    A = np.array([
        [1.0, 2.0],
        [2.0, 4.0],
    ])

    with pytest.raises(ValueError):
        matrix_power(A, -1)


def test_invalid_exponent():
    """Non-integer exponents are rejected by this API."""

    with pytest.raises(ValueError):
        matrix_power(np.eye(2), 1.5)


def test_boolean_exponent():
    with pytest.raises(ValueError):
        matrix_power(np.eye(2), True)


def test_matrix_exponential_zero():
    """exp(0) must equal the identity matrix."""

    A = np.zeros((3, 3))

    assert np.allclose(
        matrix_exponential(A),
        np.eye(3),
    )


def test_diagonal_matrix_exponential():
    """For diagonal matrices, exponentiation acts on eigenvalues."""

    A = np.diag([1.0, 2.0, 3.0])

    expected = np.diag(np.exp([1.0, 2.0, 3.0]))

    assert np.allclose(
        matrix_exponential(A),
        expected,
    )


def test_rotation_generator_exponential():
    """The exponential of a real skew-symmetric generator is a rotation."""

    theta = 0.7

    A = theta * np.array([
        [0.0, -1.0],
        [1.0, 0.0],
    ])

    expected = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ])

    assert np.allclose(
        matrix_exponential(A),
        expected,
    )


def test_matrix_logarithm_identity():
    """The principal logarithm of identity is zero."""

    A = np.eye(3)

    assert np.allclose(
        matrix_logarithm(A),
        np.zeros((3, 3)),
        atol=1e-12,
    )


def test_logarithm_of_positive_diagonal_matrix():
    """The logarithm of a positive diagonal matrix is diagonal."""

    A = np.diag([1.0, np.e, np.e**2])

    expected = np.diag([0.0, 1.0, 2.0])

    assert np.allclose(
        matrix_logarithm(A),
        expected,
        atol=1e-12,
    )


def test_exponential_logarithm_round_trip():
    """exp(log(A)) must recover A for this positive-definite example."""

    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    recovered = matrix_exponential(
        matrix_logarithm(A)
    )

    assert np.allclose(recovered, A, atol=1e-11)


def test_singular_matrix_logarithm():
    """A singular matrix has no finite matrix logarithm."""

    A = np.array([
        [1.0, 2.0],
        [2.0, 4.0],
    ])

    with pytest.raises(ValueError):
        matrix_logarithm(A)


def test_complex_matrix_exponential():
    """Matrix exponential must support complex matrices."""

    A = np.array([
        [1.0j, 0.0],
        [0.0, -1.0j],
    ])

    expected = np.diag([
        np.exp(1.0j),
        np.exp(-1.0j),
    ])

    assert np.allclose(
        matrix_exponential(A),
        expected,
    )


def test_logarithm_rejects_negative_real_eigenvalues():
    """The principal logarithm is undefined on the negative real axis."""

    A = np.diag([-1.0, -2.0])

    with pytest.raises(ValueError, match="negative real axis"):
        matrix_logarithm(A)


def test_logarithm_rejects_negative_identity():
    """Negative identity lies on the principal branch cut."""

    A = -np.eye(3)

    with pytest.raises(ValueError, match="negative real axis"):
        matrix_logarithm(A)


def test_logarithm_accepts_complex_eigenvalues_off_branch_cut():
    """Complex eigenvalues away from the branch cut are admissible."""

    A = np.diag([
        -1.0 + 1.0j,
        -2.0 - 0.5j,
    ])

    result = matrix_logarithm(A)

    assert np.all(np.isfinite(result))

    assert np.allclose(
        matrix_exponential(result),
        A,
        atol=1e-10,
    )


def test_logarithm_accepts_small_positive_eigenvalues():
    """Domain checking must scale with the matrix spectrum."""

    A = np.diag([1e-100, 2e-100])

    result = matrix_logarithm(A)

    expected = np.diag([
        np.log(1e-100),
        np.log(2e-100),
    ])

    assert np.allclose(result, expected, atol=1e-10)


def test_logarithm_rejects_singular_zero_matrix():
    """The zero matrix cannot have a finite matrix logarithm."""

    with pytest.raises(ValueError, match="nonsingular"):
        matrix_logarithm(np.zeros((2, 2)))


def test_small_positive_matrix_logarithm_emits_no_warning():
    """Scale normalization should avoid the small-scale SciPy warning."""

    import warnings

    A = np.diag([1e-100, 2e-100])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = matrix_logarithm(A)

    assert np.all(np.isfinite(result))


def test_small_positive_matrix_logarithm_round_trip():
    """Exponentiating the logarithm must recover the original matrix."""

    A = np.diag([1e-100, 2e-100])

    recovered = matrix_exponential(matrix_logarithm(A))

    assert np.allclose(
        recovered / 1e-100,
        A / 1e-100,
        rtol=1e-10,
        atol=1e-12,
    )


def test_matrix_logarithm_scale_identity():
    """Positive scalar normalization must preserve the logarithm identity."""

    A = np.array([
        [2.0, 0.5],
        [0.5, 3.0],
    ])

    scale = 1e-100

    scaled_result = matrix_logarithm(scale * A)
    expected = (
        matrix_logarithm(A)
        + np.log(scale) * np.eye(2)
    )

    assert np.allclose(
        scaled_result,
        expected,
        rtol=1e-10,
        atol=1e-10,
    )
