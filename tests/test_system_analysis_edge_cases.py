"""Numerical edge-case tests for the SVD linear-system classifier."""

import numpy as np
import pytest

from src.linear_algebra.linear_systems.system_analysis import (
    classify_linear_system,
)


def test_nearly_singular_matrix_respects_custom_rank_tolerance():
    """A custom threshold should control the numerical rank."""

    A = np.diag([1.0, 1e-10])
    b = np.array([1.0, 1e-10])

    result = classify_linear_system(
        A,
        b,
        tolerance=1e-8,
    )

    assert result["rank_A"] == 1
    assert result["nullity"] == 1


def test_nearly_singular_matrix_retains_small_singular_value():
    """A sufficiently small threshold should retain both directions."""

    A = np.diag([1.0, 1e-10])
    b = np.array([1.0, 1e-10])

    result = classify_linear_system(
        A,
        b,
        tolerance=1e-12,
    )

    assert result["rank_A"] == 2
    assert result["classification"] == "unique_solution"


def test_zero_matrix_has_complete_identity_null_space():
    """The null space of a zero matrix is the entire domain."""

    A = np.zeros((2, 3))
    b = np.zeros(2)

    result = classify_linear_system(A, b)

    basis = result["null_space_basis"]

    assert basis.shape == (3, 3)
    assert np.allclose(A @ basis, 0)
    assert np.allclose(basis.conj().T @ basis, np.eye(3))


def test_underdetermined_solution_is_minimum_norm():
    """The returned particular solution should have minimum Euclidean norm."""

    A = np.array([[1.0, 1.0, 1.0]])
    b = np.array([3.0])

    result = classify_linear_system(A, b)

    expected = np.array([1.0, 1.0, 1.0])

    assert np.allclose(result["particular_solution"], expected)
    assert np.allclose(A @ expected, b)


def test_custom_consistency_tolerance_controls_classification():
    """A looser consistency threshold can accept a small residual."""

    A = np.array([[1.0], [1.0]])
    b = np.array([1.0, 1.0 + 1e-6])

    strict = classify_linear_system(
        A,
        b,
        consistency_tolerance=1e-8,
    )

    loose = classify_linear_system(
        A,
        b,
        consistency_tolerance=1e-5,
    )

    assert strict["classification"] == "no_solution"
    assert loose["classification"] == "unique_solution"


def test_complex_minimum_norm_solution():
    """Complex underdetermined systems should preserve conjugate geometry."""

    A = np.array([[1 + 1j, 2 - 1j, 3]], dtype=complex)
    expected = np.array([1 + 2j, -1j, 2 + 1j])
    b = A @ expected

    result = classify_linear_system(A, b)

    x = result["particular_solution"]

    assert result["classification"] == "infinite_solutions"
    assert np.allclose(A @ x, b)
    assert np.allclose(
        result["null_space_basis"].conj().T @ x,
        0,
        atol=1e-10,
    )


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_rhs_scaling_preserves_unique_solution(scale):
    """Scaling the RHS alone should not change a full-rank classification."""

    A = np.array([[2.0, 1.0], [1.0, -1.0]])
    expected = np.array([2.0, 1.0])
    b = scale * (A @ expected)

    result = classify_linear_system(A, b)

    assert result["classification"] == "unique_solution"
    assert np.allclose(result["solution"] / scale, expected)


def test_inconsistent_system_least_squares_residual_is_nonzero():
    """The residual must describe the original inconsistent equations."""

    A = np.array([[1.0], [1.0]])
    b = np.array([1.0, 3.0])

    result = classify_linear_system(A, b)

    assert result["classification"] == "no_solution"
    assert np.allclose(result["least_squares_solution"], [2.0])
    assert np.allclose(result["residual"], [1.0, -1.0])
    assert np.isclose(result["residual_norm"], np.sqrt(2.0))
