"""Tests for LU decomposition and LU-based linear system solving."""

import numpy as np
import pytest

from src.linear_algebra.linear_systems.lu_solver import (
    lu_decomposition,
    lu_solve,
    lu_solve_from_factors,
)


def test_lu_factorization_identity():
    A = np.array([
        [2, 1, 1],
        [4, -6, 0],
        [-2, 7, 2]
    ], dtype=float)

    factors = lu_decomposition(A)

    P = factors["P"]
    L = factors["L"]
    U = factors["U"]

    assert np.allclose(P @ A, L @ U)


def test_lu_permutation_matrix():
    A = np.array([
        [0, 1],
        [2, 3]
    ], dtype=float)

    factors = lu_decomposition(A)

    assert np.allclose(
        factors["P"],
        [[0, 1], [1, 0]]
    )

    assert np.allclose(
        factors["P"] @ A,
        factors["L"] @ factors["U"]
    )


def test_lu_solution():
    A = np.array([
        [2, 1],
        [1, -1]
    ], dtype=float)

    b = np.array([5, 1], dtype=float)

    result = lu_solve(A, b)

    assert np.allclose(result["solution"], [2, 1])
    assert result["residual_norm"] < 1e-12


def test_lu_complex_matrix():
    A = np.array([
        [1 + 1j, 2],
        [2, 3 - 1j]
    ])

    expected = np.array([1 + 2j, 2 - 1j])
    b = A @ expected

    factors = lu_decomposition(A)

    assert np.allclose(
        factors["P"] @ A,
        factors["L"] @ factors["U"]
    )

    result = lu_solve(A, b)

    assert np.allclose(result["solution"], expected)


def test_reuse_lu_factors():
    A = np.array([
        [3, 1],
        [1, 2]
    ], dtype=float)

    factors = lu_decomposition(A)

    b1 = np.array([7, 5], dtype=float)
    b2 = np.array([4, 3], dtype=float)

    x1 = lu_solve_from_factors(
        factors["P"], factors["L"], factors["U"], b1
    )

    x2 = lu_solve_from_factors(
        factors["P"], factors["L"], factors["U"], b2
    )

    assert np.allclose(A @ x1, b1)
    assert np.allclose(A @ x2, b2)


def test_singular_matrix():
    A = np.array([
        [1, 2],
        [2, 4]
    ], dtype=float)

    with pytest.raises(np.linalg.LinAlgError):
        lu_decomposition(A)


def test_invalid_rhs_shape():
    A = np.eye(2)

    with pytest.raises(ValueError):
        lu_solve(A, np.array([[1], [2]]))


def test_incompatible_rhs_dimension():
    A = np.eye(2)

    with pytest.raises(ValueError):
        lu_solve(A, np.array([1, 2, 3]))


def test_nan_rhs():
    A = np.eye(2)

    with pytest.raises(ValueError):
        lu_solve(A, np.array([1, np.nan]))


def test_invalid_tolerance():
    A = np.eye(2)

    with pytest.raises(ValueError):
        lu_decomposition(A, tolerance=-1)


def test_residual_uses_original_system():
    A = np.array([
        [2, 1],
        [1, -1]
    ], dtype=float)

    b = np.array([5, 1], dtype=float)

    result = lu_solve(A, b)

    assert np.allclose(
        result["residual"],
        A @ result["solution"] - b
    )


def test_rejects_invalid_permutation_matrix():
    """P must contain exactly one 1 in every row and column."""

    P = np.array([[1.0, 1.0], [0.0, 1.0]])
    L = np.eye(2)
    U = np.eye(2)
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="permutation|column|row"):
        lu_solve_from_factors(P, L, U, b)


def test_rejects_non_binary_permutation_matrix():
    P = np.array([[0.5, 0.5], [0.0, 1.0]])
    L = np.eye(2)
    U = np.eye(2)
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="zeros and ones"):
        lu_solve_from_factors(P, L, U, b)


def test_rejects_upper_triangular_violation_in_L():
    P = np.eye(2)
    L = np.array([[1.0, 0.5], [0.0, 1.0]])
    U = np.eye(2)
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="lower triangular"):
        lu_solve_from_factors(P, L, U, b)


def test_rejects_non_unit_diagonal_in_L():
    P = np.eye(2)
    L = np.array([[2.0, 0.0], [1.0, 1.0]])
    U = np.eye(2)
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="unit diagonal"):
        lu_solve_from_factors(P, L, U, b)


def test_rejects_lower_triangular_violation_in_U():
    P = np.eye(2)
    L = np.eye(2)
    U = np.array([[2.0, 1.0], [0.5, 3.0]])
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="upper triangular"):
        lu_solve_from_factors(P, L, U, b)


def test_rejects_zero_diagonal_in_U():
    P = np.eye(2)
    L = np.eye(2)
    U = np.array([[2.0, 1.0], [0.0, 0.0]])
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="nonzero diagonal"):
        lu_solve_from_factors(P, L, U, b)


def test_accepts_valid_complex_lu_factors():
    """Complex-valued factors should remain supported."""

    A = np.array(
        [[2 + 1j, 1], [1j, 3 - 1j]],
        dtype=complex,
    )
    expected = np.array([1 + 2j, 2 - 1j])

    b = A @ expected

    factors = lu_decomposition(A)

    solution = lu_solve_from_factors(
        factors["P"],
        factors["L"],
        factors["U"],
        b,
    )

    # The solver internally applies P to the original RHS b,
    # consistent with the factorization convention P A = L U.
    np.testing.assert_allclose(solution, expected)

@pytest.mark.parametrize("scale", [1e-100, 1.0, 1e100])
def test_scaling_invariance(scale):
    """Uniformly scaling A and b must preserve the solution."""

    A = np.array([[4.0, 2.0], [1.0, 3.0]])
    expected = np.array([2.0, -1.0])
    b = A @ expected

    result = lu_solve(scale * A, scale * b)

    np.testing.assert_allclose(
        result["solution"],
        expected,
        rtol=1e-12,
        atol=1e-12,
    )
