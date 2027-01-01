import numpy as np
import pytest

from src.linear_algebra.linear_systems import (
    cholesky_solve,
    cholesky_solve_multiple,
    cholesky_solve_from_factor,
)
from src.linear_algebra.decompositions.cholesky_decomposition import (
    cholesky_decomposition,
)


def test_cholesky_solve_real_system():
    A = np.array([[4.0, 2.0], [2.0, 3.0]])
    b = np.array([6.0, 5.0])

    result = cholesky_solve(A, b)

    assert np.allclose(A @ result["solution"], b)
    assert result["residual_norm"] < 1e-10


def test_cholesky_solve_complex_system():
    A = np.array([
        [4.0, 1.0 + 1.0j],
        [1.0 - 1.0j, 5.0],
    ])
    b = np.array([1.0 + 2.0j, 3.0 - 1.0j])

    result = cholesky_solve(A, b)

    assert np.allclose(A @ result["solution"], b)
    assert result["residual_norm"] < 1e-10


def test_cholesky_solve_multiple_rhs():
    A = np.array([[4.0, 2.0], [2.0, 3.0]])
    B = np.array([[6.0, 2.0], [5.0, 4.0]])

    result = cholesky_solve_multiple(A, B)

    assert np.allclose(A @ result["solution"], B)
    assert len(result["rhs_diagnostics"]) == 2


def test_cholesky_solve_from_existing_factor():
    A = np.array([[4.0, 2.0], [2.0, 3.0]])
    b = np.array([6.0, 5.0])

    L = cholesky_decomposition(A)["L"]
    x = cholesky_solve_from_factor(L, b)

    assert np.allclose(A @ x, b)


def test_cholesky_rejects_non_positive_definite_matrix():
    A = np.array([[1.0, 2.0], [2.0, 1.0]])
    b = np.array([1.0, 1.0])

    with pytest.raises(ValueError):
        cholesky_solve(A, b)


def test_cholesky_rejects_invalid_rhs_dimensions():
    A = np.eye(2)
    b = np.ones((2, 2, 2))

    with pytest.raises(ValueError):
        cholesky_solve(A, b)


def test_cholesky_rejects_non_finite_rhs():
    A = np.eye(2)
    b = np.array([1.0, np.inf])

    with pytest.raises(ValueError):
        cholesky_solve(A, b)


@pytest.mark.parametrize("scale", [1e-200, 1e-100, 1.0, 1e100, 1e200])
def test_cholesky_solver_extreme_scaling(scale):
    """The solver should remain accurate across extreme matrix scales."""

    A = scale * np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    b = scale * np.array([5.0, 4.0])

    result = cholesky_solve(A, b)

    assert np.allclose(
        result["solution"],
        np.array([1.0, 1.0]),
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "factor",
    [
        np.array([[2.0, 0.5], [1.0, 2.0]]),
        np.array([[2.0, 0.0], [1.0, 0.0]]),
        np.array([[2.0, 0.0], [1.0, -2.0]]),
        np.array([[2.0 + 1j, 0.0], [1.0, 2.0]]),
        np.array([[2.0, 0.0], [1.0, np.inf]]),
    ],
)
def test_cholesky_solver_rejects_invalid_factors(factor):
    """Malformed reusable Cholesky factors must be rejected."""

    with pytest.raises(ValueError):
        cholesky_solve_from_factor(factor, np.array([1.0, 2.0]))


@pytest.mark.parametrize("epsilon", [1e-6, 1e-10, 1e-12, 1e-14, 1e-16])
def test_cholesky_solver_near_singular_spd_system(epsilon):
    """Test solution accuracy for increasingly ill-conditioned SPD systems."""

    A = np.diag([1.0, epsilon])
    expected = np.ones(2)
    b = A @ expected

    result = cholesky_solve(A, b)

    assert np.allclose(
        result["solution"],
        expected,
        rtol=1e-10,
        atol=1e-12,
    )

    assert result["backward_error"] < 1e-10
