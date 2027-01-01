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
