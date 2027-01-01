"""Cross-validation of Cholesky against independent linear solvers."""

import numpy as np
import pytest

from src.linear_algebra.linear_systems import (
    cholesky_solve,
    cholesky_solve_multiple,
    lu_solve,
)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("n", [3, 5, 10, 20])
def test_cholesky_agrees_with_numpy_and_lu(seed, n):
    """Real SPD systems should produce matching numerical solutions."""

    rng = np.random.default_rng(seed)

    M = rng.normal(size=(n, n))

    # Construct a symmetric positive-definite matrix.
    A = M.T @ M + 0.5 * np.eye(n)

    b = rng.normal(size=n)

    reference = np.linalg.solve(A, b)
    cholesky = cholesky_solve(A, b)
    lu = lu_solve(A, b)

    assert np.allclose(
        cholesky["solution"], reference,
        rtol=1e-10, atol=1e-12,
    )

    assert np.allclose(
        cholesky["solution"], lu["solution"],
        rtol=1e-10, atol=1e-12,
    )

    assert cholesky["backward_error"] < 1e-10


@pytest.mark.parametrize("seed", range(5))
def test_complex_cholesky_agrees_with_numpy_and_lu(seed):
    """Complex Hermitian positive-definite systems should agree."""

    rng = np.random.default_rng(seed)

    M = (
        rng.normal(size=(6, 6))
        + 1j * rng.normal(size=(6, 6))
    )

    A = M.conj().T @ M + 0.5 * np.eye(6)

    b = (
        rng.normal(size=6)
        + 1j * rng.normal(size=6)
    )

    reference = np.linalg.solve(A, b)
    cholesky = cholesky_solve(A, b)
    lu = lu_solve(A, b)

    assert np.allclose(
        cholesky["solution"], reference,
        rtol=1e-10, atol=1e-12,
    )

    assert np.allclose(
        cholesky["solution"], lu["solution"],
        rtol=1e-10, atol=1e-12,
    )


def test_cholesky_multiple_rhs_matches_numpy():
    """One factorization should correctly solve multiple RHS columns."""

    rng = np.random.default_rng(42)

    M = rng.normal(size=(12, 12))
    A = M.T @ M + np.eye(12)
    B = rng.normal(size=(12, 4))

    result = cholesky_solve_multiple(A, B)
    reference = np.linalg.solve(A, B)

    assert np.allclose(
        result["solution"], reference,
        rtol=1e-10, atol=1e-12,
    )

    assert len(result["rhs_diagnostics"]) == B.shape[1]


def test_cholesky_ill_conditioned_spd_system():
    """Cholesky should solve a moderately ill-conditioned SPD system."""

    eigenvalues = np.array([1.0, 1e-2, 1e-4, 1e-6, 1e-8])

    A = np.diag(eigenvalues)
    x_expected = np.ones(5)
    b = A @ x_expected

    result = cholesky_solve(A, b)
    reference = np.linalg.solve(A, b)

    assert np.allclose(
        result["solution"], reference,
        rtol=1e-10, atol=1e-12,
    )

    assert result["backward_error"] < 1e-10
