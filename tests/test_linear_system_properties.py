"""Mathematical property tests for linear-system algorithms."""

import numpy as np
import pytest

from src.linear_algebra.linear_systems.lu_solver import lu_decomposition
from src.linear_algebra.linear_systems.system_analysis import (
    classify_linear_system,
)
from src.linear_algebra.linear_systems.residual_analysis import (
    analyze_linear_system_residual,
)


@pytest.mark.parametrize("seed", range(10))
def test_lu_factorization_identity(seed):
    """Verify the permutation-aware LU identity P @ A = L @ U."""

    rng = np.random.default_rng(seed)

    A = rng.normal(size=(5, 5))
    A += 5.0 * np.eye(5)

    result = lu_decomposition(A)

    P = result["P"]
    L = result["L"]
    U = result["U"]

    assert np.allclose(P @ A, L @ U, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_svd_null_space_basis_property(seed):
    """Every returned null-space vector must satisfy A @ v = 0."""

    rng = np.random.default_rng(seed)

    # Construct a matrix with dependent columns.
    A = rng.normal(size=(4, 3))
    A[:, 2] = A[:, 0] + 2.0 * A[:, 1]

    b = A @ np.array([1.0, 2.0, 3.0])

    result = classify_linear_system(A, b)

    assert result["classification"] == "infinite_solutions"

    N = result["null_space_basis"]

    assert N.shape[1] == result["nullity"]
    assert np.allclose(A @ N, 0.0, atol=1e-10)


@pytest.mark.parametrize("seed", range(10))
def test_null_space_basis_is_orthonormal(seed):
    """The SVD null-space basis should be orthonormal."""

    rng = np.random.default_rng(seed)

    A = rng.normal(size=(3, 5))
    b = A @ np.ones(5)

    result = classify_linear_system(A, b)
    N = result["null_space_basis"]

    assert np.allclose(
        N.conj().T @ N,
        np.eye(N.shape[1]),
        atol=1e-10,
    )


@pytest.mark.parametrize("seed", range(10))
def test_backward_error_is_nonnegative_and_finite(seed):
    """Valid moderate-scale systems should have finite backward error."""

    rng = np.random.default_rng(seed)

    A = rng.normal(size=(4, 4))
    A += 4.0 * np.eye(4)

    x = rng.normal(size=4)
    b = A @ x + 1e-8 * rng.normal(size=4)

    result = analyze_linear_system_residual(A, x, b)

    assert result["backward_error"] >= 0.0
    assert np.isfinite(result["backward_error"])


def test_complex_lu_factorization_identity():
    """LU decomposition must preserve the factorization for complex data."""

    A = np.array([
        [1 + 2j, 3 - 1j],
        [4 + 0j, 2 + 3j],
    ])

    result = lu_decomposition(A)

    assert np.allclose(
        result["P"] @ A,
        result["L"] @ result["U"],
    )
