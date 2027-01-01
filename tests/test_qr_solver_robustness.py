import numpy as np
import pytest

from src.linear_algebra.linear_systems.qr_solver import (
    qr_solve,
    qr_least_squares,
    qr_solve_multiple,
)
from src.linear_algebra.linear_systems.lu_solver import lu_solve


@pytest.mark.parametrize("scale", [1e-150, 1e-100, 1.0, 1e100, 1e150])
def test_qr_least_squares_is_invariant_to_common_scaling(scale):
    """Scaling A and b together should preserve the computed solution."""

    A = np.array([
        [2.0, 1.0],
        [1.0, 3.0],
        [4.0, 2.0],
        [3.0, 5.0],
    ])

    expected = np.array([2.0, -1.0])
    b = A @ expected

    result = qr_least_squares(scale * A, scale * b)

    assert np.allclose(
        result["solution"], expected,
        rtol=1e-10, atol=1e-10,
    )

    assert np.isfinite(result["backward_error"])


@pytest.mark.parametrize("seed", range(5))
def test_qr_square_solver_agrees_with_lu(seed):
    """Independent QR and LU solvers should agree on well-conditioned systems."""

    rng = np.random.default_rng(seed)

    A = rng.normal(size=(8, 8))
    A += 8.0 * np.eye(8)
    b = rng.normal(size=8)

    qr_result = qr_solve(A, b)
    lu_result = lu_solve(A, b)

    assert np.allclose(
        qr_result["solution"], lu_result["solution"],
        rtol=1e-10, atol=1e-12,
    )


def test_qr_handles_moderately_ill_conditioned_square_system():
    """QR should produce a stable result for a diagonal ill-conditioned system."""

    eigenvalues = np.array([
        1.0, 1e-2, 1e-4, 1e-6, 1e-8
    ])

    A = np.diag(eigenvalues)
    expected = np.ones(5)
    b = A @ expected

    result = qr_solve(A, b)

    assert np.allclose(
        result["solution"], expected,
        rtol=1e-9, atol=1e-10,
    )

    assert result["backward_error"] < 1e-10


def test_qr_handles_ill_conditioned_least_squares_system():
    """A full-rank ill-conditioned least-squares system remains solvable."""

    A = np.diag([1.0, 1e-2, 1e-4, 1e-6, 1e-8])
    A = np.vstack([A, np.zeros((2, 5))])

    expected = np.ones(5)
    b = A @ expected

    result = qr_least_squares(A, b)

    assert np.allclose(
        result["solution"], expected,
        rtol=1e-9, atol=1e-10,
    )

    assert result["numerical_rank"] == 5


def test_qr_multiple_rhs_matches_individual_solves():
    """Multiple RHS factor reuse should agree with separate solves."""

    rng = np.random.default_rng(42)

    A = rng.normal(size=(12, 5))
    B = rng.normal(size=(12, 4))

    multiple_result = qr_solve_multiple(A, B)

    individual_solutions = np.column_stack([
        qr_least_squares(A, B[:, j])["solution"]
        for j in range(B.shape[1])
    ])

    assert np.allclose(
        multiple_result["solution"],
        individual_solutions,
        rtol=1e-10,
        atol=1e-12,
    )


def test_qr_multiple_rhs_reports_finite_backward_errors():
    """Each right-hand side should have an independent finite diagnostic."""

    rng = np.random.default_rng(123)

    A = rng.normal(size=(10, 4))
    B = rng.normal(size=(10, 3))

    result = qr_solve_multiple(A, B)

    for diagnostic in result["rhs_diagnostics"]:
        assert np.isfinite(diagnostic["backward_error"])
        assert diagnostic["backward_error"] >= 0.0


def test_qr_least_squares_residual_is_orthogonal_to_column_space():
    """The least-squares residual should be orthogonal to every column of A."""

    rng = np.random.default_rng(2025)

    A = rng.normal(size=(20, 5))
    b = rng.normal(size=20)

    result = qr_least_squares(A, b)
    residual = A @ result["solution"] - b

    orthogonality_error = np.linalg.norm(A.T @ residual)

    assert orthogonality_error < 1e-10


def test_qr_solver_preserves_complex_solution_under_scaling():
    """Complex arithmetic should remain accurate across large scales."""

    A = np.array([
        [2.0 + 1.0j, 1.0 - 1.0j],
        [1.0 + 2.0j, 3.0 + 0.0j],
        [2.0 - 1.0j, 1.0 + 2.0j],
    ])

    expected = np.array([
        1.0 + 2.0j,
        -1.0 + 0.5j,
    ])

    b = A @ expected
    scale = 1e100

    result = qr_least_squares(scale * A, scale * b)

    assert np.allclose(
        result["solution"], expected,
        rtol=1e-10, atol=1e-10,
    )
