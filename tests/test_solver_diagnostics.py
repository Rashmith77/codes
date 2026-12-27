"""Integration tests for numerical diagnostics returned by linear solvers."""

import numpy as np
import pytest

from src.linear_algebra.linear_systems.gaussian_elimination import gaussian_elimination
from src.linear_algebra.linear_systems.gauss_jordan import gauss_jordan
from src.linear_algebra.linear_systems.lu_solver import lu_solve


SOLVERS = [
    gaussian_elimination,
    gauss_jordan,
    lu_solve,
]


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_returns_all_residual_diagnostics(solver):
    """Every solver should expose consistent residual and norm diagnostics."""

    A = np.array([
        [4.0, 2.0],
        [1.0, 3.0],
    ])
    expected_x = np.array([2.0, -1.0])
    b = A @ expected_x

    result = solver(A, b)

    required_keys = {
        "solution",
        "residual",
        "residual_norm",
        "matrix_norm_2",
        "solution_norm_2",
        "rhs_norm_2",
        "backward_error",
    }

    assert required_keys.issubset(result.keys())
    np.testing.assert_allclose(result["solution"], expected_x)
    np.testing.assert_allclose(result["residual"], A @ result["solution"] - b)

    assert result["residual_norm"] >= 0.0
    assert result["matrix_norm_2"] == pytest.approx(np.linalg.norm(A, ord=2))
    assert result["solution_norm_2"] == pytest.approx(
        np.linalg.norm(result["solution"], ord=2)
    )
    assert result["rhs_norm_2"] == pytest.approx(np.linalg.norm(b, ord=2))
    assert result["backward_error"] >= 0.0
    assert result["backward_error"] < 1e-12


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("scale", [1e-100, 1.0, 1e100])
def test_solver_backward_error_is_scale_invariant(solver, scale):
    """Uniformly scaling A and b should preserve the backward error."""

    A = scale * np.array([
        [4.0, 2.0],
        [1.0, 3.0],
    ])
    expected_x = np.array([2.0, -1.0])
    b = A @ expected_x

    result = solver(A, b)

    assert np.isfinite(result["backward_error"])
    assert result["backward_error"] < 1e-12
