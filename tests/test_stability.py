
"""Tests for numerical stability analysis."""

import numpy as np
import pytest

from src.linear_algebra.numerical_analysis.stability import (
    analyze_solver_stability,
)


def test_all_three_solvers_are_compared():
    """All three requested numerical algorithms must be evaluated."""

    A = np.array([
        [4.0, 1.0],
        [2.0, 3.0],
    ])

    b = np.array([9.0, 8.0])

    result = analyze_solver_stability(A, b)

    expected_solvers = {
        "gaussian_elimination",
        "gauss_jordan",
        "lu_solver",
    }

    assert set(result["solver_results"]) == expected_solvers


def test_solvers_recover_known_solution():
    """The solvers should recover a known solution."""

    A = np.array([
        [3.0, 1.0],
        [1.0, 2.0],
    ])

    expected = np.array([2.0, 3.0])
    b = A @ expected

    result = analyze_solver_stability(A, b)

    for solver in result["solver_results"].values():
        np.testing.assert_allclose(
            solver["solution"],
            expected,
            rtol=1e-10,
            atol=1e-10,
        )


def test_residuals_are_small():
    """A correctly solved system should have small residuals."""

    A = np.array([
        [5.0, 2.0],
        [1.0, 4.0],
    ])

    b = np.array([12.0, 9.0])

    result = analyze_solver_stability(A, b)

    for solver in result["solver_results"].values():
        assert solver["residual_norm"] < 1e-10


def test_backward_errors_are_small():
    """Backward errors should be small for this well-conditioned system."""

    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    b = np.array([5.0, 7.0])

    result = analyze_solver_stability(A, b)

    for solver in result["solver_results"].values():
        assert solver["backward_error"] < 1e-12


def test_reference_solution_is_correct():
    """The reference solution should satisfy the original system."""

    A = np.array([
        [2.0, 1.0],
        [1.0, 3.0],
    ])

    b = np.array([5.0, 7.0])

    result = analyze_solver_stability(A, b)

    np.testing.assert_allclose(
        A @ result["reference_solution"],
        b,
        atol=1e-12,
    )


def test_complex_system():
    """The stability analysis should support complex systems."""

    A = np.array([
        [2.0 + 1.0j, 1.0],
        [1.0, 3.0 - 1.0j],
    ])

    expected = np.array([1.0 + 2.0j, 2.0 - 1.0j])
    b = A @ expected

    result = analyze_solver_stability(A, b)

    for solver in result["solver_results"].values():
        np.testing.assert_allclose(
            solver["solution"],
            expected,
            atol=1e-10,
        )


def test_singular_matrix_is_rejected():
    """A singular matrix cannot provide a unique reference solution."""

    A = np.array([
        [1.0, 2.0],
        [2.0, 4.0],
    ])

    b = np.array([3.0, 6.0])

    with pytest.raises(ValueError):
        analyze_solver_stability(A, b)


def test_invalid_rhs_dimension_is_rejected():
    """The right-hand side must match the matrix dimension."""

    A = np.eye(2)
    b = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        analyze_solver_stability(A, b)


def test_non_vector_rhs_is_rejected():
    """A matrix-shaped right-hand side is not accepted."""

    A = np.eye(2)
    b = np.array([[1.0], [2.0]])

    with pytest.raises(ValueError):
        analyze_solver_stability(A, b)


def test_non_finite_rhs_is_rejected():
    """NaN and infinity must not enter the stability calculation."""

    A = np.eye(2)
    b = np.array([1.0, np.inf])

    with pytest.raises(ValueError):
        analyze_solver_stability(A, b)


def test_solver_stability_is_scale_invariant():
    """Solver diagnostics should remain stable under extreme scaling."""

    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])
    b = np.array([5.0, 7.0])

    baseline = analyze_solver_stability(A, b)

    diagnostic_keys = (
        "relative_residual",
        "relative_forward_error",
        "backward_error",
    )

    for scale in (1e-200, 1e200):
        result = analyze_solver_stability(scale * A, scale * b)

        assert np.isclose(
            result["condition_number"],
            baseline["condition_number"],
            rtol=1e-10,
        )

        for solver_name in baseline["solver_results"]:
            reference = baseline["solver_results"][solver_name]
            scaled = result["solver_results"][solver_name]

            for key in diagnostic_keys:
                np.testing.assert_allclose(
                    scaled[key],
                    reference[key],
                    rtol=1e-8,
                    atol=1e-14,
                )
