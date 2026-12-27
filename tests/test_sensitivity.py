
"""Tests for linear-system sensitivity analysis."""

import numpy as np
import pytest

from src.linear_algebra.numerical_analysis.sensitivity import (
    analyze_solution_sensitivity,
)


def test_no_perturbation():
    A = np.array([
        [2.0, 0.0],
        [0.0, 4.0],
    ])

    b = np.array([2.0, 8.0])

    result = analyze_solution_sensitivity(A, b)

    assert np.allclose(
        result["original_solution"],
        result["perturbed_solution"],
    )

    assert result["relative_solution_change"] == 0.0


def test_rhs_perturbation():
    A = np.eye(2)
    b = np.array([1.0, 2.0])
    delta_b = np.array([0.1, 0.0])

    result = analyze_solution_sensitivity(
        A,
        b,
        delta_b=delta_b,
    )

    assert np.allclose(
        result["solution_change"],
        delta_b,
    )


def test_matrix_perturbation():
    A = np.eye(2)
    b = np.array([1.0, 1.0])

    delta_A = np.array([
        [0.1, 0.0],
        [0.0, 0.0],
    ])

    result = analyze_solution_sensitivity(
        A,
        b,
        delta_A=delta_A,
    )

    assert result["relative_solution_change"] > 0


def test_perturbation_diagnostics():
    A = np.eye(2)
    b = np.array([1.0, 2.0])

    result = analyze_solution_sensitivity(
        A,
        b,
        delta_b=np.array([0.1, 0.0]),
    )

    assert result["relative_rhs_perturbation"] > 0
    assert result["relative_solution_change"] > 0


def test_singular_original_matrix():
    A = np.array([
        [1.0, 2.0],
        [2.0, 4.0],
    ])

    with pytest.raises(ValueError):
        analyze_solution_sensitivity(A, np.array([1.0, 2.0]))


def test_wrong_rhs_dimension():
    with pytest.raises(ValueError):
        analyze_solution_sensitivity(np.eye(2), np.array([1.0]))


def test_wrong_perturbation_shape():
    with pytest.raises(ValueError):
        analyze_solution_sensitivity(
            np.eye(2),
            np.array([1.0, 2.0]),
            delta_A=np.ones((3, 3)),
        )


def test_complex_matrix_perturbation_preserves_imaginary_component():
    """Complex matrix perturbations must not be cast to real."""

    A = np.eye(2)
    b = np.array([1.0, 2.0])

    delta_A = np.array([
        [0.0, 1.0j],
        [0.0, 0.0],
    ])

    result = analyze_solution_sensitivity(
        A,
        b,
        delta_A=delta_A,
    )

    expected_matrix = A.astype(complex) + delta_A
    expected_solution = np.linalg.solve(expected_matrix, b)

    np.testing.assert_allclose(
        result["perturbed_solution"],
        expected_solution,
        rtol=1e-12,
        atol=1e-12,
    )

    assert np.iscomplexobj(result["perturbed_solution"])


def test_sensitivity_diagnostics_are_scale_invariant():
    """Sensitivity diagnostics should survive extreme system scaling."""

    A = np.array([
        [2.0, 0.5],
        [0.5, 3.0],
    ])
    b = np.array([1.0, 2.0])

    delta_A = np.array([
        [0.01, 0.0],
        [0.0, -0.02],
    ])
    delta_b = np.array([0.01, -0.01])

    baseline = analyze_solution_sensitivity(
        A, b, delta_A=delta_A, delta_b=delta_b
    )

    for scale in (1e-200, 1e200):
        result = analyze_solution_sensitivity(
            scale * A,
            scale * b,
            delta_A=scale * delta_A,
            delta_b=scale * delta_b,
        )

        for key in (
            "relative_solution_change",
            "relative_matrix_perturbation",
            "relative_rhs_perturbation",
        ):
            np.testing.assert_allclose(
                result[key],
                baseline[key],
                rtol=1e-10,
                atol=1e-14,
            )
