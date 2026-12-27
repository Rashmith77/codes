"""Tests for numerical classification of linear systems."""

import numpy as np
import pytest

from src.linear_algebra.linear_systems.system_analysis import (
    classify_linear_system,
)


def test_unique_solution():
    A = np.array([
        [2, 1],
        [1, -1]
    ], dtype=float)

    b = np.array([5, 1], dtype=float)

    result = classify_linear_system(A, b)

    assert result["classification"] == "unique_solution"
    assert result["consistent"] is True
    assert result["unique"] is True
    assert np.allclose(result["solution"], [2, 1])


def test_infinite_solutions():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6]
    ], dtype=float)

    b = np.array([6, 12], dtype=float)

    result = classify_linear_system(A, b)

    assert result["classification"] == "infinite_solutions"
    assert result["consistent"] is True
    assert result["unique"] is False
    assert result["nullity"] == 2

    # Verify the particular solution.
    assert np.allclose(A @ result["particular_solution"], b)

    # Every null-space basis vector must satisfy A v = 0.
    assert np.allclose(
        A @ result["null_space_basis"],
        0
    )


def test_no_solution():
    A = np.array([
        [1, 2],
        [2, 4]
    ], dtype=float)

    b = np.array([3, 7], dtype=float)

    result = classify_linear_system(A, b)

    assert result["classification"] == "no_solution"
    assert result["consistent"] is False
    assert result["solution"] is None


def test_overdetermined_unique_solution():
    A = np.array([
        [1, 0],
        [0, 1],
        [1, 1]
    ], dtype=float)

    b = np.array([2, 3, 5], dtype=float)

    result = classify_linear_system(A, b)

    assert result["classification"] == "unique_solution"
    assert np.allclose(result["solution"], [2, 3])


def test_overdetermined_inconsistent_system():
    A = np.array([
        [1, 0],
        [0, 1],
        [1, 1]
    ], dtype=float)

    b = np.array([2, 3, 6], dtype=float)

    result = classify_linear_system(A, b)

    assert result["classification"] == "no_solution"


def test_underdetermined_system():
    A = np.array([
        [1, 1, 1]
    ], dtype=float)

    b = np.array([3], dtype=float)

    result = classify_linear_system(A, b)

    assert result["classification"] == "infinite_solutions"
    assert result["nullity"] == 2
    assert result["null_space_basis"].shape == (3, 2)


def test_complex_system():
    A = np.array([
        [1 + 1j, 2],
        [2, 3 - 1j]
    ])

    expected = np.array([1 + 2j, 2 - 1j])
    b = A @ expected

    result = classify_linear_system(A, b)

    assert result["classification"] == "unique_solution"
    assert np.allclose(result["solution"], expected)


def test_zero_matrix_zero_rhs():
    A = np.zeros((2, 3))
    b = np.zeros(2)

    result = classify_linear_system(A, b)

    assert result["classification"] == "infinite_solutions"
    assert result["rank_A"] == 0
    assert result["nullity"] == 3


def test_zero_matrix_nonzero_rhs():
    A = np.zeros((2, 3))
    b = np.array([0, 1], dtype=float)

    result = classify_linear_system(A, b)

    assert result["classification"] == "no_solution"


def test_invalid_rhs_shape():
    A = np.eye(2)

    with pytest.raises(ValueError):
        classify_linear_system(A, np.array([[1], [2]]))


def test_incompatible_dimensions():
    A = np.eye(2)

    with pytest.raises(ValueError):
        classify_linear_system(A, np.array([1, 2, 3]))


def test_nan_rhs():
    A = np.eye(2)

    with pytest.raises(ValueError):
        classify_linear_system(A, np.array([1, np.nan]))


def test_negative_tolerance():
    A = np.eye(2)

    with pytest.raises(ValueError):
        classify_linear_system(A, np.array([1, 2]), tolerance=-1)


def test_null_space_dimension_matches_nullity():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6]
    ], dtype=float)

    b = np.array([6, 12], dtype=float)

    result = classify_linear_system(A, b)

    assert (
        result["null_space_basis"].shape[1]
        == result["nullity"]
    )


def test_residual_for_unique_solution():
    A = np.array([
        [2, 1],
        [1, -1]
    ], dtype=float)

    b = np.array([5, 1], dtype=float)

    result = classify_linear_system(A, b)

    assert result["residual_norm"] < 1e-12


def test_large_rhs_does_not_corrupt_matrix_rank():
    """A very large RHS must not change the rank of the identity matrix."""

    A = np.eye(2)
    b = np.array([1e16, 1e16])

    result = classify_linear_system(A, b)

    assert result["classification"] == "unique_solution"
    assert result["rank_A"] == 2
    assert result["rank_augmented"] == 2
    assert np.allclose(result["solution"], b)


def test_full_row_rank_rectangular_system_is_consistent():
    """A full-row-rank matrix spans its complete output space."""

    A = np.array([
        [1, 0, 1],
        [0, 1, 1]
    ], dtype=float)

    b = np.array([1e12, -2e12])

    result = classify_linear_system(A, b)

    assert result["classification"] == "infinite_solutions"
    assert result["consistent"] is True
    assert result["rank_A"] == 2
    assert result["rank_augmented"] == 2
    assert np.allclose(A @ result["particular_solution"], b)


@pytest.mark.parametrize("scale", [1e-100, 1.0, 1e100])
def test_classification_is_stable_under_common_scaling(scale):
    """Scaling both A and b should preserve the solution classification."""

    A = scale * np.array([
        [2, 1],
        [1, -1]
    ], dtype=float)

    b = scale * np.array([5, 1], dtype=float)

    result = classify_linear_system(A, b)

    assert result["classification"] == "unique_solution"
    assert result["rank_A"] == 2
    assert np.allclose(result["solution"], [2, 1])


def test_consistency_is_standard_python_boolean():
    """The consistency result should be a standard Python bool."""

    result = classify_linear_system(
        np.eye(2),
        np.array([1, 2])
    )

    assert type(result["consistent"]) is bool


@pytest.mark.parametrize(
    "invalid_tolerance",
    [True, 1 + 2j, "invalid", np.nan, np.inf, -1.0]
)
def test_invalid_rank_tolerance_is_rejected(invalid_tolerance):
    """Invalid rank tolerances must raise ValueError."""

    with pytest.raises(ValueError):
        classify_linear_system(
            np.eye(2),
            np.array([1, 2]),
            tolerance=invalid_tolerance
        )


def test_negative_consistency_tolerance_is_rejected():
    """A negative consistency tolerance is not meaningful."""

    with pytest.raises(ValueError):
        classify_linear_system(
            np.eye(2),
            np.array([1, 2]),
            consistency_tolerance=-1
        )


def test_complex_infinite_solution_null_space():
    """Complex null-space vectors must satisfy A @ v = 0."""

    A = np.array([
        [1 + 1j, 2, 3],
        [2 + 2j, 4, 6]
    ])

    b = np.array([2 + 2j, 4 + 4j])

    result = classify_linear_system(A, b)

    assert result["classification"] == "infinite_solutions"
    assert result["rank_A"] == 1
    assert result["nullity"] == 2

    assert np.allclose(
        A @ result["null_space_basis"],
        0
    )


def test_inconsistent_system_exposes_least_squares_candidate():
    """An inconsistent system should expose its LS candidate separately."""

    A = np.array([
        [1.0],
        [1.0],
    ])

    b = np.array([1.0, 3.0])

    result = classify_linear_system(A, b)

    assert result["classification"] == "no_solution"
    assert result["consistent"] is False
    assert result["solution"] is None
    assert result["particular_solution"] is None

    candidate = result["least_squares_solution"]

    # The least-squares solution minimizes ||Ax - b||_2.
    assert np.allclose(candidate, [2.0])
    assert np.allclose(result["residual"], A @ candidate - b)
    assert np.isclose(result["residual_norm"], np.sqrt(2.0))
