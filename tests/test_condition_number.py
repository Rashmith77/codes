
"""Tests for matrix condition-number analysis."""

import numpy as np
import pytest

from src.linear_algebra.numerical_analysis.condition_number import (
    matrix_condition_number,
)


def test_identity_condition_number():
    result = matrix_condition_number(np.eye(3))

    assert np.isclose(result["condition_number"], 1.0)


def test_diagonal_condition_number():
    A = np.diag([1.0, 10.0, 100.0])

    result = matrix_condition_number(A)

    assert np.isclose(result["condition_number"], 100.0)


def test_ill_conditioned_matrix():
    A = np.diag([1.0, 1e-12])

    result = matrix_condition_number(A)

    assert result["is_ill_conditioned"]


def test_singular_matrix():
    A = np.array([
        [1.0, 2.0],
        [2.0, 4.0],
    ])

    result = matrix_condition_number(A)

    assert np.isinf(result["condition_number"])
    assert result["numerical_rank"] == 1


def test_rectangular_matrix():
    A = np.array([
        [1.0, 0.0],
        [0.0, 2.0],
        [0.0, 0.0],
    ])

    result = matrix_condition_number(A)

    assert result["numerical_rank"] == 2


def test_frobenius_norm_condition():
    A = np.diag([1.0, 2.0])

    result = matrix_condition_number(A, norm_type="fro")

    assert result["condition_number"] >= 1.0


def test_invalid_norm():
    with pytest.raises(ValueError):
        matrix_condition_number(np.eye(2), norm_type=3)


def test_complex_matrix():
    A = np.diag([1.0j, 4.0])

    result = matrix_condition_number(A)

    assert np.isclose(result["condition_number"], 4.0)


def test_rank_tolerance_matches_original_singular_value_scale():
    """Original and scaled rank thresholds must use matching scales."""

    A = np.diag([3.0, 1.0])

    result = matrix_condition_number(A)

    expected_scaled = (
        max(A.shape)
        * np.finfo(float).eps
        * result["scaled_singular_values"][0]
    )

    assert np.isclose(
        result["scaled_rank_tolerance"],
        expected_scaled,
    )

    assert np.isclose(
        result["rank_tolerance"],
        result["scaled_rank_tolerance"] * np.max(np.abs(A)),
    )

    assert result["singular_values"][0] > result["rank_tolerance"]


def test_zero_matrix_returns_both_rank_tolerances():
    """Both thresholds are zero for the zero matrix."""

    result = matrix_condition_number(np.zeros((2, 2)))

    assert result["rank_tolerance"] == 0.0
    assert result["scaled_rank_tolerance"] == 0.0
