"""Tests for overflow-resistant norm calculations."""

import numpy as np
import pytest

from src.linear_algebra.linear_systems.stable_norms import (
    stable_vector_norm,
    stable_matrix_spectral_norm,
)


@pytest.mark.parametrize(
    "scale",
    [1e-200, 1e-150, 1.0, 1e150, 1e200, 1e300],
)
def test_stable_vector_norm_extreme_scales(scale):
    """Representable vector norms should remain finite and accurate."""

    vector = scale * np.array([1.0, 2.0])

    result = stable_vector_norm(vector)

    expected = scale * np.sqrt(5.0)

    assert np.isfinite(result)
    assert np.isclose(result / scale, np.sqrt(5.0))


def test_stable_vector_norm_zero_vector():
    assert stable_vector_norm(np.zeros(3)) == 0.0


def test_stable_vector_norm_complex_vector():
    vector = np.array([3 + 4j, 0 + 0j])

    assert np.isclose(stable_vector_norm(vector), 5.0)


def test_stable_vector_norm_rejects_non_vector():
    with pytest.raises(ValueError):
        stable_vector_norm(np.eye(2))


def test_stable_vector_norm_rejects_non_finite_values():
    with pytest.raises(ValueError):
        stable_vector_norm(np.array([1.0, np.inf]))


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200, 1e300])
def test_stable_matrix_spectral_norm_extreme_scales(scale):
    """Scaled SVD should preserve the spectral norm across magnitudes."""

    matrix = scale * np.diag([2.0, 1.0])

    result = stable_matrix_spectral_norm(matrix)

    assert np.isfinite(result)
    assert np.isclose(result / scale, 2.0)


def test_stable_matrix_spectral_norm_zero_matrix():
    assert stable_matrix_spectral_norm(np.zeros((2, 3))) == 0.0


def test_stable_matrix_spectral_norm_rejects_non_matrix():
    with pytest.raises(ValueError):
        stable_matrix_spectral_norm(np.array([1.0, 2.0]))
