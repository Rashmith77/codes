
"""
Tests for numerical eigenvalue and eigenvector calculations.
"""

import numpy as np
import pytest

from src.linear_algebra.eigenvalues.eigenvalue_solver import (
    eigenvalue_decomposition,
)


def test_diagonal_matrix_eigenvalues():
    """Eigenvalues of a diagonal matrix are its diagonal entries."""

    A = np.diag([2.0, 3.0, 5.0])

    result = eigenvalue_decomposition(A)

    assert np.allclose(
        np.sort(result["eigenvalues"]),
        [2.0, 3.0, 5.0],
    )


def test_general_matrix_eigenpair_equation():
    """Every returned eigenpair must satisfy Av = lambda*v."""

    A = np.array([
        [2.0, 1.0],
        [1.0, 3.0],
    ])

    result = eigenvalue_decomposition(A)

    for index, eigenvalue in enumerate(result["eigenvalues"]):
        eigenvector = result["eigenvectors"][:, index]

        assert np.allclose(
            A @ eigenvector,
            eigenvalue * eigenvector,
        )


def test_hermitian_solver_is_selected_automatically():
    """Hermitian matrices should use the specialized solver."""

    A = np.array([
        [2.0, 1.0j],
        [-1.0j, 3.0],
    ])

    result = eigenvalue_decomposition(A)

    assert result["solver_used"] == "hermitian"
    assert result["is_hermitian"]


def test_hermitian_eigenvalues_are_real():
    """Hermitian matrices have real eigenvalues."""

    A = np.array([
        [2.0, 1.0j],
        [-1.0j, 3.0],
    ])

    result = eigenvalue_decomposition(A)

    assert np.allclose(
        result["eigenvalues"].imag,
        0.0,
    )


def test_general_solver_for_non_hermitian_matrix():
    """A non-Hermitian matrix should use the general solver."""

    A = np.array([
        [1.0, 4.0],
        [0.0, 2.0],
    ])

    result = eigenvalue_decomposition(A)

    assert result["solver_used"] == "general"


def test_complex_general_matrix():
    """The general solver must support complex matrices."""

    A = np.array([
        [1.0, 2.0j],
        [0.0, 3.0],
    ])

    result = eigenvalue_decomposition(A)

    assert np.allclose(
        np.sort_complex(result["eigenvalues"]),
        np.array([1.0, 3.0]),
    )


def test_residuals_are_small():
    """Numerical eigenpairs should have small normalized residuals."""

    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    result = eigenvalue_decomposition(A)

    assert np.all(result["normalized_residuals"] < 1e-12)


def test_explicit_hermitian_rejection():
    """Do not silently use the Hermitian solver on a non-Hermitian matrix."""

    A = np.array([
        [1.0, 2.0],
        [0.0, 3.0],
    ])

    with pytest.raises(ValueError):
        eigenvalue_decomposition(A, hermitian=True)


def test_invalid_solver_option():
    """Reject invalid solver-selection values."""

    A = np.eye(2)

    with pytest.raises(ValueError):
        eigenvalue_decomposition(A, hermitian="automatic")


def test_eigenvector_columns_are_normalized():
    """NumPy's eigensolvers return unit-norm eigenvectors."""

    A = np.array([
        [2.0, 1.0],
        [1.0, 3.0],
    ])

    result = eigenvalue_decomposition(A)

    for index in range(2):
        vector = result["eigenvectors"][:, index]

        assert np.isclose(np.linalg.norm(vector), 1.0)


def test_normalized_residual_does_not_overflow_at_large_scale():
    """Large denominator terms must not incorrectly produce zero residual."""

    A = np.diag([1e308, 5e307])

    result = eigenvalue_decomposition(A)

    assert np.all(np.isfinite(result["normalized_residuals"]))
    assert np.all(result["normalized_residuals"] < 1e-12)


def test_normalized_residual_handles_small_matrix_scale():
    """Scaling must also preserve residuals for very small matrices."""

    A = np.diag([1e-300, 5e-301])

    result = eigenvalue_decomposition(A)

    assert np.all(np.isfinite(result["normalized_residuals"]))
    assert np.all(result["normalized_residuals"] < 1e-12)


def test_zero_matrix_eigenpair_residuals():
    """The zero matrix must produce finite zero residuals."""

    A = np.zeros((3, 3))

    result = eigenvalue_decomposition(A)

    assert np.allclose(result["residual_norms"], 0.0)
    assert np.allclose(result["normalized_residuals"], 0.0)


# ---------------------------------------------------------
# Regression tests: scale-aware Hermitian detection
# ---------------------------------------------------------

def test_tiny_non_hermitian_matrix_uses_general_solver():
    import numpy as np
    from src.linear_algebra.eigenvalues.eigenvalue_solver import (
        eigenvalue_decomposition,
    )

    A = np.array([
        [1e-12, 0.0],
        [1e-12, 2e-12],
    ])

    result = eigenvalue_decomposition(A)

    expected = np.linalg.eigvals(A)

    assert result["solver_used"] == "general"

    assert np.allclose(
        np.sort_complex(result["eigenvalues"]),
        np.sort_complex(expected),
        rtol=1e-12,
        atol=0.0,
    )


def test_tiny_non_hermitian_matrix_rejected_when_forced_hermitian():
    import numpy as np
    import pytest

    from src.linear_algebra.eigenvalues.eigenvalue_solver import (
        eigenvalue_decomposition,
    )

    A = np.array([
        [1e-12, 0.0],
        [1e-12, 2e-12],
    ])

    with pytest.raises(ValueError):
        eigenvalue_decomposition(A, hermitian=True)


def test_tiny_hermitian_matrix_uses_hermitian_solver():
    import numpy as np

    from src.linear_algebra.eigenvalues.eigenvalue_solver import (
        eigenvalue_decomposition,
    )

    A = np.array([
        [2e-12, 1e-12],
        [1e-12, 3e-12],
    ])

    result = eigenvalue_decomposition(A)

    expected = np.linalg.eigvalsh(A)

    assert result["solver_used"] == "hermitian"

    assert np.allclose(
        result["eigenvalues"],
        expected,
        rtol=1e-12,
        atol=0.0,
    )
