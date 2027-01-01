import numpy as np
import pytest

from src.linear_algebra.linear_systems.qr_solver import (
    qr_solve,
    qr_least_squares,
    qr_solve_multiple,
    qr_solve_from_factors,
)
from src.linear_algebra.decompositions.qr_decomposition import (
    qr_decomposition,
)


def test_qr_solve_square_system():
    A = np.array([
        [4.0, 2.0],
        [1.0, 3.0],
    ])
    expected = np.array([2.0, -1.0])
    b = A @ expected

    result = qr_solve(A, b)

    assert np.allclose(result["solution"], expected)
    assert result["numerical_rank"] == 2
    assert result["residual_norm"] < 1e-12
    assert result["backward_error"] < 1e-12


def test_qr_solve_matches_numpy():
    A = np.array([
        [3.0, 1.0, 2.0],
        [1.0, 4.0, 0.0],
        [2.0, 0.0, 5.0],
    ])
    b = np.array([7.0, 5.0, 9.0])

    result = qr_solve(A, b)
    expected = np.linalg.solve(A, b)

    assert np.allclose(result["solution"], expected)


def test_qr_least_squares_overdetermined_system():
    A = np.array([
        [1.0, 0.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [1.0, 3.0],
    ])
    b = np.array([1.0, 3.0, 4.0, 6.0])

    result = qr_least_squares(A, b)
    expected, *_ = np.linalg.lstsq(A, b, rcond=None)

    assert np.allclose(result["solution"], expected)
    assert result["numerical_rank"] == 2
    assert result["residual_norm"] > 0.0


def test_qr_least_squares_exact_solution():
    A = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [2.0, 1.0],
    ])
    expected = np.array([2.0, -3.0])
    b = A @ expected

    result = qr_least_squares(A, b)

    assert np.allclose(result["solution"], expected)
    assert result["residual_norm"] < 1e-12


def test_qr_solve_complex_system():
    A = np.array([
        [2.0 + 1.0j, 1.0 - 1.0j],
        [1.0 + 2.0j, 3.0 + 0.0j],
    ])
    expected = np.array([1.0 + 2.0j, -1.0 + 0.5j])
    b = A @ expected

    result = qr_solve(A, b)

    assert np.allclose(result["solution"], expected)
    assert result["residual_norm"] < 1e-12


def test_qr_least_squares_complex_system():
    A = np.array([
        [1.0 + 1.0j, 0.0],
        [0.0, 1.0 - 1.0j],
        [1.0, 1.0j],
        [2.0 - 1.0j, 1.0],
    ])
    expected = np.array([2.0 - 1.0j, -1.0 + 2.0j])
    b = A @ expected

    result = qr_least_squares(A, b)

    assert np.allclose(result["solution"], expected)
    assert result["residual_norm"] < 1e-12


def test_qr_solve_multiple_rhs():
    A = np.array([
        [4.0, 1.0],
        [2.0, 3.0],
        [1.0, 2.0],
    ])
    expected = np.array([
        [1.0, 2.0, -1.0],
        [3.0, -2.0, 4.0],
    ])
    B = A @ expected

    result = qr_solve_multiple(A, B)

    assert np.allclose(result["solution"], expected)
    assert result["residual"].shape == B.shape
    assert len(result["rhs_diagnostics"]) == B.shape[1]


def test_qr_solve_multiple_complex_rhs():
    A = np.array([
        [2.0 + 1.0j, 1.0],
        [1.0, 3.0 - 1.0j],
        [2.0j, 1.0 + 1.0j],
    ])
    expected = np.array([
        [1.0 + 2.0j, -1.0],
        [2.0 - 1.0j, 3.0j],
    ])
    B = A @ expected

    result = qr_solve_multiple(A, B)

    assert np.allclose(result["solution"], expected)


def test_qr_solve_from_factors():
    A = np.array([
        [3.0, 1.0],
        [1.0, 4.0],
        [2.0, 2.0],
    ])
    expected = np.array([2.0, -1.0])
    b = A @ expected

    factors = qr_decomposition(A)

    result = qr_solve_from_factors(
        factors["Q"],
        factors["R"],
        b,
    )

    assert np.allclose(result["solution"], expected)
    assert result["residual_norm"] < 1e-12


def test_qr_solve_from_factors_multiple_rhs():
    A = np.array([
        [3.0, 1.0],
        [1.0, 4.0],
        [2.0, 2.0],
    ])
    expected = np.array([
        [1.0, 2.0],
        [-1.0, 3.0],
    ])
    B = A @ expected

    factors = qr_decomposition(A)

    result = qr_solve_from_factors(
        factors["Q"],
        factors["R"],
        B,
    )

    assert np.allclose(result["solution"], expected)
    assert len(result["rhs_diagnostics"]) == B.shape[1]


def test_qr_solver_detects_rank_deficient_matrix():
    A = np.array([
        [1.0, 2.0],
        [2.0, 4.0],
        [3.0, 6.0],
    ])
    b = np.array([1.0, 2.0, 3.0])

    with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
        qr_least_squares(A, b)


def test_qr_solver_detects_nearly_rank_deficient_matrix():
    A = np.array([
        [1.0, 1.0],
        [1.0, 1.0 + 1e-15],
        [1.0, 1.0 - 1e-15],
    ])
    b = np.array([2.0, 2.0, 2.0])

    with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
        qr_least_squares(A, b)


def test_qr_solver_rejects_underdetermined_system():
    A = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 1.0, 4.0],
    ])
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="m >= n"):
        qr_least_squares(A, b)


def test_qr_solve_rejects_non_square_matrix():
    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ])
    b = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        qr_solve(A, b)


def test_qr_solver_rejects_incompatible_rhs():
    A = np.eye(3)
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="incompatible"):
        qr_solve(A, b)


def test_qr_solver_rejects_non_finite_rhs():
    A = np.eye(2)
    b = np.array([1.0, np.inf])

    with pytest.raises(ValueError, match="finite"):
        qr_solve(A, b)


def test_qr_solver_rejects_non_numeric_rhs():
    A = np.eye(2)
    b = np.array(["a", "b"])

    with pytest.raises(ValueError, match="numeric"):
        qr_solve(A, b)


def test_qr_solve_multiple_requires_matrix_rhs():
    A = np.eye(2)
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="two-dimensional"):
        qr_solve_multiple(A, b)


def test_qr_solve_multiple_rejects_empty_rhs_columns():
    A = np.eye(2)
    B = np.empty((2, 0))

    with pytest.raises(ValueError, match="at least one column"):
        qr_solve_multiple(A, B)


def test_qr_solve_from_factors_rejects_non_orthogonal_Q():
    Q = np.array([
        [1.0, 1.0],
        [0.0, 1.0],
        [0.0, 0.0],
    ])
    R = np.eye(2)
    b = np.ones(3)

    with pytest.raises(ValueError, match="orthonormal"):
        qr_solve_from_factors(Q, R, b)


def test_qr_solve_from_factors_rejects_non_triangular_R():
    Q = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 0.0],
    ])
    R = np.array([
        [1.0, 0.0],
        [1.0, 1.0],
    ])
    b = np.ones(3)

    with pytest.raises(ValueError, match="upper triangular"):
        qr_solve_from_factors(Q, R, b)


def test_qr_solve_from_factors_rejects_incompatible_R():
    Q = np.eye(3, 2)
    R = np.eye(3)
    b = np.ones(3)

    with pytest.raises(ValueError, match="compatible"):
        qr_solve_from_factors(Q, R, b)


def test_qr_solver_custom_rank_tolerance():
    A = np.array([
        [1.0, 0.0],
        [0.0, 1e-8],
        [1.0, 1e-8],
    ])
    b = np.array([1.0, 1e-8, 1.0 + 1e-8])

    # A deliberately large absolute singular-value threshold
    # classifies the second direction as numerically insignificant.
    with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
        qr_least_squares(A, b, tolerance=1e-6)


def test_qr_solver_zero_matrix_is_rank_deficient():
    A = np.zeros((3, 2))
    b = np.zeros(3)

    with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
        qr_least_squares(A, b)


def test_qr_solver_diagnostics_match_original_system():
    A = np.array([
        [1.0, 2.0],
        [2.0, 1.0],
        [3.0, 4.0],
        [4.0, 3.0],
    ])
    b = np.array([1.0, 2.0, 4.0, 3.0])

    result = qr_least_squares(A, b)

    expected_residual = A @ result["solution"] - b

    assert np.allclose(result["residual"], expected_residual)
    assert np.isclose(
        result["residual_norm"],
        np.linalg.norm(expected_residual),
    )
    assert np.isfinite(result["backward_error"])
