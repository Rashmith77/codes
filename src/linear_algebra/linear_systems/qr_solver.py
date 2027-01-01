"""
QR-based solvers for square and overdetermined linear systems.

The implementation uses reduced Householder QR factorization:

    A = Q @ R

where Q has orthonormal columns and R is upper triangular.

Supported systems:
- Square, full-rank systems.
- Overdetermined, full-column-rank least-squares systems.
- Multiple right-hand sides.
- Repeated solves using an existing reduced QR factorization.

Rank-deficient and underdetermined systems require a separate
rank-revealing or minimum-norm solution strategy.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import (
    validate_matrix,
)
from src.linear_algebra.decompositions.qr_decomposition import (
    qr_decomposition,
)
from src.linear_algebra.linear_systems.numerical_validation import (
    validate_tolerance,
)
from src.linear_algebra.linear_systems.residual_analysis import (
    analyze_linear_system_residual,
)
from src.linear_algebra.linear_systems.stable_norms import (
    stable_matrix_spectral_norm,
)


def _validate_rhs(rhs, expected_rows, allow_matrix=True):
    """Validate a finite vector or matrix of right-hand sides."""

    b = np.asarray(rhs)

    if b.ndim not in ((1, 2) if allow_matrix else (1,)):
        raise ValueError(
            "The right-hand side must be a vector or a matrix."
        )

    if b.shape[0] != expected_rows:
        raise ValueError(
            "The right-hand side has an incompatible dimension."
        )

    if b.ndim == 2 and b.shape[1] == 0:
        raise ValueError(
            "The right-hand side matrix must contain at least one column."
        )

    if b.dtype.kind not in "iufc":
        raise ValueError("The right-hand side must contain numeric values.")

    if not np.all(np.isfinite(b)):
        raise ValueError("The right-hand side must contain finite values.")

    return b


def _backward_substitution(R, rhs):
    """
    Solve R x = rhs using backward substitution.

    R is upper triangular. Each unknown is computed from the last
    row upwards, using values already calculated in later rows.
    The routine supports both vector and multiple-column right-hand sides.
    """

    n = R.shape[0]
    X = np.zeros_like(rhs, dtype=np.result_type(R, rhs, float))

    for i in range(n - 1, -1, -1):
        diagonal = R[i, i]

        if diagonal == 0:
            raise np.linalg.LinAlgError(
                "The triangular factor is singular."
            )

        # Remove contributions from unknowns already computed.
        if rhs.ndim == 1:
            known_contribution = R[i, i + 1:] @ X[i + 1:]
            X[i] = (rhs[i] - known_contribution) / diagonal
        else:
            known_contribution = R[i, i + 1:] @ X[i + 1:, :]
            X[i, :] = (rhs[i, :] - known_contribution) / diagonal

    return X


def _validate_qr_factors(Q, R):
    """
    Validate a reduced QR factorization.

    Required shapes:
        Q: (m, n), with m >= n
        R: (n, n)

    Q must have orthonormal columns and R must be upper triangular.
    """

    Q = validate_matrix(Q)
    R = validate_matrix(R, square=True)

    m, n = Q.shape

    if m < n or n == 0:
        raise ValueError(
            "Q must have a nonempty reduced shape with m >= n."
        )

    if R.shape != (n, n):
        raise ValueError(
            "R must be square and compatible with the columns of Q."
        )

    # Check Q^H Q = I using a scale-aware numerical tolerance.
    validation_tolerance = (
        100 * max(m, n) * np.finfo(float).eps
    )

    orthogonality_error = stable_matrix_spectral_norm(
        Q.conj().T @ Q - np.eye(n)
    )

    if orthogonality_error > validation_tolerance:
        raise ValueError("Q must have orthonormal columns.")

    # Confirm that entries below the diagonal are numerically zero.
    lower_triangle = np.tril(R, k=-1)
    triangular_error = stable_matrix_spectral_norm(lower_triangle)
    R_scale = stable_matrix_spectral_norm(R)

    if triangular_error > validation_tolerance * max(1.0, R_scale):
        raise ValueError("R must be upper triangular.")

    return Q, R


def _determine_numerical_rank(R, m, n, tolerance=None):
    """
    Determine numerical rank from the singular values of R.

    For a reduced QR factorization with orthonormal Q columns,
    A^H A = R^H R. Therefore A and R have the same singular values.

    The default threshold follows the conventional scale-aware rule:

        threshold = max(m, n) * machine_epsilon * largest_singular_value

    A user-supplied tolerance is interpreted as an absolute
    singular-value threshold.
    """

    singular_values = np.linalg.svd(R, compute_uv=False)

    largest_singular_value = (
        float(singular_values[0]) if singular_values.size else 0.0
    )

    default_tolerance = (
        max(m, n) * np.finfo(float).eps * largest_singular_value
    )

    rank_tolerance = validate_tolerance(
        tolerance,
        default_tolerance=default_tolerance,
        name="tolerance",
    )

    numerical_rank = int(
        np.count_nonzero(singular_values > rank_tolerance)
    )

    return numerical_rank, rank_tolerance, singular_values


def _solve_from_validated_factors(Q, R, rhs, tolerance=None):
    """Perform the projection and triangular solve using validated factors."""

    m, n = Q.shape

    numerical_rank, rank_tolerance, singular_values = (
        _determine_numerical_rank(R, m, n, tolerance)
    )

    if numerical_rank < n:
        raise np.linalg.LinAlgError(
            "The matrix is numerically rank deficient; "
            "a full-column-rank QR solve is not available."
        )

    # Multiplication by Q^H projects b onto the column space of A.
    projected_rhs = Q.conj().T @ rhs

    # Solve the resulting upper-triangular system R x = Q^H b.
    solution = _backward_substitution(R, projected_rhs)

    return {
        "solution": solution,
        "numerical_rank": numerical_rank,
        "rank_tolerance": rank_tolerance,
        "singular_values": singular_values,
    }


def qr_solve_from_factors(Q, R, b, tolerance=None):
    """
    Solve a system using an existing reduced QR factorization.

    For overdetermined systems, this returns the full-column-rank
    least-squares solution.
    """

    Q, R = _validate_qr_factors(Q, R)
    rhs = _validate_rhs(b, Q.shape[0])

    result = _solve_from_validated_factors(
        Q, R, rhs, tolerance=tolerance
    )

    # Q @ R reconstructs the matrix represented by these factors.
    reconstructed_matrix = Q @ R

    diagnostics = analyze_linear_system_residual(
        reconstructed_matrix,
        result["solution"],
        rhs,
    )

    if rhs.ndim == 1:
        return {
            "Q": Q,
            "R": R,
            **result,
            **diagnostics,
        }

    return {
        "Q": Q,
        "R": R,
        **result,
        "residual": diagnostics["residual"],
        "rhs_diagnostics": diagnostics["rhs_diagnostics"],
    }


def _qr_solve_validated_matrix(A, rhs, tolerance=None):
    """Factor A and solve one or more right-hand sides."""

    m, n = A.shape

    if m < n:
        raise ValueError(
            "This QR solver requires m >= n. "
            "Underdetermined systems are not supported."
        )

    # Preserve the original system for independent residual verification.
    A_original = A.copy()
    rhs_original = rhs.copy()

    factors = qr_decomposition(A, mode="reduced")

    result = qr_solve_from_factors(
        factors["Q"],
        factors["R"],
        rhs,
        tolerance=tolerance,
    )

    diagnostics = analyze_linear_system_residual(
        A_original,
        result["solution"],
        rhs_original,
    )

    output = {
        **factors,
        "solution": result["solution"],
        "numerical_rank": result["numerical_rank"],
        "rank_tolerance": result["rank_tolerance"],
        "singular_values": result["singular_values"],
    }

    if rhs.ndim == 1:
        output.update(diagnostics)
    else:
        output["residual"] = diagnostics["residual"]
        output["rhs_diagnostics"] = diagnostics["rhs_diagnostics"]

    return output


def qr_solve(matrix, b, tolerance=None):
    """
    Solve a square, full-rank system A x = b using QR factorization.
    """

    A = validate_matrix(matrix, square=True)

    if A.shape[0] == 0:
        raise ValueError("A must be nonempty.")

    rhs = _validate_rhs(b, A.shape[0], allow_matrix=False)

    return _qr_solve_validated_matrix(
        A, rhs, tolerance=tolerance
    )


def qr_least_squares(matrix, b, tolerance=None):
    """
    Solve an overdetermined full-column-rank least-squares problem.

    Computes x minimizing ||A x - b||_2 using reduced QR factorization.
    """

    A = validate_matrix(matrix)

    if A.shape[0] == 0 or A.shape[1] == 0:
        raise ValueError("A must be nonempty.")

    if A.shape[0] < A.shape[1]:
        raise ValueError(
            "Least-squares QR solver requires m >= n."
        )

    rhs = _validate_rhs(b, A.shape[0], allow_matrix=False)

    return _qr_solve_validated_matrix(
        A, rhs, tolerance=tolerance
    )


def qr_solve_multiple(matrix, B, tolerance=None):
    """
    Solve multiple systems A X = B using one reduced QR factorization.

    B must be a two-dimensional matrix. Each column is one right-hand
    side, and the same Q and R factors are reused for every column.
    """

    A = validate_matrix(matrix)

    if A.shape[0] == 0 or A.shape[1] == 0:
        raise ValueError("A must be nonempty.")

    if A.shape[0] < A.shape[1]:
        raise ValueError(
            "Multiple-RHS QR solver requires m >= n."
        )

    rhs = _validate_rhs(B, A.shape[0])

    if rhs.ndim != 2:
        raise ValueError("B must be a two-dimensional matrix.")

    return _qr_solve_validated_matrix(
        A, rhs, tolerance=tolerance
    )
