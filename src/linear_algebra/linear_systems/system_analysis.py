
"""
Classification of linear systems using numerical linear algebra.

For A x = b, the Rouché–Capelli theorem states:

    rank(A) = rank([A | b])  -> consistent system
    rank(A) < rank([A | b])  -> inconsistent system

A system has:
    - A unique solution if it is consistent and rank(A) = n.
    - Infinitely many solutions if it is consistent and rank(A) < n.
    - No solution if it is inconsistent.

Numerical rank is estimated using the SVD of A.

Consistency is checked by projecting b onto the column space of A.
This avoids allowing the magnitude of b to distort the rank estimate
of the coefficient matrix.
"""


import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.numerical_validation import validate_tolerance
from src.linear_algebra.linear_systems.stable_norms import stable_vector_norm


def _validate_rhs(b, number_of_rows):
    """Validate the right-hand-side vector."""

    b = np.asarray(b)

    if b.ndim != 1:
        raise ValueError("b must be a one-dimensional vector.")

    if b.size != number_of_rows:
        raise ValueError("A and b have incompatible dimensions.")

    if b.dtype.kind not in "iufc":
        raise ValueError("b must contain numeric values.")

    if not np.all(np.isfinite(b)):
        raise ValueError("b must contain only finite values.")

    return b



def classify_linear_system(
    A,
    b,
    tolerance=None,
    consistency_tolerance=None
):
    """
    Classify A x = b and calculate its solution information.

    Parameters
    ----------
    A : array-like
        Coefficient matrix. May be rectangular.
    b : array-like
        Right-hand-side vector.
    tolerance : float or None
        Absolute singular-value threshold for estimating rank(A).
        If None, a standard scale-dependent SVD threshold is used.
    consistency_tolerance : float or None
        Absolute tolerance for the norm of the component of b
        outside the column space of A.
        If None, a scale-dependent floating-point tolerance is used.

    Returns
    -------
    dict
        Classification, numerical ranks, solution information,
        residual and numerical tolerances.

    Notes
    -----
    The numerical rank of A is determined independently of b.

    Consistency is determined by checking whether b belongs to
    the column space of A, using the left singular vectors of A.

    The returned rank_augmented is inferred from the consistency
    test and the rank relationship for an appended single column.
    """

    A = validate_matrix(A)
    b = _validate_rhs(b, A.shape[0])

    number_of_rows, number_of_unknowns = A.shape

    # Use a common numerical dtype for the matrix and right-hand side.
    dtype = np.result_type(A.dtype, b.dtype, np.float64)

    A = A.astype(dtype, copy=False)
    b = b.astype(dtype, copy=False)

    # Compute one full SVD:
    #
    #     A = U @ S @ Vh
    #
    # Full matrices are needed because the remaining right singular
    # vectors provide a basis for the complete null space, including
    # underdetermined systems.
    U, singular_values, Vh = np.linalg.svd(
        A,
        full_matrices=True
    )

    # Determine the default rank threshold from the singular values
    # of A alone. The RHS must not influence the numerical rank.
    largest_singular_value = (
        singular_values[0] if singular_values.size > 0 else 0.0
    )

    default_rank_tolerance = (
        np.finfo(float).eps
        * max(A.shape)
        * largest_singular_value
    )

    rank_tolerance = validate_tolerance(
        tolerance,
        default_tolerance=default_rank_tolerance,
        name="Rank tolerance",
    )

    rank_A = int(
        np.count_nonzero(singular_values > rank_tolerance)
    )

    # Extract the singular vectors associated with the retained
    # nonzero singular values.
    U_r = U[:, :rank_A]
    V_r = Vh[:rank_A, :].conj().T

    # Project b onto the column space of A.
    #
    # U_r @ U_r.conj().T is the orthogonal projector onto Col(A).
    projected_b = U_r @ (U_r.conj().T @ b)

    # Any component remaining outside Col(A) indicates inconsistency.
    consistency_residual = b - projected_b
    consistency_residual_norm = float(
        stable_vector_norm(consistency_residual)
    )

    # Scale the default consistency threshold using the RHS norm.
    # This tolerance is independent of the rank threshold.
    default_consistency_tolerance = (
        np.finfo(float).eps
        * max(A.shape)
        * stable_vector_norm(b)
    )

    consistency_tol = validate_tolerance(
        consistency_tolerance,
        default_tolerance=default_consistency_tolerance,
        name="Consistency tolerance",
    )

    # A full-row-rank matrix spans the entire output space.
    # Therefore, every right-hand side is mathematically consistent.
    #
    # This also avoids mistaking harmless projection round-off for
    # inconsistency when A has full row rank.
    if rank_A == number_of_rows:
        consistent = True
    else:
        consistent = bool(
            consistency_residual_norm <= consistency_tol
        )

    # Since only one column is appended, the augmented rank can
    # equal rank(A) or exceed it by exactly one.
    rank_augmented = rank_A if consistent else rank_A + 1

    # Construct the minimum-norm least-squares candidate using
    # the same retained singular vectors used for rank analysis.
    #
    # x_LS = V_r @ Sigma_r^(-1) @ U_r^H @ b
    #
    # This candidate exists even when the original system is
    # inconsistent; in that case it is not an exact solution.
    if rank_A > 0:

        projected_coordinates = U_r.conj().T @ b

        least_squares_solution = V_r @ (
            projected_coordinates / singular_values[:rank_A]
        )

    else:
        # A numerically zero matrix has the zero vector as its
        # minimum-norm particular least-squares solution.
        least_squares_solution = np.zeros(
            number_of_unknowns,
            dtype=dtype
        )

    # The residual belongs to the least-squares candidate,
    # whether or not an exact solution exists.
    residual = A @ least_squares_solution - b
    residual_norm = float(stable_vector_norm(residual))

    result = {
        "rank_A": rank_A,
        "rank_augmented": rank_augmented,
        "number_of_unknowns": number_of_unknowns,
        "nullity": number_of_unknowns - rank_A,
        "tolerance": float(rank_tolerance),
        "consistency_tolerance": float(consistency_tol),
        "consistency_residual_norm": consistency_residual_norm,
        "classification": None,
        "consistent": consistent,
        "unique": False,
        "solution": None,
        "particular_solution": None,
        "least_squares_solution": least_squares_solution,
        "null_space_basis": None,
        "residual": residual,
        "residual_norm": residual_norm,
    }

    # An inconsistent system has no exact solution.
    if not consistent:

        result["classification"] = "no_solution"

        return result

    result["particular_solution"] = least_squares_solution
    particular_solution = least_squares_solution

    # Full column rank means that the solution is unique.
    if rank_A == number_of_unknowns:

        result["classification"] = "unique_solution"
        result["unique"] = True
        result["solution"] = particular_solution

        result["null_space_basis"] = np.empty(
            (number_of_unknowns, 0),
            dtype=dtype
        )

        return result

    # The system is consistent but rank deficient.
    # Therefore, it has infinitely many solutions.
    #
    # The remaining right singular vectors span Null(A).
    result["classification"] = "infinite_solutions"

    null_basis = Vh[rank_A:, :].conj().T

    result["null_space_basis"] = null_basis

    return result
