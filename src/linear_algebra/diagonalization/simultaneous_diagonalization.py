
"""
Numerical simultaneous unitary diagonalization of Hermitian matrices.

For exactly commuting Hermitian matrices A and B, there exists
a common unitary eigenvector matrix P such that

    A = P @ D_A @ P.conj().T
    B = P @ D_B @ P.conj().T

The algorithm diagonalizes A first. It then diagonalizes B
inside numerically degenerate eigenspaces of A.

Near-degenerate eigenvalues require special care: rotating their
eigenvectors can destroy the diagonalization of A. Therefore,
all final results are independently verified.
"""

import numpy as np

from src.linear_algebra.eigenvalues.eigenvalue_validation import (
    validate_eigenvalue_matrix,
)
from src.linear_algebra.linear_systems.numerical_validation import (
    validate_tolerance,
)
from src.linear_algebra.linear_systems.stable_norms import (
    stable_matrix_spectral_norm,
)


def _relative_matrix_error(error_matrix, reference_scale):
    """Calculate a matrix error relative to a reference scale."""

    error_norm = stable_matrix_spectral_norm(error_matrix)

    if reference_scale == 0.0:
        return 0.0 if error_norm == 0.0 else np.inf

    return error_norm / reference_scale


def _group_degenerate_eigenvalues(eigenvalues, tolerance):
    """
    Group sorted eigenvalues using a bounded cluster diameter.

    Unlike transitive connected-component grouping, this method
    guarantees that the difference between the first and last
    eigenvalue in a group does not exceed tolerance.
    """

    groups = []

    if len(eigenvalues) == 0:
        return groups

    current_group = [0]
    first_value = eigenvalues[0]

    for index in range(1, len(eigenvalues)):

        # Compare with the first member, not only the previous member.
        # This prevents a chain of nearby eigenvalues from creating
        # a group whose total diameter exceeds the tolerance.
        if abs(eigenvalues[index] - first_value) <= tolerance:
            current_group.append(index)
        else:
            groups.append(current_group)
            current_group = [index]
            first_value = eigenvalues[index]

    groups.append(current_group)

    return groups


def simultaneous_diagonalize(
    matrix_a,
    matrix_b,
    tolerance=None,
    degeneracy_tolerance=None,
):
    """
    Simultaneously diagonalize two commuting Hermitian matrices.

    Parameters
    ----------
    matrix_a, matrix_b : array-like
        Finite square Hermitian matrices of identical dimensions.

    tolerance : float or None
        Relative tolerance for Hermiticity, commutation,
        reconstruction, and orthogonality checks.

    degeneracy_tolerance : float or None
        Absolute eigenvalue tolerance used to identify eigenspaces
        in which rotating the eigenvector basis is permitted.

        The default is based on machine precision and the scale
        of matrix A.

    Returns
    -------
    dict
        Common basis, diagonal matrices, reconstruction diagnostics,
        grouping information, and numerical verification status.

    Notes
    -----
    Numerical success means that the requested tolerances are
    satisfied. It is not a symbolic proof of exact commutation
    or exact simultaneous diagonalizability.
    """

    # Validate both input matrices.
    A = validate_eigenvalue_matrix(matrix_a, name="Matrix A")
    B = validate_eigenvalue_matrix(matrix_b, name="Matrix B")

    if A.shape != B.shape:
        raise ValueError(
            "Matrices A and B must have identical dimensions."
        )

    # Use a common complex dtype for conjugate-transpose operations.
    dtype = np.result_type(A.dtype, B.dtype, np.complex128)
    A = A.astype(dtype, copy=False)
    B = B.astype(dtype, copy=False)

    # Preserve the exact validated inputs. Final reconstruction
    # diagnostics must measure errors against these original matrices,
    # not against their Hermitian approximations.
    A_original = A.copy()
    B_original = B.copy()

    dimension = A.shape[0]
    eps = np.finfo(float).eps

    # Validate the requested relative tolerance.
    default_tolerance = eps * dimension * 100.0

    tolerance = validate_tolerance(
        tolerance,
        default_tolerance,
        name="tolerance",
    )

    # Calculate matrix scales without imposing an artificial
    # lower bound of one. This preserves scale-relative checks.
    scale_a = stable_matrix_spectral_norm(A)
    scale_b = stable_matrix_spectral_norm(B)

    # Normalize matrices before structural checks.
    # This also reduces the risk of overflow in matrix products.
    A_normalized = (
        A / scale_a if scale_a > 0.0 else np.zeros_like(A)
    )
    B_normalized = (
        B / scale_b if scale_b > 0.0 else np.zeros_like(B)
    )

    # Check Hermiticity using relative errors.
    hermitian_error_a = stable_matrix_spectral_norm(
        A_normalized - A_normalized.conj().T
    )
    hermitian_error_b = stable_matrix_spectral_norm(
        B_normalized - B_normalized.conj().T
    )

    if hermitian_error_a > tolerance:
        raise ValueError(
            "Matrix A is not Hermitian within tolerance."
        )

    if hermitian_error_b > tolerance:
        raise ValueError(
            "Matrix B is not Hermitian within tolerance."
        )

    # Remove only accepted numerical asymmetry.
    # Perform averaging in normalized coordinates so that adding
    # two large finite matrix entries cannot overflow unnecessarily.
    A_normalized = (
        A_normalized + A_normalized.conj().T
    ) * 0.5

    B_normalized = (
        B_normalized + B_normalized.conj().T
    ) * 0.5

    # Restore the original physical scales.
    A = A_normalized * scale_a
    B = B_normalized * scale_b

    # Calculate the commutator using normalized matrices.
    commutator_normalized = (
        A_normalized @ B_normalized
        - B_normalized @ A_normalized
    )

    normalized_commutator = stable_matrix_spectral_norm(
        commutator_normalized
    )

    # Recover the physical commutator only when its scale is safely
    # representable. Logarithms avoid overflowing during the check.
    # This check is deliberately conservative: if the scale product
    # itself is outside float64 range, the physical matrix is reported
    # as unavailable rather than risking intermediate overflow.
    import math

    max_float = np.finfo(float).max
    log_max_float = math.log(max_float)

    normalized_commutator_max = float(
        np.max(np.abs(commutator_normalized))
    )

    if normalized_commutator_max == 0.0:
        commutator = np.zeros_like(commutator_normalized)
        commutator_norm = 0.0
        commutator_representable = True

    elif scale_a == 0.0 or scale_b == 0.0:
        commutator = np.zeros_like(commutator_normalized)
        commutator_norm = 0.0
        commutator_representable = True

    else:
        log_scale_product = math.log(scale_a) + math.log(scale_b)

        log_largest_commutator_entry = (
            math.log(normalized_commutator_max)
            + log_scale_product
        )

        commutator_representable = (
            log_scale_product <= log_max_float
            and log_largest_commutator_entry <= log_max_float
        )

        if commutator_representable:
            physical_scale = math.exp(log_scale_product)
            commutator = commutator_normalized * physical_scale
            commutator_norm = stable_matrix_spectral_norm(commutator)
        else:
            commutator = None
            commutator_norm = np.inf

    if not np.isfinite(normalized_commutator):
        raise FloatingPointError(
            "Normalized commutator calculation failed."
        )

    if normalized_commutator > tolerance:
        raise ValueError(
            "Matrices do not commute within the selected tolerance."
        )

    # Diagonalize A using its Hermitian eigensolver.
    try:
        eigenvalues_a, eigenvectors_a = np.linalg.eigh(A)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "Hermitian eigensolver failed for matrix A."
        ) from error

    # Establish an independent eigenvalue-degeneracy threshold.
    eigenvalue_scale = max(
        scale_a,
        float(np.max(np.abs(eigenvalues_a))),
    )

    default_degeneracy_tolerance = (
        eps * dimension * 100.0 * eigenvalue_scale
    )

    degeneracy_tolerance = validate_tolerance(
        degeneracy_tolerance,
        default_degeneracy_tolerance,
        name="degeneracy_tolerance",
    )

    # Group eigenvalues without allowing unbounded transitive chains.
    groups = _group_degenerate_eigenvalues(
        eigenvalues_a,
        degeneracy_tolerance,
    )

    common_basis_columns = []
    eigenvalues_b = []
    group_diameters = []
    group_rotations = []

    for group in groups:

        # Extract the corresponding eigenvectors of A.
        basis_a = eigenvectors_a[:, group]

        group_values = eigenvalues_a[group]

        group_diameter = float(
            np.max(group_values) - np.min(group_values)
        )

        group_diameters.append(group_diameter)

        # A one-dimensional eigenspace needs no further rotation.
        if len(group) == 1:

            common_basis = basis_a

            # The corresponding B eigenvalue is the expectation
            # value in this normalized eigenvector.
            values_b = np.real(
                np.diag(basis_a.conj().T @ B @ basis_a)
            )

            group_rotations.append(False)

        else:

            # Restrict B to the candidate degenerate eigenspace.
            restricted_b = basis_a.conj().T @ B @ basis_a

            # Enforce Hermitian symmetry against roundoff.
            restricted_b = (
                restricted_b + restricted_b.conj().T
            ) / 2.0

            # Diagonalize B within this subspace.
            try:
                values_b, vectors_b = np.linalg.eigh(restricted_b)
            except np.linalg.LinAlgError as error:
                raise RuntimeError(
                    "Restricted Hermitian eigensolver failed."
                ) from error

            # Rotate the basis to diagonalize B within the group.
            common_basis = basis_a @ vectors_b

            # Measure whether the restricted eigenvectors actually
            # mix different directions in the original A-eigenbasis.
            #
            # Diagonal phase changes do not count as mixing.
            off_diagonal_rotation = (
                vectors_b
                - np.diag(np.diag(vectors_b))
            )

            rotation_magnitude = stable_matrix_spectral_norm(
                off_diagonal_rotation
            )

            group_rotations.append(
                bool(rotation_magnitude > tolerance)
            )

        common_basis_columns.append(common_basis)
        eigenvalues_b.extend(values_b.tolist())

    # Assemble the common basis and diagonal matrices.
    P = np.column_stack(common_basis_columns)

    D_A = np.diag(eigenvalues_a)
    D_B = np.diag(np.asarray(eigenvalues_b))

    P_inverse = P.conj().T

    # Reconstruct the input matrices.
    reconstructed_a = P @ D_A @ P_inverse
    reconstructed_b = P @ D_B @ P_inverse

    # Calculate relative reconstruction errors.
    # Compare against the original validated inputs, not the
    # symmetrized matrices used internally by the algorithm.
    reconstruction_difference_a = reconstructed_a - A_original
    reconstruction_difference_b = reconstructed_b - B_original

    reconstruction_error_a = stable_matrix_spectral_norm(
        reconstruction_difference_a
    )
    reconstruction_error_b = stable_matrix_spectral_norm(
        reconstruction_difference_b
    )

    normalized_error_a = _relative_matrix_error(
        reconstruction_difference_a,
        stable_matrix_spectral_norm(A_original),
    )
    normalized_error_b = _relative_matrix_error(
        reconstruction_difference_b,
        stable_matrix_spectral_norm(B_original),
    )

    # Verify that P is unitary.
    orthogonality_error = stable_matrix_spectral_norm(
        P.conj().T @ P - np.eye(dimension)
    )

    # Check whether all numerical verification conditions pass.
    reconstruction_valid = (
        normalized_error_a <= tolerance
        and normalized_error_b <= tolerance
    )

    orthogonality_valid = orthogonality_error <= tolerance

    is_valid = (
        reconstruction_valid
        and orthogonality_valid
        and normalized_commutator <= tolerance
    )

    return {
        "is_simultaneously_diagonalizable": bool(is_valid),
        "common_eigenvectors": P,
        "P": P,
        "P_inverse": P_inverse,
        "D_A": D_A,
        "D_B": D_B,
        "eigenvalues_A": eigenvalues_a,
        "eigenvalues_B": np.asarray(eigenvalues_b),
        "degenerate_eigenspace_groups": groups,
        "degeneracy_group_diameters": group_diameters,
        "group_basis_rotations": group_rotations,
        "commutator": commutator,
        "commutator_norm": commutator_norm,
        "commutator_representable": commutator_representable,
        "normalized_commutator": normalized_commutator,
        "hermitian_error_A": hermitian_error_a,
        "hermitian_error_B": hermitian_error_b,
        "reconstructed_A": reconstructed_a,
        "reconstructed_B": reconstructed_b,
        "reconstruction_error_A": reconstruction_error_a,
        "reconstruction_error_B": reconstruction_error_b,
        "normalized_reconstruction_error_A": normalized_error_a,
        "normalized_reconstruction_error_B": normalized_error_b,
        "orthogonality_error": orthogonality_error,
        "reconstruction_valid": reconstruction_valid,
        "orthogonality_valid": orthogonality_valid,
        "tolerance": tolerance,
        "degeneracy_tolerance": degeneracy_tolerance,
    }
