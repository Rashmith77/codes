# Linear Algebra Implementation Inspection

This document records the current public implementations used to design the scientific experiment pipeline.

## fundamental_subspaces

```python
def fundamental_subspaces(matrix, tolerance=None):
    """
    Calculate all three fundamental subspace bases.

    Returns a dictionary containing:
    - Column-space basis.
    - Row-space basis.
    - Null-space basis.
    - Their dimensions.
    """

    A = validate_matrix(matrix)

    column_basis = column_space_basis(A, tolerance)
    row_basis = row_space_basis(A, tolerance)
    null_basis = null_space_basis(A, tolerance)

    return {
        "column_space_basis": column_basis,
        "row_space_basis": row_basis,
        "null_space_basis": null_basis,
        "column_space_dimension": column_basis.shape[1],
        "row_space_dimension": row_basis.shape[0],
        "null_space_dimension": null_basis.shape[1],
    }

```

## gaussian_elimination

```python
def gaussian_elimination(A, b, tolerance=None):
    """
    Solve A x = b using Gaussian elimination.

    Parameters
    ----------
    A : array-like
        Square coefficient matrix.
    b : array-like
        Right-hand-side vector.
    tolerance : float or None
        Absolute pivot tolerance.

    Returns
    -------
    dict
        Solution, upper triangular matrix, transformed RHS,
        residual vector, and residual norm.
    """

    A = validate_matrix(A, square=True).copy()
    b = np.asarray(b)

    if b.ndim != 1:
        raise ValueError("b must be a one-dimensional vector.")

    if b.size != A.shape[0]:
        raise ValueError("A and b dimensions are incompatible.")

    if b.dtype.kind not in "iufc":
        raise ValueError("b must contain numeric values.")

    if not np.all(np.isfinite(b)):
        raise ValueError("b must contain finite values.")

    dtype = np.result_type(A.dtype, b.dtype, np.float64)
    A = A.astype(dtype)
    b = b.astype(dtype)

    # Preserve the original system for residual verification.
    A_original = A.copy()
    b_original = b.copy()

    n = A.shape[0]

    # Calculate a scale-aware default pivot tolerance.
    # The threshold adapts to the magnitude of the coefficient matrix.
    if tolerance is None:
        matrix_scale = float(np.max(np.abs(A)))
        default_tolerance = (
            np.finfo(float).eps * n * matrix_scale
        )
    else:
        default_tolerance = None

    # Apply the shared validation rules to the tolerance.
    tol = validate_tolerance(
        tolerance,
        default_tolerance=default_tolerance,
    )

    # Forward elimination with partial pivoting.
    for column in range(n):

        # Find the largest available pivot in this column.
        pivot_row = column + np.argmax(
            np.abs(A[column:, column])
        )

        if abs(A[pivot_row, column]) <= tol:
            raise np.linalg.LinAlgError(
                "Matrix is singular or numerically singular."
            )

        # Swap rows in both A and b.
        if pivot_row != column:
            A[[column, pivot_row]] = A[[pivot_row, column]]
            b[[column, pivot_row]] = b[[pivot_row, column]]

        pivot = A[column, column]

        # Eliminate entries below the pivot.
        for row in range(column + 1, n):
            factor = A[row, column] / pivot

            A[row, column:] -= factor * A[column, column:]
            b[row] -= factor * b[column]

            A[row, column] = 0.0

    # Back substitution.
    x = np.zeros(n, dtype=dtype)

    for row in range(n - 1, -1, -1):
        remaining = np.dot(A[row, row + 1:], x[row + 1:])

        x[row] = (
            b[row] - remaining
        ) / A[row, row]

    # Evaluate the solution against the original system and quantify
    # its normwise backward error.
    diagnostics = analyze_linear_system_residual(A_original, x, b_original)

    return {
        "solution": x,
        "upper_triangular_matrix": A,
        "transformed_rhs": b,
        "residual": diagnostics["residual"],
        "residual_norm": diagnostics["residual_norm"],
        "matrix_norm_2": diagnostics["matrix_norm_2"],
        "solution_norm_2": diagnostics["solution_norm_2"],
        "rhs_norm_2": diagnostics["rhs_norm_2"],
        "backward_error": diagnostics["backward_error"],
    }

```

## gauss_jordan

```python
def gauss_jordan(A, b, tolerance=None):
    """
    Solve a square system A x = b using Gauss-Jordan elimination.

    Returns
    -------
    dict
        Solution, reduced augmented matrix, and residual information.
    """

    A = validate_matrix(A, square=True).copy()
    b = np.asarray(b)

    if b.ndim != 1:
        raise ValueError("b must be a one-dimensional vector.")

    if b.size != A.shape[0]:
        raise ValueError("A and b dimensions are incompatible.")

    if b.dtype.kind not in "iufc":
        raise ValueError("b must contain numeric values.")

    if not np.all(np.isfinite(b)):
        raise ValueError("b must contain finite values.")

    dtype = np.result_type(A.dtype, b.dtype, np.float64)
    A = A.astype(dtype)
    b = b.astype(dtype)

    A_original = A.copy()
    b_original = b.copy()

    n = A.shape[0]

    # Calculate a scale-aware default pivot tolerance.
    # The threshold adapts to the magnitude of the coefficient matrix.
    if tolerance is None:
        matrix_scale = float(np.max(np.abs(A)))
        default_tolerance = (
            np.finfo(float).eps * n * matrix_scale
        )
    else:
        default_tolerance = None

    # Apply the shared validation rules to the tolerance.
    tol = validate_tolerance(
        tolerance,
        default_tolerance=default_tolerance,
    )

    # Construct the augmented matrix [A | b].
    augmented = np.column_stack((A, b))

    # Gauss-Jordan elimination.
    for column in range(n):

        # Select the largest available pivot.
        pivot_row = column + np.argmax(
            np.abs(augmented[column:, column])
        )

        if abs(augmented[pivot_row, column]) <= tol:
            raise np.linalg.LinAlgError(
                "Matrix is singular or numerically singular."
            )

        # Swap the selected pivot row into position.
        if pivot_row != column:
            augmented[[column, pivot_row]] = (
                augmented[[pivot_row, column]]
            )

        # Normalize the pivot row.
        augmented[column, :] /= augmented[column, column]

        # Eliminate the pivot column from every other row.
        for row in range(n):

            if row == column:
                continue

            factor = augmented[row, column]

            augmented[row, :] -= factor * augmented[column, :]

            augmented[row, column] = 0.0

        # Restore the exact mathematical pivot value.
        augmented[column, column] = 1.0

    # Extract the solution from the augmented matrix.
    solution = augmented[:, -1].copy()

    # Evaluate the solution against the original system and quantify
    # its normwise backward error.
    diagnostics = analyze_linear_system_residual(
        A_original, solution, b_original
    )

    return {
        "solution": solution,
        "reduced_augmented_matrix": augmented,
        "residual": diagnostics["residual"],
        "residual_norm": diagnostics["residual_norm"],
        "matrix_norm_2": diagnostics["matrix_norm_2"],
        "solution_norm_2": diagnostics["solution_norm_2"],
        "rhs_norm_2": diagnostics["rhs_norm_2"],
        "backward_error": diagnostics["backward_error"],
    }

```

## lu_decomposition

```python
def lu_decomposition(matrix, tolerance=None):
    """
    Calculate the LU factorization with partial pivoting.

    Parameters
    ----------
    matrix : array-like
        Square coefficient matrix.
    tolerance : float or None
        Absolute pivot tolerance.

    Returns
    -------
    dict
        Permutation matrix P, lower triangular matrix L,
        upper triangular matrix U, and pivot information.
    """

    A = validate_matrix(matrix, square=True).copy()

    # Preserve floating-point or complex arithmetic.
    A = A.astype(np.result_type(A.dtype, np.float64))

    n = A.shape[0]

    # Initialize the three factorization matrices.
    U = A.copy()
    L = np.eye(n, dtype=A.dtype)
    P = np.eye(n, dtype=A.dtype)

    # Determine the numerical pivot threshold.
    # Calculate a scale-aware default pivot tolerance.
    # The threshold adapts to the magnitude of the coefficient matrix.
    if tolerance is None:
        matrix_scale = float(np.max(np.abs(A)))
        default_tolerance = (
            np.finfo(float).eps * n * matrix_scale
        )
    else:
        default_tolerance = None

    # Apply the shared validation rules to the tolerance.
    tol = validate_tolerance(
        tolerance,
        default_tolerance=default_tolerance,
    )

    # Doolittle LU elimination with partial pivoting.
    for column in range(n):

        # Choose the largest available pivot.
        pivot_row = column + np.argmax(
            np.abs(U[column:, column])
        )

        if abs(U[pivot_row, column]) <= tol:
            raise np.linalg.LinAlgError(
                "Matrix is singular or numerically singular."
            )

        # Apply row exchanges consistently to P, L and U.
        if pivot_row != column:

            U[[column, pivot_row], :] = (
                U[[pivot_row, column], :]
            )

            P[[column, pivot_row], :] = (
                P[[pivot_row, column], :]
            )

            # Only previously calculated columns of L are swapped.
            # These entries store the elimination multipliers.
            if column > 0:
                L[[column, pivot_row], :column] = (
                    L[[pivot_row, column], :column]
                )

        # Eliminate entries below the current pivot.
        for row in range(column + 1, n):

            factor = U[row, column] / U[column, column]

            L[row, column] = factor

            U[row, column:] -= factor * U[column, column:]

            U[row, column] = 0.0

    return {
        "P": P,
        "L": L,
        "U": U,
    }

```

## eigenvalue_decomposition

```python
def eigenvalue_decomposition(matrix, hermitian=None):
    """
    Calculate eigenvalues, eigenvectors, and eigenpair residuals.

    Parameters
    ----------
    matrix : array-like
        A finite, square numerical matrix.

    hermitian : bool or None, optional
        True  : explicitly use the Hermitian eigensolver.
        False : explicitly use the general eigensolver.
        None  : automatically detect Hermitian structure.

    Returns
    -------
    dict
        Eigenvalues, eigenvectors, solver information, and residuals.

    Notes
    -----
    NumPy stores eigenvectors as columns.

    The i-th eigenpair is therefore:

        eigenvalues[i]
        eigenvectors[:, i]

    The normalized residual is:

        ||A v - lambda v||_2
        ---------------------
        (||A||_2 + |lambda|) ||v||_2
    """

    # Validate that the input is a finite square numerical matrix.
    A = validate_eigenvalue_matrix(matrix)

    # Validate the solver-selection option.
    if hermitian is not None and not isinstance(
        hermitian, (bool, np.bool_)
    ):
        raise ValueError("hermitian must be True, False, or None.")

    # Determine whether the matrix satisfies A = A†.
    is_hermitian = np.allclose(A, A.conj().T)

    if hermitian is True and not is_hermitian:
        raise ValueError(
            "The matrix is not Hermitian within NumPy's default "
            "comparison tolerance."
        )

    # Automatically use the specialized solver for Hermitian matrices.
    use_hermitian_solver = (
        is_hermitian if hermitian is None else hermitian
    )

    try:
        if use_hermitian_solver:
            # eigh exploits Hermitian structure and returns real eigenvalues.
            eigenvalues, eigenvectors = np.linalg.eigh(A)
            solver_used = "hermitian"

        else:
            # eig handles general real and complex square matrices.
            eigenvalues, eigenvectors = np.linalg.eig(A)
            solver_used = "general"

    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "The numerical eigensolver failed to converge."
        ) from error

    # Ensure the solver returned finite numerical results.
    if not (
        np.all(np.isfinite(eigenvalues))
        and np.all(np.isfinite(eigenvectors))
    ):
        raise FloatingPointError(
            "The eigensolver produced non-finite results."
        )

    # Calculate the largest matrix entry once. We use it to scale
    # each eigenpair calculation and avoid overflow in the normalized
    # residual denominator.
    matrix_scale = float(np.max(np.abs(A)))

    residuals = []
    residual_norms = []
    normalized_residuals = []

    for index, eigenvalue in enumerate(eigenvalues):

        # NumPy stores each eigenvector in a column.
        eigenvector = eigenvectors[:, index]

        vector_norm = stable_vector_norm(eigenvector)

        # Scale the matrix and eigenvalue by their largest magnitude.
        # This leaves the normalized residual mathematically unchanged.
        scale = max(matrix_scale, float(abs(eigenvalue)))

        if scale == 0.0:
            # This is the zero-matrix eigenpair.
            residual = np.zeros_like(eigenvector)
            residual_norm = 0.0
            normalized_residual = 0.0

        else:
            scaled_matrix = A / scale
            scaled_eigenvalue = eigenvalue / scale

            # Calculate the eigenpair residual in scaled coordinates.
            scaled_residual = (
                scaled_matrix @ eigenvector
                - scaled_eigenvalue * eigenvector
            )

            if not np.all(np.isfinite(scaled_residual)):
                raise FloatingPointError(
                    "Scaled eigenpair residual calculation failed."
                )

            scaled_residual_norm = stable_vector_norm(
                scaled_residual
            )

            # The scaled denominator remains in a safe numerical range.
            scaled_matrix_norm = stable_matrix_spectral_norm(
                scaled_matrix
            )

            denominator = (
                scaled_matrix_norm + abs(scaled_eigenvalue)
            ) * vector_norm

            if denominator == 0.0:
                normalized_residual = scaled_residual_norm
            else:
                normalized_residual = (
                    scaled_residual_norm / denominator
                )

            # Convert the residual back to the original matrix scale.
            # A non-representable residual is reported rather than hidden.
            with np.errstate(over="ignore", invalid="ignore"):
                residual = scaled_residual * scale

            if not np.all(np.isfinite(residual)):
                raise FloatingPointError(
                    "Eigenpair residual exceeds the floating-point range."
                )

            residual_norm = stable_vector_norm(residual)

        residuals.append(residual)
        residual_norms.append(residual_norm)
        normalized_residuals.append(normalized_residual)

    return {
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "solver_used": solver_used,
        "is_hermitian": is_hermitian,
        "residuals": np.asarray(residuals),
        "residual_norms": np.asarray(residual_norms),
        "normalized_residuals": np.asarray(normalized_residuals),
    }

```

## eigenspace_basis

```python
def eigenspace_basis(matrix, eigenvalue, tolerance=None):
    """
    Calculate a numerical basis for the eigenspace of an eigenvalue.

    Parameters
    ----------
    matrix : array-like
        Finite square matrix.

    eigenvalue : real or complex scalar
        Eigenvalue whose eigenspace is required.

    tolerance : float or None
        Singular-value threshold. If None, a scale-aware default
        is calculated.

    Returns
    -------
    dict
        Basis vectors, geometric multiplicity, singular values,
        and the tolerance used.

    Notes
    -----
    The numerical eigenspace is determined by singular values
    smaller than or equal to the selected threshold.

    Its dimension is therefore tolerance-dependent.
    """

    # Validate the input matrix.
    A = validate_eigenvalue_matrix(matrix)

    # An eigenvalue must be a finite real or complex scalar.
    if (
        isinstance(eigenvalue, (bool, np.bool_))
        or not isinstance(eigenvalue, numbers.Number)
        or not np.isfinite(eigenvalue)
    ):
        raise ValueError("eigenvalue must be a finite numerical scalar.")

    eigenvalue = complex(eigenvalue)

    # Construct A - lambda*I.
    shifted_matrix = A.astype(
        np.result_type(A.dtype, np.complex128), copy=False
    ) - eigenvalue * np.eye(A.shape[0])

    # Full SVD is required so that all right-null-space directions
    # are available, including when the matrix is rank deficient.
    try:
        _, singular_values, Vh = np.linalg.svd(
            shifted_matrix,
            full_matrices=True,
        )
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "SVD failed while calculating the eigenspace."
        ) from error

    # Use the largest singular value to define a scale-aware threshold.
        # The tolerance must be scaled using the original matrix,
    # not the shifted matrix A - lambda*I.
    #
    # Otherwise, an approximate eigenvalue can make the shifted
    # matrix extremely small and produce an unrealistically tiny
    # numerical-rank threshold.
    original_matrix_norm = stable_matrix_spectral_norm(A)

    eigenvalue_scale = max(
        original_matrix_norm,
        abs(eigenvalue),
    )

    default_tolerance = (
        np.finfo(float).eps
        * max(A.shape)
        * eigenvalue_scale
    )
    tolerance = validate_tolerance(
        tolerance,
        default_tolerance,
        name="tolerance",
    )

    # Count singular values that are numerically nonzero.
    numerical_rank = int(np.count_nonzero(
        singular_values > tolerance
    ))

    # The remaining right singular vectors span the numerical null space.
    basis = Vh[numerical_rank:, :].conj().T

    return {
        "eigenvalue": eigenvalue,
        "basis": basis,
        "geometric_multiplicity": basis.shape[1],
        "numerical_rank": numerical_rank,
        "singular_values": singular_values,
        "tolerance": tolerance,
        "shifted_matrix": shifted_matrix,
    }

```

## analyze_eigenvalue_multiplicities

```python
def analyze_eigenvalue_multiplicities(
    matrix,
    tolerance=None,
    eigenspace_tolerance=None,
):
    """
    Estimate algebraic and geometric eigenvalue multiplicities.

    Parameters
    ----------
    matrix : array-like
        Finite square numerical matrix.

    tolerance : float or None
        Absolute tolerance used to cluster numerical eigenvalues.

    eigenspace_tolerance : float or None
        Singular-value tolerance used to calculate eigenspace
        dimensions and distinguish repeated from near-degenerate
        eigenvalues.

    Returns
    -------
    dict
        Numerical eigenvalue clusters, estimated multiplicities,
        eigenspace information, and degeneracy classifications.

    Notes
    -----
    A cluster containing multiple eigenvalues is classified as
    degenerate only when its diameter is no greater than the
    eigenspace-resolution tolerance.

    Otherwise, it is classified as near-degenerate. Its geometric
    multiplicity is returned as None because the cluster has not
    been established as one repeated eigenvalue.

    These are numerical classifications, not symbolic proofs
    of exact algebraic multiplicity.
    """

    # Validate the original matrix before performing any analysis.
    A = validate_eigenvalue_matrix(matrix)

    # Calculate eigenvalues using the existing eigensolver.
    result = eigenvalue_decomposition(A)

    eigenvalues = result["eigenvalues"]
    dimension = A.shape[0]

    # Obtain a stable scale for the original matrix.
    matrix_scale = stable_matrix_spectral_norm(A)

    eigenvalue_scale = float(
        np.max(np.abs(eigenvalues))
    )

    # Use the matrix and eigenvalue scales to establish
    # a meaningful numerical-resolution threshold.
    numerical_scale = max(
        matrix_scale,
        eigenvalue_scale,
    )

    machine_tolerance = (
        np.finfo(float).eps
        * dimension
        * numerical_scale
    )

    # The clustering tolerance controls grouping only.
    tolerance = validate_tolerance(
        tolerance,
        machine_tolerance,
        name="tolerance",
    )

    # The eigenspace tolerance controls numerical nullity
    # and the repeated-versus-near-degenerate decision.
    eigenspace_tolerance = validate_tolerance(
        eigenspace_tolerance,
        machine_tolerance,
        name="eigenspace_tolerance",
    )

    # Group eigenvalues using the clustering tolerance.
    clusters = _cluster_eigenvalues(
        eigenvalues,
        tolerance,
    )

    records = []

    for cluster in clusters:

        cluster_array = np.asarray(cluster, dtype=complex)

        # Calculate the maximum pairwise distance in this cluster.
        # This is important because connected-component clustering
        # can create clusters with a diameter larger than tolerance.
        cluster_diameter = float(
            max(
                (
                    abs(cluster_array[i] - cluster_array[j])
                    for i in range(len(cluster_array))
                    for j in range(i + 1, len(cluster_array))
                ),
                default=0.0,
            )
        )

        algebraic_multiplicity = len(cluster_array)

        # The mean is used only as a representative for reporting.
        representative = complex(np.mean(cluster_array))

        # A singleton is a simple numerical eigenvalue.
        # A multiple cluster is repeated only when its entire
        # diameter is within the eigenspace-resolution tolerance.
        is_numerically_repeated = (
            algebraic_multiplicity > 1
            and cluster_diameter <= eigenspace_tolerance
        )

        is_near_degenerate = (
            algebraic_multiplicity > 1
            and not is_numerically_repeated
        )

        # Do not calculate an eigenspace for the mean of distinct
        # nearby eigenvalues. Such a calculation would not describe
        # the eigenspace of a genuine eigenvalue.
        if is_near_degenerate:

            geometric_multiplicity = None
            basis = None
            actual_eigenspace_tolerance = None
            multiplicity_consistent = None
            geometric_status = "unresolved_near_degeneracy"

        else:

            # For a singleton or numerically repeated cluster,
            # calculate the eigenspace of its representative.
            space = eigenspace_basis(
                A,
                representative,
                tolerance=eigenspace_tolerance,
            )

            geometric_multiplicity = space[
                "geometric_multiplicity"
            ]

            basis = space["basis"]

            actual_eigenspace_tolerance = space["tolerance"]

            # The geometric multiplicity must be between one
            # and the estimated algebraic multiplicity.
            multiplicity_consistent = (
                1 <= geometric_multiplicity
                <= algebraic_multiplicity
            )

            geometric_status = (
                "consistent"
                if multiplicity_consistent
                else "inconsistent_numerical_estimate"
            )

        records.append({
            "eigenvalue": representative,
            "cluster_eigenvalues": cluster_array,
            "cluster_diameter": cluster_diameter,
            "algebraic_multiplicity": algebraic_multiplicity,
            "geometric_multiplicity": geometric_multiplicity,
            "eigenspace_basis": basis,
            "eigenspace_tolerance": actual_eigenspace_tolerance,
            "geometric_multiplicity_status": geometric_status,
            "multiplicity_consistent": multiplicity_consistent,
            "is_degenerate": is_numerically_repeated,
            "is_near_degenerate": is_near_degenerate,
        })

    return {
        "eigenvalues": eigenvalues,
        "records": records,
        "clustering_tolerance": tolerance,
        "eigenspace_tolerance": eigenspace_tolerance,
        "number_of_distinct_eigenvalues": len(records),
        "is_degenerate": any(
            record["is_degenerate"]
            for record in records
        ),
        "has_near_degeneracy": any(
            record["is_near_degenerate"]
            for record in records
        ),
        "all_multiplicities_consistent": all(
            record["multiplicity_consistent"] is True
            for record in records
        ),
    }

```

## diagonalize_matrix

```python
def diagonalize_matrix(
    matrix,
    tolerance=None,
    hermitian=None,
    reconstruction_tolerance=None,
):
    """
    Attempt a numerically verified diagonalization of a matrix.

    Parameters
    ----------
    matrix : array-like
        Finite square numerical matrix.

    tolerance : float or None
        Singular-value threshold used to determine the numerical
        rank of the eigenvector matrix P.

    hermitian : bool or None
        Solver selection passed to eigenvalue_decomposition.

    reconstruction_tolerance : float or None
        Maximum accepted normalized reconstruction error and
        normalized eigenvector-matrix residual.

    Returns
    -------
    dict
        Numerical diagonalization result and diagnostic information.

    Notes
    -----
    Numerical diagonalizability is not an exact symbolic property.
    It depends on floating-point precision and the selected tolerances.

    The eigenvector matrix condition number indicates sensitivity:
    a large value means small numerical errors can produce large
    changes in the computed eigenvector coordinates.
    """

    # Use the common eigenvalue validation routine so that this
    # module follows the same input rules as the eigensolver.
    A = validate_eigenvalue_matrix(matrix)

    # Obtain eigenvalues and right eigenvectors.
    eigen_result = eigenvalue_decomposition(
        A,
        hermitian=hermitian,
    )

    eigenvalues = eigen_result["eigenvalues"]
    eigenvectors = eigen_result["eigenvectors"]

    # Eigenvectors are stored as columns.
    P = eigenvectors
    D = np.diag(eigenvalues)

    matrix_size = A.shape[0]

    # Compute singular values to assess numerical independence.
    try:
        singular_values = np.linalg.svd(
            P,
            compute_uv=False,
        )
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "SVD failed while checking eigenvector independence."
        ) from error

    largest_singular_value = float(singular_values[0])
    smallest_singular_value = float(singular_values[-1])

    # Standard floating-point numerical-rank threshold.
    default_rank_tolerance = (
        np.finfo(float).eps
        * max(P.shape)
        * largest_singular_value
    )

    rank_tolerance = validate_tolerance(
        tolerance,
        default_rank_tolerance,
        name="tolerance",
    )

    # Reconstruction and eigenpair accuracy have a separate
    # tolerance; they must not be confused with the rank threshold.
    default_reconstruction_tolerance = (
        np.finfo(float).eps * matrix_size * 1000.0
    )

    reconstruction_tolerance = validate_tolerance(
        reconstruction_tolerance,
        default_reconstruction_tolerance,
        name="reconstruction_tolerance",
    )

    numerical_rank = int(
        np.count_nonzero(singular_values > rank_tolerance)
    )

    condition_number = _safe_condition_number(
        largest_singular_value,
        smallest_singular_value,
    )

    # If the eigenvectors are numerically dependent, no reliable
    # inverse or diagonalization can be constructed.
    if numerical_rank < matrix_size:
        return {
            "is_diagonalizable": False,
            "has_full_numerical_rank": False,
            "reconstruction_valid": False,
            "eigenpair_residual_valid": False,
            "reason": (
                "The eigenvector matrix does not have full "
                "numerical rank under the selected tolerance."
            ),
            "eigenvalues": eigenvalues,
            "eigenvectors": eigenvectors,
            "P": P,
            "D": D,
            "P_inverse": None,
            "reconstructed_matrix": None,
            "numerical_rank": numerical_rank,
            "singular_values": singular_values,
            "tolerance": rank_tolerance,
            "reconstruction_tolerance": reconstruction_tolerance,
            "condition_number": condition_number,
            "is_ill_conditioned": not np.isfinite(condition_number)
            or condition_number > 1.0 / np.sqrt(np.finfo(float).eps),
            "eigenpair_residual": None,
            "eigenpair_residual_norm": None,
            "normalized_eigenpair_residual": None,
            "reconstruction_error": None,
            "normalized_reconstruction_error": None,
        }

    # Invert the eigenvector matrix.
    try:
        P_inverse = np.linalg.inv(P)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "Eigenvector matrix inversion failed."
        ) from error

    if not np.all(np.isfinite(P_inverse)):
        raise FloatingPointError(
            "Eigenvector matrix inversion produced non-finite values."
        )

    # Construct the diagonalization.
    try:
        reconstructed_matrix = P @ D @ P_inverse
    except (FloatingPointError, ValueError) as error:
        raise RuntimeError(
            "Matrix reconstruction failed."
        ) from error

    if not np.all(np.isfinite(reconstructed_matrix)):
        raise FloatingPointError(
            "Matrix reconstruction produced non-finite values."
        )

    # Verify A = P D P_inverse.
    reconstruction_difference = reconstructed_matrix - A

    reconstruction_error = stable_matrix_spectral_norm(
        reconstruction_difference
    )

    original_matrix_norm = stable_matrix_spectral_norm(A)

    normalized_reconstruction_error = _relative_error(
        reconstruction_error,
        original_matrix_norm,
    )

    # Independently verify the matrix eigenvector equation:
    #
    #                 A P = P D
    #
    # This checks all eigenvectors together rather than relying
    # only on individual residuals returned by the eigensolver.
    eigenpair_residual = A @ P - P @ D

    if not np.all(np.isfinite(eigenpair_residual)):
        raise FloatingPointError(
            "Eigenvector matrix residual calculation overflowed."
        )

    eigenpair_residual_norm = stable_matrix_spectral_norm(
        eigenpair_residual
    )

    # Normalize using the scales of A, D and P. Dividing the
    # matrix residual by the largest scale first reduces the
    # risk of overflow in the normalization denominator.
    matrix_scale = max(
        original_matrix_norm,
        stable_matrix_spectral_norm(D),
    )

    eigenvector_norm = stable_matrix_spectral_norm(P)

    if matrix_scale == 0.0 or eigenvector_norm == 0.0:
        normalized_eigenpair_residual = float(
            eigenpair_residual_norm
        )
    else:
        normalized_eigenpair_residual = float(
            (eigenpair_residual_norm / matrix_scale)
            / eigenvector_norm
        )

    reconstruction_valid = (
        np.isfinite(normalized_reconstruction_error)
        and normalized_reconstruction_error
        <= reconstruction_tolerance
    )

    eigenpair_residual_valid = (
        np.isfinite(normalized_eigenpair_residual)
        and normalized_eigenpair_residual
        <= reconstruction_tolerance
    )

    has_full_numerical_rank = numerical_rank == matrix_size

    # Overall acceptance requires full numerical rank and
    # independently verified eigenpair and reconstruction accuracy.
    is_diagonalizable = (
        has_full_numerical_rank
        and reconstruction_valid
        and eigenpair_residual_valid
    )

    if is_diagonalizable:
        reason = (
            "The eigenvector matrix has full numerical rank and "
            "both eigenpair and reconstruction checks passed."
        )
    elif not eigenpair_residual_valid:
        reason = (
            "The eigenvector matrix has full numerical rank, "
            "but the eigenpair residual exceeds the tolerance."
        )
    else:
        reason = (
            "The eigenvector matrix has full numerical rank, "
            "but reconstruction accuracy is insufficient."
        )

    return {
        "is_diagonalizable": is_diagonalizable,
        "has_full_numerical_rank": has_full_numerical_rank,
        "reconstruction_valid": reconstruction_valid,
        "eigenpair_residual_valid": eigenpair_residual_valid,
        "reason": reason,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "P": P,
        "D": D,
        "P_inverse": P_inverse,
        "reconstructed_matrix": reconstructed_matrix,
        "numerical_rank": numerical_rank,
        "singular_values": singular_values,
        "tolerance": rank_tolerance,
        "reconstruction_tolerance": reconstruction_tolerance,
        "condition_number": condition_number,
        "is_ill_conditioned": (
            not np.isfinite(condition_number)
            or condition_number
            > 1.0 / np.sqrt(np.finfo(float).eps)
        ),
        "eigenpair_residual": eigenpair_residual,
        "eigenpair_residual_norm": eigenpair_residual_norm,
        "normalized_eigenpair_residual": (
            normalized_eigenpair_residual
        ),
        "reconstruction_error": reconstruction_error,
        "normalized_reconstruction_error": (
            normalized_reconstruction_error
        ),
    }

```

## simultaneous_diagonalize

```python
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

```

## qr_decomposition

```python
def qr_decomposition(matrix, mode="reduced"):
    """
    Compute QR decomposition using Householder transformations.

    Parameters
    ----------
    matrix : array-like
        Finite real or complex matrix.

    mode : str
        "reduced" or "complete".

    Returns
    -------
    dict
        Decomposition factors and numerical diagnostics.
    """

    A = validate_matrix(matrix)

    # Translate our public API into SciPy's accepted mode names.
    scipy_mode = {
        "reduced": "economic",
        "complete": "full",
    }.get(mode)

    if scipy_mode is None:
        raise ValueError(
            "mode must be 'reduced' or 'complete'."
        )

    try:
        # Householder transformations provide a numerically
        # stable way to construct an orthonormal basis.
        Q, R = qr(A, mode=scipy_mode)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "QR decomposition failed."
        ) from error

    reconstructed = Q @ R

    reconstruction_error = stable_matrix_spectral_norm(
        reconstructed - A
    )

    matrix_scale = stable_matrix_spectral_norm(A)

    if matrix_scale == 0.0:
        normalized_reconstruction_error = reconstruction_error
    else:
        normalized_reconstruction_error = (
            reconstruction_error / matrix_scale
        )

    # For both reduced and complete QR, Q must have orthonormal columns.
    orthogonality_error = stable_matrix_spectral_norm(
        Q.conj().T @ Q - np.eye(Q.shape[1])
    )

    return {
        "Q": Q,
        "R": R,
        "mode": mode,
        "reconstructed_matrix": reconstructed,
        "reconstruction_error": reconstruction_error,
        "normalized_reconstruction_error": (
            normalized_reconstruction_error
        ),
        "orthogonality_error": orthogonality_error,
    }

```

## cholesky_decomposition

```python
def cholesky_decomposition(matrix, tolerance=None):
    """Factor a Hermitian positive-definite matrix as A = L @ L.conj().T."""
    A = validate_matrix(matrix, square=True)
    n = A.shape[0]

    tolerance = validate_tolerance(
        tolerance,
        np.finfo(float).eps * n * 100,
    )

    # Normalize before symmetry checks and factorization. This avoids
    # overflow in A + A† and makes the symmetry test scale invariant.
    scale = float(np.max(np.abs(A)))
    if scale == 0.0:
        raise ValueError("Matrix must be positive definite.")

    B = A / scale
    hermitian_error = stable_matrix_spectral_norm(B - B.conj().T)

    if hermitian_error > tolerance * stable_matrix_spectral_norm(B):
        raise ValueError("Matrix must be Hermitian.")

    # Symmetrize only the normalized matrix after accepting its error.
    B_hermitian = (B + B.conj().T) / 2

    try:
        L_normalized = np.linalg.cholesky(B_hermitian)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Matrix must be positive definite for Cholesky decomposition."
        ) from error

    # Restore the factor scale: A = scale * B, hence
    # L = sqrt(scale) * L_normalized.
    L = np.sqrt(scale) * L_normalized
    reconstructed = L @ L.conj().T

    # Evaluate reconstruction error in normalized coordinates.
    normalized_reconstruction = L_normalized @ L_normalized.conj().T
    normalized_error = stable_matrix_spectral_norm(
        normalized_reconstruction - B_hermitian
    )
    reconstruction_error = scale * normalized_error

    return {
        "L": L,
        "reconstructed_matrix": reconstructed,
        "hermitian_error": scale * hermitian_error,
        "reconstruction_error": reconstruction_error,
        "is_positive_definite": True,
    }

```

## svd_decomposition

```python
def svd_decomposition(matrix, full_matrices=False):
    """
    Compute the singular value decomposition.

    Parameters
    ----------
    matrix : array-like
        Finite real or complex matrix.

    full_matrices : bool
        If False, calculate reduced SVD.
        If True, calculate full SVD.

    Returns
    -------
    dict
        U, singular values, Vh, reconstruction and diagnostics.
    """

    A = validate_matrix(matrix)

    if not isinstance(full_matrices, (bool, np.bool_)):
        raise ValueError("full_matrices must be boolean.")

    try:
        U, singular_values, Vh = np.linalg.svd(
            A,
            full_matrices=full_matrices,
        )
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "SVD failed to converge."
        ) from error

    # Construct the rectangular diagonal singular-value matrix.
    Sigma = np.zeros(
        (U.shape[1], Vh.shape[0]),
        dtype=A.dtype,
    )

    diagonal_size = len(singular_values)

    Sigma[
        np.arange(diagonal_size),
        np.arange(diagonal_size),
    ] = singular_values

    # Reconstruct the original matrix.
    reconstructed = U @ Sigma @ Vh

    reconstruction_error = stable_matrix_spectral_norm(
        reconstructed - A
    )

    matrix_scale = stable_matrix_spectral_norm(A)

    if matrix_scale == 0.0:
        normalized_reconstruction_error = reconstruction_error
    else:
        normalized_reconstruction_error = (
            reconstruction_error / matrix_scale
        )

    # Verify orthonormality of the singular-vector bases.
    left_orthogonality_error = stable_matrix_spectral_norm(
        U.conj().T @ U - np.eye(U.shape[1])
    )

    right_orthogonality_error = stable_matrix_spectral_norm(
        Vh @ Vh.conj().T - np.eye(Vh.shape[0])
    )

    # Numerical rank using the standard scale-aware threshold.
    if singular_values.size == 0:
        rank_tolerance = 0.0
        numerical_rank = 0
    else:
        rank_tolerance = (
            max(A.shape)
            * np.finfo(float).eps
            * singular_values[0]
        )

        numerical_rank = int(
            np.count_nonzero(singular_values > rank_tolerance)
        )

    return {
        "U": U,
        "singular_values": singular_values,
        "Sigma": Sigma,
        "Vh": Vh,
        "reconstructed_matrix": reconstructed,
        "reconstruction_error": reconstruction_error,
        "normalized_reconstruction_error": (
            normalized_reconstruction_error
        ),
        "left_orthogonality_error": left_orthogonality_error,
        "right_orthogonality_error": right_orthogonality_error,
        "numerical_rank": numerical_rank,
        "rank_tolerance": rank_tolerance,
        "full_matrices": bool(full_matrices),
    }

```

## analyze_definiteness

```python
def analyze_definiteness(matrix, tolerance=None):
    """Classify a Hermitian matrix using its scaled eigenvalues."""
    A = validate_matrix(matrix, square=True)
    n = A.shape[0]

    tolerance = validate_tolerance(
        tolerance, np.finfo(float).eps * n * 100
    )

    scale = float(np.max(np.abs(A)))
    if scale == 0.0:
        eigenvalues = np.zeros(n)
        hermitian_error = 0.0
        eigenvalue_tolerance = 0.0
    else:
        # Work with a dimensionless matrix to avoid overflow and
        # underflow during Hermitian checks and eigenvalue computation.
        B = A / scale
        hermitian_error = stable_matrix_spectral_norm(B - B.conj().T)

        if hermitian_error > tolerance * stable_matrix_spectral_norm(B):
            raise ValueError("Matrix must be Hermitian.")

        B_hermitian = (B + B.conj().T) / 2

        try:
            scaled_eigenvalues = np.linalg.eigvalsh(B_hermitian)
        except np.linalg.LinAlgError as error:
            raise RuntimeError(
                "Hermitian eigenvalue computation failed."
            ) from error

        eigenvalue_tolerance = tolerance
        with np.errstate(over="ignore"):
            eigenvalues = scaled_eigenvalues * scale
            hermitian_error = hermitian_error * scale

    # Classify in normalized coordinates, not by multiplying the
    # tolerance by the original matrix scale.
    if scale == 0.0:
        positive = np.zeros(n, dtype=bool)
        negative = np.zeros(n, dtype=bool)
    else:
        positive = scaled_eigenvalues > tolerance
        negative = scaled_eigenvalues < -tolerance

    zero = ~(positive | negative)

    if np.all(positive):
        classification = "positive_definite"
    elif np.all(positive | zero):
        classification = "positive_semidefinite"
    elif np.all(negative):
        classification = "negative_definite"
    elif np.all(negative | zero):
        classification = "negative_semidefinite"
    else:
        classification = "indefinite"

    return {
        "eigenvalues": eigenvalues,
        "eigenvalue_tolerance": eigenvalue_tolerance * scale,
        "classification": classification,
        "is_positive_definite": classification == "positive_definite",
        "is_positive_semidefinite": classification in (
            "positive_definite", "positive_semidefinite"
        ),
        "is_negative_definite": classification == "negative_definite",
        "is_negative_semidefinite": classification in (
            "negative_definite", "negative_semidefinite"
        ),
        "is_indefinite": classification == "indefinite",
        "hermitian_error": hermitian_error,
    }

```

## matrix_condition_number

```python
def matrix_condition_number(matrix, norm_type=2):
    """Calculate a scale-invariant matrix condition number.

    Rectangular matrices support the spectral (2-)condition number.
    The 1-, Frobenius-, and infinity-norm condition numbers require
    a square matrix.
    """
    A = validate_matrix(matrix)

    if norm_type not in (1, 2, "fro", np.inf):
        raise ValueError("norm_type must be 1, 2, 'fro', or np.inf.")

    if norm_type != 2 and A.shape[0] != A.shape[1]:
        raise ValueError(
            "Norm types 1, 'fro', and infinity require a square matrix."
        )

    scale = float(np.max(np.abs(A)))
    if scale == 0.0:
        singular_values = np.zeros(min(A.shape))
        return {
            "condition_number": float("inf"),
            "norm_type": norm_type,
            "singular_values": singular_values,
            "scaled_singular_values": singular_values.copy(),
            "numerical_rank": 0,
            "rank_tolerance": 0.0,
            "smallest_singular_value": 0.0,
            "is_ill_conditioned": True,
        }

    # Singular values and condition numbers are computed from A/scale.
    # The condition number is unchanged by nonzero scalar multiplication.
    B = A / scale

    try:
        singular_values = np.linalg.svd(B, compute_uv=False)
        if norm_type == 2:
            condition = (
                float("inf")
                if singular_values[-1] == 0.0
                else float(singular_values[0] / singular_values[-1])
            )
        else:
            condition = float(np.linalg.cond(B, p=norm_type))
    except np.linalg.LinAlgError as error:
        raise RuntimeError("Condition-number computation failed.") from error

    rank_tolerance = (
        max(A.shape) * np.finfo(float).eps * singular_values[0]
    )
    numerical_rank = int(np.count_nonzero(singular_values > rank_tolerance))

    if numerical_rank < min(A.shape):
        condition = float("inf")

    with np.errstate(over="ignore"):
        original_singular_values = singular_values * scale
    smallest = float(original_singular_values[-1])

    return {
        "condition_number": condition,
        "norm_type": norm_type,
        "singular_values": original_singular_values,
        "scaled_singular_values": singular_values,
        "numerical_rank": numerical_rank,
        "rank_tolerance": rank_tolerance,
        "smallest_singular_value": smallest,
        "is_ill_conditioned": (
            not np.isfinite(condition) or condition > 1e10
        ),
    }

```

## matrix_exponential

```python
def matrix_exponential(matrix):
    """
    Calculate the matrix exponential exp(A).

    Uses SciPy's scaling-and-squaring based matrix exponential
    algorithm rather than applying np.exp element by element.
    """

    A = validate_matrix(matrix, square=True)

    try:
        result = expm(A)
    except (np.linalg.LinAlgError, ValueError) as error:
        raise RuntimeError(
            "Matrix exponential computation failed."
        ) from error

    if not np.all(np.isfinite(result)):
        raise FloatingPointError(
            "Matrix exponential produced non-finite values."
        )

    return result

```

## matrix_logarithm

```python
def matrix_logarithm(matrix):
    """
    Calculate the principal matrix logarithm log(A).

    The principal logarithm exists when A is nonsingular and
    has no eigenvalues on the closed negative real axis.

    A scale-relative tolerance is used for numerical domain checks.
    """

    A = validate_matrix(matrix, square=True)

    # Inspect the spectrum before evaluating the logarithm.
    try:
        eigenvalues = np.linalg.eigvals(A)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "Eigenvalue calculation failed while checking "
            "the matrix logarithm domain."
        ) from error

    if not np.all(np.isfinite(eigenvalues)):
        raise FloatingPointError(
            "Eigenvalue calculation produced non-finite values."
        )

    # Use a scale-relative tolerance rather than a fixed
    # absolute threshold.
    spectral_scale = float(np.max(np.abs(eigenvalues)))

    domain_tolerance = (
        np.finfo(float).eps
        * A.shape[0]
        * spectral_scale
        * 100.0
    )

    # Reject numerically singular matrices.
    if np.any(np.abs(eigenvalues) <= domain_tolerance):
        raise ValueError(
            "Matrix logarithm requires a numerically nonsingular matrix."
        )

    # Reject eigenvalues on the closed negative real axis.
    on_negative_real_axis = (
        (np.real(eigenvalues) < -domain_tolerance)
        & (np.abs(np.imag(eigenvalues)) <= domain_tolerance)
    )

    if np.any(on_negative_real_axis):
        raise ValueError(
            "The principal matrix logarithm is undefined because "
            "the spectrum intersects the closed negative real axis."
        )

    # Normalize the overall matrix scale before calling SciPy.
    #
    # For a positive scalar s, the principal matrix logarithm obeys:
    #
    #     log(A) = log(A / s) + log(s) I
    #
    # This identity lets us avoid unnecessarily tiny or huge input
    # magnitudes without changing the mathematical matrix logarithm.
    matrix_scale = float(np.max(np.abs(A)))

    if not np.isfinite(matrix_scale) or matrix_scale == 0.0:
        raise ValueError(
            "Matrix logarithm requires a finite, nonzero matrix scale."
        )

    normalized_matrix = A / matrix_scale

    # Evaluate the principal logarithm of the normalized matrix.
    try:
        normalized_logarithm = logm(normalized_matrix)
    except (np.linalg.LinAlgError, ValueError) as error:
        raise RuntimeError(
            "Matrix logarithm computation failed."
        ) from error

    # Restore the scalar logarithmic contribution.
    result = (
        normalized_logarithm
        + np.log(matrix_scale) * np.eye(A.shape[0])
    )

    if not np.all(np.isfinite(result)):
        raise FloatingPointError(
            "Matrix logarithm produced non-finite values."
        )

    return result

```
