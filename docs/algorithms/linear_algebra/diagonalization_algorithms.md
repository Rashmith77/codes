# Numerical Algorithms for Matrix Diagonalization

## 1. Purpose

This document describes the algorithms implemented in:

    src/linear_algebra/diagonalization/

The module provides:

1. Numerical diagonalization of a square matrix.
2. Singular-value analysis of the eigenvector matrix.
3. Numerical rank and condition-number diagnostics.
4. Eigenpair residual verification.
5. Matrix reconstruction verification.
6. Simultaneous unitary diagonalization of two commuting Hermitian matrices.
7. Degenerate-eigenspace grouping and restricted diagonalization.

The algorithms use NumPy and floating-point numerical linear algebra.

## 2. Mathematical Problem

For a diagonalizable matrix A, find P and D such that

    A = P D P^{-1}

where P contains linearly independent eigenvectors and D contains the
corresponding eigenvalues.

The equivalent identity is

    A P = P D

For two commuting Hermitian matrices, find one unitary matrix P such that

    A = P D_A P†

    B = P D_B P†

## 3. Input Validation

The diagonalization algorithm uses the shared eigenvalue validation
routine.

### Algorithm

Input: matrix A.

1. Convert the input into a numerical array.
2. Verify that it is two-dimensional.
3. Verify that it is nonempty and square.
4. Reject non-numeric or unsupported data types.
5. Reject NaN and infinite entries.
6. Return the validated matrix.

The simultaneous algorithm validates A and B independently and then
checks that their dimensions are identical.

Invalid inputs raise an exception rather than producing a partial result.

## 4. Single-Matrix Diagonalization Algorithm

### 4.1 Obtain eigenpairs

Input: validated square matrix A.

1. Call the shared eigenvalue decomposition routine.
2. Obtain the eigenvalues.
3. Obtain the eigenvectors, stored as columns.
4. Construct

       P = eigenvectors

       D = diag(eigenvalues)

The eigenvalue and eigenvector ordering must remain consistent.

### 4.2 Compute singular values

Calculate

    sigma = svd(P, compute_uv=False)

The singular values are sorted in descending order.

The default rank tolerance is

    tau_rank = eps * max(P.shape) * sigma_max

A user-supplied tolerance is validated separately.

The numerical rank is

    rank(P) = count(sigma_i > tau_rank)

### 4.3 Check numerical independence

If

    rank(P) < n

then the eigenvector matrix is numerically rank deficient.

Return a failure result containing:

- Eigenvalues and eigenvectors.
- P and D.
- Singular values.
- Numerical rank and tolerance.
- Condition number.
- Failure reason.
- Unavailable inverse and reconstruction fields.

Do not attempt to construct a reliable inverse.

### 4.4 Compute condition number

Calculate

    kappa_2(P) = sigma_max / sigma_min

If sigma_min is zero, report infinity.

If the ratio overflows floating-point representation, also report infinity.

The implementation flags ill-conditioning when

    kappa_2(P) > 1 / sqrt(eps)

This is a warning threshold used by the implementation, not a universal
mathematical definition.

### 4.5 Invert the eigenvector matrix

When full numerical rank is detected, calculate

    P_inverse = inv(P)

Handle a linear algebra failure explicitly.

Reject the result if the inverse contains non-finite values.

### 4.6 Reconstruct the matrix

Calculate

    A_reconstructed = P @ D @ P_inverse

Reject non-finite reconstruction results.

The reconstruction difference is

    E_reconstruction = A_reconstructed - A

The absolute error is

    e_reconstruction = ||E_reconstruction||_2

The normalized error is

    e_reconstruction_normalized =
        e_reconstruction / ||A||_2

If ||A||_2 is zero, use the absolute error instead.

### 4.7 Verify the eigenpair matrix equation

Independently calculate

    R = A @ P - P @ D

Reject non-finite residual entries.

Calculate

    e_residual = ||R||_2

Define the scale

    s = max(||A||_2, ||D||_2)

and the eigenvector norm

    p = ||P||_2

The normalized residual is

    e_residual_normalized = (e_residual / s) / p

If s or p is zero, the implementation uses the absolute residual.

### 4.8 Acceptance criteria

The default reconstruction tolerance is

    tau_reconstruction = eps * n * 1000

A supplied reconstruction tolerance is validated.

Define

    reconstruction_valid =
        finite(error_normalized)
        and error_normalized <= tau_reconstruction

    eigenpair_residual_valid =
        finite(residual_normalized)
        and residual_normalized <= tau_reconstruction

The final acceptance condition is

    is_diagonalizable =
        full_numerical_rank
        and reconstruction_valid
        and eigenpair_residual_valid

The function returns diagnostic information even when the final
acceptance condition fails.

## 5. Single-Matrix Pseudocode

    FUNCTION diagonalize_matrix(A):

        A = validate_square_finite_matrix(A)

        eigenvalues, eigenvectors =
            eigenvalue_decomposition(A)

        P = eigenvectors
        D = diagonal_matrix(eigenvalues)

        singular_values = SVD_VALUES(P)

        rank_tolerance =
            eps * max(shape(P)) * largest(singular_value)

        numerical_rank =
            COUNT(singular_value > rank_tolerance)

        condition_number =
            largest(singular_value) / smallest(singular_value)

        IF numerical_rank < dimension(A):
            RETURN failure_diagnostics

        P_inverse = INVERSE(P)

        reconstructed = P * D * P_inverse

        reconstruction_error =
            spectral_norm(reconstructed - A)

        residual = A * P - P * D

        normalized_reconstruction_error =
            NORMALIZE(reconstruction_error, norm(A))

        normalized_residual =
            NORMALIZE(residual, norm(A), norm(D), norm(P))

        reconstruction_valid =
            normalized_reconstruction_error <= tolerance

        residual_valid =
            normalized_residual <= tolerance

        accepted =
            reconstruction_valid AND residual_valid

        RETURN all_results_and_diagnostics

## 6. Simultaneous Diagonalization: Mathematical Conditions

The algorithm accepts two finite square matrices A and B of equal size.

It is designed for Hermitian matrices satisfying

    A B = B A

For exact finite-dimensional Hermitian matrices, commutation guarantees
the existence of a common orthonormal eigenbasis.

In numerical computation, Hermiticity and commutation are tested within
a user-selected tolerance.

A numerical result is therefore tolerance-dependent.

## 7. Simultaneous Diagonalization: Input and Scaling

### 7.1 Validate matrices

1. Validate A.
2. Validate B.
3. Check identical shapes.
4. Convert both to a common complex numerical dtype.
5. Preserve copies of the original validated inputs.

The original copies are used for final reconstruction diagnostics.

### 7.2 Determine matrix scales

Calculate

    scale_A = ||A||_2

    scale_B = ||B||_2

Normalize:

    A_n = A / scale_A

    B_n = B / scale_B

If a scale is zero, use a zero matrix instead of dividing by zero.

This normalization avoids imposing an artificial lower scale bound and
reduces overflow risk during structural checks.

### 7.3 Check Hermiticity

Calculate

    error_A = ||A_n - A_n†||_2

    error_B = ||B_n - B_n†||_2

The default tolerance is

    tau = eps * n * 100

Reject either matrix if its Hermiticity error exceeds tau.

For accepted matrices, remove small numerical asymmetry by calculating

    A_n = (A_n + A_n†) / 2

    B_n = (B_n + B_n†) / 2

Restore the physical scales afterward.

The final reconstruction errors are still measured against the original
validated matrices.

## 8. Commutator Algorithm

The commutator is

    [A, B] = AB - BA

Calculate it in normalized coordinates:

    C_n = A_n B_n - B_n A_n

Then

    commutator_error = ||C_n||_2

Reject the inputs if this value exceeds tau.

The implementation also attempts to restore the physical commutator
without unsafe intermediate multiplication.

It uses logarithms of the scale factors to determine whether the physical
scale and largest commutator entry can be represented in float64.

If not representable, it returns:

- commutator = None
- commutator_norm = infinity
- commutator_representable = False

The normalized commutator remains the quantity used for the structural
commutation check.

## 9. Diagonalize the First Hermitian Matrix

Use the Hermitian eigensolver:

    eigenvalues_A, eigenvectors_A = eigh(A)

The eigenvalues are sorted in ascending order.

The default degeneracy tolerance is

    tau_degeneracy =
        eps * n * 100 * max(||A||_2, max(abs(eigenvalues_A)))

A user-supplied degeneracy tolerance is validated independently of the
general structural tolerance.

These tolerances serve different purposes and must not be confused.

## 10. Bounded Degeneracy Grouping

The implementation groups sorted eigenvalues of A.

For a current group, retain the first eigenvalue as its reference.

For each next eigenvalue:

    IF abs(current_eigenvalue - first_group_eigenvalue)
       <= tau_degeneracy:

        add it to the current group

    ELSE:

        close the current group
        start a new group

This guarantees that the group diameter does not exceed the tolerance.

It avoids transitive chaining, where consecutive eigenvalues are close
but the first and last members are not.

For each group, calculate

    diameter = max(group) - min(group)

## 11. Diagonalize B Within Each Group

Let P_g contain the eigenvectors of A belonging to one group.

### 11.1 One-dimensional group

If the group contains one eigenvector, no basis rotation is required.

The corresponding diagonal entry for B is calculated from

    b_g = P_g† B P_g

For a normalized eigenvector, this is its expectation value.

### 11.2 Multidimensional group

Restrict B to the subspace:

    B_g = P_g† B P_g

Remove small numerical asymmetry:

    B_g = (B_g + B_g†) / 2

Diagonalize the restricted Hermitian matrix:

    values_B, vectors_B = eigh(B_g)

Rotate the basis:

    P_common = P_g vectors_B

This diagonalizes B within the candidate eigenspace of A.

The algorithm records whether the rotation contains off-diagonal mixing.

A phase change alone is not treated as basis mixing.

## 12. Assemble the Common Basis

After processing every group, concatenate the common basis columns:

    P = column_stack(common_basis_columns)

Construct

    D_A = diag(eigenvalues_A)

    D_B = diag(eigenvalues_B)

For a unitary P,

    P_inverse = P†

The algorithm reconstructs

    A_reconstructed = P D_A P†

    B_reconstructed = P D_B P†

## 13. Simultaneous Reconstruction and Unitarity

Calculate reconstruction differences against the original inputs:

    E_A = A_reconstructed - A_original

    E_B = B_reconstructed - B_original

Calculate absolute errors:

    error_A = ||E_A||_2

    error_B = ||E_B||_2

Calculate normalized errors using the corresponding original matrix norm.

If a reference norm is zero, return zero for zero error and infinity
otherwise.

Check unitarity:

    error_unitarity = ||P† P - I||_2

The implementation accepts the result only when:

    reconstruction_error_A <= tolerance

    reconstruction_error_B <= tolerance

    error_unitarity <= tolerance

    normalized_commutator <= tolerance

## 14. Simultaneous Diagonalization Pseudocode

    FUNCTION simultaneous_diagonalize(A, B):

        A, B = validate_inputs(A, B)

        preserve_original_inputs(A, B)

        convert_to_common_complex_dtype(A, B)

        scale_A = spectral_norm(A)
        scale_B = spectral_norm(B)

        A_n = normalize(A, scale_A)
        B_n = normalize(B, scale_B)

        check_hermiticity(A_n, B_n)

        symmetrize_accepted_inputs(A_n, B_n)

        commutator_n = A_n * B_n - B_n * A_n

        IF spectral_norm(commutator_n) > tolerance:
            RAISE ValueError

        eigenvalues_A, eigenvectors_A = EIGH(A)

        groups = bounded_degeneracy_groups(
            eigenvalues_A,
            degeneracy_tolerance
        )

        common_columns = []
        eigenvalues_B = []

        FOR each group:

            P_g = eigenvectors_A[:, group]

            IF size(group) == 1:

                common_basis = P_g
                value_B = P_g† * B * P_g

            ELSE:

                B_g = P_g† * B * P_g
                symmetrize(B_g)

                values, vectors = EIGH(B_g)

                common_basis = P_g * vectors
                value_B = values

            append(common_basis)
            append(value_B)

        P = column_stack(common_columns)

        D_A = diagonal_matrix(eigenvalues_A)
        D_B = diagonal_matrix(eigenvalues_B)

        reconstructed_A = P * D_A * P†
        reconstructed_B = P * D_B * P†

        verify_reconstruction(A, reconstructed_A)
        verify_reconstruction(B, reconstructed_B)
        verify_unitarity(P)

        RETURN results_and_diagnostics

## 15. Complexity Analysis

Let n be the dimension of the square matrices.

| Operation | Approximate computational cost |
|---|---:|
| Dense eigendecomposition | O(n^3) |
| SVD of eigenvector matrix | O(n^3) |
| Matrix inversion | O(n^3) |
| Dense matrix reconstruction | O(n^3) |
| Commutator matrix products | O(n^3) |
| Degeneracy grouping after sorting | O(n) |
| Restricted eigendecompositions | At most O(n^3) in aggregate for dense subspaces |

The exact cost depends on the numerical backend and matrix structure.

Dense matrix storage requires O(n^2) memory.

The single-matrix algorithm is dominated by dense eigendecomposition,
SVD, inversion, and reconstruction.

The simultaneous algorithm is dominated by dense matrix products and
Hermitian eigendecompositions.

## 16. Error Handling and Numerical Safeguards

The implementation explicitly handles:

- Invalid matrix dimensions.
- Non-finite input values.
- Different matrix dimensions.
- Non-Hermitian inputs.
- Non-commuting inputs.
- Invalid tolerances.
- Eigensolver failures.
- SVD failures.
- Singular eigenvector matrices.
- Non-finite inverses.
- Non-finite reconstruction results.
- Overflow during residual or commutator calculations.
- Unrepresentable physical commutator scales.

The implementation separates rank tolerance, reconstruction tolerance,
structural tolerance, and degeneracy tolerance.

These tolerances should not be treated as interchangeable.

## 17. API Contract

### diagonalize_matrix

    diagonalize_matrix(
        matrix,
        tolerance=None,
        hermitian=None,
        reconstruction_tolerance=None
    )

Important output fields:

- is_diagonalizable
- has_full_numerical_rank
- reconstruction_valid
- eigenpair_residual_valid
- reason
- eigenvalues
- eigenvectors
- P
- D
- P_inverse
- reconstructed_matrix
- numerical_rank
- singular_values
- tolerance
- reconstruction_tolerance
- condition_number
- is_ill_conditioned
- eigenpair_residual
- eigenpair_residual_norm
- normalized_eigenpair_residual
- reconstruction_error
- normalized_reconstruction_error

### simultaneous_diagonalize

    simultaneous_diagonalize(
        matrix_a,
        matrix_b,
        tolerance=None,
        degeneracy_tolerance=None
    )

Important output fields:

- is_simultaneously_diagonalizable
- common_eigenvectors
- P
- P_inverse
- D_A
- D_B
- eigenvalues_A
- eigenvalues_B
- degenerate_eigenspace_groups
- degeneracy_group_diameters
- group_basis_rotations
- commutator
- commutator_norm
- commutator_representable
- normalized_commutator
- hermitian_error_A
- hermitian_error_B
- reconstructed_A
- reconstructed_B
- reconstruction_error_A
- reconstruction_error_B
- normalized_reconstruction_error_A
- normalized_reconstruction_error_B
- orthogonality_error
- reconstruction_valid
- orthogonality_valid
- tolerance
- degeneracy_tolerance

## 18. Verification Strategy

The implementation should be tested using:

1. A matrix that is already diagonal.
2. A matrix with distinct eigenvalues.
3. A matrix with repeated eigenvalues and a complete eigenbasis.
4. A defective matrix.
5. A matrix with an ill-conditioned eigenvector basis.
6. A Hermitian matrix.
7. A pair of commuting Hermitian matrices.
8. A pair with degenerate eigenspaces.
9. A pair of non-commuting Hermitian matrices.
10. A non-Hermitian matrix pair.
11. Matrices with different dimensions.
12. Invalid and non-finite inputs.
13. Very small and very large matrix scales.
14. Cases close to the degeneracy tolerance.

For accepted results, independently verify the defining equations and
all reported diagnostics.

## 19. Numerical Interpretation

A numerical success flag means the implementation's checks passed under
the selected tolerances.

It does not establish exact symbolic diagonalizability.

A full-rank but ill-conditioned eigenvector matrix may still produce
unreliable coordinates.

For simultaneous diagonalization, a small commutator and small
reconstruction errors are numerical evidence, not a symbolic proof.

Near-degenerate eigenspaces require particular caution because rotating
vectors associated with distinct eigenvalues can destroy exact
diagonalization of the first matrix.

## 20. Conclusion

The single-matrix algorithm constructs and verifies

    A = P D P^{-1}

The simultaneous algorithm constructs and verifies

    A = P D_A P†

    B = P D_B P†

Both algorithms use numerical rank, conditioning, residuals, reconstruction
errors, and explicit tolerance checks.

These diagnostics are essential for distinguishing a formally computed
eigenvector basis from a numerically reliable diagonalization.
