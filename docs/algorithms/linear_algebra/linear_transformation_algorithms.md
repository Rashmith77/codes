# Linear Transformation Algorithms

## 1. Purpose

This document describes the algorithms implemented in the repository's transformation module.

The public API contains thirteen functions covering:
- Active vector transformations.
- Passive coordinate transformations.
- Similarity transformations.
- Unitary state and operator transformations.
- Two- and three-dimensional rotations.
- Householder reflections.
- Uniform and non-uniform scaling.
- Quadratic-form transformations.

## 2. Shared Validation

### 2.1 Matrix Validation

Matrix-based operations use `validate_matrix`.

The validation layer checks numerical matrix input and rejects invalid dimensionality and non-finite values.

Operations requiring square matrices explicitly request square-matrix validation.

### 2.2 Vector Validation

The transformation module provides:

`validate_vector(vector, dimension=None, name="Vector")`.

It:
1. Converts the input to a NumPy array.
2. Requires one dimension.
3. Requires real or complex numerical data.
4. Rejects non-finite entries.
5. Checks the requested vector length.
6. Converts integer arrays to floating-point arrays.

### 2.3 Change-of-Basis Validation

The function

`validate_change_of_basis(matrix, tolerance=None)`

checks whether a square matrix is numerically suitable as a basis matrix.

Let its singular values be

\[
\sigma_1\geq\cdots\geq\sigma_n\geq0.
\]

The default tolerance is

\[
\tau=100n\epsilon_{\mathrm{mach}}.
\]

The relative smallest singular value is

\[
r=\frac{\sigma_n}{\sigma_1}.
\]

The matrix is rejected when:
- It has zero largest singular value.
- \(r\leq\tau\).

The function returns the matrix, tolerance, singular values, relative smallest singular value and condition number.

## 3. Active Linear Transformation Algorithm

### 3.1 Function

`apply_linear_transformation(matrix, vector)`

### 3.2 Mathematical Operation

\[
v'=Mv.
\]

M may be rectangular.

For an \(m\times n\) matrix, the input vector must have length n and the output vector has length m.

### 3.3 Algorithm

1. Validate M.
2. Validate v with dimension equal to the number of columns of M.
3. Compute \(v'=Mv\).
4. Calculate the original vector norm.
5. Calculate the transformed vector norm.
6. Compare the norms using the implementation's fixed numerical comparison:
   - Relative tolerance: \(10^{-10}\).
   - Absolute tolerance: \(10^{-12}\).
7. Return the vectors, matrix, norms and Boolean norm-preservation diagnostic.

### 3.4 Pseudocode

```text
FUNCTION APPLY_LINEAR_TRANSFORMATION(M, v):

    M <- VALIDATE_MATRIX(M)
    v <- VALIDATE_VECTOR(v, dimension = NUMBER_OF_COLUMNS(M))

    transformed <- M @ v

    original_norm <- STABLE_NORM(v)
    transformed_norm <- STABLE_NORM(transformed)

    preserved <- IS_CLOSE(
        original_norm,
        transformed_norm,
        rtol = 1e-10,
        atol = 1e-12
    )

    RETURN {
        original_vector,
        transformation_matrix,
        transformed_vector,
        original_norm,
        transformed_norm,
        norm_preserved
    }
```

The norm diagnostic concerns the supplied vector only. It does not establish that M preserves all vector norms.

## 4. Passive Coordinate Transformation Algorithm

### 4.1 Function

`change_vector_coordinates(vector, basis_matrix, tolerance=None)`

### 4.2 Mathematical Operation

The basis matrix P contains new basis vectors as columns in old coordinates.

\[
v_{\mathrm{old}}=Pv_{\mathrm{new}}.
\]

Therefore,

\[
Pv_{\mathrm{new}}=v_{\mathrm{old}}.
\]

### 4.3 Algorithm

1. Validate P as a numerically invertible square matrix.
2. Validate the old coordinate vector.
3. Check that its length matches the dimension of P.
4. Solve the linear system:

   \[
   Pv_{\mathrm{new}}=v_{\mathrm{old}}.
   \]

5. Reconstruct the old coordinates:

   \[
   \widehat v_{\mathrm{old}}=Pv_{\mathrm{new}}.
   \]

6. Calculate the residual:

   \[
   e=\|\widehat v_{\mathrm{old}}-v_{\mathrm{old}}\|_2.
   \]

7. Normalize the residual by the maximum of the original norm and the smallest positive floating-point number.
8. Return coordinates, basis matrix, residual and condition number.

### 4.4 Pseudocode

```text
FUNCTION CHANGE_VECTOR_COORDINATES(v_old, P, tolerance):

    validation <- VALIDATE_CHANGE_OF_BASIS(P, tolerance)
    P <- validation.matrix

    v_old <- VALIDATE_VECTOR(v_old, dimension = NUMBER_OF_ROWS(P))

    v_new <- SOLVE(P, v_old)

    reconstructed <- P @ v_new

    error <- NORM(reconstructed - v_old)

    scale <- MAX(NORM(v_old), FLOAT_TINY)

    normalized_error <- error / scale

    RETURN {
        old_coordinates,
        new_coordinates,
        basis_matrix,
        reconstructed_old_coordinates,
        reconstruction_error,
        normalized_reconstruction_error,
        basis_condition_number
    }
```

## 5. Reverse Coordinate Transformation

### 5.1 Function

`transform_vector_basis(vector, basis_matrix, tolerance=None)`

### 5.2 Mathematical Operation

The input is expressed in new-basis coordinates.

\[
v_{\mathrm{old}}=Pv_{\mathrm{new}}.
\]

### 5.3 Algorithm

1. Validate the basis matrix.
2. Validate the new coordinate vector.
3. Check the vector dimension.
4. Multiply P by the new coordinate vector.
5. Return old coordinates and basis conditioning information.

This operation is the reverse coordinate mapping of `change_vector_coordinates`.

## 6. Similarity Transformation Algorithm

### 6.1 Function

`similarity_transform(matrix, basis_matrix, tolerance=None)`

### 6.2 Mathematical Operation

\[
A_{\mathrm{new}}=P^{-1}A_{\mathrm{old}}P.
\]

### 6.3 Numerical Strategy

The implementation avoids explicitly computing \(P^{-1}\).

Starting from

\[
PA_{\mathrm{new}}=A_{\mathrm{old}}P,
\]

it calculates

\[
B=A_{\mathrm{old}}P
\]

and solves

\[
PA_{\mathrm{new}}=B.
\]

### 6.4 Algorithm

1. Validate A as square.
2. Validate P as numerically invertible.
3. Check that A and P have equal dimensions.
4. Calculate \(B=AP\).
5. Solve \(PA_{\mathrm{new}}=B\).
6. Reconstruct \(PA_{\mathrm{new}}\).
7. Calculate the spectral-norm residual.
8. Normalize the residual by the maximum of \(\|AP\|_2\) and the smallest positive floating-point number.
9. Calculate original and transformed traces.
10. Calculate original and transformed determinants.
11. Return the transformed matrix and diagnostics.

### 6.5 Pseudocode

```text
FUNCTION SIMILARITY_TRANSFORM(A, P, tolerance):

    A <- VALIDATE_SQUARE_MATRIX(A)
    validation <- VALIDATE_CHANGE_OF_BASIS(P, tolerance)
    P <- validation.matrix

    REQUIRE SAME_DIMENSIONS(A, P)

    B <- A @ P

    A_new <- SOLVE(P, B)

    reconstructed <- P @ A_new

    error <- SPECTRAL_NORM(reconstructed - B)

    scale <- MAX(
        SPECTRAL_NORM(B),
        FLOAT_TINY
    )

    normalized_error <- error / scale

    RETURN {
        original_matrix,
        basis_matrix,
        transformed_matrix,
        reconstructed_product,
        expected_product,
        reconstruction_error,
        normalized_reconstruction_error,
        basis_condition_number,
        trace_original,
        trace_transformed,
        determinant_original,
        determinant_transformed,
        tolerance
    }
```

## 7. Unitary Validation and State Transformation

### 7.1 Function

`transform_quantum_state(unitary_matrix, state_vector, tolerance=None)`

### 7.2 Mathematical Operation

\[
|\psi'\rangle=U|\psi\rangle.
\]

A unitary matrix satisfies

\[
U^\dagger U=I.
\]

### 7.3 Algorithm

1. Validate U as a square matrix.
2. Call the repository's `is_unitary` validation.
3. Reject U if it is not unitary.
4. Validate the state vector and its dimension.
5. Calculate \(U|\psi\rangle\).
6. Calculate the original and transformed Euclidean norms.
7. Calculate their absolute difference.
8. Return the state and norm diagnostics.

### 7.4 Pseudocode

```text
FUNCTION TRANSFORM_QUANTUM_STATE(U, psi, tolerance):

    U <- VALIDATE_SQUARE_MATRIX(U)

    IF NOT IS_UNITARY(U, tolerance):
        RAISE ValueError

    psi <- VALIDATE_VECTOR(
        psi,
        dimension = NUMBER_OF_COLUMNS(U)
    )

    transformed <- U @ psi

    original_norm <- NORM(psi)
    transformed_norm <- NORM(transformed)

    norm_error <- ABS(
        original_norm - transformed_norm
    )

    RETURN {
        original_state,
        unitary_matrix,
        transformed_state,
        original_norm,
        transformed_norm,
        norm_error
    }
```

The operation accepts normalized or unnormalized finite state vectors. Unitarity preserves either norm.

## 8. Unitary Operator Transformation

### 8.1 Function

`unitary_operator_transform(operator, unitary_matrix, tolerance=None)`

### 8.2 Mathematical Operation

\[
A_{\mathrm{new}}=U^\dagger A_{\mathrm{old}}U.
\]

### 8.3 Algorithm

1. Validate A as square.
2. Validate U as square.
3. Check equal dimensions.
4. Check unitarity of U.
5. Calculate:

   \[
   A_{\mathrm{new}}=U^\dagger AU.
   \]

6. Reconstruct:

   \[
   \widehat A=UA_{\mathrm{new}}U^\dagger.
   \]

7. Calculate the spectral-norm reconstruction error.
8. Normalize by the maximum of the original matrix norm and the smallest positive floating-point number.
9. Calculate original and transformed traces.
10. Return the transformed operator and diagnostics.

### 8.4 Pseudocode

```text
FUNCTION UNITARY_OPERATOR_TRANSFORM(A, U, tolerance):

    A <- VALIDATE_SQUARE_MATRIX(A)
    U <- VALIDATE_SQUARE_MATRIX(U)

    REQUIRE SAME_DIMENSIONS(A, U)

    IF NOT IS_UNITARY(U, tolerance):
        RAISE ValueError

    transformed <- U† @ A @ U

    reconstructed <- U @ transformed @ U†

    error <- SPECTRAL_NORM(reconstructed - A)

    scale <- MAX(SPECTRAL_NORM(A), FLOAT_TINY)

    normalized_error <- error / scale

    RETURN {
        original_operator,
        unitary_matrix,
        transformed_operator,
        reconstructed_operator,
        reconstruction_error,
        normalized_reconstruction_error,
        trace_original,
        trace_transformed,
        tolerance
    }
```

The implementation reports trace diagnostics. It does not separately calculate determinant or eigenvalue diagnostics in this function.

## 9. Rotation Matrix Algorithms

### 9.1 Angle Validation

Both rotation functions use an internal angle validator.

The angle must:
- Be a real number.
- Not be Boolean.
- Be finite.

The angle is converted to a Python floating-point number.

### 9.2 Two-Dimensional Rotation

Function:

`rotation_matrix_2d(angle)`

Algorithm:

1. Validate the angle.
2. Calculate \(c=\cos\theta\).
3. Calculate \(s=\sin\theta\).
4. Construct:

\[
R=
\begin{pmatrix}
c&-s\\
s&c
\end{pmatrix}.
\]

5. Return R.

### 9.3 Three-Dimensional Rotation

Function:

`rotation_matrix_3d(angle, axis="z")`

Algorithm:

1. Validate the angle.
2. Validate the axis as a string.
3. Convert the axis to lowercase.
4. Require x, y or z.
5. Calculate sine and cosine.
6. Construct the corresponding right-handed rotation matrix.
7. Return the matrix.

### 9.4 Expected Mathematical Properties

For either rotation matrix,

\[
R^TR\approx I
\]

and

\[
\det(R)\approx1.
\]

These identities are useful independent tests.

The implementation constructs the matrices directly; it does not perform a separate orthogonality check before returning them.

## 10. Householder Reflection Algorithm

### 10.1 Function

`householder_reflection(normal)`

### 10.2 Mathematical Formula

For a nonzero real normal n,

\[
H=I-\frac{2nn^T}{n^Tn}.
\]

### 10.3 Algorithm

1. Validate the normal vector.
2. Reject complex normals.
3. Calculate the largest absolute component:

   \[
   s=\max_i|n_i|.
   \]

4. Reject a zero normal.
5. Normalize:

   \[
   \widetilde n=n/s.
   \]

6. Calculate:

   \[
   d=\widetilde n^T\widetilde n.
   \]

7. Construct:

   \[
   H=I-\frac{2\widetilde n\widetilde n^T}{d}.
   \]

8. Return H.

Scaling before forming the outer product reduces the risk of overflow.

### 10.4 Reflection of a Vector

Function:

`reflect_vector(vector, normal)`

Algorithm:

1. Validate both vectors.
2. Reject complex inputs.
3. Check equal dimensions.
4. Construct H using `householder_reflection`.
5. Calculate:

   \[
   v'=Hv.
   \]

6. Return the reflection matrix and original and reflected vectors.

### 10.5 Verification Identities

For a real nonzero normal,

\[
H^T=H,
\]

\[
H^TH=I,
\]

\[
H^2=I.
\]

These properties should be tested independently.

## 11. Scaling Transformation Algorithms

### 11.1 Scale Validation

The internal `_validate_scale` function:
1. Rejects Boolean input.
2. Converts accepted real numerical input to an array.
3. Requires integer or floating-point real numerical data.
4. Converts values to floating-point representation.
5. Rejects non-finite values.

### 11.2 Scaling Matrix

Function:

`scaling_matrix(scale, dimension=None)`

For a scalar scale:
1. Require a dimension.
2. Require a positive integer dimension.
3. Return \(sI\).

For a vector of scales:
1. Require a nonempty one-dimensional vector.
2. If a dimension is provided, check its consistency.
3. Return the diagonal matrix:

   \[
   S=\operatorname{diag}(s_1,\ldots,s_n).
   \]

### 11.3 Vector Scaling

Function:

`scale_vector(vector, scale)`

Algorithm:

1. Validate the vector.
2. Construct a scaling matrix using its dimension.
3. Calculate:

   \[
   v'=Sv.
   \]

4. Return the scaling matrix and original and scaled vectors.

Zero and negative scale factors are allowed.

## 12. Quadratic-Form Transformation Algorithm

### 12.1 Function

`transform_quadratic_form(matrix, basis_matrix, tolerance=None)`

### 12.2 Mathematical Operation

Given

\[
x_{\mathrm{old}}=Px_{\mathrm{new}},
\]

calculate

\[
A_{\mathrm{new}}=P^\dagger AP.
\]

### 12.3 Algorithm

1. Validate A as a square form matrix.
2. Validate P as a numerically invertible change-of-basis matrix.
3. Check that A and P have equal dimensions.
4. Calculate:

   \[
   A_{\mathrm{new}}=P^\dagger AP.
   \]

5. Return the original form matrix, basis matrix, transformed form matrix, basis condition number and tolerance.

The function does not explicitly check whether A is Hermitian.

### 12.4 Independent Mathematical Verification

Choose an arbitrary coordinate vector \(x_{\mathrm{new}}\).

Calculate

\[
x_{\mathrm{old}}=Px_{\mathrm{new}}.
\]

Then compare

\[
q_{\mathrm{old}}
=x_{\mathrm{old}}^\dagger Ax_{\mathrm{old}}
\]

with

\[
q_{\mathrm{new}}
=x_{\mathrm{new}}^\dagger
A_{\mathrm{new}}
x_{\mathrm{new}}.
\]

The values should agree to numerical precision.

## 13. Complexity Considerations

For dense \(n\times n\) matrices:

| Operation | Typical computational cost |
|---|---:|
| Matrix-vector multiplication | \(O(n^2)\) |
| Matrix multiplication | \(O(n^3)\) |
| Dense linear solve | \(O(n^3)\) |
| Singular value decomposition | \(O(n^3)\) |
| Rotation matrix construction | \(O(1)\) for fixed dimension |
| Householder matrix construction | \(O(n^2)\) |
| Diagonal scaling matrix construction | \(O(n^2)\) with dense representation |
| Quadratic-form transformation | \(O(n^3)\) |

These are typical dense-operation costs, not runtime guarantees for every matrix size or backend.

## 14. Error Handling and Numerical Safeguards

The implementation includes the following checks:

- Finite matrix and vector input.
- Required matrix dimensions.
- Vector-length consistency.
- Numerically invertible basis matrices.
- Basis condition-number diagnostics.
- Unitary matrix validation.
- Real and finite rotation angles.
- Valid rotation axes.
- Nonzero reflection normals.
- Real-valued geometric reflections.
- Real and finite scale values.
- Consistent dimensions in quadratic-form transformations.

The implementation uses linear solves for passive coordinate changes and similarity transformations rather than explicitly forming matrix inverses.

## 15. Public API Summary

| Function | Purpose |
|---|---|
| `apply_linear_transformation` | Active vector transformation |
| `change_vector_coordinates` | Old-to-new coordinate conversion |
| `transform_vector_basis` | New-to-old coordinate conversion |
| `similarity_transform` | Change of operator basis |
| `transform_quantum_state` | Unitary state transformation |
| `unitary_operator_transform` | Unitary operator transformation |
| `rotation_matrix_2d` | Two-dimensional rotation |
| `rotation_matrix_3d` | Three-dimensional axis rotation |
| `householder_reflection` | Construct a reflection matrix |
| `reflect_vector` | Reflect a real vector |
| `scaling_matrix` | Construct a scaling matrix |
| `scale_vector` | Apply scaling to a vector |
| `transform_quadratic_form` | Congruence transformation |

## 16. Verification Strategy

The transformation tests should verify mathematical identities, dimensions and invalid inputs.

### Vector transformations

- Active multiplication gives the expected vector.
- Rectangular matrices are supported.
- Invalid vector dimensions are rejected.
- Passive coordinate conversion reconstructs the original vector.
- Forward and reverse coordinate conversions are consistent.

### Similarity transformations

- The defining equation \(PA_{\mathrm{new}}=A_{\mathrm{old}}P\) holds.
- Eigenvalues are preserved within numerical tolerance.
- Trace and determinant are preserved within numerical tolerance.
- Singular and numerically ill-conditioned basis matrices are rejected.

### Unitary transformations

- Non-unitary matrices are rejected.
- State norms are preserved.
- Operator reconstruction is accurate.
- Operator trace is preserved.
- Complex-valued matrices and vectors are tested.

### Geometric transformations

- Rotation matrices are orthogonal.
- Rotation determinants are approximately one.
- Rotation direction and axis conventions are tested.
- Householder matrices are symmetric and orthogonal.
- Applying a reflection twice recovers the original vector.
- Zero normals and complex geometric inputs are rejected.

### Scaling

- Uniform and non-uniform scaling are tested.
- Zero and negative scales are handled.
- Dimension mismatches are rejected.
- Boolean and non-finite scale values are rejected.

### Quadratic forms

- The congruence formula is correct.
- The quadratic-form value is invariant under the corresponding coordinate change.
- Dimension mismatches and invalid basis matrices are rejected.

## 17. Numerical Interpretation

A transformation can be mathematically valid but numerically sensitive.

The condition number of a basis matrix is especially important because coordinate conversion and similarity transformations involve solving systems with that matrix.

A small reconstruction residual indicates that the defining numerical relation is satisfied. It does not guarantee that the result is insensitive to perturbations.

The tolerance used for numerical invertibility is an implementation parameter, not a universal mathematical boundary.

## 18. Conclusion

The transformation module separates active vector operations, passive coordinate changes, operator transformations and form transformations.

This separation prevents several common mathematical mistakes, particularly confusing similarity with congruence or treating a coordinate change as an active physical transformation.

The algorithms use NumPy and SciPy operations, explicit validation, linear solves, residual diagnostics and numerical conditioning checks.
