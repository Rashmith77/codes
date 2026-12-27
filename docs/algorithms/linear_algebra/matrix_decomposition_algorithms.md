# Matrix Decomposition Algorithms

## 1. Purpose

This document specifies the algorithms implemented in the repository for QR, Cholesky and singular value decompositions.

The implementations delegate core factorization operations to SciPy or NumPy and add input validation, numerical diagnostics and structured outputs.

## 2. Shared Input Validation

All three algorithms call `validate_matrix`.

The matrix must:
1. Be representable as a finite numeric two-dimensional array.
2. Contain only finite real or complex values.
3. Satisfy the shape requirements of the selected algorithm.

Cholesky additionally requires a square matrix.

## 3. QR Decomposition Algorithm

### 3.1 Input Contract

Function:

`qr_decomposition(matrix, mode="reduced")`

Accepted modes:
- `"reduced"`
- `"complete"`

Any other mode raises `ValueError`.

### 3.2 Algorithm

1. Validate the input matrix.
2. Translate the public mode to the corresponding SciPy mode.
3. Call `scipy.linalg.qr`.
4. Reconstruct the matrix using Q and R.
5. Calculate the spectral-norm reconstruction error.
6. Normalize the error by the spectral norm of A, unless A is zero.
7. Calculate the orthogonality error.
8. Return factors and diagnostics.

### 3.3 Pseudocode

```text
FUNCTION QR_DECOMPOSITION(A, mode):

    A <- VALIDATE_MATRIX(A)

    IF mode == "reduced":
        scipy_mode <- "economic"
    ELSE IF mode == "complete":
        scipy_mode <- "full"
    ELSE:
        RAISE ValueError

    Q, R <- SCIPY_QR(A, scipy_mode)

    reconstructed <- Q @ R

    reconstruction_error <- NORM2(reconstructed - A)
    matrix_scale <- NORM2(A)

    IF matrix_scale == 0:
        normalized_error <- reconstruction_error
    ELSE:
        normalized_error <- reconstruction_error / matrix_scale

    orthogonality_error <-
        NORM2(Q.conj().T @ Q - IDENTITY(number_of_columns(Q)))

    RETURN Q, R, reconstructed,
           reconstruction_error,
           normalized_error,
           orthogonality_error
```

### 3.4 Numerical Diagnostics

Reconstruction:

\[
E_R=\|QR-A\|_2.
\]

Normalized reconstruction:

\[
\epsilon_R=
\begin{cases}
E_R/\|A\|_2,&\|A\|_2\ne0,\\
E_R,&\|A\|_2=0.
\end{cases}
\]

Orthogonality:

\[
E_Q=\|Q^\dagger Q-I\|_2.
\]

These diagnostics are returned to the caller. The current function does not reject a decomposition solely because a diagnostic exceeds a specified tolerance.

### 3.5 Complexity

For dense matrices, Householder QR requires approximately

\[
O(mnk),\qquad k=\min(m,n).
\]

The complete mode may require more storage than the reduced mode.

## 4. Cholesky Decomposition Algorithm

### 4.1 Input Contract

Function:

`cholesky_decomposition(matrix, tolerance=None)`

The matrix must be square and finite.

The tolerance is validated using `validate_tolerance`. Its default is

\[
\tau=100n\epsilon_{\mathrm{mach}}.
\]

### 4.2 Scale Normalization

Calculate

\[
s=\max_{i,j}|a_{ij}|.
\]

If \(s=0\), reject the matrix because the zero matrix is not positive definite.

Normalize:

\[
B=A/s.
\]

This avoids directly forming potentially overflowing expressions involving the original-scale matrix.

### 4.3 Hermiticity Check

Calculate

\[
E_H=\|B-B^\dagger\|_2.
\]

Accept approximate Hermiticity only if

\[
E_H\leq\tau\|B\|_2.
\]

Otherwise raise:

`ValueError("Matrix must be Hermitian.")`

After acceptance:

\[
B_H=\frac{B+B^\dagger}{2}.
\]

The algorithm therefore factors the symmetrized matrix.

### 4.4 Factorization

Call:

`numpy.linalg.cholesky(B_hermitian)`

If the factorization fails, translate the `LinAlgError` into a `ValueError` explaining that the matrix must be positive definite.

The normalized factor satisfies

\[
B_H=L_nL_n^\dagger.
\]

Restore the original scale:

\[
L=\sqrt{s}L_n.
\]

### 4.5 Reconstruction and Error

Reconstruct:

\[
A_{\mathrm{rec}}=LL^\dagger.
\]

Calculate the normalized reconstruction error:

\[
E_n=\|L_nL_n^\dagger-B_H\|_2.
\]

Restore the error scale:

\[
E_{\mathrm{rec}}=sE_n.
\]

### 4.6 Pseudocode

```text
FUNCTION CHOLESKY_DECOMPOSITION(A, tolerance):

    A <- VALIDATE_SQUARE_MATRIX(A)
    n <- number_of_rows(A)

    tolerance <- VALIDATE_TOLERANCE(
        tolerance,
        MACHINE_EPSILON * n * 100
    )

    scale <- MAXIMUM_ABSOLUTE_ENTRY(A)

    IF scale == 0:
        RAISE ValueError

    B <- A / scale

    hermitian_error <- NORM2(B - B.conj().T)

    IF hermitian_error > tolerance * NORM2(B):
        RAISE ValueError("Matrix must be Hermitian")

    B_hermitian <- (B + B.conj().T) / 2

    TRY:
        L_normalized <- NUMPY_CHOLESKY(B_hermitian)
    CATCH LinAlgError:
        RAISE ValueError("Matrix must be positive definite")

    L <- SQRT(scale) * L_normalized

    reconstructed <- L @ L.conj().T

    normalized_error <-
        NORM2(L_normalized @ L_normalized.conj().T
              - B_hermitian)

    reconstruction_error <- scale * normalized_error

    RETURN L, reconstructed,
           hermitian_error * scale,
           reconstruction_error,
           positive_definite = TRUE
```

### 4.7 Important Interpretation

The success indicator is returned only after NumPy's Cholesky operation succeeds.

Because the input is symmetrized after a tolerance-based Hermiticity check, the reconstructed matrix corresponds to that symmetrized input. The reported Hermiticity error quantifies the accepted discrepancy from the original matrix.

### 4.8 Complexity

For a dense \(n\times n\) matrix, Cholesky factorization requires approximately

\[
O(n^3)
\]

operations and stores a triangular factor.

## 5. Singular Value Decomposition Algorithm

### 5.1 Input Contract

Function:

`svd_decomposition(matrix, full_matrices=False)`

The input matrix must be finite and numeric.

`full_matrices` must be a Python or NumPy boolean. Other types raise `ValueError`.

### 5.2 Factorization

Call:

```python
U, singular_values, Vh = np.linalg.svd(
    A,
    full_matrices=full_matrices,
)
```

If NumPy reports non-convergence through `LinAlgError`, the implementation raises a `RuntimeError`.

### 5.3 Constructing Sigma

Let

\[
k=\min(m,n).
\]

The implementation creates

\[
\Sigma\in\mathbb{C}^{p\times q},
\]

where p is the number of columns of U and q is the number of rows of Vh.

It initializes Sigma to zero and places each singular value on the diagonal:

\[
\Sigma_{ii}=\sigma_i.
\]

The resulting dimensions permit

\[
A=U\Sigma Vh.
\]

### 5.4 Reconstruction

Calculate

\[
A_{\mathrm{rec}}=U\Sigma Vh.
\]

Then

\[
E_{\mathrm{rec}}=\|A_{\mathrm{rec}}-A\|_2.
\]

The normalized error is

\[
\epsilon_{\mathrm{rec}}=
\begin{cases}
E_{\mathrm{rec}}/\|A\|_2,&\|A\|_2\ne0,\\
E_{\mathrm{rec}},&\|A\|_2=0.
\end{cases}
\]

### 5.5 Orthonormality Checks

Left singular vectors:

\[
E_U=\|U^\dagger U-I\|_2.
\]

Right singular vectors:

\[
E_V=\|Vh(Vh)^\dagger-I\|_2.
\]

The implementation uses the dimensions of the returned factors when constructing the identity matrices.

### 5.6 Numerical Rank

If the singular-value array is empty:

\[
\tau_{\mathrm{rank}}=0,\qquad r=0.
\]

Otherwise:

\[
\tau_{\mathrm{rank}}=
\max(m,n)\epsilon_{\mathrm{mach}}\sigma_1.
\]

Count singular values satisfying

\[
\sigma_i>\tau_{\mathrm{rank}}.
\]

The count is returned as `numerical_rank`.

### 5.7 Pseudocode

```text
FUNCTION SVD_DECOMPOSITION(A, full_matrices):

    A <- VALIDATE_MATRIX(A)

    IF full_matrices is not boolean:
        RAISE ValueError

    U, singular_values, Vh <-
        NUMPY_SVD(A, full_matrices)

    Sigma <- ZERO_MATRIX(
        rows = number_of_columns(U),
        columns = number_of_rows(Vh)
    )

    FOR i FROM 0 TO length(singular_values)-1:
        Sigma[i, i] <- singular_values[i]

    reconstructed <- U @ Sigma @ Vh

    reconstruction_error <- NORM2(reconstructed - A)

    matrix_scale <- NORM2(A)

    IF matrix_scale == 0:
        normalized_error <- reconstruction_error
    ELSE:
        normalized_error <- reconstruction_error / matrix_scale

    left_error <- NORM2(U.conj().T @ U - IDENTITY(U columns))

    right_error <- NORM2(Vh @ Vh.conj().T - IDENTITY(Vh rows))

    IF singular_values is empty:
        rank_tolerance <- 0
        numerical_rank <- 0
    ELSE:
        rank_tolerance <-
            MAXIMUM(A.shape) * MACHINE_EPSILON * singular_values[0]

        numerical_rank <-
            COUNT(singular_values > rank_tolerance)

    RETURN U, singular_values, Sigma, Vh,
           reconstructed, reconstruction_error,
           normalized_error, left_error, right_error,
           numerical_rank, rank_tolerance
```

### 5.8 Complexity

For dense matrices, standard SVD algorithms require approximately

\[
O(mnk),\qquad k=\min(m,n),
\]

with algorithm-dependent constants and memory requirements.

Full SVD stores complete orthonormal bases and therefore requires more memory than reduced SVD.

## 6. Error Handling

| Condition | QR | Cholesky | SVD |
|---|---|---|---|
| Invalid matrix | Validation error | Validation error | Validation error |
| Wrong shape | General rectangular accepted | Square required | General rectangular accepted |
| Invalid mode | ValueError | Not applicable | Not applicable |
| Invalid tolerance | Not applicable | ValueError | Not applicable |
| Non-Hermitian input | Not applicable | ValueError | Accepted |
| Not positive definite | Not applicable | ValueError | Accepted |
| Numerical factorization failure | RuntimeError | ValueError | RuntimeError |

The exact underlying exception handling is part of the public implementation contract.

## 7. Public API Summary

### QR

`qr_decomposition(matrix, mode="reduced")`

Returns:
- Q
- R
- mode
- reconstructed_matrix
- reconstruction_error
- normalized_reconstruction_error
- orthogonality_error

### Cholesky

`cholesky_decomposition(matrix, tolerance=None)`

Returns:
- L
- reconstructed_matrix
- hermitian_error
- reconstruction_error
- is_positive_definite

### SVD

`svd_decomposition(matrix, full_matrices=False)`

Returns:
- U
- singular_values
- Sigma
- Vh
- reconstructed_matrix
- reconstruction_error
- normalized_reconstruction_error
- left_orthogonality_error
- right_orthogonality_error
- numerical_rank
- rank_tolerance
- full_matrices

## 8. Verification Strategy

The test suite should verify:

### QR
1. Reconstruction for real and complex matrices.
2. Reduced and complete dimensions.
3. Orthonormality of Q.
4. Zero-matrix behaviour.
5. Invalid mode rejection.
6. Rectangular matrix support.

### Cholesky
1. Reconstruction of real symmetric positive-definite matrices.
2. Reconstruction of complex Hermitian positive-definite matrices.
3. Rejection of non-Hermitian matrices.
4. Rejection of indefinite and singular matrices.
5. Tolerance validation.
6. Scale normalization behaviour.

### SVD
1. Reconstruction for real and complex matrices.
2. Reduced and full factor dimensions.
3. Left and right orthogonality.
4. Numerical rank for full-rank and rank-deficient inputs.
5. Zero-matrix behaviour.
6. Invalid boolean argument rejection.

## 9. Numerical Interpretation

Reconstruction errors measure how closely the computed factors reproduce the matrix.

Orthogonality errors measure how closely the computed singular or QR vectors satisfy their orthonormality conditions.

Hermiticity error measures the discrepancy from the Cholesky input requirement.

Numerical rank is determined using a floating-point threshold. It must not be interpreted as an exact symbolic statement about rank.

A small reconstruction error does not automatically imply good conditioning. These diagnostics measure different properties and should be interpreted together.

## 10. Conclusion

The decomposition module provides three complementary numerical tools:
- QR for orthonormal factorization.
- Cholesky for Hermitian positive-definite matrices.
- SVD for general matrices, singular spectra and numerical rank.

The implementation combines established numerical libraries with repository-level validation and explicit diagnostics.
