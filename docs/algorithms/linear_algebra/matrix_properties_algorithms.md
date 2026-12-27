# Matrix Properties: Algorithms and Numerical Implementation

## 1. Purpose

This document describes numerical procedures for analyzing orthogonality, unitarity, Hermitian structure, skew-Hermitian structure, normality, and definiteness.

## 2. Input Validation

The shared matrix validation procedure checks that an input:
- Is two-dimensional.
- Is nonempty.
- Contains finite numerical values.
- Is square when required.

Invalid tolerances are rejected.

## 3. Orthogonality

For a real square matrix A, calculate

\[
e_Q=\|A^TA-I\|_2.
\]

The matrix is numerically orthogonal when the error is no larger than the selected tolerance.

## 4. Unitarity

For a complex square matrix A, calculate

\[
e_U=\|A^\dagger A-I\|_2.
\]

The conjugate transpose is essential for complex matrices.

## 5. Orthogonal and Unitary Inverses

For an orthogonal matrix Q,

\[
Q^{-1}=Q^T.
\]

For a unitary matrix U,

\[
U^{-1}=U^\dagger.
\]

The implementation verifies the relevant property before returning the inverse.

## 6. Hermitian and Skew-Hermitian Checks

For Hermitian structure,

\[
e_H=\frac{\|A-A^\dagger\|_2}{\|A\|_2}.
\]

For skew-Hermitian structure,

\[
e_K=\frac{\|A+A^\dagger\|_2}{\|A\|_2}.
\]

The zero matrix is handled separately. Normalization by the largest absolute entry helps avoid overflow.

## 7. Normality

A matrix is normal if

\[
A^\dagger A=AA^\dagger.
\]

For nonzero A, normalize it:

\[
B=\frac{A}{\max_{ij}|A_{ij}|}.
\]

Then calculate

\[
e_N=\|B^\dagger B-BB^\dagger\|_2.
\]

The implementation compares this error with a tolerance scaled by \(\|B\|_2^2\).

## 8. Absolute Normality Error

The absolute diagnostic is

\[
E_N=\|A^\dagger A-AA^\dagger\|_2.
\]

The normalized commutator is calculated first. Logarithmic rescaling avoids intermediate overflow. If the exact result is outside the floating-point range, infinity is returned.

## 9. Definiteness Analysis

Definiteness analysis requires a Hermitian matrix.

### 9.1 Normalization

Set

\[
s=\max_{ij}|A_{ij}|,\qquad B=A/s
\]

for nonzero A.

### 9.2 Hermitian validation

Calculate

\[
e_H=\|B-B^\dagger\|_2.
\]

Reject the matrix if its relative asymmetry exceeds the selected tolerance. An accepted approximately Hermitian matrix is symmetrized before applying the Hermitian eigensolver.

### 9.3 Eigenvalue computation

Calculate the eigenvalues of B:

\[
\mu_1,\mu_2,\ldots,\mu_n.
\]

### 9.4 Classification

Using the dimensionless eigenvalue tolerance \(\tau\):

- Positive: \(\mu_i>\tau\).
- Negative: \(\mu_i<-\tau\).
- Numerically zero: \(|\mu_i|\leq\tau\).

The eigenvalue signs determine positive definiteness, positive semidefiniteness, negative definiteness, negative semidefiniteness, or indefiniteness.

## 10. Numerical Stability

The implementation uses:

1. Shared finite-matrix validation.
2. Explicit square-matrix checks.
3. Scale normalization.
4. Relative symmetry errors.
5. Dimension-dependent default tolerances.
6. Hermitian eigensolvers for definiteness.
7. Logarithmic rescaling for potentially unrepresentable normality errors.
8. Explicit handling of zero matrices.

## 11. Limitations

Numerical property tests do not establish exact symbolic identities. Results depend on floating-point precision and tolerance.

An infinite absolute diagnostic indicates that the mathematical error cannot be represented as a finite floating-point number. It does not automatically mean that the property test itself failed.

## 12. Validation and Testing

The associated tests cover real and complex matrices, orthogonality, unitarity, Hermitian and skew-Hermitian structure, normality, definiteness, invalid inputs, zero matrices, and extreme numerical scales.

Run focused tests:

    python -m pytest tests/test_orthogonality.py tests/test_special_matrices.py tests/test_definiteness.py -v

Run the full test suite:

    python -m pytest -q
