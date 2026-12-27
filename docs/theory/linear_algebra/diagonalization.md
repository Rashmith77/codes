# Matrix Diagonalization and Simultaneous Diagonalization

## 1. Introduction

Matrix diagonalization is the process of representing a matrix using a
diagonal matrix and a change-of-basis matrix.

For a diagonalizable matrix A,

    A = P D P^{-1}

where:

- A is the original square matrix.
- P is an invertible matrix whose columns are eigenvectors of A.
- D is a diagonal matrix containing the corresponding eigenvalues.
- P^{-1} is the inverse of P.

Diagonalization is important because many matrix operations become simpler
when performed in a suitable eigenvector basis.

Applications include:

- Quantum mechanics and energy eigenstates.
- Coupled oscillations and normal modes.
- Stability analysis of dynamical systems.
- Matrix exponentials and differential equations.
- Principal component analysis and numerical data analysis.

## 2. Change of Basis and the Meaning of Diagonalization

Consider a linear transformation represented by

    y = A x

Suppose the columns of P form a new basis. A vector expressed in the new
basis has coordinates x_new, and its original coordinates are

    x = P x_new

The transformed output is

    y = A P x_new

Since y = P y_new, we obtain

    P y_new = A P x_new

Multiplying by P^{-1},

    y_new = P^{-1} A P x_new

Therefore, the matrix in the new basis is

    D = P^{-1} A P

When the columns of P are eigenvectors, this transformed matrix is diagonal.

Equivalently,

    A P = P D

and

    A = P D P^{-1}

The columns of P are stored as eigenvectors, and the diagonal entries of D
are ordered to correspond to those columns.

## 3. Derivation from the Eigenvalue Equation

For an eigenvector v_i,

    A v_i = lambda_i v_i

Suppose A has n linearly independent eigenvectors:

    v_1, v_2, ..., v_n

Construct

    P = [v_1  v_2  ...  v_n]

and

    D = diag(lambda_1, lambda_2, ..., lambda_n)

Applying A to each column gives

    A P = [A v_1  A v_2  ...  A v_n]

Using the eigenvalue equations,

    A P = [lambda_1 v_1  lambda_2 v_2  ...  lambda_n v_n]

Thus,

    A P = P D

If P is invertible,

    A = P D P^{-1}

This establishes the diagonalization formula.

## 4. Conditions for Diagonalizability

An n x n matrix is diagonalizable if and only if it possesses n linearly
independent eigenvectors.

Distinct eigenvalues guarantee linearly independent eigenvectors.
However, repeated eigenvalues require further examination.

### 4.1 Algebraic multiplicity

The algebraic multiplicity of an eigenvalue is its multiplicity as a root
of the characteristic polynomial.

### 4.2 Geometric multiplicity

The geometric multiplicity is the dimension of its eigenspace:

    dim(null(A - lambda I))

For every eigenvalue,

    1 <= geometric multiplicity <= algebraic multiplicity

A matrix is diagonalizable if and only if the sum of the dimensions of its
eigenspaces equals n.

Equivalently, for every eigenvalue, its geometric multiplicity must equal
its algebraic multiplicity.

### 4.3 Example: A diagonalizable matrix

Consider

    A = [[2, 0],
         [0, 3]]

Its eigenvalues are 2 and 3, with independent eigenvectors.

It is already diagonal:

    D = A

### 4.4 Example: A defective matrix

Consider

    A = [[1, 1],
         [0, 1]]

Its characteristic polynomial is

    det(A - lambda I) = (1 - lambda)^2

The eigenvalue 1 has algebraic multiplicity 2.

Solving

    (A - I)v = 0

gives

    v_1 = 0

Only one independent eigenvector exists. Therefore,

    geometric multiplicity = 1

and the matrix is not diagonalizable.

## 5. Numerical Diagonalization

In floating-point arithmetic, determining whether a matrix is diagonalizable
requires numerical decisions.

A computed eigenvector matrix may be mathematically full rank but extremely
ill-conditioned. Small numerical errors can then produce large errors in
its inverse.

The implementation therefore checks several independent properties.

### 5.1 Eigenvector matrix

The eigensolver returns

    P = eigenvectors

where eigenvectors are stored in columns.

The diagonal matrix is

    D = diag(eigenvalues)

### 5.2 Singular-value rank test

Calculate the singular values of P:

    sigma_1 >= sigma_2 >= ... >= sigma_n >= 0

The default numerical rank tolerance is

    tolerance = eps * max(P.shape) * sigma_1

where eps is floating-point machine precision.

The numerical rank is the number of singular values satisfying

    sigma_i > tolerance

If the numerical rank is smaller than n, the implementation rejects the
diagonalization and does not attempt to construct a reliable inverse.

A user-supplied tolerance can change this numerical classification.

### 5.3 Condition number

The spectral condition number is

    kappa_2(P) = sigma_max(P) / sigma_min(P)

A large condition number indicates that the eigenvector basis is sensitive
to perturbations.

The implementation reports an infinite condition number when the smallest
singular value is zero or the ratio cannot be represented.

Its ill-conditioning warning uses the threshold

    kappa_2(P) > 1 / sqrt(eps)

This is a numerical warning criterion, not a universal mathematical
boundary between well-conditioned and ill-conditioned matrices.

## 6. Reconstruction Verification

After constructing P^{-1}, the implementation computes

    A_reconstructed = P D P^{-1}

The reconstruction error is

    E = A_reconstructed - A

and

    error = ||E||_2

The normalized reconstruction error is

    error_normalized = ||P D P^{-1} - A||_2 / ||A||_2

If the reference matrix norm is zero, the implementation uses the absolute
error instead of dividing by zero.

The reconstruction is accepted only if the normalized error is finite and
does not exceed the selected reconstruction tolerance.

## 7. Independent Eigenpair Verification

The diagonalization identity can also be expressed as

    A P = P D

The implementation calculates

    R = A P - P D

and measures its spectral norm.

Its normalized residual is

    ||R||_2 / (max(||A||_2, ||D||_2) ||P||_2)

The calculation divides by the matrix scale before the eigenvector norm
to reduce the risk of overflow.

A successful numerical diagonalization requires:

1. Full numerical rank of P.
2. Accepted eigenpair residual.
3. Accepted reconstruction error.

These checks are independent diagnostics. A full-rank eigenvector matrix
alone does not guarantee an accurate floating-point decomposition.

## 8. Hermitian Matrices and Unitary Diagonalization

A matrix is Hermitian when

    A = A†

where † denotes conjugate transpose.

The spectral theorem states that every finite-dimensional Hermitian matrix
has real eigenvalues and an orthonormal eigenbasis.

Consequently,

    A = U D U†

where

    U† U = U U† = I

and U is unitary.

For real symmetric matrices, U is orthogonal and

    U^T U = I

This is especially important in quantum mechanics because observable
operators are represented by Hermitian operators.

Their eigenvalues are real, and their eigenvectors can be chosen
orthonormal.

## 9. Simultaneous Diagonalization

Two matrices A and B are simultaneously diagonalizable when there is one
common basis that diagonalizes both.

For commuting Hermitian matrices,

    A B = B A

there exists a common unitary eigenbasis P such that

    A = P D_A P†

    B = P D_B P†

This result is important in quantum mechanics: commuting observables can
possess a common orthonormal eigenbasis.

### 9.1 Why degeneracy matters

Suppose A has a degenerate eigenvalue. Its eigenspace contains multiple
independent eigenvectors.

Any orthonormal rotation within that exact eigenspace leaves A diagonal.

This freedom can be used to diagonalize B within the same eigenspace.

If the eigenvalue of A is nondegenerate, its eigenvector is fixed up to
a phase, so no arbitrary mixing with other eigenspaces is allowed.

### 9.2 Algorithmic construction

The implementation follows these steps:

1. Validate that A and B are square matrices of equal dimensions.
2. Check Hermiticity of both matrices.
3. Normalize the matrices before structural checks.
4. Check the commutator.
5. Diagonalize A using a Hermitian eigensolver.
6. Group eigenvalues of A using a bounded cluster diameter.
7. For each multidimensional group, restrict B to the corresponding
   eigenspace of A.
8. Diagonalize the restricted B matrix.
9. Rotate the basis within the group.
10. Assemble the common basis and diagonal matrices.
11. Verify both reconstructions and unitarity.

### 9.3 Commutator

The commutator is

    [A, B] = AB - BA

The implementation evaluates it in normalized coordinates:

    A_normalized = A / ||A||_2

    B_normalized = B / ||B||_2

This reduces overflow risk and permits a scale-relative commutation check.

Numerical commutation means that the normalized commutator is below the
selected tolerance. It is not proof of exact symbolic commutation.

### 9.4 Restricted operator

Let P_g contain an orthonormal basis for a candidate degenerate eigenspace
of A.

The restriction of B to this subspace is

    B_g = P_g† B P_g

The algorithm diagonalizes B_g:

    B_g = V D_g V†

The rotated common basis is

    P_common = P_g V

This procedure is repeated for each group.

### 9.5 Why bounded grouping is used

The implementation compares each eigenvalue to the first eigenvalue in
the current group.

It does not merely compare consecutive eigenvalues.

This prevents a chain of pairwise-close eigenvalues from producing a group
whose total diameter exceeds the requested degeneracy tolerance.

Near-degenerate eigenvalues must be treated carefully. Rotating vectors
associated with distinct eigenvalues can damage the diagonalization of A.

## 10. Verification of Simultaneous Diagonalization

The implementation reconstructs

    A_reconstructed = P D_A P†

    B_reconstructed = P D_B P†

It measures normalized reconstruction errors against the original
validated input matrices.

It also checks unitarity:

    ||P† P - I||_2

The result is accepted only when:

- The normalized commutator is within tolerance.
- Both reconstruction errors are within tolerance.
- The common basis satisfies the unitarity check.

The implementation preserves the original inputs for final diagnostics,
even though it removes accepted small Hermitian asymmetries internally.

## 11. Physical Interpretation in Quantum Mechanics

In quantum mechanics, an observable is represented by a Hermitian
operator.

For an observable A,

    A |a_n> = a_n |a_n>

The eigenvalues a_n are possible measurement outcomes, and the eigenvectors
are the corresponding eigenstates.

If two observables commute,

    [A, B] = 0

they can be represented in a common eigenbasis, subject to the usual
finite-dimensional Hermitian assumptions.

Degenerate eigenspaces provide freedom to choose common eigenstates.

This is the mathematical basis for simultaneous measurement of compatible
observables in the idealized operator framework.

## 12. Numerical Limitations

Numerical diagonalization should not be confused with exact symbolic
diagonalization.

Important limitations include:

1. Numerical rank depends on the selected singular-value tolerance.
2. Ill-conditioned eigenvector matrices amplify numerical errors.
3. Reconstruction accuracy depends on floating-point precision.
4. Near-degenerate eigenvalues can be difficult to distinguish.
5. A numerically small commutator does not establish exact commutation.
6. Rotating vectors in a near-degenerate but non-degenerate subspace can
   introduce errors in the first matrix.
7. The result depends on the quality of the underlying eigensolver.

A numerical success flag means that the implemented checks passed under
the selected tolerances. It is not a symbolic proof.

## 13. Repository API

The public functions are:

### diagonalize_matrix

    diagonalize_matrix(
        matrix,
        tolerance=None,
        hermitian=None,
        reconstruction_tolerance=None
    )

Returns eigenvalues, eigenvectors, P, D, P inverse, reconstruction,
singular values, numerical rank, condition number, residuals, error
measures, and validation flags.

If the eigenvector matrix is numerically rank deficient, the function
returns a failure result without constructing an inverse.

### simultaneous_diagonalize

    simultaneous_diagonalize(
        matrix_a,
        matrix_b,
        tolerance=None,
        degeneracy_tolerance=None
    )

Returns the common eigenbasis, both diagonal matrices, commutator
diagnostics, degeneracy groups, reconstruction errors, orthogonality
diagnostics, and numerical acceptance status.

## 14. Summary

Diagonalization represents a matrix in an eigenvector basis:

    A = P D P^{-1}

For Hermitian matrices, the basis can be chosen unitary:

    A = U D U†

Two commuting Hermitian matrices can be simultaneously diagonalized
using a common unitary basis.

Reliable numerical diagonalization requires more than computing
eigenvectors. Numerical rank, conditioning, eigenpair residuals,
reconstruction accuracy, commutation, and orthogonality must all be
considered.
