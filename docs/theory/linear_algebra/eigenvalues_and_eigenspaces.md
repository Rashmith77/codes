# Eigenvalues, Eigenvectors, Eigenspaces and Degeneracy

## 1. Introduction

Eigenvalue theory studies the action of a linear operator on vectors whose
directions remain invariant under that operator.

For a square matrix A, an eigenvector v is a nonzero vector satisfying

    A v = lambda v

where lambda is the corresponding eigenvalue.

Eigenvalue analysis is fundamental in:

- Stability analysis of dynamical systems.
- Quantum mechanics and stationary states.
- Normal-mode analysis of coupled oscillators.
- Vibrations and structural mechanics.
- Differential equations.
- Principal component analysis.
- Matrix diagonalization.
- Control theory and signal processing.

This chapter develops the mathematical foundations and connects them to
the numerical implementation in this repository.

---

## 2. Eigenvalue Equation

Let A be an n x n matrix over the real or complex numbers.

An eigenvalue lambda exists when there is a nonzero vector v such that

    A v = lambda v

Rearranging,

    (A - lambda I)v = 0

A homogeneous linear system has a nonzero solution precisely when its
coefficient matrix is singular.

Therefore,

    det(A - lambda I) = 0

Equivalently,

    det(lambda I - A) = 0

This equation is called the characteristic equation.

The values of lambda satisfying it are the eigenvalues of A.

### 2.1 Geometrical interpretation

A linear transformation generally changes both the magnitude and
direction of a vector.

An eigenvector is a special direction that remains unchanged in
direction under the transformation.

The eigenvalue determines the scaling and, when negative or complex,
the corresponding sign or phase behavior.

For real matrices and real eigenvectors:

- lambda > 1: expansion.
- 0 < lambda < 1: contraction.
- lambda = 1: unchanged vector.
- lambda = 0: mapped to the zero vector.
- lambda < 0: direction reversal and scaling.

For complex eigenvalues, the interpretation involves rotation and
scaling in an appropriate real invariant subspace.

---

## 3. Characteristic Polynomial

The characteristic polynomial is defined as

    p_A(lambda) = det(lambda I - A)

It is a monic polynomial of degree n:

    p_A(lambda) = lambda^n
                  + c_(n-1) lambda^(n-1)
                  + ...
                  + c_1 lambda
                  + c_0

Its roots are the eigenvalues, including algebraic multiplicities.

### 3.1 Example: a 2 x 2 matrix

Consider

    A = [ 2  1 ]
        [ 0  3 ]

Then

    lambda I - A = [ lambda-2  -1      ]
                   [ 0          lambda-3 ]

Therefore,

    p_A(lambda) = (lambda-2)(lambda-3)

Expanding,

    p_A(lambda) = lambda^2 - 5 lambda + 6

The eigenvalues are

    lambda_1 = 2
    lambda_2 = 3

### 3.2 Trace and determinant

For an n x n matrix, the coefficient of lambda^(n-1) is
minus the trace:

    c_(n-1) = -tr(A)

The constant term is

    c_0 = (-1)^n det(A)

Consequently,

    sum of eigenvalues = tr(A)

and

    product of eigenvalues = det(A)

Both identities include algebraic multiplicities.

### 3.3 Numerical implementation

The repository implements the characteristic polynomial through:

    characteristic_polynomial(matrix)

The implementation uses:

    numpy.poly(A)

The returned coefficients are ordered from the highest power to
the constant term.

For example:

    [1, -5, 6]

represents

    lambda^2 - 5 lambda + 6

Important numerical limitation:

The polynomial coefficients are floating-point approximations.
For large matrices or poorly conditioned eigenvalue problems,
small coefficient errors may produce substantial errors in
the polynomial roots.

For this reason, direct numerical eigensolvers are generally
preferable to calculating polynomial roots for larger matrices.

---

## 4. Eigenvectors and Eigenspaces

For an eigenvalue lambda, the eigenvector equation becomes

    (A - lambda I)v = 0

The eigenspace associated with lambda is

    E_lambda = Null(A - lambda I)

It contains the zero vector and every eigenvector associated
with lambda.

The eigenspace is a vector subspace.

Its dimension is called the geometric multiplicity:

    g(lambda) = dim Null(A - lambda I)

Since the matrix A - lambda I is singular,

    g(lambda) = n - rank(A - lambda I)

where n is the matrix dimension.

### 4.1 Example

Consider

    A = [ 2  0 ]
        [ 0  3 ]

For lambda = 2,

    A - 2I = [ 0  0 ]
             [ 0  1 ]

The null-space equation gives

    v_2 = 0

Therefore,

    E_2 = span{ [1, 0]^T }

For lambda = 3,

    E_3 = span{ [0, 1]^T }

Each eigenspace has dimension one.

### 4.2 Numerical eigenspace calculation using SVD

In floating-point computation, an exact null space is replaced
by a numerical null space.

Let

    B = A - lambda I

The singular value decomposition is

    B = U Sigma V^H

The right singular vectors associated with zero singular values
span the null space of B.

Numerically, singular values below a selected tolerance are
treated as zero.

If the singular values are

    sigma_1 >= sigma_2 >= ... >= sigma_n >= 0

and the numerical rank is r, then the remaining right singular
vectors form a numerical null-space basis.

The repository implements this procedure in:

    eigenspace_basis(matrix, eigenvalue, tolerance=None)

The implementation uses full SVD so that all right-null-space
directions are available, including for rank-deficient matrices.

The numerical geometric multiplicity is the number of basis
vectors returned.

Important limitation:

The numerical eigenspace dimension depends on the selected
singular-value tolerance. An approximate eigenvalue or an
ill-conditioned matrix can make this decision sensitive.

The default tolerance is scaled using the original matrix norm
and the eigenvalue magnitude, rather than only the shifted matrix.

---

## 5. Algebraic and Geometric Multiplicity

An eigenvalue may occur more than once as a root of the
characteristic polynomial.

### 5.1 Algebraic multiplicity

The algebraic multiplicity a(lambda) is the number of times
lambda occurs as a root of the characteristic polynomial.

### 5.2 Geometric multiplicity

The geometric multiplicity g(lambda) is the dimension of
the eigenspace:

    g(lambda) = dim Null(A - lambda I)

For every eigenvalue,

    1 <= g(lambda) <= a(lambda)

The algebraic multiplicity counts the repetition of a root.

The geometric multiplicity counts the number of linearly
independent eigenvectors associated with that eigenvalue.

These quantities need not be equal.

### 5.3 Example: equal multiplicities

Consider

    A = [ 2  0 ]
        [ 0  2 ]

Its characteristic polynomial is

    p_A(lambda) = (lambda - 2)^2

Thus,

    a(2) = 2

Since A - 2I is the zero matrix,

    E_2 = R^2

Therefore,

    g(2) = 2

### 5.4 Example: unequal multiplicities

Consider

    A = [ 2  1 ]
        [ 0  2 ]

Its characteristic polynomial is

    p_A(lambda) = (lambda - 2)^2

Thus,

    a(2) = 2

However,

    A - 2I = [ 0  1 ]
             [ 0  0 ]

The null-space equation gives

    v_2 = 0

Only one linearly independent eigenvector exists.

Therefore,

    g(2) = 1

This matrix has a repeated eigenvalue but is not diagonalizable.

---

## 6. Degeneracy and Near-Degeneracy

An eigenvalue is degenerate when its algebraic multiplicity
is greater than one.

For exact mathematical problems, equality of eigenvalues is
well-defined.

For floating-point calculations, computed eigenvalues may
differ slightly even when the exact eigenvalues are repeated.

Numerical clustering is therefore required.

### 6.1 Eigenvalue clustering

Two computed eigenvalues lambda_i and lambda_j are directly
connected when

    |lambda_i - lambda_j| <= tolerance

The implementation groups eigenvalues using connected-component
clustering.

This makes clustering independent of the order in which the
eigensolver returns eigenvalues.

### 6.2 Cluster diameter

Connected-component clustering is transitive.

For example, three values may satisfy

    |lambda_1 - lambda_2| <= tolerance

    |lambda_2 - lambda_3| <= tolerance

even though

    |lambda_1 - lambda_3| > tolerance

Therefore, the implementation calculates the maximum pairwise
distance within each cluster:

    diameter = max |lambda_i - lambda_j|

This prevents a large connected cluster from automatically
being interpreted as one repeated eigenvalue.

### 6.3 Numerical classifications

The implementation distinguishes:

1. Numerically repeated eigenvalues.
2. Near-degenerate eigenvalue clusters.
3. Distinct eigenvalues.

A cluster is classified as numerically repeated only when
its diameter is no greater than the eigenspace-resolution
tolerance.

A near-degenerate cluster is not assigned a geometric
multiplicity because its members have not been established
as one eigenvalue.

This distinction is important: the eigenspace of the mean
of several distinct eigenvalues is not necessarily the
eigenspace of any of those eigenvalues.

### 6.4 Numerical multiplicity analysis

The repository implements:

    analyze_eigenvalue_multiplicities(
        matrix,
        tolerance=None,
        eigenspace_tolerance=None
    )

It returns:

- Computed eigenvalues.
- Numerical eigenvalue clusters.
- Cluster representatives.
- Cluster diameters.
- Estimated algebraic multiplicities.
- Geometric multiplicities when resolved.
- Eigenspace bases.
- Degeneracy classifications.
- Numerical consistency information.

These results are numerical estimates, not symbolic proofs
of exact multiplicity.

---

## 7. General and Hermitian Eigenvalue Problems

The numerical method used to solve an eigenvalue problem
depends strongly on the matrix structure.

### 7.1 General matrices

For a general square matrix,

    A v = lambda v

eigenvalues may be real or complex.

The repository uses:

    numpy.linalg.eig(A)

Eigenvectors are returned as columns of the eigenvector matrix.

The i-th eigenpair is therefore

    eigenvalues[i]
    eigenvectors[:, i]

### 7.2 Hermitian matrices

A complex matrix is Hermitian when

    A = A^H

where H denotes conjugate transpose.

For Hermitian matrices:

- All eigenvalues are real.
- Eigenvectors belonging to distinct eigenvalues are orthogonal.
- There exists an orthonormal eigenbasis.
- The matrix is unitarily diagonalizable.

The repository uses:

    numpy.linalg.eigh(A)

This specialized solver exploits Hermitian structure.

### 7.3 Automatic solver selection

The function

    eigenvalue_decomposition(matrix, hermitian=None)

supports three modes:

- True: explicitly request the Hermitian solver.
- False: explicitly request the general solver.
- None: detect Hermitian structure automatically.

The implementation uses a scale-aware comparison based on

    ||A - A^H||_2

and

    machine_epsilon * n * ||A||_2

This avoids relying solely on an absolute tolerance that
could incorrectly classify a very small non-Hermitian matrix.

The comparison is a scale-aware numerical test, not a proof of
exact Hermiticity. Matrices accepted by this test are treated as
Hermitian within the selected floating-point threshold.

---

## 8. Eigenpair Residuals and Numerical Validation

A computed eigenpair should satisfy

    A v approximately equals lambda v

The residual vector is

    r = A v - lambda v

Its norm measures the absolute eigenpair error:

    ||r||_2

However, absolute residuals depend on the scale of the
matrix and eigenvector.

The implementation also calculates the normalized residual:

    eta = ||A v - lambda v||_2
          -------------------------------
          (||A||_2 + |lambda|) ||v||_2

A small normalized residual indicates that the computed
eigenpair satisfies the eigenvalue equation accurately
relative to the problem scale.

### 8.1 Why scaling is necessary

Very large or very small matrix entries can cause overflow
or underflow in intermediate calculations.

The implementation scales A and lambda by

    s = max(maximum absolute matrix entry, |lambda|)

It then calculates the residual using the scaled quantities.

This preserves the normalized residual mathematically while
reducing the risk of overflow.

The residual is converted back to the original scale.
If that residual cannot be represented as a finite floating-point
number, the implementation raises an error rather than silently
returning corrupted values.

### 8.2 Interpretation

A small residual is evidence that a computed eigenpair
satisfies the eigenvalue equation.

However, a small residual does not necessarily imply that
the eigenvalue itself has small forward error.

For a non-normal or ill-conditioned matrix, eigenvalues can
be highly sensitive to perturbations.

Residual accuracy and eigenvalue conditioning are different
numerical concepts.

---

## 9. Diagonalizability: Connection to Multiplicity

A matrix is diagonalizable if there exists an invertible
matrix P and a diagonal matrix D such that

    A = P D P^(-1)

The columns of P are linearly independent eigenvectors.

An n x n matrix is diagonalizable if and only if it has
n linearly independent eigenvectors.

For each distinct eigenvalue lambda_i, let g(lambda_i)
denote its geometric multiplicity.

The total number of linearly independent eigenvectors is

    sum_i g(lambda_i)

The matrix is diagonalizable precisely when

    sum_i g(lambda_i) = n

An equivalent condition is that, for every eigenvalue,
its geometric multiplicity equals its algebraic multiplicity.

Hermitian matrices are always diagonalizable because they
possess an orthonormal eigenbasis.

---

## 10. Physical Interpretation in Quantum Mechanics

In quantum mechanics, an observable is represented by
a Hermitian operator.

For an observable A, the eigenvalue equation is

    A |a_n> = a_n |a_n>

The eigenvalues a_n represent possible measurement outcomes.

The corresponding eigenvectors represent states with
definite values of that observable.

For a Hermitian operator:

- Eigenvalues are real.
- Eigenstates associated with distinct eigenvalues are orthogonal.
- Degenerate eigenvalues can have multidimensional eigenspaces.

### 10.1 Degeneracy

A degenerate energy eigenvalue means that more than one
linearly independent state has the same energy.

For a Hamiltonian H,

    H |psi_n> = E_n |psi_n>

If several independent states share the same E_n,
the energy level is degenerate.

Degeneracy can arise from symmetries of the physical system.

Examples include rotational symmetry and spin-related
degeneracy in appropriate Hamiltonians.

### 10.2 Numerical importance

When calculating quantum eigenstates, numerical eigensolvers
may return different orthonormal bases within the same
degenerate eigenspace.

The individual eigenvectors may therefore differ between
computations even when the eigenspace is physically identical.

For degenerate systems, comparing eigenspaces or projection
operators is often more meaningful than comparing individual
eigenvectors.

---

## 11. Numerical Limitations and Interpretation

The implemented algorithms are numerical methods.

Their results depend on floating-point precision,
matrix conditioning, solver accuracy, and tolerance choices.

Important limitations include:

1. Characteristic polynomial coefficients may lose accuracy
   for large or poorly conditioned matrices.

2. Numerical eigenvalue clusters depend on the clustering
   tolerance.

3. Numerical eigenspace dimensions depend on the
   singular-value tolerance.

4. Near-degenerate eigenvalues may be difficult to distinguish
   from repeated eigenvalues.

5. A small eigenpair residual does not guarantee small
   eigenvalue forward error for ill-conditioned problems.

6. Eigenvectors are not unique: multiplication by a nonzero
   scalar produces another valid eigenvector.

7. For complex eigenvectors, a global phase does not change
   the represented one-dimensional eigenspace.

8. Within a degenerate eigenspace, any valid basis spanning
   the same subspace is mathematically acceptable.

Therefore, numerical results should be interpreted together
with residuals, tolerances, matrix structure, and conditioning.

---

## 12. Repository API Reference

The eigenvalue implementation is organized in:

    src/linear_algebra/eigenvalues/

### Input validation

    validate_eigenvalue_matrix(matrix, name="Matrix")

Checks that the matrix is finite, numerical, nonempty, and square.

### Characteristic polynomial

    characteristic_polynomial(matrix)

Returns the numerical characteristic polynomial coefficients
in descending powers.

### Eigenvalue decomposition

    eigenvalue_decomposition(matrix, hermitian=None)

Returns eigenvalues, eigenvectors, solver information,
and eigenpair residuals.

### Eigenspace basis

    eigenspace_basis(matrix, eigenvalue, tolerance=None)

Returns a numerical SVD-based eigenspace basis and its
geometric multiplicity.

### Multiplicity analysis

    analyze_eigenvalue_multiplicities(
        matrix,
        tolerance=None,
        eigenspace_tolerance=None
    )

Estimates algebraic and geometric multiplicities and
classifies numerical degeneracy.

---

## 13. Summary

Eigenvalue theory identifies invariant directions of
linear transformations.

The characteristic polynomial determines the eigenvalues.
The null space of A - lambda I determines the eigenspace.
Algebraic multiplicity counts repeated roots, while geometric
multiplicity counts independent eigenvectors.

The distinction between these multiplicities determines
whether a matrix has enough eigenvectors to be diagonalized.

For numerical calculations, exact mathematical equality
must be replaced by carefully selected tolerances.

The implementation therefore combines general and Hermitian
eigensolvers, SVD-based eigenspace calculations, eigenvalue
clustering, multiplicity analysis, and normalized residual
validation.

These methods provide the foundation for the subsequent
study of diagonalization, matrix decompositions, and
quantum-mechanical operator analysis.
