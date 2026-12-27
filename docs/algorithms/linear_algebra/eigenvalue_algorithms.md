# Numerical Algorithms for Eigenvalues and Eigenspaces

## 1. Purpose

This document describes the computational algorithms implemented in:

    src/linear_algebra/eigenvalues/

The module provides:

1. Input validation.
2. Characteristic polynomial calculation.
3. General and Hermitian eigenvalue solvers.
4. Eigenpair residual analysis.
5. SVD-based eigenspace calculation.
6. Algebraic and geometric multiplicity estimation.
7. Numerical degeneracy and near-degeneracy classification.

The algorithms use NumPy and floating-point numerical linear algebra.

The results are numerical approximations, not exact symbolic proofs.

---

## 2. Input Validation Algorithm

Function:

    validate_eigenvalue_matrix(matrix, name="Matrix")

### Requirements

The input must:

- Be two-dimensional.
- Be nonempty.
- Be square.
- Contain integer, floating-point, or complex numerical values.
- Contain only finite entries.

### Pseudocode

    INPUT: matrix A

    Convert A to a NumPy array.

    IF A is not two-dimensional:
        RAISE ValueError

    IF A has zero rows or columns:
        RAISE ValueError

    IF number of rows != number of columns:
        RAISE ValueError

    IF dtype is not integer, unsigned integer,
       floating-point, or complex:
        RAISE TypeError

    IF A contains NaN or infinity:
        RAISE ValueError

    IF A is integer-valued:
        Convert A to float64

    RETURN validated A

### Complexity

For an n x n matrix:

- Shape checks: O(1).
- Numerical type checks: O(1).
- Finiteness check: O(n^2).
- Integer conversion, when required: O(n^2).

Overall validation cost is O(n^2).

---

## 3. Characteristic Polynomial Algorithm

Function:

    characteristic_polynomial(matrix)

### Mathematical definition

    p_A(lambda) = det(lambda I - A)

For an n x n matrix, the characteristic polynomial is monic
and has degree n.

### Computational method

The implementation uses:

    numpy.poly(A)

NumPy calculates the coefficients of the characteristic
polynomial from the matrix eigenvalue problem.

The returned coefficients are ordered by descending powers.

For example:

    [1, -5, 6]

represents:

    lambda^2 - 5 lambda + 6

### Pseudocode

    INPUT: square matrix A

    A = validate_eigenvalue_matrix(A)

    coefficients = numpy.poly(A)

    IF any coefficient is non-finite:
        RAISE FloatingPointError

    RETURN coefficients

### Complexity

The dominant work is the numerical characteristic-polynomial
calculation.

For dense matrices, the operation has approximately cubic
scaling in matrix dimension, although implementation details
depend on the underlying numerical library.

### Numerical limitations

The coefficients are floating-point approximations.

Characteristic-polynomial coefficients can be sensitive
to rounding errors, particularly for large matrices and
poorly conditioned eigenvalue problems.

For this reason, the direct numerical eigensolver is preferred
when the main objective is to calculate eigenvalues.

---

## 4. General and Hermitian Eigenvalue Solver

Function:

    eigenvalue_decomposition(matrix, hermitian=None)

### 4.1 Solver selection

The implementation supports three modes.

| Input | Behavior |
|---|---|
| hermitian=True | Require Hermitian structure and use `eigh` |
| hermitian=False | Use general `eig` |
| hermitian=None | Detect Hermitian structure automatically |

A matrix is Hermitian when:

    A = A^H

where H denotes conjugate transpose.

### 4.2 Hermitian detection

The implementation calculates:

    error = ||A - A^H||_2

and defines the threshold:

    tolerance = epsilon * n * ||A||_2

where:

- epsilon is machine precision.
- n is the matrix dimension.
- ||A||_2 is the spectral norm.

The matrix is classified as Hermitian when:

    error <= tolerance

This scale-aware test avoids relying on an absolute
comparison tolerance alone.

### 4.3 Solver selection pseudocode

    INPUT: matrix A, hermitian option

    A = validate_eigenvalue_matrix(A)

    Validate hermitian is True, False, or None.

    Calculate:
        matrix_norm = ||A||_2
        hermitian_error = ||A - A^H||_2

    tolerance = epsilon * n * matrix_norm

    is_hermitian = hermitian_error <= tolerance

    IF hermitian is True AND not is_hermitian:
        RAISE ValueError

    IF hermitian is None:
        use_hermitian = is_hermitian
    ELSE:
        use_hermitian = hermitian

    IF use_hermitian:
        eigenvalues, eigenvectors = eigh(A)
    ELSE:
        eigenvalues, eigenvectors = eig(A)

    IF solver does not converge:
        RAISE RuntimeError

    IF results contain non-finite values:
        RAISE FloatingPointError

    RETURN eigenvalues, eigenvectors, solver information

### 4.4 Numerical properties

The Hermitian solver exploits matrix structure and returns
real eigenvalues up to the numerical guarantees of the
underlying implementation.

The general solver supports real and complex eigenvalues.

For dense matrices, standard eigensolver algorithms have
approximately O(n^3) computational complexity.

The exact algorithm depends on the NumPy and LAPACK
implementations.

---

## 5. Eigenpair Residual Algorithm

For each computed eigenpair:

    A v = lambda v

the residual is:

    r = A v - lambda v

The absolute residual norm is:

    rho = ||r||_2

The normalized residual is:

    eta = ||A v - lambda v||_2
          -------------------------------
          (||A||_2 + |lambda|) ||v||_2

The normalized residual is dimensionless and provides
a scale-aware measure of eigenpair accuracy.

### 5.1 Scaling strategy

The implementation defines:

    s = max(maximum absolute entry of A, |lambda|)

When s is nonzero:

    A_scaled = A / s

    lambda_scaled = lambda / s

The scaled residual is:

    r_scaled = A_scaled v - lambda_scaled v

The normalized residual becomes:

    eta = ||r_scaled||_2
          ---------------------------------------------
          (||A_scaled||_2 + |lambda_scaled|) ||v||_2

This is mathematically equivalent to the original
normalized residual.

The residual in original coordinates is recovered using:

    r = s * r_scaled

### 5.2 Pseudocode

    FOR each eigenvalue lambda_i:

        v_i = eigenvectors[:, i]

        v_norm = stable_vector_norm(v_i)

        s = max(max_abs(A), abs(lambda_i))

        IF s == 0:
            residual = zero vector
            residual_norm = 0
            normalized_residual = 0

        ELSE:
            A_scaled = A / s
            lambda_scaled = lambda_i / s

            r_scaled = A_scaled v_i - lambda_scaled v_i

            Check that r_scaled is finite.

            r_scaled_norm = stable_vector_norm(r_scaled)

            denominator =
                (||A_scaled||_2 + abs(lambda_scaled)) * v_norm

            IF denominator == 0:
                normalized_residual = r_scaled_norm
            ELSE:
                normalized_residual =
                    r_scaled_norm / denominator

            r = s * r_scaled

            Check that r is finite.

            residual_norm = stable_vector_norm(r)

        Store residual information.

    RETURN all residuals and normalized residuals

### 5.3 Interpretation

A small normalized residual indicates that the computed
eigenpair satisfies the eigenvalue equation accurately
relative to the matrix and eigenvalue scales.

A small residual does not automatically imply that the
eigenvalue has small forward error.

Eigenvalue conditioning must be considered separately.

### 5.4 Complexity

For n eigenvectors of an n x n dense matrix:

- Each matrix-vector product costs O(n^2).
- There are n eigenpairs.
- Total residual calculation costs O(n^3).

The eigensolver itself is also approximately O(n^3).

---

## 6. Numerical Eigenspace Algorithm Using SVD

Function:

    eigenspace_basis(matrix, eigenvalue, tolerance=None)

### Mathematical problem

For an eigenvalue lambda:

    E_lambda = Null(A - lambda I)

Define:

    B = A - lambda I

The singular value decomposition is:

    B = U Sigma V^H

The right singular vectors corresponding to zero singular
values span Null(B).

### 6.1 Numerical rank

Let the singular values be:

    sigma_1 >= sigma_2 >= ... >= sigma_n >= 0

Given a threshold tau, the numerical rank is:

    r = number of singular values greater than tau

The numerical nullity is:

    n - r

The eigenspace basis is formed from the right singular
vectors associated with singular values less than or
equal to tau.

### 6.2 Default tolerance

The implementation uses:

    matrix_scale = ||A||_2

    eigenvalue_scale = |lambda|

    scale = max(matrix_scale, eigenvalue_scale)

    tau = epsilon * max(A.shape) * scale

An explicitly supplied tolerance is validated before use.

The scale is based on the original matrix and eigenvalue,
rather than only on the shifted matrix.

This avoids an unrealistically small threshold when an
approximate eigenvalue makes A - lambda I very small.

### 6.3 Pseudocode

    INPUT: matrix A, eigenvalue lambda, optional tolerance

    A = validate_eigenvalue_matrix(A)

    Validate lambda is a finite numerical scalar.

    B = A - lambda I

    U, singular_values, Vh = full_svd(B)

    original_matrix_norm = ||A||_2

    scale = max(original_matrix_norm, abs(lambda))

    default_tolerance =
        epsilon * max(A.shape) * scale

    tau = validate_tolerance(
        tolerance,
        default_tolerance
    )

    r = count(singular_values > tau)

    basis = Vh[r:, :] conjugate-transposed

    geometric_multiplicity = number of basis columns

    RETURN:
        basis
        geometric_multiplicity
        numerical_rank
        singular_values
        tau

### 6.4 Complexity

For a dense n x n matrix:

- Constructing A - lambda I: O(n^2).
- Full SVD: O(n^3).
- Extracting the basis: O(n^2).

The SVD dominates the computational cost.

### 6.5 Important limitations

The numerical null space depends on the tolerance.

If the supplied value is not an accurate eigenvalue,
the shifted matrix may not have a sufficiently small
singular value.

Consequently, the returned numerical geometric
multiplicity must be interpreted together with:

- The eigenvalue residual.
- Singular values.
- Selected tolerance.
- Matrix conditioning.

---

## 7. Eigenvalue Clustering Algorithm

Internal function:

    _cluster_eigenvalues(eigenvalues, tolerance)

Computed eigenvalues may contain small numerical differences
even when the underlying exact eigenvalues are repeated.

The implementation groups values in the complex plane.

Two eigenvalues are directly connected when:

    |lambda_i - lambda_j| <= tolerance

### 7.1 Connected-component method

The algorithm uses a disjoint-set structure, also known
as union-find.

Initially, every eigenvalue belongs to its own component.

For each pair:

1. Calculate the complex-plane distance.
2. Compare it with the tolerance.
3. Merge the corresponding components when connected.

After processing all pairs, each component represents
one eigenvalue cluster.

### 7.2 Pseudocode

    INPUT: eigenvalues, tolerance

    Create one component for each eigenvalue.

    FOR every pair (i, j), where i < j:

        distance = abs(lambda_i - lambda_j)

        IF distance <= tolerance:
            merge components containing i and j

    Group eigenvalues by their final component.

    RETURN clusters

### 7.3 Complexity

For m computed eigenvalues:

- Pairwise distance comparisons: O(m^2).
- Union-find operations: approximately O(m^2 alpha(m)).
- Cluster construction: O(m).

Here alpha is the inverse Ackermann function.

Since m = n for an n x n matrix, the clustering procedure
has approximately O(n^2) cost.

### 7.4 Transitive clustering

Connected-component clustering is transitive.

It is possible that:

    |lambda_1 - lambda_2| <= tolerance

    |lambda_2 - lambda_3| <= tolerance

while:

    |lambda_1 - lambda_3| > tolerance

Therefore, a cluster can have a diameter larger than
the original pairwise tolerance.

The implementation explicitly calculates cluster diameter.

---

## 8. Multiplicity Analysis Algorithm

Function:

    analyze_eigenvalue_multiplicities(
        matrix,
        tolerance=None,
        eigenspace_tolerance=None
    )

### 8.1 Two different tolerances

The algorithm uses two independent tolerances.

**Clustering tolerance**

Controls which computed eigenvalues are grouped together.

**Eigenspace tolerance**

Controls numerical rank determination and whether
a multi-value cluster is treated as repeated.

These tolerances serve different purposes and should
not be interpreted as interchangeable.

### 8.2 Numerical scale

The implementation calculates:

    matrix_scale = ||A||_2

    eigenvalue_scale = max(abs(eigenvalues))

    numerical_scale = max(matrix_scale, eigenvalue_scale)

The default tolerance is:

    tau = epsilon * n * numerical_scale

The clustering and eigenspace tolerances are validated
independently.

### 8.3 Classification

For each cluster, calculate:

    algebraic_multiplicity = cluster size

    diameter = maximum pairwise distance

    representative = mean of cluster eigenvalues

A multi-value cluster is numerically repeated when:

    diameter <= eigenspace_tolerance

It is near-degenerate when:

    diameter > eigenspace_tolerance

A singleton is treated as a simple numerical eigenvalue.

### 8.4 Eigenspace calculation

For a singleton or numerically repeated cluster:

1. Calculate the eigenspace of the representative.
2. Obtain the numerical geometric multiplicity.
3. Check whether the geometric multiplicity lies between
   one and the estimated algebraic multiplicity.

The consistency condition is:

    1 <= geometric_multiplicity <= algebraic_multiplicity

For a near-degenerate cluster:

- Geometric multiplicity is None.
- Eigenspace basis is None.
- The cluster is classified as unresolved near-degeneracy.

The implementation does not calculate the eigenspace
of the mean of distinct nearby eigenvalues.

### 8.5 Pseudocode

    INPUT:
        matrix A
        clustering tolerance
        eigenspace tolerance

    Validate A.

    Calculate eigenvalues.

    Determine numerical scale.

    Validate both tolerances.

    clusters = cluster eigenvalues.

    FOR each cluster:

        Calculate cluster diameter.

        algebraic_multiplicity = cluster size

        representative = mean(cluster)

        IF cluster contains multiple values AND
           diameter <= eigenspace tolerance:

            classify as numerically repeated

        ELSE IF cluster contains multiple values:

            classify as near-degenerate

            geometric_multiplicity = None
            basis = None

            CONTINUE

        Calculate eigenspace of representative.

        geometric_multiplicity = dimension of basis

        Check:

            1 <= geometric_multiplicity
                <= algebraic_multiplicity

        Store cluster information.

    RETURN all records and summary classifications

### 8.6 Complexity

For an n x n dense matrix:

- Eigenvalue decomposition: approximately O(n^3).
- Pairwise clustering: O(n^2).
- Cluster diameter calculations: at most O(n^2).
- One SVD per resolved cluster: at most O(n^3) per cluster.

In the worst case, if many distinct eigenvalues are
present, separate eigenspace calculations can make
the total cost approximately O(n^4).

This is an important performance consideration.

The summary field `all_multiplicities_consistent` has three
possible outcomes:

- `True`: every resolved multiplicity estimate is consistent.
- `False`: at least one resolved multiplicity estimate is inconsistent.
- `None`: no confirmed inconsistency exists, but at least one
  cluster remains unresolved because of near-degeneracy.

An unresolved result must not be interpreted as a confirmed
mathematical inconsistency.

For repeated large-scale analyses, eigenspace calculations
should be performed only when their results are required.

---

## 9. Error Handling and Numerical Safeguards

The implementation explicitly handles the following conditions.

| Condition | Behavior |
|---|---|
| Non-square input | ValueError |
| Empty matrix | ValueError |
| Non-numerical input | TypeError |
| NaN or infinity | ValueError |
| Invalid Hermitian option | ValueError |
| Forced Hermitian solver on non-Hermitian matrix | ValueError |
| Eigensolver non-convergence | RuntimeError |
| Non-finite eigensolver output | FloatingPointError |
| SVD non-convergence | RuntimeError |
| Non-finite characteristic coefficients | FloatingPointError |
| Invalid eigenvalue scalar | ValueError |
| Invalid tolerance | Rejected by tolerance validator |
| Unrepresentable original-scale residual | FloatingPointError |

These checks prevent invalid numerical results from
being silently accepted.

---

## 10. Verification Strategy

The following mathematical properties should be tested.

### 10.1 Eigenpair equation

For every returned eigenpair:

    A v_i approximately equals lambda_i v_i

Check the normalized residual.

### 10.2 Characteristic polynomial

For a small matrix, compare the calculated coefficients
with an independently derived characteristic polynomial.

Use simple matrices with analytically known eigenvalues.

### 10.3 Hermitian matrix properties

For Hermitian A:

- Eigenvalues should be real within numerical precision.
- Eigenvectors should be orthonormal.
- The eigensolver should select the Hermitian method
  in automatic mode.

### 10.4 Eigenspace properties

For each calculated basis vector v:

    (A - lambda I)v approximately equals 0

Check that the returned basis vectors are linearly independent.

### 10.5 Multiplicity properties

For known examples, verify:

    geometric multiplicity <= algebraic multiplicity

Test both:

- A diagonal matrix with repeated eigenvalues.
- A defective matrix with unequal algebraic and
  geometric multiplicities.

### 10.6 Near-degeneracy

Construct matrices with eigenvalues separated by
controlled small distances.

Verify that changing the tolerances can change
the numerical classification.

The expected result is a tolerance-dependent numerical
classification, not an exact symbolic proof.

---

## 11. Numerical Interpretation Guidelines

A numerical eigenvalue result should not be accepted
based only on the returned eigenvalues.

A complete analysis should examine:

1. Solver selection.
2. Eigenpair normalized residuals.
3. Matrix structure.
4. Eigenvalue clustering tolerance.
5. Eigenspace tolerance.
6. Singular values of A - lambda I.
7. Matrix conditioning.
8. Algebraic and geometric multiplicity consistency.

For nearly defective or strongly non-normal matrices,
eigenvalue sensitivity can be substantial.

Small residuals alone do not establish that the computed
eigenvalues are insensitive to perturbations.

---

## 12. API Summary

| Function | Purpose |
|---|---|
| validate_eigenvalue_matrix | Validate square finite numerical input |
| characteristic_polynomial | Calculate numerical characteristic coefficients |
| eigenvalue_decomposition | Calculate eigenvalues, eigenvectors and residuals |
| eigenspace_basis | Calculate a numerical eigenspace basis using SVD |
| analyze_eigenvalue_multiplicities | Estimate multiplicities and classify degeneracy |

Internal helper:

    _cluster_eigenvalues

groups numerical eigenvalues using connected components.

---

## 13. Conclusion

The eigenvalue module combines standard numerical linear
algebra methods with explicit validation and diagnostics.

The general eigensolver handles arbitrary square matrices,
while the Hermitian eigensolver exploits additional matrix
structure.

SVD provides a numerical method for identifying eigenspaces.
Connected-component clustering estimates repeated eigenvalues,
and cluster diameter distinguishes numerical degeneracy
from unresolved near-degeneracy.

Residual analysis provides an independent check of the
computed eigenpairs.

Together, these algorithms provide a reproducible foundation
for matrix diagonalization, quantum operator analysis,
and subsequent numerical linear algebra modules.
