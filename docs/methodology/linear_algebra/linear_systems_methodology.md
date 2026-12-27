# Methodology: Numerical Solution of Linear Systems

## 1. Objective

This document describes the numerical methodology used by the
linear systems module.

The module implements four approaches:

1. Gaussian elimination with partial pivoting.
2. Gauss-Jordan elimination.
3. LU decomposition with partial pivoting.
4. SVD-based classification of linear systems.

The implementations support real-valued and complex-valued systems
subject to floating-point numerical limitations.

---

## 2. Computational Environment

The implementation uses Python and NumPy.

NumPy provides:

- Matrix and vector representations.
- Floating-point data types.
- Matrix multiplication.
- Singular value decomposition.
- Numerical residual calculations.
- Machine precision information.

The project uses a virtual environment to isolate dependencies.

The Python environment and package versions should be recorded
when producing reproducible numerical results.

---

## 3. Input Validation

Before numerical computation, the input matrix and right-hand-side
vector are checked.

### 3.1 Matrix validation

The coefficient matrix must:

- Be two-dimensional.
- Contain at least one element.
- Contain numerical values.
- Contain only finite values.
- Have the dimensions required by the selected algorithm.

Real and complex numerical matrices are supported.

### 3.2 Right-hand-side validation

The vector must:

- Be one-dimensional.
- Have a length compatible with the matrix.
- Contain finite numerical values.

### 3.3 Preservation of original inputs

The original coefficient matrix and right-hand-side vector are
preserved before elimination.

This is necessary because the residual must be calculated using
the original mathematical system rather than its transformed form.

---

## 4. Data Types and Numerical Representation

The algorithms support:

- Integer-valued input.
- Floating-point input.
- Complex-valued input.

Integer inputs are converted to floating-point representation
before numerical operations.

Complex-valued inputs retain their complex representation.

Floating-point arithmetic introduces rounding errors. Therefore,
computed solutions are numerical approximations rather than
symbolically exact solutions.

---

## 5. Gaussian Elimination Methodology

Gaussian elimination transforms the coefficient matrix into
upper-triangular form.

The implementation uses partial pivoting.

### 5.1 Partial pivoting

At each elimination step, the remaining candidate rows are examined.

The row containing the largest absolute value in the current
pivot column is selected.

This reduces the likelihood of dividing by a very small pivot
when a larger candidate is available.

### 5.2 Forward elimination

Entries below the selected pivot are eliminated.

For a pivot row k and a lower row i:

    m_ik = A_ik / A_kk

The lower row is updated by subtracting the appropriate multiple
of the pivot row.

### 5.3 Backward substitution

After obtaining an upper-triangular system, the unknowns are
calculated from the final equation toward the first equation.

### 5.4 Numerical diagnostics

The implementation calculates the residual:

    r = A_original x - b_original

The residual norm is:

    ||r||_2

A small residual indicates that the computed solution satisfies
the original system approximately.

---

## 6. Gauss-Jordan Methodology

Gauss-Jordan elimination transforms the augmented matrix into
reduced row-echelon form.

The implementation uses partial pivoting.

For each pivot:

1. Select the largest available pivot candidate.
2. Exchange rows when required.
3. Normalize the pivot row.
4. Eliminate entries above and below the pivot.

The resulting augmented matrix directly contains the solution
when the coefficient matrix is nonsingular.

The residual is calculated using the original matrix and vector.

---

## 7. LU Decomposition Methodology

LU decomposition factors a square matrix into lower-triangular
and upper-triangular factors.

The implementation uses Doolittle factorization with partial
pivoting.

The adopted convention is:

    P A = L U

where:

- P is a permutation matrix.
- L is a unit lower-triangular matrix.
- U is an upper-triangular matrix.

### 7.1 Factorization

The algorithm performs elimination while recording the
multipliers in L.

The remaining transformed matrix forms U.

When rows are exchanged, the permutation information is
recorded in P. Previously calculated entries of L are also
exchanged consistently.

### 7.2 Solving with LU factors

Starting from:

    P A = L U

and:

    A x = b

we obtain:

    L U x = P b

First solve:

    L y = P b

using forward substitution.

Then solve:

    U x = y

using backward substitution.

### 7.3 Reusing the factors

Once the factors are available, multiple right-hand-side
vectors can be solved without repeating the factorization.

This is useful when the coefficient matrix remains unchanged.

---

## 8. Classification of Linear Systems

The system-analysis implementation supports rectangular
coefficient matrices.

The mathematical classification follows the Rouché-Capelli
theorem. A system is consistent if and only if:

    rank(A) = rank([A | b])

Let n denote the number of unknowns.

For a consistent system:

- If rank(A) = n, the solution is unique.
- If rank(A) < n, infinitely many solutions exist.

If the system is inconsistent, no solution exists.

The implementation determines numerical consistency using
an SVD-based column-space projection rather than directly
calculating the numerical rank of the augmented matrix.

This avoids allowing the magnitude of b to determine the
numerical rank threshold of A.

---

## 9. SVD-Based Numerical Rank and Consistency

The coefficient matrix is decomposed as:

    A = U Sigma V^H

Here:

- U contains the left singular vectors.
- Sigma contains the singular values.
- V^H is the conjugate transpose of V.

The singular values are arranged in descending order.

### 9.1 Numerical rank

The implementation determines the numerical rank using
the singular values of A.

The default rank tolerance is:

    tolerance = eps * max(A.shape) * sigma_max

where eps is the machine precision of the floating-point
representation and sigma_max is the largest singular value.

Singular values greater than this threshold are retained.

The number of retained singular values defines rank(A).

### 9.2 Column-space projection

Let U_r contain the retained left singular vectors.

The projection of b onto the numerical column space of A is:

    b_projected = U_r @ (U_r^H @ b)

The consistency residual is:

    r_consistency = b - b_projected

Its Euclidean norm measures how far b lies from the
numerical column space.

### 9.3 Consistency decision

The implementation compares the consistency residual norm
with a separate consistency tolerance.

For a rank-deficient matrix, the system is considered
numerically consistent when:

    ||r_consistency||_2 <= consistency_tolerance

A full-row-rank matrix has a column space equal to the
entire equation space. Therefore, every right-hand side
is mathematically consistent in this case.

### 9.4 Augmented rank interpretation

The mathematical relationship remains:

    rank(A) = rank([A | b])  for a consistent system

    rank(A) < rank([A | b])  for an inconsistent system

The implementation infers the augmented rank from the
consistency decision:

- Consistent: rank_augmented = rank_A.
- Inconsistent: rank_augmented = rank_A + 1.

This is a numerical classification based on the chosen
rank and consistency tolerances.

---

## 10. Particular Solutions and Null Spaces

For a consistent system, the implementation calculates
a minimum-norm particular solution using the retained
singular components.

Let:

    A = U Sigma V^H

and let U_r, Sigma_r and V_r represent the retained
singular components.

The particular solution is:

    x_p = V_r Sigma_r^(-1) U_r^H b

This satisfies the system to the accuracy permitted by
floating-point arithmetic and the numerical rank decision.

### 10.1 Null-space basis

The remaining right singular vectors span the numerical
null space of A.

If Vh denotes the conjugate transpose of V, the null-space
basis is constructed from:

    N = Vh[rank_A:, :]^H

The nullity is:

    nullity(A) = number_of_unknowns - rank_A

### 10.2 General solution

Every solution of a consistent system can be expressed as:

    x = x_p + N c

where c is an arbitrary coefficient vector.

For a unique solution, the null space has dimension zero.

For an underdetermined consistent system, the null-space
basis describes the available degrees of freedom.

The zero-rank case is also handled: the minimum-norm
particular solution is the zero vector.

---

## 11. Tolerance and Floating-Point Decisions

Numerical algorithms require thresholds for identifying
pivots or singular values that are effectively zero.

The tolerance policies are not identical across all four
algorithms:

- Gaussian elimination uses a pivot tolerance based on
  the coefficient matrix scale.
- Gauss-Jordan elimination uses a scale-dependent pivot
  tolerance.
- LU decomposition uses a scale-dependent pivot tolerance.
- System classification uses an SVD rank tolerance based
  on the singular values of A.

The system classifier also uses a separate consistency
tolerance to evaluate the projection residual.

The default rank tolerance is based on:

    eps * max(A.shape) * sigma_max

The default consistency tolerance is based on machine
precision, matrix dimensions and the norm of b.

Separating the two tolerances is important. A very large
right-hand-side vector must not artificially change the
estimated numerical rank of the coefficient matrix.

An explicitly supplied tolerance overrides the corresponding
default where supported.

A tolerance that is too large may classify meaningful
numerical information as zero. A tolerance that is too
small may treat floating-point noise as meaningful.

Tolerance selection is therefore part of the numerical
model and must be considered when interpreting results.

---

## 12. Residual-Based Verification

The residual measures the difference between the left-hand
and right-hand sides after substituting the computed solution.

    r = A x - b

The Euclidean residual norm is:

    ||r||_2

The residual is calculated from the original input system.

A small residual is useful evidence that the computed solution
satisfies the equations.

However, a small residual alone does not guarantee that the
solution is accurate when the matrix is ill-conditioned.

Conditioning and backward stability must also be considered
when evaluating numerical reliability.

---

## 13. Testing Methodology

The implementations are tested using several categories
of systems.

### 13.1 Standard systems

- Small nonsingular square matrices.
- Systems with known solutions.
- Systems requiring row exchanges.

### 13.2 Singular systems

- Singular coefficient matrices.
- Rank-deficient systems.
- Systems with dependent equations.

### 13.3 Rectangular systems

- Overdetermined systems.
- Underdetermined systems.
- Systems with inconsistent equations.

### 13.4 Numerical edge cases

- Complex-valued systems.
- Invalid dimensions.
- Non-finite values.
- Incompatible right-hand-side dimensions.
- Numerically singular pivots.

Tests compare computed results with known mathematical
properties and verify residuals where applicable.

---

## 14. Reproducibility

The following practices support reproducible results:

1. Use the project virtual environment.
2. Record Python and package versions.
3. Preserve original input data.
4. Use deterministic test cases.
5. Record numerical tolerances.
6. Preserve computed results and diagnostic information.
7. Maintain version-controlled source code and documentation.

---

## 15. Limitations

The implementations use floating-point arithmetic.

Consequently:

- Numerical rank may depend on tolerance.
- Ill-conditioned systems may produce sensitive solutions.
- A small residual does not necessarily imply a small forward error.
- Exact symbolic arithmetic is not implemented.
- The Gaussian, Gauss-Jordan, and LU solvers are designed
  for square systems.
- The classification routine supports rectangular systems,
  but numerical rank decisions remain tolerance-dependent.

For large sparse systems, specialized sparse solvers may be
more efficient than dense matrix algorithms.

---

## 16. Conclusion

The methodology combines elementary elimination algorithms,
LU factorization, and SVD-based system analysis.

The implementations provide a foundation for studying
linear systems computationally while exposing important
numerical concepts such as pivoting, rank, nullity, residuals,
and floating-point tolerance.
