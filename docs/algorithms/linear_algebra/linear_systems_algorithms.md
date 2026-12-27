# Algorithms for Linear Systems

## 1. Overview

This document describes the computational algorithms implemented
in the linear systems module.

The four algorithms are:

1. Gaussian elimination with partial pivoting.
2. Gauss-Jordan elimination.
3. LU decomposition with partial pivoting.
4. Rank-based classification of linear systems.

The algorithms operate on real-valued and complex-valued matrices,
subject to the numerical limitations of floating-point arithmetic.

---

## 2. Gaussian Elimination

### 2.1 Objective

Given a square system

    A x = b

transform the coefficient matrix into upper-triangular form
and calculate the solution using backward substitution.

### 2.2 Algorithm

1. Validate the coefficient matrix and right-hand-side vector.
2. Preserve copies of the original matrix and vector.
3. Calculate a numerical pivot tolerance.
4. For each pivot column:
   - Select the remaining row with the largest absolute pivot.
   - Exchange rows when necessary.
   - Check whether the pivot is numerically zero.
   - Eliminate all entries below the pivot.
5. Solve the resulting upper-triangular system using backward substitution.
6. Calculate the residual using the original system.
7. Return the solution and numerical diagnostics.

### 2.3 Pseudocode

    INPUT A, b

    Validate A and b
    A_original = copy(A)
    b_original = copy(b)

    FOR each pivot column k:

        Select row p with largest |A[p,k]|

        IF pivot is numerically zero:
            STOP: singular system

        Exchange rows k and p

        FOR each row i below k:

            factor = A[i,k] / A[k,k]

            A[i,k:] = A[i,k:] - factor*A[k,k:]
            b[i] = b[i] - factor*b[k]

    Solve U*x = transformed_b
    using backward substitution

    residual = A_original*x - b_original

    OUTPUT solution, residual

### 2.4 Computational complexity

For an n x n dense matrix:

- Forward elimination: O(n^3).
- Backward substitution: O(n^2).
- Total: O(n^3).

The dominant cost is forward elimination.

### 2.5 Numerical considerations

Partial pivoting reduces the risk of division by very small
pivot elements.

The implementation uses a tolerance based on machine precision,
matrix dimension and matrix scale.

A computed solution is checked against the original system
using its residual.

### 2.6 Python implementation

File:

    src/linear_algebra/linear_systems/gaussian_elimination.py

Main function:

    gaussian_elimination(A, b, tolerance=None)

---

## 3. Gauss-Jordan Elimination

### 3.1 Objective

Transform the augmented matrix [A | b] into reduced row
echelon form.

For a nonsingular square system, the final augmented matrix
has the form:

    [ I | x ]

### 3.2 Algorithm

1. Validate A and b.
2. Construct the augmented matrix.
3. Determine a numerical pivot tolerance.
4. For each pivot column:
   - Select a suitable pivot using partial pivoting.
   - Exchange rows if necessary.
   - Normalize the pivot row.
   - Eliminate the pivot-column entries in every other row.
5. Extract the solution.
6. Calculate the residual using the original system.

### 3.3 Pseudocode

    INPUT A, b

    Validate A and b
    augmented = [A | b]

    FOR each pivot column k:

        Select largest available pivot

        IF pivot is numerically zero:
            STOP: singular system

        Exchange pivot rows

        Normalize pivot row

        FOR every row i except k:

            factor = augmented[i,k]

            augmented[i,:] =
                augmented[i,:] - factor*augmented[k,:]

    Extract solution from reduced augmented matrix

    Calculate residual using original A and b

    OUTPUT solution, reduced augmented matrix, residual

### 3.4 Computational complexity

For an n x n dense system:

- Elimination: O(n^3).
- Solution extraction: O(n).

The overall complexity is O(n^3).

Gauss-Jordan elimination generally performs more arithmetic
than Gaussian elimination because entries above and below
each pivot are eliminated.

### 3.5 Python implementation

File:

    src/linear_algebra/linear_systems/gauss_jordan.py

Main function:

    gauss_jordan(A, b, tolerance=None)

---

## 4. LU Decomposition with Partial Pivoting

### 4.1 Objective

Factorize a square matrix into triangular matrices:

    P A = L U

where:

- P is a permutation matrix.
- L is unit lower triangular.
- U is upper triangular.

The factorization is then used to solve linear systems.

### 4.2 Doolittle factorization

The Doolittle convention sets the diagonal of L equal to one.

Elimination multipliers are stored in L.

The upper-triangular matrix U stores the results of elimination.

### 4.3 Algorithm

1. Validate the square coefficient matrix.
2. Initialize:
   - U as a copy of A.
   - L as the identity matrix.
   - P as the identity matrix.
3. For each pivot column:
   - Select the largest available pivot.
   - Exchange rows in U and P.
   - Exchange previously calculated entries of L.
   - Calculate elimination multipliers.
   - Store multipliers in L.
   - Eliminate entries below the pivot in U.
4. Return P, L and U.

### 4.4 Pseudocode

    INPUT A

    U = copy(A)
    L = identity(n)
    P = identity(n)

    FOR each pivot column k:

        Select row p with largest |U[p,k]|

        IF pivot is numerically zero:
            STOP: singular matrix

        IF p differs from k:

            Exchange rows in U
            Exchange rows in P
            Exchange previously calculated columns in L

        FOR each row i below k:

            factor = U[i,k] / U[k,k]

            L[i,k] = factor

            U[i,k:] = U[i,k:] - factor*U[k,k:]

            Set U[i,k] = 0

    OUTPUT P, L, U

### 4.5 Forward substitution

Once

    P A = L U

has been calculated, transform the original system:

    A x = b

into

    L U x = P b

Introduce an intermediate vector y:

    L y = P b

For each row i:

    y[i] = (b[i] - sum(L[i,j]*y[j], j < i)) / L[i,i]

### 4.6 Backward substitution

After obtaining y, solve:

    U x = y

Starting from the last row:

    x[i] = (y[i] - sum(U[i,j]*x[j], j > i)) / U[i,i]

### 4.7 Computational complexity

For a dense n x n matrix:

- LU factorization: O(n^3).
- Forward substitution: O(n^2).
- Backward substitution: O(n^2).

Total:

    O(n^3)

For each additional right-hand-side vector using existing
LU factors, the solution requires O(n^2) operations.

### 4.8 Python implementation

File:

    src/linear_algebra/linear_systems/lu_solver.py

Main functions:

    lu_decomposition(matrix, tolerance=None)

    lu_solve_from_factors(P, L, U, b)

    lu_solve(matrix, b, tolerance=None)

---

## 5. Rank-Based Classification of Linear Systems
### 5.1 Objective

Classify a possibly rectangular system:

    A x = b

into one of three categories:

- Unique solution.
- Infinitely many solutions.
- No exact solution.

The classification follows the Rouché–Capelli theorem:

    rank(A) = rank([A | b])  -> consistent

    rank(A) < rank([A | b])  -> inconsistent

For numerical computation, the ranks and consistency
must be estimated using floating-point tolerances.

### 5.2 Singular Value Decomposition

The implementation computes the full singular value decomposition:

    A = U Sigma Vh

The singular values are arranged in descending order:

    sigma_1 >= sigma_2 >= ... >= 0

The numerical rank is the number of singular values
larger than the selected rank tolerance.

When the user does not supply a tolerance:

    tolerance = eps * max(m,n) * sigma_max

where:

- eps is machine precision.
- m is the number of rows.
- n is the number of columns.
- sigma_max is the largest singular value.

The numerical rank is therefore:

    rank(A) = number of singular values > tolerance

The rank is estimated independently of b.

### 5.3 Consistency through orthogonal projection

Let U_r contain the left singular vectors associated
with the retained singular values.

These vectors form an orthonormal basis for the
numerically estimated column space of A.

The orthogonal projection of b onto Col(A) is:

    b_projected = U_r U_r^H b

The component outside the column space is:

    r_consistency = b - b_projected

Its norm measures the distance from b to the
numerically estimated column space.

The system is classified as consistent when:

    ||r_consistency||_2 <= consistency_tolerance

The default consistency tolerance is:

    eps * max(m,n) * ||b||_2

A user may supply a separate consistency tolerance.

Special case:

If rank(A) = m, the matrix has full row rank.
Its column space spans the entire m-dimensional output
space. Consequently, every b is mathematically consistent.

### 5.4 Augmented rank

Because only one column is appended to A, the augmented
rank can increase by at most one.

The implementation infers:

    rank([A | b]) = rank(A)       if consistent

    rank([A | b]) = rank(A) + 1   if inconsistent

This avoids independently estimating the augmented
matrix rank using a potentially misleading common
singular-value threshold.

### 5.5 Constructing a minimum-norm solution

Using the retained singular vectors, the implementation
calculates:

    x_p = V_r Sigma_r^(-1) U_r^H b

This is the minimum-norm least-squares solution associated
with the retained singular values.

For a numerically consistent system, it is a particular
solution of the truncated numerical-rank model. Its residual
against the original system should still be examined because
discarded singular directions and floating-point tolerances
can produce a nonzero residual.

For an inconsistent system, it is a minimum-norm
least-squares candidate, not an exact solution.

### 5.6 Null-space basis

The remaining right singular vectors span the numerical
null space of A.

The basis is constructed as:

    N = Vh[rank(A):, :]^H

Every solution of a consistent system can be written as:

    x = x_p + N c

where c is an arbitrary coefficient vector.

### 5.7 Classification conditions

For n unknowns:

| Condition | Classification |
|---|---|
| Inconsistent | No solution |
| Consistent and rank(A) = n | Unique solution |
| Consistent and rank(A) < n | Infinitely many solutions |

The nullity is:

    nullity(A) = n - rank(A)

### 5.8 Algorithm

1. Validate A and b.
2. Convert them to a common numerical dtype.
3. Compute the full SVD of A.
4. Determine numerical rank using the singular values of A.
5. Construct the retained left and right singular vectors.
6. Project b onto the estimated column space of A.
7. Calculate the consistency residual.
8. Compare its norm with the consistency tolerance.
9. Infer the augmented rank.
10. Calculate the minimum-norm least-squares candidate.
11. Construct the null-space basis.
12. Classify the system.
13. Calculate the residual against the original system.

### 5.9 Python implementation

File:

    src/linear_algebra/linear_systems/system_analysis.py

Main function:

    classify_linear_system(
        A,
        b,
        tolerance=None,
        consistency_tolerance=None
    )


### 5.10 Interpretation of returned solution fields

The classifier returns three distinct solution-related fields.

| Field | Meaning |
|---|---|
| `solution` | Solution when the system is classified as having a unique solution; otherwise `None`. |
| `particular_solution` | Minimum-norm solution candidate when the system is classified as consistent; otherwise `None`. |
| `least_squares_solution` | Minimum-norm least-squares candidate, including for inconsistent systems. |

The returned residual is calculated against the original system:

    residual = A @ least_squares_solution - b

Its Euclidean norm is reported as `residual_norm`.

For an inconsistent system, the least-squares candidate is not an exact solution. Its residual measures how closely it satisfies the original equations.

The consistency residual is different: it measures the component of the right-hand side outside the numerically retained column space of the coefficient matrix.

The classification is numerical and depends on the selected rank and consistency tolerances. Therefore, a system classified as consistent may have a small nonzero residual.

---

## 6. Numerical Tolerance Validation

### 6.1 Purpose

Numerical tolerances determine when a computed pivot
or singular value is treated as numerically zero.

An invalid tolerance can cause incorrect rank estimates,
incorrect singularity decisions, or unreliable solutions.

### 6.2 Validation requirements

The shared tolerance validator rejects:

- Boolean values.
- Complex values.
- Strings and non-numeric values.
- Negative values.
- NaN and infinity.

A non-negative real number is accepted.

When no tolerance is supplied, each solver calculates
a default tolerance based on machine precision,
matrix dimension and matrix scale.

For the square elimination solvers, the default is:

    tolerance = eps * n * max(abs(A))

where n is the matrix dimension.

The system classifier uses a singular-value-based
tolerance instead.

### 6.3 Implementation

Shared validator:

    src/linear_algebra/linear_systems/numerical_validation.py

Function:

    validate_tolerance(
        tolerance,
        default_tolerance,
        name="tolerance"
    )

The system classifier also validates its rank and
consistency tolerances in system_analysis.py.

---

## 7. Residual and Backward-Error Analysis

### 7.1 Residual

For a computed solution x_hat, the residual is:

    r = A*x_hat - b

The absolute residual norm is:

    residual_norm = ||A*x_hat - b||_2

A zero residual indicates that the computed solution
satisfies the supplied system in the working arithmetic.

A small residual alone does not guarantee a small
solution error, particularly for ill-conditioned systems.

### 7.2 Spectral matrix norm

The implementation calculates:

    matrix_norm_2 = ||A||_2

This is the spectral norm, equal to the largest singular
value of A.

It measures the maximum amplification of a vector
under multiplication by A.

### 7.3 Normwise relative backward-error indicator

The implementation calculates:

    eta = ||A*x_hat - b||_2 /
          (||A||_2 * ||x_hat||_2 + ||b||_2)

This is a standard normwise relative backward-error
indicator for the computed solution.

It measures the residual relative to the scale of the
matrix, solution and right-hand side.

A small value indicates that the computed solution has
a small residual relative to the scale of the original
problem, under the stated normwise error measure.

It is an indicator of backward accuracy, not a direct
measure of the difference between the computed solution
and the exact solution.

### 7.4 Zero-denominator case

If:

    ||A||_2 * ||x_hat||_2 + ||b||_2 = 0

the implementation handles the result explicitly:

- Zero residual gives backward error zero.
- Nonzero residual gives infinite backward error.

For finite, dimensionally compatible inputs, a zero
denominator also implies a zero residual. The infinite
case is retained as defensive handling.

### 7.5 Backward error and forward error

The forward error measures the difference between
the computed solution and the exact solution:

    forward_error = ||x_hat - x_exact||_2

These quantities describe different properties.

A small backward error can coexist with a large forward
error when the system is ill-conditioned.

### 7.6 Scale invariance

In exact arithmetic, uniformly scaling A and b by
a nonzero scalar does not change the normwise
relative backward-error indicator.

Small deviations may occur in floating-point arithmetic
because of rounding and cancellation.

### 7.7 Python implementation

File:

    src/linear_algebra/linear_systems/residual_analysis.py

Main function:

    analyze_linear_system_residual(A, x, b)

---

## 8. Solver Diagnostic Outputs

The Gaussian elimination, Gauss-Jordan and LU-based
solvers calculate their diagnostics using the original
coefficient matrix and right-hand-side vector.

The shared diagnostic function returns:

| Output | Meaning |
|---|---|
| solution | Computed solution vector |
| residual | Vector A*x - b |
| residual_norm | Euclidean norm of the residual |
| matrix_norm_2 | Spectral norm of A |
| solution_norm_2 | Euclidean norm of the solution |
| rhs_norm_2 | Euclidean norm of b |
| backward_error | Normwise relative backward-error indicator |

Using the original system is important because elimination
modifies the working matrix and right-hand side.

The table lists the shared diagnostic fields included
in each solver's return dictionary. Each solver also
returns algorithm-specific information:

- Gaussian elimination returns the upper-triangular
  matrix and transformed right-hand side.
- Gauss-Jordan elimination returns the reduced
  augmented matrix.
- LU-based solving returns the permutation, lower-
  triangular and upper-triangular factors.

These diagnostics provide a common basis for comparing
the three direct solvers.

---

## 9. Numerical Validation Strategy

Each algorithm is tested using several categories.

### 9.1 Standard systems

Known systems with analytically calculated solutions.

### 9.2 Pivoting cases

Systems requiring row exchanges to obtain a usable pivot.

### 9.3 Complex systems

Systems containing complex coefficients and solutions.

### 9.4 Singular systems

Systems that cannot be solved uniquely using the square-system
solvers.

### 9.5 Rectangular systems

Systems with different numbers of equations and unknowns.

### 9.6 Invalid inputs

Examples include:

- Incompatible dimensions.
- Incorrect vector shapes.
- Non-finite values.
- Invalid numerical tolerances.

### 9.7 Residual verification

For each calculated solution, verify:

    residual = A_original @ x - b_original

The residual must be consistent with the expected numerical
precision of the problem.

For LU decomposition, also verify:

    P @ A = L @ U

This independently checks the correctness of the factorization.

---

## 10. Computational Complexity Comparison

For dense square systems of dimension n:

| Algorithm | Dominant computational cost |
|---|---|
| Gaussian elimination | O(n^3) |
| Gauss-Jordan elimination | O(n^3) |
| LU factorization | O(n^3) |
| Forward substitution | O(n^2) |
| Backward substitution | O(n^2) |
| LU solve using existing factors | O(n^2) |
| Full SVD classification | O(n^3) |

The SVD-based classification also requires storage
for singular vectors and the resulting null-space basis.

For a dense m-by-n matrix, a conventional full SVD
has computational cost on the order of

    O(m*n*min(m,n))

The precise cost depends on the decomposition algorithm
and whether full singular-vector matrices are constructed.
The storage requirement also depends on the dimensions
of the singular-vector matrices and the null-space basis.

---

## 11. Numerical Limitations

The algorithms use floating-point arithmetic.
Consequently, their results are affected by:

1. Finite machine precision.
2. Rounding errors during arithmetic operations.
3. Cancellation during elimination and residual calculation.
4. Ill-conditioning of the coefficient matrix.
5. The choice of numerical rank and consistency tolerances.
6. Overflow and underflow for extreme numerical scales.

Partial pivoting improves the numerical stability
of Gaussian elimination and LU factorization, but
does not eliminate all numerical errors.

Numerical stability concerns the behaviour of an
algorithm under floating-point perturbations.
Conditioning, in contrast, is an inherent property
of the mathematical problem and describes its
sensitivity to perturbations in the input.

A stable algorithm cannot make an intrinsically
ill-conditioned problem well-conditioned.

SVD provides a robust framework for estimating
numerical rank, but the estimated rank still depends
on the selected tolerance.

### 11.1 SVD truncation and numerical solutions

The SVD-based classifier retains singular values according
to the selected numerical-rank tolerance.

Singular values below that threshold are treated as zero
in the numerical model.

Consequently:

- The estimated rank depends on the tolerance.
- The constructed null-space basis corresponds to the
  numerically retained rank.
- The minimum-norm least-squares candidate is calculated
  using the retained singular components.

For an ill-conditioned matrix, changing the rank tolerance
can change the calculated solution and null-space dimension.

The least-squares candidate is calculated in the truncated
numerical-rank model. Its residual is nevertheless evaluated
against the original coefficient matrix and right-hand side.

### 11.2 Stable norm calculations and extreme scales

The implementation uses scaled norm calculations to reduce
intermediate overflow and underflow.

The vector norm is calculated after scaling its components
by their maximum absolute magnitude.

The matrix spectral norm similarly uses a scaled matrix
before performing the singular-value calculation.

These techniques improve numerical behaviour over a wide
range of finite input scales.

However, they cannot represent a mathematically valid norm
that exceeds the floating-point representation range.
Such a result may still become infinite.

### 11.3 Residual calculation and overflow

Finite input values do not guarantee that every intermediate
arithmetic operation remains finite.

In particular, the matrix-vector product

    A @ x

may overflow for extreme input magnitudes.

The residual-analysis implementation checks whether the
calculated residual contains non-finite values.

If it does, the implementation raises FloatingPointError
rather than reporting a misleading residual norm or
backward-error value.

Residual and backward-error diagnostics should therefore
be interpreted together with the condition of the system
and the numerical range of the calculations.

---

## 12. Conclusion

Gaussian elimination and Gauss-Jordan elimination provide
direct row-reduction methods.

LU decomposition provides a reusable matrix factorization.

SVD-based classification determines the existence and
number of solutions for rectangular and square systems.

Residual and backward-error analysis provide numerical
diagnostics for evaluating computed solutions.

Together, these algorithms form the computational
foundation of the linear systems module.
