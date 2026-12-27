# Theory of Linear Systems

## 1. Introduction

A system of linear equations is a collection of equations involving
unknown variables in which every variable appears only to the
first power.

A general system can be represented as

    a11*x1 + a12*x2 + ... + a1n*xn = b1
    a21*x1 + a22*x2 + ... + a2n*xn = b2
                      ...
    am1*x1 + am2*x2 + ... + amn*xn = bm

The compact matrix representation is

    A x = b

where:

- A is the m x n coefficient matrix.
- x is the n-dimensional unknown vector.
- b is the m-dimensional right-hand-side vector.
- m is the number of equations.
- n is the number of unknowns.

The objective is to determine whether a solution exists and,
if it exists, calculate the solution.

## 2. Geometrical interpretation

Each linear equation represents a geometric constraint.

Examples:

- In two dimensions, one equation represents a line.
- In three dimensions, one equation represents a plane.
- Multiple equations represent intersections of these geometric objects.

Depending on their arrangement, the system may have:

1. One unique intersection.
2. Infinitely many intersections.
3. No common intersection.

This geometrical interpretation is closely related to matrix rank.

## 3. Gaussian elimination

Gaussian elimination transforms a linear system into an
equivalent upper-triangular system using elementary row operations.

The permitted row operations are:

1. Exchange two rows.
2. Multiply a row by a nonzero scalar.
3. Add a multiple of one row to another row.

These operations preserve the solution set.

For a square system, the objective is to obtain

    U x = c

where U is upper triangular.

The unknowns can then be calculated using backward substitution.

### 3.1 Partial pivoting

A pivot is the matrix element used to eliminate entries
below it.

If a pivot is zero, division by that pivot is impossible.

Even when a pivot is nonzero, a very small pivot can amplify
rounding errors.

Partial pivoting selects the element with the largest absolute
value in the current pivot column, among the remaining rows.

The corresponding rows are exchanged before elimination.

Partial pivoting improves numerical robustness, although it
does not eliminate every possible source of numerical error.

## 4. Gauss-Jordan elimination

Gauss-Jordan elimination continues the elimination process
until the coefficient matrix is reduced to reduced row
echelon form.

For a nonsingular square system, the augmented matrix becomes

    [ I | x ]

where I is the identity matrix and x contains the solution.

Unlike Gaussian elimination, Gauss-Jordan elimination eliminates
entries both below and above each pivot.

This makes the solution directly readable from the reduced
augmented matrix.

## 5. LU decomposition

LU decomposition expresses a matrix as a product of
lower-triangular and upper-triangular matrices.

Without row exchanges, the factorization is

    A = L U

where:

- L is lower triangular.
- U is upper triangular.

For the Doolittle convention, the diagonal entries of L are one.

### 5.1 LU decomposition with partial pivoting

In practical numerical computation, row exchanges may be required.

The factorization becomes

    P A = L U

where P is a permutation matrix recording the row exchanges.

The factorization is useful because the original system

    A x = b

can be transformed into

    L U x = P b

Introduce an intermediate vector y:

    L y = P b

After solving for y, solve

    U x = y

The first system is solved by forward substitution.
The second is solved by backward substitution.

### 5.2 Reusing a factorization

If A remains unchanged while several right-hand-side vectors
are considered, its LU factorization only needs to be computed once.

For each new vector b, the two triangular systems can be solved
again using the stored factors.

This is especially useful in repeated numerical simulations.

## 6. Matrix rank

The rank of a matrix is the dimension of its column space.

It is also equal to the dimension of its row space.

Rank measures the number of linearly independent rows or columns.

For a matrix A with n columns, the rank-nullity theorem states

    rank(A) + nullity(A) = n

The nullity is the dimension of the null space:

    Null(A) = { x : A x = 0 }

The null space describes all directions that can be added
to a solution without changing the result of multiplication
by A.

## 7. Classification of linear systems

Consider

    A x = b

Define the augmented matrix

    [A | b]

Let:

    rA   = rank(A)
    rAug = rank([A | b])
    n    = number of unknowns

The Rouché-Capelli theorem gives the following classification.

### 7.1 Unique solution

A unique solution exists if

    rank(A) = rank([A | b]) = n

The system is consistent and has no free variables.

### 7.2 Infinitely many solutions

Infinitely many solutions exist if

    rank(A) = rank([A | b]) < n

The system is consistent but has at least one free variable.

### 7.3 No solution

The system is inconsistent if

    rank(A) < rank([A | b])

The equations contradict one another.

### 7.4 Numerical interpretation

In exact arithmetic, the rank conditions above provide an
unambiguous classification.

In floating-point arithmetic, rank is estimated numerically.
Consequently, the classification depends on numerical tolerances.

This implementation estimates rank(A) independently of b.
The magnitude of the right-hand side must not determine the
numerical rank threshold of the coefficient matrix.

The augmented rank is then inferred using the consistency test
described in Section 10.

Because only one column is appended to A, the augmented rank
can equal rank(A) or exceed it by exactly one.

## 8. General solution of a consistent system

Suppose a system is consistent but has free variables.

Let xp be one particular solution of

    A x = b

Let the columns of N form a basis for the null space of A.

Then every solution can be written as

    x = xp + N c

where c is an arbitrary vector of coefficients.

To verify this expression:

    A x = A(xp + N c)

    A x = A xp + A N c

Since xp is a particular solution,

    A xp = b

Since the columns of N belong to the null space,

    A N = 0

Therefore,

    A x = b

This establishes the general solution.

## 9. Numerical rank and singular value decomposition

In exact mathematics, rank is determined by the number of
nonzero singular values.

In floating-point computation, numerical calculations may
produce tiny nonzero singular values even when the exact
mathematical value is zero.

For this reason, numerical rank is estimated using a tolerance.

If the singular values are

    sigma1 >= sigma2 >= ... >= sigma_min(m,n)

a singular value is counted as numerically nonzero when

    sigma_i > tolerance

### 9.1 Rank tolerance

For a matrix A, a common default numerical threshold is

    tolerance = epsilon * max(m,n) * sigma_max(A)

where:

- epsilon is the machine precision.
- m and n are the dimensions of A.
- sigma_max(A) is its largest singular value.

A user-supplied absolute tolerance can also be used.

The tolerance is a numerical modelling choice. A different
tolerance can produce a different estimated rank, particularly
for ill-conditioned matrices.

### 9.2 Why the coefficient matrix needs its own threshold

The rank of A must be estimated using the singular values of A.

Consider

    A = I

and

    b = [10^16, 10^16]^T

The exact solution is x = b, and rank(A) = 2.

If the rank threshold is calculated from the augmented matrix
[A | b], the large magnitude of b can produce a threshold
larger than the singular values of A.

This can incorrectly classify the identity matrix as having
zero numerical rank.

The implementation therefore determines rank(A) independently
of the magnitude of b.

This separation is essential for reliable numerical
classification when the coefficient matrix and right-hand side
have substantially different scales.

## 10. Numerical consistency testing using SVD

The system A x = b is consistent if and only if b belongs
to the column space of A.

Instead of estimating the rank of the augmented matrix using
a threshold derived from its singular values, consistency can
be tested directly using the singular value decomposition of A.

Write

    A = U Sigma V^H

Suppose the numerical rank of A is r.

Let U_r contain the first r left singular vectors associated
with the retained singular values.

The orthogonal projection of b onto the column space of A is

    b_projected = U_r U_r^H b

The component outside the column space is

    r_b = b - U_r U_r^H b

Its Euclidean norm is

    ||r_b||_2

In exact arithmetic, the system is consistent when

    ||r_b||_2 = 0

In floating-point computation, consistency is accepted when

    ||r_b||_2 <= consistency_tolerance

### 10.1 Consistency tolerance

The default consistency tolerance is

    consistency_tolerance =
        epsilon * max(m,n) * ||b||_2

A user-supplied absolute consistency tolerance can also be used.

The consistency tolerance and rank tolerance serve different
purposes:

- Rank tolerance determines which singular values of A
  are treated as numerically nonzero.
- Consistency tolerance determines whether the component
  of b outside the estimated column space is negligible.

They must not be confused or automatically derived from the
same augmented-matrix scale.

### 10.2 Full-row-rank matrices

If

    rank(A) = m

then the column space of A is the entire m-dimensional
output space.

Therefore, every right-hand-side vector b is consistent.

This is an important property for underdetermined systems
and full-row-rank rectangular matrices.

### 10.3 Augmented rank relationship

Since the augmented matrix adds only one column,

    rank([A | b]) = rank(A)

when b belongs to the column space of A.

Otherwise,

    rank([A | b]) = rank(A) + 1

The implementation uses this relationship to infer the
augmented rank from the numerical consistency test.

### 10.4 Numerical limitations

The consistency test is still a floating-point approximation.

A component outside the estimated column space that is smaller
than the selected consistency tolerance is treated as
numerical noise.

For ill-conditioned or nearly rank-deficient matrices,
classification can depend strongly on the selected tolerances.

The result should therefore be interpreted together with
the numerical rank, consistency residual and tolerances.

A numerically consistent classification does not necessarily
establish exact symbolic consistency.

The classifier works with a numerical approximation to the
column space. Components smaller than the selected consistency
tolerance are treated as numerical noise.

For this reason, a system classified as consistent can have
a small nonzero residual when evaluated against the original
matrix and right-hand side.
## 11. Residuals and numerical verification

A computed solution x_hat may not satisfy the original system
exactly because of floating-point rounding.

The residual is

    r = A x_hat - b

Its Euclidean norm is

    ||r||_2

A small residual indicates that the computed solution satisfies
the equations closely in an absolute sense.

However, residual size alone does not fully describe the
accuracy of a solution.

The condition number of A also matters.

A poorly conditioned matrix can produce a solution that is
highly sensitive to small perturbations in A or b.


### 11.1 Normwise backward error

A useful measure of numerical solution quality is the
normwise relative backward error.

For a computed solution x_hat, define

    eta = ||A x_hat - b||_2 /
          (||A||_2 ||x_hat||_2 + ||b||_2)

where:

- ||A||_2 is the spectral norm of the coefficient matrix.
- ||x_hat||_2 is the Euclidean norm of the computed solution.
- ||b||_2 is the Euclidean norm of the right-hand side.
- ||A x_hat - b||_2 is the residual norm.

This quantity measures the relative size of perturbations
to the matrix and right-hand side that would make the
computed solution an exact solution of a nearby system,
under the corresponding normwise perturbation model.

A small backward error indicates that the computed solution
satisfies a nearby problem accurately.

It does not necessarily indicate that the computed solution
is close to the exact solution of the original problem.

### 11.2 Backward error versus forward error

Let x be the exact solution and x_hat the computed solution.

The forward error measures the difference between them:

    forward_error = ||x_hat - x||_2

A relative forward error can be defined as

    relative_forward_error =
        ||x_hat - x||_2 / ||x||_2

when x is nonzero.

The backward error instead measures the size of a perturbation
to the input data that makes x_hat an exact solution.

These quantities describe different aspects of numerical
accuracy.

For a well-conditioned problem, a small backward error
typically corresponds to a small forward error.

For an ill-conditioned problem, even a very small backward
error may coexist with a large forward error.

The condition number helps explain this difference.

### 11.3 Interpretation and numerical scaling

The backward-error measure is dimensionless and is designed
to be invariant under uniform scaling of A and b, in exact
arithmetic.

For example, replacing A and b by

    A_new = alpha A
    b_new = alpha b

for a nonzero scalar alpha does not change the exact
backward-error value.

In floating-point arithmetic, small differences may occur
because of rounding and cancellation.

The implementation therefore tests numerical behaviour
over several scales rather than requiring bitwise equality.

If the denominator

    ||A||_2 ||x_hat||_2 + ||b||_2

is zero, the implementation returns zero when the residual
is also zero, and infinity otherwise.

### 11.4 Solver diagnostic outputs

Gaussian elimination, Gauss-Jordan elimination and LU-based
solving return a common set of residual diagnostics.

| Output | Meaning |
|---|---|
| solution | Computed solution vector |
| residual | Vector A x_hat - b |
| residual_norm | Euclidean norm of the residual |
| matrix_norm_2 | Spectral norm of A |
| solution_norm_2 | Euclidean norm of the computed solution |
| rhs_norm_2 | Euclidean norm of b |
| backward_error | Normwise relative backward-error indicator |

The SVD-based linear-system classifier also reports residual
information for its minimum-norm least-squares candidate.

Its result fields have distinct meanings:

| Output | Meaning |
|---|---|
| solution | Exact solution when the system has a unique solution; otherwise None |
| particular_solution | Minimum-norm exact solution candidate when the system is classified as consistent; otherwise None |
| least_squares_solution | Minimum-norm least-squares candidate, including for inconsistent systems |
| residual | A times the least-squares candidate minus b |
| residual_norm | Euclidean norm of that residual |

For an inconsistent system, the least-squares candidate is
not an exact solution. Its residual describes how closely
that candidate satisfies the original equations.

The consistency test uses the component of b outside the
numerically retained column space. This consistency residual
is distinct from the residual calculated using the original
matrix and the least-squares candidate.

These diagnostics allow numerical solution quality and
classification decisions to be interpreted together.

## 12. Numerical stability and conditioning

Numerical stability concerns how errors introduced during
computation affect the final result.

Conditioning describes how sensitive the mathematical problem
itself is to perturbations in its input.

These are different concepts:

- Conditioning is a property of the problem.
- Stability is a property of the numerical algorithm.

Partial pivoting improves the practical robustness of Gaussian
elimination and LU factorization.

It does not make an ill-conditioned problem well-conditioned.

### 12.1 Scaled norm calculations

The implementation uses scaled calculations for vector
Euclidean norms and matrix spectral norms.

Scaling reduces the risk of intermediate overflow and
underflow when input values have very different magnitudes.

However, scaling cannot overcome the finite representational
range of floating-point arithmetic. If the true norm exceeds
that range, the computed result may still be infinite.

### 12.2 Residual overflow

Even when all input entries are finite, intermediate
operations such as the matrix-vector product A x can overflow.

The residual-analysis implementation checks the resulting
residual for non-finite values and raises FloatingPointError
when this occurs.

This prevents an invalid residual from being presented
as a trustworthy numerical diagnostic.

### 12.3 Numerical rank and SVD truncation

The SVD-based classifier constructs its numerical solution
and null-space basis using the singular values retained
under the selected rank tolerance.

The resulting minimum-norm least-squares candidate therefore
belongs to the truncated numerical-rank model.

Its residual is evaluated against the original system.
For ill-conditioned problems, the choice of rank tolerance
can influence both the solution candidate and the dimension
of the estimated null space.

## 13. Applications in computational physics

Linear systems appear throughout computational physics.

Examples include:

### 13.1 Finite-difference methods

Discretizing differential equations often produces systems
of algebraic equations.

    A x = b

The unknown vector contains approximate values of the
physical field at discrete spatial points.

### 13.2 Finite-element methods

Finite-element discretization produces matrix equations
involving stiffness matrices, mass matrices and source terms.

### 13.3 Quantum mechanics

Matrix representations of operators and discretized
quantum problems frequently require solving linear systems.

For example, numerical methods may involve systems of the form

    (H - E I) psi = f

where H is a matrix representation of a Hamiltonian,
E is an energy parameter and f is a source vector.

The appropriate numerical method depends on the structure
of the matrix and the physical problem.

## 14. Limitations

The algorithms in this module are numerical algorithms
implemented using finite-precision arithmetic.

Important limitations include:

1. Numerical rank depends on the selected tolerance.
2. Ill-conditioned matrices can produce sensitive solutions.
3. A small residual does not guarantee a small forward error.
4. Partial pivoting improves robustness but cannot prevent
   all numerical difficulties.
5. The basic Gaussian, Gauss-Jordan and LU solvers in this
   phase are designed for square systems.
6. The classification algorithm supports rectangular systems,
   but its numerical conclusions depend on the rank tolerance.

## 15. Summary

This module implements four complementary approaches:

- Gaussian elimination: triangular reduction and back substitution.
- Gauss-Jordan elimination: reduction to reduced row echelon form.
- LU decomposition: reusable triangular factorization.
- System classification: rank-based consistency analysis.

Together, these methods provide a foundation for solving
and analysing linear systems in scientific computing.
