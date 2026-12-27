# Results: Numerical Solution of Linear Systems

## 1. Overview

This document records the implementation and testing results
of the linear systems module.

The module contains four numerical approaches:

1. Gaussian elimination with partial pivoting.
2. Gauss-Jordan elimination.
3. LU decomposition with partial pivoting.
4. SVD-based classification of linear systems.

The objective is to provide reliable numerical solutions,
diagnostics, and mathematical classification.

---

## 2. Implemented Components

| Component | Main functionality |
|---|---|
| Gaussian elimination | Forward elimination and backward substitution |
| Gauss-Jordan | Reduced row-echelon form solution |
| LU decomposition | Partial-pivoting matrix factorization |
| LU solver | Reusable factorization-based solution |
| System analysis | Consistency, uniqueness, and null-space analysis |

---

## 3. Mathematical Conventions

The LU implementation uses:

    P A = L U

where P is a permutation matrix, L is lower triangular,
and U is upper triangular.

The residual is defined as:

    r = A x - b

The numerical rank is estimated using singular values
and a floating-point tolerance.

---

## 4. Test Coverage

The individual test files cover the following cases.

| Test module | Number of tests |
|---|---:|
| Gaussian elimination | 10 |
| Gauss-Jordan elimination | 10 |
| LU solver and decomposition | 11 |
| Linear-system classification | 29 |
| **Total for Phase 04** | **60** |

The tests cover:

- Systems with known solutions.
- Row exchanges and partial pivoting.
- Singular matrices.
- Complex-valued systems.
- Overdetermined systems.
- Underdetermined systems.
- Inconsistent systems.
- Infinitely many solutions.
- Invalid input dimensions.
- Non-finite input values.
- Residual verification.

---

## 5. Algorithmic Results

### 5.1 Gaussian elimination

The implementation transforms a nonsingular square matrix
into upper-triangular form and obtains the solution using
backward substitution.

Partial pivoting is used to improve numerical robustness.

The final solution is checked against the original system
using the residual.

### 5.2 Gauss-Jordan elimination

The implementation reduces the augmented matrix to
reduced row-echelon form.

For a nonsingular square system, the solution is obtained
directly from the reduced augmented matrix.

### 5.3 LU decomposition

The implementation produces permutation, lower-triangular,
and upper-triangular factors.

The factors can be reused for multiple right-hand-side vectors.

### 5.4 Linear-system classification

The implementation calculates the SVD of the coefficient
matrix and estimates its numerical rank using a rank tolerance.

It projects the right-hand-side vector onto the numerical
column space of the coefficient matrix. A separate
consistency tolerance determines whether the system is
numerically consistent.

For consistent systems, it calculates a minimum-norm
particular solution and a null-space basis using the retained
and remaining right singular vectors, respectively.

The augmented rank is inferred from the consistency decision
rather than calculated using a common threshold on the
augmented matrix.

---

## 6. Numerical Verification

The numerical solution is evaluated using:

    r = A x - b

and:

    ||r||_2

The residual is calculated using the original coefficient
matrix and right-hand-side vector.

The residual provides a measure of how closely the
computed solution satisfies the original equations.

It is not, by itself, a complete measure of forward accuracy.

---

## 7. Test Execution

The full project test suite can be executed using:

    python -m pytest -v

To execute only the Phase 04 tests:

    python -m pytest -v \
        tests/test_gaussian_elimination.py \
        tests/test_gauss_jordan.py \
        tests/test_lu_solver.py \
        tests/test_system_analysis.py

The individual Phase 04 test modules are expected to contain 60 test cases. Verify this count using pytest.

Record the actual full-suite result after executing the
test command. Do not infer the total project test count
from the Phase 04 test count.

---

## 8. Interpretation and Limitations

The implementations provide educational and computational
tools for solving and classifying linear systems.

Numerical results depend on floating-point precision,
pivot selection, matrix conditioning, and tolerance choices.

A small residual does not necessarily imply a highly
accurate solution for an ill-conditioned system.

Numerical rank is also tolerance-dependent.

For large sparse systems, dedicated sparse matrix methods
may be more efficient.

---

## 9. Conclusion

Phase 04 implements four complementary approaches to
linear systems.

The module connects elimination methods, matrix
factorization, rank theory, null spaces, and numerical
verification.

It establishes the computational foundation for later
topics in linear algebra, including eigenvalue problems,
matrix decompositions, and numerical stability.
