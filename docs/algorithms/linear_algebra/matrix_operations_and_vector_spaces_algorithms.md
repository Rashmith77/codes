# Algorithms: Matrix Operations and Vector Spaces

## 1. Purpose

This document describes the numerical algorithms used by the
matrix operations and vector spaces modules.

It connects the mathematical definitions to their computational
implementations, including validation, pivot selection, tolerances,
numerical limitations and verification.

---

## 2. Matrix Validation

### Algorithm

1. Convert the input into a NumPy array.
2. Check that the input is two-dimensional.
3. Reject empty matrices unless explicitly permitted.
4. Verify that the data type is numeric.
5. Reject NaN and infinite entries.
6. Convert integer matrices to floating-point representation.
7. Preserve complex-valued matrices.

### Numerical considerations

Integer-to-float conversion allows standard numerical linear algebra
routines to operate consistently.

However, floating-point representation cannot exactly represent every
large integer. Applications requiring exact integer arithmetic should
use an exact arithmetic library.

---

## 3. Basic Matrix Operations

### 3.1 Addition and subtraction

For compatible matrices, perform elementwise operations:

\[
C_{ij}=A_{ij}\pm B_{ij}.
\]

Computational complexity:

\[
O(mn).
\]

### 3.2 Matrix multiplication

For A of dimensions \(m\times n\) and B of dimensions \(n\times p\),

\[
C_{ij}=\sum_{k=1}^{n}A_{ik}B_{kj}.
\]

The conventional dense multiplication complexity is

\[
O(mnp).
\]

The implementation delegates multiplication to NumPy, which may use
optimized low-level numerical libraries.

### 3.3 Transpose and conjugate transpose

The transpose exchanges the two matrix axes.

For complex data, the conjugate transpose additionally conjugates
each element.

These operations are generally memory-efficient views or copies
depending on the operation and array layout.

### 3.4 Trace and determinant

Trace is computed from diagonal entries.

The determinant is evaluated using a numerical linear algebra
routine. A logarithmic determinant is useful when the determinant
magnitude is too large or too small for direct representation.

### 3.5 Matrix inverse

The inverse is calculated using a numerical linear algebra routine.

A singular matrix raises an error rather than returning a misleading
inverse.

For solving \(Ax=b\), solving the system directly is generally
preferable to explicitly computing \(A^{-1}\).

---

## 4. Row Reduction

### 4.1 Gaussian elimination

Input: matrix A.

Output: row echelon form.

Procedure:

1. Copy the input matrix.
2. Set the initial pivot row and pivot column.
3. Search the active column for the largest absolute pivot.
4. Exchange rows when necessary.
5. Skip a column when no sufficiently large pivot exists.
6. Normalize or eliminate according to the chosen row-reduction
   convention.
7. Continue until all possible pivots have been processed.

Partial pivoting selects

\[
p=\operatorname*{arg\,max}_{i\ge k}|a_{ik}|.
\]

This avoids using a very small available pivot when a larger one
exists in the same column.

### 4.2 Reduced row echelon form

The reduced row echelon algorithm:

1. Identifies a pivot using partial pivoting.
2. Normalizes the pivot row.
3. Eliminates the pivot-column entries above and below the pivot.
4. Continues through the remaining columns.

The output is the reduced row echelon form.

### Complexity

For a dense \(m\times n\) matrix, elimination generally requires

\[
O(mn\min(m,n))
\]

arithmetic operations.

For a square matrix, this becomes

\[
O(n^3).
\]

---

## 5. Rank Calculation

### 5.1 Rank from RREF

The rank is the number of pivot positions.

Procedure:

1. Calculate the reduced row echelon form.
2. Identify pivot columns.
3. Count the pivots.

This method is useful for understanding the algebraic structure
of a matrix.

### 5.2 Rank from SVD

Calculate

\[
A=U\Sigma V^\dagger.
\]

Let the singular values be

\[
\sigma_1\ge \sigma_2\ge\cdots\ge0.
\]

Choose a threshold

\[
\tau=\epsilon_{\mathrm{mach}}
\max(m,n)\sigma_1.
\]

Count the singular values satisfying

\[
\sigma_i>\tau.
\]

This count is the numerical rank returned by the default
threshold policy.

A user-specified threshold may be useful when the problem has
known measurement noise or a domain-specific scale.

### Complexity

For dense matrices, a full SVD generally costs cubic order in the
smaller matrix dimension, with additional dependence on the matrix
shape.

---

## 6. Nullity

For a matrix with n columns,

\[
\operatorname{nullity}(A)=n-\operatorname{rank}(A).
\]

The implementation uses the rank calculation and the
rank-nullity theorem.

This avoids independently estimating nullity using a second
numerical procedure.

---

## 7. Column Space Basis

Procedure:

1. Calculate the RREF.
2. Identify pivot-column indices.
3. Select the corresponding columns from the original matrix.
4. Return those original columns as a basis.

Important: the basis vectors must be taken from the original matrix,
not from the RREF.

The pivot columns of the RREF identify which original columns are
linearly independent.

---

## 8. Row Space Basis

Procedure:

1. Calculate the RREF.
2. Select all nonzero rows.
3. Return those rows as a basis.

Elementary row operations preserve row space.

The nonzero rows of the RREF are linearly independent and span
the original row space.

For complex matrices, the row vectors are interpreted using the
appropriate complex vector-space convention.

---

## 9. Null Space Basis

We solve

\[
Ax=0.
\]

Procedure:

1. Calculate the RREF.
2. Identify pivot columns.
3. Identify free-variable columns.
4. Assign one free variable the value one.
5. Set the remaining free variables to zero.
6. Solve the pivot variables from the reduced equations.
7. Repeat for every free variable.

Each resulting vector is a null-space basis vector.

The number of returned basis vectors should equal

\[
n-r.
\]

### Numerical limitation

RREF uses tolerance-based pivot decisions. For ill-conditioned
matrices, the resulting null-space basis can be sensitive to the
chosen tolerance.

For difficult numerical problems, an SVD-based null-space
construction is often preferable.

---

## 10. Left Null Space Basis

The left null space satisfies

\[
A^\dagger y=0.
\]

The implementation applies the null-space procedure to the
conjugate transpose of A.

This distinction is important for complex matrices.

Using the ordinary transpose instead of the conjugate transpose
would calculate a different subspace in general.

---

## 11. Fundamental Subspaces

The complete fundamental-subspace calculation combines:

- Column space basis.
- Row space basis.
- Null space basis.
- Left null space basis.

For an \(m\times n\) matrix with rank r, verify:

\[
\dim\mathcal{C}(A)=r,
\]

\[
\dim\mathcal{N}(A)=n-r,
\]

\[
\dim\mathcal{C}(A^\dagger)=r,
\]

\[
\dim\mathcal{N}(A^\dagger)=m-r.
\]

These dimension checks provide useful structural validation.

---

## 12. Numerical Tolerances

Floating-point matrices rarely contain exact zeros after
numerical transformations.

A tolerance determines whether a small value is treated as zero.

A tolerance that is too large can discard meaningful directions.

A tolerance that is too small can interpret numerical noise as
genuine independent directions.

The default SVD rank threshold scales with:

- Machine precision.
- Matrix dimensions.
- Largest singular value.

RREF uses a pivot tolerance based on the scale of the input
matrix and floating-point precision.

The two procedures may produce different numerical ranks for
ill-conditioned matrices because their algorithms and error
behavior differ.

---

## 13. Validation Strategy

The algorithms should be checked using mathematical invariants.

### 13.1 Matrix multiplication

Verify dimensions and compare the result with an independent
small example.

### 13.2 Row reduction

Verify that the output satisfies the required echelon conditions.

### 13.3 Rank-nullity

Check

\[
r+\operatorname{nullity}(A)=n.
\]

### 13.4 Column space

For every returned basis vector c, verify that it is an original
column of A and that the selected columns are independent to the
chosen numerical tolerance.

### 13.5 Null space

For every basis vector v, calculate

\[
Av.
\]

The residual should be small relative to the matrix and vector
scales.

### 13.6 Left null space

Verify

\[
A^\dagger y\approx0.
\]

### 13.7 Fundamental subspaces

Check all four dimensions and the corresponding orthogonality
relations.

---

## 14. Numerical Limitations

1. Floating-point arithmetic introduces rounding error.
2. Rank depends on a numerical threshold.
3. RREF may be sensitive to pivot decisions.
4. Ill-conditioned matrices can have unstable numerical bases.
5. Explicit inversion can amplify numerical errors.
6. Determinants can overflow or underflow.
7. Very large or small values require scale-aware calculations.
8. A small residual does not necessarily imply a small forward
   error when the problem is ill-conditioned.

---

## 15. Reproducibility

A scientific result should record:

- Input matrix.
- Matrix dimensions.
- Data type.
- Algorithm used.
- Numerical tolerance.
- Software versions.
- Output values.
- Residuals and validation results.

For comparisons between algorithms, use the same input data and
record their different tolerance policies.

---

## 16. Conclusion

The matrix and vector-space algorithms provide the computational
foundation for the remaining linear algebra modules.

Their outputs will be used by the linear-system solvers,
eigensolvers, diagonalization routines, matrix decompositions and
numerical-analysis tools.
