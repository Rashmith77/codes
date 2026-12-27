# Matrix Operations and Vector Spaces

## 1. Introduction

Linear algebra studies vector spaces, linear transformations and the
algebraic structures represented by matrices.

Matrices are fundamental in scientific computing because they represent
linear systems, coordinate transformations, quantum operators,
discretized differential equations and numerical models.

This document develops the mathematical foundations used by the
linear algebra computational library.

---

## 2. Matrices and Their Dimensions

A matrix is a rectangular arrangement of scalar elements.

For a matrix with m rows and n columns,

\[
A \in \mathbb{F}^{m\times n},
\]

where the field \(\mathbb{F}\) is commonly the real numbers
\(\mathbb{R}\) or complex numbers \(\mathbb{C}\).

The element in row i and column j is denoted by \(a_{ij}\).

A square matrix has equal numbers of rows and columns.

### 2.1 Matrix addition

For matrices A and B of identical dimensions,

\[
C=A+B,
\]

with elements

\[
c_{ij}=a_{ij}+b_{ij}.
\]

Addition is commutative and associative:

\[
A+B=B+A,
\]

\[
(A+B)+C=A+(B+C).
\]

### 2.2 Matrix subtraction

\[
C=A-B,
\]

where

\[
c_{ij}=a_{ij}-b_{ij}.
\]

The matrices must have identical dimensions.

### 2.3 Scalar multiplication

For a scalar \(\alpha\),

\[
B=\alpha A,
\]

and

\[
b_{ij}=\alpha a_{ij}.
\]

### 2.4 Matrix multiplication

Let

\[
A\in\mathbb{F}^{m\times n},
\qquad
B\in\mathbb{F}^{n\times p}.
\]

Their product is

\[
C=AB\in\mathbb{F}^{m\times p}.
\]

Each element is

\[
c_{ij}=\sum_{k=1}^{n}a_{ik}b_{kj}.
\]

Matrix multiplication is associative:

\[
(AB)C=A(BC),
\]

and distributive:

\[
A(B+C)=AB+AC.
\]

In general, it is not commutative:

\[
AB\ne BA.
\]

This noncommutativity is particularly important in quantum mechanics,
where operators representing observables need not commute.

---

## 3. Transpose and Conjugate Transpose

### 3.1 Transpose

The transpose exchanges rows and columns:

\[
(A^T)_{ij}=A_{ji}.
\]

The important identities are

\[
(A^T)^T=A,
\]

\[
(A+B)^T=A^T+B^T,
\]

\[
(AB)^T=B^TA^T.
\]

### 3.2 Conjugate transpose

For a complex matrix, the conjugate transpose is

\[
A^\dagger=(A^*)^T.
\]

It is also called the Hermitian adjoint.

Its product identity is

\[
(AB)^\dagger=B^\dagger A^\dagger.
\]

For complex quantum states, inner products and Hermitian operators
require conjugate transposition.

---

## 4. Trace

The trace of a square matrix is the sum of its diagonal elements:

\[
\operatorname{tr}(A)=\sum_{i=1}^{n}a_{ii}.
\]

Important identities include

\[
\operatorname{tr}(A+B)
=
\operatorname{tr}(A)+\operatorname{tr}(B),
\]

and

\[
\operatorname{tr}(AB)=\operatorname{tr}(BA).
\]

The cyclic identity generalizes to

\[
\operatorname{tr}(ABC)
=
\operatorname{tr}(BCA)
=
\operatorname{tr}(CAB).
\]

The trace is invariant under a similarity transformation:

\[
\operatorname{tr}(P^{-1}AP)=\operatorname{tr}(A).
\]

It is equal to the sum of the eigenvalues, counted with algebraic
multiplicity.

In quantum mechanics, the expectation value of an observable A
in a density matrix \(\rho\) is

\[
\langle A\rangle=\operatorname{tr}(\rho A).
\]

---

## 5. Determinants

The determinant is a scalar associated with a square matrix.

For a two-dimensional matrix,

\[
A=
\begin{pmatrix}
a&b\\
c&d
\end{pmatrix},
\]

\[
\det(A)=ad-bc.
\]

A matrix is singular if

\[
\det(A)=0.
\]

A square matrix is invertible if and only if its determinant is nonzero.

Important properties are

\[
\det(AB)=\det(A)\det(B),
\]

\[
\det(A^T)=\det(A),
\]

\[
\det(A^{-1})=\frac{1}{\det(A)}.
\]

The determinant describes the signed volume-scaling factor of the
linear transformation represented by a matrix.

For numerical computation, direct determinant evaluation can be
sensitive to scaling and rounding errors. The logarithmic determinant
representation is often preferable:

\[
\log|\det(A)|.
\]

The sign or complex phase must be retained separately.

---

## 6. Matrix Inverse

The inverse of a square matrix A is the matrix \(A^{-1}\) satisfying

\[
AA^{-1}=A^{-1}A=I.
\]

The inverse exists if and only if A is nonsingular.

For a two-dimensional matrix,

\[
A^{-1}
=
\frac{1}{ad-bc}
\begin{pmatrix}
d&-b\\
-c&a
\end{pmatrix}.
\]

In numerical linear algebra, explicitly calculating an inverse is
usually less desirable than solving the system

\[
Ax=b.
\]

Factorization-based methods such as LU decomposition generally provide
better computational efficiency and numerical behavior.

---

## 7. Matrix Norms

A matrix norm measures the size of a matrix.

### 7.1 Frobenius norm

\[
\|A\|_F=
\sqrt{\sum_{i=1}^{m}\sum_{j=1}^{n}|a_{ij}|^2}.
\]

It is the Euclidean norm of the vector formed by stacking all
matrix elements.

### 7.2 Spectral norm

The spectral norm is

\[
\|A\|_2=\sigma_{\max}(A),
\]

where \(\sigma_{\max}\) is the largest singular value.

It also satisfies

\[
\|A\|_2=
\max_{\|x\|_2=1}\|Ax\|_2.
\]

### 7.3 One norm

\[
\|A\|_1=
\max_j\sum_i|a_{ij}|.
\]

It is the maximum absolute column sum.

### 7.4 Infinity norm

\[
\|A\|_\infty=
\max_i\sum_j|a_{ij}|.
\]

It is the maximum absolute row sum.

Norms are used to quantify approximation errors, residuals,
conditioning and numerical stability.

---

## 8. Vector Spaces

A vector space V over a field \(\mathbb{F}\) is a set equipped with
vector addition and scalar multiplication satisfying the vector-space
axioms.

The axioms include:

1. Closure under addition.
2. Associativity of addition.
3. Existence of a zero vector.
4. Existence of additive inverses.
5. Closure under scalar multiplication.
6. Distributivity of scalar multiplication over vector addition.
7. Distributivity over scalar addition.
8. Compatibility of scalar multiplication.
9. Identity scalar multiplication.

Examples include

\[
\mathbb{R}^n,\qquad
\mathbb{C}^n,
\]

and spaces of matrices and functions.

### 8.1 Linear independence

Vectors \(v_1,\ldots,v_k\) are linearly independent if

\[
\sum_{i=1}^{k}c_iv_i=0
\]

implies

\[
c_1=c_2=\cdots=c_k=0.
\]

Otherwise, they are linearly dependent.

### 8.2 Basis and dimension

A basis is a linearly independent set that spans the vector space.

The dimension is the number of vectors in any basis of a
finite-dimensional vector space.

---

## 9. Linear Transformations

A transformation

\[
T:V\rightarrow W
\]

is linear if

\[
T(u+v)=T(u)+T(v)
\]

and

\[
T(\alpha v)=\alpha T(v).
\]

In finite-dimensional spaces, a linear transformation can be
represented by a matrix after choosing bases.

For a matrix A,

\[
T(x)=Ax.
\]

The matrix therefore describes how the transformation acts on
vectors.

---

## 10. Gaussian Elimination and Row Echelon Form

Gaussian elimination transforms a matrix using elementary row
operations.

The three elementary row operations are:

1. Exchange two rows.
2. Multiply a row by a nonzero scalar.
3. Add a multiple of one row to another row.

These operations preserve the solution set of a linear system when
applied consistently to its augmented matrix.

A row echelon matrix satisfies:

- All zero rows occur below nonzero rows.
- The leading nonzero element of each nonzero row is to the right
  of the leading element in the preceding row.
- Entries below each pivot are zero.

Partial pivoting exchanges rows to place a suitable pivot in the
current pivot position. This reduces the risk of division by very
small pivots.

### 10.1 Reduced row echelon form

A matrix is in reduced row echelon form if:

- It is in row echelon form.
- Every pivot is equal to one.
- Every pivot is the only nonzero element in its column.

The reduced row echelon form is unique for a given matrix.

---

## 11. Rank

The rank of A is the dimension of its column space.

It is also equal to the dimension of its row space and the number
of pivots in its row echelon form.

\[
\operatorname{rank}(A)=r.
\]

For an \(m\times n\) matrix,

\[
0\le r\le\min(m,n).
\]

Rank measures the number of independent directions retained by
the linear transformation.

A matrix has full column rank if

\[
\operatorname{rank}(A)=n.
\]

It has full row rank if

\[
\operatorname{rank}(A)=m.
\]

---

## 12. Null Space and Nullity

The null space of A is

\[
\mathcal{N}(A)=
\{x\in\mathbb{F}^n:Ax=0\}.
\]

It contains all vectors mapped to the zero vector.

The nullity is the dimension of this space:

\[
\operatorname{nullity}(A)=
\dim\mathcal{N}(A).
\]

The rank-nullity theorem states

\[
\boxed{
\operatorname{rank}(A)+\operatorname{nullity}(A)=n
}
\]

where n is the number of columns of A.

### 12.1 Interpretation

Rank counts the independent input directions that produce
independent output directions.

Nullity counts the independent input directions that are lost
under the transformation.

Together, they account for all n input dimensions.

---

## 13. The Four Fundamental Subspaces

For an \(m\times n\) matrix A, four important spaces arise.

### 13.1 Column space

\[
\mathcal{C}(A)=
\{Ax:x\in\mathbb{F}^n\}.
\]

It is a subspace of \(\mathbb{F}^m\).

Its dimension is the rank of A.

### 13.2 Row space

\[
\mathcal{C}(A^\dagger)
\]

is the column-space representation of the adjoint; for real matrices,
this corresponds to the transpose.

The row space is a subspace of \(\mathbb{F}^n\) and has dimension
equal to the rank.

### 13.3 Null space

\[
\mathcal{N}(A)=\{x:Ax=0\}.
\]

It is a subspace of \(\mathbb{F}^n\).

### 13.4 Left null space

\[
\mathcal{N}(A^\dagger)=
\{y:A^\dagger y=0\}.
\]

It is a subspace of \(\mathbb{F}^m\).

The dimensions satisfy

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

For complex vector spaces, orthogonality uses the Hermitian inner
product.

The fundamental orthogonality relations are

\[
\mathcal{N}(A)=\mathcal{C}(A^\dagger)^\perp
\]

and

\[
\mathcal{N}(A^\dagger)=\mathcal{C}(A)^\perp.
\]

---

## 14. Singular Value Decomposition and Numerical Rank

Every real or complex matrix has a singular value decomposition

\[
A=U\Sigma V^\dagger,
\]

where U and V are unitary (orthogonal in the real case) and
\(\Sigma\) contains nonnegative singular values.

The singular values are ordered:

\[
\sigma_1\ge\sigma_2\ge\cdots\ge0.
\]

The exact rank is the number of nonzero singular values.

In floating-point arithmetic, a computed singular value may be
extremely small without being exactly zero.

A numerical rank therefore requires a threshold.

A common threshold is

\[
\tau=
\epsilon_{\mathrm{mach}}
\max(m,n)\sigma_{\max}.
\]

The numerical rank is the number of singular values greater than
this threshold.

This is a computational decision, not a proof that the exact
mathematical rank has changed.

The choice of tolerance must be interpreted relative to the scale,
noise and precision of the problem.

---

## 15. Numerical Considerations

### 15.1 Floating-point arithmetic

Computer arithmetic has finite precision.

In general,

\[
\operatorname{fl}(a\circ b)
=
(a\circ b)(1+\delta),
\]

where \(\delta\) represents a rounding error and depends on the
operation and floating-point environment.

### 15.2 Pivoting

Small pivots can amplify rounding errors during elimination.

Partial pivoting chooses the largest available absolute pivot in
the current column.

### 15.3 Numerical rank

Rank determined from a tolerance can differ from exact symbolic
rank.

For ill-conditioned matrices, small perturbations may change the
numerical rank.

### 15.4 Stable norm evaluation

Directly squaring very large or very small numbers can overflow
or underflow.

Scaling a vector or matrix before calculating its norm can reduce
these intermediate numerical problems.

---

## 16. Applications in Physics and Scientific Computing

### 16.1 Quantum mechanics

A quantum state in a finite-dimensional basis can be represented
by a complex vector.

An observable is represented by a Hermitian matrix.

The expectation value is

\[
\langle A\rangle=\langle\psi|A|\psi\rangle.
\]

Eigenvalues of Hermitian operators represent possible measurement
outcomes.

### 16.2 Coupled linear systems

Discretized coupled equations can be represented as

\[
Ax=b.
\]

Rank and nullity help determine whether solutions exist and whether
they are unique.

### 16.3 Numerical differential equations

Finite-difference and finite-element discretizations generate
large matrix systems.

Matrix norms, conditioning and numerical rank help diagnose the
accuracy and stability of these computations.

### 16.4 Computational modelling

Matrix decompositions reduce computational cost and expose
structure in large numerical problems.

QR and SVD are particularly useful in least-squares problems,
data analysis and numerical optimization.

---

## 17. Summary

This document establishes the foundations for the computational
linear algebra library.

The central ideas are:

- Matrix operations represent algebraic transformations.
- Vector spaces describe the structure of possible states and inputs.
- Rank measures independent output directions.
- Nullity measures independent directions mapped to zero.
- The four fundamental subspaces describe the geometry of a matrix.
- SVD provides a robust framework for numerical rank analysis.
- Numerical algorithms must account for finite precision and
  conditioning.
