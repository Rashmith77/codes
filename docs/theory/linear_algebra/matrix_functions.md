# Matrix Functions: Mathematical Theory

## 1. Introduction

A matrix function applies a mathematical function to a square matrix while respecting matrix algebra.

The repository implements three matrix functions:

1. Integer matrix powers.
2. Matrix exponential.
3. Principal matrix logarithm.

These are genuine matrix operations. They are not element-wise applications of scalar functions.

For example, the matrix exponential is not obtained by exponentiating every matrix entry independently.

## 2. Integer Matrix Powers

### 2.1 Definition

For a square matrix A and a positive integer n,

\[
A^n=\underbrace{A A\cdots A}_{n\text{ factors}}.
\]

The multiplication is ordinary matrix multiplication.

The zero power is

\[
A^0=I,
\]

where I is the identity matrix of the same dimension.

For a negative integer exponent,

\[
A^{-n}=(A^{-1})^n,
\]

provided A is invertible.

### 2.2 Algebraic Properties

For integer powers of the same matrix,

\[
A^mA^n=A^{m+n}.
\]

Also,

\[
(A^m)^n=A^{mn}.
\]

For an invertible matrix,

\[
A^nA^{-n}=I.
\]

However, matrix multiplication is generally noncommutative. For two different matrices A and B,

\[
(AB)^n\ne A^nB^n
\]

in general.

### 2.3 Connection to Linear Transformations

If a matrix A represents a linear transformation, then

\[
A^2=A A
\]

represents applying the transformation twice.

More generally, \(A^n\) describes repeated application of the same transformation.

This interpretation is useful in discrete dynamical systems:

\[
x_{k+1}=Ax_k.
\]

After n steps,

\[
x_n=A^n x_0.
\]

### 2.4 Numerical Implementation

The repository uses

`numpy.linalg.matrix_power(A, exponent)`.

This computes matrix powers using matrix multiplication and supports zero and negative integer powers.

The implementation:
- Validates a finite square matrix.
- Rejects non-integer exponents.
- Explicitly rejects Boolean exponents.
- Converts accepted integral exponents to Python integers.
- Translates singular-matrix failures for negative powers into `ValueError`.
- Rejects non-finite output using `FloatingPointError`.

Boolean rejection is intentional because Python treats Boolean values as integer subclasses.

## 3. Matrix Exponential

### 3.1 Scalar Exponential Reminder

The scalar exponential is defined by

\[
e^x=\sum_{k=0}^{\infty}\frac{x^k}{k!}.
\]

This power series motivates the matrix exponential.

### 3.2 Definition

For a square matrix A,

\[
\boxed{
e^A=\sum_{k=0}^{\infty}\frac{A^k}{k!}
}
\]

or explicitly,

\[
e^A=I+A+\frac{A^2}{2!}
+\frac{A^3}{3!}+\cdots.
\]

The series converges for every finite square matrix.

### 3.3 Why It Is Not Element-Wise

For a matrix

\[
A=
\begin{pmatrix}
a&b\\
c&d
\end{pmatrix},
\]

the matrix exponential is constructed using matrix powers and matrix addition.

It is not

\[
\begin{pmatrix}
e^a&e^b\\
e^c&e^d
\end{pmatrix}.
\]

The distinction is essential in differential equations, quantum mechanics and linear dynamical systems.

### 3.4 Properties

The identity matrix satisfies

\[
e^0=I.
\]

For any square A,

\[
e^Ae^{-A}=I.
\]

For a scalar c,

\[
e^{cI}=e^cI.
\]

If A and B commute,

\[
AB=BA,
\]

then

\[
e^{A+B}=e^Ae^B.
\]

This identity does not generally hold for noncommuting matrices.

### 3.5 Connection to Linear Differential Equations

Consider

\[
\frac{d x(t)}{dt}=Ax(t),
\]

where A is a constant matrix.

The solution is

\[
\boxed{x(t)=e^{At}x(0)}.
\]

To verify this, differentiate:

\[
\frac{d}{dt}e^{At}x(0)
=Ae^{At}x(0).
\]

The initial condition is satisfied because

\[
e^{A0}=I.
\]

Thus, the matrix exponential generates the evolution of a constant-coefficient linear system.

### 3.6 Connection to Quantum Mechanics

For a time-independent Hamiltonian H, the Schrödinger equation is

\[
i\hbar\frac{d}{dt}|\psi(t)\rangle
=H|\psi(t)\rangle.
\]

Its solution is

\[
|\psi(t)\rangle
=e^{-iHt/\hbar}|\psi(0)\rangle.
\]

The time-evolution operator is therefore

\[
U(t)=e^{-iHt/\hbar}.
\]

If H is Hermitian, U(t) is unitary.

This is a particularly important application of matrix exponentials in quantum dynamics.

### 3.7 Numerical Implementation

The repository calls

`scipy.linalg.expm(A)`.

SciPy's matrix exponential uses scaling-and-squaring-based numerical algorithms.

Conceptually, scaling and squaring uses

\[
e^A=(e^{A/2^s})^{2^s}.
\]

The scaled exponential can be approximated using a suitable matrix polynomial or rational approximation, followed by repeated squaring.

The repository delegates the detailed numerical algorithm to SciPy rather than implementing it directly.

The implementation:
- Validates a finite square matrix.
- Calls SciPy's matrix exponential.
- Converts selected numerical computation errors into `RuntimeError`.
- Rejects non-finite output using `FloatingPointError`.

## 4. Matrix Logarithm

### 4.1 Scalar Logarithm

For a positive real number x,

\[
\log(x)=y
\quad\Longleftrightarrow\quad
e^y=x.
\]

The matrix logarithm generalizes this inverse relationship.

### 4.2 Definition

A matrix X is a logarithm of A if

\[
e^X=A.
\]

The matrix logarithm is not generally unique.

Different branches of the complex scalar logarithm can produce different matrix logarithms.

### 4.3 Principal Matrix Logarithm

The principal matrix logarithm is the matrix-function branch associated with the principal scalar logarithm.

A nonsingular matrix has a principal logarithm when its spectrum contains no eigenvalues on the closed negative real axis.

In other words, its eigenvalues must avoid:

- Zero.
- Negative real eigenvalues.

The principal logarithm can be complex even when the original matrix is real.

### 4.4 Spectral Interpretation

If A is diagonalizable,

\[
A=PDP^{-1},
\]

where

\[
D=\operatorname{diag}(\lambda_1,\ldots,\lambda_n),
\]

and the eigenvalues lie within the principal logarithm domain, then

\[
\log(A)=P\log(D)P^{-1},
\]

where

\[
\log(D)=
\operatorname{diag}
\left(
\operatorname{Log}(\lambda_1),\ldots,
\operatorname{Log}(\lambda_n)
\right).
\]

This expression illustrates the matrix-function construction for diagonalizable matrices. The repository does not rely on this formula as its general numerical algorithm.

### 4.5 Scaling Identity

For a positive scalar s,

\[
A=sB.
\]

The principal logarithm obeys

\[
\boxed{
\log(A)=\log(B)+\log(s)I
}
\]

when the matrices remain within the principal logarithm domain.

This identity allows the implementation to normalize matrix magnitude before numerical evaluation.

### 4.6 Numerical Domain Checks in the Repository

The implementation first calculates the eigenvalues of A.

Define the spectral scale

\[
\rho=\max_i|\lambda_i|.
\]

The domain tolerance is

\[
\tau=
100n\epsilon_{\mathrm{mach}}\rho.
\]

The implementation then applies two checks.

#### Numerical nonsingularity

Reject if any eigenvalue satisfies

\[
|\lambda_i|\leq\tau.
\]

#### Closed negative real axis

Reject an eigenvalue when both

\[
\operatorname{Re}(\lambda_i)<-\tau
\]

and

\[
|\operatorname{Im}(\lambda_i)|\leq\tau.
\]

These are numerical checks using a scale-relative threshold. They approximate the mathematical domain restrictions in floating-point arithmetic.

### 4.7 Normalized Matrix Logarithm

The implementation defines

\[
s=\max_{i,j}|a_{ij}|
\]

and

\[
B=A/s.
\]

It calculates

\[
\log(B)
\]

using SciPy and restores the scalar contribution:

\[
\boxed{
\log(A)=\log(B)+\log(s)I
}.
\]

This helps avoid unnecessarily huge or tiny matrix magnitudes during the logarithm calculation.

### 4.8 Numerical Implementation

The repository uses

`scipy.linalg.logm(normalized_matrix)`.

It also:
- Validates the input matrix.
- Checks eigenvalue computation success.
- Rejects non-finite eigenvalues.
- Rejects numerically singular spectra.
- Rejects spectra intersecting the numerically detected closed negative real axis.
- Checks that the matrix scale is finite and nonzero.
- Restores the logarithmic scale contribution.
- Rejects non-finite final output.

Selected eigenvalue or logarithm computation failures are translated into `RuntimeError`; invalid domain conditions raise `ValueError`.

## 5. Relationship Between Exponential and Logarithm

The matrix logarithm reverses the matrix exponential when the appropriate branch and domain conditions are satisfied:

\[
e^{\log(A)}=A.
\]

However, the reverse composition requires care:

\[
\log(e^X)
\]

may not equal X for every complex matrix X because of logarithm branch choices.

The principal logarithm is not a globally unrestricted inverse of the exponential map.

## 6. Comparison of Implemented Matrix Functions

| Function | Mathematical operation | Main requirement |
|---|---|---|
| Matrix power | \(A^n\) | Square matrix; negative powers require invertibility |
| Matrix exponential | \(e^A\) | Square matrix |
| Principal matrix logarithm | \(\log(A)\) | Spectrum avoids the closed negative real axis and zero |

## 7. Numerical Limitations

### Matrix powers
Large positive powers may overflow. Negative powers can be sensitive when A is nearly singular. The implementation detects non-finite output but does not guarantee a well-conditioned result.

### Matrix exponential
The result can contain extremely large or small values depending on the spectrum of A. A mathematically valid exponential may exceed floating-point range.

### Matrix logarithm
Eigenvalues close to zero or the negative real axis require careful interpretation. The domain tolerance is scale-relative and based on machine precision, matrix dimension and spectral scale.

The implementation rejects non-finite results, but finite results are not automatically well-conditioned.

## 8. Repository API

### Integer power

`matrix_power(matrix, exponent)`

Returns the NumPy matrix power.

### Exponential

`matrix_exponential(matrix)`

Returns the SciPy-computed matrix exponential.

### Principal logarithm

`matrix_logarithm(matrix)`

Returns the principal matrix logarithm after numerical domain checks and scale normalization.

## 9. Summary

Matrix powers describe repeated transformations, matrix exponentials generate continuous-time linear evolution, and matrix logarithms provide a branch-dependent inverse operation.

These operations are fundamental in numerical analysis, dynamical systems and quantum mechanics. Their mathematical domains and numerical limitations must be distinguished carefully.
