# Matrix Decompositions: Mathematical Theory

## 1. Introduction

Matrix decomposition expresses a matrix as a product of structured matrices. These representations reveal geometric structure, simplify linear systems, expose numerical rank, and support eigenvalue and least-squares calculations.

This document covers the repository implementations of:
- QR decomposition.
- Cholesky decomposition.
- Singular value decomposition (SVD).

LU decomposition is implemented separately in the linear-systems module.

## 2. QR Decomposition

### 2.1 Mathematical Definition

For a matrix \(A\in\mathbb{C}^{m\times n}\), QR decomposition expresses

\[
A=QR.
\]

For reduced QR, let \(k=\min(m,n)\). The dimensions are

\[
Q\in\mathbb{C}^{m\times k},
\qquad
R\in\mathbb{C}^{k\times n}.
\]

The columns of \(Q\) are orthonormal:

\[
Q^\dagger Q=I_k.
\]

The matrix \(R\) is upper trapezoidal. For a square full-rank matrix, it is upper triangular.

For complete QR,

\[
Q\in\mathbb{C}^{m\times m},
\qquad
R\in\mathbb{C}^{m\times n}.
\]

The complete Q is unitary:

\[
Q^\dagger Q=QQ^\dagger=I_m.
\]

### 2.2 Geometric Interpretation

The columns of Q form an orthonormal basis for the column space of A in the full-column-rank case.

QR separates a matrix into:
- An orthonormal geometric transformation.
- An upper-triangular or upper-trapezoidal coefficient matrix.

### 2.3 Householder Transformations

A Householder reflector has the form

\[
H=I-2\frac{vv^\dagger}{v^\dagger v},
\]

where \(v\ne0\).

It is Hermitian and unitary:

\[
H^\dagger=H,\qquad H^\dagger H=I.
\]

A sequence of reflectors transforms A into an upper-trapezoidal matrix:

\[
R=H_p\cdots H_2H_1A.
\]

Since each reflector is unitary,

\[
Q=H_1H_2\cdots H_p
\]

is also unitary, giving

\[
A=QR.
\]

The repository delegates this numerical construction to SciPy's Householder-based QR routine.

### 2.4 Reduced and Complete Modes

The public API accepts:
- `mode="reduced"`: compact factors.
- `mode="complete"`: complete orthonormal basis.

The implementation maps these to SciPy's `"economic"` and `"full"` modes, respectively.

### 2.5 QR Verification

Reconstruction:

\[
E_{\mathrm{QR}}=\|QR-A\|_2.
\]

Normalized reconstruction error:

\[
\epsilon_{\mathrm{QR}}=
\frac{\|QR-A\|_2}{\|A\|_2},
\]

when \(\|A\|_2\ne0\). For a zero matrix, the implementation reports the absolute error.

Orthogonality error:

\[
E_Q=\|Q^\dagger Q-I\|_2.
\]

Small errors indicate numerically accurate reconstruction and orthonormal columns.

## 3. Cholesky Decomposition

### 3.1 Mathematical Definition

For a Hermitian positive-definite matrix \(A\),

\[
A=A^\dagger,
\]

and

\[
x^\dagger Ax>0
\]

for every nonzero vector \(x\).

Such a matrix admits a factorization

\[
\boxed{A=LL^\dagger}
\]

where L is lower triangular with positive real diagonal entries.

For real matrices, \(L^\dagger=L^T\).

### 3.2 Why Positive Definiteness Matters

Hermiticity alone is insufficient. A Hermitian matrix with zero or negative eigenvalues is not positive definite and cannot have the required nonsingular Cholesky factor.

For a Hermitian matrix, positive definiteness is equivalent to all eigenvalues being strictly positive.

### 3.3 Derivation from the Factorization

For a real symmetric matrix, write

\[
A=LL^T.
\]

The entries satisfy

\[
a_{ij}=\sum_{k=1}^{\min(i,j)}l_{ik}l_{jk}.
\]

The diagonal entries are obtained recursively:

\[
l_{jj}=
\sqrt{a_{jj}-\sum_{k=1}^{j-1}l_{jk}^2}.
\]

For \(i>j\),

\[
l_{ij}=
\frac{a_{ij}-\sum_{k=1}^{j-1}l_{ik}l_{jk}}
{l_{jj}}.
\]

For complex Hermitian matrices, transpose is replaced by conjugate transpose and the corresponding conjugations are included.

The repository uses NumPy's Cholesky implementation rather than implementing this recurrence directly.

### 3.4 Scale Normalization

The implementation first calculates

\[
s=\max_{i,j}|a_{ij}|,
\qquad B=\frac{A}{s}.
\]

A zero matrix is rejected.

Hermiticity is checked in normalized coordinates:

\[
E_H=\|B-B^\dagger\|_2.
\]

Acceptance requires

\[
E_H\leq \tau\|B\|_2,
\]

where \(\tau\) is the validated tolerance.

After acceptance, the normalized matrix is symmetrized:

\[
B_H=\frac{B+B^\dagger}{2}.
\]

This means the computed factor reconstructs the accepted symmetrized matrix, not necessarily the original slightly non-Hermitian input exactly.

### 3.5 Restoring the Factor Scale

Since

\[
A=sB_H
\]

and

\[
B_H=L_nL_n^\dagger,
\]

the original-scale factor is

\[
\boxed{L=\sqrt{s}\,L_n}.
\]

Therefore,

\[
LL^\dagger=sL_nL_n^\dagger.
\]

### 3.6 Cholesky Verification

The implementation reports:

\[
E_{\mathrm{rec}}=
s\|L_nL_n^\dagger-B_H\|_2.
\]

It also returns:
- The lower-triangular factor L.
- The reconstructed matrix.
- Hermiticity error.
- Reconstruction error.
- A positive-definiteness success indicator.

Failure of NumPy's Cholesky factorization is translated into a `ValueError`.

## 4. Singular Value Decomposition

### 4.1 Mathematical Definition

Every finite real or complex matrix

\[
A\in\mathbb{C}^{m\times n}
\]

admits a singular value decomposition:

\[
\boxed{A=U\Sigma V^\dagger}.
\]

The singular values are nonnegative and conventionally ordered:

\[
\sigma_1\geq\sigma_2\geq\cdots\geq\sigma_k\geq0,
\qquad k=\min(m,n).
\]

The columns of U and V are left and right singular vectors.

The repository returns \(V^\dagger\) as `Vh`.

### 4.2 Singular Vector Equations

For each singular triplet,

\[
Av_i=\sigma_i u_i,
\]

\[
A^\dagger u_i=\sigma_i v_i.
\]

Combining these equations gives

\[
A^\dagger Av_i=\sigma_i^2v_i,
\]

and

\[
AA^\dagger u_i=\sigma_i^2u_i.
\]

Thus, the squared singular values are eigenvalues of \(A^\dagger A\) and \(AA^\dagger\).

### 4.3 Geometric Interpretation

SVD represents a linear transformation as:
1. A unitary transformation in the input space.
2. Scaling along orthogonal directions.
3. A unitary transformation in the output space.

The singular values describe the stretching factors along these special directions.

### 4.4 Reduced SVD

For \(k=\min(m,n)\),

\[
U\in\mathbb{C}^{m\times k},
\quad
\Sigma\in\mathbb{R}^{k\times k},
\quad
V^\dagger\in\mathbb{C}^{k\times n}.
\]

The singular-vector matrices have orthonormal columns or rows:

\[
U^\dagger U=I_k,
\qquad
V^\dagger V=I_k.
\]

### 4.5 Full SVD

For full matrices,

\[
U\in\mathbb{C}^{m\times m},
\]

\[
\Sigma\in\mathbb{R}^{m\times n},
\]

\[
V^\dagger\in\mathbb{C}^{n\times n}.
\]

The complete U and V are unitary.

The implementation constructs the rectangular Sigma matrix using the returned singular values and the dimensions of U and Vh.

### 4.6 Numerical Rank

The implementation uses the threshold

\[
\tau_{\mathrm{rank}}=
\max(m,n)\epsilon_{\mathrm{mach}}\sigma_1.
\]

Numerical rank is

\[
r=\#\{i:\sigma_i>\tau_{\mathrm{rank}}\}.
\]

This is a floating-point numerical-rank convention, not an exact symbolic rank determination.

The result depends on floating-point precision and the scale and conditioning of the matrix.

### 4.7 Low-Rank Approximation

A rank-r truncated approximation is

\[
A_r=\sum_{i=1}^{r}\sigma_i u_iv_i^\dagger.
\]

For the spectral norm,

\[
\|A-A_r\|_2=\sigma_{r+1}.
\]

This gives SVD a central role in compression, denoising, dimensionality reduction and low-rank modelling. The repository's current SVD function computes the decomposition; it does not itself expose a truncated approximation operation.

### 4.8 SVD Verification

Reconstruction error:

\[
E_{\mathrm{rec}}=\|U\Sigma V^\dagger-A\|_2.
\]

Normalized reconstruction error:

\[
\epsilon_{\mathrm{rec}}=
\frac{E_{\mathrm{rec}}}{\|A\|_2}
\]

for nonzero A.

Left orthogonality:

\[
E_U=\|U^\dagger U-I\|_2.
\]

Right orthogonality:

\[
E_V=\|V^\dagger V-I\|_2.
\]

The implementation calculates the right error directly from Vh:

\[
E_V=\|V^\dagger(V^\dagger)^\dagger-I\|_2.
\]

## 5. Relationship Between the Decompositions

| Decomposition | Matrix condition | Factorization | Main use |
|---|---|---|---|
| QR | General rectangular matrix | \(A=QR\) | Least squares and orthogonal bases |
| Cholesky | Hermitian positive definite | \(A=LL^\dagger\) | Efficient positive-definite solves |
| SVD | General rectangular matrix | \(A=U\Sigma V^\dagger\) | Rank, conditioning and low-rank analysis |

QR and SVD apply to general rectangular matrices. Cholesky requires the stronger positive-definiteness condition.

## 6. Numerical Stability and Limitations

### QR
Householder QR is generally numerically stable. The repository measures reconstruction and orthogonality errors but does not impose a pass/fail tolerance on those diagnostics.

### Cholesky
The input is normalized before Hermiticity testing and factorization. Accepted approximate Hermiticity is handled by explicit symmetrization. The reconstruction corresponds to the symmetrized normalized input.

### SVD
SVD is computed using NumPy's LAPACK-backed implementation. Numerical rank depends on a machine-precision threshold. Singular values close to that threshold should be interpreted cautiously.

### General
A small reconstruction error does not alone guarantee that every downstream calculation is well-conditioned. Orthogonality, rank and conditioning are separate numerical properties.

## 7. Computational Complexity

For dense matrices with \(m\) rows and \(n\) columns, using \(k=\min(m,n)\):

- QR: approximately \(O(mnk)\).
- SVD: approximately \(O(mnk)\) for standard dense algorithms, with constants and exact cost depending on shape and LAPACK algorithm.
- Cholesky: approximately \(O(n^3)\) for an \(n\times n\) dense matrix.

Memory requirements depend on whether reduced or complete factors are requested.

## 8. Repository API

### QR

`qr_decomposition(matrix, mode="reduced")`

Returns Q, R, mode, reconstructed matrix, reconstruction error, normalized reconstruction error and orthogonality error.

Valid modes are `"reduced"` and `"complete"`.

### Cholesky

`cholesky_decomposition(matrix, tolerance=None)`

Returns L, reconstructed matrix, Hermiticity error, reconstruction error and `is_positive_definite`.

Invalid or non-positive-definite inputs raise `ValueError`.

### SVD

`svd_decomposition(matrix, full_matrices=False)`

Returns U, singular values, Sigma, Vh, reconstructed matrix, reconstruction diagnostics, left/right orthogonality errors, numerical rank, rank tolerance and full-matrix setting.

The `full_matrices` parameter must be boolean.

## 9. Summary

QR provides orthonormal factorization, Cholesky exploits Hermitian positive definiteness, and SVD exposes the singular spectrum of an arbitrary rectangular matrix.

Their mathematical conditions and numerical diagnostics are distinct. The repository verifies each decomposition through reconstruction and orthogonality or Hermiticity measurements, while reporting numerical rank for SVD.
