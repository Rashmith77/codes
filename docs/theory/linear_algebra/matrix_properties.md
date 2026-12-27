# Matrix Properties: Mathematical Theory

## 1. Introduction

Matrix properties describe structural features that determine algebraic behaviour, geometry, spectral properties, and numerical applications.

This chapter studies orthogonal, unitary, Hermitian, skew-Hermitian, normal, positive-definite, semidefinite, and indefinite matrices.

## 2. Orthogonal Matrices

A real square matrix Q is orthogonal if

\[
Q^TQ=QQ^T=I.
\]

Consequently,

\[
Q^{-1}=Q^T.
\]

For any real vector x,

\[
\|Qx\|_2^2=x^TQ^TQx=x^Tx.
\]

Thus orthogonal transformations preserve Euclidean lengths and inner products. They describe rotations, reflections, and combinations of these transformations.

Taking determinants gives

\[
(\det Q)^2=1,
\qquad \det Q=\pm1.
\]

## 3. Unitary Matrices

A complex square matrix U is unitary if

\[
U^\dagger U=UU^\dagger=I,
\]

where \(U^\dagger=(U^*)^T\).

Its inverse is \(U^{-1}=U^\dagger\).

For complex vectors x and y,

\[
\langle Ux,Uy\rangle
=x^\dagger U^\dagger Uy
=x^\dagger y.
\]

Unitary transformations preserve complex inner products and norms.

In quantum mechanics, the time evolution of a closed system is unitary. For a time-independent Hermitian Hamiltonian,

\[
U(t)=e^{-iHt/\hbar}.
\]

This preserves the norm and total probability of a quantum state.

## 4. Hermitian Matrices

A complex square matrix H is Hermitian if

\[
H^\dagger=H.
\]

For real matrices, this reduces to \(H^T=H\).

If \(Hv=\lambda v\), then

\[
v^\dagger Hv=\lambda v^\dagger v.
\]

Since H is Hermitian, \(v^\dagger Hv\) is real. Therefore every eigenvalue of H is real.

The spectral theorem states that

\[
H=UDU^\dagger,
\]

where U is unitary and D is real and diagonal.

In quantum mechanics, observables are represented by Hermitian operators. Their eigenvalues represent possible measurement outcomes.

## 5. Skew-Hermitian Matrices

A matrix K is skew-Hermitian if

\[
K^\dagger=-K.
\]

For real matrices, \(K^T=-K\).

If \(Kv=\lambda v\), then

\[
\lambda v^\dagger v=-\lambda^*v^\dagger v.
\]

Hence

\[
\lambda=-\lambda^*.
\]

The eigenvalues are therefore purely imaginary or zero. Also, \(iK\) is Hermitian.

## 6. Normal Matrices

A square matrix A is normal if

\[
A^\dagger A=AA^\dagger.
\]

Every finite-dimensional complex normal matrix is unitarily diagonalizable:

\[
A=UDU^\dagger.
\]

Hermitian, skew-Hermitian, and unitary matrices are all normal. Normality is a broader structural property and does not imply Hermiticity.

## 7. Positive and Negative Definiteness

For a Hermitian matrix A, define its quadratic form:

\[
q(x)=x^\dagger Ax.
\]

### 7.1 Positive definite

\[
x^\dagger Ax>0
\quad \text{for every }x\ne0.
\]

Equivalently, all eigenvalues are strictly positive.

### 7.2 Positive semidefinite

\[
x^\dagger Ax\geq0
\quad \text{for every }x.
\]

Equivalently, all eigenvalues are nonnegative.

### 7.3 Negative definite

\[
x^\dagger Ax<0
\quad \text{for every }x\ne0.
\]

All eigenvalues are strictly negative.

### 7.4 Negative semidefinite

\[
x^\dagger Ax\leq0
\quad \text{for every }x.
\]

All eigenvalues are nonpositive.

### 7.5 Indefinite

A Hermitian matrix is indefinite if its quadratic form takes both positive and negative values. Equivalently, it has both positive and negative eigenvalues.

## 8. Eigenvalue Classification

| Eigenvalue condition | Classification |
|---|---|
| All positive | Positive definite |
| All nonnegative, at least one zero | Positive semidefinite |
| All negative | Negative definite |
| All nonpositive, at least one zero | Negative semidefinite |
| Both positive and negative | Indefinite |

The zero matrix is both positive and negative semidefinite, but neither positive nor negative definite.

## 9. Relationships Between Matrix Classes

- Every Hermitian matrix is normal.
- Every skew-Hermitian matrix is normal.
- Every unitary matrix is normal.
- Every real orthogonal matrix is unitary when considered over the complex field.
- A Hermitian matrix need not be positive definite.

Positive definiteness requires an additional condition on the eigenvalues.

## 10. Numerical Considerations

Floating-point calculations test structural identities approximately.

For example, the Hermitian error is

\[
\epsilon_H=\|A-A^\dagger\|_2.
\]

A scale-independent relative measure is

\[
\epsilon_{H,\mathrm{rel}}
=\frac{\|A-A^\dagger\|_2}{\|A\|_2}.
\]

Normality can be examined using

\[
\epsilon_N=\|A^\dagger A-AA^\dagger\|_2.
\]

Normalization before sensitive matrix operations can reduce overflow and underflow risks.

### 10.1 Tolerance-dependent classification

Numerical positive definiteness depends on the selected eigenvalue tolerance. A small positive eigenvalue may be treated as numerically zero.

This is a numerical classification, not proof that the exact eigenvalue is zero.

### 10.2 Floating-point limitations

Very large and very small entries can cause overflow or underflow in direct calculations. Scaling, relative errors, and stable norm algorithms improve robustness.

## 11. Applications in Computational Physics

### 11.1 Quantum mechanics

Hermitian Hamiltonians have real energy eigenvalues. Unitary transformations preserve quantum-state normalization.

### 11.2 Quantum information

Unitary matrices describe quantum gates and transformations of quantum states.

### 11.3 Optimization

Positive-definite Hessians characterize strict local minima under the usual second-order conditions. Positive-semidefinite Hessians are associated with convexity for twice-differentiable functions on convex domains.

### 11.4 Numerical methods

Orthogonal and unitary transformations preserve Euclidean norms and are important in stable numerical algorithms.

## 12. Summary

Matrix properties connect algebraic identities with geometry, spectral theory, quantum mechanics, optimization, and numerical computation.
