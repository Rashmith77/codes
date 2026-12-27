# Numerical Analysis of Linear Systems

## 1. Introduction

Numerical linear algebra studies algorithms for solving matrix problems on finite-precision computers.

A mathematical problem may have an exact solution, but a computer generally calculates an approximation because floating-point arithmetic has finite precision.

Three important questions arise:

1. Is the mathematical problem sensitive to small perturbations?
2. Is the numerical algorithm stable?
3. How accurate is the computed result?

These questions are related but are not interchangeable.

## 2. Floating-Point Arithmetic

A floating-point operation is commonly modelled as

\[
\operatorname{fl}(a\circ b)=(a\circ b)(1+\delta),
\qquad |\delta|\leq u,
\]

where:

- \(\circ\) is an arithmetic operation;
- \(u\) is the unit roundoff;
- \(\delta\) represents relative rounding error.

For IEEE double precision,

\[
\epsilon_{\mathrm{machine}}\approx 2.22\times10^{-16}.
\]

Repeated arithmetic operations introduce rounding errors. Their effects depend on both the algorithm and the problem.

## 3. Matrix Norms

For a vector \(x\), the Euclidean norm is

\[
\|x\|_2=\sqrt{\sum_i |x_i|^2}.
\]

The spectral matrix norm is

\[
\|A\|_2=\sigma_{\max}(A),
\]

where \(\sigma_{\max}\) is the largest singular value.

The spectral norm is induced by the Euclidean vector norm:

\[
\|A\|_2=\max_{x\neq0}\frac{\|Ax\|_2}{\|x\|_2}.
\]

It measures the maximum amplification of a vector by a matrix.

## 4. Condition Number

For a nonsingular square matrix, the spectral condition number is

\[
\boxed{\kappa_2(A)=\|A\|_2\|A^{-1}\|_2}
\]

Equivalently,

\[
\kappa_2(A)=\frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}.
\]

A condition number close to one indicates a well-conditioned matrix. A large condition number indicates that small perturbations may produce large relative changes in the solution.

For a singular matrix,

\[
\kappa_2(A)=\infty.
\]

The condition number is invariant under nonzero scalar multiplication:

\[
\kappa_2(cA)=\kappa_2(A),\qquad c\neq0.
\]

### 4.1 Interpretation

A large condition number does not mean that every numerical algorithm will fail. It means the underlying mathematical problem is sensitive.

The condition number describes the problem, not the algorithm.

### 4.2 Relative sensitivity

For a nonsingular system

\[
Ax=b,
\]

a small perturbation in the right-hand side gives, to first order,

\[
\frac{\|\delta x\|}{\|x\|}
\lesssim
\kappa(A)\frac{\|\delta b\|}{\|b\|}.
\]

This is a first-order sensitivity estimate, not an unconditional equality.

## 5. Perturbation of Linear Systems

Consider

\[
Ax=b.
\]

Now perturb both the matrix and the right-hand side:

\[
(A+\delta A)(x+\delta x)=b+\delta b.
\]

Expanding,

\[
Ax+A\delta x+\delta A x+\delta A\delta x
=b+\delta b.
\]

Since \(Ax=b\),

\[
A\delta x+\delta A x+\delta A\delta x=\delta b.
\]

Ignoring the second-order term,

\[
A\delta x\approx\delta b-\delta A x.
\]

Therefore,

\[
\delta x\approx A^{-1}(\delta b-\delta A x).
\]

This relation explains why matrix and RHS perturbations can affect a solution differently.

## 6. Forward Error

Forward error measures the difference between a computed solution and a reference solution.

If \(x\) is the computed solution and \(x_{\mathrm{ref}}\) is a reference,

\[
e_f=x-x_{\mathrm{ref}}.
\]

Absolute forward error:

\[
E_f=\|x-x_{\mathrm{ref}}\|_2.
\]

Relative forward error:

\[
\boxed{
E_{f,\mathrm{rel}}=
\frac{\|x-x_{\mathrm{ref}}\|_2}
{\|x_{\mathrm{ref}}\|_2}
}
\]

when the reference norm is nonzero.

A numerical reference is not necessarily an exact mathematical solution. In this project, NumPy's linear solver supplies the reference.

If the reference is zero, a nonzero relative error is undefined; the implementation reports infinity for a nonzero difference.

## 7. Residual

For a computed solution \(x\), the residual is

\[
\boxed{r=Ax-b}.
\]

The residual measures how closely the computed solution satisfies the original equations.

Absolute residual:

\[
E_r=\|Ax-b\|_2.
\]

Relative residual:

\[
E_{r,\mathrm{rel}}=
\frac{\|Ax-b\|_2}{\|b\|_2},
\]

when \(b\neq0\).

A small residual does not necessarily imply a small forward error. An ill-conditioned problem may have a small residual but a substantially inaccurate solution.

## 8. Backward Error

Backward error asks a different question:

How much must the original problem be perturbed so that the computed solution becomes an exact solution of the perturbed problem?

A normwise relative backward-error indicator is

\[
\boxed{
\eta=
\frac{\|Ax-b\|_2}
{\|A\|_2\|x\|_2+\|b\|_2}
}.
\]

A small backward error indicates that the computed solution satisfies a nearby problem.

This is a normwise indicator. It is not necessarily the smallest componentwise perturbation.

## 9. Relationship Between Forward Error and Backward Error

A numerical algorithm may be backward stable but still produce a solution with significant forward error when the problem is ill-conditioned.

A useful conceptual relationship is

\[
\text{forward error}
\approx
\text{condition number}
\times
\text{backward error}.
\]

This is a qualitative first-order relationship, subject to suitable assumptions and sufficiently small perturbations.

It explains why both conditioning and algorithmic stability must be examined.

## 10. Numerical Stability

An algorithm is numerically stable when its computed result can be interpreted as the exact solution of a nearby problem, with a suitably small perturbation.

For a linear solver, a small backward error is an important practical stability indicator.

This project compares:

- Gaussian elimination with partial pivoting;
- Gauss-Jordan elimination with partial pivoting;
- LU decomposition with partial pivoting.

The comparison uses the same input system and evaluates the resulting residual, forward error and backward error.

## 11. Sensitivity Analysis

Sensitivity analysis studies how the solution changes when the inputs change.

For

\[
Ax=b,
\]

consider perturbed inputs

\[
A_p=A+\delta A,
\qquad
b_p=b+\delta b.
\]

The perturbed solution is

\[
x_p=A_p^{-1}b_p,
\]

provided \(A_p\) is nonsingular.

The relative solution change is

\[
S_x=
\frac{\|x_p-x\|_2}{\|x\|_2}.
\]

Relative matrix perturbation:

\[
S_A=\frac{\|\delta A\|_2}{\|A\|_2}.
\]

Relative RHS perturbation:

\[
S_b=\frac{\|\delta b\|_2}{\|b\|_2}.
\]

These ratios require nonzero reference norms. A zero reference produces an undefined relative quantity.

Sensitivity experiments should distinguish between changing only the matrix, changing only the RHS, and changing both.

## 12. Numerical Rank and Singular Values

For singular values

\[
\sigma_1\geq\sigma_2\geq\cdots\geq\sigma_n\geq0,
\]

numerical rank is determined using a tolerance.

The project uses the default scale-aware threshold

\[
\tau=
\max(m,n)\epsilon_{\mathrm{machine}}\sigma_1.
\]

The numerical rank is

\[
r=\#\{\sigma_i>\tau\}.
\]

Numerical rank is a floating-point classification. It can differ from exact algebraic rank.

A matrix can be mathematically nonsingular but numerically close to singular.

## 13. Scale Invariance and Stable Computation

For a nonzero scalar \(c\),

\[
\kappa(cA)=\kappa(A).
\]

Relative sensitivity measures should also remain invariant when the entire system and its perturbations are scaled consistently.

Directly computing squares of very large or very small numbers can cause overflow or underflow.

A stable vector norm uses scaling:

\[
s=\max_i |x_i|,
\]

\[
\|x\|_2=
s\sqrt{\sum_i\left|\frac{x_i}{s}\right|^2}.
\]

This reduces unnecessary intermediate overflow and underflow.

For backward-error calculations, logarithmic evaluation can avoid directly forming a large denominator.

However, stable norms cannot prevent every overflow. Matrix-vector multiplication itself can exceed the representable floating-point range.

## 14. Applications in Computational Physics

### 14.1 Quantum mechanics

Discretized eigenvalue and linear-system problems occur in quantum mechanics.

For example,

\[
(H-EI)\psi=f
\]

is a linear system involving a Hamiltonian matrix \(H\), energy \(E\), state vector \(\psi\), and forcing vector \(f\).

Conditioning and numerical stability influence the reliability of computed states and responses.

### 14.2 Finite-difference methods

Discretizing differential equations often produces sparse linear systems.

The matrix structure and conditioning influence solver performance and accuracy.

### 14.3 Finite-element methods

Finite-element discretization produces systems of the form

\[
K u=f,
\]

where \(K\) is a stiffness matrix.

Ill-conditioning can arise from mesh refinement, material contrast and poor scaling.

### 14.4 Scientific simulations

Sensitivity and stability analysis help distinguish physical sensitivity from numerical error.

They are important when validating simulation results and comparing algorithms.

## 15. Limitations and Interpretation

1. A condition number is not a direct measurement of algorithm quality.
2. A small residual does not guarantee a small forward error.
3. A numerical reference solution is not exact ground truth.
4. Numerical rank depends on the selected tolerance.
5. Relative errors are undefined when their reference norms are zero.
6. Extreme-scale calculations remain limited by floating-point range.
7. A solver may fail before a diagnostic can be calculated.

## 16. Conclusion

Reliable numerical linear algebra requires examining the mathematical problem and the numerical algorithm separately.

Condition numbers characterize sensitivity. Forward error measures solution accuracy relative to a reference. Residuals measure equation satisfaction. Backward error measures the size of a nearby problem.

Together, these quantities provide a more complete assessment of numerical solutions.
