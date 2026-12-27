# Numerical Analysis Algorithms

## 1. Purpose

This document describes the numerical-analysis implementation in:

`src/linear_algebra/numerical_analysis/`

The package provides:

- Matrix condition-number analysis.
- Solution sensitivity analysis.
- Numerical solver-stability comparison.

Shared residual and backward-error calculations are provided by:

`src/linear_algebra/linear_systems/residual_analysis.py`

Stable norm utilities are provided by:

`src/linear_algebra/linear_systems/stable_norms.py`

## 2. Matrix Condition Number

Implementation:

`condition_number.py`

Public function:

`matrix_condition_number(matrix, norm_type=2)`

### 2.1 Validation

The input must be a finite, nonempty numeric matrix.

Supported norms:

- `2`: spectral condition number; rectangular matrices are supported.
- `1`: matrix 1-norm condition number; square matrices only.
- `"fro"`: Frobenius-norm condition number; square matrices only.
- `np.inf`: infinity-norm condition number; square matrices only.

### 2.2 Scaling

The algorithm calculates

\[
s=\max_{i,j}|A_{ij}|.
\]

For nonzero matrices,

\[
B=A/s.
\]

The condition number is invariant under nonzero scalar multiplication, so it can be calculated from \(B\).

This scaling reduces avoidable overflow and underflow in the SVD and condition-number calculations.

### 2.3 Spectral condition number

The algorithm calculates singular values of \(B\):

\[
\sigma_1\geq\cdots\geq\sigma_p,
\qquad p=\min(m,n).
\]

Then

\[
\kappa_2(B)=\frac{\sigma_1}{\sigma_p}
\]

when the smallest singular value is nonzero.

### 2.4 Numerical rank

The scaled rank threshold is

\[
\tau_s=
\max(m,n)\epsilon_{\mathrm{machine}}\sigma_1.
\]

The numerical rank is

\[
r=\#\{\sigma_i>\tau_s\}.
\]

The original-scale threshold is

\[
\tau=s\tau_s.
\]

The returned fields are deliberately separated:

- `scaled_singular_values`: singular values of \(B\).
- `singular_values`: singular values restored to the original scale.
- `scaled_rank_tolerance`: threshold in the scaled representation.
- `rank_tolerance`: threshold in the original representation.
- `numerical_rank`: rank calculated using the scaled threshold.

This avoids comparing quantities expressed in incompatible scales.

### 2.5 Return structure

The result contains:

| Field | Meaning |
|---|---|
| `condition_number` | Calculated condition number |
| `norm_type` | Selected norm |
| `singular_values` | Original-scale singular values |
| `scaled_singular_values` | Singular values of normalized matrix |
| `numerical_rank` | Numerical rank |
| `rank_tolerance` | Original-scale threshold |
| `scaled_rank_tolerance` | Normalized threshold |
| `smallest_singular_value` | Smallest original-scale singular value |
| `is_ill_conditioned` | True for infinite condition number or condition number above \(10^{10}\) |

The ill-conditioning threshold is a project diagnostic convention, not a universal mathematical boundary.

For the zero matrix, the condition number is infinity and numerical rank is zero.

## 3. Residual Analysis

Implementation:

`linear_systems/residual_analysis.py`

Public function:

`analyze_linear_system_residual(A, x, b)`

### 3.1 Residual calculation

The original system is retained:

\[
r=Ax-b.
\]

The implementation checks whether the residual contains finite values. If the matrix-vector calculation produces non-finite results, it raises `FloatingPointError`.

### 3.2 Norm calculations

The implementation uses:

- `stable_vector_norm` for vectors.
- `stable_matrix_spectral_norm` for the matrix.

These utilities scale their inputs before evaluating norms.

### 3.3 Backward error

The normwise backward-error indicator is

\[
\eta=
\frac{\|r\|_2}
{\|A\|_2\|x\|_2+\|b\|_2}.
\]

The implementation evaluates the denominator using logarithmic scaling.

For positive quantities \(a\) and \(b\),

\[
\log(a+b)
=
m+\log(e^{\log a-m}+e^{\log b-m}),
\]

where

\[
m=\max(\log a,\log b).
\]

This is a log-sum-exp calculation.

It avoids directly forming a potentially overflowing denominator.

## 4. Solution Sensitivity

Implementation:

`sensitivity.py`

Public function:

`analyze_solution_sensitivity(A, b, delta_A=None, delta_b=None)`

### 4.1 Original solution

The original system is solved:

\[
Ax=b.
\]

The original solution is calculated using a direct numerical solve.

### 4.2 Perturbed system

The perturbations are incorporated as

\[
A_p=A+\delta A,
\]

\[
b_p=b+\delta b.
\]

The perturbed system is solved:

\[
A_p x_p=b_p.
\]

The function reports the original and perturbed solutions and relative changes.

### 4.3 Dtype promotion

The implementation promotes the data type using the matrix, RHS and perturbations.

This is important for complex perturbations.

For example, a real matrix can receive a complex perturbation:

\[
\delta A=
\begin{pmatrix}
0&i\\
0&0
\end{pmatrix}.
\]

The imaginary component must not be discarded during conversion.

### 4.4 Sensitivity diagnostics

Relative solution change:

\[
S_x=\frac{\|x_p-x\|_2}{\|x\|_2}.
\]

Relative matrix perturbation:

\[
S_A=\frac{\|\delta A\|_2}{\|A\|_2}.
\]

Relative RHS perturbation:

\[
S_b=\frac{\|\delta b\|_2}{\|b\|_2}.
\]

The implementation uses stable norm utilities for these quantities.

If a reference norm is zero, the corresponding relative ratio is undefined. The implementation represents a zero-over-zero case as zero and a nonzero-over-zero case as infinity.

### 4.5 Important limitations

- The perturbed matrix must remain nonsingular.
- The computed solution must be finite.
- Extreme input values can still overflow during matrix addition or solving.
- Stable norms do not guarantee that every preceding arithmetic operation is safe.

## 5. Solver Stability Analysis

Implementation:

`stability.py`

Public function:

`analyze_solver_stability(A, b)`

The function compares:

1. Gaussian elimination.
2. Gauss-Jordan elimination.
3. LU-based solving.

### 5.1 Reference solution

The reference solution is calculated using

`numpy.linalg.solve`.

It is a numerical reference rather than an exact mathematical solution.

### 5.2 Solver execution

Each solver receives the same original matrix and RHS.

The output solution is checked for finite values.

### 5.3 Shared residual analysis

The stability function calls

`analyze_linear_system_residual(A, numerical_solution, b)`

for each solver.

This centralizes residual and backward-error calculations and avoids maintaining duplicate implementations.

### 5.4 Relative residual

\[
R_{\mathrm{rel}}=
\frac{\|Ax-b\|_2}{\|b\|_2}.
\]

If the RHS is zero, the implementation reports zero when the residual is also zero and infinity otherwise.

### 5.5 Forward error

\[
E_f=\|x-x_{\mathrm{ref}}\|_2.
\]

Relative forward error:

\[
E_{f,\mathrm{rel}}=
\frac{\|x-x_{\mathrm{ref}}\|_2}
{\|x_{\mathrm{ref}}\|_2}.
\]

The reference is the NumPy numerical solution, not an exact solution.

### 5.6 Backward error

Backward error is supplied by the shared residual-analysis function.

This avoids directly evaluating a potentially overflowing denominator.

### 5.7 Return structure

Top-level fields:

| Field | Meaning |
|---|---|
| `matrix` | Validated coefficient matrix |
| `rhs` | Validated RHS |
| `reference_solution` | NumPy numerical reference |
| `condition_number` | Spectral condition number |
| `numerical_rank` | Numerical rank |
| `solver_results` | Diagnostics for each solver |

Each solver result contains:

- `solution`
- `residual`
- `residual_norm`
- `relative_residual`
- `forward_error`
- `relative_forward_error`
- `backward_error`

## 6. Numerical Validation and Failure Modes

The implementation rejects:

- Non-square matrices where square systems are required.
- Non-finite inputs.
- Invalid vector dimensions.
- Non-numeric inputs.
- Singular systems where a unique solution is required.
- Invalid norm selections.
- Non-finite numerical solutions.

Potential numerical failures include:

- SVD non-convergence.
- Linear-solver failure.
- Overflow in matrix-vector multiplication.
- Overflow in perturbed matrix construction.
- Underflow of quantities smaller than the floating-point range.

Failures should be reported rather than silently replaced with apparently valid values.

## 7. Computational Complexity

For a dense \(n\times n\) matrix:

| Operation | Approximate complexity |
|---|---|
| LU decomposition | \(O(n^3)\) |
| Gaussian elimination | \(O(n^3)\) |
| Gauss-Jordan elimination | \(O(n^3)\) |
| Full SVD | \(O(n^3)\) |
| Matrix-vector multiplication | \(O(n^2)\) |
| Vector norm | \(O(n)\) |

The solver-stability comparison performs multiple dense solves and condition-number analysis. It is intended for numerical diagnostics, not as a low-cost production solver wrapper.

## 8. Reproducibility

For reproducible analysis:

1. Preserve the original matrix and RHS.
2. Record the solver and numerical tolerances.
3. Record NumPy and SciPy versions.
4. Preserve computed solutions and diagnostics.
5. Compare algorithms using identical input systems.
6. Record failures rather than omitting unsuccessful cases.
7. Use scale-aware tests for numerical invariance.

## 9. Testing Strategy

The test suite should cover:

- Identity and diagonal matrices.
- Singular and ill-conditioned matrices.
- Real and complex systems.
- Rectangular condition-number calculations.
- Invalid input dimensions.
- Complex perturbation preservation.
- Zero reference norms.
- Large and small system scales.
- Agreement between independent solver implementations.
- Residual and backward-error consistency.

## 10. Conclusion

The numerical-analysis package separates problem conditioning, solution sensitivity and algorithmic stability.

Shared residual analysis provides consistent backward-error calculations. Stable norm utilities reduce avoidable numerical range problems. Regression tests verify the behavior of the implementation across ordinary and extreme input scales.

## 11. Exact Public API Return Contracts

This section records the return fields of the implemented functions.
The names below follow the source code exactly.

### 11.1 Condition-number return fields

`matrix_condition_number()` returns:

| Field | Meaning |
|---|---|
| `condition_number` | Calculated condition number |
| `norm_type` | Selected norm |
| `singular_values` | Singular values restored to the original scale |
| `scaled_singular_values` | Singular values of the normalized matrix |
| `numerical_rank` | Numerical rank |
| `rank_tolerance` | Original-scale rank threshold |
| `scaled_rank_tolerance` | Threshold used for scaled singular values |
| `smallest_singular_value` | Smallest original-scale singular value |
| `is_ill_conditioned` | Project diagnostic flag |

The implementation reports an infinite condition number when the numerical
rank is less than `min(A.shape)`. This can occur even when the smallest
computed singular value is nonzero, because numerical rank is tolerance-based.

For a zero matrix, the condition number is infinity, numerical rank is zero,
and both rank tolerances and the smallest singular value are zero.

The `is_ill_conditioned` flag is true when the condition number is non-finite
or exceeds `1e10`. This is a project heuristic, not a universal threshold.

Restoring singular values or the original-scale rank tolerance can exceed
the representable floating-point range. In that case, the returned value
can be infinity.

### 11.2 Sensitivity-analysis return fields

`analyze_solution_sensitivity()` returns:

| Field | Meaning |
|---|---|
| `original_solution` | Solution of the original system |
| `perturbed_solution` | Solution of the perturbed system |
| `solution_change` | Vector difference between perturbed and original solutions |
| `relative_solution_change` | Relative norm of the solution change |
| `relative_matrix_perturbation` | Relative spectral norm of the matrix perturbation |
| `relative_rhs_perturbation` | Relative Euclidean norm of the RHS perturbation |

The vector `solution_change` is not an absolute-error scalar. Its norm is
used to calculate `relative_solution_change`.

If the original solution norm is zero, a zero solution change produces a
relative change of zero; a nonzero solution change produces infinity.

The same zero-reference convention applies to matrix and RHS perturbation
ratios.

The function requires both the original and perturbed matrices to be
nonsingular. It raises `ValueError` if either linear solve fails because
of singularity.

Complex perturbations are retained through dtype promotion.

### 11.3 Solver-stability return fields

`analyze_solver_stability()` returns the following top-level fields:

| Field | Meaning |
|---|---|
| `matrix` | Validated coefficient matrix |
| `rhs` | Validated right-hand-side vector |
| `reference_solution` | Solution computed using `numpy.linalg.solve` |
| `condition_number` | Spectral condition number |
| `numerical_rank` | Numerical rank |
| `solver_results` | Nested dictionary containing the three solver comparisons |

The keys in `solver_results` are:

- `gaussian_elimination`
- `gauss_jordan`
- `lu_solver`

Each solver entry contains:

| Field | Meaning |
|---|---|
| `solution` | Computed solution |
| `residual` | Residual vector \(Ax-b\) |
| `residual_norm` | Euclidean norm of the residual |
| `relative_residual` | Residual norm divided by RHS norm |
| `forward_error` | Norm of the difference from the NumPy reference |
| `relative_forward_error` | Relative difference from the NumPy reference |
| `backward_error` | Normwise relative backward-error indicator |

The reference solution is a numerical comparison reference, not exact
ground truth.

If the RHS norm is zero, the relative residual is zero when the residual
is zero and infinity otherwise.

If the reference solution norm is zero, the relative forward error is
zero when the forward error is zero and infinity otherwise.

The function requires a nonsingular matrix. A non-finite reference or
solver solution raises `FloatingPointError`.

### 11.4 Residual-analysis return fields

`analyze_linear_system_residual()` returns:

| Field | Meaning |
|---|---|
| `residual` | Vector \(Ax-b\) |
| `residual_norm` | Euclidean norm of the residual |
| `matrix_norm_2` | Spectral matrix norm |
| `solution_norm_2` | Euclidean norm of the solution |
| `rhs_norm_2` | Euclidean norm of the RHS |
| `backward_error` | Normwise relative backward-error indicator |

The residual is calculated directly. If its calculation produces
non-finite values, the function raises `FloatingPointError`.

The backward-error denominator is evaluated using logarithmic scaling.
This avoids unnecessarily forming a potentially overflowing product
and sum, but does not prevent overflow in the residual multiplication
itself.

## 12. Interpretation Boundaries

The following distinctions must be maintained when interpreting results:

1. Numerical rank is tolerance-dependent.
2. An infinite reported condition number can indicate numerical rank
   deficiency under the selected threshold.
3. A small residual does not guarantee a small forward error.
4. Forward error is measured against a numerical reference.
5. Sensitivity ratios describe the particular perturbations supplied;
   they are not universal condition numbers.
6. Stable norm evaluation does not make every preceding arithmetic
   operation immune to overflow or underflow.
