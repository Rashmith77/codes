# Results and Discussion: Quadratic Equation Solver

## 1. Objective

Evaluate the implementation using a representative quadratic equation and automated numerical tests.

## 2. Demonstration equation

The equation selected for the demonstration is

\[
x^2-5x+6=0.
\]

The coefficients are

\[
a=1,\qquad b=-5,\qquad c=6.
\]

## 3. Analytical solution

The discriminant is

\[
D=b^2-4ac
\]

\[
D=(-5)^2-4(1)(6)=1.
\]

Since \(D>0\), the equation has two distinct real roots.

Using the quadratic formula,

\[
x=\frac{5\pm\sqrt{1}}{2},
\]

giving

\[
\boxed{x_1=3,\qquad x_2=2}.
\]

## 4. Computational results

For this demonstration, the numerical solver produces:

| Quantity | Result |
|---|---|
| Discriminant | 1.0 |
| Exact discriminant | \(1/1\) |
| Classification | Two distinct real roots |
| First root | 3.0 |
| Second root | 2.0 |
| Absolute residuals | 0.0, 0.0 |
| Normalized residuals | 0.0, 0.0 |

The numerical results agree with the analytical solution.

## 5. Numerical stability assessment

Additional numerical cases were examined during the solver audit.

| Test case | Numerical observation |
|---|---|
| Ordinary quadratic | Correct distinct real roots |
| Cancellation-sensitive coefficients | Stable \(q\)-formulation avoids the direct cancellation-prone calculation |
| Large coefficients | Finite roots and small normalized residuals |
| Small coefficients | Correct roots for the tested case |
| Complex roots | Correct complex-conjugate structure |
| Nearly repeated roots | Distinct roots retained when the exact discriminant is positive |
| Large root range | Roots with substantially different magnitudes are handled |
| Large coefficient magnitudes | Finite roots retained for the tested coefficients |

For the tested large-coefficient case \(a=10^{200}\), \(b=-5\times10^{200}\), and \(c=6\times10^{200}\), the normalized residuals were approximately \(4.39\times10^{-18}\) and \(6.86\times10^{-19}\).

These results demonstrate the benefit of normalized residuals when comparing equations with different coefficient scales.

## 6. Automated validation

At the most recent full-repository test checkpoint, the complete test suite reported:

\[
\boxed{847\text{ passed}}
\]

in 4.03 seconds.

This count applies to the entire repository test suite, not only the quadratic solver.

An earlier targeted quadratic solver and exporter test checkpoint reported 20 passing tests. Subsequent tests expanded this coverage.

The tests cover:

- Matrix addition, subtraction, multiplication, determinant, and inverse.
- Singular matrices and invalid matrix dimensions.
- Distinct real roots.
- Repeated real roots.
- Complex roots.
- Invalid and non-finite coefficients.
- Root residuals.
- Coefficient scaling invariance.
- Nearly repeated roots.
- JSON and CSV exports.
- Strict JSON handling of non-finite values.
- HTML report generation.
- Missing visualization file handling.

These are recorded audit checkpoints; the suite should be rerun after the current documentation and source changes are complete.

## 7. Discussion

For the demonstration equation, the numerical results agree with the analytical solution.

The stable \(q\)-formulation reduces cancellation in the calculation of distinct real roots.

The exact rational discriminant provides a more reliable basis for classifying the supplied floating-point coefficients than relying only on a potentially overflowed or underflowed floating-point discriminant.

The residual calculations use rational arithmetic on the returned floating-point roots and supplied coefficients. Normalized residuals provide a scale-aware measure of the numerical solution quality.

The numerical tests demonstrate strong performance for the representative cases examined. They do not establish universal accuracy for all possible inputs.

## 8. Limitations

The current test suite covers representative numerical cases rather than the full range of floating-point inputs.

Decimal arithmetic uses finite precision, and the final roots are represented as floating-point numbers. Extremely large, small, or ill-conditioned problems require additional validation.

The exact rational calculations describe the supplied binary floating-point values and cannot restore information lost before the solver receives its inputs.

## 9. Conclusion

The quadratic solver combines analytical formulas, exact rational discriminant classification, higher-precision intermediate arithmetic, a numerically stable root formulation, numerical residual verification, automated testing, visualization, data export, logging, and HTML reporting.

The implementation provides a reusable foundation for future numerical-computing modules.
