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

The numerical solver produces:

| Quantity | Result |
|---|---|
| Discriminant | 1.0 |
| Classification | Two distinct real roots |
| First root | 3.0 |
| Second root | 2.0 |
| Absolute residuals | 0.0, 0.0 |

The normalized residuals are also calculated and stored in the generated JSON and report.

## 5. Automated validation

The complete test suite contains 19 tests.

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
- HTML report generation.
- Missing visualization file handling.

All 19 tests passed in the latest recorded test run.

## 6. Discussion

For the demonstration equation, the numerical results agree with the analytical solution.

The coefficient-scaling test verifies that multiplying all coefficients by a large common factor does not change the calculated roots.

The nearly repeated-root test verifies that two close real roots are still classified as distinct.

Residual calculations provide an additional check by substituting the calculated roots into the original polynomial.

## 7. Limitations

The current test suite covers representative numerical cases rather than the full range of floating-point inputs.

Decimal arithmetic uses finite precision, and the final roots are represented as floating-point numbers. Extremely large, small, or ill-conditioned problems require additional validation.

## 8. Conclusion

The quadratic solver successfully combines analytical formulas, higher-precision intermediate arithmetic, numerical verification, automated testing, visualization, data export, logging, and HTML reporting.

The implementation provides a reusable foundation for future numerical-computing modules.
