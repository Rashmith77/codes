# Computational Methodology: Quadratic Equation Solver

## 1. Objective

Develop a reusable numerical program to solve quadratic equations with real coefficients, classify their roots, and verify the numerical results.

## 2. Computational environment

- Programming language: Python
- Standard numerical representations: Python floating-point numbers
- Exact rational arithmetic: `fractions.Fraction`
- Higher-precision intermediate arithmetic: `decimal.Decimal`
- Intermediate Decimal precision: 100 decimal digits
- Testing framework: pytest
- Static visualization: Matplotlib
- Interactive visualization: Plotly
- Data formats: JSON and CSV

## 3. Input specification

The solver accepts three coefficients:

\[
a,\quad b,\quad c
\]

The input must satisfy:

- All coefficients must be real numbers.
- Boolean values are not accepted as numerical coefficients.
- All coefficients must be finite.
- The leading coefficient must be nonzero.
- Inputs must be convertible to finite Python floating-point values.

## 4. Numerical procedure

The solver follows these operations:

1. Validate the coefficient types and values.
2. Convert the accepted coefficients into Python floating-point values.
3. Construct exact rational representations of the supplied floating-point coefficients.
4. Calculate the exact rational discriminant.
5. Determine the root classification from the exact discriminant sign.
6. Convert the exact discriminant into a higher-precision Decimal representation for root calculations.
7. Calculate distinct real roots using the stable \(q\)-formulation when the discriminant is positive.
8. Calculate the repeated real root when the discriminant is zero.
9. Calculate the complex-conjugate roots when the discriminant is negative.
10. Convert the calculated roots into finite floating-point values.
11. Evaluate the polynomial residuals using exact rational arithmetic on the supplied coefficients and returned root components.
12. Calculate absolute and normalized residuals.
13. Return the results in a structured dictionary.

## 5. Numerical verification

The implementation is tested using known analytical solutions.

Additional tests examine:

- Coefficient scaling invariance.
- Nearly repeated roots.
- Invalid and non-finite inputs.
- Large and small coefficient magnitudes.
- Absolute residual accuracy.
- Normalized residual accuracy.
- Exact discriminant representation.
- Finite root conversion.

The tests are automated with pytest.

Residuals are calculated using exact rational representations of the binary floating-point inputs and returned root components. This reduces avoidable arithmetic error during residual evaluation, although the returned roots themselves remain floating-point approximations.

## 6. Output generation

The analysis pipeline produces:

| Output | Purpose |
|---|---|
| JSON | Machine-readable numerical results |
| CSV | Tabular numerical results |
| PNG | Static polynomial graph |
| HTML | Interactive polynomial graph |
| Log | Execution history and error records |

The quadratic solver result includes coefficient information, the floating-point discriminant, the exact discriminant representation, root classification, roots, absolute residuals, and normalized residuals.

The JSON exporter represents non-finite numerical values using `null` together with status information, rather than writing non-standard JSON numerical constants.

## 7. Reproducibility

The pipeline uses a fixed demonstration equation and deterministic calculations.

Outputs are saved in predefined project directories. Automated tests can be rerun to check that the implementation continues to behave as expected.

The exact rational discriminant representation also provides a reproducible record of the discriminant associated with the supplied floating-point coefficients.

## 8. Limitations

- Decimal arithmetic uses finite precision.
- Exact rational arithmetic represents the supplied binary floating-point values, not necessarily their intended decimal values.
- Final roots are converted to floating-point values.
- Extremely large roots may exceed the representable floating-point range and are rejected.
- Very small quantities may lose information during floating-point conversion.
- Residuals alone do not guarantee that a root is accurately determined, particularly for ill-conditioned equations.
- The current tests cover representative cases, not every possible coefficient combination.

## 9. Future improvements

- Add systematic tests over a broad range of coefficient magnitudes.
- Compare results against an independent high-precision reference.
- Add condition-number analysis.
- Investigate root accuracy for highly ill-conditioned equations.
- Expand automated numerical analysis reports.
