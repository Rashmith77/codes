# Computational Methodology: Quadratic Equation Solver

## 1. Objective

Develop a reusable numerical program to solve quadratic equations with real coefficients, classify their roots, and verify the numerical results.

## 2. Computational environment

- Programming language: Python
- Numerical arithmetic: Decimal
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
- All coefficients must be finite.
- The leading coefficient must be nonzero.

## 4. Numerical procedure

The solver follows these operations:

1. Validate the coefficients.
2. Convert floating-point inputs to Decimal representations.
3. Calculate the discriminant with higher-precision intermediate arithmetic.
4. Determine the root classification.
5. Calculate the roots using the stable quadratic formulation where applicable.
6. Convert the roots to floating-point values.
7. Evaluate the original polynomial at each root.
8. Calculate absolute and normalized residuals.
9. Return a structured result.

## 5. Numerical verification

The implementation is tested using known analytical solutions.

Additional tests examine:

- Coefficient scaling invariance.
- Nearly repeated roots.
- Invalid and non-finite inputs.
- Residual accuracy.

The tests are automated with pytest.

## 6. Output generation

The analysis pipeline produces:

| Output | Purpose |
|---|---|
| JSON | Machine-readable numerical results |
| CSV | Tabular numerical results |
| PNG | Static polynomial graph |
| HTML | Interactive polynomial graph |
| Log | Execution history and error records |

## 7. Reproducibility

The pipeline uses a fixed demonstration equation and deterministic calculations.

Outputs are saved in predefined project directories. Automated tests can be rerun to check that the implementation continues to behave as expected.

## 8. Limitations

- Decimal arithmetic uses finite precision.
- Final roots are converted to floating-point values.
- Extremely large or small roots may exceed the representable floating-point range or lose precision.
- Residuals alone do not guarantee that a root is accurately determined, particularly for ill-conditioned equations.
- The current tests cover representative cases, not every possible coefficient combination.

## 9. Future improvements

- Add systematic tests over a broad range of coefficient magnitudes.
- Compare results against an independent high-precision reference.
- Add condition-number analysis.
- Handle unrepresentable roots explicitly.
- Generate automated numerical analysis reports.
