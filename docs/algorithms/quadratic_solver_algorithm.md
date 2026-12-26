# Quadratic Equation Solver — Algorithm Design

**Project:** Mathematical Computing Laboratory  
**Module:** Polynomial Equation Solver  
**File:** `quadratic_solver_algorithm.md`  
**Status:** Algorithm design

---

## 1. Problem Definition

The objective is to develop a reliable numerical algorithm to solve quadratic equations of the form:

\[
ax^2+bx+c=0,\qquad a\ne0
\]

The algorithm must calculate the roots, classify their nature, verify their correctness, and provide results for further analysis and visualization.

## 2. Input Parameters

| Parameter | Description |
|---|---|
| \(a\) | Coefficient of the quadratic term |
| \(b\) | Coefficient of the linear term |
| \(c\) | Constant coefficient |

All coefficients must be finite real numbers.

## 3. Mathematical Foundation

The discriminant is:

\[
D=b^2-4ac
\]

The discriminant determines the nature of the roots.

- \(D>0\): Two distinct real roots.
- \(D=0\): Two equal real roots.
- \(D<0\): Two complex-conjugate roots.

The conventional quadratic formula is:

\[
x_{1,2}=\frac{-b\pm\sqrt D}{2a}
\]

## 4. Numerical Stability

Direct evaluation of the quadratic formula can cause catastrophic cancellation when subtracting nearly equal quantities.

For real, distinct roots, we will use the stable formulation:

\[
q=-\frac12\left(b+\operatorname{sign}(b)\sqrt D\right)
\]

The roots are then:

\[
x_1=\frac qa,\qquad x_2=\frac cq
\]

Special cases, including repeated roots and complex roots, will be handled separately.

## 5. Algorithm Workflow

1. Receive coefficients \(a,b,c\).
2. Validate that the coefficients are finite real numbers.
3. Check that \(a\ne0\).
4. Calculate the discriminant.
5. Classify the roots.
6. Calculate both roots using the appropriate numerical method.
7. Evaluate the polynomial at each calculated root.
8. Calculate verification residuals.
9. Return structured results.
10. Save the results for reporting and visualization.

## 6. Pseudocode

```text
START

    INPUT a, b, c

    VALIDATE all coefficients

    IF a = 0:
        RAISE invalid quadratic equation error

    CALCULATE D = b² - 4ac

    IF D > 0:
        CLASSIFY as two distinct real roots
        USE numerically stable quadratic formula

    ELSE IF D = 0:
        CLASSIFY as repeated real roots
        CALCULATE repeated root

    ELSE:
        CLASSIFY as complex conjugate roots
        CALCULATE both complex roots

    EVALUATE original polynomial at each root

    CALCULATE verification residuals

    RETURN discriminant, classification,
           roots and residuals

END
```

## 7. Validation Strategy

The algorithm will be tested using:

- Equations with two distinct real roots.
- Equations with repeated roots.
- Equations with complex roots.
- Equations with very large and very small coefficients.
- Invalid inputs.
- Equations with known analytical solutions.

The roots will be verified by substituting them into the original polynomial.

For each root \(x_i\), calculate:

\[
r_i=|ax_i^2+bx_i+c|
\]

A small residual indicates that the calculated root satisfies the original equation within numerical precision.

## 8. Expected Outputs

The completed program should generate:

- Discriminant.
- Root classification.
- First and second roots.
- Verification residuals.
- Numerical validation information.
- Saved numerical results.
- PNG plots.
- Interactive HTML visualization.
- Automatically generated HTML analysis report.
- Execution logs.

## 9. Software Quality Requirements

The implementation must be:

- Mathematically justified.
- Numerically robust.
- Efficient and reusable.
- Well-commented and self-explanatory.
- Automatically tested.
- Reproducible.
- Properly documented.

---

**End of algorithm design document.**
---

## 9. Implementation architecture

The Python implementation is divided into reusable functions:

| Function | Responsibility |
|---|---|
| `validate_coefficients()` | Validate input types, finiteness, and nonzero leading coefficient |
| `_decimal_coefficients()` | Convert floating-point inputs to Decimal representations |
| `_calculate_decimal_discriminant()` | Calculate the discriminant using higher precision |
| `calculate_discriminant()` | Provide the discriminant as a float |
| `evaluate_polynomial()` | Evaluate the polynomial using Horner's method |
| `calculate_residual()` | Calculate absolute residual |
| `calculate_scaled_residual()` | Calculate normalized residual |
| `solve_quadratic()` | Classify the equation and calculate both roots |
| `main()` | Run a demonstration |

## 10. Computational workflow

1. Receive coefficients a, b, and c.
2. Validate that all coefficients are real, finite, and that a is nonzero.
3. Convert the coefficients to Decimal representations.
4. Calculate the discriminant.
5. Classify the roots using the discriminant sign.
6. Calculate real or complex roots using the appropriate formula.
7. Convert calculated roots to floating-point values.
8. Evaluate the polynomial at each root.
9. Calculate absolute and normalized residuals.
10. Return the results in a structured dictionary.

## 11. Validation strategy

The implementation is tested against:

- Two distinct real roots.
- Two equal real roots.
- Two complex-conjugate roots.
- Zero leading coefficient.
- Non-finite coefficients.
- Invalid input types.
- Small root residuals.
- Invariance under coefficient scaling.
- Nearly repeated real roots.

Automated tests are implemented using pytest.

## 12. Reproducibility

The analysis pipeline exports:

- JSON: structured numerical results.
- CSV: tabular numerical results.
- PNG: static polynomial visualization.
- HTML: interactive polynomial visualization.
- Log: execution history and errors.

The output directories are created automatically by the pipeline.
