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
q=-\frac12\left(b+\operatorname{sign}_+(b)\sqrt D\right)
\]

The roots are then:

\[
x_1=\frac qa,\qquad x_2=\frac cq
\]

Here, sign_+(b) is defined as +1 when b >= 0 and -1 when b < 0. Repeated and complex roots are handled separately.

## 5. Algorithm Workflow

1. Receive coefficients \(a,b,c\).
2. Validate coefficient types and finite values.
3. Reject a zero leading coefficient.
4. Convert the supplied floating-point coefficients into exact rational representations.
5. Calculate the exact rational discriminant.
6. Use its exact sign to classify the roots.
7. Convert the discriminant to Decimal with precision 100.
8. Calculate roots using the stable \(q\)-formulation, repeated-root formula, or complex-root formula.
9. Convert the roots to finite floating-point values.
10. Calculate squared polynomial residuals using exact rational arithmetic.
11. Calculate absolute and normalized residuals.
12. Return the structured results.

## 6. Pseudocode

```text
START

    INPUT a, b, c
    VALIDATE coefficient types and finite values

    IF a = 0:
        RAISE validation error

    CONVERT coefficients to exact rational values A, B, C
    CALCULATE exact_D = B² - 4AC

    SET Decimal precision to 100
    CONVERT exact_D and coefficients to Decimal
    SET D to the Decimal representation of exact_D
    DEFINE sign_+(B) as +1 if B >= 0, otherwise -1

    IF exact_D > 0:
        CLASSIFY as distinct real roots
        CALCULATE q = -(B + sign_+(B)*sqrt(D))/2
        CALCULATE roots q/A and C/q

    ELSE IF exact_D = 0:
        CLASSIFY as repeated real roots
        CALCULATE root = -B/(2A)

    ELSE:
        CLASSIFY as complex-conjugate roots
        CALCULATE real component = -B/(2A)
        CALCULATE imaginary magnitude = sqrt(-D)/(2*abs(A))

    CONVERT roots to finite floating-point values

    FOR each root:
        CALCULATE exact squared residual
        CALCULATE absolute residual
        CALCULATE normalized residual

    RETURN structured results

END
```

## 7. Expected Outputs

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

## 8. Software Quality Requirements

The implementation must be:

- Mathematically justified.
- Numerically robust.
- Efficient and reusable.
- Well-commented and self-explanatory.
- Automatically tested.
- Reproducible.
- Properly documented.

---

## 9. Implementation Architecture

The Python implementation is divided into reusable functions:

| Function | Responsibility |
|---|---|
| `validate_coefficients()` | Validate coefficient types, finiteness, and nonzero leading coefficient |
| `_decimal_coefficients()` | Convert floating-point coefficients to Decimal representations |
| `_exact_discriminant()` | Calculate the exact rational discriminant of the supplied floating-point coefficients |
| `_calculate_decimal_discriminant()` | Convert the exact discriminant into higher-precision Decimal arithmetic |
| `_serialize_exact_fraction()` | Serialize an exact rational value as numerator and denominator |
| `calculate_discriminant()` | Provide the discriminant as a floating-point value |
| `evaluate_polynomial()` | Evaluate the polynomial using Horner's method |
| `_exact_polynomial_residual_squared()` | Calculate the exact rational squared residual for a returned root |
| `_fraction_to_decimal()` | Convert a rational value to Decimal |
| `calculate_residual()` | Calculate the absolute residual |
| `calculate_scaled_residual()` | Calculate the normalized residual |
| `_finite_root()` | Convert a calculated root to a finite floating-point value |
| `solve_quadratic()` | Classify the equation, calculate roots, and calculate residuals |
| `main()` | Run a demonstration |

## 10. Computational Workflow

1. Receive coefficients a, b, and c.
2. Validate coefficient types, finiteness, and the nonzero leading coefficient.
3. Convert the validated floating-point coefficients to exact rational representations.
4. Calculate the exact rational discriminant and preserve its sign.
5. Convert the exact discriminant and coefficients to Decimal for root calculations.
6. Use Decimal precision 100 to calculate the roots using the appropriate formula.
7. Convert the calculated roots to finite floating-point values.
8. Calculate exact rational squared residuals for the returned roots.
9. Calculate absolute and scaled residuals.
10. Return the structured results dictionary.

## 11. Validation Strategy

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

---

**End of algorithm design document.**
