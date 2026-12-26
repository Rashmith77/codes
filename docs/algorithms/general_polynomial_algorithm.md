# General Polynomial Equation Solver: Algorithm and Design

## 1. Introduction

A polynomial equation is an algebraic equation of the form

\[
P(x)=a_nx^n+a_{n-1}x^{n-1}+\cdots+a_1x+a_0=0,
\]

where \(a_0,a_1,\ldots,a_n\) are the polynomial coefficients and \(n\) is the degree of the polynomial.

For higher-degree polynomial equations, finding exact roots can become difficult. In particular, there is no general formula involving radicals that solves every polynomial equation of degree five or higher.

The present project implements a systematic algorithm for identifying **rational roots of polynomials with integer coefficients**.

The algorithm combines:

- Exact rational arithmetic using Python's `Fraction`.
- The Rational Root Theorem.
- Divisor-based candidate generation.
- Exact synthetic division.
- Repeated-root detection.
- Numerical verification using polynomial evaluation.

The algorithm does not claim to find every possible irrational or complex root. Instead, it extracts rational roots exactly and reports the remaining polynomial factor for further analysis.

## 2. Objective of the Algorithm

The primary objective is to construct a reliable and reproducible computational procedure that:

1. Accepts polynomial coefficients in descending order of powers.
2. Validates the input coefficients.
3. Identifies and extracts roots at \(x=0\).
4. Generates possible rational roots using the Rational Root Theorem.
5. Tests candidates using exact arithmetic.
6. Extracts verified roots through synthetic division.
7. Detects repeated rational roots and their multiplicities.
8. Verifies the extracted roots numerically.
9. Returns the remaining polynomial factor.
10. Classifies the completeness of the rational-root extraction.

The final output contains the rational roots, their multiplicities, numerical verification results, and the remaining polynomial.

## 3. Input and Output Representation

### 3.1 Input representation

The polynomial is represented by a list of coefficients in descending order of powers.

For example,

\[
P(x)=x^3-4x^2

## 4. Mathematical Foundation

The algorithm relies on several fundamental results from algebra.

### 4.1 Polynomial Division Algorithm

For two polynomials \(P(x)\) and \(D(x)\), where \(D(x)\neq 0\), there exist unique polynomials \(Q(x)\) and \(R(x)\) such that

\[
P(x)=D(x)Q(x)+R(x),
\]

where either \(R(x)=0\) or

\[
\deg R(x)<\deg D(x).
\]

Here:

- \(P(x)\) is the dividend.
- \(D(x)\) is the divisor.
- \(Q(x)\) is the quotient.
- \(R(x)\) is the remainder.

This theorem provides the mathematical basis for polynomial division and synthetic division.

### 4.2 Remainder Theorem

If a polynomial \(P(x)\) is divided by \(x-r\), the remainder is

\[
R=P(r).
\]

Therefore,

\[
P(x)=(x-r)Q(x)+P(r).
\]

This result allows us to test whether a candidate value is a root without performing complete polynomial division.

### 4.3 Factor Theorem

The Factor Theorem follows directly from the Remainder Theorem.

If

\[
P(r)=0,
\]

then the remainder is zero, and therefore

\[
P(x)=(x-r)Q(x).
\]

Consequently,

\[
\boxed{P(r)=0\iff (x-r)\text{ is a factor of }P(x)}
\]

This is the fundamental condition used when extracting a verified root.

### 4.4 Rational Root Theorem

Consider a polynomial with integer coefficients:

\[
P(x)=a_nx^n+\cdots+a_1x+a_0.
\]

Suppose that it has a rational root

\[
r=\frac{p}{q},
\]

where \(p\) and \(q\) are coprime integers and \(q\neq 0\).

Then:

\[
\boxed{p\mid a_0,\qquad q\mid a_n}
\]

In other words:

- The numerator must divide the constant coefficient.
- The denominator must divide the leading coefficient.

Thus, the possible rational roots belong to the finite candidate set

\[
r=\pm\frac{\text{positive divisor of }a_0}
{\text{positive divisor of }a_n}.
\]

The algorithm generates these candidates and tests them using exact arithmetic.

### 4.5 Synthetic Division

Once a root \(r\) has been verified, the polynomial can be divided by \(x-r\) using synthetic division.

For example, consider

\[
P(x)=x^3-4x^2+5x-2.
\]

Testing \(r=1\):

\[
P(1)=1-4+5-2=0.
\]

Therefore, \(x-1\) is a factor.

Synthetic division gives:

\[
\begin{array}{r|rrrr}
1 & 1 & -4 & 5 & -2\\
  &   & 1 & -3 & 2\\ \hline
  & 1 & -3 & 2 & 0
\end{array}
\]

The quotient is

\[
Q(x)=x^2-3x+2.
\]

Repeating the process:

\[
Q(1)=1-3+2=0.
\]

Dividing again by \(x-1\) gives

\[
x-2.
\]

Hence,

\[
\boxed{P(x)=(x-1)^2(x-2)}
\]

The roots are:

\[
r_1=1,\quad m_1=2
\]

\[
r_2=2,\quad m_2=1.
\]

This example demonstrates how repeated rational roots are extracted through successive polynomial divisions.

### 4.6 Abel–Ruffini Theorem

The Abel–Ruffini theorem states that there is no general formula using a finite combination of arithmetic operations and radicals that solves every polynomial equation of degree five or higher.

This does not mean that every polynomial of degree five or higher is unsolvable.

Some higher-degree equations have exact solutions, including rational roots and roots expressible through radicals.

The theorem motivates the use of systematic computational methods rather than relying on a universal algebraic formula.

### 4.7 Numerical Polynomial Evaluation

After extracting rational roots exactly, the algorithm performs numerical verification.

For a polynomial

\[
P(x)=a_nx^n+\cdots+a_1x+a_0,
\]

direct evaluation can be performed using Horner's method:

\[
P(x)=
(\cdots((a_nx+a_{n-1})x+a_{n-2})x+\cdots)x+a_0.
\]

For example,

\[
P(x)=x^3-4x^2+5x-2
\]

becomes

\[
P(x)=((x-4)x+5)x-2.
\]

Horner's method reduces the number of multiplication operations and avoids explicitly computing each power of \(x\).

For a computed root \(r\), the absolute residual is

\[
\boxed{\epsilon_{\mathrm{abs}}=|P(r)|}.
\]

A small residual indicates that the numerical evaluation is consistent with the root condition.

However, a small residual alone does not guarantee that a root is accurate when the polynomial is poorly conditioned. In this project, exact rational arithmetic establishes the extracted rational roots; numerical residuals provide an additional verification check.

## 5. Computational Workflow

The polynomial solver is organized into independent computational modules. Each module performs a specific mathematical or computational task.

The main solver coordinates these modules to produce the final analysis.

### 5.1 Overview of the workflow

The complete computational procedure follows this sequence:

1. Receive polynomial coefficients.
2. Validate the input.
3. Normalize the polynomial coefficients.
4. Extract zero roots.
5. Generate rational-root candidates.
6. Test each candidate using exact arithmetic.
7. Apply synthetic division to extract verified roots.
8. Repeat the extraction process to identify multiplicities.
9. Perform numerical residual verification.
10. Construct the final analysis result.
11. Export the results and generate visualizations and reports.

### 5.2 Input validation

The first stage checks whether the supplied coefficients are valid.

The input must represent a nonzero polynomial with integer coefficients, and the coefficients must be provided in descending order of powers.

The validation stage prevents invalid input from entering the mathematical procedure.

For example:

```python
coefficients = [1, -4, 5, -2]
```

represents

\[
P(x)=x^3-4x^2+5x-2.
\]

### 5.3 Polynomial normalization

The solver converts the input polynomial into a suitable exact representation.

Rational coefficients are normalized to primitive integer coefficients by clearing denominators and removing any common integer factor.

For example,

\[
P(x)=\frac{1}{2}x^2-\frac{3}{2}x+1
\]

can be multiplied by 2 without changing its roots:

\[
2P(x)=x^2-3x+2.
\]

This allows the Rational Root Theorem to be applied using integer coefficients.

Exact arithmetic is maintained using Python's `Fraction` representation.

### 5.4 Extraction of zero roots

Before generating rational-root candidates, the solver checks whether the constant coefficient is zero.

If

\[
P(x)=a_nx^n+\cdots+a_2x^2,
\]

then

\[
P(x)=x(a_nx^{n-1}+\cdots+a_2x).
\]

Therefore, \(x=0\) is a root.

The solver repeatedly removes factors of \(x\) to identify the multiplicity of the zero root.

This also simplifies subsequent rational-root candidate generation.

### 5.5 Rational-root candidate generation

After removing zero roots, the solver generates possible rational roots using the Rational Root Theorem.

For a polynomial with integer coefficients,

\[
P(x)=a_nx^n+\cdots+a_0,
\]

the candidate roots are

\[
r=\pm\frac{p}{q},
\]

where

\[
p\mid a_0,\qquad q\mid a_n.
\]

The candidate-generation module calculates positive divisors and constructs reduced rational fractions.

Candidates are represented using Python's `Fraction` class to avoid floating-point rounding during exact root testing.

### 5.6 Exact candidate testing

Each candidate \(r\) is substituted into the polynomial using exact rational arithmetic.

If

\[
P(r)=0,
\]

the candidate is accepted as an exact rational root.

If

\[
P(r)\neq 0,
\]

the candidate is rejected.

This step uses the Remainder Theorem and avoids accepting approximate roots as exact rational roots.

### 5.7 Repeated synthetic division

Once a candidate root has been verified, the solver divides the polynomial by

\[
x-r.
\]

The quotient becomes the new polynomial.

The procedure is repeated to determine whether the same root occurs again.

If the factorization contains

\[
(x-r)^m,
\]

then the multiplicity of the root \(r\) is \(m\).

The process continues until the candidate is no longer a root or the polynomial has been reduced to a constant.

### 5.8 Numerical residual verification

After exact rational roots have been extracted, their numerical residuals are calculated.

For every extracted root \(r\),

\[
\epsilon=|P(r)|.
\]

The polynomial evaluator uses Horner's method to evaluate the original polynomial efficiently.

The residuals provide a numerical consistency check on the extracted roots.

### 5.9 Remaining polynomial factor

After all identifiable rational roots have been extracted, the solver returns the remaining polynomial.

The factorization can be expressed as

\[
P(x)=
\prod_{i=1}^{k}(x-r_i)^{m_i}Q(x),
\]

where:

- \(r_i\) are the distinct extracted rational roots.
- \(m_i\) are their multiplicities.
- \(Q(x)\) is the remaining polynomial factor.

If \(Q(x)\) is a nonzero constant, all roots have been extracted through the rational-root procedure.

If \(Q(x)\) has positive degree, the remaining factor may contain irrational or complex roots, or rational roots that were not found by the candidate-extraction procedure.

The solver does not claim to determine all roots of this remaining factor.

### 5.10 Final result construction

The analysis module combines the results into a structured Python dictionary.

The result includes:

- Original normalized coefficients.
- Polynomial degree.
- Distinct rational roots.
- Multiplicity of each root.
- Numerical residuals.
- Remaining polynomial coefficients.
- Remaining degree.
- Completion status.
- Root classification.

This structured representation is then passed to the export, visualization, logging, and reporting modules.

## 6. Python Module Responsibilities

The implementation separates mathematical operations from result presentation.

| Python module | Responsibility |
|---|---|
| `rational_root_candidates.py` | Generates possible rational roots |
| `synthetic_division.py` | Performs numerical synthetic division |
| `rational_polynomial_solver.py` | Extracts rational roots using exact arithmetic |
| `polynomial_evaluator.py` | Evaluates polynomials using Horner's method |
| `polynomial_analysis.py` | Coordinates the mathematical analysis |
| `general_polynomial_plots.py` | Generates PNG and interactive HTML plots |
| `general_data_export.py` | Exports analysis data to JSON and CSV |
| `general_polynomial_report.py` | Generates the consolidated HTML report |
| `pipeline_logger.py` | Records pipeline execution information |
| `run_polynomial_analysis.py` | Executes the complete analysis pipeline |

The numerical synthetic-division module and the exact rational solver serve different purposes. The exact solver uses rational arithmetic for root extraction, while the numerical module provides a separate numerical division implementation.

The orchestrator connects the modules without requiring the user to execute each mathematical operation independently.

## 7. Algorithm Pseudocode

### 7.1 Main polynomial analysis algorithm

**Input:** Polynomial coefficients in descending order of powers.

**Output:** Extracted rational roots, multiplicities, verification results, and remaining polynomial.

```text
ALGORITHM: GENERAL_POLYNOMIAL_ANALYSIS

1.  RECEIVE polynomial coefficients.

2.  VALIDATE the input:
       Check that coefficients are valid integers.
       Check that the polynomial is not identically zero.
       Remove unnecessary leading zero coefficients.

3.  NORMALIZE the polynomial:
       Convert coefficients to exact rational values.
       Clear denominators.
       Convert to primitive integer coefficients.

4.  INITIALIZE:
       rational_roots = empty list
       remaining_polynomial = normalized polynomial

5.  EXTRACT ZERO ROOTS:
       WHILE constant coefficient is zero:
           Record root = 0.
           Divide polynomial by x.
           Increase zero-root multiplicity.

6.  EXTRACT NONZERO RATIONAL ROOTS:

       WHILE degree of remaining polynomial > 0:

           Generate rational-root candidates using
           the Rational Root Theorem.

           SET root_found = FALSE.

           FOR each candidate root r:

               Evaluate P(r) using exact arithmetic.

               IF P(r) = 0:

                   Divide polynomial by (x - r)
                   using exact synthetic division.

                   Record root r and its multiplicity.

                   SET root_found = TRUE.

                   RESTART candidate search
                   for the reduced polynomial.

           IF root_found = FALSE:
               EXIT extraction loop.

7.  VERIFY EXTRACTED ROOTS:
       Evaluate each root in the original polynomial.
       Calculate its absolute numerical residual.

8.  CONSTRUCT FINAL RESULT:
       Store original coefficients.
       Store distinct rational roots.
       Store root multiplicities.
       Store numerical residuals.
       Store remaining polynomial.
       Store remaining degree.
       Determine completion status.
       Generate classification.

9.  RETURN the structured analysis result.
```

### 7.2 Candidate testing algorithm

```text
ALGORITHM: RATIONAL_ROOT_TEST

INPUT:
    Polynomial P(x)
    Candidate rational root r

OUTPUT:
    TRUE if r is an exact root
    FALSE otherwise

1. Evaluate P(r) using exact rational arithmetic.

2. IF P(r) = 0:
       RETURN TRUE.

3. ELSE:
       RETURN FALSE.
```

### 7.3 Synthetic division algorithm

For a polynomial with coefficients

\[
[a_n,a_{n-1},\ldots,a_1,a_0]
\]

and a candidate root \(r\), synthetic division proceeds as follows:

```text
ALGORITHM: SYNTHETIC_DIVISION

INPUT:
    Coefficients a
    Candidate root r

OUTPUT:
    Quotient coefficients q
    Remainder R

1. Initialize the first quotient coefficient:
       q[0] = a[0]

2. FOR i = 1 TO degree:
       q[i] = a[i] + r*q[i-1]

3. Set:
       R = q[degree]

4. RETURN quotient coefficients and remainder.
```

The recurrence relation is

\[
q_0=a_n,
\]

\[
q_i=a_{n-i}+rq_{i-1}.
\]

The final remainder is

\[
R=P(r).
\]

When \(R=0\), the quotient represents the exact polynomial factor after division by \(x-r\).

### 7.4 Multiplicity detection

A root \(r\) has multiplicity \(m\) if

\[
P(x)=(x-r)^mQ(x),
\]

where

\[
Q(r)\neq 0.
\]

The solver determines multiplicity by repeatedly dividing the polynomial by \(x-r\) while the remainder remains exactly zero.

Thus, multiplicity is determined through repeated exact factor extraction rather than approximate numerical comparisons.

## 8. Computational Complexity Analysis

The computational cost depends on the polynomial degree, coefficient magnitudes, number of rational-root candidates, and arithmetic precision.

Let:

- \(n\) denote the polynomial degree.
- \(C\) denote the number of distinct candidates generated.
- \(K\) denote the number of candidate-testing and successful extraction operations performed.

### 8.1 Polynomial evaluation

Horner's method evaluates a degree-\(n\) polynomial using approximately:

- \(n\) multiplications.
- \(n\) additions.

Therefore, its arithmetic-operation complexity is

\[
\boxed{O(n)}.
\]

### 8.2 Synthetic division

Synthetic division processes the coefficients sequentially.

Each coefficient requires one multiplication and one addition.

Therefore,

\[
\boxed{O(n)}
\]

arithmetic operations are required for one synthetic division.

### 8.3 Rational-root candidate generation

The Rational Root Theorem requires finding divisors of the constant and leading coefficients.

Let their absolute values be \(A\) and \(B\).

A straightforward divisor search up to their square roots requires approximately

\[
O(\sqrt{A}+\sqrt{B})
\]

integer trial operations.

This describes a simple divisor-enumeration approach. Actual runtime also depends on the number of generated candidates and the implementation details of divisor generation.

### 8.4 Candidate testing

Testing one candidate using exact Horner evaluation requires \(O(n)\) rational arithmetic operations.

For \(C\) candidates tested against a polynomial of degree \(n\), the arithmetic-operation count is approximately

\[
O(Cn).
\]

### 8.5 Repeated root extraction

Every successful synthetic division reduces the polynomial degree by one.

Consequently, extracting all rational roots requires at most \(n\) successful divisions.

However, candidate generation and testing may be repeated for the reduced polynomial.

The total cost depends on the number of candidates tested at each stage.

### 8.6 Exact arithmetic considerations

The complexity expressions above count arithmetic operations, not the cost of operating on arbitrarily large integers.

Python's `Fraction` performs exact rational arithmetic, but numerator and denominator sizes can grow during intermediate calculations.

Therefore, actual runtime also depends on integer bit lengths and fraction simplification.

### 8.7 Complexity summary

| Operation | Approximate arithmetic-operation complexity |
|---|---:|
| Horner polynomial evaluation | \(O(n)\) |
| One synthetic division | \(O(n)\) |
| One candidate test | \(O(n)\) |
| Testing \(C\) candidates | \(O(Cn)\) |
| Divisor generation | Depends on coefficient magnitudes |
| Complete extraction pipeline | Depends on candidate counts at successive degrees |

**Important limitation:** The complete algorithm should not be described simply as \(O(n)\). Although polynomial evaluation and synthetic division are linear in degree, rational candidate generation and exact arithmetic can dominate the total computational cost.

```text
ALGORITHM: SYNTHETIC_DIVISION

INPUT:
    Coefficients a[0], a[1], ..., a[n]
    Candidate root r

OUTPUT:
    Quotient coefficients q[0], ..., q[n-1]
    Remainder R

1. Initialize:
       q[0] = a[0]

2. FOR i = 1 TO n-1:
       q[i] = a[i] + r*q[i-1]

3. Calculate the remainder:
       R = a[n] + r*q[n-1]

4. RETURN q and R
```

The recurrence relations are

\[
q_0=a_n,
\]

\[
q_i=a_{n-i}+rq_{i-1},
\qquad i=1,\ldots,n-1,
\]

and

\[
R=a_0+rq_{n-1}.
\]

Here, the coefficient array is written in descending order of powers. The remainder is exactly \(P(r)\).

## 9. Limitations of the Algorithm

The current implementation is designed specifically for extracting rational roots. It is not a universal polynomial root solver.

The main limitations are:

1. **Rational roots only:** The extraction procedure identifies rational roots using the Rational Root Theorem. It does not independently calculate all irrational or complex roots.

2. **Candidate-generation cost:** For large integer coefficients, generating and testing rational-root candidates may become computationally expensive.

3. **Exact arithmetic cost:** Python's `Fraction` provides exact arithmetic, but calculations involving very large numerators and denominators can increase execution time.

4. **Remaining polynomial:** If rational-root extraction stops while the remaining polynomial has positive degree, its roots are not necessarily absent. Further numerical or symbolic methods may be required.

5. **Numerical verification:** A small residual is useful for checking a computed root, but it does not independently establish root accuracy or numerical conditioning.

6. **Input restrictions:** The analysis pipeline is designed for integer polynomial coefficients. Arbitrary floating-point input is not treated as exact integer polynomial data.

## 10. Validation and Testing Strategy

A reliable mathematical algorithm must be tested against different classes of input.

The project uses automated tests to check mathematical correctness, numerical consistency, and output generation.

### 10.1 Mathematical test cases

The following cases are important:

| Test case | Example | Expected behaviour |
|---|---|---|
| Distinct rational roots | \(x^2-3x+2\) | Extract roots 1 and 2 |
| Repeated rational root | \(x^3-4x^2+5x-2\) | Extract 1 with multiplicity 2 and 2 with multiplicity 1 |
| Zero root | \(x^3-3x^2+2x\) | Extract zero and nonzero rational roots |
| No rational roots | \(x^2-2\) | Leave the polynomial unresolved |
| Constant polynomial | \(5\) | Recognize degree zero |
| Invalid input | Empty coefficient list | Reject the input |

### 10.2 Exact arithmetic verification

For each extracted rational root \(r\), the exact solver should establish

\[
P(r)=0.
\]

The synthetic-division remainder must also satisfy

\[
R=P(r)=0.
\]

This provides two consistent mathematical checks.

### 10.3 Numerical verification

The original polynomial is evaluated numerically at each extracted root.

The absolute residual is

\[
\epsilon_{\mathrm{abs}}=|P(r)|.
\]

For exact rational roots represented numerically, the residual should be zero or extremely close to zero, subject to floating-point conversion and evaluation.

### 10.4 Integration testing

The complete pipeline is tested to ensure that:

- The analysis result is generated correctly.
- JSON and CSV files are created.
- PNG figures are generated.
- Interactive HTML plots are generated.
- The consolidated HTML report is created.
- Execution information is recorded in the log file.

The integration tests also check that the generated files are nonempty and contain the expected analysis results.

## 11. Worked Example

Consider

\[
P(x)=x^3-4x^2+5x-2.
\]

The coefficient representation is

```python
coefficients = [1, -4, 5, -2]
```

### Step 1: Determine the possible rational roots

The constant coefficient is \(-2\), and the leading coefficient is \(1\).

By the Rational Root Theorem, the candidates are

\[
r\in\{-2,-1,1,2\}.
\]

### Step 2: Test the candidates

Evaluate the polynomial at \(x=1\):

\[
P(1)=1-4+5-2=0.
\]

Therefore, \(x=1\) is an exact rational root.

### Step 3: Perform synthetic division

Dividing by \(x-1\) gives

\[
Q(x)=x^2-3x+2.
\]

### Step 4: Extract the repeated root

Evaluate the quotient at \(x=1\):

\[
Q(1)=1-3+2=0.
\]

Dividing again by \(x-1\) gives

\[
S(x)=x-2.
\]

### Step 5: Extract the final root

Since

\[
S(2)=0,
\]

the remaining factor is

\[
x-2.
\]

### Step 6: Write the complete factorization

\[
\boxed{P(x)=(x-1)^2(x-2)}
\]

The extracted roots are:

| Root | Multiplicity |
|---|---:|
| 1 | 2 |
| 2 | 1 |

The remaining polynomial is the constant polynomial \(1\), so rational-root extraction is complete.

### Step 7: Verify the roots

For \(r=1\),

\[
P(1)=0.
\]

For \(r=2\),

\[
P(2)=8-16+10-2=0.
\]

Both roots satisfy the original polynomial exactly.

## 12. Conclusion

The general polynomial analysis algorithm combines classical algebraic theorems with exact computational arithmetic.

The Rational Root Theorem reduces the search to a finite set of candidates. Exact evaluation identifies valid rational roots, and repeated synthetic division determines their multiplicities.

Horner's method provides efficient numerical evaluation for residual verification.

The resulting implementation is modular, reproducible, and suitable for further extensions involving numerical root finding, complex roots, and symbolic polynomial analysis.