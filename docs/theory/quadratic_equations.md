# Theory: Quadratic Equations

## 1. Definition

A quadratic equation has the form

\[
ax^2+bx+c=0,\qquad a\ne 0.
\]

Here, \(a\), \(b\), and \(c\) are real coefficients.

The solver accepts finite real-valued inputs and represents them internally as Python floating-point numbers.

## 2. Discriminant

The discriminant is

\[
D=b^2-4ac.
\]

It determines the nature of the roots.

| Condition | Nature of roots |
|---|---|
| \(D>0\) | Two distinct real roots |
| \(D=0\) | Two equal real roots |
| \(D<0\) | Two complex-conjugate roots |

Floating-point evaluation of the discriminant can suffer from overflow, underflow, and cancellation.

To make the classification more reliable, the implementation converts the binary floating-point coefficients into exact rational representations using Python's `Fraction` arithmetic.

Thus, the exact discriminant used for classification is

\[
D_{\mathrm{exact}}=B^2-4AC,
\]

where \(A\), \(B\), and \(C\) are the exact rational representations of the supplied floating-point coefficients.

The exact discriminant is retained as a numerator and denominator.

## 3. Quadratic formula

The roots are

\[
x_{1,2}=\frac{-b\pm\sqrt{D}}{2a}.
\]

For positive discriminant, this formula can suffer from cancellation when subtracting nearly equal floating-point numbers.

## 4. Numerically stable formulation

To reduce cancellation, define

\[
q=-\frac{1}{2}\left(b+\operatorname{sign}_+(b)\sqrt{D}\right).
\]

Here, the implementation defines \(\operatorname{sign}_+(b)=+1\) when \(b\geq0\), and \(\operatorname{sign}_+(b)=-1\) when \(b<0\). This convention also defines the calculation when the linear coefficient is zero.

Then calculate

\[
x_1=\frac{q}{a},
\qquad
x_2=\frac{c}{q}.
\]

This formulation avoids directly evaluating the potentially inaccurate subtraction in one of the roots.

The implementation converts the exact rational discriminant into `Decimal` and performs intermediate root calculations using Python's `Decimal` arithmetic with a local precision of 100 decimal digits.

The final roots are converted to floating-point values. A root that cannot be represented as a finite floating-point value is rejected.

## 5. Complex roots

For negative discriminant,

\[
x_{1,2}=
-\frac{b}{2a}
\pm i\frac{\sqrt{-D}}{2|a|}.
\]

The solver returns the two complex-conjugate roots using the corresponding real and imaginary components.

## 6. Numerical precision

Computers represent most real numbers using finite-precision floating-point arithmetic.

This can introduce rounding errors during multiplication, subtraction, division, and square-root evaluation.

The implementation uses several complementary numerical techniques:

- `Fraction` arithmetic for exact rational representations of the supplied binary floating-point coefficients.
- Exact rational discriminant calculation for root classification.
- `Decimal` arithmetic with precision 100 for intermediate root calculations.
- A numerically stable \(q\)-formulation for two distinct real roots.
- Finite floating-point conversion checks for the returned roots.

The exact rational representation describes the supplied floating-point values. It does not recover an ideal decimal value that may have existed before floating-point conversion.

The public floating-point discriminant may overflow or underflow. The exact discriminant representation is retained separately.

## 7. Residual verification

A calculated root can be checked by substituting it into the original polynomial:

\[
P(x)=ax^2+bx+c.
\]

The absolute residual is

\[
R=|P(x)|.
\]

A small residual indicates that the calculated root approximately satisfies the equation.

The normalized residual is

\[
R_s=
\frac{|ax^2+bx+c|}
{|a||x|^2+|b||x|+|c|}.
\]

This provides a scale-aware measure of the residual.

To reduce additional floating-point errors during residual evaluation, the implementation converts the coefficients and returned root components into exact rational representations and evaluates the polynomial using `Fraction` arithmetic.

The resulting squared residual is converted to `Decimal` for square-root evaluation.

Absolute residuals depend on coefficient scale. Normalized residuals provide a more useful comparison across equations with different coefficient magnitudes.

## 8. Scope

This solver is designed for real-valued input coefficients represented as Python floating-point numbers.

Its numerical accuracy is assessed through automated tests, coefficient-scaling tests, nearly repeated-root tests, and residual checks.

Passing these tests does not guarantee perfect accuracy for every possible input. In particular, finite-precision root representation and ill-conditioning can affect the accuracy of individual roots.
