# Theory: Quadratic Equations

## 1. Definition

A quadratic equation has the form

\[
ax^2+bx+c=0,\qquad a\ne 0.
\]

Here, \(a\), \(b\), and \(c\) are real coefficients.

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

## 3. Quadratic formula

The roots are

\[
x_{1,2}=\frac{-b\pm\sqrt{D}}{2a}.
\]

For positive discriminant, this formula can suffer from cancellation when subtracting nearly equal floating-point numbers.

## 4. Numerically stable formulation

To reduce cancellation, define

\[
q=-\frac{1}{2}\left(b+\operatorname{sign}(b)\sqrt{D}\right).
\]

Then calculate

\[
x_1=\frac{q}{a},
\qquad
x_2=\frac{c}{q}.
\]

This formulation avoids directly evaluating the potentially inaccurate subtraction in one of the roots.

## 5. Complex roots

For negative discriminant,

\[
x_{1,2}=
-\frac{b}{2a}
\pm i\frac{\sqrt{-D}}{2|a|}.
\]

## 6. Numerical precision

Computers represent most real numbers using finite-precision floating-point arithmetic.

This can introduce rounding errors during multiplication, subtraction, division, and square-root evaluation.

The implementation therefore uses Python's Decimal arithmetic for intermediate discriminant and root calculations, then converts the roots to floating-point values for the rest of the project.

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

A normalized residual is

\[
R_s=
\frac{|ax^2+bx+c|}
{|a||x|^2+|b||x|+|c|}.
\]

This provides a scale-aware measure of the residual.

## 8. Scope

This solver is designed for real-valued input coefficients represented as Python floating-point numbers.

Its numerical accuracy is assessed through automated tests, coefficient-scaling tests, nearly repeated-root tests, and residual checks. Passing these tests does not guarantee perfect accuracy for every possible input.
