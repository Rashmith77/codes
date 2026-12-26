# General Polynomial Equations — Mathematical Theory

## 1. Introduction

A polynomial is an algebraic expression consisting of a finite sum of powers of a variable multiplied by constant coefficients.

A general polynomial of degree \(n\) is written as

\[
P(x)=a_nx^n+a_{n-1}x^{n-1}+\cdots+a_1x+a_0
\]

where:

- \(x\) is the variable.
- \(a_0,a_1,\ldots,a_n\) are the coefficients.
- \(n\) is a non-negative integer.
- \(a_n\neq 0\).

The highest power with a nonzero coefficient determines the degree of the polynomial.

For example,

\[
P(x)=2x^4-3x^3+5x-7
\]

has degree four.

Its coefficient vector in descending order is

\[
[2,-3,0,5,-7]
\]

The missing \(x^2\) term is represented by a zero coefficient.

---

## 2. Polynomial Equations and Their Roots

A polynomial equation is an equation of the form

\[
P(x)=0
\]

A number \(r\) is called a root or zero of the polynomial if

\[
P(r)=0
\]

For example,

\[
P(x)=x^2-5x+6
\]

can be factorized as

\[
P(x)=(x-2)(x-3)
\]

Therefore, its roots are \(2\) and \(3\).

### 2.1 The Factor Theorem

The Factor Theorem states that

\[
P(r)=0
\]

if and only if

\[
(x-r)
\]

is a factor of \(P(x)\).

There exists a polynomial \(Q(x)\) such that

\[
P(x)=(x-r)Q(x)
\]

This theorem connects finding roots with polynomial factorization and provides the mathematical foundation of synthetic division.

---

## 3. Fundamental Theorem of Algebra

The Fundamental Theorem of Algebra states:

Every non-constant polynomial with complex coefficients has at least one complex root.

Consequently, a polynomial of degree \(n\) has exactly \(n\) complex roots when counted with multiplicity.

For example,

\[
P(x)=x^2+1
\]

has no real roots, but it has two complex roots:

\[
x=i,\qquad x=-i
\]

The theorem guarantees the existence of complex roots but does not directly provide a computational method for finding them.

---

## 4. Rational Root Theorem

The Rational Root Theorem provides a finite set of candidates for rational roots of a polynomial with integer coefficients.

Consider

\[
P(x)=a_nx^n+\cdots+a_1x+a_0
\]

where all coefficients are integers.

Suppose a rational root is expressed in lowest terms as

\[
r=\frac pq
\]

where

\[
\gcd(p,q)=1,\qquad q>0
\]

Then

\[
p\mid a_0,\qquad q\mid a_n
\]

Therefore, every rational root must be among the candidates

\[
r=\pm\frac{\text{factor of }a_0}{\text{factor of }a_n}
\]

### 4.1 Derivation

Since \(p/q\) is a root,

\[
P\left(\frac pq\right)=0
\]

Substituting,

\[
a_n\left(\frac pq\right)^n+
a_{n-1}\left(\frac pq\right)^{n-1}
+\cdots+a_1\frac pq+a_0=0
\]

Multiplying throughout by \(q^n\),

\[
a_np^n+a_{n-1}p^{n-1}q+\cdots+a_1pq^{n-1}+a_0q^n=0
\]

Rearranging shows that \(q\) divides \(a_np^n\). Since \(p\) and \(q\) are coprime,

\[
q\mid a_n
\]

Similarly, rearranging the equation shows that \(p\) divides \(a_0q^n\). Thus,

\[
p\mid a_0
\]

Hence,

\[
\boxed{p\mid a_0,\qquad q\mid a_n}
\]

This proves the Rational Root Theorem.

### 4.2 Example

Consider

\[
P(x)=x^3-4x^2+5x-2
\]

The leading coefficient is \(a_n=1\), and the constant coefficient is \(a_0=-2\).

The possible rational roots are

\[
\boxed{r\in\{-2,-1,1,2\}}
\]

These are candidates, not guaranteed roots. Each must be tested.

### 4.3 Special Case: Zero Constant Coefficient

If \(a_0=0\), then

\[
P(0)=0
\]

and zero is a root.

The polynomial can be written as

\[
P(x)=xQ(x)
\]

The factor \(x\) can be extracted first, and the remaining polynomial can be analyzed for additional roots.

---

## 5. Synthetic Division

Synthetic division is an efficient procedure for dividing a polynomial by a linear factor of the form

\[
(x-r)
\]

Consider

\[
P(x)=a_nx^n+a_{n-1}x^{n-1}+\cdots+a_0
\]

The procedure is:

1. Write the polynomial coefficients in descending order.
2. Place the candidate root \(r\) outside the coefficient row.
3. Bring down the leading coefficient.
4. Multiply the value brought down by \(r\).
5. Add the result to the next coefficient.
6. Repeat until the final coefficient is reached.

The final value is the remainder. If the remainder is zero, \(r\) is an exact root.

### 5.1 Mathematical Basis

Synthetic division implements the polynomial division algorithm:

\[
P(x)=(x-r)Q(x)+R
\]

where \(R\) is a constant.

By the Remainder Theorem,

\[
R=P(r)
\]

Therefore,

\[
P(r)=0\iff R=0
\]

### 5.2 Example

Consider

\[
P(x)=x^3-4x^2+5x-2
\]

Test the candidate \(r=1\).

The coefficient sequence is

\[
[1,-4,5,-2]
\]

Synthetic division gives:

```text
 1 |  1  -4   5  -2
   |     1  -3   2
   ----------------
      1  -3   2   0
```

The remainder is zero.

The quotient is

\[
Q(x)=x^2-3x+2
\]

Thus,

\[
P(x)=(x-1)(x^2-3x+2)
\]

Factoring again,

\[
P(x)=(x-1)^2(x-2)
\]

Therefore,

\[
\boxed{P(x)=(x-1)^2(x-2)}
\]

---

## 6. Root Multiplicity

A root can occur more than once in a polynomial factorization.

If

\[
P(x)=(x-r)^mQ(x)
\]

where

\[
Q(r)\neq0
\]

then \(r\) is a root of multiplicity \(m\).

For example,

\[
P(x)=(x-1)^2(x-2)
\]

has:

- Root \(x=1\), multiplicity 2.
- Root \(x=2\), multiplicity 1.

The degree is the sum of the multiplicities of all roots over the complex numbers.

For a degree-three polynomial, the total number of roots counted with multiplicity is three.

### 6.1 Repeated Synthetic Division

If the remainder is zero, divide by the corresponding linear factor again.

Continue until the remainder is nonzero or the polynomial has been reduced to a constant.

This allows repeated roots to be detected and their multiplicities to be recorded.

---

## 7. Abel–Ruffini Theorem

The Abel–Ruffini theorem states that there is no general formula using only a finite number of arithmetic operations and radicals that solves every polynomial equation of degree five or higher.

This does not mean that every polynomial of degree five or higher is impossible to solve exactly.

Some higher-degree polynomials can still be factorized or solved using radicals.

The theorem means that a universal radical formula for all such polynomials does not exist.

This motivates the use of:

- Exact factorization methods where possible.
- Numerical root-finding algorithms.
- Algebraic and symbolic methods.
- Eigenvalue-based approaches.

---

## 8. Exact Arithmetic and Floating-Point Arithmetic

Exact rational arithmetic represents a rational number as

\[
r=\frac pq
\]

where \(p\) and \(q\) are integers and \(q\neq0\).

For example,

\[
\frac12+\frac13=\frac56
\]

This result is exact.

Floating-point arithmetic represents numbers using finite-precision binary approximations.

Some decimal fractions cannot be represented exactly in binary floating-point arithmetic.

The project therefore uses exact rational arithmetic for rational-root extraction and floating-point arithmetic for numerical verification and visualization.

These two roles should not be confused.

---

## 9. Numerical Root Verification

A candidate root can be checked by evaluating the polynomial:

\[
P(r)
\]

For an exact root,

\[
P(r)=0
\]

In numerical calculations, a residual is used:

\[
\boxed{\text{Residual}=|P(r)|}
\]

A small residual indicates that the candidate approximately satisfies the polynomial equation.

However, a small residual alone does not guarantee that a computed root is accurate in every problem.

The scale of the coefficients, the size of the root, and numerical conditioning can influence the interpretation.

Our project reports absolute residuals as a verification measure for the extracted rational roots.

---

## 10. Scope of the Current Implementation

The current general polynomial pipeline focuses on:

1. Polynomial coefficient validation.
2. Integer-coefficient polynomial analysis.
3. Rational Root Theorem candidate generation.
4. Exact rational-root extraction.
5. Synthetic division.
6. Repeated-root detection and multiplicity.
7. Numerical residual verification.
8. PNG and interactive HTML visualization.
9. JSON and CSV data export.
10. Consolidated HTML report generation.

### Limitations

The current implementation does not claim to find every irrational or complex root.

If rational-root extraction leaves a non-constant polynomial, additional numerical or symbolic methods may be needed.

The Rational Root Theorem generates candidates; it does not guarantee that every candidate is a root.

The current pipeline should therefore be understood as an exact rational-root extraction and analysis system, not a universal polynomial solver.

---

## 11. References for Further Study

- Fundamental Theorem of Algebra.
- Rational Root Theorem.
- Polynomial Division Algorithm.
- Remainder Theorem and Factor Theorem.
- Synthetic Division.
- Abel–Ruffini Theorem.
- Numerical analysis of polynomial evaluation and root finding.
