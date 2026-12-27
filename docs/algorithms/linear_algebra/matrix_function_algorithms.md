# Matrix Function Algorithms

## 1. Purpose

This document describes the implementation algorithms for:
- Integer matrix powers.
- Matrix exponential.
- Principal matrix logarithm.

The functions operate on square matrices and use NumPy and SciPy numerical routines.

## 2. Shared Validation

Each function calls:

`validate_matrix(matrix, square=True)`.

The input must be a finite numeric square matrix.

The validation layer rejects invalid dimensionality and non-finite matrix entries.

## 3. Integer Matrix Power Algorithm

### 3.1 Function Signature

`matrix_power(matrix, exponent)`

### 3.2 Input Requirements

The exponent must implement the integral-number protocol through `numbers.Integral`.

Boolean values are rejected explicitly, including NumPy Boolean values.

The exponent may be:
- Positive.
- Zero.
- Negative.

### 3.3 Algorithm

1. Validate the matrix as finite and square.
2. Reject Boolean exponents.
3. Verify that the exponent is integral.
4. Convert the exponent to a Python integer.
5. Call `numpy.linalg.matrix_power`.
6. Translate `LinAlgError` into `ValueError`.
7. Check every result entry for finiteness.
8. Raise `FloatingPointError` if the result is non-finite.
9. Return the matrix power.

### 3.4 Pseudocode

```text
FUNCTION MATRIX_POWER(A, exponent):

    A <- VALIDATE_SQUARE_MATRIX(A)

    IF exponent is Boolean:
        RAISE ValueError

    IF exponent is not an Integral:
        RAISE ValueError

    TRY:
        result <- NUMPY_MATRIX_POWER(A, INTEGER(exponent))
    CATCH LinAlgError:
        RAISE ValueError(
            "Negative matrix power requires invertibility"
        )

    IF result contains non-finite values:
        RAISE FloatingPointError

    RETURN result
```

### 3.5 Negative Powers

A negative power requires the inverse of A.

For example,

\[
A^{-2}=(A^{-1})^2.
\]

A singular matrix cannot have a negative integer power. The implementation translates the corresponding NumPy linear-algebra failure into a `ValueError`.

### 3.6 Complexity

The implementation delegates the calculation to NumPy.

Exponentiation by squaring can evaluate integer powers using logarithmically many matrix multiplications in the exponent magnitude. The precise implementation details are delegated to NumPy.

For dense \(n\times n\) matrices, an ordinary matrix multiplication costs approximately \(O(n^3)\).

## 4. Matrix Exponential Algorithm

### 4.1 Function Signature

`matrix_exponential(matrix)`

### 4.2 Input Requirements

The matrix must be finite and square.

There is no additional spectral-domain restriction for the matrix exponential.

### 4.3 Numerical Method

The implementation calls

`scipy.linalg.expm(A)`.

SciPy uses a scaling-and-squaring-based numerical method.

The conceptual scaling relation is

\[
e^A=(e^{A/2^s})^{2^s}.
\]

The numerical routine selects an appropriate approximation and scaling strategy internally.

The repository does not implement the internal approximation polynomial or scaling selection itself.

### 4.4 Algorithm

1. Validate A as finite and square.
2. Call SciPy's matrix exponential.
3. Catch `LinAlgError` or `ValueError`.
4. Convert those failures into `RuntimeError`.
5. Check output finiteness.
6. Raise `FloatingPointError` for non-finite results.
7. Return the matrix exponential.

### 4.5 Pseudocode

```text
FUNCTION MATRIX_EXPONENTIAL(A):

    A <- VALIDATE_SQUARE_MATRIX(A)

    TRY:
        result <- SCIPY_EXPM(A)
    CATCH LinAlgError OR ValueError:
        RAISE RuntimeError

    IF result contains non-finite values:
        RAISE FloatingPointError

    RETURN result
```

### 4.6 Important Numerical Consideration

A mathematically defined exponential may be too large to represent in the chosen floating-point format.

The finite-output check detects such a result. It does not guarantee that every finite result is well-conditioned or accurate to a specified tolerance.

## 5. Principal Matrix Logarithm Algorithm

### 5.1 Function Signature

`matrix_logarithm(matrix)`

### 5.2 Mathematical Domain

The principal matrix logarithm requires a nonsingular matrix whose spectrum avoids the closed negative real axis.

The implementation approximates these domain conditions using numerical eigenvalues and a scale-relative tolerance.

### 5.3 Step 1: Validate Input

Validate A as finite and square.

### 5.4 Step 2: Calculate Eigenvalues

Calculate

\[
\lambda_i=\operatorname{eigvals}(A).
\]

The implementation calls:

`numpy.linalg.eigvals(A)`.

An eigenvalue computation failure is translated into `RuntimeError`.

Non-finite eigenvalues cause `FloatingPointError`.

### 5.5 Step 3: Determine Spectral Scale

Calculate

\[
\rho=\max_i|\lambda_i|.
\]

Define

\[
\tau=
100n\epsilon_{\mathrm{mach}}\rho.
\]

This threshold is relative to the spectral scale and matrix dimension.

### 5.6 Step 4: Reject Numerical Singularity

Reject if

\[
|\lambda_i|\leq\tau
\]

for any eigenvalue.

This avoids passing a numerically singular matrix to the principal logarithm calculation.

### 5.7 Step 5: Reject the Closed Negative Real Axis

Define the condition

\[
\operatorname{Re}(\lambda_i)<-\tau
\]

and

\[
|\operatorname{Im}(\lambda_i)|\leq\tau.
\]

If both conditions hold for any eigenvalue, reject the matrix.

The corresponding exception is `ValueError`.

The tolerance means the test is a floating-point approximation of the mathematical spectral-domain condition.

### 5.8 Step 6: Determine Matrix Scale

Calculate

\[
s=\max_{i,j}|a_{ij}|.
\]

Reject if s is non-finite or zero.

Normalize:

\[
B=A/s.
\]

### 5.9 Step 7: Compute the Normalized Logarithm

Calculate

\[
L_B=\log(B)
\]

using:

`scipy.linalg.logm(normalized_matrix)`.

Selected `LinAlgError` and `ValueError` exceptions are translated into `RuntimeError`.

### 5.10 Step 8: Restore the Scale

Use the positive scalar scaling identity:

\[
\log(A)=\log(B)+\log(s)I.
\]

Therefore,

\[
L_A=L_B+\log(s)I.
\]

### 5.11 Step 9: Validate Output

Check that every element of the resulting matrix is finite.

If any entry is non-finite, raise `FloatingPointError`.

Otherwise return the principal matrix logarithm.

### 5.12 Pseudocode

```text
FUNCTION MATRIX_LOGARITHM(A):

    A <- VALIDATE_SQUARE_MATRIX(A)

    TRY:
        eigenvalues <- NUMPY_EIGVALS(A)
    CATCH LinAlgError:
        RAISE RuntimeError

    IF eigenvalues contain non-finite values:
        RAISE FloatingPointError

    spectral_scale <- MAXIMUM_ABSOLUTE_VALUE(eigenvalues)

    tolerance <-
        MACHINE_EPSILON * SIZE(A) * spectral_scale * 100

    IF ANY(ABS(eigenvalues) <= tolerance):
        RAISE ValueError("Numerically singular matrix")

    negative_real_axis_condition <-
        (REAL(eigenvalues) < -tolerance)
        AND (ABS(IMAG(eigenvalues)) <= tolerance)

    IF ANY(negative_real_axis_condition):
        RAISE ValueError("Principal logarithm domain violation")

    matrix_scale <- MAXIMUM_ABSOLUTE_ENTRY(A)

    IF matrix_scale is non-finite OR matrix_scale == 0:
        RAISE ValueError

    normalized_matrix <- A / matrix_scale

    TRY:
        normalized_logarithm <- SCIPY_LOGM(normalized_matrix)
    CATCH LinAlgError OR ValueError:
        RAISE RuntimeError

    result <-
        normalized_logarithm
        + LOG(matrix_scale) * IDENTITY(SIZE(A))

    IF result contains non-finite values:
        RAISE FloatingPointError

    RETURN result
```

## 6. Exception and Error Contract

| Condition | Matrix power | Exponential | Logarithm |
|---|---|---|---|
| Invalid matrix | Validation error | Validation error | Validation error |
| Non-square input | Validation error | Validation error | Validation error |
| Invalid exponent | ValueError | Not applicable | Not applicable |
| Boolean exponent | ValueError | Not applicable | Not applicable |
| Singular negative power | ValueError | Not applicable | Not applicable |
| Logarithm domain violation | Not applicable | Not applicable | ValueError |
| Selected numerical computation failure | ValueError | RuntimeError | RuntimeError |
| Non-finite result | FloatingPointError | FloatingPointError | FloatingPointError |

## 7. Public API Summary

### Matrix power

`matrix_power(matrix, exponent)`

Returns an ndarray containing the integer matrix power.

### Matrix exponential

`matrix_exponential(matrix)`

Returns an ndarray containing the matrix exponential.

### Matrix logarithm

`matrix_logarithm(matrix)`

Returns an ndarray containing the principal matrix logarithm.

## 8. Verification Strategy

The test suite should check the following mathematical identities and domain conditions.

### Matrix power

1. \(A^0=I\).
2. \(A^1=A\).
3. \(A^2=AA\).
4. \(A^mA^n=A^{m+n}\).
5. \(A^nA^{-n}=I\) for invertible A.
6. Negative powers of singular matrices are rejected.
7. Non-integer and Boolean exponents are rejected.
8. Non-finite results are detected.

### Matrix exponential

1. \(e^0=I\).
2. \(e^{cI}=e^cI\).
3. \(e^Ae^{-A}=I\).
4. \(e^{A+B}=e^Ae^B\) for commuting A and B.
5. Noncommuting examples are not assumed to satisfy the commuting identity.
6. Real and complex matrices are tested.
7. Non-finite results are detected.

### Matrix logarithm

1. \(e^{\log(A)}\approx A\) for supported matrices.
2. Positive scalar matrices are supported.
3. Suitable complex matrices are supported.
4. Singular matrices are rejected.
5. Negative real eigenvalues are rejected.
6. Eigenvalues near the numerical domain boundary are tested.
7. Scale normalization is tested.
8. Non-finite output is detected.

The approximate identity in the logarithm test should use a justified numerical tolerance.

## 9. Numerical Interpretation

The matrix power function supports integer exponents, not arbitrary real or complex exponents.

The exponential is defined for every finite square matrix mathematically, although its numerical result may overflow.

The principal logarithm is branch-dependent and has a restricted spectral domain.

A successful return means the implemented validation and computation completed. It is not a universal proof of small forward error or good conditioning.

## 10. Conclusion

The three matrix functions provide complementary capabilities:

- Integer powers describe repeated discrete transformations.
- The matrix exponential describes continuous linear evolution.
- The principal logarithm provides a branch-dependent inverse of the exponential.

The implementation uses NumPy and SciPy for the core numerical operations and adds explicit domain checks, validation and finite-output safeguards.
