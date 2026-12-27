
"""Public API for basic matrix operations."""

from src.linear_algebra.basic_operations.matrix_arithmetic import (
    matrix_add,
    matrix_subtract,
    matrix_multiply,
    scalar_multiply,
    matrix_transpose,
    matrix_conjugate_transpose,
    matrix_trace,
    matrix_determinant,
    matrix_slogdet,
    matrix_inverse,
    matrix_norm,
    identity_matrix,
    zero_matrix,
)

from src.linear_algebra.basic_operations.matrix_validation import (
    validate_matrix,
)

__all__ = [
    "matrix_add",
    "matrix_subtract",
    "matrix_multiply",
    "scalar_multiply",
    "matrix_transpose",
    "matrix_conjugate_transpose",
    "matrix_trace",
    "matrix_determinant",
    "matrix_slogdet",
    "matrix_inverse",
    "matrix_norm",
    "identity_matrix",
    "zero_matrix",
    "validate_matrix",
]
