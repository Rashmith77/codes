
"""
Matrix property analysis package.

Provides tools for identifying:
- Orthogonal and unitary matrices.
- Hermitian and skew-Hermitian matrices.
- Normal matrices.
- Positive and negative definiteness.
"""

from src.linear_algebra.matrix_properties.orthogonality import (
    orthogonality_error,
    is_orthogonal,
    is_unitary,
    orthogonal_inverse,
    unitary_inverse,
)

from src.linear_algebra.matrix_properties.special_matrices import (
    hermitian_error,
    skew_hermitian_error,
    normality_error,
    is_hermitian,
    is_skew_hermitian,
    is_normal,
)

from src.linear_algebra.matrix_properties.definiteness import (
    analyze_definiteness,
    is_positive_definite,
    is_positive_semidefinite,
)

__all__ = [
    "orthogonality_error",
    "is_orthogonal",
    "is_unitary",
    "orthogonal_inverse",
    "unitary_inverse",
    "hermitian_error",
    "skew_hermitian_error",
    "normality_error",
    "is_hermitian",
    "is_skew_hermitian",
    "is_normal",
    "analyze_definiteness",
    "is_positive_definite",
    "is_positive_semidefinite",
]
