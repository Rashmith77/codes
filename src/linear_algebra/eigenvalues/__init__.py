
"""Public API for eigenvalue and eigenspace analysis."""

from src.linear_algebra.eigenvalues.characteristic_polynomial import (
    characteristic_polynomial,
)

from src.linear_algebra.eigenvalues.eigenvalue_solver import (
    eigenvalue_decomposition,
)

from src.linear_algebra.eigenvalues.eigenspaces import (
    eigenspace_basis,
)

from src.linear_algebra.eigenvalues.multiplicities import (
    analyze_eigenvalue_multiplicities,
)

__all__ = [
    "characteristic_polynomial",
    "eigenvalue_decomposition",
    "eigenspace_basis",
    "analyze_eigenvalue_multiplicities",
]
