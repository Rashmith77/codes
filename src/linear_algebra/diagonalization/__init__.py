
"""Public API for matrix diagonalization."""

from src.linear_algebra.diagonalization.diagonalization import (
    diagonalize_matrix,
)

from src.linear_algebra.diagonalization.simultaneous_diagonalization import (
    simultaneous_diagonalize,
)

__all__ = [
    "diagonalize_matrix",
    "simultaneous_diagonalize",
]
