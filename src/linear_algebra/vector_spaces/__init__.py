
"""Public API for vector spaces and matrix row reduction."""

from src.linear_algebra.vector_spaces.row_reduction import (
    row_echelon_form,
    reduced_row_echelon_form,
)

from src.linear_algebra.vector_spaces.rank_nullity import (
    matrix_rank_rref,
    matrix_rank_svd,
    matrix_nullity,
    rank_nullity_theorem,
)

from src.linear_algebra.vector_spaces.subspaces import (
    column_space_basis,
    row_space_basis,
    null_space_basis,
    fundamental_subspaces,
    left_null_space_basis,
)

__all__ = [
    "row_echelon_form",
    "reduced_row_echelon_form",
    "matrix_rank_rref",
    "matrix_rank_svd",
    "matrix_nullity",
    "rank_nullity_theorem",
    "column_space_basis",
    "row_space_basis",
    "null_space_basis",
    "fundamental_subspaces",
    "left_null_space_basis",
]
