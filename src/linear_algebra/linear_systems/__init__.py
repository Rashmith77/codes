
"""Public API for numerical linear-system solvers."""

from src.linear_algebra.linear_systems.gaussian_elimination import (
    gaussian_elimination,
)

from src.linear_algebra.linear_systems.gauss_jordan import (
    gauss_jordan,
)

from src.linear_algebra.linear_systems.lu_solver import (
    lu_decomposition,
    lu_solve,
    lu_solve_from_factors,
)

from src.linear_algebra.linear_systems.qr_solver import (
    qr_solve,
    qr_least_squares,
    qr_solve_multiple,
    qr_solve_from_factors,
)

from src.linear_algebra.linear_systems.system_analysis import (
    classify_linear_system,
)

from src.linear_algebra.linear_systems.residual_analysis import (
    analyze_linear_system_residual,
)

from src.linear_algebra.linear_systems.stable_norms import (
    stable_vector_norm,
    stable_matrix_spectral_norm,
)

__all__ = [
    "qr_solve_from_factors",
    "qr_solve_multiple",
    "qr_least_squares",
    "qr_solve",
    "cholesky_solve_from_factor",
    "cholesky_solve_multiple",
    "cholesky_solve",
    "gaussian_elimination",
    "gauss_jordan",
    "lu_decomposition",
    "lu_solve",
    "lu_solve_from_factors",
    "classify_linear_system",
    "analyze_linear_system_residual",
    "stable_vector_norm",
    "stable_matrix_spectral_norm",
]
from src.linear_algebra.linear_systems.cholesky_solver import (
    cholesky_solve,
    cholesky_solve_multiple,
    cholesky_solve_from_factor,
)
