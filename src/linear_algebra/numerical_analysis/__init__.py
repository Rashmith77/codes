
"""Public API for numerical matrix and solver analysis."""

from src.linear_algebra.numerical_analysis.condition_number import (
    matrix_condition_number,
)

from src.linear_algebra.numerical_analysis.sensitivity import (
    analyze_solution_sensitivity,
)

from src.linear_algebra.numerical_analysis.stability import (
    analyze_solver_stability,
)

__all__ = [
    "matrix_condition_number",
    "analyze_solution_sensitivity",
    "analyze_solver_stability",
]
