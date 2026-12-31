"""Comparative analysis of numerical root-finding methods."""

from dataclasses import dataclass
import math

from .bisection import bisection
from .regula_falsi import regula_falsi
from .fixed_point import fixed_point
from .newton_raphson import newton_raphson
from .secant import secant
from .brent import brent
from .ridder import ridder
from .validation import evaluate_function


@dataclass(frozen=True)
class MethodComparison:
    """Standardized performance information for one root solver."""

    method: str
    root: float
    absolute_error: float | None
    absolute_residual: float
    iterations: int
    function_evaluations: int
    derivative_evaluations: int
    converged: bool
    status: str
    result: object


def compare_root_finding_methods(
    f,
    interval=(1.0, 2.0),
    fixed_point_g=None,
    fixed_point_x0=1.5,
    newton_x0=1.5,
    derivative=None,
    secant_x0=1.0,
    secant_x1=2.0,
    reference_root=None,
    abs_tol=1e-12,
    rel_tol=1e-12,
    residual_tol=1e-10,
    max_iterations=1000,
):
    """Run and compare all seven numerical root-finding methods.

    Parameters
    ----------
    f : callable
        Original equation whose root is sought.
    interval : tuple
        Bracketing interval for Bisection and Regula Falsi.
    fixed_point_g : callable
        Iteration function for Fixed-Point Iteration.
    fixed_point_x0 : float
        Initial estimate for Fixed-Point Iteration.
    newton_x0 : float
        Initial estimate for Newton-Raphson.
    derivative : callable, optional
        Analytical derivative for Newton-Raphson.
    secant_x0, secant_x1 : float
        Initial estimates for the Secant method.
    reference_root : float, optional
        Known reference root for absolute-error calculations.
    abs_tol, rel_tol, residual_tol : float
        Numerical tolerances.
    max_iterations : int
        Maximum iterations allowed per method.

    Returns
    -------
    dict
        Mapping of method names to MethodComparison records.

    Notes
    -----
    The original equation f is evaluated independently at each
    computed root to calculate comparable residuals. These
    additional evaluations are not included in solver evaluation
    counts.
    """

    if not callable(f):
        raise TypeError("f must be callable.")

    if not callable(fixed_point_g):
        raise TypeError("fixed_point_g must be callable.")

    if not isinstance(interval, (tuple, list)) or len(interval) != 2:
        raise ValueError("interval must contain exactly two endpoints.")

    if reference_root is not None:
        if isinstance(reference_root, bool) or not isinstance(
            reference_root, (int, float)
        ):
            raise TypeError("reference_root must be a real number.")

        if not math.isfinite(reference_root):
            raise ValueError("reference_root must be finite.")

        reference_root = float(reference_root)

    configurations = [
        (
            "Bisection",
            bisection,
            (f, interval[0], interval[1]),
        ),
        (
            "Regula Falsi",
            regula_falsi,
            (f, interval[0], interval[1]),
        ),
        (
            "Fixed-Point",
            fixed_point,
            (fixed_point_g, fixed_point_x0),
        ),
        (
            "Newton-Raphson",
            newton_raphson,
            (f, newton_x0),
        ),
        (
            "Secant",
            secant,
            (f, secant_x0, secant_x1),
        ),
        (
            "Brent",
            brent,
            (f, interval[0], interval[1]),
        ),
        (
            "Ridder",
            ridder,
            (f, interval[0], interval[1]),
        ),
    ]

    comparison = {}

    for method_name, solver, positional_args in configurations:

        if method_name == "Newton-Raphson":
            result = solver(
                *positional_args,
                df=derivative,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                residual_tol=residual_tol,
                max_iterations=max_iterations,
            )

        elif method_name == "Secant":
            result = solver(
                *positional_args,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                residual_tol=residual_tol,
                max_iterations=max_iterations,
            )

        else:
            result = solver(
                *positional_args,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                max_iterations=max_iterations,
            )

        root = result.root
        residual = abs(evaluate_function(f, root))

        absolute_error = (
            abs(root - reference_root)
            if reference_root is not None
            else None
        )

        comparison[method_name] = MethodComparison(
            method=method_name,
            root=root,
            absolute_error=absolute_error,
            absolute_residual=residual,
            iterations=result.iterations,
            function_evaluations=result.function_evaluations,
            derivative_evaluations=getattr(
                result, "derivative_evaluations", 0
            ),
            converged=result.converged,
            status=result.status,
            result=result,
        )

    return comparison
