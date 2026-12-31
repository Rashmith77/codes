"""Numerical root-finding algorithms."""

from .brent import BrentIteration, BrentResult, brent
from .ridder import RidderIteration, RidderResult, ridder
from .bisection import BisectionIteration, BisectionResult, bisection
from .fixed_point import (
    FixedPointIteration,
    FixedPointResult,
    fixed_point,
)
from .newton_raphson import (
    NewtonRaphsonIteration,
    NewtonRaphsonResult,
    newton_raphson,
)
from .regula_falsi import (
    RegulaFalsiIteration,
    RegulaFalsiResult,
    regula_falsi,
)
from .secant import SecantIteration, SecantResult, secant

__all__ = [
    "BrentIteration",
    "BrentResult",
    "brent",
    "RidderIteration",
    "RidderResult",
    "ridder",
    "BisectionIteration",
    "BisectionResult",
    "bisection",
    "RegulaFalsiIteration",
    "RegulaFalsiResult",
    "regula_falsi",
    "FixedPointIteration",
    "FixedPointResult",
    "fixed_point",
    "NewtonRaphsonIteration",
    "NewtonRaphsonResult",
    "newton_raphson",
    "SecantIteration",
    "SecantResult",
    "secant",
]
