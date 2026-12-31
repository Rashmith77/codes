
"""Benchmark problems for scientific validation of root-finding methods."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class RootFindingBenchmark:
    """Mathematical benchmark with a known reference root."""

    name: str
    description: str
    function: Callable[[float], float]
    derivative: Callable[[float], float]
    reference_root: float
    interval: tuple[float, float]
    initial_guess: float
    secant_guesses: tuple[float, float]


def linear_function(x: float) -> float:
    return x - 3.0


def linear_derivative(x: float) -> float:
    return 1.0


def quadratic_function(x: float) -> float:
    return x**2 - 4.0


def quadratic_derivative(x: float) -> float:
    return 2.0 * x


def cubic_function(x: float) -> float:
    return x**3 - x - 2.0


def cubic_derivative(x: float) -> float:
    return 3.0 * x**2 - 1.0


def exponential_function(x: float) -> float:
    import math
    return math.exp(x) - 3.0


def exponential_derivative(x: float) -> float:
    import math
    return math.exp(x)


def multiple_root_function(x: float) -> float:
    return (x - 2.0) ** 3


def multiple_root_derivative(x: float) -> float:
    return 3.0 * (x - 2.0) ** 2


BENCHMARKS = {
    "linear": RootFindingBenchmark(
        name="Linear equation",
        description="A linear equation with a simple real root.",
        function=linear_function,
        derivative=linear_derivative,
        reference_root=3.0,
        interval=(2.0, 4.0),
        initial_guess=2.5,
        secant_guesses=(2.0, 4.0),
    ),
    "quadratic": RootFindingBenchmark(
        name="Quadratic equation",
        description="A quadratic equation with two real roots.",
        function=quadratic_function,
        derivative=quadratic_derivative,
        reference_root=2.0,
        interval=(1.0, 3.0),
        initial_guess=1.5,
        secant_guesses=(1.0, 3.0),
    ),
    "cubic": RootFindingBenchmark(
        name="Cubic equation",
        description="A nonlinear cubic equation.",
        function=cubic_function,
        derivative=cubic_derivative,
        reference_root=1.5213797068045676,
        interval=(1.0, 2.0),
        initial_guess=1.5,
        secant_guesses=(1.0, 2.0),
    ),
    "exponential": RootFindingBenchmark(
        name="Exponential equation",
        description="An exponential equation with a logarithmic root.",
        function=exponential_function,
        derivative=exponential_derivative,
        reference_root=0.0 + 1.0986122886681098,
        interval=(0.0, 2.0),
        initial_guess=1.0,
        secant_guesses=(0.0, 2.0),
    ),
    "multiple_root": RootFindingBenchmark(
        name="Multiple-root equation",
        description="A cubic equation with a root of multiplicity three.",
        function=multiple_root_function,
        derivative=multiple_root_derivative,
        reference_root=2.0,
        interval=(1.0, 3.0),
        initial_guess=1.5,
        secant_guesses=(1.0, 3.0),
    ),
}


def get_benchmark(name: str) -> RootFindingBenchmark:
    """Retrieve a benchmark by its dictionary key."""

    try:
        return BENCHMARKS[name]
    except KeyError:
        raise ValueError(
            f"Unknown benchmark '{name}'. "
            f"Available benchmarks: {', '.join(BENCHMARKS)}"
        ) from None


def list_benchmarks() -> tuple[str, ...]:
    """Return the available benchmark identifiers."""

    return tuple(BENCHMARKS.keys())

