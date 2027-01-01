"""Numerical stress cases for root-finding reliability experiments."""

from dataclasses import dataclass
import math
from typing import Callable


@dataclass(frozen=True)
class RobustnessBenchmark:
    benchmark_id: str
    name: str
    description: str
    function: Callable[[float], float]
    derivative: Callable[[float], float]
    reference_root: float
    interval: tuple[float, float]
    initial_guess: float
    secant_guesses: tuple[float, float]
    fixed_point_mapping: Callable[[float], float]
    stress_category: str
    expected_challenge: str


def f01(x):
    return (x - 1.0) ** 3


def df01(x):
    return 3.0 * (x - 1.0) ** 2


def f02(x):
    return 1e-8 * (x - 1.0)


def df02(x):
    return 1e-8


def f03(x):
    return math.exp(50.0 * (x - 1.0)) - 1.0


def df03(x):
    return 50.0 * math.exp(50.0 * (x - 1.0))


def f04(x):
    return (x - 1.0) ** 2 - 1e-8


def df04(x):
    return 2.0 * (x - 1.0)


def f05(x):
    return (x - 1.0) * (x - 1.001)


def df05(x):
    return 2.0 * x - 2.001


def f06(x):
    return 1e150 * (x - 1.0)


def df06(x):
    return 1e150


def f07(x):
    return 1e-150 * (x - 1.0)


def df07(x):
    return 1e-150


def f08(x):
    return math.sin(10.0 * x)


def df08(x):
    return 10.0 * math.cos(10.0 * x)


def cube_root(value):
    return math.copysign(abs(value) ** (1.0 / 3.0), value)


ROBUSTNESS_BENCHMARKS = {
    "R01_multiple_root": RobustnessBenchmark(
        "R01_multiple_root", "Triple root",
        "A root of multiplicity three with a vanishing derivative.",
        f01, df01, 1.0, (0.6, 1.5), 1.4, (0.6, 1.5),
        lambda x: x - 0.5 * cube_root(f01(x)),
        "multiple_root_and_slow_convergence",
        "Newton and secant may converge slowly near the multiple root.",
    ),
    "R02_shallow_slope": RobustnessBenchmark(
        "R02_shallow_slope", "Shallow-slope root",
        "A simple root with a very small constant derivative.",
        f02, df02, 1.0, (0.2, 1.7), 1.4, (0.2, 1.7),
        lambda x: x - 5e7 * f02(x),
        "flat_function_and_residual_scaling",
        "A small residual may coexist with substantial root error.",
    ),
    "R03_rapid_exponential": RobustnessBenchmark(
        "R03_rapid_exponential", "Rapid exponential growth",
        "An exponential function with a steep slope near its root.",
        f03, df03, 1.0, (0.9, 1.02), 0.99, (0.9, 1.02),
        lambda x: x - 0.01 * f03(x),
        "rapid_function_growth",
        "Large derivative variation can affect iteration stability.",
    ),
    "R04_nearly_multiple_root": RobustnessBenchmark(
        "R04_nearly_multiple_root", "Nearly multiple root pair",
        "Two nearby simple roots with small derivative magnitude.",
        f04, df04, 0.9999, (0.99975, 1.0), 0.9998, (0.99975, 1.0),
        lambda x: x + 2500.0 * f04(x),
        "ill_conditioning_and_root_proximity",
        "Nearby roots make root selection sensitive to the setup.",
    ),
    "R05_close_roots": RobustnessBenchmark(
        "R05_close_roots", "Closely spaced roots",
        "A polynomial with two roots separated by 0.001.",
        f05, df05, 1.0, (0.9994, 1.0004), 0.9998,
        (0.9995, 1.0005),
        lambda x: x + 500.0 * f05(x),
        "closely_spaced_roots",
        "The solver must resolve the selected root in a close root pair.",
    ),
    "R06_large_scale": RobustnessBenchmark(
        "R06_large_scale", "Large-scale function",
        "A linear function with values and derivative of order 1e150.",
        f06, df06, 1.0, (0.2, 1.7), 1.4, (0.2, 1.7),
        lambda x: x - 5e-151 * f06(x),
        "large_magnitude_scaling",
        "Intermediate calculations must remain finite at large scale.",
    ),
    "R07_small_scale": RobustnessBenchmark(
        "R07_small_scale", "Small-scale function",
        "A linear function with values and derivative of order 1e-150.",
        f07, df07, 1.0, (0.2, 1.7), 1.4, (0.2, 1.7),
        lambda x: x - 5e149 * f07(x),
        "small_magnitude_and_false_residual_convergence",
        "A tiny residual may not imply an accurate root estimate.",
    ),
    "R08_oscillatory": RobustnessBenchmark(
        "R08_oscillatory", "Oscillatory function",
        "A sine function with infinitely many roots and a local bracket.",
        f08, df08, math.pi / 10.0, (0.2, 0.4), 0.3, (0.2, 0.4),
        lambda x: x + 0.05 * f08(x),
        "oscillation_and_root_selection",
        "The local interval must identify the intended root.",
    ),
}


def get_robustness_benchmark(benchmark_id):
    """Return one robustness case by identifier."""
    try:
        return ROBUSTNESS_BENCHMARKS[benchmark_id]
    except KeyError:
        available = ", ".join(ROBUSTNESS_BENCHMARKS)
        raise ValueError(
            f"Unknown robustness benchmark '{benchmark_id}'. "
            f"Available: {available}"
        ) from None


def list_robustness_benchmarks():
    """Return robustness identifiers in catalogue order."""
    return tuple(ROBUSTNESS_BENCHMARKS)
