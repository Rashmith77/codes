"""Cross-validation of independent linear-system solvers."""

import numpy as np
import pytest

from src.linear_algebra.linear_systems.gaussian_elimination import (
    gaussian_elimination,
)
from src.linear_algebra.linear_systems.gauss_jordan import (
    gauss_jordan,
)
from src.linear_algebra.linear_systems.lu_solver import (
    lu_solve,
)


@pytest.mark.parametrize("seed", range(10))
def test_all_solvers_agree_with_numpy(seed):
    """Independent solvers should agree on deterministic test systems."""

    rng = np.random.default_rng(seed)

    # Diagonal dominance makes these systems nonsingular and
    # provides a useful range of reproducible test matrices.
    A = rng.normal(size=(5, 5))
    A += 5.0 * np.eye(5)

    b = rng.normal(size=5)

    reference = np.linalg.solve(A, b)

    gaussian = gaussian_elimination(A, b)["solution"]
    jordan = gauss_jordan(A, b)["solution"]
    lu = lu_solve(A, b)["solution"]

    assert np.allclose(gaussian, reference, rtol=1e-10, atol=1e-12)
    assert np.allclose(jordan, reference, rtol=1e-10, atol=1e-12)
    assert np.allclose(lu, reference, rtol=1e-10, atol=1e-12)


def test_all_solvers_handle_required_row_pivoting():
    """A zero leading diagonal entry should trigger row pivoting."""

    A = np.array([
        [0.0, 2.0],
        [1.0, 3.0],
    ])

    b = np.array([4.0, 7.0])
    reference = np.linalg.solve(A, b)

    results = [
        gaussian_elimination(A, b)["solution"],
        gauss_jordan(A, b)["solution"],
        lu_solve(A, b)["solution"],
    ]

    for solution in results:
        assert np.allclose(solution, reference)


def test_all_solvers_agree_for_complex_system():
    """All three algorithms should support complex-valued systems."""

    A = np.array([
        [2 + 1j, 1 - 1j],
        [1 + 2j, 4 + 0j],
    ])

    b = np.array([3 + 2j, 5 - 1j])
    reference = np.linalg.solve(A, b)

    results = [
        gaussian_elimination(A, b)["solution"],
        gauss_jordan(A, b)["solution"],
        lu_solve(A, b)["solution"],
    ]

    for solution in results:
        assert np.allclose(solution, reference, rtol=1e-10, atol=1e-12)
