import numpy as np
import pytest

from src.linear_algebra.linear_systems.qr_solver import (
    qr_solve,
    qr_least_squares,
    qr_solve_multiple,
)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_square_system_against_numpy(seed, n):
    rng = np.random.default_rng(seed)

    A = rng.normal(size=(n, n))
    A += n * np.eye(n)
    expected = rng.normal(size=n)
    b = A @ expected

    result = qr_solve(A, b)
    reference = np.linalg.solve(A, b)

    assert np.allclose(result["solution"], reference, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("shape", [(5, 2), (8, 3), (12, 5), (20, 8)])
def test_overdetermined_system_against_numpy(seed, shape):
    rng = np.random.default_rng(seed)

    A = rng.normal(size=shape)
    expected = rng.normal(size=shape[1])
    b = A @ expected + 0.01 * rng.normal(size=shape[0])

    result = qr_least_squares(A, b)
    reference, *_ = np.linalg.lstsq(A, b, rcond=None)

    assert np.allclose(
        result["solution"], reference, rtol=1e-9, atol=1e-10
    )


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("shape", [(4, 2), (7, 3), (12, 5)])
def test_complex_least_squares_against_numpy(seed, shape):
    rng = np.random.default_rng(seed)

    A = (
        rng.normal(size=shape)
        + 1j * rng.normal(size=shape)
    )
    expected = (
        rng.normal(size=shape[1])
        + 1j * rng.normal(size=shape[1])
    )
    noise = 0.01 * (
        rng.normal(size=shape[0])
        + 1j * rng.normal(size=shape[0])
    )
    b = A @ expected + noise

    result = qr_least_squares(A, b)
    reference, *_ = np.linalg.lstsq(A, b, rcond=None)

    assert np.allclose(
        result["solution"], reference, rtol=1e-9, atol=1e-10
    )


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("shape", [(5, 2), (10, 4), (15, 6)])
def test_multiple_rhs_against_numpy(seed, shape):
    rng = np.random.default_rng(seed)

    m, n = shape
    A = rng.normal(size=(m, n))
    expected = rng.normal(size=(n, 4))
    B = A @ expected + 0.01 * rng.normal(size=(m, 4))

    result = qr_solve_multiple(A, B)

    references = np.column_stack([
        np.linalg.lstsq(A, B[:, j], rcond=None)[0]
        for j in range(B.shape[1])
    ])

    assert np.allclose(
        result["solution"], references, rtol=1e-9, atol=1e-10
    )


@pytest.mark.parametrize("seed", range(5))
def test_least_squares_normal_residual_orthogonality(seed):
    rng = np.random.default_rng(seed)

    A = rng.normal(size=(12, 4))
    b = rng.normal(size=12)

    result = qr_least_squares(A, b)
    residual = A @ result["solution"] - b

    # At a least-squares minimizer, the residual is orthogonal
    # to the column space of A.
    optimality_error = np.linalg.norm(A.T @ residual)

    assert optimality_error < 1e-10


def test_complex_least_squares_uses_conjugate_transpose():
    rng = np.random.default_rng(42)

    A = (
        rng.normal(size=(10, 3))
        + 1j * rng.normal(size=(10, 3))
    )
    b = (
        rng.normal(size=10)
        + 1j * rng.normal(size=10)
    )

    result = qr_least_squares(A, b)
    residual = A @ result["solution"] - b

    # Complex least-squares optimality requires A^H r = 0.
    optimality_error = np.linalg.norm(A.conj().T @ residual)

    assert optimality_error < 1e-10
