import numpy as np
import pytest

from src.linear_algebra.transformations import (
    transform_quantum_state,
    unitary_operator_transform,
)


def test_quantum_state_norm_is_preserved():
    theta = 0.7
    U = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ])

    psi = np.array([1.0, 1.0j]) / np.sqrt(2.0)

    result = transform_quantum_state(U, psi)

    assert np.isclose(result["original_norm"], 1.0)
    assert np.isclose(result["transformed_norm"], 1.0)
    assert result["norm_error"] < 1e-12


def test_complex_unitary_state_transformation():
    U = np.array([
        [1.0, 1.0j],
        [1.0j, 1.0],
    ]) / np.sqrt(2.0)

    psi = np.array([1.0, 0.0], dtype=complex)

    result = transform_quantum_state(U, psi)

    assert np.allclose(result["transformed_state"], U @ psi)
    assert np.isclose(result["transformed_norm"], 1.0)


def test_unitary_operator_reconstruction():
    theta = 0.4
    U = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ])

    A = np.array([[2.0, 1.0], [1.0, 3.0]])

    result = unitary_operator_transform(A, U)

    assert np.allclose(
        U @ result["transformed_operator"] @ U.conj().T,
        A,
    )


def test_unitary_operator_preserves_eigenvalues():
    U = np.array([
        [1.0, 1.0j],
        [1.0j, 1.0],
    ]) / np.sqrt(2.0)

    A = np.array([[2.0, 0.0], [0.0, 5.0]])

    result = unitary_operator_transform(A, U)

    assert np.allclose(
        np.sort(np.linalg.eigvalsh(A)),
        np.sort(np.linalg.eigvalsh(result["transformed_operator"])),
    )


def test_unitary_operator_preserves_hermiticity():
    U = np.array([
        [1.0, 1.0j],
        [1.0j, 1.0],
    ]) / np.sqrt(2.0)

    A = np.array([[2.0, 1.0j], [-1.0j, 3.0]])

    result = unitary_operator_transform(A, U)
    transformed = result["transformed_operator"]

    assert np.allclose(transformed, transformed.conj().T)


def test_nonunitary_matrix_rejected():
    with pytest.raises(ValueError):
        transform_quantum_state(
            np.array([[2.0, 0.0], [0.0, 1.0]]),
            [1.0, 0.0],
        )


def test_unitary_operator_dimension_mismatch_rejected():
    with pytest.raises(ValueError):
        unitary_operator_transform(np.eye(2), np.eye(3))
