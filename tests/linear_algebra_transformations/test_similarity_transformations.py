import numpy as np
import pytest

from src.linear_algebra.transformations import similarity_transform


def test_similarity_transformation_reconstruction():
    A = np.array([[2.0, 1.0], [0.0, 3.0]])
    P = np.array([[1.0, 1.0], [0.0, 2.0]])

    result = similarity_transform(A, P)

    assert np.allclose(
        P @ result["transformed_matrix"] @ np.linalg.inv(P),
        A,
    )
    assert result["normalized_reconstruction_error"] < 1e-12


def test_similarity_preserves_trace_and_determinant():
    A = np.array([[2.0, 1.0], [3.0, 4.0]])
    P = np.array([[1.0, 2.0], [0.0, 1.0]])

    result = similarity_transform(A, P)

    assert np.isclose(result["trace_original"], result["trace_transformed"])
    assert np.isclose(
        result["determinant_original"],
        result["determinant_transformed"],
    )


def test_similarity_preserves_eigenvalues():
    A = np.array([[2.0, 1.0], [0.0, 3.0]])
    P = np.array([[1.0, 2.0], [1.0, 1.0]])

    result = similarity_transform(A, P)

    original = np.linalg.eigvals(A)
    transformed = np.linalg.eigvals(result["transformed_matrix"])

    assert np.allclose(np.sort(original), np.sort(transformed))


def test_complex_similarity_transformation():
    A = np.array([[1.0, 1j], [0.0, 2.0]])
    P = np.array([[1.0, 1j], [1j, 2.0]])

    result = similarity_transform(A, P)

    assert np.allclose(
        P @ result["transformed_matrix"],
        A @ P,
    )


def test_similarity_rejects_dimension_mismatch():
    with pytest.raises(ValueError):
        similarity_transform(np.eye(2), np.eye(3))


def test_similarity_rejects_singular_basis():
    P = np.array([[1.0, 2.0], [2.0, 4.0]])

    with pytest.raises(ValueError):
        similarity_transform(np.eye(2), P)
