import numpy as np
import pytest

from src.linear_algebra.transformations import (
    apply_linear_transformation,
    change_vector_coordinates,
    transform_vector_basis,
)


def test_active_vector_transformation():
    M = np.array([[2.0, 0.0], [0.0, 3.0]])
    v = np.array([1.0, 2.0])

    result = apply_linear_transformation(M, v)

    assert np.allclose(result["transformed_vector"], [2.0, 6.0])
    assert not result["norm_preserved"]


def test_rectangular_active_transformation():
    M = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]])
    v = np.array([1.0, 2.0, 3.0])

    result = apply_linear_transformation(M, v)

    assert np.allclose(result["transformed_vector"], [7.0, 5.0])


def test_coordinate_change_and_inverse():
    P = np.array([[1.0, 1.0], [0.0, 2.0]])
    v_old = np.array([4.0, 6.0])

    result = change_vector_coordinates(v_old, P)
    reverse = transform_vector_basis(result["new_coordinates"], P)

    assert np.allclose(P @ result["new_coordinates"], v_old)
    assert np.allclose(reverse["old_coordinates"], v_old)
    assert result["normalized_reconstruction_error"] < 1e-12


def test_complex_coordinate_change():
    P = np.array([[1.0, 1j], [1j, 2.0]])
    v_old = np.array([1.0 + 1j, 2.0 - 1j])

    result = change_vector_coordinates(v_old, P)

    assert np.allclose(P @ result["new_coordinates"], v_old)


def test_singular_basis_rejected():
    P = np.array([[1.0, 2.0], [2.0, 4.0]])

    with pytest.raises(ValueError):
        change_vector_coordinates([1.0, 2.0], P)


def test_vector_dimension_mismatch_rejected():
    with pytest.raises(ValueError):
        apply_linear_transformation(np.eye(3), [1.0, 2.0])


def test_invalid_vector_rejected():
    with pytest.raises(ValueError):
        apply_linear_transformation(np.eye(2), [[1.0, 2.0]])
