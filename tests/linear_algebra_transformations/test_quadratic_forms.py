import numpy as np
import pytest

from src.linear_algebra.transformations import similarity_transform
from src.linear_algebra.transformations.quadratic_forms import (
    transform_quadratic_form,
)


def test_quadratic_form_value_is_basis_invariant():
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    P = np.array([[1.0, 1.0], [0.0, 2.0]])
    x_new = np.array([2.0, -1.0])

    x_old = P @ x_new
    result = transform_quadratic_form(A, P)

    old_value = x_old.T @ A @ x_old
    new_value = x_new.T @ result["transformed_form_matrix"] @ x_new

    assert np.isclose(old_value, new_value)


def test_complex_hermitian_form():
    A = np.array([[2.0, 1.0j], [-1.0j, 3.0]])
    P = np.array([[1.0, 1.0j], [0.0, 2.0]], dtype=complex)
    x_new = np.array([1.0 + 1.0j, 2.0 - 1.0j])

    result = transform_quadratic_form(A, P)
    x_old = P @ x_new

    old_value = np.vdot(x_old, A @ x_old)
    new_value = np.vdot(
        x_new,
        result["transformed_form_matrix"] @ x_new,
    )

    assert np.allclose(old_value, new_value)
    assert np.allclose(
        result["transformed_form_matrix"],
        result["transformed_form_matrix"].conj().T,
    )


def test_congruence_is_not_similarity():
    A = np.diag([2.0, 3.0])
    P = np.diag([2.0, 1.0])

    congruence = transform_quadratic_form(A, P)
    similarity = similarity_transform(A, P)

    assert np.allclose(
        congruence["transformed_form_matrix"],
        np.diag([8.0, 3.0]),
    )
    assert np.allclose(
        similarity["transformed_matrix"],
        A,
    )


def test_quadratic_form_rejects_dimension_mismatch():
    with pytest.raises(ValueError):
        transform_quadratic_form(np.eye(2), np.eye(3))
