import numpy as np

import src.linear_algebra as la


def test_transformation_functions_are_public():
    expected = [
        "apply_linear_transformation",
        "change_vector_coordinates",
        "transform_vector_basis",
        "similarity_transform",
        "transform_quantum_state",
        "unitary_operator_transform",
    ]

    for name in expected:
        assert hasattr(la, name)
        assert name in la.__all__


def test_geometric_functions_are_public():
    expected = [
        "rotation_matrix_2d",
        "rotation_matrix_3d",
        "householder_reflection",
        "reflect_vector",
        "scaling_matrix",
        "scale_vector",
        "transform_quadratic_form",
    ]

    for name in expected:
        assert hasattr(la, name)
        assert name in la.__all__


def test_public_rotation():
    R = la.rotation_matrix_2d(np.pi / 2)

    assert np.allclose(R @ [1.0, 0.0], [0.0, 1.0])


def test_public_similarity_transformation():
    A = np.diag([2.0, 3.0])
    P = np.array([[1.0, 1.0], [0.0, 1.0]])

    result = la.similarity_transform(A, P)

    assert np.allclose(
        np.linalg.eigvals(A),
        np.linalg.eigvals(result["transformed_matrix"]),
    )
