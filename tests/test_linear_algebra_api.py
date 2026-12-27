
"""Tests for the public linear algebra package API."""

def test_basic_operations_imports():
    from src.linear_algebra import (
        matrix_add,
        matrix_multiply,
        matrix_inverse,
    )

    assert callable(matrix_add)
    assert callable(matrix_multiply)
    assert callable(matrix_inverse)


def test_vector_spaces_imports():
    from src.linear_algebra.vector_spaces import (
        row_echelon_form,
        matrix_rank_svd,
        matrix_nullity,
        null_space_basis,
    )

    assert all(callable(function) for function in [
        row_echelon_form,
        matrix_rank_svd,
        matrix_nullity,
        null_space_basis,
    ])


def test_linear_system_imports():
    from src.linear_algebra.linear_systems import (
        gaussian_elimination,
        gauss_jordan,
        lu_solve,
        classify_linear_system,
    )

    assert all(callable(function) for function in [
        gaussian_elimination,
        gauss_jordan,
        lu_solve,
        classify_linear_system,
    ])


def test_eigenvalue_imports():
    from src.linear_algebra.eigenvalues import (
        characteristic_polynomial,
        eigenvalue_decomposition,
        eigenspace_basis,
        analyze_eigenvalue_multiplicities,
    )

    assert all(callable(function) for function in [
        characteristic_polynomial,
        eigenvalue_decomposition,
        eigenspace_basis,
        analyze_eigenvalue_multiplicities,
    ])


def test_diagonalization_imports():
    from src.linear_algebra.diagonalization import (
        diagonalize_matrix,
        simultaneous_diagonalize,
    )

    assert callable(diagonalize_matrix)
    assert callable(simultaneous_diagonalize)


def test_decomposition_imports():
    from src.linear_algebra.decompositions import (
        lu_decomposition,
        qr_decomposition,
        cholesky_decomposition,
        svd_decomposition,
    )

    assert all(callable(function) for function in [
        lu_decomposition,
        qr_decomposition,
        cholesky_decomposition,
        svd_decomposition,
    ])


def test_matrix_property_imports():
    from src.linear_algebra.matrix_properties import (
        is_orthogonal,
        is_unitary,
        is_hermitian,
        is_normal,
        analyze_definiteness,
    )

    assert all(callable(function) for function in [
        is_orthogonal,
        is_unitary,
        is_hermitian,
        is_normal,
        analyze_definiteness,
    ])


def test_matrix_function_imports():
    from src.linear_algebra.matrix_functions import (
        matrix_power,
        matrix_exponential,
        matrix_logarithm,
    )

    assert all(callable(function) for function in [
        matrix_power,
        matrix_exponential,
        matrix_logarithm,
    ])


def test_numerical_analysis_imports():
    from src.linear_algebra.numerical_analysis import (
        matrix_condition_number,
        analyze_solution_sensitivity,
        analyze_solver_stability,
    )

    assert all(callable(function) for function in [
        matrix_condition_number,
        analyze_solution_sensitivity,
        analyze_solver_stability,
    ])


def test_lu_decomposition_is_shared_not_duplicated():
    """Both packages must expose the same LU implementation."""

    from src.linear_algebra.decompositions import lu_decomposition
    from src.linear_algebra.linear_systems import lu_decomposition as system_lu

    assert lu_decomposition is system_lu
