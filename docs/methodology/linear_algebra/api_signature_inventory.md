# Linear Algebra Public API Signature Inventory

Automatically generated from `src.linear_algebra`.

Total exported names: **76**

This inventory records the current public function signatures.
Regenerate it after changing the public API.

## Public API

| No. | Function | Signature |
|---:|---|---|
| 1 | `matrix_add` | `matrix_add(A, B)` |
| 2 | `matrix_subtract` | `matrix_subtract(A, B)` |
| 3 | `matrix_multiply` | `matrix_multiply(A, B)` |
| 4 | `scalar_multiply` | `scalar_multiply(scalar, A)` |
| 5 | `matrix_transpose` | `matrix_transpose(A)` |
| 6 | `matrix_conjugate_transpose` | `matrix_conjugate_transpose(A)` |
| 7 | `matrix_trace` | `matrix_trace(A)` |
| 8 | `matrix_determinant` | `matrix_determinant(A)` |
| 9 | `matrix_slogdet` | `matrix_slogdet(A)` |
| 10 | `matrix_inverse` | `matrix_inverse(A)` |
| 11 | `matrix_norm` | `matrix_norm(A, ord=None)` |
| 12 | `identity_matrix` | `identity_matrix(size, dtype=<class 'float'>)` |
| 13 | `zero_matrix` | `zero_matrix(rows, columns, dtype=<class 'float'>)` |
| 14 | `validate_matrix` | `validate_matrix(matrix, name='Matrix', square=False, allow_empty=False)` |
| 15 | `row_echelon_form` | `row_echelon_form(matrix, tolerance=None)` |
| 16 | `reduced_row_echelon_form` | `reduced_row_echelon_form(matrix, tolerance=None)` |
| 17 | `matrix_rank_rref` | `matrix_rank_rref(matrix, tolerance=None)` |
| 18 | `matrix_rank_svd` | `matrix_rank_svd(matrix, tolerance=None)` |
| 19 | `matrix_nullity` | `matrix_nullity(matrix, tolerance=None, method='svd')` |
| 20 | `rank_nullity_theorem` | `rank_nullity_theorem(matrix, tolerance=None, method='svd')` |
| 21 | `column_space_basis` | `column_space_basis(matrix, tolerance=None)` |
| 22 | `row_space_basis` | `row_space_basis(matrix, tolerance=None)` |
| 23 | `null_space_basis` | `null_space_basis(matrix, tolerance=None)` |
| 24 | `fundamental_subspaces` | `fundamental_subspaces(matrix, tolerance=None)` |
| 25 | `left_null_space_basis` | `left_null_space_basis(matrix, tolerance=None)` |
| 26 | `gaussian_elimination` | `gaussian_elimination(A, b, tolerance=None)` |
| 27 | `gauss_jordan` | `gauss_jordan(A, b, tolerance=None)` |
| 28 | `lu_decomposition` | `lu_decomposition(matrix, tolerance=None)` |
| 29 | `lu_solve` | `lu_solve(matrix, b, tolerance=None)` |
| 30 | `lu_solve_from_factors` | `lu_solve_from_factors(P, L, U, b)` |
| 31 | `classify_linear_system` | `classify_linear_system(A, b, tolerance=None, consistency_tolerance=None)` |
| 32 | `analyze_linear_system_residual` | `analyze_linear_system_residual(A, x, b)` |
| 33 | `stable_vector_norm` | `stable_vector_norm(vector)` |
| 34 | `stable_matrix_spectral_norm` | `stable_matrix_spectral_norm(matrix)` |
| 35 | `characteristic_polynomial` | `characteristic_polynomial(matrix)` |
| 36 | `eigenvalue_decomposition` | `eigenvalue_decomposition(matrix, hermitian=None)` |
| 37 | `eigenspace_basis` | `eigenspace_basis(matrix, eigenvalue, tolerance=None)` |
| 38 | `analyze_eigenvalue_multiplicities` | `analyze_eigenvalue_multiplicities(matrix, tolerance=None, eigenspace_tolerance=None)` |
| 39 | `diagonalize_matrix` | `diagonalize_matrix(matrix, tolerance=None, hermitian=None, reconstruction_tolerance=None)` |
| 40 | `simultaneous_diagonalize` | `simultaneous_diagonalize(matrix_a, matrix_b, tolerance=None, degeneracy_tolerance=None)` |
| 41 | `qr_decomposition` | `qr_decomposition(matrix, mode='reduced')` |
| 42 | `cholesky_decomposition` | `cholesky_decomposition(matrix, tolerance=None)` |
| 43 | `svd_decomposition` | `svd_decomposition(matrix, full_matrices=False)` |
| 44 | `orthogonality_error` | `orthogonality_error(matrix)` |
| 45 | `is_orthogonal` | `is_orthogonal(matrix, tolerance=None)` |
| 46 | `is_unitary` | `is_unitary(matrix, tolerance=None)` |
| 47 | `orthogonal_inverse` | `orthogonal_inverse(matrix)` |
| 48 | `unitary_inverse` | `unitary_inverse(matrix)` |
| 49 | `hermitian_error` | `hermitian_error(matrix)` |
| 50 | `skew_hermitian_error` | `skew_hermitian_error(matrix)` |
| 51 | `normality_error` | `normality_error(matrix)` |
| 52 | `is_hermitian` | `is_hermitian(matrix, tolerance=None)` |
| 53 | `is_skew_hermitian` | `is_skew_hermitian(matrix, tolerance=None)` |
| 54 | `is_normal` | `is_normal(matrix, tolerance=None)` |
| 55 | `analyze_definiteness` | `analyze_definiteness(matrix, tolerance=None)` |
| 56 | `is_positive_definite` | `is_positive_definite(matrix, tolerance=None)` |
| 57 | `is_positive_semidefinite` | `is_positive_semidefinite(matrix, tolerance=None)` |
| 58 | `matrix_power` | `matrix_power(matrix, exponent)` |
| 59 | `matrix_exponential` | `matrix_exponential(matrix)` |
| 60 | `matrix_logarithm` | `matrix_logarithm(matrix)` |
| 61 | `matrix_condition_number` | `matrix_condition_number(matrix, norm_type=2)` |
| 62 | `analyze_solution_sensitivity` | `analyze_solution_sensitivity(A, b, delta_A=None, delta_b=None)` |
| 63 | `analyze_solver_stability` | `analyze_solver_stability(A, b)` |
| 64 | `apply_linear_transformation` | `apply_linear_transformation(matrix, vector)` |
| 65 | `change_vector_coordinates` | `change_vector_coordinates(vector, basis_matrix, tolerance=None)` |
| 66 | `transform_vector_basis` | `transform_vector_basis(vector, basis_matrix, tolerance=None)` |
| 67 | `similarity_transform` | `similarity_transform(matrix, basis_matrix, tolerance=None)` |
| 68 | `transform_quantum_state` | `transform_quantum_state(unitary_matrix, state_vector, tolerance=None)` |
| 69 | `unitary_operator_transform` | `unitary_operator_transform(operator, unitary_matrix, tolerance=None)` |
| 70 | `rotation_matrix_2d` | `rotation_matrix_2d(angle)` |
| 71 | `rotation_matrix_3d` | `rotation_matrix_3d(angle, axis='z')` |
| 72 | `householder_reflection` | `householder_reflection(normal)` |
| 73 | `reflect_vector` | `reflect_vector(vector, normal)` |
| 74 | `scaling_matrix` | `scaling_matrix(scale, dimension=None)` |
| 75 | `scale_vector` | `scale_vector(vector, scale)` |
| 76 | `transform_quadratic_form` | `transform_quadratic_form(matrix, basis_matrix, tolerance=None)` |

## Validation

- Exported names: 76
- Unique names: 76
- Missing attributes: 0
- Source: `src/linear_algebra/__init__.py`
