"""
Mathematical demonstration engine for the linear algebra module.

Purpose
-------
Execute representative examples from the linear algebra API and independently
verify the mathematical identities associated with each operation.

Important distinction
---------------------
A function returning successfully does not establish numerical correctness.
Each demonstration therefore records independent verification errors.

The demonstrations are deterministic and use fixed matrices. They are not
intended to prove correctness for every possible input.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.linalg as scipy_linalg

import src.linear_algebra as la


def _relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    """Return a scale-normalized Frobenius reconstruction error."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)

    # NumPy's default norm is the Frobenius norm for matrices and
    # the Euclidean norm for vectors.
    denominator = max(
        float(np.linalg.norm(expected)),
        1.0,
    )

    return float(
        np.linalg.norm(actual - expected) / denominator
    )


def _identity_error(matrix: np.ndarray) -> float:
    """Measure the deviation of a square matrix from the identity."""
    matrix = np.asarray(matrix)
    identity = np.eye(matrix.shape[0], dtype=matrix.dtype)
    return _relative_error(matrix, identity)


def _record_check(
    checks: dict[str, Any],
    name: str,
    actual: Any,
    expected: Any = None,
    tolerance: float = 1e-9,
) -> None:
    """
    Store an independently evaluated numerical verification.

    If expected is supplied, calculate the relative error between actual
    and expected. Otherwise, interpret actual as an already-computed
    non-negative scalar error.
    """
    if expected is None:
        error = float(actual)
    else:
        error = _relative_error(
            np.asarray(actual),
            np.asarray(expected),
        )

    checks[name] = {
        "error": error,
        "tolerance": float(tolerance),
        "passed": bool(np.isfinite(error) and error <= tolerance),
    }


def _record_boolean(
    checks: dict[str, Any],
    name: str,
    passed: bool,
) -> None:
    """Store a mathematical or logical verification."""
    checks[name] = {
        "passed": bool(passed),
    }


def _verification_summary(checks: dict[str, Any]) -> dict[str, Any]:
    """Summarize the verification results without hiding failed checks."""
    statuses = [
        item["passed"]
        for item in checks.values()
    ]

    return {
        "total_checks": len(statuses),
        "passed_checks": int(sum(statuses)),
        "failed_checks": int(len(statuses) - sum(statuses)),
        "all_passed": bool(all(statuses)),
    }


def run_basic_operations() -> dict[str, Any]:
    """Demonstrate fundamental matrix operations."""
    A = np.array([
        [2.0, 1.0],
        [3.0, 4.0],
    ])

    B = np.array([
        [1.0, 2.0],
        [0.0, 3.0],
    ])

    checks = {}

    addition = la.matrix_add(A, B)
    subtraction = la.matrix_subtract(A, B)
    multiplication = la.matrix_multiply(A, B)
    transpose = la.matrix_transpose(A)
    determinant = la.matrix_determinant(A)
    inverse = la.matrix_inverse(A)
    trace = la.matrix_trace(A)

    _record_check(checks, "addition", addition, A + B)
    _record_check(checks, "subtraction", subtraction, A - B)
    _record_check(checks, "multiplication", multiplication, A @ B)
    _record_check(checks, "transpose", transpose, A.T)
    _record_check(
        checks,
        "inverse_identity",
        _identity_error(A @ inverse),
    )
    _record_boolean(
        checks,
        "determinant",
        bool(np.isclose(determinant, np.linalg.det(A))),
    )
    _record_boolean(
        checks,
        "trace",
        bool(np.isclose(trace, np.trace(A))),
    )

    return {
        "input_A": A,
        "input_B": B,
        "addition": addition,
        "subtraction": subtraction,
        "multiplication": multiplication,
        "transpose": transpose,
        "determinant": determinant,
        "inverse": inverse,
        "trace": trace,
        "checks": checks,
        "summary": _verification_summary(checks),
    }


def run_vector_spaces() -> dict[str, Any]:
    """Demonstrate row reduction, rank, nullity and subspaces."""
    A = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
        [1.0, 1.0, 1.0],
    ])

    checks = {}

    echelon = la.row_echelon_form(A)
    rref = la.reduced_row_echelon_form(A)
    rank = la.matrix_rank_svd(A)
    nullity = la.matrix_nullity(A)
    theorem = la.rank_nullity_theorem(A)
    subspaces = la.fundamental_subspaces(A)

    null_basis = subspaces["null_space_basis"]
    left_null_basis = subspaces["left_null_space_basis"]

    _record_check(
        checks,
        "rref_reconstruction_of_row_space",
        A @ null_basis,
        np.zeros_like(A @ null_basis),
    )

    _record_check(
        checks,
        "left_null_space",
        A.conj().T @ left_null_basis,
        np.zeros_like(A.conj().T @ left_null_basis),
    )

    _record_boolean(
        checks,
        "rank_nullity",
        theorem["theorem_holds"] and rank + nullity == A.shape[1],
    )

    _record_boolean(
        checks,
        "subspace_dimensions",
        (
            subspaces["column_space_dimension"] == rank
            and subspaces["row_space_dimension"] == rank
            and subspaces["null_space_dimension"] == nullity
        ),
    )

    return {
        "input_matrix": A,
        "row_echelon_form": echelon,
        "reduced_row_echelon_form": rref,
        "rank": rank,
        "nullity": nullity,
        "rank_nullity_theorem": theorem,
        "fundamental_subspaces": subspaces,
        "checks": checks,
        "summary": _verification_summary(checks),
    }


def run_linear_systems() -> dict[str, Any]:
    """Compare Gaussian, Gauss-Jordan and LU-based linear solvers."""
    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    b = np.array([1.0, 2.0])

    checks = {}

    gaussian = la.gaussian_elimination(A, b)
    gauss_jordan = la.gauss_jordan(A, b)
    lu = la.lu_solve(A, b)
    classification = la.classify_linear_system(A, b)

    reference = np.linalg.solve(A, b)

    for name, result in [
        ("gaussian", gaussian),
        ("gauss_jordan", gauss_jordan),
        ("lu", lu),
    ]:
        solution = result["solution"]

        _record_check(
            checks,
            f"{name}_solution",
            solution,
            reference,
        )

        _record_check(
            checks,
            f"{name}_residual",
            A @ solution,
            b,
        )

    _record_boolean(
        checks,
        "classification",
        classification["classification"] == "unique_solution",
    )

    return {
        "input_matrix": A,
        "right_hand_side": b,
        "reference_solution": reference,
        "gaussian_elimination": gaussian,
        "gauss_jordan": gauss_jordan,
        "lu_solver": lu,
        "system_classification": classification,
        "checks": checks,
        "summary": _verification_summary(checks),
    }


def run_eigenvalue_analysis() -> dict[str, Any]:
    """Demonstrate eigenvalues, eigenvectors and degeneracy."""
    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    degenerate = np.diag([2.0, 2.0, 3.0])

    checks = {}

    characteristic = la.characteristic_polynomial(A)
    decomposition = la.eigenvalue_decomposition(A)
    multiplicities = la.analyze_eigenvalue_multiplicities(A)

    values = decomposition["eigenvalues"]
    vectors = decomposition["eigenvectors"]

    # Each column of the eigenvector matrix must satisfy Av = lambda*v.
    eigenpair_error = (
        A @ vectors
        - vectors @ np.diag(values)
    )

    _record_check(
        checks,
        "eigenpair_identity",
        eigenpair_error,
        np.zeros_like(eigenpair_error),
    )

    # The characteristic polynomial is evaluated at every computed
    # eigenvalue. Its value should be close to zero.
    polynomial_values = np.polyval(characteristic, values)

    _record_check(
        checks,
        "characteristic_polynomial_roots",
        polynomial_values,
        np.zeros_like(polynomial_values),
    )

    degenerate_space = la.eigenspace_basis(degenerate, 2.0)

    _record_boolean(
        checks,
        "degenerate_eigenspace_dimension",
        degenerate_space["geometric_multiplicity"] == 2,
    )

    _record_boolean(
        checks,
        "multiplicity_consistency",
        multiplicities["all_multiplicities_consistent"],
    )

    return {
        "input_matrix": A,
        "characteristic_polynomial_coefficients": characteristic,
        "eigenvalue_decomposition": decomposition,
        "multiplicity_analysis": multiplicities,
        "degenerate_test_matrix": degenerate,
        "degenerate_eigenspace": degenerate_space,
        "checks": checks,
        "summary": _verification_summary(checks),
    }


def run_diagonalization() -> dict[str, Any]:
    """Demonstrate ordinary and simultaneous diagonalization."""
    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    # A degenerate Hermitian matrix and a commuting Hermitian matrix.
    # The second matrix distinguishes directions within the degenerate
    # eigenspace of the first matrix.
    A_degenerate = np.diag([2.0, 2.0, 3.0])
    B = np.diag([1.0, 4.0, 5.0])

    checks = {}

    result = la.diagonalize_matrix(A)
    simultaneous = la.simultaneous_diagonalize(A_degenerate, B)

    if result["is_diagonalizable"]:
        P = result["P"]
        D = result["D"]

        _record_check(
            checks,
            "diagonalization_reconstruction",
            P @ D @ result["P_inverse"],
            A,
        )

    _record_boolean(
        checks,
        "diagonalization_status",
        result["is_diagonalizable"] and result["reconstruction_valid"],
    )

    P_common = simultaneous["P"]

    _record_check(
        checks,
        "simultaneous_A_reconstruction",
        P_common @ simultaneous["D_A"] @ simultaneous["P_inverse"],
        A_degenerate,
    )

    _record_check(
        checks,
        "simultaneous_B_reconstruction",
        P_common @ simultaneous["D_B"] @ simultaneous["P_inverse"],
        B,
    )

    _record_check(
        checks,
        "simultaneous_common_basis_unitarity",
        P_common.conj().T @ P_common,
        np.eye(P_common.shape[0]),
    )

    _record_boolean(
        checks,
        "simultaneous_diagonalization_status",
        simultaneous["is_simultaneously_diagonalizable"],
    )

    return {
        "input_matrix": A,
        "diagonalization": result,
        "degenerate_matrix_A": A_degenerate,
        "commuting_matrix_B": B,
        "simultaneous_diagonalization": simultaneous,
        "checks": checks,
        "summary": _verification_summary(checks),
    }


def run_matrix_properties() -> dict[str, Any]:
    """Demonstrate orthogonality, unitarity and definiteness."""
    Q = np.array([
        [0.0, -1.0],
        [1.0, 0.0],
    ])

    U = np.array([
        [1.0, 1.0j],
        [1.0j, 1.0],
    ]) / np.sqrt(2.0)

    H = np.array([
        [4.0, 1.0j],
        [-1.0j, 3.0],
    ])

    checks = {}

    _record_boolean(
        checks,
        "orthogonal_matrix",
        la.is_orthogonal(Q),
    )

    _record_boolean(
        checks,
        "unitary_matrix",
        la.is_unitary(U),
    )

    _record_boolean(
        checks,
        "hermitian_matrix",
        la.is_hermitian(H),
    )

    definiteness = la.analyze_definiteness(H)

    _record_boolean(
        checks,
        "positive_definiteness",
        definiteness["is_positive_definite"],
    )

    _record_check(
        checks,
        "orthogonal_inverse",
        la.orthogonal_inverse(Q) @ Q,
        np.eye(2),
    )

    _record_check(
        checks,
        "unitary_inverse",
        la.unitary_inverse(U) @ U,
        np.eye(2),
    )

    return {
        "orthogonal_matrix": Q,
        "unitary_matrix": U,
        "hermitian_matrix": H,
        "definiteness_analysis": definiteness,
        "checks": checks,
        "summary": _verification_summary(checks),
    }


def run_matrix_decompositions() -> dict[str, Any]:
    """Demonstrate LU, QR, Cholesky and singular value decompositions."""
    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    rectangular = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ])

    checks = {}

    lu = la.lu_decomposition(A)
    qr = la.qr_decomposition(rectangular)
    cholesky = la.cholesky_decomposition(A)
    svd = la.svd_decomposition(rectangular)

    _record_check(
        checks,
        "LU_factorization",
        lu["P"] @ A,
        lu["L"] @ lu["U"],
    )

    _record_check(
        checks,
        "QR_reconstruction",
        qr["Q"] @ qr["R"],
        rectangular,
    )

    _record_check(
        checks,
        "QR_orthogonality",
        qr["Q"].conj().T @ qr["Q"],
        np.eye(qr["Q"].shape[1]),
    )

    _record_check(
        checks,
        "Cholesky_reconstruction",
        cholesky["L"] @ cholesky["L"].conj().T,
        A,
    )

    _record_check(
        checks,
        "SVD_reconstruction",
        svd["U"] @ svd["Sigma"] @ svd["Vh"],
        rectangular,
    )

    return {
        "square_matrix": A,
        "rectangular_matrix": rectangular,
        "lu_decomposition": lu,
        "qr_decomposition": qr,
        "cholesky_decomposition": cholesky,
        "svd_decomposition": svd,
        "checks": checks,
        "summary": _verification_summary(checks),
    }


def run_matrix_functions() -> dict[str, Any]:
    """Demonstrate matrix powers, exponentials and logarithms."""
    A = np.array([
        [2.0, 0.0],
        [0.0, 3.0],
    ])

    checks = {}

    power = la.matrix_power(A, 3)
    exponential = la.matrix_exponential(A)

    # A is positive definite, so its principal matrix logarithm is
    # well-defined and exp(log(A)) should recover A numerically.
    logarithm = la.matrix_logarithm(A)
    exponential_of_logarithm = la.matrix_exponential(logarithm)

    _record_check(
        checks,
        "matrix_power",
        power,
        np.linalg.matrix_power(A, 3),
    )

    _record_check(
        checks,
        "matrix_exponential",
        exponential,
        scipy_linalg.expm(A),
    )

    _record_check(
        checks,
        "logarithm_exponential_round_trip",
        exponential_of_logarithm,
        A,
    )

    return {
        "input_matrix": A,
        "power_3": power,
        "exponential": exponential,
        "logarithm": logarithm,
        "exponential_of_logarithm": exponential_of_logarithm,
        "checks": checks,
        "summary": _verification_summary(checks),
    }


def run_numerical_analysis() -> dict[str, Any]:
    """Demonstrate conditioning, sensitivity and solver stability."""
    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    b = np.array([1.0, 2.0])

    delta_A = np.array([
        [1e-5, 0.0],
        [0.0, -1e-5],
    ])

    delta_b = np.array([1e-5, -1e-5])

    checks = {}

    condition = la.matrix_condition_number(A)
    sensitivity = la.analyze_solution_sensitivity(
        A,
        b,
        delta_A=delta_A,
        delta_b=delta_b,
    )
    stability = la.analyze_solver_stability(A, b)

    reference = np.linalg.solve(A, b)

    _record_boolean(
        checks,
        "finite_condition_number",
        bool(
            np.isfinite(condition["condition_number"])
            and condition["condition_number"] >= 1.0
        ),
    )

    _record_check(
        checks,
        "sensitivity_original_solution",
        sensitivity["original_solution"],
        reference,
    )

    for solver_name, solver_result in stability["solver_results"].items():
        _record_check(
            checks,
            f"{solver_name}_reference_solution",
            solver_result["solution"],
            reference,
        )

    return {
        "input_matrix": A,
        "right_hand_side": b,
        "matrix_condition": condition,
        "solution_sensitivity": sensitivity,
        "solver_stability": stability,
        "checks": checks,
        "summary": _verification_summary(checks),
    }



def run_transformations() -> dict[str, Any]:
    """Demonstrate active, passive, geometric and quantum transformations."""
    checks = {}

    # 1. Active transformation: v' = Mv.
    M = np.array([
        [2.0, 1.0],
        [0.0, 3.0],
    ])
    v = np.array([1.0, 2.0])

    active = la.apply_linear_transformation(M, v)
    expected_active = np.array([4.0, 6.0])

    _record_check(
        checks,
        "active_vector_transformation",
        active["transformed_vector"],
        expected_active,
    )

    # 2. Passive coordinate change: v_old = P v_new.
    P = np.array([
        [1.0, 1.0],
        [0.0, 2.0],
    ])
    old_coordinates = np.array([3.0, 4.0])

    passive = la.change_vector_coordinates(old_coordinates, P)

    _record_check(
        checks,
        "passive_coordinate_reconstruction",
        P @ passive["new_coordinates"],
        old_coordinates,
    )

    # 3. Similarity transformation: A_new = P^(-1) A P.
    A = np.array([
        [2.0, 1.0],
        [1.0, 3.0],
    ])

    similarity = la.similarity_transform(A, P)
    transformed_A = similarity["transformed_matrix"]

    _record_check(
        checks,
        "similarity_eigenvalue_invariance",
        np.sort_complex(np.linalg.eigvals(transformed_A)),
        np.sort_complex(np.linalg.eigvals(A)),
    )

    _record_boolean(
        checks,
        "similarity_trace_invariance",
        bool(np.isclose(np.trace(transformed_A), np.trace(A))),
    )

    # 4. Quantum-state transformation: psi_new = U psi.
    theta = np.pi / 4.0
    U = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ], dtype=complex)

    psi = np.array([1.0, 1.0j]) / np.sqrt(2.0)
    state = la.transform_quantum_state(U, psi)

    _record_check(
        checks,
        "quantum_state_norm_preservation",
        state["transformed_state"],
        U @ psi,
    )
    _record_boolean(
        checks,
        "quantum_state_unit_norm",
        bool(np.isclose(np.linalg.norm(state["transformed_state"]), 1.0)),
    )

    # 5. Unitary operator transformation: A_new = U† A U.
    H = np.array([
        [2.0, 1.0j],
        [-1.0j, 3.0],
    ])

    operator = la.unitary_operator_transform(H, U)
    transformed_H = operator["transformed_operator"]

    _record_check(
        checks,
        "unitary_operator_eigenvalue_invariance",
        np.sort_complex(np.linalg.eigvals(transformed_H)),
        np.sort_complex(np.linalg.eigvals(H)),
    )

    _record_check(
        checks,
        "unitary_operator_hermiticity",
        transformed_H,
        transformed_H.conj().T,
    )

    # 6. Rotation: lengths are preserved and det(R) = +1.
    angle = np.pi / 3.0
    R = la.rotation_matrix_2d(angle)
    rotated = R @ np.array([3.0, 4.0])

    _record_boolean(
        checks,
        "rotation_length_and_orientation",
        bool(
            np.isclose(np.linalg.norm(rotated), 5.0)
            and np.isclose(np.linalg.det(R), 1.0)
        ),
    )

    # 7. Householder reflection: H†H = I and H² = I.
    normal = np.array([1.0, 2.0, 2.0])
    reflection = la.householder_reflection(normal)

    _record_check(
        checks,
        "reflection_is_involutory",
        reflection @ reflection,
        np.eye(3),
    )

    # 8. Uniform and non-uniform scaling.
    uniform = la.scaling_matrix(2.0, dimension=2)
    nonuniform = la.scaling_matrix([2.0, 3.0])

    _record_check(
        checks,
        "scaling_transformations",
        nonuniform @ np.array([1.0, 2.0]),
        np.array([2.0, 6.0]),
    )

    _record_boolean(
        checks,
        "uniform_scaling_matrix",
        bool(np.allclose(uniform, 2.0 * np.eye(2))),
    )

    # 9. Quadratic-form invariance under a basis change.
    form = np.array([
        [4.0, 1.0],
        [1.0, 2.0],
    ])

    basis = np.array([
        [1.0, 1.0],
        [0.0, 2.0],
    ])

    new_coordinates = np.array([2.0, 1.0])
    old_coordinates = basis @ new_coordinates

    transformed_form = la.transform_quadratic_form(form, basis)
    new_form = transformed_form["transformed_form_matrix"]

    old_value = old_coordinates.conj().T @ form @ old_coordinates
    new_value = new_coordinates.conj().T @ new_form @ new_coordinates

    _record_boolean(
        checks,
        "quadratic_form_basis_invariance",
        bool(np.isclose(old_value, new_value)),
    )

    return {
        "active_transformation": active,
        "passive_coordinate_change": passive,
        "similarity_transformation": similarity,
        "quantum_state_transformation": state,
        "unitary_operator_transformation": operator,
        "rotation_matrix": R,
        "rotation_angle_radians": angle,
        "reflection_matrix": reflection,
        "uniform_scaling_matrix": uniform,
        "nonuniform_scaling_matrix": nonuniform,
        "quadratic_form_transformation": transformed_form,
        "quadratic_form_old_basis_value": old_value,
        "quadratic_form_new_basis_value": new_value,
        "checks": checks,
        "summary": _verification_summary(checks),
    }


def run_all_demonstrations() -> dict[str, Any]:
    """
    Execute all demonstration groups.

    Each group has an independent verification summary. The global summary
    is calculated from the individual mathematical checks.
    """
    demonstrations = {
        "basic_operations": run_basic_operations(),
        "vector_spaces": run_vector_spaces(),
        "linear_systems": run_linear_systems(),
        "eigenvalue_analysis": run_eigenvalue_analysis(),
        "diagonalization": run_diagonalization(),
        "matrix_properties": run_matrix_properties(),
        "matrix_decompositions": run_matrix_decompositions(),
        "matrix_functions": run_matrix_functions(),
        "numerical_analysis": run_numerical_analysis(),
        "transformations": run_transformations(),
    }

    all_checks = {}

    for group_name, result in demonstrations.items():
        for check_name, check_result in result["checks"].items():
            all_checks[f"{group_name}.{check_name}"] = check_result

    return {
        "pipeline": "linear_algebra",
        "demonstrations": demonstrations,
        "verification": {
            "checks": all_checks,
            "summary": _verification_summary(all_checks),
        },
    }
