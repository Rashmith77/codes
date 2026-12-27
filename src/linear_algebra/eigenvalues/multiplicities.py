
"""
Algebraic and geometric eigenvalue multiplicity analysis.

Algebraic multiplicity:
    Number of occurrences of an eigenvalue as a root
    of the characteristic polynomial.

Geometric multiplicity:
    Dimension of Null(A - lambda*I).

Numerical note:
    Floating-point eigenvalues must be clustered using a tolerance.
    Therefore, reported algebraic multiplicities are numerical
    estimates rather than exact symbolic multiplicities.

This implementation distinguishes:
    1. Numerically repeated eigenvalues.
    2. Near-degenerate eigenvalue clusters.
    3. Distinct eigenvalues.

A near-degenerate cluster is not assigned a geometric multiplicity,
because its members have not been established as one eigenvalue.
"""

import numpy as np

from src.linear_algebra.eigenvalues.eigenvalue_solver import (
    eigenvalue_decomposition,
)
from src.linear_algebra.eigenvalues.eigenspaces import (
    eigenspace_basis,
)
from src.linear_algebra.eigenvalues.eigenvalue_validation import (
    validate_eigenvalue_matrix,
)
from src.linear_algebra.linear_systems.numerical_validation import (
    validate_tolerance,
)
from src.linear_algebra.linear_systems.stable_norms import (
    stable_matrix_spectral_norm,
)


def _cluster_eigenvalues(eigenvalues, tolerance):
    """
    Group eigenvalues using connected-component clustering.

    Two eigenvalues are directly connected when their complex-plane
    distance is no greater than the supplied absolute tolerance.

    Connected components make the result independent of the order
    in which the eigensolver returns its eigenvalues.

    Note
    ----
    Transitive clustering can produce a cluster whose total diameter
    exceeds the pairwise tolerance. The caller must therefore inspect
    the cluster diameter before assigning multiplicity.
    """

    values = np.asarray(eigenvalues, dtype=complex)
    number = len(values)

    # Initially, each eigenvalue belongs to its own component.
    parent = list(range(number))

    def find(index):
        """Find the root of an eigenvalue component."""

        if parent[index] != index:
            parent[index] = find(parent[index])

        return parent[index]

    def union(first, second):
        """Merge two eigenvalue components."""

        root_first = find(first)
        root_second = find(second)

        if root_first != root_second:
            parent[root_second] = root_first

    # Connect every pair whose distance is within tolerance.
    for first in range(number):
        for second in range(first + 1, number):

            distance = abs(values[first] - values[second])

            if distance <= tolerance:
                union(first, second)

    # Collect the eigenvalues belonging to each component.
    clusters = {}

    for index, value in enumerate(values):
        root = find(index)
        clusters.setdefault(root, []).append(value)

    return list(clusters.values())


def analyze_eigenvalue_multiplicities(
    matrix,
    tolerance=None,
    eigenspace_tolerance=None,
):
    """
    Estimate algebraic and geometric eigenvalue multiplicities.

    Parameters
    ----------
    matrix : array-like
        Finite square numerical matrix.

    tolerance : float or None
        Absolute tolerance used to cluster numerical eigenvalues.

    eigenspace_tolerance : float or None
        Singular-value tolerance used to calculate eigenspace
        dimensions and distinguish repeated from near-degenerate
        eigenvalues.

    Returns
    -------
    dict
        Numerical eigenvalue clusters, estimated multiplicities,
        eigenspace information, and degeneracy classifications.

    Notes
    -----
    A cluster containing multiple eigenvalues is classified as
    degenerate only when its diameter is no greater than the
    eigenspace-resolution tolerance.

    Otherwise, it is classified as near-degenerate. Its geometric
    multiplicity is returned as None because the cluster has not
    been established as one repeated eigenvalue.

    These are numerical classifications, not symbolic proofs
    of exact algebraic multiplicity.
    """

    # Validate the original matrix before performing any analysis.
    A = validate_eigenvalue_matrix(matrix)

    # Calculate eigenvalues using the existing eigensolver.
    result = eigenvalue_decomposition(A)

    eigenvalues = result["eigenvalues"]
    dimension = A.shape[0]

    # Obtain a stable scale for the original matrix.
    matrix_scale = stable_matrix_spectral_norm(A)

    eigenvalue_scale = float(
        np.max(np.abs(eigenvalues))
    )

    # Use the matrix and eigenvalue scales to establish
    # a meaningful numerical-resolution threshold.
    numerical_scale = max(
        matrix_scale,
        eigenvalue_scale,
    )

    machine_tolerance = (
        np.finfo(float).eps
        * dimension
        * numerical_scale
    )

    # The clustering tolerance controls grouping only.
    tolerance = validate_tolerance(
        tolerance,
        machine_tolerance,
        name="tolerance",
    )

    # The eigenspace tolerance controls numerical nullity
    # and the repeated-versus-near-degenerate decision.
    eigenspace_tolerance = validate_tolerance(
        eigenspace_tolerance,
        machine_tolerance,
        name="eigenspace_tolerance",
    )

    # Group eigenvalues using the clustering tolerance.
    clusters = _cluster_eigenvalues(
        eigenvalues,
        tolerance,
    )

    records = []

    for cluster in clusters:

        cluster_array = np.asarray(cluster, dtype=complex)

        # Calculate the maximum pairwise distance in this cluster.
        # This is important because connected-component clustering
        # can create clusters with a diameter larger than tolerance.
        cluster_diameter = float(
            max(
                (
                    abs(cluster_array[i] - cluster_array[j])
                    for i in range(len(cluster_array))
                    for j in range(i + 1, len(cluster_array))
                ),
                default=0.0,
            )
        )

        algebraic_multiplicity = len(cluster_array)

        # The mean is used only as a representative for reporting.
        representative = complex(np.mean(cluster_array))

        # A singleton is a simple numerical eigenvalue.
        # A multiple cluster is repeated only when its entire
        # diameter is within the eigenspace-resolution tolerance.
        is_numerically_repeated = (
            algebraic_multiplicity > 1
            and cluster_diameter <= eigenspace_tolerance
        )

        is_near_degenerate = (
            algebraic_multiplicity > 1
            and not is_numerically_repeated
        )

        # Do not calculate an eigenspace for the mean of distinct
        # nearby eigenvalues. Such a calculation would not describe
        # the eigenspace of a genuine eigenvalue.
        if is_near_degenerate:

            geometric_multiplicity = None
            basis = None
            actual_eigenspace_tolerance = None
            multiplicity_consistent = None
            geometric_status = "unresolved_near_degeneracy"

        else:

            # For a singleton or numerically repeated cluster,
            # calculate the eigenspace of its representative.
            space = eigenspace_basis(
                A,
                representative,
                tolerance=eigenspace_tolerance,
            )

            geometric_multiplicity = space[
                "geometric_multiplicity"
            ]

            basis = space["basis"]

            actual_eigenspace_tolerance = space["tolerance"]

            # The geometric multiplicity must be between one
            # and the estimated algebraic multiplicity.
            multiplicity_consistent = (
                1 <= geometric_multiplicity
                <= algebraic_multiplicity
            )

            geometric_status = (
                "consistent"
                if multiplicity_consistent
                else "inconsistent_numerical_estimate"
            )

        records.append({
            "eigenvalue": representative,
            "cluster_eigenvalues": cluster_array,
            "cluster_diameter": cluster_diameter,
            "algebraic_multiplicity": algebraic_multiplicity,
            "geometric_multiplicity": geometric_multiplicity,
            "eigenspace_basis": basis,
            "eigenspace_tolerance": actual_eigenspace_tolerance,
            "geometric_multiplicity_status": geometric_status,
            "multiplicity_consistent": multiplicity_consistent,
            "is_degenerate": is_numerically_repeated,
            "is_near_degenerate": is_near_degenerate,
        })

    return {
        "eigenvalues": eigenvalues,
        "records": records,
        "clustering_tolerance": tolerance,
        "eigenspace_tolerance": eigenspace_tolerance,
        "number_of_distinct_eigenvalues": len(records),
        "is_degenerate": any(
            record["is_degenerate"]
            for record in records
        ),
        "has_near_degeneracy": any(
            record["is_near_degenerate"]
            for record in records
        ),
        "all_multiplicities_consistent": (
            False
            if any(
                record["multiplicity_consistent"] is False
                for record in records
            )
            else (
                None
                if any(
                    record["multiplicity_consistent"] is None
                    for record in records
                )
                else True
            )
        ),
    }
