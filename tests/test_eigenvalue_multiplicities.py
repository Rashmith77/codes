
"""
Tests for algebraic and geometric eigenvalue multiplicities.
"""

import numpy as np
import pytest

from src.linear_algebra.eigenvalues.multiplicities import (
    analyze_eigenvalue_multiplicities,
    _cluster_eigenvalues,
)

def test_distinct_eigenvalues():
    """Three distinct eigenvalues each have multiplicity one."""

    A = np.diag([1.0, 2.0, 3.0])

    result = analyze_eigenvalue_multiplicities(A)

    assert result["number_of_distinct_eigenvalues"] == 3
    assert not result["is_degenerate"]

    for record in result["records"]:
        assert record["algebraic_multiplicity"] == 1
        assert record["geometric_multiplicity"] == 1


def test_diagonal_matrix_with_repeated_eigenvalue():
    """A repeated diagonal eigenvalue has two independent eigenvectors."""

    A = np.diag([2.0, 2.0, 3.0])

    result = analyze_eigenvalue_multiplicities(A)

    repeated = [
        record for record in result["records"]
        if np.isclose(record["eigenvalue"], 2.0)
    ][0]

    assert repeated["algebraic_multiplicity"] == 2
    assert repeated["geometric_multiplicity"] == 2
    assert repeated["is_degenerate"]


def test_jordan_block():
    """A Jordan block has unequal algebraic and geometric multiplicities."""

    A = np.array([
        [2.0, 1.0],
        [0.0, 2.0],
    ])

    result = analyze_eigenvalue_multiplicities(A)

    record = result["records"][0]

    assert record["algebraic_multiplicity"] == 2
    assert record["geometric_multiplicity"] == 1
    assert record["multiplicity_consistent"]


def test_zero_matrix():
    """The zero matrix has one eigenvalue with full multiplicity."""

    A = np.zeros((3, 3))

    result = analyze_eigenvalue_multiplicities(A)

    record = result["records"][0]

    assert record["algebraic_multiplicity"] == 3
    assert record["geometric_multiplicity"] == 3


def test_complex_repeated_eigenvalue():
    """Complex eigenvalues must also be clustered correctly."""

    A = np.diag([
        1.0j,
        1.0j,
        2.0,
    ])

    result = analyze_eigenvalue_multiplicities(A)

    repeated = [
        record for record in result["records"]
        if np.isclose(record["eigenvalue"], 1.0j)
    ][0]

    assert repeated["algebraic_multiplicity"] == 2
    assert repeated["geometric_multiplicity"] == 2


def test_degeneracy_detection():
    """Degeneracy is present when an eigenvalue is repeated."""

    A = np.diag([4.0, 4.0, 4.0])

    result = analyze_eigenvalue_multiplicities(A)

    assert result["is_degenerate"]
    assert result["number_of_distinct_eigenvalues"] == 1


def test_custom_clustering_tolerance():
    """Nearby eigenvalues can be grouped using a chosen tolerance."""

    A = np.diag([2.0, 2.00000001])

    result = analyze_eigenvalue_multiplicities(
        A,
        tolerance=1e-7,
    )

    assert result["number_of_distinct_eigenvalues"] == 1
    assert result["records"][0]["algebraic_multiplicity"] == 2


def test_strict_tolerance_separates_nearby_eigenvalues():
    """A stricter tolerance should distinguish sufficiently separated roots."""

    A = np.diag([2.0, 2.00000001])

    result = analyze_eigenvalue_multiplicities(
        A,
        tolerance=1e-10,
    )

    assert result["number_of_distinct_eigenvalues"] == 2


def test_invalid_clustering_tolerance():
    """Negative clustering tolerances must be rejected."""

    with pytest.raises(ValueError):
        analyze_eigenvalue_multiplicities(
            np.eye(2),
            tolerance=-1.0,
        )


def test_multiplicity_theorem():
    """Geometric multiplicity must not exceed algebraic multiplicity."""

    A = np.diag([1.0, 1.0, 2.0, 3.0])

    result = analyze_eigenvalue_multiplicities(A)

    for record in result["records"]:
        assert (
            record["geometric_multiplicity"]
            <= record["algebraic_multiplicity"]
        )
        assert record["multiplicity_consistent"]


def test_near_degenerate_cluster_has_no_geometric_multiplicity():
    """Nearby but distinguishable eigenvalues must not be called degenerate."""

    A = np.diag([2.0, 2.00000001])

    result = analyze_eigenvalue_multiplicities(
        A,
        tolerance=1e-7,
    )

    assert len(result["records"]) == 1

    record = result["records"][0]

    assert record["algebraic_multiplicity"] == 2
    assert record["geometric_multiplicity"] is None
    assert record["is_degenerate"] is False
    assert record["is_near_degenerate"] is True

    assert (
        record["geometric_multiplicity_status"]
        == "unresolved_near_degeneracy"
    )


def test_exact_repeated_eigenvalue_is_degenerate():
    """An exact repeated diagonal eigenvalue should be recognized."""

    A = np.diag([3.0, 3.0])

    result = analyze_eigenvalue_multiplicities(A)

    record = result["records"][0]

    assert record["algebraic_multiplicity"] == 2
    assert record["geometric_multiplicity"] == 2
    assert record["is_degenerate"] is True
    assert record["is_near_degenerate"] is False


def test_jordan_block_has_geometric_multiplicity_one():
    """A defective repeated eigenvalue has a one-dimensional eigenspace."""

    A = np.array([
        [2.0, 1.0],
        [0.0, 2.0],
    ])

    result = analyze_eigenvalue_multiplicities(A)

    record = result["records"][0]

    assert record["algebraic_multiplicity"] == 2
    assert record["geometric_multiplicity"] == 1
    assert record["is_degenerate"] is True
    assert record["multiplicity_consistent"] is True


def test_transitive_cluster_diameter_is_checked():
    """A transitive cluster must not automatically imply degeneracy."""

    eigenvalues = np.array([1.0, 1.00000006, 1.00000012])

    clusters = _cluster_eigenvalues(
        eigenvalues,
        tolerance=1e-7,
    )

    assert len(clusters) == 1

    A = np.diag(eigenvalues)

    result = analyze_eigenvalue_multiplicities(
        A,
        tolerance=1e-7,
    )

    record = result["records"][0]

    assert record["algebraic_multiplicity"] == 3
    assert record["is_near_degenerate"] is True
    assert record["geometric_multiplicity"] is None
