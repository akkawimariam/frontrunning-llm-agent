"""Phase 3 core: tri-state-aware mutual information (MI) primitives.

  - TRI-STATE (True/False/None): a heuristic value may be None (structurally inapplicable). None is NEVER coerced to
    0/False in any MI/phi/chi2 computation. Exclusion is pairwise: for heuristics A and B, only entries where BOTH are
    non-None contribute to MI(A,B); an entry where A is None still contributes to pairs among other heuristics.

  - All values are read from the CrossLabelCache of weights_core.py via cache.get_overlay(idx, label); the checker is
    never called again.

  - Co-occurrence is reported with every MI value, because a class imbalance can produce a high normalized MI from a
    negligible co-occurrence. The co-occurrence floor of mi_criteria.py is applied at computation time.

This module contains only the statistical primitives. The thresholds are in mi_criteria.py and the per-label analysis is in
mi_analysis.py."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from scipy.stats import chi2_contingency

try:
    from sklearn.metrics import mutual_info_score
    _HAVE_SKLEARN = True
except ImportError:
    _HAVE_SKLEARN = False


# =============================================================================
# TRI-STATE PAIR EXTRACTION
# =============================================================================

def extract_pair_values(
    values_a: List[Optional[bool]],
    values_b: List[Optional[bool]],
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Given two parallel lists of tri-state values (True/False/None) for the SAME entries, returns the two arrays restricted
    to the entries where BOTH are non-None, and the number of entries excluded on each side.

    Exclusion is pairwise, not per entry: a heuristic that is N/A under one label does not remove the entry from the
    statistics of all OTHER pairs. This matches the corrected_frequency_percent of Phase 1.

    Returns: (arr_a, arr_b, n_excluded_a_none, n_excluded_b_none)
      arr_a, arr_b -- int arrays (0/1) of equal length, over the jointly applicable subset.
      n_excluded_a_none -- count of entries where A was None (regardless of B).
      n_excluded_b_none -- count of entries where B was None (regardless of A)."""
    n = len(values_a)
    assert n == len(values_b), "Pair value lists must be the same length"

    a_arr = np.array(values_a, dtype=object)
    b_arr = np.array(values_b, dtype=object)

    a_is_none = np.array([v is None for v in values_a])
    b_is_none = np.array([v is None for v in values_b])

    joint_applicable = ~a_is_none & ~b_is_none

    a_bin = np.array([1 if v is True else 0 for v in a_arr[joint_applicable]], dtype=int)
    b_bin = np.array([1 if v is True else 0 for v in b_arr[joint_applicable]], dtype=int)

    return a_bin, b_bin, int(a_is_none.sum()), int(b_is_none.sum())


def extract_single_values(values: List[Optional[bool]]) -> Tuple[np.ndarray, int]:
    """
    Restricts a single tri-state list to its non-None subset, returning
    the binary array plus the excluded (None) count. Used for
    single-heuristic statistics (activation rate, discriminative MI vs.
    a label target) where there's no second heuristic to jointly
    restrict against.
    """
    is_none = np.array([v is None for v in values])
    applicable = np.array([v for v in values if v is not None], dtype=object)
    binary = np.array([1 if v is True else 0 for v in applicable], dtype=int)
    return binary, int(is_none.sum())


# =============================================================================
# STATISTICAL PRIMITIVES (tri-state-aware wrappers)
# =============================================================================

def normalized_mutual_info(x: np.ndarray, y: np.ndarray) -> float:
    """Normalized Mutual Information between two binary (0/1) arrays, MI / min(H(X), H(Y)). The caller has already restricted
    them to their jointly applicable (non-None) subset via extract_pair_values / extract_single_values.

    Returns 0.0 if either array is empty (nothing applicable) or has zero entropy (constant array)."""
    if len(x) == 0 or len(y) == 0:
        return 0.0
    if not _HAVE_SKLEARN:
        raise ImportError("scikit-learn is required for mutual_info_score")
    mi = mutual_info_score(x, y)
    entropy_x = mutual_info_score(x, x)
    entropy_y = mutual_info_score(y, y)
    if min(entropy_x, entropy_y) == 0:
        return 0.0
    return float(mi / min(entropy_x, entropy_y))


def phi_coefficient(x: np.ndarray, y: np.ndarray) -> float:
    """Phi coefficient (binary correlation) for a 2x2 contingency table. Returns 0.0 if the denominator is degenerate (a row or
    column sum is zero, i.e. one of the two arrays is constant over the jointly applicable subset)."""
    if len(x) == 0 or len(y) == 0:
        return 0.0
    n11 = int(np.sum((x == 1) & (y == 1)))
    n10 = int(np.sum((x == 1) & (y == 0)))
    n01 = int(np.sum((x == 0) & (y == 1)))
    n00 = int(np.sum((x == 0) & (y == 0)))
    # Cast the 4-way product to float before sqrt: on large populations the
    # product is a Python int, and newer NumPy ufuncs refuse np.sqrt(int)
    # ("loop of ufunc does not support argument 0 of type int").
    product = float((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    if product <= 0.0:
        return 0.0
    denom = float(np.sqrt(product))
    if denom == 0.0:
        return 0.0
    return float((n11 * n00 - n10 * n01) / denom)


def chi2_pvalue(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Chi-squared independence test p-value for a 2x2 contingency table, with Yates' continuity correction as applied by
    scipy.stats.chi2_contingency (correction=True, its default for 2x2 tables).

    Returns (nan, nan) if the contingency table is degenerate (a row or column sums to zero): an undefined test is
    reported as undefined."""
    if len(x) == 0 or len(y) == 0:
        return float('nan'), float('nan')
    contingency = np.zeros((2, 2))
    contingency[0, 0] = np.sum((x == 1) & (y == 1))
    contingency[0, 1] = np.sum((x == 1) & (y == 0))
    contingency[1, 0] = np.sum((x == 0) & (y == 1))
    contingency[1, 1] = np.sum((x == 0) & (y == 0))
    if np.any(contingency.sum(axis=0) == 0) or np.any(contingency.sum(axis=1) == 0):
        return float('nan'), float('nan')
    try:
        chi2, p, dof, expected = chi2_contingency(contingency, correction=True)
        return float(p), float(chi2)
    except Exception:
        return float('nan'), float('nan')


def co_occurrence_rate(x: np.ndarray, y: np.ndarray) -> float:
    """Fraction of the jointly-applicable population where BOTH are True."""
    if len(x) == 0:
        return 0.0
    return float(np.mean((x == 1) & (y == 1)))


def activation_rate(binary: np.ndarray) -> float:
    """Fraction of the applicable (non-None) population where the heuristic is True."""
    if len(binary) == 0:
        return float('nan')
    return float(np.mean(binary == 1))
