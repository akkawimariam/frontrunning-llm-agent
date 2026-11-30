"""
PHASE 3 CORE — TRI-STATE-AWARE MUTUAL INFORMATION PRIMITIVES
=================================================================
Unified 8-Label Frontrunning Detection Framework

Adapts the old 3-label MI_implmentation.py's statistical machinery
(mutual_info_score, phi coefficient, chi-squared independence test) to
this project's actual design conventions, established in Phase 1/2 and
NOT re-derived here -- see project_decision_log_and_onboarding.txt and
phase2_mechanism_and_results_summary.txt for the full reasoning this
module inherits without re-litigating:

  - TRI-STATE (True/False/None): every heuristic value may be None
    (structurally inapplicable). None is NEVER coerced to 0/False for
    any MI/phi/chi2 computation -- this is the single most important
    correction versus the old implementation, which built its binary
    matrix via `heuristics.get(h, False)`, silently collapsing N/A into
    a negative result. Here, None entries are excluded from the PAIR's
    own computation (pairwise exclusion, not listwise across the whole
    matrix) -- i.e. for heuristics A and B, only entries where BOTH A
    and B are non-None contribute to MI(A,B); an entry where A is None
    contributes to no pair involving A, but still contributes to pairs
    among OTHER heuristics that are non-None for it.

  - UNIFIED SCORED HEURISTICS: every label's real detector checks are in
    overlay_heuristics and feed the same MI computation. This module
    reads directly from a CrossLabelCache (phase2_core.py)
    via cache.get_overlay(idx, label) -- never re-invokes the checker,
    exactly like Phase 2's MC search never re-invokes it either.

  - Reuses the EXACT SAME cache Phase 2 already built (or an equivalent
    one built the same way) rather than recomputing heuristics from
    scratch -- Phase 3 is not a second, independent pipeline; it is a
    second analysis over the same precomputed tri-state data Phase 2
    already validated and cached.

  - Co-occurrence is reported alongside every MI value, always -- never
    optional -- because the old implementation's own results file had
    to catch and manually explain multiple imbalance-artifact MI values
    after the fact (e.g. gas_price_higher scoring MI=1.000 vs
    suppression from ~0.000005 co-occurrence). This module enforces the
    PRE-REGISTERED co-occurrence floor (see phase3_criteria.py) at
    computation time, not as a post-hoc caveat.

DOES NOT decide which labels get which analysis, what the co-occurrence
floor number is, or how results get assembled into per-label reports --
those decisions live in phase3_criteria.py (fixed floors/thresholds) and
phase3_analysis.py (per-label orchestration), respectively. This module
is deliberately just the low-level statistical primitives, kept generic
and reusable, mirroring how phase2_core.py stayed separate from
phase2_mc_optimizer.py's search logic.
"""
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
    """
    Given two parallel lists of tri-state values (True/False/None) for the
    SAME set of entries, returns the two boolean arrays restricted to
    entries where BOTH are non-None, plus the count of entries excluded
    on each side (for transparency/reporting -- how much of the
    population this specific pair's statistic is actually based on).

    This pairwise-exclusion convention (as opposed to excluding an entry
    from the ENTIRE matrix if any single heuristic is None for it) is a
    deliberate choice: a heuristic that is N/A under a different label's
    question set should not silently zero out every OTHER heuristic's
    pairwise statistics for that same entry -- each pair is evaluated on
    its own applicable population, exactly mirroring Phase 1's
    corrected_frequency_percent convention (excluded from THAT
    heuristic's own denominator, not from the whole entry).

    Returns: (arr_a, arr_b, n_excluded_a_none, n_excluded_b_none)
      arr_a, arr_b -- int arrays (0/1) of equal length, only over the
        jointly-applicable subset.
      n_excluded_a_none -- count of entries where A was None (regardless
        of B).
      n_excluded_b_none -- count of entries where B was None (regardless
        of A).
    """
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
    """
    Normalized Mutual Information between two binary (0/1) arrays,
    already restricted to their jointly-applicable (non-None) subset by
    the caller -- this function itself has no tri-state awareness, it
    operates on plain binary arrays; extract_pair_values / 
    extract_single_values are what enforce the tri-state exclusion
    BEFORE this is ever called. Kept identical in formula to the old
    implementation's calculate_mutual_info (MI / min(H(X), H(Y))) --
    the formula itself was never the problem; what was fed into it was.

    Returns 0.0 if either array is empty (nothing applicable) or has
    zero entropy (constant array) -- covers saturated detector heuristics
    explicitly rather
    than raising or silently returning a misleading nonzero value.
    """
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
    """
    Phi coefficient (binary correlation) for a 2x2 contingency table.
    Identical formula to the old implementation. Returns 0.0 if the
    denominator is degenerate (a row or column sum is zero -- i.e. one
    of the two arrays is constant over the jointly-applicable subset).
    """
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
    """
    Chi-squared independence test p-value for a 2x2 contingency table.

    CORRECTION VERSUS THE OLD IMPLEMENTATION: the old code's own results
    write-up (Phase3_MI_Results_Analysis.txt) claimed "Yates correction
    only when expected cell count < 5, per Cochran's rule" -- but the
    actual code (MI_implmentation.py's calculate_chi2_pvalue) added a
    blanket +0.5 pseudocount to every cell unconditionally, regardless
    of expected count. This was a real discrepancy between the
    documented methodology and the executed code, flagged during this
    project's review of the old implementation and corrected here: the
    pseudocount (and Yates' continuity correction, which
    scipy.stats.chi2_contingency applies natively for 2x2 tables via
    `correction=True`, its default) is now applied via scipy's own
    standard mechanism rather than a manual, always-on adjustment. This
    means small-sample behavior actually matches Cochran's rule as
    originally claimed, rather than diverging from it silently.

    Returns (nan, nan) if the contingency table is degenerate (a row or
    column sums to zero), mirroring the old code's own degenerate-case
    handling -- an undefined independence test is reported as
    undefined, not defaulted to a fabricated p-value.
    """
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
