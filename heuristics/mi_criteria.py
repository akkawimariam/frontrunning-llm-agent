"""Phase 3 criteria. Every threshold in this module was fixed BEFORE any Phase 3 result was seen.

  1. CO_OCCURRENCE_FLOOR_*: the reliability floor for "top discriminator" claims, well above the ~0.001-0.03%
     co-occurrence at which a class imbalance alone can produce a high normalized MI. A HYBRID floor (percentage OR
     absolute count, whichever is more LENIENT) is used: a percentage alone would be too strict for small labels
     (label 5, n=442), and an absolute count alone would let noise through for large labels (label 1, n=196,691).

  2. WEIGHT_DIVERGENCE_*: the trigger for a divergence between MI and Phase 2 weight. Compares each heuristic's weight
     SHARE (fraction of the label's total weight) with whether its MI is at or below the label's OWN median MI. The
     threshold is relative to the label because the absolute scale of MI is not comparable across labels of very
     different size and heuristic set.

  3. REDUNDANCY_PHI_THRESHOLD: the phi coefficient above which two heuristics are treated as redundant, which explains
     a low MI despite a high weight, or a low weight despite a high MI. 0.7 is a conventional bar for a strong
     correlation.

  4. FRESHNESS_TOLERANCE_PP: the maximum drift (in percentage points) between the activation rates reported by Phase 1
     and those recomputed by Phase 3, before a label's MI results are flagged for investigation.

  5. SIGNIFICANCE_ALPHA: significance level of the chi-squared independence test (0.05)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from typing import Dict, List

# -----------------------------------------------------------------------
# 1. CO-OCCURRENCE FLOOR (eligibility for "top discriminator" claims)
# -----------------------------------------------------------------------
CO_OCCURRENCE_FLOOR_PCT = 0.005       # 0.5% of the applicable population
CO_OCCURRENCE_FLOOR_ABS_COUNT = 5     # OR 5 entries, whichever is MORE LENIENT


def co_occurrence_floor_count(applicable_n: int) -> int:
    """
    Returns the actual entry-count floor for a given applicable
    population size -- the LOWER (more lenient) of the two candidate
    floors, per the hybrid design above.
    """
    pct_floor = applicable_n * CO_OCCURRENCE_FLOOR_PCT
    return int(min(pct_floor, CO_OCCURRENCE_FLOOR_ABS_COUNT)) if applicable_n > 0 else 0


def passes_co_occurrence_floor(co_occurring_count: int, applicable_n: int) -> bool:
    """A claim is eligible for "top discriminator" ranking only if its supporting co-occurrence count reaches the more lenient
    of the two floors (percentage OR fixed count). The floor exists to catch imbalance artifacts (near-zero co-occurrence
    paired with a high MI), not to exclude small labels."""
    if applicable_n <= 0:
        return False
    floor = co_occurrence_floor_count(applicable_n)
    return co_occurring_count >= floor


# -----------------------------------------------------------------------
# 2. MI-VS-PHASE-2-WEIGHT DIVERGENCE TRIGGER
# -----------------------------------------------------------------------
WEIGHT_SHARE_DIVERGENCE_THRESHOLD = 0.10   # >10% of that label's weight mass


def is_weight_share_divergent(weight_share: float, mi_value: float, label_median_mi: float,
                               label_max_mi: float = None) -> bool:
    """FLAG for investigation if:
        weight_share > WEIGHT_SHARE_DIVERGENCE_THRESHOLD (10% of the label's total weight)
        AND
        mi_value <= label_median_mi (AT OR BELOW the label's OWN median MI among its applicable heuristics)
        AND
        mi_value < label_max_mi (never flags the label's own top performer)

    "<=" is used against the median because in a small heuristic set several heuristics can tie at MI = 0.0, so that the
    median itself is 0.0; a strict "<" would then miss exactly the heuristics this trigger must catch (a substantial weight
    but no independent discriminative power). The condition on the maximum prevents the top performer from being flagged.

    This is the "high weight, low MI" direction: Phase 2 relied on a heuristic that a univariate statistic cannot explain on its
    own (a complementary/interaction signal, or a measurement inconsistency; see mi_analysis.check_weight_divergence).

    The REVERSE direction (high MI, low weight) is not gated here; it is always reported as a note (see
    'reverse_notes' of mi_analysis.check_weight_divergence), since redundancy with a correlated heuristic is the expected explanation."""
    if weight_share <= WEIGHT_SHARE_DIVERGENCE_THRESHOLD:
        return False
    if mi_value > label_median_mi:
        return False
    if label_max_mi is not None and mi_value >= label_max_mi:
        return False  # never self-flag the label's own top-MI heuristic
    return True


# -----------------------------------------------------------------------
# 3. REDUNDANCY / CO-LINEARITY THRESHOLD
# -----------------------------------------------------------------------
REDUNDANCY_PHI_THRESHOLD = 0.7


def is_redundant_pair(phi_value: float) -> bool:
    """
    Two heuristics are considered co-linear enough to explain a
    divergence (in either direction) if |phi| exceeds this threshold.
    Sign is not restricted (a strong NEGATIVE phi is just as much
    "the same information, inverted" as a strong positive one, for the
    purpose of explaining why one heuristic's standalone MI understates
    its practical role).
    """
    return abs(phi_value) > REDUNDANCY_PHI_THRESHOLD


# -----------------------------------------------------------------------
# 4. FRESHNESS CHECK TOLERANCE
# -----------------------------------------------------------------------
FRESHNESS_TOLERANCE_PP = 1.0   # percentage points


def is_freshness_flagged(phase1_rate_pct: float, phase3_recomputed_rate_pct: float) -> bool:
    """Returns True if the recomputed activation rate differs from the rate reported by Phase 1 by more than the tolerance. The MI
    results of that heuristic/label should then NOT be used until the cause of the difference is found.

    NaN-safe: if either rate is NaN (heuristic 100% N/A, no applicable entries), returns False."""
    if phase1_rate_pct != phase1_rate_pct or phase3_recomputed_rate_pct != phase3_recomputed_rate_pct:
        return False
    return abs(phase1_rate_pct - phase3_recomputed_rate_pct) > FRESHNESS_TOLERANCE_PP


# -----------------------------------------------------------------------
# 5. CHI-SQUARED SIGNIFICANCE LEVEL
# -----------------------------------------------------------------------
SIGNIFICANCE_ALPHA = 0.05


def is_significant(p_value: float) -> bool:
    """True chi-squared independence-test significance at the standard 0.05 level."""
    if p_value != p_value:  # NaN check
        return False
    return p_value < SIGNIFICANCE_ALPHA


# FAMILY_A and SEARCHABLE_LABELS are not redefined here; they are imported from hill_climbing.py and weights_core.py
# (see the imports of mi_analysis.py).
