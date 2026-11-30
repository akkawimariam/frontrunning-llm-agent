"""
PHASE 3 PRE-REGISTERED CRITERIA
==================================
Unified 8-Label Frontrunning Detection Framework

Every threshold in this module was fixed BEFORE any Phase 3 result was
seen, during design discussion -- the same discipline Phase 2's
go/no-go floors were held to (see phase2_validation.py's module
docstring and phase2_mechanism_and_results_summary.txt's VALIDATION
METHODOLOGY section). Do not adjust these after seeing what a run
produces; if a floor turns out to be wrong, that is itself a finding to
report and discuss, not a number to quietly move.

Every design decision encoded here traces back to an explicit point in
this project's design discussion:

  1. CO_OCCURRENCE_FLOOR_* -- the reliability floor for "top
     discriminator" claims. Chosen to sit well above the ~0.001-0.03%
     co-occurrence levels where the OLD 3-label MI results
     (Phase3_MI_Results_Analysis.txt) had to catch and manually explain
     pure class-imbalance artifacts (e.g. gas_price_higher scoring
     MI=1.000 vs suppression from ~0.000005 co-occurrence;
     insertion_heuristic1_sender_receiver scoring MI=0.375 despite 0%
     activation). A HYBRID floor (percentage OR absolute count,
     whichever is more LENIENT) is used deliberately -- a pure
     percentage floor would be needlessly strict for small labels (e.g.
     Label 5, n=442), while a pure absolute-count floor would let noise
     through for large labels (e.g. Label 1, n=196,691).

  2. WEIGHT_DIVERGENCE_* -- the MI-vs-Phase-2-weight divergence trigger.
     Compares each heuristic's Phase 2 optimized/fixed weight SHARE
     (fraction of that label's total weight mass) against whether its
     MI is below that label's OWN median MI among its applicable
     heuristics -- a within-label RELATIVE threshold rather than one
     global MI cutoff, because MI's absolute scale is not comparable
     across labels of very different size and heuristic-set
     composition (this mirrors the reasoning behind macro-F1 vs
     micro-F1 in Phase 2 -- treating dissimilar-scale things with one
     global number was already rejected once in this project for a
     related reason).

  3. REDUNDANCY_PHI_THRESHOLD -- the phi-coefficient bar for declaring
     two heuristics "co-linear enough that one explains why the other's
     MI looks low despite carrying real Phase 2 weight" (divergence
     conclusion (b)) or "why Phase 2 spent its weight elsewhere instead"
     (the reverse-direction case). 0.7 was chosen as a conventionally
     recognized "strong" correlation bar (matching the qualitative
     bands already used in the old implementation's own
     _interpret_mi_value, which reserved "very strong" for >0.3
     normalized MI -- phi's scale runs to 1.0 and correlates loosely
     with the same intuition, so 0.7 sits at a comparably demanding
     level, not an arbitrarily chosen number).

  4. FRESHNESS_TOLERANCE_PP -- the maximum acceptable drift (in
     percentage points) between Phase 1's originally published
     activation rates and Phase 3's freshly recomputed ones, before a
     label's MI results are flagged as needing investigation before
     being trusted. This operationalizes the freshness-check obligation
     (point 5 of the design discussion) as an actual number rather than
     a vague instruction to "double check."

  5. SIGNIFICANCE_ALPHA -- chi-squared independence-test significance
     level. Kept identical to the old implementation's 0.05 -- nothing
     about the 8-label redesign changes what counts as a statistically
     significant dependency; this is a standard convention, not a
     project-specific judgment call, so there was no reason to revisit
     it.
"""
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
    """
    A claim is eligible for "top discriminator" ranking only if its
    supporting co-occurrence count is AT LEAST the more lenient of the
    two floors (percentage OR fixed count) -- i.e. it must clear
    whichever bar is easier to clear, not harder. This deliberately
    favors NOT losing genuine small-label signal over strict
    uniformity; the floor exists to catch imbalance artifacts (near-
    zero co-occurrence paired with near-total MI), not to punish
    small-n labels for being small.
    """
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
    """
    FLAG for investigation if:
        weight_share > WEIGHT_SHARE_DIVERGENCE_THRESHOLD (10% of the
        label's total weight mass)
        AND
        mi_value <= label_median_mi (AT OR BELOW that label's OWN
        median MI among its applicable heuristics)
        AND
        mi_value < label_max_mi (never flags the label's own top
        performer, even if it happens to be tied at the median in a
        degenerate small-heuristic-set case)

    BUG FOUND AND FIXED DURING SMOKE-TESTING (integration_test.py): the
    original formulation used STRICT "<" against the median. With a
    small heuristic set where several heuristics tie at MI=0.0 (a
    common, EXPECTED case -- Phase 1 already documented "universal
    heuristics" clustering at or near zero MI, see phase1_mechanism_
    and_results_summary.txt), the median itself can BE 0.0, making
    "mi_value < median" vacuously false for every zero-MI heuristic --
    exactly the cases this trigger most needs to catch (a heuristic
    with real, substantial Phase 2 weight but zero independent
    discriminative power). Caught by a synthetic test with a heuristic
    at 50% weight share and MI=0.0 in a 3-heuristic label, which failed
    to flag under the original "<" formulation. Fixed to "<=" against
    the median, guarded by an explicit "never flag the actual maximum"
    condition so a label with only one or two distinct MI values (e.g.
    one real discriminator at MI=1.0, everything else genuinely at 0.0)
    doesn't have its own top performer accidentally self-flagged by the
    <=-against-median relaxation.

    This is the "high weight, low MI" direction -- the more concerning
    one, since it means Phase 2 leaned heavily on a heuristic that a
    univariate statistic can't explain on its own (legitimate
    complementary/interaction signal, OR a measurement inconsistency
    worth checking -- see phase3_criteria's module docstring, point 2,
    and phase3_analysis.py's investigate_divergence for the three
    allowed verified conclusions).

    The REVERSE direction (high MI, low weight) is not gated by this
    function at all -- it is always reported (see
    phase3_analysis.reverse_divergence_note), never investigation-
    triggering, since ordinary redundancy with a co-linear heuristic is
    the expected, mundane explanation and does not need the same
    evidentiary bar to state.
    """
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
    """
    Returns True if the freshly recomputed activation rate differs from
    Phase 1's originally published rate by more than the tolerance --
    meaning Phase 3's MI results for that heuristic/label should NOT be
    trusted until the discrepancy is traced to a specific cause (dataset
    realignment, a Phase 1/2 exclusion applied inconsistently -- e.g.
    the ngram_match_95pct / Label 0 removal noted in the decision log --
    or a genuine bug), per this project's standing "trace every
    non-obvious result to a verified cause" discipline.

    NaN-safe: if either rate is NaN (heuristic 100% N/A, no applicable
    entries), returns False -- a fully-N/A heuristic has no rate to
    drift, and comparing NaN to NaN would otherwise always flag.
    """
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


# -----------------------------------------------------------------------
# 4g/4h-INHERITED (from project_decision_log_and_onboarding.txt) --
# NOT redefined here, only referenced: Phase 3 imports FAMILY_A and
# SEARCHABLE_LABELS directly from phase2_core.py
# / phase2_mc_optimizer.py rather than redeclaring them, per this
# project's standing rule that finalized structural facts (Family A
# membership, which labels were searchable) are declared exactly once
# and imported everywhere else, never duplicated with a chance to drift.
# See phase3_analysis.py's imports.
# -----------------------------------------------------------------------
