"""
PHASE 3 ANALYSIS — PER-LABEL MI, FAMILY-A CROSS-CHECK, WEIGHT DIVERGENCE
============================================================================
Unified 8-Label Frontrunning Detection Framework

Orchestrates phase3_core.py's statistical primitives and
phase3_criteria.py's pre-registered thresholds into the actual per-label
analysis this project's design discussion settled on. Every design
decision enacted here was explicitly agreed before this file was written
-- this module does not make new design calls, it implements agreed ones.
See project_decision_log_and_onboarding.txt and this chat's design
discussion for the full reasoning; only brief pointers are repeated here.

WHAT EVERY LABEL GETS (no exceptions -- explicitly decided: labels 5/6/7
are NOT skipped or replaced by a placeholder just because Phase 1 found
zero within-label variance; that finding is verified FRESH here, not
inherited on faith, and the full MI machinery is run and honestly
reported for every one of the 8 labels):

  1. FULL-POPULATION MI: each applicable heuristic vs. that label's own
     binary membership, computed over the FULL dataset (all 8 labels),
     with co-occurrence reported and the pre-registered floor applied.

  2. FAMILY A SECONDARY MI (labels 0, 3, 4 only -- Label 6 was removed
     from Family A because it has no victim_details comparison structure):
     a second MI computation restricted to the Family A population only
     (a 3-way categorical target: which of {0,3,4} does this entry
     actually belong to), answering "does this heuristic discriminate
     within the population it's actually plausible to confuse this label
     with" -- NOT a family-level pooled analysis; each Family A label
     still gets its OWN table, individually. Family membership is a
     shared-vocabulary fact used to pick a sharper comparison set,
     never a grouping the labels get folded into.

  3. WEIGHT-DIVERGENCE CROSS-CHECK: each heuristic's Phase 2
     optimized/fixed weight (loaded from the user's real
     phase2_full_report.json) compared against its own full-population
     MI, using phase3_criteria.is_weight_share_divergent. Flagged pairs
     are NOT auto-explained -- investigate_divergence() only CATEGORIZES
     candidate explanations (redundancy check via phi, or "needs manual
     source verification"); it does not claim to have verified
     causation on the user's real data on its own, since that requires
     running against the user's actual dataset, which happens on the
     user's machine per this project's standing workflow (see
     project_decision_log_and_onboarding.txt section 5).

  4. FRESHNESS CHECK: every label's activation rates are recomputed
     here, from the SAME CrossLabelCache Phase 2 already built, and
     compared against Phase 1's originally published rates (supplied by
     the caller from phase1_empirical_frequency_all_labels.json) via
     phase3_criteria.is_freshness_flagged.

  5. DISCRIMINATOR SENTENCE: a template-generated, retrieval-ready
     natural-language summary per label -- see generate_discriminator_
     sentence() docstring for the exact, mechanical rule (not
     hand-written prose).

DOES NOT run against the real 212,944-entry dataset itself -- per this
project's standing workflow, the user runs this on their own machine
against their own file paths and real CrossLabelCache /
phase2_full_report.json. This module is written to be called with
those objects already built.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from typing import Dict, List, Optional, Any, Tuple
from collections import Counter
import numpy as np

from mi_core import (
    extract_pair_values, extract_single_values,
    normalized_mutual_info, phi_coefficient, chi2_pvalue,
    co_occurrence_rate, activation_rate,
)
from mi_criteria import (
    passes_co_occurrence_floor, co_occurrence_floor_count,
    is_weight_share_divergent, is_redundant_pair,
    is_freshness_flagged, is_significant,
)

# Imported, not redeclared -- per this project's standing rule that
# finalized structural facts are declared exactly once (phase2_core.py /
# phase2_mc_optimizer.py) and referenced everywhere else.
# NOTE FOR THE USER: these imports assume phase2_core.py and
# phase2_mc_optimizer.py are on the same path as this file when run.
try:
    from weights_core import ALL_LABELS, LABEL_NAMES, SEARCHABLE_LABELS, GATE_CALIBRATED_LABELS
    from hill_climbing import FAMILY_A
except ImportError:
    # Fallback constants ONLY for standalone review/testing of this
    # module without the full Phase 2 codebase on the path -- these
    # values must stay IDENTICAL to phase2_core.py / phase2_mc_optimizer.py;
    # if either file's definitions ever change, this fallback is stale
    # and must be updated to match, not the other way around.
    ALL_LABELS = [0, 1, 2, 3, 4, 5, 6, 7]
    LABEL_NAMES = {
        0: 'displacement', 1: 'insertion', 2: 'suppression',
        3: 'nft_mint_sniping', 4: 'nft_buy_displacement',
        5: 'nft_auction_reactive_overbid',
        6: 'liquidation_oracle_displacement', 7: 'liquidation_atomic_sandwich',
    }
    SEARCHABLE_LABELS = list(ALL_LABELS)
    GATE_CALIBRATED_LABELS = []  # permanently empty -- all 8 labels are searchable
    FAMILY_A = frozenset({0, 3, 4})


# =============================================================================
# 0. HEURISTIC-NAME UNIVERSE PER LABEL (from the cache, not hardcoded)
# =============================================================================

def collect_heuristic_names(cache, label: int, sample_size: int = 200) -> List[str]:
    """
    Determines the full set of heuristic names that ever appear in
    overlay_heuristics for this label, by sampling across that label's
    own real entries (not just entry 0, unlike the old implementation's
    `all_heuristic_flags[0][attack_type]`, which silently assumed every
    entry has an identical key set -- a fragile assumption this project
    has already found violated in other contexts, e.g. non-boolean
    informational fields occasionally slipping into a dict). Sampling
    across up to `sample_size` real entries of this label is more robust
    than trusting entry 0 alone, at negligible extra cost.
    """
    names = set()
    indices = cache.indices_for_label(label)[:sample_size] if hasattr(cache, 'indices_for_label') else []
    if not indices:
        # Fall back to scanning the whole cache's overlay keys for this
        # label if indices_for_label isn't populated for it (e.g. an
        # unlabeled/candidate pool being scored for RAG purposes rather
        # than a labeled training entry).
        for (idx, lbl) in getattr(cache, 'overlay_cache', {}).keys():
            if lbl == label:
                indices.append(idx)
                if len(indices) >= sample_size:
                    break
    for idx in indices:
        overlay = cache.get_overlay(idx, label)
        for k, v in overlay.items():
            # Guard against the same non-bool informational-field leak
            # already found and fixed in phase1_unified_frequency.py and
            # phase2_core.py's score_entry_gate_based -- a name whose
            # value is never True/False/None across the sample is not a
            # real tri-state heuristic and should not enter the MI
            # analysis at all.
            if v is None or isinstance(v, bool):
                names.add(k)
    return sorted(names)


# =============================================================================
# 1. FULL-POPULATION MI (every label, always)
# =============================================================================

def full_population_mi(cache, label: int, heuristic_names: List[str]) -> Dict[str, Any]:
    """
    For each heuristic in `heuristic_names`, computes MI against this
    label's own binary membership (is this entry's true label == `label`)
    over the FULL dataset (every entry, every label) -- exactly the old
    implementation's per-attack discriminative-score computation, but
    tri-state-correct (heuristic values of None for a given entry are
    excluded from that heuristic's own pairwise population, never
    coerced to 0) and reused via the cache rather than recomputed.

    Returns a dict keyed by heuristic name, each entry containing:
      mi, co_occurrence, co_occurring_count, applicable_n,
      passes_floor, activation_rate_within_label
    """
    all_indices = list(range(cache.n_entries()))
    true_label_is_this = [1 if cache.true_label_by_index[i] == label else 0 for i in all_indices]

    results = {}
    for h in heuristic_names:
        h_values = [cache.get_overlay(i, label).get(h) for i in all_indices]
        h_bin, h_none_count = extract_single_values(h_values)

        # Restrict the label-membership target to the SAME jointly-
        # applicable subset as h_bin (entries where h itself is
        # non-None) -- this is the single-variable analog of
        # extract_pair_values' pairwise exclusion: an entry where h is
        # N/A contributes nothing to h's own discriminative-MI
        # computation, regardless of its true label.
        applicable_mask = np.array([v is not None for v in h_values])
        target_bin = np.array([true_label_is_this[i] for i in all_indices])[applicable_mask]

        mi = normalized_mutual_info(h_bin, target_bin)
        co_occ_count = int(np.sum((h_bin == 1) & (target_bin == 1)))
        applicable_n = len(h_bin)
        co_occ_rate = co_occ_count / applicable_n if applicable_n > 0 else 0.0

        # Activation rate WITHIN this label's own true entries only
        # (mirrors Phase 1's own within-label corrected_frequency) --
        # reported alongside the discriminative MI so a reader/agent can
        # immediately see e.g. "100% activation, near-zero MI" (the
        # universal-heuristic case Phase 1 already documented) without
        # cross-referencing a separate file.
        within_label_vals = [cache.get_overlay(i, label).get(h)
                              for i in cache.indices_for_label(label)]
        within_bin, _ = extract_single_values(within_label_vals)
        act_rate = activation_rate(within_bin) if len(within_bin) > 0 else float('nan')

        results[h] = {
            'mi': mi,
            'co_occurrence_rate': co_occ_rate,
            'co_occurring_count': co_occ_count,
            'applicable_n': applicable_n,
            'passes_floor': passes_co_occurrence_floor(co_occ_count, applicable_n),
            'floor_count_used': co_occurrence_floor_count(applicable_n),
            'activation_rate_within_label': act_rate,
        }
    return results


# =============================================================================
# 2. FAMILY A SECONDARY MI (labels 0, 3, 4 only)
# =============================================================================

def family_a_secondary_mi(cache, label: int, heuristic_names: List[str]) -> Optional[Dict[str, Any]]:
    """
    For a Family A label, computes MI restricted to the Family A
    population only (entries whose true label is in {0,3,4,6}), against
    the binary target "is this entry's true label == `label`" WITHIN
    that restricted population. This is the sharper, more decision-
    relevant question this project's design discussion settled on:
    not "does this heuristic separate Label 0 from everything" (diluted
    by trivially-separable cross-family comparisons, e.g. vs Label 1/2,
    which share no heuristic vocabulary and were never going to be
    confused with Label 0 in the first place), but "does this heuristic
    separate Label 0 from the other three labels it actually shares
    overlay heuristic NAMES with."

    Returns None for any label not in FAMILY_A (caller should not
    report a secondary table for those labels at all -- there is no
    "instead" version being silently swapped in, per the earlier
    clarification that non-Family-A labels get full-population MI ONLY,
    not a family-shaped analysis under a different name).
    """
    if label not in FAMILY_A:
        return None

    family_indices = [i for i in range(cache.n_entries())
                       if cache.true_label_by_index[i] in FAMILY_A]
    if not family_indices:
        return None

    true_label_is_this = [1 if cache.true_label_by_index[i] == label else 0 for i in family_indices]

    results = {}
    for h in heuristic_names:
        h_values = [cache.get_overlay(i, label).get(h) for i in family_indices]
        h_bin, _ = extract_single_values(h_values)

        applicable_mask = np.array([v is not None for v in h_values])
        target_bin = np.array(true_label_is_this)[applicable_mask]

        mi = normalized_mutual_info(h_bin, target_bin)
        co_occ_count = int(np.sum((h_bin == 1) & (target_bin == 1)))
        applicable_n = len(h_bin)
        co_occ_rate = co_occ_count / applicable_n if applicable_n > 0 else 0.0

        results[h] = {
            'mi_within_family_a': mi,
            'co_occurrence_rate': co_occ_rate,
            'co_occurring_count': co_occ_count,
            'applicable_n': applicable_n,
            'passes_floor': passes_co_occurrence_floor(co_occ_count, applicable_n),
        }
    return results


# =============================================================================
# 3. WEIGHT-DIVERGENCE CROSS-CHECK
# =============================================================================

def check_weight_divergence(
    label: int,
    full_pop_mi_results: Dict[str, Any],
    phase2_weights: Dict[str, float],
    cache,
) -> Dict[str, Any]:
    """
    Compares each heuristic's Phase 2 weight SHARE (its weight divided
    by the sum of all this label's weights) against whether its
    full-population MI sits below this label's own median MI --
    per phase3_criteria.is_weight_share_divergent.

    For every FLAGGED heuristic (high weight, low MI -- the concerning
    direction), also runs the redundancy check: is there some OTHER
    heuristic h2 (with real, non-degenerate MI) whose phi-correlation
    with h is above the redundancy threshold? If so, this is offered as
    the "(b) redundancy" candidate explanation. If no such partner
    exists, the flag is left as "(c) needs manual source verification"
    -- this module does NOT claim to have verified causation; per the
    project's standing discipline, an unexplained flag is reported as
    unexplained, not silently resolved.

    For every heuristic in the REVERSE direction (high MI, low weight --
    not gated, always reported), the same redundancy check is run and
    reported as a note, not a flag requiring further action.

    Returns a dict with 'flagged' (list of dicts, direction A) and
    'reverse_notes' (list of dicts, direction B).
    """
    mi_values = {h: v['mi'] for h, v in full_pop_mi_results.items()}
    if not mi_values:
        return {'flagged': [], 'reverse_notes': []}

    label_median_mi = float(np.median(list(mi_values.values())))
    label_max_mi = float(np.max(list(mi_values.values())))
    total_weight = sum(phase2_weights.values()) if phase2_weights else 0.0

    flagged = []
    reverse_notes = []

    for h, weight in phase2_weights.items():
        if h not in mi_values:
            continue
        weight_share = (weight / total_weight) if total_weight > 0 else 0.0
        mi_val = mi_values[h]

        if is_weight_share_divergent(weight_share, mi_val, label_median_mi, label_max_mi):
            partner = _find_redundant_partner(cache, label, h, mi_values)
            flagged.append({
                'heuristic': h,
                'weight_share': weight_share,
                'mi': mi_val,
                'label_median_mi': label_median_mi,
                'candidate_explanation': (
                    'redundancy' if partner is not None else 'needs_manual_source_verification'
                ),
                'redundant_partner': partner,
            })
        elif mi_val > label_median_mi and weight_share < 0.10:
            # Reverse direction: high MI, low weight -- always reported,
            # never gated, per the earlier design decision.
            partner = _find_redundant_partner(cache, label, h, mi_values)
            reverse_notes.append({
                'heuristic': h,
                'weight_share': weight_share,
                'mi': mi_val,
                'likely_redundant_partner': partner,
            })

    return {'flagged': flagged, 'reverse_notes': reverse_notes}


def _find_redundant_partner(cache, label: int, h: str, mi_values: Dict[str, float]) -> Optional[Dict[str, Any]]:
    """
    Searches for another heuristic h2 (with non-degenerate MI, i.e. it
    actually carries some discriminative signal itself) whose phi
    correlation with h exceeds the redundancy threshold. Returns the
    first such partner found (name + phi value), or None.

    This is a real, direct computation against the cache's actual
    per-entry values -- NOT an assumption. It runs phi_coefficient on
    h vs every other candidate heuristic for this label, restricted to
    their jointly-applicable subset, exactly as the pairwise MI would
    be computed for a full dependency matrix.
    """
    all_indices = list(range(cache.n_entries()))
    h_values_all = [cache.get_overlay(i, label).get(h) for i in all_indices]

    best_partner = None
    best_phi = 0.0
    for h2, mi2 in mi_values.items():
        if h2 == h or mi2 <= 0:
            continue
        h2_values_all = [cache.get_overlay(i, label).get(h2) for i in all_indices]
        a_bin, b_bin, _, _ = extract_pair_values(h_values_all, h2_values_all)
        if len(a_bin) == 0:
            continue
        phi = phi_coefficient(a_bin, b_bin)
        if is_redundant_pair(phi) and abs(phi) > abs(best_phi):
            best_phi = phi
            best_partner = {'heuristic': h2, 'phi': phi}
    return best_partner


# =============================================================================
# 4. FRESHNESS CHECK
# =============================================================================

def freshness_check(
    label: int,
    heuristic_names: List[str],
    cache,
    phase1_published_rates_pct: Dict[str, float],
) -> Dict[str, Any]:
    """
    Recomputes each heuristic's within-label activation rate FRESH from
    the current cache (never inherited from Phase 1's report file on
    faith) and compares it against the rate Phase 1 originally
    published. Returns per-heuristic drift and an overall flag if ANY
    heuristic exceeds the pre-registered tolerance.

    `phase1_published_rates_pct` must be supplied by the caller (loaded
    from the user's real phase1_empirical_frequency_all_labels.json) --
    this function does not read that file itself, since Phase 3's
    module boundary is deliberately kept to "operate on an
    already-loaded cache and already-loaded comparison data," matching
    phase2_core.py / phase2_validation.py's own separation of concerns
    (load/orchestrate happens in the user-run driver script, not buried
    inside the analysis modules).
    """
    drift_report = {}
    any_flagged = False

    for h in heuristic_names:
        within_label_vals = [cache.get_overlay(i, label).get(h)
                              for i in cache.indices_for_label(label)]
        within_bin, _ = extract_single_values(within_label_vals)
        fresh_rate_pct = activation_rate(within_bin) * 100 if len(within_bin) > 0 else float('nan')
        published_rate_pct = phase1_published_rates_pct.get(h, float('nan'))

        flagged = is_freshness_flagged(published_rate_pct, fresh_rate_pct)
        any_flagged = any_flagged or flagged

        drift_report[h] = {
            'phase1_published_pct': published_rate_pct,
            'phase3_recomputed_pct': fresh_rate_pct,
            'flagged': flagged,
        }

    return {'per_heuristic': drift_report, 'any_flagged': any_flagged}


# =============================================================================
# 5. [REMOVED] GATE-CALIBRATED COHERENCE CHECK
# =============================================================================
# gate_calibrated_coherence_check() was removed entirely following the
# architectural change that eliminated native_gates and made all 8
# labels searchable (GATE_CALIBRATED_LABELS is now permanently empty --
# confirmed in the updated phase2_core.py / phase1_pipeline_summary.txt).
# The check existed to verify a label's MI/weight pattern was
# consistent with being "gate-calibrated" (zero variance, uniform
# weights, no MC search run for it) -- since no label is gate-
# calibrated anymore, every call would deterministically return
# status='not_applicable' for every one of the 8 labels. A check that
# always returns the same non-answer is dead code, not a dormant
# safety net, so it was removed rather than kept for a category that
# no longer exists. If a future architectural change reintroduces a
# gate-calibrated category, reintroduce this function from version
# control rather than resurrecting it speculatively now.


# =============================================================================
# 6. DISCRIMINATOR SENTENCE (retrieval-ready synthesis)
# =============================================================================

def generate_discriminator_sentence(
    label: int,
    full_pop_mi_results: Dict[str, Any],
    family_a_results: Optional[Dict[str, Any]],
    weight_divergence: Dict[str, Any],
    tautological_heuristics: Optional[List[str]] = None,
) -> str:
    """
    Generates a single retrieval-ready sentence per label, via a FIXED,
    mechanical rule (not hand-written per label) -- per this project's
    explicit decision that this needed to be an algorithm, not a
    promise. The rule, in order of precedence:

      1. Pick the top-ranked heuristic by MI among those that (a) pass
         the co-occurrence floor and (b) are not in
         `tautological_heuristics` (Phase-2-confirmed tautological
         heuristics, e.g. Label 3/4's both_target_nft_contract /
         victim_marketplace_membership, are EXCLUDED from being named
         as "the" discriminator here -- they get their own explicit
         caveat clause instead, never presented as a fresh finding).
         Prefer the FAMILY A secondary MI ranking if this label is in
         FAMILY_A and has one (the sharper, decision-relevant ranking);
         fall back to full-population MI otherwise.

      2. If the top heuristic IS a Phase-2-confirmed tautological one
         (i.e. nothing else clears the floor), name it anyway but with
         the explicit tautology caveat rather than silently omitting
         any discriminator claim.

      3. Append a weight-divergence clause if any heuristic was flagged
         for that label (direction A only -- reverse-direction notes
         are informational and omitted from the headline sentence to
         keep it retrieval-concise; they remain available in the full
         per-label report for anyone who wants the detail).

    CHANGED: the previous "gate-calibrated, no discriminator exists"
    branch (gated on coherence['coherent']) was REMOVED along with
    gate_calibrated_coherence_check() -- every label now has real,
    searchable heuristics with genuine (if sometimes near-100%)
    activation, so every label goes through the same MI-ranking logic
    below. A heuristic that happens to show near-zero MI for every
    entry (fully degenerate) will simply fall through to the "no
    eligible discriminator found" fallback message rather than a
    special gate-calibrated sentence -- this is now an honest
    per-heuristic outcome, not a per-label category.
    """
    label_name = str(label)
    tautological_heuristics = tautological_heuristics or []

    # Prefer Family A secondary ranking when available.
    if family_a_results:
        ranking_source = {h: v['mi_within_family_a'] for h, v in family_a_results.items()}
        floor_source = family_a_results
    else:
        ranking_source = {h: v['mi'] for h, v in full_pop_mi_results.items()}
        floor_source = full_pop_mi_results

    eligible = [
        (h, mi) for h, mi in ranking_source.items()
        if floor_source[h]['passes_floor'] and h not in tautological_heuristics
    ]
    eligible.sort(key=lambda x: x[1], reverse=True)

    tautology_clause = ""
    if eligible:
        top_h, top_mi = eligible[0]
    else:
        # Nothing clears the floor without being tautological -- fall
        # back to naming the top tautological heuristic anyway, but
        # flag it explicitly rather than emit an empty discriminator.
        fallback = sorted(ranking_source.items(), key=lambda x: x[1], reverse=True)
        if fallback:
            top_h, top_mi = fallback[0]
            tautology_clause = (
                f" Note: {top_h} is a Phase-2-confirmed tautological gate "
                f"(determines label membership by construction, not "
                f"independently observed behavioral variance) -- see "
                f"Phase 2 summary."
            )
        else:
            return f"Label {label_name}: no eligible discriminator found (insufficient data)."

    # A heuristic can pass the applicability/co-occurrence floor while
    # still having exactly zero MI (e.g. every Label-7 heuristic is True
    # on every applicable entry and structurally N/A elsewhere). Naming
    # an arbitrary zero-MI heuristic as "primarily distinguishing" the
    # label would be mathematically misleading. Report the degeneracy
    # explicitly while preserving any weight-divergence caveat below.
    if top_mi <= 1e-12:
        sentence = (
            f"Label {label_name} has no non-zero standalone MI discriminator "
            f"on its applicable population; its heuristics are structurally "
            f"saturated or otherwise non-varying in this analysis."
        )
        if weight_divergence.get('flagged'):
            names = ', '.join(
                f['heuristic'] for f in weight_divergence['flagged']
            )
            sentence += (
                f" Note: {names} carries substantial optimized weight despite "
                f"zero/near-zero standalone MI -- its value arises from the "
                f"joint scoring context rather than standalone activation "
                f"variance."
            )
        return sentence

    sentence = f"Label {label_name} is primarily distinguished by {top_h} (MI={top_mi:.3f})."
    sentence += tautology_clause

    if weight_divergence.get('flagged'):
        names = ', '.join(f['heuristic'] for f in weight_divergence['flagged'])
        sentence += (
            f" Note: {names} carries substantial optimized weight despite "
            f"comparatively low standalone MI for this label -- see full "
            f"report for the redundancy/verification investigation."
        )

    return sentence