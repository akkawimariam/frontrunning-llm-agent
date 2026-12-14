"""Phase 3 analysis: per-label mutual information (MI), Family A cross-check and weight divergence. Combines the statistical
primitives of mi_core.py and the thresholds of mi_criteria.py.

For every one of the 8 labels:

  1. FULL-POPULATION MI: each applicable heuristic vs. the label's own binary membership, over the FULL dataset (all 8
     labels), with the co-occurrence reported and the co-occurrence floor applied.

  2. FAMILY A SECONDARY MI (labels 0, 3, 4 only; label 6 has no victim_details comparison structure): a second MI
     restricted to the Family A population, with a 3-way target (which of {0,3,4} does this entry belong to). It
     answers whether a heuristic discriminates among the labels it is plausible to confuse. Each Family A label gets
     its OWN table.

  3. WEIGHT DIVERGENCE: each heuristic's Phase 2 weight (phase2_full_report.json) is compared with its
     full-population MI, using mi_criteria.is_weight_share_divergent. check_weight_divergence() only CATEGORIZES
     candidate explanations (redundancy via phi, or "needs manual source verification"); it does not claim causation.

  4. FRESHNESS CHECK: every label's activation rates are recomputed from the CrossLabelCache and compared with the
     Phase 1 rates (phase1_empirical_frequency_all_labels.json) via mi_criteria.is_freshness_flagged.

  5. DISCRIMINATOR SENTENCE: a template-generated summary per label for retrieval; see
     generate_discriminator_sentence() for the rule.

The module works on objects that the caller has already loaded; mutual_information.py is the driver script."""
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

# Imported, not redeclared: the label constants are defined once, in weights_core.py and hill_climbing.py.
try:
    from weights_core import ALL_LABELS, LABEL_NAMES, SEARCHABLE_LABELS, GATE_CALIBRATED_LABELS
    from hill_climbing import FAMILY_A
except ImportError:
    # Fallback constants ONLY for testing this module without the Phase 2 modules on the path. They must stay
    # IDENTICAL to weights_core.py / hill_climbing.py.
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
    """Determines the set of heuristic names that appear in overlay_heuristics for this label, by sampling up to
    `sample_size` of the label's own entries, because not every entry is guaranteed to have an identical key set."""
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
            # A name whose value is never True/False/None across the sample is an informational field, not a
            # tri-state heuristic, and does not enter the MI analysis.
            if v is None or isinstance(v, bool):
                names.add(k)
    return sorted(names)


# =============================================================================
# 1. FULL-POPULATION MI (every label, always)
# =============================================================================

def full_population_mi(cache, label: int, heuristic_names: List[str]) -> Dict[str, Any]:
    """For each heuristic in `heuristic_names`, computes MI against this label's own binary membership (is this entry's
    true label == `label`) over the FULL dataset (every entry, every label). Entries where the heuristic is None are
    excluded from that heuristic's own population, never coerced to 0. All values are read from the cache.

    Returns a dict keyed by heuristic name, each entry containing:
      mi, co_occurrence, co_occurring_count, applicable_n, passes_floor, activation_rate_within_label"""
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

        # Activation rate WITHIN this label's own entries only (as Phase 1's corrected frequency), reported
        # next to the MI so that e.g. "100% activation, near-zero MI" is visible in one place.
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
    population only (entries whose true label is in {0,3,4}), against
    the binary target "is this entry's true label == `label`" WITHIN
    that restricted population. This is the sharper, more decision-
    relevant question:
    not "does this heuristic separate Label 0 from everything" (diluted
    by trivially-separable cross-family comparisons, e.g. vs Label 1/2,
    which share no heuristic vocabulary and were never going to be
    confused with Label 0 in the first place), but "does this heuristic
    separate Label 0 from the other two labels it actually shares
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
    """Compares each heuristic's Phase 2 weight SHARE (its weight divided by the sum of this label's weights) with whether
    its full-population MI sits at or below this label's own median MI (mi_criteria.is_weight_share_divergent).

    For every FLAGGED heuristic (high weight, low MI), also checks for redundancy: is there another heuristic with
    non-degenerate MI whose phi-correlation with it is above the redundancy threshold? If so, this is offered as the
    "(b) redundancy" candidate explanation; otherwise the flag is left as "(c) needs manual source verification".

    For every heuristic in the REVERSE direction (high MI, low weight), the same redundancy check is run and reported as a
    note.

    Returns a dict with 'flagged' (list of dicts, high weight / low MI) and 'reverse_notes' (list of dicts, the reverse)."""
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
            # never gated.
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
    """Recomputes each heuristic's within-label activation rate from the current cache and compares it with the rate reported
    by Phase 1. Returns the per-heuristic drift and an overall flag if ANY heuristic exceeds the tolerance.

    `phase1_published_rates_pct` is supplied by the caller (from phase1_empirical_frequency_all_labels.json); this function
    does not read the file itself."""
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
# 6. DISCRIMINATOR SENTENCE (retrieval-ready synthesis)
# =============================================================================

def generate_discriminator_sentence(
    label: int,
    full_pop_mi_results: Dict[str, Any],
    family_a_results: Optional[Dict[str, Any]],
    weight_divergence: Dict[str, Any],
    tautological_heuristics: Optional[List[str]] = None,
) -> str:
    """Generates a single retrieval-ready sentence per label by a FIXED rule:

      1. Pick the top-ranked heuristic by MI among those that (a) pass the co-occurrence floor and (b) are not in
         `tautological_heuristics` (e.g. Label 3/4's both_target_nft_contract / victim_marketplace_membership, which
         define the label by construction; they get a caveat clause instead). Prefer the FAMILY A secondary MI ranking
         if the label has one; otherwise use the full-population MI.

      2. If the top heuristic IS a tautological one (nothing else clears the floor), name it with the caveat.

      3. Append a weight-divergence clause if any heuristic was flagged for the label (high weight / low MI only; the
         reverse notes stay in the per-label report).

    If no heuristic is eligible, the sentence states that no discriminator was found."""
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

    # A heuristic can pass the floor while having exactly zero MI (e.g. every Label-7 heuristic is True on every
    # applicable entry and structurally N/A elsewhere). Naming it as "primarily distinguishing" the label would
    # be misleading, so the degeneracy is reported explicitly, with any weight-divergence caveat below.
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