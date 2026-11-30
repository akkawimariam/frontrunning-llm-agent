"""
PHASE 3 DEPENDENCY MATRICES — WITHIN-LABEL AND CROSS-LABEL
================================================================
Unified 8-Label Frontrunning Detection Framework

Restores and extends the old MI_implmentation.py's full pairwise
heuristic-dependency analysis (analyze_per_attack's matrix +
hierarchical clustering, and analyze_cross_attack's cross-type
dependency search), tri-state-corrected and scaled to 8 labels, per the
explicit design decision in this chat: "measure all relations between
all heuristics within a specific label among each other, AND between
heuristics of different labels."

SCOPE DECISION (revised after catching an error in the original framing --
see cross_attack_type_dependencies' docstring for the full correction):
Cross-label dependencies (B2) use the FULL cross-label cache Phase 2
already built (cache.get_overlay(i, lbl) for any label lbl, regardless
of entry i's own true label) -- NOT scoped to each entry's own true
label. An earlier draft of this module proposed the own-true-label-only
scoping as a cheaper alternative, believing that matched the old code's
approach; on inspection this was both mistaken (the old code actually
computed every heuristic type for every entry unconditionally, with no
true-label gate) and logically broken as a design (since an entry has
exactly one true label, two heuristics from two different labels can
never both be non-None for the same entry under that scoping -- every
cross-label pair would be structurally empty, caught in testing before
ever running on real data). The corrected design costs nothing beyond
what Phase 2 already computed, since the cross-label cache exists
regardless of whether Phase 3 reads from it.

This module still answers every distinct question in scope:

  A. WITHIN-LABEL matrix (every label, all 8): every heuristic in that
     label's own overlay vs. every other heuristic in that SAME label's
     overlay, computed over that label's own real entries. Direct
     restoration of the old analyze_per_attack matrix + clustering,
     tri-state-corrected (pairwise None-exclusion via
     phase3_core.extract_pair_values, never coerced to 0/False).

  B1. FAMILY A SHARED-NAME cross-label dependencies (labels 0,3,4
      only): for heuristic names that are LITERALLY the same string
      across multiple Family A labels' overlays (e.g. different_
      receivers), computes the pairwise relationship between e.g.
      label 0's value of a heuristic and label 3's value of the SAME-
      NAMED heuristic, restricted to entries where BOTH labels' values
      are available for that name (i.e. Family A entries, since only
      Family A entries get scored against multiple Family A labels'
      question sets in the cross-label cache Phase 2 already built).

  B2. CROSS-ATTACK-TYPE dependencies (different heuristic names,
      different labels, no shared vocabulary): direct descendant of the
      old analyze_cross_attack, scoped identically -- built from each
      entry's OWN true-label heuristic values only (not force-scored
      against a foreign label's question set), extended from 3 to 8
      label namespaces.

Depends on: phase3_core.py (statistical primitives),
phase3_analysis.py (collect_heuristic_names, FAMILY_A import).
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import os
import sys


try:
    from scipy.cluster.hierarchy import linkage, fcluster
    _HAVE_SCIPY_CLUSTER = True
except ImportError:
    _HAVE_SCIPY_CLUSTER = False

from mi_core import (
    extract_pair_values, phi_coefficient, chi2_pvalue,
    normalized_mutual_info, co_occurrence_rate, activation_rate,
    extract_single_values,
)
from mi_criteria import is_significant

try:
    from weights_core import ALL_LABELS, LABEL_NAMES
    from hill_climbing import FAMILY_A
except ImportError:
    ALL_LABELS = [0, 1, 2, 3, 4, 5, 6, 7]
    LABEL_NAMES = {
        0: 'displacement', 1: 'insertion', 2: 'suppression',
        3: 'nft_mint_sniping', 4: 'nft_buy_displacement',
        5: 'nft_auction_reactive_overbid',
        6: 'liquidation_oracle_displacement', 7: 'liquidation_atomic_sandwich',
    }
    FAMILY_A = frozenset({0, 3, 4})


# =============================================================================
# A. WITHIN-LABEL FULL PAIRWISE MATRIX (every label, all 8)
# =============================================================================

def within_label_dependency_matrix(cache, label: int, heuristic_names: List[str]) -> Dict[str, Any]:
    """
    Full n_heuristics x n_heuristics pairwise MI/phi/chi2/co-occurrence
    matrix for ONE label, computed over that label's own real entries
    ONLY (mirrors the old analyze_per_attack's population scoping
    exactly) -- restores the old code's within-attack-type dependency
    matrix, corrected for tri-state (None excluded pairwise per
    extract_pair_values, never coerced to 0/False -- the old code's
    `heuristics.get(h, False)` bug is what this specifically fixes).

    Also restores the old code's hierarchical clustering of heuristics
    into "families" by MI distance (1 - MI, average linkage, cut at
    distance 0.5) -- this is the ONE piece I built past without asking
    last round; explicitly re-added here per your instruction.

    Returns a dict with: heuristic_names, activation_rates (per
    heuristic, within this label), mi_matrix, phi_matrix,
    chi2_p_matrix, heuristic_clusters (name -> cluster id),
    dependency_summary (sorted list of every i<j pair with all four
    statistics + significance + co-occurrence + a passes_floor flag),
    n_instances.
    """
    label_indices = cache.indices_for_label(label)
    n_instances = len(label_indices)
    n_heuristics = len(heuristic_names)

    if n_instances == 0 or n_heuristics == 0:
        return {
            'heuristic_names': heuristic_names,
            'activation_rates': {},
            'mi_matrix': [],
            'phi_matrix': [],
            'chi2_p_matrix': [],
            'heuristic_clusters': {},
            'dependency_summary': [],
            'n_instances': n_instances,
        }

    # Pull each heuristic's tri-state values across this label's own
    # entries once, up front -- reused for every pairwise computation
    # rather than re-fetched from the cache per pair.
    values_by_heuristic: Dict[str, List[Optional[bool]]] = {
        h: [cache.get_overlay(i, label).get(h) for i in label_indices]
        for h in heuristic_names
    }

    activation_rates = {}
    for h in heuristic_names:
        binary, _ = extract_single_values(values_by_heuristic[h])
        activation_rates[h] = activation_rate(binary) if len(binary) > 0 else float('nan')

    mi_matrix = np.zeros((n_heuristics, n_heuristics))
    phi_matrix = np.zeros((n_heuristics, n_heuristics))
    chi2_p_matrix = np.zeros((n_heuristics, n_heuristics))
    co_occ_matrix = np.zeros((n_heuristics, n_heuristics))
    applicable_n_matrix = np.zeros((n_heuristics, n_heuristics), dtype=int)

    for i in range(n_heuristics):
        for j in range(n_heuristics):
            if i == j:
                mi_matrix[i, j] = 1.0
                phi_matrix[i, j] = 1.0
                chi2_p_matrix[i, j] = 0.0
                co_occ_matrix[i, j] = activation_rates[heuristic_names[i]] \
                    if activation_rates[heuristic_names[i]] == activation_rates[heuristic_names[i]] else 0.0
                continue
            a_bin, b_bin, _, _ = extract_pair_values(
                values_by_heuristic[heuristic_names[i]],
                values_by_heuristic[heuristic_names[j]],
            )
            if len(a_bin) == 0:
                mi_matrix[i, j] = 0.0
                phi_matrix[i, j] = 0.0
                chi2_p_matrix[i, j] = float('nan')
                co_occ_matrix[i, j] = 0.0
                applicable_n_matrix[i, j] = 0
                continue
            mi_matrix[i, j] = normalized_mutual_info(a_bin, b_bin)
            phi_matrix[i, j] = phi_coefficient(a_bin, b_bin)
            p, _ = chi2_pvalue(a_bin, b_bin)
            chi2_p_matrix[i, j] = p
            co_occ_matrix[i, j] = co_occurrence_rate(a_bin, b_bin)
            applicable_n_matrix[i, j] = len(a_bin)

    # Hierarchical clustering -- restored per instruction. Guard against
    # a degenerate all-identical or all-zero MI matrix, which would make
    # `1 - mi_matrix` a degenerate distance matrix scipy can still
    # cluster but which is not a meaningful clustering (e.g. every
            # saturated detector heuristics, which may be constant -- MI is
    # ~0 for every pair, so "distance" is ~1 everywhere, and clustering
    # would just report everything as maximally dissimilar, which is
    # correct but not interesting; still computed and reported honestly
    # rather than skipped, consistent with this project's "run it and
    # report what comes back" standard).
    heuristic_clusters = {}
    if _HAVE_SCIPY_CLUSTER and n_heuristics > 1:
        try:
            distance = 1 - mi_matrix
            np.fill_diagonal(distance, 0.0)
            # linkage requires a condensed distance matrix or a valid
            # square one; guard against NaN from degenerate pairs by
            # treating NaN distance as maximal (1.0 -- "no relationship
            # measurable").
            distance = np.nan_to_num(distance, nan=1.0)
            linked = linkage(distance[np.triu_indices(n_heuristics, k=1)], method='average')
            clusters = fcluster(linked, t=0.5, criterion='distance')
            heuristic_clusters = {h: int(clusters[i]) for i, h in enumerate(heuristic_names)}
        except Exception as e:
            heuristic_clusters = {'_error': str(e)}

    dependency_summary = []
    for i in range(n_heuristics):
        for j in range(i + 1, n_heuristics):
            dependency_summary.append({
                'heuristic_a': heuristic_names[i],
                'heuristic_b': heuristic_names[j],
                'mutual_information': float(mi_matrix[i, j]),
                'phi_coefficient': float(phi_matrix[i, j]),
                'chi2_p_value': float(chi2_p_matrix[i, j]),
                'significant': is_significant(chi2_p_matrix[i, j]),
                'co_occurrence_rate': float(co_occ_matrix[i, j]),
                'applicable_n': int(applicable_n_matrix[i, j]),
                'activation_a': activation_rates[heuristic_names[i]],
                'activation_b': activation_rates[heuristic_names[j]],
            })
    dependency_summary.sort(key=lambda x: x['mutual_information'], reverse=True)

    return {
        'heuristic_names': heuristic_names,
        'activation_rates': activation_rates,
        'mi_matrix': mi_matrix.tolist(),
        'phi_matrix': phi_matrix.tolist(),
        'chi2_p_matrix': chi2_p_matrix.tolist(),
        'heuristic_clusters': heuristic_clusters,
        'dependency_summary': dependency_summary,
        'n_instances': n_instances,
    }


# =============================================================================
# B1. FAMILY A SHARED-NAME CROSS-LABEL DEPENDENCIES
# =============================================================================

def family_a_shared_name_dependencies(cache, family_labels: List[int] = None) -> Dict[str, Any]:
    """
    For every heuristic NAME shared across 2+ Family A labels (e.g.
    different_receivers appearing in labels 0, 3, 4, AND 6's overlays),
    computes the pairwise relationship between that heuristic's value
    UNDER one label's question set vs. under ANOTHER label's question
    set, for the SAME physical entries -- restricted to Family A's own
    real entries (the population where multiple Family A labels' scores
    actually coexist in the cross-label cache Phase 2 built).

    This answers a genuinely new question the old code had no
    mechanism for: is "the same question" actually answered the same
    way when asked under a different label's context? This is NOT
    guaranteed to be a trivial identity -- Label 2's temporal_
    persistence already has label-specific comparison-pool logic (see
    phase2_core.py's docstring), and it is plausible other heuristics
    have similar context-dependence not yet surfaced. A pair here that
    comes back with LESS than perfect correlation is itself a finding
    worth flagging, not an expected null result.
    """
    if family_labels is None:
        family_labels = sorted(FAMILY_A)

    family_indices = [i for i in range(cache.n_entries())
                       if cache.true_label_by_index[i] in family_labels]
    if not family_indices:
        return {'shared_heuristic_names': [], 'pairs': []}

    # Determine which heuristic names are shared across 2+ family labels.
    names_per_label = {}
    for lbl in family_labels:
        sample_idx = [i for i in family_indices if cache.true_label_by_index[i] == lbl][:50]
        names = set()
        for i in sample_idx:
            for k, v in cache.get_overlay(i, lbl).items():
                if v is None or isinstance(v, bool):
                    names.add(k)
        if not sample_idx:
            # Label may have zero true entries in this restricted set
            # (shouldn't happen for a genuine Family A member, but
            # guarded rather than assumed).
            for i in family_indices[:50]:
                for k, v in cache.get_overlay(i, lbl).items():
                    if v is None or isinstance(v, bool):
                        names.add(k)
        names_per_label[lbl] = names

    name_to_labels: Dict[str, List[int]] = {}
    for lbl, names in names_per_label.items():
        for n in names:
            name_to_labels.setdefault(n, []).append(lbl)
    shared_names = {n: lbls for n, lbls in name_to_labels.items() if len(lbls) >= 2}

    pairs = []
    for name, lbls in shared_names.items():
        lbls = sorted(lbls)
        for a_idx in range(len(lbls)):
            for b_idx in range(a_idx + 1, len(lbls)):
                lbl_a, lbl_b = lbls[a_idx], lbls[b_idx]
                vals_a = [cache.get_overlay(i, lbl_a).get(name) for i in family_indices]
                vals_b = [cache.get_overlay(i, lbl_b).get(name) for i in family_indices]
                a_bin, b_bin, a_none, b_none = extract_pair_values(vals_a, vals_b)
                if len(a_bin) == 0:
                    continue
                mi = normalized_mutual_info(a_bin, b_bin)
                phi = phi_coefficient(a_bin, b_bin)
                p, _ = chi2_pvalue(a_bin, b_bin)
                co_occ = co_occurrence_rate(a_bin, b_bin)
                pairs.append({
                    'heuristic_name': name,
                    'label_a': lbl_a,
                    'label_b': lbl_b,
                    'mutual_information': mi,
                    'phi_coefficient': phi,
                    'chi2_p_value': p,
                    'significant': is_significant(p),
                    'co_occurrence_rate': co_occ,
                    'applicable_n': len(a_bin),
                    'perfectly_consistent': abs(phi) > 0.999,
                    'interpretation': (
                        "Same question, same answer across both labels' contexts."
                        if abs(phi) > 0.999 else
                        "Same heuristic NAME diverges depending on which label's "
                        "context it's asked under -- worth investigating why "
                        "(e.g. a label-specific comparison pool, as with Label 2's "
                        "temporal_persistence)."
                    ),
                })

    pairs.sort(key=lambda x: x['mutual_information'], reverse=True)
    return {'shared_heuristic_names': sorted(shared_names.keys()), 'pairs': pairs}


# =============================================================================
# B2. CROSS-ATTACK-TYPE DEPENDENCIES (no shared vocabulary)
# =============================================================================

def cross_attack_type_dependencies(cache, heuristic_names_by_label: Dict[int, List[str]],
                                    labels: List[int] = None) -> Dict[str, Any]:
    """
    Cross-label heuristic dependencies using the FULL cross-label cache
    -- i.e. cache.get_overlay(i, lbl) for every entry i and every label
    lbl, regardless of i's own true label. This is the CORRECTED scope,
    replacing an earlier draft of this function that mistakenly
    restricted values to each entry's own true-label context only.

    CORRECTION RECORDED HERE FOR AUDITABILITY: the original design
    discussion proposed this as the "cheap" alternative to a "fully
    cross-scored" version, believing the old MI_implmentation.py's
    analyze_cross_attack was scoped to each entry's own true label. On
    re-inspection of the actual old code, this was WRONG -- the old
    checker computed displacement/insertion/suppression heuristics for
    EVERY entry unconditionally, regardless of that entry's true label
    (see UnifiedHeuristicChecker.compute_all_heuristics in
    MI_implmentation.py, which calls all three analyze_*_heuristics
    methods for every entry with no true-label gate at all). Restricting
    to own-true-label-only, as first implemented here, is a DEAD END:
    since every entry has exactly one true label, two heuristics from
    two DIFFERENT labels can never both be non-None for the same entry
    under that scoping, so every cross-label pair comes back
    structurally empty -- caught during testing before this was ever
    run against real data.

    The corrected design uses the full cross-label cache (already built
    by Phase 2's build_cross_label_cache, not new infrastructure) --
    every entry's overlay under every OTHER label's question set is
    read directly via cache.get_overlay(i, lbl), same access pattern
    Phase 2's own score_all_labels already uses for the joint argmax.
    This costs nothing beyond what Phase 2 already computed; the
    earlier "cheap vs expensive" framing was based on a false premise
    (that this required NEW cross-scoring compute) and is superseded by
    this correction.

    Heuristic names are prefixed by label (f"label{lbl}_{h}") to keep
    same-named-but-different-context heuristics distinguishable from
    the Family A shared-name analysis in
    family_a_shared_name_dependencies, which handles the "same name,
    different label" case with its own, more specific interpretation
    logic -- this function is for DIFFERENT names across DIFFERENT
    labels, i.e. no shared vocabulary at all (e.g. Label 1's
    gas_price_gradient vs Label 2's contract_clustering).

    Every entry now legitimately contributes a real (possibly N/A)
    value for EVERY label's question set, so cross-label pairs are
    genuinely populated -- including entries whose true label is
    neither label_a nor label_b, since the cross-label cache scores
    them against both regardless. The applicable_n reported per pair
    reflects exactly how many entries had non-None values for BOTH
    heuristics under their respective label contexts, which is now
    meaningfully large rather than structurally zero.
    """
    if labels is None:
        labels = ALL_LABELS

    n_instances = cache.n_entries()
    all_indices = list(range(n_instances))

    all_names = []
    name_to_label = {}
    for lbl in labels:
        for h in heuristic_names_by_label.get(lbl, []):
            full_name = f"label{lbl}_{h}"
            all_names.append(full_name)
            name_to_label[full_name] = lbl

    # Pull every heuristic's value under its OWN label's question set,
    # for EVERY entry (not just that label's own true entries) -- this
    # is the corrected cross-label-cache read.
    values_by_name: Dict[str, List[Optional[bool]]] = {}
    for lbl in labels:
        for h in heuristic_names_by_label.get(lbl, []):
            full_name = f"label{lbl}_{h}"
            values_by_name[full_name] = [cache.get_overlay(i, lbl).get(h) for i in all_indices]

    cross_dependencies = []
    for a_idx in range(len(all_names)):
        for b_idx in range(a_idx + 1, len(all_names)):
            name_a, name_b = all_names[a_idx], all_names[b_idx]
            lbl_a, lbl_b = name_to_label[name_a], name_to_label[name_b]
            if lbl_a == lbl_b:
                continue  # same-label pairs covered by within_label_dependency_matrix
            a_bin, b_bin, a_none, b_none = extract_pair_values(values_by_name[name_a], values_by_name[name_b])
            if len(a_bin) == 0:
                continue
            mi = normalized_mutual_info(a_bin, b_bin)
            phi = phi_coefficient(a_bin, b_bin)
            co_occ = co_occurrence_rate(a_bin, b_bin)
            cross_dependencies.append({
                'heuristic_a': name_a,
                'heuristic_b': name_b,
                'label_a': lbl_a,
                'label_b': lbl_b,
                'mutual_information': mi,
                'phi_coefficient': phi,
                'co_occurrence_rate': co_occ,
                'applicable_n': len(a_bin),
                'excluded_a_none': a_none,
                'excluded_b_none': b_none,
            })

    cross_dependencies.sort(key=lambda x: x['mutual_information'], reverse=True)
    return {'all_heuristic_names': all_names, 'cross_dependencies': cross_dependencies}
