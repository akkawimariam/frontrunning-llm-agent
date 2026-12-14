"""Phase 3 dependency matrices: pairwise relations between heuristics, within a label and across labels.

Cross-label dependencies use the FULL cross-label cache of Phase 2 (cache.get_overlay(i, lbl) for any label lbl, regardless
of the entry's own true label). An entry has exactly one true label, so restricting the values to it would leave every
cross-label pair empty.

  A. WITHIN-LABEL matrix (all 8 labels): every heuristic in the label's overlay vs. every other heuristic in the SAME
     overlay, over the label's own entries (pairwise None-exclusion via mi_core.extract_pair_values, never coerced to
     0/False), with hierarchical clustering.

  B1. FAMILY A SHARED-NAME dependencies (labels 0,3,4 only): for heuristic names that occur in several Family A
      overlays, the relationship between e.g. label 0's value and label 3's value of the SAME-NAMED heuristic, restricted
      to Family A entries where BOTH values are available.

  B2. CROSS-ATTACK-TYPE dependencies (different heuristic names, different labels), over all 8 labels.

Depends on mi_core.py (statistical primitives) and mi_analysis.py (collect_heuristic_names)."""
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
    """Full n_heuristics x n_heuristics pairwise MI/phi/chi2/co-occurrence matrix for ONE label, over that label's own entries
    ONLY (None excluded pairwise per extract_pair_values, never coerced to 0/False).

    Also clusters the heuristics hierarchically by MI distance (1 - MI, average linkage, cut at distance 0.5).

    Returns a dict with: heuristic_names, activation_rates (per heuristic, within this label), mi_matrix, phi_matrix,
    chi2_p_matrix, heuristic_clusters (name -> cluster id), dependency_summary (sorted list of every i<j pair with all four
    statistics + significance + co-occurrence + a passes_floor flag), n_instances."""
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

    # Hierarchical clustering. With saturated (constant) heuristics MI is ~0 for every pair, so every distance is ~1 and
    # all heuristics come out as maximally dissimilar; this is computed and reported like any other case.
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
    """For every heuristic NAME shared across 2+ Family A labels (labels 0, 3, 4), computes the pairwise relationship between
    that heuristic's value UNDER one label's question set and under ANOTHER label's, for the SAME entries, restricted to Family
    A's own entries.

    It shows whether "the same question" gets the same answer under a different label's context. This is not guaranteed, as a
    heuristic can depend on the label's context (e.g. the comparison pool of temporal_persistence, see weights_core.py), so a
    correlation below 1 is a finding."""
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
    """Cross-label heuristic dependencies using the FULL cross-label cache: cache.get_overlay(i, lbl) for every entry i and every
    label lbl, regardless of i's own true label. An entry has exactly one true label, so two heuristics of two DIFFERENT labels
    could never both be non-None if only the entry's own label were used.

    Heuristic names are prefixed by label (f"label{lbl}_{h}") to keep them apart from the shared-name analysis in
    family_a_shared_name_dependencies; this function covers DIFFERENT names across DIFFERENT labels (e.g. Label 1's
    gas_price_gradient vs Label 2's contract_clustering).

    Every entry contributes a (possibly N/A) value for EVERY label's question set, including entries whose true label is neither
    label_a nor label_b. The applicable_n of a pair is the number of entries with non-None values for BOTH heuristics."""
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
