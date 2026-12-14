"""Phase 2 core: cross-label cache and tri-state scoring. Used by all other Phase 2 modules.

  1. build_cross_label_cache(): runs UnifiedHeuristicChecker.analyze() for every entry against ALL 8 labels ONCE, so
     that the weight search never calls the checker again; it only reads this cache.

  2. Scoring functions: the tri-state confidence score uses a per-entry denominator (only the heuristics applicable,
     i.e. not None, for THIS entry under THIS label), never a global constant.

Design decisions:

  - The temporal_persistence heuristic of label 2 (suppression) needs an `all_entries` comparison pool. For an entry
    of ANY true label, this pool is ALWAYS label 2's own population: the heuristic asks whether the entry looks
    embedded among genuine suppression attacks, which only makes sense against label 2's entries.

  - Cache keys are (entry_index, label) -> overlay_heuristics dict, where entry_index is the position of the entry in
    a single ordered list built once (see build_cross_label_cache)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import time
import tracemalloc
from typing import Dict, List, Tuple, Any


ALL_LABELS = [0, 1, 2, 3, 4, 5, 6, 7]
LABEL_NAMES = {
    0: 'displacement', 1: 'insertion', 2: 'suppression',
    3: 'nft_mint_sniping', 4: 'nft_buy_displacement',
    5: 'nft_auction_reactive_overbid',
    6: 'liquidation_oracle_displacement', 7: 'liquidation_atomic_sandwich',
}

# Every label participates in the same weighted MC search and validation.
SEARCHABLE_LABELS = list(ALL_LABELS)
# Retained as an empty compatibility constant for existing imports.
GATE_CALIBRATED_LABELS = []


class CrossLabelCache:
    """
    Holds the precomputed tri-state scored heuristics for every
    (entry, label) pair, plus the canonical entry list and per-label index
    lists needed for stratified sampling during MC search.
    """

    def __init__(self, entries: List[dict],
                 overlay_cache: Dict[Tuple[int, int], dict],
                 true_label_by_index: List[Any], build_stats: dict):
        self.entries = entries                          # canonical ordered entry list
        self.overlay_cache = overlay_cache               # (entry_idx, label) -> overlay dict
        self.true_label_by_index = true_label_by_index   # entry_idx -> true label (or None)
        self.build_stats = build_stats

        self.indices_by_true_label: Dict[Any, List[int]] = {}
        for idx, lbl in enumerate(true_label_by_index):
            self.indices_by_true_label.setdefault(lbl, []).append(idx)

    def n_entries(self) -> int:
        return len(self.entries)

    def get_overlay(self, entry_idx: int, label: int) -> dict:
        return self.overlay_cache.get((entry_idx, label), {})

    def indices_for_label(self, label) -> List[int]:
        return self.indices_by_true_label.get(label, [])


def build_cross_label_cache(entries: List[dict], checker, verbose: bool = True,
                             progress_every: int = 25000) -> CrossLabelCache:
    """One-time precompute: for every entry, run checker.analyze() against ALL 8 labels and cache the overlay_heuristics
    result. The weight search must NEVER call the checker directly; it only reads from this cache. Building the cache
    takes a few minutes for the full dataset.

    Label 2 (suppression): analyze_label_2 needs `all_entries` for temporal_persistence. This is ALWAYS label 2's own
    entries, whichever entry is being scored (see the module docstring)."""
    t0 = time.perf_counter()
    tracemalloc.start()

    true_label_by_index = [e.get('label') for e in entries]

    # Label 2's comparison pool is fixed: its own real entries, used for
    # every temporal_persistence call regardless of which entry is being
    # scored against label 2's question set.
    label_2_pool = [e for e in entries if e.get('label') == 2]

    overlay_cache: Dict[Tuple[int, int], dict] = {}
    errors = {}

    for i, entry in enumerate(entries):
        for lbl in ALL_LABELS:
            try:
                if lbl == 2:
                    result = checker.analyze(entry, label=lbl, all_entries=label_2_pool)
                else:
                    result = checker.analyze(entry, label=lbl)
                overlay_cache[(i, lbl)] = result.get('overlay_heuristics', {})
            except Exception as e:
                key = f"{lbl}:{type(e).__name__}"
                errors[key] = errors.get(key, 0) + 1
                overlay_cache[(i, lbl)] = {}

        if verbose and (i + 1) % progress_every == 0:
            print(f"  ...{i + 1:,}/{len(entries):,} entries cached")

    t1 = time.perf_counter()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    build_stats = {
        'n_entries': len(entries),
        'n_calls': len(entries) * len(ALL_LABELS),
        'elapsed_seconds': t1 - t0,
        'peak_memory_mb': peak_mem / 1e6,
        'errors': errors,
    }

    if errors:
        # This should be empty. A non-empty errors dict means that the checker failed on some entry/label pair; {} is
        # cached for those entries so that the build can finish, which would distort their scores. Do not start the
        # weight search before the cause is found.
        print(f"  WARNING: {sum(errors.values())} checker exceptions during cache build: {errors}")
        print(f"  This should be EMPTY.")
        print(f"  A non-empty result here indicates a bug in a heuristic -- diagnose before using")
        print(f"  this cache for MC search; affected entries currently cache as empty overlay dicts,")
        print(f"  which would silently zero out their score.")

    if verbose:
        print(f"Cache build complete: {build_stats['n_entries']:,} entries x {len(ALL_LABELS)} labels "
              f"= {build_stats['n_calls']:,} calls in {build_stats['elapsed_seconds']:.1f}s "
              f"(peak memory {build_stats['peak_memory_mb']:.1f} MB)")

    return CrossLabelCache(entries, overlay_cache, true_label_by_index, build_stats)


# =============================================================================
# TRI-STATE-AWARE SCORING
# =============================================================================

def score_entry(overlay: dict, weights: Dict[str, float]) -> float:
    """score(e, L) = [sum of w_L[h] for h in overlay where overlay[h] is True]
                  -----------------------------------------------------------
                  [sum of w_L[h] for h in overlay where overlay[h] is NOT None]

    Per-entry denominator: only the heuristics applicable (non-None) for THIS entry under THIS label. A global
    denominator could not distinguish "does not apply here" from "applies and is false".

    If every heuristic in `overlay` is None, or `overlay` is empty, returns 0.0 (no applicable signal for this label)."""
    numerator = 0.0
    denominator = 0.0
    for h, val in overlay.items():
        if val is None:
            continue
        w = weights.get(h, 0.0)
        denominator += w
        if val is True:
            numerator += w
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def score_one_label(cache: 'CrossLabelCache', entry_idx: int, label: int,
                     weights: Dict[str, float]) -> float:
    """
    Scores every label through the same weighted overlay formula.
    """
    return score_entry(cache.get_overlay(entry_idx, label), weights)


def score_batch(cache: CrossLabelCache, entry_indices: List[int], label: int,
                 weights: Dict[str, float]) -> List[float]:
    """Score a list of entries (by cache index) against one label's weights."""
    return [score_one_label(cache, idx, label, weights) for idx in entry_indices]


def score_all_labels(cache: CrossLabelCache, entry_idx: int,
                      weights_by_label: Dict[int, Dict[str, float]]) -> Dict[int, float]:
    """
    Score ONE entry against ALL 8 labels' current weight vectors. This is
    the joint-scoring primitive the argmax/objective function is built on
    -- every MC evaluation step calls this (or its batched equivalent)
    for every entry in the current search pool.
    """
    return {
        lbl: score_one_label(cache, entry_idx, lbl, weights_by_label.get(lbl, {}))
        for lbl in ALL_LABELS
    }


def argmax_label(scores_by_label: Dict[int, float], abstention_threshold: float = None) -> Any:
    """
    Resolves the joint 8-way (+abstain) decision for one entry's scores.
    Returns the winning label, or None (abstain) if abstention_threshold
    is set and no label's score meets it.
    """
    best_label = max(scores_by_label, key=scores_by_label.get)
    best_score = scores_by_label[best_label]
    if abstention_threshold is not None and best_score < abstention_threshold:
        return None
    return best_label