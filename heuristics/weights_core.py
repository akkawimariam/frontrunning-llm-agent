"""
PHASE 2 CORE — CROSS-LABEL CACHE + TRI-STATE SCORING
======================================================
Implements the two foundational pieces every other Phase 2 module (MC
optimizer, objective function, validation harness) is built on top of:

  1. build_cross_label_cache()  — the precompute-and-cache architecture
     locked in during design: runs UnifiedHeuristicChecker.analyze() for
     every entry against ALL 8 labels ONCE, so the MC search loop never
     re-invokes the checker -- it only does cheap array lookups + dot
     products against this cache.

  2. score_entry() / score_batch() — the tri-state-aware confidence score
     formula locked in during design: per-entry denominator (only heuristics
     applicable -- i.e. not None -- for THIS entry under THIS label's
     question set), never a global constant. This is the fix for the old
     pipeline's `max_score = sum(weights.values())` bug, which implicitly
     assumed every heuristic was always applicable.

REQUIRES the patched unified_heuristic_checker.py (with UnifiedHeuristicChecker._num()
coercing string-typed numeric fields -- see label5_typeerror_isolation.py
and the resulting fix). This module does NOT re-guard against that bug;
it assumes the checker itself is now safe to call cross-label.

DESIGN DECISIONS ENCODED HERE (do not alter without re-deriving):

  - Label 2 (suppression)'s temporal_persistence heuristic needs an
    `all_entries` comparison pool. When asking "what would label 2 say
    about entry X" for X of ANY true label, `all_entries` is ALWAYS
    label 2's own real population -- never X's own label's population,
    and never empty. The question temporal_persistence answers is "does
    X look temporally/structurally embedded among genuine suppression
    attacks", which only makes sense against label 2's real entries
    regardless of what X actually is. This was not explicit in the
    checker's own code/docstring and is a Phase-2-specific interpretation
    decision, recorded here for auditability.

  - Cache keys are (entry_index, label) -> overlay_heuristics dict, where
    entry_index is the position of the entry in a single canonical,
    ordered list built once at cache-build time (see build_cross_label_cache).
    Every label's real detection heuristics live in this one scored cache.
"""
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
    """
    One-time precompute: for every entry, run checker.analyze() against
    ALL 8 labels and cache the overlay_heuristics result. This is the
    architecture decision locked in during design -- the MC search loop
    must NEVER call the checker directly; it only reads from this cache.

    Cost: measured at ~6.9 µs/entry-label-pair scoring cost AFTER this
    cache exists (see phase2_diagnostic.py results); the cache-build
    itself is the one-time ~0.09-0.11 ms/analyze()-call cost, extrapolated
    to ~3.2 minutes for the full 212,944-entry dataset in the validated
    diagnostic run. Both costs are paid once here, not per MC iteration.

    Label 2 (suppression) special case: its analyze_label_2 needs
    `all_entries` for temporal_persistence. Per the design decision
    recorded in this module's docstring, this is ALWAYS label 2's own
    real entries, regardless of which label's entry is currently being
    scored -- computed once up front, reused for every call.
    """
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
        # This should be empty on the patched checker. If it's not, STOP --
        # per the project's own "diagnose before fixing" rule, a non-empty
        # errors dict here means there is ANOTHER latent bug of the same
        # class as the label-5 TypeError, on a DIFFERENT label pairing than
        # the one already found and fixed. Silently caching {} for those
        # entries (as this function still does, to avoid crashing the whole
        # build) would corrupt scoring for them exactly the way the
        # original bug did before it was caught -- do not proceed to MC
        # search with a non-empty errors dict without diagnosing it first.
        print(f"  WARNING: {sum(errors.values())} checker exceptions during cache build: {errors}")
        print(f"  This should be EMPTY on the patched checker (see label5_typeerror_isolation.py).")
        print(f"  A non-empty result here indicates a NEW, different bug -- diagnose before using")
        print(f"  this cache for MC search; affected entries currently cache as empty overlay dicts,")
        print(f"  which would silently zero out their score exactly like the original label-5 bug did.")

    if verbose:
        print(f"Cache build complete: {build_stats['n_entries']:,} entries x {len(ALL_LABELS)} labels "
              f"= {build_stats['n_calls']:,} calls in {build_stats['elapsed_seconds']:.1f}s "
              f"(peak memory {build_stats['peak_memory_mb']:.1f} MB)")

    return CrossLabelCache(entries, overlay_cache, true_label_by_index, build_stats)


# =============================================================================
# TRI-STATE-AWARE SCORING (locked design formula)
# =============================================================================

def score_entry(overlay: dict, weights: Dict[str, float]) -> float:
    """
    score(e, L) = [sum of w_L[h] for h in overlay where overlay[h] is True]
                  -----------------------------------------------------------
                  [sum of w_L[h] for h in overlay where overlay[h] is NOT None]

    Per-entry denominator -- only heuristics that were actually applicable
    (non-None) for THIS entry under THIS label's question set. This is the
    fix for the old pipeline's calculate_confidence_score(), which used a
    single global max_score = sum(weights.values()) and could not
    distinguish "heuristic doesn't apply here" from "heuristic applies and
    is false" -- exactly the conflation the project's tri-state design
    principle (Phase 1) forbids.

    If every heuristic in `overlay` is None (entirely N/A for this entry
    under this label), or `overlay` is empty, returns 0.0 -- there is no
    applicable scored signal for this label.
    """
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