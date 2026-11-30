"""
PHASE 2 VALIDATION HARNESS
============================
Everything needed to go from "the joint MC search runs and converges" to
"these are validated, near-optimal weights, or we know exactly why not."
Implements the validation flow locked in during design:

  1. Stratified train/val/test split (once, fixed, reused everywhere).
  2. penalty_lambda config sweep -- MANDATORY per the design review ("is
     the confusion penalty earning its place, not a free-floating
     hyperparameter"). Sweeps at reduced search budget (fast per-config),
     picks the winner, THEN the winner gets one full-budget run.
  3. Ablation: joint-optimized weights vs. uniform vs. Phase-1-frequency-
     derived, all evaluated identically on held-out val data.
  4. Stratified k-fold cross-validation (mean/std macro_f1 across folds),
     against the floor: CV std < 0.02.
  5. Multi-seed robustness (5 seeds, same config) against: seed std < 0.01.
  6. Robustness-aware local refinement, followed by one held-out TEST
     evaluation after the final weights are frozen.
  7. Independent perturbation robustness (+/-1/2/5/10/20%) against:
     >=90% of trials within +/-1% F1 at the +/-5% level.

Go/no-go floors (locked in during design, stated BEFORE seeing results,
so they can't be retrofit to whatever number comes out):
  - macro_f1 >= 0.90 on held-out test (all 8 labels)
  - per-label f1 >= 0.80 for EVERY label individually
  - CV macro_f1 std < 0.02
  - multi-seed macro_f1 std < 0.01
  - perturbation: >=90% of +/-5% trials within +/-0.01 F1 of baseline
All five floors now apply uniformly to all eight labels.

Depends on: phase2_core.py, phase2_mc_optimizer.py
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import time
import copy
import os
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict
from scipy.stats import spearmanr

from weights_core import CrossLabelCache, ALL_LABELS, LABEL_NAMES, SEARCHABLE_LABELS
from hill_climbing import (
    run_joint_mc_search, evaluate_joint, joint_objective,
    perturb_weights, normalize_weights, FAMILY_A,
)

# =============================================================================
# GO/NO-GO FLOORS (stated before seeing results -- see module docstring)
# =============================================================================
FLOOR_MACRO_F1 = 0.90
FLOOR_PER_LABEL_F1 = 0.80
FLOOR_CV_STD = 0.02
FLOOR_MULTISEED_STD = 0.01
FLOOR_PERTURBATION_PASS_RATE = 0.90
FLOOR_PERTURBATION_F1_TOLERANCE = 0.01


# =============================================================================
# 1. STRATIFIED TRAIN/VAL/TEST SPLIT
# =============================================================================

def stratified_split(cache: CrossLabelCache, val_frac: float = 0.15, test_frac: float = 0.15,
                      seed: int = 42) -> Dict[str, List[int]]:
    """
    Splits the FULL real population (not the capped search pool) into
    train/val/test, stratified per label so every label's proportion is
    preserved in each split. This split is computed ONCE and reused for
    every stage of the harness (sweep, ablation, CV inner-splits, final
    test) so results are always comparable to each other.

    train is what the MC search pool (build_search_pool) draws its
    stratified, capped sample FROM -- val is used for the penalty_lambda
    sweep and ablation comparison -- test is held out untouched until the
    very final evaluation of the winning config.
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for lbl in ALL_LABELS:
        indices = list(cache.indices_for_label(lbl))
        rng.shuffle(indices)
        n = len(indices)
        n_test = max(1, int(n * test_frac)) if n > 0 else 0
        n_val = max(1, int(n * val_frac)) if n > 0 else 0
        test_idx.extend(indices[:n_test])
        val_idx.extend(indices[n_test:n_test + n_val])
        train_idx.extend(indices[n_test + n_val:])

    return {'train': train_idx, 'val': val_idx, 'test': test_idx}


def restrict_cache_pool(cache: CrossLabelCache, allowed_indices: List[int]) -> 'RestrictedPoolCache':
    """
    Wraps a CrossLabelCache so build_search_pool / indices_for_label only
    ever draw from `allowed_indices` (e.g. the train split) -- without
    duplicating the underlying overlay/gate cache data, which stays
    shared and read-only.
    """
    return RestrictedPoolCache(cache, allowed_indices)


class RestrictedPoolCache:
    """Thin wrapper restricting indices_for_label to a fixed index subset."""

    def __init__(self, base_cache: CrossLabelCache, allowed_indices: List[int]):
        self._base = base_cache
        self._allowed = set(allowed_indices)
        self.true_label_by_index = base_cache.true_label_by_index
        self._restricted_by_label: Dict[Any, List[int]] = {}
        for lbl in ALL_LABELS:
            self._restricted_by_label[lbl] = [
                idx for idx in base_cache.indices_for_label(lbl) if idx in self._allowed
            ]

    def get_overlay(self, entry_idx, label):
        return self._base.get_overlay(entry_idx, label)

    def indices_for_label(self, label):
        return self._restricted_by_label.get(label, [])

    def n_entries(self):
        return len(self._allowed)


# =============================================================================
# 2. penalty_lambda CONFIG SWEEP
# =============================================================================

def run_penalty_lambda_sweep(cache: CrossLabelCache, base_weights_by_label: Dict[int, Dict[str, float]],
                              split: Dict[str, List[int]],
                              lambda_values: List[float] = (0.0, 0.5, 1.0, 2.0),
                              per_label_cap: int = 500,
                              n_restarts: int = 2,
                              max_iterations: int = 15,
                              samples_per_iteration: int = 800,
                              seed: int = 42,
                              verbose: bool = True) -> Dict[str, Any]:
    """
    MANDATORY sweep (per design review): confirms the confusion penalty
    term earns its place rather than being an arbitrary hyperparameter.
    lambda=0.0 is the critical baseline -- if it scores as well as
    lambda>0 on Family A confusion specifically, the penalty term isn't
    contributing and that needs to be reported honestly, not hidden.

    Runs at REDUCED search budget (per_label_cap=500 not 1000,
    n_restarts=2 not 5, max_iterations=15 not 30) so the sweep itself is
    tractable -- this is a config-SELECTION step, not the final validated
    run. The winning lambda then gets one FULL-budget run afterward (see
    run_final_validated_search).

    Trains on the `train` split's stratified search pool, evaluates each
    candidate on the UNTOUCHED `val` split (full val population, not
    capped) -- val is never used for weight search itself, only for
    picking lambda and later for the ablation comparison, keeping test
    fully held out for the very last step.
    """
    train_cache = restrict_cache_pool(cache, split['train'])
    results = {}

    for lam in lambda_values:
        if verbose:
            print(f"\n{'='*80}\nSWEEP: penalty_lambda = {lam}\n{'='*80}")
        t0 = time.perf_counter()
        search_result = run_joint_mc_search(
            train_cache, base_weights_by_label,
            per_label_cap=per_label_cap, n_restarts=n_restarts,
            max_iterations=max_iterations, samples_per_iteration=samples_per_iteration,
            penalty_lambda=lam, seed=seed, verbose=verbose,
        )
        t1 = time.perf_counter()

        val_eval = evaluate_joint(cache, split['val'], search_result['best_weights_by_label'])
        family_a_confusion = _family_a_confusion_count(val_eval['confusion_matrix'])

        results[lam] = {
            'train_objective': search_result['best_objective'],
            'val_macro_f1': val_eval['macro_f1'],
            'val_micro_f1': val_eval['micro_f1'],
            'val_per_label_f1': val_eval['per_label_f1'],
            'val_family_a_confusion_count': family_a_confusion,
            'val_confusion_penalty': val_eval['confusion_penalty'],
            'weights_by_label': search_result['best_weights_by_label'],
            'elapsed_seconds': t1 - t0,
        }
        if verbose:
            print(f"  lambda={lam}: val_macro_f1={val_eval['macro_f1']:.4f}  "
                  f"Family A confusions={family_a_confusion}  "
                  f"time={t1-t0:.1f}s")

    best_lambda = max(results, key=lambda lam: results[lam]['val_macro_f1'])

    if verbose:
        print(f"\n{'='*80}")
        print(f"SWEEP COMPLETE. Best penalty_lambda = {best_lambda} "
              f"(val_macro_f1={results[best_lambda]['val_macro_f1']:.4f})")
        print(f"{'='*80}")
        print(f"\n{'lambda':>8} {'val_macro_f1':>14} {'val_micro_f1':>14} {'family_A_confusions':>20}")
        for lam in sorted(results.keys()):
            r = results[lam]
            print(f"{lam:>8} {r['val_macro_f1']:>14.4f} {r['val_micro_f1']:>14.4f} "
                  f"{r['val_family_a_confusion_count']:>20}")

    return {'results_by_lambda': results, 'best_lambda': best_lambda}


def _family_a_confusion_count(confusion_matrix: Dict) -> int:
    """Counts misclassifications where BOTH true and predicted are in Family A."""
    count = 0
    for true_lbl, preds in confusion_matrix.items():
        true_lbl_int = int(true_lbl) if not isinstance(true_lbl, int) else true_lbl
        if true_lbl_int not in FAMILY_A:
            continue
        for pred_lbl, n in preds.items():
            pred_lbl_int = int(pred_lbl) if pred_lbl is not None and not isinstance(pred_lbl, int) else pred_lbl
            if pred_lbl_int != true_lbl_int and pred_lbl_int in FAMILY_A:
                count += n
    return count


# =============================================================================
# 3. ABLATION: joint-optimized vs. uniform vs. Phase-1-frequency-derived
# =============================================================================

def run_ablation(cache: CrossLabelCache, split: Dict[str, List[int]],
                  joint_optimized_weights: Dict[int, Dict[str, float]],
                  phase1_frequency_weights: Dict[int, Dict[str, float]],
                  verbose: bool = True) -> Dict[str, Any]:
    """
    Compares three weight sets on the SAME held-out val population, using
    the SAME joint argmax evaluation -- this is the comparison that
    demonstrates the MC search adds value beyond what Phase 1's
    frequencies already gave for free. Per design review, this is the
    "why joint optimization over the alternative" evidence.
    """
    uniform_weights = {
        lbl: {h: 1.0 for h in phase1_frequency_weights.get(lbl, {}).keys()}
        for lbl in ALL_LABELS
    }
    variants = {
        'uniform': uniform_weights,
        'phase1_frequency_derived': phase1_frequency_weights,
        'joint_mc_optimized': joint_optimized_weights,
    }

    results = {}
    for name, weights in variants.items():
        ev = evaluate_joint(cache, split['val'], weights)
        results[name] = {
            'macro_f1': ev['macro_f1'],
            'micro_f1': ev['micro_f1'],
            'per_label_f1': ev['per_label_f1'],
            'confusion_penalty': ev['confusion_penalty'],
        }
        if verbose:
            print(f"  {name:28s}: macro_f1={ev['macro_f1']:.4f}  micro_f1={ev['micro_f1']:.4f}  "
                  f"confusion_penalty={ev['confusion_penalty']:.4f}")

    return results


# =============================================================================
# 4. STRATIFIED K-FOLD CROSS-VALIDATION
# =============================================================================

def run_cross_validation(cache: CrossLabelCache, base_weights_by_label: Dict[int, Dict[str, float]],
                          trainval_indices: List[int], n_splits: int = 5,
                          penalty_lambda: float = 1.0, per_label_cap: int = 500,
                          n_restarts: int = 2, max_iterations: int = 15,
                          samples_per_iteration: int = 800, seed: int = 42,
                          verbose: bool = True) -> Dict[str, Any]:
    """
    Stratified k-fold CV over trainval_indices (train+val combined, NEVER
    test): for each fold, refits ALL 8 weight vectors jointly on the
    other k-1 folds' pooled entries, evaluates on the held-out fold.
    Reports macro_f1 mean/std against the design floor (std < 0.02).

    Runs at the SAME reduced budget as the lambda sweep (this is a
    robustness CHECK, not the source of final reported weights -- the
    final weights come from run_final_validated_search on the full
    train+val split at full budget).
    """
    rng = np.random.default_rng(seed)
    folds_by_label: Dict[Any, List[List[int]]] = {}
    for lbl in ALL_LABELS:
        indices = [i for i in trainval_indices if cache.true_label_by_index[i] == lbl]
        rng.shuffle(indices)
        folds_by_label[lbl] = np.array_split(indices, n_splits)

    fold_results = []
    for fold_i in range(n_splits):
        held_out = []
        fold_train = []
        for lbl in ALL_LABELS:
            for f_i, fold_indices in enumerate(folds_by_label[lbl]):
                if f_i == fold_i:
                    held_out.extend(fold_indices.tolist())
                else:
                    fold_train.extend(fold_indices.tolist())

        if verbose:
            print(f"\n--- CV fold {fold_i + 1}/{n_splits} "
                  f"(train={len(fold_train):,}, held_out={len(held_out):,}) ---")

        fold_train_cache = restrict_cache_pool(cache, fold_train)
        search_result = run_joint_mc_search(
            fold_train_cache, base_weights_by_label,
            per_label_cap=per_label_cap, n_restarts=n_restarts,
            max_iterations=max_iterations, samples_per_iteration=samples_per_iteration,
            penalty_lambda=penalty_lambda, seed=seed + fold_i, verbose=False,
        )
        fold_eval = evaluate_joint(cache, held_out, search_result['best_weights_by_label'])
        fold_results.append({
            'fold': fold_i,
            'macro_f1': fold_eval['macro_f1'],
            'micro_f1': fold_eval['micro_f1'],
            'per_label_f1': fold_eval['per_label_f1'],
        })
        if verbose:
            print(f"  fold {fold_i + 1} held-out macro_f1: {fold_eval['macro_f1']:.4f}")

    macro_f1_values = [f['macro_f1'] for f in fold_results]
    mean_macro_f1 = float(np.mean(macro_f1_values))
    std_macro_f1 = float(np.std(macro_f1_values))

    passed = std_macro_f1 < FLOOR_CV_STD
    if verbose:
        print(f"\nCV macro_f1: mean={mean_macro_f1:.4f}  std={std_macro_f1:.4f}  "
              f"(floor: std < {FLOOR_CV_STD}) -- {'PASS' if passed else 'FAIL'}")

    return {
        'fold_results': fold_results,
        'mean_macro_f1': mean_macro_f1,
        'std_macro_f1': std_macro_f1,
        'floor': FLOOR_CV_STD,
        'passed': passed,
    }


# =============================================================================
# 5. MULTI-SEED ROBUSTNESS
# =============================================================================

def run_multiseed_robustness(cache: CrossLabelCache, base_weights_by_label: Dict[int, Dict[str, float]],
                              split: Dict[str, List[int]], seeds: List[int] = (1, 2, 3, 4, 5),
                              penalty_lambda: float = 1.0, per_label_cap: int = 1000,
                              n_restarts: int = 5, max_iterations: int = 30,
                              samples_per_iteration: int = 2000,
                              verbose: bool = True) -> Dict[str, Any]:
    """
    Same FULL config, 5 different seeds -- checks that the search
    converges to comparably good solutions regardless of random
    initialization/perturbation sequence (floor: macro_f1 std < 0.01
    across seeds, evaluated on the held-out val split each time).
    """
    train_cache = restrict_cache_pool(cache, split['train'])
    seed_results = []

    for seed in seeds:
        if verbose:
            print(f"\n--- Multi-seed run: seed={seed} ---")
        search_result = run_joint_mc_search(
            train_cache, base_weights_by_label,
            per_label_cap=per_label_cap, n_restarts=n_restarts,
            max_iterations=max_iterations, samples_per_iteration=samples_per_iteration,
            penalty_lambda=penalty_lambda, seed=seed, verbose=False,
        )
        val_eval = evaluate_joint(cache, split['val'], search_result['best_weights_by_label'])
        seed_results.append({
            'seed': seed,
            'macro_f1': val_eval['macro_f1'],
            'per_label_f1': val_eval['per_label_f1'],
        })
        if verbose:
            print(f"  seed={seed}: val_macro_f1={val_eval['macro_f1']:.4f}")

    macro_f1_values = [r['macro_f1'] for r in seed_results]
    mean_macro_f1 = float(np.mean(macro_f1_values))
    std_macro_f1 = float(np.std(macro_f1_values))
    passed = std_macro_f1 < FLOOR_MULTISEED_STD

    if verbose:
        print(f"\nMulti-seed macro_f1: mean={mean_macro_f1:.4f}  std={std_macro_f1:.4f}  "
              f"(floor: std < {FLOOR_MULTISEED_STD}) -- {'PASS' if passed else 'FAIL'}")

    return {
        'seed_results': seed_results,
        'mean_macro_f1': mean_macro_f1,
        'std_macro_f1': std_macro_f1,
        'floor': FLOOR_MULTISEED_STD,
        'passed': passed,
    }


# =============================================================================
# 6. PERTURBATION ROBUSTNESS
# =============================================================================

def run_perturbation_robustness(cache: CrossLabelCache, split: Dict[str, List[int]],
                                 final_weights: Dict[int, Dict[str, float]],
                                 perturbation_levels: List[float] = (0.01, 0.02, 0.05, 0.10, 0.20),
                                 n_trials_per_level: int = 1000, seed: int = 42,
                                 evaluation_split: str = 'val',
                                 verbose: bool = True) -> Dict[str, Any]:
    """
    Perturbs the FINAL chosen weights by each level on the requested
    split and checks how much macro_f1 moves. Floor: at the 5% level,
    >=90% of trials must stay within +/-0.01 F1 of the unperturbed
    baseline. Default n=1000 is publication-grade for a binomial
    pass-rate estimate near p=0.90 (~+/-1.9pp 95% CI half-width).
    Final pipeline audit uses the untouched test split;
    validation-oriented callers retain the default `val`.
    """
    if evaluation_split not in split:
        raise ValueError(
            f"Unknown evaluation_split={evaluation_split!r}; "
            f"available splits are {sorted(split)}"
        )
    evaluation_indices = split[evaluation_split]
    rng = np.random.default_rng(seed)
    baseline_eval = evaluate_joint(cache, evaluation_indices, final_weights)
    baseline_f1 = baseline_eval['macro_f1']

    results_by_level = {}
    for level in perturbation_levels:
        f1_deltas = []
        for _ in range(n_trials_per_level):
            perturbed = {}
            for lbl, w in final_weights.items():
                if not w:
                    perturbed[lbl] = w
                    continue
                p = perturb_weights(w, level, rng)
                perturbed[lbl] = normalize_weights(p, constant_total=sum(w.values()))
            ev = evaluate_joint(cache, evaluation_indices, perturbed)
            f1_deltas.append(ev['macro_f1'] - baseline_f1)

        f1_deltas = np.array(f1_deltas)
        pass_rate = float(np.mean(np.abs(f1_deltas) <= FLOOR_PERTURBATION_F1_TOLERANCE))
        results_by_level[level] = {
            'mean_delta': float(np.mean(f1_deltas)),
            'std_delta': float(np.std(f1_deltas)),
            'pass_rate_within_tolerance': pass_rate,
        }
        if verbose:
            print(f"  perturbation={level*100:.0f}%: mean_delta={np.mean(f1_deltas):+.4f}  "
                  f"pass_rate={pass_rate*100:.1f}% (floor: >={FLOOR_PERTURBATION_PASS_RATE*100:.0f}%)")

    five_pct_pass = results_by_level.get(0.05, {}).get('pass_rate_within_tolerance', 0.0)
    passed = five_pct_pass >= FLOOR_PERTURBATION_PASS_RATE

    if verbose:
        print(f"\nPerturbation robustness at +/-5%: {'PASS' if passed else 'FAIL'} "
              f"({five_pct_pass*100:.1f}% vs floor {FLOOR_PERTURBATION_PASS_RATE*100:.0f}%)")

    return {
        'evaluation_split': evaluation_split,
        'baseline_macro_f1': baseline_f1,
        'results_by_level': results_by_level,
        'floor': FLOOR_PERTURBATION_PASS_RATE,
        'passed': passed,
    }


# =============================================================================
# 6b. ROBUSTNESS-AWARE PERTURBATION REFINEMENT
# =============================================================================

def _per_label_spearman(incumbent: Dict[str, float],
                        candidate: Dict[str, float]) -> Optional[float]:
    """
    Spearman rank correlation for one label's weight vector vs its
    incumbent, aligned by the incumbent's heuristic key order.
    Returns None when the label has 0 or 1 heuristics OR when the
    incumbent has no rank structure (all weights equal -- Spearman is
    undefined). Caller treats None as skip (non-blocking), matching
    len<=1. A defined-but-too-low corr fails the gate at the caller.
    """
    if len(incumbent) <= 1:
        return None
    keys = list(incumbent.keys())
    inc_vals = np.array([incumbent[k] for k in keys], dtype=float)
    # All-equal incumbent: no ranking to preserve (common for uniform
    # init / label 5's equal Phase-1 weights). Skipping avoids a permanent
    # NaN gate that would make Stage 5b unable to adopt anything.
    if np.allclose(inc_vals, inc_vals[0]):
        return None
    cand_vals = np.array([candidate.get(k, 0.0) for k in keys], dtype=float)
    with np.errstate(invalid='ignore'):
        corr, _ = spearmanr(inc_vals, cand_vals)
    if corr is None or np.isnan(corr):
        return None
    return float(corr)


def _candidate_is_rank_stable(incumbent_weights: Dict[int, Dict[str, float]],
                              candidate_weights: Dict[int, Dict[str, float]],
                              min_rank_stability: float
                              ) -> Tuple[bool, Dict[str, Optional[float]]]:
    """
    Per-label Spearman gate: every label with a defined rank structure
    must have corr >= min_rank_stability. Labels with 0/1 heuristics or
    an all-equal incumbent (undefined Spearman) are skipped (recorded as
    None) and do not block adoption.
    """
    per_label: Dict[str, Optional[float]] = {}
    all_stable = True
    for lbl, inc_w in incumbent_weights.items():
        cand_w = candidate_weights.get(lbl, {})
        corr = _per_label_spearman(inc_w, cand_w)
        per_label[str(lbl)] = corr
        if corr is None:
            # Skip: len<=1, or constant incumbent (no rank to preserve).
            continue
        if corr < min_rank_stability:
            all_stable = False
    return all_stable, per_label


def _evaluate_weight_robustness(
        cache: CrossLabelCache, indices: List[int],
        weights: Dict[int, Dict[str, float]], perturbation_level: float,
        n_trials: int, seed: int) -> Dict[str, Any]:
    """Evaluate one weight set under reproducible multiplicative jitter."""
    rng = np.random.default_rng(seed)
    nominal_eval = evaluate_joint(cache, indices, weights)
    nominal_f1 = float(nominal_eval['macro_f1'])
    perturbed_f1 = []

    for _ in range(n_trials):
        candidate = {}
        for lbl, label_weights in weights.items():
            if not label_weights:
                candidate[lbl] = label_weights
                continue
            jittered = perturb_weights(label_weights, perturbation_level, rng)
            candidate[lbl] = normalize_weights(
                jittered, constant_total=sum(label_weights.values())
            )
        perturbed_f1.append(
            float(evaluate_joint(cache, indices, candidate)['macro_f1'])
        )

    values = np.asarray(perturbed_f1, dtype=float)
    absolute_deltas = np.abs(values - nominal_f1)
    pass_rate = float(np.mean(
        absolute_deltas <= FLOOR_PERTURBATION_F1_TOLERANCE
    ))
    return {
        'nominal_macro_f1': nominal_f1,
        'mean_perturbed_macro_f1': float(np.mean(values)),
        'std_perturbed_macro_f1': float(np.std(values)),
        'worst_perturbed_macro_f1': float(np.min(values)),
        'p90_absolute_f1_delta': float(np.quantile(absolute_deltas, 0.90)),
        'max_absolute_f1_delta': float(np.max(absolute_deltas)),
        'pass_rate_within_tolerance': pass_rate,
        'meets_target': pass_rate >= FLOOR_PERTURBATION_PASS_RATE,
        'perturbation_level': float(perturbation_level),
        'n_trials': int(n_trials),
        'seed': int(seed),
    }


def _robust_refinement_score(profile: Dict[str, Any],
                             nominal_f1: float) -> Tuple[float, ...]:
    """
    Lexicographic selection objective. First reach the predeclared
    robustness floor. Once there, prefer the flattest 90th-percentile
    response, then stronger perturbed and nominal F1.
    """
    if profile['meets_target']:
        return (
            1.0,
            -profile['p90_absolute_f1_delta'],
            profile['mean_perturbed_macro_f1'],
            nominal_f1,
        )
    return (
        0.0,
        profile['pass_rate_within_tolerance'],
        -profile['p90_absolute_f1_delta'],
        nominal_f1,
    )


def run_perturbation_refinement(cache: CrossLabelCache, split: Dict[str, List[int]],
                                 final_weights: Dict[int, Dict[str, float]],
                                 refinement_levels: List[float] = (0.01, 0.02, 0.05),
                                 n_candidates_per_level: int = 200,
                                 min_rank_stability: float = 0.95,
                                 max_rounds: int = 3,
                                 robustness_level: float = 0.05,
                                 robustness_trials: int = 20,
                                 robustness_shortlist_size: int = 20,
                                 seed: int = 1042,
                                 verbose: bool = True,
                                 checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Search locally for robust final weights.

    Every generated candidate must preserve per-label rank stability and
    the nominal macro/per-label F1 floors. To bound runtime, a diverse
    shortlist (half highest nominal F1, half random eligible candidates)
    receives the expensive robustness evaluation. Candidates are adopted
    by a robustness-first objective, not merely by nominal F1.

    The robustness trials here are a SELECTION estimate. Stage 6 remains
    the independent audit and must use a different seed.
    """
    rng = np.random.default_rng(seed)
    incumbent = copy.deepcopy(final_weights)
    baseline_eval = evaluate_joint(cache, split['val'], incumbent)
    val_macro_f1_before = float(baseline_eval['macro_f1'])
    incumbent_f1 = val_macro_f1_before
    initial_robustness = _evaluate_weight_robustness(
        cache, split['val'], incumbent, robustness_level,
        robustness_trials, seed,
    )
    incumbent_robustness = initial_robustness
    adoptions_log: List[Dict[str, Any]] = []
    candidates_generated_total = 0
    candidates_evaluated_total = 0
    candidates_robustness_evaluated_total = 0
    candidates_rejected_unstable = 0
    candidates_rejected_floors = 0
    rounds_attempted_total = 0
    levels_completed: List[float] = []

    def write_checkpoint(level_just_finished: float, status: str):
        if not checkpoint_path:
            return
        payload = {
            'status': status,
            'level_just_finished': float(level_just_finished),
            'levels_completed': list(levels_completed),
            'incumbent_weights_by_label': copy.deepcopy(incumbent),
            'incumbent_val_macro_f1': float(incumbent_f1),
            'incumbent_selection_robustness': incumbent_robustness,
            'val_macro_f1_before': val_macro_f1_before,
            'initial_selection_robustness': initial_robustness,
            'adoptions_log': list(adoptions_log),
            'candidates_generated_total': candidates_generated_total,
            'candidates_evaluated_total': candidates_evaluated_total,
            'candidates_robustness_evaluated_total':
                candidates_robustness_evaluated_total,
            'candidates_rejected_unstable': candidates_rejected_unstable,
            'candidates_rejected_floors': candidates_rejected_floors,
            'rounds_attempted_total': rounds_attempted_total,
            'selection_config': {
                'robustness_level': robustness_level,
                'robustness_trials': robustness_trials,
                'robustness_shortlist_size': robustness_shortlist_size,
                'min_rank_stability': min_rank_stability,
                'seed': seed,
            },
        }
        tmp_path = checkpoint_path + '.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        os.replace(tmp_path, checkpoint_path)
        if verbose:
            print(f"  Checkpoint saved to {checkpoint_path} "
                  f"(after level={level_just_finished*100:.0f}%, status={status})")

    if verbose:
        print(f"\nRobust perturbation refinement starts at "
              f"val_macro_f1={incumbent_f1:.6f}, "
              f"selection_pass_rate="
              f"{initial_robustness['pass_rate_within_tolerance']*100:.1f}%")
        print(f"  candidate levels={list(refinement_levels)}, "
              f"candidates/level={n_candidates_per_level}, "
              f"shortlist={robustness_shortlist_size}, "
              f"robustness={robustness_trials} trials at "
              f"+/-{robustness_level*100:.0f}%, selection_seed={seed}")

    for level_idx, level in enumerate(refinement_levels):
        for round_idx in range(max_rounds):
            rounds_attempted_total += 1
            eligible = []

            for _ in range(n_candidates_per_level):
                candidates_generated_total += 1
                perturbed = {}
                for lbl, label_weights in incumbent.items():
                    if not label_weights:
                        perturbed[lbl] = label_weights
                        continue
                    jittered = perturb_weights(label_weights, level, rng)
                    perturbed[lbl] = normalize_weights(
                        jittered, constant_total=sum(label_weights.values())
                    )

                stable, per_label_rho = _candidate_is_rank_stable(
                    incumbent, perturbed, min_rank_stability
                )
                if not stable:
                    candidates_rejected_unstable += 1
                    continue

                candidates_evaluated_total += 1
                nominal_eval = evaluate_joint(cache, split['val'], perturbed)
                nominal_f1 = float(nominal_eval['macro_f1'])
                floors_pass = (
                    nominal_f1 >= FLOOR_MACRO_F1
                    and all(
                        nominal_eval['per_label_f1'].get(lbl, 0.0)
                        >= FLOOR_PER_LABEL_F1
                        for lbl in SEARCHABLE_LABELS
                    )
                )
                if not floors_pass:
                    candidates_rejected_floors += 1
                    continue
                eligible.append({
                    'weights': perturbed,
                    'nominal_f1': nominal_f1,
                    'per_label_spearman': per_label_rho,
                })

            if not eligible:
                if verbose:
                    print(f"  level={level*100:.0f}% round={round_idx}: "
                          "no candidate preserved all nominal floors")
                break

            eligible.sort(key=lambda item: item['nominal_f1'], reverse=True)
            shortlist_n = min(robustness_shortlist_size, len(eligible))
            top_n = min((shortlist_n + 1) // 2, len(eligible))
            shortlist = list(eligible[:top_n])
            remaining = eligible[top_n:]
            random_n = shortlist_n - len(shortlist)
            if random_n > 0 and remaining:
                chosen = rng.choice(
                    len(remaining), size=min(random_n, len(remaining)),
                    replace=False,
                )
                shortlist.extend(remaining[int(i)] for i in chosen)

            # Common random numbers make candidate-vs-incumbent comparisons
            # less noisy within this round.
            comparison_seed = seed + 10_000 * level_idx + 100 * round_idx
            incumbent_robustness = _evaluate_weight_robustness(
                cache, split['val'], incumbent, robustness_level,
                robustness_trials, comparison_seed,
            )
            best_score = _robust_refinement_score(
                incumbent_robustness, incumbent_f1
            )
            best_candidate = None
            best_candidate_profile = None

            for candidate in shortlist:
                candidates_robustness_evaluated_total += 1
                profile = _evaluate_weight_robustness(
                    cache, split['val'], candidate['weights'],
                    robustness_level, robustness_trials, comparison_seed,
                )
                score = _robust_refinement_score(
                    profile, candidate['nominal_f1']
                )
                if score > best_score:
                    best_score = score
                    best_candidate = candidate
                    best_candidate_profile = profile

            if best_candidate is None:
                if verbose:
                    print(f"  level={level*100:.0f}% round={round_idx}: "
                          "no shortlisted candidate improved robustness")
                break

            before_f1 = incumbent_f1
            before_profile = incumbent_robustness
            incumbent = copy.deepcopy(best_candidate['weights'])
            incumbent_f1 = best_candidate['nominal_f1']
            incumbent_robustness = best_candidate_profile
            adoptions_log.append({
                'level': float(level),
                'round': int(round_idx),
                'val_macro_f1_before': before_f1,
                'val_macro_f1_after': incumbent_f1,
                'robustness_before': before_profile,
                'robustness_after': incumbent_robustness,
                'per_label_spearman':
                    best_candidate['per_label_spearman'],
            })
            if verbose:
                print(f"  ADOPT level={level*100:.0f}% round={round_idx}: "
                      f"selection pass rate "
                      f"{before_profile['pass_rate_within_tolerance']*100:.1f}% "
                      f"-> {incumbent_robustness['pass_rate_within_tolerance']*100:.1f}%; "
                      f"nominal F1 {before_f1:.6f} -> {incumbent_f1:.6f}")

        levels_completed.append(float(level))
        write_checkpoint(float(level), status='in_progress')

    # Report before/after with exactly the same perturbations.
    final_reporting_seed = seed + 999_999
    initial_reporting_robustness = _evaluate_weight_robustness(
        cache, split['val'], final_weights, robustness_level,
        robustness_trials, final_reporting_seed,
    )
    final_robustness = _evaluate_weight_robustness(
        cache, split['val'], incumbent, robustness_level,
        robustness_trials, final_reporting_seed,
    )

    write_checkpoint(
        float(levels_completed[-1]) if levels_completed else 0.0,
        status='completed',
    )

    improved = len(adoptions_log) > 0
    if verbose:
        if improved:
            print(f"\nRobust refinement adopted {len(adoptions_log)} "
                  f"candidate(s): selection pass rate "
                  f"{initial_reporting_robustness['pass_rate_within_tolerance']*100:.1f}% "
                  f"-> {final_robustness['pass_rate_within_tolerance']*100:.1f}%")
        else:
            print("\nRobust refinement found no eligible, more robust neighbor")
        print(f"  candidates_generated={candidates_generated_total}  "
              f"nominally_evaluated={candidates_evaluated_total}  "
              f"robustness_evaluated={candidates_robustness_evaluated_total}  "
              f"rejected_unstable={candidates_rejected_unstable}  "
              f"rejected_floors={candidates_rejected_floors}")

    return {
        'refined_weights_by_label': copy.deepcopy(incumbent),
        'improved': improved,
        'val_macro_f1_before': val_macro_f1_before,
        'val_macro_f1_after': float(incumbent_f1),
        'selection_robustness_before': initial_reporting_robustness,
        'selection_robustness_after': final_robustness,
        'adoptions_log': adoptions_log,
        'candidates_generated_total': candidates_generated_total,
        'candidates_evaluated_total': candidates_evaluated_total,
        'candidates_robustness_evaluated_total':
            candidates_robustness_evaluated_total,
        'candidates_rejected_unstable': candidates_rejected_unstable,
        'candidates_rejected_floors': candidates_rejected_floors,
        'rounds_attempted_total': rounds_attempted_total,
        'levels_completed': levels_completed,
        'selection_config': {
            'robustness_level': robustness_level,
            'robustness_trials': robustness_trials,
            'robustness_shortlist_size': robustness_shortlist_size,
            'target_pass_rate': FLOOR_PERTURBATION_PASS_RATE,
            'f1_tolerance': FLOOR_PERTURBATION_F1_TOLERANCE,
            'seed': seed,
        },
    }


# =============================================================================
# 7. FINAL VALIDATED SEARCH + HELD-OUT TEST EVALUATION
# =============================================================================

def run_final_validated_search(cache: CrossLabelCache, base_weights_by_label: Dict[int, Dict[str, float]],
                                split: Dict[str, List[int]], best_lambda: float,
                                per_label_cap: int = 1000, n_restarts: int = 5,
                                max_iterations: int = 30, samples_per_iteration: int = 2000,
                                seed: int = 42, checkpoint_path: Optional[str] = None,
                                verbose: bool = True) -> Dict[str, Any]:
    """
    The full-budget search that produces the pre-refinement candidate.
    It trains on train+val combined after lambda selection. The test set
    is deliberately NOT evaluated here: Stage 5b may still refine these
    weights, so the pipeline defers the one final test evaluation until
    the final selected weight vector is frozen.
    """
    trainval_indices = split['train'] + split['val']
    trainval_cache = restrict_cache_pool(cache, trainval_indices)

    if verbose:
        print(f"\n{'='*80}\nFINAL VALIDATED SEARCH (lambda={best_lambda}, full budget)\n{'='*80}")

    search_result = run_joint_mc_search(
        trainval_cache, base_weights_by_label,
        per_label_cap=per_label_cap, n_restarts=n_restarts,
        max_iterations=max_iterations, samples_per_iteration=samples_per_iteration,
        penalty_lambda=best_lambda, seed=seed, verbose=verbose,
        checkpoint_path=checkpoint_path,
    )

    if verbose:
        print("\nFull-budget search complete. Held-out TEST evaluation is "
              "deferred until after Stage 5b freezes the final weights.")

    return {
        'search_result': search_result,
    }