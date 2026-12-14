"""Phase 2: joint Monte Carlo weight search with hill climbing.

The weight vectors of all 8 labels are searched TOGETHER against one shared objective, because the labelling decision
(argmax over the labels) is a joint one, not 8 independent binary ones.

  - Multi-start initialization (frequency-based, uniform, perturbed, random, random), decaying perturbation size,
    and patience/escape restarts.
  - SEARCHABLE_LABELS contains all eight labels; every detection heuristic is weighted and perturbed in the same
    search.
  - Confusion penalty: confusions within Family A (0,3,4) are penalized at full weight, all others at a much
    smaller constant, because Family A is the only group whose heuristics overlap (Phase 1 finding).
  - Objective: macro-F1, not micro-F1, so that the 196,691 entries of label 1 cannot outweigh the 442 of label 5.
    Both are reported at every stage.

Depends on weights_core.py (CrossLabelCache, score_one_label, score_all_labels, argmax_label, SEARCHABLE_LABELS,
ALL_LABELS, LABEL_NAMES)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import numpy as np
from typing import Dict, List, Any, Optional
from collections import defaultdict

from weights_core import (
    CrossLabelCache, score_one_label, score_all_labels, argmax_label,
    ALL_LABELS, LABEL_NAMES, SEARCHABLE_LABELS,
)

# =============================================================================
# FAMILY STRUCTURE (Phase 1 finding). Family membership influences only the confusion penalty; the weights of
# each label are fitted independently of it.
# =============================================================================
FAMILY_A = frozenset({0, 3, 4})
# Label 6 is not in Family A: it compares the attacker with the ORACLE transaction, not with a victim, so it
# shares no victim-based heuristic with labels 0/3/4, and its confusions with them receive the ordinary
# cross-family penalty (0.2).

CONFUSABILITY_WEIGHT_WITHIN_FAMILY_A = 1.0
CONFUSABILITY_WEIGHT_ELSEWHERE = 0.2


def confusability_weight(true_label: int, predicted_label: int) -> float:
    """Confusion weight lambda(i,j): 1.0 if both labels are in Family A (heuristic overlap, so a real risk of confusion),
    0.2 otherwise (families share no heuristic definitions)."""
    if true_label in FAMILY_A and predicted_label in FAMILY_A:
        return CONFUSABILITY_WEIGHT_WITHIN_FAMILY_A
    return CONFUSABILITY_WEIGHT_ELSEWHERE


# =============================================================================
# SEARCH MECHANICS (label-agnostic)
# =============================================================================

def perturb_weights(weights: Dict[str, float], delta: float, rng: np.random.Generator) -> Dict[str, float]:
    """Perturb each weight by factor (1 + noise), noise ~ Uniform(-delta, +delta)."""
    return {k: v * (1.0 + rng.uniform(-delta, delta)) for k, v in weights.items()}


def normalize_weights(weights: Dict[str, float], constant_total: float = None,
                       epsilon: float = 1e-6) -> Dict[str, float]:
    """Normalize so sum(weights) = constant_total, clipping to epsilon for numerical safety."""
    keys = list(weights.keys())
    if not keys:
        return {}
    total = sum(weights.values())
    if constant_total is None:
        constant_total = total if total > 0 else len(keys)
    if total <= 0:
        return {k: constant_total / len(keys) for k in keys}
    arr = np.array([weights[k] for k in keys], dtype=float)
    arr = np.clip(arr, epsilon, None)
    arr = arr / arr.sum() * constant_total
    return {k: float(arr[i]) for i, k in enumerate(keys)}


def initialize_weights(restart_index: int, base_weights: Dict[str, float],
                        rng: np.random.Generator, constant_total: float) -> Dict[str, float]:
    """Multi-start initialization with 5 strategies: (0) Phase-1-frequency-derived, (1) uniform, (2) perturbed
    frequency, (3) random, (4) random with a wider range."""
    keys = list(base_weights.keys())
    if not keys:
        return {}
    if restart_index == 0:
        return normalize_weights(dict(base_weights), constant_total)
    if restart_index == 1:
        return normalize_weights({k: 1.0 for k in keys}, constant_total)
    if restart_index == 2:
        return normalize_weights(perturb_weights(base_weights, 0.15, rng), constant_total)
    if restart_index == 3:
        return normalize_weights({k: rng.uniform(0.1, 1.0) for k in keys}, constant_total)
    return normalize_weights({k: rng.uniform(0.05, 1.5) for k in keys}, constant_total)


# =============================================================================
# JOINT EVALUATION: confusion matrix -> macro/micro F1 + confusion penalty
# =============================================================================

def evaluate_joint(cache: CrossLabelCache, entry_indices: List[int],
                    weights_by_label: Dict[int, Dict[str, float]],
                    abstention_threshold: Optional[float] = None) -> Dict[str, Any]:
    """
    Runs the joint argmax decision for every entry in entry_indices against
    ALL 8 current weight vectors, builds the confusion matrix (predicted
    label, or None for abstain, vs true label), and computes:
      - macro_f1 (primary objective -- unweighted average across the 8
        labels, so Label 1's volume can't drown
        out Label 5's separability)
      - micro_f1 (reported alongside, for comparison with plain
        accuracy)
      - per_label_f1 (per-label breakdown from the SAME joint confusion
        matrix -- never derived from separate binary runs)
      - confusion_penalty (family-derived, see confusability_weight)

    This is intentionally the ONLY function that builds a confusion
    matrix -- every other evaluation (CV, ablation, multi-seed,
    perturbation robustness) should call this, so results are always
    comparable and always derived from one consistent joint procedure.
    """
    confusion = defaultdict(lambda: defaultdict(int))  # confusion[true][predicted] = count
    n_abstained = 0

    for idx in entry_indices:
        true_label = cache.true_label_by_index[idx]
        scores = score_all_labels(cache, idx, weights_by_label)
        predicted = argmax_label(scores, abstention_threshold)
        if predicted is None:
            n_abstained += 1
        confusion[true_label][predicted] += 1

    # Per-label precision/recall/F1, and the confusion_penalty term.
    per_label_f1 = {}
    per_label_precision = {}
    per_label_recall = {}
    confusion_penalty = 0.0

    for lbl in ALL_LABELS:
        tp = confusion[lbl][lbl]
        fn = sum(count for pred, count in confusion[lbl].items() if pred != lbl)
        fp = sum(confusion[other][lbl] for other in ALL_LABELS if other != lbl)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_label_precision[lbl] = precision
        per_label_recall[lbl] = recall
        per_label_f1[lbl] = f1

        # Confusion penalty: for every misclassification (true=lbl,
        # predicted=other != lbl), weight it by confusability_weight.
        for other in ALL_LABELS:
            if other == lbl:
                continue
            count = confusion[lbl][other]
            if count > 0:
                confusion_penalty += count * confusability_weight(lbl, other)

    macro_f1 = sum(per_label_f1.values()) / len(per_label_f1) if per_label_f1 else 0.0

    total_correct = sum(confusion[lbl][lbl] for lbl in ALL_LABELS)
    total_entries = len(entry_indices)
    micro_f1 = total_correct / total_entries if total_entries > 0 else 0.0  # = accuracy in single-label multi-class

    # Normalize confusion_penalty by pool size so it's comparable across
    # different-sized evaluation pools (e.g. capped search pool vs full
    # test set) -- an un-normalized raw count would scale with N and be
    # incomparable across the search cap and the final full-population test.
    normalized_confusion_penalty = confusion_penalty / total_entries if total_entries > 0 else 0.0

    return {
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
        'per_label_f1': dict(per_label_f1),
        'per_label_precision': dict(per_label_precision),
        'per_label_recall': dict(per_label_recall),
        'confusion_matrix': {k: dict(v) for k, v in confusion.items()},
        'confusion_penalty': normalized_confusion_penalty,
        'n_abstained': n_abstained,
        'n_entries': total_entries,
    }


def joint_objective(eval_result: Dict[str, Any], penalty_lambda: float = 1.0) -> float:
    """
    J = macro_F1 - penalty_lambda * normalized_confusion_penalty

    penalty_lambda scales the ALREADY family-derived confusion_penalty
    (which itself already encodes the 1.0-vs-0.2 Family-A weighting) --
    this outer lambda is a single global scalar controlling how much
    weight the penalty term gets relative to macro_F1 overall, NOT a
    per-pair hyperparameter. The ablation penalty_lambda=0 vs
    penalty_lambda=chosen (weights_validation.py) shows whether
    the term improves the result.
    """
    return eval_result['macro_f1'] - penalty_lambda * eval_result['confusion_penalty']


# =============================================================================
# STRATIFIED, CAPPED SAMPLING FOR THE SEARCH LOOP
# =============================================================================

def build_search_pool(cache: CrossLabelCache, per_label_cap: int,
                       rng: np.random.Generator) -> List[int]:
    """
    Builds the entry-index pool used INSIDE the MC search loop only --
    measured search time: full
    population = 121.8 hours, 1,000/label cap = ~4.6 hours. Labels below
    the cap use their FULL population (no reason to discard real data for
    labels 5's 442 or 3's 1,515 entries). Labels above the cap get a
    stratified random sample of exactly per_label_cap entries.

    Final test/CV/ablation evaluation must NEVER use this function --
    those use the full, real, imbalanced population, per the design
    decision that the cap only applies to search-loop cost/noise control,
    never to reported metrics.
    """
    pool = []
    for lbl in ALL_LABELS:
        indices = cache.indices_for_label(lbl)
        if len(indices) <= per_label_cap:
            pool.extend(indices)
        else:
            pool.extend(rng.choice(indices, size=per_label_cap, replace=False).tolist())
    return pool


def redraw_search_pool_if_due(cache: CrossLabelCache, per_label_cap: int,
                               rng: np.random.Generator, iteration: int,
                               redraw_every: int, current_pool: List[int]) -> List[int]:
    """Re-draws the stratified search pool every `redraw_every` iterations (not for every MC sample, which would be too
    expensive and add noise), so that large labels are covered beyond one fixed initial sample."""
    if iteration > 0 and iteration % redraw_every == 0:
        return build_search_pool(cache, per_label_cap, rng)
    return current_pool


# =============================================================================
# THE JOINT MC SEARCH LOOP
# =============================================================================

def run_joint_mc_search(cache: CrossLabelCache,
                         base_weights_by_label: Dict[int, Dict[str, float]],
                         per_label_cap: int = 1000,
                         n_restarts: int = 5,
                         max_iterations: int = 30,
                         samples_per_iteration: int = 2000,
                         initial_delta: float = 0.30,
                         delta_decay: float = 0.92,
                         min_delta: float = 0.02,
                         patience: int = 6,
                         penalty_lambda: float = 1.0,
                         pool_redraw_every: int = 5,
                         abstention_threshold: Optional[float] = None,
                         seed: int = 42,
                         verbose: bool = True,
                         checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
    """Jointly searches the weight vectors of every label in SEARCHABLE_LABELS (all eight labels).

    At every candidate step, ALL weight vectors are perturbed and evaluated TOGETHER against the joint objective (see
    evaluate_joint / joint_objective): a change of label 0's weights is kept only if it improves (or does not worsen beyond
    the accepted margin) the WHOLE 8-way confusion matrix, not just label 0's own separability.

    checkpoint_path: if provided, writes the best result so far to this path after EVERY iteration, so that an interrupted
    run loses at most one iteration. This is NOT a resume mechanism; a new search always starts from restart 0.

    Returns the best weights_by_label found and the full search history (for the robustness and convergence checks)."""
    rng = np.random.default_rng(seed)

    empty_labels = [lbl for lbl in SEARCHABLE_LABELS
                    if not base_weights_by_label.get(lbl)]
    if empty_labels:
        # Empty weight dicts do not crash, but score_one_label returns 0.0
        # for that label every time (denominator==0). Log loudly so this
        # is never a silent wrong answer in a future run.
        msg = (
            f"WARNING: run_joint_mc_search: label(s) {empty_labels} have "
            f"EMPTY initial weight dicts -- they will score 0.0 on every "
            f"entry and cannot be searched. Check Phase-1 weights / "
            f"build_base_weights before trusting results."
        )
        print(msg)
        if verbose:
            for lbl in empty_labels:
                print(f"  *** empty weights: label {lbl} ***")

    best_overall = {
        'weights_by_label': None,
        'objective': -np.inf,
        'eval': None,
        'restart': None,
    }
    restart_histories = []

    search_pool = build_search_pool(cache, per_label_cap, rng)

    def write_checkpoint(current_restart, current_iteration, completed):
        if not checkpoint_path:
            return
        checkpoint = {
            'status': 'completed' if completed else 'in_progress',
            'last_restart_completed': current_restart if completed else current_restart - 1,
            'last_iteration_in_progress': current_iteration,
            'best_weights_by_label': best_overall['weights_by_label'],
            'best_objective': best_overall['objective'],
            'best_eval': best_overall['eval'],
            'best_restart': best_overall['restart'],
            'restart_histories_so_far': restart_histories,
            'config': {
                'per_label_cap': per_label_cap, 'n_restarts': n_restarts,
                'max_iterations': max_iterations, 'samples_per_iteration': samples_per_iteration,
                'initial_delta': initial_delta, 'delta_decay': delta_decay,
                'min_delta': min_delta, 'patience': patience,
                'penalty_lambda': penalty_lambda, 'pool_redraw_every': pool_redraw_every,
                'abstention_threshold': abstention_threshold, 'seed': seed,
            },
        }
        # Write to a temp file then replace, so a crash DURING the write
        # itself can never leave a half-written, corrupt checkpoint file
        # behind -- os.replace is atomic on both Windows and POSIX.
        tmp_path = checkpoint_path + '.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(checkpoint, f, indent=2, ensure_ascii=False, default=str)
        os.replace(tmp_path, checkpoint_path)

    for restart in range(n_restarts):
        if verbose:
            print(f"\n--- Restart {restart + 1}/{n_restarts} ---")

        current_weights = dict(base_weights_by_label)  # shallow copy of the label->dict mapping
        for lbl in SEARCHABLE_LABELS:
            current_weights[lbl] = initialize_weights(
                restart, base_weights_by_label.get(lbl, {}), rng,
                constant_total=sum(base_weights_by_label.get(lbl, {}).values()) or
                               len(base_weights_by_label.get(lbl, {})) or 1.0
            )

        current_eval = evaluate_joint(cache, search_pool, current_weights, abstention_threshold)
        current_objective = joint_objective(current_eval, penalty_lambda)

        best_this_restart = {
            'weights_by_label': {k: dict(v) if isinstance(v, dict) else v for k, v in current_weights.items()},
            'objective': current_objective,
            'eval': current_eval,
        }

        delta = initial_delta
        no_improve_streak = 0
        history = []

        for iteration in range(max_iterations):
            search_pool = redraw_search_pool_if_due(
                cache, per_label_cap, rng, iteration, pool_redraw_every, search_pool
            )

            improved_this_iteration = False

            for _sample in range(samples_per_iteration):
                candidate_weights = dict(current_weights)
                for lbl in SEARCHABLE_LABELS:
                    cur_w = current_weights.get(lbl, {})
                    if not cur_w:
                        # Empty label: leave {} unchanged (perturb/normalize
                        # are no-ops on {}; scoring stays 0.0).
                        candidate_weights[lbl] = cur_w
                        continue
                    perturbed = perturb_weights(cur_w, delta, rng)
                    candidate_weights[lbl] = normalize_weights(
                        perturbed, constant_total=sum(cur_w.values())
                    )

                candidate_eval = evaluate_joint(cache, search_pool, candidate_weights, abstention_threshold)
                candidate_objective = joint_objective(candidate_eval, penalty_lambda)

                if candidate_objective > current_objective:
                    current_weights = candidate_weights
                    current_objective = candidate_objective
                    current_eval = candidate_eval
                    improved_this_iteration = True

                    if candidate_objective > best_this_restart['objective']:
                        best_this_restart = {
                            'weights_by_label': {k: dict(v) if isinstance(v, dict) else v
                                                  for k, v in candidate_weights.items()},
                            'objective': candidate_objective,
                            'eval': candidate_eval,
                        }
                        if candidate_objective > best_overall['objective']:
                            best_overall = {
                                'weights_by_label': best_this_restart['weights_by_label'],
                                'objective': candidate_objective,
                                'eval': candidate_eval,
                                'restart': restart,
                            }

            history.append({
                'iteration': iteration,
                'delta': delta,
                'objective': current_objective,
                'macro_f1': current_eval['macro_f1'],
                'micro_f1': current_eval['micro_f1'],
                'confusion_penalty': current_eval['confusion_penalty'],
            })

            if verbose:
                print(f"  iter {iteration + 1:2d}/{max_iterations}  delta={delta:.4f}  "
                      f"objective={current_objective:.4f}  macro_f1={current_eval['macro_f1']:.4f}  "
                      f"micro_f1={current_eval['micro_f1']:.4f}")

            write_checkpoint(restart, iteration, completed=False)

            if improved_this_iteration:
                no_improve_streak = 0
            else:
                no_improve_streak += 1

            delta = max(delta * delta_decay, min_delta)

            if no_improve_streak >= patience:
                if verbose:
                    print(f"  Early stop: no improvement for {patience} iterations.")
                break

        restart_histories.append({
            'restart': restart,
            'best_objective': best_this_restart['objective'],
            'history': history,
        })

        if best_this_restart['objective'] > best_overall['objective']:
            best_overall = {
                'weights_by_label': best_this_restart['weights_by_label'],
                'objective': best_this_restart['objective'],
                'eval': best_this_restart['eval'],
                'restart': restart,
            }

        write_checkpoint(restart, max_iterations - 1, completed=True)
        if verbose and checkpoint_path:
            print(f"  Checkpoint saved to {checkpoint_path} (restart {restart + 1}/{n_restarts} complete)")

    return {
        'best_weights_by_label': best_overall['weights_by_label'],
        'best_objective': best_overall['objective'],
        'best_eval': best_overall['eval'],
        'best_restart': best_overall['restart'],
        'restart_histories': restart_histories,
        'config': {
            'per_label_cap': per_label_cap,
            'n_restarts': n_restarts,
            'max_iterations': max_iterations,
            'samples_per_iteration': samples_per_iteration,
            'initial_delta': initial_delta,
            'delta_decay': delta_decay,
            'min_delta': min_delta,
            'patience': patience,
            'penalty_lambda': penalty_lambda,
            'pool_redraw_every': pool_redraw_every,
            'abstention_threshold': abstention_threshold,
            'seed': seed,
        },
    }