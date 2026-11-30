"""
PHASE 2 — COMPLETE PIPELINE (single script)
==============================================
Runs the ENTIRE Phase 2 process end to end, once, in this order:

  0. Load dataset, build cross-label cache, load/build base weights
     (same as the earlier phase2_driver.py -- folded in here so you only
     run ONE script).
  1. penalty_lambda sweep (mandatory per design review) -- reduced budget,
     picks the best lambda by held-out val macro_f1.
  2. Ablation: uniform vs. Phase-1-frequency vs. joint-MC-optimized, on
     the same val split.
  3. Stratified k-fold cross-validation (reduced budget) -- checks
     macro_f1 std < 0.02 across folds.
  4. Multi-seed robustness (FULL budget, 5 seeds) -- checks macro_f1 std
     < 0.01 across seeds.
  5. Final validated search (FULL budget, trains on train+val with the
     winning lambda), followed by robustness-aware local refinement.
     Refinement may adopt a neighbor only when all nominal F1 floors and
     rank stability are preserved and sampled +/-5% robustness improves.
  6. Independent perturbation robustness audit on the resulting weights
     -- checks >=90% of trials stay within +/-0.01 F1 at +/-5%.

Produces ONE consolidated JSON report (phase2_full_report.json) with
every stage's results, pass/fail against the go/no-go floors, and the
final weights -- everything needed to state, with evidence, whether the
result is validated/near-optimal or what specifically fell short.

COMPUTE BUDGET NOTE: stages 1-3 run at REDUCED search budget
(per_label_cap=500, n_restarts=2, max_iterations=15,
samples_per_iteration=800) since they are config-selection/robustness-
CHECKING steps, not the source of final weights -- this keeps the sweep
and CV tractable. Stages 4-5 run at FULL budget (per_label_cap=1000,
n_restarts=5, max_iterations=30, samples_per_iteration=2000) since these
determine (4) whether the chosen config is stable and (5) the actual
reported weights. Expect this to take considerably longer than the
earlier ~4.6 hour single-run estimate -- realistically this is a
multi-hour-to-overnight run; checkpointing is enabled on every
search-based stage so an interruption never costs more than the current
stage's progress.

USAGE
-----
1. Paths below default to the thesis folder layout (dataset + Phase 1 weights
   + unified_heuristic_checker in `5- Emperical frequency analysis`).
2. Make sure phase2_core.py, phase2_mc_optimizer.py, and phase2_validation.py
   are alongside this script.
3. Run: py phase2_fullpipeline.py
4. This will take a long time. It is safe to let it run unattended --
   every search-based stage checkpoints to disk after every iteration.
   If interrupted, the LAST COMPLETED STAGE's results are still saved in
   phase2_full_report.json (written incrementally, see below) -- you will
   need to re-run from the top, but you won't lose visibility into what
   had already completed.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import sys
import time

_THIS_DIR = str(__import__('paths').HEURISTICS)   # outputs and checkpoints (work/heuristics)
_PHASE1_DIR = str(__import__('paths').HEURISTICS)
sys.path.insert(0, _PHASE1_DIR)
sys.path.insert(0, _THIS_DIR)

from heuristic_definitions import UnifiedHeuristicChecker
from weights_core import build_cross_label_cache, ALL_LABELS, LABEL_NAMES, SEARCHABLE_LABELS
from hill_climbing import evaluate_joint, FAMILY_A
from weights_validation import (
    stratified_split, run_penalty_lambda_sweep, run_ablation,
    run_cross_validation, run_multiseed_robustness, run_perturbation_robustness,
    run_perturbation_refinement, run_final_validated_search,
    FLOOR_MACRO_F1, FLOOR_PER_LABEL_F1, FLOOR_CV_STD, FLOOR_MULTISEED_STD,
    FLOOR_PERTURBATION_PASS_RATE,
)

# =============================================================================
# EDIT THESE
# =============================================================================
DATASET_PATH = str(__import__('paths').DATASET / "unified_dataset_all_8_labels.json")
PHASE1_WEIGHTS_PATH = os.path.join(
    _PHASE1_DIR, "heuristic_weights_all_labels.json"
)  # output of frequencies_to_weights.py
REPORT_OUTPUT_PATH = os.path.join(_THIS_DIR, "phase2_full_report.json")

# Reduced budget for sweep/CV (config-selection/robustness-checking steps)
REDUCED_CONFIG = dict(per_label_cap=500, n_restarts=2, max_iterations=15, samples_per_iteration=800)
# Full budget for multi-seed robustness + the final reported weights
FULL_CONFIG = dict(per_label_cap=1000, n_restarts=5, max_iterations=30, samples_per_iteration=2000)

LAMBDA_SWEEP_VALUES = [0.0, 0.5, 1.0, 2.0]
CV_N_SPLITS = 5
MULTISEED_SEEDS = [1, 2, 3, 4, 5]
PERTURBATION_LEVELS = [0.01, 0.02, 0.05, 0.10, 0.20]
# Stage 6 independent audit sample size. n=1000 gives ~±1.9pp 95% CI
# half-width near p=0.90 (publication-grade for a binomial pass-rate
# estimate). Stage 5b still uses a cheaper selection estimate.
FINAL_ROBUSTNESS_N_TRIALS = 1000
REFINEMENT_SELECTION_SEED = 1042
FINAL_ROBUSTNESS_AUDIT_SEED = 42


def load_dataset(path):
    print(f"Loading dataset: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"  Loaded {len(data):,} entries")
    return data


def build_base_weights(cache, checker, phase1_weights_path):
    """Same logic as the earlier phase2_driver.py -- unchanged."""
    base_weights = {}
    if os.path.exists(phase1_weights_path):
        with open(phase1_weights_path, 'r', encoding='utf-8') as f:
            phase1_weights = json.load(f)
        for label_name, w in phase1_weights.items():
            lbl_id = w.get('label')
            nw = w.get('normalized_weights', {})
            if lbl_id is not None:
                base_weights[lbl_id] = nw
        print(f"Loaded Phase 1 weights for {len(base_weights)} labels from {phase1_weights_path}")
    else:
        print(f"WARNING: {phase1_weights_path} not found -- falling back to uniform weights "
              f"for ALL labels. Run frequencies_to_weights.py first for a real starting point.")

    for lbl in ALL_LABELS:
        if base_weights.get(lbl):
            continue
        idxs = cache.indices_for_label(lbl)
        if not idxs:
            base_weights[lbl] = {}
            continue
        overlay = cache.get_overlay(idxs[0], lbl)
        base_weights[lbl] = {h: 1.0 for h in overlay.keys()} if overlay else {}

    return base_weights


def save_report(report):
    """Atomic write so a crash mid-save never corrupts the report file."""
    tmp_path = REPORT_OUTPUT_PATH + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp_path, REPORT_OUTPUT_PATH)


def main():
    overall_t0 = time.perf_counter()
    print("Pipeline version: includes robustness-aware Stage 5b refinement, "
          "all 8 labels searchable, "
          "Family A = {0,3,4}.")
    report = {
        'stages_completed': [],
        'dataset_path': DATASET_PATH,
        'family_a_labels': sorted(FAMILY_A),
        'pipeline_version': (
            'Robustness-aware Stage 5b perturbation refinement; '
            'all 8 labels searchable; Family A = {0,3,4}'
        ),
        'analysis_definition_change': (
            'Every label now exposes all real detection heuristics through '
            'overlay_heuristics and participates in the same weighted Monte '
            'Carlo search and five validation floors. The former native-gate '
            'and gate-calibrated scoring exemptions were removed. Label 6 '
            'also remains outside Family A, so reports generated under either '
            'prior architecture are stale.'
        ),
    }

    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: dataset not found at {DATASET_PATH}")
        print("Edit DATASET_PATH at the top of this script and re-run.")
        return

    # -------------------------------------------------------------------
    # STAGE 0: cache build + base weights
    # -------------------------------------------------------------------
    data = load_dataset(DATASET_PATH)
    checker = UnifiedHeuristicChecker()

    print("\n" + "=" * 80)
    print("STAGE 0: Building cross-label cache")
    print("=" * 80)
    t0 = time.perf_counter()
    cache = build_cross_label_cache(data, checker, verbose=True, progress_every=25000)
    t1 = time.perf_counter()
    print(f"Cache build took {t1 - t0:.1f}s")

    if cache.build_stats['errors']:
        print(f"\n{'!'*80}")
        print(f"STOP: checker raised exceptions during cache build: {cache.build_stats['errors']}")
        print(f"This should be EMPTY on the patched checker. Do not proceed until diagnosed.")
        print(f"{'!'*80}")
        return

    print("\nEntries per label:")
    for lbl in ALL_LABELS:
        print(f"  Label {lbl} ({LABEL_NAMES[lbl]}): {len(cache.indices_for_label(lbl)):,}")

    base_weights = build_base_weights(cache, checker, PHASE1_WEIGHTS_PATH)
    print("\nInitial heuristic counts per label (must be >0 for every searchable label):")
    any_empty = False
    for lbl in ALL_LABELS:
        n_heuristics = len(base_weights.get(lbl, {}))
        print(f"  Label {lbl} ({LABEL_NAMES[lbl]}): {n_heuristics} initial heuristic(s)")
        if n_heuristics == 0:
            any_empty = True
            print(f"  *** WARNING: label {lbl} has ZERO initial weights -- "
                  f"it will not be searchable. Verify PHASE1_WEIGHTS_PATH's "
                  f"content for this label before proceeding. ***")
    if any_empty:
        print("\n*** STOP: at least one label has zero initial weights. "
              "Do not start the full multi-hour run until this is fixed. ***")
        return

    report['entries_per_label'] = {LABEL_NAMES[l]: len(cache.indices_for_label(l)) for l in ALL_LABELS}
    report['base_weights_heuristic_counts'] = {
        LABEL_NAMES[lbl]: len(base_weights.get(lbl, {})) for lbl in ALL_LABELS
    }
    report['stages_completed'].append('cache_build')
    save_report(report)

    # -------------------------------------------------------------------
    # Stratified split (used by every subsequent stage)
    # -------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("Building stratified train/val/test split")
    print("=" * 80)
    split = stratified_split(cache, val_frac=0.15, test_frac=0.15, seed=42)
    print(f"train={len(split['train']):,}  val={len(split['val']):,}  test={len(split['test']):,}")
    report['split_sizes'] = {k: len(v) for k, v in split.items()}

    # -------------------------------------------------------------------
    # STAGE 1: penalty_lambda sweep
    # -------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"STAGE 1: penalty_lambda sweep {LAMBDA_SWEEP_VALUES} (reduced budget: {REDUCED_CONFIG})")
    print("=" * 80)
    t0 = time.perf_counter()
    sweep_result = run_penalty_lambda_sweep(
        cache, base_weights, split, lambda_values=LAMBDA_SWEEP_VALUES,
        seed=42, verbose=True, **REDUCED_CONFIG,
    )
    t1 = time.perf_counter()
    best_lambda = sweep_result['best_lambda']
    print(f"\nStage 1 took {t1-t0:.1f}s. Best lambda: {best_lambda}")

    report['stage1_lambda_sweep'] = {
        str(lam): {k: v for k, v in r.items() if k != 'weights_by_label'}
        for lam, r in sweep_result['results_by_lambda'].items()
    }
    report['best_lambda'] = best_lambda
    report['stages_completed'].append('lambda_sweep')
    save_report(report)

    # -------------------------------------------------------------------
    # STAGE 2: ablation (uniform vs phase1-frequency vs joint-optimized)
    # -------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STAGE 2: Ablation (uniform vs. Phase-1-frequency vs. joint-MC-optimized)")
    print("=" * 80)
    joint_weights_from_sweep = sweep_result['results_by_lambda'][best_lambda]['weights_by_label']
    # Fresh copy for the ablation's "phase1_frequency_derived" arm.
    phase1_weights_copy = {lbl: dict(w) for lbl, w in base_weights.items()}
    ablation_result = run_ablation(cache, split, joint_weights_from_sweep, phase1_weights_copy, verbose=True)

    report['stage2_ablation'] = ablation_result
    report['stages_completed'].append('ablation')
    save_report(report)

    # -------------------------------------------------------------------
    # STAGE 3: cross-validation
    # -------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"STAGE 3: {CV_N_SPLITS}-fold cross-validation (reduced budget: {REDUCED_CONFIG})")
    print("=" * 80)
    t0 = time.perf_counter()
    trainval_indices = split['train'] + split['val']
    cv_result = run_cross_validation(
        cache, base_weights, trainval_indices, n_splits=CV_N_SPLITS,
        penalty_lambda=best_lambda, seed=42, verbose=True, **REDUCED_CONFIG,
    )
    t1 = time.perf_counter()
    print(f"\nStage 3 took {t1-t0:.1f}s")

    report['stage3_cross_validation'] = cv_result
    report['stages_completed'].append('cross_validation')
    save_report(report)

    # -------------------------------------------------------------------
    # STAGE 4: multi-seed robustness (FULL budget)
    # -------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"STAGE 4: Multi-seed robustness, seeds={MULTISEED_SEEDS} (FULL budget: {FULL_CONFIG})")
    print("This stage runs the FULL designed search 5 times -- expect this to be the")
    print("single longest stage in the whole pipeline.")
    print("=" * 80)
    t0 = time.perf_counter()
    multiseed_result = run_multiseed_robustness(
        cache, base_weights, split, seeds=MULTISEED_SEEDS,
        penalty_lambda=best_lambda, verbose=True, **FULL_CONFIG,
    )
    t1 = time.perf_counter()
    print(f"\nStage 4 took {t1-t0:.1f}s")

    report['stage4_multiseed_robustness'] = multiseed_result
    report['stages_completed'].append('multiseed_robustness')
    save_report(report)

    # -------------------------------------------------------------------
    # STAGE 5: full-budget search for the pre-refinement candidate
    # -------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"STAGE 5: Full-budget search (config: {FULL_CONFIG}, lambda={best_lambda})")
    print("Trains on train+val combined. TEST remains untouched until after Stage 5b.")
    print("=" * 80)
    t0 = time.perf_counter()
    final_result = run_final_validated_search(
        cache, base_weights, split, best_lambda=best_lambda,
        seed=42, checkpoint_path=str(__import__('paths').HEURISTICS / "phase2_checkpoint_final_search.json"),
        verbose=True, **FULL_CONFIG,
    )
    t1 = time.perf_counter()
    print(f"\nStage 5 took {t1-t0:.1f}s")

    final_weights = final_result['search_result']['best_weights_by_label']

    report['stage5_final_search'] = {
        'pre_refinement_weights_by_label': final_weights,
        'search_objective': final_result['search_result']['best_objective'],
        'search_eval': final_result['search_result']['best_eval'],
    }
    report['stages_completed'].append('final_search')
    save_report(report)

    # -------------------------------------------------------------------
    # STAGE 5b: robustness-aware perturbation REFINEMENT
    # -------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STAGE 5b: Robust perturbation refinement (searching locally for")
    print("weights that preserve nominal floors/ranks and improve +/-5% stability)")
    print("=" * 80)
    refinement_result = run_perturbation_refinement(
        cache, split, final_weights,
        refinement_levels=[0.01, 0.02, 0.05],
        n_candidates_per_level=200,
        min_rank_stability=0.95,
        max_rounds=3,
        robustness_level=0.05,
        robustness_trials=20,
        robustness_shortlist_size=20,
        seed=REFINEMENT_SELECTION_SEED, verbose=True,
        checkpoint_path=str(__import__('paths').HEURISTICS / "phase2_checkpoint_refinement.json"),
    )

    weights_source = 'stage5_final_search'

    if refinement_result['improved']:
        before_robust = refinement_result['selection_robustness_before']
        after_robust = refinement_result['selection_robustness_after']
        print(f"\nRefinement adopted a more robust eligible neighbor: "
              f"selection pass rate "
              f"{before_robust['pass_rate_within_tolerance']*100:.1f}% -> "
              f"{after_robust['pass_rate_within_tolerance']*100:.1f}%")
        final_weights = refinement_result['refined_weights_by_label']
        weights_source = 'stage5b_refinement'
        report['stage5b_refinement'] = refinement_result
    else:
        print("\nRefinement found no eligible, more robust neighbor -- retaining "
              "Stage 5's original weights.")
        report['stage5b_refinement'] = refinement_result

    report['stages_completed'].append('perturbation_refinement')
    save_report(report)

    # -------------------------------------------------------------------
    # Freeze weights, then evaluate held-out TEST exactly once.
    # -------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("FINAL HELD-OUT TEST EVALUATION (weights are now frozen)")
    print("=" * 80)
    reported_test_eval = evaluate_joint(cache, split['test'], final_weights)
    reported_macro_f1_pass = (
        reported_test_eval['macro_f1'] >= FLOOR_MACRO_F1
    )
    reported_per_label_pass = {
        lbl: (
            reported_test_eval['per_label_f1'].get(lbl, 0.0)
            >= FLOOR_PER_LABEL_F1
        )
        for lbl in SEARCHABLE_LABELS
    }
    print(f"macro_f1={reported_test_eval['macro_f1']:.4f} "
          f"(floor {FLOOR_MACRO_F1}) -- "
          f"{'PASS' if reported_macro_f1_pass else 'FAIL'}")
    for lbl in ALL_LABELS:
        f1 = reported_test_eval['per_label_f1'].get(lbl, 0.0)
        print(f"  Label {lbl} ({LABEL_NAMES[lbl]:32s}): F1={f1:.4f} "
              f"(floor {FLOOR_PER_LABEL_F1}, "
              f"{'PASS' if reported_per_label_pass[lbl] else 'FAIL'})")

    report['final_selected_weights_by_label'] = final_weights
    report['final_held_out_test'] = {
        'weights_source': weights_source,
        'test_eval': reported_test_eval,
        'macro_f1_pass': reported_macro_f1_pass,
        'per_label_pass': reported_per_label_pass,
    }
    report['stages_completed'].append('final_held_out_test')
    save_report(report)

    # -------------------------------------------------------------------
    # STAGE 6: independent perturbation robustness AUDIT
    # -------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"STAGE 6: Perturbation robustness audit, levels={PERTURBATION_LEVELS}")
    print(f"n_trials_per_level={FINAL_ROBUSTNESS_N_TRIALS} (publication-grade; "
          f"~+/-1.9pp 95% CI near p=0.90), seed={FINAL_ROBUSTNESS_AUDIT_SEED}")
    print("=" * 80)
    perturbation_result = run_perturbation_robustness(
        cache, split, final_weights, perturbation_levels=PERTURBATION_LEVELS,
        n_trials_per_level=FINAL_ROBUSTNESS_N_TRIALS,
        seed=FINAL_ROBUSTNESS_AUDIT_SEED,
        evaluation_split='test', verbose=True,
    )

    report['stage6_perturbation_robustness'] = perturbation_result
    report['stages_completed'].append('perturbation_robustness')
    save_report(report)

    # -------------------------------------------------------------------
    # FINAL SUMMARY: go/no-go against every floor, stated plainly
    # -------------------------------------------------------------------
    overall_t1 = time.perf_counter()

    all_pass = (
        reported_macro_f1_pass
        and all(reported_per_label_pass.values())
        and cv_result['passed']
        and multiseed_result['passed']
        and perturbation_result['passed']
    )

    summary = {
        'overall_verdict': 'VALIDATED -- meets all go/no-go floors' if all_pass else
                            'DOES NOT MEET ALL FLOORS -- see individual stage results below',
        'macro_f1': reported_test_eval['macro_f1'],
        'macro_f1_floor': FLOOR_MACRO_F1,
        'macro_f1_pass': reported_macro_f1_pass,
        'per_label_f1_pass': reported_per_label_pass,
        'per_label_f1_floor': FLOOR_PER_LABEL_F1,
        'cv_std': cv_result['std_macro_f1'],
        'cv_std_floor': FLOOR_CV_STD,
        'cv_pass': cv_result['passed'],
        'multiseed_std': multiseed_result['std_macro_f1'],
        'multiseed_std_floor': FLOOR_MULTISEED_STD,
        'multiseed_pass': multiseed_result['passed'],
        'perturbation_pass_rate_at_5pct': perturbation_result['results_by_level'].get(0.05, {}).get('pass_rate_within_tolerance'),
        'perturbation_floor': FLOOR_PERTURBATION_PASS_RATE,
        'perturbation_pass': perturbation_result['passed'],
        'weights_source': weights_source,
        'best_lambda_chosen': best_lambda,
        'total_pipeline_seconds': overall_t1 - overall_t0,
        'total_pipeline_hours': (overall_t1 - overall_t0) / 3600,
    }

    report['final_summary'] = summary
    save_report(report)

    print("\n" + "=" * 80)
    print("PHASE 2 COMPLETE PIPELINE — FINAL SUMMARY")
    print("=" * 80)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nFull report (all stages, all numbers) saved to: {REPORT_OUTPUT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()