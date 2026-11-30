"""Monte Carlo perturbation audit of the final heuristic weights (Section 3.4.2, stage 6).

Every weight is multiplied by an independent random factor within +/- delta and re-normalised; a trial is
stable when test macro-F1 changes by at most 0.01. 1,000 trials at each delta in {1, 2, 5, 10, 20} %,
seed 42, on the held-out test split. Success criterion: >= 90 % stable trials at delta = 5 %.

The same audit is the last stage of optimize_weights.py; this script re-runs it alone on the frozen weights
of the final run (heuristics/results/phase2_full_report.json, "final_selected_weights_by_label"), with the
identical cache, split and function (weights_validation.run_perturbation_robustness).

usage: python heuristics/monte_carlo.py [--report heuristics/results/phase2_full_report.json]
       -> work/heuristics/monte_carlo_audit.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import json
from pathlib import Path

from heuristic_definitions import UnifiedHeuristicChecker
from weights_core import build_cross_label_cache
from weights_validation import stratified_split, run_perturbation_robustness

PERTURBATION_LEVELS = [0.01, 0.02, 0.05, 0.10, 0.20]     # = optimize_weights.PERTURBATION_LEVELS
N_TRIALS = 1000                                           # = optimize_weights.FINAL_ROBUSTNESS_N_TRIALS
AUDIT_SEED = 42                                           # = optimize_weights.FINAL_ROBUSTNESS_AUDIT_SEED


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default=str(Path(__file__).resolve().parent / "results" / "phase2_full_report.json"))
    ap.add_argument("--dataset", default=str(_paths.DATASET / "unified_dataset_all_8_labels.json"),
                    help="merged unified dataset BEFORE the L6/L7 de-duplication")
    ap.add_argument("--out", default=str(_paths.HEURISTICS / "monte_carlo_audit.json"))
    a = ap.parse_args()
    report = json.load(open(a.report, encoding="utf-8"))
    weights = {int(k): v for k, v in report["final_selected_weights_by_label"].items()}
    data = json.load(open(a.dataset, encoding="utf-8"))
    cache = build_cross_label_cache(data, UnifiedHeuristicChecker(), verbose=True, progress_every=25000)
    split = stratified_split(cache, val_frac=0.15, test_frac=0.15, seed=42)
    res = run_perturbation_robustness(cache, split, weights, perturbation_levels=PERTURBATION_LEVELS,
                                      n_trials_per_level=N_TRIALS, seed=AUDIT_SEED,
                                      evaluation_split="test", verbose=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, default=str)
    print(f"passed: {res.get('passed')}  -> {a.out}")


if __name__ == "__main__":
    main()
