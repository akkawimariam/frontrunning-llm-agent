"""Same-data comparison with FRACE (Zhang et al. 2025) (Section 6.7, Table 9).

FRACE is re-implemented and trained, tuned (Bayesian search, validation macro-F1) and tested on the same windows and splits,
over five random seeds (0-4):
  v1   window features: its gas features computed from the window, nine classes including benign
  v2   supplementary run on the attack windows with the labelled role transactions supplied, eight attack classes
Exact McNemar tests against the model alone and the final agent for every seed.

  features   FRACE features of all windows                       -> work/results/baselines/frace_features.npz
  shortcut   validation-only check of which feature groups drive FRACE
  train      python evaluation/baseline_frace.py train v1|v2     -> work/results/baselines/frace_<variant>_runs.json
  results    scores and McNemar tests from the stored or the new runs (CPU)  -> work/results/frace_results.json
usage: python evaluation/baseline_frace.py all | <step> [args]
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from run_step import dispatch, run

B = "evaluation/baselines/"
STEPS = {
    "features": (B + "frace_features.py", [], True, ""),
    "shortcut": (B + "frace_shortcut_check.py", [], True, ""),
    "train": (B + "train_frace.py", ["v1"], False, "variant v1|v2"),
    "results": (B + "make_frace_results.py", [], False, ""),
}

if __name__ == "__main__":
    _paths.ensure(_paths.RESULTS / "baselines")
    if len(_sys.argv) > 1 and _sys.argv[1] == "all":
        dispatch(STEPS, __doc__)   # features, shortcut
        for v in ("v1", "v2"):
            run(B + "train_frace.py", v)
        run(B + "make_frace_results.py")
    else:
        dispatch(STEPS, __doc__)
