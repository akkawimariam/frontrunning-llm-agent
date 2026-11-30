"""Same-data comparison with FRACE (Zhang et al. 2025) and the published detection time (Section 6.7, Table 8).

FRACE is re-implemented and trained, tuned (Bayesian search, validation macro-F1) and tested on the same
windows and splits, over five random seeds (0-4):
  v1   window features: its gas features computed from the window, nine classes incl. benign  (Table 8)
  v2   supplementary run on the attack windows with the labelled role transactions supplied
  v2b  attacker transaction only (reported in the notes)
McNemar exact tests against the model alone and the live agent, every seed, largest p reported.

Varun et al. (2022) is re-implemented only for the detection-time comparison ("about 1-2 ms per window
off the chain", Section 6.7.2): its features, MLP and gas-price LSTM are trained and timed per window.

  features   FRACE features of all windows                       -> work/results/baselines/frace_features.npz
  basis      per-window predictions of the model alone and the 22-rule agent (paired tests)
  shortcut   validation-only check of which feature groups drive FRACE
  train      python evaluation/baseline_frace.py train v1|v2|v2b
  results    assemble frace_results.json / frace_summary.md (needs varun-results)
  varun-features / varun-train / varun-seq / varun-results / varun-timing
usage: python evaluation/baseline_frace.py all | <step> [args]
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from run_step import dispatch, run

B = "evaluation/baselines/"
STEPS = {
    "features": (B + "frace_features.py", [], True, ""),
    "basis": (B + "basis_preds.py", [], True, "needs evaluate_agent.py test first"),
    "shortcut": (B + "frace_shortcut_check.py", [], True, ""),
    "train": (B + "train_frace.py", ["v1"], False, "variant v1|v2|v2b"),
    "varun-features": (B + "varun_features.py", [], True, ""),
    "varun-train": (B + "train_varun_mlp.py", [], True, ""),
    "varun-seq": (B + "train_seq_extension.py", [], True, ""),
    "varun-results": (B + "make_varun_results.py", [], True, ""),
    "varun-timing": (B + "time_inference.py", [], True, ""),
    "results": (B + "make_frace_results.py", [], False, ""),
}

if __name__ == "__main__":
    _paths.ensure(_paths.RESULTS / "baselines")
    if len(_sys.argv) > 1 and _sys.argv[1] == "all":
        dispatch(STEPS, __doc__)   # features, basis, shortcut, varun-*
        for v in ("v1", "v2", "v2b"):
            run(B + "train_frace.py", v)
        run(B + "make_frace_results.py")
    else:
        dispatch(STEPS, __doc__)
