"""Evidence quality: role naming and unsupported output (Sections 5.3 and 6.5.3, Table 5).

Role naming is scored on correctly labelled attack windows: strict = the transaction of the window's own case;
valid = also the same role in another case of the same class (mined_role_hashes.json, from the unified
dataset). Unsupported output = a cited transaction absent from the window, a role the class does not have,
evidence despite a wrong label, or an explanation that contradicts its own fields.

  continue      GPU: continue every answer that the 200-token accuracy run cut, up to 1,024 tokens, same
                model / prompt / greedy decoding (labels unchanged)   -> work/model_outputs/full_length/
  model         metrics of the model alone on the full-length answers                       (Table 5, left)
  mined-roles   all role hashes of the unified dataset, for the "valid" rule                -> mined_role_hashes.json
  resolver      role naming of the role resolver (test split, scored once)                  (Table 5, right)
  pipeline      unsupported output of the full pipeline (resolver names the evidence)       (Table 5, right)
  resolver-fit  refit the resolver on the training split (agent/resolver_fit.py) and tune its thresholds
                on validation (agent/resolver_tune.py); the released model is models/role_resolver

usage: python evaluation/evidence_metrics.py <step> [args]
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from run_step import dispatch, run

E = "evaluation/"
STEPS = {
    "continue": (E + "regen_full_length.py", ["--adapter-dir", str(_paths.ADAPTER)], False, "GPU"),
    "model": (E + "trust_metrics.py", ["--tiers", "tier2"], True, ""),
    "mined-roles": (E + "build_mined_role_hashes.py", [], True, "needs the unified dataset (Zenodo) in work/dataset"),
    "resolver": (E + "evaluate_resolver.py", ["--split", "test"], True, ""),
    "pipeline": (E + "trust_with_resolver.py", [], True, ""),
}

if __name__ == "__main__":
    if len(_sys.argv) > 1 and _sys.argv[1] == "resolver-fit":
        run("agent/resolver_fit.py")
        run("agent/resolver_tune.py")
    else:
        dispatch(STEPS, __doc__)
