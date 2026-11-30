"""Varun et al. MLP baseline on the v23 windows, two set-ups:
  ovr     = Varun's original style: one binary MLP per class (one-vs-rest), combined by the highest probability
  9class  = one 9-class MLP (L0-L7 + benign), the main comparison
Architecture as published: sigmoid hidden units, scikit-learn MLPClassifier (Adam). Paper hidden layers = (10, 10).
Input = the window aggregate of the 7 per-tx features (common.aggregate), standardised on train.

Grid (validation macro-F1, seed 0; test never used for any choice):
  hidden {(10,10) paper, (32,32), (64,64)} x alpha {1e-4, 1e-3, 1e-2} x lr {1e-3, 1e-2} x epochs {50, 200}
  x class balancing {none, balanced sample weights}  = 72 configs per set-up.
The reported main row keeps the paper's (10,10) and takes the best of its 24 configs; the best wider config is
reported as a capacity check. Each chosen config is then run with seeds 0-4.
usage: train_varun_mlp.py -> ../outputs/varun_mlp_runs.json, ../outputs/varun_mlp_models.pkl
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, itertools, warnings, pickle, time
import numpy as np
from joblib import Parallel, delayed
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from baselines_common import load_features, aggregate, metrics, mcnemar, basis, OUT, LABELS, AGG_NAMES

GRID = [dict(hidden=h, alpha=a, lr=l, epochs=e, balance=b) for h, a, l, e, b in itertools.product(
    [(10, 10), (32, 32), (64, 64)], [1e-4, 1e-3, 1e-2], [1e-3, 1e-2], [50, 200], ["none", "balanced"])]
SEEDS = [0, 1, 2, 3, 4]


def weights(y, balance):
    if balance == "none":
        return None
    cnt = np.bincount(y); return (len(y) / (len(cnt) * cnt))[y]


def mlp(cfg, seed):
    return MLPClassifier(hidden_layer_sizes=cfg["hidden"], activation="logistic", solver="adam", alpha=cfg["alpha"],
                         learning_rate_init=cfg["lr"], max_iter=cfg["epochs"], tol=0.0, n_iter_no_change=cfg["epochs"] + 1,
                         early_stopping=False, random_state=seed)


def fit(setup, cfg, seed, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if setup == "9class":
            m = mlp(cfg, seed); m.fit(X, y, sample_weight=weights(y, cfg["balance"])); return m
        ms = []
        for k in range(len(LABELS)):
            yk = (y == k).astype(int); m = mlp(cfg, seed); m.fit(X, yk, sample_weight=weights(yk, cfg["balance"])); ms.append(m)
        return ms


def predict_proba(setup, m, X):
    if setup == "9class":
        return m.predict_proba(X)
    return np.stack([mk.predict_proba(X)[:, 1] for mk in m], 1)


def run_cfg(setup, cfg, seed, D):
    m = fit(setup, cfg, seed, D["train"][0], D["train"][1])
    return m, {s: predict_proba(setup, m, D[s][0]).argmax(1) for s in ("val", "test")}


def main():
    t0 = time.time(); F = load_features(); sc = StandardScaler()
    Xtr = np.array([aggregate(f) for f in F["train"][0]]); sc.fit(Xtr)
    D = {s: (sc.transform(np.array([aggregate(f) for f in F[s][0]])), F[s][1], F[s][2]) for s in ("train", "val", "test")}
    B = basis(); true = B["true"]; ids = D["test"][2]
    out = {"input_features": AGG_NAMES, "grid": {}, "chosen": {}, "runs": {}, "scaler": "StandardScaler fit on train aggregates"}
    models = {"scaler": sc}
    for setup in ("ovr", "9class"):
        res = Parallel(n_jobs=8)(delayed(lambda c: run_cfg(setup, c, 0, D)[1]["val"])(c) for c in GRID)
        grid = [{**c, "hidden": list(c["hidden"]), "val_macro_f1": metrics(D["val"][1], p)["macro_f1"],
                 "val_accuracy": metrics(D["val"][1], p)["accuracy"]} for c, p in zip(GRID, res)]
        out["grid"][setup] = grid
        paper = max([g for g in grid if g["hidden"] == [10, 10]], key=lambda g: g["val_macro_f1"])
        wide = max([g for g in grid if g["hidden"] != [10, 10]], key=lambda g: g["val_macro_f1"])
        for tag, g in (("paper_arch", paper), ("capacity_check", wide)):
            cfg = {k: (tuple(v) if k == "hidden" else v) for k, v in g.items() if k in GRID[0]}
            out["chosen"][f"{setup}|{tag}"] = {k: g[k] for k in GRID[0]} | {"val_macro_f1_seed0": g["val_macro_f1"]}
            seeds = {}
            for sd in SEEDS:
                m, pr = run_cfg(setup, cfg, sd, D)
                pt = {i: LABELS[k] for i, k in zip(ids, pr["test"])}
                seeds[sd] = {"val": metrics(D["val"][1], pr["val"]), "test": metrics(D["test"][1], pr["test"]),
                             "mcnemar_vs_A_v23_alone": mcnemar(true, B["A_v23_alone"], pt),
                             "mcnemar_vs_B_22_rules": mcnemar(true, B["B_22_rules"], pt), "test_pred": pt}
                models[f"{setup}|{tag}|seed{sd}"] = m
            out["runs"][f"{setup}|{tag}"] = seeds
            print(setup, tag, out["chosen"][f"{setup}|{tag}"],
                  "test acc", [round(seeds[s]["test"]["accuracy"], 4) for s in SEEDS],
                  "mF1", [round(seeds[s]["test"]["macro_f1"], 4) for s in SEEDS], flush=True)
    json.dump(out, open(OUT / "varun_mlp_runs.json", "w"), indent=1)
    pickle.dump(models, open(OUT / "varun_mlp_models.pkl", "wb"))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
