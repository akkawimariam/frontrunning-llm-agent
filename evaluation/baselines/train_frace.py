"""FRACE classifier (Zhang et al. 2025, §4.3, Algorithm 1, Table 3) on the FRACE features of our windows.

Base models: XGBoost, GradientBoosting, RandomForest, MLP. Ensemble: soft voting, model k weighted by
accuracy_k / sum_j accuracy_j (Algorithm 1). Paper: weights from cross-validated accuracy; here: accuracy on
our validation split (the split exists for exactly this; test is never used for any choice).

Tuning: Bayesian optimisation (scikit-optimize BayesSearchCV, Gaussian-process surrogate) over the Table 3 search
space, one search per base model, N_ITER points each, objective = validation macro-F1 (same objective as the
Varun baseline), seed 0. PredefinedSplit = train vs validation; the chosen model is refit on TRAIN only.
Table 3 (column re-aligned: the PDF prints the search-space column two rows high; the best values fall inside
the re-aligned ranges):
  GradientBoosting max_depth Integer(100,300), n_estimators Integer(100,300)
  XGB              max_depth Integer(4,30),    n_estimators Integer(4,30)
  RandomForest     max_depth Integer(1,30),    n_estimators Integer(10,400), min_samples_split Integer(3,25)
  MLP              learning_rate_init Real(1e-3,0.5) (log-uniform), hidden_layer_sizes Integer(10,250) (one layer)
  voting {hard, soft}: chosen on validation (paper best = soft); flatten_transform / verbose do not change predictions.
Everything else = library defaults. The MLP gets inputs standardised on train (pipeline); trees get raw values.
Then seeds 0-4: every base model refit with random_state = seed, weights recomputed, ensemble scored.

usage: train_frace.py v1|v2|v2b  -> ../outputs/frace_<variant>_runs.json, frace_<variant>_models.pkl
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, time, pickle, warnings
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import PredefinedSplit
from sklearn.exceptions import ConvergenceWarning
from xgboost import XGBClassifier
from skopt import BayesSearchCV
from skopt.space import Integer, Real
from baselines_common import mcnemar, basis, OUT, LABELS, BENIGN

N_ITER = 40; SEEDS = [0, 1, 2, 3, 4]; MODELS = ["xgb", "gb", "rf", "mlp"]
SPACE = {"gb": {"max_depth": Integer(100, 300), "n_estimators": Integer(100, 300)},
         "xgb": {"max_depth": Integer(4, 30), "n_estimators": Integer(4, 30)},
         "rf": {"max_depth": Integer(1, 30), "n_estimators": Integer(10, 400), "min_samples_split": Integer(3, 25)},
         "mlp": {"mlpclassifier__learning_rate_init": Real(1e-3, 0.5, prior="log-uniform"),
                 "mlpclassifier__hidden_layer_sizes": Integer(10, 250)}}
PAPER_BEST = {"gb": {"max_depth": 134, "n_estimators": 275}, "xgb": {"max_depth": 20, "n_estimators": 6},
              "rf": {"max_depth": 19, "n_estimators": 384, "min_samples_split": 23},
              "mlp": {"learning_rate_init": 0.001, "hidden_layer_sizes": 100}, "voting": "soft"}


def make(name, seed, params=None):
    p = dict(params or {})
    if name == "gb":
        return GradientBoostingClassifier(random_state=seed, **p)
    if name == "xgb":
        return XGBClassifier(random_state=seed, n_jobs=4, tree_method="hist", **p)
    if name == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=4, **p)
    p = {k.replace("mlpclassifier__", ""): v for k, v in p.items()}
    if "hidden_layer_sizes" in p:
        p["hidden_layer_sizes"] = (int(p["hidden_layer_sizes"]),)
    return make_pipeline(StandardScaler(), MLPClassifier(random_state=seed, **p))


def labels_for(variant):
    return list(range(9)) if variant == "v1" else list(range(8))


def metrics(y, p, labs):
    y = np.asarray(y); p = np.asarray(p); per = {}
    for k in labs:
        tp = int(((y == k) & (p == k)).sum()); fp = int(((y != k) & (p == k)).sum()); fn = int(((y == k) & (p != k)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        per[LABELS[k]] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
                          "support": int((y == k).sum())}
    m = {"accuracy": float((y == p).mean()), "correct": int((y == p).sum()), "n": int(len(y)),
         "macro_f1": float(np.mean([per[LABELS[k]]["f1"] for k in labs])), "per_label": per}
    att = y != BENIGN; ben = y == BENIGN; alarm = (p != BENIGN) & (p >= 0)
    m["attack_recall"] = float(alarm[att].mean()); m["attack_recall_exact_label"] = float((p[att] == y[att]).mean())
    if ben.any():
        m |= {"false_alarms_benign_count": int(alarm[ben].sum()), "benign_windows": int(ben.sum()),
              "false_alarms_benign_pct": float(100 * alarm[ben].mean())}
    return m


def ensemble(probs, accs, voting):
    w = np.array(accs) / np.sum(accs)
    if voting == "soft":
        return np.tensordot(w, np.stack(probs), 1).argmax(1)
    votes = np.zeros_like(probs[0])
    for wk, pk in zip(w, probs):
        votes[np.arange(len(pk)), pk.argmax(1)] += wk
    return votes.argmax(1)


def load(variant):
    z = np.load(OUT / "frace_features.npz"); key = "v1" if variant == "v1" else "v2"
    D = {}
    for s in ("train", "val", "test"):
        X = z[f"{s}_{key}_X"]; y = z[f"{s}_y"]; ids = z[f"{s}_ids"]
        if key == "v2":
            idx = z[f"{s}_v2_idx"]; y = y[idx]; ids = ids[idx]
        if variant == "v2b":
            X = X[:, :5]
        D[s] = (X, y, list(ids))
    names = list(z[f"{key}_names"])
    return D, names[:5] if variant == "v2b" else names


def main(variant):
    t0 = time.time(); D, names = load(variant); labs = labels_for(variant)
    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, ids) = D["train"], D["val"], D["test"]
    Xtv = np.vstack([Xtr, Xva]); ytv = np.concatenate([ytr, yva]); ps = PredefinedSplit([-1] * len(ytr) + [0] * len(yva))
    out = {"variant": variant, "features": names, "n": {s: len(D[s][1]) for s in D}, "n_iter": N_ITER,
           "search_space": {m: {k: str(v) for k, v in s.items()} for m, s in SPACE.items()},
           "paper_best_values": PAPER_BEST, "chosen": {}, "search_log": {}, "runs": {}}
    for m in MODELS:
        t1 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            par = 8 if m == "gb" else 4   # GradientBoosting is single-threaded and slow at max_depth >= 100
            bs = BayesSearchCV(make(m, 0), SPACE[m], n_iter=N_ITER, cv=ps, scoring="f1_macro", n_points=par,
                               n_jobs=par, refit=False, random_state=0)
            bs.fit(Xtv, ytv)
        best = {k.replace("mlpclassifier__", ""): (v.item() if hasattr(v, "item") else v) for k, v in bs.best_params_.items()}
        out["chosen"][m] = best | {"val_macro_f1_seed0": float(bs.best_score_)}
        out["search_log"][m] = [{"params": {k: (v.item() if hasattr(v, "item") else v) for k, v in p.items()},
                                 "val_macro_f1": float(s)} for p, s in zip(bs.cv_results_["params"], bs.cv_results_["mean_test_score"])]
        print(variant, m, out["chosen"][m], f"{time.time() - t1:.0f}s", flush=True)
    params = {m: {k: v for k, v in out["chosen"][m].items() if k != "val_macro_f1_seed0"} for m in MODELS}
    B = basis(); true = B["true"]; models = {}
    for sd in SEEDS:
        probs_v, probs_t, accs, single = [], [], [], {}
        for m in MODELS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                mdl = make(m, sd, params[m]).fit(Xtr, ytr)
            pv, pt = mdl.predict_proba(Xva), mdl.predict_proba(Xte)
            accs.append(float((pv.argmax(1) == yva).mean())); probs_v.append(pv); probs_t.append(pt)
            single[m] = {"val": metrics(yva, pv.argmax(1), labs), "test": metrics(yte, pt.argmax(1), labs)}
            models[f"{m}|seed{sd}"] = mdl
        if sd == 0:   # voting rule chosen once on validation, seed 0
            vf1 = {v: metrics(yva, ensemble(probs_v, accs, v), labs)["macro_f1"] for v in ("soft", "hard")}
            voting = max(vf1, key=vf1.get); out["chosen"]["voting"] = voting; out["chosen"]["voting_val_macro_f1"] = vf1
        pv, pt = ensemble(probs_v, accs, voting), ensemble(probs_t, accs, voting)
        pred = {i: LABELS[k] for i, k in zip(ids, pt)}
        sub = {i: true[i] for i in ids}   # v2 / v2b: attack windows only
        out["runs"][sd] = {"weights_val_accuracy": dict(zip(MODELS, accs)),
                           "val": metrics(yva, pv, labs), "test": metrics(yte, pt, labs),
                           "mcnemar_vs_A_v23_alone": mcnemar(sub, B["A_v23_alone"], pred),
                           "mcnemar_vs_B_22_rules": mcnemar(sub, B["B_22_rules"], pred),
                           "single_models": single, "test_pred": pred}
        r = out["runs"][sd]["test"]
        print(variant, "seed", sd, "acc", round(r["accuracy"], 4), "mF1", round(r["macro_f1"], 4),
              "single acc", {m: round(single[m]["test"]["accuracy"], 4) for m in MODELS}, flush=True)
    out["seconds"] = time.time() - t0
    json.dump(out, open(OUT / f"frace_{variant}_runs.json", "w"), indent=1)
    pickle.dump(models, open(OUT / f"frace_{variant}_models.pkl", "wb"))
    print(f"done in {out['seconds']:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
