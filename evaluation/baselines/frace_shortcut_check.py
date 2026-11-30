"""Where does the signal of the FRACE window features come from?  VALIDATION ONLY (test is not touched).

One fixed XGBoost (max_depth 6, 200 trees, seed 0) per feature subset, trained on train, scored on val:
  - block number only (the FRACE temporal feature we dropped)
  - gas-price stats only / gas-limit stats only / outofGas + n_tx only / all 14 v1 features
  - v1 with gas price taken relative to the window median (removes the absolute, period-dependent level)
  - v1 computed on the background (normal / untagged) transactions only, and on the role-tagged ones only
    (roles are used here only to choose the transactions; this is a diagnostic, not a baseline)
usage: frace_shortcut_check.py -> ../outputs/frace_shortcut_check.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import f1_score
from frace_features import v1, LABELS, SPLITS, OUT


def score(Xt, yt, Xv, yv):
    p = XGBClassifier(max_depth=6, n_estimators=200, n_jobs=4, random_state=0).fit(Xt, yt).predict(Xv)
    return {"val_accuracy": float((p == yv).mean()), "val_macro_f1": float(f1_score(yv, p, average="macro"))}


def subset(ws, keep):
    X = []
    for w in ws:
        txs = [t for t in w["transactions"] if keep(t.get("role"))] or [{"gas": 0, "gasPrice": 0, "status": 1}]
        X.append(v1({"transactions": txs}))
    return np.array(X)


def main():
    ws = {s: json.load(open(SPLITS / f"{s}_raft.json", encoding="utf-8")) for s in ("train", "val")}
    y = {s: np.array([LABELS.index(str(w["label"])) for w in ws[s]]) for s in ws}
    z = np.load(OUT / "frace_features.npz"); X = {s: z[f"{s}_v1_X"] for s in ws}
    blk = {s: np.array([[np.median([int(t["blockNumber"]) for t in w["transactions"]])] for w in ws[s]]) for s in ws}
    rel = lambda A: np.delete(np.hstack([A[:, :5], A[:, 5:10] - A[:, [9]], A[:, 10:]]), 9, 1)
    bg = {s: subset(ws[s], lambda r: r in (None, "normal")) for s in ws}
    tag = {s: subset(ws[s], lambda r: r not in (None, "normal")) for s in ws}
    sets = {"block_number_only": blk, "gasPrice_stats_only": {s: X[s][:, 5:10] for s in ws},
            "gas_limit_stats_only": {s: X[s][:, :5] for s in ws}, "outofGas_and_n_tx_only": {s: X[s][:, 10:] for s in ws},
            "v1_all_14": X, "v1_gasPrice_relative_to_window_median": {s: rel(X[s]) for s in ws},
            "background_txs_only_all_14": bg, "background_txs_only_gas_limit": {s: bg[s][:, :5] for s in ws},
            "background_txs_only_n_tx": {s: bg[s][:, [13]] for s in ws},
            "role_tagged_txs_only_all_14": tag, "role_tagged_txs_only_gas_limit": {s: tag[s][:, :5] for s in ws}}
    res = {k: score(F["train"], y["train"], F["val"], y["val"]) for k, F in sets.items()}
    for k, r in res.items():
        print(f"{k:42s} acc {r['val_accuracy']:.3f}  macro-F1 {r['val_macro_f1']:.3f}")
    json.dump({"model": "XGBClassifier(max_depth=6, n_estimators=200, random_state=0)", "split": "train -> val", "results": res},
              open(OUT / "frace_shortcut_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
