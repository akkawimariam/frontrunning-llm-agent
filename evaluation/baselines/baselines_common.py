"""Shared helpers: window aggregation, metrics, exact McNemar ."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import math, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; OUT = (_paths.RESULTS / "baselines")
LABELS = ["0", "1", "2", "3", "4", "5", "6", "7", "benign"]; BENIGN = 8


def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p); per = {}
    for k, l in enumerate(LABELS):
        tp = int(((y == k) & (p == k)).sum()); fp = int(((y != k) & (p == k)).sum()); fn = int(((y == k) & (p != k)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        per[l] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "support": int((y == k).sum())}
    att = y != BENIGN; ben = y == BENIGN; alarm = (p != BENIGN) & (p >= 0)   # p = -1: unparseable output = no alarm
    return {"accuracy": float((y == p).mean()), "correct": int((y == p).sum()), "n": int(len(y)),
            "macro_f1": float(np.mean([per[l]["f1"] for l in LABELS])), "per_label": per,
            "attack_recall": float(alarm[att].mean()),
            "attack_recall_exact_label": float((p[att] == y[att]).mean()),
            "false_alarms_benign_count": int(alarm[ben].sum()), "benign_windows": int(ben.sum()),
            "false_alarms_benign_pct": float(100 * alarm[ben].mean()), "unparsed": int((p < 0).sum())}


def mcnemar(true, a, b):
    """exact two-sided binomial McNemar on the windows where exactly one system is correct."""
    n01 = sum(a[k] == true[k] and b[k] != true[k] for k in true); n10 = sum(b[k] == true[k] and a[k] != true[k] for k in true); n = n01 + n10
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return {"only_first_correct": n01, "only_second_correct": n10, "p_value": p}

