"""Exact McNemar test (Section 5.3, "Statistical testing").

Two systems evaluated on the same windows are compared using only the windows on which exactly one of
them is correct; the p-value is the two-sided exact binomial probability (same formula as
evaluation/agent_test_scores.py and evaluation/frace/frace_common.py).

usage:
  python evaluation/mcnemar.py A_raw.jsonl B_raw.jsonl        # two generation files of evaluate_model.py
Each file has one JSON object per line with at least window_id, true, pred.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import math


def exact_mcnemar(n01: int, n10: int) -> float:
    """two-sided exact binomial p-value for the discordant counts n01 and n10."""
    n = n01 + n10
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)


def mcnemar(true: dict, a: dict, b: dict) -> dict:
    """true / a / b map window_id -> label; returns discordant counts and the exact p-value."""
    n01 = sum(a[k] == true[k] and b[k] != true[k] for k in true)
    n10 = sum(b[k] == true[k] and a[k] != true[k] for k in true)
    return {"only_first_correct": n01, "only_second_correct": n10, "p_value": exact_mcnemar(n01, n10)}


def load_raw(path) -> tuple:
    true, pred = {}, {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            true[r["window_id"]] = str(r["true"])
            pred[r["window_id"]] = str(r["pred"])
    return true, pred


if __name__ == "__main__":
    if len(_sys.argv) != 3:
        print(__doc__)
        _sys.exit(1)
    ta, pa = load_raw(_sys.argv[1])
    tb, pb = load_raw(_sys.argv[2])
    ids = sorted(set(ta) & set(tb))
    assert all(ta[i] == tb[i] for i in ids), "the two files disagree on the true labels"
    res = mcnemar({i: ta[i] for i in ids}, {i: pa[i] for i in ids}, {i: pb[i] for i in ids})
    print(json.dumps({"windows": len(ids), **res}, indent=1))
