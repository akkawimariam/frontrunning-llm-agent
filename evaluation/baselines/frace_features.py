"""FRACE (Zhang et al., The Computer Journal 68(9), 2025) features on the dataset's windows.

Input: 9- llm model training/raft_splits_v19/{train,val,test}_raft.json (read-only).

FRACE feature groups (paper §4.2): temporal {block_timestamp, block_number}, economic {cost, gain, profit in ETH
and USD}, hash {frequency encoding of attack_hash, victim_hash}, gas {gas, gasPrice, outofGas}.

v1  (main, fair): window features only, no roles. 'role' is stripped first, as prompt_format.py does.
    Only the gas group can be computed without knowing which transactions are the attacker / victim:
      gas       log1p(gas limit)           mean, std, min, max, median over the window's txs
      gasPrice  log1p(gas price in gwei)   mean, std, min, max, median
      outofGas  count, fraction, any       (tx failed, status 0, and used its whole gas limit)
      n_tx
    = 14 values. Temporal features dropped (date shortcut on our chronological split), economic and hash
    features dropped (they need the attacker / victim transactions).
v2  (supplementary, privileged): gold roles given; 8 attack labels only (benign has no attacker).
      attacker tx: gas, gasPrice, outofGas, cost_eth, attack_hash frequency
      victim tx:   gas, gasPrice, outofGas, victim_hash frequency   (-1 when the label has no victim: L2, L6, L7)
      seq_cost_eth: cost summed over all attacker-side txs in the window (attacker_tx, attacker_tx_all, profit_tx)
    = 10 values. Includes the role schema (which roles exist), so it is an upper bound.
v2b (supplementary, privileged, no schema): the 5 attacker-tx values only, present for every attack label.

cost_eth = gasUsed x gasPrice / 1e18; when gasUsed is not stored, gas limit x gasPrice (upper bound).
Gain / profit are not stored anywhere in our data (no field in the source datasets), so they are not used.
USD values need a historical ETH price, which we do not have, and they also encode the date; not used.
Hash frequency = number of windows (all splits) in which that hash holds that role (paper eq. 5-6).

usage: frace_features.py -> ../outputs/frace_features.npz
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; OUT = (_paths.RESULTS / "baselines")
SPLITS = _paths.DATA
LABELS = ["0", "1", "2", "3", "4", "5", "6", "7", "benign"]
V1_NAMES = ([f"gas_{s}" for s in ("mean", "std", "min", "max", "median")] +
            [f"gasPrice_{s}" for s in ("mean", "std", "min", "max", "median")] +
            ["outofGas_count", "outofGas_frac", "outofGas_any", "n_tx"])
ATT = ["att_gas", "att_gasPrice", "att_outofGas", "att_cost_eth", "att_hash_freq"]
V2_NAMES = ATT + ["vic_gas", "vic_gasPrice", "vic_outofGas", "vic_hash_freq", "seq_cost_eth"]


def num(x):
    return int(x, 0) if isinstance(x, str) else int(x)


def out_of_gas(t):
    """status 0 and the whole gas limit consumed; unknown status / gasUsed -> 0."""
    try:
        return float(num(t["status"]) == 0 and num(t["gasUsed"]) >= num(t["gas"]))
    except (KeyError, TypeError, ValueError):
        return 0.0


def lgas(t):
    return float(np.log1p(num(t["gas"])))


def lprice(t):
    return float(np.log1p(num(t["gasPrice"]) / 1e9))


def cost_eth(t):
    used = num(t["gasUsed"]) if t.get("gasUsed") is not None else num(t["gas"])
    return used * num(t["gasPrice"]) / 1e18


def v1(w):
    txs = w["transactions"]; g = np.array([lgas(t) for t in txs]); p = np.array([lprice(t) for t in txs])
    o = np.array([out_of_gas(t) for t in txs]); st = lambda a: [a.mean(), a.std(), a.min(), a.max(), np.median(a)]
    return st(g) + st(p) + [o.sum(), o.mean(), float(o.any()), len(txs)]


def v2(w, freq):
    r = w["roles"]; by = {t["hash"].lower(): t for t in w["transactions"]}
    a = by[r["attacker_tx"].lower()]
    att = [lgas(a), lprice(a), out_of_gas(a), cost_eth(a), freq["attacker_tx"][r["attacker_tx"].lower()]]
    v = by.get((r.get("victim_tx") or "").lower())
    vic = [lgas(v), lprice(v), out_of_gas(v), freq["victim_tx"][r["victim_tx"].lower()]] if v else [-1.0] * 4
    side = {r["attacker_tx"].lower()} | {h.lower() for h in (r.get("attacker_tx_all") or [])}
    if r.get("profit_tx"):
        side.add(r["profit_tx"].lower())
    return att + vic + [sum(cost_eth(by[h]) for h in side if h in by)]


def main():
    raw = {s: json.load(open(SPLITS / f"{s}_raft.json", encoding="utf-8")) for s in ("train", "val", "test")}
    freq = {k: Counter(w["roles"][k].lower() for ws in raw.values() for w in ws if w["roles"].get(k))
            for k in ("attacker_tx", "victim_tx")}
    arrs = {"v1_names": np.array(V1_NAMES), "v2_names": np.array(V2_NAMES)}
    for s, ws in raw.items():
        stripped = [{**w, "transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]} for w in ws]
        arrs[f"{s}_v1_X"] = np.array([v1(w) for w in stripped], dtype=np.float64)
        arrs[f"{s}_y"] = np.array([LABELS.index(str(w["label"])) for w in ws])
        arrs[f"{s}_ids"] = np.array([w["window_id"] for w in ws])
        att = [i for i, w in enumerate(ws) if str(w["label"]) != "benign"]
        arrs[f"{s}_v2_idx"] = np.array(att)
        arrs[f"{s}_v2_X"] = np.array([v2(ws[i], freq) for i in att], dtype=np.float64)
        print(s, len(ws), "windows;", len(att), "attack windows")
    np.savez(OUT / "frace_features.npz", **arrs)
    for k in ("attacker_tx", "victim_tx"):
        print(k, "hash frequency distribution:", sorted(Counter(freq[k].values()).items()))


if __name__ == "__main__":
    main()
