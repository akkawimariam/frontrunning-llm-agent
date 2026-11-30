"""Fix CONSISTENCY_VERDICT: FAIL by equalising the per-label n_normal
distribution across train/val/test. Trim-only (never invents txs):

  for each flagged label:
    cap = min(p90(n_normal) over train, val, test)
    in EVERY window of that label in EVERY split:
      keep all role txs; among the normal txs keep the `cap` that sit
      closest (block-distance then tx-index) to the role txs; for benign
      (no roles) keep the `cap` with the tightest block spread around the
      window's centre.

Writes the splits back in place. Re-run audit_normal_tx_consistency.py after.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, statistics
from pathlib import Path

BASE = (__import__('paths').WINDOWS_WORK / "final_merged_splits_v7")
FLAGGED = {"benign", "0", "5", "7"}
ROLE_HASHES = ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx")


def bn_int(b):
    try:
        return int(str(b), 16) if str(b).startswith("0x") else int(b)
    except Exception:
        return None


def roleset(w):
    r = w.get("roles") or {}
    out = {str(r.get(k)).lower() for k in ROLE_HASHES if r.get(k)}
    for v in (w.get("attacker_tx_all") or []):
        if isinstance(v, str):
            out.add(v.lower())
    return out


def split_role_normal(w):
    rs = roleset(w)
    role, normal = [], []
    for t in w.get("transactions") or []:
        tag = (t.get("role") or "").lower()
        h = (t.get("hash") or "").lower()
        (role if (tag in ("attacker", "victim", "profit", "oracle") or h in rs) else normal).append(t)
    return role, normal


def n_normal(w):
    return len(split_role_normal(w)[1])


def q(xs, p):
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def main():
    data = {s: json.load(open(BASE / f"{s}_final_merged.json", encoding="utf-8"))
            for s in ("train", "val", "test")}

    # per-label cap = min MEDIAN(n_normal) across splits -> equalises the
    # metric the audit flags on. Trim every split down to it.
    caps = {}
    for lab in FLAGGED:
        meds = []
        for s in ("train", "val", "test"):
            vals = [n_normal(w) for w in data[s] if str(w.get("label")) == lab]
            if vals:
                meds.append(int(statistics.median(vals)))
        caps[lab] = max(3, min(meds)) if meds else 999
    print("caps (n_normal, = min median across splits):", caps)

    trimmed = 0
    for s in ("train", "val", "test"):
        for w in data[s]:
            lab = str(w.get("label"))
            if lab not in FLAGGED:
                continue
            role, normal = split_role_normal(w)
            cap = caps[lab]
            if len(normal) <= cap:
                continue
            if role:
                anchors = [bn_int(t.get("blockNumber")) for t in role if t.get("blockNumber") is not None]
                actr = statistics.mean(anchors) if anchors else 0

                def key(t):
                    b = bn_int(t.get("blockNumber"))
                    return (abs((b if b is not None else 10 ** 12) - actr),
                            bn_int(t.get("transactionIndex")) or 0)
            else:
                bns = [bn_int(t.get("blockNumber")) for t in normal if t.get("blockNumber") is not None]
                ctr = statistics.median(bns) if bns else 0

                def key(t):
                    b = bn_int(t.get("blockNumber"))
                    return (abs((b if b is not None else 10 ** 12) - ctr),
                            bn_int(t.get("transactionIndex")) or 0)

            keep = set(id(t) for t in sorted(normal, key=key)[:cap])
            keep |= set(id(t) for t in role)
            w["transactions"] = [t for t in (w.get("transactions") or []) if id(t) in keep]
            trimmed += 1
        json.dump(data[s], open(BASE / f"{s}_final_merged.json", "w", encoding="utf-8"))
    print(f"trimmed {trimmed} windows; rewrote splits")


if __name__ == "__main__":
    main()
