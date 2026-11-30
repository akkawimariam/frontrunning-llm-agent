"""Retrain data-prep: make gold_guided / manual_fallback windows look like what
honest 'discovered' construction (the same code path live/replay uses) actually
produces for that label, instead of padding them out to the wider forced-tier cap.

Every window in train/val/test is matched back to its ORIGINAL build_v6_windows.py
construction tier (discovered / gold_guided / manual_fallback) via transaction-hash
overlap against the raw checkpoint (v6_windows.jsonl). For each label, the target
context-transaction count is the MEDIAN n_normal among that label's CURRENT
'discovered'-tier windows (i.e. measured on today's dataset, after any earlier
per-label trimming, not the raw pre-trim sizes). Every gold_guided/manual_fallback
window of that label is then trimmed toward that target: role transactions
(attacker/victim/profit/oracle, incl. attacker_tx_all cluster hashes) are NEVER
removed; among the remaining "normal" transactions, the ones kept are those
closest to the role transactions by (block-distance, tx-index) -- the same
selection rule normalize_v7_normal_txs.py already uses, for consistency.
'discovered'-tier windows themselves are left untouched (they ARE the target).
Windows that can't be confidently matched to a tier (hash overlap < 2) are left
untouched and counted separately -- never guessed at.

Writes a NEW split directory (does not touch final_merged_splits_v10).
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
import statistics
from pathlib import Path

SRC = (__import__('paths').WINDOWS_WORK / "final_merged_splits_v10")
RAW = (__import__('paths').WINDOWS_WORK / "v6_windows.jsonl")
OUT = (__import__('paths').WINDOWS_WORK / "final_merged_splits_v11_discovery_matched")
OUT.mkdir(exist_ok=True)

ROLE_KEYS = ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx")
MIN_OVERLAP = 2


def norm(h):
    return (h or "").lower()


def bn_int(b):
    try:
        return int(str(b), 16) if str(b).startswith("0x") else int(b)
    except Exception:
        return None


def roleset(w):
    r = w.get("roles") or {}
    out = {norm(r.get(k)) for k in ROLE_KEYS if r.get(k)}
    for v in (r.get("attacker_tx_all") or []):
        if isinstance(v, str):
            out.add(norm(v))
    return out


def split_role_normal(w):
    rs = roleset(w)
    role, normal = [], []
    for t in w.get("transactions") or []:
        tag = (t.get("role") or "").lower()
        h = norm(t.get("hash"))
        (role if (tag in ("attacker", "victim", "profit", "oracle") or h in rs) else normal).append(t)
    return role, normal


# ---- 1. index the raw v6 build by hash-set -> status ----
raw = []
with RAW.open(encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("status") in ("discovered", "gold_guided", "manual_fallback"):
            hs = frozenset(norm(t.get("hash")) for t in (r.get("transactions") or []))
            if hs:
                raw.append((hs, r["status"]))


def match_status(final_hashes):
    best_status, best_ov = None, 0
    for hs, status in raw:
        ov = len(hs & final_hashes)
        if ov > best_ov:
            best_status, best_ov = status, ov
    return (best_status, best_ov) if best_ov >= MIN_OVERLAP else (None, best_ov)


# ---- 2. load current splits, match every window to its tier ----
data = {s: json.load(open(SRC / f"{s}_final_merged.json", encoding="utf-8")) for s in ("train", "val", "test")}
tier_of = {}          # id(w) -> status
unmatched = 0
for s in ("train", "val", "test"):
    for w in data[s]:
        fh = frozenset(norm(t.get("hash")) for t in w.get("transactions") or [])
        status, ov = match_status(fh)
        tier_of[id(w)] = status
        if status is None:
            unmatched += 1
print(f"windows: {sum(len(v) for v in data.values())} | unmatched (left untouched): {unmatched}")

# ---- 3. per-label target = median n_normal among CURRENT discovered-tier windows ----
by_label_discovered_nn = {}
for s in ("train", "val", "test"):
    for w in data[s]:
        if tier_of.get(id(w)) != "discovered":
            continue
        lab = str(w.get("label"))
        _, normal = split_role_normal(w)
        by_label_discovered_nn.setdefault(lab, []).append(len(normal))

target_n_normal = {lab: int(statistics.median(v)) for lab, v in by_label_discovered_nn.items() if v}
print("target n_normal per label (median of 'discovered'-tier windows):", target_n_normal)

# ---- 4. trim gold_guided / manual_fallback windows toward that target ----
report = {}
for s in ("train", "val", "test"):
    for w in data[s]:
        status = tier_of.get(id(w))
        if status not in ("gold_guided", "manual_fallback"):
            continue
        lab = str(w.get("label"))
        target = target_n_normal.get(lab)
        if target is None:
            continue
        role, normal = split_role_normal(w)
        if len(normal) <= target:
            continue  # already at or below the honest-discovery size -- leave it
        if role:
            anchors = [bn_int(t.get("blockNumber")) for t in role if t.get("blockNumber") is not None]
            actr = statistics.mean(anchors) if anchors else 0

            def key(t):
                b = bn_int(t.get("blockNumber"))
                return (abs((b if b is not None else 10 ** 12) - actr), bn_int(t.get("transactionIndex")) or 0)
        else:
            bns = [bn_int(t.get("blockNumber")) for t in normal if t.get("blockNumber") is not None]
            ctr = statistics.median(bns) if bns else 0

            def key(t):
                b = bn_int(t.get("blockNumber"))
                return (abs((b if b is not None else 10 ** 12) - ctr), bn_int(t.get("transactionIndex")) or 0)

        before = len(w["transactions"])
        keep = set(id(t) for t in sorted(normal, key=key)[:target])
        keep |= set(id(t) for t in role)
        w["transactions"] = sorted(
            [t for t in w["transactions"] if id(t) in keep],
            key=lambda t: (bn_int(t.get("blockNumber")) or 0, bn_int(t.get("transactionIndex")) or 0),
        )
        after = len(w["transactions"])
        r = report.setdefault(lab, {"windows_trimmed": 0, "before_sizes": [], "after_sizes": []})
        r["windows_trimmed"] += 1
        r["before_sizes"].append(before)
        r["after_sizes"].append(after)

for lab, r in sorted(report.items()):
    print(f"label {lab:7s}: trimmed {r['windows_trimmed']:4d} windows | "
          f"median size before={statistics.median(r['before_sizes']):4.0f} -> after={statistics.median(r['after_sizes']):4.0f}")

for s in ("train", "val", "test"):
    json.dump(data[s], open(OUT / f"{s}_final_merged.json", "w", encoding="utf-8"))
print(f"\nwrote {OUT} (train/val/test) -- final_merged_splits_v10 left untouched")

# ---- 5. safety check: was any role transaction ever removed? ----
bad = 0
for s in ("train", "val", "test"):
    orig = {w["window_id"]: w for w in json.load(open(SRC / f"{s}_final_merged.json", encoding="utf-8"))}
    for w in data[s]:
        ow = orig.get(w["window_id"])
        if not ow:
            continue
        orole = roleset(ow)
        nowhash = {norm(t.get("hash")) for t in w["transactions"]}
        if not orole.issubset(nowhash):
            bad += 1
print(f"SAFETY CHECK -- windows where a role transaction went missing: {bad} (must be 0)")
