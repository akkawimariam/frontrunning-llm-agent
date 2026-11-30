"""Rebalance L5's attacker/victim block-gap sub-pattern across train/val/test
(2026-09-22 follow-up, same family as rebalance_l2_pattern_splits.py /
rebalance_window_size_splits.py).

Found: L5 (auction reactive overbid) has 4 structural sub-cases by how many
blocks separate the attacker's rebid from the victim's original bid --
gap=0 (same block), gap=1, gap=2, gap=3 (won't appear as anything else; the
data only contains 0-3). Sanity check showed these 4 buckets are unevenly
spread across splits, e.g. gap=1: train 32% / val 37% / test 20%; gap=3(>2):
train 30% / val 20% / test 39%. Small class (442 total) so the swings are
real, not just percentage noise from a small denominator (raw counts checked
directly).

Fix: identical method to rebalance_window_size_splits.py's general N-bucket
swap-pair algorithm, restricted to label "5" only. Compute the GLOBAL
bucket-share (train+val+test combined), then greedily swap a pair of L5
windows between two splits (one moving each direction) until every split's
bucket composition is within ~1 window of the global share. Only ever moves
a window whose grouping_key is a GLOBAL SINGLETON (exists in exactly one
window in the whole dataset), so no existing cluster is split and no new
cross-split leakage is created. Total split sizes and every other label's
per-split count are asserted unchanged.

In:  final_merged_splits_v19_trimmed/{train,val,test}_final_merged.json
Out: final_merged_splits_v20_l5_rebalanced/{train,val,test}_final_merged.json
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, random
from pathlib import Path
from collections import Counter, defaultdict

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)
SRC = HERE / "final_merged_splits_v19_trimmed"
OUT = HERE / "final_merged_splits_v20_l5_rebalanced"
SEED = 17
SPLITS = ("train", "val", "test")
LABEL = "5"


def gk(w):
    g = w.get("grouping_key") or {}
    if isinstance(g, dict):
        return (g.get("block_start"), g.get("block_end"))
    return g


def tx_by_hash(w):
    return {t.get("hash"): t for t in (w.get("transactions") or [])}


def block_gap_bucket(w):
    r = w.get("roles") or {}
    by_h = tx_by_hash(w)
    at = by_h.get(r.get("attacker_tx"))
    vt = by_h.get(r.get("victim_tx"))
    if at is None or vt is None:
        return "unknown"
    gap = (at.get("blockNumber") or 0) - (vt.get("blockNumber") or 0)
    return f"gap={gap}" if gap in (0, 1, 2, 3) else "gap>3"


def rebalance_label(rows, label, key_count, rng, max_iters=20000):
    items = {s: [w for w in rows[s] if str(w.get("label")) == label] for s in SPLITS}
    N = {s: len(items[s]) for s in SPLITS}
    C = {s: Counter(block_gap_bucket(w) for w in items[s]) for s in SPLITS}
    buckets = set()
    for s in SPLITS:
        buckets |= set(C[s].keys())
    total_by_bucket = Counter()
    for s in SPLITS:
        total_by_bucket.update(C[s])
    total = sum(N.values())
    global_pct = {b: total_by_bucket[b] / total for b in buckets}
    target = {s: {b: global_pct[b] * N[s] for b in buckets} for s in SPLITS}
    excess = {s: {b: C[s].get(b, 0) - target[s][b] for b in buckets} for s in SPLITS}

    pool = {s: defaultdict(list) for s in SPLITS}
    for s in SPLITS:
        for w in items[s]:
            b = block_gap_bucket(w)
            if key_count[gk(w)] == 1:
                pool[s][b].append(w)
    for s in SPLITS:
        for b in pool[s]:
            rng.shuffle(pool[s][b])

    moves = []  # (window, src_split, dest_split)
    for _ in range(max_iters):
        best = None
        for s in SPLITS:
            for b in buckets:
                v = excess[s].get(b, 0)
                if v > 0.5 and pool[s][b]:
                    if best is None or v > best[2]:
                        best = (s, b, v)
        if best is None:
            break
        S, B, _ = best
        cand = [(r, excess[r].get(B, 0)) for r in SPLITS if r != S]
        cand.sort(key=lambda x: x[1])
        R, rv = cand[0]
        if rv >= -0.5:
            break
        r_opts = [b2 for b2 in buckets if b2 != B and pool[R][b2]]
        if not r_opts:
            excess[S][B] -= 1  # can't service this excess unit, drop it to avoid stalling
            continue
        r_opts.sort(key=lambda b2: excess[S].get(b2, 0))  # S's biggest deficit bucket first
        B2 = r_opts[0]
        wS = pool[S][B].pop()
        wR = pool[R][B2].pop()
        moves.append((wS, S, R))
        moves.append((wR, R, S))
        excess[S][B] -= 1
        excess[R][B] += 1
        excess[R][B2] -= 1
        excess[S][B2] += 1

    return moves, N


def main():
    rng = random.Random(SEED)
    rows = {}
    for split in SPLITS:
        rows[split] = json.load(open(SRC / f"{split}_final_merged.json", encoding="utf-8"))

    n0 = {s: len(rows[s]) for s in SPLITS}
    label_counts0 = {s: Counter(str(w.get("label")) for w in rows[s]) for s in SPLITS}

    key_count = Counter()
    for s in SPLITS:
        for w in rows[s]:
            key_count[gk(w)] += 1

    before = {s: Counter(block_gap_bucket(w) for w in rows[s] if str(w.get("label")) == LABEL) for s in SPLITS}
    nb = {s: sum(before[s].values()) for s in SPLITS}
    print("=== L5 BEFORE ===")
    for s in SPLITS:
        print(f"  {s}: n={nb[s]} " + " ".join(
            f"{b}={before[s].get(b,0)}({before[s].get(b,0)/max(nb[s],1):.1%})"
            for b in ("gap=0", "gap=1", "gap=2", "gap=3")))

    moves, N = rebalance_label(rows, LABEL, key_count, rng)
    print(f"  moves: {len(moves)//2} swaps ({len(moves)} window relocations)")

    move_out = defaultdict(set)
    move_in = defaultdict(list)
    for w, src, dest in moves:
        move_out[src].add(id(w))
        move_in[dest].append(w)

    new_rows = {}
    for s in SPLITS:
        kept = [w for w in rows[s] if id(w) not in move_out[s]]
        kept.extend(move_in[s])
        new_rows[s] = kept
    rows = new_rows

    after = {s: Counter(block_gap_bucket(w) for w in rows[s] if str(w.get("label")) == LABEL) for s in SPLITS}
    na = {s: sum(after[s].values()) for s in SPLITS}
    print("=== L5 AFTER ===")
    for s in SPLITS:
        print(f"  {s}: n={na[s]} " + " ".join(
            f"{b}={after[s].get(b,0)}({after[s].get(b,0)/max(na[s],1):.1%})"
            for b in ("gap=0", "gap=1", "gap=2", "gap=3")))

    # ---- safety assertions ----
    assert na == nb, f"label 5: per-split count changed {nb} -> {na}"
    n1 = {s: len(rows[s]) for s in SPLITS}
    assert n1 == n0, f"total split sizes changed: {n0} -> {n1}"
    lc1 = {s: Counter(str(w.get("label")) for w in rows[s]) for s in SPLITS}
    assert lc1 == label_counts0, f"other labels' counts changed: {label_counts0} -> {lc1}"

    ids_before = {w.get("window_id") for s in SPLITS for w in json.load(open(SRC / f"{s}_final_merged.json", encoding="utf-8"))}
    ids_after = {w.get("window_id") for s in SPLITS for w in rows[s]}
    assert ids_before == ids_after, "window_id set changed overall"
    assert sum(len(rows[s]) for s in SPLITS) == len(ids_after), "duplicate window_id introduced"

    OUT.mkdir(exist_ok=True)
    for s in SPLITS:
        json.dump(rows[s], open(OUT / f"{s}_final_merged.json", "w", encoding="utf-8"))
    print(f"\n[rebalance] wrote {OUT}")


if __name__ == "__main__":
    main()
