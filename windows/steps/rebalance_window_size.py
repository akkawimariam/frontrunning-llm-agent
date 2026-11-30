"""Rebalance window-size (n_tx) SHAPE across train/val/test, per label
(2026-09-22 consistency-check fix, follow-up to the L7 and L2 fixes).

Found (check_subpattern_balance.py): several labels' n_tx bucket composition
differs sharply by split -- worst is L5 (train 37% of windows sized 1-3 vs
0% in test), also L1/L3/L4/benign/L2-residual at 3-11pp. Same root cause
family as the L2 attacker_tx-pattern confound: different splits apparently
drew from different construction-source mixes for the same label.

Fix: a general N-bucket version of the L2 fix. For each label, compute the
GLOBAL bucket-share (train+val+test combined), then greedily swap windows
between splits -- always a same-label window for a same-label window, never
touching any other label, never moving a window whose grouping_key is not a
GLOBAL SINGLETON (so no existing cluster is ever split and no new
cross-split leak is created) -- until each split's bucket composition is
within ~1 window of the global share, or no more safe moves are available.

Buckets: 1-3 / 4-7 / 8-12 / 13+ transactions (same as check_subpattern_balance.py).

In:  final_merged_splits_v14_l2_pattern_rebalanced/{train,val,test}_final_merged.json
Out: final_merged_splits_v15_size_rebalanced/{train,val,test}_final_merged.json
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, random
from pathlib import Path
from collections import Counter, defaultdict

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)
SRC = HERE / "final_merged_splits_v16_l0_trimmed"
OUT = HERE / "final_merged_splits_v17_l0_resized"
SEED = 17
SPLITS = ("train", "val", "test")
LABELS_TO_FIX = ["0"]  # 2026-09-22: post-trim re-tighten only, other labels already fixed


def gk(w):
    g = w.get("grouping_key") or {}
    if isinstance(g, dict):
        return (g.get("block_start"), g.get("block_end"))
    return g


def size_bucket(w):
    n = len(w.get("transactions") or [])
    if n <= 3:
        return "1-3"
    if n <= 7:
        return "4-7"
    if n <= 12:
        return "8-12"
    return "13+"


def rebalance_label(rows, label, key_count, rng, max_iters=20000):
    items = {s: [w for w in rows[s] if str(w.get("label")) == label] for s in SPLITS}
    N = {s: len(items[s]) for s in SPLITS}
    C = {s: Counter(size_bucket(w) for w in items[s]) for s in SPLITS}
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
            b = size_bucket(w)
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
    random.seed(SEED)
    rng = random.Random(SEED)
    rows = {}
    for split in SPLITS:
        rows[split] = json.load(open(SRC / f"{split}_final_merged.json", encoding="utf-8"))

    n0 = {s: len(rows[s]) for s in SPLITS}
    label_counts0 = {s: Counter(str(w.get("label")) for w in rows[s]) for s in SPLITS}

    for label in LABELS_TO_FIX:
        key_count = Counter()
        for s in SPLITS:
            for w in rows[s]:
                key_count[gk(w)] += 1

        before = {s: Counter(size_bucket(w) for w in rows[s] if str(w.get("label")) == label) for s in SPLITS}
        nb = {s: sum(before[s].values()) for s in SPLITS}
        print(f"\n=== label {label} BEFORE ===")
        for s in SPLITS:
            print(f"  {s}: n={nb[s]} " + " ".join(f"{b}={before[s].get(b,0)}({before[s].get(b,0)/max(nb[s],1):.1%})" for b in ("1-3","4-7","8-12","13+")))

        moves, N = rebalance_label(rows, label, key_count, rng)
        print(f"  moves: {len(moves)//2} swaps ({len(moves)} window relocations)")

        by_id = {}
        for s in SPLITS:
            for w in rows[s]:
                by_id[id(w)] = w

        move_out = defaultdict(set)  # split -> set(ids leaving)
        move_in = defaultdict(list)  # split -> list(windows arriving)
        for w, src, dest in moves:
            move_out[src].add(id(w))
            move_in[dest].append(w)

        new_rows = {}
        for s in SPLITS:
            kept = [w for w in rows[s] if id(w) not in move_out[s]]
            kept.extend(move_in[s])
            new_rows[s] = kept
        rows = new_rows

        after = {s: Counter(size_bucket(w) for w in rows[s] if str(w.get("label")) == label) for s in SPLITS}
        na = {s: sum(after[s].values()) for s in SPLITS}
        print(f"=== label {label} AFTER ===")
        for s in SPLITS:
            print(f"  {s}: n={na[s]} " + " ".join(f"{b}={after[s].get(b,0)}({after[s].get(b,0)/max(na[s],1):.1%})" for b in ("1-3","4-7","8-12","13+")))

        # ---- safety: this label's per-split count unchanged, other labels untouched ----
        assert na == nb, f"label {label}: per-split count changed {nb} -> {na}"
        n1 = {s: len(rows[s]) for s in SPLITS}
        assert n1 == n0, f"total split sizes changed: {n0} -> {n1}"
        lc1 = {s: Counter(str(w.get("label")) for w in rows[s]) for s in SPLITS}
        assert lc1 == label_counts0, f"other labels' counts changed after fixing {label}"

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
