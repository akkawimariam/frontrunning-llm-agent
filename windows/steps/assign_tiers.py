"""Assign a knowledge tier to every row of the training/validation/test splits.

rag/router.py selects the knowledge from the window's own transactions (no
window-builder metadata, no embedding index; same on training and live data), so
this script only decides, per row, which of the 4 content tiers it renders at.
The context text is built later by prompt_builder.format_prompt_routed(window, tier).

Tier meanings (see prompt_builder.build_context_routed):
  tier 0  bare                          -- no retrieved context
  tier 1  + heuristics/definitions + disambiguation for the routed label(s)
  tier 2  + Monte Carlo heuristic weights
  tier 3  + MI / co-occurrence relationships

TRAIN: a mix across all 4 tiers (28% tier 0, 24% each tier 1-3), so that the
model sees every prompt form and the tier ablation compares forms it was trained on.

VAL/TEST: tier 3 for every row; the evaluation overrides the tier per row for the
ablation study, so the stored value is only a default.

Out: raft_splits_v11/{train,val,test}_raft.json (same rows + raft_tier field)."""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, argparse, random
from pathlib import Path
from collections import Counter
import router as content_router

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)


def assign_train_tier(rng: random.Random, dropout: float) -> int:
    if rng.random() < dropout:
        return 0
    # remaining mass split evenly across tier 1/2/3
    return rng.choice([1, 2, 3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default=str(HERE / "final_merged_splits_v22_l2_capped"))
    ap.add_argument("--out-dir", default=str(__import__("paths").DATA))
    ap.add_argument("--dropout", type=float, default=0.28,
                     help="fraction of TRAIN rows rendered at tier 0 (bare)")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()

    sd = Path(a.splits_dir)
    out = Path(a.out_dir)
    out.mkdir(exist_ok=True)

    for split in ("train", "val", "test"):
        rows = json.load(open(sd / f"{split}_final_merged.json", encoding="utf-8"))
        rng = random.Random(a.seed)  # fresh, deterministic per split
        tier_counts = Counter()
        routed_counts = Counter()  # how many rows actually got a non-empty route
        label_tier_counts = {}  # label -> Counter(tier)

        for w in rows:
            if split == "train":
                tier = assign_train_tier(rng, a.dropout)
            else:
                tier = 3
            w["raft_tier"] = tier
            tier_counts[tier] += 1

            candidates = content_router.route(w.get("transactions") or [])
            if candidates:
                routed_counts["routed"] += 1
            else:
                routed_counts["unrouted"] += 1

            lbl = str(w.get("label"))
            label_tier_counts.setdefault(lbl, Counter())[tier] += 1

        out_path = out / f"{split}_raft.json"
        json.dump(rows, open(out_path, "w", encoding="utf-8"))

        n = len(rows)
        tier_str = ", ".join(f"tier{t}={tier_counts[t]}({tier_counts[t]/n:.0%})" for t in (0, 1, 2, 3))
        print(f"[raft v2] {split}: {n} rows -> {out_path}")
        print(f"           {tier_str}")
        print(f"           router coverage: routed={routed_counts['routed']}/{n} "
              f"({routed_counts['routed']/n:.0%}), unrouted={routed_counts['unrouted']}")

        if split == "train":
            print("           per-label tier spread (train):")
            for lbl in sorted(label_tier_counts, key=lambda x: (x.isdigit() is False, x)):
                c = label_tier_counts[lbl]
                total = sum(c.values())
                spread = ", ".join(f"t{t}={c.get(t,0)}" for t in (0, 1, 2, 3))
                print(f"             label {lbl:8s} n={total:5d}  {spread}")

    print(f"[raft v2] no neighbour store copied -- format_prompt_routed needs none.")


if __name__ == "__main__":
    main()
