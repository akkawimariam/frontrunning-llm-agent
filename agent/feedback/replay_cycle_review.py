"""Cycle analysis (CPU). usage: python agent/feedback/replay_cycle_review.py <cycle> [--val-only --rules-upto N]
 1. system decision per live window: model answer -> L6/L7 log tool (baseline) -> guard rules learned BEFORE this cycle
 2. audit: the fixed auditor on every PUBLISHED alarm: veto = confirmed mistake, pass/abstain = manual review list
 3. validation replay: stored tier-3 outputs -> log tool -> guard rules (same rule set)
Writes cycle<k>_summary.json and cycle<k>_review.jsonl; appends a line to metrics.jsonl."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, collections, argparse, time
from pathlib import Path
HERE = _paths.FEEDBACK_REPLAY   # cycle state (cycle<k>_live.jsonl, summaries, metrics.jsonl)
import log_tool as l67_tool, guard_rules as guard
from auditor import judge, CHECKS

ap = argparse.ArgumentParser()
ap.add_argument("cycle", type=int); ap.add_argument("--val-only", action="store_true")
ap.add_argument("--rules-upto", type=int, default=None, help="default: cycle-1 (rules learned before this cycle)")
a = ap.parse_args()
K = a.cycle; UPTO = a.rules_upto if a.rules_upto is not None else K - 1
rules = guard.load_rules(UPTO)
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}


def score(pairs):
    labs = sorted({t for t, _ in pairs}); f1 = {}; rec = {}
    for l in labs:
        tp = sum(t == l and p == l for t, p in pairs); fp = sum(t != l and p == l for t, p in pairs); fn = sum(t == l and p != l for t, p in pairs)
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        f1[l] = 2 * pr * rc / (pr + rc) if pr + rc else 0; rec[l] = round(rc, 3)
    return {"acc": round(sum(t == p for t, p in pairs) / len(pairs), 4), "macro_f1": round(sum(f1.values()) / len(f1), 4), "recall": rec}


# ---- validation replay ------------------------------------------------------------------------------
_paths.unpack_receipts()
val = {w["window_id"]: w for w in json.load(open(_paths.VAL_FILE, encoding="utf-8"))}
rec_val = l67_tool.load_cache([_paths.VAL_RECEIPTS, _paths.BENIGN_LIQ_RECEIPTS, _paths.TEST_RECEIPTS])
pairs = []
for l in open(_paths.STORED_OUTPUTS / "val_tier3_texts.jsonl", encoding="utf-8"):
    r = json.loads(l); t, p = str(r["true"]), str(r["pred"]); w = val[r["window_id"]]
    if p in ("6", "7"):
        p = l67_tool.decide(w, rec_val)[0] or p
    p = guard.apply(strip(w), p, rules)[0]
    pairs.append((t, p))
valreplay = score(pairs)
print(f"[post] validation replay with {len(rules)} guard rules (upto cycle {UPTO}): {valreplay}")
if a.val_only:
    sys.exit(0)

# ---- live cycle -------------------------------------------------------------------------------------
rows = [json.loads(l) for l in open(HERE / f"cycle{K}_live.jsonl") if l.strip()]
alarms = [r for r in rows if r["label"] not in ("benign", "parse_fail") and "window" in r]
rec = l67_tool.load_cache()
need = [t["hash"] for r in alarms if r["label"] in ("6", "7") for t in r["window"]["transactions"]]
failed = l67_tool.fetch(need, rec)
guard.reload_receipts()          # make freshly fetched live receipts visible to receipt-based guard rules
C = collections.Counter(); per = collections.defaultdict(collections.Counter); review = []; mistakes = []
for r in rows:
    lab = r["label"]
    if lab == "parse_fail":
        C["parse_fail"] += 1; continue
    if lab == "benign":
        continue
    if "window" not in r:            # model output had no recognisable label (e.g. "None")
        C["unrecognised_label"] += 1; continue
    w = r["window"]; C["raw_alarms"] += 1
    raw_v, raw_why = judge(w, lab) if lab in CHECKS else ("abstain", "no check")
    C["raw_confirmed_mistakes"] += raw_v == "veto"
    l1 = lab
    if lab in ("6", "7"):
        d, why = l67_tool.decide(w, rec)
        if d and d != lab:
            C["log_tool_relabels"] += 1; l1 = d
    l2, rid = guard.apply(w, l1, rules)
    if rid:
        C["guard_blocked"] += 1; per[l1]["guard_blocked"] += 1; continue
    C["published_alarms"] += 1
    v, why = judge(w, l2) if l2 in CHECKS else ("abstain", "no check")
    per[l2][v] += 1
    item = {"range": r["range"], "idx": r["idx"], "family": r.get("family"), "label": l2, "model_label": lab,
            "verdict": v, "why": why, "roles": r.get("roles")}
    if v == "veto":
        C["confirmed_mistakes"] += 1; mistakes.append(item)
    else:
        review.append(item)
n = len(rows)
summary = {"cycle": K, "time": time.strftime("%Y-%m-%d %H:%M"), "windows": n, "guard_rules_active": [r["id"] for r in rules],
           "counts": dict(C), "per_100": {k: round(100 * C[k] / n, 2) for k in ("raw_alarms", "published_alarms", "confirmed_mistakes", "raw_confirmed_mistakes")},
           "published_by_label": {l: dict(c) for l, c in sorted(per.items())}, "receipt_fetch_failed": failed,
           "mistake_patterns": collections.Counter(f"L{m['label']}|{m['family']}|{m['why'][:60]}" for m in mistakes).most_common(),
           "validation_replay": valreplay}
json.dump(summary, open(HERE / f"cycle{K}_summary.json", "w"), indent=1)
with open(HERE / f"cycle{K}_review.jsonl", "w") as f:
    for it in review + mistakes:
        f.write(json.dumps(it) + "\n")
with open(HERE / "metrics.jsonl", "a") as f:
    f.write(json.dumps({k: summary[k] for k in ("cycle", "time", "windows", "guard_rules_active", "per_100", "validation_replay")}) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k != "validation_replay"}, indent=1))
