"""loop_v3 live segment (2026-10-04): FROZEN v23 + tier-2 routed RAG (+ learned RAG rules via env CLEAN_LOOP_RULES
when set) over FRESH stream windows; saves EVERY decision (full window embedded for non-benign calls).
Copy of clean_loop_r2/audit_run.py with an explicit output path; resumable. No referee here (post.py judges)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import argparse, json, sys, time, os
from pathlib import Path
HERE = _paths.FEEDBACK_REPLAY   # cycle state (cycle<k>_live.jsonl, summaries, metrics.jsonl)
import lesson_store as ls
from model_verdict import load_recording_windows, real_verdict_fn
ap = argparse.ArgumentParser()
ap.add_argument("--adapter-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ranges", required=True); ap.add_argument("--start", type=int, default=1100)
ap.add_argument("--n-per-range", type=int, default=250)
a = ap.parse_args()
wins = []
for r in a.ranges.split(","):
    rows = load_recording_windows(r)
    wins += [(r, a.start + i, tip, w) for i, (tip, w) in enumerate(rows[a.start:a.start + a.n_per_range])]
print(f"[live] {len(wins)} windows, rules env={os.environ.get('CLEAN_LOOP_RULES')}", flush=True)
fn = real_verdict_fn(a.adapter_dir, 2, 512, lora_merge=True, lessons_placement="before_response", lessons_style="worked_example")
import router as content_router
out = Path(a.out)
done = set()
if out.exists():
    for l in open(out, encoding="utf-8"):
        if l.strip():
            d = json.loads(l); done.add((d["range"], d["idx"]))
print(f"[live] resuming, {len(done)} already done", flush=True)
t0 = time.time(); nflag = 0; n_new = 0
for i, (rng_name, idx, tip, w) in enumerate(wins):
    if (rng_name, idx) in done:
        continue
    [p] = fn([w], apply_lessons=False, lesson_store_obj={})
    parse_fail = not isinstance(p, dict) or not p
    p = p if isinstance(p, dict) else {}
    lab = "parse_fail" if parse_fail else ls._normalize_label(p)
    row = {"range": rng_name, "idx": idx, "tip": tip, "family": ls.window_family(w),
           "router": sorted(str(c) for c in content_router.route(w.get("transactions") or [])),
           "label": str(lab), "roles": {k: p.get(k) for k in ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx")},
           "tx_roles": p.get("tx_roles"), "n_tx": len(w.get("transactions") or [])}
    if lab and lab not in ("benign",):
        nflag += 1
        row["window"] = w
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")
    n_new += 1
    if n_new % 50 == 0:
        print(f"  [live] {len(done)+n_new}/{len(wins)} flagged(new)={nflag} {(time.time()-t0)/n_new:.2f}s/win", flush=True)
print(f"[live] DONE: {len(done)+n_new}/{len(wins)} windows, flagged(new) {nflag}", flush=True)
