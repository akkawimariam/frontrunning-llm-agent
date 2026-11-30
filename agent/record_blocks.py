"""
build_bench.py -- CPU-only stage of the per-block latency simulation.

Replays a recording tip by tip (same order as recorded, same rolling caches
as live) under several network conditions and times, per tip:
  build_wall_s      wall time of build_windows_for_range (RPC + window build)
  rpc_sum_s         sum of recorded latency of the calls served (not wall: calls overlap)
  n_windows / n_new windows after cross-tip dedup (what the model really sees)

Conditions:
  comms_free  : latency_scale 0, rate limiter off  -> pure compute of the build
  as_recorded : latency_scale 1, production 80 req/s limiter
  bad_network : latency_scale 2, production limiter
Also dumps the NEW windows of every tip to <name>.windows.jsonl for the GPU
(verdict) stage, so the model stage is timed on exactly these windows.

GPU-free. Usage:  python latency_sim/build_bench.py --name recent_a
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths as _paths_cfg

import chain_tool            # noqa: E402
import continuous_ingest     # noqa: E402
import rpc_sim               # noqa: E402

CONDITIONS = {
    "comms_free": dict(latency_scale=0.0, rate_limit=False),
    "as_recorded": dict(latency_scale=1.0, rate_limit=True),
    "bad_network_2x": dict(latency_scale=2.0, rate_limit=True),
}


def window_digest(window) -> str:
    # same definition as continuous_pipeline._window_content_digest (copied so
    # this script never imports the model stack)
    txs = [{k: v for k, v in tx.items() if not str(k).startswith("_")}
           for tx in (window.get("transactions") or []) if isinstance(tx, dict)]
    return hashlib.sha1(json.dumps(txs, sort_keys=True, default=str).encode()).hexdigest()


def run_condition(cond, store, meta, rpc, dump_windows_to=None):
    prov = rpc_sim.install(chain_tool, rpc, "replay", store, head=max(meta["tips"]) + 5, **CONDITIONS[cond])
    seen, rows = set(), []
    dump = open(dump_windows_to, "w", encoding="utf-8") if dump_windows_to else None
    for t in meta["tips"]:
        prov.reset_counters()
        t0 = time.perf_counter()
        wins = continuous_ingest.build_windows_for_range(
            t - meta["lookback"] + 1, t, rpc_url=rpc,
            max_transactions_per_window=meta["max_window_tx"], window_builder=meta["builder"],
            ext_back_blocks=meta.get("ext_back_blocks", 5))
        wall = time.perf_counter() - t0
        new = []
        for w in wins:
            d = window_digest(w)
            if d not in seen:
                seen.add(d)
                new.append(w)
        if dump:
            for i, w in enumerate(new):
                dump.write(json.dumps({"tip": t, "idx": i, "window": w}, default=str) + "\n")
        rows.append({"tip": t, "n_windows": len(wins), "n_new": len(new),
                     "build_wall_s": round(wall, 4), "rpc_calls": prov.n_calls,
                     "rpc_sum_s": round(prov.sum_recorded_latency, 4),
                     "rpc_by_method": dict(prov.by_method)})
    if dump:
        dump.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    a = ap.parse_args()
    rec = _paths_cfg.RECORDINGS
    meta = json.loads((rec / f"{a.name}.meta.json").read_text())
    store = rpc_sim.load_store(rec / f"{a.name}.rpc.jsonl.gz")
    import event_anchored_window
    event_anchored_window.ORACLE_SCAN_BACK = meta.get("oracle_scan_back", 5)
    rpc = "http://replay.invalid"   # never contacted in replay mode

    out = {"name": a.name, "lookback": meta["lookback"], "builder": meta["builder"], "conditions": {}}
    for cond in a.conditions.split(","):
        dump = rec / f"{a.name}.windows.jsonl" if cond == "comms_free" else None
        rows = run_condition(cond, store, meta, rpc, dump)
        out["conditions"][cond] = rows
        walls = sorted(r["build_wall_s"] for r in rows)
        print(f"[{cond}] tips={len(rows)} build mean={sum(walls)/len(walls):.2f}s "
              f"p95={walls[int(0.95*(len(walls)-1))]:.2f}s  new/tip mean="
              f"{sum(r['n_new'] for r in rows)/len(rows):.1f}")
    out["live_network_recorded"] = meta["live_network_per_tip"]
    (rec / f"{a.name}.build_bench.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
