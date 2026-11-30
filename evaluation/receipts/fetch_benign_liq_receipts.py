"""fetch receipts for benign_l6_liq windows (val + test) -> receipts_benign_liq.jsonl"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys
from pathlib import Path
import log_tool as l67_tool
l67_tool.CACHE = _paths.BENIGN_LIQ_RECEIPTS
hs = []
for s in ("val", "test"):
    d = json.load(open(_paths.DATA / f"{s}_raft.json"))
    hs += [t["hash"] for w in d if w["window_id"].startswith("benign_l6_liq") for t in w["transactions"]]
rec = l67_tool.load_cache()
print("txs", len(set(h.lower() for h in hs)), "cached", len(rec), flush=True)
print("failed", l67_tool.fetch(hs, rec), flush=True); print("DONE", flush=True)
