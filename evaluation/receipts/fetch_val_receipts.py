"""fetch receipts (topics) for all txs of VAL-split true L6/L7 windows -> receipts_val_l67.jsonl (for validating L6/L7 guard rules)"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys
from pathlib import Path
import log_tool as l67_tool
l67_tool.CACHE = _paths.VAL_RECEIPTS
d = json.load(open(_paths.VAL_FILE))
hs = [t["hash"] for w in d if w["label"] in (6, 7) for t in w["transactions"]]
rec = l67_tool.load_cache()
print("val L6/L7 windows", sum(w["label"] in (6, 7) for w in d), "txs", len(set(h.lower() for h in hs)), "cached", len(rec), flush=True)
print("failed", l67_tool.fetch(hs, rec, workers=8, rps=12), flush=True)
print("VAL FETCH DONE", flush=True)
