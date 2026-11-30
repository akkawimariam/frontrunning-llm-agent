"""Collect, per label, every attacker / victim / profit tx hash of ALL mined cases (0- Datasets/unified_dataset_all_8_labels_v2.json,
212,605 cases before down-sampling). Used only for the 'valid alternative' role score: a named transaction that is a real
mined attack transaction of the same label, but not the one case the window was built for."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, re, collections
from pathlib import Path
HERE = _paths.TRAINING / "role_resolver"   # fitted models and tuning logs
HERE.mkdir(parents=True, exist_ok=True)
SRC = _paths.DATASET / "unified_dataset_all_8_labels.json"
HX = re.compile(r"0x[0-9a-fA-F]{64}")
out = collections.defaultdict(lambda: {"attacker": set(), "victim": set(), "profit": set(), "oracle": set()})
for e in json.load(open(SRC, encoding="utf-8")):
    lab = str(e.get("label"))
    o = out[lab]
    for h in HX.findall(str(e.get("attackTx") or "")) + HX.findall(str(e.get("attacker_transactions") or "")):
        o["attacker"].add(h.lower())
    for h in HX.findall(str(e.get("victimTx") or "")):
        o["victim"].add(h.lower())
    for h in HX.findall(str(e.get("profitTx") or "")):
        o["profit"].add(h.lower())
    if lab == "6":
        m = re.search(r"oracle_tx[^0-9a-fA-Fx]*(0x[0-9a-fA-F]{64})", str(e.get("victim_details") or "") + str(e.get("attacker_details") or ""))
        if m:
            out[lab]["oracle"].add(m.group(1).lower())
res = {lab: {k: sorted(v) for k, v in d.items()} for lab, d in out.items()}
json.dump(res, open(_paths.RESULTS / "mined_role_hashes.json", "w"))
print({lab: {k: len(v) for k, v in d.items()} for lab, d in res.items()})
