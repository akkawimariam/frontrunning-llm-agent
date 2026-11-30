"""Materialize the attacker-cluster tx_roles fix INTO the stored data (not just
at target-render time). target_format.build_tx_roles() already promotes any
transaction whose hash is in roles['attacker_tx_all'] from 'normal' to
'attacker' when building the TRAINING TARGET -- this is correct and already
wired into data_collator.py -- but the raw window['transactions'][i]['role']
field on disk still shows exactly one attacker per window (see
mev-classifier-l2-attacker-cluster-tx-roles-bug.md), which confuses any other
code that reads tx.role directly instead of going through build_tx_roles().

For every window (every label, not just L2 -- L0 has 88 affected windows too
per the memory note): every transaction whose hash is in attacker_tx_all (or
literally tagged attacker_tx/victim_tx/profit_tx/oracle_tx) gets its role
field set correctly; every other transaction gets 'normal'. Never touches
which transactions are IN the window, never changes the label, never changes
counts -- only the per-transaction 'role' string.

Builds on final_merged_splits_v11_discovery_matched (the discovery-size-matched
data); writes final_merged_splits_v12_roles_fixed. v11 is left untouched.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
import collections
from pathlib import Path

SRC = (__import__('paths').WINDOWS_WORK / "final_merged_splits_v11_discovery_matched")
OUT = (__import__('paths').WINDOWS_WORK / "final_merged_splits_v12_roles_fixed")
OUT.mkdir(exist_ok=True)

ROLE_FIELD_TO_TAG = {"attacker_tx": "attacker", "victim_tx": "victim", "profit_tx": "profit", "oracle_tx": "oracle"}


def norm(h):
    return (h or "").lower()


def fix_window(w):
    roles = w.get("roles") or {}
    tag_by_hash = {}
    # singular fields first
    for field, tag in ROLE_FIELD_TO_TAG.items():
        h = norm(roles.get(field))
        if h:
            tag_by_hash[h] = tag
    # then the cluster list -- promotes to 'attacker' unless a more specific tag already set
    for h in (roles.get("attacker_tx_all") or []):
        if isinstance(h, str):
            h = norm(h)
            if h and h not in tag_by_hash:
                tag_by_hash[h] = "attacker"

    before = collections.Counter((t.get("role") or "normal").lower() for t in w["transactions"])
    for t in w["transactions"]:
        h = norm(t.get("hash"))
        t["role"] = tag_by_hash.get(h, "normal")
    after = collections.Counter((t.get("role") or "normal").lower() for t in w["transactions"])
    return before, after


data = {s: json.load(open(SRC / f"{s}_final_merged.json", encoding="utf-8")) for s in ("train", "val", "test")}
by_label_changed = collections.Counter()
by_label_attacker_before = collections.defaultdict(list)
by_label_attacker_after = collections.defaultdict(list)

for s in ("train", "val", "test"):
    for w in data[s]:
        lab = str(w.get("label"))
        n_tx_before = len(w["transactions"])
        hashes_before = {norm(t.get("hash")) for t in w["transactions"]}
        before, after = fix_window(w)
        # safety: never change WHICH transactions are in the window, only their role tag
        assert len(w["transactions"]) == n_tx_before
        assert {norm(t.get("hash")) for t in w["transactions"]} == hashes_before
        if before != after:
            by_label_changed[lab] += 1
        by_label_attacker_before[lab].append(before.get("attacker", 0))
        by_label_attacker_after[lab].append(after.get("attacker", 0))

for lab in sorted(by_label_attacker_before, key=lambda x: (x != "benign", x)):
    nb = by_label_attacker_before[lab]
    na = by_label_attacker_after[lab]
    mean_b = sum(nb) / len(nb) if nb else 0
    mean_a = sum(na) / len(na) if na else 0
    print(f"label {lab:7s}: windows changed={by_label_changed.get(lab, 0):5d}/{len(nb):5d} | "
          f"mean attacker-tagged txs/window: {mean_b:.2f} -> {mean_a:.2f}")

for s in ("train", "val", "test"):
    json.dump(data[s], open(OUT / f"{s}_final_merged.json", "w", encoding="utf-8"))
print(f"\nwrote {OUT} -- v11 left untouched")
