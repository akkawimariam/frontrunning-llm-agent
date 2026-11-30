"""Factory that adapts raft_prompt.format_prompt_raft to the collator's
`format_prompt_fn(window, max_normal_transactions=, max_normal_attack=,
max_normal_benign=)` signature.

Wiring in full_scale_train.py (behind --raft-store):

    if args.raft_store:
        from raft_format_prompt import make_raft_format_prompt
        _fp = make_raft_format_prompt(args.raft_store, tier_override=None)
    else:
        _fp = format_prompt_role_stripped
    # pass _fp everywhere format_prompt_role_stripped was passed
    # (collator `format_prompt_fn=`, and run_proxy_eval's prompt = ...).

Per-row tier comes from window["raft_tier"] (set by build_raft_dataset.py:
tier 3 for most TRAIN rows, tier 0 for the dropout fraction, tier 3 for
val/test). `tier_override` forces a tier for eval ablation.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
from pathlib import Path

_STORE_CACHE = {}


def _load_store(path):
    p = str(path)
    if p not in _STORE_CACHE:
        raw = json.load(open(p, encoding="utf-8"))
        _STORE_CACHE[p] = {w.get("window_id"): w for w in raw}
    return _STORE_CACHE[p]


def make_raft_format_prompt(store_path, tier_override=None):
    from prompt_builder import format_prompt_raft
    store = _load_store(store_path)

    def _fp(window, max_normal_transactions=None, max_normal_attack=None,
            max_normal_benign=None):
        tier = tier_override if tier_override is not None else int(window.get("raft_tier", 0))
        nbrs = window.get("raft_neighbours") or []
        return format_prompt_raft(
            window, nbrs, store, tier,
            max_normal_transactions=max_normal_transactions,
            max_normal_attack=max_normal_attack,
            max_normal_benign=max_normal_benign,
        )

    return _fp


def make_corrupted_format_prompt(store_path, confusable_map):
    """For the causal-dependency check: swap each row's neighbours for
    neighbours of a CONFUSABLE label (plausible, not random)."""
    from prompt_builder import format_prompt_raft
    store = _load_store(store_path)
    by_label = {}
    for w in store.values():
        by_label.setdefault(str(w.get("label")), []).append(w)

    def _fp(window, max_normal_transactions=None, max_normal_attack=None,
            max_normal_benign=None):
        true = str(window.get("label"))
        wrong = confusable_map.get(true, true)
        pool = by_label.get(wrong, [])
        fake = []
        for i, w in enumerate(pool[:5]):
            fake.append({"sim": 0.9 - i * 0.05, "window_id": w.get("window_id"),
                         "label": wrong, "roles": w.get("roles") or {},
                         "n_tx": len(w.get("transactions") or [])})
        return format_prompt_raft(
            window, fake, store, 3,
            max_normal_transactions=max_normal_transactions,
            max_normal_attack=max_normal_attack,
            max_normal_benign=max_normal_benign,
        )

    return _fp


# structurally confusable label pairs (for corrupted-context eval)
CONFUSABLE = {
    "0": "1", "1": "0", "2": "0", "3": "4", "4": "3",
    "5": "4", "6": "7", "7": "1", "benign": "2",
}
