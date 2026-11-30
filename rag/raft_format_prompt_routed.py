"""Factory that adapts raft_prompt.format_prompt_routed to the collator's
`format_prompt_fn(window, max_normal_transactions=, max_normal_attack=,
max_normal_benign=)` signature -- the routed-RAG counterpart of
raft_format_prompt.make_raft_format_prompt.

No neighbour search: format_prompt_routed derives its context straight from
window["transactions"] via content_router.route(), so this factory needs no
embedding index. It DOES optionally take store_path -- a path to a TRAIN
windows JSON file -- for tier3 worked examples (reinstated 2026-09-22,
picked by the routed candidate label(s) instead of similarity search; see
raft_prompt.pick_worked_examples). Per-row tier comes from
window["raft_tier"] (set by build_raft_dataset_v2.py: a genuine mix of
0/1/2/3 for TRAIN, tier 3 default for VAL/TEST). `tier_override` forces a
fixed tier for every row -- this is what the bare/tier1/tier2/tier3 ablation
study passes at eval time.

Wiring in full_scale_train.py (mirrors the --raft-store branch):

    if args.raft_routed:
        from raft_format_prompt_routed import make_raft_format_prompt_routed
        format_prompt_role_stripped = make_raft_format_prompt_routed(
            store_path=args.raft_routed_store)
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
from pathlib import Path

_STORE_BY_LABEL_CACHE = {}


def _load_store_by_label(path):
    """Loads a TRAIN windows JSON file once per path and groups it by
    str(label) -- the shape pick_worked_examples() needs. Cached at module
    level so every _fp() call (every row, every epoch) doesn't re-read a
    potentially large JSON file from disk."""
    p = str(path)
    if p not in _STORE_BY_LABEL_CACHE:
        raw = json.load(open(p, encoding="utf-8"))
        by_label = {}
        for w in raw:
            by_label.setdefault(str(w.get("label")), []).append(w)
        _STORE_BY_LABEL_CACHE[p] = by_label
    return _STORE_BY_LABEL_CACHE[p]


def make_raft_format_prompt_routed(tier_override=None, store_path=None):
    from prompt_builder import format_prompt_routed
    store = _load_store_by_label(store_path) if store_path else None

    def _fp(window, max_normal_transactions=None, max_normal_attack=None,
            max_normal_benign=None):
        tier = tier_override if tier_override is not None else int(window.get("raft_tier", 0))
        return format_prompt_routed(
            window, tier, store=store,
            max_normal_transactions=max_normal_transactions,
            max_normal_attack=max_normal_attack,
            max_normal_benign=max_normal_benign,
        )

    return _fp


def make_corrupted_format_prompt_routed(tier=3, confusable_map=None, store_path=None):
    """Routed-system counterpart of raft_format_prompt.make_corrupted_format_prompt
    -- for the causal-dependency eval condition. Renders the routed context
    block (heuristics/weights/MI, and a worked example when store_path is
    given) for the true label's CONFUSABLE label instead of route()'s actual
    output, at a fixed tier (default 3, the richest condition)."""
    from prompt_builder import format_prompt_routed_corrupt
    from raft_format_prompt import CONFUSABLE
    cmap = confusable_map if confusable_map is not None else CONFUSABLE
    store = _load_store_by_label(store_path) if store_path else None

    def _fp(window, max_normal_transactions=None, max_normal_attack=None,
            max_normal_benign=None):
        return format_prompt_routed_corrupt(
            window, tier, cmap, store=store,
            max_normal_transactions=max_normal_transactions,
            max_normal_attack=max_normal_attack,
            max_normal_benign=max_normal_benign,
        )

    return _fp
