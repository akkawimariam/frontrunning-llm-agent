"""
lesson_store.py
================
Feedback-loop lesson store (methodology item 2, meeting 2026-09-25/26; see
memory feedback-loop-design.md for the full design discussion). Runs the
SAME referential-evidence rule checks confidence_gate.py already has for
all 8 non-benign labels (L1-L4/L7 were already live via the publish bar;
L0/L5/L6 were added 2026-09-28) against a model's own verdict on a window.
When a rule fires, the verdict would be demoted to benign (mirroring
verdict_rules.apply_attack_evidence_publish_bar's existing correction) and
a "lesson" is recorded: this window FAMILY (event_anchored_window.py's
own `_live_construction.family` tag, e.g. "ea_gasclone", "ea_to_sel") has
now been caught claiming this WRONG_LABEL this many times.

Lessons are looked up by family and rendered as a short text block that
classify_tool.py's _build_prompt_for_window appends to the single-pass
prompt when a caller passes apply_lessons=True (OFF by default -- see
classify_windows_batch / classify_verdicts_batch). Nothing here runs
unless explicitly invoked; importing this module has no side effects.

Design (agreed with user 2026-09-26/28):
  - signature = (family, wrong_label) -- coarser than a specific window,
    fine enough to actually generalize to new windows of the same shape.
  - capped at MAX_LESSONS_PER_FAMILY (3) lessons per family; the entry
    with the fewest confirmations is evicted when a NEW distinct lesson
    would exceed the cap (an existing lesson being reconfirmed never
    evicts anything).
  - n_confirmed: how many independent times this exact (family,
    wrong_label) pair has been caught. Lessons below MIN_CONFIRM_TO_SHOW
    are tracked but not yet shown in the prompt (avoids a single noisy
    catch immediately steering the model).
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import confidence_gate as cg

DEFAULT_STORE_PATH = str(__import__('paths').LOGS / "lesson_store.json")
DEFAULT_VIOLATIONS_LOG_PATH = str(__import__('paths').LOGS / "lesson_violations_log.jsonl")
MAX_LESSONS_PER_FAMILY = 3
MIN_CONFIRM_TO_SHOW = 2   # a lesson needs >=2 independent catches before it's injected

_LOCK = threading.Lock()

# One diagnose_claimed_* per predicted label. All return {"ok": bool,
# "fail_reasons": [...], ...}; not ok == the rule would demote to benign.
# L3/L4 share one function with a label_i kwarg; L0/L5/L6 are the
# 2026-09-28 additions (staged -- see confidence_gate.py); L1/L2/L7 mirror
# the already-live publish bar's own checks exactly.
DIAGNOSE_BY_LABEL = {
    "0": cg.diagnose_claimed_displacement_evidence,
    "1": cg.diagnose_claimed_insertion_swap_evidence,
    "2": cg.diagnose_claimed_suppression_evidence_pack,
    "3": lambda w, p: cg.diagnose_claimed_nft_asset_evidence(w, p, label_i=3),
    "4": lambda w, p: cg.diagnose_claimed_nft_asset_evidence(w, p, label_i=4),
    "5": cg.diagnose_claimed_overbid_evidence,
    "6": cg.diagnose_claimed_oracle_liquidation_evidence,
    "7": cg.diagnose_claimed_attacker_label7_selector,
}

_LABEL_NAMES = {
    "0": "Displacement", "1": "Insertion", "2": "Suppression", "3": "NFT Mint Snipe",
    "4": "NFT Buy Displacement", "5": "Auction Reactive Overbid",
    "6": "Liquidation Oracle Displacement", "7": "Atomic Sandwich",
}


def window_family(window: Optional[dict]) -> Optional[str]:
    """The window-builder family tag (event_anchored_window.py /
    resource_key_window.py), e.g. "ea_gasclone", "to_addr", "sender".
    None for windows built without this metadata (offline-mined training
    windows never carry it -- confirmed 0/11750, see memory
    feedback-loop-design.md's Round 14 note)."""
    if not isinstance(window, dict):
        return None
    lc = window.get("_live_construction")
    if isinstance(lc, dict):
        fam = lc.get("family")
        if isinstance(fam, str) and fam:
            return fam
    return None


def _normalize_label(parsed_or_label) -> Optional[str]:
    if isinstance(parsed_or_label, dict):
        lab = parsed_or_label.get("label")
    else:
        lab = parsed_or_label
    if lab is None:
        return None
    s = str(lab).strip().lower()
    if s in ("benign", ""):
        return "benign" if s == "benign" else None
    return s if s in DIAGNOSE_BY_LABEL else None


def check_mistake(window: dict, parsed: dict) -> Optional[dict]:
    """Runs the right rule for `parsed`'s predicted label against `window`.

    Returns None if the label is benign/unrecognized/passes the rule.
    Returns a mistake dict {label, fail_reasons, geometry} if the rule
    fires (the verdict would be demoted to benign)."""
    label = _normalize_label(parsed)
    if label is None or label == "benign":
        return None
    fn = DIAGNOSE_BY_LABEL.get(label)
    if fn is None:
        return None
    diag = fn(window, parsed)
    if diag.get("ok"):
        return None
    return {"label": label, "fail_reasons": diag.get("fail_reasons") or [], "geometry": diag.get("geometry")}


# ---------------------------------------------------------------------------
# Persistence -- a single small JSON file: {"family|label": {...lesson...}}
# ---------------------------------------------------------------------------

def _key(family: str, label: str) -> str:
    return f"{family}|{label}"


def load_store(path: str = DEFAULT_STORE_PATH) -> Dict[str, dict]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_store(store: Dict[str, dict], path: str = DEFAULT_STORE_PATH) -> None:
    """Atomic write (tmp file + rename) so a crash mid-write never corrupts
    the store; safe to call from multiple worker threads (module lock)."""
    p = Path(path)
    with _LOCK:
        fd, tmp = tempfile.mkstemp(dir=str(p.parent) or ".", prefix=".lesson_store_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(store, f, indent=1, sort_keys=True)
            os.replace(tmp, p)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


def record_mistake(
    store: Dict[str, dict], family: Optional[str], mistake: dict, *,
    correct_label: str = "benign", source: str = "rule", block: Optional[int] = None,
    window: Optional[dict] = None, wrong_parsed: Optional[dict] = None,
) -> Dict[str, dict]:
    """Adds a new lesson or reinforces (n_confirmed += 1) an existing one.
    Mutates and returns `store`. No-op (family=None) if the window has no
    family tag -- there is nothing to key a lesson on.

    window / wrong_parsed (2026-09-29, for style="worked_example"): the
    real window and the model's actual wrong output, captured once per
    lesson (on creation and refreshed on each reconfirm) as a compact
    few-shot demonstration -- see compact_window_summary /
    compact_wrong_output_summary. Optional; omit to keep the lesson
    text-only (styles "descriptive"/"imperative" don't need this)."""
    if not family:
        return store
    wrong = mistake["label"]
    k = _key(family, wrong)
    example = None
    if window is not None and wrong_parsed is not None:
        example = {
            "window_summary": compact_window_summary(window),
            "wrong_output_summary": compact_wrong_output_summary(wrong_parsed, mistake),
        }
    if k in store:
        store[k]["n_confirmed"] += 1
        store[k]["last_seen_block"] = block
        store[k]["fail_reasons_sample"] = (mistake.get("fail_reasons") or [])[:3]
        if example:
            store[k]["example"] = example
        return store

    family_lessons = [v for kk, v in store.items() if kk.startswith(f"{family}|")]
    if len(family_lessons) >= MAX_LESSONS_PER_FAMILY:
        weakest = min(family_lessons, key=lambda v: (v["n_confirmed"], v.get("created_at_block") or 0))
        store.pop(_key(family, weakest["wrong_label"]), None)

    store[k] = {
        "family": family, "wrong_label": wrong, "correct_label": correct_label,
        "reason": f"analyze_label_{wrong}'s evidence pack failed: {', '.join((mistake.get('fail_reasons') or [])[:2]) or 'n/a'}",
        "source": source, "n_confirmed": 1,
        "created_at_block": block, "last_seen_block": block,
        "fail_reasons_sample": (mistake.get("fail_reasons") or [])[:3],
        "example": example,
    }
    return store


def _tx_outer_selector_short(tx: dict) -> str:
    return cg._tx_outer_selector(tx) or "0x????????"


def compact_window_summary(window: dict, max_tx: int = 8) -> str:
    """Short, canonical per-tx summary of the real window -- NOT the full
    raw JSON (would bloat the prompt far past what a good few-shot example
    should cost). One line per tx: selector, short from/to, gas usage,
    status. This is what the worked-example lesson shows as 'a window
    shaped like this one', so the model can pattern-match structure, not
    just read a description of it."""
    txs = (window.get("transactions") or [])[:max_tx]
    lines = []
    for i, tx in enumerate(txs, 1):
        frm = (tx.get("from") or "?")[-8:]
        to = (tx.get("to") or "?")[-8:]
        sel = _tx_outer_selector_short(tx)
        gas, used = tx.get("gas"), tx.get("gasUsed")
        pct = f"{100 * used / gas:.0f}%" if (gas and used) else "?"
        status = "ok" if tx.get("status", 1) == 1 else "FAILED"
        lines.append(f"  {i}. {sel} ...{frm} -> ...{to}, gas {used}/{gas} ({pct}), {status}")
    extra = len(window.get("transactions") or []) - len(txs)
    if extra > 0:
        lines.append(f"  ... ({extra} more transactions)")
    return "\n".join(lines) if lines else "  (no transactions)"


def compact_wrong_output_summary(wrong_parsed: dict, mistake: dict) -> str:
    """Short summary of the model's own past WRONG answer for this shape --
    label + which roles it claimed, so the worked example shows the actual
    mistake, not a paraphrase of it."""
    label = wrong_parsed.get("label")
    roles = {
        k: v for k, v in wrong_parsed.items()
        if k in ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx") and v
    }
    roles_str = ", ".join(f"{k}=...{str(v)[-8:]}" for k, v in roles.items()) or "no roles claimed"
    reasons = ", ".join((mistake.get("fail_reasons") or [])[:2]) or "evidence requirements not met"
    return f'label="{label}", {roles_str} -- WRONG because: {reasons}.'


def log_violation(
    path: str, *, family: Optional[str], mistake: dict, window: dict, wrong_parsed: dict,
    correct_label: str = "benign", block: Optional[int] = None, tag: Optional[str] = None,
) -> None:
    """Appends ONE full record per individual violation catch, unlike
    record_mistake's aggregated lesson (which keeps only the single latest
    example per family+wrong_label, overwritten on every reconfirm).

    Added 2026-09-29 to answer "how much real mistake data do we actually
    have" before committing to a DPO/fine-tune training run -- the 5 prior
    demo runs only left ~15-30 aggregated lesson examples behind; this is
    the real per-violation log going forward, meant to accumulate ACROSS
    runs (append mode, default path is a single shared file at repo root
    unless the caller points elsewhere)."""
    rec = {
        "family": family,
        "wrong_label": mistake["label"],
        "correct_label": correct_label,
        "fail_reasons": (mistake.get("fail_reasons") or [])[:5],
        "window_summary": compact_window_summary(window),
        "wrong_output_summary": compact_wrong_output_summary(wrong_parsed, mistake),
        "block": block,
        "tag": tag,
    }
    with _LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def process_verdict(
    window: dict, parsed: dict, *, store: Dict[str, dict], record: bool = True,
    apply_correction: bool = True, block: Optional[int] = None,
    log_path: Optional[str] = None, tag: Optional[str] = None,
) -> tuple:
    """One-shot helper for the replay harness: checks `parsed` against the
    right rule, optionally demotes it to benign in place (apply_correction,
    mirrors the live publish bar's own action) and optionally records the
    lesson (record). Returns (parsed, fired: bool, mistake: dict|None).
    Does NOT touch the real live pipeline -- this is the offline/replay
    demo's own correction step; L0/L5/L6 are still not wired into
    verdict_rules.apply_attack_evidence_publish_bar itself.

    log_path (2026-09-29): if set, appends a full per-violation record via
    log_violation EVERY time the rule fires (not just on new/reconfirmed
    lessons) -- this is the raw training-data log, separate from `store`'s
    capped, aggregated lesson view."""
    mistake = check_mistake(window, parsed)
    if mistake is None:
        return parsed, False, None
    family = window_family(window)
    if record:
        record_mistake(store, family, mistake, block=block, window=window, wrong_parsed=parsed)
    if log_path:
        log_violation(log_path, family=family, mistake=mistake, window=window,
                      wrong_parsed=parsed, block=block, tag=tag)
    if apply_correction:
        parsed = dict(parsed)
        parsed["pre_correction_label"] = parsed.get("label")
        parsed["label"] = "benign"
        parsed["hold_reason"] = f"feedback_loop_rule_violation: {mistake['label']} -> {', '.join(mistake['fail_reasons'][:2])}"
    return parsed, True, mistake


def render_lessons_block(
    store: Dict[str, dict], family: Optional[str], max_n: int = MAX_LESSONS_PER_FAMILY,
    style: str = "descriptive",
) -> Optional[str]:
    """Short text block for the prompt, or None if there's nothing trusted
    enough to show for this family yet (see MIN_CONFIRM_TO_SHOW).

    style="descriptive" (original, 2026-09-28): a soft, explanatory note.
    Tested twice (before_window and before_response prompt placement,
    2026-09-28/29) -- 94.7% and 100% repeat-violation rates, i.e. no
    measurable effect on either placement.

    style="imperative" (2026-09-29, cheap variant tried after both
    placements failed with descriptive wording): a blunt, rule-shaped
    HARD CONSTRAINT instead of a suggestion -- "do NOT output X unless
    evidence Y is present" rather than "double-check evidence holds".
    Testing whether phrasing as an enforceable rule (closer to how the
    KB's own disambiguation rules are phrased) lands differently than a
    descriptive aside for this model. RESULT: also ~100% repeat-violation
    rate (demo4) -- wording/placement alone don't fix it either way.

    style="worked_example" (2026-09-29, tried after BOTH descriptive and
    imperative failed): a genuine few-shot demonstration instead of a
    declarative rule -- shows the actual past window (compact_window_
    summary), the model's own actual wrong output on it
    (compact_wrong_output_summary), and the correct answer, so the model
    can pattern-match a concrete example rather than follow an abstract
    instruction. In-context learning is generally much stronger from
    demonstration than from description, especially for small models --
    this is a different MECHANISM, not just different phrasing of the
    same mechanism the first two styles both tried.
    """
    if not family:
        return None
    lessons = sorted(
        (v for k, v in store.items() if k.startswith(f"{family}|") and v["n_confirmed"] >= MIN_CONFIRM_TO_SHOW),
        key=lambda v: -v["n_confirmed"],
    )[:max_n]
    if not lessons:
        return None
    if style == "worked_example":
        blocks = []
        for l in lessons:
            ex = l.get("example")
            if not ex:
                continue
            blocks.append(
                f'A past window shaped like this one ("{family}"):\n{ex["window_summary"]}\n\n'
                f'A past attempt answered: {ex["wrong_output_summary"]}\n\n'
                f'The CORRECT answer was: label="benign" (the required evidence for '
                f'{_LABEL_NAMES.get(l["wrong_label"], l["wrong_label"])} was not actually present). '
                f'Seen {l["n_confirmed"]} time(s) this session.'
            )
        if not blocks:
            return None
        return "--- WORKED EXAMPLES FROM THIS SESSION'S MISTAKES ---\n" + \
            "\n\n".join(blocks) + "\n--- END WORKED EXAMPLES ---"
    if style == "imperative":
        lines = [
            f'- HARD RULE: do NOT output label {l["wrong_label"]} '
            f'({_LABEL_NAMES.get(l["wrong_label"], l["wrong_label"])}) for a window shaped like this '
            f'("{family}") unless you can point to real evidence overcoming: '
            f'{", ".join(l["fail_reasons_sample"]) or "the label\'s evidence requirements"}. '
            f'This exact rule has already been violated {l["n_confirmed"]} time(s) in this session -- '
            f'if that evidence is not clearly present, output benign instead.'
            for l in lessons
        ]
        return "--- HARD RULES FROM THIS SESSION'S MISTAKES (follow these exactly) ---\n" + \
            "\n".join(lines) + "\n--- END HARD RULES ---"
    lines = [
        f'- Windows shaped like this ("{family}") have been wrongly labeled '
        f'{_LABEL_NAMES.get(l["wrong_label"], l["wrong_label"])} ({l["wrong_label"]}) '
        f'{l["n_confirmed"]} time(s) so far; the evidence this label needs was missing each time '
        f'({", ".join(l["fail_reasons_sample"]) or "see evidence rules"}). '
        f'Double-check that evidence actually holds before predicting {l["wrong_label"]} here.'
        for l in lessons
    ]
    return "--- RECENT CORRECTIONS (this session) ---\n" + "\n".join(lines) + "\n--- END RECENT CORRECTIONS ---"


if __name__ == "__main__":
    # Tiny self-check, no GPU / network.
    store: Dict[str, dict] = {}
    fam = "ea_gasclone"
    fake_mistake = {"label": "2", "fail_reasons": ["cluster_2plus_failed"], "geometry": {}}
    for _ in range(2):
        record_mistake(store, fam, fake_mistake, block=100)
    block_text = render_lessons_block(store, fam)
    assert block_text and "Suppression" in block_text and "2 time(s)" in block_text, block_text
    assert render_lessons_block(store, "unknown_family") is None
    print("[lesson_store] self-check OK")
    print(block_text)
