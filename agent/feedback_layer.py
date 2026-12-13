"""
feedback_layer.py (2026-10-05) -- the feedback loop's FINAL, FROZEN output wired into the live pipeline.

What it is (Section 4.4.1):
  fine-tuned model + tier-3 RAG with the retained rule texts  ->  L6/L7 log tool  ->  the guard rules of GUARD_RULES
  (final agent: agent/rules/guard_rules.json, 21 rules; replay agent: guard_rules_replay.json, 8 rules).

Called instead of verdict_rules.apply_attack_evidence_publish_bar() by fast_lane / escalation_lane via publish().

Environment switches (read at call time):
  FEEDBACK_LAYER           on (default) | off
        on  -> the measured final system decides what is published; the legacy publish bar runs in SHADOW only
               (its would-be decision is stored in report["legacy_publish_bar_shadow"], never applied)
        off -> legacy behaviour: verdict_rules.apply_attack_evidence_publish_bar() exactly as before
  FEEDBACK_LAYER_RAG       on (default) | off   -- when the layer is on, point CLEAN_LOOP_RULES/EXAMPLES at the frozen
                                                   learned RAG rules (only if the caller has not set them already)
  FEEDBACK_LAYER_RECEIPTS  on (default) | off   -- fetch receipt logs (RPC) for L6/L7 answers; off = use cached receipts
                                                   only (the log tool then abstains on uncached windows) -> no extra RPC
  FEEDBACK_LAYER_LOG       path of the side log (default under work/)
  FEEDBACK_LAYER_REUSE_RECEIPTS     on | off (default) -- use the receipts the window builder already fetched
                                    (passed as apply_feedback_layer(..., receipts=)); RPC only for the rest
  FEEDBACK_LAYER_RECEIPTS_IN_MEMORY on | off (default) -- add new receipts to the guard rules' cache in memory
                                    instead of guard.reload_receipts() (which re-reads every cache file on the next check)

Rules are FROZEN here: nothing is reviewed or added during a live run. Every non-benign answer the layer handles is
appended to the side log (model label, log-tool relabel, blocking rule, final label, frozen-auditor verdict, timing)
so false alarms caught live can be counted later.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import copy
import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths as _paths_cfg

import verdict_rules  # legacy publish bar

_LOCK = threading.Lock()
_STATE = {"rules": None, "rec": None}
_LABEL_NAMES = {"0": "Displacement", "1": "Insertion", "2": "Suppression", "3": "NFT Mint Snipe",
                "4": "NFT Buy Displacement", "5": "Auction Reactive Overbid",
                "6": "Liquidation Oracle Displacement", "7": "Atomic Sandwich"}


def _on(name, default="on"):
    return str(os.environ.get(name, default)).strip().lower() not in ("off", "0", "false", "no")


def enabled() -> bool:
    return _on("FEEDBACK_LAYER")


def _ensure_rag_env():
    if enabled() and _on("FEEDBACK_LAYER_RAG"):
        os.environ.setdefault("CLEAN_LOOP_RULES", str(_paths_cfg.RULE_TEXTS_FINAL))
        os.environ.setdefault("CLEAN_LOOP_EXAMPLES", str(_paths_cfg.RULE_EXAMPLES_EMPTY))


_ensure_rag_env()   # at import, before the first prompt is built (learned_rag reads the env at prompt-build time)


def _load():
    with _LOCK:
        if _STATE["rules"] is None:
            import guard_rules as guard, log_tool as l67_tool
            _STATE["rules"] = guard.load_rules()          # frozen: all rules in guard_rules.json
            _STATE["rec"] = l67_tool.load_cache()
    return _STATE["rules"], _STATE["rec"]


def _log(row):
    p = os.environ.get("FEEDBACK_LAYER_LOG") or str(_paths_cfg.LOGS / "live_feedback_log.jsonl")
    try:
        with _LOCK, open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
    except OSError:
        pass


def _set_label(report, new, reason, rule_id=None):
    old = report.get("predicted_label")
    report.setdefault("pre_feedback_label", old)
    if new == "benign":
        report["predicted_label"] = "benign"; report["label_name"] = "benign"
        report["verdict"] = {"label": "benign", "label_name": "benign"}
        report["publish_as_attack"] = False
        report["hold_reason"] = reason
        report["confidence"] = "low"
        report["attack_evidence_pin_applied"] = True
    else:
        report["predicted_label"] = int(new); report["label_name"] = _LABEL_NAMES.get(str(new), str(new))
        report["verdict"] = {"label": int(new), "label_name": report["label_name"]}
        report["publish_as_attack"] = True
    note = f"feedback layer: {reason}"
    cav = (report.get("caveats") or "").strip()
    report["caveats"] = f"{cav} {note}".strip() if cav else note


def apply_feedback_layer(report: dict, window: dict, receipts: dict = None) -> dict:
    """Measured final system on one report (mutates and returns it)."""
    t0 = time.time()
    lab = report.get("predicted_label")
    if lab is None or str(lab).strip().lower() == "benign":
        report["publish_as_attack"] = False
        return report
    lab = str(lab).strip()
    rules, rec = _load()
    import guard_rules as guard, log_tool as l67_tool
    from auditor import judge, CHECKS
    info = {"model_label": lab, "log_tool": None, "rule": None}
    fetched_ms = 0
    if lab in ("6", "7"):
        if _on("FEEDBACK_LAYER_RECEIPTS"):
            tf = time.time()
            hs = [t.get("hash") for t in window.get("transactions") or [] if isinstance(t, dict) and t.get("hash")]
            if receipts and _on("FEEDBACK_LAYER_REUSE_RECEIPTS", "off"):   # the builder's receipts, no RPC
                got = {h.lower(): receipts[h.lower()] for h in hs if h.lower() in receipts and h.lower() not in rec}
                rec.update(got); info["receipts_reused"] = len(got)
            before = set(rec)
            l67_tool.fetch(hs, rec)
            if _on("FEEDBACK_LAYER_RECEIPTS_IN_MEMORY", "off"):
                guard.add_receipts({h.lower(): rec[h.lower()] for h in hs if h.lower() in rec})
            else:
                guard.reload_receipts()
            if _on("FEEDBACK_LAYER_REUSE_RECEIPTS", "off") or _on("FEEDBACK_LAYER_RECEIPTS_IN_MEMORY", "off"):
                info["receipts_fetched"] = len(set(rec) - before)
            fetched_ms = int((time.time() - tf) * 1000)
        new, why = l67_tool.decide(window, rec)
        info["log_tool"] = why
        if new and new != lab:
            _set_label(report, new, f"L6/L7 log tool relabel {lab}->{new} ({why})")
            lab = new
    new, rid = guard.apply(window, lab, rules)
    if rid:
        info["rule"] = rid
        _set_label(report, "benign", f"learned rule {rid} (label {lab} pattern absent in window)", rid)
    else:
        report["publish_as_attack"] = True
    final = str(report.get("predicted_label"))
    aud = judge(window, final)[0] if final in CHECKS else None
    report["feedback_layer"] = {**info, "final_label": final, "auditor_verdict_shadow": aud,
                                "receipts_fetch_ms": fetched_ms, "layer_ms": int((time.time() - t0) * 1000)}
    _log({"ts": time.time(), "window_id": window.get("window_id"),
          "family": ((window.get("_live_construction") or {}).get("family")), **report["feedback_layer"],
          "tx_hashes": [t.get("hash") for t in (window.get("transactions") or [])[:20] if isinstance(t, dict)]})
    return report


def publish(report: dict, window: dict) -> dict:
    """Drop-in replacement for verdict_rules.apply_attack_evidence_publish_bar(report, window)."""
    if not isinstance(report, dict):
        return report
    if not enabled():
        return verdict_rules.apply_attack_evidence_publish_bar(report, window)
    try:
        shadow = verdict_rules.apply_attack_evidence_publish_bar(copy.deepcopy(report), window)
        report["legacy_publish_bar_shadow"] = {"publish_as_attack": shadow.get("publish_as_attack"),
                                               "hold_reason": shadow.get("hold_reason")}
    except Exception as e:  # shadow must never break the live path
        report["legacy_publish_bar_shadow"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        return apply_feedback_layer(report, window)
    except Exception as e:  # fail safe: fall back to the legacy bar, record why
        report["feedback_layer_error"] = f"{type(e).__name__}: {e}"
        return verdict_rules.apply_attack_evidence_publish_bar(report, window)
