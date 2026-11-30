"""
verdict_rules.py
================
Shared, validated detector verdict helpers used by escalation_lane.py
(and available to the orchestrator path). Glue only -- no new policy.

  - gate_rag_with_bare: Family-A / invalid gate (from evaluate_model.py /
    validate_rag_recovery.py)
  - residual pin: predicted Insertion (1) + null profit_tx + structural
    inconsistency -> Displacement (0) (from orchestrator.py)
  - orphan profit pin (C, replay-validated / live shadow only):
    predicted Insertion (1) + non-null profit_tx whose hash does NOT
    appear in the window's transaction set -> Displacement (0).
    Default OFF for live apply; shadow mode can log without changing
    the verdict.
  - Insertion swap-evidence publish bar (live, 2026-08-25):
    predicted Insertion (1) without shared token_transfers on an
    ordered outer-leg sandwich -> demote published verdict to benign
    (geometry-only / opaque-bot FPs). Does not change the escalate gate.
  - Attack evidence publish bar (extended): also demotes NFT labels 3/4
    without ERC-721/1155 evidence; Insertion ignores synthetic 0xETH.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
from datetime import datetime, timezone
from typing import Any, Optional, Set

import confidence_gate
import consistency_tool

FAMILY_A_LABELS = {0, 3, 4}

# Rollout: existential=True & referential=False dumps for eyeballing
PUBLISH_BAR_DIVERGE_LOG = str(__import__('paths').LOGS / "publish_bar_diverge.jsonl")


def _append_diverge_log(record: dict) -> None:
    try:
        with open(PUBLISH_BAR_DIVERGE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass


def _maybe_log_diverge(
    *,
    label_i: int,
    existential: bool,
    referential: bool,
    diag: dict,
    report: dict,
) -> Optional[dict]:
    """If existential passed but referential failed, attach + append dump."""
    if not (existential and not referential):
        return None
    dump = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": label_i,
        "pre_pin_label_name": report.get("label_name"),
        "existential": True,
        "referential": False,
        "claimed": diag.get("claimed"),
        "in_window": diag.get("in_window"),
        "fail_reasons": list(diag.get("fail_reasons") or []),
        "geometry": diag.get("geometry"),
        "window_id": report.get("window_id"),
    }
    report["publish_bar_diverge"] = dump
    _append_diverge_log(dump)
    return dump


def _norm_pred_label(lab):
    if lab is None:
        return None
    if isinstance(lab, str) and lab.strip().lower() == "benign":
        return "benign"
    try:
        return int(lab)
    except (TypeError, ValueError):
        return lab


def _norm_tx_hash(h) -> Optional[str]:
    """Normalize a tx hash for membership checks (lowercase, strip)."""
    if h is None:
        return None
    if not isinstance(h, str):
        h = str(h)
    s = h.strip().lower()
    if not s or s in ("null", "none"):
        return None
    return s


def window_tx_hashes(window: Optional[dict]) -> Set[str]:
    """All transaction hashes present in the window (normalized)."""
    out: Set[str] = set()
    if not isinstance(window, dict):
        return out
    for tx in window.get("transactions") or []:
        if not isinstance(tx, dict):
            continue
        nh = _norm_tx_hash(tx.get("hash"))
        if nh:
            out.add(nh)
    return out


def gate_rag_with_bare(bare_parsed, rag_parsed, rag_valid):
    """Family-A / invalid gate. Returns (chosen_parsed, reason).

    Copied from evaluate_model.py / validate_rag_recovery.py -- do not
    re-approximate.
    """
    if not rag_valid or rag_parsed is None or rag_parsed.get("label") is None:
        return bare_parsed, "rag_invalid_use_bare"
    if bare_parsed is None or bare_parsed.get("label") is None:
        return rag_parsed, "no_bare_use_rag"
    b = _norm_pred_label(bare_parsed.get("label"))
    r = _norm_pred_label(rag_parsed.get("label"))
    if b in FAMILY_A_LABELS and r in FAMILY_A_LABELS and b != r:
        return bare_parsed, "family_a_disagree_use_bare"
    return rag_parsed, "use_rag"


def is_insertion_missing_profit(classify_result) -> bool:
    """Residual detection case: label 1 + null profit_tx + structural
    inconsistency. Verbatim logic from orchestrator._is_insertion_missing_profit.
    """
    if not isinstance(classify_result, dict):
        return False
    consistency = classify_result.get("structural_consistency") or {}
    if consistency.get("is_structurally_consistent") is not False:
        return False
    parsed = classify_result.get("parsed") or {}
    if not isinstance(parsed, dict):
        return False
    label = parsed.get("label")
    if label != 1 and str(label) != "1":
        return False
    profit = parsed.get("profit_tx")
    if profit is None:
        return True
    if isinstance(profit, str) and profit.strip().lower() in ("", "null", "none"):
        return True
    return False


def is_orphan_profit_hash(classify_result, window: Optional[dict]) -> bool:
    """Narrow (C): label=1 with a non-null profit_tx hash that does not
    appear in the window's actual transaction set.

    Hard membership check only -- not a judgment about whether a third
    leg 'exists' by inference. Missing/malformed window or profit -> False
    (do not pin).
    """
    if not isinstance(classify_result, dict) or not isinstance(window, dict):
        return False
    parsed = classify_result.get("parsed") or {}
    if not isinstance(parsed, dict):
        return False
    label = parsed.get("label")
    if label != 1 and str(label) != "1":
        return False
    profit = _norm_tx_hash(parsed.get("profit_tx"))
    if profit is None:
        return False  # null profit is residual-pin territory, not (C)
    hashes = window_tx_hashes(window)
    if not hashes:
        return False
    return profit not in hashes


def attach_structural_consistency(classify_result: dict) -> dict:
    """Ensure structural_consistency is present (idempotent)."""
    if not isinstance(classify_result, dict):
        return classify_result
    if classify_result.get("structural_consistency") is not None:
        return classify_result
    parsed = classify_result.get("parsed")
    classify_result["structural_consistency"] = (
        consistency_tool.check_structural_consistency(parsed)
    )
    return classify_result


def apply_residual_pin(classify_result: dict) -> dict:
    """If residual Insertion+null-profit fires, pin parsed label to 0.

    Returns a shallow-copied result dict; does not mutate the input's
    nested parsed dict in place without copying.
    """
    classify_result = attach_structural_consistency(dict(classify_result))
    if not is_insertion_missing_profit(classify_result):
        return classify_result
    parsed = classify_result.get("parsed")
    if not isinstance(parsed, dict):
        return classify_result
    new_parsed = dict(parsed)
    new_parsed["label"] = 0
    out = dict(classify_result)
    out["parsed"] = new_parsed
    out["residual_pin_applied"] = True
    return out


def apply_orphan_profit_pin(classify_result: dict, window: Optional[dict]) -> dict:
    """If orphan profit hash (C) fires, pin parsed label to 0.

    Does NOT run residual pin. Call after apply_residual_pin when both
    are desired. Live apply must stay OFF until shadow review; use
    evaluate_orphan_profit_pin() for shadow logging.
    """
    classify_result = dict(classify_result)
    if not is_orphan_profit_hash(classify_result, window):
        return classify_result
    parsed = classify_result.get("parsed")
    if not isinstance(parsed, dict):
        return classify_result
    new_parsed = dict(parsed)
    new_parsed["label"] = 0
    out = dict(classify_result)
    out["parsed"] = new_parsed
    out["orphan_profit_pin_applied"] = True
    return out


def evaluate_orphan_profit_pin(classify_result: dict, window: Optional[dict]) -> dict:
    """Shadow helper: would (C) fire? Does not change the verdict."""
    would = is_orphan_profit_hash(classify_result, window)
    parsed = classify_result.get("parsed") if isinstance(classify_result, dict) else None
    profit = None
    if isinstance(parsed, dict):
        profit = _norm_tx_hash(parsed.get("profit_tx"))
    return {
        "would_apply": would,
        "profit_tx_norm": profit,
        "in_window": (
            False
            if profit is None
            else profit in window_tx_hashes(window)
        ),
        "n_window_hashes": len(window_tx_hashes(window)),
    }


def apply_insertion_swap_evidence_publish_bar(
    report: dict, window: Optional[dict]
) -> dict:
    """Backward-compatible alias → apply_attack_evidence_publish_bar."""
    return apply_attack_evidence_publish_bar(report, window)


def apply_attack_evidence_publish_bar(
    report: dict, window: Optional[dict]
) -> dict:
    """Multi-layer REFERENTIAL publish bar (claimed roles, not whole window).

    Decision uses referential checks only. During rollout, also records the
    old EXISTENTIAL window-level result side-by-side in report metadata
    (e.g. insertion_bar_existential / insertion_bar_referential) so the
    next live pilot can compare before/after on the same data.

    - Label 1: claimed A/P share non-native token; V different sender; order
    - Label 2: Option A — score Suppression pack on tx_roles attacker set
    - Labels 3/4: claimed attacker/victim NFT transfer evidence
    - Label 7: claimed attacker_tx outer selector in liq-call set
    - Other attack labels: publish_as_attack=True

    Demotions set predicted_label to benign + hold_reason + low confidence.
    Mutates and returns report.

    Does NOT change confidence_gate structural_precondition (existential
    escalate path) — that stays separate by design.
    """
    if not isinstance(report, dict):
        return report
    lab = report.get("predicted_label")
    if lab is None or (isinstance(lab, str) and lab.strip().lower() == "benign"):
        report["publish_as_attack"] = False
        report["insertion_swap_evidence_pin_applied"] = False
        report["attack_evidence_pin_applied"] = False
        return report
    try:
        lab_i = int(lab)
    except (TypeError, ValueError):
        report["publish_as_attack"] = True
        report["insertion_swap_evidence_pin_applied"] = False
        report["attack_evidence_pin_applied"] = False
        return report

    roles = report.get("roles") if isinstance(report.get("roles"), dict) else report

    hold_reason = None
    note = None
    referential_ok = True

    if lab_i == 1:
        existential = confidence_gate.window_has_insertion_swap_evidence(window)
        diag = confidence_gate.diagnose_claimed_insertion_swap_evidence(window, roles)
        referential = bool(diag.get("ok"))
        report["insertion_bar_existential"] = bool(existential)
        report["insertion_bar_referential"] = bool(referential)
        report["publish_bar_mode"] = "referential"
        report["referential_bar_detail"] = diag
        _maybe_log_diverge(
            label_i=1,
            existential=bool(existential),
            referential=referential,
            diag=diag,
            report=report,
        )
        if referential:
            report["publish_as_attack"] = True
            report["insertion_swap_evidence_pin_applied"] = False
            report["attack_evidence_pin_applied"] = False
            return report
        referential_ok = False
        hold_reason = "insertion_missing_referential_swap_evidence"
        note = (
            "Insertion publish bar (referential): demoted — claimed "
            "attacker_tx/profit_tx do not share a non-native token with "
            "victim as different-sender middle leg "
            f"(existential_window_triple={bool(existential)}; "
            f"fail_reasons={diag.get('fail_reasons')})."
        )
    elif lab_i == 2:
        existential = confidence_gate.window_has_suppression_evidence_pack(
            window if isinstance(window, dict) else {}
        )
        diag = confidence_gate.diagnose_claimed_suppression_evidence_pack(
            window, roles
        )
        referential = bool(diag.get("ok"))
        report["suppression_bar_existential"] = bool(existential)
        report["suppression_bar_referential"] = bool(referential)
        report["publish_bar_mode"] = "referential"
        report["referential_bar_detail"] = diag
        _maybe_log_diverge(
            label_i=2,
            existential=bool(existential),
            referential=referential,
            diag=diag,
            report=report,
        )
        if referential:
            report["publish_as_attack"] = True
            report["insertion_swap_evidence_pin_applied"] = False
            report["attack_evidence_pin_applied"] = False
            return report
        referential_ok = False
        hold_reason = "suppression_missing_referential_evidence_pack"
        note = (
            "Suppression publish bar (referential): demoted — tx_roles "
            "attacker set fails analyze_label_2 pack "
            f"(existential_window_pack={bool(existential)}; "
            f"fail_reasons={diag.get('fail_reasons')})."
        )
    elif lab_i in (3, 4):
        existential = confidence_gate.window_has_nft_asset_evidence(window)
        diag = confidence_gate.diagnose_claimed_nft_asset_evidence(
            window, roles, label_i=lab_i
        )
        referential = bool(diag.get("ok"))
        report["nft_bar_existential"] = bool(existential)
        report["nft_bar_referential"] = bool(referential)
        report["publish_bar_mode"] = "referential"
        report["referential_bar_detail"] = diag
        _maybe_log_diverge(
            label_i=lab_i,
            existential=bool(existential),
            referential=referential,
            diag=diag,
            report=report,
        )
        if referential:
            report["publish_as_attack"] = True
            report["insertion_swap_evidence_pin_applied"] = False
            report["attack_evidence_pin_applied"] = False
            return report
        referential_ok = False
        hold_reason = "nft_label_missing_referential_nft_evidence"
        note = (
            f"NFT label {lab_i} publish bar (referential): demoted — claimed "
            "attacker/victim leg(s) lack ERC-721/1155 (or tokenId) transfers "
            f"(existential_window_nft={bool(existential)}; "
            f"fail_reasons={diag.get('fail_reasons')})."
        )
    elif lab_i == 7:
        existential = confidence_gate.window_has_label7_eligible_outer_selector(
            window if isinstance(window, dict) else {}
        )
        diag = confidence_gate.diagnose_claimed_attacker_label7_selector(
            window, roles
        )
        referential = bool(diag.get("ok"))
        report["label7_bar_existential"] = bool(existential)
        report["label7_bar_referential"] = bool(referential)
        report["publish_bar_mode"] = "referential"
        report["referential_bar_detail"] = diag
        _maybe_log_diverge(
            label_i=7,
            existential=bool(existential),
            referential=referential,
            diag=diag,
            report=report,
        )
        if referential:
            report["publish_as_attack"] = True
            report["insertion_swap_evidence_pin_applied"] = False
            report["attack_evidence_pin_applied"] = False
            return report
        referential_ok = False
        hold_reason = "label7_missing_referential_liq_selector"
        note = (
            "Atomic Sandwich publish bar (referential): demoted — claimed "
            "attacker_tx outer selector not in KNOWN_LIQUIDATION_CALL_SELECTORS "
            f"(existential_window_liq_sel={bool(existential)}; "
            f"fail_reasons={diag.get('fail_reasons')})."
        )
    else:
        report["publish_as_attack"] = True
        report["insertion_swap_evidence_pin_applied"] = False
        report["attack_evidence_pin_applied"] = False
        return report

    assert not referential_ok
    report["pre_pin_predicted_label"] = lab_i
    report["pre_pin_label_name"] = report.get("label_name")
    report["predicted_label"] = "benign"
    report["label_name"] = "benign"
    report["verdict"] = {"label": "benign", "label_name": "benign"}
    report["insertion_swap_evidence_pin_applied"] = lab_i == 1
    report["attack_evidence_pin_applied"] = True
    report["publish_as_attack"] = False
    report["hold_reason"] = hold_reason
    report["confidence"] = "low"
    caveats = (report.get("caveats") or "").strip()
    report["caveats"] = f"{caveats} {note}".strip() if caveats else note
    return report


def finalize_chosen_result(
    bare_classify_result: dict,
    rag_classify_result: Optional[dict],
    *,
    window: Optional[dict] = None,
    apply_orphan_profit: bool = False,
) -> tuple[dict, str, bool]:
    """gate_rag_with_bare then residual pin, optionally orphan-profit pin (C).

    Returns (final_classify_result, gate_reason, residual_applied).
    orphan_profit_pin_applied is set on the result dict when (C) fires.
    apply_orphan_profit defaults False -- do not enable for live apply
    without shadow review.
    """
    bare = attach_structural_consistency(dict(bare_classify_result))
    bare_parsed = bare.get("parsed") if isinstance(bare.get("parsed"), dict) else None

    if rag_classify_result is None:
        chosen = bare
        gate_reason = "no_rag_use_bare"
    else:
        rag = attach_structural_consistency(dict(rag_classify_result))
        rag_parsed = rag.get("parsed") if isinstance(rag.get("parsed"), dict) else None
        rag_valid = bool(rag.get("is_valid_strict") or rag.get("is_valid_lenient"))
        chosen_parsed, gate_reason = gate_rag_with_bare(bare_parsed, rag_parsed, rag_valid)
        if chosen_parsed is bare_parsed:
            chosen = bare
        else:
            # Rebuild a classify-result-shaped dict around the chosen parsed.
            chosen = dict(rag)
            chosen["parsed"] = chosen_parsed
            chosen = attach_structural_consistency(chosen)

    before = chosen
    after = apply_residual_pin(before)
    residual_applied = bool(after.get("residual_pin_applied"))
    if apply_orphan_profit:
        after = apply_orphan_profit_pin(after, window)
    return after, gate_reason, residual_applied
