"""
consistency_tool.py
====================
Phase 1 tool wrapper: check_structural_consistency(parsed_prediction) -> dict

Extracts the structural-consistency check evaluate_model.py already runs
as a POST-HOC, WHOLE-TEST-SET metric (see its "Structural consistency"
section, ~line 848) into a standalone, per-prediction callable -- so it
can run automatically after every single classify_window() call, per
the architecture decision (Layer 3: this runs automatically, is NOT an
orchestrator-invoked tool).

TWO CHECKS, ONE NEW:

  1. TAG-VALUE check (LABEL_ALLOWED_TX_ROLE_TAGS) -- EXTRACTED VERBATIM
     from evaluate_model.py's real, already-validated logic (line ~860:
     `used_tags.issubset(allowed)`). This is a faithful port, not a
     reimplementation -- same dict, same comparison, same semantics.

  2. HASH-FIELD check (LABEL_ALLOWED_ROLES) -- this dict EXISTS in
     evaluate_model.py (line ~124) but is NEVER USED anywhere in that
     file (confirmed by grep -- it appears only in its own definition).
     It is wired in HERE for the first time. Unlike check #1, this has
     NOT been run against your real eval results before, so treat its
     output as new/unvalidated signal, not a reproduction of a known
     number. Logic: for the predicted label, exactly the ALLOWED hash
     fields should be non-null and all OTHERS should be null -- i.e.
     this checks BOTH "missing a required hash" AND "has a hash that
     shouldn't be there" (evaluate_model.py's own comment gives the
     canonical example: a label=7 prediction that still has a non-null
     victim_tx is self-contradictory, since label 7 structurally has no
     victim).

Both checks together are the two structural-ambiguity signals Stage 3
of the architecture (escalation decision) is meant to use.

Usage:
    from consistency_tool import check_structural_consistency

    result = check_structural_consistency(parsed_prediction)
    # result = {
    #     "checked": bool,               # False if label/shape unrecognized
    #     "tag_value_consistent": bool or None,
    #     "hash_field_consistent": bool or None,
    #     "hash_field_issues": list[str],   # human-readable, e.g.
    #                                        # ["victim_tx should be null for label 7 but is not"]
    #     "is_structurally_consistent": bool or None,  # AND of both checks
    # }
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

# ---------------------------------------------------------------------------
# LABEL_ALLOWED_TX_ROLE_TAGS -- copied VERBATIM from evaluate_model.py
# (line ~135). Do not edit independently of that file; if the schema
# ever changes, update both places or better, refactor evaluate_model.py
# to import from here instead.
# ---------------------------------------------------------------------------
LABEL_ALLOWED_TX_ROLE_TAGS = {
    0: {"attacker", "victim", "normal"},
    1: {"attacker", "victim", "profit", "normal"},
    2: {"attacker", "victim", "normal"},
    3: {"attacker", "victim", "normal"},
    4: {"attacker", "victim", "normal"},
    5: {"attacker", "victim", "normal"},
    6: {"attacker", "oracle", "normal"},
    7: {"attacker", "normal"},
    "benign": {"normal"},
}

# ---------------------------------------------------------------------------
# LABEL_ALLOWED_ROLES -- copied VERBATIM from evaluate_model.py (line
# ~124). This dict is DEFINED but UNUSED in evaluate_model.py itself
# (confirmed by grep). Wired into a real check here for the first time --
# see module docstring, check #2.
# ---------------------------------------------------------------------------
LABEL_ALLOWED_ROLES = {
    0: {"attacker_tx", "victim_tx"},
    1: {"attacker_tx", "victim_tx", "profit_tx"},
    2: {"attacker_tx"},   # CORRECTED 2026-08-16 (was {attacker_tx, victim_tx}) --
                           # confirmed against real labeled data: Suppression (label
                           # 2) attacks structurally NEVER have a victim_tx, because
                           # the attack IS the prevention of the victim's transaction
                           # from being included at all -- there is no victim
                           # transaction hash to record, by definition of the attack
                           # itself. The old value silently flagged EVERY correct
                           # label-2 prediction as structurally "inconsistent" (this
                           # dict was dead code in evaluate_model.py, so it never
                           # affected reported accuracy there -- but once wired into
                           # the live orchestrator's escalation trigger, this false
                           # inconsistency signal caused a real wrong answer on
                           # window 346: classifier correctly predicted label 2,
                           # false "inconsistency" triggered escalation, ambiguous
                           # broad-query RAG content let the model talk itself into
                           # an incorrect label 0). Found and confirmed via direct
                           # dataset check, 2026-08-16.
    3: {"attacker_tx", "victim_tx"},
    4: {"attacker_tx", "victim_tx"},
    5: {"attacker_tx", "victim_tx"},
    6: {"attacker_tx", "oracle_tx"},   # no victim -- liquidator vs oracle
    7: {"attacker_tx"},                # attacker only -- atomic sandwich
    "benign": set(),                    # all null
}

ALL_ROLE_FIELDS = ["attacker_tx", "victim_tx", "profit_tx", "oracle_tx"]

# ---------------------------------------------------------------------------
# CONFUSABLE_GROUPS -- the label pairs/groups your project has already
# identified as genuinely hard for the model to distinguish (see
# evaluate_model.py's expand_retrieval_labels() and the architecture
# discussion log). Used by suggest_escalation_target() below to derive a
# specific candidate_label for RAG targeting, rather than trusting the
# orchestrator LLM to pick one freely -- see that function's docstring
# for why (window[1576], 2026-08-14: model queried RAG around its OWN
# wrong predicted label instead of the label its structural inconsistency
# actually implied).
# ---------------------------------------------------------------------------
CONFUSABLE_GROUPS = {
    0: 1, 1: 0,       # Displacement <-> Insertion
    3: 4, 4: 3,       # NFT Mint Sniping <-> NFT Buy Displacement
    6: 7, 7: 6,       # Oracle Displacement <-> Atomic Sandwich (liquidation family)
}

# Human-readable label names, for building a real query_text -- matches
# target_format.py's LABEL_NAMES exactly (duplicated here rather than
# imported, to keep consistency_tool.py's only dependency being its own
# verbatim-copied dicts; see that file if these ever drift).
LABEL_NAMES = {
    0: "Displacement",
    1: "Insertion",
    2: "Suppression",
    3: "NFT Mint Sniping",
    4: "NFT Buy Displacement",
    5: "Auction Reactive Overbid",
    6: "Oracle Displacement",
    7: "Atomic Sandwich",
}


def suggest_escalation_target(parsed_prediction, consistency_result):
    """Derives a SPECIFIC candidate_label + query_text for query_rag_tool
    to use when escalating, instead of leaving that choice to the
    orchestrator LLM's own judgment.

    WHY THIS EXISTS: on window[1576] (2026-08-14), the model correctly
    detected a structural inconsistency (label 1 predicted, profit_tx
    null -- profit_tx is REQUIRED for label 1) and correctly decided to
    escalate, but then targeted the RAG query at labels 3 vs 4 -- a
    completely unrelated confusable pair -- instead of the 0 vs 1 pair
    its OWN inconsistency was actually about. The final answer still
    happened to land on the correct label (0), but likely from residual
    system-prompt reasoning, not from the (irrelevant) retrieved content.
    This function closes that gap by deriving the target directly from
    structural fact, the same way repair_schema_inconsistent_prediction()
    in target_format.py already does for the one case it covers (label 1
    with no profit signal -> label 0) -- generalized here to read
    hash_field_issues for ANY label, not just that one hardcoded case.

    Priority order for deriving the target:
      1. If hash_field_issues names a specific missing/extra field, and
         the predicted label has a known confusable partner (see
         CONFUSABLE_GROUPS), target that partner. This is the strongest
         signal -- e.g. label 1 missing profit_tx structurally suggests
         label 0 (the sibling label that doesn't require profit_tx).
      2. Else, if the predicted label is simply IN a confusable group
         (even without a specific hash-field issue -- e.g. a tag-value-
         only inconsistency), target its known partner.
      3. Else (inconsistent but no known confusable partner), return
         candidate_label=None -- a broad, unfiltered query is the honest
         fallback rather than fabricating a target with no real basis.

    Args:
        parsed_prediction: the model's parsed classify_window output
            (needs at least "label").
        consistency_result: the dict returned by
            check_structural_consistency() for this same prediction.

    Returns:
        dict: {"candidate_label": int or None, "query_text": str}
        Always returns a usable query_text, even in the None-target case.
    """
    pred_label = _normalize_pred_label(parsed_prediction.get("label")) if isinstance(parsed_prediction, dict) else None
    issues = consistency_result.get("hash_field_issues") or []

    # Case 1: a real, known confusable label with a specific hash-field
    # complaint -- the strongest, most specific signal available.
    if isinstance(pred_label, int) and pred_label in CONFUSABLE_GROUPS and issues:
        partner = CONFUSABLE_GROUPS[pred_label]
        pred_name = LABEL_NAMES.get(pred_label, str(pred_label))
        partner_name = LABEL_NAMES.get(partner, str(partner))
        issue_summary = "; ".join(issues)
        query_text = (
            f"Distinguishing {pred_name} (label {pred_label}) from "
            f"{partner_name} (label {partner}): predicted label "
            f"{pred_label} but structural check found: {issue_summary}. "
            f"Which label is structurally correct given this evidence?"
        )
        return {"candidate_label": partner, "query_text": query_text}

    # Case 2: predicted label is in a known confusable group, but no
    # specific hash-field issue was given (e.g. only a tag-value
    # violation, or the orchestrator is escalating pre-emptively because
    # the label itself is confusable, not because of a hard inconsistency).
    if isinstance(pred_label, int) and pred_label in CONFUSABLE_GROUPS:
        partner = CONFUSABLE_GROUPS[pred_label]
        pred_name = LABEL_NAMES.get(pred_label, str(pred_label))
        partner_name = LABEL_NAMES.get(partner, str(partner))
        query_text = (
            f"Disambiguating {pred_name} (label {pred_label}) from "
            f"{partner_name} (label {partner}) -- key distinguishing "
            f"criteria between these two patterns."
        )
        return {"candidate_label": partner, "query_text": query_text}

    # Case 3: no known confusable partner for this label -- honest
    # fallback to a broad, unfiltered query rather than guessing a
    # target with no structural basis.
    pred_name = LABEL_NAMES.get(pred_label, str(pred_label)) if pred_label is not None else "the predicted label"
    issue_summary = "; ".join(issues) if issues else "a structural inconsistency"
    query_text = (
        f"Predicted label {pred_label!r} ({pred_name}) has {issue_summary}. "
        f"What does this inconsistency suggest about the correct label?"
    )
    return {"candidate_label": None, "query_text": query_text}


def _normalize_pred_label(pred_label):
    """Same normalization evaluate_model.py applies before its own check
    (line ~857): a string "benign" (any casing) normalizes to the literal
    "benign"; everything else passed through as-is (int labels expected).
    """
    if isinstance(pred_label, str) and pred_label.strip().lower() == "benign":
        return "benign"
    return pred_label


def _check_tag_values(pred_label, pred_tx_roles):
    """Faithful port of evaluate_model.py's real check (line ~860):
    used_tags.issubset(allowed). Returns True/False, or None if the
    label/shape isn't recognized (matches that file's own `continue`
    behavior -- such predictions are simply not counted, not treated as
    a failure).
    """
    if pred_label not in LABEL_ALLOWED_TX_ROLE_TAGS or not isinstance(pred_tx_roles, dict):
        return None
    allowed = LABEL_ALLOWED_TX_ROLE_TAGS[pred_label]
    used_tags = set(pred_tx_roles.values())
    return used_tags.issubset(allowed)


def _check_hash_fields(pred_label, pred_obj):
    """NEW check (not present in evaluate_model.py's actual logic --
    see module docstring). For the predicted label, every field in
    LABEL_ALLOWED_ROLES[pred_label] should be non-null, and every OTHER
    role field should be null. Returns (is_consistent_or_None, issues_list).

    issues_list contains human-readable strings for every violation
    found (empty list if consistent), e.g.:
        "victim_tx should be null for label 7 but is not"
        "attacker_tx should be non-null for label 0 but is null"
    """
    if pred_label not in LABEL_ALLOWED_ROLES:
        return None, []

    allowed_fields = LABEL_ALLOWED_ROLES[pred_label]
    issues = []
    for field in ALL_ROLE_FIELDS:
        val = pred_obj.get(field)
        is_null = val is None
        should_be_allowed = field in allowed_fields
        if should_be_allowed and is_null:
            issues.append(f"{field} should be non-null for label {pred_label!r} but is null")
        elif not should_be_allowed and not is_null:
            issues.append(f"{field} should be null for label {pred_label!r} but is not")

    return (len(issues) == 0), issues


def check_structural_consistency(parsed_prediction):
    """Runs both structural-consistency checks on a single parsed model
    prediction (the "parsed" dict from classify_tool.py's classify_window()
    output). Designed to be called automatically after every
    classify_window() call, per the architecture (Layer 3: automatic,
    not an orchestrator-invoked tool).

    Args:
        parsed_prediction: dict, the model's parsed output (must have at
            least "label"; "tx_roles" needed for the tag-value check,
            the four hash fields needed for the hash-field check --
            missing pieces simply make that specific check return None,
            not an error).

    Returns:
        dict with keys:
            checked: bool -- True if the label was recognized at all
                (i.e. at least one check could run).
            tag_value_consistent: bool or None
            hash_field_consistent: bool or None
            hash_field_issues: list[str] -- empty if consistent or if
                the check didn't run.
            is_structurally_consistent: bool or None -- AND of the two
                checks that DID run. None only if neither check could
                run (unrecognized label).
    """
    if not isinstance(parsed_prediction, dict):
        return {
            "checked": False,
            "tag_value_consistent": None,
            "hash_field_consistent": None,
            "hash_field_issues": [],
            "is_structurally_consistent": None,
        }

    pred_label = _normalize_pred_label(parsed_prediction.get("label"))
    pred_tx_roles = parsed_prediction.get("tx_roles")

    tag_value_consistent = _check_tag_values(pred_label, pred_tx_roles)
    hash_field_consistent, hash_field_issues = _check_hash_fields(pred_label, parsed_prediction)

    checks_run = [c for c in (tag_value_consistent, hash_field_consistent) if c is not None]
    if not checks_run:
        overall = None
    else:
        overall = all(checks_run)

    return {
        "checked": pred_label in LABEL_ALLOWED_TX_ROLE_TAGS or pred_label in LABEL_ALLOWED_ROLES,
        "tag_value_consistent": tag_value_consistent,
        "hash_field_consistent": hash_field_consistent,
        "hash_field_issues": hash_field_issues,
        "is_structurally_consistent": overall,
    }


if __name__ == "__main__":
    # Smoke test with hand-built cases -- no model/GPU needed, pure logic.
    # Covers: fully consistent case, tag-value violation, hash-field
    # violation (the exact "label 7 with non-null victim_tx" example from
    # evaluate_model.py's own comment), and benign.

    test_cases = [
        {
            "desc": "Consistent label 0 (Displacement)",
            "pred": {
                "label": 0,
                "attacker_tx": "0xAAA",
                "victim_tx": "0xBBB",
                "profit_tx": None,
                "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "victim", "3": "normal"},
            },
            "expect_consistent": True,
        },
        {
            "desc": "Tag-value violation: label 7 (attacker only) but tx_roles has a 'victim' tag",
            "pred": {
                "label": 7,
                "attacker_tx": "0xEEE",
                "victim_tx": None,
                "profit_tx": None,
                "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "victim"},  # 'victim' not allowed for label 7
            },
            "expect_consistent": False,
        },
        {
            "desc": "Hash-field violation: label 7 (attacker only) but victim_tx is non-null "
                    "(evaluate_model.py's own canonical example)",
            "pred": {
                "label": 7,
                "attacker_tx": "0xEEE",
                "victim_tx": "0xFFF",  # should be null for label 7
                "profit_tx": None,
                "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "normal"},
            },
            "expect_consistent": False,
        },
        {
            "desc": "Hash-field violation: label 0 but attacker_tx is null (missing required field)",
            "pred": {
                "label": 0,
                "attacker_tx": None,  # required for label 0
                "victim_tx": "0xBBB",
                "profit_tx": None,
                "oracle_tx": None,
                "tx_roles": {"1": "victim", "2": "normal"},
            },
            "expect_consistent": False,
        },
        {
            "desc": "Consistent benign",
            "pred": {
                "label": "benign",
                "attacker_tx": None,
                "victim_tx": None,
                "profit_tx": None,
                "oracle_tx": None,
                "tx_roles": {"1": "normal", "2": "normal"},
            },
            "expect_consistent": True,
        },
        {
            "desc": "Unrecognized label (should not crash, checked=False)",
            "pred": {"label": 99, "attacker_tx": None, "victim_tx": None,
                      "profit_tx": None, "oracle_tx": None, "tx_roles": {}},
            "expect_consistent": None,
        },
    ]

    all_passed = True
    for case in test_cases:
        result = check_structural_consistency(case["pred"])
        ok = result["is_structurally_consistent"] == case["expect_consistent"]
        all_passed = all_passed and ok
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['desc']}")
        print(f"   tag_value_consistent={result['tag_value_consistent']}  "
              f"hash_field_consistent={result['hash_field_consistent']}  "
              f"is_structurally_consistent={result['is_structurally_consistent']}")
        if result["hash_field_issues"]:
            for issue in result["hash_field_issues"]:
                print(f"   issue: {issue}")
        if not ok:
            print(f"   EXPECTED is_structurally_consistent={case['expect_consistent']}")
        print()

    print("ALL SMOKE TESTS PASSED" if all_passed else "SOME SMOKE TESTS FAILED -- see above")