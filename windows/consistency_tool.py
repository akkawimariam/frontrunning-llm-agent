"""
consistency_tool.py
====================
check_structural_consistency(parsed_prediction) -> dict

Structural-consistency check of one parsed prediction, run automatically after
every classify_window() call (not an orchestrator-invoked tool). Two checks:

1. TAG-VALUE check (LABEL_ALLOWED_TX_ROLE_TAGS): the tx_roles tags used are a
   subset of the tags allowed for the predicted label. Same dict and comparison
   as evaluation/evaluate_model.py.

2. HASH-FIELD check (LABEL_ALLOWED_ROLES): for the predicted label, exactly the
   ALLOWED hash fields should be non-null and all OTHERS null. It finds both a
   missing required hash and a hash that should not be there, e.g. a label-7
   prediction with a non-null victim_tx (label 7 structurally has no victim).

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
    # }"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

# ---------------------------------------------------------------------------
# LABEL_ALLOWED_TX_ROLE_TAGS -- same dict as in evaluate_model.py; keep the two
# in sync.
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
# LABEL_ALLOWED_ROLES -- hash fields that must be non-null per label (check #2
# in the module docstring).
# ---------------------------------------------------------------------------
LABEL_ALLOWED_ROLES = {
    0: {"attacker_tx", "victim_tx"},
    1: {"attacker_tx", "victim_tx", "profit_tx"},
    2: {"attacker_tx"},   # no victim_tx:
                           # Suppression prevents the victim's transaction from
                           # being included, so there is no victim transaction
                           # hash to record.
    3: {"attacker_tx", "victim_tx"},
    4: {"attacker_tx", "victim_tx"},
    5: {"attacker_tx", "victim_tx"},
    6: {"attacker_tx", "oracle_tx"},   # no victim -- liquidator vs oracle
    7: {"attacker_tx"},                # attacker only -- atomic sandwich
    "benign": set(),                    # all null
}

ALL_ROLE_FIELDS = ["attacker_tx", "victim_tx", "profit_tx", "oracle_tx"]

# ---------------------------------------------------------------------------
# CONFUSABLE_GROUPS -- the label pairs/groups that are hard for the model to
# distinguish. Used by suggest_escalation_target() below to derive a specific
# candidate_label for the retrieval query from the structural inconsistency,
# rather than from the model's own predicted label.
# ---------------------------------------------------------------------------
CONFUSABLE_GROUPS = {
    0: 1, 1: 0,       # Displacement <-> Insertion
    3: 4, 4: 3,       # NFT Mint Sniping <-> NFT Buy Displacement
    6: 7, 7: 6,       # Oracle Displacement <-> Atomic Sandwich (liquidation family)
}

# Human-readable label names, for building the query_text -- same as
# LABEL_NAMES in target_format.py (copied so that this module has no imports).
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

    The target comes from the structural fact itself: e.g. label 1 predicted
    without profit_tx (required for label 1) points to label 0, and a query
    about any other pair would retrieve irrelevant content.

    Priority order for deriving the target:
      1. If hash_field_issues names a specific missing/extra field, and
         the predicted label has a known confusable partner (see
         CONFUSABLE_GROUPS), target that partner.
      2. Else, if the predicted label is simply IN a confusable group
         (e.g. a tag-value-only inconsistency), target its known partner.
      3. Else (inconsistent but no known confusable partner), return
         candidate_label=None, i.e. a broad, unfiltered query.

    Args:
        parsed_prediction: the model's parsed classify_window output
            (needs at least "label").
        consistency_result: the dict returned by
            check_structural_consistency() for this same prediction.

    Returns:
        dict: {"candidate_label": int or None, "query_text": str}
        Always returns a usable query_text, even in the None-target case."""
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

    # Case 3: no known confusable partner for this label -- broad,
    # unfiltered query.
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
    """For the predicted label, every field in LABEL_ALLOWED_ROLES[pred_label]
    should be non-null, and every OTHER role field should be null.
    Returns (is_consistent_or_None, issues_list).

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
    # violation (label 7 with non-null victim_tx), and benign.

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