"""
target_format.py
================
Turns a window's ground-truth label + roles into the exact JSON string the
model is trained to produce as OUTPUT.

This is the ONLY place the answer (attacker_tx/victim_tx/profit_tx/oracle_tx,
and the label itself) is allowed to appear -- never in the input prompt
(see prompt_format.py, which explicitly strips "role" and never includes
"roles" from the window).

Schema (locked, see project decision log point G):
{
  "label": <0-7 or "benign">,
  "attacker_tx": <hash | null>,
  "victim_tx": <hash | null>,
  "profit_tx": <hash | null>,
  "oracle_tx": <hash | null>,
  "explanation": <string>
}

All 5 role-related fields are ALWAYS present, null where inapplicable --
including for benign windows, which get the same full shape with every
role field null. This keeps one fixed schema across every label rather
than a variable schema per label, which is both easier to train a single
model against and gives a free internal-consistency check (e.g. if the
model predicts label 7 -- attacker-only -- but fills in a non-null
victim_tx, that's a catchable inconsistency).

NOTE on attacker_tx_all: this field (present in raw window data for
label 2 and some label 0 cases, listing multiple valid attacker hashes)
is intentionally NOT part of the training target. The target always uses
the single primary attacker_tx for consistency and simplicity. Instead,
attacker_tx_all is used at EVALUATION time only, as the valid-answer set
for scoring attacker_tx predictions leniently where it's non-null. See
eval logic (not this file) for that handling.

NOTE on explanation: DECIDED -- explanation is masked out of the training
loss entirely (option (b)). Rationale: we have no human-annotated gold
explanations for the real dataset, so any training target for this field
would have to be a deterministic template derived purely from the label +
roles (already known to the model as its own prediction) -- training on
that would just teach the model to paraphrase its own answer in a fixed
sentence shape, not to reason. Since RAG is intentionally NOT used during
training (locked decision -- naked training keeps the 3-tier RAG
comparison clean) and IS used at inference, explanation quality is
better left as an emergent, RAG-informed behavior at inference time
rather than something anchored to a synthetic template during training.
This also avoids the model becoming "sticky" to a rigid template style
that would fight against richer RAG-provided context later.

Practically: the label + 4 role fields are the ONLY parts of the target
JSON scored in the training loss (see the data collator / training script,
not this file, for the actual masking implementation -- this module still
provides build_template_explanation() below, kept available in case a
placeholder explanation string is ever needed for a fully-formed JSON
example (e.g. for a display/debug view), but it is NOT used as a loss
target during real training.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import re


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

ROLE_FIELDS = ["attacker_tx", "victim_tx", "profit_tx", "oracle_tx"]

# ---------------------------------------------------------------------------
# tx_roles: per-transaction role tagging, added to the target so the model
# is GRADED on classifying every transaction in the window, not just naming
# the single attacker_tx/victim_tx/etc. hash. See project decision log for
# the full discussion of why this was added (the existing hash fields let
# the model skip an explicit judgment on "boring" normal transactions;
# tx_roles closes that gap).
#
# DESIGN: keyed by TRANSACTION INDEX ("1", "2", ... matching the
# "Transaction N:" numbering already shown to the model in the prompt by
# prompt_format.py's format_prompt()), NOT by transaction hash. This was a
# deliberate choice, verified by measurement (see
# diagnose_tx_roles_token_cost.py's real-tokenizer runs): hash-keying would
# have cost ~5x more scored tokens per example (repeating a ~66-character
# hash as a JSON key for every transaction) for no benefit, since the model
# already sees each hash in its input once. Index-keying is both cheaper
# and safer (a missing/wrong index doesn't cascade-misalign anything the
# way a truncated positional LIST would, since it's a dict, not a list).
#
# VOCABULARY: the same 5-way role vocabulary already used elsewhere in this
# project -- "attacker", "victim", "profit", "oracle", "normal" -- applied
# uniformly regardless of label. Which of these actually appear in a given
# window's tx_roles is determined by the DATA itself (which roles the
# window's schema allows), not hardcoded per label -- e.g. a label-7
# (Atomic Sandwich) window should naturally show zero "victim"/"profit"
# tags, and that absence is now something the model is graded on producing
# correctly, not just a rule assumed by the flat schema.
# ---------------------------------------------------------------------------

import os as _os

# COMPACT tx_roles (retrain format, 2026-09-21): list ONLY the transactions that play a
# role (attacker/victim/profit/oracle); a transaction that is not listed is "normal"
# ({} when nothing has a role, e.g. benign). Cuts ~12-45% of output tokens (a 15-tx window
# wrote 14 "normal" lines = 45% of its output) and removes the "normal"-tag flood that
# class_weights.py had to offset. Set RKW_TX_ROLES_COMPACT=0 for the legacy full format.
TX_ROLES_COMPACT = _os.environ.get("RKW_TX_ROLES_COMPACT", "1") == "1"


def canonical_tx_roles(tx_roles):
    """Compact form of ANY tx_roles dict (drops "normal" entries) -- use on both sides
    when comparing a legacy full-format output with a compact one."""
    return {k: v for k, v in (tx_roles or {}).items() if v != "normal"}


def expand_tx_roles(tx_roles, n_tx):
    """Full form: every transaction 1..n_tx, unlisted ones "normal"."""
    full = {str(i): "normal" for i in range(1, int(n_tx) + 1)}
    full.update({str(k): v for k, v in (tx_roles or {}).items() if str(k).isdigit() and 1 <= int(k) <= int(n_tx)})
    return full


def build_tx_roles(window, max_normal_transactions=None,
                    max_normal_attack=None, max_normal_benign=None, compact=None):
    """Builds the tx_roles dict for a window: {"1": "normal", "2":
    "attacker", ...}, one entry per transaction, keyed by its 1-based
    position in the FILTERED transaction list (matching the
    "Transaction N:" numbering prompt_format.py's format_prompt() shows
    the model).

    NEW this cycle (CRITICAL): if max_normal_transactions is not None,
    this function MUST filter the transaction list via the EXACT SAME
    window_filtering.get_filtered_transactions() call prompt_format.py's
    format_window_transactions() uses -- NOT window.get("transactions")
    directly -- or the numbering here would silently diverge from what
    the model actually sees as input. This is the single most important
    invariant in the whole normal-transaction-capping feature; see
    window_filtering.py's module docstring for the full rationale.

    Label-conditional caps (max_normal_attack / max_normal_benign) must
    be passed identically here and in format_prompt -- resolved only
    inside window_filtering.resolve_max_normal().

    Falls back to "normal" for any transaction with a missing/None role
    field (conservative: an untagged transaction is never the labeled
    answer, so treating it as "normal" is the safe default -- consistent
    with prompt_format.py's truncate_token_transfers() using the same
    fallback for its role-conditional capping decision).

    ATTACKER-CLUSTER FIX (found 2026-09-19, auditing the L2/Suppression
    real-test regression in v19): `window["roles"]["attacker_tx_all"]`
    lists EVERY hash that belongs to the attacker's transaction cluster
    (populated for 100% of L2 windows -- mean 2-9 hashes each -- and for
    88 of the 1401 L0 windows), but the per-transaction `role` field on
    the raw window data only ever tags ONE of those hashes "attacker";
    the rest were "normal" by construction. Since build_tx_roles() used
    to read `role` alone, every one of the 1040 L2 training windows
    silently taught the model, at the tx_roles loss (a SCORED field),
    that 2-8 real attacker-cluster transactions per window are
    indistinguishable from unrelated bystanders -- directly undermining
    the one signal that actually defines L2 (a cluster of coordinated
    attacker transactions, not a single attacker tx). This is the same
    family of bug as the L0 revert-stratification root cause: a gold
    LABEL defect on a scored field, not a retrieval/prompt problem. Any
    hash in attacker_tx_all is now promoted to "attacker" here unless it
    already carries a more specific tag (victim/profit/oracle), which
    should not happen in practice but is preserved rather than
    silently overwritten if it ever does.
    """
    from window_filtering import get_filtered_transactions
    txs = get_filtered_transactions(
        window,
        max_normal=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )
    attacker_all = {
        h.lower() for h in ((window.get("roles") or {}).get("attacker_tx_all") or [])
    }
    out = {}
    for i, tx in enumerate(txs):
        role = tx.get("role") or "normal"
        tx_hash = (tx.get("hash") or "").lower()
        if role == "normal" and tx_hash in attacker_all:
            role = "attacker"
        out[str(i + 1)] = role
    if TX_ROLES_COMPACT if compact is None else compact:
        return canonical_tx_roles(out)
    return out


def normalize_label(raw_label):
    """Window data may store label as an int (0-7) or as the string
    "benign" -- normalize to whichever the schema expects for JSON output.
    Ints stay ints, "benign" (any casing) becomes the literal string
    "benign"."""
    if isinstance(raw_label, str) and raw_label.strip().lower() == "benign":
        return "benign"
    return int(raw_label)


def repair_schema_inconsistent_prediction(parsed):
    """Enforce locked role-structure on a parsed model prediction.

    Locked schema: Label 1 (Insertion) requires a non-null profit_tx AND a
    "profit" tag in tx_roles. Predictions of label=1 with neither profit
    signal are schema-inconsistent; the matching two-leg front-run label
    is 0 (Displacement).

    Empirically (v10 eval): this repair fixed ~214-257 windows with 0 harm
    to already-correct predictions. v11 training tried to teach the same
    rule via hard prompt + hard-pairs and instead caused the model to
    invent spurious profit hashes while still mislabeling L0 as 1.

    Returns (repaired_dict_or_same, did_repair: bool). Does not mutate
    the input dict.
    """
    if not isinstance(parsed, dict):
        return parsed, False
    lab = parsed.get("label")
    if lab != 1 and lab != "1":
        return parsed, False
    try:
        if int(lab) != 1:
            return parsed, False
    except (TypeError, ValueError):
        return parsed, False

    pt = parsed.get("profit_tx")
    null_pt = pt is None or pt == "" or (isinstance(pt, str) and pt.strip().lower() == "null")
    roles = parsed.get("tx_roles") or {}
    has_profit_role = False
    if isinstance(roles, dict):
        has_profit_role = any(v == "profit" for v in roles.values())

    if not null_pt or has_profit_role:
        # Has a profit signal -- leave as Insertion (even if hash is wrong).
        return parsed, False

    out = dict(parsed)
    out["label"] = 0
    out["profit_tx"] = None
    # Drop any accidental profit tags (none expected when null_pt).
    if isinstance(roles, dict) and has_profit_role:
        out["tx_roles"] = {
            k: ("normal" if v == "profit" else v) for k, v in roles.items()
        }
    return out, True


def build_template_explanation(label, roles):
    """Builds a short, deterministic explanation string from known facts
    about the window -- used as the training target's explanation field
    per option (a) above. This is intentionally plain/templated (not meant
    to be a rich human explanation) -- its purpose during training is to
    teach the model the general SHAPE and STYLE of a concise, grounded
    explanation, referencing which roles are involved, not to hand-craft
    rich reasoning we don't actually have annotated.
    """
    if label == "benign":
        return "No attack pattern detected among the transactions in this window."

    label_name = LABEL_NAMES.get(label, f"label {label}")
    present_roles = [r for r in ROLE_FIELDS if roles.get(r)]
    role_word_map = {
        "attacker_tx": "an attacker transaction",
        "victim_tx": "a victim transaction",
        "profit_tx": "a profit-realizing transaction",
        "oracle_tx": "an oracle-related transaction",
    }
    role_phrases = [role_word_map[r] for r in present_roles]

    if not role_phrases:
        role_clause = "no specific role transactions identified"
    elif len(role_phrases) == 1:
        role_clause = role_phrases[0]
    elif len(role_phrases) == 2:
        role_clause = f"{role_phrases[0]} and {role_phrases[1]}"
    else:
        role_clause = ", ".join(role_phrases[:-1]) + f", and {role_phrases[-1]}"

    return f"This window matches the {label_name} pattern, involving {role_clause}."


def format_target(window, explanation=None, max_normal_transactions=None,
                   max_normal_attack=None, max_normal_benign=None):
    """Builds the target JSON string for a window.

    Args:
        window: the raw window dict (must have "label" and "roles").
        explanation: optional override string. If None, a template
            explanation is generated via build_template_explanation
            (option (a) from the module docstring).
        max_normal_transactions: NEW this cycle, passed through to
            build_tx_roles() -- see that function's docstring for the
            critical index-alignment rationale.

    Returns:
        A JSON string (single line, no extra whitespace) exactly matching
        the locked output schema, PLUS a trailing "tx_roles" field (see
        build_tx_roles() above) -- added after "explanation" so the
        explanation-span math in format_target_with_explanation_span()
        below did not need to change at all; tx_roles simply comes after
        the region that function already knows how to handle.
    """
    label = normalize_label(window["label"])
    roles = window.get("roles", {}) or {}

    target_obj = {
        "label": label,
        "attacker_tx": roles.get("attacker_tx"),
        "victim_tx": roles.get("victim_tx"),
        "profit_tx": roles.get("profit_tx"),
        "oracle_tx": roles.get("oracle_tx"),
    }

    if explanation is None:
        explanation = build_template_explanation(label, roles)
    target_obj["explanation"] = explanation
    target_obj["tx_roles"] = build_tx_roles(
        window,
        max_normal_transactions=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )

    return json.dumps(target_obj, separators=(",", ": "))


def format_target_with_explanation_span(window, explanation=None, max_normal_transactions=None,
                                         max_normal_attack=None, max_normal_benign=None):
    """Same as format_target(), but ALSO returns the character span
    (start, end) of the explanation VALUE within the returned JSON string
    -- this is what the training data collator uses to mask those specific
    tokens out of the loss (per the locked decision: label + 4 role fields
    are scored, explanation is not).

    NEW this cycle: max_normal_transactions passed through to
    build_tx_roles() -- see that function's docstring.

    Returns:
        (json_str, (span_start, span_end))
        where json_str[span_start:span_end] == the explanation string
        value (including its surrounding quote characters, so the collator
        can mask the quotes too -- simplest to just mask the whole value
        region including quotes rather than trying to preserve them).
    """
    label = normalize_label(window["label"])
    roles = window.get("roles", {}) or {}

    if explanation is None:
        explanation = build_template_explanation(label, roles)

    # Build the JSON up to (not including) explanation, so we can find
    # exactly where the explanation value starts by construction rather
    # than by fragile string-searching after the fact.
    prefix_obj = {
        "label": label,
        "attacker_tx": roles.get("attacker_tx"),
        "victim_tx": roles.get("victim_tx"),
        "profit_tx": roles.get("profit_tx"),
        "oracle_tx": roles.get("oracle_tx"),
    }
    prefix_json = json.dumps(prefix_obj, separators=(",", ": "))
    # prefix_json currently ends in "}" -- we need to splice in the
    # explanation field before that closing brace.
    assert prefix_json.endswith("}")
    prefix_without_close = prefix_json[:-1]  # drop trailing "}"

    explanation_key_part = ',"explanation": '
    quoted_explanation = json.dumps(explanation)  # adds surrounding quotes + escaping

    full_json_without_tx_roles = prefix_without_close + explanation_key_part + quoted_explanation + "}"

    span_start = len(prefix_without_close) + len(explanation_key_part)
    span_end = span_start + len(quoted_explanation)

    # sanity check: the span should exactly reproduce the quoted explanation
    assert full_json_without_tx_roles[span_start:span_end] == quoted_explanation, (
        "Internal error: explanation span calculation is wrong -- "
        f"expected {quoted_explanation!r}, got {full_json_without_tx_roles[span_start:span_end]!r}"
    )

    # Splice tx_roles in AFTER the explanation, i.e. after the closing "}"
    # computed above -- this means span_start/span_end (already verified
    # correct against full_json_without_tx_roles) remain EXACTLY valid
    # against the final full_json too, since everything before span_end
    # is byte-for-byte unchanged by this step.
    assert full_json_without_tx_roles.endswith("}")
    without_final_close = full_json_without_tx_roles[:-1]
    tx_roles = build_tx_roles(
        window,
        max_normal_transactions=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )
    tx_roles_json = json.dumps(tx_roles, separators=(",", ": "))
    full_json = without_final_close + f',"tx_roles": {tx_roles_json}' + "}"

    # re-verify the span is STILL correct against the final full_json
    # (should be unaffected, since tx_roles was appended strictly after
    # span_end -- this assertion catches any future refactor that
    # accidentally breaks that invariant).
    assert full_json[span_start:span_end] == quoted_explanation, (
        "Internal error: appending tx_roles corrupted the explanation span -- "
        f"expected {quoted_explanation!r}, got {full_json[span_start:span_end]!r}"
    )

    return full_json, (span_start, span_end)


def format_target_with_all_spans(window, explanation=None, max_normal_transactions=None,
                                  max_normal_attack=None, max_normal_benign=None):
    """Builds the target JSON string AND returns character spans for
    EVERY region that per-decision-log LOSS WEIGHTING needs to identify:
      - the "label" field's VALUE span (for window-level label weighting)
      - each "tx_roles" entry's VALUE span, keyed by the SAME transaction
        index string used in tx_roles itself (for tag-level weighting)

    NEW this cycle: max_normal_transactions passed through to
    build_tx_roles() -- see that function's docstring for the critical
    index-alignment rationale this whole feature depends on.

    This is a SEPARATE function from format_target_with_explanation_span
    (which only exposes the explanation span, for masking) -- kept
    separate rather than overloading that function's return signature,
    since masking (explanation) and weighting (label, tx_roles) are two
    independent concerns with different call sites (data_collator.py's
    tokenize_and_mask for masking; the training loop's weighted loss for
    weighting).

    Returns:
        (json_str, label_span, tx_roles_spans)
        where:
          json_str[label_span[0]:label_span[1]] == the label's JSON-
            encoded value (e.g. "6" or "\"benign\"", NOT including the
            "label" key itself)
          tx_roles_spans is a dict {tx_index_str: (start, end)} where
            json_str[start:end] == that transaction's JSON-encoded role
            VALUE (e.g. "\"attacker\"", including its quotes)

    Built ENTIRELY by construction (measuring json.dumps() output of
    progressively larger pieces), never by string-searching the final
    JSON -- the same philosophy format_target_with_explanation_span
    already uses, for the same reason: string-searching for a value like
    "0" or "\"normal\"" is fragile (that exact text could coincidentally
    appear elsewhere in the JSON), while building-and-measuring is exact
    by construction.
    """
    label = normalize_label(window["label"])
    roles = window.get("roles", {}) or {}

    if explanation is None:
        explanation = build_template_explanation(label, roles)

    tx_roles = build_tx_roles(
        window,
        max_normal_transactions=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )

    # ---- Locate the label VALUE span ----
    # Build just {"label": <value> and measure where <value> starts/ends.
    label_key_part = '{"label": '
    quoted_label = json.dumps(label)
    label_span_start = len(label_key_part)
    label_span_end = label_span_start + len(quoted_label)

    # ---- Build the rest of the prefix (role hash fields) after label ----
    prefix_obj = {
        "label": label,
        "attacker_tx": roles.get("attacker_tx"),
        "victim_tx": roles.get("victim_tx"),
        "profit_tx": roles.get("profit_tx"),
        "oracle_tx": roles.get("oracle_tx"),
    }
    prefix_json = json.dumps(prefix_obj, separators=(",", ": "))
    assert prefix_json.startswith(label_key_part), (
        "Internal error: label_key_part assumption doesn't match json.dumps output -- "
        f"expected prefix {label_key_part!r}, got start of {prefix_json[:20]!r}"
    )
    assert prefix_json[label_span_start:label_span_end] == quoted_label, (
        "Internal error: label span calculation is wrong -- "
        f"expected {quoted_label!r}, got {prefix_json[label_span_start:label_span_end]!r}"
    )

    assert prefix_json.endswith("}")
    prefix_without_close = prefix_json[:-1]

    explanation_key_part = ',"explanation": '
    quoted_explanation = json.dumps(explanation)
    without_tx_roles = prefix_without_close + explanation_key_part + quoted_explanation + "}"

    # ---- Splice in tx_roles, this time tracking each entry's span ----
    assert without_tx_roles.endswith("}")
    without_final_close = without_tx_roles[:-1]

    tx_roles_key_part = ',"tx_roles": {'
    running = without_final_close + tx_roles_key_part
    tx_roles_spans = {}

    tx_indices = list(tx_roles.keys())
    for i, tx_idx in enumerate(tx_indices):
        role_value = tx_roles[tx_idx]
        entry_key_part = json.dumps(tx_idx) + ": "
        quoted_role_value = json.dumps(role_value)

        running += entry_key_part
        value_start = len(running)
        running += quoted_role_value
        value_end = len(running)
        tx_roles_spans[tx_idx] = (value_start, value_end)

        # sanity check immediately, while we still have the small pieces
        assert running[value_start:value_end] == quoted_role_value, (
            f"Internal error: tx_roles span for index {tx_idx!r} is wrong -- "
            f"expected {quoted_role_value!r}, got {running[value_start:value_end]!r}"
        )

        if i < len(tx_indices) - 1:
            running += ","

    running += "}}"  # close tx_roles object, then close the top-level object
    full_json = running

    # final full-string sanity checks
    assert full_json[label_span_start:label_span_end] == quoted_label, (
        "Internal error: label span invalid against final full_json"
    )
    for tx_idx, (start, end) in tx_roles_spans.items():
        expected = json.dumps(tx_roles[tx_idx])
        assert full_json[start:end] == expected, (
            f"Internal error: tx_roles span for {tx_idx!r} invalid against final full_json"
        )

    # also confirm the result is valid, parseable JSON and matches format_target()
    parsed_check = json.loads(full_json)
    assert parsed_check["label"] == label or (label == "benign" and parsed_check["label"] == "benign"), (
        "Internal error: constructed JSON's label doesn't match input"
    )
    assert parsed_check["tx_roles"] == tx_roles, (
        "Internal error: constructed JSON's tx_roles doesn't match build_tx_roles() output"
    )

    return full_json, (label_span_start, label_span_end), tx_roles_spans



# Schema field names used for light repair of a common generation bug:
# missing comma between adjacent keys, e.g.  ..."text""tx_roles": {...
_SCHEMA_JSON_KEYS = (
    "label", "attacker_tx", "victim_tx", "profit_tx", "oracle_tx",
    "explanation", "tx_roles",
)


def _strip_code_fences(text):
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, count=1, flags=re.IGNORECASE)
        s = re.sub(r"\s*```\s*$", "", s)
    return s.strip()


def _light_repair_missing_commas(text):
    """Fixes ""next_key": -> ","next_key": for known schema keys.

    Observed on v7 bare eval: explanation string closed then next key
    started without a comma (JSONDecodeError: Expecting ',' delimiter).
    """
    s = text
    for key in _SCHEMA_JSON_KEYS:
        s = s.replace(f'""{key}":', f'","{key}":')
    return s


def extract_first_json_object(text):
    """Best-effort parse of the first top-level JSON object in model output.

    Handles: leading/trailing junk ("Extra data"), markdown fences, and the
    missing-comma-between-keys repair above. Returns (obj_or_none, error_or_none).
    """
    if text is None:
        return None, "empty generation"
    if not isinstance(text, str):
        return None, f"expected str, got {type(text)}"

    candidates = [_strip_code_fences(text)]
    repaired = _light_repair_missing_commas(candidates[0])
    if repaired != candidates[0]:
        candidates.append(repaired)

    # v7 salvage: the free-text `explanation` value is the #1 source of invalid
    # JSON (unescaped inner quotes -> "Expecting ',' delimiter" on the
    # explanation line). It is NOT scored, so if the raw parse fails, retry
    # with the explanation value nulled out. Matches the value up to the
    # closing quote that is immediately followed by ,"tx_roles" or }.
    for base in list(candidates):
        stripped = re.sub(
            r'"explanation"\s*:\s*".*?"(\s*(?:,\s*"tx_roles"|}))',
            r'"explanation": null\1',
            base,
            flags=re.DOTALL,
        )
        if stripped != base:
            candidates.append(stripped)

    decoder = json.JSONDecoder()
    last_err = None
    for s in candidates:
        start = s.find("{")
        if start < 0:
            last_err = "no JSON object found"
            continue
        try:
            obj, _end = decoder.raw_decode(s, start)
            if isinstance(obj, dict):
                return obj, None
            last_err = "Top-level JSON is not an object"
        except json.JSONDecodeError as e:
            last_err = str(e)
            continue
    return None, last_err or "failed to parse JSON object"


def validate_target_json(json_str, *, allow_null_explanation=False, allow_missing_tx_roles=False,
                          expected_n_transactions=None):
    """Parses a (model-produced or gold) target JSON string and checks it
    against the schema. Returns (is_valid, parsed_or_none, error_message).

    Parsing is salvage-aware (see extract_first_json_object): trailing junk
    after a complete object, markdown fences, and a common missing-comma
    glitch between schema keys are repaired before schema checks. Gold
    targets from format_target() remain unchanged and still parse cleanly.

    allow_null_explanation:
      False (default / "strict") -- explanation must be a string (final schema).
      True ("structural") -- explanation may be null. Use this for dry-run
      generation checks: explanation is masked out of the training loss, so
      a lightly-trained model often emits null there; that still counts as
      pipeline mechanics working if the rest of the JSON shape is correct.

    allow_missing_tx_roles:
      False (default / "strict") -- tx_roles must be present and be a dict.
      True ("structural") -- tx_roles may be missing entirely. Same
      rationale as allow_null_explanation: tx_roles is a NEW, larger part
      of the target schema, and a lightly-trained model (e.g. at dry-run
      scale) may not yet reliably produce it -- for early-training/dry-run
      sanity checks, a valid label + role hashes with tx_roles absent
      still demonstrates the core pipeline mechanics are working.

    expected_n_transactions:
      Optional int. If provided AND tx_roles is present, additionally
      checks that tx_roles has exactly this many entries (i.e. the model
      tagged every transaction it was shown, not a subset). Pass
      len(window["transactions"]) from the calling context if you want
      this stricter completeness check; omit to skip it (e.g. for
      allow_missing_tx_roles=True dry-run checks where partial output is
      expected/acceptable).

      IMPORTANT (this cycle): if normal-transaction capping is active
      during training, callers evaluating a model's generation should
      pass the FILTERED transaction count (i.e.
      len(get_filtered_transactions(window, max_normal=...))), NOT the
      raw len(window["transactions"]), or this check will incorrectly
      fail for every capped window. This function itself does not know
      whether capping was used to produce the window it's validating --
      that context must come from the caller.
    """
    obj, parse_err = extract_first_json_object(json_str)
    if obj is None:
        return False, None, f"Not valid JSON: {parse_err}"

    if not isinstance(obj, dict):
        return False, None, "Top-level JSON is not an object"

    # v7 salvage: the model sometimes tags a tx "benign" (the window-level
    # vocabulary) instead of "normal" -- same meaning. Coerce up front so it
    # doesn't fail the whole window, regardless of which other check runs.
    _txr = obj.get("tx_roles")
    if isinstance(_txr, dict):
        for _k, _v in list(_txr.items()):
            if _v == "benign":
                _txr[_k] = "normal"

    required_fields = {"label", "attacker_tx", "victim_tx", "profit_tx", "oracle_tx", "explanation"}
    if not allow_missing_tx_roles:
        required_fields = required_fields | {"tx_roles"}
    missing = required_fields - set(obj.keys())
    if missing:
        return False, obj, f"Missing required fields: {missing}"

    label = obj["label"]
    valid_label = (label == "benign") or (isinstance(label, int) and 0 <= label <= 7)
    if not valid_label:
        return False, obj, f"Invalid label value: {label!r}"

    for role_field in ROLE_FIELDS:
        val = obj[role_field]
        if val is not None and not isinstance(val, str):
            return False, obj, f"{role_field} must be a hash string or null, got {type(val)}"

    expl = obj["explanation"]
    if allow_null_explanation:
        if expl is not None and not isinstance(expl, str):
            return False, obj, "explanation must be a string or null"
    else:
        if not isinstance(expl, str):
            return False, obj, "explanation must be a string"

    if "tx_roles" in obj:
        tx_roles = obj["tx_roles"]
        if not isinstance(tx_roles, dict):
            return False, obj, f"tx_roles must be an object/dict, got {type(tx_roles)}"

        VALID_ROLE_VALUES = {"attacker", "victim", "profit", "oracle", "normal"}
        for key, val in tx_roles.items():
            if not isinstance(key, str) or not key.isdigit():
                return False, obj, f"tx_roles key {key!r} is not a valid transaction index string"
            # Model generations sometimes emit nested objects/lists here;
            # those are unhashable and must be treated as invalid schema,
            # not crash validation with TypeError.
            if not isinstance(val, str) or val not in VALID_ROLE_VALUES:
                return False, obj, (
                    f"tx_roles value {val!r} for key {key!r} is not one of "
                    f"{VALID_ROLE_VALUES} (got type {type(val).__name__})"
                )

        if expected_n_transactions is not None and len(tx_roles) != expected_n_transactions and not (
            TX_ROLES_COMPACT and all(int(k) <= expected_n_transactions and int(k) >= 1 for k in tx_roles)
        ):
            return False, obj, (
                f"tx_roles has {len(tx_roles)} entries, expected exactly "
                f"{expected_n_transactions} (one per transaction shown)"
            )

    return True, obj, None


if __name__ == "__main__":
    # Self-test using representative windows covering: normal attacker/
    # victim label, a benign case, an oracle-role label, and an attacker-
    # only label (7) -- confirms all role fields are always present with
    # correct nulls, and the JSON round-trips through validation cleanly.

    test_cases = [
        {
            "window": {
                "label": 0,
                "roles": {"attacker_tx": "0xAAA", "victim_tx": "0xBBB", "profit_tx": None, "oracle_tx": None},
                "transactions": [
                    {"hash": "0xAAA", "role": "attacker"},
                    {"hash": "0xZZZ", "role": "normal"},
                    {"hash": "0xBBB", "role": "victim"},
                ],
            },
            "desc": "standard attacker/victim label",
        },
        {
            "window": {
                "label": "benign",
                "roles": {"attacker_tx": None, "victim_tx": None, "profit_tx": None, "oracle_tx": None},
                "transactions": [
                    {"hash": "0x111", "role": "normal"},
                    {"hash": "0x222", "role": "normal"},
                ],
            },
            "desc": "benign window",
        },
        {
            "window": {
                "label": 6,
                "roles": {"attacker_tx": "0xCCC", "victim_tx": None, "profit_tx": None, "oracle_tx": "0xDDD"},
                "transactions": [
                    {"hash": "0xCCC", "role": "attacker"},
                    {"hash": "0xDDD", "role": "oracle"},
                    {"hash": "0xEEE", "role": "normal"},
                ],
            },
            "desc": "oracle displacement (attacker + oracle, no victim)",
        },
        {
            "window": {
                "label": 7,
                "roles": {"attacker_tx": "0xEEE", "victim_tx": None, "profit_tx": None, "oracle_tx": None},
                "transactions": [
                    {"hash": "0xEEE", "role": "attacker"},
                ],
            },
            "desc": "atomic sandwich (attacker only)",
        },
    ]

    for case in test_cases:
        target_str = format_target(case["window"])
        print(f"[{case['desc']}]")
        print(f"  target: {target_str}")
        is_valid, parsed, err = validate_target_json(
            target_str, expected_n_transactions=len(case["window"]["transactions"])
        )
        assert is_valid, f"FAIL: generated target failed its own validation: {err}"
        # confirm all fields always present, including the new tx_roles
        for f in ["label", "attacker_tx", "victim_tx", "profit_tx", "oracle_tx", "explanation", "tx_roles"]:
            assert f in parsed, f"FAIL: field {f} missing from parsed target"
        # tx_roles must have exactly one entry per transaction, keyed by 1-based index
        expected_keys = {str(i + 1) for i in range(len(case["window"]["transactions"]))}
        assert set(parsed["tx_roles"].keys()) == expected_keys, (
            f"FAIL: tx_roles keys {set(parsed['tx_roles'].keys())} != expected {expected_keys}"
        )
        # tx_roles values must match the raw transactions' role fields exactly
        for i, tx in enumerate(case["window"]["transactions"]):
            assert parsed["tx_roles"][str(i + 1)] == tx["role"], (
                f"FAIL: tx_roles['{i+1}'] = {parsed['tx_roles'][str(i+1)]!r}, "
                f"expected {tx['role']!r}"
            )
        print(f"  tx_roles: {parsed['tx_roles']}")
        print(f"  valid: {is_valid}\n")

    print("All self-tests passed: schema always complete (including tx_roles), JSON always valid, "
          "tx_roles correctly reflects each transaction's real role.")

    print("\n--- Testing format_target_with_explanation_span ---")
    for case in test_cases:
        full_json, (start, end) = format_target_with_explanation_span(case["window"])
        extracted = full_json[start:end]
        print(f"[{case['desc']}]")
        print(f"  full_json: {full_json}")
        print(f"  span=({start},{end})  extracted={extracted!r}")

        # the extracted span must be exactly the JSON-quoted explanation string
        is_valid, parsed, err = validate_target_json(full_json)
        assert is_valid, f"FAIL: full_json with spliced explanation failed validation: {err}"
        expected_quoted = json.dumps(parsed["explanation"])
        assert extracted == expected_quoted, (
            f"FAIL: span extraction mismatch. Expected {expected_quoted!r}, got {extracted!r}"
        )
        print("  span correctly isolates the explanation value\n")

    print("All explanation-span self-tests passed.")

    print("\n--- Testing NEW normal-transaction capping (this cycle) ---")
    # Build a window with many normal transactions and few labeled ones,
    # matching the real-data pattern this feature targets (labels 3/4/5/6).
    many_normals_window = {
        "window_id": "test_capping",
        "label": 6,
        "roles": {"attacker_tx": "0xATK", "victim_tx": None, "profit_tx": None, "oracle_tx": "0xORC"},
        "transactions": (
            [{"hash": "0xATK", "role": "attacker"}]
            + [{"hash": f"0xNORM{i}", "role": "normal"} for i in range(24)]
            + [{"hash": "0xORC", "role": "oracle"}]
        ),
    }
    assert len(many_normals_window["transactions"]) == 26, "Test setup sanity check"

    # WITHOUT capping: tx_roles should have all 26 entries.
    uncapped_roles = build_tx_roles(many_normals_window, max_normal_transactions=None)
    assert len(uncapped_roles) == 26, f"FAIL: uncapped should have 26 entries, got {len(uncapped_roles)}"
    print(f"  Uncapped tx_roles entry count: {len(uncapped_roles)} (expected 26)")

    # WITH capping (max_normal=5): should have 1 attacker + 5 normal + 1 oracle = 7 entries,
    # and CRITICALLY, must match prompt_format.py's format_window_transactions() numbering exactly.
    capped_roles = build_tx_roles(many_normals_window, max_normal_transactions=5)
    assert len(capped_roles) == 7, f"FAIL: capped should have 7 entries, got {len(capped_roles)}"
    print(f"  Capped (max_normal=5) tx_roles: {capped_roles}")
    assert capped_roles["1"] == "attacker", f"FAIL: position 1 should be the attacker, got {capped_roles['1']!r}"
    assert capped_roles["7"] == "oracle", f"FAIL: position 7 (last) should be the oracle, got {capped_roles['7']!r}"
    for i in range(2, 7):
        assert capped_roles[str(i)] == "normal", f"FAIL: position {i} should be normal, got {capped_roles[str(i)]!r}"
    print("  PASS: capped tx_roles correctly keeps attacker at position 1, oracle at LAST position "
          "(7), and 5 normals in between -- matching what format_window_transactions() with the "
          "SAME max_normal_transactions value would produce, by construction (both call the same "
          "shared window_filtering.get_filtered_transactions()).")

    # Also verify format_target_with_all_spans works correctly with capping active.
    full_json, label_span, tx_roles_spans = format_target_with_all_spans(
        many_normals_window, max_normal_transactions=5
    )
    parsed = json.loads(full_json)
    assert len(parsed["tx_roles"]) == 7, f"FAIL: format_target_with_all_spans's tx_roles should have 7 entries with capping active"
    assert len(tx_roles_spans) == 7, f"FAIL: tx_roles_spans should have 7 entries with capping active"
    is_valid, _, err = validate_target_json(full_json, expected_n_transactions=7)
    assert is_valid, f"FAIL: capped target JSON failed validation: {err}"
    print("  PASS: format_target_with_all_spans() correctly produces a 7-entry tx_roles + matching "
          "spans when max_normal_transactions=5 is passed through, and the result validates "
          "correctly against expected_n_transactions=7 (the FILTERED count, not the raw 26).")

    print("\nAll normal-transaction-capping self-tests passed.")