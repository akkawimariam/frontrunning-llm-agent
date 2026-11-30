"""
window_filtering.py
=====================
NEW module (this cycle): provides the SINGLE, SHARED function for
capping "normal" (unlabeled/background) transactions within a window,
used by BOTH prompt_format.py (what the model SEES as input) and
target_format.py (what tx_roles is built FROM as the training target).

WHY THIS MUST BE A SINGLE SHARED FUNCTION, NOT TWO INDEPENDENT ONES:
Per a real data check (check_normal_txn_counts.py), labels 3/4/5/6 have
windows where ~23-24 of ~25-26 total transactions are "normal"
background noise, with only ~2 labeled (attacker/victim/profit/oracle)
transactions carrying real signal. Capping the normal transactions
directly targets the exact windows currently driving the longest
sequences (and, per the GPU diagnostics this cycle, the most sustained
compute/heat load).

THE CRITICAL CORRECTNESS RISK THIS MODULE EXISTS TO PREVENT:
prompt_format.py's format_prompt() numbers transactions as "Transaction
1:", "Transaction 2:", etc., in order, and this numbering is EXACTLY
what target_format.py's build_tx_roles() uses as the KEYS of the
tx_roles target dict ("1": "normal", "2": "attacker", ...). If these two
functions independently decided which transactions to keep/drop (even
using the identical FILTERING LOGIC), any drift between their
implementations -- including something as subtle as a different random
seed, different iteration order, or one being updated later without the
other -- would silently misalign the input's "Transaction N" numbering
against the target's tx_roles keys. This is EXACTLY the kind of bug
that would not raise any exception, would not fail validate_target_json
(which only checks tx_roles' own internal shape, not whether it matches
the ACTUAL prompt seen by the model), and would silently teach the
model an incorrect input-to-target mapping -- a severe, hard-to-detect
correctness bug.

THE FIX: this module's cap_normal_transactions() is the ONLY place this
filtering decision is made, for a given window. Both prompt_format.py
and target_format.py call THIS function and use its OUTPUT LIST
directly (in the same order) for their own downstream numbering. This
guarantees, BY CONSTRUCTION, that "Transaction N" in the prompt and key
"N" in tx_roles always refer to the exact same real transaction.

DETERMINISM: capping is fully deterministic given the SAME window input
-- no randomness. This is important because the SAME window may be
processed multiple times independently (once by format_prompt() when
building the model's input, once by build_tx_roles() when building the
target) within a single training example's construction, and a
non-deterministic filter would break the alignment guarantee above even
if called correctly by both sides.

LABEL-CONDITIONAL CAPS (added this cycle):
Attack windows (labels 0-7) and benign windows have fundamentally
different shapes -- attacks often carry ~20-24 background normals with
~2 labeled txs, while benign windows are ALL normals (no role-tagged
txs). A single global max_normal=0 would empty every benign window
(catastrophic). resolve_max_normal() / get_filtered_transactions()
therefore support SEPARATE caps for attack vs benign, still resolved
in THIS one module so prompt and target can never disagree on which
cap applied to a given window.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()


def is_benign_window(window):
    """True iff this window's label is benign.

    Implemented HERE (not via target_format.normalize_label) to avoid an
    import cycle: target_format imports this module. Matching the same
    casing rule normalize_label uses for the string "benign".
    """
    raw = window.get("label")
    return isinstance(raw, str) and raw.strip().lower() == "benign"


def resolve_max_normal(window, max_normal=None, max_normal_attack=None, max_normal_benign=None):
    """Pick the effective max_normal for THIS window.

    Modes:
      - Label-conditional: if max_normal_attack is not None OR
        max_normal_benign is not None, use max_normal_benign for benign
        windows and max_normal_attack for all other labels. A None on
        either side means "no cap for that class."
      - Legacy global: if NEITHER split arg is set, use max_normal for
        every window (original single-cap behavior). None = no capping.

    Callers that want split mode should pass BOTH attack and benign
    (training CLI validates this). Resolving here -- not in prompt vs
    target separately -- preserves the index-alignment guarantee.
    """
    split_mode = (max_normal_attack is not None) or (max_normal_benign is not None)
    if split_mode:
        if is_benign_window(window):
            return max_normal_benign
        return max_normal_attack
    return max_normal


def cap_normal_transactions(window, max_normal):
    """Given a raw window dict, returns a NEW list of transaction dicts
    (does not mutate the input) where:
      - ALL role-tagged (non-normal, non-None-role) transactions are
        ALWAYS kept, regardless of max_normal -- this is REAL, LABELED
        SIGNAL and must never be dropped, matching the same principle
        prompt_format.py's truncate_token_transfers() already uses for
        token_transfers capping (never touch labeled transactions).
      - "normal"/untagged transactions (role is None or "normal") are
        capped to the FIRST max_normal such transactions ENCOUNTERED IN
        THE WINDOW'S ORIGINAL CHRONOLOGICAL ORDER -- keeping the first N
        rather than a random/last-N sample preserves the same
        "chronological order is real signal" principle already
        documented in prompt_format.py's module docstring.
      - The OVERALL RELATIVE ORDER of transactions is preserved exactly
        as in the original window -- i.e. if the original order was
        [normal, attacker, normal, normal, victim, normal, normal,
        normal, normal, normal], and max_normal=2, the result is
        [normal, attacker, normal, victim] (the first TWO normals kept,
        in their original relative positions, all labeled transactions
        kept, later normals dropped) -- NOT reordered, NOT grouped by
        role, just filtered in place.

    If max_normal is None or the window has <= max_normal normal
    transactions already, returns the transactions UNCHANGED (as a new
    list, still not mutating the input) -- this is a strict cap, never
    a padding/inflation operation.

    Args:
        window: raw window dict with a "transactions" key (list of tx dicts,
                each optionally having a "role" field).
        max_normal: int, the maximum number of "normal"/untagged
                    transactions to keep. None disables capping entirely.

    Returns:
        A new list of transaction dicts (references to the SAME dict
        objects as in the input, not deep copies -- callers should not
        mutate individual transaction dicts in place).
    """
    txs = window.get("transactions", [])
    if max_normal is None:
        return list(txs)

    result = []
    n_normal_kept = 0
    for tx in txs:
        role = tx.get("role")
        is_normal = role in (None, "normal")
        if not is_normal:
            # Role-tagged transaction: ALWAYS kept, never counted against the cap.
            result.append(tx)
        else:
            if n_normal_kept < max_normal:
                result.append(tx)
                n_normal_kept += 1
            # else: this normal transaction is dropped (capped out).

    return result


def get_filtered_transactions(window, max_normal=None,
                               max_normal_attack=None, max_normal_benign=None):
    """Canonical entry point BOTH prompt_format.py and target_format.py
    must call to get the filtered transaction list for a window.

    Resolves the effective cap via resolve_max_normal() (supports legacy
    global max_normal OR label-conditional attack/benign caps), then
    applies cap_normal_transactions(). Callers must pass the SAME
    (max_normal, max_normal_attack, max_normal_benign) triple to every
    call site for a given run -- never resolve the cap in prompt_format
    independently of target_format.
    """
    effective = resolve_max_normal(
        window,
        max_normal=max_normal,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )
    return cap_normal_transactions(window, effective)


if __name__ == "__main__":
    # ---- Self-tests: verify filtering correctness AND index-alignment
    # guarantees directly, before this module is ever imported by the
    # real pipeline. ----

    print("Test 1: basic capping, order preservation, labeled txns always kept")
    window = {
        "transactions": [
            {"hash": "0x1", "role": "normal"},
            {"hash": "0x2", "role": "attacker"},
            {"hash": "0x3", "role": "normal"},
            {"hash": "0x4", "role": "normal"},
            {"hash": "0x5", "role": "victim"},
            {"hash": "0x6", "role": "normal"},
            {"hash": "0x7", "role": "normal"},
            {"hash": "0x8", "role": "normal"},
        ]
    }
    result = cap_normal_transactions(window, max_normal=2)
    result_hashes = [tx["hash"] for tx in result]
    print(f"  Original: {[tx['hash'] for tx in window['transactions']]}")
    print(f"  Capped (max_normal=2): {result_hashes}")
    expected = ["0x1", "0x2", "0x3", "0x5"]  # first 2 normals (0x1, 0x3) + both labeled (0x2, 0x5)
    assert result_hashes == expected, f"FAIL: expected {expected}, got {result_hashes}"
    print("  PASS: kept first 2 normals + all labeled, in original relative order.\n")

    print("Test 2: max_normal=None disables capping entirely")
    result_none = cap_normal_transactions(window, max_normal=None)
    assert len(result_none) == len(window["transactions"]), "FAIL: max_normal=None should keep everything"
    print("  PASS: max_normal=None returns all transactions unchanged.\n")

    print("Test 3: window with FEWER normals than the cap is unaffected")
    small_window = {
        "transactions": [
            {"hash": "0xA", "role": "normal"},
            {"hash": "0xB", "role": "attacker"},
        ]
    }
    result_small = cap_normal_transactions(small_window, max_normal=10)
    assert len(result_small) == 2, "FAIL: should be unaffected when under the cap"
    print("  PASS: window under the cap is returned unchanged.\n")

    print("Test 4: role=None (missing field) is treated as 'normal', same as target_format.py's build_tx_roles()")
    window_missing_role = {
        "transactions": [
            {"hash": "0xC"},  # no "role" key at all
            {"hash": "0xD", "role": "attacker"},
            {"hash": "0xE"},
            {"hash": "0xF"},
        ]
    }
    result_missing = cap_normal_transactions(window_missing_role, max_normal=1)
    result_missing_hashes = [tx["hash"] for tx in result_missing]
    expected_missing = ["0xC", "0xD"]  # first missing-role (treated as normal) kept, attacker kept, rest dropped
    assert result_missing_hashes == expected_missing, f"FAIL: expected {expected_missing}, got {result_missing_hashes}"
    print("  PASS: missing 'role' field correctly treated as normal, consistent with the rest of the pipeline.\n")

    print("Test 5: CRITICAL -- determinism across repeated calls on the SAME window")
    # This directly tests the property the whole module exists to guarantee:
    # calling this function twice (once as if from prompt_format.py, once as
    # if from target_format.py) on the identical window must produce the
    # IDENTICAL filtered list, so numbering stays aligned between input and target.
    result_call_1 = cap_normal_transactions(window, max_normal=2)
    result_call_2 = cap_normal_transactions(window, max_normal=2)
    hashes_1 = [tx["hash"] for tx in result_call_1]
    hashes_2 = [tx["hash"] for tx in result_call_2]
    assert hashes_1 == hashes_2, "FAIL: non-deterministic filtering -- CRITICAL, breaks index alignment guarantee"
    print(f"  Call 1: {hashes_1}")
    print(f"  Call 2: {hashes_2}")
    print("  PASS: identical, deterministic results across repeated calls -- index alignment guarantee holds.\n")

    print("Test 6: does not mutate the original window's transaction list")
    original_len = len(window["transactions"])
    _ = cap_normal_transactions(window, max_normal=1)
    assert len(window["transactions"]) == original_len, "FAIL: original window was mutated!"
    print("  PASS: original window['transactions'] list is untouched after calling cap_normal_transactions().\n")

    print("Test 7: label-conditional caps -- attack vs benign resolve differently")
    attack_window = {
        "label": 4,
        "transactions": (
            [{"hash": f"0xn{i}", "role": "normal"} for i in range(10)]
            + [{"hash": "0xA", "role": "attacker"}, {"hash": "0xV", "role": "victim"}]
        ),
    }
    benign_window = {
        "label": "benign",
        "transactions": [{"hash": f"0xb{i}", "role": "normal"} for i in range(10)],
    }
    atk = get_filtered_transactions(attack_window, max_normal_attack=2, max_normal_benign=5)
    ben = get_filtered_transactions(benign_window, max_normal_attack=2, max_normal_benign=5)
    assert len([tx for tx in atk if tx.get("role") in (None, "normal")]) == 2, (
        f"FAIL: attack window should keep 2 normals, got {atk}"
    )
    assert any(tx.get("role") == "attacker" for tx in atk) and any(
        tx.get("role") == "victim" for tx in atk
    )
    assert len(ben) == 5, f"FAIL: benign window should keep 5 normals, got {len(ben)}"
    atk2 = get_filtered_transactions(attack_window, max_normal_attack=2, max_normal_benign=5)
    assert [tx["hash"] for tx in atk] == [tx["hash"] for tx in atk2]
    print("  PASS: attack keeps 2 normals (+ labeled); benign keeps 5; deterministic.\n")

    print("Test 8: legacy global max_normal still works when split args are unset")
    legacy = get_filtered_transactions(attack_window, max_normal=3)
    assert len([tx for tx in legacy if tx.get("role") in (None, "normal")]) == 3
    print("  PASS: legacy max_normal=3 applied to attack window.\n")

    print("All window_filtering.py self-tests passed.")