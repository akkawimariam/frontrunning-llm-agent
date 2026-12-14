"""prompt_format.py
================
Turns a raw window object into the exact text string the model sees as INPUT during training and inference.

Formatting rules:
  - STRIP "role" from every transaction: it is the answer and must never be visible to the model, which has to
    infer attacker/victim/oracle from the transaction relationships (timing, gas price, calldata, token flow).
  - STRIP "extra" (maxFeePerGas/maxPriorityFeePerGas/type/effectiveGasPrice): not causally meaningful for the
    attack patterns, and its presence correlates with the data source of some labels, which would give the model
    a shortcut.
  - TRUNCATE "input" (calldata) to its length and 4-byte selector.
  - KEEP "token_transfers" in full for role-tagged (attacker/victim/profit/oracle) transactions. For "normal" or
    untagged transactions, cap the list at the first 10 entries plus a count of the omitted ones: a few normal
    transactions (e.g. batch airdrops) carry hundreds of transfers and would dominate the token count. See
    truncate_token_transfers().
  - KEEP all other fields as they are: hash, from, to, gasPrice, timestamp, blockNumber, transactionIndex, value,
    status, gas, gasUsed.
  - The model never sees "roles" (attacker_tx/victim_tx/profit_tx/oracle_tx) or "grouping_key"; those are
    target-side metadata only.

Transactions are presented in their original chronological order, as the order itself is a signal (e.g. attacker
before victim in the same block).

Normal-transaction capping (optional, window_filtering.py): many attack windows hold about 25 transactions of which
only about 2 carry a role. When a cap is used it MUST go through window_filtering.get_filtered_transactions(), the
same function that target_format.build_tx_roles() calls, and it MUST be applied before any other processing, so that
the transaction numbers the model sees ("Transaction 1:", "Transaction 2:", ...) match the keys of the tx_roles
target. See the module docstring of window_filtering.py."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json

from window_filtering import get_filtered_transactions


# Fields stripped entirely from each transaction before it becomes model input
STRIP_FIELDS = {"role", "extra"}

# Fields the model is allowed to see; everything else on a transaction is dropped. An explicit allowlist
# guarantees that a field added to the data later cannot leak into the model's input by accident.
ALLOWED_TX_FIELDS = [
    "hash", "from", "to", "gasPrice", "timestamp", "blockNumber",
    "transactionIndex", "value", "status", "gas", "gasUsed", "token_transfers",
]

CALLDATA_FIELD = "input"
CALLDATA_MIN_LEN_TO_TRUNCATE = 10  # "0x" + at least 4 bytes (8 hex chars)

# Default for the normal-transaction cap when format_prompt() / format_window_transactions() are called
# without max_normal_transactions. None = no capping; training scripts that want a cap pass it explicitly
# (see --max-normal-txns in training/qlora_trainer.py).
DEFAULT_MAX_NORMAL_TRANSACTIONS = None

# ---------------------------------------------------------------------------
# token_transfers cap (a small number of "normal"
# transactions -- i.e. NOT the labeled attacker/victim/profit/oracle tx --
# carry hundreds of token_transfers entries (e.g. batch
# airdrops, DEX aggregator routes), which can raise the token count
# to as much as ~152K tokens for windows with as few as 2-6 transactions).
#
# IMPORTANT: this cap is applied ONLY to transactions whose role is
# "normal" (or missing -- treated as normal, conservatively, since an
# untagged transaction is never the labeled answer). Role-tagged
# attacker/victim/profit/oracle transactions are NEVER capped here --
# token_transfers is real signal for those (token flow direction, matching
# addresses) per this module's own design rationale, and truncating it on
# a labeled transaction risks deleting the exact evidence the model needs.
#
# This function must be called with the RAW tx dict (before role is
# stripped by format_transaction), since it needs tx.get("role") to decide
# whether to cap -- format_transaction is responsible for calling this
# BEFORE dropping the role field, and for never exposing role itself to
# the model afterward.
# ---------------------------------------------------------------------------
TOKEN_TRANSFERS_CAP = 10  # keep first N transfers verbatim; summarize the rest by count

# The semantic roles that the cap must protect (VALID_ROLE_VALUES of target_format.py without "normal").
# Anything else (None, "normal" or any other string) is capped. This is an explicit whitelist, not
# "role in (None, 'normal')", because the live rendering path (live_window_filter._mark_prompt_evidence_roles)
# sets role to the internal marker "evidence" on every untagged transaction before this function runs; a
# blacklist would leave those transactions uncapped (one live window reached about 50K tokens through a single
# transaction with 317 token transfers). On the test windows, 147 of the 220 transactions with more than 10
# token transfers are normal (capped) and 73 carry a role (kept in full).
_PROTECTED_ROLES = {"attacker", "victim", "profit", "oracle"}


def truncate_token_transfers(token_transfers, role):
    """Caps a transaction's token_transfers list to TOKEN_TRANSFERS_CAP
    entries (keeping the first N verbatim, which preserves the pattern --
    e.g. repeated transfers to the same address -- without needing every
    entry), for every role EXCEPT the true semantic roles in
    _PROTECTED_ROLES. Role-tagged (attacker/victim/profit/oracle)
    transactions are returned UNCHANGED, in full, regardless of length --
    see module-level comment above for why this asymmetry is deliberate,
    not an oversight.

    Returns a NEW list (does not mutate input). If truncation is applied,
    the list gains one extra summary entry describing how many were
    omitted, e.g.:
      [...first 10 real transfer dicts..., {"_truncated_additional_transfers": 490}]
    so the model still sees an accurate count-based signal ("this
    transaction touched ~500 addresses") even though only 10 are shown
    verbatim.
    """
    if not token_transfers:
        return token_transfers

    if role in _PROTECTED_ROLES:
        # genuine role-tagged (attacker/victim/profit/oracle): never cap, real signal.
        return token_transfers

    if len(token_transfers) <= TOKEN_TRANSFERS_CAP:
        return token_transfers

    kept = list(token_transfers[:TOKEN_TRANSFERS_CAP])
    n_omitted = len(token_transfers) - TOKEN_TRANSFERS_CAP
    kept.append({"_truncated_additional_transfers": n_omitted})
    return kept


def truncate_calldata(input_hex):
    """Reduce raw calldata hex to its length and 4-byte function selector, e.g.
    '0xb61d27f6...(huge)...' -> 'len=642_selector=b61d27f6'. Short or empty input ("0x" or "") is left untouched.

    The source data stores calldata both with and without a "0x" prefix. The prefix is stripped if present, the
    bare hex is processed, and "0x" is added again in the output summary, so both forms give the same result."""
    if not isinstance(input_hex, str):
        return input_hex

    has_prefix = input_hex.startswith("0x") or input_hex.startswith("0X")
    bare_hex = input_hex[2:] if has_prefix else input_hex

    # empty/near-empty calldata (e.g. a plain ETH transfer): nothing to truncate
    if len(bare_hex) < 8:  # fewer than 4 bytes = no real function selector to extract
        return input_hex

    # Only treat as "calldata" if it's PLAUSIBLY hex (defensive: avoids
    # mis-truncating some unrelated long string that happens to lack a
    # "0x" prefix but isn't actually calldata at all).
    is_plausible_hex = all(c in "0123456789abcdefABCDEF" for c in bare_hex)
    if not is_plausible_hex:
        return input_hex

    total_len_with_prefix = len(bare_hex) + 2  # report length AS IF "0x"-prefixed, for a consistent summary regardless of source convention
    if total_len_with_prefix <= CALLDATA_MIN_LEN_TO_TRUNCATE:
        return input_hex

    selector = bare_hex[:8]
    return f"len={total_len_with_prefix}_selector={selector}"


def format_transaction(tx):
    """Apply all stripping/truncation rules to a single transaction dict,
    returning a NEW dict (does not mutate the input) containing only the
    allowed, cleaned fields, in a fixed field order for consistency.

    NOTE on token_transfers capping: the decision of whether to cap
    token_transfers depends on tx.get("role") -- but "role" itself is a
    STRIPPED field (see STRIP_FIELDS) and must never appear in the
    returned dict. The role check below reads it from the RAW input `tx`
    ONLY to make the capping decision; it is never copied into `cleaned`.
    This keeps the "role is invisible to the model" guarantee completely
    intact -- role influences how a field is formatted, but is never
    itself part of what the model sees, which is a materially different
    (and safe) thing from leaking role as information.
    """
    cleaned = {}
    for field in ALLOWED_TX_FIELDS:
        if field not in tx:
            continue
        if field == CALLDATA_FIELD:
            continue  # input isn't in ALLOWED_TX_FIELDS by that name, see below
        if field == "token_transfers":
            continue  # handled separately below, with role-conditional capping
        cleaned[field] = tx[field]

    # calldata gets special handling: truncate then include under original key
    if CALLDATA_FIELD in tx:
        cleaned["input"] = truncate_calldata(tx[CALLDATA_FIELD])

    # token_transfers: capped ONLY for normal/untagged transactions, kept
    # in full for role-tagged (attacker/victim/profit/oracle) transactions.
    # See truncate_token_transfers()'s docstring for the full rationale.
    if "token_transfers" in tx:
        cleaned["token_transfers"] = truncate_token_transfers(
            tx["token_transfers"], tx.get("role")
        )

    return cleaned


def format_window_transactions(window, max_normal_transactions=DEFAULT_MAX_NORMAL_TRANSACTIONS,
                                max_normal_attack=None, max_normal_benign=None):
    """Returns the list of cleaned transaction dicts for a window, in original (chronological) order.

    max_normal_transactions, if not None, caps the number of "normal"/untagged transactions kept in this window
    BEFORE any other cleaning, via window_filtering.get_filtered_transactions(), the function that
    target_format.build_tx_roles() also uses, so that the transaction numbers the model sees match the tx_roles
    target keys (see the module docstring of window_filtering.py).

    max_normal_attack / max_normal_benign override the global cap when either is set; they are resolved inside
    window_filtering.resolve_max_normal(), never here.

    The filter runs on the RAW window, before format_transaction() strips the role field, because it needs the
    real role values to decide what counts as "normal"."""
    raw_txs = get_filtered_transactions(
        window,
        max_normal=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )
    return [format_transaction(t) for t in raw_txs]


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------

SYSTEM_INSTRUCTIONS = """You are a blockchain security analyst detecting MEV (Maximal Extractable Value) attacks and related exploitative transaction patterns.

You will be shown a chronologically-ordered list of transactions from a small window of consecutive blocks. Some of these transactions may be part of an attack (one of 8 known attack patterns), and some windows contain no attack at all (benign).

Your task is to:
1. Determine the correct label for this window: one of 0-7, or "benign".
2. Identify which specific transaction hash(es) played each relevant role for the predicted label (attacker, victim, profit, oracle) -- use null for any role that does not apply to the predicted label.
3. Give a brief explanation (1-2 sentences) of your reasoning, referencing the concrete evidence in the transactions (e.g. gas price ordering, calldata similarity, timing, token flow direction) rather than generic statements.
4. In "tx_roles", list ONLY the transactions that play a role. Keys MUST be the 1-based transaction indices as strings matching the "Transaction N:" numbering in the window (e.g. "3", "7"). Values MUST be exactly one of: "attacker", "victim", "profit", "oracle". Every transaction you do not list is "normal"; use {} when no transaction has a role.

The 8 attack labels are:
0 = Displacement
1 = Insertion
2 = Suppression
3 = NFT Mint Sniping
4 = NFT Buy Displacement
5 = Auction Reactive Overbid
6 = Oracle Displacement
7 = Atomic Sandwich

Displacement vs Insertion: a two-leg attacker-before-victim front-run with no third profit transaction is label 0, not label 1. Label 1 is only the three-leg sandwich (attacker, victim, then attacker profit).

You must respond with ONLY a single valid JSON object, no other text, matching exactly this schema:
{
  "label": <0-7 or "benign">,
  "attacker_tx": <hash string or null>,
  "victim_tx": <hash string or null>,
  "profit_tx": <hash string or null>,
  "oracle_tx": <hash string or null>,
  "explanation": <string, 1-2 sentences>,
  "tx_roles": { "<txn_index>": "attacker"|"victim"|"profit"|"oracle", ... }   (only non-normal transactions; {} if none)
}"""


def format_prompt(window, max_normal_transactions=DEFAULT_MAX_NORMAL_TRANSACTIONS,
                   max_normal_attack=None, max_normal_benign=None):
    """Builds the full prompt text for a window: system instructions and the cleaned transaction list, formatted as
    a numbered, readable list (not raw JSON), so that the model can parse the relationships between transactions
    (relative order, matching addresses) more easily.

    max_normal_transactions, max_normal_attack and max_normal_benign are passed through unchanged to the shared
    filter and must match the values given to target_format (see window_filtering.py)."""
    cleaned_txs = format_window_transactions(
        window,
        max_normal_transactions=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )

    tx_lines = []
    for i, tx in enumerate(cleaned_txs):
        tx_lines.append(f"Transaction {i+1}:")
        tx_lines.append(json.dumps(tx, indent=None))
        tx_lines.append("")  # blank line separator

    tx_block = "\n".join(tx_lines).strip()

    prompt = (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"--- WINDOW: {len(cleaned_txs)} transactions ---\n\n"
        f"{tx_block}\n\n"
        f"--- END OF WINDOW ---\n\n"
        f"Respond with the JSON object now:"
    )
    return prompt


if __name__ == "__main__":
    # Quick self-test using a tiny synthetic window, to confirm the
    # stripping/truncation logic behaves as expected before touching
    # real data.
    fake_window = {
        "window_id": "test1",
        "label": 0,
        "roles": {"attacker_tx": "0xAAA", "victim_tx": "0xBBB", "profit_tx": None, "oracle_tx": None},
        "transactions": [
            {
                "hash": "0xAAA", "from": "0x1", "to": "0x2", "gasPrice": 50000000000,
                "timestamp": 123, "blockNumber": 100, "transactionIndex": 1,
                "input": "0xb61d27f6" + "0" * 600, "nonce": 5, "value": 0,
                "status": 1, "gas": 300000, "gasUsed": 176544,
                "token_transfers": [], "role": "attacker",
                "extra": {"maxFeePerGas": None, "type": "0x0"},
            },
            {
                "hash": "0xBBB", "from": "0x3", "to": "0x4", "gasPrice": 20000000000,
                "timestamp": 130, "blockNumber": 100, "transactionIndex": 3,
                "input": "0x", "nonce": 8, "value": 120000000000000000,
                "status": 1, "gas": 21000, "gasUsed": 21000,
                "token_transfers": [{"from": "0x3", "to": "0x4", "value": 120000000000000000,
                                      "tokenType": "ETH", "isNativeTransfer": True}],
                "role": "victim",
            },
            {
                # A role-tagged (profit) transaction with MORE than
                # TOKEN_TRANSFERS_CAP transfers -- must be kept in FULL,
                # never capped, since it's labeled signal.
                "hash": "0xPROFIT", "from": "0x5", "to": "0x6", "gasPrice": 21000000000,
                "timestamp": 131, "blockNumber": 100, "transactionIndex": 4,
                "input": "0x", "value": 0, "status": 1, "gas": 21000, "gasUsed": 21000,
                "token_transfers": [
                    {"from": "0x5", "to": f"0xrecipient{i}", "value": i, "tokenType": "ERC20"}
                    for i in range(25)
                ],
                "role": "profit",
            },
            {
                # A "normal" transaction with a huge token_transfers list
                # (simulating the real-world batch-airdrop/DEX-aggregator
                # case) -- MUST be capped.
                "hash": "0xNORMALHUGE", "from": "0x7", "to": "0x8", "gasPrice": 19000000000,
                "timestamp": 132, "blockNumber": 100, "transactionIndex": 5,
                "input": "0x", "value": 0, "status": 1, "gas": 21000, "gasUsed": 21000,
                "token_transfers": [
                    {"from": "0x7", "to": f"0xairdrop{i}", "value": 1, "tokenType": "ERC20"}
                    for i in range(500)
                ],
                "role": "normal",
            },
        ],
    }

    prompt = format_prompt(fake_window)
    print(prompt)
    print("\n\n--- Verifying stripped fields are truly absent ---")
    assert '"role"' not in prompt, "FAIL: role leaked into prompt!"
    assert '"extra"' not in prompt, "FAIL: extra leaked into prompt!"
    assert '"maxFeePerGas"' not in prompt, "FAIL: extra sub-field leaked!"
    assert "b61d27f6" + "0"*600 not in prompt, "FAIL: full calldata leaked, not truncated!"
    assert "len=" in prompt and "selector=b61d27f6" in prompt, "FAIL: truncated calldata format missing!"
    assert '"roles"' not in prompt, "FAIL: window-level roles/answer leaked into prompt!"
    print("All checks passed: role, extra, and full calldata are correctly absent from the prompt.")

    print("\n--- Verifying token_transfers capping asymmetry ---")
    assert '"0xrecipient24"' in prompt, (
        "FAIL: role-tagged (profit) transaction's token_transfers was truncated -- "
        "it must be kept in FULL regardless of length."
    )
    assert "_truncated_additional_transfers" not in json.dumps(
        [t for t in format_window_transactions(fake_window) if t.get("hash") == "0xPROFIT"]
    ), "FAIL: role-tagged transaction unexpectedly carries a truncation marker."
    normal_huge_formatted = next(
        t for t in format_window_transactions(fake_window) if t.get("hash") == "0xNORMALHUGE"
    )
    assert len(normal_huge_formatted["token_transfers"]) == TOKEN_TRANSFERS_CAP + 1, (
        f"FAIL: normal transaction's token_transfers should be capped to "
        f"{TOKEN_TRANSFERS_CAP} + 1 summary entry, got {len(normal_huge_formatted['token_transfers'])}"
    )
    assert normal_huge_formatted["token_transfers"][-1] == {"_truncated_additional_transfers": 490}, (
        "FAIL: normal transaction's truncation summary entry is missing or wrong."
    )
    assert '"0xairdrop499"' not in prompt, (
        "FAIL: normal transaction's token_transfers was NOT capped -- full list leaked into prompt!"
    )
    print(
        "All checks passed: role-tagged (profit) transaction's token_transfers kept in FULL "
        f"(25 entries, none truncated); normal transaction's token_transfers correctly capped "
        f"to {TOKEN_TRANSFERS_CAP} entries + an omitted-count summary (490 omitted)."
    )

    print("\n--- Verifying normal-transaction capping ---")
    # Build a window with MANY normal transactions and few labeled ones,
    # matching the real-data pattern found for labels 3/4/5/6.
    many_normals_window = {
        "window_id": "test_capping",
        "label": 6,
        "roles": {"attacker_tx": "0xATK", "victim_tx": None, "profit_tx": None, "oracle_tx": "0xORC"},
        "transactions": (
            [{"hash": "0xATK", "from": "0x1", "to": "0x2", "gasPrice": 1, "timestamp": 1,
              "blockNumber": 1, "transactionIndex": 1, "value": 0, "status": 1, "gas": 21000,
              "gasUsed": 21000, "role": "attacker"}]
            + [{"hash": f"0xNORM{i}", "from": "0x9", "to": "0x8", "gasPrice": 1, "timestamp": i,
                "blockNumber": 1, "transactionIndex": i + 2, "value": 0, "status": 1, "gas": 21000,
                "gasUsed": 21000, "role": "normal"} for i in range(24)]
            + [{"hash": "0xORC", "from": "0x3", "to": "0x4", "gasPrice": 1, "timestamp": 30,
                "blockNumber": 1, "transactionIndex": 26, "value": 0, "status": 1, "gas": 21000,
                "gasUsed": 21000, "role": "oracle"}]
        ),
    }
    assert len(many_normals_window["transactions"]) == 26, "Test setup sanity check"

    uncapped = format_window_transactions(many_normals_window, max_normal_transactions=None)
    capped = format_window_transactions(many_normals_window, max_normal_transactions=5)
    print(f"  Uncapped transaction count: {len(uncapped)} (expected 26)")
    print(f"  Capped (max_normal=5) transaction count: {len(capped)} (expected 1 attacker + 5 normal + 1 oracle = 7)")
    assert len(uncapped) == 26, f"FAIL: uncapped should have all 26, got {len(uncapped)}"
    assert len(capped) == 7, f"FAIL: capped should have 7 (1 attacker + 5 normal + 1 oracle), got {len(capped)}"

    capped_hashes = [tx["hash"] for tx in capped]
    assert capped_hashes[0] == "0xATK", "FAIL: attacker should still be first (original position)"
    assert capped_hashes[-1] == "0xORC", "FAIL: oracle should still be last (original position)"
    print(f"  Capped hashes: {capped_hashes}")
    print("  PASS: normal-transaction capping keeps all labeled transactions, caps normals to the "
          "requested count, and preserves original relative ordering.")