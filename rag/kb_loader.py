"""v18 RAG content: the richer knowledge base from 8- frontrunning_rag/rag_v1/
knowledge_base/, parsed into per-label dicts. This REPLACES v17's thin
HEURISTICS/LABEL_GLOSSARY (raft_prompt.py) for the next retrain -- it is a
separate module so the currently-running v17 tier ablation (tier0/1/2/3,
still mid-flight) keeps using its original content untouched.

Sources (all marked FINAL/validated in the v1 KB):
  label_definitions.md      -- rich per-label definitions + hard gates
  heuristic_definitions.md  -- precise per-label signal definitions
  disambiguation_rules.md   -- explicit tie-break rules for confusable pairs

Why: v17's tier1 per-label F1 showed L0=0.26, L1=0.69 as the two dominant
gaps -- and the correction we worked through matters here: v17's test
windows ALL contain their full role set (gold_guided/manual_fallback fill
in the ~50% the honest builder misses), so this is NOT a containment
problem for the offline number, it's the model failing to apply the right
rule even with the evidence in front of it. Rules 1 and 4 below target
exactly these two failures.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import re
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent / "knowledge_base"


def _split_by_label(md_text: str) -> dict:
    """Split a '## Label N — Name' / '## Benign' structured file into
    {label_str: section_body}."""
    out = {}
    parts = re.split(r"^## (.+)$", md_text, flags=re.MULTILINE)
    for i in range(1, len(parts), 2):
        header, body = parts[i], parts[i + 1]
        m = re.search(r"Label (\d+)", header)
        if m:
            out[m.group(1)] = body.strip()
        elif "benign" in header.lower():
            out["benign"] = body.strip()
    return out


def _load(name):
    return (KB_DIR / name).read_text(encoding="utf-8")


# ---- Category 1 + 2, merged: richer per-label content replacing v17's
# one-paragraph HEURISTICS dict. Same dict shape (keyed by label string) so
# it drops into raft_prompt.build_context()'s existing lookup unchanged. ----
_label_defs = _split_by_label(_load("label_definitions.md"))
_heuristic_defs = _split_by_label(_load("heuristic_definitions.md"))

HEURISTICS_V18 = {}
for lab in set(_label_defs) | set(_heuristic_defs):
    parts = []
    if lab in _label_defs:
        parts.append(_label_defs[lab])
    if lab in _heuristic_defs:
        parts.append("Scored signals:\n" + _heuristic_defs[lab])
    HEURISTICS_V18[lab] = "\n\n".join(parts)

# ---- Category 3 + 4: Monte Carlo weights and MI relationships (2026-09-21).
# Previously authored (validated 21 Jul 2026) but never wired into ANY code
# path, offline or live -- these two dicts fix that. Same load pattern as
# HEURISTICS_V18 above, so training and live retrieval read the identical
# text. Deliberately kept SEPARATE from HEURISTICS_V18 (not merged in) so
# the tier system can gate them independently -- see build_context() in
# raft_prompt.py, which now attaches these at tier 2 (weights) and tier 3
# (MI) rather than the default tier, matching the original design intent
# these files' own headers already stated ("Applies to: Tier 2 and Tier 3").
WEIGHTS_V18 = _split_by_label(_load("heuristic_weights.md"))
MI_V18 = _split_by_label(_load("mi_relationships.md"))

# ---- Category 6: disambiguation rules, keyed by the label-set they resolve.
# Unlike a single-label lookup, these fire when the RETRIEVED NEIGHBOURS'
# labels intersect a confusable set -- e.g. if any neighbour is labelled 0
# or 1, show the L0-vs-L1 profit-leg rule (v17's #1 and #2 measured gaps). ---
DISAMBIGUATION_RULES_V18 = {
    frozenset({"0", "1"}): (
        "Rule (0 vs 1): Insertion (L1) requires a genuine THIRD profit leg "
        "-- non-null profit_tx AND a \"profit\" tag in tx_roles. If there is "
        "no third leg, it is Displacement (L0), never Insertion, even if it "
        "looks like \"half a sandwich.\" Never emit label 1 with profit_tx: null. "
        "PRIMARY CHECK (Torres et al. Heuristic 3, trading_pair_identity): the "
        "candidate profit leg must trade the EXACT SAME token contract "
        "address as the attacker's first leg and the victim's trade -- not "
        "merely a token the attacker happens to hold. If the candidate 3rd "
        "transaction trades a different, unrelated token/pool than what the "
        "attacker and victim actually traded, it FAILS this check and is not "
        "a genuine profit leg, regardless of any other similarity. Apply this "
        "check first, before weaker reasoning about sender/value continuity. "
        "A window with 3+ transactions is NOT automatically Insertion -- a "
        "bystander transaction included only for block context does not count "
        "as a profit leg. Before tagging any tx as profit_tx, also verify "
        "SENDER/VALUE CONTINUITY: the candidate profit_tx's sender (or the "
        "address receiving the token/value it moves) must match the "
        "attacker_tx's sender, or receive a token the attacker_tx paid for/"
        "acquired. If the 3rd transaction's sender has no address or "
        "token-flow relationship to the attacker, it is an unrelated "
        "bystander tx -- ignore it and label the window on just the two "
        "related transactions (usually Displacement, L0)."
    ),
    frozenset({"0", "3", "4"}): (
        "Rule (Family A: 0 vs 3 vs 4): check domain FIRST, before gas/order "
        "signals. Same NFT minter contract on both legs -> Label 3, not 0. "
        "Victim path is a marketplace purchase (Seaport/X2Y2/Wyvern) -> Label "
        "4, not 0. Different, unrelated receiver contracts with no NFT/"
        "marketplace domain -> Label 0. Do not default to Label 0 just "
        "because attacker-before-victim + higher gas is present -- that "
        "shape is shared by all three labels in this family."
    ),
    frozenset({"6", "7"}): (
        "Rule (6 vs 7), follow this decision procedure IN ORDER -- the "
        "tie-break is always which transaction hash(es) carry the evidence, "
        "never which label the story 'sounds like':\n"
        "1. Find the transaction with a real, identifiable price-oracle-"
        "update event/selector, and the transaction with the liquidation "
        "call. If these are the SAME transaction hash (the manipulate-then-"
        "liquidate sequence is verifiably inside ONE transaction, e.g. a "
        "flashloan callback that swaps then immediately liquidates) -> "
        "Label 7 (Atomic Sandwich). In this case oracle_tx MUST be null -- "
        "do not additionally tag some other transaction as oracle_tx just "
        "because it looks liquidation-adjacent; that fabricates a second "
        "role for one attack and is the same error this KB warns against "
        "for Label 2.\n"
        "2. If the oracle-update event and the liquidation call are on TWO "
        "DIFFERENT transaction hashes -> Label 6 (Oracle Displacement): "
        "oracle_tx = the oracle-update hash, attacker_tx = the liquidation "
        "hash. Do not call this Label 7 just because a liquidation happened "
        "-- Label 7 requires the manipulation to happen inside the SAME "
        "transaction as the liquidation, not merely nearby in the block.\n"
        "3. If you cannot point to a real, distinct oracle-update "
        "transaction hash (step 2) AND cannot verify the manipulate+"
        "liquidate sequence happening inside one transaction (step 1), you "
        "do not have sufficient evidence for EITHER label -- do not guess "
        "between them. Fall back to whatever the transactions' actual roles "
        "support; for a high-gas multi-transaction cluster with no genuine "
        "victim, profit, or oracle leg, that is Label 2, not a coin-flip "
        "between 6 and 7 (see the Label 2/6/7 rule above)."
    ),
    frozenset({"2", "benign"}): (
        "Rule (2 vs benign): Suppression (L2) requires a CLUSTER -- at least "
        "TWO attacker transactions, not one. A single suspicious-looking "
        "transaction (even if it failed, even if its gas price is high) is "
        "NEVER enough on its own; do not label L2 on one flagged transaction. "
        "The cluster's transactions must ALSO show HIGH GAS EFFICIENCY -- "
        "gasUsed/gasLimit above ~99% for every transaction in the cluster. "
        "Ordinary failed transactions (a bot's transaction reverting for a "
        "mundane reason) do NOT meet this bar; most real-world failures use "
        "a small fraction of their gas limit, not nearly all of it. If the "
        "attacker_tx candidates fail EITHER the 2-plus-transaction-cluster "
        "test or the near-100%-gas-efficiency test, the window is benign, "
        "not L2, regardless of how many transactions failed or how busy the "
        "window looks. A window where MANY DIFFERENT, UNRELATED senders all "
        "call the SAME popular contract (a DEX router, a token, an NFT "
        "collection) is ordinary high-traffic activity, not suppression -- "
        "do not treat 'many transactions share one target contract' by "
        "itself as attacker evidence; that shape is common in benign "
        "windows too. Verified 2026-09-21: on real labelled Suppression "
        "windows, 88%% pass the cluster+efficiency test and true benign "
        "windows essentially never do (0%%) -- this is a clean, reliable "
        "separator when applied correctly."
    ),
    frozenset({"0", "2"}): (
        "Rule (0 vs 2): these are different mechanisms and require different "
        "evidence -- do not guess between them from 'something looks off' "
        "alone. Displacement (L0) needs a SPECIFIC victim transaction whose "
        "intent was copied, with the attacker's gas price HIGHER than that "
        "victim's (paying more to be mined first) and the attacker mined "
        "before the victim. Suppression (L2) needs NO specific victim at "
        "all -- instead it needs a CLUSTER of 2+ attacker transactions, all "
        "at high gas efficiency (see the 2-vs-benign rule above). If you "
        "cannot point to one specific transaction whose intent was copied "
        "with the attacker paying more gas (L0's evidence), AND you cannot "
        "point to a genuine 2+ high-efficiency cluster (L2's evidence), "
        "prefer benign over guessing between L0 and L2 -- a window is not "
        "automatically an attack just because it fits neither definition "
        "cleanly."
    ),
    frozenset({"0", "benign"}): (
        "Rule (0 vs benign): a two-transaction window with no profit leg is "
        "NOT automatically benign. If it shows attacker-before-victim, a gas "
        "premium, distinct senders, and related destinations, label it 0 "
        "with attacker_tx/victim_tx filled -- do not default to benign just "
        "because there is no third leg."
    ),
    frozenset({"2", "6", "7"}): (
        "Rule (2 vs 6 vs 7): a cluster of high-gas-price transactions is NOT "
        "by itself evidence of Label 6 or Label 7 -- both of those labels "
        "require a SPECIFIC structural element that Label 2 (Displacement by "
        "gas exhaustion / congestion) never has, and it is invalid to invent "
        "that element just because the window looks complex or the gas price "
        "is high. Label 7 (Atomic Sandwich) requires a genuine non-null "
        "profit_tx as part of a real swap-then-liquidation sequence inside "
        "ONE transaction -- if profit_tx would be null, it is NOT Label 7, "
        "no matter how the transaction count or gas pattern looks; do not "
        "narrate a 'three-leg sandwich' when your own profit_tx field is "
        "null, that is a direct contradiction. Label 6 (Oracle Displacement) "
        "requires an ACTUAL, IDENTIFIABLE oracle price-update transaction "
        "distinct from the liquidation transaction -- do not tag some "
        "arbitrary high-gas transaction in the cluster as oracle_tx just to "
        "justify the label; if you cannot point to a real oracle-update "
        "event/selector on a specific transaction, oracle_tx must be null "
        "and Label 6 does not apply. Label 2's own true signature is exactly "
        "this: MULTIPLE attacker transactions (transaction_cluster_2plus), "
        "often against the same contract, high gas efficiency/consumption, "
        "NO genuine victim_tx, NO genuine profit_tx, NO genuine oracle_tx. "
        "When a window has that shape and you cannot concretely justify a "
        "profit leg (for 7) or an oracle-update transaction (for 6) from the "
        "actual transaction data, the correct label is 2, not 6 or 7 -- "
        "decide the label from the evidence you can point to, not from "
        "which label 'sounds like' the closest match for a busy window."
    ),
    frozenset({"6", "benign"}): (
        "Rule (6 vs benign): a liquidation call by itself is NOT evidence of "
        "Oracle Displacement. Liquidations happen constantly and legitimately "
        "whenever a real position becomes undercollateralized through "
        "ordinary price movement -- most liquidation transactions on chain "
        "are routine, not attacks. Label 6 requires an ACTUAL, IDENTIFIABLE "
        "oracle price-update transaction/event, DISTINCT from the "
        "liquidation transaction, landing at or just before it (within a "
        "few blocks), with the attacker's (liquidator's) gasPrice at or "
        "above the oracle update's gasPrice. If you cannot point to a real, "
        "separate oracle-update transaction hash close in time to the "
        "liquidation, oracle_tx must be null and the window is benign, not "
        "6 -- a liquidation transaction alone, however large or "
        "high-gas, is not attacker evidence by itself. Mined 2026-09-22: "
        "real, non-attack liquidations vastly outnumber genuine oracle-"
        "displacement attacks on chain -- do not default to Label 6 just "
        "because a liquidation call is present in the window."
    ),
    frozenset({"3", "4", "benign"}): (
        "Rule (3/4 vs benign): an NFT mint or marketplace purchase, even a "
        "successful high-gas one, is NOT automatically sniping or buy "
        "displacement. Label 3 (Mint Sniping) requires a SPECIFIC FAILED "
        "(reverted) competing mint transaction with ~98% byte-identical "
        "calldata (same selector, same args) to a successful one at higher "
        "gasPrice and earlier tx-index, in the SAME block. Label 4 (NFT Buy "
        "Displacement) requires a SPECIFIC victim purchase of the exact same "
        "listed item (same marketplace contract, same tokenId) that reverted "
        "or landed worse because the attacker bought it first at higher gas. "
        "Ordinary minting activity -- many different people minting "
        "different tokenIds from the same collection, none of them failing "
        "because of a competitor -- is NOT sniping just because gas was high "
        "or multiple mints landed near each other; that shape is common in "
        "benign windows too. If you cannot point to a specific reverted "
        "competitor transaction with near-identical calldata (Label 3) or a "
        "specific displaced victim purchase of the exact same item (Label "
        "4), the window is benign, not 3 or 4."
    ),
    frozenset({"2", "3"}): (
        "Rule (2 vs 3): a successful high-gas transaction followed by a "
        "FAILED transaction at the same contract is NOT automatically "
        "Suppression -- check which specific pattern actually matches before "
        "choosing either label. Label 3 (Mint Sniping) is a single PAIR: one "
        "specific attacker mint that succeeded at higher gasPrice, and one "
        "specific victim mint with ~98% byte-identical calldata (same "
        "selector, same args) that reverted, with the attacker's tx-index "
        "before the victim's in the same block -- exactly TWO competing "
        "transactions, not more. Label 2 (Suppression) is a CLUSTER: 2 or "
        "more attacker transactions (often the same sender, sequential "
        "nonces) flooding the block at high gas efficiency, with no single "
        "specific victim pairing and no requirement that any of them share "
        "near-identical calldata with each other. Mined 2026-09-22 evidence: "
        "real cases of a single clean attacker/victim mint pair are Label 3, "
        "even though a lone 'successful tx then a failed one at the same "
        "gas-competitive contract' can superficially read like Suppression -- "
        "if you can point to exactly one reverted competitor with "
        "near-identical calldata to a successful mint, that is Label 3's "
        "own positive evidence and should NOT be overridden by Suppression's "
        "more general gas-competition framing."
    ),
    frozenset({"5", "benign"}): (
        "Rule (5 vs benign): two or more bids on the same auction contract "
        "is NOT automatically Reactive Overbid -- competing bids are "
        "ordinary, expected auction activity. Label 5 requires the attacker's "
        "bid to be a REACTIVE response to a specific victim bid: it must "
        "land immediately after the victim's bid (same block or the next "
        "one), outbid it by only a small margin (not a large, independently-"
        "motivated bid), and show timing consistent with the attacker having "
        "observed the victim's bid before placing their own (e.g. same-block "
        "tx-index just after, or next-block with no intervening unrelated "
        "activity on that auction). Multiple unrelated participants bidding "
        "on a popular auction over time, or a large early bid unrelated to "
        "any specific prior bid, is benign, not Label 5 -- do not label "
        "reactive overbidding just because two bids exist on the same "
        "contract."
    ),
}


def disambiguation_for(labels_seen: set) -> list:
    """Return every disambiguation rule whose label-set overlaps labels_seen
    (the labels carried by the retrieved neighbours)."""
    out = []
    for keyset, rule in DISAMBIGUATION_RULES_V18.items():
        if keyset & labels_seen:
            out.append(rule)
    return out


if __name__ == "__main__":
    # Quick self-check: every label 0-7 + benign has enriched content, and
    # the disambiguation lookup fires on the pairs we actually measured as
    # weak in v17 (L0, L1).
    for lab in [str(i) for i in range(8)] + ["benign"]:
        assert lab in HEURISTICS_V18, f"missing HEURISTICS_V18[{lab}]"
        print(f"L{lab}: {len(HEURISTICS_V18[lab])} chars")
    hit = disambiguation_for({"0"})
    print(f"\ndisambiguation rules triggered by seeing label 0 alone: {len(hit)}")
    for r in hit:
        print(" -", r[:70], "...")
    print("\nself-check OK")
