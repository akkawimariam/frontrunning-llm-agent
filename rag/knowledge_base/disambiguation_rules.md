# Disambiguation / Conflict Resolution Rules

Category: 6 (disambiguation rules)
Applies to: mixed by rule, see each rule below (updated 2026-09-22 for the
family-routed default tier). Rules 5-10 (Label 2 vs benign, Label 2 vs
Label 0, Label 6 vs benign, Labels 3/4 vs benign, Label 5 vs benign) apply
at the DEFAULT tier -- attached automatically, every window, whenever the
routed candidate labels overlap that rule's label set -- because these are
the most common live confusions (a structurally attack-shaped window that
is actually benign) and need to be caught on every pass, not only after an
escalation. Rules 1-4 and the Family A section remain Tier-3-only
(escalation), consistent with the original design: they cover rarer
three-way ambiguities that are worth the extra tier only once a window
has already been flagged as uncertain.

This category exists to answer a question the other five categories don't:
when a window's heuristics score high on more than one label at once, which
label should win? Categories 1-5 each describe one label in isolation; this
category is the only one that compares labels against each other directly.

## Scope and an honest limitation

The original pipeline design (see `detailed_pipeline_report.txt`, Phase 5
conflict resolution) called for negative-MI-correlation-based tiebreaking
across labels. That approach was validated on an earlier 3-label
(displacement/insertion/suppression) run using a different heuristic set.
It does not carry over to the current, validated 8-label framework: the
regenerated `phase3_mi_report_unified_8label.json` shows near-universal
zero cross-label MI/phi for the pairs that would matter most (e.g.
Family A cross-comparisons), because tri-state None-exclusion collapses
the applicable population to (almost) only each label's own true entries,
leaving no negative class to correlate against. This is the same honest
domain-gate degeneracy documented in `mi_relationships.md` for Labels 3,
4, 5, and 7 — it is not a gap in this file, it is a real property of the
current data.

**Practical consequence: there is currently no genuine cross-label MI-based
tiebreaker for this framework.** The rules below are therefore built from
the two things that DO reliably distinguish labels in the current,
validated pipeline: (1) ground-truth-confirmed logical relationships
between specific heuristic cells, and (2) each label's own Phase 2
optimized weight structure (`heuristic_weights.md`). Where no such rule
exists for a given pair of labels, that is stated plainly rather than
filled in with an invented correlation.

## A second naming note: gas_price_higher means the same computation everywhere, but not the same thing the original per-label detectors computed

Every label that scores `gas_price_higher` (0, 3, 4) calls the exact same
shared function (`check_gas_price_higher`), which uses a uniform `>=`
comparison across the whole framework — a deliberate, documented deviation
from the original literature. This matters because the ORIGINAL per-label
detectors did not all agree with each other or with this framework: Labels
0 and 1's original baseline detectors used a strict `>` comparison, and
Label 4's original real-world detector used `>=` plus an additional
effective-gas adjustment (accounting for direct miner/coinbase bribes) that
this framework's unified checker does not implement. In other words: within
this framework, `gas_price_higher` is safely comparable across Labels 0, 3,
and 4 (same function, same semantics, no hidden per-label variation) — but
it is NOT directly comparable to gas-price findings reported in the
original source papers those labels were built from, since the comparison
operator and bribe-adjustment logic have both been intentionally
simplified/unified here. If a downstream question ever asks "does this
framework's gas_price_higher match the original detector's threshold,"
the answer is no by design, not by omission.

## A naming/documentation note: Label 0's two always-None shared keys

Verified directly against `unified_heuristic_checker.py`'s `_overlay_family_a`
function (the code shared by Labels 0, 3, and 4): every entry processed by
this function returns the SAME nine dictionary keys regardless of label —
including `both_target_nft_contract` and `victim_marketplace_membership`,
which `heuristic_definitions.md` documents only for Labels 3 and 4 and never
mentions for Label 0 at all (Label 0's own definition lists 7 scored
heuristics, not 9). This is not a scoring bug: for Label 0 specifically,
both cells are unconditionally forced to `None` by the function's own logic
(`if label not in (3, 4): ... = None`), so they carry zero weight, zero
information, and are correctly excluded from Phase 2/3 for Label 0. But if
you inspect a Label 0 entry's raw `overlay_heuristics` dict directly — as
the worked-examples generation script now does — you will see these two
keys present with value `None`, which can look like an inconsistency with
`heuristic_definitions.md`'s stated 7-heuristic count if you don't already
know this. It isn't: it is an implementation artifact of Labels 0/3/4
sharing one function, exactly analogous to why `different_receivers` and
the two input-copy heuristics appear as real dictionary keys (set to `None`)
for Labels 3/4 rather than being absent from the dict entirely. Treat any
`None`-valued `both_target_nft_contract` / `victim_marketplace_membership`
seen on a Label 0 example as expected and uninformative, not as evidence of
a scoring error.

## Family A disambiguation (Labels 0, 3, 4)

Family A is the one cluster in this framework where three labels
(Displacement, NFT Mint Sniping, NFT Buy Displacement) share the same
overlay vocabulary and can plausibly co-score on the same window. Two
real, ground-truth-confirmed rules resolve most of this ambiguity:

**Rule 1 — different_receivers separates Label 0 from Labels 3/4.**
See `mi_relationships.md`, "Known relationship: different_receivers <->
both_target_nft_contract (Labels 3, 4)" for the underlying evidence (the
confirmed 100% logical-negation finding across 1,005 Label 3 and 2,371
Label 4 applicable cases) — that file is the source of record for the
statistical finding itself; this rule only states what to DO with it.
The procedure: if `different_receivers` is True (attacker and victim
target different contracts), the entry cannot be Label 3 or 4, since both
require `both_target_nft_contract` True. Treat this as a hard gate to
check FIRST when a window scores ambiguously between Label 0 and Labels
3/4 — not one weighted signal among several, and not something to
re-derive from `both_target_nft_contract` independently, since the two
cells are the same underlying fact restated with inverted polarity.

**Rule 2 — victim_marketplace_membership separates Label 3 from Label 4.**
Once both_target_nft_contract has ruled in favor of 3 or 4 over 0, the
`victim_marketplace_membership` heuristic is the confirmed empirical
distinguisher between the two: it activates at 0% for Label 3 (mint path,
not a marketplace purchase) and 100% for Label 4 (real marketplace
purchase, e.g. Seaport/X2Y2/Wyvern). This shows up directly in the Phase 2
weights: it carries ~0.000002 weight for Label 3 (contributes nothing,
correctly) and 0.1946 weight for Label 4 (fourth-largest weight for that
label). A window with `victim_marketplace_membership = True` should never
be scored as Label 3; a window with it False (or N/A) is inconsistent with
Label 4's own empirical profile.

**Critical for LLM RAG:** attacker-before-victim + higher gas is shared
by Labels 0, 3, and 4. Those two signals alone must NOT force Label 0 when
NFT mint or marketplace domain evidence is present — apply Rules 1–2
first.

**Residual ambiguity, not resolved by a rule:** once `different_receivers`
has ruled out Label 0 and `victim_marketplace_membership` has picked
between 3 and 4, the remaining shared heuristics
(`attacker_before_victim`, `gas_price_higher`, `different_senders`,
`victim_transaction_failed`) are structurally near-identical across all
three Family A labels (each has 100% or near-100% activation within its
own label per Phase 1 frequencies) and carry little independent
discriminative value on their own — their real work happens jointly, in
Phase 2's optimized weight vector, not as standalone tiebreakers. This is
consistent with Phase 2's own Family A confusion penalty (within-Family-A
misclassification weighted 1.0 vs. 0.2 elsewhere) treating this exact
three-way boundary as the framework's hardest joint-classification
problem, not something solvable heuristic-by-heuristic.

## Labels 6 vs 7 (liquidation family) — prefer atomic sandwich when both fit

Labels 6 (Liquidation Oracle Displacement) and 7 (Liquidation Atomic
Sandwich) are the only non–Family-A pair that produced real cross-label
confusion in the curated unified gold set: 339 attacker tx hashes
appeared under both labels before a dataset dedup (27 July 2026). They
do not share overlay vocabulary the way Family A does, but the same
liquidation transaction can satisfy both detectors' surface criteria.
Resolve that ambiguity with structure, not with a weighted vote:

**Rule 3 — single multi-step transaction → Label 7; otherwise Label 6.**
- **Label 7** is the atomic sandwich: flashloan → price manipulate →
  liquidate (and repay) happen inside **one** transaction. The attack
  pattern is multi-step but not multi-tx. Prefer Label 7 whenever that
  single-tx multi-step shape is present.
- **Label 6** is oracle displacement: a liquidation that races or follows
  an oracle update (NETWORK_STATE / BLOCK_STATE). It does **not** require
  the atomic multi-step sandwich shape, and typically involves a distinct
  oracle relationship (`oracle_details`) rather than packing swap+liq into
  one attacker tx.
- **If both seem plausible for the same attacker hash, choose Label 7**
  (more specific). The unified training set applies the same policy:
  overlapping Label-6 copies were removed; Label-7 entries were kept
  (`0- Datasets/dedup_label6_vs_label7_attacker_hashes.py`). After that
  dedup, no attacker hash remains under both labels.

Do not treat a high Label-6 score alone as evidence against Label 7 when
the window is clearly one atomic tx with internal swap+liquidation steps.

## Labels 0 vs 1 (Displacement vs Insertion) — decide by profit leg

Heuristics for Labels 0 and 1 do not share overlay vocabulary the way
Family A does, but the *structural* shapes are adjacent: Insertion is a
Displacement front-run plus a third attacker profit leg after the victim.
That adjacency is a real LLM failure mode even when heuristic MI does not
flag a confusable pair.

**Rule 4 — profit leg present → Label 1; absent → Label 0 (when
attacker/victim front-run shape is present).**
- **Label 1 (Insertion)** only if there is a distinct third profit
  transaction (non-null `profit_tx`, and a `"profit"` tag in `tx_roles`),
  typically the same attacker after the victim.
- **Label 0 (Displacement)** if the window is a two-leg attacker-before-
  victim front-run with **no** profit leg (`profit_tx` null, no `"profit"`
  in `tx_roles`). Do not call that pattern Insertion.
- **Never** emit `label: 1` together with `profit_tx: null`. That output
  is schema-inconsistent; correct it to Label 0 when attacker/victim are
  present, or to another label only if the front-run shape itself is wrong.

## Label 2 vs benign — the most common live confusion, added 2026-09-21

**Correction to this file's earlier claim:** an earlier version of this
section said Label 2 "does not share overlay vocabulary with any other
label" and needs no disambiguation rule. That was wrong in practice — on
live traffic, Label 2 is the single most over-applied attack label, almost
always confused with ordinary benign activity, not with another attack.
This section replaces that claim.

**Rule 5 — Suppression requires a CLUSTER, not one suspicious transaction.**
`transaction_cluster_2plus` (2+ attacker transactions) is a hard
requirement, not a soft signal — a window with only ONE flagged
transaction cannot be Label 2, no matter how suspicious that one
transaction looks (high gas price, a revert, an odd selector). The
cluster's transactions must ALSO clear `high_gas_efficiency`
(gasUsed/gasLimit above ~99% for every transaction in the cluster, see
`heuristic_weights.md` for the exact weight) — an ordinary failed
transaction that used only a small fraction of its gas limit does not
meet this bar. Verified 2026-09-21 on labelled data: real Suppression
windows pass the cluster-AND-efficiency test 88% of the time; true benign
windows pass it ~0% of the time — a clean separator, but only when both
parts of the test are actually applied together, not just "was something
weird."

**Rule 6 — many unrelated senders hitting one popular contract is
ordinary traffic, not evidence.** A window where many different
transactions share the same target contract (a DEX router, a popular
token, an NFT collection) is common in benign windows too — high-traffic
contracts naturally produce this shape. Do not treat "many transactions,
one shared target" by itself as suppression evidence; check the cluster
and efficiency conditions in Rule 5 before concluding anything.

## Label 2 vs Label 0 — different mechanisms, different evidence

**Rule 7.** Displacement (Label 0) and Suppression (Label 2) require
different, non-interchangeable evidence — do not move between them just
because "some other explanation" is needed. Label 0 needs one specific
victim transaction whose intent was copied, with the attacker paying a
higher gas price and being mined first. Label 2 needs no specific victim
at all, but does need the 2+-transaction, high-efficiency cluster from
Rule 5. If a window has neither a clear copied-intent victim pair (Label
0's evidence) nor a genuine high-efficiency cluster (Label 2's evidence),
prefer benign over guessing between the two — a window failing both
definitions is not automatically an attack.

## Label 6 vs benign — added 2026-09-22, real liquidations vastly outnumber real attacks

**Correction to this file's earlier gap:** this file had no benign rule
for Label 6 at all. On real chain data a liquidation call by itself is
common and mostly legitimate — mined 2026-09-22 from the raw liquidation
event pool (2- Mining liquidation cases): only 5,982 of 55,244 real
liquidation transactions (10.8%) were ever flagged as an oracle-
displacement attack. A model that treats "liquidation call present" as
attacker evidence will be wrong roughly 9 times out of 10.

**Rule 8 — a liquidation call needs a DISTINCT, nearby oracle-update
transaction to be Label 6.** Oracle Displacement requires an actual,
identifiable price-oracle-update transaction/event separate from the
liquidation transaction, landing at or just before it (within a few
blocks), with the liquidator's gasPrice at or above the oracle update's.
If you cannot point to a real, separate oracle-update transaction hash
close in time to the liquidation, `oracle_tx` must be null and the window
is benign, not 6 — regardless of how large, urgent, or high-gas the
liquidation itself looks.

## Labels 3/4 vs benign — added 2026-09-22, ordinary mints/buys are not attacks

**Correction to this file's earlier gap:** Family A's Rules 1–2 above
resolve Label 0 vs 3 vs 4 once an attack is already suspected, but this
file never stated the benign gate for 3/4 themselves — an ordinary mint
or marketplace purchase, even a successful high-gas one, is not
automatically sniping or displacement.

**Rule 9 — Label 3 needs a specific FAILED near-identical competitor;
Label 4 needs a specific displaced victim purchase.** Label 3 (Mint
Sniping) requires a specific reverted competing mint transaction with
~98% byte-identical calldata (same selector, same args) to a successful
one at higher gasPrice and earlier tx-index, in the same block. Label 4
(NFT Buy Displacement) requires a specific victim purchase of the exact
same listed item (same marketplace contract, same tokenId) that reverted
or landed worse because the attacker bought it first at higher gas.
Ordinary minting activity — many different people minting different
tokenIds from the same collection, none of them failing because of a
competitor — is not sniping just because gas was high or several mints
landed close together; that shape is common in benign windows too. If
neither a specific reverted near-identical competitor (3) nor a specific
displaced victim purchase (4) can be pointed to, the window is benign.

## Label 5 vs benign — added 2026-09-22, correcting this file's earlier claim

**Correction to this file's earlier claim:** the paragraph below used to
say Label 5 needs no disambiguation rule since it shares no overlay
vocabulary with any other label. That reasoning covered cross-*attack*
confusion, but missed the far more common live confusion: Label 5 vs
benign. Competing bids on a popular auction are ordinary activity, not
evidence.

**Rule 10 — Reactive Overbid requires REACTIVE timing, not just two bids
on the same auction.** Label 5 requires the attacker's bid to land
immediately after a specific victim bid (same block or the very next
one), outbid it by only a small margin, and show timing consistent with
having observed that victim bid first (e.g. same-block tx-index just
after, or next-block with no intervening unrelated activity on that
auction). Multiple unrelated participants bidding on a popular auction
over time, or a large early bid unrelated to any specific prior bid, is
benign — do not label reactive overbidding just because two bids exist on
the same auction contract.

## Other labels: limited confusable pairs

Label 1 vs Label 0 is handled above (Rule 4). Labels 6 and 7 are handled
above (Rule 3). Label 2 is handled above (Rules 5–7). Labels 6, 3/4, and 5
each now have their own benign gate above (Rules 8–10) — added 2026-09-22
alongside the mined liquidation/mint/auction hard-negative benign data,
mirroring Label 2's Rules 5–7.

## When this category should be retrieved

This is Tier-3-only content, meaningful only once at least two candidate
labels are plausible for the same window — i.e., primarily useful in
Pass 2 (targeted) retrieval after a broad Pass 1 has proposed more than
one candidate label, especially when both candidates fall in {0, 3, 4},
{0, 1}, or {6, 7}. It adds little value as a Pass 1 (broad,
no-candidate-yet) retrieval target, since it presupposes a specific
pairwise ambiguity rather than describing any single label's shape.