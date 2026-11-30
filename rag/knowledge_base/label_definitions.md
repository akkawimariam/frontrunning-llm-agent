# Label Definitions

Category: 1 (label definitions)
Applies to: all RAG tiers (Tier 1, 2, 3)

Each section below defines one of the 8 attack labels used by the unified
frontrunning detection framework, plus the `benign` case. These are
conceptual definitions only — no heuristics, no weights. Heuristic
definitions live in `heuristic_definitions.md` (Category 2).

## Label 0 — Displacement

Family: A (labels 0, 3, 4)

The attacker observes a victim's pending transaction in the mempool,
copies or closely mimics its intent, and gets their own transaction mined
BEFORE the victim's, at a higher gas price, so the attacker's transaction
executes the profitable action first and the victim's transaction either
fails or executes with a worse outcome. The attacker and victim are
different addresses sending to the same or related destination contract.
This is the classic "front-running" pattern from Torres et al.

**Role structure (locked schema):** Displacement is a TWO-leg attack —
`attacker_tx` and `victim_tx` are non-null; `profit_tx` and `oracle_tx`
are null. In `tx_roles`, the window contains attacker and victim tags
(plus any capped normals), not an all-normal window.

**Do not confuse with benign:** absence of a third (profit) leg does NOT
make the window benign. If two transactions look like a front-run —
distinct senders, attacker ordered before victim, attacker gas at least
as high as the victim's, related destinations — label it 0 (Displacement)
with attacker/victim roles filled. Only label benign when there is no
attacker/victim relationship at all (see Benign below). Also do not
confuse with Label 1 (Insertion): Insertion requires a third profit leg
from the same attacker after the victim.

**Hard gate vs Labels 3/4 (Family A):** attacker-before-victim + higher
gas is NOT enough for Label 0 when the domain is NFT minting or NFT
marketplace buying. If both legs target the same NFT minter contract,
prefer Label 3. If the victim path is a marketplace purchase (Seaport,
X2Y2, Wyvern, etc.), prefer Label 4. Label 0 is the generic / DEX-style
front-run, often with different receivers or input-copy signals — not the
NFT mint/marketplace domain labels.

**Discriminating criterion vs Label 1 (Insertion):** both labels can show
attacker-before-victim with a gas premium. Per
`unified_heuristic_checker.py`, Insertion requires a genuine three-
transaction sequence (`three_transaction_sequence`: attackTx, victimTx,
profitTx) with ordering attacker → victim → profit. Displacement is
two-leg only — `profit_tx` null, no `"profit"` in `tx_roles`. If the
window has attacker + victim but no third profit leg, choose Label 0,
never Label 1.

## Label 1 — Insertion

Family: B (label 1 only, no overlay needed — this label IS the baseline)

A three-transaction "sandwich": the attacker submits one transaction
BEFORE the victim's transaction and one transaction AFTER it, inserting
the victim's transaction between two of their own. The classic case is a
DEX sandwich attack: attacker buys before the victim's trade moves the
price, lets the victim's trade execute at the worse price, then sells
immediately after to capture the difference. Requires three distinct
transaction hashes: attacker leg 1, victim, attacker leg 2 (profit).

**Role structure (locked schema):** Insertion is a THREE-leg attack —
`attacker_tx`, `victim_tx`, and `profit_tx` are all non-null; `oracle_tx`
is null. In `tx_roles`, the window must include an attacker tag, a victim
tag, and a profit tag (the second attacker leg after the victim).

**Hard gate vs Label 0:** if there is no third profit leg — `profit_tx`
would be null and `tx_roles` would have no `"profit"` — this is NOT
Insertion. A two-leg attacker-before-victim front-run is Label 0
(Displacement), even when it looks like "half a sandwich." Never predict
label 1 with a null `profit_tx`.

**Discriminating criterion vs Label 0 (Displacement):** Insertion is
Displacement plus a closing attacker profit leg. Checker signals:
`three_transaction_sequence`, `transaction_ordering` (attacker → victim
→ profit), typically `same_attacker_address` on the profit leg. Without
that third leg, the correct label is 0 — never emit `label: 1` with
`profit_tx: null`.

## Label 2 — Suppression

Family: C (label 2 only, untouched throughout the 8-label integration —
pre-existing and sound)

The attacker floods the network with multiple high-gas, high-gas-efficiency
transactions clustered around the victim's transaction, effectively
crowding out or delaying the victim's transaction by consuming block space
and gas, rather than by directly copying or reordering around it. Gas
exhaustion based, not calldata-copying based.

## Label 3 — NFT Mint Sniping

Family: A (labels 0, 3, 4)

The attacker observes a pending NFT mint transaction (or the mint
opportunity itself) and submits their own mint transaction targeting the
SAME NFT contract, at a higher gas price, so their mint is mined first —
capturing a scarce/limited-supply mint slot ahead of the victim. Domain:
NFT minting (fixed-supply drops), not marketplace trading.

**Role structure (locked schema):** two-leg attack — non-null
`attacker_tx` and `victim_tx`; `profit_tx` and `oracle_tx` null.

**Hard gate vs Label 0:** same NFT minter contract for attacker and
victim (`both_target_nft_contract`) ⇒ Label 3, not generic Displacement.
If `different_receivers` is True (attacker and victim target different
contracts), this cannot be Label 3. Do not downgrade an NFT mint snipe to
Label 0 just because it is a two-leg front-run with higher gas.

## Label 4 — NFT Buy Displacement

Family: A (labels 0, 3, 4)

The attacker observes a victim's pending NFT marketplace purchase
transaction (buying a specific listed token) and submits their own
purchase transaction for the SAME listing, at a higher gas price, so the
attacker acquires the NFT first and the victim's purchase transaction
fails (the listing is no longer available). Domain: NFT marketplace
trading (Seaport, X2Y2, Wyvern, etc.), not minting.

**Role structure (locked schema):** two-leg attack — non-null
`attacker_tx` and `victim_tx`; `profit_tx` and `oracle_tx` null.

**Hard gate vs Label 0:** marketplace buy path (victim targets Seaport /
X2Y2 / Wyvern / similar; `victim_marketplace_membership`) ⇒ Label 4, not
generic Displacement. Same-listing / same marketplace NFT buy races are
Label 4 even though they share attacker-before-victim + higher gas with
Label 0. Use Label 0 only when the NFT marketplace/mint domain does not
apply.

## Label 5 — NFT Auction Reactive Overbid

Family: D (label 5 only — INVERTED ordering: attacker acts AFTER victim,
not before, a fundamentally different causal structure from every other
label)

The attacker observes a victim's CONFIRMED (already-mined) bid on an
on-chain NFT auction (e.g. Nouns DAO, Lil Nouns) and reacts by submitting
a higher bid that is the exact minimum required increment above the
victim's bid — computing the precise Solidity-integer-truncated minimum
increment requires programmatic monitoring of the victim's exact bid
value. This is reactive backrunning, not displacement: the victim's
transaction already succeeded before the attacker acts.

## Label 6 — Liquidation Oracle Displacement

Family: standalone (not a Family A member — compares a liquidator
transaction against an ORACLE update, not a victim transaction; has no
victim_details comparison structure at all)

The attacker observes an oracle price update that will make a DeFi lending
position liquidatable, and races to submit their own liquidation
transaction immediately after the oracle update lands, ahead of other
would-be liquidators, capturing the liquidation bonus. Domain: DeFi
lending protocols (Aave V1/V2, Compound V2).

## Label 7 — Liquidation Atomic Sandwich

Family: E (label 7 only — single-transaction by construction: attacker
tx == victim tx == profit tx, all one atomic transaction)

The attacker manipulates a DEX price within the SAME transaction that also
triggers and executes a liquidation, and immediately reverses/exits the
position — attack, liquidation, and profit-taking all happen atomically in
one transaction, one block, no separate victim leg exists to observe or
race against.

## Benign

No attack of any of the 8 types is present. Used for negative/benign
training and evaluation windows (see Phase 5 RAG/LLM design schema,
Section 2, for benign-window sourcing).

**Role structure (locked schema):** every role hash field is null
(`attacker_tx`, `victim_tx`, `profit_tx`, `oracle_tx`), and every entry in
`tx_roles` is `"normal"`. There is no labeled attacker or victim
transaction in the window.

**Do not confuse with Label 0 (Displacement):** a short window with only
two non-normal-looking transactions is NOT automatically benign. If those
two transactions form a displacement shape (attacker before victim, gas
premium, related targets, distinct senders), the correct label is 0 with
non-null `attacker_tx` / `victim_tx` — even though `profit_tx` is null.
Reserve benign for windows with no attack-role structure: ordinary
unrelated activity, no front-run / sandwich / liquidation pattern, and
no justification for tagging any transaction as attacker or victim.

**Quick check:** if you would set all role fields to null and mark every
`tx_roles` entry `"normal"` only because there is no profit leg, that is
wrong — check Displacement (and other two-leg attack labels) first.
