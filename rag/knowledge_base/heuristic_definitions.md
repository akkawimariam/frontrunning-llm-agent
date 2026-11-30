# Heuristic Definitions

Category: 2 (heuristic definitions)
Applies to: all RAG tiers (Tier 1, 2, 3)

Plain-language definitions of every scored heuristic, grouped by label.
Tri-state convention: every heuristic returns True, False, or None (None =
structurally inapplicable to this entry/label, never coerced to False).
Family A labels (0, 3, 4) share a common overlay vocabulary; some cells
are None for some Family A labels where structurally inapplicable — see
notes below each label.

## Label 0 — Displacement (7 scored heuristics)

Not for NFT mint or NFT marketplace-buy domains — those are Labels 3 and
4 even when attacker-before-victim and gas_price_higher also fire. Label
0 is the generic / DEX-style front-run. Within Family A, different_receivers
True favors Label 0 over 3/4; both_target_nft_contract True favors 3/4
over 0.

- **different_senders**: attacker.from != victim.from — the two
  transactions come from different addresses.
- **different_receivers**: attacker.to != victim.to. Real, independently
  scored heuristic for Label 0 only (see note in Label 3/4 section below
  for why it is None there).
- **gas_price_higher**: attacker's gas price >= victim's gas price
  (uniform ">=" operator across the whole framework, a deliberate
  deviation from the original ">" used in the original baseline
  detectors).
- **attacker_before_victim**: attacker transaction is ordered before the
  victim transaction (same block, lower index, or an earlier block).
- **victim_transaction_failed**: victim transaction's on-chain status is
  0 (failed/reverted).
- **input_containment_primary**: the victim's transaction input calldata
  is contained within the attacker's input calldata (copy-detection
  signal).
- **input_similarity_25pct**: interleaved 4-byte n-gram similarity between
  attacker and victim calldata exceeds 25%, computed only once
  input_containment_primary already holds (two-stage gate, matching the
  original reference implementation).

## Label 1 — Insertion (9 scored heuristics)

- **spatial_proximity_6_6**: victim transaction is within 6 transactions
  of the attacker's first leg, and the attacker's second (profit) leg is
  within 6 transactions of the victim.
- **trading_pair_subset**: the victim's traded token pair(s) are a subset
  of or intersect with the attacker's traded token pair(s).
- **same_attacker_address**: the attacker's first and second (profit) legs
  share the same from/to address pair.
- **distinct_transaction_hashes**: all three legs (attacker leg 1, victim,
  attacker leg 2) have distinct transaction hashes.
- **token_amount_similarity**: the token amounts in the attacker's two legs
  are highly similar (>=99%).
- **trading_pair_identity**: all three transactions target the exact same
  token pair.
- **transaction_ordering**: attacker leg 1 < victim < attacker leg 2, in
  strict order (cross-block supported).
- **gas_price_gradient**: attacker leg 1's gas price exceeds the victim's,
  and attacker leg 2's gas price is at or below the victim's — the classic
  sandwich gas-price shape.
- **three_transaction_sequence**: presence of exactly the three expected
  legs (attacker, victim, profit).

## Label 2 — Suppression (6 scored heuristics)

- **high_gas_efficiency**: attacker transactions show gas efficiency
  (gasUsed/gasLimit) above 99%.
- **high_gas_consumption**: attacker transactions consume gas above
  21,000 (i.e., more than a plain transfer — real contract interaction).
- **temporal_persistence**: the suppression pattern repeats across
  neighboring blocks (+/-3).
- **transaction_cluster_2plus**: 2 or more attacker transactions are
  present in the cluster.
- **contract_clustering**: multiple attacker transactions target the same
  contract.
- **assert_failure**: at least one attacker transaction failed
  (reverted), consistent with deliberate gas-exhaustion attempts.

## Label 3 — NFT Mint Sniping (6 applicable, 3 structurally N/A)

Retrieval / domain keywords: NFT mint sniping, same minter contract,
fixed-supply drop, not Seaport marketplace buy, not generic DEX
displacement.

Applicable:
- **both_target_nft_contract**: attacker and victim both target the same
  NFT (minter) contract.
- **different_senders**: attacker.from != victim.from.
- **victim_marketplace_membership**: victim transaction targets a known
  marketplace contract. Applicable for Label 3 but empirically 0% (mint
  path, not marketplace) — contributes zero Phase 1 weight, but remains a
  real, non-tautological cell.
- **attacker_before_victim**: attacker's mint transaction is ordered
  before the victim's.
- **victim_transaction_failed**: victim's mint transaction status is 0.
- **gas_price_higher**: attacker's gas price >= victim's.

Structurally N/A for Label 3 (never scored, never coerced to False):
- **different_receivers**: N/A. Confirmed the exact logical negation of
  both_target_nft_contract in 100% of applicable Label 3 cases (1,005/1,005)
  — adds no independent information, an artifact of sharing the Family A
  overlay function with Label 0.
- **input_containment_primary**: N/A. Mint calldata is not "copied" the
  way a marketplace buy order is.
- **input_similarity_25pct**: N/A for the same reason.

## Label 4 — NFT Buy Displacement (6 applicable, 3 structurally N/A)

Retrieval / domain keywords: NFT marketplace buy displacement, Seaport,
X2Y2, Wyvern, listing purchase race, victim_marketplace_membership True,
not mint sniping, not generic Label 0 DEX displacement.

Applicable: same 6 cells as Label 3 above (both_target_nft_contract,
different_senders, victim_marketplace_membership, attacker_before_victim,
victim_transaction_failed, gas_price_higher). victim_marketplace_membership
activates at 100% for Label 4 (real marketplace purchases), unlike Label
3's 0%.

Structurally N/A for Label 4 (same three cells as Label 3, different
underlying reason):
- **different_receivers**: N/A. Same logical-negation finding
  (2,371/2,371 cases).
- **input_containment_primary** / **input_similarity_25pct**: N/A.
  Confirmed via calldata diagnostics that marketplace calldata is
  byte-identical except for the buyer's own embedded address (breaks
  substring containment), and the 4-byte similarity window does not align
  with 32-byte ABI word boundaries. This is a genuine structural mismatch
  between the metric and the calldata format, not evidence that
  displacement-style copying is absent in NFT buys.

## Label 5 — NFT Auction Reactive Overbid (5 scored heuristics)

- **minimum_increment_match**: attacker's bid equals the victim's
  confirmed bid plus the exact Solidity-integer-truncated minimum
  increment — the single strongest signal, since computing this exactly
  requires programmatic monitoring of the victim's precise bid value.
- **same_noun_id**: attacker and victim bid on the same auction/token ID.
- **attacker_after_victim**: attacker's bid is ordered strictly after the
  victim's (inverted causal order vs. every other label).
- **attacker_tx_succeeded**: the attacker's bid transaction succeeded
  (was accepted as the new leading bid).
- **different_senders**: attacker.from != victim.from.

## Label 6 — Liquidation Oracle Displacement (6 scored heuristics)

- **H1_successful_liquidation**: the liquidation transaction succeeded.
- **H2_position_liquidatable_prior**: the position was actually
  liquidatable given prior oracle state (not a false liquidation) — the
  primary standalone discriminator for this label.
- **H3_not_self_liquidation**: the liquidator is not the position owner.
- **H4_gas_above_median**: liquidator's gas price is above the
  contemporaneous median.
- **H5_oracle_asset_matches_liquidation**: the oracle update's asset
  matches the asset being liquidated.
- **oracle_before_liquidator**: the oracle update transaction is ordered
  before the liquidation transaction.

Label 6 has no victim_details comparison structure at all — it compares
the liquidator's transaction against an ORACLE update, which is why it is
not a Family A member despite superficial similarity.

## Label 7 — Liquidation Atomic Sandwich (5 scored heuristics)

- **H1_swap_event**: a DEX swap event is present in the transaction.
- **H2_liq_event**: a liquidation event is present in the same
  transaction.
- **H3_collateral_in_swap**: the collateral asset being liquidated
  appears in the swap.
- **H4_swap_before_liq**: the swap event occurs before the liquidation
  event within the same transaction (establishes the price manipulation
  ordering).
- **H7_not_already_liquidatable**: the position was NOT already
  liquidatable before the swap — i.e., the swap itself is what made the
  position liquidatable, confirming manipulation rather than a
  coincidental liquidation.

All five heuristics activate at 100% on the 1,418 confirmed Label 7
entries by construction (single atomic transaction) — this is an honest,
expected empirical result, not a defect.
