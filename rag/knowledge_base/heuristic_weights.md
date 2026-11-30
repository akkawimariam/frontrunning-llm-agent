# Heuristic Weights / Importance Per Label

Category: 3 (heuristic weights)
Applies to: Tier 2 and Tier 3 only (not Tier 1)

STATUS: FINAL — VALIDATED 21 July 2026.

Source: `phase2_full_report.json` -> `final_selected_weights_by_label`,
the robustness-refined vectors used in the final held-out test and
consumed by Phase 3. Verdict: VALIDATED — meets all go/no-go floors
(held-out macro-F1 = 0.9999, micro-F1 = 1.0000, every per-label F1 >=
0.9989, 5-fold CV std = 0.0027, multi-seed std = 0.0014, +/-5%
perturbation pass rate = 100%).

These weights replace the earlier pre-correction, now-stale placeholder
that was calibrated on Labels 3/4's 7-cell schema (including
different_receivers, since reclassified to N/A for those two labels).
This version reflects the corrected 6-applicable/3-N/A schema for Labels
3 and 4.

Scoring formula (applies uniformly across all 8 labels):

    score(entry, label) =
        sum(weight[h] for applicable h where h == True)
        --------------------------------------------------
        sum(weight[h] for applicable h where h is not None)

`None` (structurally inapplicable) is excluded from both numerator and
denominator — never coerced to False. An entry's final label is the
joint argmax across all 8 label scores.

## Label 0 — Displacement
- gas_price_higher: 0.3190
- different_receivers: 0.1576
- attacker_before_victim: 0.1336
- input_containment_primary: 0.1291
- input_similarity_25pct: 0.1200
- different_senders: 0.1033
- victim_transaction_failed: 0.0374

Held-out test F1 = 0.9989 (one insertion misclassification, 454/455
correct). Label 0 was the main beneficiary of Phase 2's joint
optimization search (baseline F1 ~0.725 under uniform/Phase-1-frequency
weights -> 0.976 optimized on validation).

Family A read order for LLM use: (1) if marketplace membership / Seaport-
style buy path → Label 4; (2) if same NFT minter contract → Label 3;
(3) if different_receivers True without NFT domain → Label 0. Do not pick
Label 0 from gas_price_higher + attacker_before_victim alone when NFT
domain cues are present.

## Label 1 — Insertion
- spatial_proximity_6_6: 0.3019
- gas_price_gradient: 0.2061
- three_transaction_sequence: 0.1944
- transaction_ordering: 0.0710
- token_amount_similarity: 0.0640
- trading_pair_identity: 0.0594
- trading_pair_subset: 0.0394
- same_attacker_address: 0.0344
- distinct_transaction_hashes: 0.0295

Held-out test F1 = 1.0000.

## Label 2 — Suppression
- high_gas_efficiency: 0.2416
- transaction_cluster_2plus: 0.2365
- assert_failure: 0.1537
- temporal_persistence: 0.1328
- contract_clustering: 0.1204
- high_gas_consumption: 0.1151

Held-out test F1 = 1.0000.

## Label 3 — NFT Mint Sniping
- attacker_before_victim: 0.3297
- different_senders: 0.2320
- gas_price_higher: 0.1817
- victim_transaction_failed: 0.1370
- both_target_nft_contract: 0.1195
- victim_marketplace_membership: ~0.000002 (empirically near-zero
  weight — expected, since this heuristic activates at 0% for Label 3's
  minting entries)

Held-out test F1 = 1.0000 (post mint-domain allowlist fix; the earlier,
now-superseded Phase 2 run failed this label at F1 ~0.786 due to an
incomplete allowlist that gated out 510/1,515 Label 3 entries).
Structurally N/A for this label (never scored): different_receivers,
input_containment_primary, input_similarity_25pct.

## Label 4 — NFT Buy Displacement
- both_target_nft_contract: 0.2665
- victim_transaction_failed: 0.2622
- victim_marketplace_membership: 0.1946
- attacker_before_victim: 0.1174
- gas_price_higher: 0.1019
- different_senders: 0.0574

Held-out test F1 = 1.0000. Structurally N/A for this label (never
scored): different_receivers, input_containment_primary,
input_similarity_25pct. Note for LLM disambiguation: victim_marketplace_membership
at 0.1946 is the practical 3-vs-4 separator; both_target_nft_contract at
0.2665 is the main NFT-domain gate vs Label 0.

## Label 5 — NFT Auction Reactive Overbid
- attacker_after_victim: 0.4172
- attacker_tx_succeeded: 0.2210
- minimum_increment_match: 0.1391
- different_senders: 0.1188
- same_noun_id: 0.1038

Held-out test F1 = 1.0000. Note attacker_after_victim carries the
largest weight of any Label 5 heuristic — consistent with this being the
one label with inverted (reactive) causal ordering versus every other
label.

## Label 6 — Liquidation Oracle Displacement
- H3_not_self_liquidation: 0.3208
- oracle_before_liquidator: 0.2343
- H1_successful_liquidation: 0.1720
- H2_position_liquidatable_prior: 0.1220
- H5_oracle_asset_matches_liquidation: 0.0850
- H4_gas_above_median: 0.0658

Held-out test F1 = 1.0000.

## Label 7 — Liquidation Atomic Sandwich
- H2_liq_event: 0.3624
- H3_collateral_in_swap: 0.2225
- H7_not_already_liquidatable: 0.1851
- H1_swap_event: 0.1372
- H4_swap_before_liq: 0.0928

Held-out test F1 = 1.0000.

## Family A confusion penalty (context, not a per-label weight)

Family A = {0, 3, 4}. Within-Family-A misclassification carries penalty
weight 1.0; all other misclassification carries penalty weight 0.2.
Family membership affects only this confusion penalty during Phase 2's
joint search objective — it does NOT pool or share weight vectors across
Family A labels. Label 6 is not a Family A member (compares liquidator
vs. oracle update, no victim_details structure).
