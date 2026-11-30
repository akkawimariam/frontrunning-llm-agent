# Co-occurrence / Mutual Information Relationships

Category: 4 (MI / dependency relationships)
Applies to: Tier 2 and Tier 3 (tier_min=2 in the FAISS index build;
included from Tier 2 onward per the finalized saturation-curve mapping)

STATUS: FINAL — regenerated 21 July 2026 against the corrected Phase 1
checker and the validated Phase 2 weights (`final_selected_weights_by_label`).
No freshness drift detected — every Phase 3 recomputed activation rate
matched Phase 1's published frequency within tolerance across all 8
labels. Source: `phase3_mi_report_unified_8label.json`.

Phase 3 answers a different question than Phase 2: Phase 2 finds which
joint weight vectors produce the best robust 8-way classification; Phase
3 measures which heuristics independently discriminate, co-vary, or
diverge from their optimized weight share. A low or zero standalone MI
does NOT invalidate a high Phase 2 weight or a perfect Phase 2 F1 —
domain gates and joint interactions are invisible to one-heuristic MI.

## Important methodological note: domain-gate MI degeneracy

When a label's overlay is domain-gated (mint contracts, marketplace
membership, Nouns auction structure, liquidation-sandwich structure),
scoring non-domain entries as that label returns None for the gated
heuristics. The applicable population then collapses to (nearly) only
that label's own true entries — with no negative class left, normalized
MI is identically 0 even when activation is 100% and Phase 2's F1 is
perfect. This is an honest degeneracy under tri-state exclusion, not a
bug. **Labels 3, 4, 5, and 7 show this pattern** — for these four labels,
"no non-zero standalone MI discriminator exists" is the correct, expected
headline, and Phase 2's real optimized weights (see heuristic_weights.md)
remain the right source for those labels' relative heuristic importance.
Labels 0, 1, 2, and 6 retain non-degenerate, genuinely informative
standalone MI, reported per-label below.

## Known relationship: different_receivers <-> both_target_nft_contract (Labels 3, 4)

Checker-level ground truth (from Phase 1/2 diagnostics, confirmed prior
to Phase 3): for Labels 3 and 4, different_receivers (attacker.to !=
victim.to) was found to be the exact logical negation of
both_target_nft_contract (attacker.to == victim.to) in 100% of applicable
cases (1,005/1,005 for Label 3 pre-fix population, 2,371/2,371 for Label
4). The two cells carry zero independent information from each other for
these two labels. This is why different_receivers is structurally N/A
for Labels 3/4, while remaining a real, independently scored, and now
Phase-3-confirmed high-MI heuristic for Label 0 (see below).

## Label 0 — Displacement

- Primary within-Family-A discriminator: different_receivers, MI = 1.000.
  Perfectly separates Label 0 from Labels 3/4 within the Family A
  comparison population.
- Strong additional within-family signals: input_containment_primary
  (MI = 0.709), input_similarity_25pct (MI = 0.707).
- Full-population MI is also strong for the input-copy heuristics
  (input_containment_primary ~0.903, input_similarity_25pct ~0.903).
- Weight/MI divergence flags: attacker_before_victim, different_senders,
  gas_price_higher — these carry meaningful Phase 2 weight (gas_price_higher
  is now Label 0's LARGEST weight at 0.3190) but are flagged as jointly
  useful rather than standalone-discriminative. Interpretation: receiver
  identity perfectly separates Label 0 from its Family A siblings, while
  gas price and ordering add value in the joint multi-class scorer even
  though they don't discriminate as strongly on their own.

Practical LLM rule: different receivers without NFT domain → prefer Label
0 over 3/4; shared NFT mint/marketplace contract → prefer 3/4 over 0 even
when gas/order also match Label 0.

## Label 1 — Insertion

- Primary discriminator: spatial_proximity_6_6, MI = 0.998.
- Several sequence/order/gas-gradient checks also have MI near 1.0.
- Weight/MI divergence flag: three_transaction_sequence.
- Interpretation: insertion remains highly distinguishable through its
  three-transaction geometry and strict ordering structure — the
  sandwich shape itself is the dominant signal.

## Label 2 — Suppression

- Primary discriminator: high_gas_efficiency, MI = 0.999.
- Other high-MI checks: temporal and cluster structure heuristics.
- Weight/MI divergence flags: assert_failure, high_gas_consumption,
  transaction_cluster_2plus.
- Interpretation: suppression remains strongly separable through gas
  and transaction-cluster behavior — the gas-exhaustion signature is
  both the strongest standalone discriminator and heavily weighted.

## Label 3 — NFT Mint Sniping

- All scored heuristics are applicable on exactly the 1,515 Label 3
  mint-domain entries (post allowlist fix — previously only 1,005 fired
  under the incomplete allowlist).
- Activation: five heuristics at 100%; victim_marketplace_membership at
  0% (expected — mint path, not marketplace).
- N/A cells (different_receivers, input_containment_primary,
  input_similarity_25pct) have applicable_n = 0.
- Full-population and Family A MI are all 0 (domain-gate degeneracy,
  expected — see note above).
- No weight-divergence flags (no non-zero MI baseline exists to diverge
  from).
- Interpretation: Label 3's perfect Phase 2 F1 (1.0000) is a joint-scoring
  result under the mint domain gate, not attributable to any single
  standalone MI discriminator.

## Label 4 — NFT Buy Displacement

- Same domain-gate MI degeneracy as Label 3, on the 2,371 applicable
  marketplace-buy entries.
- Activation: all six scored heuristics at 100% within Label 4.
- N/A cells have applicable_n = 0. Full-population and Family A MI all 0.
- No weight-divergence flags.
- Interpretation: Label 4 is separated from Label 0 in practice by Label
  0's Family A discriminators (different_receivers, input relations) plus
  Label 4's marketplace/contract structure in the JOINT scorer — not by
  standalone Label-4-as-target MI.

## Label 5 — NFT Auction Reactive Overbid

- All five heuristics activate on 100% of the 442 applicable entries and
  are N/A outside the auction domain.
- All have standalone MI = 0 (domain-gate degeneracy, expected).
- No weight-divergence flags.
- Interpretation: auction-domain gating makes Label 5 a structural
  applicability class for MI purposes; Phase 2 still carries a real
  optimized weight vector with held-out F1 = 1.0000.

## Label 6 — Liquidation Oracle Displacement

- Primary discriminator: H2_position_liquidatable_prior, MI = 1.000
  (applicable across the FULL 212,944-entry population — not domain-gate
  degenerate, unlike Labels 3/4/5/7).
- H1_successful_liquidation has low but non-zero standalone MI (~0.013).
- Remaining heuristics saturate on the 5,982 applicable Label 6 entries
  and have MI = 0.
- Weight/MI divergence flags: H3_not_self_liquidation (Label 6's LARGEST
  Phase 2 weight at 0.3208), oracle_before_liquidator (second-largest at
  0.2343).
- Interpretation: prior liquidatability (H2) remains the decisive
  standalone discriminator across the whole dataset. The two most heavily
  weighted heuristics in the joint scorer (self-liquidation exclusion,
  oracle-before-liquidator ordering) function as structural constraints
  rather than standalone discriminators — useful for ruling entries in or
  out jointly, even with low/zero solo MI.

## Label 7 — Liquidation Atomic Sandwich

- All five heuristics activate on 100% of the 1,418 applicable Label 7
  entries.
- All have standalone MI = 0 (domain-gate / saturation degeneracy,
  expected).
- No weight-divergence flags.
- Interpretation: honest MI degeneracy, not a return to the removed
  gate-calibrated architecture. Label 7 still has a real, non-empty
  optimized Phase 2 weight vector and held-out F1 = 1.0000.

## Cross-label structure

- Family A shared heuristic names (labels 0, 3, 4): 9 total —
  attacker_before_victim, both_target_nft_contract, different_receivers,
  different_senders, gas_price_higher, input_containment_primary,
  input_similarity_25pct, victim_marketplace_membership,
  victim_transaction_failed. (For Labels 3/4, different_receivers and the
  two input-copy heuristics remain shared dictionary keys but are
  structurally N/A — see heuristic_definitions.md.)
- Full cross-attack analysis spans all 8 labels: 58 distinct heuristic
  names tracked, 756 cross-label heuristic pairs evaluated.

## Freshness

Every Phase 3 recomputed activation rate matched Phase 1's corrected
frequency within the pre-registered tolerance across all 8 labels — no
freshness drift detected. Label 3 now reflects the full 1,515 mint-domain
population; Labels 6 and 7's published and recomputed rates both remain
100% throughout.
