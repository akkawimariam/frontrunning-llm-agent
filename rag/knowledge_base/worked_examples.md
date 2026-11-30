# Worked Examples (v2 — real dataset entries)

Category: 5 (worked examples)
Applies to: Tier 3 only (not Tier 1 or Tier 2)

Regenerated from real, labeled dataset entries using UnifiedHeuristicChecker.analyze() -- every heuristic value below is computed, not hand-written. Placeholder hashes (0xATTACKER_D0 etc.) from the prior version have been replaced.

## Label 0 — Displacement (real dataset examples, checker-computed)

### Example 1

Real transaction roles / addresses:
  - attacker tx: `0xe196fe4e987fea2ee131666bad0b7f27e645ea0c5f33d32102bfad6ecf69fbbc`
  - victim tx: `0x7c18cf768ca6c6de776cca2edfdac34b656870dc4617d77ac50744c0eb0a6ae0`
  - attacker address: `0x36451dc166ee52af314b64f760fd2e38e5906f50`
  - victim address: `0xF27696C8BCa7D54D696189085Ae1283f59342fA6`

Token transfers (what actually moved -- this is the evidence behind the trading-pair/amount/NFT-transfer heuristics below, not the raw calldata):
  Attacker token transfers:
    - ERC20 0xc76fb75950536d98fa62ea968e1d6b45ffea2a55: 0x6711e45a... -> 0xfd294200... (2289193693272191049676617)
    - ERC20 0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2: 0xfd294200... -> 0x7a250d56... (1449831334847309312)

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **different_senders**: True
- **attacker_before_victim**: True
- **gas_price_higher**: True
- **victim_transaction_failed**: True
- **input_containment_primary**: True
- **input_similarity_25pct**: True
- **different_receivers**: True
- **both_target_nft_contract**: None
- **victim_marketplace_membership**: None

### Example 2

Real transaction roles / addresses:
  - attacker tx: `0xb8b97e79d54ff647488cce5a3ff6e9be162106589beb028c148c41556d521ebf`
  - victim tx: `0xa04fe7f6e0cdd12a1e42bac955f8b4adfbc125438be4f03f310eab50d5e6f4cb`
  - attacker address: `0xF2d1cd2aF1f7f0F076864C0EB3aeC70a496e3432`
  - victim address: `0xAD1F6aC02439F7e56E8B064ACDd920ea604256B4`

Token transfers (what actually moved -- this is the evidence behind the trading-pair/amount/NFT-transfer heuristics below, not the raw calldata):
  Attacker token transfers:
    - ERC20 0x95ad61b0a150d79219dcf64e1e6cc01f0b64c4ce: 0x2f62f2b4... -> 0xcf6daab9... (554788226771373351049903218)
    - ERC20 0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2: 0xceccac62... -> 0x2f62f2b4... (4238436733413490033)
    - ERC20 0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2: 0xcf6daab9... -> 0xceccac62... (4296843181412681950)
  Victim token transfers:
    - ETH 0xETH: 0xad1f6ac0... -> 0xe592427a... (28000000000000000)
    - ERC20 0x95ad61b0a150d79219dcf64e1e6cc01f0b64c4ce: 0x2f62f2b4... -> 0xad1f6ac0... (3618172714674723715755362)
    - ERC20 0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2: 0xe592427a... -> 0x2f62f2b4... (28000000000000000)

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **different_senders**: True
- **attacker_before_victim**: True
- **gas_price_higher**: True
- **victim_transaction_failed**: False
- **input_containment_primary**: False
- **input_similarity_25pct**: False
- **different_receivers**: True
- **both_target_nft_contract**: None
- **victim_marketplace_membership**: None

## Label 1 — Insertion (real dataset examples, checker-computed)

### Example 1

Real transaction roles / addresses:
  - attacker leg 1 tx: `0x1ffb7556da6d177c665126d0dce803614c0227306df82aac48c308a2021587e3`
  - victim tx: `0xbe6a04f0c84c8b897af4208da27cb89279efe0f5df24c792eee0ed7a02251ab9`
  - attacker leg 2 / profit tx: `0x5b03cc845f88d048567638e7a2b0a571b5cb227c57a1b5f2a52f3d61442d0253`
  - attacker address: `0x5c2bc88f19674fbf71bcede54f88e6b05ede40d7`
  - victim address: `0x45e25c3d5e5181c07118b3c33f1a01276e713193`

Token transfers (what actually moved -- this is the evidence behind the trading-pair/amount/NFT-transfer heuristics below, not the raw calldata):
  Attacker token transfers:
    - ERC20 0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2: 0x284900d5... -> 0x5e64cd6f... (3450382612651093000)
    - ERC20 0xf29e46887ffae92f1ff87dfe39713875da541373: 0x5e64cd6f... -> 0x284900d5... (156460265990460579987077)
    - ETH 0xETH: 0x5C2Bc88f... -> 0x284900d5... (3450382612651093000)
  Victim token transfers:
    - ERC20 0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2: 0x7a250d56... -> 0x5e64cd6f... (5000000000000000000)
    - ERC20 0xf29e46887ffae92f1ff87dfe39713875da541373: 0x5e64cd6f... -> 0x45e25c3d... (192930736370339251962928)
    - ETH 0xETH: 0x45e25c3D... -> 0x7a250d56... (5000000000000000000)
  Attacker profit-leg token transfers:
    - ? ?: 0x69A89568... -> 0x284900d5... (4100773962385465714)

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **three_transaction_sequence**: True
- **same_attacker_address**: True
- **trading_pair_identity**: True
- **distinct_transaction_hashes**: True
- **transaction_ordering**: True
- **spatial_proximity_6_6**: True
- **gas_price_gradient**: True
- **token_amount_similarity**: True
- **trading_pair_subset**: True

## Label 2 — Suppression (real dataset examples, checker-computed)

### Example 1

Real transaction roles / addresses:
  - victim_details: EMPTY in this entry -- unexpected for this label, flag before using

Supporting evidence (this label's heuristics are NOT primarily verifiable from token_transfers -- see below instead):
  Attacker flood cluster (2 transactions):
    - `0x7041f554799f...` -> `0xf9109191e455981dEEf5bAC0618Dcb0Aa86FAE7D` | status=0 | gasUsed/gas=4000000/4000000 (100.0% efficiency) | block=6361272
    - `0xf96578d77097...` -> `0xf9109191e455981dEEf5bAC0618Dcb0Aa86FAE7D` | status=0 | gasUsed/gas=3800000/3800000 (100.0% efficiency) | block=6361272

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **transaction_cluster_2plus**: True
- **high_gas_consumption**: True
- **high_gas_efficiency**: True
- **assert_failure**: True
- **temporal_persistence**: True
- **contract_clustering**: True

## Label 3 — NFT Mint Sniping (real dataset examples, checker-computed)

Why not Label 0: attacker and victim share the same NFT minter contract
(both_target_nft_contract), mint path not marketplace — Family A Rules
1–2 apply.

### Example 1

Real transaction roles / addresses:
  - attacker mint tx: `0xd913768573d837b22d522274f30a4f46b046eab29245799015c88b67cf5320b9`
  - victim mint tx: `0x8292883acad7cc17f048a4501282bd9ddefc0dec05ee3ac0f259aa59321a0dab`
  - attacker address: `0x07c5ea539a54318780655b7a74fc379f3f37c7a6`
  - victim address: `0xc78ebf0eb5b008605eeabdb6a07584fe23ab75e6`

Token transfers (what actually moved -- this is the evidence behind the trading-pair/amount/NFT-transfer heuristics below, not the raw calldata):
  Attacker token transfers:
    - ERC721 0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270: 0x00000000... -> 0x07c5ea53... (1)

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **different_senders**: True
- **attacker_before_victim**: True
- **gas_price_higher**: True
- **victim_transaction_failed**: True
- **input_containment_primary**: None
- **input_similarity_25pct**: None
- **different_receivers**: None
- **both_target_nft_contract**: True
- **victim_marketplace_membership**: False

### Example 2

Real transaction roles / addresses:
  - attacker mint tx: `0xa1eeaf6ad5cb567de3f44afddc7a0786eec978c4c179d81a06dd4f6dbde7614a`
  - victim mint tx: `0xf0335e248388af054fe8ebae5a02d01840612ec7e69946e224a6d63024b63733`
  - attacker address: `0x6e92b35679a31006b46a72ba8b5275310f4f718b`
  - victim address: `0x121b03cb718bb2c9d51b450529e420213a313d30`

Token transfers (what actually moved -- this is the evidence behind the trading-pair/amount/NFT-transfer heuristics below, not the raw calldata):
  Attacker token transfers:
    - ERC721 0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270: 0x00000000... -> 0x6e92b356... (1)

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **different_senders**: True
- **attacker_before_victim**: True
- **gas_price_higher**: True
- **victim_transaction_failed**: True
- **input_containment_primary**: None
- **input_similarity_25pct**: None
- **different_receivers**: None
- **both_target_nft_contract**: True
- **victim_marketplace_membership**: False

### Example 3

Real transaction roles / addresses:
  - attacker mint tx: `0x2241206715e7dfb5ca650e7af7a8521e16a60e75f84cec5d302adf1ca5fbb21c`
  - victim mint tx: `0xb7ddabc8a33777b5893c0b34d4f88ddf1bbdfd52bbbdc1eeda9a382f0f9ef778`
  - attacker address: `0xfd7290a901247d0abf6f0fd07313e973c813286f`
  - victim address: `0xb97be55ef5deb93e40c471cb9dcc8de142a5d4b4`

Token transfers (what actually moved -- this is the evidence behind the trading-pair/amount/NFT-transfer heuristics below, not the raw calldata):
  Attacker token transfers:
    - ERC721 0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270: 0x00000000... -> 0xfd7290a9... (1)

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **different_senders**: True
- **attacker_before_victim**: True
- **gas_price_higher**: True
- **victim_transaction_failed**: True
- **input_containment_primary**: None
- **input_similarity_25pct**: None
- **different_receivers**: None
- **both_target_nft_contract**: True
- **victim_marketplace_membership**: False

## Label 4 — NFT Buy Displacement (real dataset examples, checker-computed)

Why not Label 0: these are marketplace listing buys (victim_marketplace_membership
True), not generic DEX displacement — Family A Rule 2 applies.

### Example 1

Real transaction roles / addresses:
  - attacker buy tx: `0x20440bc4b238b6556109815b125844300457ed2e758b6f2424df2b4f36812b64`
  - victim buy tx: `0xfa5401a7e6e4d11cc4e9c866d89310806c5e3f9bb63813d2e3322d31968ff6a7`
  - attacker address: `0xec9e512fe7e90134d8ca7295329ccb0a57c91ecb`
  - victim address: `0x3bc728c43048bab0394458fc40c65be1102a1688`

Token transfers (what actually moved -- this is the evidence behind the trading-pair/amount/NFT-transfer heuristics below, not the raw calldata):
  Attacker token transfers:
    - ERC721 0x60e4d786628fea6478f785a6d7e704777c86a7c6: 0x05a91c97... -> 0xec9e512f... (1)

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **different_senders**: True
- **attacker_before_victim**: True
- **gas_price_higher**: True
- **victim_transaction_failed**: True
- **input_containment_primary**: None
- **input_similarity_25pct**: None
- **different_receivers**: None
- **both_target_nft_contract**: True
- **victim_marketplace_membership**: True

### Example 2

Real transaction roles / addresses:
  - attacker buy tx: `0x58faec443229133a4d1dcb179960532dc5a310c0325db07d2e2b2af2f0a9207d`
  - victim buy tx: `0xc64e84afb74bc6d6db18fdabbe5d2ef081e1d0faaa7e46b7ffb1de771871a79b`
  - attacker address: `0x80ab5b8b77819350b6ce72e99e1bc592559161e2`
  - victim address: `0xe99455894242fe88d4a1db765c170dd4e101f07d`

Token transfers (what actually moved -- this is the evidence behind the trading-pair/amount/NFT-transfer heuristics below, not the raw calldata):
  Attacker token transfers:
    - ERC721 0xed5af388653567af2f388e6224dc7c4b3241c544: 0x1d4335f5... -> 0x80ab5b8b... (1)

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **different_senders**: True
- **attacker_before_victim**: True
- **gas_price_higher**: True
- **victim_transaction_failed**: True
- **input_containment_primary**: None
- **input_similarity_25pct**: None
- **different_receivers**: None
- **both_target_nft_contract**: True
- **victim_marketplace_membership**: True

### Example 3

Real transaction roles / addresses:
  - attacker buy tx: `0x81908a2d994aea2d917920349ce2d0356074d493d2f4e56ad3204f13a52f46c1`
  - victim buy tx: `0x73579679734704dc57d38f06523068f94dc3afce37e218a07c3033a203713e8d`
  - attacker address: `0xbc0c8485cf37fe7254b6f3f7cd08b24e75261897`
  - victim address: `0x72dc2c329827070d5c3d80f9f9e9add3c92efa89`

Token transfers (what actually moved -- this is the evidence behind the trading-pair/amount/NFT-transfer heuristics below, not the raw calldata):
  Attacker token transfers:
    - ERC721 0xed5af388653567af2f388e6224dc7c4b3241c544: 0x2ef1b256... -> 0xbc0c8485... (1)

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **different_senders**: True
- **attacker_before_victim**: True
- **gas_price_higher**: True
- **victim_transaction_failed**: True
- **input_containment_primary**: None
- **input_similarity_25pct**: None
- **different_receivers**: None
- **both_target_nft_contract**: True
- **victim_marketplace_membership**: True

## Label 5 — NFT Auction Reactive Overbid (real dataset examples, checker-computed)

### Example 1

Real transaction roles / addresses:
  - attacker bid tx: `0xadbaf90626d7c94af1850ebed028f57fad4282861d919aff66ce22eb92a59483`
  - victim bid tx: `0x66d0999679d7021d42feae685da579ee6ac619d8fafc0563c7b1fae1255ecc4b`
  - attacker address: `0x5ca12f79e4d33b0bd153b40df59f6db9ee03482e`
  - victim address: `0x21a5cdd09b314df37295d461f7f8e329f2f2ce0f`

Supporting evidence (this label's heuristics are NOT primarily verifiable from token_transfers -- see below instead):
  Victim's confirmed bid: 200000000000000000 wei
  Attacker's bid: 210000000000000000 wei
  Difference (attacker - victim): 10000000000000000 wei -- compare against this label's minimum-increment formula in heuristic_definitions.md

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **different_senders**: True
- **attacker_after_victim**: True
- **same_noun_id**: True
- **attacker_tx_succeeded**: True
- **minimum_increment_match**: True

## Label 6 — Liquidation Oracle Displacement (real dataset examples, checker-computed)

### Example 1

Real transaction roles / addresses:
  - liquidator tx: `0xe40c59be3b397139423e211e6653bb9391116949b4ce49997151b25a91ecb2e1`
  - attacker address: `0xcdcbebca09f94291023e3e65be7447c6c02edb73`
  - oracle update tx: `0x07fcf0a383eb0f51cd3c23934dc02cc74b896de8af5cbaae87a6f3c5e2443768`
  - oracle update sender: `0xcc29be4ca92d4ecc43c8451fba94c200b83991f6`

Supporting evidence (this label's heuristics are NOT primarily verifiable from token_transfers -- see below instead):
  Informational context (not scored, explains H2 above -- h2_classification is upstream Qin-style mining/alignment-pipeline metadata describing how the liquidation opportunity arose; it is NOT this framework's own Label 6 naming, which is 'Oracle Displacement/Frontrunning' regardless of this field's value): h2_classification='BACK_RUNNING', h2_subtype='BLOCK_STATE'

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **H1_successful_liquidation**: True
- **H2_position_liquidatable_prior**: True
- **H3_not_self_liquidation**: True
- **H4_gas_above_median**: True
- **H5_oracle_asset_matches_liquidation**: True
- **oracle_before_liquidator**: True

## Label 7 — Liquidation Atomic Sandwich (real dataset examples, checker-computed)

### Example 1

Real transaction roles / addresses:
  - atomic tx (attacker == victim == profit, single tx): `0xc64469256bfa448e66af3fa4c100f478a61931e7c1102e6a441a8df5276c76fe`
  - attacker address: `0x5d49d5fad6427805e2c9a20db8981079079c1ab5`

Supporting evidence (this label's heuristics are NOT primarily verifiable from token_transfers -- see below instead):
  Informational context (not scored): hf_classification='BACK_RUNNING'

Checker-computed heuristic values (overlay_heuristics, unmodified):
- **H1_swap_event**: True
- **H2_liq_event**: True
- **H3_collateral_in_swap**: True
- **H4_swap_before_liq**: True
- **H7_not_already_liquidatable**: True

## Benign

Not generated by this script -- benign-window sourcing is a separately parked action item (see worked_examples.md's existing note and rag_discussion_summary.md). Keep the existing hand-written benign section from the current worked_examples.md rather than leaving this blank.
