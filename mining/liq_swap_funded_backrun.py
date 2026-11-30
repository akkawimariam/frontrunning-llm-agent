"""
phase3_detector2a_atomic_sandwich.py
═══════════════════════════════════════════════════════════════════════════════
Detector 2A — ATOMIC_LIQUIDATION_SANDWICH  (Insertion / Label 1)

Detects single-transaction forced liquidations: the attacker flash-borrows the
collateral asset, dumps it on a DEX to depress its price, liquidates the now-
eligible borrower, buys back the collateral, repays the flash loan, and keeps
the profit — all atomically in one transaction. If any step fails, the entire
transaction reverts (zero capital at risk).

Because everything happens in a single transaction, there is no competing
"victim liquidator" the way there is in Pattern 1. The victim is the borrower
whose position was forcibly closed by the price manipulation.

Literature basis
────────────────
  [Werner]  Werner et al., "SoK: Decentralized Finance (DeFi)," AFT 2022
            §5.3 "Single transaction sandwich attacks" — the Harvest protocol
            exploit is identified as the canonical on-chain example, classified
            as a technical exploit via transaction ordering.
            §6.4 — conceptual framing of forced liquidation via price
            manipulation ("an attacker could profit by purchasing liquidated
            collateral at a discount").
  [Torres]  Torres et al., "Frontrunner Jones," USENIX Security 2021
            §3.2 — provides the INSERTION taxonomy label only. Torres' H1–H6
            insertion heuristics were designed for 3-transaction DEX sandwiches
            and do NOT apply directly here (see Pattern 2B for that framework).
            This pattern's detection heuristics are new, operationalized from
            Werner's conceptual description — NOT derived from Torres H1–H6.

IMPORTANT — scope note carried over from Detector 1:
  Unlike Pattern 1 (displacement), this pattern does NOT suffer from the
  proxy-routed-revert blind spot. The liquidation event log is emitted by a
  SUCCESSFUL transaction (the atomic sandwich either fully succeeds or fully
  reverts — there is no partial/failed state to detect), so the borrower is
  always recoverable from the LiquidationCall/LiquidateBorrow log in the same
  receipt. This detector should not hit the same data-availability ceiling
  Detector 1 hit.

Design decisions
────────────────
  H1/H2/H3 are new heuristics (not from Torres), explicitly operationalizing
  Werner's conceptual description into checkable on-chain signals:
    H1: a DEX swap event exists in the same transaction receipt
    H2: a liquidation event exists in the same transaction receipt
    H3: the manipulated asset (collateral OR debt, Aave debt-side only) appears
    in an ERC-20 Transfer that is structurally a leg of a PRE-liquidation swap
    (Transfer from/to the swap pool contract address), not merely nearby in log order.

  Token wrapper resolution (reviewer critique fix): the liquidation log emits
  the UNDERLYING asset address (e.g. WETH), but the DEX swap may move the
  wrapped version (aWETH/cETH) if the attacker routes through a lending-token
  intermediate step. WRAPPER_TO_UNDERLYING resolves both directions so H3 does
  not spuriously fail on a wrapper/underlying mismatch.

  Victim identification: attackTx == victimTx (same hash). The victim field
  is the borrower address extracted from the liquidation log, not a separate
  transaction. This is a deliberate departure from Torres' 3-tx insertion
  framework and is documented explicitly in the output schema and patterns
  document — not an oversight.

Output schema (one JSON entry per detection)
────────────────────────────────────────────
  {
    "attack_id":      str,           # P2A_{block}_{tx[:8]}
    "pattern":        "ATOMIC_LIQUIDATION_SANDWICH",
    "label":          1,
    "tier":           "CONFIRMED" | "SUSPECTED",
    # CONFIRMED: H1+H2+H4+H3+H7 pass and H6 repayment-route signal is false
    # SUSPECTED: H1+H2+H4+H3+H7 pass but H6 repayment-route signal is true
    # H7 rejects FRONT_RUNNING (already liquidatable at B_{i-1})
    "attack_tx":      str,           # tx hash (attacker == victim tx)
    "victim_tx":      str,           # same hash as attack_tx (see note above)
    "block":          int,
    "attacker":       str,           # tx.from
    "borrower":       str,           # liquidation target (the actual victim)
    "protocol":       str,           # Aave_V1 | Aave_V2 | Compound_V2
    "window":         str,
    "collateral_asset": str,
    "debt_asset":     str,           # "" for Compound (not in log)
    "gas_price":      int,
    "heuristics": {
      "H1_swap_event":            bool,
      "H2_liq_event":             bool,
      "H3_collateral_in_swap":    bool,
      "H3_method":                str,   # direct | wrapper_resolved | debt_asset_direct | debt_asset_wrapper_resolved
      "h3_matched_side":          str,   # collateral | debt_asset
      "h3_pool_match_leg":        str,   # transfer_to_pool | transfer_from_pool | both
      "H4_swap_before_liq":       bool,
      "H5_roundtrip_buyback":     bool,  # informational — does not affect tier
      "H6_repayment_route_signal": bool, # collateral->debt inventory route hint
      "H7_not_already_liquidatable": bool,  # GATE: health factor at B_{i-1} must be BACK_RUNNING (or NOT_IN_INDEX)
      "h7_hf_classification":     str,   # BACK_RUNNING | FRONT_RUNNING | NOT_IN_INDEX | MISSING_BORROWER
      "suspected_reason":         str,   # repayment_route_signal | ""
      "h_oracle_pool_type_informational": str,  # uniswap_v2|non_uniswap_v2|n/a — [RESTORED-BASE EDIT]
    }
  }

═══════════════════════════════════════════════════════════════════════════════

[RESTORED-BASE EDIT — see project notes]
This file is the original H6-gated two-tier implementation (CONFIRMED requires
H6_repayment_route_signal == False; SUSPECTED otherwise), restored as the base
after a later "single-tier, everything informational" revision was found to
inflate CONFIRMED with cases the project's own H6 heuristic flags as likely
liquidation-arb repayment routing rather than Werner-style manipulation.
One informational-only field was ported forward from that later revision:
h_oracle_pool_type_informational (Compound oracle-architecture plausibility
check). It does not gate H1-H6 or the tier assignment below.
H8 price-impact-ratio was NOT ported — it requires liquidated-amount data
this file's liquidation-log decoder doesn't extract; left out rather than
implemented with guessed/wrong values.

[H7 HEALTH-FACTOR GATE]
FRONT_RUNNING at B_{i-1} contradicts the forced-atomic claim (swap did not
manufacture the opportunity). H7 rejects FRONT_RUNNING; keeps BACK_RUNNING
and NOT_IN_INDEX (same policy as the former filter_2PA_by_health.py post-pass).
═══════════════════════════════════════════════════════════════════════════════
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import sys
import logging
import zipfile
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────

SCRIPT_DIR = str(__import__('paths').MINING / 'liquidation')   # mining outputs (work/mining/liquidation)

BLOCKS_DIR  = os.path.join(SCRIPT_DIR, "s2_blocks_output", "blocks")
BLOCKS_ZIP  = os.path.join(SCRIPT_DIR, "s2_blocks_output", "blocks.zip")
S1_CANDIDATES_FILE = os.path.join(SCRIPT_DIR, "s1_events_output", "candidate_blocks.json")
S2_5_HF_FILE = os.path.join(SCRIPT_DIR, "s2_5_output", "health_factors.json")
OUTPUT_DIR  = os.path.join(SCRIPT_DIR, "s3_output_v2ss")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "p2a_atomic_sandwich.json")
STATS_FILE  = os.path.join(OUTPUT_DIR, "p2a_atomic_sandwich_stats.json")
LOG_FILE    = os.path.join(OUTPUT_DIR, "p2a_atomic_sandwich.log")

# ─────────────────────────────────────────────────────────────
# PROTOCOL CONTRACTS (shared with Detector 1 — same verified list)
# ─────────────────────────────────────────────────────────────

AAVE_V1_ADDRESS = "0x398ec7346dcd622edc5ae82352f02be94c62d119"
AAVE_V2_ADDRESS = "0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9"

COMPOUND_CTOKENS: Set[str] = {
    "0x4ddc2d193948926d02f9b1fe9e1daa0718270ed5",  # cETH
    "0x5d3a536e4d6dbd6114cc1ead35777bab948e3643",  # cDAI
    "0x39aa39c021dfbae8fac545936693ac917d5e7563",  # cUSDC
    "0xf650c3d88d12db855b8bf7d11be6c55a4e07dcc9",  # cUSDT
    "0xc11b1268c1a384e55c48c2391d8d480264a3a7f4",  # cWBTC v1 (CORRECTED)
    "0xccf4429db6322d5c611ee964527d42e5d685dd6a",  # cWBTC v2
    "0x70e36f6bf80a52b3b46b3af8e106cc0ed743e8e4",  # cCOMP
    "0x35a18000230da775cac24873d00ff85bccded550",  # cUNI
    "0x6c8c6b02e7b2be14d4fa6022dfd6d75921d90e4e",  # cBAT
    "0xb3319f5d18bc0d84dd1b4825dcde5d5f7266d407",  # cZRX
    "0x158079ee67fce2f58472a96584a73c7ab9ac95c1",  # cREP
    "0x12392f67bdf24fae0af363c24ac620a2f67dad86",  # cTUSD (CORRECTED)
    "0xf5dce57282a584d2746faf1593d3121fcac444dc",  # cDAI/cSAI (same contract; rebranded Nov 2019)
    "0x041171993284df560249b57358f931d9eb7b925d",  # cUSDP (ADDED)
    "0x7713dd9ca933848f6819f38b8352d9a15ea73f67",  # cFEI  (ADDED)
    "0xface851a4921ce59e912d19329929ce6da6eb0c7",  # cLINK  (ADDED)
    "0xe65cdb6479bac1e22340e4e755fae7e509ecd06c",  # cAAVE  (ADDED)
    "0x95b4ef2869ebd94beb4eee400a99824bf5dc325b",  # cMKR   (ADDED)
    "0x4b0181102a0112a2ef11abee5563bb4a3176c9d7",  # cSUSHI (ADDED)
    "0x80a2ae356fc9ef4305676f7a3e2ed04e12c33946",  # cYFI   (ADDED)
}

ALL_PROTOCOL_CONTRACTS: Set[str] = {AAVE_V1_ADDRESS, AAVE_V2_ADDRESS} | COMPOUND_CTOKENS

# ─────────────────────────────────────────────────────────────
# [RESTORED-BASE EDIT] Compound oracle-architecture check, ported from the
# later "reviewer critique" revision as an INFORMATIONAL-ONLY diagnostic.
# Does NOT gate tier (CONFIRMED/SUSPECTED logic below is unchanged from
# this file's original H6-gated two-tier design).
# Aave (V1/V2): off-chain Chainlink is the oracle for both versions — no
# on-chain pool is ever "the oracle", so the check is n/a for Aave.
# Compound: its Open Price Feed anchor mechanism is Uniswap-V2-only
# (verified against compound-finance/open-oracle's UniswapAnchoredView.sol).
# A pre-liq swap on a non-Uniswap-V2 pool (Curve/Balancer/V3) could not have
# moved Compound's actual price feed, so even if H3 matches, the
# manipulation story for Compound cases is architecturally implausible.
# NOTE: H8 price-impact-ratio was deliberately NOT ported here — it needs
# liquidated-collateral/debt amounts that this file's liquidation-log
# decoder does not extract. Adding it without that data would produce
# silently wrong numbers, so it's left out rather than faked.
# ─────────────────────────────────────────────────────────────
# (COMPOUND_ANCHOR_CAPABLE_SWAP_TOPICS moved below, after TOPIC_UNISWAP_V2_SWAP is defined)


def _oracle_pool_type_informational(protocol: str, matched_swap_logs: List[Dict]) -> str:
    """
    Returns "uniswap_v2" | "non_uniswap_v2" | "n/a". Informational only —
    see block comment above. matched_swap_logs is the set of pre-liquidation
    swap logs in the same receipt (this file's `pre_liq_swaps`).
    """
    if protocol in ("Aave_V1", "Aave_V2"):
        return "n/a"
    for lg in matched_swap_logs:
        t0 = _norm((lg.get("topics") or [""])[0])
        if t0 in COMPOUND_ANCHOR_CAPABLE_SWAP_TOPICS:
            return "uniswap_v2"
    return "non_uniswap_v2"

# ─────────────────────────────────────────────────────────────
# TOKEN WRAPPER → UNDERLYING LOOKUP
# Resolves aToken/cToken addresses to their underlying asset so H3 does not
# spuriously fail when a DEX swap moves the wrapped version of the collateral
# instead of the raw underlying. [Reviewer critique fix — see module docstring]
# Verified via Aave V2 official docs / cryptotalk API and Compound GitHub.
# ─────────────────────────────────────────────────────────────

WRAPPER_TO_UNDERLYING: Dict[str, str] = {
    # Aave V2 aTokens
    "0x030ba81f1c18d280636f32af80b9aad02cf0854e": "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",  # aWETH -> WETH
    "0xbcca60bb61934080951369a648fb03df4f96263c": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",  # aUSDC -> USDC
    "0x3ed3b47dd13ec9a98b44e6204a523e766b225811": "0xdac17f958d2ee523a2206206994597c13d831ec7",  # aUSDT -> USDT
    "0x028171bca77440897b824ca71d1c56cac55b68a3": "0x6b175474e89094c44da98b954eedeac495271d0f",  # aDAI -> DAI
    "0x9ff58f4ffb29fa2266ab25e75e2a8b3503311656": "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599",  # aWBTC -> WBTC
    "0xffc97d72e13e01096502cb8eb52dee56f74dad7b": "0x7fc66500c84a76ad7e9c93437bfc5ac33e2ddae9",  # aAAVE -> AAVE
    "0xa06bc25b5805d5f8d82847d191cb4af5a3e873e0": "0x514910771af9ca656af840dff83e8264ecf986ca",  # aLINK -> LINK
    "0x05ec93c0365baaeabf7aeffb0972ea7ecdd39cf1": "0x0d8775f648430679a709e98d2b0cb6250d2887ef",  # aBAT -> BAT

    # Compound V2 cTokens
    "0x4ddc2d193948926d02f9b1fe9e1daa0718270ed5": "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",  # cETH -> WETH
    "0x5d3a536e4d6dbd6114cc1ead35777bab948e3643": "0x6b175474e89094c44da98b954eedeac495271d0f",  # cDAI -> DAI
    "0x39aa39c021dfbae8fac545936693ac917d5e7563": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",  # cUSDC -> USDC
    "0xf650c3d88d12db855b8bf7d11be6c55a4e07dcc9": "0xdac17f958d2ee523a2206206994597c13d831ec7",  # cUSDT -> USDT
    "0xc11b1268c1a384e55c48c2391d8d480264a3a7f4": "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599",  # cWBTC v1 -> WBTC
    "0xccf4429db6322d5c611ee964527d42e5d685dd6a": "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599",  # cWBTC v2 -> WBTC
    "0x70e36f6bf80a52b3b46b3af8e106cc0ed743e8e4": "0xc00e94cb662c3520282e6f5717214004a7f26888",  # cCOMP -> COMP
    "0x35a18000230da775cac24873d00ff85bccded550": "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984",  # cUNI -> UNI
    "0x6c8c6b02e7b2be14d4fa6022dfd6d75921d90e4e": "0x0d8775f648430679a709e98d2b0cb6250d2887ef",  # cBAT -> BAT
    "0xb3319f5d18bc0d84dd1b4825dcde5d5f7266d407": "0xe41d2489571d322189246dafa5ebde1f4699f498",  # cZRX -> ZRX
    "0xface851a4921ce59e912d19329929ce6da6eb0c7": "0x514910771af9ca656af840dff83e8264ecf986ca",  # cLINK -> LINK
    "0xe65cdb6479bac1e22340e4e755fae7e509ecd06c": "0x7fc66500c84a76ad7e9c93437bfc5ac33e2ddae9",  # cAAVE -> AAVE
    "0x95b4ef2869ebd94beb4eee400a99824bf5dc325b": "0x9f8f72aa9304c8b593d555f12ef6589cc3a579a2",  # cMKR -> MKR
    "0x4b0181102a0112a2ef11abee5563bb4a3176c9d7": "0x6b3595068778dd592e39a122f4f5a5cf09c90fe2",  # cSUSHI -> SUSHI
    "0x80a2ae356fc9ef4305676f7a3e2ed04e12c33946": "0x0bc529c00c6401aef6d220be8c6ea1667f6ad93e",  # cYFI -> YFI
    "0x158079ee67fce2f58472a96584a73c7ab9ac95c1": "0x1985365e9f78359a9b6ad760e32412f4a445e862",  # cREP -> REP (legacy)
    "0xf5dce57282a584d2746faf1593d3121fcac444dc": "0x6b175474e89094c44da98b954eedeac495271d0f",  # cDAI/cSAI -> DAI (post-Nov 2019)
    "0x12392f67bdf24fae0af363c24ac620a2f67dad86": "0x0000000000085d4780b73119b644ae5ecd22b376",  # cTUSD -> TUSD
}
# NOTE: this mapping is not exhaustive (covers the markets used in our scan
# windows). A wrapper not in this table degrades H3 to "failed" rather than
# crashing — see resolve_token_identity() below.


def resolve_token_identity(addr: str) -> Set[str]:
    """
    Return the set of addresses that should be considered equivalent to addr
    for matching purposes: the address itself, its underlying (if addr is a
    known wrapper), and any wrapper that maps TO addr (if addr is itself an
    underlying asset).
    """
    addr = _norm(addr)
    result = {addr}
    if addr in WRAPPER_TO_UNDERLYING:
        result.add(WRAPPER_TO_UNDERLYING[addr])
    for wrapper, underlying in WRAPPER_TO_UNDERLYING.items():
        if underlying == addr:
            result.add(wrapper)
    return result


# ─────────────────────────────────────────────────────────────
# EVENT TOPICS — all computed via Web3.keccak(text=sig).hex()
# ─────────────────────────────────────────────────────────────

# Liquidation events (shared with Detector 1)
TOPIC_AAVE_V1_LIQ   = "0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237"
TOPIC_AAVE_V2_LIQ   = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"
TOPIC_COMPOUND_LIQ  = "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"
ALL_LIQ_TOPICS: Set[str] = {TOPIC_AAVE_V1_LIQ, TOPIC_AAVE_V2_LIQ, TOPIC_COMPOUND_LIQ}

# DEX swap event topics — verified by independent keccak256 computation.
# [Lessons Learned: never hardcode topic hashes from memory]
TOPIC_UNISWAP_V2_SWAP            = "0xd78ad95fa46c994b6551d0da85fc275fe613ce37657fb8d5e3d130840159d822"
COMPOUND_ANCHOR_CAPABLE_SWAP_TOPICS: Set[str] = {TOPIC_UNISWAP_V2_SWAP}
TOPIC_UNISWAP_V3_SWAP            = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
TOPIC_BALANCER_V1_SWAP           = "0x908fb5ee8f16c6bc9bc3690973819f32a4d4b10188134543c88706e0e1d43378"
TOPIC_BALANCER_V2_SWAP           = "0x2170c741c41531aec20e7c107c24eecfdd15e69c9bb0a8dd37b1840b9e0b207b"
TOPIC_CURVE_EXCHANGE             = "0x8b3e96f2b889fa771c53c981b40daf005f63f637f1869f707052d15a3dd97140"
TOPIC_CURVE_EXCHANGE_UNDERLYING  = "0xd013ca23e77a65003c2c659c5442c00c805371b7fc1ebd4c206c41d1536bd90b"
# Curve crypto pools (tricrypto, tricrypto2, etc. — uint256-indexed variant, NOT the same
# topic as the int128-indexed StableSwap TokenExchange above). Deployed March 2021, active
# throughout MAY_2021 and LUNA windows. Verified via keccak256 against curvefi/curve-crypto-
# contract Vyper source: event TokenExchange(address indexed buyer, uint256 sold_id,
# uint256 tokens_sold, uint256 bought_id, uint256 tokens_bought).
TOPIC_CURVE_CRYPTO_EXCHANGE      = "0xb2e76ae99761dc136e598d4a629bb347eccb9532a5f8bbd72e18467c3c34cc98"

ALL_SWAP_TOPICS: Set[str] = {
    TOPIC_UNISWAP_V2_SWAP,      # also covers SushiSwap (identical event signature)
    TOPIC_UNISWAP_V3_SWAP,
    TOPIC_BALANCER_V1_SWAP,
    TOPIC_BALANCER_V2_SWAP,
    TOPIC_CURVE_EXCHANGE,
    TOPIC_CURVE_EXCHANGE_UNDERLYING,
    TOPIC_CURVE_CRYPTO_EXCHANGE,
}

CURVE_SWAP_TOPICS: Set[str] = {
    TOPIC_CURVE_EXCHANGE,
    TOPIC_CURVE_EXCHANGE_UNDERLYING,
    TOPIC_CURVE_CRYPTO_EXCHANGE,
}

CURVE_POOL_COINS: Dict[str, Dict[str, List[str]]] = {
    "0x06364f10b501e868329afbc005b3492902d6c763": {
        "coins": ["0x99d1fa417f94dcd62bfe781a1213c092a47041bc", "0x9777d7e2b60bb01759d0e2f8be2095df444cb07e", "0x1be5d71f2da660bfdee8012ddc58d024448a0a59", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],
        "underlying": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],
    },
    "0x06cb22615ba53e60d67bf6c341a0fd5e718e1655": {
        "coins": ["0x956f47f50a910163d8bf957cf5846d573e7f87ca", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": [],
    },
    "0x0f9cb53ebe405d49a0bbdbd291a65ff571bc83e1": {
        "coins": ["0x674c6ad92fd080e4004b2312b45f796a192d27a0", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": [],
    },
    "0x0fafafd3c393ead5f5129cfc7e0e12367088c473": {
        "coins": ["0x7945b0a6674b175695e5d1d08ae1e6f13744abb0", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": [],
    },
    "0x2dded6da1bf5dbdf597c45fcfaa3194e53ecfeaf": {
        "coins": ["0x8e595470ed749b85c6f7669de83eae304c2ec68f", "0x76eb2fe28b36b3ee97f3adae0c69606eedb2a37c", "0x48759f220ed983db51fa7a8c0d2aab8f3ce4166a"],
        "underlying": [],
    },
    "0x2e60cf74d81ac34eb21eeff58db4d385920ef419": {
        "coins": ["0x5d3a536e4d6dbd6114cc1ead35777bab948e3643", "0x39aa39c021dfbae8fac545936693ac917d5e7563"],
        "underlying": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"],
    },
    "0x329239599afb305da0a2ec69c58f8a6697f9f88d": {
        "coins": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7", "0x0000000000085d4780b73119b644ae5ecd22b376"],
        "underlying": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7", "0x0000000000085d4780b73119b644ae5ecd22b376"],
    },
    "0x3333333acdedbbc9ad7bda0876e60714195681c5": {
        "coins": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
        "underlying": [],
    },
    "0x3ba734d5e4e78801ab22cf55c5760e121e1c2c42": {
        "coins": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7", "0x0000000000085d4780b73119b644ae5ecd22b376", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],
        "underlying": [],
    },
    "0x3ef6a01a0f81d6046290f3e2a8c5b843e738e604": {
        "coins": ["0xdf574c24545e5ffecb9a659c229253d4111d87e1", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": [],
    },
    "0x43b4fdfd4ff969587185cdb6f0bd875c5fc83f8c": {
        "coins": ["0xbc6da0fe9ad5f3b0d58160288917aa56653660e9", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],  # Need to verify coin1
        "underlying": [],
    },
    "0x45f783cce6b7ff23b2ab2d70e416cdb7d6055f51": {
        "coins": ["0x16de59092dae5ccf4a1e6439d611fd0653f0bd01", "0xd6ad7a6750a7593e092a9b218d66c0a814a3436e", "0x83f798e925bcd4017eb265844fddabb448f1707d", "0x73a052500105205d34daf004eab301916da8190f"],
        "underlying": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7", "0x0000000000085d4780b73119b644ae5ecd22b376"],
    },
    "0x4807862aa8b2bf68830e4c8dc86d0e9a998e085a": {
        "coins": ["0x4fabb145d64652a948d72533023f6e7a623c7c53", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],  # Need to verify coin1
        "underlying": [],
    },
    "0x4f062658eaaf2c1ccf8c8e36d6824cdf41167956": {
        "coins": ["0x056fd409e1d7a124bd7017459dfea2f387b6d5cd", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": [],
    },
    "0x52ea46506b9cc5ef470c5bf89f17dc28bb35d85c": {
        "coins": ["0x5d3a536e4d6dbd6114cc1ead35777bab948e3643", "0x39aa39c021dfbae8fac545936693ac917d5e7563", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
        "underlying": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
    },
    "0x5a6a4d54456819380173272a5e8e9b9904bdf41b": {
        "coins": ["0x99d8a9c45b2eca8864373a26d1459e3dff1e17f3", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],  # Need to verify coin1
        "underlying": [],
    },
    "0x6df0d77f0496ce44e72d695943950d8641fca5cf": {
        "coins": ["0x1cc481ce2bd2ec7bf67d1be64d4878b16078f309", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"],
        "underlying": [],
    },
    "0x79a8c46dea5ada233abaffd40f3a0a2b1e5a4f27": {
        "coins": ["0xc2cb1040220768554cf699b0d863a3cd4324ce32", "0x26ea744e5b887e5205727f55dfbe8685e3b21951", "0xe6354ed5bc4b393a5aad09f21c46e101e692d447", "0x04bc0ab673d88ae9dbc9da2380cb6b79c4bca9ae"],
        "underlying": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7", "0x4fabb145d64652a948d72533023f6e7a623c7c53"],
    },
    "0x8301ae4fc9c624d1d396cbdaa1ed877821d7c511": {
        "coins": ["0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2", "0xd533a949740bb3306d119cc777fa900ba034cd52"],
        "underlying": [],
    },
    "0x8fdb0bb9365a46b145db80d0b1c5c5e979c84190": {
        "coins": ["0x4fabb145d64652a948d72533023f6e7a623c7c53", "0x3175df0976dfa876431c2e9ee6bc45b65d3473cc"],
        "underlying": [],
    },
    "0x941eb6f616114e4ecaa85377945ea306002612fe": {
        "coins": ["0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2", "0x3432b6a60d23ca0dfca7761b7ab56459d9c964d0"],
        "underlying": [],
    },
    "0x98a7f18d4e56cfe84e3d081b40001b3d5bd3eb8b": {
        "coins": ["0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdb25f211ab05b1c97d595516f45794528a807ad8"],
        "underlying": [],
    },
    "0xa2b47e3d5c44877cca798226b7b8118f9bfb7a56": {
        "coins": ["0x5d3a536e4d6dbd6114cc1ead35777bab948e3643", "0x39aa39c021dfbae8fac545936693ac917d5e7563"],
        "underlying": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"],
    },
    "0xa5407eae9ba41422680e2e00537571bcc53efbfd": {
        "coins": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7", "0x57ab1ec28d129707052df4df418d58a2d46d5f51"],
        "underlying": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7", "0x57ab1ec28d129707052df4df418d58a2d46d5f51"],
    },
    "0xaa5a67c256e27a5d80712c51971408db3370927d": {
        "coins": ["0x865377367054516e17014ccded1e7d814edc9ce4", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": [],
    },
    "0xb9446c4ef5ebe66268da6700d26f96273de3d571": {
        "coins": ["0x1a7e4e63778b4f12a199c062f3efdd288afcbce8", "0xc581b735a1688071a1746c968e0798d642ede491", "0xdb25f211ab05b1c97d595516f45794528a807ad8"],
        "underlying": [],
    },
    "0xbaaa1f5dba42c3389bdbc2c9d2de134f5cd0dc89": {
        "coins": ["0x853d955acef822db058eb8505911ed77f175b99e", "0x956f47f50a910163d8bf957cf5846d573e7f87ca", "0xbc6da0fe9ad5f3b0d58160288917aa56653660e9"],
        "underlying": [],
    },
    "0xbebc44782c7db0a1a60cb6fe97d0b483032ff1c7": {
        "coins": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
        "underlying": [],
    },
    "0xc270b3b858c335b6ba5d5b10e2da8a09976005ad": {
        "coins": ["0x8e870d67f660d95d5be530380d0ec0bd388289e1", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": [],
    },
    "0xc5424b857f758e906013f3555dad202e4bdb4567": {
        "coins": ["0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", "0x5e74c9036fb86bd7ecdcb084a0673efc32ea31cb"],
        "underlying": [],
    },
    "0xd51a44d3fae010294c616388b506acda1bfaae46": {
        "coins": ["0xdac17f958d2ee523a2206206994597c13d831ec7", "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599", "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"],
        "underlying": [],
    },
    "0xd632f22692fac7611d2aa1c0d552930d43caed3b": {
        "coins": ["0x853d955acef822db058eb8505911ed77f175b99e", "0x5e74c9036fb86bd7ecdcb084a0673efc32ea31cb"],  # Need to verify coin1
        "underlying": [],
    },
    "0xd6ac1cb9019137a896343da59dde6d097f710538": {
        "coins": ["0x69681f8fde45345c3870bcd5eaf4a05a60e7d227", "0x97fe22e7341a0cd8db6f6c021a24dc8f4dad855f"],
        "underlying": [],
    },
    "0xdebf20617708857ebe4f679508e7b7863a8a8eee": {
        "coins": ["0x028171bca77440897b824ca71d1c56cac55b68a3", "0xbcca60bb61934080951369a648fb03df4f96263c", "0x3ed3b47dd13ec9a98b44e6204a523e766b225811"],
        "underlying": [],
    },
    "0xeb0265938c1190ab4e3e1f6583bc956df47c0f93": {
        "coins": ["0x5555f75e3d5278082200fb451d1b6ba946d8e13b", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"],
        "underlying": [],
    },
    "0xecd5e75afb02efa118af914515d6521aabd189f1": {
        "coins": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7", "0x5e74c9036fb86bd7ecdcb084a0673efc32ea31cb"],  # Need to verify all coins
        "underlying": [],
    },
    "0xef04f337fcb2ea220b6e8db5edbe2d774837581c": {
        "coins": ["0x95dfdc8161832e4ff7816ac4b6367ce201538253", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"],
        "underlying": [],
    },
      "0x06cb22615ba53e60d67bf6c341a0fd5e718e1655": {
        "coins": ["0x956f47f50a910163d8bf957cf5846d573e7f87ca", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": ["0x956f47f50a910163d8bf957cf5846d573e7f87ca", "0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
    },
    "0x0f9cb53ebe405d49a0bbdbd291a65ff571bc83e1": {
        "coins": ["0x674c6ad92fd080e4004b2312b45f796a192d27a0", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": ["0x674c6ad92fd080e4004b2312b45f796a192d27a0", "0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
    },
    "0x0fafafd3c393ead5f5129cfc7e0e12367088c473": {
        "coins": ["0x7945b0a6674b175695e5d1d08ae1e6f13744abb0", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": ["0x7945b0a6674b175695e5d1d08ae1e6f13744abb0", "0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
    },
    "0x2dded6da1bf5dbdf597c45fcfaa3194e53ecfeaf": {
        "coins": ["0x8e595470ed749b85c6f7669de83eae304c2ec68f", "0x76eb2fe28b36b3ee97f3adae0c69606eedb2a37c", "0x48759f220ed983db51fa7a8c0d2aab8f3ce4166a"],
        "underlying": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
    },
    "0x3ef6a01a0f81d6046290f3e2a8c5b843e738e604": {
        "coins": ["0xdf574c24545e5ffecb9a659c229253d4111d87e1", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": ["0xdf574c24545e5ffecb9a659c229253d4111d87e1", "0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
    },
    "0x4f062658eaaf2c1ccf8c8e36d6824cdf41167956": {
        "coins": ["0x056fd409e1d7a124bd7017459dfea2f387b6d5cd", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": ["0x056fd409e1d7a124bd7017459dfea2f387b6d5cd", "0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
    },
    "0xaa5a67c256e27a5d80712c51971408db3370927d": {
        "coins": ["0x865377367054516e17014ccded1e7d814edc9ce4", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": ["0x865377367054516e17014ccded1e7d814edc9ce4", "0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
    },
    "0xc270b3b858c335b6ba5d5b10e2da8a09976005ad": {
        "coins": ["0x8e870d67f660d95d5be530380d0ec0bd388289e1", "0x6c3f90f043a72fa612cbac8115ee7e52bde6e490"],
        "underlying": ["0x8e870d67f660d95d5be530380d0ec0bd388289e1", "0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
    },
    "0xdebf20617708857ebe4f679508e7b7863a8a8eee": {
        "coins": ["0x028171bca77440897b824ca71d1c56cac55b68a3", "0xbcca60bb61934080951369a648fb03df4f96263c", "0x3ed3b47dd13ec9a98b44e6204a523e766b225811"],
        "underlying": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7"],
    },"0x4807862aa8b2bf68830e4c8dc86d0e9a998e085a": {
        "coins": ["0x4fabb145d64652a948d72533023f6e7a623c7c53", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],
        "underlying": ["0x4fabb145d64652a948d72533023f6e7a623c7c53", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],
    },
    "0xecd5e75afb02efa118af914515d6521aabd189f1": {
        "coins": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7", "0x5e74c9036fb86bd7ecdcb084a0673efc32ea31cb"],
        "underlying": ["0x6b175474e89094c44da98b954eedeac495271d0f", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7", "0x5e74c9036fb86bd7ecdcb084a0673efc32ea31cb"],
    },
    "0xd632f22692fac7611d2aa1c0d552930d43caed3b": {
        "coins": ["0x853d955acef822db058eb8505911ed77f175b99e", "0x5e74c9036fb86bd7ecdcb084a0673efc32ea31cb"],
        "underlying": ["0x853d955acef822db058eb8505911ed77f175b99e", "0x5e74c9036fb86bd7ecdcb084a0673efc32ea31cb"],
    },
    "0x8fdb0bb9365a46b145db80d0b1c5c5e979c84190": {
        "coins": ["0x4fabb145d64652a948d72533023f6e7a623c7c53", "0x3175df0976dfa876431c2e9ee6bc45b65d3473cc"],
        "underlying": ["0x4fabb145d64652a948d72533023f6e7a623c7c53", "0x3175df0976dfa876431c2e9ee6bc45b65d3473cc"],
    },
    "0x43b4fdfd4ff969587185cdb6f0bd875c5fc83f8c": {
        "coins": ["0xbc6da0fe9ad5f3b0d58160288917aa56653660e9", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],
        "underlying": ["0xbc6da0fe9ad5f3b0d58160288917aa56653660e9", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],
    },
    "0x5a6a4d54456819380173272a5e8e9b9904bdf41b": {
        "coins": ["0x99d8a9c45b2eca8864373a26d1459e3dff1e17f3", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],
        "underlying": ["0x99d8a9c45b2eca8864373a26d1459e3dff1e17f3", "0x8e870d67f660d95d5be530380d0ec0bd388289e1"],
    },
}



# ERC-20 Transfer event — used to extract which tokens moved during the swap
TOPIC_ERC20_TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"

# Flash loan provider topics — all re-verified against official GitHub source
# after an initial wrong guess for Aave V2 and Balancer V2 was caught and fixed.
TOPIC_AAVE_V1_FLASHLOAN     = "0xad4daf91ba7261ab19c575ffb8e4d028bf1f7fc20c9440fafbc2473486ae565a"
TOPIC_AAVE_V2_FLASHLOAN     = "0x631042c832b07452973831137f2d73e395028b44b250dedc5abb0ee766e168ac"
TOPIC_BALANCER_V2_FLASHLOAN = "0x0d7d75e01ab95780d3cd1c8ec0dd6c2ce19e3a20427eec8bf53283b6fb8e95f0"
TOPIC_UNISWAP_V3_FLASH      = "0xbdbdb71d7860376ba52b25a5028beea23581364a40522f6bcfb86bb1f2dca633"

FLASHLOAN_TOPIC_TO_PROVIDER: Dict[str, str] = {
    TOPIC_AAVE_V1_FLASHLOAN:     "Aave_V1",
    TOPIC_AAVE_V2_FLASHLOAN:     "Aave_V2",
    TOPIC_BALANCER_V2_FLASHLOAN: "Balancer_V2",
    TOPIC_UNISWAP_V3_FLASH:      "Uniswap_V3",
}

# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# UTILITY HELPERS (shared logic with Detector 1)
# ─────────────────────────────────────────────────────────────

def _hex_to_int(val: Any) -> int:
    if val is None or val in ("", "0x"):
        return 0
    if isinstance(val, int):
        return val
    try:
        s = str(val).strip().lower()
        return int(s, 16) if s.startswith("0x") else int(s)
    except (ValueError, TypeError):
        return 0


def _norm(addr: Any) -> str:
    return str(addr).strip().lower() if addr else ""


def get_effective_gas_price(tx: Dict, receipt: Dict) -> int:
    """Same resolution order as Detector 1: receipt.effectiveGasPrice → tx.gasPrice → tx.maxFeePerGas."""
    if receipt:
        egp = _hex_to_int(receipt.get("effectiveGasPrice"))
        if egp > 0:
            return egp
    gp = _hex_to_int(tx.get("gasPrice"))
    if gp > 0:
        return gp
    return _hex_to_int(tx.get("maxFeePerGas"))


# ─────────────────────────────────────────────────────────────
# COMPOUND LOG DECODER  (same fix as Detector 1 — shared bug, shared fix)
# ─────────────────────────────────────────────────────────────

def decode_compound_log(log_entry: Dict) -> Dict[str, str]:
    """
    Decode Compound LiquidateBorrow log. NO indexed params — everything in data.
    Data layout: liquidator[0:64] | borrower[64:128] | repayAmount[128:192]
                 | cTokenCollateral[192:256] | seizeTokens[256:320]
    [BUG FIX carried from Detector 1: collateral is at offset 192, not 64.]
    """
    data = log_entry.get("data", "")
    if data.startswith("0x"):
        data = data[2:]

    result = {"liquidator": "", "borrower": "", "ctoken_collateral": ""}
    if len(data) >= 320:
        result["liquidator"]        = "0x" + data[24:64].lower()
        result["borrower"]          = "0x" + data[64 + 24:128].lower()
        result["ctoken_collateral"] = "0x" + data[192 + 24:256].lower()
    return result


def decode_aave_liq_log(log_entry: Dict, protocol: str) -> Dict[str, str]:
    """
    Decode Aave V1/V2 LiquidationCall log.
    Both versions: borrower = topics[3][-40:], collateral = topics[1][-40:],
    debt_asset = topics[2][-40:]. All three are indexed in both V1 and V2.
    """
    topics = log_entry.get("topics", [])
    result = {"borrower": "", "collateral": "", "debt_asset": ""}
    if len(topics) >= 4:
        result["collateral"] = "0x" + topics[1][-40:].lower()
        result["debt_asset"] = "0x" + topics[2][-40:].lower()
        result["borrower"]   = "0x" + topics[3][-40:].lower()
    return result


# ─────────────────────────────────────────────────────────────
# RECEIPT-LEVEL EVENT EXTRACTION
# ─────────────────────────────────────────────────────────────

def find_liquidation_log(receipt: Dict) -> Optional[Tuple[Dict, str, int]]:
    """
    Find the liquidation event log in a receipt, if any.
    Returns (decoded_dict, protocol_name, log_index) or None.
    CHANGED: now also returns the log's own logIndex, needed for the new
    H4 ordering gate (swap-before-liquidation check).
    """
    for log_entry in (receipt.get("logs") or []):
        topics = log_entry.get("topics", [])
        if not topics:
            continue
        t0 = _norm(topics[0])
        li = log_entry.get("logIndex")
        if li is None:
            continue
        li = _hex_to_int(li)
 
        if t0 == TOPIC_AAVE_V1_LIQ:
            decoded = decode_aave_liq_log(log_entry, "Aave_V1")
            if decoded["borrower"]:
                return decoded, "Aave_V1", li
        elif t0 == TOPIC_AAVE_V2_LIQ:
            decoded = decode_aave_liq_log(log_entry, "Aave_V2")
            if decoded["borrower"]:
                return decoded, "Aave_V2", li
        elif t0 == TOPIC_COMPOUND_LIQ:
            decoded = decode_compound_log(log_entry)
            if decoded["borrower"]:
                decoded["collateral"] = decoded.pop("ctoken_collateral")
                decoded["debt_asset"] = ""
                return decoded, "Compound_V2", li
 
    return None

def find_swap_logs(receipt: Dict) -> List[Dict]:
    """Return all DEX swap event logs found in a receipt."""
    swaps = []
    for log_entry in (receipt.get("logs") or []):
        topics = log_entry.get("topics", [])
        if topics and _norm(topics[0]) in ALL_SWAP_TOPICS:
            swaps.append(log_entry)
    return swaps


def find_flashloan_info(receipt: Dict) -> Tuple[bool, str]:
    """Return (has_flash_loan, provider_name) — informational only."""
    for log_entry in (receipt.get("logs") or []):
        topics = log_entry.get("topics", [])
        if not topics:
            continue
        t0 = _norm(topics[0])
        if t0 in FLASHLOAN_TOPIC_TO_PROVIDER:
            return True, FLASHLOAN_TOPIC_TO_PROVIDER[t0]
    return False, ""

def get_transfer_token_addresses_in_range(
    receipt: Dict,
    log_index_min: Optional[int],
    log_index_max: Optional[int],
) -> Set[str]:
    """
    Return token CONTRACT addresses for ERC-20 Transfer logs whose logIndex
    falls within (log_index_min, log_index_max), exclusive on both ends if
    both are provided. Pass None for an open-ended bound (e.g. log_index_max
    can be None to mean "everything after log_index_min with no upper
    limit"). Used to scope transfer lookups to BEFORE or AFTER the
    liquidation log, rather than an undirected window — this is what makes
    the H4/H5 ordering checks possible.
    """
    tokens = set()
    for log_entry in (receipt.get("logs") or []):
        topics = log_entry.get("topics", [])
        if not (topics and _norm(topics[0]) == TOPIC_ERC20_TRANSFER):
            continue
        li = log_entry.get("logIndex")
        if li is None:
            continue
        li = _hex_to_int(li)
        if log_index_min is not None and li <= log_index_min:
            continue
        if log_index_max is not None and li >= log_index_max:
            continue
        token_addr = _norm(log_entry.get("address", ""))
        if token_addr:
            tokens.add(token_addr)
    return tokens
 
 
def swap_logs_before(swap_logs: List[Dict], liq_log_index: int) -> List[Dict]:
    """Filter swap_logs to only those with logIndex < liq_log_index."""
    result = []
    for lg in swap_logs:
        li = lg.get("logIndex")
        if li is None:
            continue
        if _hex_to_int(li) < liq_log_index:
            result.append(lg)
    return result
 
 
def swap_logs_after(swap_logs: List[Dict], liq_log_index: int) -> List[Dict]:
    """Filter swap_logs to only those with logIndex > liq_log_index."""
    result = []
    for lg in swap_logs:
        li = lg.get("logIndex")
        if li is None:
            continue
        if _hex_to_int(li) > liq_log_index:
            result.append(lg)
    return result
 

def get_transfer_tokens_for_swap_pools(
    receipt: Dict,
    swap_logs: List[Dict],
    log_index_max: Optional[int] = None,
    log_index_min: Optional[int] = None,
) -> Set[str]:
    """
    Return token CONTRACT addresses for ERC-20 Transfer logs whose from/to
    matches the pool address of one of the given swap_logs — i.e. transfers
    that are structurally one of that swap's two legs (token in or token
    out), not merely nearby in log order.

    Optional log_index_min/log_index_max scope to before/after the liquidation
    log; pass None for no bound.
    """
    tokens, _ = _pool_swap_transfer_info(
        receipt, swap_logs, log_index_min=log_index_min, log_index_max=log_index_max
    )
    return tokens


def _pool_swap_transfer_info(
    receipt: Dict,
    swap_logs: List[Dict],
    log_index_min: Optional[int] = None,
    log_index_max: Optional[int] = None,
) -> Tuple[Set[str], Dict[str, Set[str]]]:
    """
    Pool-structural swap legs: token addresses plus per-token leg labels.
    Legs: transfer_to_pool (token entering pool) | transfer_from_pool (leaving).
    """
    pool_addresses = {
        _norm(lg.get("address", "")) for lg in swap_logs if lg.get("address")
    }
    pool_addresses.discard("")

    tokens: Set[str] = set()
    token_legs: Dict[str, Set[str]] = defaultdict(set)

    for log_entry in (receipt.get("logs") or []):
        topics = log_entry.get("topics", [])
        if not (topics and len(topics) >= 3 and _norm(topics[0]) == TOPIC_ERC20_TRANSFER):
            continue
        li = log_entry.get("logIndex")
        if li is None:
            continue
        li = _hex_to_int(li)
        if log_index_min is not None and li <= log_index_min:
            continue
        if log_index_max is not None and li >= log_index_max:
            continue

        from_addr = _norm("0x" + topics[1][-40:])
        to_addr = _norm("0x" + topics[2][-40:])
        token_addr = _norm(log_entry.get("address", ""))
        if not token_addr:
            continue

        if from_addr in pool_addresses:
            tokens.add(token_addr)
            token_legs[token_addr].add("transfer_from_pool")
        if to_addr in pool_addresses:
            tokens.add(token_addr)
            token_legs[token_addr].add("transfer_to_pool")

    return tokens, dict(token_legs)


def get_transfer_token_addresses_near(
    receipt: Dict,
    swap_logs: List[Dict],
    window: int = 3,
) -> Set[str]:
    """
    DEPRECATED / UNUSED — retained for thesis methodology documentation only.

    Superseded by get_transfer_tokens_for_swap_pools(), which matches Transfer
    logs structurally (from/to equals pool address) instead of logIndex proximity.
    See module history: this function fixed the unscoped-receipt H3 bug but still
    admitted unrelated nearby swaps; pool-address matching is the current H3 logic.
    """
    swap_indices = sorted(
        _hex_to_int(lg.get("logIndex"))
        for lg in swap_logs
        if lg.get("logIndex") is not None
    )
    if not swap_indices:
        # No logIndex available (shouldn't happen on real RPC data, but
        # degrade safely rather than silently matching everything).
        return set()

    tokens = set()
    for log_entry in (receipt.get("logs") or []):
        topics = log_entry.get("topics", [])
        if not (topics and _norm(topics[0]) == TOPIC_ERC20_TRANSFER):
            continue
        li = log_entry.get("logIndex")
        if li is None:
            continue
        li = _hex_to_int(li)
        if any(abs(li - si) <= window for si in swap_indices):
            token_addr = _norm(log_entry.get("address", ""))
            if token_addr:
                tokens.add(token_addr)
    return tokens

# ─────────────────────────────────────────────────────────────
# BLOCK FILE UTILITIES (+ zip fallback) + HEALTH FACTOR INDEX
# ─────────────────────────────────────────────────────────────

class BlockStore:
    """Read block JSON from flat blocks/ on disk and/or blocks.zip."""

    def __init__(self, blocks_dir: str, zip_path: Optional[str] = None):
        self.blocks_dir = blocks_dir if os.path.isdir(blocks_dir) else None
        self.zip_path = zip_path if zip_path and os.path.isfile(zip_path) else None
        self._zf = zipfile.ZipFile(self.zip_path, "r") if self.zip_path else None
        self._name_cache: Dict[int, str] = {}
        self._cache: Dict[int, Optional[Dict]] = {}
        if self._zf:
            for name in self._zf.namelist():
                base = os.path.basename(name)
                if base.startswith("block_") and base.endswith(".json"):
                    try:
                        block_num = int(base[len("block_"):-len(".json")])
                        self._name_cache[block_num] = name
                    except ValueError:
                        continue

    def get_block(self, block_number: int) -> Optional[Dict]:
        if block_number is None:
            return None
        if block_number in self._cache:
            return self._cache[block_number]

        data = None
        if self.blocks_dir:
            path = os.path.join(self.blocks_dir, f"block_{block_number}.json")
            if os.path.isfile(path):
                try:
                    with open(path, encoding="utf-8") as f:
                        data = json.load(f)
                except Exception as e:
                    log.warning(f"Failed to load block_{block_number}.json from disk: {e}")

        if data is None and self._zf:
            name = self._name_cache.get(block_number)
            if name:
                try:
                    with self._zf.open(name) as f:
                        data = json.load(f)
                except Exception as e:
                    log.warning(f"Failed to load block_{block_number}.json from zip: {e}")

        self._cache[block_number] = data
        return data

    def list_block_numbers(self) -> List[int]:
        nums: Set[int] = set(self._name_cache.keys())
        if self.blocks_dir:
            for fname in os.listdir(self.blocks_dir):
                if fname.startswith("block_") and fname.endswith(".json"):
                    try:
                        nums.add(int(fname[len("block_"):-len(".json")]))
                    except ValueError:
                        continue
        return sorted(nums)

    def close(self):
        if self._zf:
            self._zf.close()
            self._zf = None


_block_store: Optional[BlockStore] = None


def get_block_store() -> BlockStore:
    global _block_store
    if _block_store is None:
        _block_store = BlockStore(BLOCKS_DIR, BLOCKS_ZIP)
        src = []
        if _block_store.blocks_dir:
            src.append(f"disk:{_block_store.blocks_dir}")
        if _block_store.zip_path:
            src.append(
                f"zip:{_block_store.zip_path} ({len(_block_store._name_cache):,} blocks)"
            )
        log.info("BlockStore sources: " + (", ".join(src) if src else "NONE"))
    return _block_store


def load_block(block_number: int) -> Optional[Dict]:
    return get_block_store().get_block(block_number)


def get_all_block_numbers() -> List[int]:
    return get_block_store().list_block_numbers()


def load_health_factor_index(path: str) -> Dict[Tuple[int, str], str]:
    """
    Build index: (block_number, borrower_lower) → classification string.
    FRONT_RUNNING takes precedence for duplicate keys (same as oracle detector).
    """
    index: Dict[Tuple[int, str], str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            records = json.load(f)
    except Exception as e:
        log.error(f"Failed to load health factors from {path}: {e}")
        return index

    for rec in records:
        block = rec.get("blockNumber")
        borrower = rec.get("borrower")
        cls = rec.get("classification", "UNKNOWN")
        if block is not None and borrower:
            key = (int(block), _norm(borrower))
            existing = index.get(key)
            if existing is None or existing != "FRONT_RUNNING":
                index[key] = cls

    log.info(
        f"Health factor index: {len(index):,} records — "
        f"FR={sum(1 for c in index.values() if c == 'FRONT_RUNNING'):,} "
        f"BR={sum(1 for c in index.values() if c == 'BACK_RUNNING'):,}"
    )
    return index


def load_candidate_block_numbers() -> List[int]:
    """
    Candidate blocks from Script 1 (authoritative list).
    Falls back to on-disk fetch_type / legacy protocols metadata only if S1
    file is missing.
    """
    if os.path.exists(S1_CANDIDATES_FILE):
        with open(S1_CANDIDATES_FILE, encoding="utf-8") as f:
            return sorted(int(k) for k in json.load(f).keys())

    log.warning(f"{S1_CANDIDATES_FILE} not found — scanning block files for candidates")
    candidates = []
    for bn in get_all_block_numbers():
        bd = load_block(bn)
        if not bd:
            continue
        ft = bd.get("fetch_type")
        if ft == "candidate" or (ft is None and bd.get("protocols")):
            candidates.append(bn)
    return sorted(candidates)


# ─────────────────────────────────────────────────────────────
# CORE DETECTION LOGIC
# ─────────────────────────────────────────────────────────────

def _new_block_stats() -> Dict[str, int]:
    """Fresh per-pass counter dict."""
    return {
        "candidates_with_swap_and_liq":          0,
        "rejected_no_swap":                    0,
        "rejected_swap_after_liq_only":          0,
        "h3_failed":                           0,
        "rejected_front_running_hf":           0,
        "kept_back_running_hf":                0,
        "kept_not_in_index_hf":                0,
        "confirmed":                           0,
        "h3_method_direct":                    0,
        "h3_method_wrapper_resolved":            0,
        "h3_method_debt_asset_direct":         0,
        "h3_method_debt_asset_wrapper_resolved": 0,
        "h3_matched_side_collateral":            0,
        "h3_matched_side_debt_asset":            0,
        "h3_pool_match_transfer_to_pool":        0,
        "h3_pool_match_transfer_from_pool":      0,
        "h3_pool_match_both_legs":               0,
        "pre_liq_curve_swap_candidates":       0,
        "confirmed_with_pre_liq_curve_swap":     0,
        "suspected_with_pre_liq_curve_swap":   0,
        "suspected_reason_repayment_route_signal": 0,
    }


def _match_asset_in_swap_transfers(
    asset: str,
    transfer_tokens: Set[str],
    token_legs: Dict[str, Set[str]],
) -> Tuple[bool, str, str]:
    """
    Returns (matched, method, pool_match_leg).
    method: direct | wrapper_resolved | failed
    pool_match_leg: transfer_to_pool | transfer_from_pool | both | ""
    """
    asset = _norm(asset)
    if not asset:
        return False, "failed", ""

    equivalent_addrs = resolve_token_identity(asset)
    matched_token_addrs = equivalent_addrs & transfer_tokens
    if not matched_token_addrs:
        return False, "failed", ""

    method = "direct" if asset in transfer_tokens else "wrapper_resolved"

    legs: Set[str] = set()
    for t in matched_token_addrs:
        legs |= token_legs.get(t, set())

    if "transfer_to_pool" in legs and "transfer_from_pool" in legs:
        pool_leg = "both"
    elif "transfer_to_pool" in legs:
        pool_leg = "transfer_to_pool"
    elif "transfer_from_pool" in legs:
        pool_leg = "transfer_from_pool"
    else:
        pool_leg = ""

    return True, method, pool_leg


def _record_pool_match_leg(stats: Dict, pool_leg: str) -> None:
    if pool_leg == "transfer_to_pool":
        stats["h3_pool_match_transfer_to_pool"] = (
            stats.get("h3_pool_match_transfer_to_pool", 0) + 1
        )
    elif pool_leg == "transfer_from_pool":
        stats["h3_pool_match_transfer_from_pool"] = (
            stats.get("h3_pool_match_transfer_from_pool", 0) + 1
        )
    elif pool_leg == "both":
        stats["h3_pool_match_both_legs"] = stats.get("h3_pool_match_both_legs", 0) + 1
        stats["h3_pool_match_transfer_to_pool"] = (
            stats.get("h3_pool_match_transfer_to_pool", 0) + 1
        )
        stats["h3_pool_match_transfer_from_pool"] = (
            stats.get("h3_pool_match_transfer_from_pool", 0) + 1
        )


def _detect_repayment_route_signal(
    collateral: str,
    debt_asset: str,
    transfer_tokens: Set[str],
    token_legs: Dict[str, Set[str]],
) -> bool:
    """
    H6 (informational / tiering signal):
    Detect likely "repayment route" shape in pre-liquidation swaps.

    [NOT sourced from Torres/Werner/Qin — engineering heuristic, justified by
    AMM pool-leg mechanics: collateral sold into pool (transfer_to_pool) plus
    debt asset bought from pool (transfer_from_pool) = inventory-routing signal,
    distinct from Werner-style price-manipulation sandwiches.]

    Why this exists:
      Manual validation showed many collateral-side H3 matches are not
      Werner-style price-manipulation sandwiches. Instead, the bot first swaps
      collateral into debt asset to source repayment inventory, then liquidates.
      That pattern is still an atomic liquidation arb, but should not be counted
      as primary Werner-aligned CONFIRMED by default.

    Signal definition (pre-liq pool-leg transfers only):
      - collateral appears as transfer_to_pool (collateral sold into pool), AND
      - debt asset appears as transfer_from_pool (debt received from pool).
    """
    collateral = _norm(collateral)
    debt_asset = _norm(debt_asset)
    if not collateral or not debt_asset:
        return False

    coll_equiv = resolve_token_identity(collateral)
    debt_equiv = resolve_token_identity(debt_asset)

    coll_tokens = coll_equiv & transfer_tokens
    debt_tokens = debt_equiv & transfer_tokens
    if not coll_tokens or not debt_tokens:
        return False

    collateral_sold = any("transfer_to_pool" in token_legs.get(t, set()) for t in coll_tokens)
    debt_bought = any("transfer_from_pool" in token_legs.get(t, set()) for t in debt_tokens)
    return collateral_sold and debt_bought

def _record_curve_match_leg(stats: Dict, leg: str) -> None:
    if leg == "curve_sold":
        stats["h3_curve_match_sold"] = stats.get("h3_curve_match_sold", 0) + 1
    elif leg == "curve_bought":
        stats["h3_curve_match_bought"] = stats.get("h3_curve_match_bought", 0) + 1
    elif leg == "both":
        stats["h3_curve_match_both"] = stats.get("h3_curve_match_both", 0) + 1
        stats["h3_curve_match_sold"] = stats.get("h3_curve_match_sold", 0) + 1
        stats["h3_curve_match_bought"] = stats.get("h3_curve_match_bought", 0) + 1

def decode_curve_exchange_log(log_entry: Dict) -> Optional[Tuple[int, int]]:
    """
    Decode (sold_id, bought_id) from Curve TokenExchange event data.
    """
    data = log_entry.get("data", "")
    if data.startswith("0x"):
        data = data[2:]
    if len(data) < 256:
        return None

    def _signed_256(word_hex: str) -> Optional[int]:
        try:
            val = int(word_hex, 16)
        except ValueError:
            return None
        return val - (1 << 256) if val >= (1 << 255) else val

    sold_id = _signed_256(data[0:64])
    bought_id = _signed_256(data[128:192])
    if sold_id is None or bought_id is None:
        return None
    return sold_id, bought_id

def _match_curve_coin_index(
    asset: str,
    curve_swaps: List[Dict],
) -> Tuple[bool, str, str, str, str, int, int]:
    """
    H3 Curve-only path. Resolves asset against coin indices decoded directly
    from Curve swap events via CURVE_POOL_COINS registry.

    Returns (matched, method, leg, pool_status, pool_addr, sold_id, bought_id).
    pool_addr/sold_id/bought_id are populated on a match so downstream
    diagnostics can verify the specific pool + coin-index pair used, rather
    than only the resolved asset address.
    """
    asset = _norm(asset)
    if not asset or not curve_swaps:
        return False, "failed", "", "", "", -1, -1

    equivalent_addrs = resolve_token_identity(asset)
    saw_unregistered = False

    for lg in curve_swaps:
        pool_addr = _norm(lg.get("address", ""))
        if pool_addr not in CURVE_POOL_COINS:
            saw_unregistered = True
            continue

        topic = _norm((lg.get("topics") or [""])[0])
        if topic == TOPIC_CURVE_EXCHANGE_UNDERLYING:
            coin_list = CURVE_POOL_COINS[pool_addr].get("underlying", [])
        else:
            coin_list = CURVE_POOL_COINS[pool_addr].get("coins", [])

        if not coin_list:
            saw_unregistered = True
            continue

        decoded = decode_curve_exchange_log(lg)
        if decoded is None:
            continue
        sold_id, bought_id = decoded

        legs_matched: Set[str] = set()
        if 0 <= sold_id < len(coin_list) and _norm(coin_list[sold_id]) in equivalent_addrs:
            legs_matched.add("curve_sold")
        if 0 <= bought_id < len(coin_list) and _norm(coin_list[bought_id]) in equivalent_addrs:
            legs_matched.add("curve_bought")

        if legs_matched:
            leg = "both" if len(legs_matched) == 2 else next(iter(legs_matched))
            return True, "curve_coin_index_direct", leg, "registered", pool_addr, sold_id, bought_id

    return False, "failed", "", ("unregistered" if saw_unregistered else ""), "", -1, -1

def analyze_block(
    block_data: Dict,
    stats: Dict,
    hf_index: Dict[Tuple[int, str], str],
    *,
    collect_detections: bool = True,
) -> List[Dict]:
    """
    Scan every transaction in a block for the atomic sandwich signature.
    """
    detections = []
    receipt_map = block_data.get("receipt_map", {})
    block_number = block_data.get("block_number", 0)
    window_label = (block_data.get("windows") or ["unknown"])[0]
 
    for tx in (block_data.get("transactions") or []):
        tx_hash = _norm(tx.get("hash", ""))
        receipt = receipt_map.get(tx_hash, {})
 
        status = _hex_to_int(receipt.get("status", "0x0"))
        if status != 1:
            continue
 
        # ── H2: liquidation event present ──────────────────────────
        liq_result = find_liquidation_log(receipt)
        if liq_result is None:
            continue
        liq_data, protocol, liq_log_index = liq_result
        h2 = True
 
        # ── H1: swap event present anywhere ──────────────────────────
        swap_logs = find_swap_logs(receipt)
        h1 = len(swap_logs) > 0
        if not h1:
            stats["rejected_no_swap"] = stats.get("rejected_no_swap", 0) + 1
            continue
 
        stats["candidates_with_swap_and_liq"] = stats.get("candidates_with_swap_and_liq", 0) + 1
 
        # ── H4: at least one swap occurs BEFORE the liquidation ──────
        pre_liq_swaps = swap_logs_before(swap_logs, liq_log_index)
        h4 = len(pre_liq_swaps) > 0
        if not h4:
            stats["rejected_swap_after_liq_only"] = (
                stats.get("rejected_swap_after_liq_only", 0) + 1
            )
            continue

        has_pre_liq_curve = any(
            _norm(lg.get("topics", [""])[0]) in CURVE_SWAP_TOPICS for lg in pre_liq_swaps
        )

        if has_pre_liq_curve:
            stats["pre_liq_curve_swap_candidates"] += 1

        # ── H3: Curve coin-index direct decode (Curve swaps only) ──
        collateral = _norm(liq_data.get("collateral", ""))
        debt_asset = _norm(liq_data.get("debt_asset", ""))
        pre_liq_swap_indices = [
            _hex_to_int(lg["logIndex"]) for lg in pre_liq_swaps
            if lg.get("logIndex") is not None
        ]
        # [RESTORED-BASE EDIT] informational only — does not affect h3/h4/tier
        oracle_pool_type = _oracle_pool_type_informational(protocol, pre_liq_swaps)

        # Split Curve vs non-Curve swaps
        curve_pre_liq_swaps = [
            lg for lg in pre_liq_swaps
            if _norm((lg.get("topics") or [""])[0]) in CURVE_SWAP_TOPICS
        ]
        noncurve_pre_liq_swaps = [
            lg for lg in pre_liq_swaps
            if _norm((lg.get("topics") or [""])[0]) not in CURVE_SWAP_TOPICS
        ]

        # Get Transfer info for non-Curve swaps only
        transfer_tokens_pre, token_legs = _pool_swap_transfer_info(
            receipt,
            noncurve_pre_liq_swaps,
            log_index_max=liq_log_index,
        )

        h3 = False
        h3_method = "failed"
        h3_matched_side = ""
        h3_pool_match_leg = ""
        h3_curve_pool_address = ""
        h3_curve_sold_id = -1
        h3_curve_bought_id = -1
        saw_unregistered_curve_pool = False
        matched_curve = False

        # ── Curve path: direct coin-index decoding ──
        if curve_pre_liq_swaps and collateral:
            matched, method, leg, pool_status, pool_addr, sold_id, bought_id = _match_curve_coin_index(
                collateral, curve_pre_liq_swaps
            )
            if pool_status == "unregistered":
                saw_unregistered_curve_pool = True
            if matched:
                matched_curve = True
                h3 = True
                h3_method = method
                h3_matched_side = "collateral"
                h3_pool_match_leg = leg
                h3_curve_pool_address = pool_addr
                h3_curve_sold_id = sold_id
                h3_curve_bought_id = bought_id

        if not h3 and curve_pre_liq_swaps and debt_asset and protocol in ("Aave_V1", "Aave_V2"):
            matched, method, leg, pool_status, pool_addr, sold_id, bought_id = _match_curve_coin_index(
                debt_asset, curve_pre_liq_swaps
            )
            if pool_status == "unregistered":
                saw_unregistered_curve_pool = True
            if matched:
                matched_curve = True
                h3 = True
                h3_method = method
                h3_matched_side = "debt_asset"
                h3_pool_match_leg = leg
                h3_curve_pool_address = pool_addr
                h3_curve_sold_id = sold_id
                h3_curve_bought_id = bought_id

        # ── Non-Curve path: pool-address Transfer matching ──
        if not h3 and collateral:
            matched, method, pool_leg = _match_asset_in_swap_transfers(
                collateral, transfer_tokens_pre, token_legs
            )
            if matched:
                h3 = True
                if not matched_curve:
                    h3_method = method
                h3_matched_side = "collateral"
                h3_pool_match_leg = pool_leg

        if not h3 and debt_asset and protocol in ("Aave_V1", "Aave_V2"):
            matched, method, pool_leg = _match_asset_in_swap_transfers(
                debt_asset, transfer_tokens_pre, token_legs
            )
            if matched:
                h3 = True
                if not matched_curve:
                    h3_method = (
                        "debt_asset_direct" if method == "direct"
                        else "debt_asset_wrapper_resolved"
                    )
                h3_matched_side = "debt_asset"
                h3_pool_match_leg = pool_leg

        if not h3:
            stats["h3_failed"] = stats.get("h3_failed", 0) + 1
            if saw_unregistered_curve_pool:
                stats["h3_failed_unregistered_curve_pool"] = (
                    stats.get("h3_failed_unregistered_curve_pool", 0) + 1
                )
            continue

        # Increment stats - prefer Curve method if matched
        if matched_curve:
            stats["h3_method_curve_coin_index_direct"] = stats.get("h3_method_curve_coin_index_direct", 0) + 1
        else:
            stats[f"h3_method_{h3_method}"] = stats.get(f"h3_method_{h3_method}", 0) + 1

        stats[f"h3_matched_side_{h3_matched_side}"] = (
            stats.get(f"h3_matched_side_{h3_matched_side}", 0) + 1
        )
        if h3_method == "curve_coin_index_direct":
            _record_curve_match_leg(stats, h3_pool_match_leg)
        else:
            _record_pool_match_leg(stats, h3_pool_match_leg)

        # ── H5: round-trip buyback ──────────────────────────────────
        transfer_tokens_post = get_transfer_token_addresses_in_range(
            receipt, log_index_min=liq_log_index, log_index_max=None
        )
        equivalent_addrs = resolve_token_identity(collateral) if collateral else set()
        h5 = bool(equivalent_addrs & transfer_tokens_post)

        # ── H6: repayment-route signal ──────────────────────────────
        h6_repayment_route = _detect_repayment_route_signal(
            collateral, debt_asset, transfer_tokens_pre, token_legs
        )

        # ── Informational: flash loan presence ──────────────────────
        has_fl, fl_provider = find_flashloan_info(receipt)

        gas_price = get_effective_gas_price(tx, receipt)
        borrower = _norm(liq_data.get("borrower", ""))

        # ── H7: not already liquidatable at B_{i-1} ─────────────────
        # Forced atomic sandwich requires the pre-liq swap to manufacture
        # the opportunity. FRONT_RUNNING (HF already < 1 at B_{i-1}) is
        # opportunistic liquidation and is rejected. BACK_RUNNING kept.
        # NOT_IN_INDEX / missing borrower kept (same soft-keep policy as
        # the former filter_2PA_by_health.py post-pass).
        if not borrower:
            hf_classification = "MISSING_BORROWER"
        else:
            hf_classification = hf_index.get(
                (int(block_number), borrower), "NOT_IN_INDEX"
            )

        h7 = hf_classification != "FRONT_RUNNING"
        if not h7:
            stats["rejected_front_running_hf"] = (
                stats.get("rejected_front_running_hf", 0) + 1
            )
            continue

        if hf_classification == "BACK_RUNNING":
            stats["kept_back_running_hf"] = stats.get("kept_back_running_hf", 0) + 1
        else:
            stats["kept_not_in_index_hf"] = stats.get("kept_not_in_index_hf", 0) + 1

        # ── Tier assignment ──────────────────────────────────────────
        if h6_repayment_route:
            tier = "SUSPECTED"
            suspected_reason = "repayment_route_signal"
        else:
            tier = "CONFIRMED"
            suspected_reason = ""

        if has_pre_liq_curve and tier == "CONFIRMED":
            stats["confirmed_with_pre_liq_curve_swap"] = (
                stats.get("confirmed_with_pre_liq_curve_swap", 0) + 1
            )
        elif has_pre_liq_curve and tier == "SUSPECTED":
            stats["suspected_with_pre_liq_curve_swap"] = (
                stats.get("suspected_with_pre_liq_curve_swap", 0) + 1
            )

        if not collect_detections:
            if tier == "CONFIRMED":
                stats["confirmed"] = stats.get("confirmed", 0) + 1
            else:
                stats["suspected"] = stats.get("suspected", 0) + 1
                stats[f"suspected_reason_{suspected_reason}"] = (
                    stats.get(f"suspected_reason_{suspected_reason}", 0) + 1
                )
            continue

        attack_id = f"P2A_{block_number}_{tx_hash[:8]}"

        detection = {
            "attack_id":        attack_id,
            "pattern":          "ATOMIC_LIQUIDATION_SANDWICH",
            "label":            1,
            "tier":             tier,
            "attack_tx":        tx_hash,
            "victim_tx":        tx_hash,
            "block":            block_number,
            "attacker":         _norm(tx.get("from", "")),
            "borrower":         borrower,
            "protocol":         protocol,
            "window":           window_label,
            "collateral_asset": collateral,
            "debt_asset":       debt_asset,
            "gas_price":        gas_price,
            "hf_classification": hf_classification,
            "heuristics": {
                "H1_swap_event":            h1,
                "H2_liq_event":             h2,
                "H3_collateral_in_swap":    h3,
                "H3_method":                h3_method,
                "h3_matched_side":          h3_matched_side,
                "h3_pool_match_leg":        h3_pool_match_leg,
                "h3_curve_pool_address":    h3_curve_pool_address,
                "h3_curve_sold_id":         h3_curve_sold_id,
                "h3_curve_bought_id":       h3_curve_bought_id,
                "H4_swap_before_liq":       h4,
                "H5_roundtrip_buyback":     h5,
                "H6_repayment_route_signal": h6_repayment_route,
                "H7_not_already_liquidatable": h7,
                "h7_hf_classification":     hf_classification,
                "suspected_reason":         suspected_reason,
                "liq_log_index":            liq_log_index,
                "pre_liq_swap_log_indices": pre_liq_swap_indices,
                "has_flash_loan_event":     has_fl,
                "flash_loan_provider":      fl_provider,
                "single_tx_atomic":         True,
                # [RESTORED-BASE EDIT] informational only, ported from later revision
                "h_oracle_pool_type_informational": oracle_pool_type,
            },
        }

        detections.append(detection)
        if tier == "CONFIRMED":
            stats["confirmed"] = stats.get("confirmed", 0) + 1
        else:
            stats["suspected"] = stats.get("suspected", 0) + 1
            stats[f"suspected_reason_{suspected_reason}"] = (
                stats.get(f"suspected_reason_{suspected_reason}", 0) + 1
            )
        # [RESTORED-BASE EDIT] informational tally, no gating effect
        stats[f"oracle_pool_type_{oracle_pool_type}"] = (
            stats.get(f"oracle_pool_type_{oracle_pool_type}", 0) + 1
        )

    return detections


# ─────────────────────────────────────────────────────────────
# MAIN DETECTION RUNNER
# ─────────────────────────────────────────────────────────────

def run():
    t_start = datetime.now()
    log.info("=" * 70)
    log.info("Detector 2A — ATOMIC_LIQUIDATION_SANDWICH")
    log.info(f"  Blocks dir : {BLOCKS_DIR}")
    log.info(f"  Blocks zip : {BLOCKS_ZIP}")
    log.info(f"  HF file    : {S2_5_HF_FILE}")
    log.info(f"  Output     : {OUTPUT_FILE}")
    log.info("=" * 70)

    store = get_block_store()
    if not store.blocks_dir and not store.zip_path:
        log.error("No block source available — extract blocks/ or provide blocks.zip")
        sys.exit(1)

    hf_index = load_health_factor_index(S2_5_HF_FILE)
    if not hf_index:
        log.error("Health factor index empty — run phase2_5 / health_factor.py first")
        sys.exit(1)

    all_block_numbers = get_all_block_numbers()
    log.info(f"Total blocks available: {len(all_block_numbers):,}")

    # Candidate blocks from Script 1 — blocks with confirmed liquidation events.
    # Adjacent blocks are not scanned (atomic sandwich is single-tx only).
    candidate_blocks = load_candidate_block_numbers()
    log.info(f"Candidate blocks to scan: {len(candidate_blocks):,}")

    if len(candidate_blocks) == 0:
        log.error("No candidate blocks found. Run phase1_event_collector.py first.")
        sys.exit(1)

    # ── Pre-run diagnostic ──────────────────────────────────────────
    log.info("[Diagnostic] Checking receipt log presence on first 20 candidates...")
    receipts_with_logs, checked = 0, 0
    for bn in candidate_blocks[:20]:
        bd = load_block(bn)
        if not bd:
            continue
        for receipt in bd.get("receipt_map", {}).values():
            if receipt.get("logs"):
                receipts_with_logs += 1
            checked += 1
    if checked > 0:
        log.info(
            f"  Receipt logs present in {receipts_with_logs}/{checked} "
            f"txs ({receipts_with_logs/checked*100:.1f}%)"
        )

    # ── Run detection (pool-address H3 matching) ───────────────────────
    detections: List[Dict] = []
    stats = _new_block_stats()
    stats.update({
        "candidate_blocks_processed": 0,
        "suspected":                  0,
        "h3_match_mode":              "pool_address",
    })

    total = len(candidate_blocks)
    for i, bn in enumerate(candidate_blocks):
        if i % 1000 == 0:
            pct = i / total * 100
            log.info(
                f"  Progress: {i:,}/{total:,} ({pct:.1f}%) | "
                f"confirmed={stats['confirmed']:,} suspected={stats['suspected']:,} "
                f"h3_failed={stats['h3_failed']:,} "
                f"rejected_FR_hf={stats.get('rejected_front_running_hf', 0):,}"
            )

        bd = load_block(bn)
        if not bd:
            continue

        stats["candidate_blocks_processed"] += 1
        new_detections = analyze_block(
            bd, stats, hf_index, collect_detections=True
        )
        detections.extend(new_detections)

    # ── Save results ─────────────────────────────────────────────────
    log.info(f"\nDetection complete.")
    log.info(f"  CONFIRMED : {stats['confirmed']:,}")
    log.info(f"  SUSPECTED : {stats['suspected']:,}")
    log.info(f"  Rejected FRONT_RUNNING (H7): {stats.get('rejected_front_running_hf', 0):,}")
    log.info(f"  Kept BACK_RUNNING (H7)     : {stats.get('kept_back_running_hf', 0):,}")
    log.info(f"  Kept NOT_IN_INDEX (H7)     : {stats.get('kept_not_in_index_hf', 0):,}")
    log.info(f"  Total     : {len(detections):,}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(detections, f, indent=2)
    log.info(f"  Written   : {OUTPUT_FILE}")

    elapsed = (datetime.now() - t_start).total_seconds()
    h, m, s = int(elapsed // 3600), int((elapsed % 3600) // 60), int(elapsed % 60)
    stats.update({
        "total_detections": len(detections),
        "runtime":          f"{h}h {m}m {s}s",
        "completed_at":     datetime.now().isoformat(),
        "candidate_blocks": len(candidate_blocks),
    })
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    log.info(f"  Stats     : {STATS_FILE}")

    # ── Post-run validation: protocol, H3 method, matched-side distribution ──
    if detections:
        by_protocol = defaultdict(int)
        by_h3_method = defaultdict(int)
        by_h3_side = defaultdict(int)
        by_suspected_reason = defaultdict(int)
        by_h5 = {"roundtrip": 0, "hold": 0}
        for d in detections:
            by_protocol[d["protocol"]] += 1
            by_h3_method[d["heuristics"]["H3_method"]] += 1
            by_h3_side[d["heuristics"]["h3_matched_side"]] += 1
            if d["tier"] == "SUSPECTED":
                reason = d["heuristics"].get("suspected_reason", "")
                by_suspected_reason[reason or "unspecified"] += 1
            if d["heuristics"].get("H5_roundtrip_buyback"):
                by_h5["roundtrip"] += 1
            else:
                by_h5["hold"] += 1
        stats["detections_by_protocol"] = dict(by_protocol)
        stats["detections_by_h3_method"] = dict(by_h3_method)
        stats["detections_by_h3_matched_side"] = dict(by_h3_side)
        stats["detections_by_suspected_reason"] = dict(by_suspected_reason)
        stats["detections_by_h5_roundtrip"] = by_h5
        stats["h3_pool_match_method"] = {
            "transfer_to_pool":   stats.get("h3_pool_match_transfer_to_pool", 0),
            "transfer_from_pool": stats.get("h3_pool_match_transfer_from_pool", 0),
            "both_legs":          stats.get("h3_pool_match_both_legs", 0),
        }
        curve_cands = stats.get("pre_liq_curve_swap_candidates", 0)
        curve_conf = stats.get("confirmed_with_pre_liq_curve_swap", 0)
        stats["curve_pre_liq_diagnostic"] = {
            "candidates_with_curve_pre_liq_swap": curve_cands,
            "confirmed_with_curve_pre_liq_swap":  curve_conf,
            "curve_confirmation_rate": (
                round(curve_conf / curve_cands, 4) if curve_cands else None
            ),
        }
        curve_flag = ""
        if curve_cands >= 10 and curve_conf <= max(1, int(curve_cands * 0.05)):
            curve_flag = (
                "\n[FLAG] Curve pre-liq swap detections near-zero — pool-address H3 "
                "may be too strict for Curve (zap/wrapper routing). Document for "
                "possible carve-out; do not fix preemptively."
            )
        log.info(
            f"\n[Validation] Detections by protocol:       {dict(by_protocol)}\n"
            f"[Validation] H3 resolution method:         {dict(by_h3_method)}\n"
            f"[Validation] H3 matched side:              {dict(by_h3_side)}\n"
            f"[Validation] SUSPECTED reasons:            {dict(by_suspected_reason)}\n"
            f"[Validation] H3 pool match legs:          {stats['h3_pool_match_method']}\n"
            f"[Validation] H5 round-trip vs hold:        {by_h5}\n"
            f"[Validation] Curve pre-liq candidates:   {curve_cands:,} | "
            f"confirmed: {curve_conf:,}"
            f"{curve_flag}"
        )
        by_tier = defaultdict(int)
        by_protocol_confirmed = defaultdict(int)
        by_protocol_suspected = defaultdict(int)
        for d in detections:
            by_tier[d["tier"]] += 1
            if d["tier"] == "CONFIRMED":
                by_protocol_confirmed[d["protocol"]] += 1
            else:
                by_protocol_suspected[d["protocol"]] += 1

        stats["detections_by_tier"] = dict(by_tier)
        stats["detections_by_protocol_confirmed"] = dict(by_protocol_confirmed)
        stats["detections_by_protocol_suspected"] = dict(by_protocol_suspected)
        # Re-save stats with post-run breakdown keys
        with open(STATS_FILE, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

    log.info("=" * 70)
    log.info(f"Done in {h}h {m}m {s}s")
    log.info("=" * 70)
    store.close()


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Detector 2A — Atomic Liquidation Sandwich")
    p.add_argument("--blocks", type=str, default=BLOCKS_DIR)
    p.add_argument("--output", type=str, default=OUTPUT_DIR)
    args = p.parse_args()

    if args.blocks != BLOCKS_DIR:
        BLOCKS_DIR = args.blocks
    if args.output != OUTPUT_DIR:
        OUTPUT_DIR  = args.output
        OUTPUT_FILE = os.path.join(OUTPUT_DIR, "p2a_atomic_sandwich.json")
        STATS_FILE  = os.path.join(OUTPUT_DIR, "p2a_atomic_sandwich_stats.json")
        LOG_FILE    = os.path.join(OUTPUT_DIR, "p2a_atomic_sandwich.log")

    run()