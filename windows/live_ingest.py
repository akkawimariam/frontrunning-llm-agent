"""
live_ingest.py
==============
Phase 4, Stage 1: builds classify_tool-ready windows from LIVE Ethereum
blocks, per the architecture doc's Stage 1 design (never implemented
until now -- Phases 1-3 all worked from pre-built, labeled windows).

DESIGN (per architecture_plan.docx + later chat refinement):
  1. Pull recent blocks CHEAPLY first (full_transactions=False -- lean
     bodies from eth_getBlock: hash/from/to/input/gas/gasPrice/nonce/
     value/index, 1 RPC per block, no per-tx receipt enrichment).
  2. Filter to "interesting" transactions using SELECTOR/PATTERN
     matching (Option B from the architecture discussion), not a fixed
     contract-address allowlist (Option C) -- catches new/unlisted
     contracts doing NFT/DEX/liquidation-shaped things, at the cost of
     the model never seeing anything outside its 8 trained labels
     regardless (a known, accepted limitation, not new here).
  3. ONLY enrich survivors (receipt-only when lean bodies exist -- 1 RPC
     each for eth_getTransactionReceipt; falls back to
     fetch_transaction_by_hash -- 2 RPCs -- if body incomplete). This is
     the expensive step chain_tool.py's own docstring flagged as a
     real throughput risk if applied to every transaction in a block
     un-filtered (100-300+ txs/block on a busy block).
  4. Assemble a window dict shaped for classify_tool.classify_window():
     a "transactions" list, NO "label" key (live data has no ground
     truth -- this is the field classify_tool's live_mode=True path was
     built for, and until now, never actually exercised end-to-end).

FALLBACK NOTED, NOT IMPLEMENTED HERE: if selector-based filtering proves
too expensive/noisy at real throughput, Option C (fixed contract-address
allowlist) remains available as a documented contingency -- see
architecture_plan.docx Layer 1. This script implements Option B only.

SELECTOR LIST: the specific 4-byte function selectors below are a
STARTING SET covering common ERC-721/1155 mint/transfer, Seaport-style
marketplace fulfillment, and common DEX swap functions -- NOT
exhaustive, and NOT verified against your actual labeled dataset's
real transaction shapes (that verification is a needed follow-up, not
done in this script -- see the TODO in build_selector_filter()).
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import sys
import time
from typing import List, Dict, Optional

import chain_tool


# ---------------------------------------------------------------------------
# Selector-based filter -- Option B from the architecture discussion.
#
# HISTORY
# -------
# 2026-08-19: first rebuild from a 100-window / 140-hash sample
# (audit_selectors.py). Fixed the original "guessed DEX/NFT" list that
# matched almost all ordinary traffic (queue depth exploded). That
# sample-based list was dominated by NFT/oracle/opaque-bot selectors
# and MISSED common Uniswap/0x outer calls on L0/L1 role hashes.
#
# 2026-08-26: full-corpus rebuild (audit_role_selectors.py) over
# train+val+test non-benign windows (n=13232). Measured attacker
# coverage under the Aug-19 list: L1=0.7%, L0=17.8%, L5=100% (L5 was
# already covered by 659dd2b4 — historical-replay L5 misses are NOT a
# Stage-1 selector gap). Added every missing selector that appears on
# labeled attacker/victim/profit/oracle roles with frequency backing
# (count>=30 globally, plus named DEX/aggregator selectors with
# count>=5 that show up on L0/L1). Deliberately EXCLUDES bare ERC-20
# management (a9059cbb / 095ea7b3 / 23b872dd) even when rare in roles —
# those match nearly every block and recreated the Aug queue blow-up.
#
# Artifacts: SELECTOR_AUDIT_FULL_CORPUS.txt, selector_audit_full_corpus.json
#
# CONFIDENCE NOTE: leading-zero / undecoded bot selectors are kept when
# they are frequent on real labeled attacker/profit legs. Publish-bar /
# referential gates still demote empty-token Insertion FPs.
# ---------------------------------------------------------------------------

# 4-byte function selectors (first 4 bytes of keccak256(function signature)),
# lowercase hex, NO "0x" prefix -- matched against the first 8 hex chars
# (after "0x") of each transaction's "input" field.
KNOWN_SELECTORS = {
    # ----- NFT / marketplace (L3/L4; also some shared A+V) -----
    # Wyvern atomicMatch_ — dominant L3/L4 role selector (n≈4742 corpus).
    "ab834bab": "L3/L4_shared_A+V_wyvern_atomicMatch_",
    # Seaport/NFT fulfill-style — L3/L4 (n≈3000).
    "efef39a1": "L3/L4_shared_A+V_nft_fulfill",
    # L5 auction outer — covers 100% of labeled L5 attackers (n≈884).
    "659dd2b4": "L5_auction_shared_A+V",

    # ----- Oracle (L6) -----
    "c9807539": "L6_oracle_role_c9807539",  # n≈1892
    "202ee0ed": "L6_oracle_role_202ee0ed",  # n=108

    # ----- Displacement L0 (attacker / victim) -----
    "616fa329": "L0_attacker_616fa329",  # n=1162
    "aacaaf88": "L0_victim_aacaaf88",  # n=1506
    "9e3c03b1": "L0_attacker_9e3c03b1",  # n=128
    "6a761202": "L0_victim_6a761202",  # n=122
    "5f575529": "L0_attacker+agg_5f575529",  # n=49
    "00000003": "L0_attacker_opaque_00000003",  # n=96
    "0000001d": "L0_attacker_opaque_0000001d",  # n=49

    # ----- Insertion L1 — Uniswap V2 / V3 / 0x (mostly victim outer) -----
    "7ff36ab5": "L1_victim_uniV2_swapExactETHForTokens",  # n=1412
    "38ed1739": "L1_victim_uniV2_swapExactTokensForTokens",  # n=326
    "fb3bdb41": "L1_victim_uniV2_swapETHForExactTokens",  # n=144
    "18cbafe5": "L0/L1_uniV2_swapExactTokensForETH",  # n=29
    "8803dbee": "L1_victim_uniV2_swapTokensForExactTokens",  # n=34
    "b6f9de95": "L0/L1_uniV2_swapExactETHForTokensSupportingFee",  # n=10
    "5c11d795": "L0/L1_uniV2_swapExactTokensForTokensSupportingFee",  # n=8
    "414bf389": "L0_victim_uniV3_exactInputSingle",  # n=87
    "c04b8d59": "L0_victim_uniV3_exactInput",  # n=12
    "5161b966": "L0_0x_transformERC20_style",  # n=7 (confirmed live miss)
    "2e95b6c8": "L0_1inch_unoswap",  # n=28
    "7c025200": "L0_agg_7c025200",  # n=25
    "f39b5b9b": "L1_victim_f39b5b9b",  # n=102

    # ----- Insertion L1 — attacker / profit bot outers (undecoded) -----
    "7ce29142": "L1_attacker_7ce29142",  # n=207
    "cfa5d34d": "L1_attacker_cfa5d34d",  # n=120
    "c21e369a": "L1_attacker_c21e369a",  # n=104
    "403355d3": "L1_attacker_403355d3",  # n=87
    "7394b848": "L1_attacker_7394b848",  # n=84
    "771685ed": "L1_attacker_771685ed",  # n=82
    "7b0b4266": "L1_attacker_7b0b4266",  # n=80
    "34bdcb23": "L1_attacker_34bdcb23",  # n=65
    "85d07c9d": "L1_attacker_85d07c9d",  # n=54
    "1b1201b4": "L1_attacker_1b1201b4",  # n=47
    "489c6d7f": "L1_profit_489c6d7f",  # n=234
    "bea175cb": "L1_profit_bea175cb",  # n=172
    "39efcd87": "L1_profit_39efcd87",  # n=128
    "3b081a82": "L1_profit_3b081a82",  # n=123
    "dc4420b3": "L1_profit_dc4420b3",  # n=105
    "3f8499cf": "L1_profit_3f8499cf",  # n=82
    "da15c3b6": "L1_profit_da15c3b6",  # n=78
    "7f91a53b": "L1_profit_7f91a53b",  # n=59
    "7623db7a": "L1_profit_7623db7a",  # n=56
    "0dfcb698": "L1_profit_0dfcb698",  # n=53
    "dc42f971": "L1_profit_dc42f971",  # n=48
    "0000002e": "L1_attacker_opaque_0000002e",  # n=109
    "00000022": "L1_profit_opaque_00000022",  # n=109
    "00000004": "L1_attacker_opaque_00000004",  # n=86

    # ----- Suppression L2 -----
    "93e84cd9": "L2_attacker_93e84cd9",  # n=507
    "a4e62fc3": "L2_attacker_a4e62fc3",  # n=410 (kept from Aug-19)
    "b1e29c40": "L2_attacker_b1e29c40",  # n=208
    "3022510e": "L2_attacker_3022510e",  # n=109
    "27055835": "L2_attacker_27055835",  # n=103
    "8beb2149": "L2_attacker_8beb2149",  # n=75
    "2de9c013": "L2_attacker_2de9c013",  # n=63

    # ----- L6/L7 opaque / shared attacker (prior + corpus) -----
    "69277b67": "L6/L7_attacker_69277b67",  # n=247
    "2a403822": "attacker_2a403822",  # n=566
    "0000004d": "L6/L7_attacker_opaque_0000004d",  # n=414
    "0000009b": "L6/L7_attacker_opaque_0000009b",  # n=97
    "00000001": "opaque_00000001",  # n=46
    "0b0e2d18": "role_0b0e2d18",  # n=45
    "14d2d884": "role_14d2d884",  # n=36
    "35f79b72": "role_35f79b72",  # n=36
    "90c34ee7": "role_90c34ee7",  # n=36
    "9e754622": "role_9e754622",  # n=36
    "aa94f177": "role_aa94f177",  # n=36
    "3ecc7534": "role_3ecc7534",  # n=34
    "e422533b": "role_e422533b",  # n=33
    "7d17ff3d": "role_7d17ff3d",  # n=33
    "a78c3caf": "role_a78c3caf",  # n=32
    "c7d7f897": "role_c7d7f897",  # n=30
    "8b9d7cd3": "role_8b9d7cd3",  # n=30
    "891407c0": "role_891407c0",  # n=30

    # ----- Opaque leading-zero (Aug-19; still frequent on roles) -----
    # 2026-08-25: briefly demoted 00000000; restored after 0-window pilot.
    "00000000": "opaque_00000000",  # n=972
    "00000052": "opaque_00000052",  # n=934
    "00000034": "opaque_00000034",  # n=93
    "00160314": "opaque_00160314",  # n=2 (kept; rare but prior audit)
}


def extract_selector(input_hex: Optional[str]) -> Optional[str]:
    """Extracts the 4-byte function selector (8 hex chars, lowercase, no
    0x) from a transaction's input field. Returns None for plain ETH
    transfers (empty/short input) or malformed input."""
    if not input_hex or not isinstance(input_hex, str):
        return None
    s = input_hex.strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    if len(s) < 8:
        return None
    return s[:8]


def is_interesting_transaction(tx: Dict) -> bool:
    """Cheap, selector-based relevance check -- Stage 1's filter,
    applied to the CHEAP (unenriched) transaction shape
    (hash/from/to/input only) BEFORE paying for full enrichment.
    """
    selector = extract_selector(tx.get("input"))
    if selector is None:
        return False
    return selector in KNOWN_SELECTORS


def build_live_window(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    max_transactions: int = 30,
    *,
    tip_first: bool = True,
) -> Optional[Dict]:
    """Build a classify-ready live window from cheap block-range results.

    tip_first=True (default): only classify when the tip block participates
    in an evidence-backed candidate (see live_proximity_window). Pass
    tip_first=False only for A/B debug against the older trigger.
    """
    try:
        import live_proximity_window

        return live_proximity_window.build_training_like_live_window(
            block_range_results,
            rpc_url=rpc_url,
            max_interesting=max_transactions,
            tip_first=tip_first,
        )
    except Exception as e:
        print(
            f"[live_ingest] proximity builder failed ({type(e).__name__}: {e}); "
            f"falling back to legacy selector bag"
        )
        return _build_live_window_legacy_bag(
            block_range_results, rpc_url=rpc_url, max_transactions=max_transactions
        )


def _build_live_window_legacy_bag(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    max_transactions: int = 30,
) -> Optional[Dict]:
    """Legacy: enrich all selector hits in the range (pre-proximity path)."""
    interesting_raw = []
    for block in block_range_results:
        for tx in block.get("transactions", []):
            if is_interesting_transaction(tx):
                interesting_raw.append(tx)

    if not interesting_raw:
        return None

    if len(interesting_raw) > max_transactions:
        print(f"[live_ingest] WARNING: {len(interesting_raw)} interesting "
              f"transactions found, capping to first {max_transactions} "
              f"(selector filter may be too broad for real throughput -- "
              f"worth revisiting if this happens often).")
        interesting_raw = interesting_raw[:max_transactions]

    enriched_list = chain_tool.enrich_transactions_from_bodies(
        interesting_raw, rpc_url=rpc_url
    )
    enriched_transactions = [t for t in enriched_list if t is not None]

    if not enriched_transactions:
        return None

    return {"transactions": enriched_transactions}


def ingest_next_window(rpc_url: Optional[str] = None, lookback_blocks: int = 3) -> Optional[Dict]:
    """One full Stage 1 cycle: fetch the last `lookback_blocks` blocks
    (matching the max-3-prev-block anchoring the classifier was trained
    on -- see architecture_plan.docx Layer 4), filter, enrich, and
    return a live window ready for classify_tool.classify_window(...,
    live_mode=True).

    NOTE: this fetches a FRESH block range relative to the CURRENT
    chain head each call (via chain_tool's fetch_next_block/
    fetch_block_range internal state) -- calling this repeatedly in a
    loop naturally advances forward through the chain. See
    chain_tool.reset_lookahead_state() if this needs to be reset
    between independent uses (e.g. if mixed with replay-mode
    investigations in the same process).
    """
    head_block = chain_tool.fetch_next_block(rpc_url=rpc_url, full_transactions=False)
    if head_block is None:
        print("[live_ingest] Failed to fetch current chain head -- skipping this cycle.")
        return None

    head_num = head_block["block_number"]
    start = max(0, head_num - lookback_blocks + 1)
    block_range_results = chain_tool.fetch_block_range(
        start, head_num, rpc_url=rpc_url, full_transactions=False
    )
    # Include the already-fetched head block's transactions too (avoid
    # re-fetching it) -- fetch_block_range's own range already includes
    # head_num, so head_block itself is redundant with the last element
    # of block_range_results; safe to just use block_range_results alone.

    window = build_live_window(block_range_results, rpc_url=rpc_url)
    if window is None:
        print(f"[live_ingest] Blocks {start}-{head_num}: no selector-matched "
              f"transactions found (expected outcome for most block ranges).")
        return None

    print(f"[live_ingest] Blocks {start}-{head_num}: built a window with "
          f"{len(window['transactions'])} transactions.")
    return window


if __name__ == "__main__":
    # Smoke test: python live_ingest.py <rpc_url> [n_cycles]
    # Runs N cycles of ingest_next_window(), printing what it finds each
    # time -- confirms the filtering + enrichment pipeline works against
    # your real RPC endpoint before wiring it into the full orchestrator
    # loop. Each cycle naturally advances to new blocks (chain_tool's
    # internal lookahead state moves forward).
    if len(sys.argv) not in (2, 3):
        print("Usage: python live_ingest.py <rpc_url> [n_cycles]")
        sys.exit(1)

    rpc_url_arg = sys.argv[1]
    n_cycles = int(sys.argv[2]) if len(sys.argv) == 3 else 5

    chain_tool.reset_lookahead_state()

    windows_found = 0
    for i in range(n_cycles):
        print(f"\n--- Cycle {i + 1}/{n_cycles} ---")
        window = ingest_next_window(rpc_url=rpc_url_arg, lookback_blocks=3)
        if window is not None:
            windows_found += 1
            print(f"  First transaction hash: {window['transactions'][0].get('hash')}")
            print(f"  Token transfers on first tx: "
                  f"{len(window['transactions'][0].get('token_transfers', []))}")
        time.sleep(1)  # small pause between cycles, polite to the RPC endpoint

    print(f"\n=== Smoke test complete: {windows_found}/{n_cycles} cycles produced a window ===")