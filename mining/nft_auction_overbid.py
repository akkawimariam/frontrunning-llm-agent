#!/usr/bin/env python3
"""
only_auction_detector.py — Nouns Auction Attack Detector (Combined)
=====================================================================
Detects TWO distinct auction attack patterns on Nouns DAO and Lil Nouns:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PATTERN 1: BID TIEBREAK DISPLACEMENT (NFT_AUCTION_TIEBREAK)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Attacker copies victim's exact bid amount, submits with higher gas
  to land BEFORE victim (same block or up to N+5 blocks earlier).
  Victim's tx fails because the Nouns contract enforces
  minBidIncrementPercentage: a second identical bid is below the required
  increment.

  Taxonomy: DISPLACEMENT (Torres et al. 2021, Eskandari et al. 2019)
    - Attacker before victim (H2: tx_index ordering)
    - Gas price determines winner when bids are equal (Daian et al. PGA)
    - Victim tx fails: direct consequence of attacker going first
    - H3 (input similarity) INAPPLICABLE: both encode same nounId, 100% match

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PATTERN 2: REACTIVE OVERBID / AUCTION BACKRUNNING (NFT_AUCTION_OVERBID)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Attacker monitors the mempool, observes victim's pending createBid
  for value V, then submits createBid for exactly V + (V × pct / 100)
  (the minimum winning increment per contract) on the same nounId.
  NounsDAO: pct=2%, LilNouns: pct=5% (verified on-chain). Attacker comes
  AFTER victim (same block later tx_index, or next 1-3 blocks).

  This is NOT classical displacement — victim's tx is not necessarily
  failed. Instead the victim is economically harmed: they submitted a
  valid bid but an attacker, having seen their mempool tx, immediately
  outbid them with the exact minimum increment. The victim wastes gas
  and loses the auction to a bot that never would have bid without
  seeing their pending transaction.

  Key signal: attacker_bid ≈ victim_bid + (victim_bid × pct / 100) (to within
  a small tolerance), where pct is contract-specific (2% NounsDAO, 5% LilNouns).
  A human doesn't independently compute this
  exact amount — it requires reading the victim's pending tx value.

  Taxonomy: BACKRUNNING / MEV EXTRACTION
    (distinct from displacement — victim tx may succeed but victim
    is economically displaced from winning the auction)
    - Attacker AFTER victim (same-block later index or cross-block)
    - Attacker bid = exact minimum increment above victim bid
    - Repeat pattern across auctions = systematic bot behavior

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ARCHITECTURE:
  Single pass over blocks/auction/ — both detectors run per block.
  Cross-block overbid detection uses a sliding window buffer:
  bids from the previous N blocks are kept in memory and checked
  against current block bids for the minimum-increment relationship.
  Phase 1 bid history used for prior-bid context and auction state.

CONTRACTS:
  Nouns Auction House Proxy:  0x830bd73e4184cef73443c15111a1df14e495c706
  Lil Nouns Auction Proxy:    0x55e0f7a3bb39a28bd7bcc458e04b3cf00ad3219e
  Block range: 13,070,000 – 15,537,394 (Aug 2021 – Sep 2022, pre-merge)
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json, os, sys, gc, signal, logging, argparse
from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple, Any, Deque
from datetime import datetime

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# ============================================================
# PATHS
# ============================================================
S1_DIR  = str(__import__('paths').MINING / 'nft' / "s1_events_output")
S2_DIR  = str(__import__('paths').MINING / 'nft' / "s2_blocks_output")
OUT_DIR = str(__import__('paths').MINING / 'nft' / "s3_output" / "s3_auction_output")

AUCTION_EVENTS_FILE = os.path.join(S1_DIR, "raw_events_auction.json")
BLOCKS_AUCTION_DIR  = os.path.join(S2_DIR, "blocks", "auction")

ATTACKS_JSONL   = os.path.join(OUT_DIR, "auction_attacks.jsonl")
ATTACKS_JSON    = os.path.join(OUT_DIR, "auction_attacks.json")
TIEBREAK_JSON   = os.path.join(OUT_DIR, "auction_tiebreak_attacks.json")
OVERBID_JSON    = os.path.join(OUT_DIR, "auction_overbid_attacks.json")
STATS_FILE      = os.path.join(OUT_DIR, "auction_stats.json")
CHECKPOINT_FILE = os.path.join(OUT_DIR, "auction_checkpoint.json")
LOG_FILE        = os.path.join(OUT_DIR, "auction_detector.log")

# ============================================================
# PARAMETERS
# ============================================================
# Block range
BLOCK_RANGE_START = 13_070_000
BLOCK_RANGE_END = 17_500_000

# ── Pattern 1: Tiebreak ────────────────────────────────────────
EQUAL_BID_TOLERANCE_WEI  = 1        # bids within 1 wei = tiebreak
INDEX_PROXIMITY_MAX      = 25       # tx slot gap ≤ 25 = mempool race signal
NONROUND_GAS_THRESHOLD   = 0.05    # deviation from whole-Gwei = bot fingerprint

# ── Pattern 2: Reactive overbid ───────────────────────────────
# minBidIncrementPercentage — verified on Etherscan readProxyContract (selector 0xb296024d):
#   NounsDAO  (0x830b...): 2   (uint8)
#   LilNouns  (0x55e0...): 5   (uint8)
# Both use Solidity formula: lastBid + (lastBid * pct / 100), integer division.
NOUNS_INCREMENT_PCT      = 2       # NounsDAO: 2% verified on-chain
LIL_NOUNS_INCREMENT_PCT  = 5       # LilNouns: 5% verified on-chain + empirically confirmed
                                    # across all 135 detections (0 wei deviation from 5% minimum)
OVERBID_TOLERANCE_WEI    = 1_000   # empirically derived: all 135 bots bid exact minimum
                                    # (0 wei deviation). 1000 wei = conservative headroom.
# Cross-block window: how many prior blocks to check for victim bids
OVERBID_CROSS_BLOCK_MAX  = 3       # extended to delta≤3: catches slower-reacting bots (N+2, N+3)
# Repeat attacker threshold: ≥N attacks = CONFIRMED bot behavior
OVERBID_REPEAT_MIN       = 2
TIEBREAK_CROSS_BLOCK_MAX = 3   # attacker in N-δ, victim in N, δ ∈ 1..5

# ── Reserve prices ─────────────────────────────────────────────
NOUNS_RESERVE_WEI     = 1_000_000_000_000_000_000   # 1 ETH
LIL_NOUNS_RESERVE_WEI = 150_000_000_000_000_000     # 0.15 ETH

CHECKPOINT_EVERY = 1_000
PROGRESS_EVERY   = 500
GC_EVERY         = 2_000

# ============================================================
# CONTRACTS & SELECTORS
# ============================================================
NOUNS_PROXY     = "0x830bd73e4184cef73443c15111a1df14e495c706"
NOUNS_NFT       = "0x9c8ff314c9bc7f6e59a9d9225fb22946427edc03"
LIL_NOUNS_PROXY = "0x55e0f7a3bb39a28bd7bcc458e04b3cf00ad3219e"
LIL_NOUNS_NFT   = "0x4b10701bfd7bfedc47d50562b76b436fbb5bdb3b"

ALL_PROXIES: Dict[str, str] = {
    NOUNS_PROXY:     "NounsDAO",
    LIL_NOUNS_PROXY: "LilNouns",
}

SEL_CREATE_BID = "659dd2b4"  # createBid(uint256)

TOPIC_AUCTION_BID = "0x1159164c56f277e6fc99c11731bd380e0347deb969b75523398734c252706ea3"
# AuctionBid(uint256 indexed nounId, address sender, uint256 value, bool extended)

# ============================================================
# LOGGING
# ============================================================
os.makedirs(OUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ============================================================
# UTILITIES
# ============================================================
def _hex_to_int(val: Any) -> int:
    if val is None or val in ("", "0x"): return 0
    if isinstance(val, int): return val
    try:
        s = str(val).strip().lower()
        return int(s, 16) if s.startswith("0x") else int(s)
    except (ValueError, TypeError):
        return 0

def _norm(addr: Any) -> str:
    return str(addr).strip().lower() if addr else ""

def _selector(h: str) -> str:
    if not h or h in ("0x", "") or len(h) < 10: return ""
    s = h[2:] if h.startswith("0x") else h
    return s[:8].lower()

def _gas_price(tx: Dict, receipt: Dict = None) -> int:
    """effectiveGasPrice > gasPrice. maxFeePerGas excluded (declared ceiling)."""
    if receipt:
        gp = _hex_to_int(receipt.get("effectiveGasPrice", 0))
        if gp > 0: return gp
    for f in ("effectiveGasPrice", "gasPrice"):
        gp = _hex_to_int(tx.get(f, 0))
        if gp > 0: return gp
    return 0

def _failed(receipt: Dict) -> Optional[bool]:
    """
    Returns True if tx failed, False if succeeded, None if receipt missing.
    None routes the detection to SUSPECTED rather than dropping it.
    """
    if not receipt:
        return None
    return _hex_to_int(receipt.get("status", "0x1")) == 0

def _succeeded(receipt: Dict) -> bool:
    if not receipt:
        return False
    return _hex_to_int(receipt.get("status", "0x1")) == 1

def _decode_noun_id(input_hex: str) -> Optional[int]:
    if not input_hex or len(input_hex) < 74: return None
    data = input_hex[2:] if input_hex.startswith("0x") else input_hex
    if len(data) < 72: return None
    try:
        nid = int(data[8:72], 16)
        return nid if 0 <= nid <= 100_000 else None
    except ValueError:
        return None

def _is_nonround_gas(wei: int) -> bool:
    """Legacy fallback — tests a raw wei value. Use _is_nonround_priority_fee() for bid dicts."""
    if wei <= 0: return False
    gwei = wei / 1e9
    return abs(gwei - round(gwei, 0)) > NONROUND_GAS_THRESHOLD

def _is_nonround_priority_fee(bid: Dict) -> bool:
    """
    Test whether the sender chose a non-round priority fee (tip).
    Post-EIP-1559 (type 0x2): uses maxPriorityFeePerGas — the explicitly
    declared tip, unaffected by the protocol-set baseFee. This is what the
    sender actually chose. A human sets a round tip (1 Gwei, 2 Gwei). A bot
    computes it algorithmically and produces a non-round result.
    Legacy (type 0x0/0x1): baseFee does not exist, fall back to gasPrice.
    NOTE: effectiveGasPrice is NOT used here — post-EIP-1559 it is always
    non-round because baseFeePerGas is protocol-set and non-round, making
    it a useless discriminating signal.
    """
    tx = bid.get("tx", {})
    tx_type = str(tx.get("type", "0x0")).lower()
    if tx_type == "0x2":
        raw = tx.get("maxPriorityFeePerGas")
        if raw:
            wei = _hex_to_int(raw)
            if wei > 0:
                return _is_nonround_gas(wei)
    # Fallback: legacy tx or missing maxPriorityFeePerGas
    return _is_nonround_gas(bid.get("gas", 0))

def _write_json(path: str, data: Any):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    if os.path.exists(path): os.remove(path)
    os.replace(tmp, path)

def _nft_contract(auction_contract: str) -> str:
    return LIL_NOUNS_NFT if auction_contract == LIL_NOUNS_PROXY else NOUNS_NFT

def _reserve(auction_contract: str) -> int:
    return LIL_NOUNS_RESERVE_WEI if auction_contract == LIL_NOUNS_PROXY else NOUNS_RESERVE_WEI

# ============================================================
# BLOCK I/O
# ============================================================
def load_block(bn: int) -> Optional[Dict]:
    fp = os.path.join(BLOCKS_AUCTION_DIR, f"block_{bn}.json")
    if not os.path.exists(fp): return None
    try:
        with open(fp, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def enumerate_blocks() -> List[int]:
    if not os.path.isdir(BLOCKS_AUCTION_DIR):
        log.error(f"blocks/auction/ not found: {BLOCKS_AUCTION_DIR}")
        return []
    blocks = []
    for fn in os.listdir(BLOCKS_AUCTION_DIR):
        if fn.startswith("block_") and fn.endswith(".json"):
            try:
                bn = int(fn[6:-5])
                if BLOCK_RANGE_START <= bn <= BLOCK_RANGE_END:
                    blocks.append(bn)
            except ValueError:
                pass
    return sorted(blocks)

# ============================================================
# PHASE 1 BID HISTORY
# ============================================================
def build_bid_history(events_file: str) -> Dict[int, List[Dict]]:
    """nounId → sorted list of AuctionBid events (block, sender, value_wei, extended)."""
    if not os.path.exists(events_file):
        log.warning(f"Auction events not found: {events_file}")
        return {}
    try:
        events = json.load(open(events_file, encoding="utf-8"))
    except Exception as e:
        log.error(f"Failed loading auction events: {e}")
        return {}

    history: Dict[int, List[Dict]] = defaultdict(list)
    count = 0
    for ev in events:
        topics = ev.get("topics", [])
        if not topics or _norm(topics[0]) != TOPIC_AUCTION_BID.lower():
            continue
        if len(topics) < 2: continue
        try:
            nid = int(topics[1], 16)
        except (ValueError, IndexError):
            continue
        d = (ev.get("data","0x") or "0x")[2:]
        sender    = "0x" + d[24:64].lower() if len(d) >= 64 else ""
        value_wei = int(d[64:128], 16) if len(d) >= 128 else 0
        extended  = int(d[128:192], 16) == 1 if len(d) >= 192 else False
        bn = _hex_to_int(ev.get("blockNumber", 0))
        if BLOCK_RANGE_START <= bn <= BLOCK_RANGE_END:
            history[nid].append({
                "block": bn, "sender": sender,
                "value_wei": value_wei, "extended": extended,
                "tx_hash": _norm(ev.get("transactionHash", "")),
            })
            count += 1

    for nid in history:
        history[nid].sort(key=lambda x: x["block"])
    log.info(f"Bid history: {count:,} events for {len(history):,} unique Nouns/Lil Nouns")
    return dict(history)

def get_prior_bid(history: Dict[int, List[Dict]],
                  nid: int, before_block: int) -> Optional[Dict]:
    bids = [b for b in history.get(nid, []) if b["block"] < before_block]
    return max(bids, key=lambda x: x["block"]) if bids else None

# ============================================================
# BID EXTRACTION (shared by both detectors)
# ============================================================
def extract_bids(block_data: Dict, block_number: int) -> Dict[Tuple[str,int], List[Dict]]:
    """
    Extract all createBid txs from a block, grouped by (auction_contract, noun_id).
    Returns the grouped dict — both detectors consume this.
    """
    txs = block_data.get("transactions", [])
    rm  = {k.lower(): v for k, v in block_data.get("receipt_map", {}).items()}
    groups: Dict[Tuple[str,int], List[Dict]] = defaultdict(list)

    for tx in txs:
        target = _norm(tx.get("to", ""))
        if target not in ALL_PROXIES: continue
        inp = tx.get("input", "0x") or "0x"
        if _selector(inp) != SEL_CREATE_BID: continue
        nid = _decode_noun_id(inp)
        if nid is None: continue

        tx_hash = _norm(tx.get("hash", ""))
        receipt = rm.get(tx_hash, {})
        groups[(target, nid)].append({
            "tx": tx, "receipt": receipt,
            "tx_hash":    tx_hash,
            "tx_idx":     _hex_to_int(tx.get("transactionIndex", 9999)),
            "sender":     _norm(tx.get("from", "")),
            "bid_value":  _hex_to_int(tx.get("value", "0x0")),
            "gas":        _gas_price(tx, receipt),
            "nonce":      _hex_to_int(tx.get("nonce", "0x0")),
            "noun_id":    nid,
            "collection": ALL_PROXIES[target],
            "auction_contract": target,
            "block_number": block_number,
        })
    return dict(groups)

# ============================================================
# PATTERN 1: TIEBREAK DISPLACEMENT DETECTOR
# ============================================================
def _try_tiebreak_pair(
        attacker: Dict,
        victim: Dict,
        auction_contract: str,
        noun_id: int,
        bid_history: Dict[int, List[Dict]],
        attacker_block: int,
        victim_block: int,
        block_delta: int,
) -> Optional[Dict]:
    """
    Evaluate one (attacker, victim) bid pair for tiebreak displacement.
    Same-block: block_delta=0, H2 via tx_index ordering.
    Cross-block: attacker in earlier block, victim in later block (delta 1..5).
  """
    diff = abs(attacker["bid_value"] - victim["bid_value"])
    if diff > EQUAL_BID_TOLERANCE_WEI:
        return None
    if attacker["sender"] == victim["sender"]:
        return None

    if block_delta == 0:
        if attacker["tx_idx"] >= victim["tx_idx"]:
            return None
        index_gap = victim["tx_idx"] - attacker["tx_idx"]
        s4_proximity = index_gap <= INDEX_PROXIMITY_MAX
    else:
        if attacker_block >= victim_block:
            return None
        index_gap = None
        s4_proximity = block_delta <= TIEBREAK_CROSS_BLOCK_MAX

    a_gas, v_gas = attacker["gas"], victim["gas"]
    if a_gas == 0 or v_gas == 0:
        gas_ok = None
        gas_equal = False
    elif a_gas >= v_gas:
        gas_ok = True
        gas_equal = (a_gas == v_gas)
    else:
        return None

    _victim_failed = _failed(victim["receipt"])
    if _victim_failed is False:
        return None
    if _victim_failed is None:
        gas_ok = None
    if not _succeeded(attacker["receipt"]):
        return None

    s1_event = False
    bid_extended = False
    for lg in attacker["receipt"].get("logs", []):
        if _norm(lg.get("address", "")) != auction_contract:
            continue
        topics = lg.get("topics", [])
        if not topics or _norm(topics[0]) != TOPIC_AUCTION_BID.lower():
            continue
        if len(topics) < 2:
            continue
        try:
            if int(topics[1], 16) != noun_id:
                continue
        except (ValueError, IndexError):
            continue
        s1_event = True
        d = (lg.get("data", "0x") or "0x")[2:]
        try:
            bid_extended = int(d[128:192], 16) == 1 if len(d) >= 192 else False
        except ValueError:
            pass
        break

    s2_above_zero = attacker["bid_value"] > 0
    s3_not_extended = not bid_extended
    s5_nonround_gas = _is_nonround_priority_fee(attacker)
    score = sum([s1_event, s4_proximity, s5_nonround_gas])

    prior = get_prior_bid(bid_history, noun_id, victim_block)
    is_first = prior is None
    reserve = _reserve(auction_contract)
    if is_first and attacker["bid_value"] == reserve:
        btype = "reserve_price_first_bid"
    elif prior and prior["value_wei"] > 0:
        pct = (NOUNS_INCREMENT_PCT
               if auction_contract == NOUNS_PROXY
               else LIL_NOUNS_INCREMENT_PCT)
        expected = prior["value_wei"] + (prior["value_wei"] * pct // 100)
        btype = ("minimum_increment_computed"
                 if abs(attacker["bid_value"] - expected) <= 1
                 else "custom_amount_collision")
    else:
        btype = "reserve_price_first_bid"

    if btype == "custom_amount_collision" and diff > 0:
        return None

    if gas_ok is None:
        tier = "SUSPECTED"
    elif s1_event and not gas_equal:
        tier = "CONFIRMED"
    else:
        tier = "SUSPECTED"
    if btype in ("minimum_increment_computed", "reserve_price_first_bid"):
        tier = "SUSPECTED"

    victim_status = "failed"
    if _victim_failed is None:
        victim_status = "unknown"

    return {
        "label":            1,
        "attack_type":      "NFT_AUCTION_TIEBREAK",
        "detection_tier":   tier,
        "block_number":     attacker_block,
        "victim_block":     victim_block,
        "block_delta":      block_delta,
        "is_cross_block":   block_delta > 0,
        "collection":       attacker["collection"],
        "nft_contract":     _nft_contract(auction_contract),
        "auction_contract": auction_contract,
        "noun_id":          noun_id,
        "attacker":         attacker["sender"],
        "victim":           victim["sender"],
        "attacker_tx": {
            "hash":          attacker["tx_hash"],
            "index":         attacker["tx_idx"],
            "block":         attacker_block,
            "gas_price":     a_gas,
            "gas_price_gwei": round(a_gas / 1e9, 4),
            "bid_value_wei": attacker["bid_value"],
            "bid_value_eth": round(attacker["bid_value"] / 1e18, 6),
            "nonce":         attacker["nonce"],
            "status":        "success",
        },
        "victim_tx": {
            "hash":          victim["tx_hash"],
            "index":         victim["tx_idx"],
            "block":         victim_block,
            "gas_price":     v_gas,
            "gas_price_gwei": round(v_gas / 1e9, 4),
            "bid_value_wei": victim["bid_value"],
            "bid_value_eth": round(victim["bid_value"] / 1e18, 6),
            "nonce":         victim["nonce"],
            "status":        victim_status,
        },
        "prior_bid": {
            "value_wei": prior["value_wei"] if prior else 0,
            "value_eth": round(prior["value_wei"] / 1e18, 6) if prior else 0,
            "sender":    prior["sender"] if prior else None,
            "block":     prior["block"] if prior else None,
        } if prior else None,
        "core_heuristics": {
            "H1_different_senders":      True,
            "H2_attacker_before_victim": True,
            "H3_gas_ordering":           gas_ok,
            "H4_both_createBid":         True,
            "H5_victim_failed":          _victim_failed is not False,
            "H6_attacker_succeeded":     True,
            "H7_same_noun_id":           True,
            "H8_equal_bid_amounts":      True,
        },
        "supporting": {
            "S1_event_confirmed": s1_event,
            "S2_above_zero":      s2_above_zero,
            "S3_not_extended":    s3_not_extended,
            "S4_index_proximity": s4_proximity,
            "S5_nonround_gas":    s5_nonround_gas,
            "score":              score,
        },
        "gas_analysis": {
            "attacker_gas_wei":  a_gas,
            "victim_gas_wei":    v_gas,
            "gas_premium_wei":   max(a_gas - v_gas, 0),
            "gas_premium_gwei":  round(max(a_gas - v_gas, 0) / 1e9, 4),
            "gas_ratio":         round(a_gas / v_gas, 6) if v_gas > 0 else None,
            "gas_class":         "confirmed" if gas_ok is True else "unverifiable",
        },
        "diagnostic": {
            "amount_diff_wei":         diff,
            "index_gap":               index_gap,
            "is_first_bid":            is_first,
            "bid_extended":            bid_extended,
            "bid_computation_type":    btype,
            "attacker_nonce":          attacker["nonce"],
            "low_nonce_bot":           attacker["nonce"] < 50,
            "victim_receipt_missing":  _victim_failed is None,
        },
        "_mining_meta": {
            "mined_at":   datetime.now().isoformat(),
            "source":     "auction_detector_v3",
            "pattern":    "tiebreak_displacement",
            "literature": "Torres USENIX2021; Eskandari FC2019; Daian IEEE S&P2020",
        },
    }


def detect_tiebreaks(
        current_groups: Dict[Tuple[str, int], List[Dict]],
        block_number: int,
        bid_history: Dict[int, List[Dict]],
        prior_block_bids: Deque,
) -> List[Dict]:
    """
    Equal-bid displacement: attacker before victim with equal bid (±1 wei),
    higher gas, victim fails.

    a) Same-block: attacker tx_idx < victim tx_idx
    b) Cross-block: attacker in block N-δ, victim in block N (δ ∈ 1..5)

    H1 different senders          Torres H1
    H2 attacker before victim     Torres H2 (tx index or block ordering)
    H3 attacker gas >= victim     Torres H2
    H4 both call createBid        Bose R3 analog
    H5 victim tx failed           Bose R4
    H6 attacker tx succeeded      Bose R4
    H7 same noun_id               Bose R1
    H8 equal bid amounts ±1 wei   Eskandari ENS tiebreak analog
    """
    attacks = []

    multi = {k: v for k, v in current_groups.items() if len(v) >= 2}
    for (auction_contract, noun_id), bids in multi.items():
        bids_s = sorted(bids, key=lambda x: x["tx_idx"])
        for i, a in enumerate(bids_s):
            for v in bids_s[i + 1:]:
                entry = _try_tiebreak_pair(
                    a, v, auction_contract, noun_id, bid_history,
                    attacker_block=block_number,
                    victim_block=block_number,
                    block_delta=0,
                )
                if entry:
                    attacks.append(entry)

    for prior_bn, prior_groups in prior_block_bids:
        block_delta = block_number - prior_bn
        if block_delta < 1 or block_delta > TIEBREAK_CROSS_BLOCK_MAX:
            continue
        for (auction_contract, noun_id), a_bids in prior_groups.items():
            v_bids = current_groups.get((auction_contract, noun_id), [])
            if not v_bids:
                continue
            for attacker in a_bids:
                for victim in v_bids:
                    entry = _try_tiebreak_pair(
                        attacker, victim, auction_contract, noun_id, bid_history,
                        attacker_block=prior_bn,
                        victim_block=block_number,
                        block_delta=block_delta,
                    )
                    if entry:
                        attacks.append(entry)

    return attacks


# ============================================================
# PATTERN 2: REACTIVE OVERBID DETECTOR
# ============================================================
def detect_overbids(
        current_groups: Dict[Tuple[str,int], List[Dict]],
        block_number: int,
        prior_block_bids: Deque,   # sliding window: list of (block_num, groups_dict)
        bid_history: Dict[int, List[Dict]],
        attacker_overbid_counts: Dict[str, int],  # cumulative across all blocks
) -> List[Dict]:
    """
    Reactive overbid: attacker monitors mempool, sees victim's pending
    createBid(nounId, value=V), submits createBid at V × (1 + pct/100)
    where pct is contract-specific (2% NounsDAO, 5% LilNouns) and deviation
    is small (≤ OVERBID_TOLERANCE_WEI), coming AFTER the victim.

    Detection sources:
    a) Same-block: attacker tx_idx > victim tx_idx, bid ≈ victim minimum increment
    b) Cross-block: victim in block N, attacker in block N+1,
       bid ≈ victim's bid × (1 + pct/100)

    Core heuristics:
    R1  different_senders            Torres H1
    R2  attacker AFTER victim        opposite of tiebreak — backrunner follows
    R3  both call createBid          same contract, same noun
    R4  attacker bid ≈ V×(1+pct/100) minimum-increment match (KEY SIGNAL)
    R5  attacker tx succeeded        attacker won the bid
    R6  same nounId                  same auction
    R7  victim bid > 0               meaningful bid (not test tx)

    Supporting signals:
    RS1 nonround_gas_price           bot-computed gas
    RS2 tight_time_window            cross-block delta ≤ 3 (12-36 seconds)
                                     consistent with mempool monitoring latency
    RS3 repeat_attacker              same attacker in ≥2 overbid attacks
                                     (strongest bot confirmation — set post-run)
    RS4 low_nonce                    attacker nonce < 50 (dedicated bot wallet)
    RS5 victim_bid_nonround          victim bid is NOT a round number (they were
                                     computing exact amounts — attacker copied it)
    """
    attacks = []

    def _is_minimum_increment(a_val: int, v_val: int,
                               auction_contract: str) -> Tuple[bool, int]:
        """
        Check if a_val equals the exact minimum increment above v_val.
        Formula mirrors Solidity exactly: lastBid + (lastBid * pct / 100)
        using integer division (truncation toward zero), no floating point.
        Bots bid exactly the minimum (0 wei above) — contract uses >=, not >.
        Percentages verified on-chain via Etherscan readProxyContract:
          NounsDAO  (0x830b...): minBidIncrementPercentage = 2
          LilNouns  (0x55e0...): minBidIncrementPercentage = 5
        """
        if v_val == 0: return False, 0
        pct = (NOUNS_INCREMENT_PCT
               if auction_contract == NOUNS_PROXY
               else LIL_NOUNS_INCREMENT_PCT)
        minimum = v_val + (v_val * pct // 100)
        dev = abs(a_val - minimum)
        return dev <= OVERBID_TOLERANCE_WEI, dev

    # ── Same-block overbid ──────────────────────────────────────
    for (auction_contract, noun_id), bids in current_groups.items():
        if len(bids) < 2: continue
        bids_s = sorted(bids, key=lambda x: x["tx_idx"])

        for i, v in enumerate(bids_s):
            for a in bids_s[i+1:]:
                # R2: attacker AFTER victim in same block
                if a["tx_idx"] <= v["tx_idx"]: continue
                # R1: different senders
                if a["sender"] == v["sender"]: continue
                # R3: same noun, same contract (guaranteed by grouping)
                # R4: attacker bid ≈ victim minimum increment (contract-specific pct)
                is_match, dev = _is_minimum_increment(
                    a["bid_value"], v["bid_value"], auction_contract)
                if not is_match: continue
                # Skip if this is actually a tiebreak (equal bids — handled by P1)
                if abs(a["bid_value"] - v["bid_value"]) <= EQUAL_BID_TOLERANCE_WEI: continue
                # R5: attacker succeeded
                if not _succeeded(a["receipt"]): continue
                # Fix: verify attacker actually won the auction in this block.
                # If any other tx on the same nounId has a higher successful bid,
                # we cannot identify this attacker as the frontrunner — drop.
                higher_bid_exists = any(
                    other["bid_value"] > a["bid_value"]
                    and other["sender"] != a["sender"]
                    and _succeeded(other["receipt"])
                    for other in bids_s
                )
                if higher_bid_exists: continue
                # R7: victim bid > 0
                if v["bid_value"] == 0: continue

                a_gas = a["gas"]
                rs1_nonround = _is_nonround_priority_fee(a)  # tests priority tip, not effectiveGasPrice
                rs2_tight    = True  # same block = tightest possible window
                rs4_low_nonce = a["nonce"] < 50
                # Victim bid nonround = they computed exact amount (not a round ETH value)
                # RS5 kept as diagnostic only — not scored.
                # Victim's non-round bid reflects their own computation style,
                # not evidence of attacker mempool monitoring.
                rs5_v_nonround = _is_nonround_gas(v["bid_value"]) if v["bid_value"] > 0 else False

                # RS3 will be set in post-processing after seeing all blocks
                rs3_repeat = attacker_overbid_counts.get(a["sender"], 0) >= OVERBID_REPEAT_MIN

                # Score: RS1 and RS3 only. RS2 always True by construction (same block).
                # RS4 (low nonce) is diagnostic only — no literature citation for nonce < 50
                # as a bot signal. Kept in output JSON but not scored.
                score = sum([rs1_nonround, rs3_repeat])
                # Tier: qualitative, consistent with displacement/mint detectors.
                # CONFIRMED requires RS3 (repeat attacker) — the only independent bot-
                # confirmation signal. A single instance cannot be CONFIRMED regardless
                # of gas pattern. RS1 is corroborating diagnostic.
                tier = "CONFIRMED" if rs3_repeat else "SUSPECTED"

                prior = get_prior_bid(bid_history, noun_id, block_number)
                attacks.append(_build_overbid_entry(
                    a, v, auction_contract, noun_id, block_number,
                    block_delta=0, deviation_wei=dev,
                    rs1_nonround=rs1_nonround, rs2_tight=rs2_tight,
                    rs3_repeat=rs3_repeat, rs4_low_nonce=rs4_low_nonce,
                    rs5_v_nonround=rs5_v_nonround, score=score, tier=tier,
                    prior=prior,
                ))

    # ── Cross-block overbid ──────────────────────────────────────
    # Cross-block overbid: delta=1 only (victim in block N, attacker in N+1).
    # delta=1 (~12 seconds) is the binding mempool constraint — if the attacker
    # submitted in the very next block, the victim's block had barely finalized.
    # No tx_index gate: transaction position reflects gas competition among all
    # txs in that block, not submission timing. (Daian et al. IEEE S&P 2020)
    for prior_bn, prior_groups in prior_block_bids:
        block_delta = block_number - prior_bn
        if block_delta > OVERBID_CROSS_BLOCK_MAX:   # extended window: delta=1,2,3
            continue

        for (auction_contract, noun_id), v_bids in prior_groups.items():
            # Check if current block has bids on the same noun
            a_bids = current_groups.get((auction_contract, noun_id), [])
            if not a_bids: continue

            for v in v_bids:
                if v["bid_value"] == 0: continue
                for a in a_bids:
                    if a["sender"] == v["sender"]: continue
                    is_match, dev = _is_minimum_increment(
                        a["bid_value"], v["bid_value"], auction_contract)
                    if not is_match: continue
                    if not _succeeded(a["receipt"]): continue
                    # Fix: verify attacker won — no higher successful bid in attacker's block
                    higher_bid_exists = any(
                        other["bid_value"] > a["bid_value"]
                        and other["sender"] != a["sender"]
                        and _succeeded(other["receipt"])
                        for other in a_bids
                    )
                    if higher_bid_exists: continue

                    a_gas = a["gas"]
                    rs1_nonround = _is_nonround_priority_fee(a)  # tests priority tip, not effectiveGasPrice
                    rs2_tight     = True  # enforced by delta==1 requirement above
                    rs3_repeat    = attacker_overbid_counts.get(a["sender"], 0) >= OVERBID_REPEAT_MIN
                    rs4_low_nonce = a["nonce"] < 50
                    rs5_v_nonround = _is_nonround_gas(v["bid_value"])  # diagnostic only

                    score = sum([rs1_nonround, rs3_repeat])
                    tier = "CONFIRMED" if rs3_repeat else "SUSPECTED"

                    prior = get_prior_bid(bid_history, noun_id, block_number)
                    attacks.append(_build_overbid_entry(
                        a, v, auction_contract, noun_id, block_number,
                        block_delta=block_delta, deviation_wei=dev,
                        rs1_nonround=rs1_nonround, rs2_tight=rs2_tight,
                        rs3_repeat=rs3_repeat, rs4_low_nonce=rs4_low_nonce,
                        rs5_v_nonround=rs5_v_nonround, score=score, tier=tier,
                        prior=prior, victim_block=prior_bn,
                    ))

    # Update cumulative attacker counts
    for atk in attacks:
        attacker_overbid_counts[atk["attacker"]] = \
            attacker_overbid_counts.get(atk["attacker"], 0) + 1

    return attacks


def _build_overbid_entry(
        a: Dict, v: Dict,
        auction_contract: str, noun_id: int, block_number: int,
        block_delta: int, deviation_wei: int,
        rs1_nonround: bool, rs2_tight: bool, rs3_repeat: bool,
        rs4_low_nonce: bool, rs5_v_nonround: bool,
        score: int, tier: str,
        prior: Optional[Dict],
        victim_block: Optional[int] = None,
) -> Dict:
    v_block = victim_block if victim_block is not None else block_number
    a_gas   = a["gas"]
    v_gas   = v["gas"]
    return {
        "label":            1,
        "attack_type":      "NFT_AUCTION_OVERBID",
        "detection_tier":   tier,
        "block_number":     block_number,       # attacker block
        "victim_block":     v_block,
        "block_delta":      block_delta,
        "collection":       a["collection"],
        "nft_contract":     _nft_contract(auction_contract),
        "auction_contract": auction_contract,
        "noun_id":          noun_id,
        "attacker":         a["sender"],
        "victim":           v["sender"],
        "attacker_tx": {
            "hash":          a["tx_hash"],
            "index":         a["tx_idx"],
            "gas_price":     a_gas,
            "gas_price_gwei":round(a_gas/1e9, 4),
            "bid_value_wei": a["bid_value"],
            "bid_value_eth": round(a["bid_value"]/1e18, 6),
            "nonce":         a["nonce"],
            "status":        "success",
        },
        "victim_tx": {
            "hash":          v["tx_hash"],
            "index":         v["tx_idx"],
            "gas_price":     v_gas,
            "gas_price_gwei":round(v_gas/1e9, 4),
            "bid_value_wei": v["bid_value"],
            "bid_value_eth": round(v["bid_value"]/1e18, 6),
            "nonce":         v["nonce"],
            "status":        ("failed" if _failed(v["receipt"]) is True else
                              "unknown" if _failed(v["receipt"]) is None else "success"),
        },
        "prior_bid": {
            "value_wei": prior["value_wei"] if prior else 0,
            "value_eth": round(prior["value_wei"]/1e18,6) if prior else 0,
            "sender":    prior["sender"] if prior else None,
            "block":     prior["block"]  if prior else None,
        } if prior else None,
        "core_heuristics": {
            "R1_different_senders":    True,
            "R2_attacker_after_victim":True,  # backrun — opposite of tiebreak
            "R3_both_createBid":       True,
            "R4_minimum_increment_match": True,
            "R5_attacker_succeeded":   True,
            "R6_same_noun_id":         True,
            "R7_victim_bid_positive":  True,
        },
        "supporting": {
            "RS1_nonround_priority_fee": rs1_nonround,   # bot gas fingerprint (priority tip)
            "RS2_tight_time_window":     rs2_tight,      # always True — structural, not scored
            "RS3_repeat_attacker":       rs3_repeat,     # KEY signal — drives CONFIRMED tier
            "RS4_low_nonce":             rs4_low_nonce,  # diagnostic only — no citation for threshold
            "RS5_victim_nonround_bid":   rs5_v_nonround, # diagnostic only — victim's own computation
            "score":                     score,          # RS1+RS3 only; kept for diagnostics
        },
        "overbid_analysis": {
            "victim_bid_wei":    v["bid_value"],
            "victim_bid_eth":    round(v["bid_value"]/1e18, 6),
            "attacker_bid_wei":  a["bid_value"],
            "attacker_bid_eth":  round(a["bid_value"]/1e18, 6),
            "expected_min_wei":  (v["bid_value"] +
                                  (v["bid_value"] *
                                   (NOUNS_INCREMENT_PCT if auction_contract == NOUNS_PROXY
                                    else LIL_NOUNS_INCREMENT_PCT) // 100)),
            "deviation_wei":     deviation_wei,
            "overbid_margin_wei":a["bid_value"] - v["bid_value"],
            "overbid_margin_eth":round((a["bid_value"]-v["bid_value"])/1e18, 6),
        },
        "_mining_meta": {
            "mined_at":   datetime.now().isoformat(),
            "source":     "auction_detector_v3",
            "pattern":    "reactive_overbid",
            "literature": "Torres USENIX2021 (H1); Daian IEEE S&P2020 (PGA/backrunning)",
        },
    }


# ============================================================
# POST-PROCESSING: upgrade SUSPECTED→CONFIRMED for repeat attackers
# ============================================================
def post_process_overbids(attacks: List[Dict]) -> List[Dict]:
    """
    After collecting all overbid attacks, re-evaluate RS3 (repeat_attacker)
    which requires seeing the full dataset. Upgrade tier for attackers
    appearing ≥ OVERBID_REPEAT_MIN times.
    """
    from collections import Counter
    counts = Counter(a["attacker"] for a in attacks
                     if a["attack_type"] == "NFT_AUCTION_OVERBID")
    for a in attacks:
        if a["attack_type"] != "NFT_AUCTION_OVERBID": continue
        repeat = counts[a["attacker"]] >= OVERBID_REPEAT_MIN
        # Recompute score: RS1 + RS3 only (consistent with detection-time scoring)
        s = a["supporting"]
        score = sum([s["RS1_nonround_priority_fee"], repeat])
        s["score"] = score
        s["RS3_repeat_attacker"] = repeat
        # Tier: CONFIRMED iff repeat attacker — qualitative, no numeric threshold
        if repeat:
            a["detection_tier"] = "CONFIRMED"
    return attacks


# ============================================================
# CHECKPOINT + WRITER + STATS
# ============================================================
class Checkpoint:
    def __init__(self, path: str):
        self.path = path
        self.done: Set[int] = set()
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                d = json.load(open(self.path, encoding="utf-8"))
                self.done = set(d.get("completed_blocks", []))
                log.info(f"Checkpoint: {len(self.done):,} blocks done")
            except Exception as e:
                log.warning(f"Checkpoint load failed ({e})")

    def is_done(self, bn: int) -> bool: return bn in self.done
    def mark_done(self, bn: int): self.done.add(bn)

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"completed_blocks": list(self.done),
                       "count": len(self.done),
                       "updated_at": datetime.now().isoformat()}, f)
        if os.path.exists(self.path): os.remove(self.path)
        os.replace(tmp, self.path)


class StreamWriter:
    def __init__(self, path: str):
        self.path = path
        self._f   = open(path, "a", encoding="utf-8", buffering=1)
        self.count = 0
        self._seen: Set[tuple] = set()

    def write(self, e: Dict) -> bool:
        key = (e.get("attacker_tx",{}).get("hash",""),
               e.get("victim_tx",{}).get("hash",""),
               e.get("noun_id", 0), e.get("block_number", 0))
        if key in self._seen: return False
        self._seen.add(key)
        self._f.write(json.dumps(e, separators=(",",":")) + "\n")
        self.count += 1
        if self.count % 50 == 0: self._f.flush()
        return True

    def close(self):
        self._f.flush(); self._f.close()


class Stats:
    def __init__(self):
        self.blocks_scanned  = 0
        self.blocks_skipped  = 0
        # Tiebreak
        self.tb_total = 0; self.tb_confirmed = 0; self.tb_suspected = 0
        self.tb_nouns = 0; self.tb_lil = 0
        self.tb_first_bid = 0
        self.tb_bid_types: Dict[str,int] = defaultdict(int)
        self.tb_h3_soft   = 0
        self.tb_same_block = 0
        self.tb_cross_block = 0
        self.tb_attackers: Dict[str,int] = defaultdict(int)
        self.missing_receipts = 0
        # Overbid
        self.ob_total = 0; self.ob_confirmed = 0; self.ob_suspected = 0
        self.ob_nouns = 0; self.ob_lil = 0
        self.ob_same_block = 0; self.ob_cross_block = 0
        self.ob_attackers: Dict[str,int] = defaultdict(int)
        self.ob_deviation_buckets: Dict[str, int] = {
            "exact_0": 0, "1_to_1000": 0, "1001_to_1e9": 0, "1e9_to_1e12": 0,
        }

    def record_tiebreak(self, attacks: List[Dict]):
        for a in attacks:
            self.tb_total += 1
            tier = a.get("detection_tier","SUSPECTED")
            if tier == "CONFIRMED": self.tb_confirmed += 1
            else: self.tb_suspected += 1
            if a.get("collection") == "NounsDAO": self.tb_nouns += 1
            else: self.tb_lil += 1
            if a.get("diagnostic",{}).get("is_first_bid"): self.tb_first_bid += 1
            btype = a.get("diagnostic",{}).get("bid_computation_type","unknown")
            self.tb_bid_types[btype] += 1
            gc_class = a.get("gas_analysis",{}).get("gas_class","")
            if gc_class == "soft": self.tb_h3_soft += 1
            if a.get("diagnostic", {}).get("victim_receipt_missing"):
                self.missing_receipts += 1
            if a.get("block_delta", 0) == 0:
                self.tb_same_block += 1
            else:
                self.tb_cross_block += 1
            addr = a.get("attacker","")
            if addr: self.tb_attackers[addr] = self.tb_attackers.get(addr,0) + 1

    def record_overbid(self, attacks: List[Dict]):
        for a in attacks:
            self.ob_total += 1
            tier = a.get("detection_tier","SUSPECTED")
            if tier == "CONFIRMED": self.ob_confirmed += 1
            else: self.ob_suspected += 1
            if a.get("collection") == "NounsDAO": self.ob_nouns += 1
            else: self.ob_lil += 1
            if a.get("block_delta",0) == 0: self.ob_same_block += 1
            else: self.ob_cross_block += 1
            addr = a.get("attacker","")
            if addr: self.ob_attackers[addr] = self.ob_attackers.get(addr,0) + 1
            dev = a.get("overbid_analysis", {}).get("deviation_wei", 0)
            if dev == 0:
                self.ob_deviation_buckets["exact_0"] += 1
            elif dev <= 1000:
                self.ob_deviation_buckets["1_to_1000"] += 1
            elif dev <= 1_000_000_000:
                self.ob_deviation_buckets["1001_to_1e9"] += 1
            else:
                self.ob_deviation_buckets["1e9_to_1e12"] += 1

    def to_dict(self) -> Dict:
        tb_repeat = {k:v for k,v in self.tb_attackers.items() if v >= 2}
        ob_repeat = {k:v for k,v in self.ob_attackers.items() if v >= 2}
        return {
            "blocks_scanned": self.blocks_scanned,
            "blocks_skipped": self.blocks_skipped,
            "tiebreak": {
                "total": self.tb_total, "confirmed": self.tb_confirmed,
                "suspected": self.tb_suspected, "nouns": self.tb_nouns,
                "lil_nouns": self.tb_lil, "first_bid": self.tb_first_bid,
                "h3_soft_zone": self.tb_h3_soft,
                "same_block": self.tb_same_block,
                "cross_block": self.tb_cross_block,
                "bid_type_distribution": dict(self.tb_bid_types),
                "repeat_attackers": tb_repeat,
                "missing_receipts": self.missing_receipts,
            },
            "overbid": {
                "total": self.ob_total, "confirmed": self.ob_confirmed,
                "suspected": self.ob_suspected, "nouns": self.ob_nouns,
                "lil_nouns": self.ob_lil, "same_block": self.ob_same_block,
                "cross_block": self.ob_cross_block,
                "repeat_attackers": ob_repeat,
                "deviation_distribution": dict(self.ob_deviation_buckets),
            },
            "updated_at": datetime.now().isoformat(),
        }


# ============================================================
# SHUTDOWN
# ============================================================
_shutdown = False
def _sig(sig, frame):
    global _shutdown
    log.warning("Interrupt — saving after current block...")
    _shutdown = True
signal.signal(signal.SIGINT, _sig)
if hasattr(signal, "SIGTERM"): signal.signal(signal.SIGTERM, _sig)


# ============================================================
# MAIN
# ============================================================
def run(limit: int = 0, reset: bool = False):
    t0 = datetime.now()
    log.info("=" * 70)
    log.info("NOUNS AUCTION ATTACK DETECTOR — Combined (Tiebreak + Reactive Overbid)")
    log.info(f"  Contracts:   Nouns {NOUNS_PROXY}")
    log.info(f"               Lil Nouns {LIL_NOUNS_PROXY}")
    log.info(f"  Block range: {BLOCK_RANGE_START:,} — {BLOCK_RANGE_END:,}")
    log.info(f"  P1 Tiebreak: equal bids ±{EQUAL_BID_TOLERANCE_WEI} wei, gas strict >")
    log.info(f"               cross-block window: attacker N-δ, victim N (δ≤{TIEBREAK_CROSS_BLOCK_MAX})")
    log.info(f"  P2 Overbid:  NounsDAO={NOUNS_INCREMENT_PCT}% / LilNouns={LIL_NOUNS_INCREMENT_PCT}% increment (±{OVERBID_TOLERANCE_WEI} wei)")
    log.info(f"               cross-block window: N+{OVERBID_CROSS_BLOCK_MAX}")
    log.info("=" * 70)

    if reset:
        for f in [CHECKPOINT_FILE, ATTACKS_JSONL]:
            if os.path.exists(f): os.remove(f); log.info(f"Cleared: {f}")

    log.info("Loading bid history from Phase 1 events...")
    bid_history = build_bid_history(AUCTION_EVENTS_FILE)

    all_blocks = enumerate_blocks()
    if not all_blocks:
        log.error("No auction block files found.")
        sys.exit(1)

    if limit > 0:
        all_blocks = all_blocks[:limit]
        log.info(f"--limit: first {len(all_blocks):,} blocks")

    checkpoint = Checkpoint(CHECKPOINT_FILE)
    writer     = StreamWriter(ATTACKS_JSONL)
    stats      = Stats()

    pending = [bn for bn in all_blocks if not checkpoint.is_done(bn)]
    log.info(f"Total blocks:  {len(all_blocks):,}")
    log.info(f"Done:          {len(all_blocks)-len(pending):,}")
    log.info(f"Pending:       {len(pending):,}")

    # Sliding window for cross-block tiebreak + overbid detection
    _window_max = max(TIEBREAK_CROSS_BLOCK_MAX, OVERBID_CROSS_BLOCK_MAX)
    prior_window: Deque[Tuple[int, Dict]] = deque(maxlen=_window_max)
    attacker_overbid_counts: Dict[str, int] = {}
    start_time = datetime.now()

    for i, bn in enumerate(pending):
        if _shutdown: break

        bd = load_block(bn)
        if bd is None:
            stats.blocks_skipped += 1
            checkpoint.mark_done(bn)
            continue

        # Extract bids once — both detectors consume this
        groups = extract_bids(bd, bn)
        stats.blocks_scanned += 1

        # Pattern 1: Tiebreak (same-block + cross-block)
        tb_attacks = detect_tiebreaks(groups, bn, bid_history, prior_window)
        stats.record_tiebreak(tb_attacks)
        for atk in tb_attacks:
            if writer.write(atk):
                ga = atk["gas_analysis"]
                delta = atk.get("block_delta", 0)
                log.info(
                    f"[TIEBREAK] block={bn:,} | {atk['detection_tier']} | "
                    f"{atk['collection']} #{atk['noun_id']} | "
                    f"bid={atk['attacker_tx']['bid_value_eth']} ETH | "
                    f"gas_premium={ga['gas_premium_gwei']} Gwei | "
                    f"delta={delta} | {atk['diagnostic']['bid_computation_type']}"
                )

        # Pattern 2: Reactive overbid
        ob_attacks = detect_overbids(
            groups, bn, prior_window, bid_history, attacker_overbid_counts)
        stats.record_overbid(ob_attacks)
        for atk in ob_attacks:
            if writer.write(atk):
                oa = atk["overbid_analysis"]
                log.info(
                    f"[OVERBID]  block={bn:,} | {atk['detection_tier']} | "
                    f"{atk['collection']} #{atk['noun_id']} | "
                    f"victim={oa['victim_bid_eth']} ETH → "
                    f"attacker={oa['attacker_bid_eth']} ETH | "
                    f"delta={atk['block_delta']} blocks"
                )

        # Advance sliding window
        if groups:
            prior_window.append((bn, groups))

        del bd
        checkpoint.mark_done(bn)

        if (i+1) % CHECKPOINT_EVERY == 0:
            checkpoint.save()
            _write_json(STATS_FILE, stats.to_dict())

        if (i+1) % PROGRESS_EVERY == 0 or (i+1) == len(pending):
            elapsed = (datetime.now()-start_time).total_seconds()
            rate    = (i+1) / max(elapsed, 1)
            eta_m   = int((len(pending)-i-1) / max(rate, 0.001) / 60)
            log.info(
                f"[PROGRESS] {i+1:,}/{len(pending):,} "
                f"({(i+1)/len(pending)*100:.1f}%) | "
                f"tiebreak={stats.tb_total:,} overbid={stats.ob_total:,} | "
                f"rate={rate:.1f} blk/s | ETA={eta_m}min"
            )

        if (i+1) % GC_EVERY == 0: gc.collect()

    checkpoint.save()
    writer.close()

    # Post-process overbids for RS3 (repeat attacker) upgrade
    log.info("Post-processing: upgrading repeat-attacker overbid tiers...")
    all_attacks = []
    if os.path.exists(ATTACKS_JSONL):
        with open(ATTACKS_JSONL, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try: all_attacks.append(json.loads(line))
                    except json.JSONDecodeError: pass

    all_attacks = post_process_overbids(all_attacks)

    # Recount after post-processing
    tb_all = [a for a in all_attacks if a["attack_type"] == "NFT_AUCTION_TIEBREAK"]
    ob_all = [a for a in all_attacks if a["attack_type"] == "NFT_AUCTION_OVERBID"]

    _write_json(ATTACKS_JSON,   all_attacks)
    _write_json(TIEBREAK_JSON,  tb_all)
    _write_json(OVERBID_JSON,   ob_all)
    _write_json(STATS_FILE, stats.to_dict())

    elapsed = (datetime.now()-t0).total_seconds()
    h, m, s = int(elapsed//3600), int((elapsed%3600)//60), int(elapsed%60)

    log.info("\n" + "=" * 70)
    log.info("AUCTION DETECTOR COMPLETE")
    log.info(f"  Blocks scanned:          {stats.blocks_scanned:,}")
    log.info(f"")
    log.info(f"  ── TIEBREAK DISPLACEMENT ──")
    log.info(f"  Total:                   {len(tb_all):,}")
    log.info(f"  CONFIRMED:               {sum(1 for a in tb_all if a['detection_tier']=='CONFIRMED'):,}")
    log.info(f"  SUSPECTED:               {sum(1 for a in tb_all if a['detection_tier']=='SUSPECTED'):,}")
    log.info(f"  Same-block:              {sum(1 for a in tb_all if a.get('block_delta', 0)==0):,}")
    log.info(f"  Cross-block:             {sum(1 for a in tb_all if a.get('block_delta', 0)>0):,}")
    log.info(f"  NounsDAO:                {sum(1 for a in tb_all if a['collection']=='NounsDAO'):,}")
    log.info(f"  LilNouns:                {sum(1 for a in tb_all if a['collection']=='LilNouns'):,}")
    log.info(f"  Missing receipts (SUSPECTED): {stats.missing_receipts:,}")
    log.info(f"")
    log.info(f"  ── REACTIVE OVERBID ──")
    log.info(f"  Total:                   {len(ob_all):,}")
    log.info(f"  CONFIRMED:               {sum(1 for a in ob_all if a['detection_tier']=='CONFIRMED'):,}")
    log.info(f"  SUSPECTED:               {sum(1 for a in ob_all if a['detection_tier']=='SUSPECTED'):,}")
    log.info(f"  Same-block:              {sum(1 for a in ob_all if a['block_delta']==0):,}")
    log.info(f"  Cross-block:             {sum(1 for a in ob_all if a['block_delta']>0):,}")
    log.info(f"  NounsDAO:                {sum(1 for a in ob_all if a['collection']=='NounsDAO'):,}")
    log.info(f"  LilNouns:                {sum(1 for a in ob_all if a['collection']=='LilNouns'):,}")
    log.info(f"  Deviation distribution:      {dict(stats.ob_deviation_buckets)}")
    ob_repeat = {k:v for k,v in stats.ob_attackers.items() if v >= OVERBID_REPEAT_MIN}
    if ob_repeat:
        log.info(f"  Repeat attackers (bots): {len(ob_repeat):,}")
        for addr, cnt in sorted(ob_repeat.items(), key=lambda x:-x[1])[:5]:
            log.info(f"    {addr}: {cnt} attacks")
    log.info(f"")
    log.info(f"  Runtime:                 {h}h {m}m {s}s")
    log.info(f"  Outputs:                 {OUT_DIR}")
    log.info("=" * 70)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Nouns Auction Attack Detector — Tiebreak + Reactive Overbid")
    p.add_argument("--reset", action="store_true",
                   help="Clear checkpoint and output files")
    p.add_argument("--limit", type=int, default=0,
                   help="Process first N block files only (0=all)")
    args = p.parse_args()
    run(limit=args.limit, reset=args.reset)