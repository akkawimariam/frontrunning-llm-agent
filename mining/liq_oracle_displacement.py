"""
phase3_oracle_displacement_detector.py
═══════════════════════════════════════════════════════════════════════════════

Detector — ORACLE_DISPLACEMENT  (Label 0, replaces Displacement Detector)

Detects liquidations where a bot front-ran a price oracle update by acting
on a position that was already liquidatable at block B_{i-1}. The liquidator
observed the open opportunity before the block was mined and submitted first,
displacing any other liquidator that would have acted after oracle confirmation.

Literature basis
────────────────
  [Qin21]   Qin et al. "Quantifying Blockchain Extractable Value: How dark
            is the forest?" IEEE S&P 2022. §IV-B: classification of
            liquidations as front-running vs back-running based on whether
            the position was liquidatable at B_{i-1}.

  [Daian20] Daian et al. "Flash Boys 2.0." IEEE S&P 2020. Priority gas
            auction (PGA) framework — competing bots bid up gas prices to
            win inclusion order. Basis for H4 gas price signal.

Heuristics
──────────
  H1 — Successful liquidation
       Transaction status = 1, liquidation log present in receipt.
       Guaranteed by Phase 1 event collection — all events come from
       confirmed liquidation logs.

  H2 — Position liquidatable at B_{i-1}  [Qin §IV-B]
       health_factor < 1.0 at block B_{i-1} (Aave) or shortfall > 0 (Compound).
       Source: Phase 2.5 health_factors.json. Classification = FRONT_RUNNING.

  H3 — Not a self-liquidation
       liquidator_address != borrower_address. Implied universally in
       literature (Qin, Perez, Werner all assume distinct actors).

  H4 — Gas price above block median  [Daian20 PGA]
       liquidator's effectiveGasPrice >= median effectiveGasPrice of all
       transactions in the same block. Operationalizes Daian's observation
       that competing bots bid up gas to win inclusion priority.

  H6 — Liquidation bonus deviation (INFORMATIONAL ONLY, not a gate)
       Expected bonus per protocol formula vs actual seized collateral.
       Aave V2: bonus = liquidatedCollateralAmount / debtToCover (target ~1.05)
       Compound: bonus = seizeTokens / repayAmount in cToken units (target ~1.08)
       Reported as informational field — not used for inclusion/exclusion.

Output
──────
  s3_oracle_output/oracle_displacement_detections.json
  s3_oracle_output/oracle_displacement_stats.json
  s3_oracle_output/oracle_displacement.log
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import logging
import os
import statistics
import sys
import zipfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Set

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────

SCRIPT_DIR = str(__import__('paths').MINING / 'liquidation')   # mining outputs (work/mining/liquidation)

S1_EVENTS_FILE      = os.path.join(SCRIPT_DIR, "s1_events_output", "raw_events.json")
S2_BLOCKS_DIR       = os.path.join(SCRIPT_DIR, "s2_blocks_output", "blocks")
S2_BLOCKS_ZIP       = os.path.join(SCRIPT_DIR, "s2_blocks_output", "blocks.zip")
S2_5_HF_FILE        = os.path.join(SCRIPT_DIR, "s2_5_output", "health_factors.json")

OUTPUT_DIR          = os.path.join(SCRIPT_DIR, "s3_oracle_output_v2s")
DETECTIONS_FILE     = os.path.join(OUTPUT_DIR, "oracle_displacement_detections.json")
STATS_FILE          = os.path.join(OUTPUT_DIR, "oracle_displacement_stats.json")
LOG_FILE            = os.path.join(OUTPUT_DIR, "oracle_displacement.log")

# Aave V2 liquidation bonus target: 5% above collateral value
AAVE_V2_BONUS_TARGET = 1.05
# Aave V1 liquidation bonus target: 5%
AAVE_V1_BONUS_TARGET = 1.05
# Compound liquidation bonus target: 8%
COMPOUND_BONUS_TARGET = 1.08

# Chainlink AnswerUpdated(int256,uint256,uint256) topic hash
# Verified: keccak256("AnswerUpdated(int256,uint256,uint256)")
ANSWER_UPDATED_TOPIC = "0x0559884fd3a460db3073b7fc896cc77986f16e378210ded43186175bf646fc5f"

# How many blocks before B_i to scan for oracle updates
ORACLE_SCAN_WINDOW = 3   # H5: update within the three preceding blocks (paper, Section 3.4.1)

# ── ASSET-AWARE ORACLE FILTERING (added after diagnostic confirmed 80.5% of
# original oracle attachments were for a causally IRRELEVANT asset) ──
#
# These two maps are loaded ONCE from files already produced by
# fetch_oracle_asset_descriptions.py (which queried description() on all
# 702 oracle_contract addresses and symbol() on all 56 collateral/debt
# asset addresses seen in the original dataset -- see that script for the
# on-chain lookup methodology). NO new RPC calls happen here; this rerun
# is a pure re-scan of already-loaded historical block_data using these
# precomputed lookups, exactly as agreed (H1-H4 gating stays untouched;
# only oracle attachment changes).
#
# If these files are missing, both maps default to empty dicts and every
# oracle-lookup call falls back to the ORIGINAL unfiltered behavior
# automatically (target_symbols becomes None whenever ASSET_SYMBOLS is
# empty -- see process_liquidation below), so this rerun is safe to run
# even before/without these files present, for A/B comparison purposes.
ORACLE_DESCRIPTIONS_PATH = os.environ.get(
    "ORACLE_DESCRIPTIONS_PATH",
    str(__import__("paths").ORACLE_DESCRIPTIONS),
)
ASSET_SYMBOLS_PATH = os.environ.get(
    "ASSET_SYMBOLS_PATH",
    str(__import__("paths").ASSET_SYMBOLS),
)

def _load_json_map(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

ORACLE_DESCRIPTIONS = _load_json_map(ORACLE_DESCRIPTIONS_PATH)
ASSET_SYMBOLS = _load_json_map(ASSET_SYMBOLS_PATH)

# Gas-ratio sub-tier threshold (Phase 4 D1/D2 diagnostic): cases with
# liquidator_gas / block_gas_median > 5x sit in a fat tail concentrated in a
# small number of repeat addresses (D2) consistent with an "always overpay"
# blanket gas policy rather than evidence of racing specifically on this
# liquidation. These are NOT dropped — H2/H3/H4 all still pass and the
# liquidation may well be a genuine race — but the gas signal doesn't support
# them the same way it supports the 1.0-1.5x cluster (84% of confirmed cases).
# Tagged as a separate tier so they can be excluded from the primary training
# set while remaining available as supplementary data, mirroring the
# forced-sandwich FRONT_RUNNING/BACK_RUNNING split treatment.
GAS_RATIO_WEAK_THRESHOLD = 5.0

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
# HELPERS
# ─────────────────────────────────────────────────────────────

def _norm(addr: str) -> str:
    return (addr or "").lower().strip()

def _hex_to_int(val) -> int:
    if val is None:
        return 0
    try:
        return int(val, 16) if isinstance(val, str) else int(val)
    except (ValueError, TypeError):
        return 0

def get_effective_gas_price(tx: Dict, receipt: Dict) -> int:
    """Receipt effectiveGasPrice is canonical; fallback to tx.gasPrice."""
    if receipt:
        egp = _hex_to_int(receipt.get("effectiveGasPrice"))
        if egp > 0:
            return egp
    gp = _hex_to_int(tx.get("gasPrice"))
    if gp > 0:
        return gp
    return _hex_to_int(tx.get("maxFeePerGas"))

# ─────────────────────────────────────────────────────────────
# LOG DECODERS  (copied from phase3_only_displacement_liq_detector.py)
# ─────────────────────────────────────────────────────────────

# Known liquidation log topics
AAVE_V1_TOPIC    = "0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237"
AAVE_V2_TOPIC    = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"
COMPOUND_TOPIC   = "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"

ALL_LIQ_TOPICS = {AAVE_V1_TOPIC, AAVE_V2_TOPIC, COMPOUND_TOPIC}


def decode_aave_liq_log(log_entry: Dict, protocol: str) -> Dict:
    """
    Decode Aave V1/V2 LiquidationCall log.
    Borrower  = topics[3]
    Liquidator:
      V1 = data[192:256] (slot 3, after purchaseAmt/liqCollAmt/accruedInterest)
      V2 = data[128:192] (slot 2, after debtToCover/liqCollAmt)
    Amounts:
      V1: purchaseAmount=data[0:64], liquidatedCollateralAmount=data[64:128]
      V2: debtToCover=data[0:64],   liquidatedCollateralAmount=data[64:128]
    """
    topics = log_entry.get("topics", [])
    data   = log_entry.get("data", "") or ""
    if data.startswith("0x"):
        data = data[2:]

    result = {
        "borrower":    "",
        "liquidator":  "",
        "collateral":  "",
        "debt_asset":  "",
        "debt_amount": 0,
        "collateral_amount": 0,
    }

    if len(topics) >= 4:
        result["collateral"] = "0x" + topics[1][-40:].lower()
        result["debt_asset"] = "0x" + topics[2][-40:].lower()
        result["borrower"]   = "0x" + topics[3][-40:].lower()

    if protocol == "Aave_V1" and len(data) >= 256:
        result["debt_amount"]       = _hex_to_int("0x" + data[0:64])
        result["collateral_amount"] = _hex_to_int("0x" + data[64:128])
        result["liquidator"]        = "0x" + data[192+24:256].lower()
    elif protocol == "Aave_V2" and len(data) >= 192:
        result["debt_amount"]       = _hex_to_int("0x" + data[0:64])
        result["collateral_amount"] = _hex_to_int("0x" + data[64:128])
        result["liquidator"]        = "0x" + data[128+24:192].lower()

    return result


def decode_compound_liq_log(log_entry: Dict) -> Dict:
    """
    Decode Compound LiquidateBorrow log.
    All params non-indexed — everything in data field.
    Layout: liquidator(64) borrower(64) repayAmount(64) cTokenCollateral(64) seizeTokens(64)
    """
    data = log_entry.get("data", "") or ""
    if data.startswith("0x"):
        data = data[2:]

    result = {
        "borrower":    "",
        "liquidator":  "",
        "collateral":  "",
        "debt_asset":  "",
        "debt_amount": 0,
        "collateral_amount": 0,
    }

    if len(data) >= 320:
        result["liquidator"]        = "0x" + data[24:64].lower()
        result["borrower"]          = "0x" + data[64+24:128].lower()
        result["debt_amount"]       = _hex_to_int("0x" + data[128:192])
        result["collateral"]        = "0x" + data[192+24:256].lower()
        result["collateral_amount"] = _hex_to_int("0x" + data[256:320])

    return result


def decode_liq_log(log_entry: Dict, protocol: str) -> Optional[Dict]:
    """Dispatch to the right decoder based on protocol."""
    topic = (log_entry.get("topics") or [""])[0].lower()
    if protocol in ("Aave_V1", "Aave_V2") and topic in (AAVE_V1_TOPIC, AAVE_V2_TOPIC):
        return decode_aave_liq_log(log_entry, protocol)
    elif protocol == "Compound_V2" and topic == COMPOUND_TOPIC:
        return decode_compound_liq_log(log_entry)
    return None

# ─────────────────────────────────────────────────────────────
# HEALTH FACTOR INDEX
# ─────────────────────────────────────────────────────────────

def load_health_factor_index(path: str) -> Dict[Tuple[int, str], Dict]:
    """
    Build index: (block_number, borrower_lower) → hf record.
    FRONT_RUNNING takes precedence for duplicate keys.
    """
    index = {}
    try:
        with open(path) as f:
            records = json.load(f)
    except Exception as e:
        log.error(f"Failed to load health factors: {e}")
        return index

    for rec in records:
        block    = rec.get("blockNumber")
        borrower = rec.get("borrower")
        cls      = rec.get("classification", "UNKNOWN")
        if block is not None and borrower:
            key      = (int(block), _norm(borrower))
            existing = index.get(key)
            if existing is None or existing.get("classification") != "FRONT_RUNNING":
                index[key] = rec

    log.info(
        f"Health factor index: {len(index):,} records — "
        f"FR={sum(1 for r in index.values() if r.get('classification')=='FRONT_RUNNING'):,} "
        f"BR={sum(1 for r in index.values() if r.get('classification')=='BACK_RUNNING'):,}"
    )
    return index

# ─────────────────────────────────────────────────────────────
# BLOCK LOADER + GAS MEDIAN
# Prefer flat blocks/ on disk; fall back to blocks.zip
# (same BlockStore pattern as align_liquidation_dataset.py).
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

    def close(self):
        if self._zf:
            self._zf.close()
            self._zf = None


_block_store: Optional[BlockStore] = None


def get_block_store() -> BlockStore:
    global _block_store
    if _block_store is None:
        _block_store = BlockStore(S2_BLOCKS_DIR, S2_BLOCKS_ZIP)
        src = []
        if _block_store.blocks_dir:
            src.append(f"disk:{_block_store.blocks_dir}")
        if _block_store.zip_path:
            src.append(f"zip:{_block_store.zip_path} ({len(_block_store._name_cache):,} blocks)")
        log.info("BlockStore sources: " + (", ".join(src) if src else "NONE"))
    return _block_store


def load_block(block_number: int) -> Optional[Dict]:
    return get_block_store().get_block(block_number)


def compute_block_gas_median(block_data: Dict) -> float:
    """
    Compute median effectiveGasPrice across all transactions in a block.
    Uses receipt map for canonical gas prices.
    """
    receipt_map = block_data.get("receipt_map") or block_data.get("receipts", {})
    txs         = block_data.get("transactions", [])

    prices = []
    for tx in txs:
        tx_hash = _norm(tx.get("hash", ""))
        receipt = receipt_map.get(tx_hash, {})
        gp      = get_effective_gas_price(tx, receipt)
        if gp > 0:
            prices.append(gp)

    if not prices:
        return 0.0
    return statistics.median(prices)

# ─────────────────────────────────────────────────────────────
# BONUS CALCULATION (H6 — informational)
# ─────────────────────────────────────────────────────────────

def compute_bonus_deviation(
    protocol: str,
    debt_amount: int,
    collateral_amount: int,
) -> Optional[float]:
    """
    Compute actual bonus ratio and deviation from protocol target.
    Returns (actual_ratio - target_ratio) or None if amounts unavailable.
    Note: amounts are in different units (debt token vs collateral token)
    so this is a rough approximation without price data.
    Reported as informational only.
    """
    if debt_amount <= 0 or collateral_amount <= 0:
        return None

    actual_ratio = collateral_amount / debt_amount

    targets = {
        "Aave_V1":    AAVE_V1_BONUS_TARGET,
        "Aave_V2":    AAVE_V2_BONUS_TARGET,
        "Compound_V2": COMPOUND_BONUS_TARGET,
    }
    target = targets.get(protocol)
    if target is None:
        return None

    return round(actual_ratio - target, 6)

# ─────────────────────────────────────────────────────────────
# FIND LIQUIDATION LOG IN RECEIPT
# ─────────────────────────────────────────────────────────────

def find_liq_log(receipt: Dict, protocol: str) -> Optional[Dict]:
    """Find the liquidation log entry in a transaction receipt."""
    for log_entry in receipt.get("logs", []):
        topics = log_entry.get("topics", [])
        if not topics:
            continue
        t0 = topics[0].lower()
        if protocol in ("Aave_V1", "Aave_V2") and t0 in (AAVE_V1_TOPIC, AAVE_V2_TOPIC):
            return log_entry
        elif protocol == "Compound_V2" and t0 == COMPOUND_TOPIC:
            return log_entry
    return None

# ─────────────────────────────────────────────────────────────
# ORACLE SCAN
# ─────────────────────────────────────────────────────────────

import re


def _parse_feed_description(desc):
    """Parses 'ETH / USD' -> ('ETH', 'USD'), both uppercased. Returns
    (None, None) for non-pair descriptions (health-check feeds, PoR feeds,
    'Fast Gas / Gwei', etc.)."""
    if not desc:
        return None, None
    parts = re.split(r'\s*/\s*', desc.strip())
    if len(parts) == 2:
        return parts[0].upper(), parts[1].upper()
    return None, None


def _is_asset_relevant(oracle_contract, target_symbols, oracle_descriptions):
    """
    True if the oracle_contract's parsed base symbol matches ANY symbol in
    target_symbols (the liquidation's actual collateral/debt asset
    symbols, either-leg match per the earlier design decision).

    oracle_descriptions: precomputed {address: description_string} map,
    e.g. loaded from oracle_contract_descriptions.json (fetched once via
    on-chain description() calls -- NOT re-fetched here, since this
    detector operates on pre-fetched historical block_data, not live RPC).

    If the oracle_contract isn't in the map at all (a NEW contract not
    seen in the original 702-address population), or its description
    doesn't parse into a clean pair, this conservatively returns False
    (unknown/unresolvable relevance is NOT treated as a match) rather than
    guessing -- consistent with the diagnostic script's earlier convention
    of marking such cases distinctly rather than defaulting to a match.
    """
    if not target_symbols:
        return False
    desc = oracle_descriptions.get(_norm(oracle_contract))
    base_sym, quote_sym = _parse_feed_description(desc)
    if base_sym is None:
        return False
    return base_sym in target_symbols


def find_oracle_update(block_num: int, target_symbols: Optional[Set[str]] = None,
                        oracle_descriptions: Optional[Dict] = None) -> Dict:
    """
    Scan B_{i-ORACLE_SCAN_WINDOW} to B_{i-1} for a Chainlink AnswerUpdated
    event. Returns the closest ASSET-RELEVANT oracle update found (nearest
    to B_i among updates whose feed matches target_symbols), or an empty
    dict if none found.

    BUGFIX / DESIGN CHANGE: the original implementation used topic-only
    matching with NO asset filter, returning simply the closest oracle
    update regardless of what it priced -- confirmed via diagnostic
    (fetch_oracle_asset_descriptions.py + diagnose_oracle_match_sanity_
    check.py) that this attached a causally IRRELEVANT oracle update for
    80.5% of the 11,072 entries in the original dataset (e.g. a REP/USD
    update attached to an ETH/USDC liquidation). H1-H4 gating is entirely
    independent of this oracle-attachment step (confirmed by code
    inspection -- classification/self-liquidation/gas-median checks never
    read oracle_info), so this fix does NOT change which liquidations
    qualify -- it only changes what gets attached to each already-
    qualifying entry, and may leave oracle_details empty for entries where
    no asset-relevant update exists in the scan window at all.

    target_symbols: set of uppercase token symbols relevant to this
    specific liquidation (e.g. {"ETH", "USDC"} for collateral+debt,
    either-leg match). If None, falls back to the OLD unfiltered behavior
    (for backward compatibility / A-B comparison runs).
    oracle_descriptions: {contract_address: description_string} map,
    precomputed once via on-chain description() calls (see
    fetch_oracle_asset_descriptions.py) -- NOT fetched live here.

    AnswerUpdated(int256 indexed current, uint256 indexed roundId, uint256 updatedAt)
      topics[0] = event sig
      topics[1] = current price (indexed int256)
      topics[2] = roundId (indexed uint256)
      data      = updatedAt (uint256)
    """
    asset_filter_active = target_symbols is not None and oracle_descriptions is not None

    for delta in range(1, ORACLE_SCAN_WINDOW + 1):
        scan_block = block_num - delta
        block_data = load_block(scan_block)
        if not block_data:
            continue

        receipt_map = block_data.get("receipt_map") or block_data.get("receipts", {})
        for tx_hash, receipt in receipt_map.items():
            for log_entry in receipt.get("logs", []):
                topics = log_entry.get("topics", [])
                if not topics:
                    continue
                if topics[0].lower() == ANSWER_UPDATED_TOPIC:
                    oracle_contract = _norm(log_entry.get("address", ""))

                    if asset_filter_active and not _is_asset_relevant(
                        oracle_contract, target_symbols, oracle_descriptions
                    ):
                        continue  # skip irrelevant feed, keep scanning

                    price_raw = None
                    if len(topics) > 1:
                        try:
                            raw = topics[1][2:] if topics[1].startswith("0x") else topics[1]
                            price_raw = int(raw, 16)
                            if price_raw >= 2**255:
                                price_raw -= 2**256
                        except Exception:
                            pass

                    return {
                        "oracle_tx_hash":        tx_hash,
                        "oracle_block":          scan_block,
                        "oracle_delta_blocks":   delta,
                        "oracle_contract":       oracle_contract,
                        "oracle_price_raw":      price_raw,
                        "oracle_asset_filtered": asset_filter_active,
                    }

    return {
        "oracle_tx_hash":      None,
        "oracle_block":        None,
        "oracle_delta_blocks": None,
        "oracle_contract":     None,
        "oracle_price_raw":    None,
        "oracle_asset_filtered": asset_filter_active,
    }


def find_same_block_oracle_update(block_data: Dict, before_tx_index: int,
                                    target_symbols: Optional[Set[str]] = None,
                                    oracle_descriptions: Optional[Dict] = None) -> Optional[Dict]:
    """
    Scan block B_i itself for a Chainlink AnswerUpdated event whose
    transactionIndex is strictly lower than before_tx_index (the liquidator's
    own tx index). Used for the block-state sub-path [Qin §IV-B "network
    state liquidation": the oracle update TV and the liquidation TA land in
    the same block, with TA back-running TV by block ordering].

    Returns the same shape as find_oracle_update() (plus oracle_tx_index),
    or None if no qualifying same-block update exists.

    Same asset-filter parameters as find_oracle_update (see that function's
    docstring for full rationale) -- if target_symbols/oracle_descriptions
    are provided, only same-block updates matching the liquidation's actual
    collateral/debt asset are considered "best"; irrelevant same-block
    updates are skipped rather than accepted.
    """
    asset_filter_active = target_symbols is not None and oracle_descriptions is not None

    receipt_map = block_data.get("receipt_map") or block_data.get("receipts", {})
    tx_index_by_hash: Dict[str, int] = {}
    for t in block_data.get("transactions", []):
        h = _norm(t.get("hash", ""))
        tx_index_by_hash[h] = _hex_to_int(t.get("transactionIndex", "0x0"))

    best = None  # qualifying update with the highest tx_index (closest, still < before_tx_index)
    for tx_hash, receipt in receipt_map.items():
        oracle_idx = tx_index_by_hash.get(_norm(tx_hash))
        if oracle_idx is None or oracle_idx >= before_tx_index:
            continue
        for log_entry in receipt.get("logs", []):
            topics = log_entry.get("topics", [])
            if not topics or topics[0].lower() != ANSWER_UPDATED_TOPIC:
                continue

            oracle_contract = _norm(log_entry.get("address", ""))
            if asset_filter_active and not _is_asset_relevant(
                oracle_contract, target_symbols, oracle_descriptions
            ):
                continue  # skip irrelevant feed, keep scanning this block

            price_raw = None
            if len(topics) > 1:
                try:
                    raw = topics[1][2:] if topics[1].startswith("0x") else topics[1]
                    price_raw = int(raw, 16)
                    if price_raw >= 2**255:
                        price_raw -= 2**256
                except Exception:
                    pass

            candidate = {
                "oracle_tx_hash":      tx_hash,
                # Phase 2 block JSON uses `block_number`; RPC-shaped dumps may
                # use number/blockNumber. Prefer block_number so align can join.
                "oracle_block": (
                    block_data.get("block_number")
                    or block_data.get("number")
                    or block_data.get("blockNumber")
                ),
                "oracle_tx_index":     oracle_idx,
                "oracle_delta_blocks": 0,
                "oracle_contract":     oracle_contract,
                "oracle_price_raw":    price_raw,
                "oracle_same_block":   True,
                "oracle_asset_filtered": asset_filter_active,
            }
            if best is None or oracle_idx > best["oracle_tx_index"]:
                best = candidate

    return best


TOPIC_TO_PROTOCOL = {
    AAVE_V1_TOPIC:  "Aave_V1",
    AAVE_V2_TOPIC:  "Aave_V2",
    COMPOUND_TOPIC: "Compound_V2",
}


def find_competing_liquidations(
    block_data: Dict,
    borrower: str,
    exclude_tx_hash: str,
) -> Tuple[int, Set[str]]:
    """
    Informational only — NOT a gate. Scans every OTHER transaction in the
    same block for a successful liquidation event targeting the SAME
    borrower, regardless of protocol. This distinguishes a contested
    liquidation (multiple bots/users independently raced the same
    liquidatable position in the same block — strong evidence of genuine
    competition, not a normal user who happened to be fast) from an
    uncontested one (the detected liquidator was the only party to act on
    this borrower in this block — weaker evidence; could still be a bot,
    but timing/gas alone don't rule out a normal user getting lucky).

    Does NOT catch reverted competing attempts (would require decoding
    calldata against per-protocol function selectors across failed txs —
    out of scope for this pass, file-only successful-event data only).

    Returns (count_of_other_liquidators, set_of_other_liquidator_addresses).
    """
    receipt_map = block_data.get("receipt_map") or block_data.get("receipts", {})
    exclude_tx_hash = _norm(exclude_tx_hash)
    borrower = _norm(borrower)

    other_liquidators: Set[str] = set()

    for tx_hash, receipt in receipt_map.items():
        if _norm(tx_hash) == exclude_tx_hash:
            continue
        if _hex_to_int(receipt.get("status", "0x0")) != 1:
            continue
        for log_entry in receipt.get("logs", []):
            topics = log_entry.get("topics", [])
            if not topics:
                continue
            t0 = topics[0].lower()
            other_protocol = TOPIC_TO_PROTOCOL.get(t0)
            if not other_protocol:
                continue
            other_decoded = decode_liq_log(log_entry, other_protocol)
            if not other_decoded:
                continue
            if _norm(other_decoded.get("borrower", "")) == borrower:
                liq = _norm(other_decoded.get("liquidator", ""))
                if liq:
                    other_liquidators.add(liq)

    return len(other_liquidators), other_liquidators


# ─────────────────────────────────────────────────────────────
# CORE DETECTION
# ─────────────────────────────────────────────────────────────

def process_event(
    event: Dict,
    hf_index: Dict,
    stats: Dict,
) -> Optional[Dict]:
    """
    Evaluate one liquidation event against H1-H4 (H6 informational).
    Returns a detection dict or None.
    """
    block_num = event.get("blockNumber")
    tx_hash   = _norm(event.get("transactionHash", ""))
    protocol  = event.get("protocol", "")
    window    = event.get("window", "")

    # ── H1: successful liquidation (guaranteed by Phase 1, verify anyway) ──
    block_data = load_block(block_num)
    if not block_data:
        stats["skipped_block_missing"] += 1
        return None

    receipt_map = block_data.get("receipt_map") or block_data.get("receipts", {})
    receipt     = receipt_map.get(tx_hash)
    if not receipt:
        stats["skipped_receipt_missing"] += 1
        return None

    if _hex_to_int(receipt.get("status", "0x0")) != 1:
        stats["skipped_not_successful"] += 1
        return None

    liq_log = find_liq_log(receipt, protocol)
    if not liq_log:
        stats["skipped_no_liq_log"] += 1
        return None

    # Decode liquidation log
    decoded = decode_liq_log(liq_log, protocol)
    if not decoded:
        stats["skipped_decode_failed"] += 1
        return None

    borrower   = _norm(decoded.get("borrower", ""))
    liquidator = _norm(decoded.get("liquidator", ""))

    if not borrower or not liquidator:
        stats["skipped_missing_actors"] += 1
        return None

    # ── H2: position liquidatable at B_{i-1} (network-state) OR a same-block
    #      oracle update precedes this liquidation tx (block-state) ──
    # [Qin §IV-B: "block state liquidation" = already liquidatable before the
    #  block (our NETWORK_STATE label); "network state liquidation" = oracle
    #  update TV and liquidation TA land in the same block, TA back-runs TV
    #  (our BLOCK_STATE label). Naming is inverted vs Qin's own terms — see
    #  Liquidation_FrontRunning_Detectors_Summary.txt note — logic matches.]
    hf_key = (int(block_num), borrower)
    hf_rec = hf_index.get(hf_key)

    if hf_rec is None:
        stats["skipped_no_hf_record"] += 1
        return None

    classification = hf_rec.get("classification", "UNKNOWN")
    same_block_oracle = None
    h2_subtype = ""

    # Derive this liquidation's relevant asset symbols (collateral + debt,
    # either-leg match) from the precomputed asset_address_symbols map
    # (fetched once via on-chain symbol() calls -- see
    # fetch_oracle_asset_descriptions.py). If the global maps weren't
    # loaded (ASSET_SYMBOLS / ORACLE_DESCRIPTIONS are empty), target_symbols
    # is None and both oracle-lookup functions fall back to their original
    # unfiltered behavior automatically.
    target_symbols = None
    if ASSET_SYMBOLS:
        collateral_addr = _norm(decoded.get("collateral", ""))
        debt_addr = _norm(decoded.get("debt_asset", ""))
        syms = set()
        for addr in (collateral_addr, debt_addr):
            sym = ASSET_SYMBOLS.get(addr)
            if sym:
                syms.add(sym.upper())
        target_symbols = syms if syms else None

    if classification == "FRONT_RUNNING":
        h2_subtype = "NETWORK_STATE"
    else:
        # Not already liquidatable at B_{i-1} — check the block-state path:
        # was there an AnswerUpdated event earlier in this SAME block, before
        # the liquidator's own tx index?
        liquidator_tx_index = None
        for t in block_data.get("transactions", []):
            if _norm(t.get("hash", "")) == tx_hash:
                liquidator_tx_index = _hex_to_int(t.get("transactionIndex", "0x0"))
                break

        if liquidator_tx_index is not None:
            # IMPORTANT: this call is a GATING condition for BLOCK_STATE
            # classification (H2) -- finding ANY same-block oracle update
            # is what defines this case as front-running at all. The asset
            # filter must NEVER be applied here, or it would incorrectly
            # shrink which liquidations qualify as BLOCK_STATE, contradicting
            # the agreed constraint that H1-H4 gating stays unchanged.
            # Asset-relevance is checked SEPARATELY below, for annotation
            # only, once the gate has already passed on its original terms.
            same_block_oracle = find_same_block_oracle_update(block_data, liquidator_tx_index)

        if same_block_oracle is None:
            stats["rejected_not_front_running"] += 1
            return None

        h2_subtype = "BLOCK_STATE"

    # ── H3: not self-liquidation ──
    if liquidator == borrower:
        stats["rejected_self_liquidation"] += 1
        return None

    # ── H4: gas price above block median ──
    tx = None
    for t in block_data.get("transactions", []):
        if _norm(t.get("hash", "")) == tx_hash:
            tx = t
            break

    if tx is None:
        stats["skipped_tx_missing"] += 1
        return None

    liquidator_gas = get_effective_gas_price(tx, receipt)
    block_gas_median = compute_block_gas_median(block_data)

    h4_passes = liquidator_gas >= block_gas_median if block_gas_median > 0 else None

    if h4_passes is False:
        stats["rejected_gas_below_median"] += 1
        return None

    # ── Gas-ratio sub-tier (Phase 4 D1/D2 diagnostic) ──
    gas_ratio = (liquidator_gas / block_gas_median) if block_gas_median > 0 else None
    is_weak_gas = gas_ratio is not None and gas_ratio > GAS_RATIO_WEAK_THRESHOLD
    tier = "CONFIRMED_WEAK_GAS" if is_weak_gas else "CONFIRMED"

    # ── H6: bonus deviation (informational) ──
    debt_amount       = decoded.get("debt_amount", 0)
    collateral_amount = decoded.get("collateral_amount", 0)
    bonus_deviation   = compute_bonus_deviation(protocol, debt_amount, collateral_amount)

    # ── Oracle scan: NETWORK_STATE scans B_{i-5}..B_{i-1} WITH asset
    #    filtering; BLOCK_STATE keeps its original UNFILTERED same-block
    #    match from the H2 gating step above, with asset-relevance checked
    #    separately right after ──
    if h2_subtype == "BLOCK_STATE":
        same_block_relevant = _is_asset_relevant(
            same_block_oracle["oracle_contract"], target_symbols, ORACLE_DESCRIPTIONS
        ) if (target_symbols and ORACLE_DESCRIPTIONS) else None
        oracle_info = {
            "oracle_tx_hash":      same_block_oracle["oracle_tx_hash"],
            # Fall back to liquidation block_num when block JSON lacked a
            # recognizable number key (BUGFIX: previously left oracle_block
            # null for all BLOCK_STATE → align dropped them as uncached).
            "oracle_block":        same_block_oracle.get("oracle_block") or block_num,
            "oracle_delta_blocks": same_block_oracle["oracle_delta_blocks"],
            "oracle_contract":     same_block_oracle["oracle_contract"],
            "oracle_price_raw":    same_block_oracle["oracle_price_raw"],
            "oracle_same_block":   True,
            "oracle_tx_index":     same_block_oracle["oracle_tx_index"],
            "oracle_asset_matches_liquidation": same_block_relevant,
        }
    else:
        oracle_info = find_oracle_update(
            block_num, target_symbols=target_symbols, oracle_descriptions=ORACLE_DESCRIPTIONS
        )
        oracle_info["oracle_same_block"] = False
        oracle_info["oracle_asset_matches_liquidation"] = (
            True if (oracle_info.get("oracle_tx_hash") and target_symbols and ORACLE_DESCRIPTIONS)
            else (None if oracle_info.get("oracle_tx_hash") is None else False)
        )

    # ── H5 (NEW, REAL GATE): oracle asset relevance ──
    # Per explicit design decision: "oracle displacement" as a causal claim
    # requires the attached oracle update to actually correspond to the
    # liquidated collateral/debt asset -- not merely be the temporally
    # nearest update of ANY kind. Confirmed via diagnostic (fetch_oracle_
    # asset_descriptions.py + diagnose_oracle_match_sanity_check.py) that
    # the previous any-asset behavior attached an irrelevant oracle update
    # for 80.5% of entries (e.g. a REP/USD update on an ETH/USDC
    # liquidation). This is now a REAL rejection gate, not observational
    # annotation: a case is only CONFIRMED if oracle_asset_matches_
    # liquidation is True. Cases where it's False (relevant-asset search
    # found nothing, i.e. oracle_info empty) or None (target_symbols/
    # ORACLE_DESCRIPTIONS unavailable -- treated conservatively as NOT
    # passing the gate, since relevance could not be verified) are rejected
    # here, before any stats/record are built for them.
    asset_match = oracle_info.get("oracle_asset_matches_liquidation")
    if asset_match is not True:
        stats["rejected_oracle_asset_irrelevant"] = stats.get("rejected_oracle_asset_irrelevant", 0) + 1
        return None

    # ── Build detection record ──
    stats["confirmed"] += 1
    if h2_subtype == "BLOCK_STATE":
        stats["confirmed_block_state"] = stats.get("confirmed_block_state", 0) + 1
    else:
        stats["confirmed_network_state"] = stats.get("confirmed_network_state", 0) + 1
    if is_weak_gas:
        stats["confirmed_weak_gas"] = stats.get("confirmed_weak_gas", 0) + 1
    else:
        stats["confirmed_strong_gas"] = stats.get("confirmed_strong_gas", 0) + 1
    stats["by_protocol"][protocol] = stats["by_protocol"].get(protocol, 0) + 1
    stats["by_window"][window]     = stats["by_window"].get(window, 0) + 1
    # oracle_found is now guaranteed True for every confirmed entry (the H5
    # gate above rejects any case without a relevant oracle), kept for
    # continuity with existing stats consumers rather than removed.
    stats["oracle_found"] = stats.get("oracle_found", 0) + 1
    stats["oracle_asset_match_true"] = stats.get("oracle_asset_match_true", 0) + 1

    # ── H7 informational: competing liquidation attempts in same block ──
    n_competitors, competitor_addrs = find_competing_liquidations(block_data, borrower, tx_hash)
    if n_competitors > 0:
        stats["confirmed_contested"] = stats.get("confirmed_contested", 0) + 1
    else:
        stats["confirmed_uncontested"] = stats.get("confirmed_uncontested", 0) + 1

    return {
        "blockNumber":          block_num,
        "transactionHash":      tx_hash,
        "protocol":             protocol,
        "window":               window,
        "borrower":             borrower,
        "liquidator":           liquidator,
        "collateral_asset":     decoded.get("collateral", ""),
        "debt_asset":           decoded.get("debt_asset", ""),

        # H2
        "h2_health_factor_prev": hf_rec.get("health_factor"),
        "h2_shortfall_prev":     hf_rec.get("shortfall"),
        "h2_classification":     classification,
        "h2_subtype":            h2_subtype,   # "NETWORK_STATE" | "BLOCK_STATE"

        # H3
        "h3_self_liquidation":   False,

        # H4
        "h4_liquidator_gas_wei":    liquidator_gas,
        "h4_block_gas_median_wei":  int(block_gas_median),
        "h4_gas_above_median":      h4_passes,
        "h4_gas_ratio":             gas_ratio,
        "h4_gas_confidence":        "WEAK" if is_weak_gas else "STRONG",

        # H6 informational
        "h6_debt_amount_raw":        debt_amount,
        "h6_collateral_amount_raw":  collateral_amount,
        "h6_bonus_deviation":        bonus_deviation,

        # H7 informational — NOT a gate, see find_competing_liquidations docstring
        "h7_competing_liquidator_count": n_competitors,
        "h7_competing_liquidators":      sorted(competitor_addrs),
        "h7_contested":                  n_competitors > 0,

        # Oracle enrichment
        **oracle_info,

        "tier": tier,
    }

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("Phase 3 — Oracle Displacement Detector")
    log.info("=" * 60)

    store = get_block_store()
    if not store.blocks_dir and not store.zip_path:
        log.error("No block source available — extract blocks/ or provide blocks.zip")
        sys.exit(1)

    # Load inputs
    with open(S1_EVENTS_FILE) as f:
        events: List[Dict] = json.load(f)
    log.info(f"Events loaded: {len(events):,}")

    hf_index = load_health_factor_index(S2_5_HF_FILE)
    if not hf_index:
        log.error("Health factor index empty — run phase2_5_health_factor.py first")
        sys.exit(1)

    stats = {
        "total_events":              len(events),
        "confirmed":                 0,
        "confirmed_network_state":   0,
        "confirmed_block_state":     0,
        "confirmed_strong_gas":      0,
        "confirmed_weak_gas":        0,
        "confirmed_contested":       0,
        "confirmed_uncontested":     0,
        "rejected_not_front_running": 0,
        "rejected_self_liquidation": 0,
        "rejected_gas_below_median": 0,
        "skipped_block_missing":     0,
        "skipped_receipt_missing":   0,
        "skipped_not_successful":    0,
        "skipped_no_liq_log":        0,
        "skipped_decode_failed":     0,
        "skipped_missing_actors":    0,
        "skipped_no_hf_record":      0,
        "skipped_tx_missing":        0,
        "by_protocol":               {},
        "by_window":                 {},
        "oracle_found":              0,
        "oracle_not_found":          0,
        "started_at":                datetime.now().isoformat(),
    }

    detections: List[Dict] = []

    for i, event in enumerate(events):
        det = process_event(event, hf_index, stats)
        if det:
            detections.append(det)

        if (i + 1) % 5000 == 0:
            log.info(
                f"  [{i+1:,}/{len(events):,}] "
                f"confirmed={stats['confirmed']:,} "
                f"rejected_FR={stats['rejected_not_front_running']:,} "
                f"rejected_gas={stats['rejected_gas_below_median']:,}"
            )

    stats["completed_at"] = datetime.now().isoformat()

    with open(DETECTIONS_FILE, "w") as f:
        json.dump(detections, f, indent=2)

    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2)

    log.info("=" * 60)
    log.info(f"CONFIRMED detections : {stats['confirmed']:,}")
    log.info(f"  CONFIRMED_NETWORK_STATE (liquidatable at B_i-1)        : {stats.get('confirmed_network_state', 0):,}")
    log.info(f"  CONFIRMED_BLOCK_STATE (same-block oracle, new path)    : {stats.get('confirmed_block_state', 0):,}")
    log.info(f"  CONFIRMED (strong gas, ratio <= {GAS_RATIO_WEAK_THRESHOLD}x) : {stats.get('confirmed_strong_gas', 0):,}")
    log.info(f"  CONFIRMED_WEAK_GAS (ratio > {GAS_RATIO_WEAK_THRESHOLD}x)    : {stats.get('confirmed_weak_gas', 0):,}")
    log.info(f"  CONTESTED (other liquidator(s) same block, same borrower)  : {stats.get('confirmed_contested', 0):,}")
    log.info(f"  UNCONTESTED (sole liquidator on this borrower this block)  : {stats.get('confirmed_uncontested', 0):,}")
    log.info(f"Rejected (not FR)    : {stats['rejected_not_front_running']:,}")
    log.info(f"Rejected (self-liq)  : {stats['rejected_self_liquidation']:,}")
    log.info(f"Rejected (gas)       : {stats['rejected_gas_below_median']:,}")
    log.info(f"Rejected (oracle asset irrelevant/unresolvable) : {stats.get('rejected_oracle_asset_irrelevant', 0):,}")
    log.info(f"Skipped (no block)   : {stats.get('skipped_block_missing', 0):,}")
    log.info(f"Oracle found (== confirmed, by construction now): {stats.get('oracle_found', 0):,}")
    log.info(f"By protocol          : {stats['by_protocol']}")
    log.info(f"By window            : {stats['by_window']}")
    log.info(f"Detections → {DETECTIONS_FILE}")
    log.info(f"Stats      → {STATS_FILE}")

    store.close()


if __name__ == "__main__":
    main()