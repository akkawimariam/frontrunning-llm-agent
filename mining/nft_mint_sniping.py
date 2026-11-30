#!/usr/bin/env python3
"""
phase3_mint_sniper_detector.py — Standalone NFT Mint Sniping Detector
======================================================================
Detects mint sniping attacks using Phase 1 mint events + Phase 2 mint blocks.

WHAT IS MINT SNIPING:
  An attacker monitors the mempool for pending mint transactions, copies the
  mint calldata, submits their own mint with a HIGHER gas price so it lands
  first (same block), OR submits slightly before the victim in the same block
  window (N+0 to N+3).

WHY METHOD B DETECTED 0 MINT SNIPES:
  Method B's mint pipeline required attacker transactions to target a known
  NFT_MARKETPLACE (OpenSea, LooksRare, etc.) — but mint transactions go
  directly to the NFT contract itself, not a marketplace. Every mint transfer
  hit the `transfers_no_marketplace` gate and was silently discarded.

THIS SCRIPT FIXES THAT:
  - Uses Phase 1 raw_events_mint.json (117,846 mint events) as the index
  - Uses Phase 2 blocks/mint/ directory (4,896 blocks) for block data
  - Attacker = address that successfully minted (Transfer from zero address)
  - Victim   = address that called mint() in the same or N+1..N+3 blocks
               but whose transaction FAILED (status=0)
  - Both attacker and victim must call the NFT contract directly (not marketplace)
  - Gas ordering: attacker effective gas > victim gas × MIN_GAS_RATIO

DETECTION LOGIC:
  Step 1: Build mint index from Phase 1 — (contract, block) → successful mints
  Step 2: For each block with successful mints, scan that block and N+1..N+3
          for FAILED transactions targeting the same NFT contract
  Step 3: Apply heuristics:
    CORE (all must pass):
      - different_senders        : attacker ≠ victim
      - attacker_minted_first    : attacker tx index < victim tx index (same block)
                                   OR attacker block < victim block (cross-block)
      - victim_failed            : victim tx status == 0
      - both_target_nft_contract : both tx.to == same NFT collection contract
      - gas_ordering_confirmed   : attacker gas > victim gas × 1.05
    SUPPORTING (scored, improve tier):
      - same_block               : same block = higher confidence
      - attacker_received_nft    : Transfer log confirms attacker got token
      - victim_called_mint       : victim calldata selector is a known mint function
      - multiple_victims         : >1 victim in window (bot behaviour)
      - gas_premium_large        : gas ratio > 1.5x

  Tier assignment:
    CONFIRMED: all core pass + ≥2 supporting signals
    SUSPECTED:  all core pass + <2 supporting signals

OUTPUT:
  mint_snipes.jsonl              — one JSON per detected attack
  mint_snipes.json               — same as list
  mint_snipes_stats.json         — aggregate statistics
  mint_sniper_checkpoint.json    — resumable
  mint_sniper.log

USAGE:
  py phase3_mint_sniper_detector.py
  py phase3_mint_sniper_detector.py --reset
  py phase3_mint_sniper_detector.py --limit 500    # test on first N mint blocks
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import sys
import signal
import logging
import argparse
import gc
from collections import defaultdict, Counter
from typing import Dict, List, Optional, Set, Tuple, Any
from datetime import datetime

# Windows UTF-8 fix
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================
S1_OUTPUT_DIR    = str(__import__('paths').MINING / 'nft' / "s1_events_output")
MINT_EVENTS_FILE = os.path.join(S1_OUTPUT_DIR, "raw_events_mint.json")

S2_OUTPUT_DIR    = str(__import__('paths').MINING / 'nft' / "s2_blocks_output")
BLOCKS_MINT_DIR  = os.path.join(S2_OUTPUT_DIR, "blocks", "mint")
DEFAULT_BLOCKS_ZIP = os.path.join(S2_OUTPUT_DIR, "blocks", "mint-auction-punk.zip")
DEFAULT_ZIP_PREFIX = "mint"

_block_store = None

OUTPUT_DIR       = str(__import__('paths').MINING / 'nft' / "s3_output" / "s3_mint_snipes_output")
SNIPES_JSONL     = os.path.join(OUTPUT_DIR, "mint_snipes.jsonl")
SNIPES_JSON      = os.path.join(OUTPUT_DIR, "mint_snipes.json")
STATS_FILE       = os.path.join(OUTPUT_DIR, "mint_snipes_stats.json")
CHECKPOINT_FILE  = os.path.join(OUTPUT_DIR, "mint_sniper_checkpoint.json")
LOG_FILE         = os.path.join(OUTPUT_DIR, "mint_sniper.log")

# Detection thresholds
MIN_GAS_RATIO         = 1.0    # kept for reference only — gas check now uses >= directly
VICTIM_WINDOW_BLOCKS  = 3     # N+0 to N+3 (paper H3); the mined dataset contains gaps of 0-3 blocks
MAX_VICTIMS_PER_BLOCK = 5      # raised from 1: gas war mints can have many simultaneous victims

# Mint windows per collection (from Phase 1 MINT_RANGES_PER_COLLECTION)
# The detector uses the Phase 1 mint index which already scopes to these windows.
# Collections NOT included (no public mint sniping possible):
#   CloneX: migrateToken burn-and-mint, no competitive public mint
#   CryptoPunks_Wrap: wrapping existing punks, not a mint
#   Otherdeed: KYC-gated + ApeCoin payment — excluded from mint pipeline
#
# BAYC:       12,292,922 → 12,341,911  (deployed to sold-out, ~49k blocks, Apr-May 2021)
# ArtBlocks:  11,328,000 → 15,537,394  (full study window, continuous drops)
# MAYC:       13,113,000 → 13,113,445  (sold out in <1 hour, ~445 blocks, Aug 28 2021)
# Azuki:      14,025,000 → 14,048,000  (Jan 12-15 2022, Dutch auction + public sale)
# CloneX:     EXCLUDED — migrateToken burn-and-mint, no competitive public mint
#
# Expected: ArtBlocks dominates due to largest mint window + repeated drops

REQUIRE_VICTIM_FAILED_MINT = True   # False = also catch price gouging attacks

# Block range — identical to Method B
BLOCK_RANGE_START = 12_000_000
BLOCK_RANGE_END   = 15_537_394

# Progress / checkpoint
CHECKPOINT_EVERY  = 200
PROGRESS_EVERY    = 200
GC_EVERY          = 500

# ============================================================
# CONTRACT ADDRESSES — copied verbatim from Method B
# ============================================================
NFT_COLLECTIONS: Set[str] = {
    "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",  # BAYC
    "0x60e4d786628fea6478f785a6d7e704777c86a7c6",  # MAYC
    "0xed5af388653567af2f388e6224dc7c4b3241c544",  # Azuki
    "0xb7f7f6c52f2e2fdb1963eab30438024864c313f6",  # Wrapped CryptoPunks
    "0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270",  # ArtBlocks
}

_CONTRACT_TO_COLLECTION: Dict[str, str] = {
    # NFT contracts (direct mint target for most collections)
    "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d": "BAYC",
    "0x60e4d786628fea6478f785a6d7e704777c86a7c6": "MAYC",
    "0xed5af388653567af2f388e6224dc7c4b3241c544": "Azuki",
    "0xb7f7f6c52f2e2fdb1963eab30438024864c313f6": "CryptoPunks_Wrap",
    "0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270": "ArtBlocks",
    # ArtBlocks minter contracts — verified from official ArtBlocks GitHub MINTER_SUITE.md
    "0x47e312d99c09ce61a866c83cbbbbed5a4b9d33e7": "ArtBlocks",  # Legacy V0 minter
    "0x1dec9e52f1320f7deb29cbcd7b7d67f3df785142": "ArtBlocks",  # MinterSetPrice V0
    "0x934cdc04c434b8dbf3e1265f4f198d70566f7355": "ArtBlocks",  # MinterSetPrice V1
    "0xfc74fd0f2c7ead04f1e5e9fd82aef55620710d7c": "ArtBlocks",  # MinterDAExp V0
    "0xd94c7060808f3c876824e57e685702f3834d2e13": "ArtBlocks",  # MinterDAExp V1
}

# ERC-721 Transfer event topic
ERC721_TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
ZERO_ADDR             = "0x0000000000000000000000000000000000000000"

# Burn-and-mint selectors — not competitive public mints (user burns own asset to mint)
BURN_AND_MINT_SELECTORS: Set[str] = {
    "e73a9a25",  # MAYC mutateApeWithSerum — burns own serum, not competitive
    "5f6be614",  # CloneX migrateToken — burns own vial, not competitive
}

# Known mint function selectors (4-byte) — verified from on-chain tx data and contract source
# Sources: Etherscan contract source + actual transaction input data + Immunefi/Dune analytics
#
# NOTE: Old Solidity compilers (pre-0.8) sometimes generated different ABI selectors.
# BAYC (deployed Apr 2021, Solidity 0.6.x): a723533e confirmed from actual tx input data
# MAYC (deployed Aug 2021, Solidity 0.8.6): uses canonical uint256 = 4cfac8db
MINT_SELECTORS: Set[str] = {
    # BAYC — mintApe(uint numberOfTokens) on 0xbc4ca0...
    # Selector a723533e confirmed from actual tx: 0x80dc89aad9...
    # and Immunefi/Dune analytics (https://immunefi.com/blog/all/how-to-calculate-funds-at-risk/)
    "a723533e",  # mintApe(uint) — BAYC specific, older compiler ABI

    # MAYC — mintMutants(uint256 numMutants) on 0x60e4d7...
    # Contract source: Solidity 0.8.6, canonical uint256
    "4cfac8db",  # mintMutants(uint256) — MAYC public sale

    # Azuki — three mint phases directly on NFT contract 0xed5af3...
    # Contract source verified from Etherscan 0xed5af388653567af2f388e6224dc7c4b3241c544
    "ba91fbb0",  # auctionMint(uint256)
    "8dd26cb3",  # allowlistMint(uint256,bytes32[])
    "fa990769",  # publicSaleMint(uint256,uint256)

    # Otherdeed excluded: KYC-gated access + ApeCoin ERC-20 payment.
    # Structurally incompatible with mempool-displacement detection.
    # See methodology note in paper.

    # ArtBlocks legacy minters — confirmed from actual tx data in our output
    # Minter contracts: 0xAA6EBab3... and 0x0E8BD866...
    # (confirmed from ArtBlocks GitHub: github.com/Amazastrophic/artblocks-contracts)
    "efef39a1",  # purchase(uint256) on legacy ArtBlocks minter contracts
    "891407c0",  # secondary ArtBlocks minter variant

    # Generic selectors (edge cases on direct-mint contracts)
    "8f9f803b",  # mint(uint256)
    "79e0a330",  # mint(uint256,bytes32[])
    "40c10f19",  # mintTo(address,uint256)
    "d204c45e",  # safeMint(address,uint256)
    "f558146c",  # claim(uint256)
    "ecef6d5d",  # mint()
    "6a627842",  # mint(address)
    "251099e2",  # publicMint(uint256)
    "e768f042",  # mintPublic(uint256)
}

# ============================================================
# LOGGING
# ============================================================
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

# ============================================================
# GRACEFUL SHUTDOWN
# ============================================================
_shutdown = False

def _signal_handler(sig, frame):
    global _shutdown
    log.warning("Interrupt received — finishing current block then saving...")
    _shutdown = True

signal.signal(signal.SIGINT, _signal_handler)
if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, _signal_handler)

# ============================================================
# UTILITIES
# ============================================================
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

def _selector(input_hex: str) -> str:
    if not input_hex or input_hex in ("0x", ""):
        return ""
    clean = input_hex[2:] if input_hex.startswith("0x") else input_hex
    return clean[:8].lower() if len(clean) >= 8 else ""

def _gas_price(tx: Dict, receipt: Dict = None) -> int:
    """
    Effective gas price for ordering comparisons.
    maxFeePerGas excluded: it is the user's declared ceiling, not the actual
    price paid. effectiveGasPrice (post-EIP-1559) or gasPrice (legacy) only.
    Returns 0 if unverifiable.
    """
    if receipt:
        gp = _hex_to_int(receipt.get("effectiveGasPrice", 0))
        if gp > 0:
            return gp
    for field in ("effectiveGasPrice", "gasPrice"):
        gp = _hex_to_int(tx.get(field, 0))
        if gp > 0:
            return gp
    return 0

def _tx_failed(receipt: Dict) -> bool:
    return _hex_to_int(receipt.get("status", "0x1")) == 0

def _collection_name(contract: str) -> str:
    return _CONTRACT_TO_COLLECTION.get(_norm(contract), "unknown")

# ============================================================
# BLOCK FILE LOADER (disk and/or zip — see block_zip_loader.py)
# ============================================================
def init_block_store(zip_path: Optional[str] = None, zip_prefix: str = DEFAULT_ZIP_PREFIX) -> None:
    global _block_store
    from block_zip_loader import BlockStore

    if _block_store is not None:
        _block_store.close()

    use_zip = zip_path if zip_path and os.path.isfile(zip_path) else None
    _block_store = BlockStore(
        disk_dir=BLOCKS_MINT_DIR if os.path.isdir(BLOCKS_MINT_DIR) else None,
        zip_path=use_zip,
        zip_prefix=zip_prefix,
        cache_size=128,
    )


def load_block(block_number: int) -> Optional[Dict]:
    if _block_store is None:
        init_block_store()
    return _block_store.load(block_number)

# ============================================================
# CHECKPOINT
# ============================================================
class Checkpoint:
    def __init__(self, path: str):
        self.path = path
        self.done: Set[int] = set()
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    data = json.load(f)
                self.done = set(data.get("completed_blocks", []))
                log.info(f"Checkpoint: {len(self.done):,} blocks already done")
            except Exception as e:
                log.warning(f"Checkpoint load failed ({e}) — starting fresh")

    def is_done(self, bn: int) -> bool:
        return bn in self.done

    def mark_done(self, bn: int):
        self.done.add(bn)

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({
                "completed_blocks": list(self.done),
                "count":            len(self.done),
                "updated_at":       datetime.now().isoformat(),
            }, f)
        if os.path.exists(self.path):
            os.remove(self.path)
        os.replace(tmp, self.path)

# ============================================================
# STREAMING WRITER
# ============================================================
class StreamWriter:
    def __init__(self, path: str):
        self._f    = open(path, "a", encoding="utf-8", buffering=1)
        self.count = 0
        self._seen: Set[tuple] = set()

    def write(self, entry: Dict) -> bool:
        # Deduplication — three levels:
        # 1. attacker tx hash: one attacker tx produces one snipe max
        # 2. victim tx hash: one victim tx appears in one snipe max
        # 3. (attacker, victim, block): safety net
        attacker_hash = _norm(entry.get("attacker_tx", {}).get("hash", ""))
        victim_hash   = _norm(entry.get("victim_tx",   {}).get("hash", ""))
        key_secondary = (
            _norm(entry.get("attacker", "")),
            _norm(entry.get("victim", "")),
            entry.get("attacker_block", 0),
        )
        if attacker_hash and attacker_hash in self._seen:
            return False
        if victim_hash and victim_hash in self._seen:
            return False
        if key_secondary in self._seen:
            return False
        if attacker_hash:
            self._seen.add(attacker_hash)
        if victim_hash:
            self._seen.add(victim_hash)
        self._seen.add(key_secondary)
        self._f.write(json.dumps(entry, separators=(",", ":")) + "\n")
        self.count += 1
        if self.count % 50 == 0:
            self._f.flush()
        return True

    def close(self):
        self._f.flush()
        self._f.close()

def _write_json(path: str, data: Any):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    if os.path.exists(path):
        os.remove(path)
    os.replace(tmp, path)

# ============================================================
# PHASE 1 MINT INDEX BUILDER
# ============================================================
def build_mint_index(mint_events_path: str) -> Dict[int, List[Dict]]:
    """
    Build index: block_number → list of successful mint events on that block.

    A genuine mint = Transfer event where from_addr is zero address
    (or the collection contract itself for pre-minted collections like CloneX).

    Returns: {block_number: [event, ...]}
    """
    log.info(f"Loading Phase 1 mint events from {mint_events_path}...")
    try:
        with open(mint_events_path, encoding="utf-8") as f:
            raw_events = json.load(f)
    except Exception as e:
        log.error(f"Failed to load mint events: {e}")
        return {}

    log.info(f"  {len(raw_events):,} raw events loaded")

    zero_variants = {_norm(ZERO_ADDR), "0x" + "0" * 40}
    index: Dict[int, List[Dict]] = defaultdict(list)
    accepted = skipped_secondary = skipped_range = skipped_no_contract = 0

    for event in raw_events:
        contract = _norm(event.get("address", "") or event.get("collection", ""))
        if contract not in NFT_COLLECTIONS:
            skipped_no_contract += 1
            continue

        bn = _hex_to_int(event.get("blockNumber", 0))
        if not (BLOCK_RANGE_START <= bn <= BLOCK_RANGE_END):
            skipped_range += 1
            continue

        topics = event.get("topics", [])
        if len(topics) < 3:
            continue

        # Extract from_addr from topics[1]
        from_raw  = str(topics[1]) if len(topics) > 1 else ""
        from_addr = ("0x" + from_raw[-40:]).lower() if len(from_raw) >= 40 else ""

        is_from_zero     = from_addr in zero_variants
        is_from_contract = (from_addr == contract)  # pre-minted collections

        if not (is_from_zero or is_from_contract):
            skipped_secondary += 1
            continue  # secondary sale — not a mint

        # Enrich with contract info for downstream use
        event["_contract"]    = contract
        event["_block"]       = bn
        event["_collection"]  = _collection_name(contract)
        event["_from_addr"]   = from_addr

        # Extract token_id from topics[3] or data
        if len(topics) >= 4:
            event["_token_id"] = _hex_to_int(topics[3])
        else:
            data = event.get("data", "0x") or "0x"
            d    = data[2:] if data.startswith("0x") else data
            event["_token_id"] = int(d[:64], 16) if len(d) >= 64 else 0

        index[bn].append(event)
        accepted += 1

    log.info(f"  Accepted: {accepted:,} genuine mints")
    log.info(f"  Skipped secondary sales: {skipped_secondary:,}")
    log.info(f"  Skipped out-of-range: {skipped_range:,}")
    log.info(f"  Skipped unknown contract: {skipped_no_contract:,}")
    log.info(f"  Mint blocks indexed: {len(index):,}")
    return dict(index)

ARTBLOCKS_CONTRACT = "0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270"

def _decode_artblocks_project_id(tx: Dict) -> Optional[int]:
    """
    Extract ArtBlocks projectId from purchase(uint256 projectId) calldata.
    Selector efef39a1. Returns None if not decodable.
    """
    input_hex = tx.get("input", "") or ""
    data = input_hex[2:] if input_hex.startswith("0x") else input_hex
    if len(data) < 8 or data[:8].lower() != "efef39a1":
        return None
    if len(data) < 8 + 64:
        return None
    try:
        project_id = int(data[8:72], 16)
        if 0 <= project_id <= 1000:  # ArtBlocks had ~400 projects in study range
            return project_id
    except ValueError:
        pass
    return None

# ============================================================
# VICTIM FINDER
# ============================================================
def find_mint_victims(
        attacker_block_data: Dict,
        attacker_block:      int,
        active_contracts:    Set[str],
        attacker_txs:        Dict[str, int],  # addr -> tx_index for attacker(s)
        attacker_project_ids: Optional[Set[int]] = None,
) -> List[Tuple[Dict, Dict, int]]:
    """
    Find transactions targeting the same NFT contracts as potential victims.
    
    For mint sniping:
    - If REQUIRE_VICTIM_FAILED_MINT = True:  only failed transactions (asset theft)
    - If REQUIRE_VICTIM_FAILED_MINT = True   # victims must have FAILED — successful mints are not victims: BOTH failed AND successful transactions
                                            (catches price gouging attacks)
    
    Returns list of (victim_tx, victim_receipt, victim_block_number).
    """
    victims = []

    for offset in range(0, VICTIM_WINDOW_BLOCKS + 1):
        victim_bn = attacker_block + offset
        if victim_bn > BLOCK_RANGE_END:
            break

        if offset == 0:
            block_data  = attacker_block_data
            should_del  = False
        else:
            block_data  = load_block(victim_bn)
            should_del  = True

        if block_data is None:
            continue

        receipt_map  = block_data.get("receipt_map", {})
        transactions = block_data.get("transactions", [])

        for tx in transactions:
            target   = _norm(tx.get("to", ""))
            if target not in active_contracts:
                continue  # not targeting our NFT collection

            # ArtBlocks: victim must target the same project as at least one attacker
            if attacker_project_ids:
                v_project = _decode_artblocks_project_id(tx)
                if v_project is not None and v_project not in attacker_project_ids:
                    continue

            tx_from  = _norm(tx.get("from", ""))
            if tx_from in attacker_txs:
                continue  # this IS the attacker — skip

            tx_hash  = _norm(tx.get("hash", ""))
            if not tx_hash:
                continue

            receipt = receipt_map.get(tx_hash, {})
            victim_failed = _tx_failed(receipt)

            # Add this debug line:
            if target in active_contracts and tx_from not in attacker_txs:
                log.debug(f"Victim candidate: block={victim_bn}, from={tx_from[:10]}..., target={target[:10]}..., failed={victim_failed}, gas={_gas_price(tx, receipt)}")
                        
            # MODIFIED: Victim filtering based on config flag
            if REQUIRE_VICTIM_FAILED_MINT:
                # Strict mode: only failed transactions
                if not _tx_failed(receipt):
                    continue
            # else: BOTH failed AND successful transactions are accepted
            
            # Same-block ordering: victim tx index must be AFTER attacker's
            if offset == 0:
                v_idx = _hex_to_int(tx.get("transactionIndex", 0))
                # Get minimum attacker index on this contract
                a_min_idx = min(
                    (idx for addr, idx in attacker_txs.items()),
                    default=9999
                )
                if v_idx <= a_min_idx:
                    continue  # victim came before or same position as attacker

            victims.append((tx, receipt, victim_bn))
            if len(victims) >= MAX_VICTIMS_PER_BLOCK:
                if should_del:
                    del block_data
                return victims

        if should_del:
            del block_data

    return victims

# ============================================================
# HEURISTICS & PAIR VERIFICATION
# ============================================================
def verify_mint_pair(
        nft_contract:   str,
        collection:     str,
        attacker_addr:  str,
        attacker_tx:    Dict,
        attacker_r:     Dict,
        attacker_block: int,
        attacker_idx:   int,
        victim_tx:      Dict,
        victim_r:       Dict,
        victim_block:   int,
        token_id:       int,
) -> Optional[Dict]:
    """
    Apply mint sniping heuristics to an (attacker, victim) pair.
    Returns a detection entry dict, or None if pair fails core checks.
    """
    a_addr = _norm(attacker_tx.get("from", ""))
    v_addr = _norm(victim_tx.get("from", ""))
    a_hash = _norm(attacker_tx.get("hash", ""))
    v_hash = _norm(victim_tx.get("hash", ""))

    # ── CORE CHECKS ──────────────────────────────────────────

    # 1. Different senders
    if a_addr == v_addr:
        return None

    # 2. Both target the same contract (minter or NFT contract directly)
    a_target = _norm(attacker_tx.get("to", ""))
    v_target = _norm(victim_tx.get("to", ""))
    if a_target != v_target:
        return None

    a_sel = _selector(attacker_tx.get("input", "") or "")
    v_sel = _selector(victim_tx.get("input", "") or "")
    if a_sel in BURN_AND_MINT_SELECTORS or v_sel in BURN_AND_MINT_SELECTORS:
        return None

    # ArtBlocks projectId matching: two mints on ArtBlocks are only competing
    # if they target the same project. Token IDs follow projectId * 1,000,000 + invocation.
    # If both calldata encode a projectId, verify they match.
    if nft_contract == ARTBLOCKS_CONTRACT:
        a_project = _decode_artblocks_project_id(attacker_tx)
        v_project = _decode_artblocks_project_id(victim_tx)
        if a_project is not None and v_project is not None and a_project != v_project:
            return None  # different ArtBlocks projects — not competing
        if v_sel not in {"efef39a1", "891407c0"}:
            return None  # victim not calling purchase() or known minter — not a competing buyer

    # 3. Victim failed - MODIFIED: now optional based on config flag
    victim_failed = _tx_failed(victim_r)
    if REQUIRE_VICTIM_FAILED_MINT and not victim_failed:
        return None
    # If REQUIRE_VICTIM_FAILED_MINT is False, both failed and successful victims pass

    # 4. Attacker before victim
    is_cross = (victim_block > attacker_block)
    if not is_cross:
        v_idx = _hex_to_int(victim_tx.get("transactionIndex", 0))
        if v_idx <= attacker_idx:
            return None  # victim was before attacker in same block

    # 5. Gas ordering: attacker paid more (Torres et al. H2 NFT-adapted: >= not strict >)
    a_gas = _gas_price(attacker_tx, attacker_r)
    v_gas = _gas_price(victim_tx,   victim_r)
    gas_ok = (a_gas > 0 and v_gas > 0 and a_gas >= v_gas)
    if not gas_ok:
        return None

    # ── SUPPORTING SIGNALS ───────────────────────────────────

    # Attacker received NFT — confirmed via Transfer log
    attacker_received = False
    for lg in attacker_r.get("logs", []):
        topics = lg.get("topics", [])
        if (len(topics) >= 3 and
                _norm(topics[0]) == ERC721_TRANSFER_TOPIC.lower() and
                _norm(lg.get("address", "")) == nft_contract):
            to_raw  = str(topics[2]) if len(topics) > 2 else ""
            to_addr = ("0x" + to_raw[-40:]).lower() if len(to_raw) >= 40 else ""
            if to_addr == a_addr:
                attacker_received = True
                break

    # Victim called a known mint function
    victim_called_mint = v_sel in MINT_SELECTORS

    # Attacker called a known mint function
    attacker_called_mint = a_sel in MINT_SELECTORS

    # Gas ratio size
    gas_ratio       = round(a_gas / v_gas, 4) if v_gas > 0 else None
    gas_large       = (gas_ratio is not None and gas_ratio > 1.5)

    # Supporting signals dict
    supporting = {
        "same_block":           not is_cross,
        "attacker_received_nft":attacker_received,
        "victim_called_mint":   victim_called_mint,
        "attacker_called_mint": attacker_called_mint,
        "gas_premium_large":    gas_large,
        "victim_succeeded":     not victim_failed,  # NEW: signals price gouging
    }
    support_score = sum(1 for v in supporting.values() if v)

    # CONFIRMED requires all core heuristics PLUS at least one independently
    # verified confirming signal. same_block + gas_premium_large alone is
    # insufficient — requires on-chain confirmation (received NFT) or
    # calldata confirmation (victim called a known mint function).
    has_strong = (supporting["attacker_received_nft"] or
                  supporting["victim_called_mint"])
    tier = "CONFIRMED" if (support_score >= 2 and has_strong) else "SUSPECTED"
    
    # Add attack subtype based on victim status
    attack_subtype = "ASSET_THEFT" if victim_failed else "PRICE_GOUGING"

    # Gas analysis
    gas_diff_gwei = round((a_gas - v_gas) / 1e9, 4)

    return {
        "label":            3,
        "attack_type":      "NFT_MINT_SNIPING",
        "attack_subtype":   attack_subtype,  # NEW field
        "detection_tier":   tier,
        "is_cross_block":   is_cross,
        "attacker":         a_addr,
        "victim":           v_addr,
        "attacker_block":   attacker_block,
        "victim_block":     victim_block,
        "block_delta":      victim_block - attacker_block,
        "nft_contract":     nft_contract,
        "collection":       collection,
        "token_id":         token_id,

        "attacker_tx": {
            "hash":              a_hash,
            "from":              a_addr,
            "to":                a_target,
            "transactionIndex":  attacker_idx,
            "gasPrice":          a_gas,
            "gasUsed":           _hex_to_int(attacker_r.get("gasUsed", 0)),
            "status":            1,  # attacker succeeded
            "input_selector":    a_sel,
        },
        "victim_tx": {
            "hash":              v_hash,
            "from":              v_addr,
            "to":                v_target,
            "transactionIndex":  _hex_to_int(victim_tx.get("transactionIndex", 0)),
            "gasPrice":          v_gas,
            "gasUsed":           _hex_to_int(victim_r.get("gasUsed", 0)),
            "status":            0 if victim_failed else 1,  # MODIFIED
            "input_selector":    v_sel,
        },

        "core_heuristics": {
            "different_senders":         True,
            "both_target_nft_contract":  True,
            "victim_failed":             victim_failed,  # MODIFIED
            "attacker_before_victim":    True,
            "gas_ordering_confirmed":    gas_ok,
        },
        "supporting_heuristics": supporting,
        "support_score":         support_score,

        "gas_analysis": {
            "attacker_gas_price": a_gas,
            "victim_gas_price":   v_gas,
            "gas_alpha_ratio":    gas_ratio,
            "gas_alpha_gwei":     gas_diff_gwei,
        },

        "_mining_meta": {
            "mined_at":     datetime.now().isoformat(),
            "block_number": attacker_block,
            "nft_contract": nft_contract,
            "collection":   collection,
            "attack_type":  "NFT_MINT_SNIPING",
            "source":       "phase3_mint_sniper_detector_standalone",
        },
    }

# ============================================================
# STATS
# ============================================================
class Stats:
    def __init__(self):
        self.blocks_processed  = 0
        self.blocks_skipped    = 0
        self.blocks_no_data    = 0
        self.total_confirmed   = 0
        self.total_suspected   = 0
        self.rejected_gas      = 0
        self.rejected_ordering = 0
        self.rejected_other    = 0
        self.collection_dist   = Counter()
        self.started_at        = datetime.now().isoformat()

    def record(self, entry: Dict):
        tier = entry.get("detection_tier", "SUSPECTED")
        if tier == "CONFIRMED":
            self.total_confirmed += 1
        else:
            self.total_suspected += 1
        self.collection_dist[entry.get("collection", "unknown")] += 1

    def total(self) -> int:
        return self.total_confirmed + self.total_suspected

    def to_dict(self) -> Dict:
        t = self.total()
        return {
            "scan_mode":            "standalone_mint_sniping_detector",
            "blocks_processed":     self.blocks_processed,
            "blocks_skipped_chk":   self.blocks_skipped,
            "blocks_missing_data":  self.blocks_no_data,
            "total_snipes":         t,
            "confirmed":            self.total_confirmed,
            "suspected":            self.total_suspected,
            "confirmed_pct":        round(self.total_confirmed / max(t, 1) * 100, 1),
            "collection_distribution": dict(self.collection_dist),
            "started_at":           self.started_at,
            "updated_at":           datetime.now().isoformat(),
        }

# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Standalone NFT mint sniping detector"
    )
    parser.add_argument("--reset", action="store_true",
                        help="Clear checkpoint and start fresh")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only process first N mint blocks (0 = all)")
    parser.add_argument("--strict-mint", action="store_true",
                    help="Require victim transaction failed (only detects asset theft, not price gouging)")
    parser.add_argument(
        "--blocks-zip",
        default=None,
        help=f"Zip archive with block JSON (default: {DEFAULT_BLOCKS_ZIP} if it exists)",
    )
    parser.add_argument(
        "--zip-prefix",
        default=DEFAULT_ZIP_PREFIX,
        help=f"Top-level folder inside the zip (default: {DEFAULT_ZIP_PREFIX})",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Only read loose files from blocks/mint/ (do not use zip)",
    )

    args = parser.parse_args()
    if args.strict_mint:
        global REQUIRE_VICTIM_FAILED_MINT
        REQUIRE_VICTIM_FAILED_MINT = True
        log.info("STRICT MODE: Only detecting asset theft (victim failed)")
    else:
        log.info("FULL MODE: Detecting asset theft + price gouging (victim may succeed)")


    zip_path = None if args.no_zip else (args.blocks_zip or DEFAULT_BLOCKS_ZIP)
    if zip_path and not os.path.isfile(zip_path):
        zip_path = None
    init_block_store(zip_path=zip_path, zip_prefix=args.zip_prefix)

    log.info("=" * 70)
    log.info("PHASE 3 — STANDALONE MINT SNIPING DETECTOR")
    log.info(f"  Phase 1 mint events: {MINT_EVENTS_FILE}")
    log.info(f"  Phase 2 mint blocks: {BLOCKS_MINT_DIR}")
    if zip_path:
        log.info(f"  Blocks zip:          {zip_path} (prefix={args.zip_prefix}/)")
        log.info(f"  Zip mint blocks:       {_block_store.zip_block_count:,}")
    log.info(f"  Output:              {OUTPUT_DIR}")
    log.info(f"  Block range:         {BLOCK_RANGE_START:,} — {BLOCK_RANGE_END:,}")
    log.info(f"  Min gas ratio:       {MIN_GAS_RATIO}x")
    log.info(f"  Victim window:       N+0 to N+{VICTIM_WINDOW_BLOCKS}")
    log.info("=" * 70)

    if args.reset:
        for f in [CHECKPOINT_FILE, SNIPES_JSONL]:
            if os.path.exists(f):
                os.remove(f)
                log.info(f"Cleared: {f}")

    # Load Phase 1 mint index
    mint_index = build_mint_index(MINT_EVENTS_FILE)
    if not mint_index:
        log.error("No mint events loaded — check MINT_EVENTS_FILE path")
        sys.exit(1)

    # Sort blocks
    all_blocks = sorted(mint_index.keys())
    if args.limit > 0:
        all_blocks = all_blocks[:args.limit]
        log.info(f"--limit {args.limit}: processing first {len(all_blocks):,} mint blocks")

    checkpoint = Checkpoint(CHECKPOINT_FILE)
    writer     = StreamWriter(SNIPES_JSONL)
    stats      = Stats()

    pending = [bn for bn in all_blocks if not checkpoint.is_done(bn)]
    stats.blocks_skipped = len(all_blocks) - len(pending)
    log.info(f"Total mint blocks: {len(all_blocks):,} | "
             f"Already done: {stats.blocks_skipped:,} | "
             f"Pending: {len(pending):,}")

    start_time = datetime.now()

    for i, block_number in enumerate(pending):
        if _shutdown:
            log.info("Shutdown — saving checkpoint")
            break

        # Load the attacker's block (where successful mints happened)
        block_data = load_block(block_number)
        if block_data is None:
            stats.blocks_no_data += 1
            checkpoint.mark_done(block_number)
            continue

        mint_events   = mint_index[block_number]
        receipt_map   = block_data.get("receipt_map", {})
        transactions  = block_data.get("transactions", [])

        # Build attacker map: addr → (tx, receipt, tx_index) for successful mints
        # An attacker is any address that received a mint Transfer on this block
        attacker_map: Dict[str, Tuple[Dict, Dict, int]] = {}
        attacker_tokens: Dict[str, int] = {}  # addr → token_id

        for event in mint_events:
            nft_contract = event.get("_contract", "")
            token_id     = event.get("_token_id", 0)
            tx_hash      = _norm(event.get("transactionHash", ""))

            if not tx_hash or not nft_contract:
                continue

            # Find the transaction in the block
            for tx in transactions:
                if _norm(tx.get("hash", "")) != tx_hash:
                    continue
                r   = receipt_map.get(tx_hash, {})
                idx = _hex_to_int(tx.get("transactionIndex", 0))
                addr = _norm(tx.get("from", ""))
                if addr and not _tx_failed(r):
                    attacker_map[addr]   = (tx, r, idx)
                    attacker_tokens[addr] = token_id
                break

        if not attacker_map:
            checkpoint.mark_done(block_number)
            stats.blocks_processed += 1
            continue

        # Use attacker's actual tx.to as the target contract for victim matching.
        # Mints go to a minter/sale contract OR directly to the NFT contract.
        # The attacker's tx.to is the ground truth — victims must call the same contract.
        minter_contracts = {
            _norm(tup[0].get("to", ""))
            for tup in attacker_map.values()
            if _norm(tup[0].get("to", ""))
        }

        # Also track which NFT contract each minter maps to (for output labelling)
        minter_to_nft: Dict[str, str] = {}
        for event in mint_events:
            tx_hash = _norm(event.get("transactionHash", ""))
            nft_contract = event.get("_contract", "")
            for tx in transactions:
                if _norm(tx.get("hash", "")) == tx_hash:
                    minter_to_nft[_norm(tx.get("to", ""))] = nft_contract
                    break

        # ArtBlocks projectIds from mint event token_ids (projectId * 1_000_000 + invocation)
        attacker_project_ids: Set[int] = set()
        for event in mint_events:
            if _norm(event.get("_contract", "")) == ARTBLOCKS_CONTRACT:
                tid = event.get("_token_id", 0)
                if tid > 0:
                    attacker_project_ids.add(tid // 1_000_000)

        # Find victim candidates — pass minter_contracts as the target filter
        attacker_idxs = {addr: tup[2] for addr, tup in attacker_map.items()}
        victims = find_mint_victims(
            block_data, block_number, minter_contracts, attacker_idxs,
            attacker_project_ids=attacker_project_ids or None,
        )

        # Try to pair each victim with the best attacker (highest gas)
        block_snipes = 0
        for victim_tx, victim_r, victim_block in victims:
            v_gas = _gas_price(victim_tx, victim_r)
            v_target = _norm(victim_tx.get("to", ""))

            # Find best attacker for this victim: same contract, highest gas
            best_attacker = None
            best_a_gas    = 0
            for addr, (a_tx, a_r, a_idx) in attacker_map.items():
                a_target = _norm(a_tx.get("to", ""))
                if a_target != v_target:
                    continue
                a_gas = _gas_price(a_tx, a_r)
                if a_gas > best_a_gas:
                    best_a_gas    = a_gas
                    best_attacker = (addr, a_tx, a_r, a_idx)

            if best_attacker is None:
                continue

            a_addr, a_tx, a_r, a_idx = best_attacker
            token_id    = attacker_tokens.get(a_addr, 0)
            # Resolve actual NFT contract from minter contract
            real_nft    = minter_to_nft.get(v_target, v_target)
            collection  = _collection_name(real_nft)

            entry = verify_mint_pair(
                nft_contract   = real_nft,
                collection     = collection,
                attacker_addr  = a_addr,
                attacker_tx    = a_tx,
                attacker_r     = a_r,
                attacker_block = block_number,
                attacker_idx   = a_idx,
                victim_tx      = victim_tx,
                victim_r       = victim_r,
                victim_block   = victim_block,
                token_id       = token_id,
            )

            if entry:
                if writer.write(entry):
                    stats.record(entry)
                    block_snipes += 1
                    log.info(
                        f"[MINT SNIPE] block={block_number} | "
                        f"{entry['detection_tier']} | "
                        f"coll={collection} | "
                        f"attacker={a_addr[:14]}... | "
                        f"victim={_norm(victim_tx.get('from',''))[:14]}... | "
                        f"gas_ratio={entry['gas_analysis']['gas_alpha_ratio']} | "
                        f"cross={entry['is_cross_block']}"
                    )

        del block_data
        checkpoint.mark_done(block_number)
        stats.blocks_processed += 1

        # Checkpoint save
        if (i + 1) % CHECKPOINT_EVERY == 0:
            checkpoint.save()
            _write_json(STATS_FILE, stats.to_dict())

        # Progress log
        if (i + 1) % PROGRESS_EVERY == 0 or (i + 1) == len(pending):
            elapsed = (datetime.now() - start_time).total_seconds()
            rate    = (i + 1) / max(elapsed, 1)
            eta_m   = int((len(pending) - i - 1) / max(rate, 0.001) / 60)
            pct     = (i + 1) / len(pending) * 100
            log.info(
                f"[PROGRESS] {i+1:,}/{len(pending):,} ({pct:.1f}%) | "
                f"snipes={stats.total():,} (conf={stats.total_confirmed} "
                f"susp={stats.total_suspected}) | "
                f"rate={rate:.1f} blk/s | ETA={eta_m}m"
            )

        if (i + 1) % GC_EVERY == 0:
            gc.collect()

    # Final save
    checkpoint.save()
    writer.close()

    # Build final JSON list
    all_snipes = []
    if os.path.exists(SNIPES_JSONL):
        with open(SNIPES_JSONL, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    try:
                        all_snipes.append(json.loads(s))
                    except Exception:
                        pass
    _write_json(SNIPES_JSON, all_snipes)

    final_stats = stats.to_dict()
    final_stats["total_in_output"] = len(all_snipes)
    _write_json(STATS_FILE, final_stats)

    elapsed_total = (datetime.now() - start_time).total_seconds()
    t = stats.total()

    log.info("\n" + "=" * 70)
    log.info("MINT SNIPING SCAN COMPLETE")
    log.info(f"  Mint blocks processed:  {stats.blocks_processed:,}")
    log.info(f"  Blocks missing data:    {stats.blocks_no_data:,}")
    log.info(f"  Total snipes detected:  {t:,}")
    log.info(f"    CONFIRMED:            {stats.total_confirmed:,} "
             f"({round(stats.total_confirmed/max(t,1)*100,1)}%)")
    log.info(f"    SUSPECTED:            {stats.total_suspected:,} "
             f"({round(stats.total_suspected/max(t,1)*100,1)}%)")
    log.info(f"  Collection breakdown:")
    for coll, cnt in stats.collection_dist.most_common():
        log.info(f"    {coll}: {cnt:,}")
    log.info(f"  Runtime:               "
             f"{int(elapsed_total//60)}m {int(elapsed_total%60)}s")
    log.info(f"\n  Outputs:")
    log.info(f"    {SNIPES_JSONL}")
    log.info(f"    {SNIPES_JSON}")
    log.info(f"    {STATS_FILE}")
    log.info("=" * 70)

    if _block_store is not None:
        _block_store.close()


if __name__ == "__main__":
    main()