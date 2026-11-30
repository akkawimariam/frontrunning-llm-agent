#!/usr/bin/env python3
"""
Script 3 — NFT Buy Displacement Detector (Method B — Standalone)
=============================================================
Detection Method B: Event-index-driven displacement detector.
Standalone version — displacement only.
Mint sniping and suppression detection are handled by separate scripts:
  - phase3_mint_sniper_detector.py
  - phase3_suppression_scanner.py

Block range studied: ~12,000,000 – 15,537,394 (Apr 2021 – Sep 2022, pre-merge)
Collections: BAYC, MAYC, Azuki, CloneX, Otherdeed, Wrapped CryptoPunks, ArtBlocks
Marketplaces: OpenSea Wyvern v1/v2, OpenSea Seaport 1.1–1.5, LooksRare, X2Y2
Note: Blur launched Oct 2022 — excluded (outside studied block range).

==========================================================================
ARCHITECTURE (Method B vs Method A)

Method A (block-driven):
  For each candidate block → group marketplace txs → pair victims with attackers

Method B (event-driven):
  Step 1: Build token transfer index from Phase 1 raw_events_buy.json
          Indexes every CONFIRMED successful NFT transfer by (contract, token_id)
  Step 2: For each successful transfer, scan forward up to N+3 blocks in
          Phase 2 block files for FAILED marketplace txs whose ABI-decoded
          calldata targets the SAME token_id and NFT contract
  Step 3: Apply heuristics to the pre-qualified (attacker, victim) pair
          (pair is already proven: same token, attacker succeeded, victim failed)
  Step 4: Suppression detection (same logic as Method A — runs on candidate blocks)
  Step 5: Post-process for behavioral analysis and tier assignment

WHY THIS IS DIFFERENT AND COMPLEMENTARY:
- Asset match is EXACT from the start (Transfer log = ground truth)
- Victim identification uses ABI calldata decoding
- Naturally handles cross-block without lookback parameter complexity
- Catches attacks Method A may miss (e.g. attacker tx not in candidate block)
- Different false positive profile — relist and wash-trade risks instead of
  Seaport order reuse risk

==========================================================================
EDGE CASES MITIGATED:

[B-E1] Relist scenario: attacker buys token in block N, relists, new buyer
       fails in block N+200 — NOT frontrunning.
       MITIGATION: strict time window (≤ N+3 blocks), same listing price check
       via price_equality_flag (auction_flag = new listing at different price).

[B-E2] Non-marketplace attacker transfer: attacker got NFT via direct wallet
       transfer, OTC deal, or airdrop — not displacement.
       MITIGATION: attacker's transaction must target a known NFT_MARKETPLACE.

[B-E3] Mint transfers misidentified as buy displacement:
       Transfer from zero address = mint event.
       MITIGATION: transfers where from_addr == ZERO_ADDR are excluded from
       buy index (they belong to mint sniping pipeline).

[B-E4] ABI decode failure (token_id = 0): silent false matches against token #0.
       MITIGATION: token_id = 0 accepted only if NFT contract also decoded
       AND the collection is known to have a token #0 (BAYC, MAYC, etc. do).

[B-E5] ERC-1155 semantics: multiple owners of same token_id — displacement
       logic doesn't apply (both could succeed).
       MITIGATION: ERC-1155 excluded; only ERC-721 processed.

[B-E6] Wash trading: attacker controls both buyer and seller in successful tx.
       MITIGATION: check if transfer from_addr and to_addr have back-and-forth
       history for the same token — flag as wash_trade_suspect.

[B-E7] Token ID collision across collections: token #1 in BAYC ≠ token #1 in MAYC.
       MITIGATION: index key is always (nft_contract, token_id) — never token_id alone.

[B-E8] Missing Phase 2 block files (30k fetch failures): half-verified pairs
       where victim block exists but attacker block doesn't.
       MITIGATION: both blocks must exist for CONFIRMED tier; missing attacker
       block is noted in output but doesn't discard the entry entirely.

[B-E9] Seaport order reuse by independent buyers: two buyers independently
       fetch same OpenSea listing → similar calldata → looks like displacement.
       MITIGATION: input similarity gate (≥ 25%) is still required, AND
       price anomaly check (anomaly flag = attacker paid less than victim,
       impossible in genuine frontrunning for a fixed-price listing).

[B-E10] Same address as both attacker and victim in different pairs: valid
        behavior in competitive markets. Tracked in output as dual_role flag.

==========================================================================
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import sys
import time
import signal
import logging
import traceback
from collections import defaultdict, Counter
from typing import Dict, List, Optional, Tuple, Set, Any
from datetime import datetime
import gc

GPU_AVAILABLE = False  # GPU path removed: positional byte equality ≠ Torres et al. H3 n-gram overlap
DEVICE = None

# Windows UTF-8 fix
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================
S1_OUTPUT_DIR     = str(__import__('paths').MINING / 'nft' / "s1_events_output")
BUY_EVENTS_FILE   = os.path.join(S1_OUTPUT_DIR, "raw_events_buy.json")

S2_OUTPUT_DIR   = str(__import__('paths').MINING / 'nft' / "s2_blocks_output")
BLOCKS_BUY_DIR  = os.path.join(S2_OUTPUT_DIR, "blocks", "buy")
BLOCKS_MINT_DIR = os.path.join(S2_OUTPUT_DIR, "blocks", "mint")

OUTPUT_DIR             = str(__import__('paths').MINING / 'nft' / "s3_output" / "s3_detections_only_displacement")
ATTACKS_JSONL          = os.path.join(OUTPUT_DIR, "candidate_attacks.jsonl")
ATTACKS_JSON           = os.path.join(OUTPUT_DIR, "candidate_attacks.json")
ATTACKS_CONFIRMED_JSON = os.path.join(OUTPUT_DIR, "attacks_confirmed.json")
ATTACKS_SUSPECTED_JSON = os.path.join(OUTPUT_DIR, "attacks_suspected.json")
STATS_FILE             = os.path.join(OUTPUT_DIR, "detection_stats.json")
CHECKPOINT_FILE        = os.path.join(OUTPUT_DIR, "s3b_checkpoint.json")
LOG_FILE               = os.path.join(OUTPUT_DIR, "s3b_detector.log")

# Detection thresholds (same as Method A for direct comparison)
MIN_GAS_RATIO              = 1.0    # Torres et al. H2: strict inequality only (attacker gas > victim gas)
MIN_INPUT_SIMILARITY       = 0.25   # Jones H3 equivalent
VICTIM_WINDOW_BLOCKS       = 3     # N+0 to N+3 after the attacker block (paper H3); the mined dataset contains gaps of 0-3 blocks
REQUIRE_VICTIM_FAILED_BUY  = True

# Temporal / suppression
TEMP_BEFORE               = 5
TEMP_AFTER                = 3
SUPPRESSION_MIN_CLUSTER   = 5
SUPPRESSION_GAS_MULTIPLIER= 1.5
AUCTION_MAX_PENDING_BLOCKS= 10

# Safety caps
MAX_VICTIMS_PER_TRANSFER  = 5      # Max victim candidates per attacker transfer
STREAM_FLUSH_EVERY        = 100
GC_EVERY                  = 500    # GC less often — event loop is less memory-intensive
PROGRESS_LOG_EVERY        = 1000   # Log every 1000 transfers processed

# Studied block range
BLOCK_RANGE_START = 12_000_000
BLOCK_RANGE_END   = 15_537_394

# ============================================================
# VERIFIED CONTRACT ADDRESSES
# All verified — Blur excluded (launched Oct 2022, post block range)
# ============================================================
# Verified on Etherscan and OpenSea canonical deployment table.
# Seaport 1.6 excluded: deployed after study range (block 15,537,394).
# X2Y2 has a single exchange contract only — unverified 0xd112466 removed.
NFT_MARKETPLACES: Set[str] = {
    "0x7be8076f4ea4a4ad08075c2508e481d6c946d12b",  # OpenSea Wyvern v1
    "0x7f268357a8c2552623316e2562d90e642bb538e5",  # OpenSea Wyvern v2
    "0x00000000006c3852cbef3e08e8df289169ede581",  # OpenSea Seaport 1.1
    "0x00000000000006c7676171937c444f6bde3d6282",  # OpenSea Seaport 1.2
    "0x0000000000000ad24e80fd803c6ac37206a45f15",  # OpenSea Seaport 1.3  [FIX: was wrong addr]
    "0x00000000000001ad428e4906ae43d8f9852d0dd6",  # OpenSea Seaport 1.4
    "0x00000000000000adc04c56bf30ac9d3c0aaf14dc",  # OpenSea Seaport 1.5
    "0x59728544b08ab483533076417fbbb2fd0b17ce3a",  # LooksRare Exchange v1
    "0x74312363e45dcaba76c59ec49a7aa8a65a67eed3",  # X2Y2 Exchange       [FIX: corrected address]
}

# Buy displacement scope only — ArtBlocks excluded.
# ArtBlocks (0xa7d8d9ef...) is a platform/factory contract hosting thousands of
# distinct projects. Treating it as one collection in displacement detection is
# meaningless — token #1000000 (Project A) and #1000001 (Project B) are unrelated
# assets sharing only a contract address. ArtBlocks belongs in the mint pipeline only.
NFT_COLLECTIONS: Set[str] = {
    "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",  # BAYC
    "0x60e4d786628fea6478f785a6d7e704777c86a7c6",  # MAYC
    "0xed5af388653567af2f388e6224dc7c4b3241c544",  # Azuki
    "0x49cf6f5d44e70224e2e23fdcdd2c053f30ada28b",  # CloneX
    "0x34d85c9cdeb23fa97cb08333b511ac86e1c4e258",  # Otherdeed
    "0xb7f7f6c52f2e2fdb1963eab30438024864c313f6",  # Wrapped CryptoPunks
}

_CONTRACT_TO_COLLECTION: Dict[str, str] = {
    "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d": "BAYC",
    "0x60e4d786628fea6478f785a6d7e704777c86a7c6": "MAYC",
    "0xed5af388653567af2f388e6224dc7c4b3241c544": "Azuki",
    "0x49cf6f5d44e70224e2e23fdcdd2c053f30ada28b": "CloneX",
    "0x34d85c9cdeb23fa97cb08333b511ac86e1c4e258": "Otherdeed",
    "0xb7f7f6c52f2e2fdb1963eab30438024864c313f6": "CryptoPunks_Wrap",
    # ArtBlocks removed from buy scope — mint pipeline only (platform, not collection)
    "0xde14cf450d7b154cb6976ef033c59c6b4ca989bc": "MAYC",
}

# Collections where token #0 is a real token (not a decode artifact)
COLLECTIONS_WITH_TOKEN_ZERO: Set[str] = {
    "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",  # BAYC (BAYC #0 exists)
    "0x60e4d786628fea6478f785a6d7e704777c86a7c6",  # MAYC
    "0xed5af388653567af2f388e6224dc7c4b3241c544",  # Azuki
    "0x49cf6f5d44e70224e2e23fdcdd2c053f30ada28b",  # CloneX
    "0x34d85c9cdeb23fa97cb08333b511ac86e1c4e258",  # Otherdeed
}

CRYPTOPUNKS_CONTRACT     = "0xb7f7f6c52f2e2fdb1963eab30438024864c313f6"
CRYPTOPUNKS_BOUGHT_TOPIC = "0x58e5d5a525e3b40bc15abaa38b5882678db1ee68243a7cbe143a9b5e7b5e6a2c"

ZERO_ADDR             = "0x0000000000000000000000000000000000000000"
ERC721_TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
ERC1155_SINGLE_TOPIC  = "0xc3d58168c5ae7397731d063d5bbf3d657706970af3751f3f69f12bcc892d01db"

KNOWN_REVERT_SELECTORS: Dict[str, str] = {
    "7b1ca265": "Seaport_OrderAlreadyFulfilled",
    "a61be9f0": "Seaport_InvalidSigner",
    "815e1d64": "Seaport_InvalidSignature",
    "8baa579f": "Seaport_BadSignatureV",
    "f7be0be0": "Wyvern_OrderAlreadyFilled",
    "1a783b8d": "LooksRare_OrderExpired",
    "08c379a0": "EVMRevertWithMessage",
    "4e487b71": "EVMPanic",
}

# Collections where token #0 is a real token — not just a decode-failure artifact [B-E4]
COLLECTIONS_WITH_TOKEN_ZERO: Set[str] = {
    "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",  # BAYC (#0 exists)
    "0x60e4d786628fea6478f785a6d7e704777c86a7c6",  # MAYC
    "0xed5af388653567af2f388e6224dc7c4b3241c544",  # Azuki
    "0x49cf6f5d44e70224e2e23fdcdd2c053f30ada28b",  # CloneX
    "0x34d85c9cdeb23fa97cb08333b511ac86e1c4e258",  # Otherdeed
}

# Selector routing sets for ABI decode dispatch
SEAPORT_SELECTORS: Set[str]   = {"fb0f3ee1", "00000000", "e992b9b4"}
LOOKSRARE_SELECTORS: Set[str] = {"4425c7e0"}

# Mint selectors — token_id_offset relative to data section (after selector)
# mint(address) [6a627842] takes an address param not a token ID → None [Fix B-5]
MINT_FUNCTION_ABIS: Dict[str, Dict] = {
    "a0712d68": {"name": "mint",   "token_id_offset": 0},
    "40c10f19": {"name": "mintTo", "token_id_offset": 32},
    "449a52f8": {"name": "claim",  "token_id_offset": 0},
    "6a627842": {"name": "mint",   "token_id_offset": None},  # mint(address) [Fix B-5]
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
_shutdown_requested = False

def _signal_handler(sig, frame):
    global _shutdown_requested
    log.warning("Interrupt received — finishing current transfer then saving...")
    _shutdown_requested = True

signal.signal(signal.SIGINT, _signal_handler)
if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, _signal_handler)

# ============================================================
# MEMORY UTILITY
# ============================================================
def _get_memory_mb() -> float:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if "VmRSS" in line:
                        return int(line.split()[1]) / 1024
        except Exception:
            pass
    return 0.0

# ============================================================
# GPU SIMILARITY PROCESSOR (Jones H3)
# ============================================================
class SimilarityProcessor:
    """4-byte n-gram overlap between two transaction inputs — Jones H3."""
    def __init__(self):
        self.cache: Dict[tuple, float] = {}
        self.count = 0

    def compute(self, a_input: str, v_input: str) -> float:
        key = (a_input[:100] if a_input else "", v_input[:100] if v_input else "")
        if key in self.cache:
            return self.cache[key]
        sim = self._run(a_input, v_input)
        self.cache[key] = sim
        if len(self.cache) > 10_000:
            self.cache.clear()
        self.count += 1
        return sim

    def _run(self, a_input: str, v_input: str) -> float:
        """
        Torres et al. H3: split TA and TV into 4-byte sequences.
        Ratio = |sequences(TV) ∩ sequences(TA)| / |sequences(TA)|.
        Denominator is TA (attacker) sequences per the paper's exact wording:
        "sequences from TV conform with at least 25% of the byte sequences of TA".
        Threshold: >= 0.25 per Torres et al. Section 4.2 Heuristic 3.
        """
        if not a_input or not v_input or a_input == "0x" or v_input == "0x":
            return 0.0
        a_hex = (a_input[2:] if a_input.startswith("0x") else a_input)[:1024]
        v_hex = (v_input[2:] if v_input.startswith("0x") else v_input)[:1024]
        seqs_a = [a_hex[i:i+8] for i in range(0, len(a_hex), 8) if len(a_hex[i:i+8]) == 8]
        seqs_v = [v_hex[i:i+8] for i in range(0, len(v_hex), 8) if len(v_hex[i:i+8]) == 8]
        if not seqs_a or not seqs_v:
            return 0.0
        # Torres et al. H3: "sequences from TV conform with at least 25% of the
        # byte sequences of TA" — denominator is len(seqs_a) per paper's exact wording.
        # The paper's false-positive rationale confirms this: protects against small
        # inputs matching large ones by requiring TV covers 25% of TA's sequences.
        return len(set(seqs_a) & set(seqs_v)) / len(seqs_a)

    def finish(self):
        log.info(f"Similarity processor: {self.count:,} pairs computed")

_sim = SimilarityProcessor()

# ============================================================
# CHECKPOINT
# ============================================================
class Checkpoint:
    """
    Tracks which (nft_contract, token_id, attacker_block) tuples have been
    processed. Uses string keys for JSON serialisation.
    """
    def __init__(self, path: str):
        self.path = path
        self.data = self._load()

    def _load(self) -> Dict:
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    raw = json.load(f)
                raw["completed"] = set(raw.get("completed", []))
                return raw
            except Exception:
                pass
        return {"completed": set(), "started_at": datetime.now().isoformat()}

    def _key(self, contract: str, token_id: int, block: int) -> str:
        return f"{contract}:{token_id}:{block}"

    def is_done(self, contract: str, token_id: int, block: int) -> bool:
        return self._key(contract, token_id, block) in self.data["completed"]

    def mark_done(self, contract: str, token_id: int, block: int):
        self.data["completed"].add(self._key(contract, token_id, block))

    def save(self):
        save_data = {
            "completed":   list(self.data["completed"]),
            "started_at":  self.data.get("started_at", datetime.now().isoformat()),
            "updated_at":  datetime.now().isoformat(),
        }
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(save_data, f)
        if os.path.exists(self.path):
            os.remove(self.path)
        os.replace(tmp, self.path)

    def count(self) -> int:
        return len(self.data["completed"])

# ============================================================
# STREAMING WRITER
# ============================================================
class StreamWriter:
    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "a", encoding="utf-8", buffering=1)
        self._count = 0
        self._seen_pairs: Set[tuple] = set()

    def write(self, entry: Dict) -> bool:
        attacker    = entry.get("attacker", "")
        victim      = entry.get("victim",   "")
        block       = entry.get("_mining_meta", {}).get("block_number", 0)
        is_cross    = entry.get("is_cross_block", False)
        token_id    = entry.get("method_b_metadata", {}).get("token_id", 0)
        nft_contract= entry.get("_mining_meta", {}).get("nft_contract", "")
        # FIX: include token_id and nft_contract — two different tokens displaced
        # in the same block by the same attacker/victim are independent events
        pair_key = (attacker, victim, block, is_cross, token_id, nft_contract)
        if pair_key in self._seen_pairs:
            return False
        self._seen_pairs.add(pair_key)
        self._f.write(json.dumps(entry, separators=(",", ":")) + "\n")
        self._count += 1
        if self._count % STREAM_FLUSH_EVERY == 0:
            self._f.flush()
        return True

    def close(self):
        self._f.flush()
        self._f.close()

    @property
    def count(self) -> int:
        return self._count

def _write_json(path: str, data: Any):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    if os.path.exists(path):
        os.remove(path)
    os.replace(tmp, path)

def jsonl_to_list(path: str) -> List[Dict]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                try:
                    out.append(json.loads(s))
                except Exception:
                    pass
    return out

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
    """Normalize address to lowercase — consistent throughout pipeline."""
    return str(addr).strip().lower() if addr else ""

def _selector(input_hex: str) -> str:
    if not input_hex or input_hex in ("0x", ""):
        return ""
    clean = input_hex[2:] if input_hex.startswith("0x") else input_hex
    return clean[:8].lower() if len(clean) >= 8 else ""

def _gas_price(tx: Dict, receipt: Dict = None) -> int:
    """
    Return effective gas price for ordering comparisons.
    EIP-1559 (post-London, block 12,965,000+): effectiveGasPrice = baseFee + priorityFee.
    Since baseFee is identical for all txs in a block, effectiveGasPrice
    correctly reflects miner priority ordering.

    Fallback chain:
      1. receipt.effectiveGasPrice  — authoritative (post-EIP-1559)
      2. tx.effectiveGasPrice       — sometimes present in tx object
      3. tx.gasPrice                — pre-EIP-1559 legacy transactions
    maxFeePerGas is intentionally excluded: it is the user's declared ceiling,
    not the actual price paid, and will overstate gas price for EIP-1559 txs
    where actual price < ceiling. Returning 0 routes the pair to
    gas_unverifiable rather than producing a false H2 result.
    """
    if receipt:
        gp = _hex_to_int(receipt.get("effectiveGasPrice", 0))
        if gp > 0:
            return gp
    for field in ("effectiveGasPrice", "gasPrice"):
        gp = _hex_to_int(tx.get(field, 0))
        if gp > 0:
            return gp
    return 0  # 0 = unverifiable; h_gas_price_higher returns False and logs accordingly

def _get_value_wei(tx: Dict) -> int:
    return _hex_to_int(tx.get("value", 0))

def _collection_name(contract: Optional[str]) -> Optional[str]:
    if not contract:
        return None
    return _CONTRACT_TO_COLLECTION.get(_norm(contract))

def _decode_revert_message(data_hex: str) -> str:
    if not data_hex or data_hex == "0x":
        return ""
    if data_hex.startswith("0x"):
        data_hex = data_hex[2:]
    if len(data_hex) < 8 + 128:
        return ""
    try:
        offset = int(data_hex[8:72], 16)
        length = int(data_hex[8 + offset * 2: 8 + offset * 2 + 64], 16)
        start  = 8 + offset * 2 + 64
        end    = start + length * 2
        return bytes.fromhex(data_hex[start:end]).decode("utf-8", errors="replace")
    except Exception:
        return ""

# ============================================================
# ABI DECODING FOR VICTIM IDENTIFICATION [Fix B-1]
# ============================================================
def _read_word_from_data(data: str, byte_offset: int) -> Optional[str]:
    """
    Read one 32-byte ABI word from the data string (which includes selector as first 8 chars).
    byte_offset is relative to the start of the data section after the 4-byte selector.
    Returns 64-hex-char string, or None if out of bounds.
    """
    char_start = 8 + byte_offset * 2
    char_end   = char_start + 64
    if char_end > len(data):
        return None
    return data[char_start:char_end]

def _decode_seaport_intent(data: str) -> Dict:
    """
    Decode Seaport fulfillBasicOrder using route-dependent field offsets.

    Confirmed field positions (from Seaport source code comments):
      considerationToken      → data byte 32
      considerationIdentifier → data byte 64
      offerToken              → data byte 192
      offerIdentifier         → data byte 224
      basicOrderType          → data byte 288

    Route = basicOrderType // 4:
      0 (ETH→ERC721):   NFT = offerToken (192), tokenId = offerIdentifier (224)
      2 (ERC20→ERC721): NFT = considerationToken (32), tokenId = considerationIdentifier (64)
      4 (ERC721→ERC20): NFT = offerToken (192), tokenId = offerIdentifier (224)
    [Fix B-1]
    """
    result = {"nft_contract": None, "token_id": None, "function_name": "fulfillBasicOrder"}
    zero = "0x" + "0" * 40

    bot_word = _read_word_from_data(data, 288)
    if bot_word is None:
        return result
    try:
        route = int(bot_word, 16) // 4
    except ValueError:
        return result

    if route == 2:
        nft_off, tid_off = 32, 64
    elif route in (0, 4):
        nft_off, tid_off = 192, 224
    else:
        return result

    nft_word = _read_word_from_data(data, nft_off)
    if nft_word:
        candidate = "0x" + nft_word[-40:].lower()
        if candidate != zero and candidate in NFT_COLLECTIONS:
            result["nft_contract"] = candidate

    tid_word = _read_word_from_data(data, tid_off)
    if tid_word:
        try:
            tid = int(tid_word, 16)
            if tid > 0:
                result["token_id"] = tid
            elif tid == 0:
                # FIX: check nft_contract before the COLLECTIONS_WITH_TOKEN_ZERO lookup
                # to avoid None-in-set check when contract decoding failed
                nft = result.get("nft_contract")
                if nft is not None and nft in COLLECTIONS_WITH_TOKEN_ZERO:
                    result["token_id"] = 0
        except ValueError:
            pass

    return result

def _decode_looksrare_intent(data: str) -> Dict:
    """
    Decode LooksRare executeTakerBid using two-level dynamic pointer decode.

    All three function arguments are dynamic → three offset pointers at data start:
      data byte 0:  OT = offset to TakerOrder body
      data byte 32: OM = offset to MakerOrder body

    Token ID at data[OT + 96], NFT contract at data[OM + 64].
    [Fix B-1]
    """
    result = {"nft_contract": None, "token_id": None, "function_name": "executeTakerBid"}
    zero = "0x" + "0" * 40

    ot_word = _read_word_from_data(data, 0)
    om_word = _read_word_from_data(data, 32)
    if ot_word is None or om_word is None:
        return result
    try:
        ot = int(ot_word, 16)
        om = int(om_word, 16)
    except ValueError:
        return result
    if ot > 100_000 or om > 100_000:
        return result

    tid_word = _read_word_from_data(data, ot + 96)
    if tid_word:
        try:
            tid = int(tid_word, 16)
            if tid > 0:
                result["token_id"] = tid
        except ValueError:
            pass

    nft_word = _read_word_from_data(data, om + 64)
    if nft_word:
        candidate = "0x" + nft_word[-40:].lower()
        if candidate != zero and candidate in NFT_COLLECTIONS:
            result["nft_contract"] = candidate

    return result

def _decode_calldata_intent(tx: Dict) -> Dict:
    """
    Decode marketplace calldata to extract target NFT contract and token ID.
    Routes by selector: Seaport (route-dependent), LooksRare (two-level pointer),
    mint functions (simple offset), Wyvern (separate function).
    """
    result = {"nft_contract": None, "token_id": None, "function_name": None}
    input_hex = tx.get("input", "0x") or "0x"
    if not input_hex or input_hex == "0x" or len(input_hex) < 10:
        return result

    sel  = _selector(input_hex)
    data = input_hex[2:] if input_hex.startswith("0x") else input_hex

    if sel in SEAPORT_SELECTORS:
        return _decode_seaport_intent(data)

    if sel in LOOKSRARE_SELECTORS:
        return _decode_looksrare_intent(data)

    mint_abi = MINT_FUNCTION_ABIS.get(sel)
    if mint_abi:
        result["function_name"] = mint_abi["name"]
        tid_off = mint_abi.get("token_id_offset")
        if tid_off is not None:
            word = _read_word_from_data(data, tid_off)
            if word:
                try:
                    tid = int(word, 16)
                    if tid > 0:
                        result["token_id"] = tid
                except ValueError:
                    pass
        return result

    return result

def _scan_wyvern_token_id(input_hex: str) -> Optional[int]:
    """
    Scan Wyvern atomicMatch_ calldata for an ERC-721 transfer subcall selector
    and extract the tokenId parameter from it.

    Wyvern's calldataBuy embeds a safeTransferFrom(address,address,uint256) or
    transferFrom(address,address,uint256) subcall. The tokenId is the third
    parameter (bytes 68-99 of the subcall = char offset 136 from the selector).

    Uses selector-scan rather than ABI offset calculation because Wyvern uses
    non-standard dynamic ABI encoding for its order struct.

    Returns the tokenId if found and valid, None if not found or undecoded.
    Conservative: returns None rather than guessing on ambiguous data.
    """
    if not input_hex or len(input_hex) < 10:
        return None
    data = input_hex[2:] if input_hex.startswith("0x") else input_hex
    if len(data) < 8 or data[:8].lower() != "ab834bab":
        return None

    data_lower = data.lower()
    # safeTransferFrom(address,address,uint256) = 42842e0e
    # transferFrom(address,address,uint256)     = 23b872dd
    for sel in ("42842e0e", "23b872dd"):
        pos = 0
        while True:
            idx = data_lower.find(sel, pos)
            if idx == -1:
                break
            # Must be 4-byte aligned
            if idx % 8 == 0:
                # tokenId at bytes 68-99 of subcall = char +136 from selector
                tid_start = idx + 136
                tid_end   = tid_start + 64
                if tid_end <= len(data):
                    try:
                        token_id = int(data[tid_start:tid_end], 16)
                        if 0 <= token_id <= 100_000_000:
                            return token_id
                    except ValueError:
                        pass
            pos = idx + 1
    return None

def _decode_wyvern_victim(tx: Dict) -> Dict:
    """
    Extract NFT contract and token_id from Wyvern atomicMatch_ (selector ab834bab).

    NFT contract: addrs[4] at data byte 128 — reliable, static ABI position.
    Token ID: scanned from embedded safeTransferFrom/transferFrom subcall via
    _scan_wyvern_token_id. Returns None if not found (conservative — do not
    fabricate a token_id; let the candidate proceed to contract-only matching
    rather than incorrectly reject it).
    """
    result = {"nft_contract": None, "token_id": None, "function_name": "atomicMatch_"}
    input_hex = tx.get("input", "") or ""
    data = input_hex[2:] if input_hex.startswith("0x") else input_hex
    if len(data) < 8 or data[:8].lower() != "ab834bab":
        return result
    if len(data) < 8 + 320:
        return result
    try:
        addr_slot_start = 8 + (4 * 64)
        addr = "0x" + data[addr_slot_start + 24: addr_slot_start + 64].lower()
        zero = "0x" + "0" * 40
        if addr != zero and len(addr) == 42 and addr in NFT_COLLECTIONS:
            result["nft_contract"] = addr
    except Exception:
        pass
    # Try to extract token_id from embedded transfer subcall
    scanned_id = _scan_wyvern_token_id(input_hex)
    if scanned_id is not None:
        result["token_id"] = scanned_id
    return result

def _get_victim_intent(v_tx: Dict) -> Dict:
    """
    Get the victim's intended NFT contract and token ID.
    Tries ABI decoding first, falls back to Wyvern special handling.
    """
    sel = _selector(v_tx.get("input", "") or "")
    if sel == "ab834bab":
        return _decode_wyvern_victim(v_tx)
    return _decode_calldata_intent(v_tx)

# ============================================================
# PHASE 1 EVENT INDEX — THE CORE OF METHOD B
# ============================================================

# Type alias for the transfer index entry
TransferEntry = Dict  # {block, tx_hash, tx_index, from_addr, to_addr,
                      #  token_id, contract, collection_name, tx_via_marketplace}

def build_transfer_index(events_path: str) -> Dict[Tuple[str, int], List[TransferEntry]]:
    """
    Build a token transfer timeline from Phase 1 raw_events_buy.json.

    Index structure:
        (nft_contract, token_id) → sorted list of transfer entries

    Each entry records:
        - block_number, tx_hash, tx_index
        - from_addr, to_addr (new owner)
        - collection_name
        - tx_via_marketplace: will be verified later against block data

    EDGE CASE FILTERING during index build:
    [B-E3] Exclude mint transfers (from == zero_address) — those belong
           to mint sniping pipeline, not buy displacement.
    [B-E5] ERC-721 only — ERC-1155 excluded (displacement semantics don't apply).
    [B-E7] Index key = (contract, token_id) — never token_id alone.

    Returns: {(contract, token_id): [entry, ...]} sorted by block_number ASC
    """
    if not os.path.exists(events_path):
        log.error(f"Events file not found: {events_path}")
        return {}

    log.info(f"[INDEX] Loading events from {events_path}...")
    try:
        with open(events_path, encoding="utf-8") as f:
            raw_events = json.load(f)
    except Exception as e:
        log.error(f"[INDEX] Failed to load events: {e}")
        return {}

    log.info(f"[INDEX] {len(raw_events):,} raw events loaded — building transfer index...")

    zero_variants = {_norm(ZERO_ADDR), "0x" + "0" * 40}
    index: Dict[Tuple[str, int], List[TransferEntry]] = defaultdict(list)
    skipped_mint   = 0
    skipped_no_id  = 0
    skipped_no_coll = 0
    accepted       = 0

    for event in raw_events:
        contract = _norm(event.get("address", "") or event.get("collection", ""))

        # [B-E5] ERC-721 only — skip if contract not in our target collections
        if contract not in NFT_COLLECTIONS:
            skipped_no_coll += 1
            continue

        # Parse topics to extract from_addr, to_addr, token_id
        topics = event.get("topics", [])
        if len(topics) < 3:
            skipped_no_id += 1
            continue

        t0 = _norm(topics[0])

        if t0 == ERC721_TRANSFER_TOPIC.lower():
            # ERC-721 Transfer(from, to, tokenId)
            def _taddr(i: int) -> str:
                if len(topics) <= i:
                    return ""
                s = str(topics[i])
                return "0x" + s[-40:] if len(s) >= 40 else s

            from_addr = _taddr(1)
            to_addr   = _taddr(2)

            # [B-E3] Skip mint transfers (from == zero)
            if _norm(from_addr) in zero_variants:
                skipped_mint += 1
                continue

            # Token ID: topics[3] if present, else from data field
            if len(topics) >= 4:
                token_id = _hex_to_int(topics[3])
            else:
                data = event.get("data", "0x") or "0x"
                d    = data[2:] if data.startswith("0x") else data
                if len(d) >= 64:
                    try:
                        token_id = int(d[:64], 16)
                    except ValueError:
                        skipped_no_id += 1
                        continue
                else:
                    skipped_no_id += 1
                    continue

        elif t0 == CRYPTOPUNKS_BOUGHT_TOPIC.lower():
            # CryptoPunks PunkBought(uint indexed punkIndex, uint value,
            #                        address indexed fromAddress, address indexed toAddress)
            # topic[1] = punkIndex (uint), topic[2] = fromAddress (seller),
            # topic[3] = toAddress (buyer)
            if len(topics) < 4:
                skipped_no_id += 1
                continue
            token_id  = _hex_to_int(topics[1])   # punkIndex
            from_addr = _taddr(2)                 # seller (fromAddress)
            to_addr   = _taddr(3)                 # buyer  (toAddress)  [FIX: was _taddr(1)]
        else:
            skipped_no_id += 1
            continue

        block_number = _hex_to_int(event.get("blockNumber", 0))
        if block_number < BLOCK_RANGE_START or block_number > BLOCK_RANGE_END:
            skipped_no_coll += 1
            continue

        tx_hash  = _norm(event.get("transactionHash", ""))
        log_idx  = _hex_to_int(event.get("logIndex", 0))
        coll_name = _CONTRACT_TO_COLLECTION.get(contract, "unknown")

        entry: TransferEntry = {
            "block":            block_number,
            "tx_hash":          tx_hash,
            "log_index":        log_idx,
            "from_addr":        _norm(from_addr),
            "to_addr":          _norm(to_addr),   # This is the attacker candidate
            "token_id":         token_id,
            "contract":         contract,
            "collection_name":  coll_name,
        }

        index[(contract, token_id)].append(entry)
        accepted += 1

    # Sort each token's history by block_number then log_index (chronological)
    for key in index:
        index[key].sort(key=lambda e: (e["block"], e["log_index"]))

    log.info(
        f"[INDEX] Built: {len(index):,} unique (contract, token_id) pairs | "
        f"{accepted:,} accepted | "
        f"{skipped_mint:,} mint-skipped | "
        f"{skipped_no_id:,} no-token-id | "
        f"{skipped_no_coll:,} out-of-range/unknown-collection"
    )
    return dict(index)

# ============================================================
# BLOCK FILE LOADER
# ============================================================
def load_block(block_number: int, block_dir: str) -> Optional[Dict]:
    fpath = os.path.join(block_dir, f"block_{block_number}.json")
    if not os.path.exists(fpath):
        return None
    try:
        with open(fpath, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

# ============================================================
# TRANSFER PARSING (for heuristic verification from block data)
# ============================================================
def _parse_transfers(logs: List[Dict]) -> List[Dict]:
    """Parse ERC-721 and CryptoPunks Transfer logs from a receipt."""
    transfers = []
    for lg in logs or []:
        topics = lg.get("topics") or []
        if not topics:
            continue
        try:
            t0 = _norm(topics[0])
            contract_addr = _norm(lg.get("address", ""))

            def _taddr(i: int) -> str:
                if len(topics) <= i:
                    return ""
                s = str(topics[i])
                return "0x" + s[-40:] if len(s) >= 40 else s

            if t0 == ERC721_TRANSFER_TOPIC.lower():
                if len(topics) >= 4:
                    transfers.append({
                        "from": _taddr(1), "to": _taddr(2),
                        "rawContract": {"address": contract_addr},
                        "tokenType": "ERC721",
                        "tokenId": _hex_to_int(topics[3]),
                        "value": 1,
                    })
                elif len(topics) == 3 and contract_addr in NFT_COLLECTIONS:
                    data = lg.get("data", "0x") or "0x"
                    tid  = 0
                    d    = data[2:] if data.startswith("0x") else data
                    if len(d) >= 64:
                        try:
                            tid = int(d[:64], 16)
                        except ValueError:
                            pass
                    transfers.append({
                        "from": _taddr(1), "to": _taddr(2),
                        "rawContract": {"address": contract_addr},
                        "tokenType": "ERC721",
                        "tokenId": tid, "value": 1,
                    })
            elif t0 == CRYPTOPUNKS_BOUGHT_TOPIC.lower():
                if len(topics) >= 3:
                    transfers.append({
                        "from": _taddr(2), "to": _taddr(1),
                        "rawContract": {"address": contract_addr},
                        "tokenType": "ERC721",
                        "tokenId": _hex_to_int(topics[1]) if len(topics) > 1 else 0,
                        "value": 1, "isPunk": True,
                    })
        except Exception:
            continue
    return transfers

def _nft_target_only(transfers: List[Dict]) -> List[Dict]:
    return [
        t for t in transfers
        if t.get("tokenType") == "ERC721"
        and t.get("rawContract", {}).get("address", "") in NFT_COLLECTIONS
    ]

def _nft_contracts(transfers: List[Dict]) -> Set[str]:
    """Return set of NFT collection contract addresses from ERC-721 transfers."""
    return {
        t["rawContract"]["address"]
        for t in transfers
        if t.get("tokenType") == "ERC721"
        and t.get("rawContract", {}).get("address")
    }

def _append_eth(transfers: List[Dict], tx: Dict) -> None:
    val = _get_value_wei(tx)
    if val > 0:
        transfers.append({
            "from": _norm(tx.get("from", "")), "to": _norm(tx.get("to", "")),
            "value": val, "rawContract": {"address": "0xeth"},
            "tokenType": "ETH", "isNativeTransfer": True,
        })

# ============================================================
# WASH TRADE DETECTION  [B-E6]
# ============================================================
def _is_wash_trade_suspect(contract: str, token_id: int,
                            transfer_history: List[TransferEntry]) -> bool:
    """
    Check if the attacker transfer looks like wash trading.
    Heuristic: if the same two addresses have transferred this specific token
    back and forth ≥ 2 times in the history, flag as wash trade suspect.
    This is a soft flag — doesn't reject the pair, but is recorded in output.
    """
    if len(transfer_history) < 3:
        return False
    pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    for entry in transfer_history:
        a = entry["from_addr"]
        b = entry["to_addr"]
        if a and b and a != b:
            pair_counts[(min(a, b), max(a, b))] += 1
    return any(cnt >= 2 for cnt in pair_counts.values())

# ============================================================
# HEURISTICS (same as Method A for direct comparability)
# ============================================================
def h_victim_failed(receipt: Dict) -> bool:
    return _hex_to_int(receipt.get("status", "0x1")) == 0

def h_gas_price_higher(a_tx: Dict, v_tx: Dict, a_r: Dict, v_r: Dict) -> bool:
    """
    Torres et al. H2: attacker gas price >= victim gas price.
    NFT adaptation: equal gas price is permitted. An attacker monitoring the
    mempool can submit at the same gas price tier and still frontrun through
    other miner ordering factors (tx arrival time, private channels, miner
    relationships). Torres et al.'s strict > is a limitation of their DeFi
    bot context where inflated gas is the obvious signal. For NFT displacement,
    equal gas + earlier tx index (already verified) is sufficient evidence.
    If either gas price is zero (unverifiable), returns False.
    """
    ag = _gas_price(a_tx, a_r)
    vg = _gas_price(v_tx, v_r)
    if ag == 0 or vg == 0:
        return False
    return ag >= vg

def h_attacker_before_victim(a_tx: Dict, v_tx: Dict) -> bool:
    a_block = _hex_to_int(a_tx.get("blockNumber", 0))
    v_block = _hex_to_int(v_tx.get("blockNumber", 0))
    if a_block < v_block:
        return True
    if a_block == v_block:
        ai = _hex_to_int(a_tx.get("transactionIndex", 9999))
        vi = _hex_to_int(v_tx.get("transactionIndex", 9999))
        return 0 <= ai < vi
    return False

def h_different_senders(a_tx: Dict, v_tx: Dict) -> bool:
    return _norm(a_tx.get("from")) != _norm(v_tx.get("from"))

def h_effective_gas_higher(block_data: Dict, a_tx: Dict, a_r: Dict,
                            a_transfers: List[Dict], a_gas: int,
                            v_gas: int) -> Tuple[bool, Dict]:
    hdr      = block_data.get("block_header", {}) or block_data
    coinbase = None
    for key in ("miner", "coinbase", "author"):
        if hdr.get(key):
            coinbase = _norm(hdr[key])
            break
    if not coinbase:
        ratio  = round(a_gas / v_gas, 6) if v_gas > 0 else 0.0
        higher = a_gas > v_gas  # Torres et al. H2: strict inequality
        return higher, {
            "coinbase_address": None, "coinbase_bribe_wei": 0,
            "effective_gas_price_attacker": float(a_gas),
            "effective_gas_price_victim":   float(v_gas),
            "effective_gas_ratio":          ratio,
            "effective_gas_price_higher":   higher,
            "is_flashbots_candidate":       False,
        }
    bribe    = sum(t.get("value", 0) for t in a_transfers
                   if t.get("tokenType") == "ETH" and _norm(t.get("to")) == coinbase)
    gas_used = _hex_to_int(a_r.get("gasUsed", 0))
    premium  = bribe / gas_used if gas_used > 0 and bribe > 0 else 0.0
    eff_a    = a_gas + premium
    ratio    = round(eff_a / v_gas, 6) if v_gas > 0 else 0.0
    higher   = eff_a > v_gas  # Torres et al. H2: strict inequality
    is_fb    = (a_gas <= v_gas) and (bribe > 0) and higher
    return higher, {
        "coinbase_address":             coinbase,
        "coinbase_bribe_wei":           bribe,
        "effective_gas_price_attacker": round(eff_a, 2),
        "effective_gas_price_victim":   float(v_gas),
        "effective_gas_ratio":          ratio,
        "effective_gas_price_higher":   higher,
        "is_flashbots_candidate":       is_fb,
    }

def h_gas_ordering_confirmed(a_tx, v_tx, a_r, v_r, eff_result) -> bool:
    return h_gas_price_higher(a_tx, v_tx, a_r, v_r) or \
           eff_result.get("effective_gas_price_higher", False)

def opt_displacement_revert_confirmed(v_receipt: Dict) -> bool:
    revert_data = (
        v_receipt.get("revertReason") or
        v_receipt.get("output") or
        v_receipt.get("returnData")
    )
    if not revert_data or revert_data in ("0x", ""):
        return False
    data = _norm(revert_data)
    if data.startswith("0x"):
        data = data[2:]
    if len(data) < 8:
        return False
    sel = data[:8]
    if sel in ("7b1ca265", "f7be0be0", "1a783b8d"):
        return True
    if sel == "08c379a0":
        msg = _decode_revert_message("0x" + data).lower()
        return any(kw in msg for kw in [
            "already fulfilled", "already filled", "order already",
            "not the owner", "transfer of token that is not own",
        ])
    return False

def compute_gas_alpha(a_gas: int, v_gas: int) -> Dict:
    diff_gwei = round((a_gas - v_gas) / 1e9, 4)
    ratio     = round(a_gas / v_gas, 6) if v_gas > 0 else None
    if   diff_gwei < 1:    cat = "minimal"
    elif diff_gwei <= 10:  cat = "tight"
    elif diff_gwei <= 100: cat = "small"
    elif diff_gwei <= 1000: cat = "medium"
    else:                  cat = "large"
    return {"gas_alpha_wei": a_gas - v_gas, "gas_alpha_gwei": diff_gwei,
            "gas_alpha_ratio": ratio, "gas_alpha_category": cat}

def compute_price_equality(a_val: int, v_val: int) -> Dict:
    diff = abs(a_val - v_val)
    pct  = round((diff / v_val) * 100, 4) if v_val > 0 else None
    if   v_val == 0:    flag = "zero_value"
    elif pct < 1.0:     flag = "fixed_price"
    elif pct <= 10.0:   flag = "slight_difference"
    elif a_val > v_val: flag = "auction_flag"
    else:               flag = "anomaly"
    return {"attacker_value_wei": a_val, "victim_value_wei": v_val,
            "price_diff_wei": diff, "price_diff_percent": pct,
            "price_equality_flag": flag}

def parse_revert_reason(receipt: Dict) -> Dict:
    result = {
        "revert_data_available":  False,
        "revert_selector_hex":    None,
        "revert_selector_name":   None,
        "revert_decoded_message": None,
        "revert_classification":  "no_data",
    }
    revert_data = (
        receipt.get("revertReason") or
        receipt.get("output") or
        receipt.get("returnData")
    )
    if not revert_data or revert_data in ("0x", ""):
        return result
    result["revert_data_available"] = True
    data = _norm(revert_data)
    if data.startswith("0x"):
        data = data[2:]
    if len(data) < 8:
        return result
    sel = data[:8]
    result["revert_selector_hex"]  = "0x" + sel
    result["revert_selector_name"] = KNOWN_REVERT_SELECTORS.get(sel)
    if sel == "08c379a0":
        result["revert_decoded_message"] = _decode_revert_message("0x" + data)
    if sel in ("7b1ca265", "f7be0be0", "1a783b8d"):
        result["revert_classification"] = "displacement_confirmed"
    elif sel == "08c379a0":
        result["revert_classification"] = "generic_revert"
    elif sel in ("a61be9f0", "815e1d64", "8baa579f"):
        result["revert_classification"] = "signature_invalid"
    elif sel == "4e487b71":
        result["revert_classification"] = "runtime_error"
    else:
        result["revert_classification"] = "unknown_revert"
    return result

# ============================================================
# DETECTION TIER ASSIGNMENT
# ============================================================
def assign_detection_tier(core: Dict, optional: Dict,
                           is_cross_block: bool = False,
                           price_flag: str = "") -> Tuple[str, List[str]]:
    """
    Tier assignment for Method B.
    CONFIRMED requires at least one independently verified confirming signal
    beyond what is structurally guaranteed by the event-driven pair construction.
    token_id_matched and same_target_contract are excluded from STRONG because
    they are always True by architecture, not by independent verification.
    SUSPECTED = all core heuristics pass but no independent corroboration.
    """
    if not all(v is True for v in core.values()):
        return "REJECTED", []

    confirming = []
    if optional.get("displacement_revert_confirmed"):
        confirming.append("displacement_revert_confirmed")
    if optional.get("token_id_matched"):
        confirming.append("token_id_matched")
    if optional.get("persistent_targeting"):
        confirming.append("persistent_targeting")
    if optional.get("victim_failed_mint"):
        confirming.append("victim_failed_mint")
    if optional.get("calldata_contract_match"):
        confirming.append("calldata_contract_match")
    if optional.get("attacker_received_nft"):
        confirming.append("attacker_received_nft")
    if optional.get("same_nft_contract"):
        confirming.append("same_nft_contract")
    # FIX: same_target_contract was computed but never scored — attacker and victim
    # using the exact same marketplace contract strengthens the displacement case
    if optional.get("same_target_contract"):
        confirming.append("same_target_contract")

    STRONG = {
        # token_id_matched removed: always True in Method B by construction —
        #   pair was assembled FROM the token ID match. Cannot be an independent
        #   confirming signal.
        # same_target_contract removed: always True for Wyvern pairs (same contract
        #   by protocol), structurally unreliable as a quality gate.
        # STRONG signals must be independently verified beyond pair construction:
        "attacker_received_nft",   # ERC-721 Transfer log in attacker receipt
        "calldata_contract_match", # NFT contract decoded from calldata matches
        "persistent_targeting",    # same attacker/victim pair 3+ times
        "victim_failed_mint",      # victim's tx explicitly failed on mint
    }
    STRONG_AUCTION = {
        "displacement_revert_confirmed",
        "token_id_matched",
        "persistent_targeting",
        "victim_failed_mint",
    }
    active_strong = STRONG_AUCTION if price_flag == "auction_flag" else STRONG
    has_strong    = any(s in active_strong for s in confirming)
    tier = "CONFIRMED" if has_strong else "SUSPECTED"
    return tier, confirming

# ============================================================
# TEMPORAL ANALYSIS
# ============================================================
def add_temporal_analysis(entry: Dict, block_number: int,
                           block_dir: str, marketplace: str) -> None:
    victim_addr   = entry.get("victim", "").lower()
    attacker_addr = entry.get("attacker", "").lower()
    if not victim_addr:
        entry["temporal_analysis"] = {"error": "missing_victim_address"}
        return

    victim_prior, attacker_seen, found_blocks = [], [], 0
    offsets = ([-i for i in range(1, TEMP_BEFORE + 1)] +
               [i  for i in range(1, TEMP_AFTER  + 1)])
    for offset in offsets:
        bn = block_number + offset
        if bn < BLOCK_RANGE_START or bn > BLOCK_RANGE_END:
            continue
        bd = load_block(bn, block_dir)
        if bd is None:
            continue
        found_blocks += 1
        for tx in bd.get("transactions", []):
            tf = _norm(tx.get("from", ""))
            tt = _norm(tx.get("to", ""))
            if tf == victim_addr and tt == marketplace:
                victim_prior.append(bn)
            if tf == attacker_addr:
                attacker_seen.append(bn)
        del bd

    victim_prior  = sorted(set(victim_prior))
    attacker_seen = sorted(set(attacker_seen))
    victim_first  = victim_prior[0] if victim_prior else None
    victim_pending = (block_number - victim_first) if victim_first is not None else None

    total_expected = TEMP_BEFORE + TEMP_AFTER
    if found_blocks == total_expected:
        coverage = "full"
    elif found_blocks > 0:
        coverage = f"partial_{found_blocks}_of_{total_expected}"
    else:
        coverage = "none"

    if victim_pending is None:
        conf = "unknown" if coverage == "none" else "no_prior_attempts_found"
    elif victim_pending <= 3:
        conf = "near_simultaneous"
    elif victim_pending <= 10:
        conf = "moderate_window"
    else:
        conf = "mempool_aware"

    price_flag = entry.get("price_analysis", {}).get("price_equality_flag", "")
    auction_ok = (price_flag != "auction_flag" or
                  victim_pending is None or
                  victim_pending <= AUCTION_MAX_PENDING_BLOCKS)

    entry["temporal_analysis"] = {
        "victim_prior_attempts":      victim_prior,
        "victim_first_attempt_block": victim_first,
        "victim_pending_blocks":      victim_pending,
        "attacker_prior_appearances": attacker_seen,
        "temporal_window_coverage":   coverage,
        "temporal_confidence":        conf,
        "is_auction_context":         price_flag == "auction_flag",
        "auction_duration_ok":        auction_ok,
    }

# ============================================================
# ENTRY BUILDER
# ============================================================
def _tx_details(tx: Dict, receipt: Dict, transfers: List[Dict]) -> Dict:
    return {
        "hash":               _norm(tx.get("hash", "")),
        "from":               _norm(tx.get("from", "")),
        "to":                 _norm(tx.get("to", "")),
        "gasPrice":           _hex_to_int(tx.get("gasPrice", 0)),
        "maxFeePerGas":       _hex_to_int(tx.get("maxFeePerGas", 0)),
        "maxPriorityFeePerGas": _hex_to_int(tx.get("maxPriorityFeePerGas", 0)),
        "effectiveGasPrice":  _hex_to_int(receipt.get("effectiveGasPrice", 0)),
        "blockNumber":        _hex_to_int(tx.get("blockNumber", 0)),
        "transactionIndex":   _hex_to_int(tx.get("transactionIndex", 0)),
        "input":              tx.get("input", "0x"),
        "status":             _hex_to_int(receipt.get("status", "0x1")),
        "gasUsed":            _hex_to_int(receipt.get("gasUsed", 0)),
        "gasLimit":           _hex_to_int(tx.get("gas", 0)),
        "value":              _hex_to_int(tx.get("value", 0)),
        "nft_transfers": [
            t for t in transfers if t.get("tokenType") == "ERC721"
        ],
    }

def build_entry(nft_contract: str, token_id: int, collection_name: str,
                attack_type: str,
                a_tx: Dict, v_tx: Dict, a_r: Dict, v_r: Dict,
                a_transfers: List[Dict], v_transfers: List[Dict],
                a_block_data: Dict,
                core: Dict, optional: Dict, eff_result: Dict,
                a_gas: int, v_gas: int,
                is_cross_block: bool,
                attacker_block: int, victim_block: int,
                match_source: str,
                wash_trade_suspect: bool = False) -> Dict:

    a_val     = _get_value_wei(a_tx)
    v_val     = _get_value_wei(v_tx)
    gas_alpha = compute_gas_alpha(a_gas, v_gas)
    price_ana = compute_price_equality(a_val, v_val)
    revert    = parse_revert_reason(v_r)
    a_intent  = _decode_calldata_intent(a_tx)
    v_intent  = _get_victim_intent(v_tx)

    return {
        "label":          1,
        "attack_type":    attack_type,
        "detection_tier": "PENDING",
        "is_cross_block": is_cross_block,
        "attacker":       _norm(a_tx.get("from", "")),
        "victim":         _norm(v_tx.get("from", "")),
        "attacker_tx":    _tx_details(a_tx, a_r, a_transfers),
        "victim_tx":      _tx_details(v_tx, v_r, v_transfers),
        "core_heuristics":     core,
        "optional_heuristics": optional,
        "gas_analysis":        gas_alpha,
        "effective_gas_analysis": eff_result,
        "price_analysis":      price_ana,
        "revert_analysis":     revert,
        "abi_decoded_attacker": a_intent,
        "abi_decoded_victim":   v_intent,
        # Method B specific fields
        "method_b_metadata": {
            "match_source":        match_source,  # "transfer_log+abi_calldata" etc.
            "token_id":            token_id,
            "attacker_block":      attacker_block,
            "victim_block":        victim_block,
            "block_delta":         victim_block - attacker_block,
            "wash_trade_suspect":  wash_trade_suspect,
        },
        "motivation_signals": {
            "gas_premium_gwei":     gas_alpha["gas_alpha_gwei"],
            "gas_premium_category": gas_alpha["gas_alpha_category"],
            "price_flag":           price_ana["price_equality_flag"],
        },
        "classification": {
            "major_label":  "frontrunning",
            "minor_label":  attack_type,
            "nft_subtype":  "buy" if attack_type == "NFT_BUY_DISPLACEMENT" else "mint",
            "collection":   collection_name,
            "nft_contract": nft_contract,
        },
        "_mining_meta": {
            "mined_at":     datetime.now().isoformat(),
            "block_number": victim_block,   # victim block is the primary reference
            "nft_contract": nft_contract,
            "collection":   collection_name,
            "attack_type":  attack_type,
            "source":       "nft_heuristic_detector_method_b",
            "block_range":  f"{BLOCK_RANGE_START}-{BLOCK_RANGE_END}",
        },
    }

# ============================================================
# CORE: FIND VICTIM CANDIDATES FOR A TRANSFER  [METHOD B STEP 2]
# ============================================================
def find_victim_candidates(
        nft_contract: str,
        token_id: int,
        attacker_entry: TransferEntry,
        blocks_dir: str,
        attacker_block_data: Optional[Dict] = None,
) -> List[Tuple[Dict, Dict, int]]:
    """
    For a confirmed successful NFT transfer (attacker_entry), search for failed
    marketplace transactions whose ABI-decoded calldata targets the same
    (nft_contract, token_id).

    Searches the attacker's own block (offset=0, same-block) plus the next
    VICTIM_WINDOW_BLOCKS forward blocks (offset=1..N). [Fix B-2]

    For offset=0: reuses attacker_block_data if provided to avoid double file read.

    [B-E1] RELIST MITIGATION: tight window (N+0 to N+3) — relisting and a new
           buyer's failure within 3 blocks is extremely unlikely.
    [B-E2] MARKETPLACE GATE: victim tx must target NFT_MARKETPLACES.
    """
    attacker_block = attacker_entry["block"]
    attacker_addr  = attacker_entry["to_addr"]
    victims = []

    for offset in range(0, VICTIM_WINDOW_BLOCKS + 1):  # [Fix B-2] starts at 0
        victim_bn = attacker_block + offset
        if victim_bn > BLOCK_RANGE_END:
            break

        # Reuse already-loaded block data for same-block (offset=0) [Fix B-2]
        if offset == 0 and attacker_block_data is not None:
            block_data = attacker_block_data
            should_del = False
        else:
            block_data = load_block(victim_bn, blocks_dir)
            should_del = True

        if block_data is None:
            continue

        receipt_map  = block_data.get("receipt_map", {})
        transactions = block_data.get("transactions", [])

        for tx in transactions:
            target = _norm(tx.get("to", ""))
            if target not in NFT_MARKETPLACES:
                continue
            tx_from = _norm(tx.get("from", ""))
            if tx_from == attacker_addr:
                continue

            tx_hash = _norm(tx.get("hash", ""))
            if not tx_hash:
                continue
            receipt = receipt_map.get(tx_hash, {})

            if not h_victim_failed(receipt):
                continue

            # For same-block: victim tx index must be AFTER attacker tx index
            if offset == 0:
                a_idx = _hex_to_int(
                    next((t.get("transactionIndex", 9999)
                          for t in transactions
                          if _norm(t.get("hash", "")) == attacker_entry["tx_hash"]),
                         9999))
                v_idx = _hex_to_int(tx.get("transactionIndex", 0))
                if v_idx <= a_idx:
                    continue

            victim_intent = _get_victim_intent(tx)
            v_contract = victim_intent.get("nft_contract")
            v_token_id = victim_intent.get("token_id")

            contract_match = (v_contract == nft_contract) if v_contract else None
            token_match    = (v_token_id == token_id)     if v_token_id is not None else None

            # Reject if contract explicitly mismatches
            if contract_match is False:
                continue
            # Reject if contract unknown AND token unknown (nothing to match on)
            if contract_match is None and token_match is not True:
                continue
            # KEY FIX: if token_id WAS decoded from victim calldata and it does
            # NOT match the attacker's confirmed token_id, reject.
            # This eliminates victims who were trying to buy a different token
            # in the same collection — the dominant false positive for Wyvern.
            # Conservative: if token_id could not be decoded (None), keep the
            # candidate — do not reject on absence of evidence.
            if token_match is False:
                continue

            victims.append((tx, receipt, victim_bn))
            if len(victims) >= MAX_VICTIMS_PER_TRANSFER:
                if should_del:
                    del block_data
                # Log when cap is hit so under-counting is visible in output
                log.debug(
                    f"[CAP] MAX_VICTIMS_PER_TRANSFER={MAX_VICTIMS_PER_TRANSFER} hit "
                    f"for token {nft_contract[:10]}...#{token_id} "
                    f"at attacker block {attacker_block} — additional victims dropped"
                )
                return victims

        if should_del:
            del block_data

    return victims

# ============================================================
# CORE: VERIFY ATTACKER TX VIA BLOCK DATA  [METHOD B STEP 2.5]
# ============================================================
def verify_attacker_tx(attacker_entry: TransferEntry,
                        blocks_dir: str) -> Tuple[Optional[Dict], Optional[Dict], Optional[Dict]]:
    """
    Load the attacker's block and locate their specific transaction.

    The event index gives us tx_hash and block_number. We need the full tx
    and receipt objects to compute gas prices, input similarity, etc.

    Also verifies:
    [B-E2] Attacker tx must target a known NFT_MARKETPLACE (not direct transfer).
    Returns: (attacker_tx, attacker_receipt, block_data) or (None, None, None)
    """
    block_data = load_block(attacker_entry["block"], blocks_dir)
    if block_data is None:
        return None, None, None

    receipt_map  = block_data.get("receipt_map", {})
    transactions = block_data.get("transactions", [])
    tx_hash      = attacker_entry["tx_hash"]

    for tx in transactions:
        if _norm(tx.get("hash", "")) == tx_hash:
            target = _norm(tx.get("to", ""))
            # [B-E2] Attacker must have gone through a marketplace
            if target not in NFT_MARKETPLACES:
                del block_data
                return None, None, None
            receipt = receipt_map.get(tx_hash, {})
            # Verify attacker's tx succeeded (they got the NFT)
            if h_victim_failed(receipt):
                del block_data
                return None, None, None
            return tx, receipt, block_data

    del block_data
    return None, None, None

# ============================================================
# CORE: APPLY HEURISTICS TO PRE-QUALIFIED PAIR  [METHOD B STEP 3]
# ============================================================
def _verify_pair(
        nft_contract: str,
        token_id: int,
        collection_name: str,
        attacker_entry: TransferEntry,
        a_tx: Dict, a_r: Dict, a_block_data: Dict,
        v_tx: Dict, v_r: Dict,
        victim_block: int,
        blocks_dir: str,
        wash_trade_suspect: bool,
) -> Tuple[Optional[Dict], Optional[Dict]]:
    """
    Apply displacement heuristics to a pre-qualified (attacker, victim) pair.

    METHOD B ADVANTAGE: The pair is already guaranteed to share the same
    (nft_contract, token_id) — assembled by exact Transfer log match.
    Heuristics here are CONFIRMATION checks, not discovery filters.

    CORE HEURISTICS (all must pass):
    1. different_senders       — Jones H1
    2. attacker_before_victim  — ordering (always true by construction, but verified)
    3. same_target_contract    — same marketplace (Jones H1 extension)
    4. gas_ordering_confirmed  — Jones H2
    5. victim_failed           — displacement proof
    6. input_similarity ≥ 25%  — Jones H3
       [B-E9] Seaport order reuse mitigation: two independent buyers for the
       same OpenSea listing have ~identical calldata (same signed order).
       Similarity WILL be high. The additional protection comes from the
       tight time window (N+3) and price anomaly check.

    NOTE ON SAME_TARGET_CONTRACT:
    Method B allows the attacker to use a DIFFERENT marketplace than the victim
    (e.g. attacker buys via Seaport 1.4, victim tries via Seaport 1.1 for the
    same token). Both marketplaces settle on-chain — this is still displacement.
    We check that BOTH used known marketplaces, not that they used the same one.
    This is a deliberate design difference from Method A that increases coverage.
    """
    a_hash = _norm(a_tx.get("hash", ""))
    v_hash = _norm(v_tx.get("hash", ""))
    attacker_block = attacker_entry["block"]
    is_cross_block = (victim_block > attacker_block)
    target_v = _norm(v_tx.get("to", ""))

    a_gas = _gas_price(a_tx, a_r)
    v_gas = _gas_price(v_tx, v_r)

    a_transfers = _parse_transfers(a_r.get("logs", []))
    v_transfers = _parse_transfers(v_r.get("logs", []))
    _append_eth(a_transfers, a_tx)
    _append_eth(v_transfers, v_tx)

    eff_ok, eff_result = h_effective_gas_higher(
        a_block_data, a_tx, a_r, a_transfers, a_gas, v_gas)

    # ── CORE CHECKS ──────────────────────────────────────────
    # 1. Different senders
    if not h_different_senders(a_tx, v_tx):
        return None, {"reason": "core_failed:same_sender",
                      "block": victim_block, "a_hash": a_hash, "v_hash": v_hash}

    # 2. Attacker before victim — use known block numbers, not tx.blockNumber field [Fix B-3]
    if victim_block > attacker_block:
        attacker_before = True   # cross-block: attacker is in earlier block by construction
    elif victim_block == attacker_block:
        a_idx = _hex_to_int(a_tx.get("transactionIndex", 9999))
        v_idx = _hex_to_int(v_tx.get("transactionIndex", 9999))
        attacker_before = (0 <= a_idx < v_idx)
    else:
        attacker_before = False  # victim somehow in earlier block — impossible by construction

    if not attacker_before:
        return None, {"reason": "core_failed:attacker_not_before_victim",
                      "block": victim_block, "a_hash": a_hash, "v_hash": v_hash}

    # 3. Both used known marketplaces (victim already verified, attacker in verify_attacker_tx)
    if _norm(v_tx.get("to", "")) not in NFT_MARKETPLACES:
        return None, {"reason": "core_failed:victim_not_marketplace",
                      "block": victim_block, "a_hash": a_hash, "v_hash": v_hash}

    # 4. Gas ordering
# 4. Gas ordering — Torres et al. H2
    # H2 applies ONLY to same-block pairs: attacker and victim compete in the
    # mempool simultaneously, attacker wins by paying higher gas.
    # For cross-block pairs, the attacker already succeeded before the victim
    # submitted — there is no gas race. H2 is structurally inapplicable.
    # Cross-block pairs are confirmed by: Transfer log match + victim failure
    # + tight time window (N+3). This is documented as an NFT adaptation.
    # 4. Gas ordering — Torres et al. H2 (NFT-adapted: >= not strict >)
    gas_ok = h_gas_ordering_confirmed(a_tx, v_tx, a_r, v_r, eff_result)
    if not gas_ok:
        return None, {"reason": "core_failed:gas_ordering_not_confirmed",
                      "block": victim_block, "a_hash": a_hash, "v_hash": v_hash}

    # 5. Victim failed
    if REQUIRE_VICTIM_FAILED_BUY and not h_victim_failed(v_r):
        return None, {"reason": "core_failed:victim_not_failed",
                      "block": victim_block, "a_hash": a_hash, "v_hash": v_hash}

    # 6. Input similarity — Torres et al. H3
    # Wyvern atomicMatch_ (ab834bab) encodes a fully signed order struct with
    # unique nonces, signatures, and addresses. Two different orders for the
    # same token will always have low 4-byte overlap (~14-18%) by design —
    # not because they are dissimilar transactions, but because order struct
    # uniqueness is a security property of the Wyvern protocol.
    # H3 is therefore inapplicable to Wyvern pairs. The pair is instead
    # confirmed by: Transfer log token ID match + calldata_contract_match
    # (NFT contract encoded at addrs[4] in atomicMatch_ calldata).
    # This is documented as a Wyvern-specific NFT adaptation of Torres et al.
    a_input = a_tx.get("input", "0x") or "0x"
    v_input = v_tx.get("input", "0x") or "0x"
    a_sel = _selector(a_input)
    v_sel = _selector(v_input)
    wyvern_pair = (a_sel == "ab834bab" and v_sel == "ab834bab")
    sim = _sim.compute(a_input, v_input) if not wyvern_pair else 1.0
    if not wyvern_pair and sim < MIN_INPUT_SIMILARITY:
        return None, {"reason": "core_failed:input_similarity_too_low",
                      "similarity_score": round(sim, 4),
                      "block": victim_block, "a_hash": a_hash, "v_hash": v_hash}    # ── OPTIONAL / CONFIRMING ─────────────────────────────────
    # token_id_matched is ALWAYS True in Method B — pair was built on this
    # This gives Method B a structural advantage for CONFIRMED tier
    token_id_matched = True  # By construction (index-driven pairing)

    # Verify NFT received by attacker via receipt logs
    attacker_addr = _norm(a_tx.get("from", ""))
    attacker_received = False
    for lg in a_r.get("logs", []):
        topics = lg.get("topics", [])
        if not topics:
            continue
        t0 = _norm(topics[0])
        if t0 != ERC721_TRANSFER_TOPIC.lower():
            continue
        if _norm(lg.get("address", "")) != nft_contract:
            continue
        if len(topics) >= 3:
            to_addr_lg = "0x" + str(topics[2])[-40:].lower()
        else:
            continue
        if to_addr_lg != attacker_addr:
            continue
        # Get token_id from topic[3] if present, else from data field
        # FIX: handle 3-topic ERC-721 where tokenId is in data, not indexed
        if len(topics) >= 4:
            t_id_val = _hex_to_int(topics[3])
        else:
            data_field = lg.get("data", "0x") or "0x"
            d = data_field[2:] if data_field.startswith("0x") else data_field
            t_id_val = int(d[:64], 16) if len(d) >= 64 else -1
        if t_id_val == token_id:
            attacker_received = True
            break

    # Check if calldata contract matches between attacker and victim
    # (for Wyvern specifically — both encode NFT contract in calldata)
    calldata_contract_match = None
    a_intent = _decode_calldata_intent(a_tx) if _selector(a_input) != "ab834bab" else {"nft_contract": nft_contract}
    v_intent = _get_victim_intent(v_tx)
    if a_intent.get("nft_contract") and v_intent.get("nft_contract"):
        calldata_contract_match = (a_intent["nft_contract"] == v_intent["nft_contract"])

    # Same marketplace contract (Method B allows different marketplaces)
    same_target_contract = _norm(a_tx.get("to")) == _norm(v_tx.get("to"))

    core = {
        "different_senders":      True,   # verified above
        "attacker_before_victim": True,   # verified above
        "attacker_used_marketplace": True,  # verified in verify_attacker_tx
        "gas_ordering_confirmed": gas_ok,
        "victim_failed":          h_victim_failed(v_r),
        "token_id_matched":       token_id_matched,  # always True — by construction
        "input_similarity_pass":  sim >= MIN_INPUT_SIMILARITY,
    }

    optional = {
        "same_nft_contract":             True,  # always True — by construction
        "token_id_matched":              token_id_matched,
        "same_target_contract":          same_target_contract,
        "displacement_revert_confirmed": opt_displacement_revert_confirmed(v_r),
        "calldata_contract_match":       calldata_contract_match,
        "attacker_received_nft":         attacker_received,
        "persistent_targeting":          False,   # set in post-process
        "auction_duration_ok":           True,    # set after temporal
        "input_similarity_25pct":        sim >= 0.25,
        "input_similarity_score":        round(sim, 4),
        "victim_failed_mint":            None,
        "wash_trade_suspect":            wash_trade_suspect,
    }

    # Determine match source description for output
    if v_intent.get("token_id") is not None:
        match_source = "transfer_log+abi_calldata_token_id"
    elif v_intent.get("nft_contract"):
        match_source = "transfer_log+abi_calldata_contract_only"
    else:
        match_source = "transfer_log_only"

    entry = build_entry(
        nft_contract, token_id, collection_name,
        "NFT_BUY_DISPLACEMENT",
        a_tx, v_tx, a_r, v_r,
        a_transfers, v_transfers,
        a_block_data,
        core, optional, eff_result,
        a_gas, v_gas,
        is_cross_block,
        attacker_block, victim_block,
        match_source,
        wash_trade_suspect,
    )

    add_temporal_analysis(entry, victim_block, blocks_dir, target_v)

    # Auction duration gate: if price jumped (relist scenario), reject
    auction_ok = entry["temporal_analysis"].get("auction_duration_ok", True)
    entry["optional_heuristics"]["auction_duration_ok"] = auction_ok
    if not auction_ok:
        return None, {"reason": "auction_duration_concern",
                      "block": victim_block, "a_hash": a_hash, "v_hash": v_hash}

    # Price anomaly gate: attacker paid LESS than victim = impossible in genuine
    # fixed-price displacement. Skipped for Wyvern atomicMatch_ pairs because
    # Wyvern encodes ETH payment inside the signed order struct, not as tx.value,
    # making tx.value an unreliable price proxy for Wyvern transactions.
    price_flag = entry.get("price_analysis", {}).get("price_equality_flag", "")
    is_wyvern_pair = (a_sel == "ab834bab" and v_sel == "ab834bab")
    if price_flag == "anomaly" and not is_wyvern_pair:
        return None, {"reason": "rejected:price_anomaly",
                      "block": victim_block, "a_hash": a_hash, "v_hash": v_hash}

    # [B-E1] Relist gate: if auction_flag AND victim's pending time is large,
    # this is more likely a new listing than frontrunning
    if price_flag == "auction_flag":
        victim_pending = entry["temporal_analysis"].get("victim_pending_blocks")
        if victim_pending is not None and victim_pending > AUCTION_MAX_PENDING_BLOCKS:
            return None, {"reason": "rejected:likely_relist_not_frontrun",
                          "block": victim_block, "a_hash": a_hash, "v_hash": v_hash}

    entry["input_similarity_score"] = round(sim, 4)
    return entry, None

# ============================================================
# POST-PROCESSING
# ============================================================
def post_process(jsonl_path: str) -> List[Dict]:
    attacks = jsonl_to_list(jsonl_path)
    if not attacks:
        return attacks
    log.info(f"[POST] {len(attacks):,} raw candidates loaded")

    attacker_counts:  Counter = Counter()
    pair_counts:      Counter = Counter()
    pair_blocks:      Dict    = defaultdict(list)
    attacker_victims: Dict    = defaultdict(set)

    for e in attacks:
        a  = e.get("attacker", "").lower()
        v  = e.get("victim",   "").lower()
        bn = e.get("_mining_meta", {}).get("block_number", 0)
        if a and v:
            attacker_counts[a]     += 1
            pair_counts[(a, v)]    += 1
            pair_blocks[(a, v)].append(bn)
            attacker_victims[a].add(v)

    for e in attacks:
        a  = e.get("attacker", "").lower()
        v  = e.get("victim",   "").lower()
        pair           = (a, v)
        total          = attacker_counts.get(a, 0)
        pair_total     = pair_counts.get(pair, 0)
        unique_victims = len(attacker_victims.get(a, set()))
        blocks         = pair_blocks.get(pair, [])
        spread         = (max(blocks) - min(blocks)) if len(blocks) > 1 else None

        a_cat = (
            "single"          if total == 1 else
            "low_repeat"      if total <= 3 else
            "moderate_repeat" if total <= 9 else
            "high_repeat"
        )
        p_cat = (
            "single"              if pair_total == 1 else
            "targeted_repeat"     if pair_total <= 3 else
            "persistent_targeting"
        )

        e["behavioral_analysis"] = {
            "attacker_total_appearances":  total,
            "attacker_frequency_category": a_cat,
            "attacker_unique_victims":     unique_victims,
            "attacker_bot_flag":           unique_victims >= 5 or total >= 10,
            "pair_total_appearances":      pair_total,
            "pair_frequency_category":     p_cat,
            "pair_block_spread":           spread,
            "targeted_attack":             pair_total >= 2,
            "dual_role":                   a in attacker_victims,  # [B-E10]
        }
        e["optional_heuristics"]["persistent_targeting"] = pair_total >= 3

        is_cross   = e.get("is_cross_block", False)
        price_flag = e.get("price_analysis", {}).get("price_equality_flag", "")

        tier, confirming = assign_detection_tier(
            e["core_heuristics"],
            e["optional_heuristics"],
            is_cross, price_flag,
        )
        e["detection_tier"]           = tier
        e["confirming_signals"]       = confirming
        e["confirming_signals_count"] = len([
            s for s in confirming if s in {
                "displacement_revert_confirmed",
                "token_id_matched",
                "persistent_targeting",
                "victim_failed_mint",
                "calldata_contract_match",
                "attacker_received_nft",
            }
        ])

    confirmed_n = sum(1 for e in attacks if e.get("detection_tier") == "CONFIRMED")
    suspected_n = sum(1 for e in attacks if e.get("detection_tier") == "SUSPECTED")
    cross_n     = sum(1 for e in attacks if e.get("is_cross_block"))
    log.info(
        f"[POST] CONFIRMED={confirmed_n:,} SUSPECTED={suspected_n:,} "
        f"CROSS_BLOCK={cross_n:,}"
    )
    return attacks

# ============================================================
# STATS
# ============================================================
class Stats:
    def __init__(self):
        self.d: Dict[str, Any] = {
            "transfers_indexed":              0,
            "unique_token_pairs":             0,
            "transfers_processed":            0,
            "transfers_skipped_checkpoint":   0,
            "transfers_no_attacker_tx":       0,   # attacker tx not in Phase 2
            "transfers_no_marketplace":       0,   # [B-E2] attacker used direct transfer
            "victim_candidates_found":        0,
            "victim_candidates_rejected":     0,
            "NFT_BUY_DISPLACEMENT_SAME_BLOCK": 0,
            "NFT_BUY_DISPLACEMENT_CROSS_BLOCK": 0,
            "NFT_SUPPRESSION":                0,
            "total_attacks":                  0,
            "total_rejected":                 0,
            "rejection_reasons":              defaultdict(int),
            "wash_trade_suspects":            0,
            "missing_attacker_blocks":        0,
            "victims_capped":                 0,   # FIX: tracks hits of MAX_VICTIMS_PER_TRANSFER
            "started_at":                     datetime.now().isoformat(),
        }
        self.tier_dist:          Counter = Counter()
        self.collection_dist:    Counter = Counter()
        self.confirming_signals: Counter = Counter()
        self.behavioral                  = {"targeted": 0, "bot_flagged": 0, "persistent": 0}
        self.flashbots                   = 0
        self.victim_linked_suppression   = 0

    def inc(self, key: str, n: int = 1):
        self.d[key] = self.d.get(key, 0) + n

    def inc_rejection(self, reason: str):
        self.d["rejection_reasons"][reason] += 1

    def update(self, attacks: List[Dict]):
        for e in attacks:
            self.tier_dist[e.get("detection_tier", "UNKNOWN")] += 1
            self.collection_dist[
                e.get("_mining_meta", {}).get("collection") or "unknown"] += 1
            for sig in e.get("confirming_signals", []):
                self.confirming_signals[sig] += 1
            ba = e.get("behavioral_analysis", {})
            if ba.get("targeted_attack"):   self.behavioral["targeted"]   += 1
            if ba.get("attacker_bot_flag"): self.behavioral["bot_flagged"] += 1
            if ba.get("pair_frequency_category") == "persistent_targeting":
                self.behavioral["persistent"] += 1
            if e.get("effective_gas_analysis", {}).get("is_flashbots_candidate"):
                self.flashbots += 1
            if e.get("method_b_metadata", {}).get("wash_trade_suspect"):
                self.d["wash_trade_suspects"] = self.d.get("wash_trade_suspects", 0) + 1

    def update_suppression(self, supp: List[Dict]):
        self.victim_linked_suppression = sum(
            1 for s in supp if s.get("victim_linkage_confirmed"))

    def save(self):
        self.d["updated_at"] = datetime.now().isoformat()
        out = dict(self.d)
        out["rejection_reasons"] = dict(self.d["rejection_reasons"])
        out["NFT_BUY_DISPLACEMENT"] = (
            out["NFT_BUY_DISPLACEMENT_SAME_BLOCK"] +
            out["NFT_BUY_DISPLACEMENT_CROSS_BLOCK"]
        )
        out["detection_tier_distribution"]     = dict(self.tier_dist)
        out["collection_distribution"]         = dict(self.collection_dist)
        out["confirming_signals_distribution"] = dict(self.confirming_signals)
        out["behavioral_signals"]              = self.behavioral
        out["flashbots_candidates"]            = self.flashbots
        out["suppression_victim_linked"]       = self.victim_linked_suppression
        _write_json(STATS_FILE, out)

# ============================================================
# MAIN RUN FUNCTION
# ============================================================
def run(limit: int = 0, reset: bool = False):
    t0 = time.time()
    log.info("=" * 65)
    log.info("NFT HEURISTIC DETECTOR — Method B (Event-Driven)")
    log.info(f"Block range  : {BLOCK_RANGE_START:,} – {BLOCK_RANGE_END:,}")
    log.info(f"  (Apr 2021 – Sep 2022, pre-merge Ethereum)")
    log.info(f"Victim window: N+0 to N+{VICTIM_WINDOW_BLOCKS} blocks (same-block + forward)")
    log.info(f"Input similarity gate : >= {MIN_INPUT_SIMILARITY} (Torres et al. H3)")
    log.info(f"Gas ordering gate     : strict > (Torres et al. H2, no ratio multiplier)")
    log.info(f"Victim failed (buy)  : {REQUIRE_VICTIM_FAILED_BUY}")
    log.info("=" * 65)

    if reset:
        for f in [ATTACKS_JSONL, STATS_FILE, CHECKPOINT_FILE]:
            if os.path.exists(f):
                os.remove(f)
        log.info("Checkpoint and output files cleared")

    checkpoint      = Checkpoint(CHECKPOINT_FILE)
    stats           = Stats()
    atk_writer      = StreamWriter(ATTACKS_JSONL)

    log.info(f"Checkpoint: {checkpoint.count():,} transfer entries already processed")

    def _save_and_exit():
        _sim.finish()
        atk_writer.close()
        checkpoint.save()
        stats.save()
        log.info(f"Saved — {atk_writer.count:,} attacks")

    # ─────────────────────────────────────────────────────────
    # BUY DISPLACEMENT — EVENT-DRIVEN
    # ─────────────────────────────────────────────────────────
    log.info(f"\n[BUY] Loading Phase 1 events from {BUY_EVENTS_FILE}")
    transfer_index = build_transfer_index(BUY_EVENTS_FILE)

    if not transfer_index:
        log.error("[BUY] Empty transfer index — check Phase 1 output path")
    else:
        stats.d["unique_token_pairs"] = len(transfer_index)
        total_transfers = sum(len(v) for v in transfer_index.values())
        stats.d["transfers_indexed"] = total_transfers
        log.info(
            f"[BUY] {len(transfer_index):,} unique (contract, token_id) pairs | "
            f"{total_transfers:,} total transfer events"
        )

        # Process each (contract, token_id) pair's transfer history
        processed_transfers = 0

        # Sort by first block_number for deterministic processing
        sorted_pairs = sorted(transfer_index.items(),
                              key=lambda kv: kv[1][0]["block"] if kv[1] else 0)

        if limit > 0:
            sorted_pairs = sorted_pairs[:limit]
            log.info(f"[BUY] Processing limited to {limit:,} token pairs")

        for (nft_contract, token_id), transfer_history in sorted_pairs:
            if _shutdown_requested:
                _save_and_exit(); return

            collection_name = _CONTRACT_TO_COLLECTION.get(
                nft_contract, "unknown")

            # Detect wash trade on this token's history [B-E6]
            wash_suspect = _is_wash_trade_suspect(
                nft_contract, token_id, transfer_history)

            # Process each successful transfer as a potential attacker tx
            for attacker_entry in transfer_history:
                if _shutdown_requested:
                    _save_and_exit(); return

                block  = attacker_entry["block"]
                tx_hash = attacker_entry["tx_hash"]

                # Skip if already processed
                if checkpoint.is_done(nft_contract, token_id, block):
                    stats.inc("transfers_skipped_checkpoint")
                    continue

                stats.inc("transfers_processed")
                processed_transfers += 1

                # Verify attacker tx via Phase 2 block data
                a_tx, a_r, a_block_data = verify_attacker_tx(
                    attacker_entry, BLOCKS_BUY_DIR)

                if a_tx is None:
                    # Attacker block not in Phase 2 OR attacker used direct transfer
                    target_check = None
                    # Try to find the tx to check if it was a direct transfer
                    blk = load_block(block, BLOCKS_BUY_DIR)
                    if blk is None:
                        stats.inc("missing_attacker_blocks")
                    else:
                        for tx in blk.get("transactions", []):
                            if _norm(tx.get("hash", "")) == tx_hash:
                                target_check = _norm(tx.get("to", ""))
                                break
                        del blk
                        if target_check and target_check not in NFT_MARKETPLACES:
                            stats.inc("transfers_no_marketplace")
                        else:
                            stats.inc("transfers_no_attacker_tx")
                    checkpoint.mark_done(nft_contract, token_id, block)
                    continue

                # Search for victim candidates in forward window (offset 0..N)
                victim_candidates = find_victim_candidates(
                    nft_contract, token_id, attacker_entry, BLOCKS_BUY_DIR,
                    attacker_block_data=a_block_data)  # [Fix B-2] reuse loaded block
                stats.inc("victim_candidates_found", len(victim_candidates))
                if len(victim_candidates) >= MAX_VICTIMS_PER_TRANSFER:
                    stats.inc("victims_capped")

                confirmed_this_transfer = 0
                for v_tx, v_r, victim_block in victim_candidates:
                    entry, rej = _verify_pair(
                        nft_contract, token_id, collection_name,
                        attacker_entry,
                        a_tx, a_r, a_block_data,
                        v_tx, v_r, victim_block,
                        BLOCKS_BUY_DIR,
                        wash_suspect,
                    )
                    if entry:
                        if atk_writer.write(entry):
                            is_cross = entry.get("is_cross_block", False)
                            if is_cross:
                                stats.inc("NFT_BUY_DISPLACEMENT_CROSS_BLOCK")
                            else:
                                stats.inc("NFT_BUY_DISPLACEMENT_SAME_BLOCK")
                            stats.inc("total_attacks")
                            confirmed_this_transfer += 1
                            a_block_n = attacker_entry["block"]
                            total_buy = (stats.d["NFT_BUY_DISPLACEMENT_SAME_BLOCK"] +
                                         stats.d["NFT_BUY_DISPLACEMENT_CROSS_BLOCK"])
                            log.debug(
                                f"[BUY] {nft_contract[:10]}... #{token_id} | "
                                f"atk_block={a_block_n} vic_block={victim_block} | "
                                f"total={total_buy:,} coll={collection_name}"
                            )
                    elif rej:
                        stats.inc("victim_candidates_rejected")
                        stats.inc("total_rejected")
                        stats.inc_rejection(rej.get("reason", "unknown"))

                del a_block_data
                checkpoint.mark_done(nft_contract, token_id, block)

            # Progress logging
            if processed_transfers % PROGRESS_LOG_EVERY == 0:
                total_buy = (stats.d["NFT_BUY_DISPLACEMENT_SAME_BLOCK"] +
                             stats.d["NFT_BUY_DISPLACEMENT_CROSS_BLOCK"])
                mem = _get_memory_mb()
                log.info(
                    f"[BUY] {processed_transfers:,} transfers processed | "
                    f"attacks={total_buy:,} | mem={mem:.0f}MB"
                )

            if processed_transfers % GC_EVERY == 0:
                gc.collect()

            if processed_transfers % 10_000 == 0:
                checkpoint.save()
                stats.save()

        total_buy = (stats.d["NFT_BUY_DISPLACEMENT_SAME_BLOCK"] +
                     stats.d["NFT_BUY_DISPLACEMENT_CROSS_BLOCK"])
        log.info(
            f"\n[BUY] Done — {total_buy:,} attacks "
            f"({stats.d['NFT_BUY_DISPLACEMENT_SAME_BLOCK']:,} same-block, "
            f"{stats.d['NFT_BUY_DISPLACEMENT_CROSS_BLOCK']:,} cross-block)"
        )
        log.info(
            f"[BUY] {stats.d['transfers_processed']:,} transfers processed | "
            f"{stats.d['missing_attacker_blocks']:,} missing blocks | "
            f"{stats.d['transfers_no_marketplace']:,} non-marketplace transfers"
        )

    # ─────────────────────────────────────────────────────────
    # FINISH & POST-PROCESS
    # ─────────────────────────────────────────────────────────
    _sim.finish()
    atk_writer.close()

    log.info("\n[POST] Behavioral analysis + tier assignment...")
    attacks = post_process(ATTACKS_JSONL)
    stats.update(attacks)

    log.info("[SAVE] Writing outputs...")
    _write_json(ATTACKS_JSON,          attacks)
    _write_json(ATTACKS_CONFIRMED_JSON,
                [e for e in attacks if e.get("detection_tier") == "CONFIRMED"])
    _write_json(ATTACKS_SUSPECTED_JSON,
                [e for e in attacks if e.get("detection_tier") == "SUSPECTED"])
    checkpoint.save()
    stats.save()

    elapsed = time.time() - t0
    h, m, s = int(elapsed // 3600), int((elapsed % 3600) // 60), int(elapsed % 60)
    confirmed_n = sum(1 for e in attacks if e.get("detection_tier") == "CONFIRMED")
    suspected_n = sum(1 for e in attacks if e.get("detection_tier") == "SUSPECTED")
    cross_n     = sum(1 for e in attacks if e.get("is_cross_block"))
    total_buy   = (stats.d["NFT_BUY_DISPLACEMENT_SAME_BLOCK"] +
                   stats.d["NFT_BUY_DISPLACEMENT_CROSS_BLOCK"])

    log.info("\n" + "=" * 65)
    log.info("NFT HEURISTIC DETECTOR Method B COMPLETE")
    log.info(f"  Block range  : {BLOCK_RANGE_START:,} – {BLOCK_RANGE_END:,}")
    log.info(f"  Transfers indexed     : {stats.d['transfers_indexed']:,}")
    log.info(f"  Transfers processed   : {stats.d['transfers_processed']:,}")
    log.info(f"  Victim candidates     : {stats.d['victim_candidates_found']:,}")
    log.info(f"  NFT_BUY_DISPLACEMENT  : {total_buy:,} "
             f"({stats.d['NFT_BUY_DISPLACEMENT_SAME_BLOCK']:,} same, "
             f"{stats.d['NFT_BUY_DISPLACEMENT_CROSS_BLOCK']:,} cross)")
    log.info(f"  Total candidates      : {stats.d['total_attacks']:,}")
    log.info(f"  ├─ CONFIRMED          : {confirmed_n:,}")
    log.info(f"  ├─ SUSPECTED          : {suspected_n:,}")
    log.info(f"  └─ Cross-block        : {cross_n:,}")
    log.info(f"  Total rejected        : {stats.d['total_rejected']:,}")
    log.info(f"  Missing attacker blks : {stats.d['missing_attacker_blocks']:,}")
    log.info(f"  Non-marketplace txs   : {stats.d['transfers_no_marketplace']:,}")
    log.info(f"  Runtime               : {h}h {m}m {s}s")
    log.info(f"\n  Collection distribution:")
    for col, cnt in stats.collection_dist.most_common():
        log.info(f"    {col}: {cnt:,}")
    log.info(f"\n  Confirming signals:")
    for sig, cnt in stats.confirming_signals.most_common():
        log.info(f"    {sig}: {cnt:,}")
    log.info(f"\n  Top rejection reasons:")
    for reason, cnt in sorted(
            stats.d["rejection_reasons"].items(), key=lambda x: -x[1])[:15]:
        log.info(f"    {reason}: {cnt:,}")
    log.info("=" * 65)

# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(
        description="NFT Heuristic Detector — Method B (Event-Driven)"
    )
    p.add_argument("--s1dir",     type=str,  help="Phase 1 output directory")
    p.add_argument("--s2dir",     type=str,  help="Phase 2 output directory")
    p.add_argument("--outdir",    type=str,  help="Phase 3 output directory")
    p.add_argument("--limit",     type=int,  default=0,
                   help="Process only first N token pairs (0=all)")
    p.add_argument("--relax-buy",  action="store_true",
                   help="Don't require victim_failed for BUY")
    p.add_argument("--gas-ratio",  type=float, default=MIN_GAS_RATIO,
                   help=f"Min gas price ratio (default {MIN_GAS_RATIO})")
    p.add_argument("--similarity", type=float, default=MIN_INPUT_SIMILARITY,
                   help=f"Min input similarity (default {MIN_INPUT_SIMILARITY})")
    p.add_argument("--victim-window", type=int, default=VICTIM_WINDOW_BLOCKS,
                   help=f"Forward block window for victims (default {VICTIM_WINDOW_BLOCKS})")
    p.add_argument("--reset",  action="store_true",
                   help="Clear checkpoint and output files before running")
    args = p.parse_args()

    if args.s1dir:
        S1_OUTPUT_DIR  = args.s1dir
        BUY_EVENTS_FILE  = os.path.join(S1_OUTPUT_DIR, "raw_events_buy.json")

    if args.s2dir:
        S2_OUTPUT_DIR   = args.s2dir
        BLOCKS_BUY_DIR  = os.path.join(S2_OUTPUT_DIR, "blocks", "buy")
        BLOCKS_MINT_DIR = os.path.join(S2_OUTPUT_DIR, "blocks", "mint")

    if args.outdir:
        OUTPUT_DIR             = args.outdir
        ATTACKS_JSONL          = os.path.join(OUTPUT_DIR, "candidate_attacks.jsonl")
        ATTACKS_JSON           = os.path.join(OUTPUT_DIR, "candidate_attacks.json")
        ATTACKS_CONFIRMED_JSON = os.path.join(OUTPUT_DIR, "attacks_confirmed.json")
        ATTACKS_SUSPECTED_JSON = os.path.join(OUTPUT_DIR, "attacks_suspected.json")
        SUPPRESSION_JSON       = os.path.join(OUTPUT_DIR, "suppression_candidates.json")
        STATS_FILE             = os.path.join(OUTPUT_DIR, "detection_stats.json")
        CHECKPOINT_FILE        = os.path.join(OUTPUT_DIR, "s3b_checkpoint.json")
        LOG_FILE               = os.path.join(OUTPUT_DIR, "s3b_detector.log")
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.relax_buy:       REQUIRE_VICTIM_FAILED_BUY  = False
    if args.gas_ratio:       MIN_GAS_RATIO              = args.gas_ratio
    if args.similarity:      MIN_INPUT_SIMILARITY       = args.similarity
    if args.victim_window:   VICTIM_WINDOW_BLOCKS       = args.victim_window

    run(
        limit = args.limit,
        reset = args.reset,
    )