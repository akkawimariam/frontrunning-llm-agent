"""
Script 1 — NFT Event Collector (v3 — with MAYC/CloneX/Otherdeed fixes)
========================================================================
ONLY script that touches the API.
Queries eth_getLogs for ERC721 Transfer events on target NFT collections.
Saves raw events + candidate block lists to disk.

FIXES applied:
  - MAYC mint range: chunk size reduced from 2000 → 100 blocks
  - CloneX mint: topic1 = CloneX contract address (pre-minter)
  - Otherdeed mint: topic1 = Otherdeed contract address + chunk size 200
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import sys
import time
import threading
import logging
import requests
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Any, Set, Tuple
from datetime import datetime

# Windows UTF-8 fix
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
RPC_URL = __import__("paths").logs_rpc_url(required=False)   # ETH_LOGS_RPC_URL (Ankr in the paper)

OUTPUT_DIR       = str(__import__('paths').MINING / 'nft' / "s1_events_output")
CHECKPOINT_FILE  = os.path.join(OUTPUT_DIR, "checkpoint.json")
LOG_FILE         = os.path.join(OUTPUT_DIR, "s1_collector.log")
STATS_FILE       = os.path.join(OUTPUT_DIR, "s1_stats.json")

# Output files — read by Script 2
BUY_EVENTS_FILE        = os.path.join(OUTPUT_DIR, "raw_events_buy.json")
MINT_EVENTS_FILE       = os.path.join(OUTPUT_DIR, "raw_events_mint.json")
BUY_CANDIDATES_FILE    = os.path.join(OUTPUT_DIR, "candidate_blocks_buy.json")
MINT_CANDIDATES_FILE   = os.path.join(OUTPUT_DIR, "candidate_blocks_mint.json")

# New output files for additional scan types
PUNKS_EVENTS_FILE       = os.path.join(OUTPUT_DIR, "raw_events_punks.json")
PUNKS_CANDIDATES_FILE   = os.path.join(OUTPUT_DIR, "candidate_blocks_punks.json")
AUCTION_EVENTS_FILE     = os.path.join(OUTPUT_DIR, "raw_events_auction.json")
AUCTION_CANDIDATES_FILE = os.path.join(OUTPUT_DIR, "candidate_blocks_auction.json")

# Rate limiting — Ankr Freemium free plan (200M credits/month, 25 RPS safe)
REQUESTS_PER_SEC = 25
MAX_WORKERS      = 4
LOG_CHUNK_SIZE   = 2_000  # default chunk size (works for most ranges)

# Competition thresholds
MIN_BUY_TRANSFERS = 1      # <-- CHANGE 1: lowered from 3 to 2
MIN_MINT_EVENTS   = 1      # <-- CHANGE 2: lowered from 3 to 1

RETRY_ATTEMPTS   = 5
RETRY_BASE_DELAY = 2.0
RETRY_MAX_DELAY  = 60.0

# ─────────────────────────────────────────────────────────────
# FIX #1: Smaller chunk sizes for dense mint windows
# MAYC minted 10,000 tokens in ~200 blocks → extremely dense
# Otherdeed mint also very dense (gas war)
# Default 2000-block chunks would overflow Ankr's 10k logs/call limit
# ─────────────────────────────────────────────────────────────
MINT_SMALL_CHUNK_COLLECTIONS = {
    # MAYC new range 13,113,500 → 13,118,000 = ~4,500 blocks.
    # Still using 100-block chunks: MAYC minted 10,000 tokens in ~1 hour
    # (~300 blocks), so density is very high in the actual mint window.
    "MAYC":       100,
    # Otherdeed new range 14,688,500 → 14,693,700 = ~5,200 blocks.
    # Gas war block density is extreme — keep 200-block chunks.
    "Otherdeed":  200,
}

# ─────────────────────────────────────────────────────────────
# FIX #2 & #3: Custom topic1 for pre‑minted collections
# CloneX and Otherdeed mint transfers have "from" = the contract itself,
# not the zero address. Querying with the real address filters correctly.
# Address is left‑padded to 32 bytes as required by eth_getLogs topics.
# ─────────────────────────────────────────────────────────────
MINT_FROM_TOPIC_OVERRIDE = {
    #removed 
    #"CloneX": "0x00000000000000000000000049cf6f5d44e70224e2e23fdcdd2c053f30ada28b",
    # Otherdeed removed from override:
    #   The previous override set topic1 to the Otherdeed contract address
    #   (0x34d85c9c...), but topic1 in an ERC-721 Transfer event is the FROM
    #   address (the token sender). For Otherdeed's public sale via _safeMint(),
    #   from = address(0). The contract address is tx.to, not topic1.
    #   That override was returning zero results. Otherdeed now uses
    #   MINT_USE_ZERO_FILTER = True (standard public mint from zero address).
}

# ─────────────────────────────────────────────────────────────
# TARGET NFT COLLECTIONS (supervisor‑approved, high demand)
# ─────────────────────────────────────────────────────────────
NFT_COLLECTIONS_BUY = {
    "BAYC":             "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",
    "CryptoPunks_Wrap": "0xb7f7f6c52f2e2fdb1963eab30438024864c313f6",
    "MAYC":             "0x60e4d786628fea6478f785a6d7e704777c86a7c6",
    "Azuki":            "0xed5af388653567af2f388e6224dc7c4b3241c544",
    "CloneX":           "0x49cf6f5d44e70224e2e23fdcdd2c053f30ada28b",
    "Otherdeed":        "0x34d85c9cdeb23fa97cb08333b511ac86e1c4e258",
}

NFT_COLLECTIONS_MINT = {
    "BAYC":      "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",
    "ArtBlocks": "0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270",
    "MAYC":      "0x60e4d786628fea6478f785a6d7e704777c86a7c6",
    "Azuki":     "0xed5af388653567af2f388e6224dc7c4b3241c544",
    # CloneX excluded: uses migrateToken(uint256) burn-and-reveal on RTFKT ERC-1155
    # contract (0x348fc118...), not a competitive public mint. No shared resource
    # is contested — each holder migrates their own unique vial. Confirmed on Etherscan.
    # Otherdeed excluded: KYC-gated + ApeCoin ERC-20 payment makes it
    # structurally incompatible with mempool-displacement detection.
    # CryptoPunks_Wrap intentionally excluded:
    #   Wrapping an existing CryptoPunk is not a mint — no new NFT is created.
    #   The Transfer event originates from the previous owner (not zero address),
    #   and wrapping requires already owning the Punk, so competitive mint sniping
    #   is impossible. Inclusion caused buy/mint index overlap and polluted the
    #   mint pipeline with secondary-market transfers.
}

COLLECTION_NAMES = {}
COLLECTION_NAMES.update({v.lower(): k for k, v in NFT_COLLECTIONS_BUY.items()})
COLLECTION_NAMES.update({v.lower(): k for k, v in NFT_COLLECTIONS_MINT.items()})

# ─────────────────────────────────────────────────────────────
# BLOCK RANGES (unchanged)
# ─────────────────────────────────────────────────────────────
BUY_RANGES_PER_COLLECTION = {
    "BAYC": [
        ("BAYC_WYVERN",       12_287_507, 14_000_000),
        ("BAYC_SEAPORT",      14_946_474, 15_537_000),
    ],
    "CryptoPunks_Wrap": [
        ("PUNKS_WYVERN",      12_000_000, 14_000_000),
        ("PUNKS_SEAPORT",     14_946_474, 15_537_000),
    ],
    "MAYC": [
        ("MAYC_WYVERN",       13_097_000, 14_000_000),
        ("MAYC_SEAPORT",      14_946_474, 15_537_000),
    ],
    "Azuki": [
        ("AZUKI_ACTIVE",      13_900_000, 15_537_000),
    ],
    "CloneX": [
        ("CLONEX_ACTIVE",     13_600_000, 15_537_000),
    ],
    "Otherdeed": [
        # OTHERDEED_MINT range (14_585_000 → 14_595_000) intentionally excluded:
        #   During the mint event, Otherdeed NFTs do not yet exist on secondary
        #   markets. Keeping this range in the buy pipeline caused the same
        #   Transfer events to appear in both raw_events_buy.json and
        #   raw_events_mint.json, producing spurious displacement candidates
        #   from what are actually mint events. The mint pipeline handles this
        #   range correctly via the dedicated mint sniping detector.
        ("OTHERDEED_SEAPORT", 14_946_474, 15_537_000),
    ],
}

# Mint ranges – note that MAYC and Otherdeed use small chunk sizes,
# and CloneX/Otherdeed use custom topic1 (handled automatically)
MINT_RANGES_PER_COLLECTION = {
    "BAYC": [
        # Verified: contract deployed block 12,292,922. Sold out at block 12,341,911
        # (May 1 2021). Upper bound tightened to actual sell-out block.
        ("BAYC_MINT", 12_292_922, 12_341_911),
    ],
    "ArtBlocks": [
        ("ARTBLOCKS_MAIN", 11_328_000, 15_537_394),
    ],
    "MAYC": [
        # Verified: launched block 13,113,074 (Aug 28 2021). Public Dutch auction
        # sold out within ~1 hour, entirely within block 13,113,445. Upper bound
        # tightened to actual sell-out block.
        ("MAYC_MINT", 13_113_000, 13_113_445),
    ],
    "Azuki": [
        # CORRECTED: previous range 13,991,000→14,005,000 was pre-deployment.
        # Contract deployed at block 14,001,385. Dutch auction went live and
        # concluded between blocks 14,025,214→14,026,920 (Jan 12 2022, 4 min).
        # Allowlist and public sale phases extended to ~Jan 15 2022 (~block 14,044,000).
        # Range extended to 14,048,000 for safety buffer.
        ("AZUKI_MINT", 14_025_000, 14_048_000),
    ],
    "CloneX": [
        # CloneX excluded from mint pipeline — migrateToken is burn-and-reveal,
        # not a competitive public mint. No scan performed.
    ],
    "CryptoPunks_Wrap": [
        ("PUNKS_WRAP", 12_000_000, 13_000_000),  # no-op placeholder
    ],
    "Otherdeed": [
        # Excluded: KYC-gated + ApeCoin ERC-20 payment.
    ],
}

# Boolean flag: use zero‑address topic1 for mint scans.
# True for collections whose public mint emits Transfer(from=0x000...0, to=buyer, tokenId).
# BAYC, MAYC, Azuki: standard public mint() → from == zero address.
#   Without this filter, the mint scan over those block ranges also collects
#   secondary-market Transfer events, polluting the mint index with non-mint events.
# ArtBlocks: same — all project mints are from zero address.
# CloneX, Otherdeed: pre-minted by contract (handled via MINT_FROM_TOPIC_OVERRIDE).
# CryptoPunks_Wrap: wrapping transfers are from the previous owner, not zero.
#   CryptoPunks_Wrap is intentionally excluded from the mint pipeline entirely
#   (wrapping an existing Punk is not a mint — no new NFT is created).
# VERIFIED mint mechanism per collection (researched against deployed contract source):
#
#   BAYC:    public mintApe() → OpenZeppelin _mint() → from = address(0)
#   MAYC:    public mintMutants() → OpenZeppelin _mint() → from = address(0)
#            (serum-mutated apes use mutateApeWithSerum() → from = MAYC contract,
#             but those are not public-sale snipe targets and correctly excluded)
#   Azuki:   ERC721A _safeMint() → from = address(0)
#   ArtBlocks: standard _safeMint() → from = address(0)
#   CloneX:  Mint Vial burn-and-reveal; CloneX contract mints the avatar
#            → from = CloneX contract address (0...)
#            handled via MINT_FROM_TOPIC_OVERRIDE
#   Otherdeed: public mint() paid in APE, standard _safeMint() → from = address(0)
#              FIX: was in MINT_FROM_TOPIC_OVERRIDE with wrong contract address as topic1.
#              topic1 = FROM address in Transfer event, not tx.to.
#              Moved here with True — correct filter for public sale mints.
#   CryptoPunks_Wrap: excluded from mint pipeline entirely (wrapping ≠ minting)
MINT_USE_ZERO_FILTER = {
    "BAYC":             True,
    "ArtBlocks":        True,
    "MAYC":             True,
    "Azuki":            True,
    # CloneX removed: excluded from mint pipeline entirely
    "CryptoPunks_Wrap": False,
    "Otherdeed":        False,
}


# ─────────────────────────────────────────────────────────────
# CRYPTOPUNKS NATIVE CONTRACT
# Native marketplace — predates ERC-721, has its own event system.
# Separate from the ERC-721 wrapper (0xb7f7f6c5...) already in BUY collections.
# Bose et al. Table I: 53 Buy-Buy, 2 Buy-Cancel, 200 Place-Bid-Accept-Bid,
#                       130 Listing-Buy instances detected here.
# ─────────────────────────────────────────────────────────────
CRYPTOPUNKS_NATIVE_ADDR  = "0xb47e3cd837ddf8e4c57f05d70ab865de6e193bbb"
CRYPTOPUNKS_NATIVE_NAME  = "CryptoPunks_Native"

# Scan the full study range — CryptoPunks has been active since 2017.
# Our study starts at block 12,000,000 (Apr 2021) matching the rest of pipeline.
PUNKS_SCAN_RANGES = [
    ("PUNKS_NATIVE_FULL", 12_000_000, 15_537_394),
]

# Chunk size: CryptoPunks had significant volume peaks in 2021-2022.
# 1000-block chunks are safe — peak volume never approached 10k events/chunk.
PUNKS_CHUNK_SIZE = 1_000

# ─────────────────────────────────────────────────────────────
# NOUNS DAO AUCTION HOUSE
# Proxy address (all events emitted here): 0x830bd73e4184cef73443c15111a1df14e495c706
# Nouns launched August 8, 2021 → block 13,072,020.
# Use block 13,070,000 as start to ensure no auctions missed.
# Each Noun is auctioned for exactly 24 hours → 1 auction ≈ 7200 blocks.
# In range 13,070,000 → 15,537,394 there are ~330 Noun auctions.
# Low volume: 50-block chunks are more than sufficient (1-2 events per block max).
# ─────────────────────────────────────────────────────────────
NOUNS_AUCTION_ADDR  = "0x830bd73e4184cef73443c15111a1df14e495c706"
NOUNS_AUCTION_NAME  = "NounsAuction"

NOUNS_SCAN_RANGES = [
    ("NOUNS_AUCTION_FULL",      13_070_000, 15_537_394),  # pre-merge (original)
    ("NOUNS_AUCTION_POSTMERGE", 15_537_394, 16_500_000),  # post-merge extension
    ("NOUNS_AUCTION_EXT2",      16_500_000, 17_500_000),
    # Extended to block 16,500,000 (~Jan 2023) for auction analysis only.
    # Justified: The Merge changed consensus only — EIP-1559, gas mechanics,
    # and createBid transaction behavior are identical pre/post merge.
]

NOUNS_CHUNK_SIZE = 1_000

# ─────────────────────────────────────────────────────────────
# LIL NOUNS DAO AUCTION HOUSE
# Proxy address: 0x55e0F7A3bB39a28Bd7Bcc458e04b3cF00Ad3219E (official SDK mainnet)
# Lil Nouns is a direct fork of Nouns DAO — identical contract ABI.
# Auctions every 15 minutes (96/day) vs Nouns' 1/day.
# Launched December 2021 → start scan at block 13,700,000.
# Same AuctionBid event topic as Nouns (identical contract code).
# Much higher event volume than Nouns — use 500-block chunks.
# ─────────────────────────────────────────────────────────────
LIL_NOUNS_AUCTION_ADDR = "0x55e0F7A3bB39a28Bd7Bcc458e04b3cF00Ad3219E"
LIL_NOUNS_AUCTION_NAME = "LilNounsAuction"

LIL_NOUNS_SCAN_RANGES = [
    ("LIL_NOUNS_AUCTION_FULL",      14_755_301, 15_537_394),  # pre-merge (original)
    ("LIL_NOUNS_AUCTION_POSTMERGE", 15_537_394, 16_500_000),  # post-merge extension
    ("LIL_NOUNS_AUCTION_EXT2",      16_500_000, 17_500_000),
    # Lil Nouns only had 100 days in pre-merge window (launched Dec 2021).
    # Extension captures ~270 more days of Lil Nouns activity at peak engagement.
]

LIL_NOUNS_CHUNK_SIZE = 500   # smaller chunks — 96 auctions/day means much higher bid volume

# Register in COLLECTION_NAMES for log readability
COLLECTION_NAMES[LIL_NOUNS_AUCTION_ADDR.lower()] = "LilNounsAuction"

# Minimum event thresholds for candidate block selection
MIN_PUNKS_EVENTS   = 1   # any PunkBought/PunkOffered/PunkBidEntered = candidate
MIN_AUCTION_EVENTS = 1   # any AuctionBid = candidate

# ─────────────────────────────────────────────────────────────
# EVENT TOPICS
# ─────────────────────────────────────────────────────────────
ERC721_TRANSFER_TOPIC = (
    "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
)
ZERO_ADDRESS_TOPIC = (
    "0x0000000000000000000000000000000000000000000000000000000000000000"
)

# ─────────────────────────────────────────────────────────────
# CRYPTOPUNKS NATIVE EVENT TOPICS
# Contract: 0xb47e3cd837ddf8e4c57f05d70ab865de6e193bbb
# These predate ERC-721 — no standard Transfer event is emitted.
# All topics verified against Etherscan live transaction logs.
# Source: github.com/larvalabs/cryptopunks CryptoPunksMarket.sol
# ─────────────────────────────────────────────────────────────
PUNK_BOUGHT_TOPIC = (
    "0x58e5d5a525e3b40bc15abaa38b5882678db1ee68befd2f60bafe3a7fd06db9e3"
)
# event PunkBought(uint indexed punkIndex, uint value,
#                  address indexed fromAddress, address indexed toAddress)
# topics[1]=punkIndex, topics[2]=fromAddress(seller), topics[3]=toAddress(buyer)

PUNK_OFFERED_TOPIC = (
    "0x3c7b682d5da98001a9b8cbda6c647d2c63d698a4184fd1d55e2ce7b66f5d21eb"
)
# event PunkOffered(uint indexed punkIndex, uint minValue,
#                   address indexed toAddress)
# topics[1]=punkIndex, topics[2]=toAddress (0x0 = anyone)

PUNK_BID_ENTERED_TOPIC = (
    "0x5b859394fabae0c1ba88baffe67e751ab5248d2e879028b8c8d6897b0519f56a"
)
# event PunkBidEntered(uint indexed punkIndex, uint value,
#                      address indexed fromAddress)
# topics[1]=punkIndex, topics[2]=fromAddress(bidder)

PUNK_BID_WITHDRAWN_TOPIC = (
    "0x6f30e1ee4d81dcc7a8a478577f65d2ed2edb120565960ac45fe7c50551c87932"
)
# event PunkBidWithdrawn(uint indexed punkIndex, uint value,
#                        address indexed fromAddress)
# topics[1]=punkIndex, topics[2]=fromAddress(bidder)

# ─────────────────────────────────────────────────────────────
# NOUNS DAO AUCTION HOUSE EVENT TOPICS
# Proxy contract: 0x830bd73e4184cef73443c15111a1df14e495c706
# Implementation: 0xf15a943787014461d94da08ad4040f79cd7c124e
# Events are emitted by the proxy address.
# Source: github.com/nounsDAO/nouns-monorepo INounsAuctionHouse.sol
# ─────────────────────────────────────────────────────────────
NOUNS_AUCTION_BID_TOPIC = (
    "0x1159164c56f277e6fc99c11731bd380e0347deb969b75523398734c252706ea3"
)
# event AuctionBid(uint256 indexed nounId, address sender,
#                  uint256 value, bool extended)
# topics[1]=nounId, data=(sender, value, extended)

NOUNS_AUCTION_CREATED_TOPIC = (
    "0xd6eddd1118d71820909c1197aa966dbc15ed6f508554252169cc3d5ccac756ca"
)
# event AuctionCreated(uint256 indexed nounId, uint256 startTime,
#                      uint256 endTime)
# topics[1]=nounId, data=(startTime, endTime)

NOUNS_AUCTION_SETTLED_TOPIC = (
    "0xc9f72b276a388619c6d185d146697036241880c36654b1a3ffdad07c24038d99"
)
# event AuctionSettled(uint256 indexed nounId, address winner,
#                      uint256 amount)
# topics[1]=nounId, data=(winner, amount)

# ─────────────────────────────────────────────────────────────
# LOGGING & RATE LIMITER (unchanged)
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

class RateLimiter:
    def __init__(self, rps: float = REQUESTS_PER_SEC):
        self._lock     = threading.Lock()
        self._last     = 0.0
        self._interval = 1.0 / rps

    def wait(self):
        with self._lock:
            gap = self._interval - (time.time() - self._last)
            if gap > 0:
                time.sleep(gap)
            self._last = time.time()

# ─────────────────────────────────────────────────────────────
# RPC CLIENT (unchanged)
# ─────────────────────────────────────────────────────────────
_rpc_id      = 0
_rpc_id_lock = threading.Lock()

def _next_id() -> int:
    global _rpc_id
    with _rpc_id_lock:
        _rpc_id += 1
        return _rpc_id

class RpcClient:
    def __init__(self, url: str, rl: RateLimiter):
        self.url = url
        self.rl  = rl
        self._s  = requests.Session()
        self._s.headers.update({"Content-Type": "application/json"})

    def _call(self, method: str, params: list) -> Any:
        payload = {
            "jsonrpc": "2.0",
            "method":  method,
            "params":  params,
            "id":      _next_id(),
        }
        delay = RETRY_BASE_DELAY
        last_err = None

        for attempt in range(RETRY_ATTEMPTS):
            try:
                self.rl.wait()
                resp = self._s.post(self.url, json=payload, timeout=30)
                if resp.status_code != 200:
                    log.warning(f"HTTP {resp.status_code} [{method}]: {resp.text[:200]}")
                    resp.raise_for_status()
                data = resp.json()
                if "error" in data:
                    err = data["error"]
                    code = err.get("code", 0)
                    msg = err.get("message", str(err))
                    raise ValueError(f"RPC error {code}: {msg}")
                return data.get("result")
            except Exception as e:
                last_err = e
                msg_lower = str(e).lower()
                is_rate = any(k in msg_lower for k in ("429", "rate limit", "quota", "resource exhausted", "too many"))
                if attempt == RETRY_ATTEMPTS - 1:
                    break
                sleep_t = min(delay * (3 if is_rate else 1), RETRY_MAX_DELAY)
                log.warning(f"[{method}] attempt {attempt+1}/{RETRY_ATTEMPTS}: {str(e)[:120]} → retry in {sleep_t:.1f}s")
                time.sleep(sleep_t)
                delay = min(delay * 2, RETRY_MAX_DELAY)
        log.error(f"[{method}] failed after {RETRY_ATTEMPTS} attempts: {last_err}")
        return None

    def get_logs(self, from_block: int, to_block: int, address: str, topics: List) -> List[Dict]:
        params = [{
            "fromBlock": hex(from_block),
            "toBlock":   hex(to_block),
            "address":   address.lower(),
            "topics":    topics,
        }]
        try:
            result = self._call("eth_getLogs", params)
            return result or []
        except Exception as e:
            log.error(f"getLogs [{from_block}-{to_block}] {address}: {e}")
            return []

# ─────────────────────────────────────────────────────────────
# CHECKPOINT & EVENT ACCUMULATOR
# ─────────────────────────────────────────────────────────────
class Checkpoint:
    def __init__(self, path: str):
        self.path  = path
        self._lock = threading.Lock()
        self._d    = self._load()

    def _load(self) -> Dict:
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    return json.load(f)
            except Exception:
                pass
        return {"chunks_done": {}, "started_at": datetime.now().isoformat()}

    def save(self):
        with self._lock:
            self._d["updated_at"] = datetime.now().isoformat()
            tmp = f"{self.path}.{threading.get_ident()}.tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(self._d, f, indent=2)
                if os.path.exists(self.path):
                    os.remove(self.path)
                os.replace(tmp, self.path)
            except Exception as e:
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except Exception:
                    pass
                log.warning(f"Checkpoint save failed: {e}")

    def is_done(self, key: str) -> bool:
        with self._lock:
            return self._d["chunks_done"].get(key, False)

    def mark_done(self, key: str):
        with self._lock:
            self._d["chunks_done"][key] = True

class EventAccumulator:
    def __init__(self, scan_type: str):
        self._lock = threading.Lock()
        self.scan_type = scan_type
        self._events: List[Dict] = []
        self._block_counts: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._block_txs: Dict[int, Set[str]] = defaultdict(set)

    def add(self, logs: List[Dict], collection_addr: str):
        if not logs:
            return
        with self._lock:
            for lg in logs:
                bn = _hex_to_int(lg.get("blockNumber", 0))
                tx = (lg.get("transactionHash") or "").lower()
                if not bn:
                    continue
                self._events.append({
                    "blockNumber": bn,
                    "transactionHash": tx,
                    "logIndex": _hex_to_int(lg.get("logIndex", 0)),
                    "address": (lg.get("address") or "").lower(),
                    "topics": lg.get("topics", []),
                    "data": lg.get("data", "0x"),
                    "collection": collection_addr.lower(),
                    "collection_name": COLLECTION_NAMES.get(collection_addr.lower(), "UNKNOWN"),
                })
                self._block_counts[bn][collection_addr.lower()] += 1
                if tx:
                    self._block_txs[bn].add(tx)

    def get_candidate_blocks(self, min_threshold: int) -> Dict[int, Dict]:
        with self._lock:
            result = {}
            for bn, coll_counts in self._block_counts.items():
                hot = {addr: cnt for addr, cnt in coll_counts.items() if cnt >= min_threshold}
                if hot:
                    # <-- CHANGE 3: add competition_levels dict (hot collection -> count)
                    competition_levels = {addr: cnt for addr, cnt in hot.items()}
                    result[bn] = {
                        "collections": coll_counts,
                        "hot_collections": list(hot.keys()),
                        "tx_hashes": list(self._block_txs[bn]),
                        "total_events": sum(coll_counts.values()),
                        "competition_levels": competition_levels,   # new field
                    }
            return result

    def get_events(self) -> List[Dict]:
        with self._lock:
            return list(self._events)

    @property
    def total_events(self) -> int:
        with self._lock:
            return len(self._events)

    @property
    def total_blocks(self) -> int:
        with self._lock:
            return len(self._block_counts)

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

def _atomic_save(path: str, data: Any):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    if os.path.exists(path):
        os.remove(path)
    os.replace(tmp, path)
    log.info(f"Saved to {path} ({os.path.getsize(path):,} bytes)")

# ─────────────────────────────────────────────────────────────
# CORE SCAN FUNCTION
# ─────────────────────────────────────────────────────────────
def scan_collection(
        client:          RpcClient,
        checkpoint:      Checkpoint,
        accumulator:     EventAccumulator,
        collection_name: str,
        collection_addr: str,
        start:           int,
        end:             int,
        topics:          List,
        scan_type:       str,
        chunk_size:      int = LOG_CHUNK_SIZE,
) -> int:
    """
    Scan one collection over a block range using getLogs.
    Returns total log entries found for this collection/range.
    Resumes from checkpoint if interrupted.
    """
    total_found = 0
    chunk       = start

    while chunk <= end:
        chunk_end = min(chunk + chunk_size - 1, end)
        ck_key    = f"{scan_type}|{collection_addr.lower()}|{chunk}"

        if checkpoint.is_done(ck_key):
            chunk = chunk_end + 1
            continue

        logs = client.get_logs(
            from_block = chunk,
            to_block   = chunk_end,
            address    = collection_addr,
            topics     = topics,
        )

        if logs:
            accumulator.add(logs, collection_addr)
            total_found += len(logs)

        checkpoint.mark_done(ck_key)
        checkpoint.save()

        # Progress log every 50 chunks so the log is never silent for more than ~15s
        chunks_done = (chunk - start) // chunk_size + 1
        total_chunks = max((end - start) // chunk_size + 1, 1)
        if chunks_done % 50 == 0 or chunk_end >= end:
            pct = chunks_done / total_chunks * 100
            log.info(
                f"[{scan_type}] {collection_name} "
                f"chunk {chunks_done:,}/{total_chunks:,} ({pct:.1f}%) | "
                f"block {chunk_end:,} | events so far: {total_found:,}"
            )

        chunk = chunk_end + 1

    return total_found

# ─────────────────────────────────────────────────────────────
# STARTUP CLEANUP — removes contaminated events from existing files
# without touching valid already-collected data.
#
# Must run before any new collection so the event files are clean
# before the incremental merge logic appends new events.
#
# Three cleanup operations:
#   1. Remove CryptoPunks_Wrap entries from raw_events_mint.json
#      Rationale: wrapping is not a mint; these events should never
#      have been in the mint pipeline (buy/mint index overlap fix).
#
#   2. Remove BAYC, MAYC, Azuki entries from raw_events_mint.json
#      Rationale: previously collected without zero-address filter,
#      so secondary-market Transfer events in those mint-window block
#      ranges were included. They will be re-fetched correctly with
#      the zero-address topic1 filter applied.
#      The checkpoint keys for those ranges are also cleared so the
#      scanner re-fetches them.
#
#   3. Remove Otherdeed events in blocks 14_585_000 → 14_595_000
#      from raw_events_buy.json.
#      Rationale: that block range is the Otherdeed mint event window.
#      During the mint, no secondary-market sales occur, so those
#      events belong exclusively to the mint pipeline. Leaving them
#      in the buy file would produce spurious displacement candidates.
# ─────────────────────────────────────────────────────────────
OTHERDEED_MINT_START = 14_585_000
OTHERDEED_MINT_END   = 14_595_000

CRYPTOPUNKS_WRAP_ADDR = "0xb7f7f6c52f2e2fdb1963eab30438024864c313f6"

# Collections whose mint events must be re-fetched with zero-address filter.
# Their existing entries in raw_events_mint.json are removed here so the
# re-fetch produces a clean, filter-correct dataset.
MINT_RECOLLECT_COLLECTIONS = {
    "BAYC":      "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",
    "MAYC":      "0x60e4d786628fea6478f785a6d7e704777c86a7c6",
    "Azuki":     "0xed5af388653567af2f388e6224dc7c4b3241c544",  # ADD — range was wrong
    "Otherdeed": "0x34d85c9cdeb23fa97cb08333b511ac86e1c4e258",
    # CloneX removed from recollect — excluded entirely from mint pipeline
    # Otherdeed added: previously in MINT_FROM_TOPIC_OVERRIDE with wrong topic1
    # (contract address instead of from-address). Filter returned zero events.
    # Now uses MINT_USE_ZERO_FILTER = True — checkpoint must be cleared so
    # the correct zero-address filter re-fetches the Otherdeed mint range.
}


def cleanup_existing_event_files(checkpoint: "Checkpoint") -> None:
    """
    Remove contaminated events from existing Phase 1 output files and
    clear the corresponding checkpoint keys so affected ranges are re-fetched.

    Safe to call on every run — operations are idempotent:
    if the files are already clean, the counts will be zero.
    """
    # ── 1 & 2: Clean raw_events_mint.json ───────────────────────
    if os.path.exists(MINT_EVENTS_FILE):
        try:
            with open(MINT_EVENTS_FILE, encoding="utf-8") as f:
                mint_events = json.load(f)
        except Exception as e:
            log.warning(f"[CLEANUP] Could not load {MINT_EVENTS_FILE}: {e}")
            mint_events = []

        recollect_addrs = {a.lower() for a in MINT_RECOLLECT_COLLECTIONS.values()}
        punks_addr      = CRYPTOPUNKS_WRAP_ADDR.lower()

        before = len(mint_events)
        kept = []
        removed_punks   = 0
        removed_recollect = 0
        for ev in mint_events:
            addr = (ev.get("address") or ev.get("collection") or "").lower()
            if addr == punks_addr:
                removed_punks += 1
                continue
            if addr in recollect_addrs:
                removed_recollect += 1
                continue
            kept.append(ev)

        if removed_punks > 0 or removed_recollect > 0:
            _atomic_save(MINT_EVENTS_FILE, kept)
            log.info(
                f"[CLEANUP] mint events: {before:,} → {len(kept):,} "
                f"(removed {removed_punks:,} CryptoPunks_Wrap, "
                f"{removed_recollect:,} BAYC/MAYC/Azuki pre-filter events)"
            )
        else:
            log.info(f"[CLEANUP] mint events already clean ({before:,} events, nothing removed)")
    else:
        log.info(f"[CLEANUP] {MINT_EVENTS_FILE} not found — skipping mint cleanup")

    # ── 3: Clean raw_events_buy.json — remove Otherdeed mint-window events ──
    if os.path.exists(BUY_EVENTS_FILE):
        try:
            with open(BUY_EVENTS_FILE, encoding="utf-8") as f:
                buy_events = json.load(f)
        except Exception as e:
            log.warning(f"[CLEANUP] Could not load {BUY_EVENTS_FILE}: {e}")
            buy_events = []

        otherdeed_addr = "0x34d85c9cdeb23fa97cb08333b511ac86e1c4e258"
        before = len(buy_events)
        kept = []
        removed_otherdeed = 0
        for ev in buy_events:
            addr = (ev.get("address") or ev.get("collection") or "").lower()
            bn   = ev.get("blockNumber", 0)
            if isinstance(bn, str):
                try:
                    bn = int(bn, 16) if bn.startswith("0x") else int(bn)
                except Exception:
                    bn = 0
            if addr == otherdeed_addr and OTHERDEED_MINT_START <= bn <= OTHERDEED_MINT_END:
                removed_otherdeed += 1
                continue
            kept.append(ev)

        if removed_otherdeed > 0:
            _atomic_save(BUY_EVENTS_FILE, kept)
            log.info(
                f"[CLEANUP] buy events: {before:,} → {len(kept):,} "
                f"(removed {removed_otherdeed:,} Otherdeed mint-window events "
                f"[blocks {OTHERDEED_MINT_START:,}–{OTHERDEED_MINT_END:,}])"
            )
        else:
            log.info(f"[CLEANUP] buy events already clean ({before:,} events, nothing removed)")
    else:
        log.info(f"[CLEANUP] {BUY_EVENTS_FILE} not found — skipping buy cleanup")

    # ── 4: Clear checkpoint keys for BAYC/MAYC/Azuki mint ranges ────────────
    # These ranges must be re-fetched with the corrected zero-address filter.
    # Clearing the keys forces scan_collection() to re-query those chunks.
    cleared = 0
    for coll_name, coll_addr in MINT_RECOLLECT_COLLECTIONS.items():
        ranges = MINT_RANGES_PER_COLLECTION.get(coll_name, [])
        chunk_sz = MINT_SMALL_CHUNK_COLLECTIONS.get(coll_name, LOG_CHUNK_SIZE)
        for _, rstart, rend in ranges:
            chunk = rstart
            while chunk <= rend:
                ck_key = f"MINT|{coll_addr.lower()}|{chunk}"
                if checkpoint.is_done(ck_key):
                    # Clear by setting to False — mark_done sets True,
                    # so we directly manipulate the internal dict.
                    with checkpoint._lock:
                        checkpoint._d["chunks_done"][ck_key] = False
                    cleared += 1
                chunk += chunk_sz

    if cleared > 0:
        checkpoint.save()
        log.info(
            f"[CLEANUP] Cleared {cleared:,} checkpoint keys for "
            f"BAYC/MAYC/Azuki mint ranges — will be re-fetched with zero-address filter"
        )
    else:
        log.info("[CLEANUP] No mint checkpoint keys needed clearing (already clean)")

    # ── 5: Clean candidate_blocks_mint.json ─────────────────────
    # Remove CryptoPunks_Wrap and BAYC/MAYC/Azuki candidate block entries
    # so the updated scan produces a clean merged candidate list.
    if os.path.exists(MINT_CANDIDATES_FILE):
        try:
            with open(MINT_CANDIDATES_FILE, encoding="utf-8") as f:
                mint_candidates = json.load(f)
        except Exception:
            mint_candidates = {}

        recollect_addrs_set = recollect_addrs | {punks_addr}
        before_c = len(mint_candidates)
        cleaned_candidates = {}
        for bn_str, meta in mint_candidates.items():
            hot = meta.get("hot_collections", [])
            # Keep block only if it has at least one hot collection
            # that is NOT in the contaminated set
            remaining_hot = [a for a in hot if a.lower() not in recollect_addrs_set]
            if remaining_hot:
                meta_copy = dict(meta)
                meta_copy["hot_collections"] = remaining_hot
                cleaned_candidates[bn_str] = meta_copy
        removed_c = before_c - len(cleaned_candidates)
        if removed_c > 0:
            _atomic_save(MINT_CANDIDATES_FILE, cleaned_candidates)
            log.info(
                f"[CLEANUP] mint candidates: {before_c:,} → {len(cleaned_candidates):,} "
                f"(removed {removed_c:,} blocks whose only hot collection was contaminated)"
            )
        else:
            log.info(f"[CLEANUP] mint candidates already clean ({before_c:,} blocks)")
    else:
        log.info(f"[CLEANUP] {MINT_CANDIDATES_FILE} not found — skipping")

    # ── 6: Clean candidate_blocks_buy.json ──────────────────────
    # Remove Otherdeed mint-window blocks from buy candidates.
    if os.path.exists(BUY_CANDIDATES_FILE):
        try:
            with open(BUY_CANDIDATES_FILE, encoding="utf-8") as f:
                buy_candidates = json.load(f)
        except Exception:
            buy_candidates = {}

        otherdeed_addr_c = "0x34d85c9cdeb23fa97cb08333b511ac86e1c4e258"
        before_bc = len(buy_candidates)
        cleaned_buy = {}
        for bn_str, meta in buy_candidates.items():
            try:
                bn_int = int(bn_str)
            except ValueError:
                cleaned_buy[bn_str] = meta
                continue
            if OTHERDEED_MINT_START <= bn_int <= OTHERDEED_MINT_END:
                hot = meta.get("hot_collections", [])
                # Only remove if Otherdeed is the sole hot collection in this block
                non_otherdeed = [a for a in hot if a.lower() != otherdeed_addr_c]
                if not non_otherdeed:
                    continue  # drop the entire block entry
                else:
                    # Other collections also hot in this block — keep but remove Otherdeed
                    meta_copy = dict(meta)
                    meta_copy["hot_collections"] = non_otherdeed
                    cleaned_buy[bn_str] = meta_copy
            else:
                cleaned_buy[bn_str] = meta
        removed_bc = before_bc - len(cleaned_buy)
        if removed_bc > 0:
            _atomic_save(BUY_CANDIDATES_FILE, cleaned_buy)
            log.info(
                f"[CLEANUP] buy candidates: {before_bc:,} → {len(cleaned_buy):,} "
                f"(removed {removed_bc:,} Otherdeed mint-window blocks "
                f"[{OTHERDEED_MINT_START:,}–{OTHERDEED_MINT_END:,}])"
            )
        else:
            log.info(f"[CLEANUP] buy candidates already clean ({before_bc:,} blocks)")
    else:
        log.info(f"[CLEANUP] {BUY_CANDIDATES_FILE} not found — skipping")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def run():
    t0 = time.time()
    log.info("=" * 60)
    log.info("Script 1 v3 -- NFT Event Collector (with MAYC/CloneX/Otherdeed fixes)")
    log.info(f"RPC: {RPC_URL[:60]}...")
    log.info(f"Output: {OUTPUT_DIR}")
    log.info(f"BUY collections : {list(NFT_COLLECTIONS_BUY.keys())}")
    log.info(f"MINT collections: {list(NFT_COLLECTIONS_MINT.keys())}")
    log.info(f"MINT small chunk sizes: {MINT_SMALL_CHUNK_COLLECTIONS}")
    log.info(f"MINT custom topic1: {list(MINT_FROM_TOPIC_OVERRIDE.keys())}")
    log.info("=" * 60)

    rl         = RateLimiter(REQUESTS_PER_SEC)
    client     = RpcClient(RPC_URL, rl)
    checkpoint = Checkpoint(CHECKPOINT_FILE)

    # ── STARTUP CLEANUP ──────────────────────────────────────────
    # Remove contaminated events from existing output files and clear
    # checkpoint keys for ranges that must be re-fetched with corrected filters.
    # This is idempotent — safe to run every time; if files are already
    # clean the operation completes with zero removals.
    log.info("\n[STARTUP CLEANUP] Checking existing event files for contamination...")
    cleanup_existing_event_files(checkpoint)
    log.info("[STARTUP CLEANUP] Done\n")

    buy_acc  = EventAccumulator("BUY")
    mint_acc = EventAccumulator("MINT")

    stats = {
        "started_at":            datetime.now().isoformat(),
        "buy_collections":       list(NFT_COLLECTIONS_BUY.keys()),
        "mint_collections":      list(NFT_COLLECTIONS_MINT.keys()),
        "buy_events_total":      0,
        "mint_events_total":     0,
        "buy_candidate_blocks":  0,
        "mint_candidate_blocks": 0,
        # <-- CHANGE 2: add threshold metadata
        "candidate_threshold": 1,
        "threshold_change_reason": "Lowered from 3 to 1 to capture one-on-one frontrunning pairs (two-party competition). Blocks with exactly 2 Transfer events represent direct attacker-victim competition without crowd noise.",
    }

    # ── PHASE 1A: BUY scan ───────────────────────────────────
    log.info("\n[PHASE 1A] Scanning for NFT_BUY_DISPLACEMENT events...")
    log.info(f"Collections: {list(NFT_COLLECTIONS_BUY.keys())}")
    log.info(f"Min transfers per block: {MIN_BUY_TRANSFERS}")

    buy_topics = [ERC721_TRANSFER_TOPIC]

    def _buy_scan_job(args):
        name, addr, start, end = args
        return scan_collection(
            client, checkpoint, buy_acc,
            name, addr, start, end,
            buy_topics, "BUY"
        )

    buy_jobs = []
    for coll_name, coll_addr in NFT_COLLECTIONS_BUY.items():
        for range_name, start, end in BUY_RANGES_PER_COLLECTION.get(coll_name, []):
            buy_jobs.append((coll_name, coll_addr, start, end))
            log.info(f"  BUY job: {coll_name} | {range_name} | {start:,} -> {end:,} ({end-start:,} blocks)")

    log.info(f"Total BUY scan jobs: {len(buy_jobs)}")

    total_buy_events = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_buy_scan_job, job): job for job in buy_jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                found = fut.result()
                total_buy_events += found
                log.info(f"[BUY] {job[0]} {job[2]:,}-{job[3]:,}: {found:,} events | total: {total_buy_events:,}")
            except Exception as e:
                log.error(f"[BUY] job {job[0]}: {e}")

    stats["buy_events_total"] = total_buy_events
    log.info(f"\n[PHASE 1A DONE] BUY events: {total_buy_events:,}")

    # ── PHASE 1B: MINT scan ───────────────────────────────────
    log.info("\n[PHASE 1B] Scanning for NFT_MINT_SNIPING events...")
    log.info(f"Collections: {list(NFT_COLLECTIONS_MINT.keys())}")
    log.info(f"Min events per block: {MIN_MINT_EVENTS}")

    def _get_mint_topics(collection_name: str) -> List[str]:
        """Determine topics for mint scan based on overrides and zero‑filter flag."""
        if collection_name in MINT_FROM_TOPIC_OVERRIDE:
            return [ERC721_TRANSFER_TOPIC, MINT_FROM_TOPIC_OVERRIDE[collection_name]]
        if MINT_USE_ZERO_FILTER.get(collection_name, False):
            return [ERC721_TRANSFER_TOPIC, ZERO_ADDRESS_TOPIC]
        return [ERC721_TRANSFER_TOPIC]

    def _mint_scan_job(args):
        name, addr, start_b, end_b = args
        topics = _get_mint_topics(name)
        chunk_sz = MINT_SMALL_CHUNK_COLLECTIONS.get(name, LOG_CHUNK_SIZE)
        return scan_collection(
            client, checkpoint, mint_acc,
            name, addr, start_b, end_b,
            topics, "MINT",
            chunk_size=chunk_sz
        )

    mint_jobs = []
    for coll_name, coll_addr in NFT_COLLECTIONS_MINT.items():
        for range_name, rstart, rend in MINT_RANGES_PER_COLLECTION.get(coll_name, []):
            mint_jobs.append((coll_name, coll_addr, rstart, rend))
            topics_desc = "custom-topic1" if coll_name in MINT_FROM_TOPIC_OVERRIDE else \
                          ("zero-filter" if MINT_USE_ZERO_FILTER.get(coll_name, False) else "all-transfers")
            chunk_sz = MINT_SMALL_CHUNK_COLLECTIONS.get(coll_name, LOG_CHUNK_SIZE)
            chunk_desc = f"chunk={chunk_sz}" if chunk_sz != LOG_CHUNK_SIZE else ""
            log.info(f"  MINT job: {coll_name} | {range_name} | {rstart:,} -> {rend:,} ({rend-rstart:,} blocks) | {topics_desc} {chunk_desc}")

    log.info(f"Total MINT scan jobs: {len(mint_jobs)}")

    total_mint_events = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_mint_scan_job, job): job for job in mint_jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                found = fut.result()
                total_mint_events += found
                log.info(f"[MINT] {job[0]} {job[2]:,}-{job[3]:,}: {found:,} events | total: {total_mint_events:,}")
            except Exception as e:
                log.error(f"[MINT] job {job[0]}: {e}")

    stats["mint_events_total"] = total_mint_events
    log.info(f"\n[PHASE 1B DONE] MINT events: {total_mint_events:,}")

    # ── PHASE 1C: CryptoPunks Native events ──────────────────────
    log.info("\n[PHASE 1C] Scanning CryptoPunks Native marketplace...")

    punks_acc = EventAccumulator("PUNKS")

    PUNKS_SCAN_CONFIGS = [
        ("PUNKS_BOUGHT",        [PUNK_BOUGHT_TOPIC]),        # sale confirmed
        ("PUNKS_OFFERED",       [PUNK_OFFERED_TOPIC]),       # listing created
        ("PUNKS_BID_ENTERED",   [PUNK_BID_ENTERED_TOPIC]),    # bid placed
        ("PUNKS_BID_WITHDRAWN", [PUNK_BID_WITHDRAWN_TOPIC]),  # bid withdrawn
    ]

    def _punks_scan_job(args):
        scan_label, start_b, end_b, topics = args
        return scan_collection(
            client, checkpoint, punks_acc,
            CRYPTOPUNKS_NATIVE_NAME, CRYPTOPUNKS_NATIVE_ADDR,
            start_b, end_b,
            topics, scan_label,
            chunk_size=PUNKS_CHUNK_SIZE
        )

    punks_jobs = []
    for event_label, topics in PUNKS_SCAN_CONFIGS:
        for range_name, rstart, rend in PUNKS_SCAN_RANGES:
            job_label = f"{event_label}_{range_name}"
            punks_jobs.append((job_label, rstart, rend, topics))
            log.info(f"  PUNKS job: {job_label} | {rstart:,} -> {rend:,} | topic={topics[0][:12]}...")

    log.info(f"Total PUNKS scan jobs: {len(punks_jobs)}")

    total_punks_events = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_punks_scan_job, job): job for job in punks_jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                found = fut.result()
                total_punks_events += found
                log.info(f"[PUNKS] {job[0]}: {found:,} events | total: {total_punks_events:,}")
            except Exception as e:
                log.error(f"[PUNKS] job {job[0]}: {e}")

    stats["punks_events_total"] = total_punks_events
    log.info(f"\n[PHASE 1C DONE] PUNKS events: {total_punks_events:,}")

    # ── PHASE 1D: Nouns Auction events ───────────────────────────
    log.info("\n[PHASE 1D] Scanning Nouns DAO Auction House...")

    auction_acc = EventAccumulator("AUCTION")

    AUCTION_SCAN_CONFIGS = [
        ("NOUNS_BID",     [NOUNS_AUCTION_BID_TOPIC]),      # bid placed — primary signal
        ("NOUNS_CREATED", [NOUNS_AUCTION_CREATED_TOPIC]),  # auction started
        ("NOUNS_SETTLED", [NOUNS_AUCTION_SETTLED_TOPIC]),   # auction ended
    ]

    def _auction_scan_job(args):
        scan_label, start_b, end_b, topics = args
        return scan_collection(
            client, checkpoint, auction_acc,
            NOUNS_AUCTION_NAME, NOUNS_AUCTION_ADDR,
            start_b, end_b,
            topics, scan_label,
            chunk_size=NOUNS_CHUNK_SIZE
        )

    auction_jobs = []
    for event_label, topics in AUCTION_SCAN_CONFIGS:
        for range_name, rstart, rend in NOUNS_SCAN_RANGES:
            job_label = f"{event_label}_{range_name}"
            auction_jobs.append((job_label, rstart, rend, topics))
            log.info(f"  AUCTION job: {job_label} | {rstart:,} -> {rend:,} | topic={topics[0][:12]}...")

    log.info(f"Total AUCTION scan jobs: {len(auction_jobs)}")

    total_auction_events = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_auction_scan_job, job): job for job in auction_jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                found = fut.result()
                total_auction_events += found
                log.info(f"[AUCTION] {job[0]}: {found:,} events | total: {total_auction_events:,}")
            except Exception as e:
                log.error(f"[AUCTION] job {job[0]}: {e}")

    stats["auction_events_total"] = total_auction_events
    log.info(f"\n[PHASE 1D DONE] AUCTION events: {total_auction_events:,}")

    # ── PHASE 1E: Lil Nouns Auction events ───────────────────────
    log.info("\n[PHASE 1E] Scanning Lil Nouns DAO Auction House...")

    lil_nouns_acc = EventAccumulator("LIL_NOUNS")

    LIL_NOUNS_SCAN_CONFIGS = [
        ("LIL_NOUNS_BID",     [NOUNS_AUCTION_BID_TOPIC]),      # same topic as Nouns — identical contract
        ("LIL_NOUNS_CREATED", [NOUNS_AUCTION_CREATED_TOPIC]),  # same AuctionCreated topic
        ("LIL_NOUNS_SETTLED", [NOUNS_AUCTION_SETTLED_TOPIC]),   # same AuctionSettled topic
    ]

    def _lil_nouns_scan_job(args):
        scan_label, start_b, end_b, topics = args
        return scan_collection(
            client, checkpoint, lil_nouns_acc,
            LIL_NOUNS_AUCTION_NAME, LIL_NOUNS_AUCTION_ADDR,
            start_b, end_b,
            topics, scan_label,
            chunk_size=LIL_NOUNS_CHUNK_SIZE
        )

    lil_nouns_jobs = []
    for event_label, topics in LIL_NOUNS_SCAN_CONFIGS:
        for range_name, rstart, rend in LIL_NOUNS_SCAN_RANGES:
            job_label = f"{event_label}_{range_name}"
            lil_nouns_jobs.append((job_label, rstart, rend, topics))
            log.info(f"  LIL_NOUNS job: {job_label} | {rstart:,} -> {rend:,} | topic={topics[0][:12]}...")

    log.info(f"Total LIL_NOUNS scan jobs: {len(lil_nouns_jobs)}")

    total_lil_nouns_events = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_lil_nouns_scan_job, job): job for job in lil_nouns_jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                found = fut.result()
                total_lil_nouns_events += found
                log.info(f"[LIL_NOUNS] {job[0]}: {found:,} events | total: {total_lil_nouns_events:,}")
            except Exception as e:
                log.error(f"[LIL_NOUNS] job {job[0]}: {e}")

    stats["lil_nouns_events_total"] = total_lil_nouns_events
    log.info(f"\n[PHASE 1E DONE] LIL_NOUNS events: {total_lil_nouns_events:,}")

    # ── PHASE 2: Build candidate block lists + merge ──────────
    log.info("\n[PHASE 2] Building candidate block lists...")

    new_buy_candidates    = buy_acc.get_candidate_blocks(MIN_BUY_TRANSFERS)
    new_mint_candidates   = mint_acc.get_candidate_blocks(MIN_MINT_EVENTS)
    new_punks_candidates  = punks_acc.get_candidate_blocks(MIN_PUNKS_EVENTS)
    # Merge both Nouns and Lil Nouns into the single AUCTION candidate pool
    new_auction_candidates_nouns     = auction_acc.get_candidate_blocks(MIN_AUCTION_EVENTS)
    new_auction_candidates_lil_nouns = lil_nouns_acc.get_candidate_blocks(MIN_AUCTION_EVENTS)
    new_auction_candidates = {**new_auction_candidates_nouns, **new_auction_candidates_lil_nouns}

    def _load_existing_candidates(path):
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    raw = json.load(f)
                    return {int(k): v for k, v in raw.items()}
            except Exception as e:
                log.warning(f"Could not load existing candidates from {path}: {e}")
        return {}

    existing_buy     = _load_existing_candidates(BUY_CANDIDATES_FILE)
    existing_mint    = _load_existing_candidates(MINT_CANDIDATES_FILE)
    existing_punks   = _load_existing_candidates(PUNKS_CANDIDATES_FILE)
    existing_auction = _load_existing_candidates(AUCTION_CANDIDATES_FILE)

    merged_buy     = {**existing_buy,     **new_buy_candidates}
    merged_mint    = {**existing_mint,    **new_mint_candidates}
    merged_punks   = {**existing_punks,   **new_punks_candidates}
    merged_auction = {**existing_auction, **new_auction_candidates}

    log.info(f"BUY     existing={len(existing_buy):,} new={len(new_buy_candidates):,} merged={len(merged_buy):,}")
    log.info(f"MINT    existing={len(existing_mint):,} new={len(new_mint_candidates):,} merged={len(merged_mint):,}")
    log.info(f"PUNKS   existing={len(existing_punks):,} new={len(new_punks_candidates):,} merged={len(merged_punks):,}")
    log.info(f"AUCTION existing={len(existing_auction):,} new={len(new_auction_candidates):,} merged={len(merged_auction):,}")

    stats["buy_candidate_blocks"]     = len(merged_buy)
    stats["mint_candidate_blocks"]    = len(merged_mint)
    stats["punks_candidate_blocks"]   = len(merged_punks)
    stats["auction_candidate_blocks"] = len(merged_auction)
    stats["buy_new_this_run"]         = len(new_buy_candidates)
    stats["mint_new_this_run"]        = len(new_mint_candidates)
    stats["punks_new_this_run"]       = len(new_punks_candidates)
    stats["auction_new_this_run"]     = len(new_auction_candidates)

    buy_coll_counts = defaultdict(int)
    for bn_data in merged_buy.values():
        for addr in bn_data.get("hot_collections", []):
            buy_coll_counts[COLLECTION_NAMES.get(addr, addr[:10])] += 1

    log.info("\nBUY candidate blocks by collection (merged):")
    for name, cnt in sorted(buy_coll_counts.items(), key=lambda x: -x[1]):
        log.info(f"  {name}: {cnt:,} blocks")

    mint_coll_counts = defaultdict(int)
    for bn_data in merged_mint.values():
        for addr in bn_data.get("hot_collections", []):
            mint_coll_counts[COLLECTION_NAMES.get(addr, addr[:10])] += 1

    log.info("\nMINT candidate blocks by collection (merged):")
    for name, cnt in sorted(mint_coll_counts.items(), key=lambda x: -x[1]):
        log.info(f"  {name}: {cnt:,} blocks")

    # ── PHASE 3: Save outputs ─────────────────────────────────
    log.info("\n[PHASE 3] Saving outputs for Script 2...")

    def _load_existing_events(path):
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return []

    def _dedup_events(existing, new_events):
        seen = {(e.get("blockNumber"), e.get("transactionHash"), e.get("logIndex")) for e in existing}
        added = [e for e in new_events if (e.get("blockNumber"), e.get("transactionHash"), e.get("logIndex")) not in seen]
        return existing + added

    existing_buy_events     = _load_existing_events(BUY_EVENTS_FILE)
    existing_mint_events    = _load_existing_events(MINT_EVENTS_FILE)
    existing_punks_events   = _load_existing_events(PUNKS_EVENTS_FILE)
    existing_auction_events = _load_existing_events(AUCTION_EVENTS_FILE)

    merged_buy_events     = _dedup_events(existing_buy_events,     buy_acc.get_events())
    merged_mint_events    = _dedup_events(existing_mint_events,    mint_acc.get_events())
    merged_punks_events   = _dedup_events(existing_punks_events,   punks_acc.get_events())
    # Combine Nouns + Lil Nouns events, then dedup against existing
    all_new_auction_events = auction_acc.get_events() + lil_nouns_acc.get_events()
    merged_auction_events = _dedup_events(existing_auction_events, all_new_auction_events)

    log.info(f"BUY     events : {len(existing_buy_events):,} + {len(buy_acc.get_events()):,} new = {len(merged_buy_events):,}")
    log.info(f"MINT    events : {len(existing_mint_events):,} + {len(mint_acc.get_events()):,} new = {len(merged_mint_events):,}")
    log.info(f"PUNKS   events : {len(existing_punks_events):,} + {len(punks_acc.get_events()):,} new = {len(merged_punks_events):,}")
    log.info(f"AUCTION events : {len(existing_auction_events):,} + {len(auction_acc.get_events()):,} new = {len(merged_auction_events):,}")

    _atomic_save(BUY_EVENTS_FILE,       merged_buy_events)
    _atomic_save(MINT_EVENTS_FILE,      merged_mint_events)
    _atomic_save(BUY_CANDIDATES_FILE,   {str(k): v for k, v in merged_buy.items()})
    _atomic_save(MINT_CANDIDATES_FILE,  {str(k): v for k, v in merged_mint.items()})
    _atomic_save(PUNKS_EVENTS_FILE,     merged_punks_events)
    _atomic_save(PUNKS_CANDIDATES_FILE, {str(k): v for k, v in merged_punks.items()})
    _atomic_save(AUCTION_EVENTS_FILE,   merged_auction_events)
    _atomic_save(AUCTION_CANDIDATES_FILE, {str(k): v for k, v in merged_auction.items()})

    elapsed = time.time() - t0
    h, m, s = int(elapsed//3600), int((elapsed%3600)//60), int(elapsed%60)
    stats["completed_at"] = datetime.now().isoformat()
    stats["runtime"] = f"{h}h {m}m {s}s"
    _atomic_save(STATS_FILE, stats)

    log.info("\n" + "=" * 60)
    log.info("SCRIPT 1 v3 COMPLETE")
    log.info(f"  BUY     events total      : {len(merged_buy_events):,}")
    log.info(f"  MINT    events total      : {len(merged_mint_events):,}")
    log.info(f"  PUNKS   events total      : {len(merged_punks_events):,}")
    log.info(f"  AUCTION events total      : {len(merged_auction_events):,}  (Nouns + Lil Nouns combined)")
    log.info(f"  LIL_NOUNS events this run : {total_lil_nouns_events:,}")
    log.info(f"  BUY     candidate blocks  : {len(merged_buy):,}")
    log.info(f"  MINT    candidate blocks  : {len(merged_mint):,}")
    log.info(f"  PUNKS   candidate blocks  : {len(merged_punks):,}")
    log.info(f"  AUCTION candidate blocks  : {len(merged_auction):,}")
    log.info(f"  Runtime (this run)          : {h}h {m}m {s}s")
    log.info(f"  Outputs: {OUTPUT_DIR}")
    log.info(f"  -> {BUY_CANDIDATES_FILE}")
    log.info(f"  -> {MINT_CANDIDATES_FILE}")
    log.info(f"  -> {PUNKS_CANDIDATES_FILE}")
    log.info(f"  -> {AUCTION_CANDIDATES_FILE}")
    log.info("  Next step: run s2_block_fetcher.py")
    log.info("=" * 60)

# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Script 1 — Collect NFT Transfer events from target collections")
    p.add_argument("--rpc",    type=str, help="RPC URL override")
    p.add_argument("--outdir", type=str, help="Output directory override")
    p.add_argument("--collections", nargs="+", help="Subset of collections to scan (e.g. --collections BAYC MAYC)")
    args = p.parse_args()

    if args.rpc:
        RPC_URL = args.rpc

    if args.outdir:
        OUTPUT_DIR      = args.outdir
        CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, "checkpoint.json")
        LOG_FILE        = os.path.join(OUTPUT_DIR, "s1_collector.log")
        STATS_FILE      = os.path.join(OUTPUT_DIR, "s1_stats.json")
        BUY_EVENTS_FILE      = os.path.join(OUTPUT_DIR, "raw_events_buy.json")
        MINT_EVENTS_FILE     = os.path.join(OUTPUT_DIR, "raw_events_mint.json")
        BUY_CANDIDATES_FILE     = os.path.join(OUTPUT_DIR, "candidate_blocks_buy.json")
        MINT_CANDIDATES_FILE    = os.path.join(OUTPUT_DIR, "candidate_blocks_mint.json")
        PUNKS_EVENTS_FILE       = os.path.join(OUTPUT_DIR, "raw_events_punks.json")
        PUNKS_CANDIDATES_FILE   = os.path.join(OUTPUT_DIR, "candidate_blocks_punks.json")
        AUCTION_EVENTS_FILE     = os.path.join(OUTPUT_DIR, "raw_events_auction.json")
        AUCTION_CANDIDATES_FILE = os.path.join(OUTPUT_DIR, "candidate_blocks_auction.json")
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.collections:
        all_known = set(NFT_COLLECTIONS_BUY.keys()) | set(NFT_COLLECTIONS_MINT.keys())
        requested = set(args.collections)
        invalid = requested - all_known
        if invalid:
            log.error(f"Unknown collections: {invalid}. Available: {all_known}")
            sys.exit(1)
        for k in list(NFT_COLLECTIONS_BUY.keys()):
            if k not in requested:
                del NFT_COLLECTIONS_BUY[k]
        for k in list(NFT_COLLECTIONS_MINT.keys()):
            if k not in requested:
                del NFT_COLLECTIONS_MINT[k]
        COLLECTION_NAMES.clear()
        COLLECTION_NAMES.update({v.lower(): k for k, v in NFT_COLLECTIONS_BUY.items()})
        COLLECTION_NAMES.update({v.lower(): k for k, v in NFT_COLLECTIONS_MINT.items()})
        log.info(f"Subset BUY : {list(NFT_COLLECTIONS_BUY.keys())}")
        log.info(f"Subset MINT: {list(NFT_COLLECTIONS_MINT.keys())}")

    run()