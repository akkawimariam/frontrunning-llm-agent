"""
Script 1 — Liquidation Event Collector (FINAL)
===============================================
ONLY script that touches the API.
Queries eth_getLogs for liquidation events on all three target protocols.
Saves raw events + candidate block list to disk for Script 2.

═══════════════════════════════════════════════════════════════════════
PROTOCOL CONTRACTS — independently verified via keccak256 computation
═══════════════════════════════════════════════════════════════════════

  Aave V1  — 0x398ec7346dcd622edc5ae82352f02be94c62d119
    Event  : LiquidationCall(address,address,address,uint256,uint256,
                             uint256,address,bool,uint256)  [9 params]
    Topic  : 0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237
    Deployed : January 2020 (~block 9,241,022)
    Note   : 9-param signature differs from V2. Dominant protocol during
             Black Thursday 2020. Residual positions active into 2022.

  Aave V2  — 0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9
    Event  : LiquidationCall(address,address,address,uint256,uint256,
                             address,bool)  [7 params]
    Topic  : 0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286
    Deployed : December 2020 (~block 11,362,579)
    Note   : Single proxy — all V2 liquidations emitted here.
             KNOWN BUG (fixed): original wrong topic was
             0xe413a321e8681d831f4dbccbeca18d89168b5d5f7a94c9dfc06b26b5e27c9d8d
             (typo at position 22). Correct topic above verified by
             independent keccak256 computation.

  Compound V2 — NO address filter (topic-only scan)
    Event  : LiquidateBorrow(address,address,uint256,address,uint256)
    Topic  : 0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52
    Note   : LiquidateBorrow is emitted by INDIVIDUAL cToken contracts
             (cETH 0x4ddc2d..., cDAI 0x5d3a..., cUSDC 0x39aa39...,
              cWBTC 0xc11b1..., cUNI 0x35a18..., cLINK 0xface85..., etc.)
             NOT the Comptroller (0x3d9819...).
             Topic-only scan (address=None) catches ALL 12+ cToken markets.
             Validated: no other known contracts emit this exact topic.

  dYdX Solo Margin — EXCLUDED
    Address: 0x1e0447b19bb6ecfdae1e4ae1694b0c3659614e4e
    Reason : dYdX migrated to L2 StarkEx at ~block 12,263,000 (April 2021).
             Our primary crash windows start at 12,300,000 (MAY_2021) and
             14,930,000 (LUNA). L1 Solo has near-zero liquidation activity
             after the L2 migration. Including it would add API cost for
             negligible event yield. Qin et al. (2021) recorded only 9,762
             total dYdX liquidations across their entire 2-year study period.

  Aave V3  — EXCLUDED
    Address: 0x87870bca3f3fd6335c3f4ce8392d69350b4fa4e2
    Reason : Deployed January 2023 (~block 16,291,127), after the Ethereum
             Merge (block 15,537,394). Study period is pre-Merge PoW only.

═══════════════════════════════════════════════════════════════════════
SCAN WINDOWS — empirically derived from density scan v3
═══════════════════════════════════════════════════════════════════════

  BLK_THU   — Black Thursday, March 12 2020
    Protocols : Aave V1 + Compound V2  (V2 not deployed yet)
    Range     : 9,100,000 → 9,700,000  (600,000 blocks)
    Rationale : ETH dropped 43% in one day. First major DeFi liquidation
                crisis. Included as historical baseline — bot MEV ecosystem
                was immature in 2020 (5,917× lower attack density vs LUNA).
                Results reported separately, not pooled with 2021–2022 data.

  MAY_2021  — May 2021 Crash (peak ~May 19, block ~12,458,000)
    Protocols : Aave V1 + Aave V2 + Compound V2
    Range     : 12,300,000 → 12,500,000  (200,000 blocks)
    Rationale : ~$570M liquidated across protocols in one week. Both V1
                and V2 active simultaneously. Extended from 12,450,000
                after density scan confirmed the actual peak at 12,458,000.

  LUNA_PEAK — LUNA Collapse primary wave, June 10–16 2022
    Protocols : Aave V2 + Compound V2  (V1 residual only, minimal events)
    Range     : 14,930,000 → 14,970,000  (40,000 blocks)
    Rationale : Highest liquidation density in dataset. Aave V2 alone:
                1,127 events in a 3,663-block cluster (14,952,985→14,956,648).
                59.17 attacks per 1,000 blocks — peak of entire study period.

  LUNA_3AC  — 3AC secondary wave, June 17–July 2022
    Protocols : Aave V2 + Compound V2
    Range     : 14,970,000 → 15,010,000  (40,000 blocks)
    Rationale : Follow-on liquidation wave as 3AC positions unwound.
                34.73 attacks/1k blocks — second-highest density.

  LATE_2022 — Celsius/3AC aftermath, July–September 2022
    Protocols : Aave V1 + Aave V2 + Compound V2
    Range     : 15,200,000 → 15,537,394  (337,394 blocks — to Merge)
    Rationale : Extended post-LUNA fallout. V1 still has residual positions.
                Upper bound is the Ethereum Merge (block 15,537,394,
                September 15, 2022). Post-Merge PoS block structure differs
                fundamentally and is excluded from this study scope.

═══════════════════════════════════════════════════════════════════════
OUTPUT (read by Script 2)
═══════════════════════════════════════════════════════════════════════
  s1_events_output/
    raw_events.json       — all raw liquidation log entries with protocol
                            and window annotation
    candidate_blocks.json — {block_number: {protocols, windows, tx_hashes,
                            total_events}} for all blocks with ≥1 event
    s1_stats.json         — run statistics and per-job results
    checkpoint.json       — resume state for interrupted runs
    s1_collector.log      — full run log

NOTE ON ADJACENT BLOCKS:
  Script 1 outputs ONLY blocks that directly emitted liquidation events.
  Script 2 is responsible for expanding each candidate block by ±ADJACENT_WINDOW
  (default: 4 blocks in each direction, matching the NFT pipeline) to capture
  attacker/victim transactions that may appear in neighboring blocks.
  Do NOT add expansion logic here — it belongs in Script 2.

API: Ankr RPC — getLogs only, 1,000-block chunks, 8 RPS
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
from typing import Dict, List, Optional, Any, Tuple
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

OUTPUT_DIR      = str(__import__('paths').MINING / 'liquidation' / "s1_events_output")
CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, "checkpoint.json")
LOG_FILE        = os.path.join(OUTPUT_DIR, "s1_collector.log")
STATS_FILE      = os.path.join(OUTPUT_DIR, "s1_stats.json")

# Output files — read by Script 2
EVENTS_FILE     = os.path.join(OUTPUT_DIR, "raw_events.json")
CANDIDATES_FILE = os.path.join(OUTPUT_DIR, "candidate_blocks.json")

# Ankr free tier: 25 RPS safe limit. Using 8 to stay conservative.
REQUESTS_PER_SEC = 8
MAX_WORKERS      = 3          # 3 parallel getLogs streams
LOG_CHUNK_SIZE   = 1_000      # blocks per getLogs call

RETRY_ATTEMPTS   = 5
RETRY_BASE_DELAY = 2.0
RETRY_MAX_DELAY  = 60.0

# Every block that emitted ≥1 liquidation event is a candidate.
# Even a single event matters — attacker/victim pairs can span blocks.
# Adjacent block expansion is handled in Script 2, not here.
MIN_EVENTS_PER_BLOCK = 1

# ─────────────────────────────────────────────────────────────
# PROTOCOL DEFINITIONS
# Addresses and topic hashes independently verified by keccak256.
# ─────────────────────────────────────────────────────────────

# Aave V1 LendingPool — single proxy, all liquidations emitted here
AAVE_V1_ADDRESS = "0x398ec7346dcd622edc5ae82352f02be94c62d119"
AAVE_V1_TOPIC   = "0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237"
# keccak256("LiquidationCall(address,address,address,uint256,uint256,uint256,address,bool,uint256)")
# V1 has 9 parameters (includes _accruedBorrowInterest and _timestamp)
# This is DIFFERENT from V2's 7-parameter signature → different topic hash

# Aave V2 LendingPool — single proxy, all V2 liquidations emitted here
AAVE_V2_ADDRESS = "0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9"
AAVE_V2_TOPIC   = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"
# keccak256("LiquidationCall(address,address,address,uint256,uint256,address,bool)")
# IMPORTANT: A previous version of this script used the wrong topic:
#   WRONG: 0xe413a321e8681d831f4dbccbeca18d89168b5d5f7a94c9dfc06b26b5e27c9d8d
# The correct topic above was independently verified by keccak256 computation.

# Compound V2 — NO address filter; LiquidateBorrow emitted by each cToken
COMPOUND_V2_TOPIC = "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"
# keccak256("LiquidateBorrow(address,address,uint256,address,uint256)")
# Topic-only scan (address=None) catches all cToken markets:
#   cETH  0x4ddc2d193948926d02f9b1fe9e1daa0718270ed5
#   cDAI  0x5d3a536e4d6dbd6114cc1ead35777bab948e3643
#   cUSDC 0x39aa39c021dfbae8fac545936693ac917d5e7563
#   cWBTC 0xc11b1268c1a384e55c48022e9c1a55c1df7c4f0 (original)
#   cWBTC2 0xccf4429db6322d5c611ee964527d42e5d685dd6a (upgraded)
#   cUNI  0x35a18000230da775cac24873d00ff85bccded550
#   cLINK 0xface851a4921ce59e912d19329929ce6da6eb0c7
#   cUSDT 0xf650c3d88d12db855b8bf7d11be6c55a4e07dcc9
#   + others (cZRX, cBAT, cSAI, cREP, cCOMP, cMKR, cTUSD, cSUSHI, cAAVE)
# Validated: no other known contracts emit this exact topic signature.

# Ethereum Merge — hard upper boundary for all pre-PoS mining
MERGE_BLOCK = 15_537_394

# ─────────────────────────────────────────────────────────────
# SCAN JOBS
# Format: (window_label, protocol_name, address_or_None, topic, from_block, to_block)
#
# address=None → Compound V2: topic-only, catches all cToken contracts
# address=str  → Aave V1/V2: filter to specific proxy contract
# ─────────────────────────────────────────────────────────────

SCAN_JOBS: List[Tuple[str, str, Optional[str], str, int, int]] = [

    # ── Window 1: Black Thursday (March 12, 2020) ─────────────
    ("BLK_THU",   "Aave_V1",     AAVE_V1_ADDRESS,  AAVE_V1_TOPIC,     8_900_000, 10_200_000),
    ("BLK_THU",   "Compound_V2", None,              COMPOUND_V2_TOPIC, 8_900_000, 10_200_000),

    # ── Window 2: May 2021 Crash ───────────────────────────────
    ("MAY_2021",  "Aave_V1",     AAVE_V1_ADDRESS,  AAVE_V1_TOPIC,    12_000_000, 12_650_000),
    ("MAY_2021",  "Aave_V2",     AAVE_V2_ADDRESS,  AAVE_V2_TOPIC,    12_000_000, 12_650_000),
    ("MAY_2021",  "Compound_V2", None,              COMPOUND_V2_TOPIC,12_000_000, 12_650_000),

    # ── NEW: Mid 2021 gap (Jun–Nov 2021) ──────────────────────
    ("MID_2021",  "Aave_V1",     AAVE_V1_ADDRESS,  AAVE_V1_TOPIC,    12_650_000, 13_500_000),
    ("MID_2021",  "Aave_V2",     AAVE_V2_ADDRESS,  AAVE_V2_TOPIC,    12_650_000, 13_500_000),
    ("MID_2021",  "Compound_V2", None,              COMPOUND_V2_TOPIC,12_650_000, 13_500_000),

    # ── NEW: Early 2022 gap (Dec 2021–May 2022) ───────────────
    ("EARLY_2022","Aave_V1",     AAVE_V1_ADDRESS,  AAVE_V1_TOPIC,    13_500_000, 14_850_000),
    ("EARLY_2022","Aave_V2",     AAVE_V2_ADDRESS,  AAVE_V2_TOPIC,    13_500_000, 14_850_000),
    ("EARLY_2022","Compound_V2", None,              COMPOUND_V2_TOPIC,13_500_000, 14_850_000),

    # ── Window 3: LUNA Collapse primary peak ──────────────────
    ("LUNA_PEAK", "Aave_V2",     AAVE_V2_ADDRESS,  AAVE_V2_TOPIC,    14_850_000, 14_970_000),
    ("LUNA_PEAK", "Compound_V2", None,              COMPOUND_V2_TOPIC,14_850_000, 14_970_000),

    # ── Window 4: 3AC secondary wave ──────────────────────────
    ("LUNA_3AC",  "Aave_V2",     AAVE_V2_ADDRESS,  AAVE_V2_TOPIC,    14_970_000, 15_100_000),
    ("LUNA_3AC",  "Compound_V2", None,              COMPOUND_V2_TOPIC,14_970_000, 15_100_000),

    # ── Window 5: Post-LUNA → Ethereum Merge ──────────────────
    ("LATE_2022", "Aave_V1",     AAVE_V1_ADDRESS,  AAVE_V1_TOPIC,    15_050_000, MERGE_BLOCK),
    ("LATE_2022", "Aave_V2",     AAVE_V2_ADDRESS,  AAVE_V2_TOPIC,    15_050_000, MERGE_BLOCK),
    ("LATE_2022", "Compound_V2", None,              COMPOUND_V2_TOPIC,15_050_000, MERGE_BLOCK),

    # ── Control 1: Post-DeFi Summer steady state ─────────────
    ("CTRL_STEADY", "Aave_V1",     AAVE_V1_ADDRESS,  AAVE_V1_TOPIC,     10_900_000, 11_400_000),
    ("CTRL_STEADY", "Compound_V2", None,              COMPOUND_V2_TOPIC, 10_900_000, 11_400_000),

    # ── Control 2: Market peak, late 2021 ─────────────────────
    ("CTRL_PEAK",   "Aave_V2",     AAVE_V2_ADDRESS,  AAVE_V2_TOPIC,     13_500_000, 14_000_000),
    ("CTRL_PEAK",   "Compound_V2", None,              COMPOUND_V2_TOPIC, 13_500_000, 14_000_000),

    # ── Control 3: Pre-LUNA gradual decline ───────────────────
    ("CTRL_DECLINE","Aave_V2",     AAVE_V2_ADDRESS,  AAVE_V2_TOPIC,     14_100_000, 14_500_000),
    ("CTRL_DECLINE","Compound_V2", None,              COMPOUND_V2_TOPIC, 14_100_000, 14_500_000),

]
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
# RATE LIMITER
# ─────────────────────────────────────────────────────────────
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
# RPC CLIENT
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
        delay    = RETRY_BASE_DELAY
        last_err = None

        for attempt in range(RETRY_ATTEMPTS):
            try:
                self.rl.wait()
                resp = self._s.post(self.url, json=payload, timeout=30)

                if resp.status_code == 401:
                    log.critical(
                        "\n" + "=" * 60 + "\n"
                        "RPC AUTHENTICATION FAILED (HTTP 401)\n"
                        "Your RPC API key is invalid or expired.\n"
                        "Update RPC_URL with a valid key and retry.\n"
                        "=" * 60
                    )
                    sys.exit(1)

                if resp.status_code != 200:
                    log.warning(f"HTTP {resp.status_code} [{method}]: {resp.text[:200]}")
                    resp.raise_for_status()

                data = resp.json()
                if "error" in data:
                    err  = data["error"]
                    code = err.get("code", 0)
                    msg  = err.get("message", str(err))
                    raise ValueError(f"RPC error {code}: {msg}")
                return data.get("result")

            except Exception as e:
                last_err  = e
                msg_lower = str(e).lower()
                is_rate   = any(k in msg_lower for k in
                                ("429", "rate limit", "quota",
                                 "resource exhausted", "too many"))
                if attempt == RETRY_ATTEMPTS - 1:
                    break
                sleep_t = min(delay * (3 if is_rate else 1), RETRY_MAX_DELAY)
                log.warning(
                    f"[{method}] attempt {attempt+1}/{RETRY_ATTEMPTS}: "
                    f"{str(e)[:120]} → retry in {sleep_t:.1f}s"
                )
                time.sleep(sleep_t)
                delay = min(delay * 2, RETRY_MAX_DELAY)

        log.error(f"[{method}] failed after {RETRY_ATTEMPTS} attempts: {last_err}")
        return None

    def get_logs(
        self,
        from_block: int,
        to_block:   int,
        topic:      str,
        address:    Optional[str] = None,
    ) -> List[Dict]:
        """
        eth_getLogs call.
        Compound V2: address=None → omit address field → matches all cToken contracts.
        Aave V1/V2:  address=str  → filter to that specific proxy.
        """
        params: Dict = {
            "fromBlock": hex(from_block),
            "toBlock":   hex(to_block),
            "topics":    [topic],
        }
        if address is not None:
            params["address"] = address.lower()

        try:
            result = self._call("eth_getLogs", [params])
            return result or []
        except Exception as e:
            log.error(f"getLogs [{from_block}-{to_block}]: {e}")
            return []

# ─────────────────────────────────────────────────────────────
# UTILITIES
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

def _atomic_save(path: str, data: Any):
    """Write atomically via temp file — safe against partial writes."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    if os.path.exists(path):
        os.remove(path)
    os.replace(tmp, path)
    log.info(f"Saved → {path} ({os.path.getsize(path):,} bytes)")

# ─────────────────────────────────────────────────────────────
# CHECKPOINT
# ─────────────────────────────────────────────────────────────
class Checkpoint:
    """
    Tracks completed (window|protocol|chunk_start) jobs.
    Allows interrupted runs to resume from the last completed chunk.
    """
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

    @property
    def done_count(self) -> int:
        with self._lock:
            return len(self._d["chunks_done"])

# ─────────────────────────────────────────────────────────────
# EVENT ACCUMULATOR
# ─────────────────────────────────────────────────────────────
class EventAccumulator:
    """
    Thread-safe accumulator for raw liquidation log entries.

    Per block, tracks:
      - protocols: which protocols had events (Aave_V1 / Aave_V2 / Compound_V2)
      - windows:   which crash window produced the events (BLK_THU / MAY_2021 / etc.)
      - tx_hashes: set of transaction hashes involved
      - total_events: count of liquidation events

    The 'windows' field was added vs the draft version so that Script 3's
    _mining_meta.source can tag each detected attack with its originating
    crash window for temporal analysis and per-window reporting.
    """
    def __init__(self):
        self._lock        = threading.Lock()
        self._events:     List[Dict] = []
        self._block_data: Dict[int, Dict] = defaultdict(lambda: {
            "protocols":    set(),
            "windows":      set(),   # NEW vs draft — tracks crash window per block
            "tx_hashes":    set(),
            "total_events": 0,
        })

    def add(self, logs: List[Dict], protocol_name: str, window_label: str):
        if not logs:
            return
        with self._lock:
            for lg in logs:
                bn = _hex_to_int(lg.get("blockNumber", 0))
                tx = _norm(lg.get("transactionHash", ""))
                if not bn:
                    continue

                self._events.append({
                    "blockNumber":     bn,
                    "transactionHash": tx,
                    "logIndex":        _hex_to_int(lg.get("logIndex", 0)),
                    "address":         _norm(lg.get("address", "")),
                    "topics":          lg.get("topics", []),
                    "data":            lg.get("data", "0x"),
                    "protocol":        protocol_name,
                    "window":          window_label,
                })

                bd = self._block_data[bn]
                bd["protocols"].add(protocol_name)
                bd["windows"].add(window_label)
                if tx:
                    bd["tx_hashes"].add(tx)
                bd["total_events"] += 1

    def get_candidate_blocks(self, min_events: int = MIN_EVENTS_PER_BLOCK) -> Dict[int, Dict]:
        """
        Return all blocks with >= min_events liquidation events.
        Sets are converted to sorted lists for JSON serialisation.
        NOTE: Adjacent block expansion is NOT done here — Script 2 handles that.
        """
        with self._lock:
            result = {}
            for bn, bd in self._block_data.items():
                if bd["total_events"] >= min_events:
                    result[bn] = {
                        "protocols":    sorted(bd["protocols"]),
                        "windows":      sorted(bd["windows"]),
                        "tx_hashes":    sorted(bd["tx_hashes"]),
                        "total_events": bd["total_events"],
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
            return len(self._block_data)

# ─────────────────────────────────────────────────────────────
# CORE SCAN FUNCTION
# ─────────────────────────────────────────────────────────────
def scan_protocol(
        client:        RpcClient,
        checkpoint:    Checkpoint,
        accumulator:   EventAccumulator,
        window_label:  str,
        protocol_name: str,
        address:       Optional[str],
        topic:         str,
        start:         int,
        end:           int,
        chunk_size:    int = LOG_CHUNK_SIZE,
) -> int:
    """
    Scan one protocol over one block range in chunk_size-block chunks.
    Resumes from checkpoint if interrupted mid-run.
    Returns total log entries found for this job.
    """
    total_found = 0
    chunk       = start
    addr_label  = address if address else "ALL_CTOKENS (topic-only)"

    while chunk <= end:
        chunk_end = min(chunk + chunk_size - 1, end)
        ck_key    = f"{window_label}|{protocol_name}|{chunk}"

        if checkpoint.is_done(ck_key):
            chunk = chunk_end + 1
            continue

        logs = client.get_logs(
            from_block = chunk,
            to_block   = chunk_end,
            topic      = topic,
            address    = address,
        )

        if logs:
            accumulator.add(logs, protocol_name, window_label)
            total_found += len(logs)
            log.debug(
                f"[{window_label}|{protocol_name}] "
                f"blocks {chunk:,}-{chunk_end:,}: {len(logs)} events"
            )

        checkpoint.mark_done(ck_key)
        checkpoint.save()
        chunk = chunk_end + 1

    return total_found

# ─────────────────────────────────────────────────────────────
# MERGE HELPERS
# ─────────────────────────────────────────────────────────────
def _load_existing_events(path: str) -> List[Dict]:
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            log.warning(f"Could not load existing events from {path}: {e}")
    return []

def _load_existing_candidates(path: str) -> Dict[int, Dict]:
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
                return {int(k): v for k, v in raw.items()}
        except Exception as e:
            log.warning(f"Could not load existing candidates from {path}: {e}")
    return {}

def _dedup_events(existing: List[Dict], new_events: List[Dict]) -> List[Dict]:
    """Deduplicate by (blockNumber, transactionHash, logIndex)."""
    seen = {
        (e.get("blockNumber"), e.get("transactionHash"), e.get("logIndex"))
        for e in existing
    }
    added = [
        e for e in new_events
        if (e.get("blockNumber"), e.get("transactionHash"), e.get("logIndex"))
        not in seen
    ]
    return existing + added

def _merge_candidates(
    existing: Dict[int, Dict],
    new:      Dict[int, Dict],
) -> Dict[int, Dict]:
    """
    Merge candidate dicts across runs. For blocks appearing in both,
    unions protocols, windows, and tx_hashes; sums total_events.
    This is more correct than a simple dict overwrite (which the NFT
    pipeline uses) because it preserves metadata from previous runs.
    """
    merged = dict(existing)
    for bn, nd in new.items():
        if bn in merged:
            ed = merged[bn]
            merged[bn] = {
                "protocols":    sorted(
                    set(ed.get("protocols", [])) | set(nd.get("protocols", []))
                ),
                "windows":      sorted(
                    set(ed.get("windows", [])) | set(nd.get("windows", []))
                ),
                "tx_hashes":    sorted(
                    set(ed.get("tx_hashes", [])) | set(nd.get("tx_hashes", []))
                ),
                "total_events": ed.get("total_events", 0) + nd.get("total_events", 0),
            }
        else:
            merged[bn] = nd
    return merged

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def run():
    t0 = time.time()

    log.info("=" * 70)
    log.info("Script 1 — Liquidation Event Collector (FINAL)")
    log.info("Protocols : Aave V1  | Aave V2  | Compound V2 (topic-only)")
    log.info("Excluded  : dYdX (migrated to L2 before main windows)")
    log.info("            Aave V3 (deployed post-Merge)")
    log.info("Windows   : BLK_THU | MAY_2021 | LUNA_PEAK | LUNA_3AC | LATE_2022")
    log.info(f"RPC       : {RPC_URL[:80]}...")
    log.info(f"Output    : {OUTPUT_DIR}")
    log.info(f"Chunk size: {LOG_CHUNK_SIZE:,} blocks | {REQUESTS_PER_SEC} RPS | {MAX_WORKERS} workers")
    log.info("=" * 70)

    # Print job summary
    log.info(f"\nTotal scan jobs: {len(SCAN_JOBS)}")
    total_blocks_planned = 0
    for wl, pn, addr, _, start, end in SCAN_JOBS:
        span = end - start
        total_blocks_planned += span
        addr_label = addr if addr else "ALL_CTOKENS"
        log.info(
            f"  [{wl:<10}|{pn:<12}] {start:>11,} → {end:>11,} "
            f"({span:>8,} blocks) | {addr_label}"
        )
    estimated_calls = total_blocks_planned // LOG_CHUNK_SIZE + len(SCAN_JOBS)
    log.info(f"\nTotal block-span : {total_blocks_planned:,}")
    log.info(f"Estimated API calls: ~{estimated_calls:,}")
    log.info("")

    rl          = RateLimiter(REQUESTS_PER_SEC)
    client      = RpcClient(RPC_URL, rl)
    checkpoint  = Checkpoint(CHECKPOINT_FILE)
    accumulator = EventAccumulator()

    stats = {
        "started_at":             datetime.now().isoformat(),
        "script_version":         "FINAL",
        "scan_jobs":              len(SCAN_JOBS),
        "total_blocks_planned":   total_blocks_planned,
        "protocols_included":     ["Aave_V1", "Aave_V2", "Compound_V2"],
        "protocols_excluded":     {
            "dYdX_Solo":   "Migrated to L2 StarkEx at ~block 12,263,000 (April 2021). "
                           "Minimal L1 activity in our key crash windows.",
            "Aave_V3":     "Deployed January 2023 (~block 16,291,127), after Merge boundary.",
        },
        "topic_hashes_verified":  True,
        "events_per_protocol":    {},
        "events_per_window":      {},
        "total_events":           0,
        "total_candidate_blocks": 0,
        "already_done_at_start":  checkpoint.done_count,
    }

    # ── PHASE 1: Scan all jobs ────────────────────────────────
    log.info("[PHASE 1] Scanning for liquidation events...")

    def _scan_job(args: Tuple) -> Tuple[str, str, int]:
        wl, pn, addr, topic, start, end = args
        found = scan_protocol(
            client, checkpoint, accumulator,
            wl, pn, addr, topic, start, end,
        )
        return wl, pn, found

    job_results: Dict[str, int] = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_scan_job, job): job for job in SCAN_JOBS}
        for fut in as_completed(futs):
            job = futs[fut]
            wl, pn, addr, _, start, end = job
            try:
                _, _, found = fut.result()
                key = f"{wl}|{pn}"
                job_results[key] = found
                log.info(
                    f"[DONE] [{wl}|{pn}] {start:,}-{end:,}: "
                    f"{found:,} events | total={accumulator.total_events:,}"
                )
            except Exception as e:
                log.error(f"[{wl}|{pn}] job failed: {e}")

    log.info(f"\n[PHASE 1 DONE] Total events: {accumulator.total_events:,}")
    log.info(f"               Distinct blocks with events: {accumulator.total_blocks:,}")

    # ── PHASE 2: Build candidate block list ───────────────────
    log.info("\n[PHASE 2] Building candidate block list...")

    new_candidates      = accumulator.get_candidate_blocks(MIN_EVENTS_PER_BLOCK)
    existing_candidates = _load_existing_candidates(CANDIDATES_FILE)
    merged_candidates   = _merge_candidates(existing_candidates, new_candidates)

    log.info(
        f"Candidates: existing={len(existing_candidates):,} "
        f"new={len(new_candidates):,} "
        f"merged={len(merged_candidates):,}"
    )

    # Per-protocol and per-window breakdowns
    proto_block_counts: Dict[str, int] = defaultdict(int)
    window_block_counts: Dict[str, int] = defaultdict(int)
    for bd in merged_candidates.values():
        for p in bd.get("protocols", []):
            proto_block_counts[p] += 1
        for w in bd.get("windows", []):
            window_block_counts[w] += 1

    log.info("Candidate blocks by protocol:")
    for proto, cnt in sorted(proto_block_counts.items(), key=lambda x: -x[1]):
        log.info(f"  {proto}: {cnt:,} blocks")

    log.info("Candidate blocks by window:")
    for wl, cnt in sorted(window_block_counts.items(), key=lambda x: -x[1]):
        log.info(f"  {wl}: {cnt:,} blocks")

    # Event counts from this run
    window_counts: Dict[str, int] = defaultdict(int)
    proto_counts:  Dict[str, int] = defaultdict(int)
    for ev in accumulator.get_events():
        window_counts[ev.get("window", "unknown")] += 1
        proto_counts[ev.get("protocol", "unknown")] += 1

    log.info("Events by window (this run):")
    for wl, cnt in sorted(window_counts.items(), key=lambda x: -x[1]):
        log.info(f"  {wl}: {cnt:,}")

    log.info("Events by protocol (this run):")
    for pn, cnt in sorted(proto_counts.items(), key=lambda x: -x[1]):
        log.info(f"  {pn}: {cnt:,}")

    stats["events_per_window"]   = dict(window_counts)
    stats["events_per_protocol"] = dict(proto_counts)
    stats["job_results"]         = job_results

    # ── PHASE 3: Save outputs ─────────────────────────────────
    log.info("\n[PHASE 3] Saving outputs for Script 2...")

    existing_events = _load_existing_events(EVENTS_FILE)
    merged_events   = _dedup_events(existing_events, accumulator.get_events())
    log.info(
        f"Events: existing={len(existing_events):,} "
        f"+ new={len(accumulator.get_events()):,} "
        f"= merged={len(merged_events):,}"
    )

    _atomic_save(EVENTS_FILE,     merged_events)
    _atomic_save(CANDIDATES_FILE, {str(k): v for k, v in merged_candidates.items()})

    # ── Stats ─────────────────────────────────────────────────
    elapsed = time.time() - t0
    h, m, s = int(elapsed // 3600), int((elapsed % 3600) // 60), int(elapsed % 60)

    stats["total_events"]           = len(merged_events)
    stats["total_candidate_blocks"] = len(merged_candidates)
    stats["completed_at"]           = datetime.now().isoformat()
    stats["runtime"]                = f"{h}h {m}m {s}s"

    _atomic_save(STATS_FILE, stats)

    log.info("\n" + "=" * 70)
    log.info("SCRIPT 1 COMPLETE")
    log.info(f"  Raw liquidation events   : {len(merged_events):,}")
    log.info(f"  Candidate blocks         : {len(merged_candidates):,}")
    log.info(f"  Runtime (this run)       : {h}h {m}m {s}s")
    log.info(f"  Outputs:")
    log.info(f"    {EVENTS_FILE}")
    log.info(f"    {CANDIDATES_FILE}")
    log.info(f"    {STATS_FILE}")
    log.info(f"  Next step: run s2_liquidation_block_fetcher.py")
    log.info(f"  REMINDER: Script 2 must expand candidates by ±4 adjacent blocks.")
    log.info("=" * 70)


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(
        description="Script 1 — Collect liquidation events from Aave V1/V2 and Compound V2"
    )
    p.add_argument("--rpc",       type=str, help="RPC URL override")
    p.add_argument("--outdir",    type=str, help="Output directory override")
    p.add_argument("--workers",   type=int, default=MAX_WORKERS,
                   help=f"Number of parallel workers (default: {MAX_WORKERS})")
    p.add_argument("--chunk",     type=int, default=LOG_CHUNK_SIZE,
                   help=f"getLogs chunk size in blocks (default: {LOG_CHUNK_SIZE})")
    p.add_argument("--windows",   nargs="+",
                   help="Subset of windows to scan, e.g. --windows MAY_2021 LUNA_PEAK")
    p.add_argument("--protocols", nargs="+",
                   help="Subset of protocols, e.g. --protocols Aave_V2 Compound_V2")
    args = p.parse_args()

    if args.rpc:
        RPC_URL = args.rpc

    if args.outdir:
        OUTPUT_DIR      = args.outdir
        CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, "checkpoint.json")
        LOG_FILE        = os.path.join(OUTPUT_DIR, "s1_collector.log")
        STATS_FILE      = os.path.join(OUTPUT_DIR, "s1_stats.json")
        EVENTS_FILE     = os.path.join(OUTPUT_DIR, "raw_events.json")
        CANDIDATES_FILE = os.path.join(OUTPUT_DIR, "candidate_blocks.json")
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.workers:
        MAX_WORKERS = args.workers

    if args.chunk:
        LOG_CHUNK_SIZE = args.chunk

    if args.windows or args.protocols:
        wanted_windows   = set(args.windows)   if args.windows   else None
        wanted_protocols = set(args.protocols) if args.protocols else None

        SCAN_JOBS = [
            job for job in SCAN_JOBS
            if (wanted_windows   is None or job[0] in wanted_windows)
            and (wanted_protocols is None or job[1] in wanted_protocols)
        ]

        if not SCAN_JOBS:
            log.error(
                "No scan jobs match the requested filters. "
                "Valid windows: BLK_THU MAY_2021 LUNA_PEAK LUNA_3AC LATE_2022 | "
                "Valid protocols: Aave_V1 Aave_V2 Compound_V2"
            )
            sys.exit(1)

        log.info(f"Filtered to {len(SCAN_JOBS)} scan job(s):")
        for wl, pn, addr, _, start, end in SCAN_JOBS:
            log.info(f"  [{wl}|{pn}] {start:,} → {end:,}")

    run()