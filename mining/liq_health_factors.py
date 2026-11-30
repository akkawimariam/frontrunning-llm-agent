"""
phase2_5_health_factor.py
═══════════════════════════════════════════════════════════════════════════════

Phase 2.5 — Historical Health Factor Checker

For every liquidation event in raw_events.json (Phase 1 output), query the
borrower's health factor at block B_{i-1} using eth_call against an archive
node. Classifies each liquidation as:

  FRONT_RUNNING  — health factor < 1.0 at B_{i-1}  (opportunity existed before
                   this block; another bot could have been racing for it)
  BACK_RUNNING   — health factor >= 1.0 at B_{i-1} (position only became
                   liquidatable in block B_i due to a price oracle update)
  UNKNOWN        — RPC call failed or borrower unrecoverable

Literature basis
────────────────
  [Qin21] Qin et al. "Quantifying Blockchain Extractable Value." IEEE S&P 2022.
          §IV-B: "a front-running liquidation at block B_i necessarily requires
          a borrowing position to be liquidatable at block B_{i-1}."

Output
──────
  s2_5_output/health_factors.json   — one record per event with health factor
  s2_5_output/s2_5_stats.json       — aggregate counts
  s2_5_output/checkpoint.json       — resume state (key = blockNumber|txHash)

Protocol notes
──────────────
  Aave V1 / V2 : getUserAccountData(address) on LendingPool
                 Returns (totalCollateralETH, totalDebtETH, availableBorrowsETH,
                          currentLiquidationThreshold, ltv, healthFactor)
                 healthFactor is index 5, uint256 scaled by 1e18.
                 uint256.max sentinel means no debt (treat as BACK_RUNNING
                 since no liquidatable position existed).

  Compound V2  : getAccountLiquidity(address) on Comptroller
                 Returns (error, liquidity, shortfall), all uint256.
                 shortfall > 0  → liquidatable  → FRONT_RUNNING
                 shortfall == 0 → not liquidatable → BACK_RUNNING
                 error != 0     → call failed      → UNKNOWN
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import requests as req_lib

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────

RPC_URL = __import__("paths").rpc_url(required=False)   # ETH_RPC_URL (archive node: eth_call at block i-1)

S1_OUTPUT_DIR  = str(__import__('paths').MINING / 'liquidation' / "s1_events_output")
EVENTS_FILE    = os.path.join(S1_OUTPUT_DIR, "raw_events.json")

OUTPUT_DIR     = str(__import__('paths').MINING / 'liquidation' / "s2_5_output")
OUTPUT_FILE    = os.path.join(OUTPUT_DIR, "health_factors.json")
STATS_FILE     = os.path.join(OUTPUT_DIR, "s2_5_stats.json")
CHECKPOINT_FILE= os.path.join(OUTPUT_DIR, "checkpoint.json")
LOG_FILE       = os.path.join(OUTPUT_DIR, "s2_5.log")

REQUESTS_PER_SEC = 60      # stay under Google free tier
MAX_WORKERS      = 12
RETRY_ATTEMPTS   = 6
RETRY_BASE_DELAY = 2.0
RETRY_MAX_DELAY  = 60.0
SAVE_EVERY_N     = 200     # checkpoint + flush every N events



"""

here you both stats: 

{
  "total_events": 55244,
  "already_done": 0,
  "processed": 55244,
  "front_running": 29337,
  "back_running": 25906,
  "unknown": 1,
  "no_borrower": 0,
  "by_protocol": {
    "Compound_V2": {
      "front_running": 9127,
      "back_running": 17332,
      "unknown": 1
    },
    "Aave_V1": {
      "front_running": 2969,
      "back_running": 610,
      "unknown": 0
    },
    "Aave_V2": {
      "front_running": 17241,
      "back_running": 7964,
      "unknown": 0
    }
  },
  "workers": 12,
  "requests_per_sec": 60,
  "started_at": "2026-06-29T13:48:48.362143",
  "completed_at": "2026-06-29T14:10:55.984970"
}

and this one: 
"""
# ─────────────────────────────────────────────────────────────
# PROTOCOL CONTRACTS
# ─────────────────────────────────────────────────────────────

AAVE_V1_ADDRESS  = "0x398ec7346dcd622edc5ae82352f02be94c62d119"
AAVE_V2_ADDRESS  = "0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9"
COMPOUND_COMPTROLLER = "0x3d9819210a31b4961b30ef54be2aed79b9c9cd3b"

# Function selectors
SEL_AAVE_ACCOUNT  = "0xbf92857c"   # getUserAccountData(address)
SEL_COMP_LIQUIDITY= "0x5ec88c79"   # getAccountLiquidity(address)

# Aave LiquidationCall topic — borrower is topic[3] (4th topic, 0-indexed)
AAVE_V1_TOPIC = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"
AAVE_V2_TOPIC = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"

# Compound LiquidateBorrow topic — borrower is topic[2]
COMPOUND_TOPIC = "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"

UINT256_MAX = 2**256 - 1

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
    return addr.lower().strip()

def _encode_call(selector: str, address: str) -> str:
    """ABI-encode a single address argument after a 4-byte selector."""
    addr_clean = address.lower().replace("0x", "").zfill(64)
    return selector + addr_clean

def _decode_aave_health_factor(hex_result: str, protocol: str = "Aave_V2") -> Optional[float]:
    try:
        raw = hex_result[2:] if hex_result.startswith("0x") else hex_result
        # V1 returns 8 values (hf at index 7), V2 returns 6 values (hf at index 5)
        if protocol == "Aave_V1":
            if len(raw) < 8 * 64:
                return None
            values = [int(raw[i:i+64], 16) for i in range(0, 8 * 64, 64)]
            hf_raw = values[7]
        else:
            if len(raw) < 6 * 64:
                return None
            values = [int(raw[i:i+64], 16) for i in range(0, 6 * 64, 64)]
            hf_raw = values[5]

        if hf_raw == UINT256_MAX:
            return float("inf")
        return hf_raw / 1e18
    except Exception:
        return None

def _decode_compound_shortfall(hex_result: str) -> Optional[Tuple[int, int, int]]:
    """
    Decode getAccountLiquidity return: 3 x uint256 (error, liquidity, shortfall).
    Returns (error, liquidity, shortfall) or None on decode error.
    """
    try:
        raw = hex_result[2:] if hex_result.startswith("0x") else hex_result
        if len(raw) < 3 * 64:
            return None
        values = [int(raw[i:i+64], 16) for i in range(0, 3 * 64, 64)]
        return values[0], values[1], values[2]
    except Exception:
        return None

def extract_borrower(event: Dict) -> Optional[str]:
    """
    Extract borrower address from a raw liquidation log event.

    Aave V1/V2 LiquidationCall:
      topics[0] = event sig
      topics[1] = collateralAsset (indexed)
      topics[2] = debtAsset (indexed)
      topics[3] = user/borrower (indexed)

    Compound V2 LiquidateBorrow:
      topics[0] = event sig
      topics[1] = liquidator (indexed)
      topics[2] = cToken (indexed)        ← NOT borrower
      data      = abi.encode(borrower, repayAmount, seizeTokens)
                  borrower is first 32 bytes of data (padded address)
    """
    topics   = event.get("topics", [])
    protocol = event.get("protocol", "")

    try:
        if protocol in ("Aave_V1", "Aave_V2"):
            if len(topics) < 4:
                return None
            return "0x" + topics[3][-40:]

        elif protocol == "Compound_V2":
            # LiquidateBorrow data layout:
            # word 0 (bytes 0-31):   liquidator
            # word 1 (bytes 32-63):  borrower  <- we want this
            # word 2 (bytes 64-95):  repayAmount
            # word 3 (bytes 96-127): cTokenCollateral
            data = event.get("data", "0x") or "0x"
            raw  = data[2:] if data.startswith("0x") else data
            if len(raw) < 128:
                return None
            return "0x" + raw[88:128]  # last 40 hex chars of second 32-byte word

    except Exception:
        return None
    return None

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
        self._s  = req_lib.Session()
        self._s.headers.update({"Content-Type": "application/json"})

    def eth_call(self, to: str, data: str, block: int) -> Optional[str]:
        """Call eth_call at a specific historical block. Requires archive node."""
        params = [{"to": to, "data": data}, hex(block)]
        payload = {
            "jsonrpc": "2.0",
            "method":  "eth_call",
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
                    log.critical("RPC AUTH FAILED — update RPC_URL")
                    sys.exit(1)

                if resp.status_code != 200:
                    resp.raise_for_status()

                result = resp.json()
                if "error" in result:
                    err = result["error"]
                    msg = err.get("message", "")
                    # Archive node missing trie — treat as unrecoverable, don't retry
                    if "missing trie node" in msg or "state" in msg.lower():
                        log.debug(f"Archive miss at block {block}: {msg}")
                        return None
                    raise ValueError(f"RPC {err.get('code')}: {msg}")

                return result.get("result")

            except Exception as e:
                last_err = e
                msg      = str(e).lower()
                is_rate  = any(k in msg for k in ("429", "rate", "quota", "exhausted", "limit"))
                if attempt == RETRY_ATTEMPTS - 1:
                    break
                sleep_t = min(delay * (3 if is_rate else 1), RETRY_MAX_DELAY)
                log.warning(f"eth_call attempt {attempt+1}/{RETRY_ATTEMPTS}: "
                            f"{str(e)[:100]} → retry in {sleep_t:.1f}s")
                time.sleep(sleep_t)
                delay = min(delay * 2, RETRY_MAX_DELAY)

        log.error(f"eth_call failed after {RETRY_ATTEMPTS} attempts: {last_err}")
        return None

# ─────────────────────────────────────────────────────────────
# CHECKPOINT
# ─────────────────────────────────────────────────────────────

class Checkpoint:
    """Tracks processed events by key = blockNumber|txHash|logIndex."""
    def __init__(self, path: str):
        self._path = path
        self._lock = threading.Lock()
        if os.path.exists(path):
            with open(path, "r") as f:
                self._d = json.load(f)
        else:
            self._d = {"done": {}}

    def is_done(self, key: str) -> bool:
        with self._lock:
            return key in self._d["done"]

    def mark_done(self, key: str):
        with self._lock:
            self._d["done"][key] = True

    def save(self):
        with self._lock:
            with open(self._path, "w") as f:
                json.dump(self._d, f)

    @property
    def done_count(self) -> int:
        with self._lock:
            return len(self._d["done"])

# ─────────────────────────────────────────────────────────────
# CORE: QUERY HEALTH FACTOR
# ─────────────────────────────────────────────────────────────

def query_health_factor(
    client: RpcClient,
    protocol: str,
    borrower: str,
    block_prev: int,
) -> Dict:
    """
    Query borrower health at block_prev (= liquidation_block - 1).
    Returns a dict with classification and raw values.
    """
    result = {
        "classification": "UNKNOWN",
        "health_factor":  None,
        "shortfall":      None,
        "error":          None,
    }

    if protocol in ("Aave_V1", "Aave_V2"):
        contract = AAVE_V1_ADDRESS if protocol == "Aave_V1" else AAVE_V2_ADDRESS
        calldata = _encode_call(SEL_AAVE_ACCOUNT, borrower)
        raw = client.eth_call(contract, calldata, block_prev)

        if raw is None or raw == "0x":
            result["error"] = "no_data"
            return result

        hf = _decode_aave_health_factor(raw, protocol=protocol)
        if hf is None:
            result["error"] = "decode_failed"
            return result

        result["health_factor"] = hf if hf != float("inf") else None
        if hf == float("inf"):
            # No debt position at B_{i-1} — definitely back-running
            result["classification"] = "BACK_RUNNING"
        elif hf < 1.0:
            result["classification"] = "FRONT_RUNNING"
        else:
            result["classification"] = "BACK_RUNNING"

    elif protocol == "Compound_V2":
        calldata = _encode_call(SEL_COMP_LIQUIDITY, borrower)
        raw = client.eth_call(COMPOUND_COMPTROLLER, calldata, block_prev)

        if raw is None or raw == "0x":
            result["error"] = "no_data"
            return result

        decoded = _decode_compound_shortfall(raw)
        if decoded is None:
            result["error"] = "decode_failed"
            return result

        error_code, liquidity, shortfall = decoded
        result["shortfall"] = shortfall / 1e18

        if error_code != 0:
            result["error"] = f"compound_error_code_{error_code}"
        elif shortfall > 0:
            result["classification"] = "FRONT_RUNNING"
        else:
            result["classification"] = "BACK_RUNNING"

    return result

# ─────────────────────────────────────────────────────────────
# EVENT PROCESSING
# ─────────────────────────────────────────────────────────────

def event_key(event: Dict) -> str:
    block_num = event.get("blockNumber")
    tx_hash   = event.get("transactionHash", "")
    log_index = event.get("logIndex", 0)
    return f"{block_num}|{tx_hash}|{log_index}"


def process_event(event: Dict, client: RpcClient) -> Dict:
    """Process one liquidation event; returns a result record."""
    block_num = event.get("blockNumber")
    tx_hash   = event.get("transactionHash", "")
    log_index = event.get("logIndex", 0)
    protocol  = event.get("protocol", "")

    borrower = extract_borrower(event)
    if not borrower:
        return {
            "blockNumber":      block_num,
            "transactionHash":  tx_hash,
            "logIndex":         log_index,
            "protocol":         protocol,
            "window":           event.get("window", ""),
            "borrower":         None,
            "block_prev":       block_num - 1,
            "classification":   "UNKNOWN",
            "health_factor":    None,
            "shortfall":        None,
            "error":            "no_borrower",
        }

    block_prev = block_num - 1
    hf_result  = query_health_factor(client, protocol, borrower, block_prev)
    return {
        "blockNumber":      block_num,
        "transactionHash":  tx_hash,
        "logIndex":         log_index,
        "protocol":         protocol,
        "window":           event.get("window", ""),
        "borrower":         borrower,
        "block_prev":       block_prev,
        **hf_result,
    }


def _apply_record(stats: Dict, record: Dict) -> None:
    classification = record.get("classification", "UNKNOWN")
    protocol       = record.get("protocol", "")

    stats["processed"] += 1
    if record.get("error") == "no_borrower":
        stats["no_borrower"] += 1

    key = classification.lower()
    stats[key] = stats.get(key, 0) + 1

    proto_stats = stats["by_protocol"].setdefault(protocol, {
        "front_running": 0, "back_running": 0, "unknown": 0,
    })
    proto_stats[key] = proto_stats.get(key, 0) + 1


def _sort_results(results: List[Dict]) -> List[Dict]:
    return sorted(
        results,
        key=lambda r: (r.get("blockNumber", 0), r.get("logIndex", 0)),
    )

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    global MAX_WORKERS, REQUESTS_PER_SEC

    p = argparse.ArgumentParser(description="Phase 2.5 — Health Factor Checker")
    p.add_argument("--workers", type=int, default=MAX_WORKERS,
                   help=f"Parallel workers (default: {MAX_WORKERS})")
    p.add_argument("--rps", type=float, default=REQUESTS_PER_SEC,
                   help=f"RPC rate limit requests/sec (default: {REQUESTS_PER_SEC})")
    args = p.parse_args()
    MAX_WORKERS      = args.workers
    REQUESTS_PER_SEC = args.rps

    log.info("=" * 60)
    log.info("Phase 2.5 — Health Factor Checker")
    log.info("=" * 60)
    log.info(f"Workers: {MAX_WORKERS} | Rate: {REQUESTS_PER_SEC} RPS")

    if not os.path.exists(EVENTS_FILE):
        log.error(f"Events file not found: {EVENTS_FILE}")
        sys.exit(1)

    with open(EVENTS_FILE, "r") as f:
        events: List[Dict] = json.load(f)

    log.info(f"Loaded {len(events):,} events from Phase 1")

    checkpoint = Checkpoint(CHECKPOINT_FILE)
    log.info(f"Checkpoint: {checkpoint.done_count:,} already done")

    rl     = RateLimiter(REQUESTS_PER_SEC)
    client = RpcClient(RPC_URL, rl)

    results: List[Dict] = []
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r") as f:
            results = json.load(f)
        log.info(f"Resuming — loaded {len(results):,} existing results")

    stats = {
        "total_events":    len(events),
        "already_done":    checkpoint.done_count,
        "processed":       0,
        "front_running":   0,
        "back_running":    0,
        "unknown":         0,
        "no_borrower":     0,
        "by_protocol":     {},
        "workers":         MAX_WORKERS,
        "requests_per_sec": REQUESTS_PER_SEC,
        "started_at":      datetime.now().isoformat(),
    }

    pending = [e for e in events if not checkpoint.is_done(event_key(e))]
    log.info(f"To process: {len(pending):,}")

    if not pending:
        log.info("Nothing to do — all events already in checkpoint.")
    else:
        done      = 0
        last_save = 0

        def _work(event: Dict) -> Dict:
            return process_event(event, client)

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(_work, event): event for event in pending}
            for fut in as_completed(futs):
                event = futs[fut]
                ck_key = event_key(event)
                try:
                    record = fut.result()
                except Exception as e:
                    log.error(f"Event {ck_key}: {e}")
                    record = {
                        "blockNumber":      event.get("blockNumber"),
                        "transactionHash":  event.get("transactionHash", ""),
                        "logIndex":         event.get("logIndex", 0),
                        "protocol":         event.get("protocol", ""),
                        "window":           event.get("window", ""),
                        "borrower":         None,
                        "block_prev":       event.get("blockNumber", 0) - 1,
                        "classification":   "UNKNOWN",
                        "health_factor":    None,
                        "shortfall":        None,
                        "error":            str(e)[:200],
                    }

                results.append(record)
                checkpoint.mark_done(ck_key)
                _apply_record(stats, record)
                done += 1

                if done - last_save >= SAVE_EVERY_N:
                    with open(OUTPUT_FILE, "w") as f:
                        json.dump(_sort_results(results), f)
                    checkpoint.save()
                    last_save = done
                    pct = done / len(pending) * 100
                    log.info(
                        f"  [{done:,}/{len(pending):,}] ({pct:.1f}%) "
                        f"FR={stats['front_running']:,} "
                        f"BR={stats['back_running']:,} "
                        f"UNK={stats['unknown']:,}"
                    )

    with open(OUTPUT_FILE, "w") as f:
        json.dump(_sort_results(results), f, indent=2)

    stats["completed_at"] = datetime.now().isoformat()
    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2)
    checkpoint.save()

    log.info("=" * 60)
    log.info(f"Done. Processed this run: {stats['processed']:,}")
    log.info(f"  FRONT_RUNNING : {stats['front_running']:,}")
    log.info(f"  BACK_RUNNING  : {stats['back_running']:,}")
    log.info(f"  UNKNOWN       : {stats['unknown']:,}")
    log.info(f"Results → {OUTPUT_FILE}")
    log.info(f"Stats   → {STATS_FILE}")


if __name__ == "__main__":
    main()