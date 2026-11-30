"""
Liquidation Dataset Schema Aligner
==================================
Aligns liquidation_oracle_displacement (P1) and liquidation_atomic_sandwich
(P2A) to the baseline schema, processed sequentially in one run.

Same no-new-RPC-calls principle as the NFT aligner: Phase 2's block cache
(s2_blocks_output/blocks/block_{N}.json, zipped) already holds full tx +
receipt data for every transaction Script 3 touched. This script joins on
block number + tx hash instead of re-fetching anything.

KEY STRUCTURAL DIFFERENCE FROM EVERY OTHER PATTERN:
  Neither P1 nor P2A has a genuine second (victim) TRANSACTION.
  - P1: "victim" = borrower, a passive party whose collateral gets seized --
        not a transaction sender competing for the same slot.
  - P2A: attack_tx == victim_tx (same hash) BY DESIGN -- the whole attack
        (flashloan -> manipulate price -> liquidate) is one atomic tx.
  Per user decision: victim_details stays EMPTY/default for both (not
  mirrored, not fabricated) -- since training pools all txns per entry into
  one bag for semi-supervised malicious/normal labeling, a mirrored or
  fabricated victim tx would silently duplicate or invent a data point.
  `victim` (address only) is still kept for reference/MI purposes.

NEW FIELD, P1 ONLY: oracle_details
  Populated from oracle_tx_hash/oracle_block via the same block-cache join,
  giving the same flat shape as attacker_details. Empty/default when
  oracle_tx_hash is null in the source (i.e. no AnswerUpdated event was
  found in the scan window at all -- confirmed via detector code, NOT a
  same-block special case). This field is backfilled as empty-default in
  every other pattern (baseline, NFT x3, P2A) for schema consistency.

Labels: liquidation_oracle_displacement (P1) = 6, liquidation_atomic_sandwich (P2A) = 7

Inputs (post H5/H7 detector reruns):
  P1  -> s3_oracle_output_v2s/oracle_displacement_detections.json
  P2A -> s3_output_v2ss/p2a_atomic_sandwich.json  (SUSPECTED tier dropped here)
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import zipfile
from typing import Dict, List, Optional, Any

SCRIPT_DIR = str(__import__('paths').MINING / 'liquidation')   # mining outputs (work/mining/liquidation)

# ============================================================
# CONFIGURATION
# ============================================================
S2_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "s2_blocks_output")
BLOCKS_DIR = os.path.join(S2_OUTPUT_DIR, "blocks")
BLOCKS_ZIP = os.path.join(S2_OUTPUT_DIR, "blocks.zip")

INPUT_FILES = {
    "liquidation_oracle_displacement": os.path.join(
        SCRIPT_DIR, "s3_oracle_output_v2s", "oracle_displacement_detections.json"
    ),
    "liquidation_atomic_sandwich": os.path.join(
        SCRIPT_DIR, "s3_output_v2ss", "p2a_atomic_sandwich.json"
    ),
}

OUTPUT_DIR = os.path.join(SCRIPT_DIR, "aligned_output")
LABELS = {
    "liquidation_oracle_displacement": 6,
    "liquidation_atomic_sandwich": 7,
}

ERC721_TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"


# ============================================================
# GENERIC HELPERS (same conventions as the NFT aligner)
# ============================================================
def _norm(addr: Any) -> str:
    return str(addr).strip().lower() if addr else ""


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


def _status_to_int(status: Any) -> int:
    if isinstance(status, str) and not status.startswith("0x"):
        return 1 if status.lower() == "success" else 0
    return _hex_to_int(status)


def empty_details() -> Dict:
    """Default empty shape -- used for victim_details (always) and
    oracle_details (when no oracle tx was found), matching the same
    all-default convention used across every other empty field in this
    schema (profits_details=[], etc.)."""
    return {
        "hash": "", "from": "", "to": "", "gasPrice": 0, "timestamp": 0,
        "blockNumber": 0, "input": "0x", "nonce": 0, "transactionIndex": 0,
        "value": 0, "status": None, "gas": 0, "gasUsed": 0,
        "token_transfers": [], "extra": {},
    }


# ============================================================
# ZIP-BACKED BLOCK CACHE — single flat pool, no per-pattern subfolder
# (unlike NFT's buy/mint/auction split, P1 and P2A share one blocks dir)
# ============================================================
class BlockStore:
    """Read block JSON from flat blocks/ on disk and/or blocks.zip."""

    def __init__(self, blocks_dir: str, zip_path: Optional[str] = None):
        self.blocks_dir = blocks_dir if os.path.isdir(blocks_dir) else None
        self.zip_path = zip_path if zip_path and os.path.isfile(zip_path) else None
        self._zf = zipfile.ZipFile(self.zip_path, "r") if self.zip_path else None
        self._name_cache: Dict[int, str] = {}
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

        if self.blocks_dir:
            path = os.path.join(self.blocks_dir, f"block_{block_number}.json")
            if os.path.isfile(path):
                try:
                    with open(path, encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    pass

        if not self._zf:
            return None
        name = self._name_cache.get(block_number)
        if not name:
            return None
        try:
            with self._zf.open(name) as f:
                return json.load(f)
        except Exception:
            return None

    def close(self):
        if self._zf:
            self._zf.close()
            self._zf = None


ZipBlockStore = BlockStore


def _find_tx_and_receipt(block_record: Dict, tx_hash: str) -> tuple:
    if not block_record or not tx_hash:
        return None, None
    tx_hash = _norm(tx_hash)
    tx = None
    for t in block_record.get("transactions", []):
        if _norm(t.get("hash")) == tx_hash:
            tx = t
            break
    receipt_map = block_record.get("receipt_map") or block_record.get("receipts", {})
    receipt = receipt_map.get(tx_hash)
    return tx, receipt


def _parse_transfers(logs: List[Dict]) -> List[Dict]:
    """ERC-721 transfer parsing -- included for schema completeness/consistency
    with the NFT aligner, though liquidation logs will rarely if ever contain
    NFT transfers. Harmless no-op in that case."""
    transfers = []
    for lg in logs or []:
        topics = lg.get("topics") or []
        if not topics:
            continue
        try:
            t0 = _norm(topics[0])
            contract_addr = _norm(lg.get("address", ""))
            if t0 == ERC721_TRANSFER_TOPIC.lower() and len(topics) >= 4:
                s3 = str(topics[3])
                transfers.append({
                    "from": "0x" + str(topics[1])[-40:],
                    "to": "0x" + str(topics[2])[-40:],
                    "rawContract": {"address": contract_addr},
                    "tokenType": "ERC721",
                    "tokenId": _hex_to_int(s3),
                    "value": 1,
                })
        except Exception:
            continue
    return transfers


def build_details(tx_hash: str, block_number: int, store: ZipBlockStore,
                   extra_passthrough: Optional[Dict] = None) -> Dict:
    """Builds a baseline-shaped details dict purely from the block cache --
    liquidation datasets don't carry a rich partial tx object like NFT's
    buy_displacement did, so everything here comes from the join."""
    details = empty_details()
    details["hash"] = tx_hash or ""
    details["blockNumber"] = block_number or 0
    details["extra"] = dict(extra_passthrough or {})

    if not tx_hash:
        return details  # nothing to look up (e.g. oracle_tx_hash was null)

    block_record = store.get_block(block_number)
    if block_record is None:
        return details  # block not in cache -- leave as default, flagged by verifier later

    details["timestamp"] = _hex_to_int(block_record.get("timestamp", 0))
    tx, receipt = _find_tx_and_receipt(block_record, tx_hash)

    if tx:
        details["from"] = _norm(tx.get("from"))
        details["to"] = _norm(tx.get("to"))
        details["gasPrice"] = _hex_to_int(tx.get("gasPrice"))
        details["input"] = tx.get("input", "0x") or "0x"
        details["nonce"] = _hex_to_int(tx.get("nonce"))
        details["transactionIndex"] = _hex_to_int(tx.get("transactionIndex"))
        details["value"] = _hex_to_int(tx.get("value"))
        details["gas"] = _hex_to_int(tx.get("gas"))
        details["extra"]["maxFeePerGas"] = tx.get("maxFeePerGas")
        details["extra"]["maxPriorityFeePerGas"] = tx.get("maxPriorityFeePerGas")
        details["extra"]["type"] = tx.get("type")

    if receipt:
        details["status"] = _status_to_int(receipt.get("status"))
        details["gasUsed"] = _hex_to_int(receipt.get("gasUsed"))
        details["extra"]["effectiveGasPrice"] = receipt.get("effectiveGasPrice")
        details["token_transfers"] = _parse_transfers(receipt.get("logs", []))

    return details


# ============================================================
# PER-DATASET ALIGNERS
# ============================================================
def align_oracle_displacement(entry: Dict, store: ZipBlockStore) -> Dict:
    liquidator = entry.get("liquidator", "")
    borrower = entry.get("borrower", "")
    attack_tx = entry.get("transactionHash", "") or entry.get("attack_tx", "")
    block_number = entry.get("blockNumber", 0) or entry.get("block", 0)

    attacker_details = build_details(
        attack_tx, block_number, store,
        extra_passthrough={
            "h2_health_factor_prev": entry.get("h2_health_factor_prev"),
            "h2_shortfall_prev": entry.get("h2_shortfall_prev"),
            "h2_classification": entry.get("h2_classification"),
            "h2_subtype": entry.get("h2_subtype"),
            "h3_self_liquidation": entry.get("h3_self_liquidation"),
            "h4_liquidator_gas_wei": entry.get("h4_liquidator_gas_wei"),
            "h4_block_gas_median_wei": entry.get("h4_block_gas_median_wei"),
            "h4_gas_above_median": entry.get("h4_gas_above_median"),
            "h4_gas_ratio": entry.get("h4_gas_ratio"),
            "h4_gas_confidence": entry.get("h4_gas_confidence"),
            "h6_debt_amount_raw": entry.get("h6_debt_amount_raw"),
            "h6_collateral_amount_raw": entry.get("h6_collateral_amount_raw"),
            "h6_bonus_deviation": entry.get("h6_bonus_deviation"),
            "h7_competing_liquidator_count": entry.get("h7_competing_liquidator_count"),
            "h7_competing_liquidators": entry.get("h7_competing_liquidators"),
            "h7_contested": entry.get("h7_contested"),
            "protocol": entry.get("protocol"),
            "window": entry.get("window"),
            "collateral_asset": entry.get("collateral_asset"),
            "debt_asset": entry.get("debt_asset"),
            "tier": entry.get("tier"),
        },
    )

    # Oracle transaction -- real, distinct tx (confirmed via detector code),
    # empty only when oracle_tx_hash is genuinely null in the source.
    oracle_tx_hash = entry.get("oracle_tx_hash")
    oracle_block = entry.get("oracle_block")
    # BLOCK_STATE bugfix: same-block oracle often had null oracle_block
    # (detector read number/blockNumber; Phase 2 uses block_number). Use
    # the liquidation block when same-block and block is missing.
    if oracle_tx_hash and not oracle_block and entry.get("oracle_same_block"):
        oracle_block = entry.get("blockNumber") or entry.get("block") or 0
    if oracle_tx_hash:
        oracle_details = build_details(
            oracle_tx_hash, oracle_block, store,
            extra_passthrough={
                "oracle_contract": entry.get("oracle_contract"),
                "oracle_price_raw": entry.get("oracle_price_raw"),
                "oracle_delta_blocks": entry.get("oracle_delta_blocks"),
                "oracle_same_block": entry.get("oracle_same_block"),
                "oracle_asset_matches_liquidation": entry.get(
                    "oracle_asset_matches_liquidation"
                ),
            },
        )
    else:
        oracle_details = empty_details()

    return {
        "_id": None,
        "hash": attack_tx,
        "label": LABELS["liquidation_oracle_displacement"],
        "attacker": _norm(liquidator),
        "victim": _norm(borrower),
        "attackTx": attack_tx,
        "victimTx": None,
        "profitTx": None,
        "attacker_details": attacker_details,
        "victim_details": empty_details(),
        "oracle_details": oracle_details,
        "profits_details": [],
        "attacker_transactions": [],
        "outOfGas": None,
        "normal_transactions": [],
        "normal_tx_source_blocks": [],
        "normal_tx_sampling": {},
    }


def align_atomic_sandwich(entry: Dict, store: ZipBlockStore) -> Dict:
    attack_tx = entry.get("attack_tx", "")
    block_number = entry.get("block", 0)
    attacker = entry.get("attacker", "")
    borrower = entry.get("borrower", "")
    heuristics = entry.get("heuristics", {}) or {}

    attacker_details = build_details(
        attack_tx, block_number, store,
        extra_passthrough={
            "attack_id": entry.get("attack_id"),
            "pattern": entry.get("pattern"),
            "tier": entry.get("tier"),
            "protocol": entry.get("protocol"),
            "window": entry.get("window"),
            "collateral_asset": entry.get("collateral_asset"),
            "debt_asset": entry.get("debt_asset"),
            "gas_price": entry.get("gas_price"),
            "hf_classification": entry.get("hf_classification"),
            "heuristics": heuristics,  # full heuristics dict preserved as-is
        },
    )

    return {
        "_id": None,
        "hash": attack_tx,
        "label": LABELS["liquidation_atomic_sandwich"],
        "attacker": _norm(attacker),
        "victim": _norm(borrower),
        "attackTx": attack_tx,
        "victimTx": None,  # attack_tx == victim_tx by design -- not duplicated here
        "profitTx": None,
        "attacker_details": attacker_details,
        "victim_details": empty_details(),
        "oracle_details": empty_details(),  # N/A for P2A, kept for schema consistency
        "profits_details": [],
        "attacker_transactions": [],
        "outOfGas": None,
        "normal_transactions": [],
        "normal_tx_source_blocks": [],
        "normal_tx_sampling": {},
    }


ALIGNERS = {
    "liquidation_oracle_displacement": align_oracle_displacement,
    "liquidation_atomic_sandwich": align_atomic_sandwich,
}


# ============================================================
# MAIN
# ============================================================
def process_dataset(dataset_name: str, store: ZipBlockStore) -> Dict:
    input_path = INPUT_FILES[dataset_name]
    aligner = ALIGNERS[dataset_name]

    stats = {"dataset": dataset_name, "total_source": 0, "excluded_no_oracle_tx": 0,
              "excluded_oracle_block_uncached": 0, "duplicate_events_dropped": 0,
              "excluded_suspected_tier": 0,
              "total_aligned": 0, "cache_hits": 0, "cache_misses": 0,
              "oracle_tx_present": 0, "oracle_tx_null": 0}

    if not os.path.exists(input_path):
        print(f"[SKIP] {dataset_name}: input file not found at {input_path}")
        return stats

    with open(input_path, encoding="utf-8") as f:
        raw = json.load(f)

    # Handle both list-of-entries and dict-wrapped ({hash: entry, ...}) shapes
    entries = list(raw.values()) if isinstance(raw, dict) else raw

    aligned = []
    seen_event_keys = set()
    duplicates_dropped = 0

    for entry in entries:
        # P2A: keep CONFIRMED only (SUSPECTED excluded from final dataset)
        if dataset_name == "liquidation_atomic_sandwich":
            if str(entry.get("tier") or "") == "SUSPECTED":
                stats["excluded_suspected_tier"] += 1
                stats["total_source"] += 1
                continue

        result = aligner(entry, store)
        stats["total_source"] += 1

        # P1-only exclusion: entries with no discoverable oracle tx don't
        # serve the purpose of this field (showing the oracle<->liquidation
        # relationship), so they're dropped -- per explicit decision.
        # ALSO exclude entries where oracle_tx_hash exists but its block data
        # wasn't cached (delta_blocks 4-5 fall outside Phase 2's ±3 fetch
        # window) -- confirmed cause via ADJACENT_WINDOW=3 vs
        # ORACLE_SCAN_WINDOW=5 mismatch. A hash with no resolvable "from"
        # means the join found the reference but not the actual tx data.
        if dataset_name == "liquidation_oracle_displacement":
            oracle_hash_missing = not result["oracle_details"]["hash"]
            oracle_block_uncached = (
                result["oracle_details"]["hash"] and not result["oracle_details"]["from"]
            )
            if oracle_hash_missing:
                stats["excluded_no_oracle_tx"] += 1
                stats["oracle_tx_null"] += 1
                continue
            if oracle_block_uncached:
                stats["excluded_oracle_block_uncached"] += 1
                continue
            stats["oracle_tx_present"] += 1

            # Dedup: same liquidation event (attackTx + victim + oracle tx hash)
            # recorded more than once by Phase 1. Confirmed via verification that
            # duplicates differ ONLY in attacker_details.extra (heuristic values
            # recomputed slightly differently between two passes) -- extra is
            # disposable pre-merge data anyway, so it's not part of the event's
            # real identity. Keep the first occurrence, drop the rest.
            event_key = (
                _norm(result["attackTx"]),
                _norm(result["victim"]),
                _norm(result["oracle_details"]["hash"]),
            )
            if event_key in seen_event_keys:
                duplicates_dropped += 1
                continue
            seen_event_keys.add(event_key)

        aligned.append(result)
        stats["total_aligned"] += 1
        if result["attacker_details"]["input"] != "0x":
            stats["cache_hits"] += 1
        else:
            stats["cache_misses"] += 1

    if dataset_name == "liquidation_oracle_displacement":
        stats["duplicate_events_dropped"] = duplicates_dropped

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"{dataset_name}_aligned.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(aligned, f, indent=2, default=str)

    stats["output_file"] = out_path
    print(f"[DONE] {dataset_name}: {stats['total_aligned']}/{stats['total_source']} entries kept "
          f"(excluded_no_oracle_tx={stats['excluded_no_oracle_tx']}, "
          f"excluded_oracle_block_uncached={stats['excluded_oracle_block_uncached']}, "
          f"excluded_suspected_tier={stats['excluded_suspected_tier']}, "
          f"duplicate_events_dropped={stats['duplicate_events_dropped']}) -> {out_path} "
          f"(cache_hits={stats['cache_hits']}, cache_misses={stats['cache_misses']})")
    return stats


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    store = BlockStore(BLOCKS_DIR, BLOCKS_ZIP)
    if not store.blocks_dir and store._zf is None:
        print(f"[WARN] No block cache at {BLOCKS_DIR} or {BLOCKS_ZIP}")

    all_stats = []
    for name in ["liquidation_oracle_displacement", "liquidation_atomic_sandwich"]:
        all_stats.append(process_dataset(name, store))

    store.close()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for s in all_stats:
        print(json.dumps(s, indent=2))

    with open(os.path.join(OUTPUT_DIR, "liquidation_alignment_run_stats.json"), "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)