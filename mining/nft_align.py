"""
NFT Dataset Schema Aligner
==========================
Aligns nft_buy_displacement, nft_mint_sniping, and nft_auction_overbid
datasets to the baseline (displacement/insertion/suppression) schema,
processed sequentially in one run.

Key design point: NO new RPC calls. All "missing" fields (full input,
nonce, value, gas, timestamp, token_transfers) already exist in the
Phase 2 block cache (s2_blocks_output/blocks/{buy.zip, mint-auction-punk.zip}),
just never written to the Phase 3 detector's final output. This script
reads the zips directly (no extraction needed) and joins on block number
+ tx hash.

Target schema (per entry), matching baseline exactly at the top level:
  _id, hash, label, attacker, victim, attackTx, victimTx, profitTx,
  attacker_details, victim_details, profits_details, attacker_transactions,
  outOfGas, normal_transactions, normal_tx_source_blocks, normal_tx_sampling

attacker_details / victim_details shape:
  hash, from, to, gasPrice, timestamp, blockNumber, input, nonce,
  transactionIndex, value, status, gas, gasUsed, token_transfers, extra

Decisions locked in with the user:
  - direction (a): attacker_tx/victim_tx flattened to attackTx/victimTx hash strings
  - nft_transfers -> renamed token_transfers
  - EIP-1559 / pattern-specific extras -> nested "extra" sub-dict
  - heuristic-computed sub-dicts (core_heuristics, classification, etc.) dropped —
    HeuristicChecker v2 will recompute everything post-merge
  - labels: nft_mint_sniping=3, nft_buy_displacement=4, nft_auction_overbid=5
  - collection name dropped (not on-chain data, not needed for detection)
  - auction_overbid's nft_contract/noun_id -> nested in extra (no real token_transfers
    exists at bid time, so nowhere else to put them)
  - profits_details, attacker_transactions, normal_transactions,
    normal_tx_source_blocks, normal_tx_sampling -> empty placeholders for all 3
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import zipfile
from typing import Dict, List, Optional, Any

SCRIPT_DIR = str(__import__('paths').MINING / 'nft')   # mining outputs (work/mining/nft)

# ============================================================
# CONFIGURATION
# ============================================================
S2_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "s2_blocks_output")
BLOCKS_DIR = os.path.join(S2_OUTPUT_DIR, "blocks")
BUY_ZIP = os.path.join(BLOCKS_DIR, "buy.zip")
MINT_AUCTION_ZIP = os.path.join(BLOCKS_DIR, "mint-auction-punk.zip")

INPUT_FILES = {
    "nft_buy_displacement": os.path.join(
        SCRIPT_DIR, "s3_output", "s3_detections_only_displacement", "attacks_confirmed.json"
    ),
    "nft_mint_sniping": os.path.join(
        SCRIPT_DIR, "s3_output", "s3_mint_snipes_output", "mint_snipes.json"
    ),
    "nft_auction_overbid": os.path.join(
        SCRIPT_DIR, "s3_output", "s3_auction_output", "auction_overbid_attacks.json"
    ),
}

OUTPUT_DIR = os.path.join(SCRIPT_DIR, "aligned_output")
LABELS = {
    "nft_mint_sniping": 3,
    "nft_buy_displacement": 4,
    "nft_auction_overbid": 5,
}

# Zip file each dataset's blocks live in, and the folder prefix inside it
ZIP_FOR_DATASET = {
    "nft_buy_displacement": (BUY_ZIP, "buy"),
    "nft_mint_sniping": (MINT_AUCTION_ZIP, "mint"),
    "nft_auction_overbid": (MINT_AUCTION_ZIP, "auction"),
}

ERC721_TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
CRYPTOPUNKS_BOUGHT_TOPIC = "0x58e5d5a525e3b40bc15abaa38b5882678db1ee68befd2f60bafe3a7fd06db9e3"

# NFT collection contracts — used to scope the "no-topics-for-tokenId" ERC721 fallback
# (kept minimal here since token_transfers reconstruction only needs to recognize the
# already-known contract from the entry itself, not re-derive the universe of collections)


# ============================================================
# GENERIC HELPERS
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
    """Handles baseline's int status, Phase 2's hex status, and auction's string status."""
    if isinstance(status, str) and not status.startswith("0x"):
        return 1 if status.lower() == "success" else 0
    return _hex_to_int(status)


# ============================================================
# ERC-721 / CryptoPunks TRANSFER LOG PARSING
# (ported verbatim from phase3_only_displacement_detector.py's _parse_transfers,
#  so token_transfers reconstruction matches the logic already validated on this data)
# ============================================================
def _parse_transfers(logs: List[Dict]) -> List[Dict]:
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


# ============================================================
# ZIP-BACKED BLOCK CACHE
# Reads block_{N}.json directly out of the zip without extracting to disk.
# ============================================================
class ZipBlockStore:
    def __init__(self, zip_path: str, folder_prefix: str):
        self.zip_path = zip_path
        self.folder_prefix = folder_prefix
        self._zf = zipfile.ZipFile(zip_path, "r") if os.path.exists(zip_path) else None
        self._name_cache: Dict[int, str] = {}
        if self._zf:
            for name in self._zf.namelist():
                base = os.path.basename(name)
                if base.startswith("block_") and base.endswith(".json"):
                    try:
                        block_num = int(base[len("block_"):-len(".json")])
                        # Prefer entries under this dataset's folder if both exist
                        if block_num not in self._name_cache or f"/{folder_prefix}/" in name:
                            self._name_cache[block_num] = name
                    except ValueError:
                        continue

    def get_block(self, block_number: int) -> Optional[Dict]:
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


def _find_tx_and_receipt(block_record: Dict, tx_hash: str) -> tuple:
    """Returns (tx_dict, receipt_dict) or (None, None) if not found in this block."""
    if not block_record:
        return None, None
    tx_hash = _norm(tx_hash)
    tx = None
    for t in block_record.get("transactions", []):
        if _norm(t.get("hash")) == tx_hash:
            tx = t
            break
    receipt = block_record.get("receipt_map", {}).get(tx_hash)
    return tx, receipt


# ============================================================
# CORE: build attacker_details / victim_details from cache
# ============================================================
def build_details(tx_hash: str, block_number: int, store: ZipBlockStore,
                   fallback_from: str = "", fallback_to: str = "",
                   fallback_gas_price: Any = None, fallback_tx_index: Any = None,
                   fallback_value: Any = None, fallback_status: Any = None,
                   fallback_nonce: Any = None, extra_passthrough: Optional[Dict] = None) -> Dict:
    """
    Builds a baseline-shaped details dict for one side (attacker or victim).
    Looks up the cached block first; falls back to whatever the original
    dataset entry already provided when the cache lookup misses.
    """
    details: Dict[str, Any] = {
        "hash": tx_hash,
        "from": fallback_from,
        "to": fallback_to,
        "gasPrice": _hex_to_int(fallback_gas_price) if fallback_gas_price is not None else 0,
        "timestamp": 0,
        "blockNumber": block_number,
        "input": "0x",
        "nonce": _hex_to_int(fallback_nonce) if fallback_nonce is not None else 0,
        "transactionIndex": _hex_to_int(fallback_tx_index) if fallback_tx_index is not None else 0,
        "value": _hex_to_int(fallback_value) if fallback_value is not None else 0,
        "status": _status_to_int(fallback_status) if fallback_status is not None else 1,
        "gas": 0,
        "gasUsed": 0,
        "token_transfers": [],
        "extra": extra_passthrough or {},
    }

    block_record = store.get_block(block_number)
    if block_record is not None:
        details["timestamp"] = _hex_to_int(block_record.get("timestamp", 0))
        tx, receipt = _find_tx_and_receipt(block_record, tx_hash)
        if tx:
            details["from"] = _norm(tx.get("from")) or details["from"]
            details["to"] = _norm(tx.get("to")) or details["to"]
            details["gasPrice"] = _hex_to_int(tx.get("gasPrice", details["gasPrice"]))
            details["input"] = tx.get("input", details["input"]) or "0x"
            details["nonce"] = _hex_to_int(tx.get("nonce", details["nonce"]))
            details["transactionIndex"] = _hex_to_int(tx.get("transactionIndex", details["transactionIndex"]))
            details["value"] = _hex_to_int(tx.get("value", details["value"]))
            details["gas"] = _hex_to_int(tx.get("gas", 0))
            details["extra"]["maxFeePerGas"] = tx.get("maxFeePerGas")
            details["extra"]["maxPriorityFeePerGas"] = tx.get("maxPriorityFeePerGas")
            details["extra"]["type"] = tx.get("type")
        if receipt:
            details["status"] = _status_to_int(receipt.get("status", details["status"]))
            details["gasUsed"] = _hex_to_int(receipt.get("gasUsed", 0))
            details["extra"]["effectiveGasPrice"] = receipt.get("effectiveGasPrice")
            details["token_transfers"] = _parse_transfers(receipt.get("logs", []))

    return details


# ============================================================
# PER-DATASET ALIGNERS
# ============================================================
def align_buy_displacement(entry: Dict, store: ZipBlockStore) -> Dict:
    a_tx = entry.get("attacker_tx", {})
    v_tx = entry.get("victim_tx", {})

    a_hash = a_tx.get("hash", "")
    v_hash = v_tx.get("hash", "")
    a_block = _hex_to_int(a_tx.get("blockNumber", 0)) or a_tx.get("blockNumber", 0)
    v_block = _hex_to_int(v_tx.get("blockNumber", 0)) or v_tx.get("blockNumber", 0)

    # nft_transfers already present in this dataset's attacker_tx -> rename to token_transfers
    # directly, no cache lookup needed for that specific field, but we still pull nonce/
    # timestamp from cache since those are genuinely absent from this dataset's tx objects.
    attacker_details = build_details(
        a_hash, a_block, store,
        fallback_from=a_tx.get("from", ""), fallback_to=a_tx.get("to", ""),
        fallback_gas_price=a_tx.get("gasPrice"), fallback_tx_index=a_tx.get("transactionIndex"),
        fallback_value=a_tx.get("value"), fallback_status=a_tx.get("status"),
        extra_passthrough={
            "maxFeePerGas": a_tx.get("maxFeePerGas"),
            "maxPriorityFeePerGas": a_tx.get("maxPriorityFeePerGas"),
            "effectiveGasPrice": a_tx.get("effectiveGasPrice"),
            "gasLimit": a_tx.get("gasLimit"),
        },
    )
    # This dataset already has input/gasUsed/value/status directly -> prefer them over cache
    # (cache is only needed here for nonce + timestamp + gas rename)
    attacker_details["input"] = a_tx.get("input", attacker_details["input"])
    attacker_details["gasUsed"] = a_tx.get("gasUsed", attacker_details["gasUsed"])
    attacker_details["gas"] = a_tx.get("gasLimit", attacker_details["gas"])
    attacker_details["token_transfers"] = a_tx.get("nft_transfers", attacker_details["token_transfers"])

    victim_details = build_details(
        v_hash, v_block, store,
        fallback_from=v_tx.get("from", ""), fallback_to=v_tx.get("to", ""),
        fallback_gas_price=v_tx.get("gasPrice"), fallback_tx_index=v_tx.get("transactionIndex"),
        fallback_value=v_tx.get("value"), fallback_status=v_tx.get("status"),
        extra_passthrough={
            "maxFeePerGas": v_tx.get("maxFeePerGas"),
            "maxPriorityFeePerGas": v_tx.get("maxPriorityFeePerGas"),
            "effectiveGasPrice": v_tx.get("effectiveGasPrice"),
            "gasLimit": v_tx.get("gasLimit"),
        },
    )
    victim_details["input"] = v_tx.get("input", victim_details["input"])
    victim_details["gasUsed"] = v_tx.get("gasUsed", victim_details["gasUsed"])
    victim_details["gas"] = v_tx.get("gasLimit", victim_details["gas"])
    victim_details["token_transfers"] = v_tx.get("nft_transfers", victim_details["token_transfers"])

    return {
        "_id": None,
        "hash": a_hash,
        "label": LABELS["nft_buy_displacement"],
        "attacker": entry.get("attacker", ""),
        "victim": entry.get("victim", ""),
        "attackTx": a_hash,
        "victimTx": v_hash,
        "profitTx": None,
        "attacker_details": attacker_details,
        "victim_details": victim_details,
        "profits_details": [],
        "attacker_transactions": [],
        "outOfGas": None,
        "normal_transactions": [],
        "normal_tx_source_blocks": [],
        "normal_tx_sampling": {},
    }


def align_mint_sniping(entry: Dict, store: ZipBlockStore) -> Dict:
    a_tx = entry.get("attacker_tx", {})
    v_tx = entry.get("victim_tx", {})
    a_block = entry.get("attacker_block", 0)
    v_block = entry.get("victim_block", 0)

    a_hash = a_tx.get("hash", "")
    v_hash = v_tx.get("hash", "")

    attacker_details = build_details(
        a_hash, a_block, store,
        fallback_from=a_tx.get("from", ""), fallback_to=a_tx.get("to", ""),
        fallback_gas_price=a_tx.get("gasPrice"), fallback_tx_index=a_tx.get("transactionIndex"),
        fallback_status=a_tx.get("status"),
        extra_passthrough={"input_selector": a_tx.get("input_selector")},
    )
    # gasUsed already present directly in this dataset -> prefer it
    attacker_details["gasUsed"] = a_tx.get("gasUsed", attacker_details["gasUsed"])

    victim_details = build_details(
        v_hash, v_block, store,
        fallback_from=v_tx.get("from", ""), fallback_to=v_tx.get("to", ""),
        fallback_gas_price=v_tx.get("gasPrice"), fallback_tx_index=v_tx.get("transactionIndex"),
        fallback_status=v_tx.get("status"),
        extra_passthrough={"input_selector": v_tx.get("input_selector")},
    )
    victim_details["gasUsed"] = v_tx.get("gasUsed", victim_details["gasUsed"])

    return {
        "_id": None,
        "hash": a_hash,
        "label": LABELS["nft_mint_sniping"],
        "attacker": entry.get("attacker", ""),
        "victim": entry.get("victim", ""),
        "attackTx": a_hash,
        "victimTx": v_hash,
        "profitTx": None,
        "attacker_details": attacker_details,
        "victim_details": victim_details,
        "profits_details": [],
        "attacker_transactions": [],
        "outOfGas": None,
        "normal_transactions": [],
        "normal_tx_source_blocks": [],
        "normal_tx_sampling": {},
    }


def align_auction_overbid(entry: Dict, store: ZipBlockStore) -> Dict:
    a_tx = entry.get("attacker_tx", {})
    v_tx = entry.get("victim_tx", {})
    a_block = entry.get("block_number", 0)
    v_block = entry.get("victim_block", 0)

    a_hash = a_tx.get("hash", "")
    v_hash = v_tx.get("hash", "")
    attacker_addr = entry.get("attacker", "")
    victim_addr = entry.get("victim", "")
    auction_contract = entry.get("auction_contract", "")

    attacker_details = build_details(
        a_hash, a_block, store,
        fallback_from=attacker_addr, fallback_to=auction_contract,
        fallback_gas_price=a_tx.get("gas_price"), fallback_tx_index=a_tx.get("index"),
        fallback_value=a_tx.get("bid_value_wei"), fallback_status=a_tx.get("status"),
        fallback_nonce=a_tx.get("nonce"),
        extra_passthrough={
            "gas_price_gwei": a_tx.get("gas_price_gwei"),
            "bid_value_eth": a_tx.get("bid_value_eth"),
            "nft_contract": entry.get("nft_contract"),
            "noun_id": entry.get("noun_id"),
        },
    )
    # No NFT transfer happens at bid time -> empty token_transfers is correct, not a gap.
    attacker_details["token_transfers"] = []

    victim_details = build_details(
        v_hash, v_block, store,
        fallback_from=victim_addr, fallback_to=auction_contract,
        fallback_gas_price=v_tx.get("gas_price"), fallback_tx_index=v_tx.get("index"),
        fallback_value=v_tx.get("bid_value_wei"), fallback_status=v_tx.get("status"),
        fallback_nonce=v_tx.get("nonce"),
        extra_passthrough={
            "gas_price_gwei": v_tx.get("gas_price_gwei"),
            "bid_value_eth": v_tx.get("bid_value_eth"),
            "nft_contract": entry.get("nft_contract"),
            "noun_id": entry.get("noun_id"),
        },
    )
    victim_details["token_transfers"] = []

    return {
        "_id": None,
        "hash": a_hash,
        "label": LABELS["nft_auction_overbid"],
        "attacker": attacker_addr,
        "victim": victim_addr,
        "attackTx": a_hash,
        "victimTx": v_hash,
        "profitTx": None,
        "attacker_details": attacker_details,
        "victim_details": victim_details,
        "profits_details": [],
        "attacker_transactions": [],
        "outOfGas": None,
        "normal_transactions": [],
        "normal_tx_source_blocks": [],
        "normal_tx_sampling": {},
    }


ALIGNERS = {
    "nft_buy_displacement": align_buy_displacement,
    "nft_mint_sniping": align_mint_sniping,
    "nft_auction_overbid": align_auction_overbid,
}


# ============================================================
# MAIN
# ============================================================
def process_dataset(dataset_name: str) -> Dict:
    input_path = INPUT_FILES[dataset_name]
    zip_path, folder_prefix = ZIP_FOR_DATASET[dataset_name]
    aligner = ALIGNERS[dataset_name]

    stats = {"dataset": dataset_name, "total": 0, "cache_hits": 0, "cache_misses": 0}

    if not os.path.exists(input_path):
        print(f"[SKIP] {dataset_name}: input file not found at {input_path}")
        return stats

    with open(input_path, encoding="utf-8") as f:
        entries = json.load(f)

    store = ZipBlockStore(zip_path, folder_prefix)
    if store._zf is None:
        print(f"[WARN] {dataset_name}: zip not found at {zip_path} — proceeding with fallback fields only")

    aligned = []
    for entry in entries:
        result = aligner(entry, store)
        aligned.append(result)
        stats["total"] += 1
        # crude cache-hit signal: did we get a non-"0x" input for at least one side?
        if result["attacker_details"]["input"] != "0x" or result["victim_details"]["input"] != "0x":
            stats["cache_hits"] += 1
        else:
            stats["cache_misses"] += 1

    store.close()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"{dataset_name}_aligned.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(aligned, f, indent=2, default=str)

    stats["output_file"] = out_path
    print(f"[DONE] {dataset_name}: {stats['total']} entries -> {out_path} "
          f"(cache_hits={stats['cache_hits']}, cache_misses={stats['cache_misses']})")
    return stats


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_stats = []
    for name in ["nft_mint_sniping", "nft_buy_displacement", "nft_auction_overbid"]:
        all_stats.append(process_dataset(name))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for s in all_stats:
        print(json.dumps(s, indent=2))

    with open(os.path.join(OUTPUT_DIR, "alignment_run_stats.json"), "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)