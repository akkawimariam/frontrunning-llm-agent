"""
ABI calldata decode for NFT marketplace/mint txs — ported from Phase 9 mining pipeline.

Extracts (nft_contract, token_id) from reverted or log-less txs so live builder
can key victims the same way as successful attackers (transfer-log keyed).
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from typing import Any, Dict, Optional, Set

# Known NFT collections (mining pipeline scope + ArtBlocks)
NFT_COLLECTIONS: Set[str] = {
    "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",  # BAYC
    "0x60e4d786628fea6478f785a6d7e704777c86a7c6",  # MAYC
    "0xed5af388653567af2f388e6224dc7c4b3241c544",  # Azuki
    "0x49cf6f5d44e70224e2e23fdcdd2c053f30ada28b",  # CloneX
    "0x34d85c9cdeb23fa97cb08333b511ac86e1c4e258",  # Otherdeed
    "0xb7f7f6c52f2e2fdb1963eab30438024864c313f6",  # Wrapped CryptoPunks
    "0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270",  # ArtBlocks
}

ARTBLOCKS_COLLECTION = "0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270"

# Minter / sale router → canonical collection (ArtBlocks-style)
MINTER_TO_COLLECTION: Dict[str, str] = {
    "0x47e312d99c09ce61a866c83cbbbbed5a4b9d33e7": ARTBLOCKS_COLLECTION,
    "0x1dec9e52f1320f7deb29cbcd7b7d67f3df785142": ARTBLOCKS_COLLECTION,
    "0x934cdc04c434b8dbf3e1265f4f198d70566f7355": ARTBLOCKS_COLLECTION,
    "0xfc74fd0f2c7ead04f1e5e9fd82aef55620710d7c": ARTBLOCKS_COLLECTION,
    "0xd94c7060808f3c876824e57e685702f3834d2e13": ARTBLOCKS_COLLECTION,
    "0x0e8bd86663e3c2418900178e96e14c51b2859957": ARTBLOCKS_COLLECTION,
    "0xaa6ebab3bf3ce561305bd53e4bd3b3945920b176": ARTBLOCKS_COLLECTION,
    "0x32710950b014c2d29ea24f480dd02c7e4610663b": ARTBLOCKS_COLLECTION,
    "0xd219f61bb5a3ffdecb4362610977f1dab3930ee2": ARTBLOCKS_COLLECTION,
    "0xde14cf450d7b154cb6976ef033c59c6b4ca989bc": "0x60e4d786628fea6478f785a6d7e704777c86a7c6",  # MAYC minter alias
}

COLLECTIONS_WITH_TOKEN_ZERO: Set[str] = {
    "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",
    "0x60e4d786628fea6478f785a6d7e704777c86a7c6",
    "0xed5af388653567af2f388e6224dc7c4b3241c544",
    "0x49cf6f5d44e70224e2e23fdcdd2c053f30ada28b",
    "0x34d85c9cdeb23fa97cb08333b511ac86e1c4e258",
}

SEAPORT_SELECTORS: Set[str] = {"fb0f3ee1", "00000000", "e992b9b4", "efef39a1"}
LOOKSRARE_SELECTORS: Set[str] = {"4425c7e0"}
WYVERN_SELECTOR = "ab834bab"

MINT_FUNCTION_ABIS: Dict[str, Dict[str, Any]] = {
    "a0712d68": {"name": "mint", "token_id_offset": 0},
    "40c10f19": {"name": "mintTo", "token_id_offset": 32},
    "449a52f8": {"name": "claim", "token_id_offset": 0},
    "6a627842": {"name": "mint", "token_id_offset": None},
    "a723533e": {"name": "mintApe", "token_id_offset": 0},
    "4cfac8db": {"name": "mintMutants", "token_id_offset": 0},
    "ba91fbb0": {"name": "auctionMint", "token_id_offset": 0},
    "8dd26cb3": {"name": "allowlistMint", "token_id_offset": 0},
    "fa990769": {"name": "publicSaleMint", "token_id_offset": 0},
    "891407c0": {"name": "purchase_ab", "token_id_offset": None},
    "efef39a1": {"name": "purchase_ab_legacy", "token_id_offset": None},
}

ARTBLOCKS_MINT_SELECTORS: Set[str] = {"efef39a1", "891407c0"}


def _norm_addr(a: Any) -> Optional[str]:
    if not isinstance(a, str):
        return None
    s = a.strip().lower()
    if not s.startswith("0x"):
        s = "0x" + s
    return s if len(s) == 42 else None


def _selector(input_hex: str) -> Optional[str]:
    if not input_hex or input_hex == "0x":
        return None
    h = input_hex[2:] if input_hex.startswith("0x") else input_hex
    return h[:8].lower() if len(h) >= 8 else None


def _read_word_from_data(data: str, byte_offset: int) -> Optional[str]:
    char_start = 8 + byte_offset * 2
    char_end = char_start + 64
    if char_end > len(data):
        return None
    return data[char_start:char_end]


def resolve_collection(contract: Optional[str]) -> Optional[str]:
    """Map minter/router address to canonical NFT collection."""
    c = _norm_addr(contract)
    if not c:
        return None
    if c in NFT_COLLECTIONS:
        return c
    return MINTER_TO_COLLECTION.get(c, c)


def token_id_to_artblocks_project(token_id: int) -> Optional[int]:
    if token_id >= 1_000_000:
        return token_id // 1_000_000
    return None


def artblocks_project_asset_key(project_id: int) -> str:
    return f"{ARTBLOCKS_COLLECTION}:p{project_id}"


def _decode_artblocks_project_id_from_data(data: str) -> Optional[int]:
    if len(data) < 8 + 64:
        return None
    try:
        project_id = int(data[8:72], 16)
        if 0 <= project_id <= 1000:
            return project_id
    except ValueError:
        pass
    return None


def _decode_artblocks_mint(data: str, sel: str) -> Dict[str, Any]:
    """ArtBlocks purchase(projectId): token_id = projectId * 1_000_000 + invocation."""
    result: Dict[str, Any] = {
        "nft_contract": ARTBLOCKS_COLLECTION,
        "token_id": None,
        "artblocks_project_id": None,
        "function_name": MINT_FUNCTION_ABIS[sel]["name"],
    }
    project_id = _decode_artblocks_project_id_from_data(data)
    if project_id is None:
        return result
    result["artblocks_project_id"] = project_id
    inv_word = _read_word_from_data(data, 32)
    if inv_word:
        try:
            invocation = int(inv_word, 16)
            if 0 <= invocation < 1_000_000:
                result["token_id"] = project_id * 1_000_000 + invocation
        except ValueError:
            pass
    return result


def _decode_seaport_intent(data: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "nft_contract": None,
        "token_id": None,
        "function_name": "fulfillBasicOrder",
    }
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
        if candidate != zero:
            result["nft_contract"] = resolve_collection(candidate)
    tid_word = _read_word_from_data(data, tid_off)
    if tid_word:
        try:
            tid = int(tid_word, 16)
            nft = result.get("nft_contract")
            if tid > 0:
                result["token_id"] = tid
            elif tid == 0 and nft and nft in COLLECTIONS_WITH_TOKEN_ZERO:
                result["token_id"] = 0
        except ValueError:
            pass
    return result


def _decode_looksrare_intent(data: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "nft_contract": None,
        "token_id": None,
        "function_name": "executeTakerBid",
    }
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
        if candidate != zero:
            result["nft_contract"] = resolve_collection(candidate)
    return result


def _scan_wyvern_token_id(input_hex: str) -> Optional[int]:
    if not input_hex or len(input_hex) < 10:
        return None
    data = input_hex[2:] if input_hex.startswith("0x") else input_hex
    if len(data) < 8 or data[:8].lower() != WYVERN_SELECTOR:
        return None
    data_lower = data.lower()
    for sel in ("42842e0e", "23b872dd"):
        pos = 0
        while True:
            idx = data_lower.find(sel, pos)
            if idx == -1:
                break
            if idx % 8 == 0:
                tid_start = idx + 136
                tid_end = tid_start + 64
                if tid_end <= len(data):
                    try:
                        token_id = int(data[tid_start:tid_end], 16)
                        if 0 <= token_id <= 100_000_000:
                            return token_id
                    except ValueError:
                        pass
            pos = idx + 1
    return None


def _decode_wyvern_victim(tx: dict) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "nft_contract": None,
        "token_id": None,
        "function_name": "atomicMatch_",
    }
    input_hex = tx.get("input") or tx.get("calldata") or ""
    data = input_hex[2:] if input_hex.startswith("0x") else input_hex
    if len(data) < 8 + 320:
        return result
    try:
        addr_slot_start = 8 + (4 * 64)
        addr = "0x" + data[addr_slot_start + 24 : addr_slot_start + 64].lower()
        zero = "0x" + "0" * 40
        if addr != zero and len(addr) == 42:
            result["nft_contract"] = resolve_collection(addr)
    except Exception:
        pass
    scanned_id = _scan_wyvern_token_id(input_hex)
    if scanned_id is not None:
        result["token_id"] = scanned_id
    return result


def decode_calldata_intent(tx: dict) -> Dict[str, Any]:
    """Decode marketplace/mint calldata → nft_contract, token_id."""
    result: Dict[str, Any] = {"nft_contract": None, "token_id": None, "function_name": None}
    input_hex = tx.get("input") or tx.get("calldata") or "0x"
    if not input_hex or input_hex == "0x" or len(input_hex) < 10:
        return result
    sel = _selector(input_hex)
    data = input_hex[2:] if input_hex.startswith("0x") else input_hex
    if sel == WYVERN_SELECTOR:
        return _decode_wyvern_victim(tx)
    to_a = _norm_addr(tx.get("to"))
    to_coll = resolve_collection(to_a) if to_a else None
    if to_a and to_a in MINTER_TO_COLLECTION and sel in MINT_FUNCTION_ABIS:
        mint_abi = MINT_FUNCTION_ABIS[sel]
        coll = to_coll or MINTER_TO_COLLECTION[to_a]
        if coll == ARTBLOCKS_COLLECTION and sel in ARTBLOCKS_MINT_SELECTORS:
            decoded = _decode_artblocks_mint(data, sel or "")
            result.update(decoded)
            return result
        result["function_name"] = mint_abi["name"]
        result["nft_contract"] = coll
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
    if sel in SEAPORT_SELECTORS:
        return _decode_seaport_intent(data)
    if sel in LOOKSRARE_SELECTORS:
        return _decode_looksrare_intent(data)
    mint_abi = MINT_FUNCTION_ABIS.get(sel or "")
    if mint_abi:
        to_resolved = resolve_collection(_norm_addr(tx.get("to")))
        if to_resolved == ARTBLOCKS_COLLECTION and sel in ARTBLOCKS_MINT_SELECTORS:
            decoded = _decode_artblocks_mint(data, sel or "")
            result.update(decoded)
            return result
        result["function_name"] = mint_abi["name"]
        if to_resolved:
            result["nft_contract"] = to_resolved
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


def canonical_asset_key(contract: Optional[str], token_id: Optional[int]) -> Optional[str]:
    c = resolve_collection(contract)
    if not c:
        return None
    if token_id is not None:
        return f"{c}:{token_id}"
    return c
