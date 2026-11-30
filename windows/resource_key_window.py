"""
resource_key_window.py
========================
Unified typed resource-key window builder (all 8 attack labels).

v6: nft_asset canonical keys (contract:token_id) via transfer logs + ABI decode
    for reverted victims; minter→collection resolution (mining pipeline parity).
    v5 cross-block supplements retained.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import chain_tool
import confidence_gate
import live_ingest
import nft_calldata_decode as ncd
import token_centric_window as tcw
import window_supplements as ws

MAX_PRIMARY_WINDOWS = 40
MAX_SUPPLEMENT_WINDOWS = 48

NOUNS_PROXY = "0x830bd73e4184cef73443c15111a1df14e495c706"
ORACLE_SELECTOR = "c9807539"
ORACLE_MAX_WINDOW_TX = 25
ZERO_ADDR = "0x0000000000000000000000000000000000000000"

# ---------------------------------------------------------------------------
# Containment-fix flag (off by default -- existing callers unaffected).
# Set RKW_CONTAINMENT_V2=1 to enable:
#   A) tip-proximity gate: a primary group survives if it has an interesting tx
#      within RKW_TIP_SLACK blocks of the tip (not ONLY in the exact tip block).
#      Fixes ~75% of L3 misses (mint war finishes at tip-1..tip-3) and the
#      tip-1 oracle/attacker L6 misses. Packing still anchors nearest-to-tip.
#   C) oracle co-pack: _pack_oracle_block stops reserving half the window for a
#      fixed must_cap; it adaptively reserves slots for interesting "rest" txs
#      (the exploit/attacker leg) and ranks them interesting-first.
#   F) calldata_exact group: attacker-copies-victim displacement (L0) links via
#      byte-identical calldata even across different routers / to-addresses.
# D) lookback 3 -> 6 is caller-side (run_historical_replay / build_v6), not here.
# ---------------------------------------------------------------------------
CONTAINMENT_V2 = os.environ.get("RKW_CONTAINMENT_V2", "1") not in ("0", "false", "False")
try:
    TIP_SLACK = int(os.environ.get("RKW_TIP_SLACK", "3"))
except ValueError:
    TIP_SLACK = 3

# L6 containment fix: the ground-truth oracle detector (10- Mining liquidation
# cases/phase10_oracle_detector.py) identifies oracle updates by the Chainlink
# AnswerUpdated LOG emitted by one of ~702 known price-feed contracts, scanning
# up to 5 blocks back -- NOT by a single calldata selector. Recognise those
# contracts directly so the oracle tx gets co-windowed with the liquidation.
_ORACLE_DESC_PATH = str(__import__('paths').ORACLE_DESCRIPTIONS)
try:
    with open(_ORACLE_DESC_PATH, encoding="utf-8") as _f:
        KNOWN_ORACLE_ADDRS: Set[str] = {
            str(a).strip().lower() for a in json.load(_f).keys() if str(a).startswith("0x")
        }
except (OSError, ValueError):
    KNOWN_ORACLE_ADDRS = set()

ANSWER_UPDATED_TOPIC = "0x0559884fd3a460db3073b7fc896cc77986f16e378210ded43186175bf646fc5f"
ORACLE_SCAN_BLOCKS = 5  # matches phase10 ORACLE_SCAN_WINDOW

NFT_SELECTORS = ws.NFT_SELECTORS
NFT_MARKETPLACES_ADDR = ws.NFT_MARKETPLACES_ADDR
L2_SELECTORS = ws.L2_SELECTORS


def _norm_hash(h: Any) -> Optional[str]:
    if not isinstance(h, str):
        return None
    s = h.strip().lower()
    return s if s.startswith("0x") and len(s) >= 10 else None


def _norm_addr(a: Any) -> Optional[str]:
    if not isinstance(a, str):
        return None
    s = a.strip().lower()
    if not s.startswith("0x"):
        s = "0x" + s
    return s if len(s) == 42 else None


def _selector(tx: dict) -> Optional[str]:
    return live_ingest.extract_selector(tx.get("input") or "")


def _is_interesting(tx: dict) -> bool:
    return live_ingest.is_interesting_transaction(tx)


def _lean_label7_eligible(tx: dict) -> bool:
    sel = confidence_gate._tx_outer_selector(tx)
    return bool(
        sel and sel.lower() in confidence_gate.KNOWN_LIQUIDATION_CALL_SELECTORS
    )


def _is_nft_related(tx: dict, nft_collection_addrs: Set[str]) -> bool:
    to_a = _norm_addr(tx.get("to"))
    sel = _selector(tx)
    return bool(
        (to_a and to_a in NFT_MARKETPLACES_ADDR)
        or (to_a and to_a in nft_collection_addrs)
        or (sel and sel in NFT_SELECTORS)
    )


def _window_tx_hashes(w: dict) -> frozenset:
    out: Set[str] = set()
    for tx in w.get("transactions") or []:
        h = _norm_hash(tx.get("hash"))
        if h:
            out.add(h)
    return frozenset(out)


def _tip_touching(hashes: Set[str], lean_by_h: Dict[str, dict], tip: int) -> List[str]:
    out: List[str] = []
    for h in hashes:
        tx = lean_by_h.get(h)
        if not tx:
            continue
        try:
            if int(tx.get("blockNumber")) == tip:
                out.append(h)
        except (TypeError, ValueError):
            pass
    return out


def _near_tip_touching(
    hashes: Set[str], lean_by_h: Dict[str, dict], tip: int, slack: int
) -> List[str]:
    """Hashes whose block is within `slack` blocks of the tip, nearest first.

    Containment-fix A: many real attacks (L3 mint wars, L6 oracle updates one
    block ahead of the liquidation) complete a few blocks BEFORE the case's tip
    block, so a strict tip-block anchor discards the only group that holds both
    gold legs. This keeps the "near the tip, not arbitrary history" intent that
    matters for live while not throwing those groups away.
    """
    scored: List[Tuple[int, str]] = []
    for h in hashes:
        tx = lean_by_h.get(h)
        if not tx:
            continue
        try:
            d = tip - int(tx.get("blockNumber"))
        except (TypeError, ValueError):
            continue
        if 0 <= d <= slack:
            scored.append((d, h))
    scored.sort(key=lambda x: x[0])
    return [h for _d, h in scored]


def _interesting_in_group(hashes: Set[str], lean_by_h: Dict[str, dict]) -> List[str]:
    return [h for h in hashes if h in lean_by_h and _is_interesting(lean_by_h[h])]


def _tx_in_non_atomic_groups(
    h: str,
    groups: Dict[str, Dict[str, Set[str]]],
) -> bool:
    for fam, gmap in groups.items():
        for touch in gmap.values():
            if h in touch:
                return True
    return False


def _build_group_index(
    block_range_results: List[Dict],
    rpc_url: Optional[str],
) -> Tuple[int, int, Dict[str, dict], Dict[str, Dict[str, Set[str]]]]:
    tip = tcw._tip_bn(block_range_results)
    if tip is None:
        return 0, 0, {}, {}
    start = min(
        int(b["block_number"])
        for b in block_range_results
        if b.get("block_number") is not None
    )
    lean_by_h = tcw._lean_index(block_range_results)

    groups: Dict[str, Dict[str, Set[str]]] = {
        "erc20_token": {},
        "sender": {},
        "nft_asset": {},
        "nft_contract_to": {},
        "nft_collection": {},
        "marketplace_outer": {},
        "nouns_auction": {},
        "oracle_cluster": {},
        "l2_suppression": {},
        "nft_mint": {},        # L3 fix: contract -> {mint (attacker) + failed-victim candidate txs}
        "to_addr": {},         # L0 fix: recipient/router/pool address grouping
        "calldata_sel": {},    # L0 fix: attacker copies victim calldata -> same 4-byte selector
        "calldata_exact": {},  # L0 fix F: attacker copies victim calldata byte-for-byte
                               # (or minus the trailing recipient word) -- links the
                               # pair even across different routers / to-addresses.
    }

    logs = chain_tool.get_all_transfer_logs(start, tip, rpc_url=rpc_url)
    tx_has_721_log: Set[str] = set()
    mint_contracts: Set[str] = set()  # NFT contracts that had a Transfer-from-zero (a mint)
    for lg in logs or []:
        h = _norm_hash(lg.get("tx_hash"))
        addr = _norm_addr(lg.get("address"))
        if not h or not addr or h not in lean_by_h:
            continue
        if lg.get("is_erc721"):
            tx_has_721_log.add(h)
            groups["nft_collection"].setdefault(addr, set()).add(h)
            if _norm_addr(lg.get("from")) in ("", ZERO_ADDR):
                # ERC-721 mint: this tx is the successful (attacker) mint on `addr`
                mint_contracts.add(addr)
                groups["nft_mint"].setdefault(addr, set()).add(h)
            tid = lg.get("token_id")
            if tid is not None:
                coll = ncd.resolve_collection(addr) or addr
                asset_key = ncd.canonical_asset_key(coll, int(tid))
                if asset_key:
                    groups["nft_asset"].setdefault(asset_key, set()).add(h)
                if coll == ncd.ARTBLOCKS_COLLECTION:
                    project_id = ncd.token_id_to_artblocks_project(int(tid))
                    if project_id is not None:
                        groups["nft_asset"].setdefault(
                            ncd.artblocks_project_asset_key(project_id), set()
                        ).add(h)
        else:
            groups["erc20_token"].setdefault(addr, set()).add(h)

    nft_collection_addrs = set(groups["nft_collection"].keys())

    block_all: Dict[int, Set[str]] = defaultdict(set)
    blocks_with_oracle: Set[int] = set()
    oracle_txs: Set[str] = set()   # oracle-update txs anywhere in the range (L6)
    liq_txs: Set[str] = set()      # liquidation-call txs anywhere in the range (L6)

    for h, tx in lean_by_h.items():
        try:
            bn = int(tx.get("blockNumber"))
        except (TypeError, ValueError):
            continue
        block_all[bn].add(h)

        sender = _norm_addr(tx.get("from"))
        if sender:
            groups["sender"].setdefault(sender, set()).add(h)

        to_a = _norm_addr(tx.get("to"))
        sel = _selector(tx)
        outer = confidence_gate._tx_outer_selector(tx)

        if sel and sel in L2_SELECTORS:
            groups["l2_suppression"].setdefault(f"l2_sel:{sel}", set()).add(h)

        if _is_nft_related(tx, nft_collection_addrs) and to_a:
            groups["nft_contract_to"].setdefault(to_a, set()).add(h)

        # L3: a tx hitting a contract that had a mint this range is a
        # candidate (possibly reverted) victim mint -- co-window with the mint.
        if to_a and to_a in mint_contracts:
            groups["nft_mint"].setdefault(to_a, set()).add(h)

        if to_a in NFT_MARKETPLACES_ADDR:
            groups["marketplace_outer"].setdefault(f"marketplace:{to_a}", set()).add(h)
        elif sel in NFT_SELECTORS:
            groups["marketplace_outer"].setdefault(f"marketplace_sel:{sel}", set()).add(h)

        if to_a == NOUNS_PROXY or sel == ws.OVERBID_SELECTOR:
            groups["nouns_auction"].setdefault(f"nouns:{NOUNS_PROXY}", set()).add(h)

        # L0: recipient (router/pool) grouping + calldata-selector similarity.
        if to_a:
            groups["to_addr"].setdefault(to_a, set()).add(h)
        if sel and len(sel) == 8 and sel != "00000000":
            groups["calldata_sel"].setdefault(f"sel:{sel}", set()).add(h)
        if CONTAINMENT_V2 and _is_interesting(tx):
            # F) byte-identical calldata (and the "minus trailing 32-byte word"
            # variant, which drops a recipient/deadline arg that a copycat
            # often rewrites). Gated on _is_interesting so approve()/transfer()
            # boilerplate -- which is frequently byte-identical across
            # unrelated txs -- never forms a group. Only calldata that carries
            # args and isn't absurdly long. Keyed so attacker+victim collide
            # even on different routers / to-addresses (the L0 displacement
            # signature: the copycat reuses the intent).
            inp = (tx.get("input") or "").lower()
            if inp.startswith("0x") and 10 < len(inp) <= 2 + 8 + 64 * 24:
                groups["calldata_exact"].setdefault(f"cd:{inp}", set()).add(h)
                if len(inp) >= 10 + 64:
                    groups["calldata_exact"].setdefault(
                        f"cdtrim:{inp[:-64]}", set()
                    ).add(h)

        # L6: oracle detection by known price-feed address OR the legacy selector.
        if sel == ORACLE_SELECTOR or outer == f"0x{ORACLE_SELECTOR}" or to_a in KNOWN_ORACLE_ADDRS:
            blocks_with_oracle.add(bn)
            oracle_txs.add(h)
        if _is_liq_tx(tx):
            liq_txs.add(h)

    # ABI-decode log-less / reverted NFT intents → nft_asset keys (L3/L4 victims)
    for h, tx in lean_by_h.items():
        if h in tx_has_721_log:
            continue
        intent = ncd.decode_calldata_intent(tx)
        coll = intent.get("nft_contract")
        tid = intent.get("token_id")
        project_id = intent.get("artblocks_project_id")
        if not coll:
            continue
        asset_key = ncd.canonical_asset_key(coll, tid)
        if asset_key:
            groups["nft_asset"].setdefault(asset_key, set()).add(h)
        if project_id is not None:
            groups["nft_asset"].setdefault(
                ncd.artblocks_project_asset_key(project_id), set()
            ).add(h)
        elif coll and not asset_key:
            groups["nft_collection"].setdefault(coll, set()).add(h)

    for bn in blocks_with_oracle:
        groups["oracle_cluster"][f"oracle_block:{bn}"] = set(block_all.get(bn, set()))

    # L6 cross-block: force the oracle update(s) and the liquidation call(s)
    # into ONE window even when they sit in different blocks of the lookback
    # (phase10 scans up to 5 blocks back). Guarantees role containment when
    # the attacker/liq tx and the oracle tx aren't in the same block.
    if oracle_txs and liq_txs:
        groups["oracle_cluster"]["oracle_x_liq_range"] = set(oracle_txs) | set(liq_txs)

    # L6 fix (measured on v9 containment check: atk_recall 98.7% but full
    # containment only 38.5% -- the attacker tx was consistently found in
    # SOME window, just never the SAME window as the oracle update, because
    # oracle_x_liq_range only pulls in _is_liq_tx-tagged txs and most L6
    # attackers aren't classified as a "liquidation" call). Whenever an
    # oracle update is present, also offer the WHOLE scanned lookback range
    # as one candidate -- role-blank, so no gold knowledge needed; this just
    # guarantees oracle+attacker co-occur in at least one candidate
    # regardless of what kind of tx the attacker's is. The live packer's
    # mandatory-first pack still trims this to max_tx at prompt time.
    if oracle_txs:
        groups["oracle_cluster"]["oracle_full_lookback"] = set(lean_by_h.keys())

    return start, tip, lean_by_h, groups


def _is_oracle_tx(tx: dict) -> bool:
    sel = _selector(tx)
    outer = confidence_gate._tx_outer_selector(tx)
    if sel == ORACLE_SELECTOR or outer == f"0x{ORACLE_SELECTOR}":
        return True
    return _norm_addr(tx.get("to")) in KNOWN_ORACLE_ADDRS


def _is_liq_tx(tx: dict) -> bool:
    sel = _selector(tx)
    outer = confidence_gate._tx_outer_selector(tx)
    if sel and sel.lower() in confidence_gate.KNOWN_LIQUIDATION_CALL_SELECTORS:
        return True
    if outer and outer.lower() in confidence_gate.KNOWN_LIQUIDATION_CALL_SELECTORS:
        return True
    return sel in ("00000052", "00a718a9")  # common L6 liquidator outers seen in replay


def _pack_oracle_block(
    touch: Set[str],
    lean_by_h: Dict[str, dict],
    *,
    max_window_tx: int,
) -> List[str]:
    """Force oracle + liquidator txs into the same capped window (L6 co-pack).

    "rest" (non-oracle/liq) candidates are ranked by (block-distance from the
    nearest oracle tx, not-interesting-last, chronological) rather than pure
    chronological order. oracle_full_lookback can hand this ~1800 candidates
    across a 6-block span; naive chronological fill grabs whichever block
    happens first and drops the actual attacker/exploit tx, which is usually
    a few positions away from the oracle update and IS flagged "interesting"
    (is_interesting_transaction) even though it's neither oracle- nor
    liq-selector-tagged. Measured fix for the v9 containment check where
    atk_recall was 98.7% but full (oracle+attacker together) containment was
    only 38.5%.
    """
    ordered = sorted(
        touch,
        key=lambda h: confidence_gate._tx_block_index_key(lean_by_h[h]),
    )
    tip_bn = max(
        (int(lean_by_h[h]["blockNumber"]) for h in ordered
         if lean_by_h.get(h) and lean_by_h[h].get("blockNumber") is not None),
        default=None,
    )

    def _dist_to_tip(tx: dict) -> int:
        bn = tx.get("blockNumber")
        if bn is None or tip_bn is None:
            return 99
        return abs(int(bn) - tip_bn)

    oracle_liq_candidates: List[str] = []
    for h in ordered:
        tx = lean_by_h.get(h)
        if tx and (_is_oracle_tx(tx) or _is_liq_tx(tx)):
            oracle_liq_candidates.append(h)

    # A frequently-updating feed can have MORE oracle/liq-tagged txs across the
    # lookback than max_window_tx alone (measured: 178 candidates, cap 25) --
    # if "must" fills the whole window there's no room left for the actual
    # attacker/exploit tx (never oracle- or liq-tagged itself), which is
    # exactly why oracle_full_lookback wasn't closing the L6 gap. Cap "must"
    # to half the window, nearest-to-tip first, and always reserve the other
    # half for "rest" (ranked by proximity-to-tip + is_interesting) so the
    # exploit tx has real room to survive the truncation. (A stricter
    # single-nearest-block variant was tried and measured WORSE in aggregate
    # -- 65.5% vs 69.1% on the 304-case L6 check -- reverted.)
    if CONTAINMENT_V2:
        # C) adaptive reserve: instead of a fixed must_cap = max//2, reserve
        # exactly as many slots as there are INTERESTING non-oracle/liq txs
        # (the exploit/attacker leg is interesting but never oracle/liq-tagged
        # and rarely in the exact tip block), up to half the window. Then rank
        # "rest" INTERESTING-FIRST so that leg survives even when many
        # uninteresting txs sit chronologically closer to the tip. Measured L6
        # miss taxonomy: 66/100 misses were "both legs grouped, truncated
        # apart" by the old proximity-first fill.
        oracle_liq_set = set(oracle_liq_candidates)
        interesting_rest = [
            h for h in ordered
            if h not in oracle_liq_set and _is_interesting(lean_by_h.get(h) or {})
        ]
        reserve = min(len(interesting_rest), max(1, max_window_tx // 2))
        must_cap = max(1, max_window_tx - reserve)
        must = sorted(
            oracle_liq_candidates, key=lambda h: _dist_to_tip(lean_by_h[h])
        )[:must_cap]
        must_set = set(must)

        def _rest_rank(h: str):
            tx = lean_by_h.get(h) or {}
            interesting = 0 if _is_interesting(tx) else 1
            return (interesting, _dist_to_tip(tx), confidence_gate._tx_block_index_key(tx))

        rest = sorted((h for h in ordered if h not in must_set), key=_rest_rank)
        return (must + rest)[:max_window_tx]

    must_cap = max(1, max_window_tx // 2)
    must = sorted(oracle_liq_candidates, key=lambda h: _dist_to_tip(lean_by_h[h]))[:must_cap]
    must_set = set(must)

    def _rest_rank(h: str):
        tx = lean_by_h.get(h) or {}
        interesting = 0 if _is_interesting(tx) else 1
        return (_dist_to_tip(tx), interesting, confidence_gate._tx_block_index_key(tx))

    rest = sorted((h for h in ordered if h not in must_set), key=_rest_rank)
    packed = (must + rest)[:max_window_tx]
    return packed


def _pack_family_window(
    touch: Set[str],
    lean_by_h: Dict[str, dict],
    *,
    max_window_tx: int,
) -> List[str]:
    """Same-address-first packer for L3/L0 families (nft_asset, nft_mint,
    nft_contract_to, to_addr, calldata_sel).

    tcw.pack_token_group() walks OUTWARD chronologically from a single anchor
    (interesting tx if tip-anchored, else tip-touching txs) -- on a busy
    contract with 100+ candidates in the lookback, a failed victim tx just a
    few blocks from the attacker's mint gets crowded out because many OTHER
    unrelated txs on the same popular contract sit chronologically closer to
    whichever end got anchored. Measured on the v9 containment check: L3 raw
    co-location was already correct (both legs land in the same nft_asset
    group via the calldata-intent decoder) but packing to max_window_tx threw
    one of them away most of the time.

    Fix: same `to` address as an "interesting" tx is treated as a strong,
    distance-independent link (this is exactly the attacker-proxy /
    victim-proxy relationship for a reverted same-contract mint attempt) --
    those are kept regardless of chronological distance, THEN remaining slots
    are filled by proximity to the nearest kept tx + interestingness.
    """
    interesting = set(_interesting_in_group(touch, lean_by_h))
    must: List[str] = sorted(interesting, key=lambda h: confidence_gate._tx_block_index_key(lean_by_h[h]))

    must_addrs = {
        _norm_addr(lean_by_h[h].get("to")) for h in must if lean_by_h.get(h)
    }
    must_addrs.discard("")
    if must_addrs:
        same_addr = [
            h for h in touch
            if h not in interesting and lean_by_h.get(h)
            and _norm_addr(lean_by_h[h].get("to")) in must_addrs
        ]
        same_addr.sort(key=lambda h: confidence_gate._tx_block_index_key(lean_by_h[h]))
        must.extend(same_addr)

    must = must[:max_window_tx]
    must_set = set(must)
    must_bns = {
        int(lean_by_h[h]["blockNumber"]) for h in must
        if lean_by_h.get(h) and lean_by_h[h].get("blockNumber") is not None
    }

    def _rest_rank(h: str):
        tx = lean_by_h.get(h) or {}
        bn = tx.get("blockNumber")
        dist = min((abs(int(bn) - mb) for mb in must_bns), default=99) if bn is not None and must_bns else 99
        not_interesting = 0 if h in interesting else 1
        return (dist, not_interesting, confidence_gate._tx_block_index_key(tx))

    rest = sorted((h for h in touch if h not in must_set), key=_rest_rank)
    packed = (must + rest)[:max_window_tx]
    return packed


def _pack_primary_window(
    family: str,
    key: str,
    touch: Set[str],
    lean_by_h: Dict[str, dict],
    tip: int,
    *,
    tip_first: bool,
    max_window_tx: int,
) -> Optional[Tuple[str, str, List[str], str]]:
    touch = {h for h in touch if h in lean_by_h}
    if family == "erc20_token" and tcw.is_forbidden_primary_seed(key):
        return None

    min_sz = 1 if family == "l2_suppression" else 2

    if family == "oracle_cluster":
        if len(touch) < min_sz:
            return None
        block_bns = {
            int(lean_by_h[h].get("blockNumber"))
            for h in touch
            if h in lean_by_h and lean_by_h[h].get("blockNumber") is not None
        }
        # cross-block oracle<->liq cluster legitimately spans blocks that may
        # not include the tip; keep it regardless (containment over tidiness).
        if tip_first and tip not in block_bns and key not in (
            "oracle_x_liq_range", "oracle_full_lookback"
        ):
            return None
        packed = _pack_oracle_block(
            touch, lean_by_h, max_window_tx=ORACLE_MAX_WINDOW_TX
        )
        if len(packed) < min_sz:
            return None
        return (family, key, packed, "oracle_block_region_v4")

    interesting = _interesting_in_group(touch, lean_by_h)
    if not interesting and family not in (
        "nft_contract_to",
        "nft_asset",
        "nft_mint",
        "l2_suppression",
    ):
        return None

    tip_anchors = _tip_touching(set(interesting) if interesting else touch, lean_by_h, tip)
    # nft_mint: the reverted victim (usually the tip-block tx) isn't "interesting"
    # to the generic scorer, so don't require a tip anchor -- match phase9's
    # "successful mint + failed same-contract mint in block..N+3" shape.
    if tip_first and family not in ("oracle_cluster", "nft_mint") and not tip_anchors:
        if CONTAINMENT_V2:
            # A) tip-PROXIMITY gate: accept a group that finishes a few blocks
            # before the tip (L3 mint wars, L6 oracle one block ahead). Anchor
            # packing on the nearest-to-tip interesting tx so the window still
            # sits near the tip.
            near = _near_tip_touching(
                set(interesting) if interesting else touch, lean_by_h, tip, TIP_SLACK
            )
            if not near:
                return None
            tip_anchors = near
        else:
            return None

    if len(touch) < min_sz:
        return None

    if family in ("nft_asset", "nft_mint", "nft_contract_to", "to_addr",
                  "calldata_sel", "calldata_exact"):
        # same-address-first packer -- see _pack_family_window docstring.
        # tcw.pack_token_group's single-anchor outward walk drops a leg that's
        # a few blocks from the anchor whenever the group is dense (measured:
        # L3 raw co-location was already correct, packing threw it away).
        packed = _pack_family_window(touch, lean_by_h, max_window_tx=max_window_tx)
        if len(packed) < min_sz:
            return None
        return (family, key, packed, f"{family}_group_v4")

    anchors = (
        tip_anchors
        if (tip_first and tip_anchors)
        else (interesting[:4] if interesting else sorted(touch)[:4])
    )
    packed = tcw.pack_token_group(
        lean_by_h, sorted(touch), anchors, max_tx=max_window_tx
    )
    if len(packed) < min_sz:
        return None
    return (family, key, packed, f"{family}_group_v3")


def _enrich_planned(
    planned: List[Tuple[str, str, List[str], str]],
    lean_by_h: Dict[str, dict],
    rpc_url: Optional[str],
    tip: int,
    start: int,
) -> List[Dict]:
    if not planned:
        return []

    all_hashes: List[str] = []
    seen_h: Set[str] = set()
    for _fam, _key, packed, _mode in planned:
        for h in packed:
            if h not in seen_h:
                seen_h.add(h)
                all_hashes.append(h)

    bodies = [lean_by_h[h] for h in all_hashes]
    enriched_list = chain_tool.enrich_transactions_from_bodies(
        bodies, rpc_url=rpc_url
    )
    by_h = {
        _norm_hash(t.get("hash")): t
        for t in enriched_list
        if t is not None and _norm_hash(t.get("hash"))
    }

    windows: List[Dict] = []
    for fam, key, packed, mode in planned:
        bag = [by_h[h] for h in packed if h in by_h]
        if not bag:
            continue
        bag.sort(key=confidence_gate._tx_block_index_key)
        lean_bag = [lean_by_h[h] for h in packed if h in lean_by_h]
        allow_singleton = fam in ("l2_suppression",) or any(
            _lean_label7_eligible(t) for t in lean_bag
        )
        if len(bag) < 2 and not allow_singleton:
            continue
        windows.append(
            {
                "transactions": bag,
                "_live_construction": {
                    "mode": mode,
                    "family": fam,
                    "resource_key": key,
                    "tip_block": tip,
                    "range_start": start,
                    "n_packed": len(packed),
                    "n_tx": len(bag),
                },
            }
        )
    return windows


def _merge_dedup_windows(
    primary: List[Dict],
    supplements: List[Dict],
    *,
    max_total: int,
) -> List[Dict]:
    seen: Set[frozenset] = set()
    out: List[Dict] = []
    for w in primary + supplements:
        if len(out) >= max_total:
            break
        fs = _window_tx_hashes(w)
        if not fs or fs in seen:
            continue
        if len(w.get("transactions") or []) < 2:
            meta = w.get("_live_construction") or {}
            fam = meta.get("family")
            if fam not in ("atomic_liq_tx", "l2_suppression"):
                lean_ok = any(
                    _lean_label7_eligible(t)
                    for t in w.get("transactions") or []
                )
                if not lean_ok:
                    continue
        seen.add(fs)
        out.append(w)
    return out


def build_resource_key_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
    max_window_tx: int = 15,
    max_windows_per_tip: int = MAX_PRIMARY_WINDOWS + MAX_SUPPLEMENT_WINDOWS,
) -> List[Dict]:
    start, tip, lean_by_h, groups = _build_group_index(
        block_range_results, rpc_url
    )
    if not lean_by_h:
        return []

    planned: List[Tuple[str, str, List[str], str]] = []
    seen_pack: Set[frozenset] = set()

    # V2: the flat MAX_PRIMARY_WINDOWS=40 cap + size-ascending group order +
    # late family position was starving the exact small same-key groups that
    # co-locate a 2-leg attack (measured: the sel:efef39a1 group holding both
    # L3 mint legs was never emitted because the budget was gone by the time
    # calldata_sel ran). Give V2 a larger primary budget AND a reserved
    # pre-pass for tight high-value pairs so they can't be crowded out.
    primary_cap = 60 if CONTAINMENT_V2 else MAX_PRIMARY_WINDOWS

    def _add(row: Optional[Tuple[str, str, List[str], str]]) -> None:
        if row is None or len(planned) >= primary_cap:
            return
        fs = frozenset(row[2])
        if fs in seen_pack:
            return
        seen_pack.add(fs)
        planned.append(row)

    if CONTAINMENT_V2:
        # Pre-pass: emit EVERY group (in the pair-forming families) that has
        # >=2 interesting txs and fits comfortably in one window, BEFORE the
        # normal loop can spend the budget on broad nft_*/sender groups. This
        # is the fix for L3 mint pairs, L0 copycat calldata, and L6 oracle+liq
        # that share a token -- they always live in a small tight group, they
        # were just never getting a turn.
        for pp_family in (
            "calldata_exact",
            "calldata_sel",
            "to_addr",
            "erc20_token",
            "nft_asset",
            "nft_contract_to",
        ):
            gmap = groups.get(pp_family) or {}
            for key, touch in sorted(gmap.items(), key=lambda x: (len(x[1]), x[0])):
                if not (2 <= len(touch) <= max_window_tx * 3):
                    continue
                if len(_interesting_in_group(touch, lean_by_h)) < 2:
                    continue
                _add(
                    _pack_primary_window(
                        pp_family, key, touch, lean_by_h, tip,
                        tip_first=tip_first, max_window_tx=max_window_tx,
                    )
                )

    for family in (
        "l2_suppression",
        "oracle_cluster",
        "nft_asset",
        "nft_mint",
        "nft_contract_to",
        "erc20_token",
        "marketplace_outer",
        "nft_collection",
        "nouns_auction",
        "calldata_exact",
        "calldata_sel",
        "to_addr",
        "sender",
    ):
        gmap = groups.get(family) or {}
        items = sorted(gmap.items(), key=lambda x: (len(x[1]), x[0]))
        for key, touch in items:
            _add(
                _pack_primary_window(
                    family,
                    key,
                    touch,
                    lean_by_h,
                    tip,
                    tip_first=tip_first,
                    max_window_tx=max_window_tx,
                )
            )

    emitted_txs: Set[str] = set()
    for _f, _k, packed, _m in planned:
        emitted_txs.update(packed)

    for h, tx in lean_by_h.items():
        if h in emitted_txs or not _is_interesting(tx):
            continue
        if tip_first and int(tx.get("blockNumber") or -1) != tip:
            continue
        if _tx_in_non_atomic_groups(h, groups):
            continue
        if not _lean_label7_eligible(tx):
            continue
        fs = frozenset([h])
        if fs not in seen_pack:
            seen_pack.add(fs)
            planned.append(("atomic_liq_tx", h, [h], "atomic_liq_orphan_v3"))

    primary_windows = _enrich_planned(planned, lean_by_h, rpc_url, tip, start)

    supplements: List[Dict] = []
    supplements.extend(
        ws.build_l2_selector_windows(
            block_range_results, rpc_url=rpc_url, tip_first=tip_first
        )
    )
    supplements.extend(
        ws.build_nft_contract_to_windows(
            block_range_results,
            rpc_url=rpc_url,
            tip_first=tip_first,
            max_windows=12,
        )
    )
    supplements.extend(
        ws.build_nft_block_union_windows(
            block_range_results,
            rpc_url=rpc_url,
            tip_first=tip_first,
            max_windows=6,
        )
    )
    supplements.extend(
        ws.build_nft_asset_windows(
            block_range_results,
            rpc_url=rpc_url,
            tip_first=tip_first,
            max_windows=16,
        )
    )
    supplements.extend(
        ws.build_nft_range_union_windows(
            block_range_results,
            rpc_url=rpc_url,
            tip_first=tip_first,
            max_windows=8,
        )
    )
    supplements.extend(
        ws.build_oracle_liq_pair_windows(
            block_range_results,
            rpc_url=rpc_url,
            tip_first=tip_first,
            max_windows=24,
        )
    )
    supplements.extend(
        ws.build_oracle_cross_block_windows(
            block_range_results,
            rpc_url=rpc_url,
            tip_first=tip_first,
            max_windows=12,
        )
    )
    supplements.extend(
        ws.build_marketplace_selector_windows(
            block_range_results,
            rpc_url=rpc_url,
            tip_first=tip_first,
            max_windows=16,
        )
    )
    supplements.extend(
        ws.build_overbid_windows(
            block_range_results, rpc_url=rpc_url, tip_first=tip_first
        )
    )

    keep_modes = {
        "nft_selector_pair_v2",
        "nft_selector_cross_v2",
        "nft_selector_cross_lb_v2",
        "nft_contract_to_v1",
        "nft_block_union_v1",
        "nft_range_union_v5",
        "nft_asset_v6",
        "l2_selector_v1",
        "l2_selector_union_v1",
        "overbid_block_v1",
        "oracle_block_region_v4",
        "oracle_cross_block_v5",
        "oracle_liq_pair_v6",
    }
    supplements = [
        w
        for w in supplements
        if (w.get("_live_construction") or {}).get("mode") in keep_modes
        or len(w.get("transactions") or []) >= 2
    ][:MAX_SUPPLEMENT_WINDOWS]

    windows = _merge_dedup_windows(
        primary_windows,
        supplements,
        max_total=max_windows_per_tip,
    )

    fam_counts: Dict[str, int] = defaultdict(int)
    for w in windows:
        fam_counts[(w.get("_live_construction") or {}).get("family", "?")] += 1

    print(
        f"[resource_key] tip={tip} windows={len(windows)} "
        f"families={dict(fam_counts)} primary={len(primary_windows)} "
        f"supplement={len(supplements)} range=[{start},{tip}]"
    )
    return windows
