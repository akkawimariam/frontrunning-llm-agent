"""
event_anchored_window.py
========================
Event-anchored, receipt-aware window builder -- mirrors the ground-truth
mining pipelines in "1- Mining NFT cases" and "2- Mining liquidation cases"
(Phase 1 event scan -> Phase 2 fetch + receipts -> Phase 3 pair within N..N+3
using status==0 as the failed-victim signal).

Why this exists
---------------
The generic resource_key packer is structurally blind to the one signal that
separates a real attack pair from dozens of look-alike transactions: the
victim's transaction FAILED (receipt status == 0). On a hot mint contract the
attacker + victim are 2 of ~100 identical `to+selector` txs; only the revert
tells them apart, and the resource_key grouping stage never fetches receipts.

RPC cost
--------
Uses eth_getBlockReceipts -- ONE call per block returns every receipt (status
+ logs). A 6-block window + 5 blocks back for the oracle scan = ~11 calls per
tip, cached. That is cheaper than the resource_key path's per-window enrich.

Method
------
1. Pull all receipts for [start-5, tip] -> status_by_hash + logs (Transfer,
   AnswerUpdated, LiquidationCall) with no extra getLogs calls.
2. Group window txs by resource key: (to_addr, selector) and
   (nft_contract, token_id from a Transfer log).
3. For every group with >=1 success AND >=1 failure, emit a TIGHT window per
   (successful attacker, failed victim) pair within VICTIM_SPAN blocks
   (+ small proximity pad). Exactly phase9's pairing.
4. Liquidation tx -> pair with any AnswerUpdated oracle tx in the 5 blocks
   back (phase10).

Merged with resource_key windows by the caller, so L1/L2/L5/L7 are untouched.
Contract: build_event_anchored_windows(block_range_results, rpc_url, *,
tip_first, max_window_tx) -> list[window]  -- NO answer/roles parameter.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import chain_tool
import live_ingest

ZERO_ADDR = "0x0000000000000000000000000000000000000000"

TRANSFER_TOPIC0       = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
AAVE_V1_LIQ_TOPIC     = "0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237"
AAVE_V2_LIQ_TOPIC     = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"
COMPOUND_V2_LIQ_TOPIC = "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"
LIQ_TOPICS = {AAVE_V1_LIQ_TOPIC, AAVE_V2_LIQ_TOPIC, COMPOUND_V2_LIQ_TOPIC}
ANSWER_UPDATED_TOPIC  = "0x0559884fd3a460db3073b7fc896cc77986f16e378210ded43186175bf646fc5f"

ORACLE_SCAN_BACK    = 5
VICTIM_SPAN_BLOCKS  = 3

# WETH / stables / ETH -- almost every DeFi tx touches these, useless as a
# grouping key. (token_centric_window uses the same denylist.)
BASE_TOKENS = {
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",  # WETH
    "0xdac17f958d2ee523a2206206994597c13d831ec7",  # USDT
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",  # USDC
    "0x6b175474e89094c44da98b954eedeac495271d0f",  # DAI
    "0x0000000000000000000000000000000000000000",
    "0xeth", "eth",
}
MAX_VICTIMS_PER_GROUP = 20    # a mega-mint can have ~10 real failed victims
MAX_GROUP_TXS       = 800     # block-receipts made group size an RPC non-issue
MAX_WINDOWS_PER_TIP = 150
MIN_WINDOW_TX = 2

# ---- L0 displacement: gas-clone signature (measured on 60 gold L0 pairs) ----
#   attacker before victim 100% | attacker gasPrice >= victim 100% |
#   gas ratio 1-3x 95% (often byte-identical) | victim REVERTS 82% |
#   same block 73% | NO shared router/token/pool (all 0%).
# So: for each reverted tx V, the attacker is the preceding tx whose gasPrice
# is CLOSEST to V's (a near-clone that outbid by an epsilon). Rank preceding
# higher-gas txs by |gas(A)-gas(V)| asc; validation: true attacker top-8 for
# ~30% of currently-missed cases (recovers L0 ~42% -> ~57%).
GASCLONE_XBLOCK      = 2      # victim block b -> attacker in [b-2, b]
GASCLONE_TOPK        = 8      # candidate attackers per victim
GASCLONE_PAD         = 3      # idx-neighbour pad around the victim
GASCLONE_MAX_WINDOWS = 45     # per-tip budget for this family
GASCLONE_NONREVERT_RATIO = 1.02  # non-reverting victim: only if gas match <=2%

_BLOCK_RECEIPT_CACHE: "OrderedDict[int, Dict[str, dict]]" = None  # type: ignore

# ---- swap-pool family (live feedback-loop cycle 2, 9 Oct 2026). OFF by default so training / replay windows are
# unchanged; the live pipeline turns it on with env EA_SWAP_POOL=1. Live trials 1-3: about half of the real
# sandwiches never reached any window because the front leg, the victim and the back leg share no token / contract /
# sender group that the other families key on -- they only share the DEX POOL. Groups transactions that swap on the
# same pool in the same block; for every actor (same sender, or the same non-router contract) with two or more swaps
# on that pool, one window from its first to its last swap (the model still decides the label).
import os as _os
SWAP_POOL_WINDOWS = _os.environ.get("EA_SWAP_POOL") == "1"
SWAP_POOL_MAX_WINDOWS = 20
SWAP_V2_TOPIC = "0xd78ad95fa46c994b6551d0da85fc275fe613ce37657fb8d5e3d130840159d822"
SWAP_V3_TOPIC = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
SWAP_V4_TOPIC = "0x40e9cecb9f5f1f1c5b9c97dec2917b7ee92e57ba5563708daca94dd84ad7112f"
PUBLIC_ROUTERS = {  # same list as the stage-10 guard rules (Uniswap routers, 1inch, 0x, LI.FI, ...)
    "0x7a250d5630b4cf539739df2c5dacb4c659f2488d", "0xe592427a0aece92de3edee1f18e0157c05861564",
    "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45", "0xef1c6e67703c7bd7107eed8303fbe6ec2554bf6b",
    "0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad", "0x66a9893cc07d91d95644aedd05d03f95e1dba8af",
    "0x1111111254eeb25477b68fb85ed929f73a960582", "0x1111111254fb6c44bac0bed2854e76f90643097d",
    "0x111111125421ca6dc452d289314280a0f8842a65", "0xdef1c0ded9bec7f1a1670819833240f027b25eff",
    "0x1231deb6f5749ef6ce6943a275a1d3e7486f4eae", "0xd9e1ce17f2641f24ae83637ab66a2cca9c378b9f",
    "0x00000000009726632680fb29d3f7a9734e3010e2", "0x6131b5fae19ea4f9d964eac0408e4408b66337b5"}


def _norm_hash(h: Any) -> Optional[str]:
    if not isinstance(h, str):
        return None
    s = h.strip().lower()
    if not s.startswith("0x"):
        s = "0x" + s
    return s if len(s) >= 10 else None


def _norm_addr(a: Any) -> Optional[str]:
    if not isinstance(a, str):
        return None
    s = a.strip().lower()
    if not s.startswith("0x"):
        s = "0x" + s
    return s if len(s) == 42 else None


def _bn(tx: dict) -> Optional[int]:
    v = tx.get("blockNumber")
    try:
        return int(v, 16) if isinstance(v, str) and v.startswith("0x") else int(v)
    except (TypeError, ValueError):
        return None


def _idx(tx: dict) -> int:
    v = tx.get("transactionIndex")
    try:
        return int(v, 16) if isinstance(v, str) and v.startswith("0x") else int(v)
    except (TypeError, ValueError):
        return 0


def _gas_price(tx: dict) -> int:
    v = tx.get("gasPrice") or tx.get("maxFeePerGas") or 0
    try:
        return int(v, 16) if isinstance(v, str) and v.startswith("0x") else int(v)
    except (TypeError, ValueError):
        return 0


def _selector(tx: dict) -> Optional[str]:
    return live_ingest.extract_selector(tx.get("input") or "")


def _is_interesting(tx: dict) -> bool:
    try:
        return bool(live_ingest.is_interesting_transaction(tx))
    except Exception:
        return False


def _hexstr(x: Any) -> str:
    if hasattr(x, "hex"):
        x = x.hex()
    if isinstance(x, bytes):
        x = x.hex()
    s = str(x or "")
    return s if s.startswith("0x") else ("0x" + s)


def _lean_index(block_range_results: List[Dict]) -> Tuple[Dict[str, dict], int, int]:
    lean: Dict[str, dict] = {}
    bns: List[int] = []
    for b in block_range_results or []:
        try:
            bn = int(b.get("block_number"))
        except (TypeError, ValueError):
            continue
        bns.append(bn)
        for tx in b.get("transactions") or []:
            if not isinstance(tx, dict):
                continue
            h = _norm_hash(tx.get("hash"))
            if not h:
                continue
            t = dict(tx)
            t.setdefault("blockNumber", bn)
            lean[h] = t
    if not bns:
        return lean, 0, 0
    return lean, min(bns), max(bns)


def _block_receipts(w3, bn: int) -> Dict[str, dict]:
    """{tx_hash -> {status:int, logs:[...], to, from}} for one block, cached."""
    global _BLOCK_RECEIPT_CACHE
    if _BLOCK_RECEIPT_CACHE is None:
        from collections import OrderedDict
        _BLOCK_RECEIPT_CACHE = OrderedDict()
    if bn in _BLOCK_RECEIPT_CACHE:
        _BLOCK_RECEIPT_CACHE.move_to_end(bn)
        return _BLOCK_RECEIPT_CACHE[bn]

    rows = None
    try:
        rows = w3.eth.get_block_receipts(bn)
    except Exception:
        try:
            resp = w3.provider.make_request("eth_getBlockReceipts", [hex(int(bn))])
            rows = resp.get("result")
        except Exception:
            rows = None
    out: Dict[str, dict] = {}
    for rc in rows or []:
        g = rc.get if hasattr(rc, "get") else (lambda k, d=None: getattr(rc, k, d))
        h = _norm_hash(_hexstr(g("transactionHash")))
        if not h:
            continue
        st = g("status")
        try:
            st = int(st, 16) if isinstance(st, str) else int(st)
        except (TypeError, ValueError):
            st = 1
        gu = g("gasUsed")
        try:
            gu = int(gu, 16) if isinstance(gu, str) else (int(gu) if gu is not None else None)
        except (TypeError, ValueError):
            gu = None
        out[h] = {
            "status": st,
            "gasUsed": gu,
            "logs": list(g("logs") or []),
            "to": _norm_addr(_hexstr(g("to"))) if g("to") else None,
            "from": _norm_addr(_hexstr(g("from"))) if g("from") else None,
        }
    _BLOCK_RECEIPT_CACHE[bn] = out
    while len(_BLOCK_RECEIPT_CACHE) > 400:
        _BLOCK_RECEIPT_CACHE.popitem(last=False)
    return out


def _log_topic0(lg) -> str:
    g = lg.get if hasattr(lg, "get") else (lambda k, d=None: getattr(lg, k, d))
    tps = g("topics") or []
    return _hexstr(tps[0]).lower() if tps else ""


def _log_addr(lg) -> str:
    g = lg.get if hasattr(lg, "get") else (lambda k, d=None: getattr(lg, k, d))
    return _norm_addr(_hexstr(g("address"))) or ""


def _log_topic_addr(lg, i: int) -> str:
    g = lg.get if hasattr(lg, "get") else (lambda k, d=None: getattr(lg, k, d))
    tps = g("topics") or []
    if len(tps) <= i:
        return ""
    s = _hexstr(tps[i])
    return ("0x" + s[-40:]).lower() if len(s) >= 42 else ""


def _log_token_id(lg) -> Optional[int]:
    g = lg.get if hasattr(lg, "get") else (lambda k, d=None: getattr(lg, k, d))
    tps = g("topics") or []
    if len(tps) < 4:
        return None
    try:
        s = _hexstr(tps[3])
        return int(s, 16)
    except (TypeError, ValueError):
        return None


def build_event_anchored_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
    max_window_tx: int = 15,
) -> List[Dict]:
    lean, start, tip = _lean_index(block_range_results)
    if not lean:
        return []

    w3 = chain_tool.connect(rpc_url)

    # ---- receipts for [start-5, tip] in one call per block ----
    status_by_h: Dict[str, int] = {}
    gasused_by_h: Dict[str, int] = {}
    receipt_by_h: Dict[str, dict] = {}
    oracle_tx_by_block: Dict[int, Set[str]] = defaultdict(set)
    liq_hashes: List[str] = []
    token_txs: Dict[Tuple[str, int], Set[str]] = defaultdict(set)   # ERC-721 (contract, id)
    erc20_txs: Dict[str, Set[str]] = defaultdict(set)               # ERC-20 token addr
    base_swap_by_block: Dict[int, Set[str]] = defaultdict(set)      # L0 last-resort
    pool_swaps: Dict[Tuple[str, int], Set[str]] = defaultdict(set)  # (pool, block) -> swapping txs (swap-pool family)

    for bn in range(max(0, start - ORACLE_SCAN_BACK), tip + 1):
        br = _block_receipts(w3, bn)
        for h, d in br.items():
            status_by_h[h] = d["status"]
            gasused_by_h[h] = d.get("gasUsed")
            receipt_by_h[h] = d
            for lg in d["logs"]:
                t0 = _log_topic0(lg)
                if SWAP_POOL_WINDOWS and t0 in (SWAP_V2_TOPIC, SWAP_V3_TOPIC, SWAP_V4_TOPIC) and h in lean:
                    pool = _log_addr(lg) + (":" + _log_topic_addr(lg, 1) if t0 == SWAP_V4_TOPIC else "")
                    pool_swaps[(pool, bn)].add(h)
                if t0 == ANSWER_UPDATED_TOPIC:
                    oracle_tx_by_block[bn].add(h)
                elif t0 in LIQ_TOPICS and h in lean:
                    liq_hashes.append(h)
                elif t0 == TRANSFER_TOPIC0 and h in lean:
                    g = lg.get if hasattr(lg, "get") else (lambda k, d=None: getattr(lg, k, d))
                    tps = g("topics") or []
                    addr = _log_addr(lg)
                    if len(tps) >= 4:  # ERC-721
                        tid = _log_token_id(lg)
                        if addr and tid is not None:
                            token_txs[(addr, tid)].add(h)
                    elif addr:
                        if addr not in BASE_TOKENS:      # ERC-20, non-base
                            erc20_txs[addr].add(h)
                        elif _is_interesting(lean[h]):   # base-token swap (L0)
                            base_swap_by_block[bn].add(h)

    # ---- resource groups over the window txs ----
    # (to, selector) -> L3 mint sniping (attacker copies the exact mint fn).
    # (to)           -> L0 displacement: measured on 3,039 ground-truth L0
    #                   pairs -- 84% same `to`, only 1% same selector (attacker
    #                   uses a DIFFERENT function on the same contract), 100%
    #                   attacker gas > victim gas, 80% victim reverted.
    by_to_sel: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    by_to: Dict[str, Set[str]] = defaultdict(set)
    for h, tx in lean.items():
        to_a = _norm_addr(tx.get("to"))
        sel = _selector(tx)
        if to_a:
            by_to[to_a].add(h)
        if to_a and sel and len(sel) == 8 and sel != "00000000":
            by_to_sel[(to_a, sel)].add(h)

    # Process MOST-SPECIFIC groups first (small shared-asset groups are the
    # real 2-leg attacks); broad router/(to) groups last. Otherwise the
    # per-tip window budget is spent on hundreds of router-swap gas-pairs
    # before the shared-token group that actually holds the L0 pair.
    groups: List[Tuple[str, str, List[str]]] = []
    for (nft_c, tid), hs in token_txs.items():          # ERC-721 (contract,id) -> L3/L4
        hs2 = {h for h in hs if h in lean}
        if 2 <= len(hs2) <= MAX_GROUP_TXS:
            groups.append(("token", f"{nft_c}:{tid}", sorted(hs2)))
    for tok, hs in erc20_txs.items():                   # shared non-base ERC-20 -> L0
        hs2 = {h for h in hs if h in lean}
        if 2 <= len(hs2) <= MAX_GROUP_TXS:
            groups.append(("erc20", tok, sorted(hs2)))
    # L0 last resort: many test L0 pairs share ONLY WETH/USDC (base) -- group
    # the interesting (swap-selector) base-token txs per block; gas-ordered
    # pairing then tries top-gas x lower-gas within that block.
    for bn2, hs in base_swap_by_block.items():
        hs2 = {h for h in hs if h in lean}
        if 2 <= len(hs2) <= 60:
            groups.append(("baseswap", f"blk:{bn2}", sorted(hs2)))
    for (to_a, sel), hs in by_to_sel.items():           # (to,selector) -> L3 mint
        if 2 <= len(hs) <= MAX_GROUP_TXS:
            groups.append(("to_sel", f"{to_a}:{sel}", sorted(hs)))
    for to_a, hs in by_to.items():                      # (to) -> L0 same-contract
        if 2 <= len(hs) <= MAX_GROUP_TXS:
            sts = {status_by_h.get(h) for h in hs}
            if 0 in sts and 1 in sts:
                groups.append(("to", to_a, sorted(hs)))
    # phase-3 order: token-id (L3/L4) -> (to,sel) mint (L3) -> erc20 (L0) ->
    # (to) (L0 same-contract). Smallest groups first within each kind.
    _ord = {"token": 0, "to_sel": 1, "erc20": 2, "baseswap": 3, "to": 4}
    groups.sort(key=lambda g: (_ord.get(g[0], 9), len(g[2])))

    if not groups and not liq_hashes and not pool_swaps:
        return []

    windows: List[Dict] = []
    seen: Set[frozenset] = set()

    # Flat set of hashes carrying a real oracle AnswerUpdated log (already
    # computed above from receipts already fetched -- zero extra RPC).
    # 2026-09-28: attached onto the tx dict below as a plain bool flag so a
    # LIVE structural check (confidence_gate's staged L6 referential check)
    # can verify a claimed oracle_tx without re-fetching receipts. Purely
    # additive -- does not change which windows get built or any label.
    _oracle_hashes: Set[str] = set()
    for _hs in oracle_tx_by_block.values():
        _oracle_hashes |= _hs

    # Same idea for real Aave/Compound liquidation EVENT logs (LIQ_TOPICS),
    # already collected into liq_hashes above from the same receipts scan.
    # 2026-09-28: RPC-validated as the real signal for L6/L7 (60/60 real
    # ground-truth liquidation txs carry this log; the outer call SELECTOR
    # matched only 6/3418 -- real liquidation bots dispatch through opaque
    # proxy contracts, so checking the call's own selector was nearly
    # useless. See memory feedback-loop-design.md.
    _liq_event_hashes: Set[str] = set(liq_hashes)

    def _mk_tx(h: str) -> Optional[dict]:
        t = lean.get(h)
        if not t:
            return None
        t = dict(t)
        if h in status_by_h:
            t["status"] = status_by_h[h]
        if gasused_by_h.get(h) is not None:
            t["gasUsed"] = gasused_by_h[h]
        t["is_oracle_answer_updated"] = h in _oracle_hashes
        t["is_known_liquidation_event"] = h in _liq_event_hashes
        return t

    def _emit(hashes: List[str], meta: Dict) -> None:
        packed, s = [], set()
        for h in hashes:
            if h in s or h not in lean:
                continue
            s.add(h)
            packed.append(h)
            if len(packed) >= max_window_tx:
                break
        if len(packed) < MIN_WINDOW_TX:
            return
        fs = frozenset(packed)
        if fs in seen:
            return
        seen.add(fs)
        bag = [x for x in (_mk_tx(h) for h in packed) if x]
        bag.sort(key=lambda t: ((_bn(t) or 0), _idx(t)))
        meta.update({"tip_block": tip, "range_start": start, "n_tx": len(bag)})
        windows.append({"transactions": bag, "_live_construction": meta})

    # ==== EMISSION ORDER: most-specific / rarest signals FIRST, so the per-tip
    # window budget is not eaten by generic gas-pairs before the oracle / liq /
    # token-id signals get a turn (measured: ea_erc20 alone was emitting 75
    # windows/tip and starving the oracle path -> 0 ea_oracle windows). ====

    # ---- (1) oracle-anchored (L6). AnswerUpdated is rare; anchor on it. ----
    # phase10: oracle at/before attacker, within 5 blocks (52% same block);
    # attacker gas >= oracle gas 91%; 31% attacker gas == oracle gas (bundled);
    # same-block => oracle tx-index < attacker tx-index.
    ORACLE_FWD = 3
    for ob in sorted(oracle_tx_by_block):
        for oh in oracle_tx_by_block[ob]:
            if oh not in lean or len(windows) >= MAX_WINDOWS_PER_TIP:
                continue
            og = _gas_price(lean[oh])
            oi = _idx(lean[oh])
            cands = [
                h for h, tx in lean.items()
                if h != oh and 0 <= (_bn(tx) or -999) - ob <= ORACLE_FWD
                and not (_bn(tx) == ob and _idx(tx) < oi)   # after the oracle
            ]
            # rank: bundled (gas == oracle) first, then gas-outbid, then gas desc
            cands.sort(key=lambda h: (
                0 if _gas_price(lean[h]) == og else 1,
                0 if _gas_price(lean[h]) >= og else 1,
                -_gas_price(lean[h]),
            ))
            topk = cands[:20]
            _emit([oh] + topk, {
                "mode": "event_anchored_oracle_gasK_v9", "family": "ea_oracle",
                "resource_key": f"oracle:{oh[:14]}", "oracle_block": ob,
            })
            for h in topk[:6]:
                _emit([oh, h], {
                    "mode": "event_anchored_oracle_pair_v9", "family": "ea_oracle",
                    "resource_key": f"oracle:{oh[:14]}",
                })

    # ---- (2) liquidation-log anchored (L6/L7) ----
    for lh in dict.fromkeys(liq_hashes):
        if len(windows) >= MAX_WINDOWS_PER_TIP:
            break
        lb = _bn(lean[lh]) or tip
        orc: Set[str] = set()
        for b in range(max(0, lb - ORACLE_SCAN_BACK), lb + 1):
            orc |= {h for h in oracle_tx_by_block.get(b, set()) if h in lean}
        lo, hi = max(start, lb - ORACLE_SCAN_BACK), min(tip, lb + VICTIM_SPAN_BLOCKS)
        neigh = sorted(
            (h for h, tx in lean.items() if lo <= (_bn(tx) or -1) <= hi and h != lh),
            key=lambda h: (abs((_bn(lean[h]) or 0) - lb), _idx(lean[h])),
        )
        _emit([lh] + sorted(orc) + neigh, {
            "mode": "event_anchored_liq_oracle_v4", "family": "ea_liq",
            "resource_key": f"liq:{lh[:14]}", "n_oracle": len(orc),
        })
        for oh in sorted(orc):
            _emit([lh, oh], {
                "mode": "event_anchored_liq_pair_v9", "family": "ea_liq",
                "resource_key": f"liq:{lh[:14]}",
            })

    # ---- (2b) swap-pool family (off unless EA_SWAP_POOL=1, see SWAP_POOL_WINDOWS) ----
    _sp = 0
    for (pool, pb), hs in sorted(pool_swaps.items(), key=lambda kv: (-kv[0][1], len(kv[1]))):
        if _sp >= SWAP_POOL_MAX_WINDOWS or len(windows) >= MAX_WINDOWS_PER_TIP:
            break
        if len(hs) < 3:
            continue
        ordered = sorted(hs, key=lambda h: _idx(lean[h]))
        actors: Dict[str, List[str]] = defaultdict(list)
        for h in ordered:
            tx = lean[h]
            actors["f:" + (_norm_addr(tx.get("from")) or "")].append(h)
            to_a = _norm_addr(tx.get("to")) or ""
            if to_a and to_a not in PUBLIC_ROUTERS:
                actors["t:" + to_a].append(h)
        for key, legs in actors.items():
            if len(legs) < 2 or _sp >= SWAP_POOL_MAX_WINDOWS:
                continue
            for la, lb_ in zip(legs, legs[1:]):            # each pair of consecutive legs of this actor
                i0, i1 = ordered.index(la), ordered.index(lb_)
                span = ordered[i0:i1 + 1]
                if not (3 <= len(span) <= max_window_tx) or _sp >= SWAP_POOL_MAX_WINDOWS:
                    continue
                n_before = len(windows)
                _emit(span, {"mode": "event_anchored_swap_pool_v1", "family": "ea_swap_pool",
                             "resource_key": f"pool:{pool[:20]}:{pb}", "actor": key[:24]})
                _sp += len(windows) - n_before

    # ---- (3) L0 gas-clone pairing. BEFORE the generic resource-group loop:
    # L0 attacker/victim share no router/token/pool, the only link is "attacker
    # gasPrice ~= victim gasPrice, one slot earlier, victim reverts". If the
    # generic ea_erc20 pairing runs first it floods the 150-window budget and
    # starves this. For each reverted V, rank preceding higher-gas txs by gas
    # closeness; emit tight [A,V] pairs + a padded window for the top-K. ----
    _gc_emitted = 0
    _by_pos = sorted(lean.keys(), key=lambda h: ((_bn(lean[h]) or 0), _idx(lean[h])))
    _pos = {h: i for i, h in enumerate(_by_pos)}
    _gc_jobs = []
    for vh in (h for h in _by_pos if status_by_h.get(h) == 0):
        vg = _gas_price(lean[vh])
        vb, vi = (_bn(lean[vh]) or 0), _idx(lean[vh])
        if vg <= 0:
            continue
        cands = []
        for ah in _by_pos:
            if ah == vh:
                continue
            ag = _gas_price(lean[ah])
            ab, ai = (_bn(lean[ah]) or 0), _idx(lean[ah])
            if (ab, ai) >= (vb, vi) or ab < vb - GASCLONE_XBLOCK or ag < vg:
                continue
            cands.append((abs(ag - vg), ah))
        if cands:
            cands.sort()
            _gc_jobs.append((cands[0][0], vh, vb, [h for _, h in cands[:GASCLONE_TOPK]]))
    _gc_jobs.sort()  # tightest best-match victim first
    for _bestdiff, vh, vb, top in _gc_jobs:
        if _gc_emitted >= GASCLONE_MAX_WINDOWS or len(windows) >= MAX_WINDOWS_PER_TIP:
            break
        vpos = _pos[vh]
        pad = [h for h in _by_pos[max(0, vpos - GASCLONE_PAD):vpos + GASCLONE_PAD + 1]
               if (_bn(lean[h]) or 0) == vb]
        _emit([top[0], vh] + [h for h in top[1:] if h] + pad, {
            "mode": "event_anchored_gasclone_v1", "family": "ea_gasclone",
            "resource_key": f"gc:{vh[:14]}", "victim": vh, "pair": True,
        })
        for ah in top[:4]:
            _emit([ah, vh], {
                "mode": "event_anchored_gasclone_pair_v1", "family": "ea_gasclone",
                "resource_key": f"gc:{vh[:14]}", "victim": vh, "pair": True,
            })
        _gc_emitted = sum(1 for w in windows
                          if (w.get("_live_construction") or {}).get("family") == "ea_gasclone")

    # ---- (4) resource-group pairing (L3 mint / L0 displacement) ----
    ea_erc20_emitted = 0
    for kind, key, ordered in groups:
        if len(windows) >= MAX_WINDOWS_PER_TIP:
            break
        if kind in ("erc20", "baseswap") and ea_erc20_emitted >= 90:
            continue
        _n_before = len(windows)
        ordered.sort(key=lambda h: ((_bn(lean[h]) or 0), _idx(lean[h])))
        succ = [h for h in ordered if status_by_h.get(h) == 1]
        fail = [h for h in ordered if status_by_h.get(h) == 0]

        # ---- gas-ordered pairing (L0: attacker gas > victim gas 100%, victim
        # often ALSO succeeds). The attacker is the top-gas tx in the group;
        # the victim is a lower-gas tx it displaced. Only for shared-ASSET
        # groups (erc20 / token) -- on a router (to_sel/to) the top-gas tx is
        # almost never related to a given victim. ----
        if kind in ("erc20", "token", "baseswap") and len(ordered) >= 2:
            # MEASURED (300 test L0): 89% share a non-base token, group size
            # median 3 / max 13, and the attacker is TOP-1 gas in that group
            # 87% / TOP-3 98%; the victim is a lower-gas member. My 6-block
            # token group can be larger than the true cluster, so don't trust
            # a single by_gas[0] -- emit tight pairs for the top-6 gas txs x
            # each lower-gas same-token tx within 2 blocks.
            by_gas = sorted(ordered, key=lambda h: -_gas_price(lean[h]))
            for atk in by_gas[:6]:
                ab = _bn(lean[atk]) or 0
                lowers = [
                    h for h in by_gas
                    if h != atk
                    and _gas_price(lean[h]) <= _gas_price(lean[atk])
                    and abs((_bn(lean[h]) or 0) - ab) <= 2
                ][:6]
                if not lowers:
                    continue
                _emit([atk] + lowers, {
                    "mode": f"event_anchored_{kind}_gasord_v10", "family": f"ea_{kind}",
                    "resource_key": key, "pair": True,
                })
                for vc in lowers[:4]:
                    _emit([atk, vc], {
                        "mode": f"event_anchored_{kind}_gaspair_v10", "family": f"ea_{kind}",
                        "resource_key": key, "pair": True,
                    })
                if len(windows) >= MAX_WINDOWS_PER_TIP:
                    break

        if kind in ("erc20", "baseswap"):
            ea_erc20_emitted += len(windows) - _n_before

        if not succ or not fail:
            continue
        # MEASURED (L3, 54 previously-missed cases): among successful same-key
        # txs within VICTIM_SPAN blocks of the victim, the real attacker is the
        # HIGHEST gasPrice one 28% of the time, in the top 3 for 57%, top 6 for
        # 72%. Proximity / tx-ordering ranks are useless here (median rank ~90).
        # So: pure gas-price-descending, take the top K as candidate attackers.
        GAS_TOPK = 15
        succ_by_gas = sorted(succ, key=lambda h: -_gas_price(lean[h]))
        for f in fail[:MAX_VICTIMS_PER_GROUP]:
            fb = _bn(lean[f]) or 0
            span = [s_ for s_ in succ_by_gas
                    if abs((_bn(lean[s_]) or 0) - fb) <= VICTIM_SPAN_BLOCKS]
            if not span:
                continue
            topk = span[:GAS_TOPK]
            # broad window: victim + top-K gas outbidders (one is the attacker)
            _emit(
                [f] + topk,
                {
                    "mode": f"event_anchored_{kind}_gasK_v7",
                    "family": f"ea_{kind}",
                    "resource_key": key,
                    "n_success": len(succ),
                    "n_failed": len(fail),
                    "victim": f,
                    "pair": True,
                },
            )
            # tight 2-tx windows for the top 3 gas outbidders -- guarantees the
            # pair is co-located for the ~57% where the attacker is top-3.
            for s_ in span[:3]:
                _emit(
                    [f, s_],
                    {
                        "mode": f"event_anchored_{kind}_pair_v7",
                        "family": f"ea_{kind}",
                        "resource_key": key,
                        "victim": f,
                        "pair": True,
                    },
                )
            if len(windows) >= MAX_WINDOWS_PER_TIP:
                break

    fam: Dict[str, int] = defaultdict(int)
    for w in windows:
        fam[(w.get("_live_construction") or {}).get("family", "?")] += 1
    print(
        f"[event_anchored] tip={tip} groups={len(groups)} liq={len(set(liq_hashes))} "
        f"recv_blocks={tip - max(0, start - ORACLE_SCAN_BACK) + 1} windows={len(windows)} "
        f"fam={dict(fam)} range=[{start},{tip}]"
    )
    return windows
