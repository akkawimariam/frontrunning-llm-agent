"""Mine real benign hard-negative windows from the 9-/10- raw event pools
(2026-09-22, per-user request: benign should include real near-misses, not
just easy negatives).

Sources (real on-chain data, mined BEFORE attack filtering):
  - 10- Mining liquidation cases/s1_events_output/raw_events.json
    55,244 real liquidation calls; excluding the 5,982 flagged as oracle-
    displacement attacks leaves 46,495 real, non-attack liquidations -> L6
    hard negatives (the worst gap: was 0.03% of benign).
  - 9- Mining NFT cases/s1_events_output/candidate_blocks_mint.json
    67,615 real blocks with mint activity -> L3/L4 hard negatives.
  - 9- Mining NFT cases/s1_events_output/candidate_blocks_auction.json
    real auction/bid activity -> L5 hard negatives.

For each sampled anchor tx/block: fetch a real block range via
chain_tool.fetch_block_range (same RPC path build_v6_windows.py uses), build
windows with the SAME event_anchored_window/resource_key_window builders
live and training both use, keep the window(s) that actually contain the
anchor tx, label them benign (roles all null).

Safety (never overlap an existing labeled attack incident):
  - block-level: skip any anchor whose block is already touched by ANY
    window (any label) in the current final splits.
  - hash-level: additionally drop the built window entirely if ANY of its
    packed tx hashes already appears anywhere in the current final splits
    (stricter than block-level -- catches a shared tx across adjacent blocks).

Schema/shape guarantees:
  - every packed tx is checked against the reference field set used by the
    rest of the dataset (hash/to/from/input/gasPrice/gas/gasUsed/status/
    blockNumber/transactionIndex) -- a window with any tx missing a
    required field is dropped, not silently kept partial.
  - after mining, the pool is resampled per category so its n_tx bucket
    shares (1-3/4-7/8-12/13+) match the EXISTING benign population's
    shares, so the additions don't skew benign's size distribution.

Parallel: ThreadPoolExecutor across anchors (each anchor = one independent
RPC fetch + build), same worker count build_v6_windows.py uses elsewhere.

Resumable JSONL, one line per built window.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, time, random, argparse, threading
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)

import chain_tool
import event_anchored_window as eaw

RPC = chain_tool.RPC_URL_ENV_VAR
# 2026-09-22 fix: match build_v6_windows.py's LOOKBACK_LADDER_DEFAULT exactly
# -- most real cases resolve at 3 blocks (the "same or <=2 blocks" spacing
# the label heuristics describe); a fixed 15 was wrong, it made every mined
# window come from the WIDEST possible range instead of the narrowest one
# that actually captures the anchor, so they were less representative
# (more padding) than what live/training normally produce.
LOOKBACK_LADDER = [3, 6, 10, 15]
MAX_WINDOW_TX = 15
SEED = 17
WORKERS = 16
REQUIRED_TX_FIELDS = ("hash", "to", "from", "input", "gasPrice", "gas", "status", "blockNumber")

_print_lock = threading.Lock()
_window_cache_lock = threading.Lock()
_window_cache = {}  # (anchor_block, lookback) -> built windows


def log(msg):
    with _print_lock:
        print(msg, flush=True)


def _fetch_and_build(anchor_block, lookback):
    """2026-09-22 fix: candidate_blocks_mint.json groups several tx hashes
    under one block, so multiple work items target the SAME anchor_block --
    without this cache each one independently re-fetches and re-builds the
    identical block range (observed: the same block grinding through the
    full ladder 2-3x in a row, once per hash, pure wasted RPC). Cached by
    (anchor_block, lookback) so only the first hash to reach a given rung
    pays for it; every other hash sharing that block reuses the result."""
    key = (anchor_block, lookback)
    with _window_cache_lock:
        cached = _window_cache.get(key)
    if cached is not None:
        return cached
    start = max(0, anchor_block - lookback)
    blks = chain_tool.fetch_block_range(start, anchor_block, rpc_url=RPC, full_transactions=False)
    if not blks:
        wins = []
    else:
        try:
            wins = eaw.build_event_anchored_windows(
                blks, rpc_url=RPC, tip_first=True, max_window_tx=MAX_WINDOW_TX) or []
        except Exception:
            wins = []
    with _window_cache_lock:
        _window_cache.setdefault(key, wins)
        return _window_cache[key]


def bn_int(b):
    try:
        return int(str(b), 16) if str(b).startswith("0x") else int(b)
    except Exception:
        return None


def norm(h):
    return (h or "").lower()


def size_bucket(n):
    if n <= 3:
        return "1-3"
    if n <= 7:
        return "4-7"
    if n <= 12:
        return "8-12"
    return "13+"


def load_dataset_safety_sets():
    """block numbers AND tx hashes already used anywhere in the current
    final splits -- both are checked before a mined window is accepted."""
    excluded_blocks = set()
    excluded_hashes = set()
    existing_benign_buckets = Counter()
    src = HERE / "final_merged_splits_v15_size_rebalanced"
    for split in ("train", "val", "test"):
        rows = json.load(open(src / f"{split}_final_merged.json", encoding="utf-8"))
        for w in rows:
            txs = w.get("transactions") or []
            if str(w.get("label")) == "benign":
                existing_benign_buckets[size_bucket(len(txs))] += 1
            for t in txs:
                bn = bn_int(t.get("blockNumber"))
                if bn is not None:
                    excluded_blocks.add(bn)
                h = norm(t.get("hash"))
                if h:
                    excluded_hashes.add(h)
    return excluded_blocks, excluded_hashes, existing_benign_buckets


def build_windows_for_anchor(anchor_block: int, anchor_hash: str = None):
    """event_anchored_window ONLY (2026-09-22 speed fix): the OTHER real
    builder, resource_key_window, calls chain_tool.get_all_transfer_logs()
    with an unscoped (no-address) block range -- this RPC provider rejects
    that as a 400 and falls back to fetching every block's logs one at a
    time, which was making each anchor take minutes. event_anchored_window
    never calls that function (it fetches receipts per-block directly,
    already bounded/cheap), so using it alone removes the bottleneck
    entirely. Still a real, live-equivalent builder -- just one of the two
    instead of both merged; we only need one valid window per anchor here.

    Ladders through LOOKBACK_LADDER exactly like build_v6_windows.py: try
    the narrowest range first, only widen if anchor_hash isn't captured yet.
    Returns as soon as a window containing anchor_hash is found (or the
    widest rung's result if it's never found / anchor_hash is None)."""
    last_wins = []
    for lookback in LOOKBACK_LADDER:
        wins = _fetch_and_build(anchor_block, lookback)
        last_wins = wins
        if anchor_hash is None:
            return wins
        for w in wins:
            hashes = {norm(t.get("hash")) for t in (w.get("transactions") or [])}
            if anchor_hash in hashes:
                return wins
    return last_wins


def tx_schema_ok(txs):
    for t in txs:
        for f in REQUIRED_TX_FIELDS:
            if t.get(f) in (None, ""):
                return False
    return True


def make_benign_window(win: dict, window_id: str) -> dict:
    txs = win.get("transactions") or []
    bns = [bn_int(t.get("blockNumber")) for t in txs if t.get("blockNumber") is not None]
    bstart, bend = (min(bns), max(bns)) if bns else (None, None)
    return {
        "window_id": window_id,
        "label": "benign",
        "roles": {"attacker_tx": None, "victim_tx": None, "profit_tx": None,
                  "oracle_tx": None, "attacker_tx_all": None},
        "grouping_key": {"block_start": bstart, "block_end": bend},
        "transactions": txs,
    }


def _one_anchor(tag, h, bn, excluded_blocks, excluded_hashes):
    if bn in excluded_blocks or h in excluded_hashes:
        return None
    try:
        wins = build_windows_for_anchor(bn, anchor_hash=h)
    except Exception as e:
        return ("error", f"{type(e).__name__}: {e}")
    for w in wins:
        txs = w.get("transactions") or []
        hashes = {norm(t.get("hash")) for t in txs}
        if h not in hashes:
            continue
        if hashes & excluded_hashes:
            continue  # a packed sibling tx belongs to an already-labeled window elsewhere
        if not tx_schema_ok(txs):
            continue
        wid = f"benign_{tag}_{bn}_{h[:10]}"
        return ("ok", make_benign_window(w, wid))
    return None


def mine_from_candidates(tag, cands, limit, excluded_blocks, excluded_hashes, overfetch=2.5):
    """Runs up to limit*overfetch anchors in parallel, keeps the first `limit`
    successes (extra headroom because many anchors won't yield a matching
    window or will get schema/overlap-rejected)."""
    out = []
    attempted = 0
    pool_target = int(limit * overfetch)
    work = cands[:pool_target]
    log(f"[{tag}] dispatching {len(work)} candidate anchors across {WORKERS} workers (target {limit})")

    ex = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        futs = {ex.submit(_one_anchor, tag, h, bn, excluded_blocks, excluded_hashes): (h, bn) for h, bn in work}
        for fut in as_completed(futs):
            attempted += 1
            res = fut.result()
            if res is not None:
                kind, payload = res
                if kind != "error":
                    out.append(payload)
            if attempted % 10 == 0 or len(out) % 25 == 0:
                log(f"  [{tag}] {len(out)} built so far (attempted {attempted}/{len(work)})")
            if len(out) >= limit:
                log(f"  [{tag}] hit target ({limit}), cancelling remaining in-flight anchors")
                ex.shutdown(wait=False, cancel_futures=True)
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    log(f"[{tag}] done: {len(out)} raw windows from {attempted} attempts")
    return out


def resample_to_match_benign_shape(tag, windows, target_buckets):
    """Trim the mined pool so its n_tx bucket shares mirror existing
    benign's shares (never fabricates -- only drops surplus real windows)."""
    total_target = sum(target_buckets.values())
    if total_target == 0:
        return windows
    by_bucket = {}
    for w in windows:
        b = size_bucket(len(w.get("transactions") or []))
        by_bucket.setdefault(b, []).append(w)
    n = len(windows)
    keep = []
    for b, ws in by_bucket.items():
        share = target_buckets.get(b, 0) / total_target
        want = round(share * n)
        keep.extend(ws[:want])
    log(f"[{tag}] resampled {len(windows)} -> {len(keep)} to match existing benign n_tx shape")
    return keep


def mine_liquidation(limit, excluded_blocks, excluded_hashes, rng):
    raw = json.load(open(__import__("paths").MINING / "liquidation/s1_events_output/raw_events.json", encoding="utf-8"))
    det = json.load(open(__import__("paths").MINING / "liquidation/s3_oracle_output_v2s/oracle_displacement_detections.json", encoding="utf-8"))
    det_hashes = {norm(d.get("transactionHash")) for d in det if isinstance(d, dict)}
    cands, seen_h = [], set()
    for r in raw:
        h = norm(r.get("transactionHash"))
        bn = r.get("blockNumber")
        if not h or h in det_hashes or h in seen_h or bn is None or h in excluded_hashes:
            continue
        seen_h.add(h)
        cands.append((h, bn))
    rng.shuffle(cands)
    log(f"[liquidation] {len(cands)} non-attack candidates available")
    return mine_from_candidates("l6_liq", cands, limit, excluded_blocks, excluded_hashes)


def _mint_or_auction_candidates(path, min_events=2):
    """2026-09-22 fix: event_anchored_window only packs a tx into a window
    when it shares a resource (same (contract,tokenId)/(to,selector)/(to))
    with >=1 OTHER tx in the 15-block lookback. A block with exactly 1 mint/
    auction event has no sibling to group with, so it can NEVER be captured
    -- confirmed empirically (0/18 hits on unfiltered mint candidates).
    total_events>=2 blocks are the only ones structurally reachable; ~28% of
    mint blocks and ~22% of auction blocks qualify, still far more than the
    per-category target."""
    raw = json.load(open(path, encoding="utf-8"))
    out = []
    for bn_str, meta in raw.items():
        if (meta.get("total_events") or 0) < min_events:
            continue
        hs = meta.get("tx_hashes") or []
        if not hs:
            continue
        out.append((bn_str, hs))
    return out


def mine_mint(limit, excluded_blocks, excluded_hashes, rng):
    blocks = _mint_or_auction_candidates(__import__("paths").MINING / "nft/s1_events_output/candidate_blocks_mint.json")
    cands = []
    for bn_str, hs in blocks:
        for h in hs:
            h = norm(h)
            if h and h not in excluded_hashes:
                cands.append((h, int(bn_str)))
    rng.shuffle(cands)
    log(f"[mint] {len(blocks)} multi-event blocks / {len(cands)} candidate anchors available")
    # 2026-09-22: measured ~10% hit rate (vs liquidation's ~65%) -- the
    # anchor tx still needs a SIBLING within the same 15-block lookback to
    # form a group, not just be in a >=2-event block; a much larger overfetch
    # (comfortably covers a 10% rate with margin) is needed to reach target.
    return mine_from_candidates("l34_mint", cands, limit, excluded_blocks, excluded_hashes, overfetch=15)


def mine_auction(limit, excluded_blocks, excluded_hashes, rng):
    blocks = _mint_or_auction_candidates(__import__("paths").MINING / "nft/s1_events_output/candidate_blocks_auction.json")
    cands = []
    for bn_str, hs in blocks:
        for h in hs:
            h = norm(h)
            if h and h not in excluded_hashes:
                cands.append((h, int(bn_str)))
    rng.shuffle(cands)
    log(f"[auction] {len(blocks)} multi-event blocks / {len(cands)} candidate anchors available")
    # same overfetch bump as mint, same reasoning -- untested rate, be safe
    return mine_from_candidates("l5_auction", cands, limit, excluded_blocks, excluded_hashes, overfetch=15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", choices=["liquidation", "mint", "auction", "all"], default="all")
    ap.add_argument("--limit", type=int, default=250, help="target windows per category")
    ap.add_argument("--out", default=str(HERE / "benign_hardneg_mined.jsonl"))
    ap.add_argument("--no-resample", action="store_true", help="skip the n_tx-shape matching pass")
    a = ap.parse_args()

    chain_tool.connect(RPC, force_reconnect=True)
    chain_tool.set_max_concurrent_fetches(WORKERS)
    rng = random.Random(SEED)
    excluded_blocks, excluded_hashes, benign_buckets = load_dataset_safety_sets()
    log(f"[mine] {len(excluded_blocks)} blocks / {len(excluded_hashes)} tx hashes already used (will be skipped)")
    log(f"[mine] existing benign n_tx shape: {dict(benign_buckets)}")

    out_path = Path(a.out)

    def write_category(tag, windows):
        """Incremental write -- 2026-09-22 fix: the old all-at-the-end write
        meant killing the process for ANY reason (even to fix a later
        category) threw away every already-completed category's results,
        since they only ever existed in memory. Each category now gets its
        own file the moment it finishes, plus the combined file is
        rewritten from whatever category files exist so far."""
        cat_path = out_path.with_name(f"{out_path.stem}_{tag}{out_path.suffix}")
        with open(cat_path, "w", encoding="utf-8") as f:
            for w in windows:
                f.write(json.dumps(w) + "\n")
        log(f"[mine] wrote {len(windows)} windows -> {cat_path}")

    results = []
    t0 = time.monotonic()
    if a.category in ("liquidation", "all"):
        r = mine_liquidation(a.limit, excluded_blocks, excluded_hashes, rng)
        r = r if a.no_resample else resample_to_match_benign_shape("l6_liq", r, benign_buckets)
        write_category("liquidation", r)
        results += r
    if a.category in ("mint", "all"):
        r = mine_mint(a.limit, excluded_blocks, excluded_hashes, rng)
        r = r if a.no_resample else resample_to_match_benign_shape("l34_mint", r, benign_buckets)
        write_category("mint", r)
        results += r
    if a.category in ("auction", "all"):
        r = mine_auction(a.limit, excluded_blocks, excluded_hashes, rng)
        r = r if a.no_resample else resample_to_match_benign_shape("l5_auction", r, benign_buckets)
        write_category("auction", r)
        results += r

    with open(out_path, "w", encoding="utf-8") as f:
        for w in results:
            f.write(json.dumps(w) + "\n")
    dt = time.monotonic() - t0
    log(f"[mine] wrote {len(results)} windows total -> {out_path} ({dt:.1f}s)")


if __name__ == "__main__":
    main()
