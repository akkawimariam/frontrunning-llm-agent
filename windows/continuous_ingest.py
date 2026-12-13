"""
continuous_ingest.py
=====================
Replaces live_ingest.py's ingest_next_window() (which fetched "the last
N blocks relative to CURRENT chain head" independently each call -- see
that function's own module docstring) with a CONTINUOUS, GAP-FREE
tracker: always continues from the last block it actually finished
processing, never silently skips blocks even if the caller is slow to
consume them.

WHY THIS REPLACEMENT WAS NEEDED (found via design review, 2026-08-19,
not yet an observed bug in a real run -- but a real correctness gap
identified before it could cause silent data loss in a live deployment):
  live_ingest.ingest_next_window()'s old behavior: each call independently
  computed "current chain head minus lookback_blocks to current chain
  head." If the CALLER (detection) takes longer than one block interval
  (~12s) to finish processing a window -- which every real timing
  measurement tonight confirms is the NORMAL case (median 25-32s per
  window, not 12s) -- then by the time ingestion is called again, the
  chain head has moved forward by more than lookback_blocks. The OLD
  window's blocks would already have fallen outside the new "last 3
  blocks" range and would NEVER be revisited -- a SILENT GAP, not an
  error, not a warning. For a monitoring system whose entire point is
  not missing transactions, this is a correctness bug, not just an
  efficiency concern.

THE FIX: track last_processed_block explicitly (starting from current
chain head - lookback_blocks + 1 on first call, so DEPLOYMENT START
still respects the lookback_blocks convention -- this is NOT retroactive
historical backfill, just "don't lose ground once running"). Every
subsequent call advances the window END by exactly one block
(end = last_processed + 1), and the window START is always
end - lookback_blocks + 1 -- i.e. a rolling lookback_blocks-wide
window. Consecutive windows overlap by lookback_blocks-1 blocks; every
new head gets a dedicated full-width window; blocks are never silently
skipped unless CatchupPolicy triggers an explicit logged gap jump.

BUGFIX 2026-08-25 (steady-state 1-block window):
  A prior version set start = last_processed + 1 in steady-state, which
  produced width=1 windows after cold start (128/129 in the consolidated
  live pilot) despite config lookback_blocks=3. Rolling lookback is now
  applied on EVERY range, not only cold start / gap jump.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import chain_tool
import live_ingest  # reuses is_interesting_transaction, build_live_window unchanged


@dataclass
class CatchupPolicy:
    """Controls behavior when the tracker has fallen behind the real
    chain head by more than this many blocks (e.g. because the overall
    pipeline -- ingestion + detection together -- has been slower than
    block arrival for a sustained period, not just one slow window).

    max_catchup_blocks: if the gap between last_processed_block and the
        current chain head exceeds this, the tracker does NOT try to
        process every single block in between (which could take a very
        long time and fall EVEN further behind while doing so -- a
        death spiral). Instead it logs an explicit WARNING (this is a
        real operational signal worth knowing about, not something to
        hide) and JUMPS FORWARD to a lookback_blocks-wide window ending
        at chain_head -- accepting the skipped END-blocks as a known,
        LOGGED gap rather than a silent one. This is a deliberate
        tradeoff: unbounded catchup risk vs. an honest, visible gap.

        DEFAULT = 32 BLOCKS (~6.4 minutes, one epoch) -- tied to
        Ethereum's real post-Merge protocol finality structure, not an
        arbitrary guess (confirmed 2026-08-19, see project chat log):
        a block is "justified/safe" after one epoch (32 slots, 32
        blocks at ~12s/slot = ~6.4 min), and reaches full, protocol-
        guaranteed, mathematically-irreversible finality after TWO
        epochs (64 blocks, ~12.8 min). 32 was chosen (not 64) as the
        DEFAULT catchup threshold specifically because it's the
        MORE CONSERVATIVE of the two real boundaries -- falling behind
        by more than one epoch's worth of blocks is already a strong
        signal something is operationally wrong (sustained
        under-capacity, not a brief blip), and triggering the honest
        gap-log at 32 rather than waiting until 64 gives you an earlier
        warning. If you want the loosest possible bound that still
        respects the HARD finality guarantee (i.e. "never let the
        tracker fall behind further than the point past which no reorg
        is even theoretically possible"), pass
        CatchupPolicy(max_catchup_blocks=64) explicitly instead of
        using this default.
    """
    max_catchup_blocks: int = 32


class ContinuousBlockTracker:
    """Tracks last_processed_block across calls, per the module
    docstring's gap-free + rolling-lookback design. One instance should
    be created ONCE per deployment run (not per cycle) -- it holds the
    state that makes continuity possible.
    """

    def __init__(self, lookback_blocks: int = 3, catchup_policy: Optional[CatchupPolicy] = None):
        if lookback_blocks < 1:
            raise ValueError(f"lookback_blocks must be >= 1, got {lookback_blocks}")
        self.lookback_blocks = lookback_blocks
        self.catchup_policy = catchup_policy or CatchupPolicy()
        self.last_processed_block: Optional[int] = None
        self.last_head_block: Optional[int] = None  # most recent chain head seen (for lag metric)
        self.total_blocks_processed = 0
        self.total_gap_events = 0  # count of times max_catchup_blocks was exceeded (operational signal)

    def _window_for_end(self, end_block: int) -> Tuple[int, int]:
        """Inclusive [start, end] of width lookback_blocks ending at end_block."""
        start = max(0, end_block - self.lookback_blocks + 1)
        return (start, end_block)

    def next_block_range(self, rpc_url: Optional[str] = None) -> Optional[tuple]:
        """Returns (start_block, end_block) INCLUSIVE for the next rolling
        lookback window, or None if there's nothing new yet (chain head
        hasn't advanced past what's already been processed -- expected
        and normal between blocks, not an error).

        Steady-state (and mild catchup): advances END by exactly one
        block per call; START = end - lookback_blocks + 1. Window width
        is therefore always lookback_blocks (except near genesis).
        Consecutive windows overlap by lookback_blocks - 1.

        Callers that have fallen behind should drain by calling this in
        a loop until it returns None (see run_producer), rather than
        sleeping between catchup steps.
        """
        head_block = chain_tool.fetch_next_block(rpc_url=rpc_url, full_transactions=False)
        if head_block is None:
            miss = chain_tool.last_fetch_miss()
            kind = miss.get("kind") or "unknown"
            if kind == "ahead_of_head":
                # Normal when drain loop is caught up; not a quota failure.
                print(
                    f"[continuous_ingest] no new block yet "
                    f"(ahead_of_head target={miss.get('target')} "
                    f"real_head={miss.get('real_head')}) -- normal."
                )
            elif kind == "quota":
                print(
                    f"[continuous_ingest] RPC QUOTA/RATE LIMIT while reading head: "
                    f"{miss.get('err')}"
                )
            else:
                print(
                    f"[continuous_ingest] Failed to fetch head this cycle "
                    f"kind={kind} err={miss.get('err')} "
                    f"(see {chain_tool.RPC_FETCH_DEBUG_LOG})"
                )
            return None
        head_num = head_block["block_number"]
        self.last_head_block = head_num

        if self.last_processed_block is None:
            # First call ever: rolling window ending at head.
            return self._window_for_end(head_num)

        if head_num <= self.last_processed_block:
            return None  # no new block yet -- normal, not an error

        gap = head_num - self.last_processed_block
        if gap > self.catchup_policy.max_catchup_blocks:
            self.total_gap_events += 1
            skip_from = self.last_processed_block + 1
            skip_to = head_num - 1
            print(f"[continuous_ingest] WARNING: fell behind by {gap} blocks "
                  f"(last_processed={self.last_processed_block}, head={head_num}), "
                  f"exceeding max_catchup_blocks={self.catchup_policy.max_catchup_blocks}. "
                  f"JUMPING FORWARD -- window ends that would have been "
                  f"{skip_from}..{skip_to} will be SKIPPED (gap event "
                  f"#{self.total_gap_events} this run). If this happens often, "
                  f"detection throughput needs to increase (see concurrent worker "
                  f"pool) or lookback_blocks/poll_interval needs retuning.")
            return self._window_for_end(head_num)

        # Advance frontier by ONE end-block; always full rolling lookback.
        return self._window_for_end(self.last_processed_block + 1)

    def mark_processed(self, end_block: int):
        """Call this AFTER successfully fetching+filtering the range up
        to end_block (whether or not it produced any windows -- the
        block itself has been LOOKED AT, which is what matters for the
        gap-free guarantee, independent of whether anything interesting
        was found in it).
        """
        self.last_processed_block = end_block
        self.total_blocks_processed += 1


class BoundedBlockTracker:
    """Same next_block_range/mark_processed interface as
    ContinuousBlockTracker, but walks a FIXED [start_block, end_block]
    historical range one block at a time instead of chasing the live RPC
    head. Drop-in replacement for run_producer's tracker arg -- this is
    what makes a historical consecutive replay run through the exact same
    window-building/classify/report code path live does, the only
    difference being where block numbers come from.

    No gap handling: a bounded historical replay never "falls behind" (it
    isn't racing a live head), so total_gap_events stays 0 by construction.
    """

    def __init__(self, start_block: int, end_block: int, lookback_blocks: int = 3):
        if start_block > end_block:
            raise ValueError(f"start_block {start_block} > end_block {end_block}")
        if lookback_blocks < 1:
            raise ValueError(f"lookback_blocks must be >= 1, got {lookback_blocks}")
        self.start_block = start_block
        self.end_block = end_block
        self.lookback_blocks = lookback_blocks
        self.last_processed_block: Optional[int] = None
        self.last_head_block: Optional[int] = end_block
        self.total_blocks_processed = 0
        self.total_gap_events = 0

    def is_finished(self) -> bool:
        return (
            self.last_processed_block is not None
            and self.last_processed_block >= self.end_block
        )

    def next_block_range(self, rpc_url: Optional[str] = None) -> Optional[tuple]:
        next_end = (
            self.start_block
            if self.last_processed_block is None
            else self.last_processed_block + 1
        )
        if next_end > self.end_block:
            return None
        lo = max(self.start_block, next_end - self.lookback_blocks + 1)
        return (lo, next_end)

    def mark_processed(self, end_block: int):
        self.last_processed_block = end_block
        self.total_blocks_processed += 1


def build_windows_for_range(
    start_block: int,
    end_block: int,
    rpc_url: Optional[str] = None,
    max_transactions_per_window: int = 30,
    *,
    tip_first: bool = True,
    window_builder: str = "proximity",
    ext_back_blocks: int = 5,
) -> List[Dict]:
    """Fetches [start_block, end_block] cheaply, filters, enriches, and
    returns a list of window dicts (usually 0 or 1 for a small range,
    but could be more if the range spans many blocks after a catchup
    jump -- each window still respects
    live_ingest.build_live_window's max_transactions safety cap
    independently, this function does NOT batch everything in the range
    into one giant window).

    window_builder:
      "proximity" (default) -- live_proximity_window tip-first hot path
      "token_centric" -- L0/L1: group by non-base token, agent classifies
      "hybrid" -- proximity + token_centric + supplements (legacy baseline)
      "resource_key" -- unified typed resource-key grouper (all 8 labels)

    ext_back_blocks: resource_key/event_anchored only -- how many blocks
      before end_block are fetched for the builders (default 5 = legacy
      6-block span; 3 = latest block + 3 previous = 4 blocks).

    Attaches ``_phase_timing`` on each returned window:
      lean_fetch_s, rpc_build_total_s (from proximity), build_wall_s.
    """
    import time

    t0 = time.monotonic()
    block_range_results = chain_tool.fetch_block_range(
        start_block, end_block, rpc_url=rpc_url, full_transactions=False
    )
    t_lean = time.monotonic()
    lean_s = round(t_lean - t0, 4)

    if window_builder == "token_centric":
        import token_centric_window

        windows = token_centric_window.build_token_centric_windows(
            block_range_results,
            rpc_url=rpc_url,
            tip_first=tip_first,
        )
    elif window_builder == "hybrid":
        import token_centric_window
        import window_supplements

        prox = live_ingest.build_live_window(
            block_range_results,
            rpc_url=rpc_url,
            max_transactions=max_transactions_per_window,
            tip_first=tip_first,
        )
        token_windows = token_centric_window.build_token_centric_windows(
            block_range_results,
            rpc_url=rpc_url,
            tip_first=tip_first,
        )
        # Supplements use +1 block lookback (4-wide) for L3 cross-block legs
        ext_start = max(0, end_block - 3)
        if ext_start < start_block:
            ext_blocks = chain_tool.fetch_block_range(
                ext_start, end_block, rpc_url=rpc_url, full_transactions=False
            )
        else:
            ext_blocks = block_range_results
        supplement_windows = window_supplements.build_all_supplement_windows(
            ext_blocks,
            rpc_url=rpc_url,
            tip_first=tip_first,
        )
        windows = (
            ([prox] if prox is not None else [])
            + token_windows
            + supplement_windows
        )
    elif window_builder in ("resource_key", "event_anchored"):
        import resource_key_window

        # P2/P5: 6-block fetch for nft_collection + L3 cross-block legs (lookback=5 from tip)
        ext_start = max(0, end_block - ext_back_blocks)
        if ext_start < start_block:
            ext_blocks = chain_tool.fetch_block_range(
                ext_start, end_block, rpc_url=rpc_url, full_transactions=False
            )
        else:
            ext_blocks = block_range_results
        if window_builder == "event_anchored" and chain_tool.REUSE_BLOCK_RECEIPTS:
            # Receipt reuse (opt-in): fetch the block receipts the event-anchored pass needs anyway
            # (same blocks: [first tx block - ORACLE_SCAN_BACK, tip], same cache) BEFORE the resource-key
            # enrichment, and let chain_tool serve its per-tx receipt lookups from them.
            import event_anchored_window
            try:
                _lean, _s, _t = event_anchored_window._lean_index(ext_blocks)
                if _lean:
                    _w3 = chain_tool.connect(rpc_url)
                    for _bn in range(max(0, _s - event_anchored_window.ORACLE_SCAN_BACK), _t + 1):
                        chain_tool.seed_block_receipts(event_anchored_window._block_receipts(_w3, _bn))
            except Exception as e:  # reuse is an optimisation only: fall back to per-tx receipts
                print(f"[event_anchored] receipt prefetch failed ({type(e).__name__}: {e}); per-tx receipts")
        windows = resource_key_window.build_resource_key_windows(
            ext_blocks,
            rpc_url=rpc_url,
            tip_first=tip_first,
            max_window_tx=max_transactions_per_window,
        )
        if window_builder == "event_anchored":
            # Event-anchored + receipt-aware pass (L3/L4/L6/L0 -- the labels
            # where the failed-victim / oracle-log signal is decisive). Merged
            # with the resource_key windows so L1/L2/L5/L7 coverage is
            # untouched. See event_anchored_window.py.
            import event_anchored_window

            try:
                ea_windows = event_anchored_window.build_event_anchored_windows(
                    ext_blocks,
                    rpc_url=rpc_url,
                    tip_first=tip_first,
                    max_window_tx=max_transactions_per_window,
                )
            except Exception as e:  # never let the new path break a build
                print(f"[event_anchored] FAILED ({type(e).__name__}: {e}); "
                      f"resource_key windows only")
                ea_windows = []
            seen_fs = {
                frozenset(
                    (t.get("hash") or "").lower()
                    for t in (w.get("transactions") or [])
                )
                for w in windows
            }
            for w in ea_windows:
                fs = frozenset(
                    (t.get("hash") or "").lower()
                    for t in (w.get("transactions") or [])
                )
                if fs and fs not in seen_fs:
                    seen_fs.add(fs)
                    windows.append(w)
    else:
        window = live_ingest.build_live_window(
            block_range_results,
            rpc_url=rpc_url,
            max_transactions=max_transactions_per_window,
            tip_first=tip_first,
        )
        windows = [window] if window is not None else []

    t1 = time.monotonic()
    wall_s = round(t1 - t0, 4)
    out: List[Dict] = []
    for window in windows:
        if window is None:
            continue
        meta = window.setdefault("_live_construction", {})
        timing = dict(meta.get("timing") or {})
        timing["lean_fetch_s"] = lean_s
        timing["build_wall_s"] = wall_s
        timing["rpc_plus_lean_s"] = wall_s
        meta["timing"] = timing
        meta["window_builder"] = window_builder
        window["_phase_timing"] = timing
        out.append(window)
    return out


if __name__ == "__main__":
    # Smoke test: python continuous_ingest.py <rpc_url> [n_cycles] [poll_interval]
    # Confirms rolling lookback width + contiguous END advance.
    import sys

    if len(sys.argv) not in (2, 3, 4):
        print("Usage: python continuous_ingest.py <rpc_url> [n_cycles] [poll_interval_seconds]")
        sys.exit(1)

    rpc_url_arg = sys.argv[1]
    n_cycles = int(sys.argv[2]) if len(sys.argv) >= 3 else 5
    poll_interval = int(sys.argv[3]) if len(sys.argv) == 4 else 12

    tracker = ContinuousBlockTracker(lookback_blocks=3)
    prev_end = None

    for i in range(n_cycles):
        print(f"\n--- Cycle {i + 1}/{n_cycles} ---")
        block_range = tracker.next_block_range(rpc_url=rpc_url_arg)
        if block_range is None:
            print("  No new blocks yet.")
        else:
            start, end = block_range
            width = end - start + 1
            print(f"  Range: {start}-{end} (width={width})")
            if width != tracker.lookback_blocks and start != 0:
                print(f"  WARNING: expected width={tracker.lookback_blocks}")
            if prev_end is not None:
                if end == prev_end + 1:
                    print(f"  End continuity: OK (end == prev_end + 1); "
                          f"overlap start expected at {end - tracker.lookback_blocks + 1}")
                else:
                    print(f"  End continuity: UNEXPECTED (expected end={prev_end + 1}, got {end})")
            windows = build_windows_for_range(start, end, rpc_url=rpc_url_arg)
            print(f"  Windows built: {len(windows)}")
            tracker.mark_processed(end)
            prev_end = end
        time.sleep(poll_interval)

    print(f"\n=== Smoke test complete: {tracker.total_blocks_processed} ranges processed, "
          f"{tracker.total_gap_events} gap events. ===")
