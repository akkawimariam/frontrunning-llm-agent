#!/usr/bin/env python3
"""Re-enrich v7_windows.jsonl: fill missing `status`/`gasUsed`/`token_transfers`
(via receipt-by-hash) and missing `timestamp` (via block-number lookup).

The gold_guided / manual_fallback / benign_raw_block build paths took raw lean
transactions without receipt enrichment, so L0/L3/L6 role txs lost `status`
(the revert signal) and EVERY label's role txs lost `timestamp`. Measured on
the assembled v6 train split:
  role status=None:  L0 64%  L3 70%  L6 52%  (others 5-14%)
  role timestamp=0:  100% every label
This pass patches both, keyed by hash / block so it's a bounded ~104k RPC calls.

In:  v6_windows.jsonl
Out: v6_windows_enriched.jsonl   (same schema, fields filled)
Resumable via receipt_cache.jsonl / blockts_cache.jsonl.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)
sys.path.insert(0, str(HERE.parent / "7- Building AI Agent"))
import chain_tool

RPC = chain_tool.RPC_URL_ENV_VAR
WORKERS = 16
IN = HERE / "v7_windows.jsonl"
OUT = HERE / "v7_windows_enriched.jsonl"
RCACHE = HERE / "v7_enrich_receipt_cache.jsonl"
TCACHE = HERE / "v7_enrich_blockts_cache.jsonl"


def bn_int(b):
    try:
        return int(str(b), 16) if str(b).startswith("0x") else int(b)
    except Exception:
        return None


def load_cache(path, key):
    d = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    d[r[key]] = r
                except Exception:
                    pass
    return d


def main():
    # ---- load + dedupe windows (latest per case_id, drop failed) ----
    best = {}
    with IN.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("status") == "failed" or not r.get("transactions"):
                continue
            best[r["case_id"]] = r
    windows = list(best.values())
    print(f"[load] {len(windows)} windows", flush=True)

    def _all_tx_lists(r):
        yield r["transactions"]
        for sib in (r.get("siblings") or []):
            yield sib

    need_receipt = {}
    need_ts = set()
    for r in windows:
        for txlist in _all_tx_lists(r):
            for t in txlist:
                h = (t.get("hash") or "").lower()
                if t.get("status") is None and h:
                    need_receipt[h] = t
                bn = bn_int(t.get("blockNumber"))
                if not t.get("timestamp") and bn is not None:
                    need_ts.add(bn)
    print(f"[need] {len(need_receipt)} receipts, {len(need_ts)} block timestamps", flush=True)

    rcache = load_cache(RCACHE, "hash")
    tcache = {int(k): v for k, v in
              ((r["bn"], r["ts"]) for r in load_cache(TCACHE, "bn").values())}
    print(f"[resume] {len(rcache)} receipts, {len(tcache)} timestamps cached", flush=True)

    chain_tool.set_max_concurrent_fetches(WORKERS)
    chain_tool.connect(RPC, force_reconnect=True)
    w3 = chain_tool.connect(RPC)
    lock = threading.Lock()

    # ---- receipts ----
    todo_r = [h for h in need_receipt if h not in rcache]
    print(f"[receipts] fetching {len(todo_r)}", flush=True)
    if todo_r:
        rf = RCACHE.open("a", encoding="utf-8")
        done = 0
        t0 = time.monotonic()

        def _one_r(h):
            try:
                e = chain_tool.enrich_transaction_from_body(dict(need_receipt[h]), rpc_url=RPC)
                if e is not None:
                    return h, {"status": e.get("status"), "gasUsed": e.get("gasUsed"),
                               "token_transfers": e.get("token_transfers") or []}
            except Exception:
                pass
            return h, None

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = {pool.submit(_one_r, h): h for h in todo_r}
            for fut in as_completed(futs):
                h, e = fut.result()
                with lock:
                    done += 1
                    if e is not None:
                        rcache[h] = e
                        rf.write(json.dumps({"hash": h, **e}) + "\n")
                        rf.flush()
                    if done % 2000 == 0 or done == len(todo_r):
                        rate = done / max(time.monotonic() - t0, 1e-6)
                        print(f"[receipts] {done}/{len(todo_r)} {rate:.1f}/s "
                              f"eta {(len(todo_r)-done)/max(rate,1e-6)/60:.1f}m", flush=True)
        rf.close()

    # ---- block timestamps ----
    todo_t = [bn for bn in need_ts if bn not in tcache]
    print(f"[timestamps] fetching {len(todo_t)}", flush=True)
    if todo_t:
        tf = TCACHE.open("a", encoding="utf-8")
        done = 0
        t0 = time.monotonic()

        def _one_t(bn):
            for _ in range(3):
                try:
                    blk = w3.eth.get_block(bn)
                    ts = getattr(blk, "timestamp", None)
                    if ts is None and isinstance(blk, dict):
                        ts = blk.get("timestamp")
                    if ts is not None:
                        return bn, int(ts)
                except Exception:
                    time.sleep(1.0)
            return bn, None

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = {pool.submit(_one_t, bn): bn for bn in todo_t}
            for fut in as_completed(futs):
                bn, ts = fut.result()
                with lock:
                    done += 1
                    if ts is not None:
                        tcache[bn] = ts
                        tf.write(json.dumps({"bn": bn, "ts": ts}) + "\n")
                        tf.flush()
                    if done % 2000 == 0 or done == len(todo_t):
                        rate = done / max(time.monotonic() - t0, 1e-6)
                        print(f"[timestamps] {done}/{len(todo_t)} {rate:.1f}/s "
                              f"eta {(len(todo_t)-done)/max(rate,1e-6)/60:.1f}m", flush=True)
        tf.close()

    # ---- apply + write (transactions AND siblings) ----
    n_stat = n_ts = 0
    with OUT.open("w", encoding="utf-8") as f:
        for r in windows:
            for txlist in _all_tx_lists(r):
                for t in txlist:
                    h = (t.get("hash") or "").lower()
                    if t.get("status") is None and h in rcache:
                        e = rcache[h]
                        t["status"] = e["status"]
                        if e.get("gasUsed") is not None:
                            t["gasUsed"] = e["gasUsed"]
                        if e.get("token_transfers"):
                            t["token_transfers"] = e["token_transfers"]
                        n_stat += 1
                    bn = bn_int(t.get("blockNumber"))
                    if not t.get("timestamp") and bn in tcache:
                        t["timestamp"] = tcache[bn]
                        n_ts += 1
            f.write(json.dumps(r) + "\n")
    print(f"[done] wrote {OUT}. filled {n_stat} statuses, {n_ts} timestamps.", flush=True)


if __name__ == "__main__":
    main()
