"""L6-vs-L7 evidence tool (part of the BASELINE system, fixed before cycle 1).
When the model says 6 or 7, fetch receipt logs of the window's txs and apply the labelers' definition:
  L7 = some tx has a liquidation event AND a DEX swap event earlier in the SAME tx
  L6 = some tx has a liquidation event, no swap before it, and an EARLIER tx in the window is an oracle update
       (AnswerUpdated log or oracle-update selector)
Exactly one shape -> that label; none/both/missing receipts -> keep the model's answer.
Topics copied from 2- Mining liquidation cases/phase10_atomic_sandwich_detector.py (validated on test: .925 -> .933)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, os, sys, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests

HERE = Path(__file__).resolve().parent
import chain_tool

LIQ = {"0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237",
       "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286",
       "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"}
SWAP = {"0xd78ad95fa46c994b6551d0da85fc275fe613ce37657fb8d5e3d130840159d822",
        "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67",
        "0x908fb5ee8f16c6bc9bc3690973819f32a4d4b10188134543c88706e0e1d43378",
        "0x2170c741c41531aec20e7c107c24eecfdd15e69c9bb0a8dd37b1840b9e0b207b",
        "0x8b3e96f2b889fa771c53c981b40daf005f63f637f1869f707052d15a3dd97140",
        "0xd013ca23e77a65003c2c659c5442c00c805371b7fc1ebd4c206c41d1536bd90b",
        "0xb2e76ae99761dc136e598d4a629bb347eccb9532a5f8bbd72e18467c3c34cc98"}
ANSWER_UPDATED = "0x0559884fd3a460db3073b7fc896cc77986f16e378210ded43186175bf646fc5f"
ORACLE_SEL = {"0xc9807539", "0x202ee0ed"}
# L67_RECEIPT_CACHE = file that fetched receipts are appended to (and read);
# L67_RECEIPT_CACHE_READONLY = extra files (os.pathsep-separated) that are only read.
CACHE = (Path(os.environ["L67_RECEIPT_CACHE"]) if os.environ.get("L67_RECEIPT_CACHE")
         else _paths.RECEIPTS / "receipts_cache.jsonl")   # live receipts fetched by the tool
CACHE_READONLY = [Path(x) for x in os.environ.get("L67_RECEIPT_CACHE_READONLY", "").split(os.pathsep) if x]
_key = lambda t: (t.get("blockNumber") or 0, t.get("transactionIndex") or 0)


def load_cache(extra=()):
    rec = {}
    for p in (*CACHE_READONLY, _paths.LABELLED_EXTRA_RECEIPTS, CACHE, *extra):
        p = Path(p)
        if p.exists():
            for l in open(p):
                try:
                    r = json.loads(l); rec[r["hash"]] = r
                except Exception:
                    pass
    return rec


def _hx(x):
    if hasattr(x, "hex") and not isinstance(x, str):
        x = x.hex()
    s = str(x or "").lower()
    return s if s.startswith("0x") else "0x" + s


def from_block_receipts(br, hashes=None):
    """receipts already fetched by the window builder (event_anchored_window._block_receipts format,
    web3-formatted logs) -> this tool's cache format {hash, status, logs[i, a, t]}, the same fields fetch() stores."""
    want = None if hashes is None else {str(h).lower() for h in hashes}
    out = {}
    for h, d in (br or {}).items():
        h = str(h).lower()
        if want is not None and h not in want:
            continue
        logs = []
        for lg in d.get("logs") or []:
            g = lg.get if hasattr(lg, "get") else (lambda k, dflt=None: getattr(lg, k, dflt))
            li = g("logIndex")
            logs.append({"i": int(li, 16) if isinstance(li, str) else int(li or 0), "a": _hx(g("address")),
                         "t": [_hx(t) for t in (g("topics") or [])]})
        st = d.get("status")
        out[h] = {"hash": h, "status": hex(int(st)) if st is not None else None, "logs": logs}
    return out


def fetch(hashes, rec, workers=8, rps=12):
    """fetch missing receipts (topics only) into CACHE; free-plan friendly; returns #failed."""
    todo = sorted({h.lower() for h in hashes} - set(rec))
    if not todo:
        return 0
    lock = threading.Lock(); last = [0.0]; loc = threading.local(); failed = [0]

    def one(h):
        if not hasattr(loc, "s"):
            loc.s = requests.Session()
        delay = 2.0
        for _ in range(6):
            with lock:
                g = 1.0 / rps - (time.time() - last[0])
                if g > 0:
                    time.sleep(g)
                last[0] = time.time()
            try:
                j = loc.s.post(chain_tool.RPC_URL_ENV_VAR, json={"jsonrpc": "2.0", "id": 1, "method": "eth_getTransactionReceipt", "params": [h]}, timeout=60).json()
                res = j.get("result")
                if res is None:
                    raise IOError(str(j.get("error"))[:120])
                return {"hash": h, "status": res.get("status"), "logs": [
                    {"i": int(lg["logIndex"], 16), "a": lg["address"].lower(), "t": [t.lower() for t in lg["topics"]]} for lg in res.get("logs") or []]}
            except Exception:
                time.sleep(delay); delay = min(delay * 2, 60)
        return None

    with ThreadPoolExecutor(workers) as ex, open(CACHE, "a") as f:
        for r in ex.map(one, todo):
            if r:
                rec[r["hash"]] = r; f.write(json.dumps(r) + "\n")
            else:
                failed[0] += 1
    return failed[0]


def decide(window, rec):
    txs = sorted([t for t in window.get("transactions") or [] if isinstance(t, dict)], key=_key)
    if any(t["hash"].lower() not in rec for t in txs):
        return None, "missing receipts"
    ev6 = ev7 = False
    for i, t in enumerate(txs):
        logs = rec[t["hash"].lower()]["logs"]
        liq = [lg["i"] for lg in logs if lg["t"] and lg["t"][0] in LIQ]
        if not liq:
            continue
        if any(lg["i"] < min(liq) for lg in logs if lg["t"] and lg["t"][0] in SWAP):
            ev7 = True
            continue
        if any((t2.get("input") or "")[:10] in ORACLE_SEL or
               any(lg["t"] and lg["t"][0] == ANSWER_UPDATED for lg in rec[t2["hash"].lower()]["logs"]) for t2 in txs[:i]):
            ev6 = True
    if ev7 and not ev6:
        return "7", "swap-before-liquidation in one tx"
    if ev6 and not ev7:
        return "6", "liquidation after oracle update, no swap before it"
    return None, "both shapes" if (ev6 and ev7) else "no liquidation event"
