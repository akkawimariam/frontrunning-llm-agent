"""
rpc_sim.py -- record / replay the JSON-RPC layer under chain_tool.

Every chain call in the pipeline goes through ``w3.provider.make_request``.
We swap that provider for a SimProvider that either

  record : forwards to the real node, stores (method, params) -> raw response
           text + measured network latency
  replay : answers from the store; optionally sleeps ``latency_scale`` x the
           recorded latency (0 = communication-free, 1 = as recorded, 2 = 2x
           worse network), so concurrency structure (16 fetch threads) is kept.

No pipeline file is modified; ``install`` patches the live w3 object only.
GPU-free: imports nothing from torch / transformers.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import gzip
import json
import threading
import time
from pathlib import Path
from typing import Dict, Optional

from web3 import Web3
from web3.providers.rpc import HTTPProvider


def _key(method: str, params) -> str:
    return method + "|" + json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)


class SimProvider(HTTPProvider):
    def __init__(self, endpoint_uri: str, mode: str, store: Optional[Dict[str, dict]] = None,
                 latency_scale: float = 0.0, head: Optional[int] = None):
        super().__init__(endpoint_uri)
        assert mode in ("record", "replay")
        self.mode = mode
        self.store: Dict[str, dict] = store if store is not None else {}
        self.latency_scale = latency_scale
        self.head = head
        self._lock = threading.Lock()
        self.n_calls = 0
        self.sum_recorded_latency = 0.0   # sum of per-call latencies served
        self.by_method: Dict[str, int] = {}
        self.call_log = []                # (method, latency) in call order (record mode)
        # opt-in: called as on_block(number:int, timestamp:int) for every successful eth_getBlockByNumber,
        # so callers keep block timestamps as they are fetched instead of re-scanning the whole store per block
        self.on_block = None

    def reset_counters(self):
        with self._lock:
            self.n_calls = 0
            self.sum_recorded_latency = 0.0
            self.by_method = {}

    def make_request(self, method, params):
        k = _key(method, params)
        if self.mode == "record":
            t0 = time.perf_counter()
            resp = super().make_request(method, params)
            dt = time.perf_counter() - t0
            if isinstance(resp, dict) and "error" not in resp:
                with self._lock:
                    self.store[k] = {"lat": dt, "r": json.dumps(resp)}
                if self.on_block is not None and method == "eth_getBlockByNumber":
                    try:
                        r = resp.get("result") or {}
                        if r.get("number") and r.get("timestamp"):
                            self.on_block(int(r["number"], 16), int(r["timestamp"], 16))
                    except Exception:
                        pass
            with self._lock:
                self.n_calls += 1
                self.sum_recorded_latency += dt
                self.by_method[method] = self.by_method.get(method, 0) + 1
            return resp
        entry = self.store.get(k)
        if entry is None:
            if method == "eth_blockNumber" and self.head is not None:
                return {"jsonrpc": "2.0", "id": 1, "result": hex(self.head)}
            raise RuntimeError(f"[rpc_sim] call not in recording: {k[:200]}")
        if self.latency_scale > 0:
            time.sleep(entry["lat"] * self.latency_scale)
        with self._lock:
            self.n_calls += 1
            self.sum_recorded_latency += entry["lat"]
            self.by_method[method] = self.by_method.get(method, 0) + 1
        return json.loads(entry["r"])   # real HTTP path also pays a JSON decode


def save_store(store: Dict[str, dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for k, v in store.items():
            f.write(json.dumps({"k": k, "lat": v["lat"], "r": v["r"]}) + "\n")


def load_store(path: Path, tolerant: bool = False) -> Dict[str, dict]:
    """tolerant=True (opt-in): stop at a truncated end of file (live_final.rpc.jsonl.gz was cut off when the run
    exited) and keep every complete entry before it, instead of raising."""
    store = {}
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    if tolerant:
                        break
                    raise
                store[d["k"]] = {"lat": d["lat"], "r": d["r"]}
    except (EOFError, OSError) as e:
        if not tolerant:
            raise
        print(f"[rpc_sim] {Path(path).name}: truncated ({type(e).__name__}); kept {len(store)} complete entries", flush=True)
    return store


def install(chain_tool, rpc_url: str, mode: str, store=None, latency_scale: float = 0.0,
            head: Optional[int] = None, rate_limit: bool = True) -> SimProvider:
    """Connect chain_tool (resets its caches), then swap in the SimProvider.

    rate_limit=False replaces chain_tool's 80 req/s limiter with a no-op one
    (needed for the communication-free condition, otherwise the limiter's
    12.5 ms/call spacing would masquerade as latency).
    """
    w3 = chain_tool.connect(rpc_url, force_reconnect=True)
    prov = SimProvider(rpc_url, mode, store, latency_scale, head)
    w3.provider = prov
    if not rate_limit:
        chain_tool._CHAIN_STATE["rate_limiter"] = chain_tool.RateLimiter(requests_per_second=1e9)
    return prov
