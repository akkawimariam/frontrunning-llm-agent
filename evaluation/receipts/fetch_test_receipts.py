"""Fetch receipt logs (topics only, no data) for every tx in the test windows that the model predicted as
L6/L7 or that are truly L6/L7. Resumable: results appended to results/test_l67_receipts.jsonl.
Free-plan friendly: WORKERS parallel requests, global rate cap RPS, exponential backoff on 429/quota,
stops cleanly after MAX_CONSEC_QUOTA consecutive quota errors (rerun later to resume)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

HERE = Path(__file__).resolve().parent
import chain_tool

URL = chain_tool.RPC_URL_ENV_VAR
WORKERS, RPS, MAX_TRIES, MAX_CONSEC_QUOTA = 10, 15, 6, 25
OUT = _paths.TEST_RECEIPTS

test = {w["window_id"]: w for w in json.load(open(_paths.TEST_FILE))}
rows = [json.loads(l) for l in open(_paths.STORED_OUTPUTS / "test_tier2.jsonl", encoding="utf-8")]
wids = [r["window_id"] for r in rows if str(r["pred"]) in ("6", "7") or str(r["true"]) in ("6", "7")]
todo = sorted({x["hash"].lower() for wid in wids for x in test[wid]["transactions"]})
done = set()
if OUT.exists():
    for l in open(OUT):
        try:
            done.add(json.loads(l)["hash"])
        except Exception:
            pass
todo = [h for h in todo if h not in done]
print(f"windows {len(wids)}  txs to fetch {len(todo)}  already done {len(done)}", flush=True)

lock, rl_lock = threading.Lock(), threading.Lock()
state = {"last": 0.0, "consec_quota": 0, "stop": False, "ok": 0, "fail": 0}
local = threading.local()


def wait_rate():
    with rl_lock:
        now = time.time()
        gap = 1.0 / RPS - (now - state["last"])
        if gap > 0:
            time.sleep(gap)
        state["last"] = time.time()


def fetch(h):
    if not hasattr(local, "s"):
        local.s = requests.Session()
    delay = 2.0
    for _ in range(MAX_TRIES):
        if state["stop"]:
            return None
        wait_rate()
        try:
            r = local.s.post(URL, json={"jsonrpc": "2.0", "id": 1, "method": "eth_getTransactionReceipt", "params": [h]}, timeout=60)
            txt = r.text
            if r.status_code == 429 or chain_tool.is_quota_or_rate_limit_error(txt if r.status_code != 200 else ""):
                raise RuntimeError(f"quota {r.status_code}")
            j = r.json()
            if "error" in j:
                if chain_tool.is_quota_or_rate_limit_error(json.dumps(j["error"])):
                    raise RuntimeError("quota " + str(j["error"])[:100])
                raise IOError(str(j["error"])[:200])
            res = j.get("result")
            if res is None:
                raise IOError("null result")
            with lock:
                state["consec_quota"] = 0
            return {"hash": h, "status": res.get("status"), "logs": [
                {"i": int(lg["logIndex"], 16), "a": lg["address"].lower(), "t": [t.lower() for t in lg["topics"]]}
                for lg in res.get("logs") or []]}
        except RuntimeError:
            with lock:
                state["consec_quota"] += 1
                if state["consec_quota"] >= MAX_CONSEC_QUOTA:
                    state["stop"] = True
            time.sleep(delay); delay = min(delay * 2, 60)
        except Exception:
            time.sleep(delay); delay = min(delay * 2, 60)
    return None


t0 = time.time()
with open(OUT, "a") as f, ThreadPoolExecutor(WORKERS) as ex:
    futs = {ex.submit(fetch, h): h for h in todo}
    for k, fu in enumerate(as_completed(futs), 1):
        res = fu.result()
        with lock:
            if res:
                f.write(json.dumps(res) + "\n"); f.flush(); state["ok"] += 1
            else:
                state["fail"] += 1
        if k % 250 == 0 or k == len(todo):
            el = time.time() - t0
            print(f"{k}/{len(todo)}  ok {state['ok']} fail {state['fail']}  {el/60:.1f} min  ~{len(todo)*el/k/60 - el/60:.1f} min left", flush=True)
print("STOPPED: quota/rate limit persisted - rerun later to resume" if state["stop"] else "FETCH DONE", flush=True)
