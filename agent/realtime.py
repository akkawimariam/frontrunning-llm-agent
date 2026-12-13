"""Real-time pipeline of the deployed agent (Section 4.4.3), on the live chain (--live --minutes N) or on recorded blocks.
The complete commands of the paper's runs are in evaluation/realtime_benchmark.py. Development history of the script:

fastpipe5 on the LIVE chain. Based on:
fastpipe5.py (2026-10-06) -- fastpipe4 + --skip-covered (windows contained in another checked window are skipped). Based on:
fastpipe4.py (2026-10-06) -- fastpipe3 + batch tokenization + --warm GPU keep-alive. Based on:
fastpipe3.py (2026-10-06) -- fastpipe2 + REAL-TIME PACING (each block released at its real timestamp) + priority
scheduling (--policy fifo | a: attack-like windows first | ab: newest block first, then attack-like first) +
time-to-alarm measurement. Based on:
fastpipe2.py (2026-10-06) -- fastpipe.py + lean GPU messaging + start-up prefix pre-warm + optional prose drafting.

  producer (CPU): replay recording (comms-free), build windows, cross-tip dedup, JSON-normalise, build prompt text and
                  token ids with the same functions as ref_live / fastpath.prepare. Sends the GPU only
                  (tip, digest, prefix-key, int32 token-id array); the prefix text once per new prefix; the full window
                  goes straight to the post process (the GPU process never unpickles windows).
  gpu      (main): all known prefixes pre-warmed at start-up (results/prefix_texts.json); fastpath verdict on the
                  token ids (levers 3/4, --spec prose drafting); rare exact label-stop generate on the SAME ids.
  post     (CPU): frozen feedback layer per answer; final decisions + block finish times.
Per block: t_start = producer starts building it; t_end = post finalises its last window; gpu_busy = GPU time on it.
usage: fastpipe2.py --range s9 --tips a,b --out results/x.jsonl [--early-digit] [--prose-label] [--spec]

Latency measures of the deployed agent (all OFF unless given; evaluation/realtime_benchmark.py gives the full command):
  --reuse-receipts      builder: per-tx receipts served from the eth_getBlockReceipts calls it makes anyway;
                        log tool: the post process gets those receipts from the producer (no per-tx RPC refetch)
  --receipts-in-memory  guard rules: new receipts added in memory instead of reloading the receipt cache per L6/L7
  --ts-on-fetch         block timestamps kept as blocks are fetched (no re-scan of the growing RPC store per block)
  --max-prefixes N      LRU cap on the GPU prefix KV caches (0 = unlimited)
  --latency-fixes       = the four above (prefix cap 12 unless --max-prefixes is given; the deployed agent uses 8)
  --split-examples      end the cached prefix just before the tier-3 worked examples (prompt unchanged)
  --batch N             batched forward of up to N queued windows with the same prefix (1 = off, deployed)
Run options:
  --tier {2,3}          knowledge tier of the live prompt (3 = deployed); tier 3 adds the relationships and the worked
                        examples drawn from --example-store (the TRAIN windows)
  --replay-live STEM    timed replay of a recorded LIVE run (STEM.rpc.jsonl.gz + STEM_livelog.jsonl); same builder
                        settings as producer_live; writes <out>_livelog.jsonl per block
  --rpc-chunk-blocks N  live: save the RPC record every N blocks as <out>.rpc.partNNNN.jsonl.gz (new entries only)"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import argparse, json, os, sys, time
import multiprocessing as mp
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _preload_ts(store):
    import prompt_parity
    for k, v in store.items():
        if k.startswith("eth_getBlockByNumber|"):
            r = (json.loads(v["r"]) if isinstance(v["r"], str) else v["r"]).get("result") or {}
            if r.get("number") and r.get("timestamp"):
                prompt_parity._BLOCK_TS_CACHE[int(r["number"], 16)] = int(r["timestamp"], 16)


def _tier_setup(fixes):
    """prompt tier + worked-example store (tier 3). The deployed agent uses tier 3 with --example-store."""
    tier = int(fixes.get("tier") or 2)
    store = None
    if tier >= 3 and fixes.get("example_store"):
        from raft_format_prompt_routed import _load_store_by_label
        store = _load_store_by_label(fixes["example_store"])
    if fixes.get("fixed_examples"):                   # --fixed-examples (not used by the deployed agent): worked examples fixed per routed label
        import hashlib, prompt_builder
        prompt_builder._stable_index_seed = lambda window, label: int(
            hashlib.sha256(f"fixed:{label}".encode()).hexdigest()[:8], 16)
    return tier, store


EX_HEADER = "Worked examples (routed to the same structural signal"


def _prefix_text(text, MARKER, fixes):
    """cached-prefix text of a prompt. Default: everything before '--- WINDOW:'. --split-examples:
    stop before the tier-3 worked-example block, so the per-window examples go to the suffix and the long shared part
    (instructions + routed context + rule texts) is cached once per routed label set. The prompt itself is unchanged."""
    k = text.find(MARKER)
    if fixes.get("split_examples"):
        e = text.find(EX_HEADER)
        if 0 <= e < k:
            return text[:e]
    return text[:k]


def _receipts_for(new, sent):
    """--reuse-receipts: builder receipts of the txs of this block's windows, in the log tool's format,
    each tx sent to the post process once."""
    import chain_tool, log_tool as l67_tool
    idx = chain_tool._BLOCK_RECEIPT_INDEX or {}
    want = {str(x.get("hash")).lower() for d, w in new for x in (w.get("transactions") or []) if x.get("hash")} - sent
    have = {h: idx[h] for h in want if h in idx}
    sent |= set(have)
    return l67_tool.from_block_receipts(have)


def producer(rng, sel, q, q_post, go, sort_windows=False, pace=True, skip_path=None, fixes=None):
    fixes = fixes or {}
    sys.path.insert(0, str(HERE))
    import ref_live as RL
    import numpy as np
    import torch
    torch.set_num_threads(2)
    import chain_tool, continuous_ingest, event_anchored_window, rpc_sim
    import classify_tool as ct
    from prompt_builder import build_context_routed
    from fastpath import MARKER
    import router as content_router, prompt_parity
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(RL.ADAPTER); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    TIER, XSTORE = _tier_setup(fixes)
    rec = RL.SIM / "recordings"
    rlog = None
    if fixes.get("replay_live"):                        # recorded LIVE run (same builder settings as producer_live)
        stem = Path(fixes["replay_live"])
        meta = json.loads((HERE / "realtime_builder_settings.json").read_text())
        meta["tips"] = [json.loads(l)["tip"] for l in open(str(stem) + "_livelog.jsonl", encoding="utf-8")
                        if '"tip"' in l and '"error"' not in l]
        store = rpc_sim.load_store(Path(str(stem) + ".rpc.jsonl.gz"), tolerant=True)
        gidx = {}
        rlog = open(fixes["replay_log"], "w", encoding="utf-8") if fixes.get("replay_log") else None
    else:
        meta = json.loads((rec / f"{rng}.meta.json").read_text())
        store = rpc_sim.load_store(rec / f"{rng}.rpc.jsonl.gz")
    _preload_ts(store)
    event_anchored_window.ORACLE_SCAN_BACK = meta.get("oracle_scan_back", 5)
    if not fixes.get("replay_live"):
        stored = [json.loads(l) for l in open(rec / f"{rng}.windows.jsonl", encoding="utf-8")]
        gidx = {(r["tip"], RL.window_digest(r["window"])): i for i, r in enumerate(stored)}
    prov = rpc_sim.install(chain_tool, "http://replay.invalid", "replay", store, head=max(meta["tips"]) + 5,
                           latency_scale=0.0, rate_limit=False)
    chain_tool.REUSE_BLOCK_RECEIPTS = bool(fixes.get("reuse_receipts")); sent = set()
    seen, pkeys = set(), {}; t_go = None; hist = []
    skf = open(skip_path, "w", encoding="utf-8") if skip_path else None
    for t in meta["tips"]:
        if t > max(sel):
            break
        if t == min(sel):
            go.wait(); t_go = time.time()
        rel = None
        if pace and t_go is not None and t in sel:        # release the block at its real chain time
            rel = t_go + (prompt_parity._BLOCK_TS_CACHE[t] - prompt_parity._BLOCK_TS_CACHE[min(sel)])
            while time.time() < rel:
                time.sleep(0.005)
        assert chain_tool._CHAIN_STATE["w3"].provider is prov
        t0 = time.time()
        wins = continuous_ingest.build_windows_for_range(
            t - meta["lookback"] + 1, t, rpc_url="http://replay.invalid",
            max_transactions_per_window=meta["max_window_tx"], window_builder=meta["builder"],
            ext_back_blocks=meta.get("ext_back_blocks", 5))
        new = []
        for w in wins:
            d = RL.window_digest(w)
            if d not in seen:
                seen.add(d); new.append((d, json.loads(json.dumps(w, default=str))))
        build_s = time.time() - t0
        if t not in sel:
            continue
        if skf is not None:                                 # option D: skip windows contained in a checked window
            t_sk = time.time()
            txs = [frozenset(x.get("hash") for x in (w.get("transactions") or [])) for d, w in new]
            prevs = [q_ for tt, q_ in hist if tt >= t - 3]
            keep = []
            for i, (d, w) in enumerate(new):
                s_ = txs[i]
                why = "prev_block" if any(s_ <= q_ for q_ in prevs) else (
                      "same_block" if any(s_ < q_ for j, q_ in enumerate(txs) if j != i) else None)
                if why:
                    skf.write(json.dumps({"tip": t, "digest": d, "reason": why, "n_tx": len(s_)}) + "\n")
                else:
                    keep.append((d, w))
            skf.flush(); hist += [(t, q_) for q_ in txs]; hist = [h for h in hist if h[0] >= t - 3]
            new = keep; build_s += time.time() - t_sk
        q.put(("tip_start", t, t0, build_s, len(new)))
        if fixes.get("reuse_receipts"):
            q_post.put(("rcpt", t, _receipts_for(new, sent)))
        items = []; t_prep = time.time()
        texts = []
        for d, w in new:
            p = ct._build_prompt_for_window(
                w, live_mode=True, request_self_flag=False,
                rag_context_block=build_context_routed(w, TIER, store=XSTORE) or None, rag_tier=TIER,
                splice_at_window_marker=True, lessons_block=None, lessons_placement="before_response")
            texts.append(ct._apply_chat_template(tok, p))
        ids_all = tok(texts, truncation=True, max_length=17920)["input_ids"] if texts else []
        for (d, w), text, ids in zip(new, texts, ids_all):
            ptext = _prefix_text(text, MARKER, fixes)
            if ptext not in pkeys:
                pkeys[ptext] = len(pkeys); q.put(("pfx", pkeys[ptext], ptext))
            q_post.put(("meta", t, d, gidx.get((t, d)), w))
            routed = 1 if content_router.route(w.get("transactions") or []) else 0
            newtx = 1 if any(str(x.get("blockNumber")) == str(t) for x in (w.get("transactions") or [])) else 0
            items.append((pkeys[ptext], np.asarray(ids, dtype=np.int32), d, routed * 2 + newtx))
        if sort_windows:                                    # lever 6: neighbours share their opening tokens
            items.sort(key=lambda it: (it[0], it[1].tolist()))
        for seq, (pk, arr, d, routed) in enumerate(items):
            q.put(("win", t, d, pk, arr, routed, seq))
        q.put(("tip_end", t, round(time.time() - t_prep, 4)))
        if rlog is not None:                                # per-block stage log of the replay (comms-free)
            rlog.write(json.dumps({"tip": t, "ts_chain": prompt_parity._BLOCK_TS_CACHE.get(t), "release": rel or t0,
                                   "start_wait_s": round(t0 - (rel or t0), 3), "build_s": round(build_s, 3),
                                   "prompt_prep_s": round(time.time() - t_prep, 3), "windows_checked": len(new),
                                   "ready_after_release_s": round(time.time() - (rel or t0), 3)}) + "\n"); rlog.flush()
    q.put(("done",))


def producer_live(minutes, q, q_post, go, sort_windows, skip_path, live_log, store_path, max_published=0, fb_path=None, max_windows=0,
                  fixes=None):
    fixes = fixes or {}
    sys.path.insert(0, str(HERE))
    import ref_live as RL
    import threading
    import numpy as np
    import torch
    torch.set_num_threads(2)
    import chain_tool, continuous_ingest, event_anchored_window, rpc_sim
    import classify_tool as ct
    from prompt_builder import build_context_routed
    TIER, XSTORE = _tier_setup(fixes)
    from fastpath import MARKER
    import router as content_router
    from transformers import AutoTokenizer
    from web3 import Web3
    tok = AutoTokenizer.from_pretrained(RL.ADAPTER); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    meta = json.loads((HERE / "realtime_builder_settings.json").read_text())   # same builder settings as replay
    event_anchored_window.ORACLE_SCAN_BACK = meta.get("oracle_scan_back", 5)
    url = chain_tool.RPC_URL_ENV_VAR
    prov = rpc_sim.install(chain_tool, url, "record", {}, rate_limit=True)          # real network, timed
    chain_tool.REUSE_BLOCK_RECEIPTS = bool(fixes.get("reuse_receipts")); sent = set()
    if fixes.get("ts_on_fetch"):                      # timestamps stored as each block is fetched
        import prompt_parity
        prov.on_block = prompt_parity._BLOCK_TS_CACHE.__setitem__
    W = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 10}))
    first_seen, stop = {}, [False]

    def poll():                                       # arrival = first time the node reports the block
        hi = None
        while not stop[0]:
            try:
                h = W.eth.block_number; now = time.time()
                if hi is None:
                    hi = h
                for n in range(hi + 1, h + 1):
                    first_seen[n] = now
                hi = max(hi, h)
            except Exception as e:
                print(f"[live] poll error {type(e).__name__}", flush=True)
            time.sleep(0.25)

    go.wait()
    threading.Thread(target=poll, daemon=True).start()
    t_end = time.time() + minutes * 60
    while not first_seen:
        time.sleep(0.05)
    nxt = min(first_seen)
    seen, pkeys, hist = set(), {}, []
    n_checked_total = 0
    skf = open(skip_path, "w", encoding="utf-8") if skip_path else None
    lg = open(live_log, "w", encoding="utf-8")
    CH = int(fixes.get("rpc_chunk_blocks") or 0); ch_saved, ch_n, ch_blocks = set(), 0, 0

    def _save_chunk():                                # step 3: new RPC entries since the last chunk -> their own file
        nonlocal ch_n
        with prov._lock:
            ks = [k for k in list(prov.store) if k not in ch_saved]
            part = {k: prov.store[k] for k in ks}
        if part:
            rpc_sim.save_store(part, Path(str(store_path).replace(".rpc.jsonl.gz", f".rpc.part{ch_n:04d}.jsonl.gz")))
            ch_saved.update(ks); ch_n += 1
    print(f"[live] following the chain from block {nxt} for {minutes} min", flush=True)
    def _n_published():                               # feedback-loop cycles: stop after N published alarms
        try:
            return sum(1 for l in open(fb_path, encoding='utf-8') if '"final_label"' in l and '"final_label": "benign"' not in l)
        except OSError:
            return 0
    while time.time() < t_end:
        if max_windows and n_checked_total >= max_windows:
            print(f"[live] checked {n_checked_total} windows (>= {max_windows}) -> stopping", flush=True); break
        if max_published and fb_path and _n_published() >= max_published:
            print(f"[live] reached {max_published} published alarms -> stopping", flush=True); break
        if nxt not in first_seen:
            time.sleep(0.02); continue
        t = nxt; nxt += 1; arrival = first_seen[t]
        if chain_tool._CHAIN_STATE["w3"].provider is not prov:   # keep every call on the timed provider
            chain_tool._CHAIN_STATE["w3"].provider = prov
        prov.reset_counters(); t0 = time.time()
        try:
            wins = continuous_ingest.build_windows_for_range(
                t - meta["lookback"] + 1, t, rpc_url=url,
                max_transactions_per_window=meta["max_window_tx"], window_builder=meta["builder"],
                ext_back_blocks=meta.get("ext_back_blocks", 5))
        except Exception as e:
            print(f"[live] block {t} build failed: {type(e).__name__}: {str(e)[:150]}", flush=True)
            lg.write(json.dumps({"tip": t, "error": f"{type(e).__name__}: {str(e)[:300]}"}) + "\n"); lg.flush(); continue
        fetch_build_s = time.time() - t0
        rpc_calls, rpc_lat = prov.n_calls, prov.sum_recorded_latency
        if not fixes.get("ts_on_fetch"):
            _preload_ts(prov.store)
        new = []
        for w in wins:
            d = RL.window_digest(w)
            if d not in seen:
                seen.add(d); new.append((d, json.loads(json.dumps(w, default=str))))
        n_built = len(new)
        if skf is not None:                                 # option D: skip windows contained in a checked window
            txs = [frozenset(x.get("hash") for x in (w.get("transactions") or [])) for d, w in new]
            prevs = [q_ for tt, q_ in hist if tt >= t - 3]
            keep = []
            for i, (d, w) in enumerate(new):
                s_ = txs[i]
                why = "prev_block" if any(s_ <= q_ for q_ in prevs) else (
                      "same_block" if any(s_ < q_ for j, q_ in enumerate(txs) if j != i) else None)
                if why:
                    skf.write(json.dumps({"tip": t, "digest": d, "reason": why, "n_tx": len(s_)}) + "\n")
                else:
                    keep.append((d, w))
            skf.flush(); hist += [(t, q_) for q_ in txs]; hist = [h for h in hist if h[0] >= t - 3]
            new = keep
        q.put(("tip_start", t, arrival, time.time() - arrival, len(new)))
        if fixes.get("reuse_receipts"):
            q_post.put(("rcpt", t, _receipts_for(new, sent)))
        n_checked_total += len(new)
        t_prep = time.time(); texts = []
        for d, w in new:
            p = ct._build_prompt_for_window(
                w, live_mode=True, request_self_flag=False,
                rag_context_block=build_context_routed(w, TIER, store=XSTORE) or None, rag_tier=TIER,
                splice_at_window_marker=True, lessons_block=None, lessons_placement="before_response")
            texts.append(ct._apply_chat_template(tok, p))
        ids_all = tok(texts, truncation=True, max_length=17920)["input_ids"] if texts else []
        items = []
        for (d, w), text, ids in zip(new, texts, ids_all):
            ptext = _prefix_text(text, MARKER, fixes)
            if ptext not in pkeys:
                pkeys[ptext] = len(pkeys); q.put(("pfx", pkeys[ptext], ptext))
            q_post.put(("meta", t, d, None, w))
            routed = 1 if content_router.route(w.get("transactions") or []) else 0
            newtx = 1 if any(str(x.get("blockNumber")) == str(t) for x in (w.get("transactions") or [])) else 0
            items.append((pkeys[ptext], np.asarray(ids, dtype=np.int32), d, routed * 2 + newtx))
        if sort_windows:
            items.sort(key=lambda it: (it[0], it[1].tolist()))
        for seq, (pk, arr, d, routed) in enumerate(items):
            q.put(("win", t, d, pk, arr, routed, seq))
        prep_s = time.time() - t_prep
        q.put(("tip_end", t, round(prep_s, 4)))
        ts_chain = None
        if fixes.get("ts_on_fetch"):
            import prompt_parity
            ts_chain = prompt_parity._BLOCK_TS_CACHE.get(t)
        else:
            for k, v in prov.store.items():
                if k.startswith("eth_getBlockByNumber|") and f'"{hex(t)}"' in k:
                    ts_chain = int(json.loads(v["r"])["result"]["timestamp"], 16); break
        lg.write(json.dumps({"tip": t, "ts_chain": ts_chain, "arrival": arrival, "start_wait_s": round(t0 - arrival, 3),
                             "fetch_build_s": round(fetch_build_s, 3), "rpc_calls": rpc_calls, "rpc_latency_sum_s": round(rpc_lat, 3),
                             "windows_built": n_built, "windows_checked": len(new), "prompt_prep_s": round(prep_s, 3),
                             "ready_after_arrival_s": round(time.time() - arrival, 3)}) + "\n"); lg.flush()
        print(f"[live] block {t}: seen {time.strftime('%H:%M:%S', time.localtime(arrival))} fetch+build {fetch_build_s:.1f}s "
              f"rpc {rpc_calls} calls, windows {n_built} -> {len(new)}", flush=True)
        if CH:
            ch_blocks += 1
            if ch_blocks % CH == 0:
                _save_chunk()
    stop[0] = True
    if CH:                                            # last chunk BEFORE 'done' (the GPU process may exit soon after)
        _save_chunk(); print(f"[live] RPC record saved in {ch_n} chunks", flush=True)
        q.put(("done",))
    else:
        q.put(("done",))
        rpc_sim.save_store(prov.store, Path(store_path))
    print("[live] done; fetched data saved", flush=True)


def _finish(cur, k, meta, res, feedback_layer, receipts=None):
    (t, d), (idx, w), (lab, path, verdict_s, raw, t_done, routed) = k, meta, res
    t1 = time.time()
    report = {"predicted_label": None if lab == "parse_fail" else lab}
    if lab not in ("parse_fail", "None", "benign"):
        report = (feedback_layer.apply_feedback_layer(report, w, receipts=receipts) if receipts is not None
                  else feedback_layer.apply_feedback_layer(report, w))
    fl = report.get("feedback_layer") or {}
    fetch_s = (fl.get("receipts_fetch_ms") or 0) / 1000
    cur[t]["layer_s"] += time.time() - t1 - fetch_s; cur[t]["receipts_fetch_s"] += fetch_s
    cur[t]["windows"].append({"idx": idx, "digest": d, "label": lab, "path": path, "fast": path == "fast",
                              "final": fl.get("final_label", "benign" if lab in ("benign", "parse_fail", "None") else lab),
                              "published": bool(report.get("publish_as_attack")), "rule": fl.get("rule"),
                              "verdict_s": round(verdict_s, 4), "n_tx": len(w.get("transactions") or []), "raw_text": raw,
                              "routed": routed, "t_done": round(t_done - cur[t]["t_start"], 3),
                              "t_decided": round(time.time() - cur[t]["t_start"], 3)})


def post(q_in, out_path, logp, fixes=None):
    fixes = fixes or {}
    sys.path.insert(0, str(HERE))
    import ref_live as RL  # noqa
    os.environ["FEEDBACK_LAYER_LOG"] = logp
    if fixes.get("reuse_receipts"):
        os.environ["FEEDBACK_LAYER_REUSE_RECEIPTS"] = "on"
    if fixes.get("receipts_in_memory"):
        os.environ["FEEDBACK_LAYER_RECEIPTS_IN_MEMORY"] = "on"
    import collections
    import feedback_layer
    RC = collections.OrderedDict() if fixes.get("reuse_receipts") else None   # builder receipts by tx hash
    cur, metas, results = {}, {}, {}
    out = open(out_path, "w", encoding="utf-8")

    def drain_pending(t=None):
        for k in [k for k in results if k in metas and k[0] in cur and (t is None or k[0] == t)]:
            _finish(cur, k, metas.pop(k), results.pop(k), feedback_layer, RC)

    ending = {}                                             # tip -> (gpu_t1, extra): GPU done, waiting for in-flight metas

    def finalize_ready():
        for t in [t for t in ending if t in cur and not any(k[0] == t for k in results)]:
            gpu_t1, extra = ending.pop(t)
            r = cur.pop(t)
            r["t_end"] = time.time(); r["gpu_busy_s"] = round(gpu_t1 - r["gpu_t0"], 3); r["metrics"] = extra
            r["T_block_s"] = round(r["t_end"] - r["t_start"] - r["receipts_fetch_s"], 3); r["layer_s"] = round(r["layer_s"], 4)
            out.write(json.dumps(r) + "\n"); out.flush()
            print(f"[pipe] tip {t}: new={r['n_new']} T_block={r['T_block_s']:.1f}s gpu_busy={r['gpu_busy_s']:.1f}s "
                  f"build={r['build_s']:.2f}s alarms={sum(w['label'] not in ('benign', 'parse_fail', 'None') for w in r['windows'])} "
                  f"published={sum(w['published'] for w in r['windows'])}", flush=True)

    done = False
    while not (done and not ending and not results):        # single dispatcher: no message type is ever dropped
        msg = q_in.get()
        kind = msg[0]
        if kind == "done":
            done = True
        elif kind == "rcpt":                                # receipts the producer already fetched
            RC.update(msg[2])
            while len(RC) > 50000:
                RC.popitem(last=False)
        elif kind == "meta":
            metas[(msg[1], msg[2])] = (msg[3], msg[4]); drain_pending()
        elif kind == "tip_start":
            _, t, t0, build_s, n_new, gpu_t0 = msg
            cur[t] = {"tip": t, "t_start": t0, "build_s": round(build_s, 4), "n_new": n_new, "gpu_t0": gpu_t0,
                      "windows": [], "layer_s": 0.0, "receipts_fetch_s": 0.0}
            drain_pending(t)
        elif kind == "tip_end":
            ending[msg[1]] = (msg[2], msg[3] if len(msg) > 3 else {})
        else:                                               # GPU result
            _, t, d, lab, path, verdict_s, raw, t_done, routed = msg
            results[(t, d)] = (lab, path, verdict_s, raw, t_done, routed)
            if t in cur:
                drain_pending(t)
        finalize_ready()
    out.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--range", required=True); ap.add_argument("--tips", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--early-digit", action="store_true"); ap.add_argument("--prose-label", action="store_true")
    ap.add_argument("--spec", action="store_true")
    ap.add_argument("--fast-argmax", action="store_true"); ap.add_argument("--lcp", action="store_true")
    ap.add_argument("--quote", action="store_true", help="lever 7: decide benign/digit in the main forward")
    ap.add_argument("--overlap", action="store_true", help="lever 8: launch window i+1 before finishing window i")
    ap.add_argument("--cpu-worker", action="store_true", help="lever 10: CPU side-worker takes small windows when idle")
    ap.add_argument("--cpu-threads", type=int, default=4); ap.add_argument("--cpu-max-tokens", type=int, default=700)
    ap.add_argument("--metrics", action="store_true", help="sample GPU/CPU/RAM, count tokens, per block (measurement only)")
    ap.add_argument("--prefetch", action="store_true", help="lever 9: fetch/unpack the next window while the GPU computes")
    ap.add_argument("--compile", action="store_true", help="lever 10: torch.compile the fast-path forwards (needs triton-windows)")
    ap.add_argument("--policy", default="fifo", choices=["fifo", "a", "ab", "edf", "crit"])
    ap.add_argument("--d-attack", type=float, default=4.0); ap.add_argument("--d-plain", type=float, default=20.0)
    ap.add_argument("--d-bg", type=float, default=40.0)
    ap.add_argument("--no-pace", action="store_true")
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--skip-covered", action="store_true")
    ap.add_argument("--live", action="store_true"); ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--max-published", type=int, default=0, help="live: stop once this many alarms were published (feedback-loop cycles)")
    ap.add_argument("--max-windows", type=int, default=0, help="live: stop once this many windows were checked (feedback-loop cycles, like the 1,000-window replay cycles)")
    ap.add_argument("--reuse-receipts", action="store_true", help="reuse builder receipts (builder + log tool)")
    ap.add_argument("--receipts-in-memory", action="store_true", help="guard receipt cache updated in memory, never reloaded")
    ap.add_argument("--ts-on-fetch", action="store_true", help="store block timestamps when blocks are fetched")
    ap.add_argument("--max-prefixes", type=int, default=None, help="LRU cap on GPU prefix caches (0 = unlimited)")
    ap.add_argument("--latency-fixes", action="store_true", help="all four fixes above (prefix cap 12 unless given)")
    ap.add_argument("--batch", type=int, default=1, choices=[1, 2, 4, 6, 8], help="batched fast path, up to N same-prefix windows")
    ap.add_argument("--tier", type=int, default=2, choices=[2, 3], help="routed-RAG tier of the live prompt (3 = deployed)")
    ap.add_argument("--example-store", default=None, help="tier 3: TRAIN windows JSON for worked examples")
    ap.add_argument("--replay-live", default=None, help="replay a recorded live run, path stem without .rpc.jsonl.gz")
    ap.add_argument("--rpc-chunk-blocks", type=int, default=0, help="live: save the RPC record every N blocks")
    ap.add_argument("--split-examples", action="store_true", help="cache the prefix up to the tier-3 worked examples (prompt unchanged)")
    ap.add_argument("--fixed-examples", action="store_true", help="not used by the deployed agent: tier-3 worked examples fixed per routed label (changes example choice)")
    ap.add_argument("--skip-overlimit", action="store_true", help="prompt reached the 17,920-token input limit (end of prompt truncated away) -> parse_fail without generating (the reference path only produces junk on these)")
    a = ap.parse_args()
    if a.latency_fixes:
        a.reuse_receipts = a.receipts_in_memory = a.ts_on_fetch = True
        if a.max_prefixes is None:
            a.max_prefixes = 12
    a.max_prefixes = a.max_prefixes or 0
    if a.batch > 1 and (a.overlap or a.cpu_worker or a.prefetch or not a.fast_argmax):
        ap.error("--batch > 1 needs --fast-argmax and cannot be combined with --overlap / --cpu-worker / --prefetch")
    fixes = {"reuse_receipts": a.reuse_receipts, "receipts_in_memory": a.receipts_in_memory, "ts_on_fetch": a.ts_on_fetch}
    out = str((Path.cwd() / a.out).resolve())
    if a.tier != 2 or a.example_store:
        fixes.update(tier=a.tier, example_store=a.example_store)
    if a.split_examples:
        fixes["split_examples"] = True
    if a.fixed_examples:
        fixes["fixed_examples"] = True
    if a.rpc_chunk_blocks:
        fixes["rpc_chunk_blocks"] = a.rpc_chunk_blocks
    if a.replay_live:
        fixes.update(replay_live=a.replay_live, replay_log=str(Path(out).with_name(Path(out).stem + "_livelog.jsonl")))
    sel = sorted(int(t) for t in a.tips.split(","))
    ctx = mp.get_context("spawn")
    q_win, q_post, go = ctx.Queue(), ctx.Queue(), ctx.Event()
    if a.live:
        pp = ctx.Process(target=producer_live, args=(a.minutes, q_win, q_post, go, a.lcp,
                         str(Path(out).with_name(Path(out).stem + "_skipped.jsonl")) if a.skip_covered else None,
                         str(Path(out).with_name(Path(out).stem + "_livelog.jsonl")),
                         str(Path(out).with_name(Path(out).stem + ".rpc.jsonl.gz")), a.max_published,
                         out.replace(".jsonl", "_feedback_log.jsonl"), a.max_windows, fixes), daemon=True)
    else:
        pp = ctx.Process(target=producer, args=(a.range, sel, q_win, q_post, go, a.lcp, not a.no_pace,
                         str(Path(out).with_name(Path(out).stem + "_skipped.jsonl")) if a.skip_covered else None, fixes), daemon=True)
    po = ctx.Process(target=post, args=(q_post, out, out.replace(".jsonl", "_feedback_log.jsonl"), fixes), daemon=True)
    pp.start(); po.start()

    sys.path.insert(0, str(HERE))
    import ref_live as RL
    import lesson_store as ls
    import numpy as np
    from model_verdict import real_verdict_fn
    real_verdict_fn(RL.ADAPTER, 3, 512, lora_merge=True, lessons_placement="before_response", lessons_style="worked_example")
    import classify_tool as ct
    import torch
    from fastpath import FastVerdict, MARKER
    model, tok = ct._MODEL_CACHE["model"], ct._MODEL_CACHE["tokenizer"]
    fv = FastVerdict(ct, model, tok, RL.REF_KW, delta=0.0, max_steps=150,
                     early_digit=a.early_digit, prose_label=a.prose_label, spec_templates=a.spec,
                     fast_argmax=a.fast_argmax, lcp_reuse=a.lcp, quote_rule=a.quote, compile=a.compile,
                     max_prefixes=a.max_prefixes)
    for ptext in json.load(open(HERE / "realtime_prefix_texts.json", encoding="utf-8")):   # start-up pre-warm
        fv._prefix(ptext)
    if a.compile:                                           # compile warm-up before the clock (dummy windows, several lengths)
        _pt = json.load(open(HERE / 'realtime_prefix_texts.json', encoding='utf-8'))[0]
        _pid = fv.prefix[_pt][0]
        for _n in (60, 400, 1500, 4000):
            fv.verdict(None, prepared=(_pt + MARKER, list(_pid) + [220] * _n))
        fv.last_suffix.clear()
    torch.cuda.synchronize()
    ptexts, praw = {}, {}
    cpu = None
    if a.cpu_worker:                                        # lever 10: same weights, exported once at start-up
        import cpu_worker, tempfile
        wdir = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "claude_cpu_worker"; wdir.mkdir(exist_ok=True)
        wpath = wdir / "merged_weights.safetensors"
        n_t = cpu_worker.export_weights(model, wpath)
        base = next(mm for mm in model.modules() if mm.__class__.__name__.endswith("ForCausalLM"))
        cfgd = base.config.to_dict(); cfgd.pop("quantization_config", None)
        json.dump(cfgd, open(wdir / "config.json", "w"))
        q_ci, q_co, cready = ctx.Queue(), ctx.Queue(), ctx.Event()
        levers = dict(early_digit=a.early_digit, prose_label=a.prose_label, spec_templates=a.spec, fast_argmax=a.fast_argmax,
                      quote_rule=a.quote)
        pc = ctx.Process(target=cpu_worker.cpu_worker_main, args=(str(wpath), str(wdir), q_ci, q_co, cready, a.cpu_threads, levers),
                         daemon=True)
        pc.start()
        while not cready.wait(5):                           # never hang if the worker dies during start-up
            if not pc.is_alive():
                raise RuntimeError('CPU worker died during start-up (see log)')
        cpu = {"busy": 0, "pending": {}, "items": {}}
        print(f"[pipe] CPU worker ready ({n_t} tensors exported)", flush=True)

    def cpu_result(m_):                                     # CPU answer -> post (or GPU re-run if the CPU path failed)
        _, t_, d_, lab_, path_, vs_, raw_ = m_
        cpu["busy"] = 0; cpu["pending"][t_] -= 1
        pk_, ids_, idl_ = cpu["items"].pop((t_, d_))
        if path_ == "cpu_fail":
            r_ = fv.verdict(None, prepared=(ptexts[pk_], idl_))
            if r_ is not None:
                lab_, path_, raw_ = str(ls._normalize_label(r_["label"])), "fast", r_["text"]
            else:
                lab_, path_, raw_ = exact_on_ids(ids_, idl_)
        q_post.put(("win", t_, d_, lab_, path_, vs_, raw_))

    def exact_on_ids(ids, idl):                             # rare: exact label-stop generate on the SAME token ids
        inp = {"input_ids": torch.from_numpy(ids.astype(np.int64))[None].to(model.device)}
        inp["attention_mask"] = torch.ones_like(inp["input_ids"])
        gen = ct._generate_preemptible(model, tok, inp, 512, stop_after_label=True)
        raw = tok.decode(gen[0][len(idl):], skip_special_tokens=True).strip()
        m = ct._LABEL_DONE_RE.search(raw or "")
        return (str(ls._normalize_label(m.group(1))) if m else "parse_fail"), "exact", raw

    def complete(item):                                     # lever 8: read a launched window's result
        t_, d_, h_, tv_, idl_, ids_ = item
        r_ = fv.finish(h_)
        if r_ is not None:
            lab_, path_, raw_ = str(ls._normalize_label(r_["label"])), "fast", r_["text"]
        else:
            lab_, path_, raw_ = exact_on_ids(ids_, idl_)
        q_post.put(("win", t_, d_, lab_, path_, time.time() - tv_, raw_))

    inflight = None
    BSTAT = {"groups": 0, "batched": 0}
    print(f"[pipe] GPU ready (prefixes warmed: {len(fv.prefix)}); early_digit={a.early_digit} "
          f"prose_label={a.prose_label} spec={a.spec} fast_argmax={a.fast_argmax} lcp={a.lcp} quote={a.quote} overlap={a.overlap} "
          f"options={fixes} max_prefixes={a.max_prefixes} batch={a.batch}", flush=True)
    MET = None
    if a.metrics:                                           # measurement only: never changes any computation
        import threading, subprocess, psutil
        MET = {"gpu": [], "cpu": [], "stop": False, "tip": {}}
        def _gpu_sampler():
            pr = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,clocks.sm,temperature.gpu,memory.used",
                                   "--format=csv,noheader,nounits", "-lms", "500"], stdout=subprocess.PIPE, text=True)
            for line in pr.stdout:
                if MET["stop"]:
                    pr.kill(); break
                try:
                    u, pw, c, tc, mem = (float(x) for x in line.split(","))
                    MET["gpu"].append((time.time(), u, pw, c, tc, mem))
                except ValueError:
                    pass
        def _cpu_sampler():
            procs = {"gpu_proc": psutil.Process(os.getpid()), "producer": psutil.Process(pp.pid), "post": psutil.Process(po.pid)}
            for p_ in procs.values():
                p_.cpu_percent(None)
            while not MET["stop"]:
                time.sleep(1.0)
                row = {"t": time.time(), "sys_cpu": psutil.cpu_percent(None), "sys_ram_used_gb": psutil.virtual_memory().used / 2**30}
                for k_, p_ in procs.items():
                    try:
                        row[k_ + "_cpu"] = p_.cpu_percent(None); row[k_ + "_rss_gb"] = p_.memory_info().rss / 2**30
                    except psutil.Error:
                        pass
                MET["cpu"].append(row)
        threading.Thread(target=_gpu_sampler, daemon=True).start(); threading.Thread(target=_cpu_sampler, daemon=True).start()

    def _tip_metrics(t0_, t1_, acc):
        g = [x for x in MET["gpu"] if t0_ <= x[0] <= t1_]; c = [x for x in MET["cpu"] if t0_ <= x["t"] <= t1_]
        out = dict(acc)
        if g:
            out.update(gpu_util_mean=round(sum(x[1] for x in g) / len(g), 1), gpu_power_mean_w=round(sum(x[2] for x in g) / len(g), 1),
                       gpu_clock_mean_mhz=round(sum(x[3] for x in g) / len(g)), gpu_temp_max_c=max(x[4] for x in g),
                       gpu_mem_max_mib=max(x[5] for x in g),
                       gpu_energy_wh=round(sum(x[2] for x in g) * (t1_ - t0_) / len(g) / 3600, 4), gpu_samples=len(g))
        if c:
            for k_ in [k for k in c[0] if k != "t"]:
                vals = [x[k_] for x in c if k_ in x]
                out[k_ + ("_max" if "rss" in k_ or "ram" in k_ else "_mean")] = round(max(vals) if ("rss" in k_ or "ram" in k_) else sum(vals) / len(vals), 2)
        return out
    go.set()
    PF = []                                                 # lever 9: prefetched next message (at most one)

    def _prefetch():
        if not PF:
            try:
                m_ = q_win.get(timeout=0.002)
            except Exception:
                return
            if m_[0] == "win":
                m_ = m_[:4] + (m_[4], m_[4].tolist())       # unpack ids now (CPU) -- same values
            PF.append(m_)
    import heapq
    _WARM = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16) if a.warm else None
    pend, tipst, seqc, ctrl = [], {}, [0], []               # window priority queue; per-tip progress

    arr = {}                                                # tip -> arrival (release) time

    def _key(t_, routed_, seq_):
        r_, n_ = routed_ // 2, routed_ % 2                   # routed (attack-like) flag, new-block-transaction flag
        if a.policy == "crit":                              # EDF by work class: new-block attack-like / new-block plain / old-only
            d_ = (a.d_attack if r_ else a.d_plain) if n_ else a.d_bg
            return (arr.get(t_, time.time()) + d_, t_, seq_)
        if a.policy == "edf":                               # earliest deadline first: urgent attack-like, bounded plain
            return (arr.get(t_, time.time()) + (a.d_attack if r_ else a.d_plain), t_, seq_)
        if a.policy == "a":
            return (t_, 1 - r_, seq_)
        if a.policy == "ab":
            return (-t_, 1 - r_, seq_)
        return (t_, seq_)

    def _ingest(m_):
        if m_[0] == "tip_start":
            arr[m_[1]] = m_[2]
        if m_[0] == "win":
            heapq.heappush(pend, (_key(m_[1], m_[5], m_[6]), seqc[0], m_)); seqc[0] += 1
        else:
            ctrl.append(m_)

    def _tip_maybe_end(t_):
        st_ = tipst.get(t_)
        if st_ and st_["ended"] and st_["done"] == st_["n"]:
            torch.cuda.synchronize(); t1n = time.time(); extra = {}
            if MET is not None and t_ in MET["tip"]:
                ti = MET["tip"].pop(t_); extra = _tip_metrics(ti["t0"], t1n, ti["acc"]); extra["prompt_prep_s"] = st_.get("prep")
            q_post.put(("tip_end", t_, t1n, extra)); tipst.pop(t_)

    while True:
        while True:                                         # pull everything already queued (non-blocking)
            try:
                _ingest(q_win.get_nowait())
            except Exception:
                break
        if ctrl and not (ctrl[0][0] == "done" and pend):    # "done" only after every queued window is processed
            msg = ctrl.pop(0)
        elif pend:
            msg = heapq.heappop(pend)[2]
        else:
            if a.warm:                                      # keep the GPU clocked up while waiting for the next block
                while True:
                    try:
                        _ingest(q_win.get_nowait()); break
                    except Exception:
                        _WARM @ _WARM; torch.cuda.synchronize(); time.sleep(0.001)
            else:
                _ingest(q_win.get())
            continue
        kind = msg[0]
        if cpu:
            while True:                                     # collect finished CPU windows without blocking
                try:
                    cpu_result(q_co.get_nowait())
                except Exception:
                    break
        if kind == "done":
            if inflight:
                complete(inflight); inflight = None
            if cpu:
                q_ci.put(("done",))
            q_post.put(("done",)); break
        if kind == "pfx":
            ptexts[msg[1]] = msg[2] + MARKER; praw[msg[1]] = msg[2]; fv._prefix(msg[2]); continue
        if kind == "tip_start":
            tipst[msg[1]] = {"n": msg[4], "done": 0, "ended": False}
            if MET is not None:
                MET["tip"][msg[1]] = {"t0": time.time(), "acc": {"windows": 0, "suffix_tokens": 0, "computed_tokens": 0,
                                                              "reused_tokens": 0, "prefix_tokens_cached": 0, "fast": 0, "exact": 0}}
            q_post.put(msg + (time.time(),)); continue
        if kind == "tip_end":
            tipst[msg[1]]["ended"] = True; tipst[msg[1]]["prep"] = msg[2] if len(msg) > 2 else None
            _tip_maybe_end(msg[1]); continue
            torch.cuda.synchronize(); t1n = time.time()
            extra = {}
            if MET is not None:
                ti = MET["tip"].pop(msg[1]); extra = _tip_metrics(ti["t0"], t1n, ti["acc"])
                extra["prompt_prep_s"] = msg[2] if len(msg) > 2 else None
            q_post.put(("tip_end", msg[1], t1n, extra)); continue
        _, t, d, pk, ids, routed = msg[:6]
        msg = msg[:5]
        tv = time.time()
        idl = msg[5] if len(msg) > 5 else ids.tolist()
        if a.skip_overlimit and len(idl) >= 17920:          # instruction cut off by truncation: model cannot answer
            if MET is not None and t in MET["tip"]:
                MET["tip"][t]["acc"]["windows"] += 1; MET["tip"][t]["acc"]["truncated"] = MET["tip"][t]["acc"].get("truncated", 0) + 1
            q_post.put(("win", t, d, "parse_fail", "truncated", time.time() - tv, None, time.time(), routed))
            tipst[t]["done"] += 1; _tip_maybe_end(t); continue
        if cpu and cpu["busy"] == 0 and len(idl) - len(fv.prefix[praw[pk]][0]) <= a.cpu_max_tokens:
            cpu["busy"] = 1; cpu["pending"][t] = cpu["pending"].get(t, 0) + 1; cpu["items"][(t, d)] = (pk, ids, idl)
            q_ci.put(("w", t, d, praw[pk], ids)); continue
        if a.overlap:
            h = fv.launch(praw[pk], idl)
            if inflight:
                complete(inflight); inflight = None
            if h is not None:
                inflight = (t, d, h, tv, idl, ids); continue
        if a.batch > 1:                                     # gather queued windows with the same prefix
            grp = [(t, d, ids, idl, routed, tv)]
            while len(grp) < a.batch and pend and pend[0][2][0] == "win" and pend[0][2][3] == pk and \
                    pend[0][2][1] in tipst and not (a.skip_overlimit and len(pend[0][2][4]) >= 17920):
                m2 = heapq.heappop(pend)[2]
                grp.append((m2[1], m2[2], m2[4], m2[4].tolist(), m2[5], time.time()))
            if len(grp) > 1:
                tb = time.time()
                rs = fv.verdict_batch([(ptexts[pk], g[3]) for g in grp])
                dt_b = (time.time() - tb) / len(grp)
                for (t2, d2, ids2, idl2, routed2, tv2), r2 in zip(grp, rs):
                    was_b = r2 is not None
                    if r2 is None:                          # unchanged single-window path (fast, else exact)
                        r2 = fv.verdict(None, prepared=(ptexts[pk], idl2))
                        if r2 is not None:
                            lab2, path2, raw2 = str(ls._normalize_label(r2["label"])), "fast", r2["text"]
                        else:
                            lab2, path2, raw2 = exact_on_ids(ids2, idl2)
                        vs2 = time.time() - tv2
                    else:
                        lab2, path2, raw2, vs2 = str(ls._normalize_label(r2["label"])), "fast", r2["text"], dt_b
                        BSTAT["batched"] += 1
                    if MET is not None and t2 in MET["tip"]:
                        ac = MET["tip"][t2]["acc"]; ac["windows"] += 1; ac[path2 if path2 in ("fast", "exact") else "exact"] += 1
                        ac["batched"] = ac.get("batched", 0) + int(was_b)
                    q_post.put(("win", t2, d2, lab2, path2, vs2, raw2, time.time(), routed2))
                    tipst[t2]["done"] += 1; _tip_maybe_end(t2)
                BSTAT["groups"] += 1
                continue
        r = fv.verdict(None, prepared=(ptexts[pk], idl), between=_prefetch if a.prefetch else None)
        if r is not None:
            lab, path, raw = str(ls._normalize_label(r["label"])), "fast", r["text"]
        else:                                               # rare: exact label-stop generate on the SAME token ids
            inp = {"input_ids": torch.from_numpy(ids.astype(np.int64))[None].to(model.device)}
            inp["attention_mask"] = torch.ones_like(inp["input_ids"])
            gen = ct._generate_preemptible(model, tok, inp, 512, stop_after_label=True)
            raw = tok.decode(gen[0][len(idl):], skip_special_tokens=True).strip()
            m = ct._LABEL_DONE_RE.search(raw or "")
            lab, path = (str(ls._normalize_label(m.group(1))) if m else "parse_fail"), "exact"
        if os.environ.get("FAST_TIMING") == "1":
            raw = f"[main={getattr(fv, 't_main', 0):.4f} n_suf={len(idl)}] " + (raw or "")
        if MET is not None and t in MET["tip"]:
            ac = MET["tip"][t]["acc"]; pl = len(fv.prefix[praw[pk]][0]); ns = len(idl) - pl
            ru = getattr(fv, "last_reused", 0) if path == "fast" else 0
            ac["windows"] += 1; ac["suffix_tokens"] += ns; ac["reused_tokens"] += ru; ac["prefix_tokens_cached"] += pl
            ac["computed_tokens"] += (ns - ru + len(fv.draft)) if path == "fast" else len(idl); ac[path if path in ("fast", "exact") else "exact"] += 1
        q_post.put(("win", t, d, lab, path, time.time() - tv, raw, time.time(), routed))
        tipst[t]["done"] += 1; _tip_maybe_end(t)
    if MET is not None:
        MET["stop"] = True
    po.join(); pp.join(timeout=600 if a.rpc_chunk_blocks else 10)
    print(f"[pipe] DONE redo={getattr(fv, 'n_redo', 0)} batch_groups={BSTAT['groups']} batched_windows={BSTAT['batched']} "
          f"prefix_evictions={fv.stats.get('evicted', 0)} prefixes_held={len(fv.prefix)}", flush=True)


if __name__ == "__main__":
    main()
