"""ref_live.py (2026-10-05) -- REFERENCE live runner = exactly the feedback-loop live path, per whole BLOCK (tip).

Reference path (what loop_v3 cycles 1-5 ran; do not change it here):
  windows : latency_sim/build_bench.py comms_free replay of a recording (event_anchored, 4-block span, max 15 tx,
            ext_back 3, oracle scan 0) + cross-tip content-digest dedup  -> the NEW windows of each tip
  verdict : loop_v3/live_run.py -> online_ab_replay.real_verdict_fn(adapter, tier 2, max_new_tokens 512,
            lora_merge=True, before_response / worked_example, apply_lessons=False), ONE window per call,
            env CLEAN_LOOP_RULES/EXAMPLES = loop_v3 frozen learned RAG rules
  label   : lesson_store._normalize_label(parsed)  ('parse_fail' when nothing parsed)
  publish : feedback_layer.apply_feedback_layer (L6/L7 log tool -> 8 frozen guard rules) == loop_v3/post.py logic

Speed variants are OPT-IN (--variant) and must reproduce the reference labels exactly (compare_runs.py).

Timing per tip (seconds). INCLUDED in detection latency: build (CPU, comms-free), dedup, verdict (prompt build +
generate + parse), feedback layer minus receipt RPC. EXCLUDED (reported separately): receipt RPC, report generation.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import argparse, json, os, sys, time, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths as _paths_cfg
SIM = _paths_cfg.WORK          # recordings are read from SIM / "recordings" (= paths.RECORDINGS)
ORIG_CWD = os.getcwd()
os.chdir(_paths_cfg.WORK)                              # relative run files land in work/ (the loop ran from the agent folder)
os.environ.setdefault("CLEAN_LOOP_RULES", str(_paths_cfg.RULE_TEXTS_REPLAY))   # live feedback-loop cycles may set their own file      # same strings as run_confirm.sh
os.environ["CLEAN_LOOP_EXAMPLES"] = str(_paths_cfg.RULE_EXAMPLES_EMPTY)

ADAPTER = str(_paths_cfg.ADAPTER)
REF_KW = dict(live_mode=True, max_new_tokens=512, routed_context_tier=2, apply_lessons=False,
              lesson_store_obj={}, lessons_placement="before_response", lessons_style="worked_example")


def window_digest(window):                             # == build_bench.window_digest
    txs = [{k: v for k, v in tx.items() if not str(k).startswith("_")}
           for tx in (window.get("transactions") or []) if isinstance(tx, dict)]
    return hashlib.sha1(json.dumps(txs, sort_keys=True, default=str).encode()).hexdigest()


def _no_timing(w):                                    # build-time stamps differ every run; never in the prompt
    w = {k: v for k, v in w.items() if k != "_phase_timing"}
    if isinstance(w.get("_live_construction"), dict):
        w["_live_construction"] = {k: v for k, v in w["_live_construction"].items() if k != "timing"}
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--range", required=True, help="recording name, e.g. s9")
    ap.add_argument("--tips", required=True, help="comma list of tips to classify (all tips are BUILT, in order)")
    ap.add_argument("--variant", default="ref", choices=["ref", "labelstop", "labelstop_batch", "fast", "fasttree", "fastgreedy"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1", help="k/n: this process classifies new windows with position %% n == k "
                    "(n processes on one GPU, each window computed exactly as in the reference)")
    ap.add_argument("--barrier-dir", default=None, help="shared dir: all shards start each tip's verdicts together")
    ap.add_argument("--delta", type=float, default=None, help="fast: certification margin (from calibrate.py)")
    ap.add_argument("--confirm-in-report", action="store_true",
                    help="published alarm counts as detected at its certified decision; the full-JSON confirmation "
                         "runs after the detection clock (report stage) and its outcome is recorded")
    ap.add_argument("--max-rows", type=int, default=4, help="labelstop_batch: max windows per generate()")
    ap.add_argument("--token-budget", type=int, default=26000, help="labelstop_batch: rows*longest prompt cap")
    a = ap.parse_args()
    a.out = str((Path(ORIG_CWD) / a.out).resolve())
    sel = {int(t) for t in a.tips.split(",")}

    import chain_tool, continuous_ingest, event_anchored_window, rpc_sim
    import lesson_store as ls
    import trace_logger
    rec = SIM / "recordings"
    meta = json.loads((rec / f"{a.range}.meta.json").read_text())
    store = rpc_sim.load_store(rec / f"{a.range}.rpc.jsonl.gz")
    event_anchored_window.ORACLE_SCAN_BACK = meta.get("oracle_scan_back", 5)
    stored = [json.loads(l) for l in open(rec / f"{a.range}.windows.jsonl", encoding="utf-8")]
    gidx = {}                                          # (tip, digest) -> global idx (== live_run idx)
    for i, r in enumerate(stored):
        gidx[(r["tip"], window_digest(r["window"]))] = i

    # ---- model: exactly real_verdict_fn's load + merge ----
    from model_verdict import real_verdict_fn
    t_load = time.perf_counter()
    real_verdict_fn(ADAPTER, 2, 512, lora_merge=True, lessons_placement="before_response",
                    lessons_style="worked_example")
    import classify_tool as ct
    import feedback_layer
    os.environ["FEEDBACK_LAYER_LOG"] = str(_paths_cfg.REALTIME / (Path(a.out).stem + "_feedback_log.jsonl"))
    load_s = time.perf_counter() - t_load
    tok = ct._MODEL_CACHE["tokenizer"]
    print(f"[ref] model loaded+merged in {load_s:.0f}s; variant={a.variant}", flush=True)
    fv = None
    if a.variant in ("fast", "fasttree", "fastgreedy"):
        from fastpath import FastVerdict
        assert a.delta is not None, "--delta required for the fast variant"
        fv = FastVerdict(ct, ct._MODEL_CACHE["model"], tok, REF_KW, delta=a.delta,
                         max_steps=150 if a.variant == "fastgreedy" else 6)

    # Block timestamps for the prompt (prompt_parity, live_mode): the loop fetched them over RPC from the real chain.
    # Comms-free: serve the SAME chain values from the recorded block headers; a miss is fetched over a separate
    # HTTP session (never touches chain_tool's replay state) and counted as excluded RPC time.
    import prompt_parity, requests
    for k, v in store.items():
        if k.startswith("eth_getBlockByNumber|"):
            res = (json.loads(v["r"]) if isinstance(v["r"], str) else v["r"]).get("result") or {}
            if res.get("number") and res.get("timestamp"):
                prompt_parity._BLOCK_TS_CACHE[int(res["number"], 16)] = int(res["timestamp"], 16)
    TS = {"miss": 0, "miss_s": 0.0}
    _sess = requests.Session()

    def _ts_fetch(block_num, rpc_url=None):
        with prompt_parity._BLOCK_TS_LOCK:
            if block_num in prompt_parity._BLOCK_TS_CACHE:
                return prompt_parity._BLOCK_TS_CACHE[block_num]
        t = time.perf_counter()
        try:
            j = _sess.post(chain_tool.RPC_URL_ENV_VAR, timeout=60, json={"jsonrpc": "2.0", "id": 1,
                           "method": "eth_getBlockByNumber", "params": [hex(block_num), False]}).json()
            ts = int(j["result"]["timestamp"], 16)
        except Exception:
            ts = None
        TS["miss"] += 1; TS["miss_s"] += time.perf_counter() - t
        if ts is not None:
            with prompt_parity._BLOCK_TS_LOCK:
                prompt_parity._BLOCK_TS_CACHE[block_num] = ts
        return ts
    prompt_parity._fetch_block_timestamp = _ts_fetch
    print(f"[ref] block timestamps preloaded from recording: {len(prompt_parity._BLOCK_TS_CACHE)}", flush=True)

    prov = rpc_sim.install(chain_tool, "http://replay.invalid", "replay", store, head=max(meta["tips"]) + 5,
                           latency_scale=0.0, rate_limit=False)
    sampler = trace_logger.TraceSampler(f"ref_{Path(a.out).stem}")
    sampler.start("run")
    seen = set()
    out = open(a.out, "w", encoding="utf-8")
    for t in meta["tips"]:
        if t > max(sel):
            break
        prov.reset_counters()
        assert chain_tool._CHAIN_STATE["w3"].provider is prov, "replay provider was replaced -- comms-free broken"
        ts_miss0, ts_s0 = TS["miss"], TS["miss_s"]
        t0 = time.perf_counter()
        wins = continuous_ingest.build_windows_for_range(
            t - meta["lookback"] + 1, t, rpc_url="http://replay.invalid",
            max_transactions_per_window=meta["max_window_tx"], window_builder=meta["builder"],
            ext_back_blocks=meta.get("ext_back_blocks", 5))
        t1 = time.perf_counter()
        new = []
        for w in wins:
            d = window_digest(w)
            if d not in seen:
                seen.add(d); new.append((d, json.loads(json.dumps(w, default=str))))   # == recording's JSON form
        t2 = time.perf_counter()
        if t not in sel:
            continue
        k_sh, n_sh = (int(x) for x in a.shard.split("/"))
        if n_sh > 1:
            new = [x for i, x in enumerate(new) if i % n_sh == k_sh]
            if a.barrier_dir:                            # wait until every shard has built this tip
                bd = Path(a.barrier_dir); bd.mkdir(parents=True, exist_ok=True)
                (bd / f"{t}_{k_sh}").write_text("ready")
                while len(list(bd.glob(f"{t}_*"))) < n_sh:
                    time.sleep(0.01)
            b_s, d_s = t1 - t0, t2 - t1                   # keep build+dedup time, drop barrier wait
            t2 = time.perf_counter(); t1 = t2 - d_s; t0 = t1 - b_s
        per_win = []
        import torch
        torch.cuda.reset_peak_memory_stats()
        batch_res, batch_s = {}, 0.0
        if a.variant == "labelstop_batch" and new:
            # whole tip in one call: length-sorted micro-batches (rows <= max_rows, rows*longest <= token_budget)
            tb = time.perf_counter()
            rl = ct.classify_windows_batch([w for _, w in new], **REF_KW, stop_after_label=True,
                                           max_rows=a.max_rows, token_budget=a.token_budget)
            batch_s = time.perf_counter() - tb
            batch_res = {d: r for (d, _), r in zip(new, rl)}
        prep = {}
        if fv is not None and new:                       # CPU prompt prep runs ahead of the GPU in a thread
            from concurrent.futures import ThreadPoolExecutor
            _pool = ThreadPoolExecutor(1)
            prep = {d: _pool.submit(fv.prepare, w) for d, w in new}
        deferred = []
        for d, w in new:
            tv = time.perf_counter()
            confirm_s = 0.0; path = "full"; fastflag = False
            n_leaves = 1; hyp_rpc = [0.0]; decide_s = 0.0
            if a.variant == "fasttree":
                f = fv.verdict_tree(w, prepared=prep[d].result())
                if f is not None:
                    leaves = sorted({str(ls._normalize_label(x)) for x in f["leaves"]})
                    n_leaves = len(f["leaves"])
                    def _decide(lb):                     # frozen feedback layer on a hypothetical label (side log only)
                        if lb in ("benign", "None"):
                            return ("benign", False)
                        keep = os.environ.get("FEEDBACK_LAYER_LOG")
                        os.environ["FEEDBACK_LAYER_LOG"] = keep.replace(".jsonl", "_hypothetical.jsonl")
                        try:
                            rp = feedback_layer.apply_feedback_layer({"predicted_label": lb}, w)
                        finally:
                            os.environ["FEEDBACK_LAYER_LOG"] = keep
                        hyp_rpc[0] += ((rp.get("feedback_layer") or {}).get("receipts_fetch_ms") or 0) / 1000
                        return (str((rp.get("feedback_layer") or {}).get("final_label")), bool(rp.get("publish_as_attack")))
                    _td = time.perf_counter()
                    decisions = {_decide(lb) for lb in leaves}
                    decide_s = time.perf_counter() - _td
                    if len(decisions) != 1:
                        f = None                          # leaves disagree on the FINAL decision -> exact path
                        fv.stats["fallback"]["leaves_disagree"] = fv.stats["fallback"].get("leaves_disagree", 0) + 1
                if f is not None:
                    path = "labelstop"; lab = str(ls._normalize_label(f["leaves"][0])); res = {"raw_text": f["text"]}
                else:
                    res = ct.classify_windows_batch([w], **REF_KW, stop_after_label=True)[0]
                    m = ct._LABEL_DONE_RE.search(res.get("raw_text") or "")
                    if m:
                        path = "labelstop"; lab = str(ls._normalize_label(m.group(1)))
                    else:
                        res = ct.classify_windows_batch([w], **REF_KW)[0]
                fastflag = f is not None
            if a.variant == "fastgreedy":
                # OPTION 2 (accuracy re-validated, not certified): fast path greedy label, no margin check
                f = fv.verdict(w)
                if f is not None:
                    path = "labelstop"; lab = str(ls._normalize_label(f["label"])); res = {"raw_text": f["text"]}
                else:
                    res = ct.classify_windows_batch([w], **REF_KW, stop_after_label=True)[0]
                    m = ct._LABEL_DONE_RE.search(res.get("raw_text") or "")
                    if m:
                        path = "labelstop"; lab = str(ls._normalize_label(m.group(1)))
                    else:
                        res = ct.classify_windows_batch([w], **REF_KW)[0]
                fastflag = f is not None
            if a.variant == "fast":
                f = fv.verdict(w)
                if f is not None:                       # certified: identical to the label-stop reference tokens
                    path = "labelstop"; lab = str(ls._normalize_label(f["label"])); res = {"raw_text": f["text"]}
                else:                                   # not certified -> exact reference label-stop path
                    res = ct.classify_windows_batch([w], **REF_KW, stop_after_label=True)[0]
                    m = ct._LABEL_DONE_RE.search(res.get("raw_text") or "")
                    if m:
                        path = "labelstop"; lab = str(ls._normalize_label(m.group(1)))
                    else:
                        res = ct.classify_windows_batch([w], **REF_KW)[0]
                fastflag = f is not None
            if a.variant in ("labelstop", "labelstop_batch"):
                # label-stop: same prompt, same greedy generate, stopped once the label value is complete
                res = batch_res[d] if a.variant == "labelstop_batch" else                     ct.classify_windows_batch([w], **REF_KW, stop_after_label=True)[0]
                m = ct._LABEL_DONE_RE.search(res.get("raw_text") or "")
                if m:
                    path = "labelstop"
                    lab = str(ls._normalize_label(m.group(1)))
                else:                                   # no label in the stopped text -> reference path
                    res = ct.classify_windows_batch([w], **REF_KW)[0]
            if path == "full":
                res = res if a.variant != "ref" else ct.classify_windows_batch([w], **REF_KW)[0]
                p = res.get("parsed")
                parse_fail = not isinstance(p, dict) or not p
                lab = "parse_fail" if parse_fail else str(ls._normalize_label(p if isinstance(p, dict) else {}))
            tv1 = time.perf_counter()
            report = {"predicted_label": None if lab == "parse_fail" else lab}
            report = feedback_layer.apply_feedback_layer(report, w) if lab not in ("parse_fail", "None") else report
            if path == "labelstop" and report.get("publish_as_attack") and a.confirm_in_report:
                deferred.append((d, w, lab, str((report.get("feedback_layer") or {}).get("final_label"))))
            elif path == "labelstop" and report.get("publish_as_attack"):   # (any label-stop variant)
                # a PUBLISHED alarm is confirmed on the full reference generation (exact parse / parse_fail
                # semantics, and the JSON the report needs); counted inside detection time
                tc = time.perf_counter()
                res = ct.classify_windows_batch([w], **REF_KW)[0]
                p = res.get("parsed")
                parse_fail = not isinstance(p, dict) or not p
                lab = "parse_fail" if parse_fail else str(ls._normalize_label(p if isinstance(p, dict) else {}))
                report = {"predicted_label": None if lab == "parse_fail" else lab}
                report = feedback_layer.apply_feedback_layer(report, w) if lab not in ("parse_fail", "None") else report
                confirm_s = time.perf_counter() - tc; path = "labelstop+confirm"
            tv2 = time.perf_counter()
            fl = report.get("feedback_layer") or {}
            fetch_s = (fl.get("receipts_fetch_ms") or 0) / 1000
            per_win.append({
                "idx": gidx.get((t, d)), "digest": d, "label": lab,
                "same_as_stored": gidx.get((t, d)) is not None and _no_timing(stored[gidx[(t, d)]]["window"]) == _no_timing(w),
                "final": fl.get("final_label", "benign" if lab in ("benign", "parse_fail", "None") else lab),
                "published": bool(report.get("publish_as_attack")), "rule": fl.get("rule"), "log_tool": fl.get("log_tool"),
                "n_tx": len(w.get("transactions") or []),
                "gen_tokens": len(tok(res.get("raw_text") or "")["input_ids"]),
                "path": path, "fast": fastflag, "n_leaves": n_leaves, "verdict_s": round(tv1 - tv + confirm_s - hyp_rpc[0], 4), "confirm_s": round(confirm_s, 4), "generate_s": (res.get("_classify_timing") or {}).get("generate_s"),
                "layer_s": round(tv2 - tv1 - confirm_s - fetch_s, 4), "hyp_rpc_s": round(hyp_rpc[0], 3), "decide_s": round(decide_s, 4),
                "tree_timing": dict(getattr(fv, "last_timing", {}) or {}) if fv is not None else None, "receipts_fetch_s": round(fetch_s, 3),
                "raw_text": res.get("raw_text"),
            })
        # report stage (after the detection clock): full-JSON confirmation of deferred published alarms
        t_rep = time.perf_counter(); confirmed = []
        for d, w, lab0, fin0 in deferred:
            rr = ct.classify_windows_batch([w], **REF_KW)[0]; pp = rr.get("parsed")
            lab1 = "parse_fail" if (not isinstance(pp, dict) or not pp) else str(ls._normalize_label(pp))
            keep = os.environ.get("FEEDBACK_LAYER_LOG"); os.environ["FEEDBACK_LAYER_LOG"] = keep.replace(".jsonl", "_report.jsonl")
            try:
                rp = feedback_layer.apply_feedback_layer({"predicted_label": lab1}, w) if lab1 not in ("parse_fail", "None") else {}
            finally:
                os.environ["FEEDBACK_LAYER_LOG"] = keep
            fin1 = str((rp.get("feedback_layer") or {}).get("final_label")) if rp.get("publish_as_attack") else "benign"
            confirmed.append({"digest": d, "detect_label": lab0, "detect_final": fin0, "report_label": lab1,
                              "report_final": fin1, "same": fin0 == fin1})
            for x in per_win:
                if x["digest"] == d:
                    x["final_after_report"] = fin1; x["published_after_report"] = fin1 != "benign"
        report_s = time.perf_counter() - t_rep
        ts_rpc_s = TS["miss_s"] - ts_s0                  # timestamp RPC inside prompt building: excluded
        verdict_s = sum(x["verdict_s"] for x in per_win) + batch_s - ts_rpc_s
        layer_s = sum(x["layer_s"] for x in per_win)
        row = {"range": a.range, "tip": t, "variant": a.variant, "n_windows": len(wins), "n_new": len(new),
               "build_s": round(t1 - t0, 4), "dedup_s": round(t2 - t1, 4), "verdict_s": round(verdict_s, 3),
               "layer_s": round(layer_s, 4), "receipts_fetch_s": round(sum(x["receipts_fetch_s"] for x in per_win), 3),
               "batch_s": round(batch_s, 3), "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "n_fast": sum(x["fast"] for x in per_win), "report_confirm_s": round(report_s, 3), "deferred_confirms": confirmed, "max_rows": a.max_rows if a.variant == "labelstop_batch" else 1,
               "ts_rpc_misses": TS["miss"] - ts_miss0, "ts_rpc_s": round(ts_rpc_s, 3),
               "T_detect_s": round((t2 - t0) + verdict_s + layer_s, 3),
               "rpc_calls_recorded": prov.n_calls, "windows": per_win}
        out.write(json.dumps(row) + "\n"); out.flush()
        if fv is not None:
            print(f"[ref] fast stats so far: {fv.stats}", flush=True)
        print(f"[ref] tip {t}: new={len(new)} build={t1-t0:.2f}s verdict={verdict_s:.1f}s layer={layer_s:.3f}s "
              f"T_detect={row['T_detect_s']:.1f}s alarms={sum(x['label'] not in ('benign','parse_fail') for x in per_win)} "
              f"published={sum(x['published'] for x in per_win)}", flush=True)
    sampler.stop()
    out.close()
    print(f"[ref] DONE; gpu trace: {sampler.log_path}", flush=True)


if __name__ == "__main__":
    main()
