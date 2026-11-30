#!/usr/bin/env python3
"""Build v6 training windows: every case (train+val+test, all 8 labels +
benign) run through the SAME live pipeline replay/live uses, so training and
serving finally share one window-construction path.

Per case, tiered (each tier only runs if the previous one fails):
  1. discovered     -- honest live discovery (build_resource_key_windows +
                        containment_hit), exactly what replay does. Used
                        whenever it works (~70-100% of cases for most labels).
  2. gold_guided     -- when discovery finds the right RAW GROUP but the
                        generic packer would drop a leg, force both/all gold
                        legs into the packed window (same real transactions,
                        no fabrication -- just skips the truncation heuristic
                        that we measured drops legs on dense candidate pools).
  3. widen_lookback  -- if legs aren't co-located at all in the base lookback,
                        retry group discovery with a larger block range
                        (3 -> 6 -> 10 -> 15).
  4. manual_fallback -- last resort (should be rare): fetch the exact gold
                        tx hashes directly + pad with real neighboring txs
                        from the same blocks. Still 100% real data, just
                        assembled without relying on the grouping heuristics.

Benign windows for each case's tip are ALSO mined for free: any OTHER
candidate window from the same tip that does NOT contain the gold legs
becomes a benign hard-negative sibling (capped per case).

Output: resumable JSONL, one line per built window (+ sibling benigns),
in the same schema as final_merged_splits_v5p (label, roles, grouping_key,
transactions[with role tags]). Checkpoints every case; safe to Ctrl-C/resume.

RPC-only, 16 workers throughout (same concurrency proven stable all
session). Retries with the same chain_tool rate-limit/backoff used
everywhere else. NEVER raises out of a per-case worker -- any exception is
caught, logged, and the case is marked failed so one bad case can't kill an
8-hour run.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, time, threading, traceback, argparse, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)

import chain_tool
import resource_key_window as rkw
import event_anchored_window as eaw
import live_window_filter as lwf
import builders as rr   # containment_hit (windows/builders.py)

RPC = chain_tool.RPC_URL_ENV_VAR


def _build_all_windows(blks, *, tip_first=True, max_window_tx=15):
    """resource_key windows + event_anchored windows, merged & deduped by the
    frozenset of tx hashes. This is the ONE window-construction path -- the
    same call the replay/live agent makes (continuous_ingest.build_windows_
    for_range(window_builder='event_anchored'))."""
    def _n(h):
        return (h or "").lower()
    wins = list(rkw.build_resource_key_windows(
        blks, rpc_url=RPC, tip_first=tip_first, max_window_tx=max_window_tx) or [])
    seen = {frozenset(_n(t.get("hash")) for t in (w.get("transactions") or []))
            for w in wins}
    try:
        ea = eaw.build_event_anchored_windows(
            blks, rpc_url=RPC, tip_first=tip_first, max_window_tx=max_window_tx) or []
    except Exception as e:
        print(f"[build_v6] event_anchored failed ({type(e).__name__}: {e}); rkw only")
        ea = []
    for w in ea:
        fs = frozenset(_n(t.get("hash")) for t in (w.get("transactions") or []))
        if fs and fs not in seen:
            seen.add(fs)
            wins.append(w)
    return wins


WORKERS = 16
MAX_WINDOW_TX = 15
LIVE_PACK_MAX_TX = 20
SIBLINGS_PER_CASE = 2
LOOKBACK_LADDER_DEFAULT = [3, 6, 10, 15]
LOOKBACK_LADDER_L3 = [6, 10, 15, 20]

ROLE_KEYS = ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx")


def norm(h):
    return (h or "").lower()


def bn_int(b):
    try:
        return int(str(b), 16) if str(b).startswith("0x") else int(b)
    except Exception:
        return None


def load_cases(splits_dir: Path):
    out = []
    for split in ("train", "val", "test"):
        p = splits_dir / f"{split}_final_merged.json"
        d = json.load(open(p, encoding="utf-8"))
        for i, w in enumerate(d):
            lab = w.get("label")
            try:
                lab_n = int(lab)
            except (TypeError, ValueError):
                lab_n = "benign"
            txs = w.get("transactions") or []
            bns = [bn_int(t.get("blockNumber")) for t in txs if t.get("blockNumber") is not None]
            if not bns:
                continue
            tip = max(bns)
            roles = w.get("roles") or {}
            need = {k: norm(roles.get(k)) for k in ROLE_KEYS if roles.get(k)}
            # 2026-09-22 fix: attacker_tx_all (the full flood, L2's real
            # signature) was never in `need`, so containment_hit / gold_guided
            # only ever guaranteed the SINGLE attacker_tx hash survived
            # packing -- every other real flood transaction was at the mercy
            # of the generic packer, which measurably dropped some or all of
            # it in 19.4% of L2 cases (94.5% within the gold_guided tier
            # specifically, since _pack_with_forced_legs only force-keeps
            # what's in need_hashes). Folding attacker_tx_all into need makes
            # containment_hit correctly reject an incomplete window and makes
            # gold_guided's forced-leg packer force in the WHOLE flood, not
            # just one leg. Harmless no-op for every other label (only L2
            # populates attacker_tx_all in practice).
            for i, h in enumerate(roles.get("attacker_tx_all") or []):
                hn = norm(h)
                if hn:
                    need[f"attacker_tx_all_{i}"] = hn
            out.append({
                "case_id": f"{split}:{i}",
                "split": split,
                "label": lab_n,
                "roles": roles,
                "need": need,
                "tip": tip,
                "window_id": w.get("window_id"),
            })
    return out


def _fetch_blocks(start, end):
    expected = end - start + 1
    best = []
    for attempt in range(5):
        try:
            res = chain_tool.fetch_block_range(start, end, rpc_url=RPC, full_transactions=False)
            # chain_tool swallows per-block RPC failures internally (prints a
            # warning, returns a SHORT list) instead of raising -- so a
            # rate-limited/failed fetch looks like a normal empty-ish return,
            # not an exception. Retry with real backoff on that too, not just
            # on exceptions, or a busy quota silently yields empty windows.
            if res and len(res) > len(best):
                best = res
            if res and len(res) >= expected:
                return res
        except Exception:
            pass
        time.sleep(2.0 * (attempt + 1))
    return best


def _finalize(hashes_in_order, lean_by_h, roles):
    """Turn a list of hashes into a training-window transaction list with
    role tags added (the ONLY thing that changes vs. what replay/live sees --
    role is stripped again by prompt_format.py at train/prompt time, exactly
    like every other split)."""
    role_by_hash = {}
    for k in ROLE_KEYS:
        h = norm(roles.get(k))
        if h:
            role_by_hash[h] = k.replace("_tx", "")
    txs = []
    for h in hashes_in_order:
        t = lean_by_h.get(h)
        if not t:
            continue
        t = dict(t)
        t["role"] = role_by_hash.get(norm(t.get("hash")), "normal")
        txs.append(t)
    txs.sort(key=lambda t: (bn_int(t.get("blockNumber")) or 0, bn_int(t.get("transactionIndex")) or 0))
    return txs


def _pack_with_forced_legs(touch, lean_by_h, need_hashes, family, max_tx=LIVE_PACK_MAX_TX):
    """Pack a raw group down to max_tx, GUARANTEEING every need_hashes member
    that's actually in touch survives -- reuses the family's real packer for
    ordering quality, then splices in anything the packer dropped."""
    if family == "oracle_cluster":
        packed = rkw._pack_oracle_block(touch, lean_by_h, max_window_tx=max_tx)
    elif family in ("nft_asset", "nft_mint", "nft_contract_to", "to_addr", "calldata_sel"):
        packed = rkw._pack_family_window(touch, lean_by_h, max_window_tx=max_tx)
    else:
        ordered = sorted(touch, key=lambda h: (bn_int(lean_by_h[h].get("blockNumber")) or 0,
                                                bn_int(lean_by_h[h].get("transactionIndex")) or 0))
        packed = ordered[:max_tx]
    packed_set = set(packed)
    missing = [h for h in need_hashes if h in touch and h not in packed_set]
    if missing:
        packed = list(packed)
        drop_n = len(missing)
        non_required = [h for h in packed if h not in need_hashes]
        for h in non_required[-drop_n:] if drop_n <= len(non_required) else non_required:
            packed.remove(h)
        packed.extend(missing)
    return packed


def _find_raw_group_with_all(groups, need_hashes):
    """Search every family/key for the smallest raw group containing every
    hash in need_hashes. Returns (family, touch_set) or (None, None)."""
    best = None
    for family, keydict in groups.items():
        for key, members in keydict.items():
            if need_hashes.issubset(members):
                if best is None or len(members) < len(best[1]):
                    best = (family, members)
    return best if best else (None, None)


def build_one(case):
    label = case["label"]
    tip = case["tip"]
    roles = case["roles"]
    need_hashes = set(case["need"].values())

    if not need_hashes:
        # benign: no gold legs to guarantee -- try honest discovery first
        # (whatever family finds it), but many benign examples predate the
        # DeFi/NFT/oracle infrastructure the resource-key families detect
        # (pre-2018 blocks -> build_resource_key_windows legitimately finds
        # ZERO families, there's nothing protocol-specific to group). Fall
        # back to "just the real transactions in this block, chronological"
        # -- a benign window doesn't need to match an attack-family pattern,
        # it needs to be real chain activity with nothing attack-related in
        # it, which this guarantees for ANY era.
        for attempt in range(3):
            try:
                start = max(0, tip - 3 + 1)
                blks = _fetch_blocks(start, tip)
                if not blks:
                    continue
                windows = _build_all_windows(
                    blks, tip_first=True, max_window_tx=MAX_WINDOW_TX
                )
                if windows:
                    w = max(windows, key=lambda w: len(w.get("transactions") or []))
                    lw = dict(w); lw.pop("label", None); lw.pop("roles", None)
                    packed = lwf.prepare_role_blank_prompt_window(lw, max_tx=LIVE_PACK_MAX_TX)
                    lean_by_h = {norm(t.get("hash")): t for t in (w.get("transactions") or [])}
                    hs = [norm(t.get("hash")) for t in (packed.get("transactions") or [])]
                    txs = _finalize(hs, lean_by_h, {})
                    if len(txs) >= 2:
                        return {"case_id": case["case_id"], "status": "benign_discovered",
                                "lookback": 3, "transactions": txs, "siblings": []}

                # fallback: raw chronological slice of the actual fetched blocks
                lean_by_h = {}
                for b in blks:
                    for t in b.get("transactions") or []:
                        h = norm(t.get("hash"))
                        if h:
                            lean_by_h[h] = t
                if len(lean_by_h) >= 2:
                    hs = sorted(lean_by_h, key=lambda h: (bn_int(lean_by_h[h].get("blockNumber")) or 0,
                                                           bn_int(lean_by_h[h].get("transactionIndex")) or 0))
                    hs = hs[-LIVE_PACK_MAX_TX:]
                    txs = _finalize(hs, lean_by_h, {})
                    if len(txs) >= 2:
                        return {"case_id": case["case_id"], "status": "benign_raw_block",
                                "lookback": 3, "transactions": txs, "siblings": []}
            except Exception:
                continue
        return {"case_id": case["case_id"], "status": "failed", "error": "benign build failed"}

    ladder = LOOKBACK_LADDER_L3 if label == 3 else LOOKBACK_LADDER_DEFAULT
    last_err = None
    for lookback in ladder:
        try:
            start = max(0, tip - lookback + 1)
            blks = _fetch_blocks(start, tip)
            if not blks:
                continue
            windows = _build_all_windows(
                blks, tip_first=True, max_window_tx=MAX_WINDOW_TX
            )

            # tier 1: honest discovery
            hit, matched_w, matched_hashes = rr.containment_hit(windows, "roles", need_hashes)
            if hit and matched_w is not None:
                lw = dict(matched_w)
                lw.pop("label", None); lw.pop("roles", None)
                try:
                    packed = lwf.prepare_role_blank_prompt_window(lw, max_tx=LIVE_PACK_MAX_TX)
                    packed_hashes = [norm(t.get("hash")) for t in (packed.get("transactions") or [])]
                except Exception:
                    packed_hashes = None
                if packed_hashes and need_hashes.issubset(set(packed_hashes)):
                    lean_by_h = {norm(t.get("hash")): t for t in (matched_w.get("transactions") or [])}
                    txs = _finalize(packed_hashes, lean_by_h, roles)
                    siblings = _mine_siblings(windows, matched_w, need_hashes, lean_by_h_all=None)
                    return {"case_id": case["case_id"], "status": "discovered",
                            "lookback": lookback, "transactions": txs, "siblings": siblings}

            # tier 2/3: gold-guided from a raw group at THIS lookback
            _s, _t, lean_by_h, groups = rkw._build_group_index(blks, rpc_url=RPC)
            fam, touch = _find_raw_group_with_all(groups, need_hashes)
            if fam is not None:
                packed_hashes = _pack_with_forced_legs(touch, lean_by_h, need_hashes, fam)
                txs = _finalize(packed_hashes, lean_by_h, roles)
                return {"case_id": case["case_id"], "status": "gold_guided",
                        "lookback": lookback, "family": fam, "transactions": txs, "siblings": []}
            # else: not co-located even raw at this lookback -> widen (loop continues)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            continue

    # tier 4: manual fallback -- fetch gold hashes directly + real neighbours
    try:
        widest = ladder[-1]
        start = max(0, tip - widest + 1)
        blks = _fetch_blocks(start, tip)
        lean_by_h = {}
        for b in blks or []:
            for t in b.get("transactions") or []:
                h = norm(t.get("hash"))
                if h:
                    lean_by_h[h] = t
        missing_gold = [h for h in need_hashes if h not in lean_by_h]
        for h in missing_gold:
            tx = chain_tool.fetch_transaction_by_hash(h, rpc_url=RPC)
            if tx:
                lean_by_h[norm(tx.get("hash"))] = tx
        if not need_hashes.issubset(set(lean_by_h.keys())):
            return {"case_id": case["case_id"], "status": "failed",
                    "error": last_err or "gold hashes unfetchable"}
        neighbours = [h for h in lean_by_h if h not in need_hashes]
        neighbours.sort(key=lambda h: (bn_int(lean_by_h[h].get("blockNumber")) or 0,
                                        bn_int(lean_by_h[h].get("transactionIndex")) or 0))
        keep_n = max(0, LIVE_PACK_MAX_TX - len(need_hashes))
        packed_hashes = list(need_hashes) + neighbours[:keep_n]
        txs = _finalize(packed_hashes, lean_by_h, roles)
        return {"case_id": case["case_id"], "status": "manual_fallback",
                "lookback": widest, "transactions": txs, "siblings": []}
    except Exception as e:
        return {"case_id": case["case_id"], "status": "failed",
                "error": f"{type(e).__name__}: {e}"}


def _mine_siblings(windows, matched_w, need_hashes, lean_by_h_all, cap=SIBLINGS_PER_CASE):
    out = []
    others = [w for w in windows if w is not matched_w]
    random.shuffle(others)
    for w in others:
        hs = {norm(t.get("hash")) for t in (w.get("transactions") or [])}
        if hs & need_hashes:
            continue
        lean_by_h = {norm(t.get("hash")): t for t in (w.get("transactions") or [])}
        txs = _finalize(list(hs)[:LIVE_PACK_MAX_TX], lean_by_h, {})
        if len(txs) >= 2:
            out.append(txs)
        if len(out) >= cap:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default=str(HERE / "final_merged_splits_v5p"))
    ap.add_argument("--out", default=str(HERE / "v6_windows.jsonl"))
    ap.add_argument("--limit", type=int, default=None, help="cap total cases (for a test run)")
    ap.add_argument("--labels", default=None, help="comma list, e.g. 3 or 0,3,6 (default: all)")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--cap-train", type=int, default=None, help="max cases per label in train split")
    ap.add_argument("--cap-val", type=int, default=None, help="max cases per label in val split")
    ap.add_argument("--cap-test", type=int, default=None, help="max cases per label in test split")
    args = ap.parse_args()

    cases = load_cases(Path(args.splits_dir))
    if args.labels:
        want = set()
        for p in args.labels.split(","):
            p = p.strip()
            want.add(p if p == "benign" else int(p))
        cases = [c for c in cases if c["label"] in want]

    caps = {"train": args.cap_train, "val": args.cap_val, "test": args.cap_test}
    if any(caps.values()):
        rng = random.Random(42)
        import collections as _c
        by_bucket = _c.defaultdict(list)
        for c in cases:
            by_bucket[(c["split"], str(c["label"]))].append(c)
        capped = []
        for (split, lab), items in by_bucket.items():
            cap = caps.get(split)
            if cap and len(items) > cap:
                rng.shuffle(items)
                items = items[:cap]
            capped.extend(items)
        print(f"[cap] {len(cases)} -> {len(capped)} cases after per-(split,label) caps {caps}")
        cases = capped

    if args.limit:
        random.Random(42).shuffle(cases)
        cases = cases[: args.limit]

    out_path = Path(args.out)
    done_ids = set()
    n_prev_failed = 0
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    # failed cases are NOT considered done -- retry them on
                    # resume (fixes a bug where a transient RPC failure would
                    # permanently drop a case from the dataset).
                    if r.get("status") == "failed":
                        n_prev_failed += 1
                        continue
                    done_ids.add(r["case_id"])
                except Exception:
                    pass
        print(f"[resume] {len(done_ids)} cases already done, "
              f"{n_prev_failed} previously-failed cases queued for retry", flush=True)

    todo = [c for c in cases if c["case_id"] not in done_ids]
    print(f"[start] {len(cases)} total cases, {len(todo)} to build, workers={args.workers}", flush=True)

    chain_tool.set_max_concurrent_fetches(args.workers)
    chain_tool.connect(RPC, force_reconnect=True)

    lock = threading.Lock()
    out_f = out_path.open("a", encoding="utf-8")
    done = 0
    status_tally = {}
    t0 = time.monotonic()

    def _run(case):
        try:
            return build_one(case)
        except Exception as e:
            return {"case_id": case["case_id"], "status": "failed",
                    "error": f"UNCAUGHT {type(e).__name__}: {e}\n{traceback.format_exc()[-500:]}"}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run, c): c for c in todo}
        for fut in as_completed(futs):
            case = futs[fut]
            res = fut.result()
            res["label"] = case["label"]
            res["split"] = case["split"]
            res["roles"] = case["roles"]
            with lock:
                done += 1
                status_tally[res["status"]] = status_tally.get(res["status"], 0) + 1
                out_f.write(json.dumps(res) + "\n")
                out_f.flush()
                if done % 100 == 0 or done == len(todo):
                    rate = done / max(time.monotonic() - t0, 1e-6)
                    eta = (len(todo) - done) / max(rate, 1e-6)
                    print(f"[{done}/{len(todo)}] {rate:.2f}/s eta {eta/60:.1f}m tally={status_tally}",
                          flush=True)

    out_f.close()
    print(f"[DONE] wrote {out_path}. final tally: {status_tally}", flush=True)


if __name__ == "__main__":
    main()
