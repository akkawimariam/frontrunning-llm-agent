"""One-off rebuild for the 289 L2 windows found to have partial/total
attacker-flood loss (see l2_affected_windows.json, produced by the
2026-09-22 sanity-check session -- root cause: load_cases() in
build_v6_windows.py never put attacker_tx_all into `need`, so the packer was
free to drop real flood transactions; fixed there this same session).

Re-derives the ORIGINAL case (tip, roles, need) for each affected window from
final_merged_splits_v5p (the same source build_v6_windows.py's load_cases()
reads), using the PATCHED load_cases() so `need` now includes the full
attacker_tx_all flood. Matches to the 289 affected windows by attacker_tx
hash (stable identity across every later split-rebalancing pass). Runs
build_one() for just these 289 (real RPC calls -- same pipeline, same
chain_tool endpoint, nothing new).

Then:
  1. Re-tags tx roles on each rebuilt window using the exact same logic as
     materialize_attacker_cluster_roles.py (attacker_tx_all -> "attacker"),
     since build_one()'s own _finalize() only tags the single attacker_tx.
  2. Recomputes grouping_key (block_start/block_end) from the rebuilt
     transaction list, defensively (expected unchanged -- the flood was
     already verified single-block for every case).
  3. Splices the 289 rebuilt windows back into
     final_merged_splits_v20_l5_rebalanced IN PLACE (same split each window
     currently lives in, not its original build-time split -- later
     rebalancing passes may have moved it), replacing only `transactions`,
     `roles`, `grouping_key`. window_id/label untouched. Every other window
     byte-identical.

Out: final_merged_splits_v21_l2_flood_fixed/{train,val,test}_final_merged.json
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, time, collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)

import chain_tool
import build_case_windows as bvw

SRC_CASES_DIR = HERE / "final_merged_splits_v5p"
SRC_SPLITS_DIR = HERE / "final_merged_splits_v20_l5_rebalanced"
OUT_DIR = HERE / "final_merged_splits_v21_l2_flood_fixed"
AFFECTED_PATH = HERE / "l2_affected_windows.json"
ROLE_FIELD_TO_TAG = {"attacker_tx": "attacker", "victim_tx": "victim", "profit_tx": "profit", "oracle_tx": "oracle"}
WORKERS = 8


def norm(h):
    return (h or "").lower()


def retag_roles(w):
    """Same logic as materialize_attacker_cluster_roles.py: every tx whose
    hash is in attacker_tx_all (or literally tagged) gets its role field
    set correctly; everything else 'normal'."""
    roles = w.get("roles") or {}
    tag_by_hash = {}
    for field, tag in ROLE_FIELD_TO_TAG.items():
        h = norm(roles.get(field))
        if h:
            tag_by_hash[h] = tag
    for h in (roles.get("attacker_tx_all") or []):
        if isinstance(h, str):
            h = norm(h)
            if h and h not in tag_by_hash:
                tag_by_hash[h] = "attacker"
    for t in w["transactions"]:
        t["role"] = tag_by_hash.get(norm(t.get("hash")), "normal")


def main():
    affected = json.load(open(AFFECTED_PATH, encoding="utf-8"))
    affected_hashes = {a["attacker_tx"] for a in affected}
    print(f"[rebuild] {len(affected_hashes)} affected attacker_tx hashes to rebuild")

    all_cases = bvw.load_cases(SRC_CASES_DIR)
    cases = [c for c in all_cases if c["roles"].get("attacker_tx") in affected_hashes]
    print(f"[rebuild] matched {len(cases)}/{len(affected_hashes)} cases in {SRC_CASES_DIR}")
    missing = affected_hashes - {c["roles"].get("attacker_tx") for c in cases}
    if missing:
        print(f"[rebuild] WARNING: {len(missing)} affected hashes not found in v5p case list (will be left as-is): {list(missing)[:5]}")

    chain_tool.set_max_concurrent_fetches(WORKERS)
    chain_tool.connect(bvw.RPC, force_reconnect=True)

    results = {}
    status_tally = collections.Counter()
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = {pool.submit(bvw.build_one, c): c for c in cases}
        for i, fut in enumerate(as_completed(futs), 1):
            c = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {"case_id": c["case_id"], "status": "failed", "error": f"UNCAUGHT {e}"}
            atk = c["roles"].get("attacker_tx")
            results[atk] = res
            status_tally[res.get("status")] += 1
            if i % 25 == 0 or i == len(cases):
                print(f"[rebuild] {i}/{len(cases)} tally={dict(status_tally)} "
                      f"{time.monotonic()-t0:.0f}s", flush=True)

    json.dump({k: v for k, v in results.items()}, open(HERE / "l2_rebuild_raw_results.json", "w", encoding="utf-8"))
    print(f"[rebuild] final tally: {dict(status_tally)}")

    # ---- splice into the current authoritative splits ----
    rows = {s: json.load(open(SRC_SPLITS_DIR / f"{s}_final_merged.json", encoding="utf-8")) for s in ("train", "val", "test")}
    n0 = {s: len(rows[s]) for s in rows}
    ids_before = {w["window_id"] for s in rows for w in rows[s]}

    replaced = 0
    still_incomplete = []
    failed_rebuild = []
    for s in rows:
        for w in rows[s]:
            if str(w.get("label")) != "2":
                continue
            atk = (w.get("roles") or {}).get("attacker_tx")
            if atk not in results:
                continue
            res = results[atk]
            if res.get("status") == "failed":
                failed_rebuild.append((w["window_id"], res.get("error")))
                continue
            new_txs = res.get("transactions") or []
            if not new_txs:
                failed_rebuild.append((w["window_id"], "empty rebuild result"))
                continue
            w["transactions"] = new_txs
            retag_roles(w)
            bns = [t.get("blockNumber") for t in new_txs if t.get("blockNumber") is not None]
            if bns:
                w["grouping_key"] = {"block_start": min(bns), "block_end": max(bns)}
            replaced += 1

            all_list = (w.get("roles") or {}).get("attacker_tx_all") or [atk]
            present = {t["hash"] for t in new_txs}
            kept = sum(1 for h in all_list if h in present)
            if kept < len(all_list):
                still_incomplete.append((w["window_id"], kept, len(all_list), res.get("status")))

    print(f"\n[splice] replaced {replaced}/{len(affected)} windows")
    print(f"[splice] still-incomplete after rebuild: {len(still_incomplete)}")
    for wid, kept, total, status in still_incomplete[:20]:
        print(f"    {wid}: {kept}/{total} kept (status={status})")
    print(f"[splice] rebuild failures: {len(failed_rebuild)}")
    for wid, err in failed_rebuild[:20]:
        print(f"    {wid}: {err}")

    # ---- safety assertions ----
    n1 = {s: len(rows[s]) for s in rows}
    assert n1 == n0, f"split sizes changed: {n0} -> {n1}"
    ids_after = {w["window_id"] for s in rows for w in rows[s]}
    assert ids_before == ids_after, "window_id set changed"

    OUT_DIR.mkdir(exist_ok=True)
    for s in rows:
        json.dump(rows[s], open(OUT_DIR / f"{s}_final_merged.json", "w", encoding="utf-8"))
    print(f"\n[rebuild] wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
