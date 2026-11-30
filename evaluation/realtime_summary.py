"""Latency numbers for the baseline comparison (read-only on all recorded runs).

Live  : per-block CSV 00- thesis writing/per_block_data/live_final_per_block.csv (1,179 blocks)
        window recording 10- Building AI Agent/live_ref/results/live_final.jsonl (field windows[].n_tx)
Replay: per-block CSV 00- thesis writing/per_block_data/replay_final3_per_block.csv (1,180 blocks, 20 ranges)
        window recordings 10- Building AI Agent/live_ref/results/fin3D_<range>.jsonl (option D = the final3 run)
GPU time per window      = sum(gpu_busy_s) / sum(windows_checked)       (and the mean of the per-block ratio)
GPU time per transaction = sum(gpu_busy_s) / sum(n_tx of checked windows)
Varun's numbers are typed from their Table 2 (paper p. 122).
usage: latency_numbers.py [varun_timing.json] -> ../outputs/latency_numbers.json (copied to baselines/latency_numbers.json)
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import csv, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; PB = _paths.REALTIME   # per-block CSV/JSON written by realtime_*_metrics.py
RES = _paths.REALTIME


def rec(paths):
    out = {}
    for p in paths:
        for r in map(json.loads, open(p, encoding="utf-8")):
            out[int(r["tip"])] = [int(w["n_tx"]) for w in r["windows"]]
    return out


def summarise(rows, wins, gpu_col, src_csv, src_rec):
    ntx = [n for r in rows for n in wins[int(r["block"])]]
    wc = [int(r["windows_checked"]) for r in rows]; gpu = [float(r[gpu_col]) for r in rows]
    mism = sum(len(wins[int(r["block"])]) != int(r["windows_checked"]) for r in rows)
    return {"blocks": len(rows), "checked_windows_total": sum(wc),
            "recording_vs_csv_window_count_mismatches": mism,
            "tx_per_checked_window": {"mean": st.mean(ntx), "median": st.median(ntx), "min": min(ntx), "max": max(ntx), "windows": len(ntx)},
            "checked_windows_per_block": {"mean": st.mean(wc), "median": st.median(wc)},
            "gpu_s_per_block": {"mean": st.mean(gpu), "median": st.median(gpu), "column": gpu_col},
            "gpu_s_per_window": {"ratio_of_totals": sum(gpu) / sum(wc),
                                 "mean_of_block_ratios": st.mean(g / w for g, w in zip(gpu, wc) if w)},
            "gpu_s_per_tx": {"ratio_of_totals": sum(gpu) / len(ntx) / st.mean(ntx)},
            "sources": {"per_block": src_csv, "tx_counts": src_rec + " field windows[].n_tx",
                        "gpu": f"{src_csv} column {gpu_col}", "windows": f"{src_csv} column windows_checked"}}


def main():
    live = list(csv.DictReader(open(PB / "live_final_per_block.csv", encoding="utf-8")))
    rep = list(csv.DictReader(open(PB / "replay_final3_per_block.csv", encoding="utf-8")))
    lw = rec([RES / "live_final.jsonl"]); rw = rec(sorted(p for p in RES.glob("fin3D_*.jsonl") if not p.stem.endswith(("_feedback_log", "_skipped"))))
    lv_stats = json.load(open(PB / "live_final_stats.json", encoding="utf-8"))
    out = {
        "varun_reported": {
            "detector_present_s": 12.37, "detector_absent_s": 9.52, "difference_s_computed_from_table": round(12.37 - 9.52, 2),
            "paper_wording": "less than 3 seconds of extra time is taken for each transaction",
            "what_it_measures": "average end-to-end transaction execution time over 10 transactions, with vs without the "
                                "Attack Detector smart contract (Solidity MLP + LSTM weights) in the call path; includes on-chain "
                                "execution and block inclusion; not model inference time",
            "setting": "Rinkeby testnet, contracts deployed via Remix after Ganache/Mocha tests; on-chain prevention",
            "source": "Varun et al. 2022, Table 2 and Section 5.4 (p. 122)"},
        "ours_live": summarise(live, lw, "gpu_busy_s", "work/realtime/live_final_per_block.csv",
                               "work/realtime/live_final.jsonl"),
        "ours_replay": summarise(rep, rw, "gpu_busy_s", "work/realtime/replay_final3_per_block.csv",
                                 "work/realtime/fin3D_*.jsonl"),
        "ours_live_block_decision_s": {"mean": lv_stats["detection_excl_build_all"]["mean"],
                                       "median": lv_stats["detection_excl_build_all"]["median"],
                                       "source": "work/realtime/live_final_stats.json field detection_excl_build_all"},
    }
    out["ours_live"]["gpu_model_s_per_window"] = sum(float(r["gpu_model_s"]) for r in live) / sum(int(r["windows_checked"]) for r in live)
    if len(sys.argv) > 1:
        out["baseline_inference"] = json.load(open(sys.argv[1], encoding="utf-8"))
    json.dump(out, open(_paths.RESULTS / "latency_numbers.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "varun_reported"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
