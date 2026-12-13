"""Real-time performance of the deployed agent (Sections 5.3 and 6.5.4, Table 7, Fig. 15).

Decision time runs from the arrival of a block (in the timed replay, its scheduled release) to the final, verified decision on
its last window: fetching the block, window construction, prompts, inference and verification are all included.

  run-live     the live chain through ETH_RPC_URL for --minutes (paper: 240 min, 1,199 blocks from block 26,612,458)  [GPU, RPC]
  run-replay   timed replay of a recorded live run at its original block intervals                                    [GPU]
  metrics      per-block table, stage statistics, decision-time breakdown and throughput of a run
  summary      Table 7 from the per-block tables of both runs (results/realtime/{live,replay}_per_block.csv)

Both runs use the same agent: tier 3 with worked examples from the training windows, 21 guard rules, 6 rule texts and the five
latency measures of Section 4.4.3.

usage: python evaluation/realtime_benchmark.py run-live   <out.jsonl> [minutes]
       python evaluation/realtime_benchmark.py run-replay <out.jsonl> <recorded run, path without .rpc.jsonl.gz>
       python evaluation/realtime_benchmark.py metrics    <run.jsonl>
       python evaluation/realtime_benchmark.py summary
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import csv
import json
import statistics as st
from pathlib import Path

from run_step import run

FLAGS = ["--early-digit", "--prose-label", "--spec", "--fast-argmax", "--lcp", "--quote", "--compile", "--skip-overlimit",
         "--metrics", "--policy", "fifo", "--warm", "--skip-covered", "--tier", "3", "--example-store", str(_paths.EXAMPLE_STORE),
         "--latency-fixes", "--max-prefixes", "8", "--split-examples"]
ENV = {"GUARD_RULES": str(_paths.GUARD_RULES_FINAL), "CLEAN_LOOP_RULES": str(_paths.RULE_TEXTS_FINAL),
       "CLEAN_LOOP_EXAMPLES": str(_paths.RULE_EXAMPLES_EMPTY)}


def run_live(out, minutes="240"):
    run("agent/realtime.py", "--range", "live", "--tips", "0", "--live", "--minutes", minutes, "--rpc-chunk-blocks", "100",
        *FLAGS, "--out", out, env=ENV)


def run_replay(out, stem):
    tips = [json.loads(l)["tip"] for l in open(stem + "_livelog.jsonl", encoding="utf-8") if '"tip"' in l and '"error"' not in l]
    run("agent/realtime.py", "--range", "live", "--tips", ",".join(map(str, tips)), "--replay-live", stem, *FLAGS, "--out", out, env=ENV)


def metrics(run_file):
    stem = str(Path(run_file).with_suffix(""))
    run("evaluation/realtime_stage_metrics.py", run_file, stem)
    run("evaluation/realtime_breakdown.py", run_file, stem)


def summary():
    out = {}
    for name in ("replay", "live"):
        rows = list(csv.DictReader(open(_paths.STORED_REALTIME / f"{name}_per_block.csv", encoding="utf-8")))
        col = lambda k: [float(r[k]) for r in rows if r[k] not in ("", None)]
        d = col("e2e_decided_from_arrival_s")
        b = json.load(open(_paths.STORED_REALTIME / f"{name}_breakdown.json"))
        out[name] = {"blocks": len(rows), "first_block": int(rows[0]["block"]), "decision_mean_s": st.mean(d), "decision_median_s": st.median(d),
                     "decision_p95_s": sorted(d)[int(0.95 * (len(d) - 1))], "decision_worst_s": max(d),
                     "decided_within_12s": sum(x <= 12 for x in d) / len(d), "model_s_per_block": st.mean(col("model_s")),
                     "windows_checked_per_block": st.mean(col("windows_checked")), "gpu_mem_peak_mib": max(col("gpu_mem_max_mib")),
                     "gpu_power_w": st.mean(col("gpu_power_mean_w")), "gpu_energy_wh_per_block": st.mean(col("gpu_energy_wh")),
                     "cpu_pct": st.mean(col("sys_cpu_mean")), "ram_peak_gb": max(col("sys_ram_used_gb_max")),
                     "rpc_calls_per_block": st.mean(col("rpc_calls")) if col("rpc_calls") else 0.0,
                     "rpc_calls_median": st.median(col("rpc_calls")) if col("rpc_calls") else 0,
                     "blocks_finished_per_min": b["throughput"]["blocks_finished_per_min"],
                     "decision_mean_by_third_s": [x["decision_mean_s"] for x in b["backlog"].values() if isinstance(x, dict)],
                     "backlog_blocks_max": max(x["backlog_blocks_max"] for x in b["backlog"].values() if isinstance(x, dict))}
    json.dump(out, open(_paths.RESULTS / "realtime_summary.json", "w"), indent=1)
    for k in out["live"]:
        print(f"{k:28s} replay {out['replay'][k]}   live {out['live'][k]}")


if __name__ == "__main__":
    cmds = {"run-live": run_live, "run-replay": run_replay, "metrics": metrics, "summary": summary}
    if len(_sys.argv) < 2 or _sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    cmds[_sys.argv[1]](*_sys.argv[2:])
