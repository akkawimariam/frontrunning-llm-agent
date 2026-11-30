"""Live-run detection time: throttling vs accumulation (24 Oct 2026), stored data only.

Inputs (10- Building AI Agent/live_ref/results/): live_final.jsonl (one record per block; `metrics` holds the GPU sampler's
per-block gpu_clock_mean_mhz, gpu_temp_max_c, gpu_power_mean_w, gpu_util_mean, sys_ram_used_gb_max, and token counts)
and live_final_per_block.csv (detection_excl_build_s, start_wait_s, windows_checked), both from the 10 Oct live run.
Segments: first sixth (blocks 1-196), the peak 50-block rolling window (blocks 1,129-1,178 of the run), last sixth.
Per window: tokens = metrics.computed_tokens / windows checked; GPU time = gpu_busy_s / windows checked.
Regressions (OLS, per block, n = 1,179 and without the first 3 warm-up blocks):
  M1 detection_s ~ computed_tokens + windows_checked
  M2 M1 + block_index (position in the run, in units of 100 blocks)
  M3 M2 + gpu_clock_mean_mhz
  M4 GPU seconds per 1,000 computed tokens ~ block_index
usage: live_detection_drift.py -> ../outputs/live_detection_drift.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; OUT = _paths.RESULTS
R = _paths.REALTIME


def ols(y, cols, names):
    X = np.column_stack([np.ones(len(y))] + cols); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b; n, k = X.shape; s2 = res @ res / (n - k); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = 1 - res @ res / ((y - y.mean()) @ (y - y.mean()))
    return {"n": n, "r2": float(r2), "coef": {nm: {"b": float(bb), "se": float(ss), "t": float(bb / ss)}
                                              for nm, bb, ss in zip(["const"] + names, b, se)}}


def main():
    recs = [json.loads(l) for l in open(R / "live_final.jsonl", encoding="utf-8")]
    rows = {int(r["block"]): r for r in csv.DictReader(open(R / "live_final_per_block.csv", encoding="utf-8"))}
    recs.sort(key=lambda r: r["tip"]); n = len(recs)
    f = lambda k: np.array([float(r["metrics"].get(k) or np.nan) for r in recs])
    c = lambda k: np.array([float(rows[r["tip"]][k] or np.nan) for r in recs])
    det, wait, win = c("detection_excl_build_s"), c("start_wait_s"), c("windows_checked")
    tok, busy = f("computed_tokens"), np.array([float(r["gpu_busy_s"]) for r in recs])
    clock, temp, power, util, ram = f("gpu_clock_mean_mhz"), f("gpu_temp_max_c"), f("gpu_power_mean_w"), f("gpu_util_mean"), f("sys_ram_used_gb_max")
    idx = np.arange(n)
    seg = {"first_sixth_blocks_1_196": slice(0, n // 6), "peak_rolling_blocks_1129_1178": slice(1128, 1178),
           "last_sixth": slice(5 * n // 6, n)}
    def summ(s):
        w = win[s].sum()
        return {"blocks": int(len(det[s])), "detection_mean_s": float(det[s].mean()), "windows_checked_per_block": float(win[s].mean()),
                "computed_tokens_per_block": float(tok[s].mean()), "tokens_per_window": float(tok[s].sum() / w),
                "gpu_s_per_window": float(busy[s].sum() / w), "gpu_s_per_1000_tokens": float(1000 * busy[s].sum() / tok[s].sum()),
                "gpu_clock_mean_mhz": float(np.nanmean(clock[s])), "gpu_clock_min_mhz": float(np.nanmin(clock[s])),
                "gpu_temp_max_c_mean": float(np.nanmean(temp[s])), "gpu_temp_max_c_max": float(np.nanmax(temp[s])),
                "gpu_power_mean_w": float(np.nanmean(power[s])), "gpu_util_mean": float(np.nanmean(util[s])),
                "start_wait_mean_s": float(wait[s].mean()), "start_wait_max_s": float(wait[s].max()),
                "ram_used_gb_max_mean": float(np.nanmean(ram[s]))}
    out = {"blocks": n, "logged_per_block": ["gpu_clock_mean_mhz", "gpu_temp_max_c", "gpu_power_mean_w", "gpu_util_mean",
                                             "sys_ram_used_gb_max", "computed_tokens", "gpu_busy_s"],
           "segments": {k: summ(s) for k, s in seg.items()},
           "sixths": [summ(slice(i * n // 6, (i + 1) * n // 6)) for i in range(6)],
           "correlations": {"clock_vs_block_index": float(np.corrcoef(idx, clock)[0, 1]),
                            "temp_vs_block_index": float(np.corrcoef(idx, temp)[0, 1]),
                            "gpu_s_per_token_vs_block_index": float(np.corrcoef(idx, busy / tok)[0, 1]),
                            "detection_vs_tokens": float(np.corrcoef(tok, det)[0, 1])},
           "regressions": {}}
    for tag, m in (("all_blocks", np.ones(n, bool)), ("without_first_3", idx >= 3)):
        y, t, w, bi, ck = det[m], tok[m] / 1000, win[m], idx[m] / 100, clock[m]
        out["regressions"][tag] = {
            "M1_tokens_windows": ols(y, [t, w], ["computed_tokens_k", "windows_checked"]),
            "M2_plus_block_index": ols(y, [t, w, bi], ["computed_tokens_k", "windows_checked", "block_index_per_100"]),
            "M3_plus_clock": ols(y, [t, w, bi, ck], ["computed_tokens_k", "windows_checked", "block_index_per_100", "gpu_clock_mhz"]),
            "M4_gpu_s_per_1000_tokens_on_index": ols(1000 * busy[m] / tok[m], [bi], ["block_index_per_100"])}
    json.dump(out, open(OUT / "live_detection_drift.json", "w"), indent=1)
    print(json.dumps(out["segments"], indent=1)); print(json.dumps(out["correlations"], indent=1))
    for tag, rr in out["regressions"].items():
        for k, v in rr.items():
            print(tag, k, "R2 %.3f" % v["r2"], {nm: "%.4f (t %.1f)" % (x["b"], x["t"]) for nm, x in v["coef"].items()})


if __name__ == "__main__":
    main()
