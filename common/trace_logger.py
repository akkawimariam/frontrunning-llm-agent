"""
trace_logger.py -- reusable background diagnostic logging, built specifically
so a future "why did this run suddenly get slower" question (like the
10.87s -> 13.7s -> 15.0s mystery earlier this session, which took a dedicated
multi-step investigation to trace to GPU thermal/power throttling) can be
answered in seconds by reading a log instead of re-deriving it from scratch.

Two pieces:
  - system_snapshot(): one-shot capture of machine state at run start
    (uptime, free RAM, GPU power-limit config, live python/GPU processes) --
    appended to a persistent JSONL history file so state can be compared
    ACROSS runs and sessions, not just within one.
  - TraceSampler: a background thread, like the session's GpuSampler, but it
    writes every raw sample (timestamped, tagged with a user-supplied phase
    label) to a persistent JSONL file AS IT GOES, instead of only returning
    an end-of-run summary -- so the full timeline survives even if the
    process crashes or is killed mid-run, and can be plotted/diffed later.

Usage:
    from trace_logger import system_snapshot, TraceSampler
    system_snapshot(tag="dual_compression_validate_large")
    ts = TraceSampler(run_tag="dual_compression_validate_large")
    ts.start(phase="condition_A_baseline")
    ...
    ts.set_phase("condition_C_input_compressed")
    ...
    summary = ts.stop()   # also returns aggregate stats, same shape as GpuSampler
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, platform, subprocess, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG_DIR = __import__('paths').LOGS / "trace_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
SNAPSHOT_LOG = LOG_DIR / "system_snapshots.jsonl"


def _nvidia_smi_static():
    """One-shot, non-continuous GPU facts: power-limit config, driver/name."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,power.limit,power.default_limit,"
                           "power.min_limit,power.max_limit,memory.total",
             "--format=csv,noheader,nounits", "-i", "0"],
            text=True, timeout=5,
        ).strip()
        keys = ["name", "driver_version", "power_limit_w", "power_default_limit_w",
                "power_min_limit_w", "power_max_limit_w", "memory_total_mib"]
        vals = [v.strip() for v in out.split(",")]
        return dict(zip(keys, vals))
    except Exception as e:
        return {"error": str(e)}


def _process_list_snapshot():
    """Cheap check: any OTHER python/nvidia process alive right now (contention risk)."""
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "Get-Process | Where-Object {$_.ProcessName -match 'python|nvidia'} | "
             "Select-Object -ExpandProperty ProcessName"],
            text=True, timeout=10,
        )
        return [l.strip() for l in out.splitlines() if l.strip()]
    except Exception as e:
        return [f"error: {e}"]


def _uptime_and_mem():
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "$os = Get-CimInstance Win32_OperatingSystem; "
             "Write-Output ($os.LastBootUpTime.ToString('o')); "
             "Write-Output ($os.FreePhysicalMemory); "
             "Write-Output ($os.TotalVisibleMemorySize)"],
            text=True, timeout=10,
        ).splitlines()
        return {"last_boot": out[0].strip(), "free_ram_kib": int(out[1].strip()),
                "total_ram_kib": int(out[2].strip())}
    except Exception as e:
        return {"error": str(e)}


def system_snapshot(tag=""):
    """Append one system-state record to the persistent history log. Cheap
    (~1-2s), safe to call at the start of every benchmark/validation run."""
    rec = {
        "ts": time.time(), "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tag": tag, "platform": platform.platform(),
        "gpu_static": _nvidia_smi_static(),
        "other_python_or_nvidia_processes": _process_list_snapshot(),
        "system": _uptime_and_mem(),
    }
    with open(SNAPSHOT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[trace_logger] system snapshot logged -> {SNAPSHOT_LOG}  "
          f"(gpu_power_limit={rec['gpu_static'].get('power_limit_w')}W, "
          f"other_py_procs={len(rec['other_python_or_nvidia_processes'])})")
    return rec


class TraceSampler:
    """Continuous background GPU sampler that WRITES EVERY SAMPLE to a
    persistent per-run JSONL file (not just an in-memory summary), tagged
    with whatever phase label is currently set. Safe to change phase
    mid-run via set_phase() -- e.g. one call per benchmark condition -- so a
    slowdown can be traced to a specific phase after the fact just by
    reading the log, no re-run needed."""

    def __init__(self, run_tag, dt=0.5):
        self.run_tag = run_tag
        self.dt = dt
        self._run = False
        self._phase = "unset"
        self.samples = []
        self.log_path = LOG_DIR / f"trace_{run_tag}_{int(time.time())}.jsonl"

    def set_phase(self, phase):
        self._phase = phase

    def _loop(self):
        cmd = ["nvidia-smi",
               "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm,clocks_event_reasons.active",
               "--format=csv,noheader,nounits", "-i", "0"]
        with open(self.log_path, "a", encoding="utf-8") as f:
            while self._run:
                try:
                    raw = subprocess.check_output(cmd, text=True, timeout=5).strip()
                    u, m, p, t, sm, reasons = [x.strip() for x in raw.split(",", 5)]
                    rec = {"ts": time.time(), "phase": self._phase, "util_pct": float(u),
                           "mem_mib": float(m), "power_w": float(p), "temp_c": float(t),
                           "clock_sm_mhz": float(sm), "throttle_reasons": reasons}
                    self.samples.append(rec)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                except Exception as e:
                    f.write(json.dumps({"ts": time.time(), "phase": self._phase, "error": str(e)}) + "\n")
                time.sleep(self.dt)

    def start(self, phase="start"):
        self._phase = phase
        self._run = True
        self._t0 = time.perf_counter()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()
        print(f"[trace_logger] TraceSampler started, phase={phase}, writing -> {self.log_path}")

    def stop(self):
        self._run = False
        self._thr.join(timeout=6)
        wall = time.perf_counter() - self._t0
        if not self.samples:
            return {"n": 0, "wall_s": round(wall, 3), "log_path": str(self.log_path)}
        import statistics as st
        u = [s["util_pct"] for s in self.samples]; m = [s["mem_mib"] for s in self.samples]
        p = [s["power_w"] for s in self.samples]; t = [s["temp_c"] for s in self.samples]
        sm = [s["clock_sm_mhz"] for s in self.samples]
        throttled = sum(1 for s in self.samples if s["throttle_reasons"] not in ("0x0000000000000000", "0x0000000000000001"))
        summary = {
            "n": len(u), "wall_s": round(wall, 3), "log_path": str(self.log_path),
            "util_mean_pct": round(st.mean(u), 1), "mem_max_mib": round(max(m)),
            "power_mean_w": round(st.mean(p), 1), "power_max_w": round(max(p), 1),
            "temp_start_c": t[0] if t else None, "temp_end_c": t[-1] if t else None, "temp_max_c": max(t) if t else None,
            "clock_sm_start_mhz": sm[0] if sm else None, "clock_sm_end_mhz": sm[-1] if sm else None,
            "clock_sm_mean_mhz": round(st.mean(sm), 0) if sm else None,
            "n_samples_with_nonidle_throttle_reason": throttled,
        }
        print(f"[trace_logger] TraceSampler stopped: {summary['n']} samples over {summary['wall_s']}s, "
              f"temp {summary['temp_start_c']}->{summary['temp_end_c']}C, "
              f"clock {summary['clock_sm_start_mhz']}->{summary['clock_sm_end_mhz']}MHz, "
              f"log kept at {self.log_path}")
        return summary


if __name__ == "__main__":
    # smoke test
    system_snapshot(tag="smoke_test")
    ts = TraceSampler(run_tag="smoke_test")
    ts.start(phase="idle_check")
    time.sleep(3)
    print(ts.stop())
