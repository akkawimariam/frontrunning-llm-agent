"""Fine-tune Llama-3.2-3B-Instruct with QLoRA (Section 4.3), final configuration only.

Reads configs/training.yaml and runs training/qlora_trainer.py with exactly those arguments, under the same
watchdog that produced the released adapter: if the run stalls (no new step for 45 min, or two consecutive
20-step intervals slower than 20 min) the trainer is killed and resumed from its latest checkpoint.

* input: data/training_windows/{train,val}_raft.json (each row carries its knowledge tier, raft_tier)
* prompt: role tags removed, EIP-1559 fee fields removed, calldata -> length + 4-byte selector, at most 10
  token transfers per non-role transaction (rag/prompt_format.py, training/window_filtering.py)
* loss: training/loss.py (0.35 x label + 0.65 x role, explanation masked out)
* output: <output_dir>/checkpoint-*, and <output_dir>_final_adapter = the checkpoint with the lowest
  validation loss (checkpoint-1200 in the reported run; identical to models/adapter on Zenodo)

usage: python training/train_qlora.py [--config configs/training.yaml] [--no-watchdog] [--dry-run]
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

SLOW_SEC_PER_20_STEPS = 20 * 60          # healthy is ~9-10 min per 20 steps on one RTX A4500
NO_PROGRESS_SEC = 45 * 60
MAX_RESTARTS = 15
STEP_RE = re.compile(r"component losses @ step (\d+)")
FINAL_EVAL_MARKER = "Running FINAL evaluation on the FULL val set"
FINAL_EVAL_GRACE_SEC = 90 * 60           # the final full-validation evaluation prints no step lines (~61 min)
PATH_KEYS = {"train_file", "val_file", "raft_routed_store", "output_dir"}


def _resolve(key, value):
    if key not in PATH_KEYS:
        return value
    v = str(value).replace("\\", "/")
    if v.startswith("data/training_windows/"):
        return str(_paths.DATA / v.split("/", 2)[2])
    if v.startswith("work/"):
        return str(_paths.WORK / v.split("/", 1)[1])
    return str((_paths.REPO / v).resolve())


def train_cmd(cfg, resume):
    cmd = [sys.executable, "-u", str(_paths.REPO / "training" / "qlora_trainer.py")]
    for k, v in cfg.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                cmd.append(flag)
        else:
            cmd += [flag, str(_resolve(k, v))]
    if resume:
        cmd += ["--resume-from-checkpoint", "auto"]
    return cmd


def _tail(log, n):
    if not log.exists():
        return ""
    with open(log, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - n))
        return f.read().decode("utf-8", "ignore")


def last_step(log):
    m = STEP_RE.findall(_tail(log, 300_000))
    return int(m[-1]) if m else None


def run(cfg, watchdog=True):
    out = Path(_resolve("output_dir", cfg["output_dir"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.parent / "train.log"
    restarts = 0
    while restarts <= MAX_RESTARTS:
        resume = any(out.glob("checkpoint-*"))
        print(f"[train] launch #{restarts} resume={resume} -> {log}", flush=True)
        with open(log, "a", encoding="utf-8") as lf:
            p = subprocess.Popen(train_cmd(cfg, resume), stdout=lf, stderr=subprocess.STDOUT, cwd=str(_paths.REPO))
        if not watchdog:
            return p.wait() == 0
        last_seen, last_change, slow_hits, t_int = last_step(log), time.time(), 0, time.time()
        while p.poll() is None:
            time.sleep(60)
            s = last_step(log)
            if s is not None and s != last_seen:
                if last_seen is not None and s > last_seen:
                    per20 = (time.time() - t_int) * 20 / (s - last_seen)
                    slow_hits = slow_hits + 1 if per20 > SLOW_SEC_PER_20_STEPS else 0
                last_seen, last_change, t_int = s, time.time(), time.time()
            if slow_hits >= 2:
                print("[train] sustained slowdown -> kill + resume", flush=True)
                break
            idle = time.time() - last_change
            if idle > NO_PROGRESS_SEC and not (FINAL_EVAL_MARKER in _tail(log, 2_000_000) and idle <= FINAL_EVAL_GRACE_SEC):
                print(f"[train] no progress for {idle / 60:.0f} min -> kill + resume", flush=True)
                break
        if p.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)] if sys.platform == "win32" else ["kill", "-9", str(p.pid)],
                           capture_output=True)
            p.wait()
            restarts += 1
            time.sleep(20)
            continue
        print(f"[train] trainer exited rc={p.returncode}", flush=True)
        return p.returncode == 0
    print("[train] too many restarts, giving up", flush=True)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(_paths.REPO / "configs" / "training.yaml"))
    ap.add_argument("--no-watchdog", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the trainer command and exit")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if a.dry_run:
        print(" ".join(train_cmd(cfg, resume=False)))
        return
    ok = run(cfg, watchdog=not a.no_watchdog)
    print("[train] done" if ok else "[train] FAILED")


if __name__ == "__main__":
    main()
