"""
online_ab_replay.py -- the live-demo harness for methodology item 2
(feedback loop). See memory feedback-loop-design.md for the full design.

DEFAULT MODE (2026-09-28, user decision: "one continuous run makes more
sense -- does it get less over time"): replays the recorded window stream
ONCE, in chronological tip order (reuses the block recordings already
built for the latency-sim work,
10- Building AI Agent/latency_sim/recordings/*.windows.jsonl), with
apply_lessons=True throughout -- lesson_store.json accumulates live as
mistakes are caught, and lessons from window N are visible to window N+1
onward. Pass --with-baseline to also run a separate apply_lessons=False
pass over the SAME data for comparison (useful later, not the default).

After every window's verdict, lesson_store.process_verdict() runs the
right rule (all 8 labels now covered) and, if it fires:
  - the verdict is corrected to benign in this harness's own bookkeeping
    (mirrors the live publish bar's action; does NOT touch the real
    pipeline -- L0/L5/L6 are still not wired into
    verdict_rules.apply_attack_evidence_publish_bar itself). NO extra
    model call happens for a caught mistake -- the already-generated JSON
    is simply overwritten to benign and the window is done, exactly a
    discarded false alarm, never a regenerate/retry.
  - a lesson is recorded, available to all later windows

Tracked per bucket (default 200 windows):
  violation_rate        = rule violations / windows where the rule ran
                           (i.e. the model predicted a non-benign label)
  repeat_violation_rate  = of violations on a (family,label) that ALREADY
                           had a trusted lesson (n_confirmed>=2) BEFORE
                           this window, how many still violated -- this is
                           the number that should approach 0 if lessons
                           are actually working, isolated from "the model
                           just made fewer non-benign predictions this
                           bucket" or "chain activity was quieter".

IMPORTANT COST NOTE: this needs FULL generation (classify_windows_batch),
not the fast verdict-only path (classify_verdicts_batch) -- the rules
check ROLE correctness (attacker_tx/victim_tx/oracle_tx hashes), which
verdict-only mode never generates. This is a different, slower workload
than the separate per-block LATENCY measurement thread; do not conflate
the two. Two full passes (on+off) over N windows costs roughly 2x a
normal full-generation replay.

Usage once the GPU is free (see main() for the exact call to swap in):
  python feedback_loop_ab/online_ab_replay.py --recordings recent_a,range_b \
      --adapter-dir "../9- llm model training/full_scale_output_v23_final_adapter" \
      --routed-context-tier 1 --bucket-size 200 --tag v23_demo

Dry-run now (no GPU, stub verdict function) to validate the harness logic:
  python feedback_loop_ab/online_ab_replay.py --recordings recent_a --stub --tag dryrun
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

HERE = Path(__file__).resolve().parent
import paths as _paths_cfg

import lesson_store as ls  # noqa: E402


def load_recording_windows(name: str) -> List[dict]:
    """Chronological (tip, window) pairs from a latency_sim recording's
    comms-free window dump (built by latency_sim/build_bench.py)."""
    path = _paths_cfg.RECORDINGS / f"{name}.windows.jsonl"
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rows.append((d["tip"], d["window"]))
    rows.sort(key=lambda r: r[0])
    return rows


def stub_verdict_fn(windows: List[dict], *, apply_lessons: bool, lesson_store_obj: Dict[str, dict]) -> List[dict]:
    """GPU-free stand-in for dry-testing the harness's bucketing/lesson
    bookkeeping. NOT a real model -- uses content_router's structural
    routing as a plausible-looking (but not accuracy-representative) fake
    verdict, so the plumbing can be exercised end to end before the real
    GPU function is swapped in (see real_verdict_fn below)."""
    pass
    import router as content_router

    out = []
    for w in windows:
        cands = content_router.route(w.get("transactions") or [])
        label = cands[0] if cands else "benign"
        txs = w.get("transactions") or []
        parsed = {"label": label}
        if label != "benign" and len(txs) >= 2:
            parsed["attacker_tx"] = txs[0].get("hash")
            parsed["victim_tx"] = txs[1].get("hash")
            parsed["oracle_tx"] = txs[0].get("hash") if label == "6" else None
        out.append(parsed)
    return out


def real_verdict_fn(adapter_dir: str, routed_context_tier: Optional[int], max_new_tokens: int = 512,
                     lora_merge: bool = True, lessons_placement: str = "before_window",
                     lessons_style: str = "descriptive"):
    """Returns a verdict_fn closure bound to the real v23 model. Only
    import torch/classify_tool here -- keeps --stub runs GPU-free. Call
    classify_tool.load_classifier(adapter_dir) once before the replay
    loop starts (not per-call) to avoid reloading the model every batch.

    lora_merge: reuses the latency-sim thread's validated-safe LoRA merge
    (latency_sim/lora_merge_bench.py -- 1/200 label flip on real ground
    truth, ~27% real speedup, adopted as their production-safe config;
    see memory latency-sim-per-block-methodology.md). Pure in-place model
    surgery after the normal load -- never touches classify_tool.py or any
    production file, same as that thread kept it. Default True since it's
    already validated; pass False to compare against the unmerged model.
    """
    import classify_tool as ct

    ct.load_classifier(adapter_dir)
    if lora_merge:
        pass
        from lora_merge import merge_lora_into_base

        n = merge_lora_into_base(ct._MODEL_CACHE["model"])
        print(f"[replay] LoRA merged into base weights ({n} modules)")

    def _fn(windows: List[dict], *, apply_lessons: bool, lesson_store_obj: Dict[str, dict]) -> List[dict]:
        results = ct.classify_windows_batch(
            windows, live_mode=True, max_new_tokens=max_new_tokens,
            routed_context_tier=routed_context_tier,
            apply_lessons=apply_lessons, lesson_store_obj=lesson_store_obj,
            lessons_placement=lessons_placement, lessons_style=lessons_style,
        )
        return [r["parsed"] for r in results]

    return _fn


def run_arm(
    tip_windows: List[tuple], verdict_fn: Callable, *, apply_lessons: bool, bucket_size: int,
    progress_every: int = 25, violations_log_path: Optional[str] = None, violations_log_tag: Optional[str] = None,
    predictions_log_path: Optional[str] = None,
) -> dict:
    import time

    store: Dict[str, dict] = {}
    buckets = []
    cur = {"n_windows": 0, "n_eligible": 0, "n_violations": 0, "n_repeatable": 0, "n_repeat_violations": 0}
    t_start = time.monotonic()
    t_bucket_start = t_start
    n_total = 0

    def flush():
        nonlocal t_bucket_start
        if cur["n_windows"] == 0:
            return
        now = time.monotonic()
        b = {
            **cur,
            "violation_rate": round(cur["n_violations"] / max(1, cur["n_eligible"]), 4),
            "repeat_violation_rate": round(cur["n_repeat_violations"] / max(1, cur["n_repeatable"]), 4)
            if cur["n_repeatable"] else None,
            "bucket_wall_s": round(now - t_bucket_start, 1),
            "cumulative_wall_s": round(now - t_start, 1),
        }
        buckets.append(b)
        t_bucket_start = now
        # 2026-09-29 fix: print AS EACH BUCKET COMPLETES, not just at the end
        # (main() used to only print after run_arm() returned ALL buckets --
        # meant zero interim visibility even with a small bucket_size).
        print(f"  [live] n={b['n_windows']} eligible={b['n_eligible']} "
              f"violation_rate={b['violation_rate']} repeat_violation_rate={b['repeat_violation_rate']} "
              f"bucket_wall_s={b['bucket_wall_s']} cumulative_wall_s={b['cumulative_wall_s']}")

    for tip, window in tip_windows:
        [parsed] = verdict_fn([window], apply_lessons=apply_lessons, lesson_store_obj=store)
        label = ls._normalize_label(parsed)
        family = ls.window_family(window)
        had_trusted_lesson_before = bool(
            family and any(
                v["n_confirmed"] >= ls.MIN_CONFIRM_TO_SHOW and v["wrong_label"] == label
                for k, v in store.items() if k.startswith(f"{family}|")
            )
        )
        cur["n_windows"] += 1
        n_total += 1
        if progress_every and n_total % progress_every == 0:
            elapsed = time.monotonic() - t_start
            print(f"  [progress] {n_total}/{len(tip_windows)} windows, "
                  f"{elapsed:.0f}s elapsed, {elapsed / n_total:.2f} s/window avg")
        if label and label != "benign":
            cur["n_eligible"] += 1
            _, fired, _ = ls.process_verdict(
                window, parsed, store=store, record=apply_lessons, apply_correction=True, block=tip,
                log_path=violations_log_path, tag=violations_log_tag,
            )
            if fired:
                cur["n_violations"] += 1
            if predictions_log_path:
                # 2026-09-30: every non-benign prediction (fired rule or not) with its full window,
                # so passers can be manually audited (violations log only keeps rule-caught ones)
                with open(predictions_log_path, "a", encoding="utf-8") as pf:
                    pf.write(json.dumps({"tip": tip, "label": label, "rule_fired": bool(fired),
                                         "parsed": parsed, "family": family, "window": window}, default=str) + "\n")
            if had_trusted_lesson_before:
                cur["n_repeatable"] += 1
                if fired:
                    cur["n_repeat_violations"] += 1
        if cur["n_windows"] >= bucket_size:
            flush()
            cur = {"n_windows": 0, "n_eligible": 0, "n_violations": 0, "n_repeatable": 0, "n_repeat_violations": 0}
    flush()
    return {"buckets": buckets, "final_store": store, "trend": _trend_summary(buckets)}


def _trend_summary(buckets: List[dict], edge_frac: float = 0.2) -> Optional[dict]:
    """Early-vs-late comparison so 'did it get better over the run' is a
    direct number, not something read off a chart by eye. Compares the
    first edge_frac of buckets against the last edge_frac (default 20%
    each side); needs at least 5 buckets to mean anything."""
    if len(buckets) < 5:
        return None
    n_edge = max(1, round(len(buckets) * edge_frac))
    early = buckets[:n_edge]
    late = buckets[-n_edge:]

    def _avg(bs, key):
        vals = [b[key] for b in bs if b.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    early_vr, late_vr = _avg(early, "violation_rate"), _avg(late, "violation_rate")
    early_rvr, late_rvr = _avg(early, "repeat_violation_rate"), _avg(late, "repeat_violation_rate")
    return {
        "n_buckets_each_side": n_edge,
        "violation_rate": {"early": early_vr, "late": late_vr,
                            "improved": (late_vr is not None and early_vr is not None and late_vr < early_vr)},
        "repeat_violation_rate": {"early": early_rvr, "late": late_rvr,
                                   "improved": (late_rvr is not None and early_rvr is not None and late_rvr < early_rvr)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", required=True, help="comma list of latency_sim recording names")
    ap.add_argument("--bucket-size", type=int, default=200)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--stub", action="store_true", help="dry-run with the GPU-free stub verdict function")
    ap.add_argument("--with-baseline", action="store_true",
                    help="also run a separate apply_lessons=False pass over the same data for comparison "
                         "(default: single continuous run with lessons on, per user decision 2026-09-28)")
    ap.add_argument("--adapter-dir", default=str(_paths_cfg.ADAPTER))
    ap.add_argument("--routed-context-tier", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--limit-windows", type=int, default=0, help="0=all; use a small number for a smoke test first")
    ap.add_argument("--no-lora-merge", action="store_true")
    ap.add_argument("--lessons-placement", default="before_window", choices=["before_window", "before_response"],
                    help="before_response places the lesson as the LAST thing before generation starts "
                         "(2026-09-29 variant, tried after before_window showed 94.7% repeat-violation rate)")
    ap.add_argument("--lessons-style", default="descriptive", choices=["descriptive", "imperative", "worked_example"],
                    help="imperative = blunt HARD RULE wording (2026-09-29 variant, tried after "
                         "descriptive wording showed 100% repeat-violation rate on both placements)")
    ap.add_argument("--predictions-log", default="",
                    help="append-mode JSONL of EVERY non-benign prediction with its full window (manual audit)")
    ap.add_argument("--violations-log", default=str(_paths_cfg.LOGS / "lesson_violations_log.jsonl"),
                    help="append-mode JSONL of every individual rule violation this run catches "
                         "(2026-09-29: the raw per-mistake training-data log, separate from the capped "
                         "lesson_store.json which only keeps one example per family+label). "
                         "Accumulates ACROSS runs at the same path; pass '' to disable.")
    a = ap.parse_args()

    # NOTE: ranges have wildly different absolute block numbers (recent_a is
    # near the live head; range_b/c/d are older eras) -- sorting the whole
    # lot by raw tip would just concatenate them in range order anyway (and
    # a global --limit-windows slice would then come ENTIRELY from the
    # oldest range). Instead: each recording stays internally chronological,
    # the per-recording limit is applied there (so a limited run still
    # covers every requested range), then ranges are concatenated in the
    # order given -- lessons learned in an earlier range are still visible
    # to windows in a later one (family shape, not block-number, is the key).
    names = a.recordings.split(",")
    per_recording_limit = (a.limit_windows // len(names)) if a.limit_windows else 0
    tip_windows = []
    for name in names:
        rows = load_recording_windows(name)
        if per_recording_limit:
            rows = rows[:per_recording_limit]
        tip_windows.extend(rows)
        print(f"[replay] {name}: {len(rows)} windows")
    print(f"[replay] {len(tip_windows)} windows total, chronological within each range")

    verdict_fn = stub_verdict_fn if a.stub else real_verdict_fn(
        a.adapter_dir, a.routed_context_tier, a.max_new_tokens, lora_merge=not a.no_lora_merge,
        lessons_placement=a.lessons_placement, lessons_style=a.lessons_style,
    )

    arms = [("on", True), ("off", False)] if a.with_baseline else [("on", True)]
    out = {"tag": a.tag, "stub": a.stub, "n_windows": len(tip_windows), "arms": {}}
    for arm, apply_lessons in arms:
        print(f"[replay] running arm={arm} (apply_lessons={apply_lessons}) ...")
        result = run_arm(
            tip_windows, verdict_fn, apply_lessons=apply_lessons, bucket_size=a.bucket_size,
            violations_log_path=(a.violations_log or None), violations_log_tag=f"{a.tag}_{arm}",
            predictions_log_path=(a.predictions_log or None),
        )
        out["arms"][arm] = result
        for b in result["buckets"]:
            print(f"  [{arm}] n={b['n_windows']} eligible={b['n_eligible']} "
                  f"violation_rate={b['violation_rate']} repeat_violation_rate={b['repeat_violation_rate']} "
                  f"bucket_wall_s={b.get('bucket_wall_s')} cumulative_wall_s={b.get('cumulative_wall_s')}")
        if result["trend"]:
            print(f"  [{arm}] TREND (early {result['trend']['n_buckets_each_side']} buckets vs late): "
                  f"violation_rate {result['trend']['violation_rate']['early']} -> "
                  f"{result['trend']['violation_rate']['late']} "
                  f"(improved={result['trend']['violation_rate']['improved']}); "
                  f"repeat_violation_rate {result['trend']['repeat_violation_rate']['early']} -> "
                  f"{result['trend']['repeat_violation_rate']['late']} "
                  f"(improved={result['trend']['repeat_violation_rate']['improved']})")

    out_dir = _paths_cfg.RESULTS
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"ab_replay_{a.tag}.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"[replay] -> {out_dir / ('ab_replay_' + a.tag + '.json')}")


if __name__ == "__main__":
    main()
