"""Detection path of the agent (Section 4.4.1) for one window at a time.

    window -> RAG (tier 2 + learned rule texts) -> fine-tuned model, greedy decoding
           -> benign: done | attack label: log tool (L6/L7) -> guard rules (first veto ends processing)
           -> published alarm -> role resolver names the role transactions (report, outside the time-critical path)

This is the reference (one window per call) form of the pipeline that the feedback-loop cycles ran
(agent/feedback/replay_cycle_run.py + agent/feedback_layer.py). The real-time pipeline (agent/realtime.py) makes
the same decisions per window with the speed-up measures of Section 4.4.3.

Two configurations:
  --agent live    22 guard rules (agent/rules/guard_rules.json) + rule texts of the live cycles   (deployed)
  --agent replay   8 guard rules (agent/rules/guard_rules_replay.json) + rule texts of the replay cycles

usage: python agent/agent.py --windows my_windows.jsonl [--agent live] [--out work/results/agent_decisions.jsonl]
A window is {"window_id": ..., "transactions": [ {hash, from, to, gasPrice, blockNumber, transactionIndex, value,
status, gas, gasUsed, input, token_transfers, ...}, ... ]}; role fields, if present, are removed before use.
L6/L7 alarms fetch receipts through ETH_RPC_URL (cached in work/receipts/receipts_cache.jsonl).
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import json
import os
from pathlib import Path

CONFIGS = {
    "live": (_paths.GUARD_RULES_FINAL, _paths.RULE_TEXTS_FINAL),
    "replay": (_paths.GUARD_RULES_REPLAY, _paths.RULE_TEXTS_REPLAY),
}


def configure(agent: str = "live") -> None:
    """Select the rule set and rule texts. Must run before the agent modules are imported."""
    rules, texts = CONFIGS[agent]
    os.environ["GUARD_RULES"] = str(rules)
    os.environ["CLEAN_LOOP_RULES"] = str(texts)
    os.environ["CLEAN_LOOP_EXAMPLES"] = str(_paths.RULE_EXAMPLES_EMPTY)


class Agent:
    def __init__(self, adapter_dir: str = None):
        import lesson_store as ls
        import feedback_layer
        from model_verdict import real_verdict_fn
        from role_resolver import RoleResolver
        self._ls, self._fl = ls, feedback_layer
        # same model load + LoRA merge + prompt settings as the feedback-loop runs and ref_live.REF_KW
        self._fn = real_verdict_fn(str(adapter_dir or _paths.ADAPTER), 2, 512, lora_merge=True,
                                   lessons_placement="before_response", lessons_style="worked_example")
        self._rr = RoleResolver.load(_paths.ROLE_RESOLVER_PKL, _paths.ROLE_RESOLVER_PARAMS)

    def detect(self, window: dict) -> dict:
        w = {**window, "transactions": [{k: v for k, v in t.items() if k != "role"}
                                        for t in (window.get("transactions") or []) if isinstance(t, dict)]}
        [p] = self._fn([w], apply_lessons=False, lesson_store_obj={})
        parse_fail = not isinstance(p, dict) or not p
        model_label = "parse_fail" if parse_fail else str(self._ls._normalize_label(p))
        report = {"predicted_label": None if model_label == "parse_fail" else model_label}
        if model_label not in ("parse_fail", "None", "benign"):
            report = self._fl.apply_feedback_layer(report, w)
        fl = report.get("feedback_layer") or {}
        out = {"window_id": w.get("window_id"), "model_label": model_label,
               "label": fl.get("final_label", "benign" if model_label in ("benign", "parse_fail", "None") else model_label),
               "published": bool(report.get("publish_as_attack")), "log_tool": fl.get("log_tool"), "vetoed_by": fl.get("rule")}
        if out["published"]:
            out["roles"] = self._rr.resolve(w, out["label"])   # named evidence; never changes the label
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", required=True, help=".json (list) or .jsonl file of windows")
    ap.add_argument("--agent", choices=sorted(CONFIGS), default="live")
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--out", default=str(_paths.RESULTS / "agent_decisions.jsonl"))
    a = ap.parse_args()
    configure(a.agent)
    p = Path(a.windows)
    wins = json.load(open(p, encoding="utf-8")) if p.suffix == ".json" else [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    agent = Agent(a.adapter_dir)
    with open(a.out, "w", encoding="utf-8") as f:
        for w in wins:
            d = agent.detect(w)
            f.write(json.dumps(d, default=str) + "\n")
            print(d["window_id"], d["model_label"], "->", d["label"], "published" if d["published"] else "")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
