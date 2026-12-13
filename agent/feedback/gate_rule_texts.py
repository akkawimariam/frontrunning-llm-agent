"""Keep or drop the learned rule texts on a fixed validation subset (Section 4.4.2; GPU for the gate runs).

subset    225 validation windows, 25 per class, drawn at random within each class with a fixed seed; ids in
          windows/splits/val_subset_225_ids.txt, file data/training_windows/val_raft_strat225_std.json
gate      the candidate texts of the three cycles that wrote texts (C1, C2, LV1; results/feedback_records/
          candidate_rule_texts.json) are added in order at tier 3. A batch is kept only if accuracy on the subset does not fall
          below the highest accuracy reached so far, starting at that of the model alone; a dropped batch is not carried on.
Stored decisions: results/gate/gate_decisions.json (model alone 213/225; C1 and C2 kept, LV1 dropped) with the generations of each
step; retained texts: rag/knowledge_base/learned_rule_texts.json.

usage: python agent/feedback/gate_rule_texts.py subset | gate   (gate output in work/results/gate)"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, shutil
from run_step import run

IDS = _paths.SPLITS_DIR / "val_subset_225_ids.txt"
BATCHES = [("C1", ["C1-L1", "C1-L7", "C1-L5"]), ("C2", ["C2-L2", "C2-L4", "C2-L7"]), ("LV1", ["LV1-L1", "LV1-L0"])]


def subset():
    ids = IDS.read_text(encoding="utf-8").split()
    W = {w["window_id"]: w for w in json.load(open(_paths.VAL_FILE, encoding="utf-8"))}
    json.dump([W[i] for i in ids], open(_paths.VAL_SUBSET_225, "w", encoding="utf-8"))
    print(f"{len(ids)} windows -> {_paths.VAL_SUBSET_225}")


def accuracy(texts, out_json):
    """tier-3 accuracy of the model on the validation subset with the given rule texts"""
    if not _paths.VAL_SUBSET_225.exists():
        subset()
    f = out_json.with_name(out_json.stem + "_texts.json"); f.write_text(json.dumps(texts, indent=1), encoding="utf-8")
    run("evaluation/evaluate_model.py", "--adapter-dir", str(_paths.ADAPTER), "--test-file", str(_paths.VAL_SUBSET_225),
        "--conditions", "tier3", "--token-budget", "16000", "--max-batch", "8", "--out", str(out_json),
        env={"CLEAN_LOOP_RULES": str(f), "CLEAN_LOOP_EXAMPLES": str(_paths.RULE_EXAMPLES_EMPTY)})
    return json.load(open(out_json, encoding="utf-8"))["tier3"]["accuracy"]


def gate():
    out = _paths.RESULTS / "gate"; out.mkdir(parents=True, exist_ok=True)
    src = {r["id"]: r for r in json.load(open(_paths.STORED_RECORDS / "candidate_rule_texts.json", encoding="utf-8"))}
    best, kept = accuracy([], out / "gate_0_baseline.json"), []
    steps = [{"step": "model alone", "accuracy": best}]
    for i, (name, ids) in enumerate(BATCHES, 1):
        cand = kept + [src[k] for k in ids]; acc = accuracy(cand, out / f"gate_{i}_{name}.json"); keep = acc >= best - 1e-12
        steps.append({"step": name, "accuracy": acc, "best_before": best, "decision": "keep" if keep else "reject"}); print(steps[-1], flush=True)
        if keep:
            kept, best = cand, acc
    json.dump({"steps": steps, "final_texts": [t["id"] for t in kept]}, open(out / "gate_decisions.json", "w"), indent=1)


if __name__ == "__main__":
    cmds = {"subset": subset, "gate": gate}
    if len(_sys.argv) != 2 or _sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    cmds[_sys.argv[1]]()
