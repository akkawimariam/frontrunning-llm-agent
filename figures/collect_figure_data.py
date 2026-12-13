"""Collect the aggregated values plotted in the paper's result figures (Figs. 6-19) into figures/data/.

Each figure is drawn by make_figures.py from one small JSON file in figures/data. This script rebuilds those files
from the outputs of the pipeline (work/..., otherwise the stored results in results/) and heuristics/results. Inputs that
are missing are skipped and the existing file in figures/data is kept. figures/data/window_discovery.json is not
rebuilt here (it needs the build trace of every training window; see its "source" field).

usage: python figures/collect_figure_data.py
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import collections
import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
HR = _paths.REPO / "heuristics" / "results"
LABELS = ["0", "1", "2", "3", "4", "5", "6", "7", "benign"]
NFT_NAMES = {"0xed5af388653567af2f388e6224dc7c4b3241c544": "Azuki", "0x60e4d786628fea6478f785a6d7e704777c86a7c6": "MAYC",
             "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d": "BAYC", "0x49cf6f5d44e70224e2e23fdcdd2c053f30ada28b": "CloneX",
             "0x4b10701bfd7bfedc47d50562b76b436fbb5bdb3b": "Lil Nouns", "0x9c8ff314c9bc7f6e59a9d9225fb22946427edc03": "Nouns"}


def _load(p):
    p = Path(p)
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def _save(name, obj, source):
    obj = {"source": source, **obj}
    (DATA / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    print(f"  wrote figures/data/{name}")


def fig6():
    nft = _paths.MINING / "nft" / "aligned_output"
    liq = _paths.MINING / "liquidation" / "aligned_output"
    l3, l4, l5 = (_load(nft / f) for f in ("nft_mint_sniping_aligned.json", "nft_buy_displacement_aligned.json", "nft_auction_overbid_aligned.json"))
    l6, l7 = (_load(liq / f) for f in ("liquidation_oracle_displacement_aligned.json", "liquidation_atomic_sandwich_aligned.json"))
    if not all(x is not None for x in (l3, l4, l5, l6, l7)):
        return
    removed = {str(r["attackTx"]).lower() for r in (_load(_paths.DATASET / "l6_reassigned_to_l7.json") or [])}
    c4 = collections.Counter()
    for e in l4:
        cs = sorted({(t.get("rawContract") or {}).get("address", "").lower() for t in e["attacker_details"].get("token_transfers") or []
                     if t.get("tokenId") is not None} & set(NFT_NAMES))
        c4[NFT_NAMES[cs[0]] if cs else "other"] += 1
    c5 = collections.Counter(NFT_NAMES.get(str(e["attacker_details"]["extra"].get("nft_contract")).lower(), "other") for e in l5)
    prot = lambda e: str(e["attacker_details"]["extra"].get("protocol")).replace("_", " ")
    c6 = collections.Counter(prot(e) for e in l6 if str(e.get("attackTx")).lower() not in removed)
    c7 = collections.Counter(prot(e) for e in l7)
    _save("mined_by_collection.json", {"L3 mint sniping": {"ArtBlocks": len(l3)}, "L4 buy displacement": dict(c4),
                                       "L5 auction overbid": dict(c5), "L6 oracle displacement": dict(c6),
                                       "L7 swap-funded back-run": dict(c7)},
          "mining/*_align.py outputs; L6 after the L6/L7 de-duplication of dataset/build_unified_dataset.py")


def fig7():
    l3 = _load(_paths.VALIDATION / "l3_control_group.json")
    g = _load(_paths.VALIDATION / "gas_evidence.json")
    l5 = _load(_paths.VALIDATION / "l5_control_group.json")
    if l3 is None or g is None:
        return
    L4, Q = g["L4"], g["liquidations"]
    rows = {"L3 mint sniping": (l3["groups"]["attacker"]["gas_ratio_above_1_5_pct"], l3["groups"]["ordinary"]["gas_ratio_above_1_5_pct"]),
            "L4 buy displacement, cross-block": (L4["cross_block"]["all"]["gt_1_5_pct"], L4["ordinary_purchases"]["all"]["gt_1_5_pct"]),
            "L4 buy displacement, equal gas": (L4["equal_gas"]["all"]["gt_1_5_pct"], L4["ordinary_purchases"]["all"]["gt_1_5_pct"]),
            "L6 oracle displacement": (Q["L6"]["all"]["gt_1_5_pct"], Q["comparison_ratio_ge_1_aave_only"]["all"]["gt_1_5_pct"]),
            "L7 swap-funded back-run": (Q["L7"]["all"]["gt_1_5_pct"], Q["comparison"]["all"]["gt_1_5_pct"])}
    out = {"share_gas_ratio_above_1_5_pct": {k: {"mined": a, "ordinary": b} for k, (a, b) in rows.items()}}
    if l5 is not None:
        out["l5_control_group"] = l5
    _save("ordinary_activity.json", out, "validation/ordinary/l3_control_group.py, gas_evidence.py, l5_control_group.py")


def fig8():
    w0 = _load(HR / "heuristic_weights_all_labels.json")
    rep = _load(HR / "phase2_full_report.json")
    if w0 is None or rep is None:
        return
    before = {str(v["label"]): v["normalized_weights"] for v in w0.values()}
    _save("weights_before_after.json", {"frequency": before, "optimized": rep["final_selected_weights_by_label"]},
          "heuristics/results/heuristic_weights_all_labels.json and phase2_full_report.json")


def fig9():
    mi = _load(HR / "phase3_mi_report_unified_8label.json")
    if mi is None:
        return
    pairs = mi["_cross_label_analyses"]["cross_attack_type_dependencies"]["cross_dependencies"]
    pairs = [r for r in pairs if "H1_successful" not in r["heuristic_a"] + r["heuristic_b"]]
    g = collections.defaultdict(list)
    for r in pairs:
        g["%d-%d" % tuple(sorted((r["label_a"], r["label_b"])))].append(r["co_occurrence_rate"] == 0)
    _save("class_separation.json", {"n_pairs": sum(len(v) for v in g.values()),
                                    "share_never_cooccur_pct": {k: 100 * sum(v) / len(v) for k, v in g.items()}},
          "heuristics/results/phase3_mi_report_unified_8label.json (L6 successful-liquidation heuristic excluded)")


def fig11():
    d = _load(_paths.TRAINING / "output" / "v23_loss_components.json")
    if d is not None:
        _save("training_loss.json", d, "training/extract_loss_components.py")


def _scores(name):
    return _load(_paths.score_file(name))


def fig12():
    m = {t: {p: 0 for p in LABELS + ["unparseable"]} for t in LABELS}
    for r in map(json.loads, open(_paths.STORED_OUTPUTS / "test_tier3.jsonl", encoding="utf-8")):
        m[str(r["true"])][str(r["pred"]) if str(r["pred"]) in LABELS else "unparseable"] += 1
    _save("confusion_matrix.json", {"rows_true_cols_pred": m}, "results/model_outputs/test_tier3.jsonl (model alone, tier 3, test)")


def fig13_19():
    s = _scores("agent_scores_test.json")
    if s is None:
        return
    model, final = s["rows"]["A2 + RAG (model alone)"]["f1"], s["rows"]["A5 + feedback loop (full system)"]["f1"]
    _save("per_class_f1.json", {"model_alone": model, "final_agent": final}, "evaluation/agent_scores.py (evaluation path, test)")
    fr = _scores("frace_results.json")
    if fr is not None:
        f1 = fr["v1"]["frace"]["f1"]
        _save("frace_per_class_f1.json", {"frace_mean": {k: v["mean"] for k, v in f1.items()}, "frace_std": {k: v["std"] for k, v in f1.items()},
                                          "final_agent": final}, "evaluation/baselines/make_frace_results.py (five seeds) and evaluation/agent_scores.py")


def fig14():
    t, v = _scores("agent_scores_test.json"), _scores("agent_scores_val.json")
    if t is None or v is None:
        return
    keep = lambda rows: [{k: r[k] for k in ("after_cycle", "n_rules", "accuracy", "false_alarm_rate", "false_alarms")} for r in rows]
    _save("feedback_cycles.json", {"test": keep(t["per_cycle"]), "validation": keep(v["per_cycle"])},
          "evaluation/agent_scores.py: accepted rules of each cycle added in turn, final rule texts in every cycle")


def fig15():
    rows = list(csv.DictReader(open(_paths.STORED_REALTIME / "live_per_block.csv", encoding="utf-8")))
    _save("live_decision_time.json", {"block": [int(r["block"]) for r in rows],
                                      "decision_s": [float(r["e2e_decided_from_arrival_s"]) for r in rows]},
          "results/realtime/live_per_block.csv (evaluation/realtime_stage_metrics.py)")


def fig16():
    s = _scores("agent_scores_test.json")
    if s is None:
        return
    keep = {k: {m: v[m] for m in ("accuracy", "macro_f1", "false_alarm_rate", "attacker_named_strict")} for k, v in s["rows"].items() if k.startswith("A")}
    _save("ablation_components.json", {"rows": keep}, "evaluation/agent_scores.py (additive rows A0-A5, test)")


def fig17_18():
    d = _scores("ablation_knowledge.json")
    if d is not None:
        _save("ablation_knowledge.json", {"conditions": d["test"]["conditions"]}, "evaluation/ablation_knowledge.py (test)")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for f in (fig6, fig7, fig8, fig9, fig11, fig12, fig13_19, fig14, fig15, fig16, fig17_18):
        f()
