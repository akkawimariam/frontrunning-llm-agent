"""Collect the aggregated values plotted in the paper's result figures (Figs. 6-22) into figures/data/.

Each figure is drawn by make_figures.py from one small JSON file in figures/data. This script rebuilds those files
from the outputs of the pipeline (work/...) and the shipped heuristic results (heuristics/results). Inputs that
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
    removed = {str(r["attackTx"]).lower() for r in (_load(_paths.DATASET / "label6_removed_due_to_label7_overlap.json") or [])}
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


def fig8():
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


def fig9():
    w0 = _load(HR / "heuristic_weights_all_labels.json")
    rep = _load(HR / "phase2_full_report.json")
    if w0 is None or rep is None:
        return
    before = {str(v["label"]): v["normalized_weights"] for v in w0.values()}
    _save("weights_before_after.json", {"frequency": before, "optimized": rep["final_selected_weights_by_label"]},
          "heuristics/results/heuristic_weights_all_labels.json and phase2_full_report.json")


def fig10():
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


def fig12():
    d = _load(_paths.TRAINING / "output" / "v23_loss_components.json")
    if d is not None:
        _save("training_loss.json", d, "training/extract_loss_components.py")


def _raw(p):
    return {r["window_id"]: (str(r["true"]), str(r["pred"])) for r in map(json.loads, open(p, encoding="utf-8"))} if Path(p).exists() else None


def fig13():
    raw = _raw(_paths.V23_TEST_TIER2)
    if raw is None:
        return
    m = {t: {p: 0 for p in LABELS + ["unparseable"]} for t in LABELS}
    for t, p in raw.values():
        m[t][p if p in LABELS else "unparseable"] += 1
    _save("confusion_matrix.json", {"rows_true_cols_pred": m}, "work/model_outputs/v23_tier2_tier2_raw.jsonl (tier 2, test)")


def _f1(prec, rec):
    return {k: (2 * prec[k] * rec[k] / (prec[k] + rec[k]) if prec[k] + rec[k] else 0.0) for k in rec}


def fig14_21():
    s = _load(_paths.RESULTS / "lv22_full_test_scores.json")
    if s is None:
        return
    model = _f1(s["v23 alone"]["scores"]["precision"], s["v23 alone"]["scores"]["recall"])
    live = _f1(s["A | 22 rules"]["scores"]["precision"], s["A | 22 rules"]["scores"]["recall"])
    _save("per_class_f1.json", {"model_alone": model, "live_agent": live}, "evaluation/agent_test_scores.py (basis A)")
    fr = _load(_paths.RESULTS / "frace_results.json")
    if fr is not None:
        pl = fr["variants"]["v1"]["test"]["per_label"]
        _save("frace_per_class_f1.json", {"frace_mean": {k: v["f1"]["mean"] for k, v in pl.items()},
                                          "frace_std": {k: v["f1"]["std"] for k, v in pl.items()}, "live_agent": live},
              "evaluation/baselines/make_frace_results.py (v1, five seeds) and evaluation/agent_test_scores.py")


def fig15():
    d = _load(_paths.RESULTS / "feedback_cycle_scores.json")
    if d is not None:
        _save("feedback_cycles.json", d, "evaluation/feedback_cycle_scores.py")


def fig18():
    p = _paths.REALTIME / "live_final_per_block.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    _save("live_detection_time.json", {"block": [int(r["block"]) for r in rows],
                                       "detection_s": [float(r["detection_excl_build_s"]) for r in rows]},
          "evaluation/realtime_live_metrics.py (work/realtime/live_final_per_block.csv)")


def fig19():
    d = _load(_paths.RESULTS / "ablation_results_with_base.json")
    if d is None:
        return
    keep = {k: {m: v[m] for m in ("accuracy", "macro_f1", "false_alarm_rate")} for k, v in d["rows"].items()}
    _save("ablation_components.json", {"rows": keep}, "evaluation/ablation_components.py --base-raw <base model outputs>")


def fig20_22():
    d = _load(_paths.RESULTS / "ablation_knowledge.json")
    if d is not None:
        _save("ablation_knowledge.json", d, "evaluation/ablation_knowledge.py")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for f in (fig6, fig8, fig9, fig10, fig12, fig13, fig14_21, fig15, fig18, fig19, fig20_22):
        f()
