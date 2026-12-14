"""Compare the stored scores (results/scores) with the numbers printed in the paper (Section 6; CPU, seconds).

usage: python evaluation/check_paper_numbers.py      exits with an error if a value does not round to the printed one"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import csv, json

L = lambda n: json.load(open(_paths.STORED_SCORES / n, encoding="utf-8"))
bad = n = 0


def chk(name, got, printed, digits, pct=False):
    global bad, n
    n += 1; got = 100 * got if pct else got
    ok = abs(got - printed) <= 0.5 * 10 ** -digits + 1e-9
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {name:66s} paper {printed:<10g} stored {got:.5g}")


def chk_p(name, got, printed):
    """p-value printed with two significant digits"""
    global bad, n
    n += 1; ok = f"{got:.1e}" == f"{printed:.1e}"; bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {name:66s} paper {printed:<10.1e} stored {got:.3g}")


T, V, D, E, K, F, RT, RB, LR = (L(f) for f in ("agent_scores_test.json", "agent_scores_val.json", "deployed_path_scores.json", "evidence_metrics.json",
                                "ablation_knowledge.json", "frace_results.json", "realtime_summary.json", "robustness.json", "live_alarm_rates.json"))
R = T["rows"]; FULL = R["A5 + feedback loop (full system)"]
# Table 5
for k, r, v, (acc, f1, p, rec, fa, vfa, vacc) in (
        ("model alone", R["A2 + RAG (model alone)"], V["rows"]["model alone"], (91.71, .914, .967, .973, 17.3, 12.4, 94.10)),
        ("replay agent", R["replay agent (8 rules)"], V["rows"]["replay agent (8 rules)"], (95.00, .954, .984, .971, 8.1, 7.5, 95.76)),
        ("final agent, evaluation path", FULL, V["rows"]["final agent (21 rules)"], (95.57, .959, .992, .967, 4.0, 4.0, 96.29)),
        ("final agent, deployed path", D["test"]["deployed_path"], D["val"]["deployed_path"], (95.31, .957, .992, .964, 3.8, 3.5, 96.03))):
    chk(f"T5 {k}: accuracy", r["accuracy"], acc, 2, True); chk(f"T5 {k}: macro-F1", r["macro_f1"], f1, 3); chk(f"T5 {k}: precision", r["attack_precision"], p, 3)
    chk(f"T5 {k}: recall", r["attack_recall"], rec, 3); chk(f"T5 {k}: false alarms", r["false_alarm_rate"], fa, 1, True)
    chk(f"T5 {k}: val false alarms", v["false_alarm_rate"], vfa, 1, True); chk(f"T5 {k}: val accuracy", v["accuracy"], vacc, 2, True)
# the printed 4.2e-13 compares with the model given the 6 rule texts; against the model without texts (Table 5) p = 3.9e-14
chk_p("6.5.2 final vs model with rule texts, p", T["mcnemar_label"]["model with rule texts, alone vs full"]["p_value"], 4.2e-13)
chk_p("6.5.2 final vs replay agent, p", T["mcnemar_label"]["replay agent (8 rules) vs full"]["p_value"], 2.3e-3)
chk("6.5.2 L5 F1 model", R["A2 + RAG (model alone)"]["f1"]["5"], .829, 3); chk("6.5.2 L5 F1 final", FULL["f1"]["5"], .969, 3)
chk("6.5.2 L6 F1 model", R["A2 + RAG (model alone)"]["f1"]["6"], .873, 3); chk("6.5.2 L6 F1 final", FULL["f1"]["6"], .944, 3)
chk_p("6.5.2 deployed vs evaluation path, p", D["test"]["mcnemar"]["p_value"], .21)
chk("6.5.2 same test labels on both paths", D["test"]["same_final_label"] / D["test"]["n"], 99.3, 1, True)
rb = next(v for k, v in RB.items() if "training" in k)
chk("6.5.2 test windows sharing a transaction with training", 2280 - rb["n"], 360, 0)
chk("6.5.2 final agent without them", next(v for k, v in rb.items() if k != "n" and "evaluation" in k)["accuracy"], 95.4, 1, True)
for k, pub in (("none", 184.6), ("8 replay rules", 11.0), ("21 rules (final)", 4.3)):
    chk(f"6.5.2 live alarms per 1,000 windows, {k}", LR["pooled"][k]["published_per_1000"], pub, 1)
# Table 6
for k, v in E["rows"].items():
    e, full = v["evidence"], "full" in k
    for m, x in (("fabricated_hash", (.14, 0.)), ("invented_role", (.38, 0.))):
        chk(f"T6 {k}: {m}", e[m]["rate"], x[full], 2, True)
    chk(f"T6 {k}: wrong label, evidence named", e["wrong_story"]["rate"], (56.2, 28.9)[full], 1, True)
    chk(f"T6 {k}: contradiction", e["model_text_contradiction (trust_metrics, model labels)"]["rate"], (12.8, 13.6)[full], 1, True)
    for m, x in (("strict", (51.3, 82.7)), ("valid", (62.3, 95.4))):
        chk(f"T6 {k}: attacker, {m}", e["role_naming"]["attacker_tx"][m], x[full], 1, True)
    for m, x in (("strict", (58.3, 85.9)), ("valid", (66.0, 95.0))):
        chk(f"T6 {k}: all roles, {m}", e["role_naming_pooled"][m], x[full], 1, True)
chk("6.5.3 deployed path, all roles strict", D["test"]["deployed_path"]["all_roles_pooled_strict"], 85.8, 1, True)
# Table 8 and the additive ablation
for k, acc, f1, fa, att in (("B - fine-tuning", 47.02, .436, 32.9, 78.5), ("B - RAG", 93.68, .944, 3.5, 82.1), ("B - log tool", 94.69, .951, 4.0, 83.3),
                            ("B - role resolver", 95.00, .954, 8.1, 50.7), ("B - rule texts", 94.61, .953, 4.0, 82.8), ("B - guard rules", 93.42, .928, 18.1, 82.6),
                            ("B - feedback loop (both)", 92.59, .923, 17.3, 82.7)):
    chk(f"T8 {k}: accuracy", R[k]["accuracy"], acc, 2, True); chk(f"T8 {k}: macro-F1", R[k]["macro_f1"], f1, 3)
    chk(f"T8 {k}: false alarms", R[k]["false_alarm_rate"], fa, 1, True); chk(f"T8 {k}: attacker strict", R[k]["attacker_named_strict"], att, 1, True)
for k, acc in (("A0 base model + RAG", 27.2), ("A1 fine-tuned, no RAG", 90.4), ("A2 + RAG (model alone)", 91.7), ("A3 + log tool", 92.6), ("A5 + feedback loop (full system)", 95.6)):
    chk(f"6.6.1 {k}", R[k]["accuracy"], acc, 1, True)
chk("6.6.1 attacker strict before resolver", R["A3 + log tool"]["attacker_named_strict"], 50.7, 1, True)
chk("6.6.1 attacker strict with resolver", R["A4 + role resolver"]["attacker_named_strict"], 82.7, 1, True)
# feedback loop
for nm, s, a0, a1, f0, f1 in (("val", V, 94.6, 96.3, 15.3, 4.0), ("test", T, 93.4, 95.6, 18.1, 4.0)):
    c = s["per_cycle"]
    chk(f"6.5.1 {nm} accuracy without rules", c[0]["accuracy"], a0, 1, True); chk(f"6.5.1 {nm} accuracy, 21 rules", c[-1]["accuracy"], a1, 1, True)
    chk(f"6.5.1 {nm} false alarms without rules", c[0]["false_alarm_rate"], f0, 1, True); chk(f"6.5.1 {nm} false alarms, 21 rules", c[-1]["false_alarm_rate"], f1, 1, True)
# knowledge
for s, t in (("test", {"tier0": 90.39, "tier1": 92.41, "tier2": 92.50, "tier3": 91.71, "wrong_label": 80.79}), ("val", {"tier1": 94.02, "tier2": 93.71, "tier3": 94.10})):
    for k, a in t.items():
        chk(f"6.6.2 {s} {k}", K[s]["conditions"][k]["accuracy"], a, 2, True)
chk("6.6.2 L5 F1 tier0 (printed as equal to tier 3; stored 0.828)", K["test"]["conditions"]["tier0"]["f1_per_class"]["5"], .83, 2)
for k, a in (("tier1", .746), ("tier2", .755), ("tier3", .829), ("wrong_label", .457)):
    chk(f"6.6.2 L5 F1 {k}", K["test"]["conditions"][k]["f1_per_class"]["5"], a, 3)
# FRACE
fr = F["v1"]["frace"]
chk("T9 FRACE accuracy", fr["accuracy"]["mean"], 86.1, 1, True); chk("T9 FRACE accuracy sd", fr["accuracy"]["std"], .2, 1, True)
chk("T9 FRACE macro-F1", fr["macro_f1"]["mean"], .868, 3); chk("T9 FRACE attack recall", fr["attack_recall"]["mean"], .941, 3)
chk("T9 FRACE false alarms", fr["false_alarm_rate"]["mean"], 17.8, 1, True); chk("6.7 FRACE attack windows", F["v2"]["frace"]["accuracy"]["mean"], 92.4, 1, True)
# real time
for s, v in (("replay", (1199, 5.96, 5.78, 9.62, 15.04, 99.3, 5.34, 17789)), ("live", (1199, 7.87, 7.68, 12.03, 19.87, 94.7, 5.33, 17483))):
    r = RT[s]
    for k, p, d, pc in zip(("blocks", "decision_mean_s", "decision_median_s", "decision_p95_s", "decision_worst_s", "decided_within_12s", "model_s_per_block", "gpu_mem_peak_mib"), v,
                           (0, 2, 2, 2, 2, 1, 2, 0), (0, 0, 0, 0, 0, 1, 0, 0)):
        chk(f"T7 {s}: {k}", r[k], p, d, bool(pc))
# review checklist on labelled validation windows (6.5.1) and the final agent's live alarms one by one (6.5.2)
CK = L("review_checklist_val.json")["real_attacks_true_label"]; share = {k: v.get("mistake", 0) / sum(v.values()) for k, v in CK.items()}
chk("6.5.1 checklist: attacks called mistakes", sum(v.get("mistake", 0) for v in CK.values()) / sum(sum(v.values()) for v in CK.values()), 4.3, 1, True)
chk("6.5.1 checklist: highest class (suppression)", share["2"], 17.6, 1, True); assert max(share, key=share.get) == "2"
AL = list(csv.DictReader(open(_paths.STORED_SCORES / "live_alarms_final_script_verdicts.csv", encoding="utf-8")))
for v, p in (("mistake", 14), ("consistent", 12)):
    chk(f"6.5.2 final agent's live alarms: {v}", sum(r["script_verdict"] == v for r in AL), p, 0)
print(f"\n{n - bad} of {n} values match")
raise SystemExit(bool(bad))
