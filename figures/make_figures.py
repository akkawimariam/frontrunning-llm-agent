"""Draw the result figures of the paper (Figs. 6, 8-15, 18-22) from the aggregated values in figures/data/.

figures/data/*.json is written by figures/collect_figure_data.py from the pipeline outputs; the shipped files hold
the values of the reported run. Figures 1-5 are diagrams and Figs. 7, 16 and 17 are not part of the paper.
Colours and legends of the published figures were refined afterwards; the plotted values are these.

usage: python figures/make_figures.py [--out work/figures] [--only 6,9,13]
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
CODES = ["0", "1", "2", "3", "4", "5", "6", "7", "benign"]
NAMES = {"0": "L0 Displacement", "1": "L1 Insertion", "2": "L2 Suppression", "3": "L3 Mint sniping",
         "4": "L4 Buy displacement", "5": "L5 Auction overbid", "6": "L6 Oracle displacement",
         "7": "L7 Swap-funded back-run", "benign": "Benign"}
C1, C2, C3, GREY = "#2a6ab5", "#e07b39", "#3a9e6f", "#9aa3ab"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})


def J(name):
    return json.load(open(DATA / name, encoding="utf-8"))


def save(fig, out, n):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig{n}.{ext}", facecolor="white")
    plt.close(fig)
    print(f"  fig{n}")


def fig6(out):
    d = {k: v for k, v in J("mined_by_collection.json").items() if k != "source"}
    rows = [(cls, name, n) for cls, m in d.items() for name, n in sorted(m.items(), key=lambda x: -x[1])]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {c: col for c, col in zip(d, [C1, C2, C3, "#8e5ea2", "#c94c4c"])}
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[2] for r in rows], color=[colors[r[0]] for r in rows])
    for yi, r in zip(y, rows):
        ax.text(r[2] * 1.05, yi, f"{r[2]:,}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([r[1] for r in rows]); ax.set_xscale("log"); ax.set_xlabel("Mined attack cases (log scale)")
    for c, col in colors.items():
        ax.barh([], [], color=col, label=c)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, out, 6)


def fig8(out):
    d = J("ordinary_activity.json")["share_gas_ratio_above_1_5_pct"]
    k = list(d); x = np.arange(len(k)); w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(x - w / 2, [d[i]["mined"] for i in k], w, color=C1, label="Mined class")
    ax.bar(x + w / 2, [d[i]["ordinary"] for i in k], w, color=GREY, label="Ordinary activity of the same kind")
    for xi, i in zip(x, k):
        ax.text(xi - w / 2, d[i]["mined"] + 0.8, f"{d[i]['mined']:.1f}", ha="center", fontsize=8)
        ax.text(xi + w / 2, d[i]["ordinary"] + 0.8, f"{d[i]['ordinary']:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([i.replace(", ", ",\n") for i in k], fontsize=8.5)
    ax.set_ylabel("% with gas price > 1.5 x block median"); ax.legend(frameon=False)
    save(fig, out, 8)


def fig9(out):
    d = J("weights_before_after.json")
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, lab in zip(axes.flat, [str(i) for i in range(8)]):
        b, a = d["frequency"].get(lab, {}), d["optimized"].get(lab, {})
        hs = sorted(set(b) | set(a), key=lambda h: -a.get(h, 0))
        y = np.arange(len(hs))[::-1]
        for yi, h in zip(y, hs):
            ax.plot([b.get(h, 0), a.get(h, 0)], [yi, yi], color="#c8d6ea", lw=2, zorder=1)
        ax.scatter([b.get(h, 0) for h in hs], y, color=GREY, s=18, zorder=2, label="frequency-based")
        ax.scatter([a.get(h, 0) for h in hs], y, color=C1, s=24, zorder=3, label="optimized")
        ax.set_yticks(y); ax.set_yticklabels([h[:28] for h in hs], fontsize=6.5); ax.set_title(NAMES[lab], fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
    axes.flat[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, out, 9)


def fig10(out):
    d = J("class_separation.json")["share_never_cooccur_pct"]
    m = np.full((8, 8), np.nan)
    for k, v in d.items():
        i, j = map(int, k.split("-"))
        m[i, j] = m[j, i] = v
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=100)
    for i in range(8):
        for j in range(8):
            if i != j and not np.isnan(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if m[i, j] > 65 else "black")
    ax.set_xticks(range(8)); ax.set_xticklabels([NAMES[str(i)] for i in range(8)], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(8)); ax.set_yticklabels([NAMES[str(i)] for i in range(8)], fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("% of cross-class heuristic pairs never firing together")
    save(fig, out, 10)


def fig11(out):
    d = J("window_discovery.json")["per_class"]
    k = [str(i) for i in range(8)]; v = [100 * d[i]["discovered"] / d[i]["windows"] for i in k]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(range(8), v, color=C1)
    for i, x in enumerate(v):
        ax.text(i, x + 1, f"{x:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(8)); ax.set_xticklabels([NAMES[i] for i in k], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("% of attack windows built by live discovery"); ax.set_ylim(0, 108)
    save(fig, out, 11)


def fig12(out):
    d = J("training_loss.json"); r = d["eval_rows"]
    s = [x["step"] for x in r]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(s, [x["train_combined"] for x in r], color=GREY, label="training")
    ax.plot(s, [x["val_combined"] for x in r], color=C1, label="validation (100-window subset)")
    ax.axvline(d["best_step"], color=C2, ls="--", lw=1); ax.text(d["best_step"], ax.get_ylim()[1] * 0.95, f" retained: step {d['best_step']}", color=C2, fontsize=8)
    ax.set_xlabel("optimizer step"); ax.set_ylabel("combined loss (0.35 label + 0.65 role)"); ax.legend(frameon=False)
    save(fig, out, 12)


def fig13(out):
    m = J("confusion_matrix.json")["rows_true_cols_pred"]
    cols = CODES + ["unparseable"]
    a = np.array([[m[t][p] for p in cols] for t in CODES], dtype=float)
    norm = a / a.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if a[i, j]:
                ax.text(j, i, f"{int(a[i, j])}", ha="center", va="center", fontsize=7.5, color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c if c in ("benign", "unparseable") else f"L{c}" for c in cols], rotation=30)
    ax.set_yticks(range(len(CODES))); ax.set_yticklabels([NAMES[c] for c in CODES], fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    save(fig, out, 13)


def _dumbbell(out, n, a, b, la, lb):
    k = sorted(CODES, key=lambda c: b[c] - a[c], reverse=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(k))[::-1]
    for yi, c in zip(y, k):
        ax.plot([a[c], b[c]], [yi, yi], color="#c8d6ea", lw=3, zorder=1)
        ax.text(1.003, yi, f"{b[c]:.3f}", va="center", fontsize=8)
    ax.scatter([a[c] for c in k], y, color=GREY, s=35, zorder=2, label=la)
    ax.scatter([b[c] for c in k], y, color=C1, s=55, zorder=3, label=lb)
    ax.set_yticks(y); ax.set_yticklabels([NAMES[c] for c in k]); ax.set_xlabel("F1 on the test windows")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    save(fig, out, n)


def fig14(out):
    d = J("per_class_f1.json")
    _dumbbell(out, 14, d["model_alone"], d["live_agent"], "Model alone", "Live agent")


def fig15(out):
    d = J("feedback_cycles.json")
    pts = [(f"R{k}", v) for k, v in d["replay"].items()] + [(f"L{k}", v) for k, v in d["live"].items()] + [("final", d["final"])]
    x = np.arange(len(pts))
    fig, ax = plt.subplots(figsize=(8.5, 4.2)); ax2 = ax.twinx()
    ax.plot(x, [100 * p[1]["accuracy"] for p in pts], "o-", color=C1, label="test accuracy")
    ax2.plot(x, [100 * p[1]["false_alarm_rate"] for p in pts], "s--", color=C2, label="false alarms on benign")
    ax.set_xticks(x); ax.set_xticklabels([p[0] for p in pts]); ax.set_xlabel("cycle (R = replay, L = live; rules in effect)")
    ax.set_ylabel("test accuracy (%)", color=C1); ax2.set_ylabel("false alarms on benign windows (%)", color=C2)
    ax2.spines["right"].set_visible(True)
    save(fig, out, 15)


def fig18(out):
    d = J("live_detection_time.json"); t = np.array(d["detection_s"])
    roll = np.convolve(t, np.ones(50) / 50, mode="valid")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(range(len(t)), t, color="#c8d6ea", lw=0.8, label="per block")
    ax.plot(range(49, len(t)), roll, color=C1, lw=1.6, label="50-block rolling mean")
    ax.axhline(12, color=C2, ls="--", lw=1, label="12-s block interval")
    ax.set_xlabel("live block (in order)"); ax.set_ylabel("detection time (s)"); ax.legend(frameon=False, fontsize=8)
    save(fig, out, 18)


def fig19(out):
    rows = J("ablation_components.json")["rows"]
    ks = [k for k in rows if k.startswith("A")]
    fig, ax = plt.subplots(figsize=(9, 4.5)); ax2 = ax.twinx()
    acc = [100 * rows[k]["accuracy"] for k in ks]; fa = [100 * rows[k]["false_alarm_rate"] for k in ks]
    ax.bar(range(len(ks)), acc, color=C1, label="accuracy")
    for i, v in enumerate(acc):
        ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    ax2.plot(range(len(ks)), fa, "o-", color=C2, label="false alarms on benign")
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([k.split(" ", 1)[1] if " " in k else k for k in ks], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("test accuracy (%)"); ax2.set_ylabel("false alarms on benign (%)"); ax2.spines["right"].set_visible(True)
    save(fig, out, 19)


def fig20(out):
    c = J("ablation_knowledge.json")["conditions"]
    ks = [k for k in ("tier0", "tier1", "tier2", "tier3", "wrong_label") if k in c]
    fig, ax = plt.subplots(figsize=(7.5, 4.2)); ax2 = ax.twinx()
    acc = [100 * c[k]["accuracy"] for k in ks]
    ax.bar(range(len(ks)), acc, color=[C1 if k != "wrong_label" else GREY for k in ks])
    for i, v in enumerate(acc):
        ax.text(i, v + 0.4, f"{v:.2f}", ha="center", fontsize=8)
    ax2.plot(range(len(ks)), [100 * c[k]["false_alarm_rate_benign"] for k in ks], "o-", color=C2)
    ax.set_ylim(70, 96); ax.set_xticks(range(len(ks))); ax.set_xticklabels(["Tier 0", "Tier 1", "Tier 2", "Tier 3", "Wrong label"][:len(ks)])
    ax.set_ylabel("test accuracy (%)"); ax2.set_ylabel("false alarms on benign (%)", color=C2); ax2.spines["right"].set_visible(True)
    save(fig, out, 20)


def fig21(out):
    d = J("frace_per_class_f1.json")
    _dumbbell(out, 21, d["frace_mean"], d["live_agent"], "FRACE (mean of 5 seeds)", "Live agent")


def fig22(out):
    c = J("ablation_knowledge.json")["conditions"]
    ks = [k for k in ("tier0", "tier1", "tier2", "tier3", "wrong_label") if k in c]
    m = np.array([[c[k]["f1_per_class"][l] for k in ks] for l in CODES])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(m, cmap="Blues", vmin=0.4, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center", fontsize=8, color="white" if m[i, j] > 0.85 else "black")
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(["Tier 0", "Tier 1", "Tier 2", "Tier 3", "Wrong label"][:len(ks)])
    ax.set_yticks(range(len(CODES))); ax.set_yticklabels([NAMES[l] for l in CODES], fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("F1 (test)")
    save(fig, out, 22)


FIGS = {6: fig6, 8: fig8, 9: fig9, 10: fig10, 11: fig11, 12: fig12, 13: fig13, 14: fig14, 15: fig15,
        18: fig18, 19: fig19, 20: fig20, 21: fig21, 22: fig22}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(_paths.FIGURES))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sel = [int(x) for x in a.only.split(",") if x] or list(FIGS)
    for n in sel:
        FIGS[n](out)
    print(f"-> {out}")
