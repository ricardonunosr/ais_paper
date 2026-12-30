"""Report figures (PDF + PNG) from results/runs. One message per figure.

    python analysis/figures.py [results/runs] [figures]

fig1_rq1_savings     time saved per pipeline level for three InfoBatch configurations
fig2_rq2_tradeoff    accuracy vs training time (CIFAR-10, L3)
fig3_rq3_classes     CIFAR-10-LT: prune rate and accuracy change per class group
fig4_epoch_timeline  per-epoch time at L3 (why the saving disappears)
fig5_footprint       energy, water and CO2 saved
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
GREY, RED, BLUE, GREEN, ORANGE, PURPLE = "#7f7f7f", "#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"
W1, W2 = 3.4, 7.0  # single / double column width (inches)
GROUPS = {"Frequent\n(c0-c2)": [0, 1, 2], "Medium\n(c3-c6)": [3, 4, 5, 6], "Rare\n(c7-c9)": [7, 8, 9]}


def load(root: Path) -> dict:
    runs = {}
    for d in sorted(root.iterdir()):
        if (d / "summary.json").exists():
            runs[d.name] = {
                "group": re.sub(r"_s\d+$", "", d.name),
                "cfg": json.loads((d / "config.json").read_text()),
                "sum": json.loads((d / "summary.json").read_text()),
                "ep": [json.loads(l) for l in (d / "epochs.jsonl").read_text().splitlines()],
                "dir": d,
            }
    return runs


def mean(runs, group, fn):
    v = [fn(r) for r in runs.values() if r["group"] == group]
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def train_s(r):
    return r["sum"]["total_train_s"]


def energy_kj(r):
    return sum(e.get("energy_j") or 0 for e in r["ep"]) / 1e3


def acc(r):
    return 100 * r["sum"]["final_test_acc"]


def saving(runs, group, base, fn=train_s):
    b, g = mean(runs, base, fn)[0], mean(runs, group, fn)[0]
    return 100 * (b - g) / b


def save(fig, out: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


# ---------------------------------------------------------------- fig 1


def fig1(runs, out):
    levels = ["L0", "L1", "L2", "L3"]
    variants = [
        ("official_e40", "CPU scores, variable batch", RED),
        ("gpu_e40", "GPU scores, variable batch", BLUE),
        ("gpu_dl_e40", "GPU scores, fixed batch", GREEN),
    ]
    theo = 100 * (1 - mean(runs, "cifar10_L3_infobatch_r0.5_official_e40",
                           lambda r: r["sum"]["sample_fraction"])[0])

    fig, ax = plt.subplots(figsize=(W1, 2.3))
    x = np.arange(len(levels))
    series = []
    for offset, (suffix, label, color) in zip((-0.30, 0, 0.30), variants):
        values = []
        for level in levels:
            group = f"cifar10_{level}_infobatch_r0.5_{suffix}"
            baseline = f"cifar10_{level}_full_e40"
            if level == "L3" and suffix == "gpu_dl_e40":
                baseline = "cifar10_L3_full_dl_e40"
            values.append(saving(runs, group, baseline))
        bars = ax.bar(x + offset, values, 0.27, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=6, padding=2)
        series.append(bars)
    reference = ax.axhline(theo, ls="--", color="k", lw=0.8, label=f"{theo:.0f}% fewer samples")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, ["L0\nnaive", "L1\n+AMP", "L2\n+GPU data", "L3\n+compile"])
    ax.set_ylabel("Training time saved (%)")
    ax.set_ylim(-10, 48)
    cpu, gpu_variable, gpu_fixed = series
    ax.legend(handles=[cpu, gpu_fixed, gpu_variable, reference], loc="upper center",
              bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, fontsize=7,
              columnspacing=1, handlelength=1.5, handletextpad=0.5)
    save(fig, out, "fig1_rq1_savings")


# ---------------------------------------------------------------- fig 2


def fig2(runs, out):
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    ib = [f"cifar10_L3_infobatch_r{r}_gpu_dl_e40" for r in (0.7, 0.5, 0.3)] + ["cifar10_L3_full_dl_e40"]
    t = [mean(runs, g, train_s)[0] for g in ib]
    a = [mean(runs, g, acc)[0] for g in ib]
    ax.plot(t, a, "-o", color=BLUE, ms=5, lw=1.2)
    for ti, ai, lab in zip(t, a, ["r=0.7", "r=0.5", "r=0.3", "Full data"]):
        ax.annotate(lab, (ti, ai), textcoords="offset points", xytext=(-4, 6), ha="right", fontsize=7.5,
                    color=GREY if lab == "Full data" else BLUE)
    ax.plot(t[-1], a[-1], "o", color=GREY, ms=6)
    for g, lab, color, mk, dy in [("cifar10_L3_full_matched-r0.5_dl", "Fewer epochs", GREEN, "D", -14),
                                  ("cifar10_L3_random_matched-r0.5_dl_e40", "Random pruning", ORANGE, "P", -24)]:
        tg, ag = mean(runs, g, train_s)[0], mean(runs, g, acc)[0]
        ax.plot(tg, ag, mk, color=color, ms=5)
        ax.annotate(lab, (tg, ag), textcoords="offset points", xytext=(8, dy), fontsize=7.5, color=color,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.5))
    ax.text(t[2] + 8, a[2] - 0.13, "InfoBatch", color=BLUE, fontsize=8, fontweight="bold")
    ax.set_xlabel("Training time (s)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(93.0, 94.3)
    save(fig, out, "fig2_rq2_tradeoff")


# ---------------------------------------------------------------- fig 3


def fig3(runs, out):
    methods = [("infobatch_r0.5_gpu_dl_e40", "InfoBatch", BLUE),
               ("classaware_r0.5_gpu_dl_e40", "Class-aware (ours)", PURPLE),
               ("random_matched-r0.5_dl_e40", "Random", ORANGE)]

    def runs_of(g):
        return [r for r in runs.values() if r["group"] == f"cifar10lt_L3_{g}"]

    def group_acc(g):
        pc = np.mean([np.array(r["ep"][-1]["per_class_acc"]) * 100 for r in runs_of(g)], 0)
        return np.array([pc[c].mean() for c in GROUPS.values()])

    def group_prune(g):
        out_ = []
        for r in runs_of(g):
            s = np.load(r["dir"] / "samples.npz")
            n = int(np.floor(r["cfg"]["epochs"] * r["cfg"]["delta"])) + 1
            rate, lab = s["prune_count"] / n, s["labels"]
            out_.append([100 * rate[np.isin(lab, c)].mean() for c in GROUPS.values()])
        return np.mean(out_, 0)

    full = group_acc("full_dl_e40")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.2), gridspec_kw={"wspace": 0.3})
    x = np.arange(3)
    for i, (g, lab, color) in enumerate(methods):
        axes[0].bar(x + (i - 1) * 0.27, group_prune(g), 0.27, color=color, label=lab)
        bars = axes[1].bar(x + (i - 1) * 0.27, group_acc(g) - full, 0.27, color=color)
        axes[1].bar_label(bars, fmt="%+.1f", fontsize=6.5, padding=1)
    axes[0].set_ylabel("Samples skipped (%)")
    axes[0].set_title("(a) Which classes get pruned", loc="left")
    axes[1].set_ylabel("Accuracy vs full data (pt)")
    axes[1].set_title("(b) Which classes lose accuracy", loc="left")
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_ylim(-2.4, 1.6)
    for ax in axes:
        ax.set_xticks(x, list(GROUPS))
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.15, -0.25), ncol=3, frameon=False)
    save(fig, out, "fig3_rq3_classes")


# ---------------------------------------------------------------- fig 4


def fig4(runs, out):
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    for name, lab, color in [("cifar10_L3_full_e40_s0", "Full data", GREY),
                             ("cifar10_L3_infobatch_r0.5_official_e40_s0", "InfoBatch (official code)", RED),
                             ("cifar10_L3_infobatch_r0.5_gpu_dl_e40_s0", "+ fixed batch size", GREEN)]:
        ep = runs[name]["ep"][1:]
        ax.plot([r["epoch"] for r in ep], [r["train_s"] for r in ep], color=color, lw=1.3, label=lab,
                clip_on=True)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Time per epoch (s)")
    ax.set_ylim(0, 13)
    ax.annotate("20 s", xy=(14, 13), xytext=(15.5, 12), fontsize=7, color=RED)
    ax.legend(loc="lower left", frameon=False)
    save(fig, out, "fig4_epoch_timeline")


# ---------------------------------------------------------------- fig 5


def fig5(runs, out):
    sys.path.insert(0, str(Path(__file__).parent))
    from footprint import GPT3_IT_MWH, project_us_footprint

    cfgs = [("cifar10_L3_infobatch_r0.5_official_e40", "cifar10_L3_full_e40", "Official\ncode", RED),
            ("cifar10_L3_infobatch_r0.5_gpu_dl_e40", "cifar10_L3_full_dl_e40", "GPU scores\n+ fixed batch", GREEN)]
    e = [saving(runs, g, b, energy_kj) for g, b, _, _ in cfgs]
    water, co2e = zip(*(project_us_footprint(pct / 100) for pct in e))

    fig, axes = plt.subplots(1, 2, figsize=(W1, 2.1), gridspec_kw={"wspace": 0.6})
    x = np.arange(2)
    colors = [c[3] for c in cfgs]
    b = axes[0].bar(x, e, 0.6, color=colors)
    axes[0].bar_label(b, fmt="%.0f%%", fontsize=7.5)
    axes[0].set_ylabel("GPU energy saved (%)")
    axes[0].set_title("Measured")
    axes[0].set_ylim(0, 45)
    b = axes[1].bar(x, water, 0.6, color=colors)
    axes[1].bar_label(b, labels=[f"{w:,.0f} m³\n{c:.0f} t CO₂e" for w, c in zip(water, co2e)], fontsize=7)
    axes[1].set_ylabel("Water saved (m³)")
    axes[1].set_title(f"Projected\n({GPT3_IT_MWH:,.0f} MWh IT)")
    axes[1].set_ylim(0, 2400)
    for ax in axes:
        ax.set_xticks(x, [c[2] for c in cfgs], fontsize=7.5)
    save(fig, out, "fig5_footprint")


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "figures")
    out.mkdir(parents=True, exist_ok=True)
    runs = load(root)
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(runs, out)


if __name__ == "__main__":
    main()
