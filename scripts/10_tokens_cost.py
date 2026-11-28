"""
Step 10. Output tokens and API cost against accuracy on the extended question set (Supplementary Figure 2,
Supplementary Table 3).

Output tokens include reasoning tokens. Cost is the amount OpenRouter billed for each call (November 2026 prices).
Both are averaged over the 240 questions with sequences of 30 to 960 nt, the same questions as in Figure 3b to e.

Writes results/v2_tokens_cost_by_model.csv and figures/FigureS2.png/.pdf.
Usage: python3 -I 10_tokens_cost.py <workdir>
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

WD = Path(sys.argv[1])
GREEN, INK, MUTED, GRID = "#2f9e6a", "#0b0b0b", "#52514e", "#ebeae6"
YEAR_COL = {2023: "#b3b2ad", 2024: "#85847f", 2025: "#3b3b38", 2026: GREEN}
HALO = [pe.withStroke(linewidth=2, foreground="white")]
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "savefig.dpi": 300, "pdf.fonttype": 42})

models = pd.read_csv(WD / "models.csv", parse_dates=["release_date"])
q = pd.read_csv(WD / "questions_v2.csv", keep_default_na=False)
q["length"] = q.meta.map(lambda s: json.loads(s).get("length"))
main = set(q.qid[q.length != 1920])
rows = []
for f in glob.glob(str(WD / "results/raw_v2/*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        if r.get("error") is None and r["qid"] in main:
            rows.append(r)
d = pd.DataFrame(rows).drop_duplicates(["model_id", "qid"], keep="last")
agg = d.groupby("model_id").agg(questions=("qid", "size"), output_tokens=("completion_tokens", "mean"),
                                cost_usd=("cost_usd", "sum")).reset_index()
agg["usd_per_100_questions"] = agg.cost_usd / agg.questions * 100
summ = pd.read_csv(WD / "results/v2_summary_by_model.csv")[["model_id", "correct", "dont_know", "wrong", "no_answer"]]
t = models.merge(agg, on="model_id").merge(summ, on="model_id")
t["year"] = t.release_date.dt.year
t.to_csv(WD / "results/v2_tokens_cost_by_model.csv", index=False)

late = t[t.release_date >= "2026-07-01"]
print(f"models since July 2026: Spearman rho, output tokens vs correct = {spearmanr(late.output_tokens, late.correct)[0]:.2f}; "
      f"cost vs correct = {spearmanr(late.usd_per_100_questions, late.correct)[0]:.2f}")
print(t[["label", "output_tokens", "usd_per_100_questions", "correct"]].round(3).to_string())

LABELS = {  # label: (offset x, offset y, alignment) in points, for panel a and panel b
    "GPT-3.5 Turbo": [(5, -4, "left"), (5, -4, "left")],
    "GPT-6.1 Sol": [(-6, 2, "right"), (-6, 2, "right")],
    "Claude Opus 5.5": [(0, 8, "center"), (-2, 8, "right")],
    "Gemini 4 Carbon": [(4, 7, "left"), (6, 1, "left")],
    "Gemini 3.1 Pro": [(-6, -3, "right"), (6, 5, "left")],
    "Grok 4.7": [(6, 0, "left"), (-6, -1, "right")],
    "Kimi K3.1 Pro": [(-6, -6, "right"), (6, -5, "left")],
}

fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 72 * MM))
fig.subplots_adjust(left=0.07, right=0.985, bottom=0.17, top=0.9, wspace=0.28)
for k, (ax, col, xlabel) in enumerate(zip(axes, ["output_tokens", "usd_per_100_questions"],
                                          ["Output tokens per question (mean)", "API cost per 100 questions (US$)"])):
    ax.grid(color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for _, r in t.iterrows():
        c = YEAR_COL[r.year]
        ax.scatter(r[col], r.correct * 100, s=34, zorder=3, linewidth=1.2, edgecolor=c,
                   facecolor="white" if r.open_weights == "yes" else c)
        if r.label in LABELS:
            dx, dy, ha = LABELS[r.label][k]
            ax.annotate(r.label, (r[col], r.correct * 100), xytext=(dx, dy), textcoords="offset points",
                        fontsize=5.6, ha=ha, va="center", color=INK, path_effects=HALO, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(*([20, 12000] if k == 0 else [0.005, 25]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0, 100)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Correct answers, extended set (%)")
    ax.text(-0.13, 1.04, "ab"[k], transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
handles = [Line2D([], [], marker="o", ls="", mfc=c, mec=c, ms=5, label=str(y)) for y, c in YEAR_COL.items()]
handles += [Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, mew=1.1, ms=5, label="open weights")]
axes[0].legend(handles=handles, loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, ncol=1,
               handletextpad=0.3, borderpad=0.5, labelspacing=0.35)
fig.savefig(WD / "figures/FigureS2.png")
fig.savefig(WD / "figures/FigureS2.pdf")
print("done")
