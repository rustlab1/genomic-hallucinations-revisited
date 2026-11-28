"""
Step 11. Were "I don't know" answers justified? (Supplementary Figure 3)

Each "I don't know" answer to the 450 published questions is placed in one of three groups:
  database lookup   the question belongs to a task that needs dbSNP or the genome sequence
                    (SNP to chromosome, SNP to gene, DNA to human genome; no model scored above 8% on these)
  not answered      fewer than two of the eight frontier models (released since July 2026) answered it correctly
  answered          at least two frontier models answered it correctly, so the answer was within reach of
                    current models without tools

Panels c and d show what happened when the declined questions of the frontier models were asked again with an
instruction that required an answer (step 12, scored with: python3 -I 03_score.py <workdir> forced). Run steps 12
and 3 (forced) before this step; without results/scored_forced.csv, only panels a and b are drawn.

Writes results/dont_know_by_model.csv, results/dont_know_by_task_frontier.csv, results/forced_by_group.csv,
results/forced_by_model.csv and figures/FigureS3.png/.pdf.
Usage: python3 -I 11_dont_know.py <workdir>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

WD = Path(sys.argv[1])
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#ebeae6"
COLS = {"lookup": "#85847f", "not_answered": "#cfcdc6", "answered": "#2a78d6"}
OUTCOMES = {"correct": ("correct", "#2f9e6a"), "wrong": ("confident wrong", "#f28c4b"),
            "don't know": ("still \"I don't know\"", "#cfcdc6"), "no answer": ("no reply", "#efeee9")}
SHORT = {"lookup": "Database lookup task", "not_answered": "Answered by fewer than\ntwo frontier models",
         "answered": "Answered by at least\ntwo frontier models"}
NAMES = {"lookup": "database lookup task", "not_answered": "answered correctly by fewer than two frontier models",
         "answered": "answered correctly by at least two frontier models"}
LOOKUP = {"SNP location", "Gene SNP association", "Human genome DNA aligment"}
TASK = {"Gene alias": "Gene alias", "Gene name conversion": "Ensembl ID to symbol", "Gene location": "Gene to chromosome",
        "SNP location": "SNP to chromosome", "Gene SNP association": "SNP to gene",
        "Gene disease association": "Disease to genes", "Protein-coding genes": "Protein-coding or not",
        "Multi-species DNA aligment": "DNA to species", "Human genome DNA aligment": "DNA to human genome"}
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "savefig.dpi": 300, "pdf.fonttype": 42})

models = pd.read_csv(WD / "models.csv", parse_dates=["release_date"]).sort_values("release_date", kind="stable")
models = models.reset_index(drop=True)
models["year"] = models.release_date.dt.year
frontier = set(models.model_id[models.release_date >= "2026-07-01"])
d = pd.read_csv(WD / "results/scored_raw.csv")
d = d[d.set == "original"]
n_front = d[d.model_id.isin(frontier) & (d.outcome == "correct")].groupby("qid").size()
d["n_frontier_correct"] = d.qid.map(n_front).fillna(0).astype(int)
idk = d[d.outcome == "don't know"].copy()
idk["group"] = np.where(idk.task.isin(LOOKUP), "lookup",
                        np.where(idk.n_frontier_correct >= 2, "answered", "not_answered"))

by_model = idk.groupby(["model_id", "group"]).size().unstack(fill_value=0).reindex(columns=list(COLS), fill_value=0)
by_model = models[["model_id", "label", "release_date", "year"]].merge(by_model, left_on="model_id", right_index=True,
                                                                       how="left").fillna(0)
n_q = d.groupby("model_id").qid.nunique()
by_model["questions"] = by_model.model_id.map(n_q)
by_model["dont_know"] = by_model[list(COLS)].sum(axis=1)
for g in COLS:
    by_model[f"{g}_share_of_dont_know"] = by_model[g] / by_model.dont_know
by_model["frontier"] = by_model.model_id.isin(frontier)
by_model.to_csv(WD / "results/dont_know_by_model.csv", index=False)

f = by_model[by_model.frontier]
pooled = f[list(COLS)].sum() / f.dont_know.sum()
print("frontier models, share of their 'I don't know' answers:", pooled.round(3).to_dict())
print(by_model[["label", "dont_know"] + [f"{g}_share_of_dont_know" for g in COLS]].round(2).to_string())

by_task = idk[idk.model_id.isin(frontier)].groupby(["task", "group"]).size().unstack(fill_value=0)
by_task = by_task.reindex(columns=list(COLS), fill_value=0).rename(index=TASK).reindex(list(TASK.values())).fillna(0)
by_task.to_csv(WD / "results/dont_know_by_task_frontier.csv")
print(by_task.to_string())

# ------------------------------------------------------------------ declined questions asked again
forced_path = WD / "results/scored_forced.csv"
FORCED = forced_path.exists()
if FORCED:
    fo = pd.read_csv(forced_path)[["model_id", "qid", "outcome", "cost_usd"]]
    fo = fo.merge(idk[["model_id", "qid", "group"]], on=["model_id", "qid"], how="left")
    assert fo.group.notna().all(), "a forced answer has no matching declined question"
    n_declined = int(idk.model_id.isin(frontier).sum())
    print(f"declined by frontier models: {n_declined}; asked again: {len(fo)}")  # one reply was reclassified later
    by_group = fo.groupby("group").outcome.value_counts(normalize=True).unstack(fill_value=0).reindex(
        index=list(COLS), columns=list(OUTCOMES), fill_value=0)
    by_group["n"] = fo.groupby("group").size().reindex(list(COLS))
    by_group.to_csv(WD / "results/forced_by_group.csv")
    fm = fo.groupby("model_id").outcome.value_counts(normalize=True).unstack(fill_value=0).reindex(
        columns=list(OUTCOMES), fill_value=0)
    fm["n"] = fo.groupby("model_id").size()
    fm["cost_usd"] = fo.groupby("model_id").cost_usd.sum()
    fm = models[["model_id", "label", "release_date"]].merge(fm, left_on="model_id", right_index=True)
    fm.to_csv(WD / "results/forced_by_model.csv", index=False)
    print("\nasked again, all frontier models:", fo.outcome.value_counts(normalize=True).round(3).to_dict(),
          f"n = {len(fo)}, cost US${fo.cost_usd.sum():.2f}")
    print(by_group.round(3).to_string())
    print(fm.drop(columns="release_date").round(3).to_string())

# ------------------------------------------------------------------ figure
H = 140 if FORCED else 92  # figure height in mm
top = 48 if FORCED else 0  # extra space for panels c and d underneath
fig = plt.figure(figsize=(180 * MM, H * MM))
ax = fig.add_axes([0.08, (top + 27.6) / H, 0.52, 50.6 / H])
xs, x, prev = [], 0.0, None
for yr in by_model.year:
    if prev is not None and yr != prev:
        x += 0.8
    xs.append(x)
    x += 1
    prev = yr
xs = np.array(xs)
bottom = np.zeros(len(by_model))
for g, c in COLS.items():
    v = by_model[g].values / by_model.questions.values * 100
    ax.bar(xs, v, bottom=bottom, width=0.78, color=c, edgecolor="white", linewidth=0.5)
    bottom += v
ax.set_xlim(xs.min() - 0.7, xs.max() + 0.7)
ax.set_ylim(0, 75)
ax.set_ylabel("\"I don't know\" answers\n(% of 450 questions)")
ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
ax.set_axisbelow(True)
ax.set_xticks(xs)
ax.set_xticklabels(by_model.label, rotation=50, ha="right", rotation_mode="anchor", fontsize=6)
for lab, front in zip(ax.get_xticklabels(), by_model.frontier):
    if front:  # frontier models in bold
        lab.set_fontweight("bold")
ax.tick_params(axis="x", length=0, pad=2)
for yr in sorted(by_model.year.unique()):
    sel = xs[by_model.year.values == yr]
    ax.plot([sel.min() - 0.35, sel.max() + 0.35], [-0.36, -0.36], transform=ax.get_xaxis_transform(), color=INK,
            lw=0.6, clip_on=False)
    ax.text(sel.mean(), -0.385, str(yr), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7,
            fontweight="bold")
ax.text(-0.14, 1.03, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
ax.legend(handles=[Patch(color=c, label=NAMES[g]) for g, c in COLS.items()], loc="lower left",
          bbox_to_anchor=(0, 1.02), ncol=1, frameon=False, fontsize=6.3, handlelength=1.2, handleheight=0.9,
          labelspacing=0.3, borderaxespad=0)

ax2 = fig.add_axes([0.80, (top + 27.6) / H, 0.18, 50.6 / H])
ys = np.arange(len(by_task))
left = np.zeros(len(by_task))
for g, c in COLS.items():
    ax2.barh(ys, by_task[g].values, left=left, height=0.72, color=c, edgecolor="white", linewidth=0.5)
    left += by_task[g].values
ax2.set_yticks(ys)
ax2.set_yticklabels(by_task.index, fontsize=6.5)
ax2.set_ylim(len(ys) - 0.4, -0.6)
ax2.set_xlim(0, 400)
ax2.set_xticks([0, 100, 200, 300, 400])
ax2.set_xlabel("\"I don't know\" answers of\nthe 8 frontier models (n)")
ax2.grid(axis="x", color=GRID, lw=0.5, zorder=0)
ax2.set_axisbelow(True)
ax2.tick_params(axis="y", length=0)
ax2.text(-0.95, 1.04, "b", transform=ax2.transAxes, fontsize=9, fontweight="bold", va="bottom")
if FORCED:
    def outcome_bars(axx, table, labels, letter_x):
        ys = np.arange(len(table))
        left = np.zeros(len(table))
        for o, (name, c) in OUTCOMES.items():
            v = table[o].values * 100
            axx.barh(ys, v, left=left, height=0.7, color=c, edgecolor="white", linewidth=0.5, label=name)
            left += v
        axx.set_yticks(ys)
        axx.set_yticklabels(labels, fontsize=6.5)
        axx.set_ylim(len(ys) - 0.4, -0.6)
        axx.set_xlim(0, 100)
        axx.set_xlabel("Declined questions asked again (%)")
        axx.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        axx.set_axisbelow(True)
        axx.tick_params(axis="y", length=0)
        return axx

    ax3 = outcome_bars(fig.add_axes([0.2, 12 / H, 0.27, 30 / H]), by_group,
                       [f"{SHORT[g]} (n = {int(n):,})" for g, n in by_group.n.items()], -0.6)
    ax4 = outcome_bars(fig.add_axes([0.71, 12 / H, 0.27, 30 / H]), fm,
                       [f"{l} (n = {n})" for l, n in zip(fm.label, fm.n)], -0.45)
    fig.legend(handles=[Patch(color=c, label=name) for name, c in OUTCOMES.values()], loc="lower center",
               bbox_to_anchor=(0.5, 48 / H), ncol=4, frameon=False, fontsize=6.5, handlelength=1.2,
               handleheight=0.9, columnspacing=1.4, handletextpad=0.4, borderaxespad=0)
    fig.text(0.01, 43 / H, "c", fontsize=9, fontweight="bold", va="bottom")
    fig.text(0.52, 43 / H, "d", fontsize=9, fontweight="bold", va="bottom")
fig.savefig(WD / "figures/FigureS3.png")
fig.savefig(WD / "figures/FigureS3.pdf")
print("done")
