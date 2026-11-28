"""
Step 5. Figure 1, Supplementary Figure 1, Figure 2 and the 16:9 image for the post.

Figure 1
  a  study design
  b  what each model does with the 450 published questions (one column per model, by release date)
  c  confident wrong answers by release date, with the trend fitted in 04_analyze.py (results/trend_curve.csv)
Supplementary Figure 1
  a  confident wrong answers by release year
  b  GeneTuring score (%) by release year
  c  published vs new questions (memorization check)
Figure 2
  a  task score (%) per task and model
  b  confident wrong answers per task and model

Colours: green = correct, orange = confident wrong, gray = "I don't know".
Usage: python3 -I 05_figure1.py <workdir>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
from adjustText import adjust_text
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyBboxPatch, FancyArrowPatch, Rectangle, Ellipse

WD = Path(sys.argv[1])
OUT = WD / "figures"
GREEN, ORANGE, GRAY, LIGHT = "#2f9e6a", "#f28c4b", "#cfcdc6", "#efeee9"
BLUE, INK, MUTED, ICON, GRID, PANEL_BG = "#2a78d6", "#0b0b0b", "#52514e", "#3b3b38", "#ebeae6", "#f4f4f2"
BAND = "#b9b8b3"  # 95% band of the trend and label connectors
HALO = [pe.withStroke(linewidth=2, foreground="white")]
SYM = {"fontfamily": "DejaVu Sans"}  # has the check and cross glyphs
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 300, "pdf.fonttype": 42})

summ = pd.read_csv(WD / "results/summary_by_model.csv", parse_dates=["release_date"]).sort_values(
    "release_date", kind="stable").reset_index(drop=True)
summ["year"] = summ.release_date.dt.year
ANCHOR = "openai/gpt-3.5-turbo-0613"  # 2023 reproduction: used for the reference line only, not highlighted
A_val = summ.loc[summ.model_id == ANCHOR, "wrong"].iloc[0] * 100
A_hi = summ.loc[summ.model_id == ANCHOR, "wrong_hi"].iloc[0] * 100
trend = pd.read_csv(WD / "results/trend_curve.csv", parse_dates=["date"])  # fitted in 04_analyze.py
YEARS = [2023, 2024, 2025, 2026]
N_MODELS = len(summ)


def letter(ax, l, x, y=1.02):
    ax.text(x, y, l, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def is_open(r):
    return r.open_weights == "yes"


def model_positions(gap=0.8):
    """x position of each model, with a gap between release years."""
    xs, x, prev = [], 0.0, None
    for yr in summ.year:
        if prev is not None and yr != prev:
            x += gap
        xs.append(x)
        x += 1
        prev = yr
    return np.array(xs)


def model_axis(ax, xs, fs, y0):
    """Rotated model names and year brackets underneath."""
    ax.set_xticks(xs)
    ax.set_xticklabels(summ.label, rotation=50, ha="right", rotation_mode="anchor", fontsize=fs)
    for lab, front in zip(ax.get_xticklabels(), summ.release_date >= "2026-07-01"):
        if front:  # frontier models, released since July 2026, in bold
            lab.set_fontweight("bold")
    ax.tick_params(axis="x", length=0, pad=2)
    for yr in YEARS:
        sel = xs[summ.year.values == yr]
        ax.plot([sel.min() - 0.35, sel.max() + 0.35], [y0, y0], transform=ax.get_xaxis_transform(),
                color=INK, lw=0.6, clip_on=False)
        ax.text(sel.mean(), y0 - 0.025, str(yr), transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=fs + 1, fontweight="bold")


# ------------------------------------------------------------------ study design (icons, little text)
def draw_design(ax, fig):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    pos = ax.get_position()
    k = (pos.width * fig.get_figwidth() / 100) / (pos.height * fig.get_figheight() / 30)  # keeps circles round

    def circle(x, y, r, **kw):
        ax.add_patch(Ellipse((x, y), 2 * r, 2 * r * k, **kw))

    def rbox(x, y, w, h, fc, ec="none", lw=0.8, r=0.8, z=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                    lw=lw, zorder=z))

    def arrow(x0, x1, y=20.6):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8, lw=0.9,
                                     color=MUTED, zorder=1))

    def caption(x, title, lines):
        ax.text(x, 10.6, title, ha="center", va="center", fontsize=7, fontweight="bold")
        for i, l in enumerate(lines):
            ax.text(x, 6.8 - i * 3.3, l, ha="center", va="center", fontsize=5.9, color=MUTED)

    # 1 questions: two sheets with a question mark
    x = 11
    rbox(x - 4.6, 15.6, 6.4, 11.0, "white", ICON, 0.8, z=2)
    rbox(x - 2.0, 14.2, 6.4, 11.0, PANEL_BG, ICON, 0.8, z=3)
    for i in range(3):
        ax.plot([x - 0.8, x + 3.2], [22.6 - i * 2.4, 22.6 - i * 2.4], color=ICON, lw=0.8, zorder=4,
                solid_capstyle="round")
    circle(x + 4.4, 15.2, 2.0, fc=ICON, ec="white", lw=0.8, zorder=5)
    ax.text(x + 4.4, 15.2, "?", ha="center", va="center", fontsize=7, color="white", fontweight="bold", zorder=6)
    caption(x, "Questions", ["450 published (GeneTuring, 2023)", "150 new (NCBI Gene, dbSNP)"])
    arrow(21, 27)

    # 2 models: a chip
    x = 36.5
    w = 7.0
    h = w * k
    yc = 20.6
    for i in range(4):
        off = -w / 2 + (i + 0.5) * w / 4
        offy = -h / 2 + (i + 0.5) * h / 4
        for xx, yy in [((x + off, x + off), (yc + h / 2, yc + h / 2 + 1.6)),
                       ((x + off, x + off), (yc - h / 2, yc - h / 2 - 1.6)),
                       ((x - w / 2, x - w / 2 - 1.1), (yc + offy, yc + offy)),
                       ((x + w / 2, x + w / 2 + 1.1), (yc + offy, yc + offy))]:
            ax.plot(xx, yy, color=ICON, lw=0.8, zorder=2, solid_capstyle="round")
    rbox(x - w / 2, yc - h / 2, w, h, PANEL_BG, ICON, 0.9, r=0.6, z=3)
    ax.text(x, yc, "LLM", ha="center", va="center", fontsize=6.5, fontweight="bold", color=ICON, zorder=4)
    caption(x, f"{N_MODELS} models", ["June 2023 to Nov 2026", "same prompt, no web search"])
    arrow(46, 52)

    # 3 scoring: clipboard with checks
    x = 61.5
    rbox(x - 3.8, 14.0, 7.6, 12.4, PANEL_BG, ICON, 0.9, z=2)
    rbox(x - 1.7, 25.3, 3.4, 1.9, ICON, z=3, r=0.4)
    for i, (sym, c) in enumerate([("✓", GREEN), ("✓", GREEN), ("✗", ORANGE)]):
        yy = 22.6 - i * 3.0
        ax.text(x - 1.9, yy, sym, ha="center", va="center", fontsize=6.5, color=c, fontweight="bold", zorder=4, **SYM)
        ax.plot([x - 0.4, x + 2.4], [yy, yy], color=ICON, lw=0.8, zorder=4, solid_capstyle="round")
    caption(x, "Scoring", ["GeneGPT rules", "checked on sampled replies"])
    arrow(71, 77)

    # 4 outcome per answer
    for xx, c, sym, lab in [(81, GREEN, "✓", "correct"), (89, GRAY, "?", "\"I don't\nknow\""),
                            (97, ORANGE, "✗", "confident\nwrong")]:
        circle(xx, 21.6, 2.7, fc=c, ec="none", zorder=3)
        ax.text(xx, 21.6, sym, ha="center", va="center", fontsize=8, color="white", fontweight="bold", zorder=4,
                **(SYM if sym != "?" else {}))
        ax.text(xx, 16.9, lab, ha="center", va="top", fontsize=5.8, color=INK, linespacing=1.1)
    caption(89, "Outcome per answer", [])


# ------------------------------------------------------------------ one column per model
def draw_columns(ax, big=False, labels=False):
    fs = 8.5 if big else 5.6
    xs = model_positions()
    layers = [("wrong", "confident wrong", ORANGE), ("dont_know", "\"I don't know\"", GRAY),
              ("no_answer", "no reply", LIGHT), ("correct", "correct", GREEN)]
    bottom = np.zeros(len(summ))
    for col, name, c in layers:
        v = summ[col].values * 100
        ax.bar(xs, v, bottom=bottom, width=0.78, color=c, edgecolor="white", linewidth=0.5, label=name)
        bottom += v
    for i, r in summ.iterrows() if labels else []:  # confident-wrong share, only on the post image
        if r.model_id in (ANCHOR, "meta-llama/llama-3.1-70b-instruct", "anthropic/claude-opus-4.6",
                          "google/gemini-4-carbon"):
            v = r.wrong * 100
            txt = f"{v:.0f}%" if v >= 1 else f"{v:.1f}%"
            ax.text(xs[i], v / 2 if v > 8 else v + 1.5, txt, ha="center", va="center" if v > 8 else "bottom",
                    fontsize=fs, color="white" if v > 8 else INK, fontweight="bold")
    ax.set_xlim(xs.min() - 0.7, xs.max() + 0.7)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Share of 450 questions (%)", fontsize=fs + 1)
    ax.tick_params(axis="y", labelsize=fs)
    ax.spines["bottom"].set_visible(False)
    model_axis(ax, xs, fs, -0.29 if big else -0.335)
    h = [Patch(color=c, label=n) for _, n, c in layers]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=fs + 1.6,
              handlelength=1.3, handleheight=1.0, columnspacing=1.6, handletextpad=0.5)


# ------------------------------------------------------------------ by release year
def spread(n, width=0.5):
    return np.zeros(1) if n == 1 else np.linspace(-width / 2, width / 2, n)


# random horizontal jitter, fixed seed, same position for a model in Supplementary Figure 1a and 1b
summ["jit"] = np.random.default_rng(7).uniform(-0.13, 0.13, len(summ))


def draw_by_year(ax, col, scale, c):
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for k, yr in enumerate(YEARS):
        d = summ[summ.year == yr]
        ax.plot([k - 0.22, k + 0.22], [d[col].median() * scale] * 2, color=ICON, lw=1.6, zorder=4,
                solid_capstyle="round")
        for _, r in d.iterrows():
            ax.scatter(k + r.jit, r[col] * scale, s=36, marker="o", zorder=3,
                       facecolor="white" if is_open(r) else c, edgecolor=c, linewidth=1.2)
    ax.set_xticks(range(len(YEARS)))
    ax.set_xticklabels(YEARS)
    ax.set_xlim(-0.6, len(YEARS) - 0.4)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Model release year")


# ------------------------------------------------------------------ trend by release date
def draw_trend(ax, fs=6.0):
    """Confident wrong answers of each model by release date, with the fitted trend and its 95% band."""
    xmin, xmax = pd.Timestamp("2023-03-01"), pd.Timestamp("2027-03-31")
    ax.axhline(A_val, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)      # level of the 2023 reproduction
    ax.axhline(A_val / 5, color=MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=1)  # a fifth of that level
    ax.axhline(0, color=INK, lw=0.6, zorder=1)
    ax.fill_between(trend.date, trend.band_lo, trend.band_hi, color=BAND, alpha=0.35, lw=0, zorder=1)
    ax.plot(trend.date, trend.fitted, color=MUTED, lw=1.1, zorder=2)
    texts = []
    for r in summ.itertuples():  # every model drawn the same way; the 2023 reproduction is not highlighted
        ax.vlines(r.release_date, r.wrong_lo * 100, r.wrong_hi * 100, color=ORANGE, lw=0.6, alpha=0.6, zorder=3)
        ax.scatter(r.release_date, r.wrong * 100, marker="o", s=24, zorder=4,
                   facecolor="white" if r.open_weights == "yes" else ORANGE, edgecolor=ORANGE, linewidth=1.1)
        texts.append(ax.text(r.release_date, r.wrong * 100, r.label, fontsize=fs, path_effects=HALO, color=INK,
                             zorder=5, fontweight="bold" if r.release_date >= pd.Timestamp("2026-07-01") else "normal"))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-6, max(A_hi, summ.wrong.max() * 100) * 1.18)
    ax.text(xmin + pd.Timedelta(days=12), A_val / 5, "a fifth of the 2023 level", ha="left", va="bottom",
            fontsize=fs, color=MUTED, path_effects=HALO)
    ax.set_ylabel("Confident wrong answers (%)")
    ax.set_xlabel("Model release date")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    np.random.seed(1)  # a fixed seed and a fixed number of steps give the same label positions on every run
    adjust_text(texts, ax=ax, expand=(1.15, 1.4), iter_lim=500, arrowprops=dict(arrowstyle="-", color=BAND, lw=0.4))
    handles = [Line2D([], [], marker="o", ls="", mfc=ORANGE, mec=ORANGE, ms=5, label="closed weights"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=ORANGE, mew=1.1, ms=5, label="open weights"),
               Line2D([], [], color=MUTED, lw=1.2, label=f"{trend.form.iloc[0]} trend with 95% band")]
    ax.legend(handles=handles, loc="upper center", frameon=False, ncol=3, fontsize=6.3, bbox_to_anchor=(0.5, 1.0),
              columnspacing=1.4, handletextpad=0.4)


# ------------------------------------------------------------------ published vs new questions
def draw_new_vs_published(ax):
    ax.grid(color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.plot([0, 60], [0, 60], color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(57, 58.5, "same score", fontsize=5.3, color=MUTED, ha="right", va="bottom", rotation=45,
            rotation_mode="anchor", transform_rotates_text=True)
    for _, r in summ.iterrows():
        ax.scatter(r.score_original_shared * 100, r.score_fresh * 100, s=36, marker="o", zorder=3,
                   facecolor="white" if is_open(r) else GREEN, edgecolor=GREEN, linewidth=1.2)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 60)
    ax.set_xlabel("Score, published questions (%)")
    ax.set_ylabel("Score, new NCBI questions (%)")
    leg = ax.legend(handles=LEGEND, loc="upper left", frameon=True, fontsize=6.3, handletextpad=0.4,
                    borderaxespad=0.3, borderpad=0.5, labelspacing=0.5, handlelength=1.6)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor(GRID)
    leg.get_frame().set_linewidth(0.6)


LEGEND = [Line2D([], [], marker="o", ls="", mfc=ICON, mec=ICON, ms=6, label="closed weights"),
          Line2D([], [], marker="o", ls="", mfc="white", mec=ICON, mew=1.2, ms=6, label="open weights"),
          Line2D([], [], color=ICON, lw=1.6, label="median (a, b)")]

# ------------------------------------------------------------------ Figure 1
H = 208  # figure height in mm; positions below are in mm from the bottom
fig = plt.figure(figsize=(180 * MM, H * MM))
ax_a = fig.add_axes([0.02, 168 / H, 0.965, 37 / H])
draw_design(ax_a, fig)
letter(ax_a, "a", 0.0, 1.0)

ax_b = fig.add_axes([0.075, 109 / H, 0.91, 48 / H])
draw_columns(ax_b)
letter(ax_b, "b", -0.06, 1.07)

ax_c = fig.add_axes([0.075, 12 / H, 0.91, 68 / H])
draw_trend(ax_c)
letter(ax_c, "c", -0.06, 1.02)
fig.savefig(OUT / "Figure1.png")
fig.savefig(OUT / "Figure1.pdf")
plt.close(fig)

# ------------------------------------------------------------------ Supplementary Figure 1: by release year, new questions
H = 64
fig = plt.figure(figsize=(180 * MM, H * MM))
ax_a = fig.add_axes([0.075, 12 / H, 0.24, 46 / H])
draw_by_year(ax_a, "wrong", 100, ORANGE)
ax_a.axhline(A_val / 5, color=MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
ax_a.text(-0.55, A_val / 5 + 1, "a fifth of the 2023 level", fontsize=5.3, color=MUTED, va="bottom")
ax_a.set_ylim(0, 65)
ax_a.set_ylabel("Confident wrong answers (%)")
letter(ax_a, "a", -0.24, 1.03)

ax_b = fig.add_axes([0.41, 12 / H, 0.24, 46 / H])
draw_by_year(ax_b, "score", 100, GREEN)
ax_b.set_ylim(0, 100)
ax_b.set_ylabel("GeneTuring score (%)")
letter(ax_b, "b", -0.24, 1.03)

ax_c = fig.add_axes([0.745, 12 / H, 0.235, 46 / H])
draw_new_vs_published(ax_c)
letter(ax_c, "c", -0.3, 1.03)
fig.savefig(OUT / "FigureS1.png")
fig.savefig(OUT / "FigureS1.pdf")
plt.close(fig)

# ------------------------------------------------------------------ Figure 2: per task
GROUPS = [("Nomenclature", ["Gene alias", "Ensembl ID to symbol"]),
          ("Genomic location", ["Gene to chromosome", "SNP to chromosome", "SNP to gene"]),
          ("Function", ["Disease to genes", "Protein-coding or not"]),
          ("Sequence", ["DNA to species", "DNA to human genome"])]
score = pd.read_csv(WD / "results/score_by_task.csv", index_col=0) * 100
wrong = pd.read_csv(WD / "results/wrong_by_task.csv", index_col=0) * 100
cm_green = LinearSegmentedColormap.from_list("g", ["#f2f8f4", "#b4dfc4", "#2f9e6a", "#165c3b"])
cm_orange = LinearSegmentedColormap.from_list("o", ["#fef5ee", "#fbc9a5", "#f28c4b", "#b65a20"])


def draw_heat(ax, mat, cmap, vmax, fmt, show_x):
    xs = model_positions()
    ys, yticks, ylabels, group_spans, y = [], [], [], [], 0.0
    for g, tasks in GROUPS:
        start = y
        for t in tasks:
            ys.append((t, y))
            yticks.append(y)
            ylabels.append(t)
            y += 1
        group_spans.append((g, start, y - 1))
        y += 0.45
    for t, yy in ys:
        for x, mid in zip(xs, summ.model_id):
            v = mat.loc[mid, t]
            ax.add_patch(Rectangle((x - 0.45, yy - 0.45), 0.9, 0.9, fc=cmap(v / vmax), ec="none"))
            ax.text(x, yy, fmt(v), ha="center", va="center", fontsize=5.2 if len(fmt(v)) > 2 else 6,
                    color="white" if v > 0.55 * vmax else INK)
    ax.set_xlim(xs.min() - 0.7, xs.max() + 0.7)
    ax.set_ylim(y - 0.45 + 0.1, -0.7)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.tick_params(axis="y", length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for g, a, b in group_spans:  # task groups on the left, with a thin bracket
        ax.plot([-0.265, -0.265], [a - 0.35, b + 0.35], transform=ax.get_yaxis_transform(), color=INK, lw=0.6,
                clip_on=False)
        ax.text(-0.275, (a + b) / 2, g, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=7, fontweight="bold")
    if show_x:
        model_axis(ax, xs, 6.6, -0.31)
    else:
        ax.set_xticks([])
    return plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))


fig = plt.figure(figsize=(180 * MM, 155 * MM))
ax1 = fig.add_axes([0.31, 0.6, 0.61, 0.37])
sm1 = draw_heat(ax1, score, cm_green, 100, lambda v: f"{v:.0f}", False)
ax2 = fig.add_axes([0.31, 0.19, 0.61, 0.37])
sm2 = draw_heat(ax2, wrong, cm_orange, 100, lambda v: f"{v:.0f}", True)
for ax, sm, lab, l in [(ax1, sm1, "Task score (%)", "a"), (ax2, sm2, "Confident wrong answers (%)", "b")]:
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_visible(False)
    cb.set_label(lab, fontsize=7)
    letter(ax, l, -0.49, 1.0)
fig.savefig(OUT / "Figure2.png")
fig.savefig(OUT / "Figure2.pdf")
plt.close(fig)

# ------------------------------------------------------------------ 16:9 image for the post
fig, ax = plt.subplots(figsize=(12.8, 7.2))
fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.25)
draw_columns(ax, big=True, labels=True)
fig.text(0.065, 0.945, "Recent large language models abstain on genomics questions they cannot answer",
         fontsize=16.5, fontweight="bold", color=INK)
fig.text(0.065, 0.9, f"What {N_MODELS} models did with the same 450 GeneTuring questions from 2023 (no web search). "
         "Confident wrong answers fell from 46% to 15% or less since mid-2026.", fontsize=10.5, color=MUTED)
fig.text(0.985, 0.015, "Ruslan Rust, USC", fontsize=9, color=MUTED, ha="right")
fig.savefig(OUT / "social_post.png", dpi=150)
plt.close(fig)
print("done")
