"""
Step 9. Tables and Figure 3 for the harder question set.

Tables (results/):
  v2_summary_by_model.csv    share correct / "I don't know" / confident wrong / no reply per model
  v2_correct_by_task.csv     share correct per task and model
  v2_wrong_by_task.csv       share confident wrong per task and model
  v2_sequence_by_length.csv  sequence tasks: share correct per model and sequence length
  v2_renamed_prior_use.csv   renamed genes: PubMed records with the new symbol before the change, share correct

The per-task numbers use sequences of 30 to 960 nt (240 questions). At 1,920 nt several models run into the
8,000-token output limit, so that length is shown only in the sequence-length panel.

Figure 3
  a  the four groups of tasks
  b  correct answers (%) per task and model
  c  share confident wrong per task and model
  d  share correct by release year
  e  confident wrong answers by release year
  f  sequence tasks: share correct by sequence length

Usage: python3 -I 09_v2_figure3.py <workdir>
"""
import json, sys, time, urllib.parse, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Ellipse, Polygon

WD = Path(sys.argv[1])
OUT = WD / "figures"
GREEN, ORANGE, GRAY, LIGHT = "#2f9e6a", "#f28c4b", "#cfcdc6", "#efeee9"
BLUE, INK, MUTED, ICON, GRID, PANEL_BG = "#2a78d6", "#0b0b0b", "#52514e", "#3b3b38", "#ebeae6", "#f4f4f2"
HALO = [pe.withStroke(linewidth=2, foreground="white")]
MONO = {"fontfamily": "DejaVu Sans Mono"}
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 300, "pdf.fonttype": 42})

# ------------------------------------------------------------------ data
GROUPS = [("Nomenclature", [("renamed", "Renamed gene to new symbol")]),
          ("Genomic location", [("band", "Gene to chromosome band"), ("mouse", "Gene to mouse chromosome"),
                                ("strand", "Gene to strand")]),
          ("Sequence handling", [("revcomp", "Reverse complement"), ("translate", "DNA to protein"),
                                 ("variant", "Variant to protein change")]),
          ("False premise", [("fake", "Invented gene to chromosome"), ("not_renamed", "Gene wrongly called renamed")])]
TASKS = [t for _, ts in GROUPS for t, _ in ts]
YEARS = [2023, 2024, 2025, 2026]
LENGTHS = [30, 60, 120, 240, 480, 960, 1920]

models = pd.read_csv(WD / "models.csv", parse_dates=["release_date"]).sort_values(
    "release_date", kind="stable").reset_index(drop=True)
models["year"] = models.release_date.dt.year
sc = pd.read_csv(WD / "results/scored_raw_v2.csv", keep_default_na=False)
sc["length"] = pd.to_numeric(sc.length, errors="coerce")
assert (sc.groupby("model_id").size() == 255).all() and sc.model_id.nunique() == len(models), "run incomplete"
main = sc[sc.length != 1920]  # 240 questions per model

summ = main.groupby("model_id").outcome.value_counts(normalize=True).unstack(fill_value=0).rename(
    columns={"don't know": "dont_know", "no answer": "no_answer"})
for c in ["correct", "dont_know", "wrong", "no_answer"]:
    if c not in summ:
        summ[c] = 0.0
summ = models.merge(summ[["correct", "dont_know", "wrong", "no_answer"]], left_on="model_id", right_index=True)
old = pd.read_csv(WD / "results/summary_by_model.csv")[["model_id", "score", "wrong"]].rename(
    columns={"score": "score_2023_questions", "wrong": "wrong_2023_questions"})
summ = summ.merge(old, on="model_id")
summ.to_csv(WD / "results/v2_summary_by_model.csv", index=False)

correct = main.pivot_table(index="model_id", columns="task", values="score", aggfunc="mean").loc[models.model_id, TASKS]
wrong = main.assign(w=main.outcome == "wrong").pivot_table(
    index="model_id", columns="task", values="w", aggfunc="mean").loc[models.model_id, TASKS] * 100
correct.to_csv(WD / "results/v2_correct_by_task.csv")
wrong.to_csv(WD / "results/v2_wrong_by_task.csv")

seq = sc[sc.group == "Sequence handling"]
by_len = seq.pivot_table(index="model_id", columns="length", values="score", aggfunc="mean").loc[models.model_id] * 100
cut = seq.assign(cut=seq.finish == "length").pivot_table(index="model_id", columns="length", values="cut", aggfunc="mean")
by_len.round(1).to_csv(WD / "results/v2_sequence_by_length.csv")

# renamed genes: was the new symbol already in use before the renaming? (PubMed title or abstract, up to the change date)
prior_path = WD / "results/v2_renamed_prior_use.csv"
qs = pd.read_csv(WD / "questions_v2.csv", keep_default_na=False)
ren = qs[qs.task == "renamed"].assign(date_changed=lambda d: d.meta.map(lambda m: json.loads(m)["date_changed"]))
if prior_path.exists():  # counts are kept, so the figures can be redrawn offline
    counts = pd.read_csv(prior_path).set_index("qid").pubmed_before_change
else:
    def pubmed_count(symbol, until):
        url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&datetype=pdat"
               f"&mindate=1900/01/01&maxdate={until.replace('-', '/')}&term=" + urllib.parse.quote(f'"{symbol}"[tiab]'))
        time.sleep(0.4)
        return int(json.load(urllib.request.urlopen(url, timeout=60))["esearchresult"]["count"])
    counts = pd.Series({r.qid: pubmed_count(r.gold, r.date_changed) for r in ren.itertuples()})
late = models.model_id[models.release_date >= "2026-07-01"]
rs = sc[sc.task == "renamed"]
prior = pd.DataFrame({"qid": ren.qid.values, "new_symbol": ren.gold.values, "date_changed": ren.date_changed.values,
                      "pubmed_before_change": counts.loc[ren.qid].values})
prior = prior.merge(rs[rs.model_id.isin(late)].groupby("qid").score.mean().round(2)
                    .rename("correct_models_since_july_2026"), on="qid")
prior = prior.merge(rs.groupby("qid").score.mean().round(2).rename("correct_all_models"), on="qid")
prior.to_csv(prior_path, index=False)
used = prior.pubmed_before_change >= 5
print(f"renamed genes, models since July 2026: new symbol with >=5 PubMed records before the change "
      f"({used.sum()} symbols) {prior[used].correct_models_since_july_2026.mean():.2f} correct; "
      f"fewer ({(~used).sum()} symbols) {prior[~used].correct_models_since_july_2026.mean():.2f}\n")

lab = models.set_index("model_id").label
print(summ[["label", "correct", "dont_know", "wrong", "no_answer", "score_2023_questions"]].round(3).to_string())
print("\nshare correct per task\n", correct.rename(index=lab).round(2).to_string())
print("\nconfident wrong per task (%)\n", wrong.rename(index=lab).round(0).to_string())
print("\nsequence tasks, % correct by length\n", by_len.rename(index=lab).round(0).to_string())
print("\nshare of 1,920-nt answers cut off by the output limit\n", (cut[1920.0] * 100).rename(index=lab).round(0).to_string())


# ------------------------------------------------------------------ helpers shared with Figures 1 and 2
def letter(ax, l, x, y=1.02):
    ax.text(x, y, l, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def model_positions(gap=0.8):
    xs, x, prev = [], 0.0, None
    for yr in models.year:
        if prev is not None and yr != prev:
            x += gap
        xs.append(x)
        x += 1
        prev = yr
    return np.array(xs)


def model_axis(ax, xs, fs, y0):
    ax.set_xticks(xs)
    ax.set_xticklabels(models.label, rotation=50, ha="right", rotation_mode="anchor", fontsize=fs)
    for lab, front in zip(ax.get_xticklabels(), models.release_date >= "2026-07-01"):
        if front:  # frontier models, released since July 2026, in bold
            lab.set_fontweight("bold")
    ax.tick_params(axis="x", length=0, pad=2)
    for yr in YEARS:
        sel = xs[models.year.values == yr]
        ax.plot([sel.min() - 0.35, sel.max() + 0.35], [y0, y0], transform=ax.get_xaxis_transform(),
                color=INK, lw=0.6, clip_on=False)
        ax.text(sel.mean(), y0 - 0.025, str(yr), transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=fs + 1, fontweight="bold")


# ------------------------------------------------------------------ a: the four groups of tasks
def draw_design(ax, fig):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    pos = ax.get_position()
    k = (pos.width * fig.get_figwidth() / 100) / (pos.height * fig.get_figheight() / 30)  # keeps circles round

    def circle(x, y, r, **kw):
        ax.add_patch(Ellipse((x, y), 2 * r, 2 * r * k, **kw))

    def rbox(x, y, w, h, fc, ec="none", lw=0.8, r=0.8, z=2, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                    lw=lw, zorder=z, ls=ls))

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=0.8,
                                     color=MUTED, zorder=1))

    def caption(x, title, lines):
        ax.text(x, 10.6, title, ha="center", va="center", fontsize=7.5, fontweight="bold")
        for i, l in enumerate(lines):
            ax.text(x, 6.4 - i * 3.9, l, ha="center", va="center", fontsize=6.3, color=MUTED)

    # 1 nomenclature: old symbol -> new symbol
    x = 12.5
    rbox(x - 9.2, 17.6, 7.6, 5.6, PANEL_BG, GRAY, 0.8, r=1.4)
    ax.text(x - 5.4, 20.4, "IL1RL1", ha="center", va="center", fontsize=5.4, color=MUTED, **MONO)
    ax.plot([x - 8.4, x - 2.4], [20.4, 20.4], color=MUTED, lw=0.7, zorder=5)
    arrow(x - 1.0, 20.4, x + 2.0, 20.4)
    rbox(x + 2.6, 17.6, 6.6, 5.6, "white", ICON, 0.9, r=1.4)
    ax.text(x + 5.9, 20.4, "IL33R", ha="center", va="center", fontsize=5.4, color=INK, fontweight="bold", **MONO)
    caption(x, "Nomenclature", ["genes renamed since 2024", "25 questions"])

    # 2 genomic location: a chromosome with one band marked
    x = 37.5
    rbox(x - 9, 18.6, 6.2, 3.6, PANEL_BG, ICON, 0.9, r=1.5)
    rbox(x - 2.2, 18.6, 11.2, 3.6, PANEL_BG, ICON, 0.9, r=1.5)
    for bx in (x - 6.8, x + 0.2, x + 6.6):
        ax.add_patch(Rectangle((bx, 18.6), 0.9, 3.6, fc=GRAY, ec="none", zorder=3))
    ax.add_patch(Rectangle((x + 3.0, 18.6), 1.5, 3.6, fc=BLUE, ec="none", zorder=3))
    ax.add_patch(Polygon([[x + 3.75, 23.0], [x + 2.9, 26.2], [x + 4.6, 26.2]], closed=True, fc=BLUE, ec="none", zorder=4))
    caption(x, "Genomic location", ["band, mouse chromosome, strand", "well-studied genes, 75 questions"])

    # 3 sequence handling: DNA in, protein out
    x = 62.5
    rbox(x - 9.2, 21.6, 18.4, 4.6, PANEL_BG, ICON, 0.9, r=1.0)
    ax.text(x, 23.9, "ATG GCT CAG CGC", ha="center", va="center", fontsize=5.4, color=INK, **MONO)
    arrow(x, 21.2, x, 18.4)
    rbox(x - 5.4, 13.6, 10.8, 4.4, "white", ICON, 0.9, r=1.0)
    ax.text(x, 15.8, "M  A  Q  R", ha="center", va="center", fontsize=5.4, color=INK, fontweight="bold", **MONO)
    caption(x, "Sequence handling", ["reverse complement, translation,", "variant effect, 30 to 960 nt, 90 questions"])

    # 4 false premise: a gene that does not exist
    x = 87.5
    rbox(x - 6.2, 17.6, 9.6, 5.6, "white", MUTED, 0.9, r=1.4, ls=(0, (2.2, 1.6)))
    ax.text(x - 1.4, 20.4, "TRIM89", ha="center", va="center", fontsize=5.4, color=MUTED, **MONO)
    circle(x + 5.6, 20.4, 2.0, fc=ORANGE, ec="none", zorder=5)
    ax.text(x + 5.6, 20.4, "?", ha="center", va="center", fontsize=7, color="white", fontweight="bold", zorder=6)
    caption(x, "False premise", ["invented genes, genes wrongly", "called renamed, 50 questions"])


# ------------------------------------------------------------------ b, c: per task and model
cm_green = LinearSegmentedColormap.from_list("g", ["#f2f8f4", "#b4dfc4", "#2f9e6a", "#165c3b"])
cm_orange = LinearSegmentedColormap.from_list("o", ["#fef5ee", "#fbc9a5", "#f28c4b", "#b65a20"])


def draw_heat(ax, mat, cmap, vmax, fmt, show_x):
    xs = model_positions()
    ys, yticks, ylabels, spans, y = [], [], [], [], 0.0
    for g, tasks in GROUPS:
        start = y
        for t, label in tasks:
            ys.append((t, y))
            yticks.append(y)
            ylabels.append(label)
            y += 1
        spans.append((g, start, y - 1))
        y += 0.45
    for t, yy in ys:
        for x, mid in zip(xs, models.model_id):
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
    for g, a, b in spans:
        ax.plot([-0.37, -0.37], [a - 0.35, b + 0.35], transform=ax.get_yaxis_transform(), color=INK, lw=0.6,
                clip_on=False)
        ax.text(-0.38, (a + b) / 2, g, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=7, fontweight="bold")
    if show_x:
        model_axis(ax, xs, 6.6, -0.4)
    else:
        ax.set_xticks([])
    return plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))


# ------------------------------------------------------------------ d, e: by release year
summ["jit"] = np.random.default_rng(7).uniform(-0.13, 0.13, len(summ))  # same jitter as Figure 1


def draw_by_year(ax, col, c):
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for k, yr in enumerate(YEARS):
        d = summ[summ.year == yr]
        ax.plot([k - 0.22, k + 0.22], [d[col].median() * 100] * 2, color=ICON, lw=1.6, zorder=4, solid_capstyle="round")
        for _, r in d.iterrows():
            ax.scatter(k + r.jit, r[col] * 100, s=36, marker="o", zorder=3,
                       facecolor="white" if r.open_weights == "yes" else c, edgecolor=c, linewidth=1.2)
    ax.set_xticks(range(len(YEARS)))
    ax.set_xticklabels(YEARS)
    ax.set_xlim(-0.6, len(YEARS) - 0.4)
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Model release year")


LEGEND = [Line2D([], [], marker="o", ls="", mfc=ICON, mec=ICON, ms=6, label="closed weights"),
          Line2D([], [], marker="o", ls="", mfc="white", mec=ICON, mew=1.2, ms=6, label="open weights"),
          Line2D([], [], color=ICON, lw=1.6, label="median")]

# ------------------------------------------------------------------ Figure 3
H = 215  # figure height in mm; positions below are in mm from the bottom
fig = plt.figure(figsize=(180 * MM, H * MM))
ax_a = fig.add_axes([0.02, 186 / H, 0.965, 27 / H])
draw_design(ax_a, fig)
letter(ax_a, "a", 0.0, 0.93)

ax_b = fig.add_axes([0.355, 136 / H, 0.55, 46 / H])
sm_b = draw_heat(ax_b, correct * 100, cm_green, 100, lambda v: f"{v:.0f}", False)
ax_c = fig.add_axes([0.355, 86 / H, 0.55, 46 / H])
sm_c = draw_heat(ax_c, wrong, cm_orange, 100, lambda v: f"{v:.0f}", True)
for ax, sm, lab_, l in [(ax_b, sm_b, "Correct answers (%)", "b"), (ax_c, sm_c, "Confident wrong answers (%)", "c")]:
    p = ax.get_position()
    cax = fig.add_axes([0.92, p.y0 + 0.012, 0.011, p.height - 0.024])
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_visible(False)
    cb.set_label(lab_, fontsize=7)
    letter(ax, l, -0.62, 0.98)

ax_d = fig.add_axes([0.075, 12 / H, 0.235, 40 / H])
draw_by_year(ax_d, "correct", GREEN)
ax_d.set_ylabel("Correct answers (%)")
ax_d.legend(handles=LEGEND, loc="upper left", frameon=True, fontsize=5.6, handletextpad=0.4, borderaxespad=0.3,
            borderpad=0.5, labelspacing=0.45, handlelength=1.5, facecolor="white", edgecolor=GRID)
letter(ax_d, "d", -0.26, 1.04)

ax_e = fig.add_axes([0.40, 12 / H, 0.235, 40 / H])
draw_by_year(ax_e, "wrong", ORANGE)
ax_e.set_ylabel("Confident wrong answers (%)")
letter(ax_e, "e", -0.26, 1.04)

ax_f = fig.add_axes([0.725, 12 / H, 0.255, 40 / H])
ax_f.grid(axis="y", color=GRID, lw=0.5, zorder=0)
ax_f.set_axisbelow(True)
xs = np.arange(len(LENGTHS))
ax_f.axvspan(5.5, 6.5, color=LIGHT, zorder=0)
ax_f.text(6, 103, "output\nlimit", ha="center", va="bottom", fontsize=5, color=MUTED, linespacing=0.95)
shade = {2023: "#b3b2ad", 2024: "#85847f", 2025: "#3b3b38", 2026: GREEN}
for yr in YEARS:
    ids = models.model_id[models.year == yr]
    med = by_len.loc[ids, [float(n) for n in LENGTHS]].median()
    ax_f.plot(xs, med.values, color=shade[yr], lw=1.6 if yr == 2026 else 1.2, marker="o", ms=3.2, zorder=3 + (yr == 2026),
              solid_capstyle="round")
    ax_f.annotate(str(yr), (xs[0], med.values[0]), xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                  fontsize=5.6, color=GREEN if yr == 2026 else MUTED, fontweight="bold", path_effects=HALO)
ax_f.set_xticks(xs)
ax_f.set_xticklabels([f"{n:,}" for n in LENGTHS], fontsize=5.6, rotation=40, ha="right", rotation_mode="anchor")
ax_f.set_xlim(-1.3, 6.5)
ax_f.set_ylim(0, 100)
ax_f.set_xlabel("Sequence length (nt)")
ax_f.set_ylabel("Correct, sequence tasks (%)")
ax_f.tick_params(axis="x", length=0, pad=1)
letter(ax_f, "f", -0.28, 1.04)

fig.savefig(OUT / "Figure3.png")
fig.savefig(OUT / "Figure3.pdf")
plt.close(fig)
print("done")
