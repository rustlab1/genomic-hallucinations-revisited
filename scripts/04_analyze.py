"""
Step 4. Summaries, trend fit and figures.

Main readout ("confident wrong answers"): share of the 450 original GeneTuring questions a model
answers with a wrong answer instead of a correct one or "I don't know". This is the
hallucination the 2023 paper described.

Shelf-life logic follows Zou and colleagues (llm-claims-shelf-life): the claim is alive while
models stay inside the 95% interval of the 2023 reproduction (GPT-3.5 Turbo), and expired once a
model falls to a fifth of that value or less. A trend (constant, linear, exponential or logistic,
chosen by AICc) is fitted against release date, with a 500x bootstrap band.

Usage: python3 -I 04_analyze.py <workdir> [scored file name]
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit
from adjustText import adjust_text
import matplotlib.patheffects as pe
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]

warnings.filterwarnings("ignore")
WD = Path(sys.argv[1])
SCORED = sys.argv[2] if len(sys.argv) > 2 else "scored_raw.csv"
OUT = WD / "figures"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(1)

# ------------------------------------------------------------------ style
BLUE, ORANGE, GRAY, INK, MUTED = "#2a78d6", "#f28c4b", "#b9b8b3", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 300, "pdf.fonttype": 42})
MM = 1 / 25.4


def panel_letter(ax, letter, x=-0.09, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


# ------------------------------------------------------------------ data
models = pd.read_csv(WD / "models.csv", parse_dates=["release_date"])
sc = pd.read_csv(WD / "results" / SCORED, keep_default_na=False)
sc = sc.merge(models, on="model_id")
# drop a model only if the API failed for most of its questions (reported, not hidden)
fail = sc.groupby("model_id").error.apply(lambda e: (e != "").mean())
dropped = fail[fail > 0.2].index.tolist()
sc = sc[~sc.model_id.isin(dropped)]
models = models[models.model_id.isin(sc.model_id.unique())].sort_values("release_date").reset_index(drop=True)
ANCHOR = "openai/gpt-3.5-turbo-0613"

orig = sc[sc.set == "original"]
TASK_ORDER = ["Gene alias", "Ensembl ID to symbol", "Gene to chromosome", "SNP to chromosome",
              "SNP to gene", "Disease to genes", "Protein-coding or not", "DNA to species",
              "DNA to human genome"]


def summarize(df):
    """GeneTuring overall score (mean of task means) and outcome shares."""
    task_means = df.groupby("task_label").score.mean()
    oc = df.outcome.value_counts(normalize=True)
    return pd.Series({"score": task_means.mean(), "wrong": oc.get("wrong", 0),
                      "dont_know": oc.get("don't know", 0), "correct": oc.get("correct", 0),
                      "no_answer": oc.get("no answer", 0)})


def boot_ci(df, n=500):
    """95% interval by resampling questions within each task."""
    groups = [g for _, g in df.groupby("task_label")]
    res = []
    for _ in range(n):
        smp = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))) for g in groups])
        res.append(summarize(smp))
    res = pd.DataFrame(res)
    return res.quantile(0.025), res.quantile(0.975)


rows = []
for m in models.itertuples():
    d = orig[orig.model_id == m.model_id]
    s = summarize(d)
    lo, hi = boot_ci(d, n=300)
    fr = sc[(sc.model_id == m.model_id) & (sc.set == "fresh")]
    shared = d[d.task.isin(fr.task.unique())]
    rows.append({"model_id": m.model_id, "label": m.label, "developer": m.developer,
                 "release_date": m.release_date, "open_weights": m.open_weights,
                 **s.to_dict(), "wrong_lo": lo["wrong"], "wrong_hi": hi["wrong"],
                 "score_lo": lo["score"], "score_hi": hi["score"],
                 "score_original_shared": shared.groupby("task_label").score.mean().mean(),
                 "score_fresh": fr.groupby("task_label").score.mean().mean() if len(fr) else np.nan,
                 "wrong_fresh": (fr.outcome == "wrong").mean() if len(fr) else np.nan,
                 "n_answers": len(d), "cost_usd": sc[sc.model_id == m.model_id].cost_usd.replace("", 0).astype(float).sum()})
summ = pd.DataFrame(rows)

# ------------------------------------------------------------------ trend fit (wrong answers vs time)
t0 = summ.loc[summ.model_id == ANCHOR, "release_date"].iloc[0]
summ["years"] = (summ.release_date - t0).dt.days / 365.25
x, y = summ.years.values, summ.wrong.values * 100
anchor = summ[summ.model_id == ANCHOR].iloc[0]
A_val, A_lo, A_hi = anchor.wrong * 100, anchor.wrong_lo * 100, anchor.wrong_hi * 100
EXPIRE = 0.2 * A_val  # a fifth of the 2023 effect

FORMS = {  # all forms pass through the 2023 reproduction at its release date (t = 0)
    "constant": (lambda t, d: np.full_like(t, A_val, dtype=float) + 0 * d, [0.0]),
    "linear": (lambda t, b: A_val + b * t, [-10]),
    "exponential": (lambda t, k: A_val * np.exp(-k * t), [0.5]),
    "logistic": (lambda t, k, m: A_val * (1 + np.exp(-k * m)) / (1 + np.exp(k * (t - m))), [2, 2]),
}


def fit(form, xx, yy):
    f, p0 = FORMS[form]
    if form == "constant":
        p = np.array([0.0])
    else:
        p, _ = curve_fit(f, xx, yy, p0=p0, maxfev=20000)
    rss = np.sum((yy - f(xx, *p)) ** 2)
    n, k = len(xx), (0 if form == "constant" else len(p)) + 1
    aicc = n * np.log(rss / n + 1e-12) + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1)
    return p, aicc


fits = {}
for form in FORMS:
    try:
        fits[form] = fit(form, x, y)
    except Exception:
        pass
best = min(fits, key=lambda f: fits[f][1])
f_best, p_best = FORMS[best][0], fits[best][0]
grid = np.linspace(0, x.max() + 0.25, 300)
curves = []
anchor_idx = int(np.where(summ.model_id.values == ANCHOR)[0][0])
for _ in range(500):  # resample models; the 2023 reproduction always stays in as the anchor
    idx = np.append(rng.integers(0, len(x), len(x) - 1), anchor_idx)
    try:
        p, _ = fit(best, x[idx], y[idx])
        curves.append(np.clip(FORMS[best][0](grid, *p), -5, 120))
    except Exception:
        pass
band_lo, band_hi = np.percentile(curves, [2.5, 97.5], axis=0)
fitted = f_best(grid, *p_best)
cross = grid[np.argmax(fitted <= EXPIRE)] if (fitted <= EXPIRE).any() else np.nan
expiry_date = t0 + pd.Timedelta(days=cross * 365.25) if not np.isnan(cross) else None
grid_dates = [t0 + pd.Timedelta(days=g * 365.25) for g in grid]

latest = summ.iloc[-1]
e_latest = f_best(np.array([x.max()]), *p_best)[0] / A_val
verdict = "expired" if e_latest <= 0.2 else ("weakened" if e_latest < 0.8 else "persists")

# published 2023 scores (Hou and Ji 2023, as tabulated by Jin et al. 2024, Table 2)
published = pd.DataFrame([
    ("GPT-3 (text-davinci-003)", "2022-11-28", 0.16),
    ("ChatGPT (Jan 2023)", "2023-01-30", 0.12),
    ("New Bing (web search)", "2023-02-07", 0.44)], columns=["label", "date", "score"])
published["date"] = pd.to_datetime(published.date)
GENEGPT = 0.83  # Codex plus NCBI tools, 2023


# ------------------------------------------------------------------ panel a: shelf life
def draw_shelf_life(ax, big=False):
    fs = 9 if big else 6
    xmin, xmax = pd.Timestamp("2023-03-01"), pd.Timestamp("2027-03-31")
    ax.axhline(A_val, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.axhline(EXPIRE, color=MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    ax.axhline(0, color=INK, lw=0.6, zorder=1)
    ax.fill_between(grid_dates, band_lo, band_hi, color=GRAY, alpha=0.35, lw=0, zorder=1)
    ax.plot(grid_dates, fitted, color=MUTED, lw=1.4 if big else 1.1, zorder=2)
    texts = []
    for r in summ.itertuples():  # every model drawn the same way; the 2023 reproduction is not highlighted
        ax.vlines(r.release_date, r.wrong_lo * 100, r.wrong_hi * 100, color=ORANGE, lw=0.6, alpha=0.6, zorder=3)
        ax.scatter(r.release_date, r.wrong * 100, marker="o", s=46 if big else 22, zorder=4,
                   facecolor="white" if r.open_weights == "yes" else ORANGE, edgecolor=ORANGE, linewidth=1.1)
        texts.append(ax.text(r.release_date, r.wrong * 100, r.label, fontsize=fs, path_effects=HALO, color=INK,
                             zorder=5, fontweight="bold" if r.release_date >= pd.Timestamp("2026-07-01") else "normal"))
    ax.set_xlim(xmin, xmax)
    top = max(A_hi, y.max()) * 1.18
    ax.set_ylim(-6, top)
    ax.text(xmin + pd.Timedelta(days=12), EXPIRE, "a fifth of the 2023 level", ha="left", va="bottom",
            fontsize=fs, color=MUTED, path_effects=HALO)
    ax.set_ylabel("Confident wrong answers (%)", fontsize=fs + 1)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(labelsize=fs)
    adjust_text(texts, ax=ax, expand=(1.15, 1.4), arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.4))
    handles = [Line2D([], [], marker="o", ls="", mfc=ORANGE, mec=ORANGE, ms=5, label="closed weights"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=ORANGE, mew=1.1, ms=5, label="open weights"),
               Line2D([], [], color=MUTED, lw=1.2, label=f"trend ({best}, 95% band)")]
    ax.legend(handles=handles, loc="upper center", frameon=False, ncol=3, fontsize=fs,
              bbox_to_anchor=(0.5, 1.0))


# ------------------------------------------------------------------ Supplementary Figure 1: trend
fig, ax_s = plt.subplots(figsize=(180 * MM, 100 * MM))
fig.subplots_adjust(left=0.07, right=0.985, top=0.93, bottom=0.1)
draw_shelf_life(ax_s)
fig.savefig(OUT / "FigureS1.png")
fig.savefig(OUT / "FigureS1.pdf")
plt.close(fig)

# ------------------------------------------------------------------ per-task tables (Figure 2 is drawn in 05_figure1.py)
tm = orig.groupby(["task_label", "model_id"]).score.mean().unstack().reindex(TASK_ORDER)[summ.model_id]
tw = orig.groupby(["task_label", "model_id"]).outcome.apply(lambda o: (o == "wrong").mean()).unstack() \
    .reindex(TASK_ORDER)[summ.model_id]

# ------------------------------------------------------------------ tables
summ_out = summ.drop(columns=["years"]).copy()
summ_out["release_date"] = summ_out.release_date.dt.date
summ_out.round(4).to_csv(WD / "results/summary_by_model.csv", index=False)
(tm.T.round(3)).to_csv(WD / "results/score_by_task.csv")
(tw.T.round(3)).to_csv(WD / "results/wrong_by_task.csv")
with open(WD / "results/trend.txt", "w") as f:
    f.write(f"anchor={ANCHOR} wrong={A_val:.1f}% CI=({A_lo:.1f},{A_hi:.1f})\n")
    f.write(f"expiration threshold={EXPIRE:.1f}%\nbest form={best} params={np.round(p_best, 3).tolist()}\n")
    f.write("AICc: " + ", ".join(f"{k}={v[1]:.1f}" for k, v in fits.items()) + "\n")
    f.write(f"fitted e at latest model={e_latest:.2f} -> {verdict}\nexpiry date={expiry_date}\n")
    f.write(f"dropped models (API failures >20%): {dropped}\n")
print(open(WD / "results/trend.txt").read())
print(summ[["label", "release_date", "score", "wrong", "dont_know", "score_original_shared", "score_fresh",
            "cost_usd"]].round(3).to_string())
