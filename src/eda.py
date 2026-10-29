"""Exploratory analysis, on the EXPLORATION split only (Figure 1 uses the raw file to
justify the cohort): central tendency and dispersion, skewness and kurtosis, boxplots,
histograms, outliers, correlation, and a chi-square check of missing values.
Writes report/fig_*.pdf, outputs/descriptive_stats.csv and outputs/eda_numbers.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv"
FIG = ROOT / "report"
FIG.mkdir(exist_ok=True)
GRADE = "C"  # the grade every test is run in (chosen below, on this split)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.4,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})
W = 3.35  # one LaTeX column, inches
num = {}


def pct(ax, axis="y"):
    fmt = matplotlib.ticker.PercentFormatter(1, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def bar_labels(ax, bars, values, size=6.5):
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{v:.1%}",
                ha="center", va="bottom", fontsize=size, color=INK)


# ---------- Figure 1: why only loans that reached their end date (raw file) ----------
raw = pd.read_csv(RAW, usecols=["issue_d", "loan_status"], low_memory=False).dropna()
raw["year"] = pd.to_datetime(raw["issue_d"], format="%b-%Y").dt.year
raw = raw[raw["year"] >= 2009]
fin = raw["loan_status"].isin(["Fully Paid", "Charged Off"])
by = pd.DataFrame({
    "finished": fin.groupby(raw["year"]).mean(),
    "default": (raw.loc[fin, "loan_status"] == "Charged Off").groupby(raw.loc[fin, "year"]).mean(),
})
num["by_year"] = by.round(4).to_dict()
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 2.5), sharex=True, gridspec_kw={"hspace": 0.25})
a1.bar(by.index, by["finished"], width=0.7, color=BLUE)
a1.set_ylabel("loans finished\nby Dec 2018")
pct(a1)
a2.plot(by.index, by["default"], color=ORANGE, marker="o", markersize=3.5)
a2.set_ylabel("default rate among\nfinished loans")
pct(a2)
a2.set_ylim(0.1, 0.26)
a2.axvspan(2011.5, 2015.5, color=GRID, alpha=0.6, lw=0, zorder=0)
a2.text(2013.5, 0.243, "our cohort", ha="center", fontsize=6.5, color=INK2)
a2.annotate(f"2018: {by.loc[2018, 'default']:.1%}, only {by.loc[2018, 'finished']:.0%} finished",
            (2018, by.loc[2018, "default"]), xytext=(2013.2, 0.118), fontsize=6.5, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
a2.set_xticks(by.index)
a2.set_xticklabels([str(y)[2:] for y in by.index])
a2.set_xlabel("issue year (20xx)")
save(fig, "fig_cohort")
del raw

# ---------- exploration split ----------
df = pd.read_parquet(ROOT / "data/processed/loans_clean.parquet")
ex = df[df["split"] == "exploration"].copy()
num["n_exploration"] = len(ex)
num["default_rate"] = float(ex["default"].mean())

# ---------- descriptive statistics ----------
rows = []
for c, unit in [("loan_amnt", "USD"), ("int_rate", "%"), ("annual_inc", "USD"), ("dti", "%"),
                ("fico", "points"), ("revol_util", "%"), ("inq_last_6mths", "count")]:
    v = ex[c]
    mean, med, sd = v.mean(), v.median(), v.std()
    rows.append({"feature": c, "unit": unit, "mean": mean, "median": med,
                 "trimmed_mean_10": stats.trim_mean(v, 0.1), "sd": sd,
                 "mad": (v - mean).abs().mean(), "q1": v.quantile(0.25), "q3": v.quantile(0.75),
                 "pearson_skew": 3 * (mean - med) / sd, "moment_skew": stats.skew(v),
                 "kurtosis": stats.kurtosis(v, fisher=False)})
desc = pd.DataFrame(rows)
desc.to_csv(ROOT / "outputs/descriptive_stats.csv", index=False)
num["descriptive"] = desc.round(3).to_dict("records")

# ---------- basic questions ----------
g = ex.groupby("grade")["default"].agg(["mean", "size"])
num["default_by_grade"] = g["mean"].round(4).to_dict()
num["n_by_grade"] = g["size"].to_dict()
q = pd.qcut(ex["annual_inc"], 5, labels=False)
num["default_by_income_fifth"] = ex.groupby(q)["default"].mean().round(4).to_dict()
qr = pd.qcut(ex["int_rate"], 5)
num["default_by_rate_fifth"] = {f"{iv.left:.1f}-{iv.right:.1f}": float(v)
                                for iv, v in ex.groupby(qr, observed=True)["default"].mean().items()}
p = ex.groupby("purpose")["default"].agg(["mean", "size"])
p = p[p["size"] >= 500].sort_values("mean")
num["purpose_riskiest"] = {"purpose": p.index[-1], "rate": float(p["mean"].iloc[-1]),
                           "n": int(p["size"].iloc[-1])}
r = stats.pearsonr(ex["int_rate"], ex["default"])
num["corr_int_rate_default"] = {"r": float(r.statistic), "n": len(ex)}

fig, ax = plt.subplots(figsize=(W, 1.8))
bars = ax.bar(g.index, g["mean"], width=0.65, color=BLUE)
bar_labels(ax, bars, g["mean"])
ax.set_ylabel("default rate")
ax.set_xlabel("Lending Club grade (A safest, G riskiest)")
pct(ax)
ax.set_ylim(0, g["mean"].max() * 1.18)
save(fig, "fig_grade")

# ---------- Figure 3: income shape and outliers (histogram + boxplot together) ----------
od = json.loads((ROOT / "outputs/before_after.json").read_text())["outlier_detection"]
inc = ex["annual_inc"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 2.3), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
bins = np.logspace(np.log10(3_000), np.log10(560_000), 50)
a1.hist(inc, bins=bins, color=BLUE)
a1.set_xscale("log")
a1.set_ylabel("loans")
a1.axvline(inc.mean(), color=ORANGE, lw=1.1)
a1.axvline(inc.median(), color=INK, lw=1.1, ls="--")
a1.text(inc.mean() * 1.06, a1.get_ylim()[1] * 0.88, f"mean ${inc.mean() / 1e3:.0f}k", fontsize=6.5)
a1.text(inc.median() * 0.94, a1.get_ylim()[1] * 0.88, f"median ${inc.median() / 1e3:.0f}k",
        fontsize=6.5, ha="right")
a2.boxplot(inc, vert=False, widths=0.6, whis=1.5, flierprops=dict(marker="|", markersize=4,
           markeredgecolor=ORANGE, alpha=0.4), medianprops=dict(color=INK),
           boxprops=dict(color=INK2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
a2.set_yticks([])
a2.grid(axis="y", visible=False)
a2.set_xlabel("annual income, USD (log scale)")
a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
save(fig, "fig_income")

# ---------- choose the grade for the tests ----------
e13 = ex[ex["issue_year"] <= 2013]
num["share_60m_by_grade_2012_13"] = (e13.groupby("grade")["term"].apply(lambda s: (s == 60).mean())
                                     .round(3).to_dict())
c = ex[ex["grade"] == GRADE]
c13 = c[c["issue_year"] <= 2013]
num["grade"] = GRADE
num["grade_n"] = len(c)
num["grade_default"] = float(c["default"].mean())
num["grade_int_rate_range"] = [float(c["int_rate"].min()), float(c["int_rate"].max())]
num["grade_int_rate_sd"] = float(c["int_rate"].std())
num["term"] = {int(t): {"n": int(len(s)), "rate": float(s["default"].mean())}
               for t, s in c13.groupby("term")}
num["verification"] = {k: {"n": int(len(s)), "rate": float(s["default"].mean())}
                       for k, s in c.groupby("verification_status")}
num["dti_by_outcome"] = {int(k): {"n": int(len(s)), "mean": float(s["dti"].mean()),
                                  "median": float(s["dti"].median()), "sd": float(s["dti"].std())}
                         for k, s in c.groupby("default")}
h = c[c["home_ownership"].isin(["MORTGAGE", "OWN", "RENT"])]
num["home_ownership"] = {k: {"n": int(len(s)), "rate": float(s["default"].mean())}
                         for k, s in h.groupby("home_ownership")}

# ---------- Figure 4: grade C, term, verification and home ownership ----------
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(W, 2.0), sharey=True,
                                 gridspec_kw={"wspace": 0.18, "width_ratios": [2, 3, 3]})
t = c13.groupby("term")["default"].mean()
bars = a1.bar(["36", "60"], t.values, color=[BLUE, ORANGE], width=0.6)
bar_labels(a1, bars, t.values, 5.5)
a1.set_title("term, months\n(issued 2012-13)", color=INK2)
a1.set_ylabel("default rate")
pct(a1)
a1.set_ylim(0, 0.27)
v = c.groupby("verification_status")["default"].mean().reindex(
    ["Not Verified", "Source Verified", "Verified"])
bars = a2.bar(["not", "source", "full"], v.values, color=BLUE, width=0.6)
bar_labels(a2, bars, v.values, 5.5)
a2.set_title("income\nverification", color=INK2)
o = h.groupby("home_ownership")["default"].mean().reindex(["MORTGAGE", "OWN", "RENT"])
bars = a3.bar(["mort-\ngage", "own", "rent"], o.values, color=BLUE, width=0.6)
bar_labels(a3, bars, o.values, 5.5)
a3.set_title("home\nownership", color=INK2)
for a in (a1, a2, a3):
    a.tick_params(axis="x", labelsize=6)
save(fig, "fig_groups")

# ---------- Figure 5: grade C, DTI by outcome ----------
fig, a1 = plt.subplots(figsize=(W, 1.4))
data = [c.loc[c["default"] == 0, "dti"], c.loc[c["default"] == 1, "dti"]]
a1.boxplot(data, vert=False, widths=0.55, whis=1.5, showmeans=True,
           meanprops=dict(marker="D", markerfacecolor=ORANGE, markeredgecolor=ORANGE,
                          markersize=3.5),
           medianprops=dict(color=INK), boxprops=dict(color=INK2),
           whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
a1.set_yticks([1, 2])
a1.set_yticklabels(["fully paid", "charged off"])
a1.set_xlabel("debt-to-income ratio, % (diamond = mean)")
a1.grid(axis="y", visible=False)
save(fig, "fig_dti")

# ---------- missing values: random or systematic? checked with chi-square ----------
miss = {}
e12 = ex[ex["issue_year"] == 2012]
for flag, sub in (("tot_cur_bal_missing", e12), ("emp_length_missing", ex)):
    chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(sub[flag], sub["default"]), correction=False)
    miss[flag] = {"n": len(sub), "share_missing": float(sub[flag].mean()),
                  "default_if_missing": float(sub.loc[sub[flag] == 1, "default"].mean()),
                  "default_if_present": float(sub.loc[sub[flag] == 0, "default"].mean()),
                  "chi2": float(chi2), "df": int(dof), "p": float(p)}
miss["bureau_missing_by_year"] = ex.groupby("issue_year")["tot_cur_bal_missing"].mean().round(4).to_dict()
miss["bureau_missing_by_month_2012"] = (e12.groupby(e12["issue_d"].dt.month)["tot_cur_bal_missing"]
                                        .mean().round(3).to_dict())
num["missingness"] = miss

(ROOT / "outputs/eda_numbers.json").write_text(json.dumps(num, indent=2, default=str))
print(json.dumps({k: v for k, v in num.items() if k not in ("by_year",)}, indent=1, default=str))
